# GeoHawk v0.3.1 user guide

Start with [one 3-D radar shot](#run-one-3-d-radar-shot) on a CPU. You will record the
vertical electric field at two receivers and check how long the pulse takes to travel
between them. The example builds its own model and needs no external data.

For the paper, see [the reproduction guide](paper_runs/README.md). For worked examples
across all four engines, see [the tutorial index](tutorials/README.md).

## Install GeoHawk

Use Linux with Python 3.11 and GCC with OpenMP support. Devito compiles the numerical
kernels at run time, so keep the compiler on your `PATH`. Run these commands from the
repository root, the directory containing `packages/` and `CITATION.cff`.

```bash
conda create -n geohawk python=3.11 -y
conda activate geohawk
python -m pip install ./packages/geohawk-*
```

This installs the core and all four engines together, including the required Devito
version (4.8.21). For Jupyter and MPI extras, see [installation options](README.md#installation).
The [environment files](environment/README.md) list the package and compiler versions
used for the paper.

| Execution mode | Requirements |
|---|---|
| Single CPU host | GCC and OpenMP. The example below uses two threads. |
| NVIDIA GPU | NVIDIA HPC SDK with `nvc` on your `PATH`. Set the [OpenACC variables](README.md#gpu) before importing Devito. |
| Multiple MPI ranks | An MPI implementation, a matching `mpi4py` installation and [MPI enabled in Devito](README.md#mpi). |

## Run one 3-D radar shot

Save the following as `first_shot.py`. The source emits a 500 MHz Blackman–Harris
pulse in a homogeneous, non-conductive medium with relative permittivity 4.
The receivers are 0.20 m and 0.40 m from the source along the x-axis.

```python
import numpy as np
from scipy.constants import epsilon_0, mu_0
from GeoHawk.containers import AcquisitionPhysicalSpace, Grid, PMLParams
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse
from GeoHawk.simulations.maxwell.forward import MaterialGrid, MaxwellDevito

shape = (60, 60, 60)
spacing = (0.02, 0.02, 0.02)  # metres
nt, dt = 300, 2.0e-11         # samples, seconds per sample
grid = Grid(shape=shape, spacing=spacing, nt=nt, dt=dt)
model = MaterialGrid(
    epsilon=np.full(shape, 4 * epsilon_0),
    mu=np.full(shape, mu_0),
    sigma=np.zeros(shape),
    spacing=spacing,
)
pml = PMLParams(width=10, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
solver = MaxwellDevito(grid, model, pde_type="cpml_type3", space_order=4, pml=pml)

pulse = create_blackman_harris_pulse(500e6, dt, nt)
source = AcquisitionPhysicalSpace(
    locations=[[0.4, 0.6, 0.6]], waveforms={"Ez": pulse[:, None]}, dt=dt
)
receivers = AcquisitionPhysicalSpace(
    locations=[[0.6, 0.6, 0.6], [0.8, 0.6, 0.6]],
    waveforms={"Ez": np.zeros((nt, 2))}, dt=dt
)
result = solver.forward_propagation(
    sparse_injections=[source], sparse_extractions=[receivers]
)
ez = result.sparse_extractions[0].waveforms["Ez"]
assert ez.shape == (nt, 2) and np.isfinite(ez).all()
assert np.all(np.max(np.abs(ez), axis=0) > 0)
peak_ns = np.argmax(np.abs(ez), axis=0) * dt * 1e9
print("Trace array shape", ez.shape)
print("Peak times (ns)", peak_ns)
```

Run the example in the environment you created above.

```bash
OMP_NUM_THREADS=2 DEVITO_PLATFORM=cpu64 DEVITO_LANGUAGE=openmp DEVITO_ARCH=gcc DEVITO_MPI=0 python first_shot.py
```

### Check the result

The first run includes compilation. The last two lines of a CPU run were

```text
Trace array shape (300, 2)
Peak times (ns) [2.52 3.84]
```

Each column of `ez` holds one receiver trace in V/m. Row `n` corresponds to time
`n * dt` in seconds. The code finds the largest absolute field in each column.
The second peak occurs about 1.32 ns after the first. For comparison, a wave
travelling at half the speed of light in vacuum takes about 1.33 ns to cover the
extra 0.20 m. Comparing the two times cancels the source pulse delay.

The traces stay in memory. To save them, add
`np.savez("first_shot.npz", Ez=ez, dt=dt)` at the end of the script.

## Change the model and survey

| Input or option | How to set it |
|---|---|
| Grid | Use `shape=(nx, ny, nz)` in cells and `spacing=(dx, dy, dz)` in metres. Set `nt` to the number of time samples and `dt` to the time step in seconds. |
| Maxwell materials | Supply absolute permittivity in F/m, permeability in H/m and conductivity in S/m. Multiply relative permittivity by `epsilon_0`. Match the grid shape, spacing and origin. |
| Source and receiver positions | Give one row `[x, y, z]` per station in metres, in the original model coordinates. GeoHawk adds the absorbing layer internally. |
| Waveforms | Each component maps to an array of shape `(nt, number_of_stations)`. Use the grid time step. The example supplies an electric current moment in A·m and requests `Ez` at both receivers. |
| Independent shots | Call `forward_propagation` once per shot. Multiple sources in a single call fire together. |
| Spatial accuracy | Choose an even `space_order`. The solver checks the time step against the stability limit. If you refine the grid or increase the order, check `dt` again. |
| Absorbing boundaries | Set the CPML width in grid cells and list the absorbing faces. For a 2-D TM calculation, use one singleton axis, `pde_type="tm"` and faces along the two active axes. |
| Precision | Pass `dtype="float32"` (default) or `dtype="float64"` to `MaxwellDevito`. |

For additional options, see the [Maxwell constructor](packages/geohawk-maxwell/src/GeoHawk/simulations/maxwell/forward.py#L515-L570)
and [forward modelling API](packages/geohawk-maxwell/src/GeoHawk/simulations/maxwell/forward.py#L871-L945).

### Choose an engine

All four engines expose `forward_propagation` and `poststack_rtm`. Choose the
material model and field components for the wave equation you want to solve.

| Example | Engine | Material inputs |
|---|---|---|
| [3-D GPR](packages/geohawk-maxwell/tutorials/maxwell/forward_3d.ipynb) | `MaxwellDevito` | Permittivity, permeability and conductivity |
| [Scalar electromagnetic waves](packages/geohawk-telegrapher/tutorials/telegrapher/forward.ipynb) | `TelegrapherDevito` | Permittivity, permeability and conductivity |
| [Constant-density acoustics](packages/geohawk-acoustic/tutorials/acoustic/forward.ipynb) | `AcousticDevito` | Wave speed |
| [Isotropic elasticity](packages/geohawk-elastic/tutorials/elastic_iso/forward.ipynb) | `ElasticDevito` | P-wave speed, S-wave speed and density |

## Request traces, snapshots or an image

- **Receiver traces.** Pass a list of receiver requests as `sparse_extractions`.
  Each result has the same index as its request. The example reads the first
  request with `result.sparse_extractions[0].waveforms["Ez"]`.
- **Snapshots.** Use `wavefield_extractions` for whole fields or `slice_extractions`
  for selected planes. In-memory field snapshots include the absorbing cells.
  With the example's ten cells on each face, a full-resolution snapshot has
  shape `(80, 80, 80)`. See the [binary file format](packages/geohawk-core/src/GeoHawk/docs/GH_File_Format.md)
  for the layout of `.GH32` and `.GH64` files.
- **Post-stack RTM.** Start with a zero-offset section, one trace per station.
  The two offset traces above demonstrate propagation only. The
  [2-D migration tutorial](packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.ipynb)
  shows how to isolate the echoes, correct time zero and prepare the section.

For Maxwell imaging, build the solver with the migration background model.
Pass the corrected section in acquisition order as
`sparse_injections=[section]` to [`poststack_rtm`](packages/geohawk-maxwell/src/GeoHawk/simulations/maxwell/poststack_rtm.py#L225-L277).
The method reverses the traces internally and uses half the supplied model
velocity by default. For a single-process 3-D run with `Ez` data, use a
`WavefieldParams` entry in `wavefield_extractions` with `components=["Ez"]`,
`time_snapshot_indexes=[grid.nt]`, `spatial_step_interval=(1, 1, 1)` and
`storage="memory"`. Read the focused frame from
`result.wavefield_extractions[0]["Ez"][0]`. For MPI runs, use
`storage="disk_stream"` and specify an output directory.

## Explore the tutorials and reproduce the paper

The [11 tutorials](tutorials/README.md) pair Python scripts with executed notebooks.
Each example reports the measured values and the thresholds for its `CHECK` lines.
To run the 2-D example on a CPU, start from the repository root in a shell with
no Devito backend variables set.

```bash
GEOHAWK_TUTORIAL_DEVICE=cpu python packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py
```

Look in `tutorials/_out/maxwell/` for the figures and data. Compare the direct
wave and reflected arrival times with the [executed 2-D example](packages/geohawk-maxwell/tutorials/maxwell/forward_tm.ipynb).
The [3-D migration example](packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_3d.ipynb)
checks the image against the known position of a point target.

For a specific figure or table, use the **Paper** column in the
[reproduction index](paper_runs/README.md#manuscript-sections-and-reproduction-files).
It lists the required hardware and approximate run time. Figures 11 and 12 can
be redrawn on a CPU from the archived GPU timings using
[`CG2026_5_2_RUN=shipped`](paper_runs/README.md#running).
For Section 6 and Appendix A, download the [synthetic survey](https://doi.org/10.5281/zenodo.24534734)
and follow the [data layout instructions](paper_runs/README.md#data-for-section-6-and-appendix-a).
