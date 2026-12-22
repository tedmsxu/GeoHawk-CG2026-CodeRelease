# GeoHawk (CG2026 release)

**[User guide](documentation.md)** · [Tutorials](tutorials/README.md) · [Reproduce the paper](paper_runs/README.md)

GeoHawk is a Python library for 3-D finite-difference time-domain (FDTD) modelling and post-stack
reverse-time migration (RTM) of ground-penetrating radar (GPR) data, built on the
[Devito](https://www.devitoproject.org/) domain-specific language. The solvers are written once as
symbolic equations; Devito generates the code for CPUs (OpenMP), NVIDIA GPUs (OpenACC) and clusters (MPI).

This repository is the code release of the paper

> Linan Xu, James Irving and Klaus Holliger. *GeoHawk: Automated and Scalable 3D FDTD Modeling and
> Post-Stack Reverse-Time Migration for Ground-Penetrating Radar Based on the Devito DSL.*
> Computers & Geosciences (submitted).

It contains GeoHawk version 0.3.1, its test suite and tutorials, and the scripts and notebooks that
reproduce the figures and tables of the paper. The numerical solvers used in the study are identical to those in this release.
GeoHawk v0.3.1 is archived on Zenodo at [10.5281/zenodo.25525880](https://doi.org/10.5281/zenodo.25525880).

The synthetic GPR dataset used in Section 6 is archived separately on Zenodo:
DOI [10.5281/zenodo.24534734](https://doi.org/10.5281/zenodo.24534734).

**Software:** Linan Xu  
**Paper:** Linan Xu, James Irving and Klaus Holliger

## Contents of this release

Four wave-equation engines, each with forward modelling and post-stack RTM:

| Engine | Class | Physics |
|---|---|---|
| Maxwell | `MaxwellDevito` | 3-D Maxwell equations and the 2-D transverse magnetic (TM) mode, for GPR (the solver documented in the paper) |
| Telegrapher | `TelegrapherDevito` | the telegrapher equation: one scalar electric field with conduction loss |
| Acoustic | `AcousticDevito` | the constant-density acoustic wave equation |
| Elastic | `ElasticDevito` | isotropic elastic waves (P and S) in velocity-stress form |

The engines share the data containers, wavelets, the MPI and Devito utilities, and one user interface:
an engine is built from a grid, a material model and an absorbing boundary, and is then run with the
same methods (`forward_propagation`, `poststack_rtm`).

| Folder | Contents |
|---|---|
| `packages/` | the library, as five installable parts: `geohawk-core` and one part per engine; each part carries its tests, and each engine part its tutorials |
| [`paper_runs/`](paper_runs/README.md) | scripts and executed notebooks that reproduce the figures and tables of the paper |
| [`tutorials/`](tutorials/README.md) | how the tutorials are organised, and the tool that regenerates their notebooks |
| [`environment/`](environment/README.md) | the exact software environment of the paper's results (lock files) |

## Installation

Tested with Python 3.11 and Devito 4.8.21 on Linux. Run these commands from the top folder of this
repository:

```bash
conda create -n geohawk python=3.11 -y
conda activate geohawk
pip install "./packages/geohawk-acoustic[tutorials]" "./packages/geohawk-core[hpc]" "./packages/geohawk-elastic[tutorials]" "./packages/geohawk-maxwell[dev,tutorials]" "./packages/geohawk-telegrapher[tutorials]"
```

Install the five parts together, with one `pip install` command as above: they depend on each other,
and pip then takes those dependencies from this folder.

This release is validated with Devito 4.8.21 and pins that version (`devito==4.8.21`). Devito 4.8.22
changed how staggered sources are injected; GeoHawk 0.3.1 has not been adapted to that change.

The scripts in `paper_runs/` need a few more packages:

```bash
pip install cupy-cuda13x h5py 'matplotlib>=3.3.0' nbclient nbformat psutil scikit-image
```

(`cupy-cuda13x` is used only by the GPU hardware-ceiling measurement of Section 5.1.)

## Running the tests

```bash
pytest packages/geohawk-acoustic/tests packages/geohawk-core/tests packages/geohawk-elastic/tests packages/geohawk-maxwell/tests packages/geohawk-telegrapher/tests -q
```

The tests run in parallel by default; add `-n 0` to run them in one process. With `-v` instead of `-q`,
pytest prints a header line `devito backend: ...` that tells whether Devito ran on the CPU or the GPU.

## Tutorials

There are 11 tutorials, in `packages/<part>/tutorials/<engine>/`:

| Engine | Tutorials |
|---|---|
| Maxwell | `forward_tm`, `forward_3d`, `poststack_rtm_tm`, `poststack_rtm_3d` |
| Telegrapher | `forward`, `poststack_rtm`, `profile_and_hyperbolas` |
| Acoustic | `forward`, `poststack_rtm` |
| Elastic | `forward`, `poststack_rtm` |

Each tutorial is a Python script with its executed notebook (`.ipynb`) next to it. Run one from this folder:

```bash
python packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py
```

Every tutorial checks its own results and prints lines `CHECK <name> OK` (or `FAIL`), each with the
measured number next to its threshold. It runs on a GPU when one is usable and on the CPU otherwise;
set `GEOHAWK_TUTORIAL_DEVICE=cpu` (or `gpu`) to choose.

## GPU

- Devito generates OpenACC code for NVIDIA GPUs and compiles it with `nvc` from the
  [NVIDIA HPC SDK](https://developer.nvidia.com/hpc-sdk). Put `nvc` on your `PATH`; no Python package
  is needed for this.
- We used NVIDIA HPC SDK 26.3 on Linux, with
  `export PATH=<hpc_sdk>/compilers/bin:$PATH` and
  `export LD_LIBRARY_PATH=<hpc_sdk>/compilers/lib:$LD_LIBRARY_PATH`, where `<hpc_sdk>` is the SDK
  folder, for example `/opt/nvidia/hpc_sdk/Linux_x86_64/26.3`.
- Choose the GPU before starting Python: `export CUDA_DEVICE_ORDER=PCI_BUS_ID` and
  `export CUDA_VISIBLE_DEVICES=<index>`, or the card's UUID from `nvidia-smi -L`
  (`CUDA_VISIBLE_DEVICES=GPU-...`).
- In your own scripts, set `DEVITO_LANGUAGE=openacc DEVITO_PLATFORM=nvidiaX DEVITO_ARCH=nvc` before
  Devito is imported (Devito reads its configuration once, at import), and read
  `devito.configuration['language']` back to check what it uses.

## MPI

- Install an MPI library that provides `mpirun` (for example Open MPI) before running the `pip install`
  command above; the `[hpc]` option of `geohawk-core` installs `mpi4py`. Before an MPI run, check that
  `mpi4py` uses your MPI library: `python -c "from mpi4py import MPI; print(MPI.Get_library_version())"`.
- Devito splits the grid over the MPI ranks only when `DEVITO_MPI` is set, for example
  `DEVITO_MPI=1 mpirun -n 2 python your_script.py`.

## Data

The synthetic GPR survey of Section 6 (13,225 traces) and its model are on Zenodo:
DOI [10.5281/zenodo.24534734](https://doi.org/10.5281/zenodo.24534734). See
[`paper_runs/README.md`](paper_runs/README.md) for where to unpack it.

## Citation

Please cite the article and [GeoHawk v0.3.1](https://doi.org/10.5281/zenodo.25525880). See [`CITATION.cff`](CITATION.cff) for the citation metadata.

## Acknowledgements

This work was supported by the Swiss National Science Foundation.

## Contributing and licence

See the [contributing guide](CONTRIBUTING.md) and the
[Contributor License Agreement](CLA.md).

GeoHawk is licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later);
see `LICENSE`, `COPYRIGHT` and `NOTICE`.
