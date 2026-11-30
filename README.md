# GeoHawk (CG2026 release)

Maxwell 3-D finite-difference time-domain modelling and post-stack reverse-time migration for ground-penetrating radar on CPUs, GPUs and clusters, generated from one symbolic source with Devito, with telegrapher, constant-density acoustic and isotropic elastic engines on the same architecture.

GeoHawk is a Python library for wave-equation modelling and imaging built on [Devito](https://www.devitoproject.org/).

## Contents of this release

All four engines support forward modelling and post-stack reverse-time migration (RTM).

- **Maxwell** models ground-penetrating radar (GPR) in 3-D or in 2-D transverse magnetic (TM) mode.
- **Telegrapher** solves the telegrapher equation.
- **Acoustic** models wave propagation in constant-density media.
- **Elastic** models wave propagation in isotropic elastic media.

The engines share containers, wavelets, and utilities for MPI and Devito.

- Reproduce the CG2026 paper with the [paper scripts and notebooks](paper_runs/README.md) and the [pinned environment](environment/).
- Explore the [tutorials](tutorials/README.md) as Jupytext scripts or executed notebooks, and run the [test suite](#running-the-tests).
- Cite the software using the [citation metadata](CITATION.cff). Contributors can consult the [contributing guide](CONTRIBUTING.md) and [Contributor License Agreement](CLA.md).

## Installation

Validated with Python 3.11.15 and Devito 4.8.21.

```bash
conda create -n geohawk python=3.11 -y
conda activate geohawk
cd <this folder>
pip install "./packages/geohawk-acoustic[tutorials]" "./packages/geohawk-core[hpc]" "./packages/geohawk-elastic[tutorials]" "./packages/geohawk-maxwell[dev,tutorials]" "./packages/geohawk-telegrapher[tutorials]"
```

Install all listed local source distributions in this one transaction. Their declared internal dependencies are supplied by these local candidates; their external requirements and selected extras are installed by pip. Each distribution retains its own namespace portion.

- `packages/geohawk-acoustic/pyproject.toml` pins `devito==4.8.21`, the Devito release GeoHawk is validated on: Devito 4.8.22 changed how staggered sources are injected and turned `_position_map` into a method, and with newer releases the simulations crash or give wrong numbers.

The attached paper resources also need this environment preparation; these are not dependencies of a standalone GeoHawk portion:

```bash
pip install cupy-cuda13x devito==4.8.21 h5py 'matplotlib>=3.3.0' nbclient nbformat 'numpy>=1.20.0' psutil scikit-image 'scipy>=1.7.0'
```

## Running the tests

```bash
pytest packages/geohawk-acoustic/tests packages/geohawk-core/tests packages/geohawk-elastic/tests packages/geohawk-maxwell/tests packages/geohawk-telegrapher/tests -q
```

This command names every test root shipped in this release. Add `-n 0` for one process.

- To see whether devito ran on the CPU or the GPU, add `-v` (for example `pytest packages/geohawk-acoustic/tests packages/geohawk-core/tests packages/geohawk-elastic/tests packages/geohawk-maxwell/tests packages/geohawk-telegrapher/tests -v`): pytest then prints the header line `devito backend: ...`. With `-q` (as in the command above) it prints no header.

## Tutorials

This release has 11 tutorial(s): `packages/geohawk-acoustic/tutorials/acoustic/forward.py`, `packages/geohawk-acoustic/tutorials/acoustic/poststack_rtm.py`, `packages/geohawk-elastic/tutorials/elastic_iso/forward.py`, `packages/geohawk-elastic/tutorials/elastic_iso/poststack_rtm.py`, `packages/geohawk-maxwell/tutorials/maxwell/forward_3d.py`, `packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py`, `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_3d.py`, `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py`, `packages/geohawk-telegrapher/tutorials/telegrapher/forward.py`, `packages/geohawk-telegrapher/tutorials/telegrapher/poststack_rtm.py`, `packages/geohawk-telegrapher/tutorials/telegrapher/profile_and_hyperbolas.py`. Run one from this folder:

```bash
python packages/geohawk-acoustic/tutorials/acoustic/forward.py
```

It prints `CHECK <name> OK` (or `FAIL`) lines with each measured number next to its threshold. `GEOHAWK_TUTORIAL_DEVICE=cpu` (or `gpu`) chooses the tutorial device.

Each tutorial source has its executed notebook next to it.
To re-run a notebook from its source: `python tutorials/tools/py_to_ipynb.py packages/geohawk-acoustic/tutorials/acoustic/forward.py`.

## GPU

- Devito writes OpenACC code for NVIDIA cards and compiles it with `nvc`, the compiler of the NVIDIA HPC SDK (https://developer.nvidia.com/hpc-sdk). Put `nvc` on your PATH; no Python package is needed for this.
- What we tested: NVIDIA HPC SDK 26.3 on Linux, with `export PATH=<hpc_sdk>/compilers/bin:$PATH` and `export LD_LIBRARY_PATH=<hpc_sdk>/compilers/lib:$LD_LIBRARY_PATH`, where `<hpc_sdk>` is the SDK folder, e.g. `/opt/nvidia/hpc_sdk/Linux_x86_64/26.3`. Whether the `LD_LIBRARY_PATH` line is needed has not been tested.
- Choose the card before starting Python: `export CUDA_DEVICE_ORDER=PCI_BUS_ID` and `export CUDA_VISIBLE_DEVICES=<index>`, or, safest, the card's UUID from `nvidia-smi -L` (`CUDA_VISIBLE_DEVICES=GPU-...`).
- In your own scripts set `DEVITO_LANGUAGE=openacc DEVITO_PLATFORM=nvidiaX DEVITO_ARCH=nvc` before devito is imported (it reads its configuration once, at import), and read `devito.configuration['language']` back to see what it really uses.

## MPI

- Install an MPI library that provides `mpirun` (for example Open MPI from your system packages), then `pip install "./packages/geohawk-acoustic[tutorials]" "./packages/geohawk-core[hpc]" "./packages/geohawk-elastic[tutorials]" "./packages/geohawk-maxwell[dev,tutorials]" "./packages/geohawk-telegrapher[tutorials]"`, which builds `mpi4py` against it.
- Devito splits the grid over the MPI ranks only when `DEVITO_MPI` is set, for example `DEVITO_MPI=1 mpirun -n 2 python your_script.py`.

## Licence

GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See `LICENSE`, `COPYRIGHT` and `NOTICE`.
