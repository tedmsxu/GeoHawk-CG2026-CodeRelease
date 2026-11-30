# Exact software environment (lock files)

These two files record the environment of the CG2026 paper's results (GeoHawk v0.3.0
on Devito 4.8.21). What each one covers -- read this before rebuilding from them:

* `conda-linux-64.lock` -- a conda explicit export (pinned builds + md5, linux-64): the
  conda layer (Python 3.11, libgcc / libstdc++ / libgomp, openssl, sqlite, pip, ...). It matches today's
  project environment GH_venv_M package for package (34 conda packages).
* `requirements-pip.lock` -- the pip packages the paper's runs needed (73 lines: numpy,
  scipy, devito, torch, pytest, pytest-xdist, ...). It is NOT a full `pip freeze` of
  the project environment: GH_venv_M holds about 100 more pip packages that are not in
  it. The GeoHawk entry is removed (GeoHawk is never installed from this repository,
  see below).

    conda create --name <env> --file conda-linux-64.lock
    conda activate <env>
    pip install -r requirements-pip.lock

gives the paper's environment. Running today's full test suite needs more than that;
the packages missing from the pip lock include, for the tutorial checks
(`test_tutorials_t1`) and the export tests (`test_export_features`, notebook runs):
`nbformat`, `nbclient`, `nbconvert`, `ipykernel`, `jupyter_client`, `jupyter_core`;
and also `numba`, `PyYAML`, `pytest-cov` (the T1 scope audit). The authoritative list
is `pip list` in GH_venv_M minus this lock. Regenerating the locks is deferred to the
P3-a third-party dependency table (a new lock changes the export products and the
pins test).

How the project environment exists today: GH_venv_M was made on 2026-10-26 as a
`conda create --clone` of the former project environment (the environment these
locks were exported from), WITHOUT GeoHawk. The hub's regression runners and cron jobs use
GH_venv_M, which has no GeoHawk installed -- do not `pip install -e .` into it (user
ruling 2026-10-26 at the toolbox split). The library is split into one folder per
distribution, `packages/<dist>/src/GeoHawk`, and an installed copy would hide or mix
with those folders. In this repository Python reaches the library only through
PYTHONPATH, built from the repository's own layout file:

    export PYTHONPATH=$(python tests/_layout.py src-roots | sed "s|^|$PWD/|" | paste -sd:)

The regression runners (`run_simulations_parallel.sh`, `run_scheduled_tier.sh`) build
it themselves. (Other environments may install GeoHawk on purpose -- e.g. the wheel
environments of the P3 packaging matrix -- they are not used by the runners.) An
exported release describes its own installation in its README.

## System-level components (not captured by the locks)

Recorded at the time of the paper's runs:

| component | workstation (RTX 3090) | curnagl cluster |
|---|---|---|
| NVIDIA driver | 580.173.02 | site-managed |
| CUDA toolkit | 13.1 | via NVIDIA HPC SDK 26.3 |
| GPU compiler | nvc (OpenACC offload) | nvc, NVIDIA HPC SDK 26.3 |
| CPU compiler | gcc + OpenMP | gcc 11.5 + OpenMP |
| MPI | -- | CUDA-aware Open MPI 5.0.8 / UCX 1.20 |

Devito JIT-compiles kernels at run time with whichever of these compilers the
DEVITO_ARCH / DEVITO_LANGUAGE environment variables select (see the paper,
Section 6.1).
