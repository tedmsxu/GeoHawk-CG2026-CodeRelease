# Exact software environment (lock files)

These two files record the Python environment behind the paper's results (GeoHawk 0.3.0 on
Devito 4.8.21, Linux x86-64). The installation in the top-level README is enough to use GeoHawk;
use the lock files when you want the paper's package versions exactly.

* `conda-linux-64.lock`: a conda explicit export (pinned builds with their md5 checksums) of the
  conda layer: Python 3.11.15, the GCC runtime libraries (libgcc, libstdc++, libgomp), OpenSSL,
  SQLite, pip and their dependencies (33 packages).
* `requirements-pip.lock`: the pinned pip packages the paper's scripts use, for example Devito 4.8.21,
  NumPy, SciPy, Matplotlib, h5py, scikit-image, CuPy, mpi4py, pytest and pytest-xdist (41 packages).
  GeoHawk itself is not in it.

To rebuild the environment:

    conda create --name geohawk --file conda-linux-64.lock
    conda activate geohawk
    pip install -r requirements-pip.lock

Then install GeoHawk from this folder as the top-level README describes. To run the notebooks in
`paper_runs/` and regenerate the tutorial notebooks, also install `nbformat`, `nbclient` and
`ipykernel`. `mpi4py` builds against the MPI library it finds, so install that library first (see
"MPI" in the top-level README).

## System components (not captured by the lock files)

Used for the paper's runs on the Curnagl cluster of the University of Lausanne:

| Component | Version |
|---|---|
| GPU compiler | `nvc` (OpenACC), NVIDIA HPC SDK 26.3 |
| CUDA | as shipped with NVIDIA HPC SDK 26.3 |
| CPU compiler | GCC 11.5 with OpenMP |
| MPI | CUDA-aware Open MPI 5.0.8 with UCX 1.20 |

Devito compiles its kernels at run time with the compiler selected by the environment variables
`DEVITO_ARCH`, `DEVITO_LANGUAGE` and `DEVITO_PLATFORM` (see Section 3.2 of the paper and "GPU" in
the top-level README).
