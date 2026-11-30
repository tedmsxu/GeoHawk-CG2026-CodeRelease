# Shared GPU environment of the cluster jobs (sourced by cluster/*.sbatch after the site file, not run).
# The site file (cluster/site_curnagl.env or your copy) sets NVHPC and ENV; this file derives the
# Devito and MPI settings from them.
: "${NVHPC:?set NVHPC to your NVIDIA HPC SDK root (see cluster/site_curnagl.env)}"
: "${ENV:?set ENV to the Python environment in which GeoHawk is installed (see cluster/site_curnagl.env)}"
export PATH=$NVHPC/compilers/bin:$PATH
export LD_LIBRARY_PATH=$NVHPC/compilers/lib:$NVHPC/cuda/lib64:${LD_LIBRARY_PATH:-}
export DEVITO_ARCH=nvc DEVITO_LANGUAGE=openacc DEVITO_PLATFORM=nvidiaX
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -n "${NVLOCALRC:-}" ] && export NVLOCALRC || unset NVLOCALRC
# Multi-GPU runs (5_3): Devito's halo exchange hands GPU buffers to MPI directly, so the MPI library and its UCX
# transports must accept GPU memory. For the paper the environment carried its own Open MPI 5 with UCX (libuct_cuda)
# and a matching mpi4py; Devito builds MPI operators through mpicxx, which OMPI_CXX points at nvc++.
export PATH=$ENV/bin:$PATH
export OPAL_PREFIX=$ENV
export OMPI_CC=nvc OMPI_CXX=nvc++
# UCX caches whether an address is host or GPU memory; the OpenACC memory pool reuses device addresses, so a
# stale entry sends a GPU buffer down the shared-memory path and the job crashes. Switch the cache off.
export UCX_MEMTYPE_CACHE=n
ENVPY=${ENVPY:-$ENV/bin/python}
SRUN=${SRUN:-srun --mpi=pmix}
unset CPATH PYTHONPATH

# Stop here unless GeoHawk is installed in ENV (the jobs never import it from a source tree).
"$ENVPY" -c "import importlib.metadata as m, GeoHawk.containers as c; print('GeoHawk', m.version('geohawk-core'), 'from', c.__file__)" \
  || { echo "REFUSE: GeoHawk is not installed in $ENV (install it as the package README describes)"; exit 83; }
