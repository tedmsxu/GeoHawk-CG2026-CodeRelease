#!/bin/bash
# Sect. 5.1 measurements on ONE GPU model (curnagl worked example): Table B.1 ceilings, GeoHawk roofline points,
# gprMax roofline points. Submitted by 5_1_roofline.ipynb, one job per model:
#   sbatch -p gpu-rtx  --export=ALL,PLAT=rtx  cluster/5_1_device.sbatch      (Quadro RTX 8000; from paper_runs/)
#   sbatch -p gpu      --export=ALL,PLAT=a100 cluster/5_1_device.sbatch      (A100)
#   sbatch -p gpu-h100 --export=ALL,PLAT=h100 cluster/5_1_device.sbatch      (H100)
# The job checks its own GPU model first (paper_hardware.require_hardware) and stops on a mismatch.
# Site values come from SITE_ENV (default cluster/site_curnagl.env): ENV, NVHPC, GPRMAX_PY, NSYS, CUDA_GPRMAX,
# GCC_BIN, CG2026_SCRATCH. RESULTS (output root) defaults to $CG2026_SCRATCH/5_1.
#SBATCH --gres=gpu:1 -N 1 -c 8 --mem 96G -t 03:00:00 -J cg2026_5_1
#SBATCH -A jirving_glacier_gpr
set -uo pipefail
# a job submitted from a Jupyter kernel inherits its variables; these break matplotlib and imports here
unset MPLBACKEND PYTHONPATH JPY_PARENT_PID PYDEVD_USE_FRAME_EVAL
: "${PLAT:?set PLAT=rtx|a100|h100}"
case "$PLAT" in
  rtx)  MODEL="Quadro RTX 8000";;
  a100) MODEL="A100";;
  h100) MODEL="H100";;
  *) echo "REFUSE: unknown PLAT $PLAT"; exit 81;;
esac
PR=${PAPER_RUNS:-$SLURM_SUBMIT_DIR}       # paper_runs/ of the package: submit from there (the notebooks do)
[ -f "$PR/paper_hardware.py" ] || { echo "REFUSE: submit from paper_runs/ or set PAPER_RUNS"; exit 80; }
SITE_ENV=${SITE_ENV:-$PR/cluster/site_curnagl.env}
source "$SITE_ENV" >/dev/null 2>&1
source "$PR/cluster/common_gpu.sh"
RESULTS=${RESULTS:-$CG2026_SCRATCH/5_1}
W="$RESULTS/${PLAT}_${SLURM_JOB_ID}"
mkdir -p "$W"
cd "$W"
echo "=== job $SLURM_JOB_ID node $(hostname) $(date -Is) PLAT=$PLAT GeoHawk $("$ENVPY" -c 'import importlib.metadata as m; print(m.version("geohawk-core"))' 2>/dev/null)"
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv,noheader
md5sum "$PR/5_1_solver.py" "$PR/5_1_ceilings.py" "$PR/5_1_gprmax_bench.py" "$PR/paper_hardware.py" "$PR/cluster/5_1_device.sbatch"


# ---- 0. this job's GPU must be the requested model
PYTHONPATH="$PR" "$ENVPY" -c "from paper_hardware import require_hardware; require_hardware({'gpu_models': ['$MODEL'], 'n_gpus': 1})" \
  || { echo "REFUSE: GPU is not a $MODEL"; exit 82; }

# ---- 1. ceilings (CuPy), under nsys so the GEMM kernel names show Tensor Core use
NVLIBS=$(ls -d $ENV/lib/python3.*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
( export LD_LIBRARY_PATH=$NVLIBS$NVHPC/cuda/lib64:${LD_LIBRARY_PATH:-}
  "$NSYS" profile --stats=true -t cuda -f true -o "$W/nsys_ceilings" "$ENVPY" "$PR/5_1_ceilings.py" --tag "$PLAT" --out "$W" ) \
  > "$W/ceilings_${PLAT}.log" 2>&1
echo "ceilings rc=$?"
rm -f "$W"/nsys_ceilings.sqlite

# ---- 2. GeoHawk: random medium, order 2, fp32 and fp64 (paper: 512^3 + 10-cell CPML, 600 steps)
for dt in float32 float64; do
  "$ENVPY" "$PR/5_1_solver.py" --order 2 --dtype $dt --medium random --tag "$PLAT" --out-dir "$W" \
    > "$W/geohawk_${PLAT}_${dt}.log" 2>&1
  echo "geohawk $dt rc=$? $(grep -E '^\[5_1_solver\]' "$W/geohawk_${PLAT}_${dt}.log")"
done

# ---- 3. gprMax 4.0.0 under nsys: random 1600 levels in fp32, 800 in fp64 (constant-memory limit)
for pm in "single 1600" "double 800"; do
  set -- $pm
  tag="gprmax_${PLAT}_${1}_random$2"
  d="$W/$tag"; mkdir -p "$d/cache"
  ( unset PYTHONPATH CPATH
    export PATH=$CUDA_GPRMAX/bin:$GCC_BIN:$PATH CUDA_ROOT=$CUDA_GPRMAX PYCUDA_CACHE_DIR="$d/cache" TMPDIR="$d/cache"
    "$NSYS" profile --stats=true -t cuda -f true -o "$d/nsys" $GPRMAX_PY "$PR/5_1_gprmax_bench.py" --reps 1 \
        --precision $1 --n 512 --medium random --levels $2 --outdir "$d/out" ) > "$W/$tag.log" 2>&1
  echo "gprmax $1 $2 rc=$? $(grep -E '^Time taken|^medium ' "$W/$tag.log" | tr '\n' ' ')"
  rm -f "$d"/out/geo*.h5 "$d"/nsys.sqlite
done

(cd "$W" && md5sum *.json *.log) > "$W/MD5SUMS"
echo "CG2026_5_1_DONE $PLAT $(date -Is)" | tee "$W/DONE"
