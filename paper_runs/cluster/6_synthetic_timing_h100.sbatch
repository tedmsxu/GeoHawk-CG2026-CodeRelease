#!/bin/bash
# Timing of the Section 6 migration on an EXCLUSIVE H100 node (user ruling 2026-10-29: the manuscript
# quotes the migration OPERATOR time). The selected configuration (order 22, Gaussian 0.25 m, taper 0.3) is run
# twice back to back in this job, as two processes sharing one fresh Devito compile cache: run1 compiles (cold
# cache), run2 reuses the compiled operator (warm cache). Each prints a TIMING line (6_synthetic_timing.py).
#   sbatch -p gpu-h100 --exclusive --gres=gpu:1 cluster/6_synthetic_timing_h100.sbatch      (from paper_runs/)
#SBATCH -N 1 -c 8 --mem 96G -t 02:00:00 -J cg2026_6_timing
#SBATCH -A jirving_glacier_gpr
#SBATCH -o cg2026_6_timing_%j.out
set -uo pipefail
PR=${PAPER_RUNS:-$SLURM_SUBMIT_DIR}       # paper_runs/ of the package: submit from there (the notebooks do)
[ -f "$PR/paper_hardware.py" ] || { echo "REFUSE: submit from paper_runs/ or set PAPER_RUNS"; exit 80; }
SITE_ENV=${SITE_ENV:-$PR/cluster/site_curnagl.env}
RUNDIR=$PR
export CG2026_DATA_DIR=${CG2026_DATA_DIR:-$PR/cavity_gpr_data}   # the Zenodo dataset (see paper_runs/README.md)
echo "=== job ${SLURM_JOB_ID:-local} node $(hostname) $(date -Is) exclusive=$(scontrol show job ${SLURM_JOB_ID:-0} 2>/dev/null | grep -o 'OverSubscribe=[A-Z]*')"
nvidia-smi -L
squeue -w "$(hostname)" -h -o '%i %u %T' 2>/dev/null
source "$SITE_ENV" >/dev/null 2>&1
source "$PR/cluster/common_gpu.sh"
export PYTHONPATH="$RUNDIR"              # the notebook helpers (6_synthetic_common.py) only; GeoHawk is installed
CACHE=$CG2026_SCRATCH/jitcache_${SLURM_JOB_ID:-local}
mkdir -p "$CACHE"
export TMPDIR="$CACHE"                      # Devito keeps its compiled operators under TMPDIR: shared by both runs
cd "$RUNDIR"
md5sum 6_synthetic_timing.py 6_synthetic_common.py
for run in run1_cold run2_warm; do
  echo "=== $run $(date -Is)  cache files before: $(find "$CACHE" -name '*.so' 2>/dev/null | wc -l)"
  /usr/bin/time -f "  $run process wall %e s, max RSS %M kB" "$ENVPY" 6_synthetic_timing.py --tag $run 2>&1 \
    | grep -E 'TIMING|Operator .* ran in|process wall|Error|Traceback'
done
echo "CG2026_6_TIMING_DONE $(date -Is)"
