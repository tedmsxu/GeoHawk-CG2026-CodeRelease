#!/bin/bash
# CG2026 Section 5.3 (multi-GPU and multi-node scaling), one job per (FLEET, NGPU), submitted by 5_3_scaling.ipynb.
# Both tests at spatial order 2 in fp32 and fp64: strong (640^3 interior in total) and weak (640^3 interior per GPU),
# 400 steps, cpml_type3, vacuum, the dense Gaussian source footprint, 13 fingerprint receivers.
# Two GPUs per node:  NGPU 1: -N1 -n1 | 2: -N1 -n2 | 3: -N2 -n3 | 4: -N2 -n4 | 6: -N3 -n6
# Topology: DEVITO_TOPOLOGY=x for NGPU 2/3 -> (2,1,1)/(3,1,1); xy for NGPU 6 -> (3,2,1); NGPU 4 = Devito's default.
# A 3- or 6-GPU job must split a CPML-carrying axis into more than two pieces (exit 86 otherwise).
# Every node must carry the GPU model GPU_MODEL (exit 85 otherwise).
# Port of the legacy o125_fig10.sbatch (Figures 14 and 15 of the paper) to the split library.
# Example (from paper_runs/):
#   sbatch -p gpu -N 3 -n 6 --gres=gpu:2 --export=ALL,FLEET=a100,NGPU=6,GPU_MODEL=A100,RESULTS=... cluster/5_3_scaling.sbatch
# Site values come from SITE_ENV (default cluster/site_curnagl.env): ENV, NVHPC, SRUN, NVLOCALRC.
#SBATCH -c 8 --exclusive --mem 0 -t 06:00:00 -J cg2026_5_3
#SBATCH -A jirving_glacier_gpr
set -u
unset MPLBACKEND    # a Jupyter driver exports its inline backend; plain scripts need the default
: "${FLEET:?set FLEET, a100 or rtx}"
: "${NGPU:?set NGPU, 1 2 3 4 or 6}"
: "${GPU_MODEL:?set GPU_MODEL, for example A100 or Quadro RTX 8000}"
: "${RESULTS:?set RESULTS, the folder for the results of this job}"
PR=${PAPER_RUNS:-$SLURM_SUBMIT_DIR}       # paper_runs/ of the package: submit from there (the notebooks do)
[ -f "$PR/paper_hardware.py" ] || { echo "REFUSE: submit from paper_runs/ or set PAPER_RUNS"; exit 80; }
SITE_ENV=${SITE_ENV:-$PR/cluster/site_curnagl.env}
OUT=$RESULTS/${FLEET}_${NGPU}gpu_${SLURM_JOB_ID}
mkdir -p "$OUT"
cp "$PR/5_3_run_solver.py" "$OUT/"
md5sum "$OUT/5_3_run_solver.py" "$PR/cluster/5_3_scaling.sbatch"
source "$SITE_ENV"
source "$PR/cluster/common_gpu.sh"
echo "=== job $SLURM_JOB_ID fleet=$FLEET ngpu=$NGPU nodes=$SLURM_JOB_NODELIST out=$OUT"
CARDS=$(srun --ntasks-per-node=1 nvidia-smi --query-gpu=name --format=csv,noheader)
echo "$CARDS"
echo "$CARDS" | while IFS= read -r c; do case "$c" in *"$GPU_MODEL"*) ;; *) echo "REFUSE: card '$c' is not a '$GPU_MODEL'"; exit 85;; esac; done || exit 85
case $NGPU in 1) TOPO="" ;; 2|3) TOPO=x ;; 4) TOPO="" ;; 6) TOPO=xy ;; *) echo "REFUSE: NGPU $NGPU"; exit 81;; esac
case $NGPU in 1) WSHAPE=640,640,640 ;; 2) WSHAPE=1280,640,640 ;; 3) WSHAPE=1920,640,640 ;;
              4) WSHAPE=1280,1280,640 ;; 6) WSHAPE=1920,1280,640 ;; esac
run() {   # tag, extra args...
  local tag=$1; shift
  if [ "$NGPU" = 1 ]; then
    DEVITO_MPI=0 srun -n 1 "$ENVPY" "$OUT/5_3_run_solver.py" --pde cpml_type3 --nt 400 --fingerprint --out-dir "$OUT" --tag $tag "$@"
  else
    if [ -n "$TOPO" ]; then export DEVITO_TOPOLOGY=$TOPO; else unset DEVITO_TOPOLOGY; fi
    DEVITO_MPI=1 $SRUN -n $NGPU "$ENVPY" "$OUT/5_3_run_solver.py" --pde cpml_type3 --nt 400 --fingerprint --out-dir "$OUT" --tag $tag "$@"
  fi
  local rc=$?; echo "rc=$rc"; [ $rc -eq 0 ] || FAILS=$((FAILS + 1))
}
FAILS=0
for dt in float32 float64; do
  run ${FLEET}_strong_${NGPU}gpu --n 640 --order 2 --dtype $dt
  [ "$NGPU" = 1 ] || run ${FLEET}_weak640_${NGPU}gpu --shape $WSHAPE --order 2 --dtype $dt
done
for f in "$OUT"/*.json; do
  python3 - "$f" "$NGPU" <<'PY' || { echo "STOP: topology gate failed for $f"; exit 86; }
import json, sys
d = json.load(open(sys.argv[1])); n = int(sys.argv[2]); t = d["mpi_topology"]
print(f"  {sys.argv[1].split('/')[-1]}: topology {t}, op {d['op_time_s']} s, {d['own_Gpts_s']:.3f} Gpts/s")
sys.exit(0 if (n not in (3, 6) or max(t) > 2) else 1)
PY
done
(cd "$OUT" && md5sum *.json *.npy 2>/dev/null) > "$OUT/MD5SUMS"
[ "$FAILS" = 0 ] || { echo "STOP: $FAILS run(s) failed"; exit 87; }
echo "CG2026_5_3_DONE $FLEET $NGPU $(date -Is)"
