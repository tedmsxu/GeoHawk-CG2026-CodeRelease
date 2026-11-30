#!/bin/bash
# CG2026 Section 5.2 (gprMax comparison), one GPU per job, submitted by the notebook 5_2_gprmax_comparison.ipynb.
#   MODE=material  Figure 12: N=400; gprMax with M = 1, 2, 16, 256, 1600 permittivity levels (smooth and random media;
#               M=1 is vacuum read through the same geometry-file path), GeoHawk vacuum arrays and M=1600 smooth/
#               random plus a smooth model with 1e6 requested levels; two runs of each.
#   MODE=size      Figure 13: N = 200..800 (step 100), M = 1600, smooth and random, gprMax and GeoHawk, two cold runs
#               each in mirrored order.
#   MODE=smoke     N=60 only, one run of each arm (pipeline check).
# GPU_MODEL is the model the job must run on (substring of nvidia-smi's name); the job refuses any other card.
# Port of the legacy material_cost.sbatch / hetero_size_sweep.sbatch (same one() timing and memory sampling).
# Site values come from SITE_ENV (default cluster/site_curnagl.env): ENV, NVHPC, GPRMAX_PY, CUDA_GPRMAX, GCC_BIN.
#SBATCH --gres=gpu:1 -N 1 -c 8 --mem 160G -J cg2026_5_2
#SBATCH -A jirving_glacier_gpr
set -u
unset MPLBACKEND    # a Jupyter driver exports its inline backend; plain scripts need the default
: "${MODE:?set MODE=material|size|smoke}"
: "${GPU_MODEL:?set GPU_MODEL, for example Quadro RTX 8000 or A100 or H100}"
: "${RESULTS:?set RESULTS, the folder for the results of this job}"
PR=${PAPER_RUNS:-$SLURM_SUBMIT_DIR}       # paper_runs/ of the package: submit from there (the notebooks do)
[ -f "$PR/paper_hardware.py" ] || { echo "REFUSE: submit from paper_runs/ or set PAPER_RUNS"; exit 80; }
SITE_ENV=${SITE_ENV:-$PR/cluster/site_curnagl.env}
source "$SITE_ENV" >/dev/null 2>&1
W=$RESULTS/job_${SLURM_JOB_ID}
mkdir -p "$W/runs"
cd "$W"
NOMPI="env -u SLURM_PROCID -u PMI_RANK -u OMPI_COMM_WORLD_RANK -u OMPI_COMM_WORLD_SIZE"
echo "=== job $SLURM_JOB_ID node $(hostname) $(date -Is) MODE=$MODE GPU_MODEL=$GPU_MODEL"
nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$CARD" in *"$GPU_MODEL"*) ;; *) echo "REFUSE: card '$CARD' is not a '$GPU_MODEL'"; exit 85;; esac
cp "$PR/5_2_bench_geohawk.py" "$PR/5_2_bench_gprmax.py" "$PR/5_2_material_model.py" "$W/"
md5sum "$W"/5_2_*.py "$PR/cluster/5_2_gprmax_comparison.sbatch"

descendants() { local p; for p in $(pgrep -P "$1"); do echo "$p"; descendants "$p"; done; }
sample_device() {   # $1 = arm pid, $2 = csv; each row prefixed 1 if its pid is the arm or a descendant
  local pid="$1" out="$2" kids row rp
  : > "$out"
  while kill -0 "$pid" 2>/dev/null; do
    kids=" $pid $(descendants "$pid" | tr '\n' ' ') "
    while IFS= read -r row; do
      [ -z "$row" ] && continue
      rp=${row%%,*}
      case "$kids" in *" $rp "*) echo "1, $row";; *) echo "0, $row";; esac
    done < <(nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid --format=csv,noheader,nounits 2>/dev/null) >> "$out"
    sleep 0.5
  done
}

CSV=$W/summary.csv
echo "job,node,card,run,code,medium,levels,N,rep,rc,wall_s,loop_s,peak_MiB_mine,status" > "$CSV"
RUN_I=0
one() {   # code medium levels N rep
  local code=$1 med=$2 lev=$3 n=$4 rep=$5
  RUN_I=$((RUN_I + 1))
  local tag; tag="r$(printf %02d $RUN_I)_${code}_${med}${lev}_N${n}_rep${rep}"
  local d="$W/runs/$tag"; mkdir -p "$d/cache"
  local L="$d/run.log" s e rc pid spid
  echo "=== $tag  $(date -Is)"
  s=$(date +%s.%N)
  if [ "$code" = gprmax ]; then
    ( unset PYTHONPATH CPATH
      export PATH=$CUDA_GPRMAX/bin:$GCC_BIN:$PATH CUDA_ROOT=$CUDA_GPRMAX PYCUDA_CACHE_DIR="$d/cache" TMPDIR="$d/cache"
      # GPRMAX_PY unquoted on purpose: it may be a command such as "env -u PYTHONPATH <python>"
      cd "$d" && exec $GPRMAX_PY "$W/5_2_bench_gprmax.py" --precision single --reps 1 \
           --n "$n" --medium "$med" --levels "$lev" --outdir "$d/out" ) > "$L" 2>&1 &
  else
    ( source "$SITE_ENV"
      source "$PR/cluster/common_gpu.sh"
      export TMPDIR="$d/cache" DEVITO_LOGGING=PERF
      cd "$d" && exec $NOMPI "$ENVPY" "$W/5_2_bench_geohawk.py" --dtype float32 --reps 1 --n "$n" \
           --medium "$med" --levels "$lev" ) > "$L" 2>&1 &
  fi
  pid=$!
  sample_device "$pid" "$d/devmem.csv" & spid=$!
  wait "$pid"; rc=$?; wait "$spid" 2>/dev/null
  e=$(date +%s.%N)
  local wall k mem status=ok
  wall=$(python3 -c "print(f'{$e-$s:.2f}')")
  if [ "$code" = gprmax ]; then
    grep -qE "Domain size: .*\\($((n + 20)) x $((n + 20)) x $((n + 20)) =" "$L" || { echo "  WARNING: gprMax did not run the requested (N+20)^3 grid"; status=WRONG_GRID; }
    k=$(grep -E '^Time taken' "$L" | tail -1 | python3 -c "import re,sys; t=sys.stdin.read(); m=re.search(r'(?:(\d+) minutes? and )?([0-9.]+) seconds',t); print(f'{int(m.group(1) or 0)*60+float(m.group(2)):.4f}' if m else '')")
  else
    k=$(grep -oE 'operator_wo_setup=[0-9.]+' "$L" | tail -1 | cut -d= -f2)
    grep -q "$ENV/.*GeoHawk/containers.py" "$L" || { echo "  WARNING: GeoHawk not imported from the installed package in $ENV"; status=WRONG_TREE; }
  fi
  mem=$(awk -F', ' 'BEGIN{m=0} {v=$3+0; if ($1=="1" && v>m) m=v} END{printf "%d", m}' "$d/devmem.csv")
  if [ "$rc" != 0 ] || [ -z "${k:-}" ]; then
    status=FAILED
    grep -qE "Too many materials|too much global constant data" "$L" && status=TOO_MANY_MATERIALS
    grep -qiE 'out of memory|OutOfMemory|cudaErrorMemoryAllocation|MemoryError' "$L" && status=OOM
  fi
  echo "$SLURM_JOB_ID,$(hostname),\"$CARD\",$tag,$code,$med,$lev,$n,$rep,$rc,$wall,${k:-NA},$mem,$status" >> "$CSV"
  echo "  rc=$rc status=$status wall=${wall}s loop=${k:-NA}s peak_MiB=$mem"
  if [ "$code" = gprmax ]; then   # the model .h5 copies are large: md5 them, then delete them
    (cd "$W" && md5sum runs/$tag/out/geo*.h5 2>/dev/null) >> "$W/GEO_MD5SUMS" || true
    rm -f "$d"/out/geo*.h5
  fi
  rm -rf "$d/cache"
}

case $MODE in
  smoke)
    one gprmax smooth 16 60 1; one geohawk smooth 16 60 1; one geohawk vac_array 1 60 1 ;;   # N=60: the receiver 1 m from the centre must lie inside the model
  material)
    for rep in 1 2; do
      for ml in "smooth 1" "smooth 2" "random 2" "smooth 16" "random 16" "smooth 256" "random 256" "smooth 1600" "random 1600"; do
        set -- $ml; one gprmax $1 $2 400 $rep
      done
      for ml in "vac_array 1" "smooth 1600" "random 1600" "smooth 1000000"; do
        set -- $ml; one geohawk $1 $2 400 $rep
      done
    done ;;
  size)
    for rep in 1 2; do
      for n in 200 300 400 500 600 700 800; do
        for med in smooth random; do
          if [ $rep = 1 ]; then one gprmax $med 1600 $n $rep; one geohawk $med 1600 $n $rep
          else                  one geohawk $med 1600 $n $rep; one gprmax $med 1600 $n $rep; fi
        done
      done
    done ;;
  *) echo "REFUSE: unknown MODE $MODE"; exit 81 ;;
esac
(cd "$W" && md5sum summary.csv runs/*/run.log runs/*/devmem.csv 2>/dev/null) > "$W/MD5SUMS"
echo "CG2026_5_2_DONE $MODE $(date -Is)"
