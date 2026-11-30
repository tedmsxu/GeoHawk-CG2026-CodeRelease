#!/bin/bash
# Execute one CG2026 reproduction notebook on the curnagl cluster (UNIL), as a worked example of a site.
# The notebook source is paper_runs/<name>.py (Jupytext percent); paper_runs/make_notebook.py runs it
# cell by cell in a Jupyter kernel and writes the executed paper_runs/<name>.ipynb with its figures.
# Resources are chosen on the command line, to match the notebook's REQUIREMENTS, e.g.
#   cd paper_runs && sbatch -p gpu --gres=gpu:1 -c 8 --mem 64G --export=ALL,NB=4_5_flat_reflector_rtm cluster/run_notebook_curnagl.sbatch
# Site values: SITE_ENV (default cluster/site_curnagl.env, the curnagl example). GeoHawk must be installed in the
# site's environment as the package README describes, together with nbformat, nbclient and ipykernel.
#SBATCH -N 1 -t 12:00:00 -J cg2026_nb
#SBATCH -A jirving_glacier_gpr
#SBATCH -o cg2026_nb_%x_%j.out
set -uo pipefail
: "${NB:?set NB=<notebook name without .py>}"
PR=${PAPER_RUNS:-$SLURM_SUBMIT_DIR}       # paper_runs/ of the package: submit from there (the notebooks do)
[ -f "$PR/paper_hardware.py" ] || { echo "REFUSE: submit from paper_runs/ or set PAPER_RUNS"; exit 80; }
SITE_ENV=${SITE_ENV:-$PR/cluster/site_curnagl.env}
RUNDIR=$PR
nvidia-smi -L 2>/dev/null
source "$SITE_ENV" >/dev/null 2>&1
source "$PR/cluster/common_gpu.sh"
echo "=== job ${SLURM_JOB_ID:-local} node $(hostname) $(date -Is) NB=$NB GeoHawk $("$ENVPY" -c 'import importlib.metadata as m; print(m.version("geohawk-core"))' 2>/dev/null)"
export JUPYTER_PLATFORM_DIRS=1 JUPYTER_RUNTIME_DIR="${TMPDIR:-/tmp}/jupyter_rt_${SLURM_JOB_ID:-$$}"
cd "$RUNDIR"
md5sum "$NB.py" paper_hardware.py
/usr/bin/time -v "$ENVPY" "$RUNDIR/make_notebook.py" "$RUNDIR/$NB.py"
rc=$?
echo "rc=$rc"
md5sum "$NB.ipynb" out/"$NB"/* 2>/dev/null
echo "CG2026_NB_DONE $NB $(date -Is)"
exit $rc
