# %% [markdown]
# # Section 5.2: comparison with hand-written gprMax (Figures 11 and 12)
#
# In saved outputs, material-count and grid-size comparisons correspond to Figures 11 and 12, respectively.
#
# **Reproduces:** Section 5.2 of Xu, Irving & Holliger (CG2026), Figures 11 and 12. GeoHawk and gprMax 4.0.0 run
# the same order-2, fp32 scene (0.05 m cells, a 10-cell absorbing layer on every face, 313 steps, a 100 MHz
# Blackman-Harris dipole) on one GPU, and their time-stepping loops are compared. Figure 11: an interior grid
# of 400^3 cells with M = 1, 2, 16, 256 and 1600 permittivity values between 3 and 12, arranged as a smooth
# random medium or independently in each cell. Figure 12: M = 1600 and interior grids from 200^3 to 800^3.
#
# **Paper values:** at M <= 16 the two solvers take comparable time; at M = 1600 GeoHawk is about 8-30 times as
# fast across the three GPUs (Figure 11); across 200^3-800^3 it is 8-10 times as fast on the RTX 8000, 20-33
# times on the A100 and 14-24 times on the H100 (Figure 12); at 800^3 it uses about 22% less peak GPU memory;
# GeoHawk's loop time varies by less than 1% between vacuum, both 1600-value media and a smooth medium with
# about one million values. The CHECK cell compares every ratio with the paper's value (tolerance 15%).
#
# **Hardware:** timing results belong to a GPU model, so each measurement job runs on exactly one of the paper's
# GPUs and refuses any other card: one NVIDIA Quadro RTX 8000, one NVIDIA A100 (PCIe, 40 GB) and one NVIDIA H100,
# each a whole SLURM job with 8 cores and 160 GB of host memory. This notebook itself is the driver: it runs on a
# machine where SLURM's `sbatch` and `sacct` work, submits six jobs (three GPUs x two figures) with
# `cluster/5_2_gprmax_comparison.sbatch`, waits for them and draws the figures. gprMax 4.0.0 with pycuda must be
# installed in its own environment (`CG2026_GPRMAX_PY`); GeoHawk runs from the environment the package README
# installs (site settings in `cluster/site_curnagl.env`).
#
# **Three ways to run it** (environment variable `CG2026_5_2_RUN`):
# * `new` (default): submit six new jobs and keep their job list in `CG2026_SCRATCH/5_2/jobs.json`;
# * `resume`: wait for the jobs listed in that file (after an interrupted `new` run on the same cluster);
# * `shipped`: submit nothing and redraw both figures from the paper's timings shipped in
#   `out/5_2_gprmax_comparison/summary_*.csv` (curnagl jobs listed in `jobs_paper_run.json`); needs no GPU.
#
# **Runtime:** about 3 hours of GPU time per GPU for Figure 12 and 1 hour for Figure 11, plus queueing.
#
# **Site:** the values in the second code cell (partitions, account, paths) are those of the curnagl cluster at
# the University of Lausanne; change them for another cluster.

# %%
from paper_hardware import require_hardware

import os

RUN = os.environ.get("CG2026_5_2_RUN", "new")
assert RUN in ("new", "resume", "shipped"), f"CG2026_5_2_RUN={RUN!r}: choose new, resume or shipped"
REQUIREMENTS = {} if RUN == "shipped" else {"programs": ["sbatch", "sacct"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Site settings and the jobs

# %%
import csv
import json
import os
import pathlib
import subprocess
import time

OUT = pathlib.Path("out") / "5_2_gprmax_comparison"
OUT.mkdir(parents=True, exist_ok=True)
HERE = pathlib.Path.cwd()                       # paper_runs/ of the pinned GeoHawk repository
SCRATCH = pathlib.Path(os.environ.get("CG2026_SCRATCH", "/scratch/" + os.environ.get("USER", "me") + "/cg2026_repro")) / "5_2"
ACCOUNT = os.environ.get("CG2026_ACCOUNT", "jirving_glacier_gpr")
GPRMAX_PY = os.environ.get("CG2026_GPRMAX_PY", "")       # the gprMax 4.0.0 interpreter (needed for new runs)
GPUS = [  # key, label, nvidia-smi model substring, SLURM partition
    ("rtx", "RTX 8000", "Quadro RTX 8000", "gpu-rtx"),
    ("a100", "A100", "A100", "gpu"),
    ("h100", "H100", "H100", "gpu-h100"),
]
MODES = {"material": "05:00:00", "size": "12:00:00"}   # Figure 11 (number of materials), Figure 12 (model size)
JOBS = SCRATCH / "jobs.json"                            # the jobs of THIS run (never the shipped record)
PAPER_JOBS = OUT / "jobs_paper_run.json"                # the jobs behind the shipped summary_*.csv


def submit(key, model, part, mode, limit):
    res = SCRATCH / mode / key
    res.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "SBATCH_", "JPY_", "PYDEVD")) and k not in ("MPLBACKEND",)}
    cmd = ["sbatch", "--parsable", "-p", part, "-A", ACCOUNT, "-t", limit,
           "-o", str(res / "slurm_%j.out"),
           f"--export=ALL,MODE={mode},GPU_MODEL={model},RESULTS={res},GPRMAX_PY={GPRMAX_PY}",
           str(HERE / "cluster" / "5_2_gprmax_comparison.sbatch")]
    jid = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout.strip().split(";")[0]
    return {"key": key, "mode": mode, "job": jid, "results": str(res / f"job_{jid}")}


if RUN == "shipped":
    jobs = json.loads(PAPER_JOBS.read_text())
    print("redrawing from the shipped timings of the paper's jobs", [(j["key"], j["mode"], j["job"]) for j in jobs])
elif RUN == "resume":
    assert JOBS.exists(), f"CG2026_5_2_RUN=resume, but there is no {JOBS} from an earlier new run"
    jobs = json.loads(JOBS.read_text())
    print("resuming", [(j["key"], j["mode"], j["job"]) for j in jobs])
else:
    assert GPRMAX_PY, "set CG2026_GPRMAX_PY to the python of your gprMax 4.0.0 environment"
    assert not JOBS.exists(), (f"{JOBS} lists the jobs of an earlier run: set CG2026_5_2_RUN=resume to wait for "
                               "them, or move the file away to start new jobs")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    jobs = [submit(k, model, part, mode, lim) for k, _, model, part in GPUS for mode, lim in MODES.items()]
    JOBS.write_text(json.dumps(jobs, indent=2))
    print("submitted", [(j["key"], j["mode"], j["job"]) for j in jobs])

# %% [markdown]
# ## 2. Wait for the jobs

# %%
def states():
    ids = ",".join(j["job"] for j in jobs)
    out = subprocess.run(["sacct", "-n", "-X", "-P", "-j", ids, "-o", "JobID,State"], capture_output=True,
                         text=True, check=True).stdout
    return dict(line.split("|")[:2] for line in out.strip().splitlines() if line)


if RUN == "shipped":
    print("shipped timings: no jobs to wait for")
else:
    while True:
        st = states()
        if st and all(s.split()[0] not in ("PENDING", "RUNNING", "REQUEUED", "CONFIGURING") for s in st.values()) \
                and len(st) == len(jobs):
            break
        time.sleep(300)
    print(st)
    bad = {j: s for j, s in st.items() if not s.startswith("COMPLETED")}
    assert not bad, f"jobs did not complete: {bad}"

# %% [markdown]
# ## 3. Collect the loop times
#
# gprMax's loop time is its own "Time taken" line (CUDA events); GeoHawk's is Devito's operator time without the
# one-off device setup. Peak GPU memory is sampled every 0.5 s from nvidia-smi for the run's own processes.

# %%
rows = []
for j in jobs:
    shipped = OUT / f"summary_{j['key']}_{j['mode']}.csv"
    f = shipped if RUN == "shipped" else pathlib.Path(j["results"]) / "summary.csv"
    rows += [dict(r, gpu=j["key"], mode=j["mode"]) for r in csv.DictReader(open(f))]
    if RUN != "shipped":
        shipped.write_text(f.read_text())     # a new run replaces the shipped timings
failed = [r["run"] for r in rows if r["status"] != "ok"]
assert not failed, f"runs that did not finish: {failed}"
T = {}
for r in rows:
    T.setdefault((r["gpu"], r["mode"], r["code"], r["medium"], int(r["levels"]), int(r["N"])), []).append(float(r["loop_s"]))
LABEL = {k: lab for k, lab, _, _ in GPUS}

# %% [markdown]
# ## 4. Figure 11: speedup versus the number of materials (N = 400, mean of two runs)
#
# For M < 1600 the GeoHawk time is its vacuum-array time: GeoHawk reads coefficient arrays the same way in
# every medium (checked below), so only gprMax depends on M.

# %%
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mean = lambda v: sum(v) / len(v)
MS = (1, 2, 16, 256, 1600)
COLORS = {"rtx": ("#CC79A7", "o"), "a100": ("#0072B2", "^"), "h100": ("#D55E00", "D")}
ratio_m = {}
for key in COLORS:
    gh_vac = mean(T[(key, "material", "geohawk", "vac_array", 1, 400)])
    for kind in ("smooth", "random"):
        for m in MS:
            gp = mean(T[(key, "material", "gprmax", "smooth" if m == 1 else kind, m, 400)])
            gh = mean(T[(key, "material", "geohawk", kind, m, 400)]) if m == 1600 else gh_vac
            ratio_m[(key, kind, m)] = gp / gh
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for key, (c, mk) in COLORS.items():
    for kind, ls in (("smooth", "-"), ("random", "--")):
        ax.plot(MS, [ratio_m[(key, kind, m)] for m in MS], ls + mk, color=c, ms=4, mfc="none" if kind == "smooth" else c,
                mew=1.1, lw=1.1, label=f"{LABEL[key]}, {kind}")
ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
ax.text(60, 0.92, "equal time", color="0.4", fontsize=6.5, ha="left", va="top")
ax.axvspan(1638, 6000, color="0.85", lw=0)
ax.text(3150, 2.4, "gprMax GPU\nlimit:\n>1638\nmaterials\nfail", fontsize=5.5, ha="center", va="center", color="0.25")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 6000); ax.set_ylim(0.5, 60)
ax.set_xticks(MS, labels=[str(m) for m in MS]); ax.set_xticks([], minor=True)
ax.set_yticks([1, 3, 10, 30], labels=["1", "3", "10", "30"]); ax.set_yticks([], minor=True)
ax.set_xlabel("Number of distinct materials $M$ ($N=400$)", fontsize=8)
ax.set_ylabel("Loop time ratio gprMax/GeoHawk", fontsize=8)
ax.tick_params(labelsize=7); ax.grid(alpha=0.25, which="major")
ax.legend(fontsize=5.8, frameon=False, loc="upper left", ncol=2, handlelength=2.6, columnspacing=0.8)
fig.tight_layout()
fig.savefig(OUT / "fig12_material_ratio.png", dpi=300)
plt.close(fig)
for key in COLORS:
    print(LABEL[key], {f"{k} M={m}": round(ratio_m[(key, k, m)], 2) for k in ("smooth", "random") for m in MS})

# %% [markdown]
# ## 5. Figure 12: speedup versus model size (M = 1600, the faster of two cold runs)

# %%
NS = (200, 300, 400, 500, 600, 700, 800)
ratio_n = {(key, med, n): min(T[(key, "size", "gprmax", med, 1600, n)]) / min(T[(key, "size", "geohawk", med, 1600, n)])
         for key in COLORS for med in ("smooth", "random") for n in NS}
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for key, (c, mk) in COLORS.items():
    for med, ls in (("smooth", "-"), ("random", "--")):
        ax.plot(NS, [ratio_n[(key, med, n)] for n in NS], ls + mk, color=c, ms=4.5,
                mfc="none" if med == "smooth" else c, mew=1.2, label=f"{LABEL[key]}, {med}")
ax.set_xscale("log")
ax.set_xticks(NS, labels=[str(v) for v in NS]); ax.set_xticks([], minor=True)
ax.set_ylim(0, 48)
ax.set_xlabel("Interior grid size $N$ (model $(N+20)^3$ cells)", fontsize=8)
ax.set_ylabel("Loop time ratio gprMax/GeoHawk", fontsize=8)
ax.tick_params(labelsize=7); ax.grid(alpha=0.25, which="both")
ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig13_size_ratio.png", dpi=300)
plt.close(fig)
for key in COLORS:
    print(LABEL[key], {f"{m} N={n}": round(ratio_n[(key, m, n)], 1) for m in ("smooth", "random") for n in NS})

# %% [markdown]
# ## 6. Peak GPU memory at 800^3 and GeoHawk's insensitivity to the medium

# %%
mem = {}
for r in rows:
    if r["mode"] == "size" and int(r["N"]) == 800:
        mem.setdefault((r["gpu"], r["code"]), []).append(int(r["peak_MiB_mine"]))
mem_saving = {key: 1 - max(mem[(key, "geohawk")]) / max(mem[(key, "gprmax")]) for key in COLORS}
print("GeoHawk peak memory saving at 800^3:", {LABEL[k]: f"{v:.1%}" for k, v in mem_saving.items()})
spread = {}
for key in COLORS:
    v = [mean(T[(key, "material", "geohawk", med, lev, 400)])
         for med, lev in (("vac_array", 1), ("smooth", 1600), ("random", 1600), ("smooth", 1000000))]
    spread[key] = (max(v) - min(v)) / min(v)
print("GeoHawk loop-time spread over vacuum / smooth 1600 / random 1600 / smooth 1e6:",
      {LABEL[k]: f"{v:.2%}" for k, v in spread.items()})
(OUT / "results.json").write_text(json.dumps({
    "fig12_speedup_vs_materials": {f"{LABEL[k]}|{kind}|{m}": v for (k, kind, m), v in ratio_m.items()},
    "fig13_speedup_vs_size": {f"{LABEL[k]}|{med}|{n}": v for (k, med, n), v in ratio_n.items()},
    "memory_saving_800": {LABEL[k]: v for k, v in mem_saving.items()},
    "geohawk_spread_400": {LABEL[k]: v for k, v in spread.items()},
    "source": RUN, "jobs": jobs}, indent=2))

# %% [markdown]
# ## 7. Check against the paper
#
# The paper's values (the plotted ratios of Figures 11 and 12) are listed below. Each ratio must agree within
# 15% (timings of shared cluster nodes vary from run to run); the memory saving must be 22% +- 3 points; the
# GeoHawk spread must stay below 1%, as stated in the text.

# %%
PAPER_FIG12 = {("rtx", "smooth"): (0.953, 0.953, 0.959, 2.464, 8.494), ("rtx", "random"): (0.953, 0.953, 0.966, 3.871, 9.376),
           ("a100", "smooth"): (0.873, 0.871, 0.934, 6.719, 27.21), ("a100", "random"): (0.873, 0.872, 1.25, 11.93, 30.499),
           ("h100", "smooth"): (0.755, 0.756, 0.765, 5.133, 19.26), ("h100", "random"): (0.755, 0.756, 0.981, 9.042, 22.067)}
PAPER_FIG13 = {("rtx", "smooth"): (8.521, 9.092, 8.495, 8.555, 8.929, 8.948, 9.114),
           ("rtx", "random"): (9.424, 10.047, 9.376, 9.449, 9.876, 9.873, 10.069),
           ("a100", "smooth"): (19.879, 25.108, 27.387, 28.418, 29.452, 28.819, 26.7),
           ("a100", "random"): (21.877, 27.826, 30.629, 31.708, 32.854, 32.149, 29.76),
           ("h100", "smooth"): (14.487, 17.978, 19.258, 20.095, 20.662, 20.948, 20.728),
           ("h100", "random"): (16.214, 20.5, 22.052, 23.012, 23.644, 23.963, 23.694)}
TOL = 0.15
bad = []
for (key, kind), vals in PAPER_FIG12.items():
    for m, p in zip(MS, vals):
        v = ratio_m[(key, kind, m)]
        ok = abs(v / p - 1) <= TOL
        bad += [] if ok else [f"Fig. 11 {LABEL[key]} {kind} M={m}"]
        print(f"CHECK Fig. 11 {LABEL[key]:8s} {kind:6s} M={m:4d}: {v:6.2f}  (paper {p:6.2f}) {'ok' if ok else 'OFF'}")
for (key, med), vals in PAPER_FIG13.items():
    for n, p in zip(NS, vals):
        v = ratio_n[(key, med, n)]
        ok = abs(v / p - 1) <= TOL
        bad += [] if ok else [f"Fig. 12 {LABEL[key]} {med} N={n}"]
        print(f"CHECK Fig. 12 {LABEL[key]:8s} {med:6s} N={n}: {v:6.2f}  (paper {p:6.2f}) {'ok' if ok else 'OFF'}")
for key, v in mem_saving.items():
    ok = abs(v - 0.22) <= 0.03
    bad += [] if ok else [f"memory {LABEL[key]}"]
    print(f"CHECK memory saving at 800^3 {LABEL[key]:8s}: {v:.1%}  (paper about 22%) {'ok' if ok else 'OFF'}")
for key, v in spread.items():
    ok = v < 0.01
    bad += [] if ok else [f"spread {LABEL[key]}"]
    print(f"CHECK GeoHawk loop-time spread {LABEL[key]:8s}: {v:.2%}  (paper < 1%) {'ok' if ok else 'OFF'}")
assert not bad, f"{len(bad)} values differ from the paper: {bad}"
print("CHECK OK")
