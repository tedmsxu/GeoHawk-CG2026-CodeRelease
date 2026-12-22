# %% [markdown]
# # Section 5.3: multi-GPU and multi-node scaling (Figures 13 and 14)
#
# **Reproduces:** Section 5.3 of Xu, Irving & Holliger (CG2026), Figures 13 and 14 (weak and strong scaling, respectively).
# The Maxwell-CPML propagator runs at spatial order 2 in fp32 and fp64 for 400 steps on a vacuum cube with a
# 10-cell CPML on every face, decomposed over 1, 2, 3, 4 and 6 GPUs with MPI (two GPUs per node). Weak scaling:
# a 640^3 interior tile per GPU. Strong scaling: a fixed 640^3 interior. Throughput counts grid cells (CPML
# included, halos excluded) advanced per second; parallel efficiency is E_N = P_N / (N P_1).
#
# **Paper values:** six-GPU weak-scaling efficiency 73% (fp32) and 74% (fp64) on A100 GPUs, 85% in both precisions
# on RTX 8000 GPUs; six-GPU strong-scaling efficiency on A100 GPUs 51% (fp32) and 62% (fp64), speedups about 3.1
# and 3.7 over one GPU. The CHECK cell compares every throughput with the paper's (tolerance 15%) and each quoted
# six-GPU efficiency (tolerance 5 percentage points).
#
# **Hardware:** timing results belong to a GPU model and an interconnect, so the jobs run on exactly the paper's
# machines and refuse others: three nodes with two NVIDIA A100 (PCIe, 40 GB) each, connected by InfiniBand, and
# three nodes with two NVIDIA Quadro RTX 8000 each (TCP); whole nodes (`--exclusive`, all host memory: every rank
# builds the global material arrays, about 50 GB per weak-scaling rank), CUDA-aware MPI launched by `srun`.
# This script is the driver: it runs where SLURM's `sbatch` and `sacct` work, submits ten jobs (two fleets x
# five GPU counts) with `cluster/5_3_scaling.sbatch`, waits and draws the figures.
#
# **Runtime:** 5-30 minutes per job, plus queueing for whole multi-GPU nodes.
#
# **Site:** the values in the site settings (partitions, account, paths) are those of the curnagl cluster at
# the University of Lausanne; change them for another cluster.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"programs": ["sbatch", "sacct"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Site settings and the jobs

# %%
import json
import os
import pathlib
import subprocess
import time

OUT = pathlib.Path("out") / "5_3_scaling"
OUT.mkdir(parents=True, exist_ok=True)
HERE = pathlib.Path.cwd()
SCRATCH = pathlib.Path(os.environ.get("CG2026_SCRATCH", "/scratch/" + os.environ.get("USER", "me") + "/cg2026_repro")) / "5_3"
ACCOUNT = os.environ.get("CG2026_ACCOUNT", "jirving_glacier_gpr")
FLEETS = {"a100": ("A100", "gpu"), "rtx": ("Quadro RTX 8000", "gpu-rtx")}   # model substring, SLURM partition
NGPU = (1, 2, 3, 4, 6)
LAYOUT = {1: (1, 1), 2: (1, 2), 3: (2, 3), 4: (2, 4), 6: (3, 6)}          # nodes, ranks (two GPUs per node)
JOBS = SCRATCH / "jobs.json"            # the jobs of this run; a re-run of the notebook waits for them


def submit(fleet, n):
    model, part = FLEETS[fleet]
    nodes, ranks = LAYOUT[n]
    res = SCRATCH / fleet
    res.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "SBATCH_", "JPY_", "PYDEVD")) and k not in ("MPLBACKEND",)}
    cmd = ["sbatch", "--parsable", "-p", part, "-A", ACCOUNT, "-N", str(nodes), "-n", str(ranks),
           f"--gres=gpu:{min(2, ranks)}", "-o", str(res / "slurm_%j.out"),
           f"--export=ALL,FLEET={fleet},NGPU={n},GPU_MODEL={model},RESULTS={res}",
           str(HERE / "cluster" / "5_3_scaling.sbatch")]
    jid = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout.strip().split(";")[0]
    return {"fleet": fleet, "ngpu": n, "job": jid, "results": str(res / f"{fleet}_{n}gpu_{jid}")}


SCRATCH.mkdir(parents=True, exist_ok=True)
if JOBS.exists():
    jobs = json.loads(JOBS.read_text())
    print("resuming", [(j["fleet"], j["ngpu"], j["job"]) for j in jobs])
else:
    jobs = [submit(f, n) for f in FLEETS for n in NGPU]
    JOBS.write_text(json.dumps(jobs, indent=2))
    print("submitted", [(j["fleet"], j["ngpu"], j["job"]) for j in jobs])

# %% [markdown]
# ## 2. Wait for the jobs

# %%
def states():
    ids = ",".join(j["job"] for j in jobs)
    out = subprocess.run(["sacct", "-n", "-X", "-P", "-j", ids, "-o", "JobID,State"], capture_output=True,
                         text=True, check=True).stdout
    return dict(line.split("|")[:2] for line in out.strip().splitlines() if line)


while True:
    st = states()
    if len(st) == len(jobs) and all(s.split()[0] not in ("PENDING", "RUNNING", "REQUEUED", "CONFIGURING")
                                    for s in st.values()):
        break
    time.sleep(300)
print(st)
bad = {j: s for j, s in st.items() if not s.startswith("COMPLETED")}
assert not bad, f"jobs did not complete: {bad}"

# %% [markdown]
# ## 3. Collect the throughputs

# %%
P = {}
for j in jobs:
    for f in sorted(pathlib.Path(j["results"]).glob("*_o2_*.json")):
        d = json.loads(f.read_text())
        name = f.name.replace("_cpml_type3_o2", "").replace(".json", "")
        P[name] = d["own_Gpts_s"]
        (OUT / f.name).write_text(json.dumps({k: d[k] for k in ("op_time_s", "own_Gpts_s", "mpi_topology")
                                              if k in d}, indent=2))
for k in sorted(P):
    print(f"{k:32s} {P[k]:7.3f} Gpts/s")

# %% [markdown]
# ## 4. Figures 13 and 14

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C32, C64 = "#0072B2", "#D55E00"
STYLE = [("a100", "A100 (InfiniBand)", 1.0, "-"), ("rtx", "RTX 8000 (TCP)", 0.55, "--")]
EFF = {}


def panel(test, marker, title, png):
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    for fleet, fname, alpha, ls in STYLE:
        for dt, color in (("float32", C32), ("float64", C64)):
            g = [(1, P[f"{fleet}_strong_1gpu_{dt}"])] + [(n, P[f"{fleet}_{test}_{n}gpu_{dt}"]) for n in NGPU[1:]]
            ns, xs = zip(*g)
            x0 = xs[0]
            ax.plot(ns, xs, marker=marker, ms=6.5, mfc="none", mew=1.5, color=color, ls=ls, alpha=alpha)
            ax.plot(ns, [x0 * n for n in ns], ls=":", lw=0.9, color=color, alpha=0.5 * alpha)
            for n, x in g:
                EFF[(test, fleet, dt, n)] = x / (x0 * n)
            ax.annotate(f"{EFF[(test, fleet, dt, 6)] * 100:.0f}%", (6, xs[-1]), textcoords="offset points",
                        xytext=(5, -3), fontsize=8, color=color, alpha=max(alpha, 0.8))
    ax.set_xlabel("GPUs (2 per node)"); ax.set_ylabel("throughput (Gpts/s)")
    ax.set_xticks(list(NGPU)); ax.set_xlim(0.7, 6.8); ax.set_title(title, fontsize=10.5)
    ax.legend(handles=[Line2D([], [], color=C32, ls="-", label="fp32, A100 (InfiniBand)"),
                       Line2D([], [], color=C64, ls="-", label="fp64, A100 (InfiniBand)"),
                       Line2D([], [], color=C32, ls="--", alpha=0.55, label="fp32, RTX 8000 (TCP)"),
                       Line2D([], [], color=C64, ls="--", alpha=0.55, label="fp64, RTX 8000 (TCP)"),
                       Line2D([], [], color="0.4", ls=":", label="ideal linear")],
              loc="upper left", fontsize=8, labelspacing=0.35)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / png, dpi=200)
    plt.close(fig)


panel("weak640", "s", "weak scaling ($640^3$ per GPU)", "fig14_weak.png")
panel("strong", "o", "strong scaling (fixed $640^3$ interior)", "fig15_strong.png")
(OUT / "results.json").write_text(json.dumps({"throughput_Gpts_s": P,
                                              "efficiency": {"|".join(map(str, k)): v for k, v in EFF.items()},
                                              "jobs": jobs}, indent=2))

# %% [markdown]
# ## 5. Check against the paper
#
# The paper's throughputs (Gpts/s) of Figures 13 and 14 are listed below. Every throughput must agree within 15%
# (shared interconnects and nodes vary from run to run) and each six-GPU efficiency quoted in the text within
# 5 percentage points.

# %%
PAPER = {"a100_strong_1gpu_float32": 8.66, "a100_strong_1gpu_float64": 4.258, "a100_strong_2gpu_float32": 14.858,
         "a100_strong_2gpu_float64": 7.511, "a100_strong_3gpu_float32": 19.039, "a100_strong_3gpu_float64": 9.488,
         "a100_strong_4gpu_float32": 22.115, "a100_strong_4gpu_float64": 12.806, "a100_strong_6gpu_float32": 26.315,
         "a100_strong_6gpu_float64": 15.818, "a100_weak640_2gpu_float32": 16.296, "a100_weak640_2gpu_float64": 7.917,
         "a100_weak640_3gpu_float32": 23.425, "a100_weak640_3gpu_float64": 10.765, "a100_weak640_4gpu_float32": 26.877,
         "a100_weak640_4gpu_float64": 13.069, "a100_weak640_6gpu_float32": 37.873, "a100_weak640_6gpu_float64": 19.007,
         "rtx_strong_1gpu_float32": 2.929, "rtx_strong_1gpu_float64": 1.515, "rtx_strong_2gpu_float32": 5.374,
         "rtx_strong_2gpu_float64": 2.742, "rtx_strong_3gpu_float32": 7.482, "rtx_strong_3gpu_float64": 3.784,
         "rtx_strong_4gpu_float32": 8.173, "rtx_strong_4gpu_float64": 4.709, "rtx_strong_6gpu_float32": 10.737,
         "rtx_strong_6gpu_float64": 6.107, "rtx_weak640_2gpu_float32": 5.453, "rtx_weak640_2gpu_float64": 2.816,
         "rtx_weak640_3gpu_float32": 8.062, "rtx_weak640_3gpu_float64": 4.164, "rtx_weak640_4gpu_float32": 10.186,
         "rtx_weak640_4gpu_float64": 5.204, "rtx_weak640_6gpu_float32": 15.016, "rtx_weak640_6gpu_float64": 7.722}
PAPER_EFF = {("weak640", "a100", "float32"): 0.73, ("weak640", "a100", "float64"): 0.74,
             ("weak640", "rtx", "float32"): 0.85, ("weak640", "rtx", "float64"): 0.85,
             ("strong", "a100", "float32"): 0.51, ("strong", "a100", "float64"): 0.62}
bad = []
for k, p in PAPER.items():
    v = P[k]
    ok = abs(v / p - 1) <= 0.15
    bad += [] if ok else [k]
    print(f"CHECK {k:30s} {v:7.3f} Gpts/s  (paper {p:7.3f}) {'ok' if ok else 'OFF'}")
for (test, fleet, dt), p in PAPER_EFF.items():
    v = EFF[(test, fleet, dt, 6)]
    ok = abs(v - p) <= 0.05
    bad += [] if ok else [f"eff {test} {fleet} {dt}"]
    print(f"CHECK six-GPU {test:7s} efficiency {fleet:4s} {dt}: {v:.0%}  (paper {p:.0%}) {'ok' if ok else 'OFF'}")
for dt, p in (("float32", 3.1), ("float64", 3.7)):
    v = P[f"a100_strong_6gpu_{dt}"] / P[f"a100_strong_1gpu_{dt}"]
    ok = abs(v - p) <= 0.3
    bad += [] if ok else [f"speedup {dt}"]
    print(f"CHECK A100 six-GPU strong speedup {dt}: {v:.2f}  (paper about {p}) {'ok' if ok else 'OFF'}")
assert not bad, f"{len(bad)} values differ from the paper: {bad}"
print("CHECK OK")
