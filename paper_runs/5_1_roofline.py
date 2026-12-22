# %% [markdown]
# # Section 5.1: GPU roofline analysis (Table B.1, Figure 10)
#
# The hardware ceilings in saved outputs are now in Table B.1.
#
# **Reproduces:** Section 5.1 of Xu, Irving & Holliger (CG2026): Table B.1 (measured STREAM bandwidth and
# arithmetic throughput of the three GPUs) and Figure 10 (roofline of the second-order H + E field updates of
# GeoHawk and gprMax 4.0.0 in randomly heterogeneous media).
#
# **Paper values:** Table B.1 (GB/s; GFlop/s): A100 PCIe 1171 / 1320 STREAM, 19340 / 9428 arithmetic;
# Quadro RTX 8000 514 / 485, 14730 / 469; H100 2075 / 2215, 58537 / 33065 (fp32 / fp64). GeoHawk's two main
# kernels reach 65-86% of the modeled roof on the three GPUs; gprMax reaches 3-13%.
# Checked at the end: each Table B.1 entry within 10% (a measurement on another node of the same model), each
# fraction within 0.05 of the paper's range.
#
# **Hardware:** this notebook runs on the login node of a SLURM cluster and submits one job per GPU model:
# one NVIDIA Quadro RTX 8000, one NVIDIA A100 (PCIe, 40 GB), one NVIDIA H100. These are timing measurements,
# valid only for these exact models, so each job checks its own GPU model and refuses any other. Each job needs
# Nsight Systems (`nsys`), CuPy, and gprMax 4.0.0 with PyCUDA in its own environment. Site values (partitions,
# account, paths) are in `cluster/5_1_device.sbatch`. **Runtime:** about 30-45 min per GPU job once it starts,
# plus queue time.
#
# **Workload (all three tools):** 512^3 interior cells + a 10-cell absorbing layer on every face = 532^3 cells,
# dx = 0.05 m, second-order differences, fp32 and fp64. Relative permittivity drawn independently in every cell
# from U(3, 12) for GeoHawk (600 steps); gprMax gets the same kind of medium with 1600 levels in fp32 and 800
# in fp64, the most its constant-memory coefficient tables hold (313 steps).
#
# **How each number is formed.** The arithmetic ceiling is, per precision, the larger of a dense matrix
# multiplication whose kernels all run on the standard CUDA cores (Tensor Core GEMM kernels are excluded by
# name) and a fused multiply-add kernel; the field updates cannot use Tensor Cores. The bandwidth roof of a GPU
# is the larger of its two STREAM triads. A GeoHawk point combines the two longest Devito sections (the H and E
# sweeps): flops counted by Devito over their time, at the compulsory traffic of 21 values per cell and step. A
# gprMax point uses the nsys time of `update_electric` + `update_magnetic`, 42 flops per cell and step, and 96
# (fp32) or 168 (fp64) bytes per cell and step.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"programs": ["sbatch", "sacct"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Submit one measurement job per GPU model
#
# To redraw the figure from finished jobs without measuring again, put their result folders in `REUSE`.

# %%
import json
import os
import pathlib
import re
import subprocess
import time

import numpy as np

OUT = pathlib.Path("out") / "5_1_roofline"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = pathlib.Path(os.environ.get("CG2026_SCRATCH", "/scratch/" + os.environ.get("USER", "me") + "/cg2026_repro")) / "5_1"   # where the jobs write
PARTITION = {"rtx": "gpu-rtx", "a100": "gpu", "h100": "gpu-h100"}  # site value: one partition per GPU model
LABEL = {"rtx": "RTX 8000", "a100": "A100", "h100": "H100"}
REUSE = {}                                                      # e.g. {"rtx": "/scratch/.../rtx_66678001"}

# the jobs must not inherit this kernel's own settings (MPLBACKEND, PYTHONPATH, Jupyter variables)
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if not k.startswith(("MPLBACKEND", "PYTHONPATH", "JPY_", "JUPYTER_", "PYDEVD", "IPY"))}
(RESULTS / "logs").mkdir(parents=True, exist_ok=True)
jobs = {}
for plat, part in PARTITION.items():
    if plat in REUSE:
        continue
    cmd = ["sbatch", "--parsable", "-p", part, f"--export=ALL,PLAT={plat},RESULTS={RESULTS}",
           "-o", str(RESULTS / "logs" / f"5_1_{plat}_%j.out"), "cluster/5_1_device.sbatch"]
    jobs[plat] = subprocess.run(cmd, capture_output=True, text=True, check=True, env=CLEAN_ENV).stdout.strip().split(";")[0]
print("submitted:", jobs, "reused:", REUSE)

# %% [markdown]
# ## 2. Wait for the jobs

# %%
def state(jid):
    out = subprocess.run(["sacct", "-n", "-X", "-j", jid, "-o", "state"], capture_output=True, text=True).stdout
    return out.split()[0] if out.split() else "PENDING"


t0 = time.time()
st = {}
while jobs:
    st = {p: state(j) for p, j in jobs.items()}
    if all(s not in ("PENDING", "RUNNING", "REQUEUED", "CONFIGURING", "COMPLETING") for s in st.values()):
        break
    time.sleep(120)
print(f"finished after {(time.time() - t0) / 60:.0f} min:", st)
DIRS = {p: pathlib.Path(REUSE[p]) if p in REUSE else RESULTS / f"{p}_{j}" for p, j in {**jobs, **REUSE}.items()}
bad = {p: s for p, s in st.items() if s != "COMPLETED"} if jobs else {}
missing = [p for p, d in DIRS.items() if not (d / "DONE").exists()]
assert not bad and not missing, f"jobs not completed: {bad}, no DONE marker: {missing} (see {RESULTS / 'logs'})"
print({p: str(d) for p, d in DIRS.items()})

# %% [markdown]
# ## 3. Table B.1: hardware ceilings without Tensor Cores

# %%
TC = re.compile(r"tensor|dmma|hmma|gmma|884|1688|16816|tf32", re.I)
KROW = re.compile(r"^\s*[\d.]+\s+[\d,]+\s+\d+\s")


def gemm_kernels(log):
    names = []
    for line in open(log, errors="replace"):
        if KROW.match(line) and re.search(r"gemm", line, re.I):
            names.append(line.rstrip().split("  ")[-1].strip())
    return names


ceil = {}
for p, d in DIRS.items():
    r = json.loads((d / f"ceilings_{p}.json").read_text())
    kern = gemm_kernels(d / f"ceilings_{p}.log")
    row = {"gpu": r["gpu"], "memory_GB": r["memory_GB"], "triad_fp32": r["triad_GB_s_fp32"], "triad_fp64": r["triad_GB_s_fp64"]}
    for prec, pat in (("fp32", r"sgemm|s\d+gemm|tf32|gemm_f32"), ("fp64", r"dgemm|d\d+gemm|dmma|gemm_f64")):
        ks = [k for k in kern if re.search(pat, k, re.I)]
        cand = {"fma": r[f"fma_GFlops_s_{prec}"]}
        if ks and not any(TC.search(k) for k in ks):
            cand["gemm"] = max(r[f"gemm_default_GFlops_s_{prec}"], r[f"gemm_pedantic_GFlops_s_{prec}"])
        src = max(cand, key=cand.get)
        row[f"arith_{prec}"], row[f"arith_{prec}_source"] = cand[src], src
        row[f"gemm_{prec}_kernels"] = ks
    ceil[p] = row
print(f"{'GPU':10s} {'mem GB':>7s} {'STREAM fp32':>12s} {'fp64':>7s} {'arith fp32':>11s} {'fp64':>7s}")
for p, r in ceil.items():
    print(f"{LABEL[p]:10s} {r['memory_GB']:7.0f} {r['triad_fp32']:12.0f} {r['triad_fp64']:7.0f} "
          f"{r['arith_fp32']:11.0f} {r['arith_fp64']:7.0f}   ({r['arith_fp32_source']}, {r['arith_fp64_source']})")
(OUT / "table4_ceilings.json").write_text(json.dumps(ceil, indent=2))

# %% [markdown]
# ## 4. Roofline points

# %%
SEC = re.compile(r"ran in ([\d.]+) s \[OI=([\d.]+), ([\d.]+) GFlops/s(?:, ([\d.]+) GPts/s)?\]")
KERN = re.compile(r"^\s*[\d.]+\s+([\d,]+)\s+([\d,]+)\s+.*\b(update_electric|update_magnetic)\s*$")


def geohawk_point(d, p, dtype):
    """(OI, GFlops/s, kernel share of the operator time) of the two longest GPts sections (H and E sweeps)."""
    r = json.loads((d / f"{p}_random_o2_{dtype}.json").read_text())
    rows = sorted(((float(m.group(1)), float(m.group(3))) for s in r["devito_sections"]
                   for m in [SEC.search(s)] if m and m.group(4)), reverse=True)[:2]
    flops = sum(t * gf for t, gf in rows)                       # GFlop
    t = sum(t for t, _ in rows)
    gbytes = 21 * (4 if dtype == "float32" else 8) * r["cells_padded"] * r["args"]["nt"] / 1e9
    return flops / gbytes, flops / t, t / r["op_time_s"]


def gprmax_point(d, p, prec, levels):
    """(OI, GFlops/s) of update_electric + update_magnetic from the nsys kernel summary."""
    ns, inst = {}, {}
    for line in open(d / f"gprmax_{p}_{prec}_random{levels}.log", errors="replace"):
        m = KERN.search(line)
        if m and m.group(3) not in ns:
            ns[m.group(3)] = int(m.group(1).replace(",", "")); inst[m.group(3)] = int(m.group(2).replace(",", ""))
    assert set(ns) == {"update_electric", "update_magnetic"}, (p, prec, ns)
    cells, steps = 532 ** 3, inst["update_electric"]
    bpc = 18 * (4 if prec == "single" else 8) + 6 * 4            # 12 field reads + 6 writes + 6 uint32 material ids
    t = (ns["update_electric"] + ns["update_magnetic"]) / 1e9
    return 42 / bpc, 42 * cells * steps / t / 1e9


pts, frac = {}, {}
for p in DIRS:
    c = ceil[p]
    bw = max(c["triad_fp32"], c["triad_fp64"])
    for dtype, prec, lev in (("float32", "single", 1600), ("float64", "double", 800)):
        pk = c["arith_fp32" if dtype == "float32" else "arith_fp64"]
        oi, gf, share = geohawk_point(DIRS[p], p, dtype)
        oi_g, gf_g = gprmax_point(DIRS[p], p, prec, lev)
        pts[(p, dtype)] = {"geohawk": (oi, gf), "gprmax": (oi_g, gf_g), "kernel_share": share}
        frac[(p, dtype)] = {"geohawk": gf / min(bw * oi, pk), "gprmax": gf_g / min(bw * oi_g, pk), "kernel_share": share}
        print(f"{LABEL[p]:8s} {dtype}: GeoHawk {frac[(p, dtype)]['geohawk']:.2f} of roof (kernels {share:.0%} of operator time), "
              f"gprMax {frac[(p, dtype)]['gprmax']:.3f}")
(OUT / "roofline_points.json").write_text(json.dumps({f"{p}_{dt}": {**pts[(p, dt)], **{f"frac_{k}": v for k, v in frac[(p, dt)].items()}}
                                                      for p, dt in pts}, indent=2))

# %% [markdown]
# ## 5. Figure 10

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLOR = {"h100": "#009E73", "a100": "#0072B2", "rtx": "#D55E00"}
fig, ax = plt.subplots(figsize=(7.2, 5.2))
oi_axis = np.logspace(-1.2, 1.9, 200)
for p in ("h100", "a100", "rtx"):
    if p not in DIRS:
        continue
    c, col = ceil[p], COLOR[p]
    bw = max(c["triad_fp32"], c["triad_fp64"])
    for dtype, prec, ls, mk, mg in (("float32", "fp32", "-", "o", "^"), ("float64", "fp64", "--", "s", "v")):
        ax.loglog(oi_axis, np.minimum(bw * oi_axis, c[f"arith_{prec}"]), ls=ls, lw=1.8, color=col, alpha=0.85)
        oi, gf = pts[(p, dtype)]["geohawk"]
        ax.loglog(oi, gf, marker=mk, ms=8, mfc="none", mew=1.6, mec=col)
        oi_g, gf_g = pts[(p, dtype)]["gprmax"]
        ax.loglog(oi_g, gf_g, marker=mg, ms=9, mfc="none", mew=1.6, mec=col)
    ax.text(40, c["arith_fp32"] * {"a100": 1.3, "h100": 1.9}.get(p, 0.36), LABEL[p], color=col, fontsize=10,
            ha="right", fontweight="bold")
ax.set_xlabel("operational intensity (Flops/Byte, compulsory traffic)")
ax.set_ylabel("achieved GFlops/s")
ax.set_xlim(0.08, 64); ax.set_ylim(5, 1.5e5)
leg = ax.legend(handles=[Line2D([], [], ls=ls, lw=1.8, color=COLOR[p], label=f"{LABEL[p]}, {pr}")
                         for p in ("h100", "a100", "rtx") for ls, pr in (("-", "fp32"), ("--", "fp64"))],
                title="hardware limit (colour = device)", loc="upper left", fontsize=8.5, title_fontsize=8.5,
                labelspacing=0.35)
ax.add_artist(leg)
ax.legend(handles=[Line2D([], [], marker=m, ls="none", ms=8, mfc="none", mew=1.6, color="0.35", label=l)
                   for m, l in (("o", "GeoHawk, fp32"), ("s", "GeoHawk, fp64"),
                                ("^", "gprMax 4.0.0, fp32"), ("v", "gprMax 4.0.0, fp64"))],
          title="measured kernel", loc="lower right", fontsize=8.5, title_fontsize=8.5, labelspacing=0.35)
ax.grid(True, which="both", alpha=0.2)
fig.tight_layout()
fig.savefig(OUT / "fig11_roofline.png", dpi=200)
plt.close(fig)

# %% [markdown]
# ## 6. Check against the paper

# %%
PAPER_T5 = {"a100": (1171, 1320, 19340, 9428), "rtx": (514, 485, 14730, 469), "h100": (2075, 2215, 58537, 33065)}
PAPER_FRAC = {"geohawk": (0.65, 0.86), "gprmax": (0.03, 0.13)}
TOL_T5, TOL_FRAC = 0.10, 0.05
ok = True
for p, ref in PAPER_T5.items():
    if p not in ceil:
        continue
    got = (ceil[p]["triad_fp32"], ceil[p]["triad_fp64"], ceil[p]["arith_fp32"], ceil[p]["arith_fp64"])
    for name, g, r in zip(("STREAM fp32", "STREAM fp64", "arith fp32", "arith fp64"), got, ref):
        good = abs(g / r - 1) <= TOL_T5
        ok &= good
        print(f"CHECK Table B.1 {LABEL[p]:8s} {name:11s} {g:8.0f}  (paper {r}; tolerance 10%) {'OK' if good else 'DIFFERS'}")
for code, (lo, hi) in PAPER_FRAC.items():
    v = [frac[k][code] for k in frac]
    good = abs(min(v) - lo) <= TOL_FRAC and abs(max(v) - hi) <= TOL_FRAC
    ok &= good
    print(f"CHECK {code:7s} fraction of the roof {min(v):.2f}-{max(v):.2f}  (paper {lo:.2f}-{hi:.2f}; "
          f"tolerance {TOL_FRAC}) {'OK' if good else 'DIFFERS'}")
assert ok, "at least one value differs from the paper beyond its tolerance (see the lines above)"
print("CHECK OK")
