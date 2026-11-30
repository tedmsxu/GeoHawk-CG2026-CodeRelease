# %% [markdown]
# # Section 3.2: storage layouts of the Maxwell--CPML solver (Table 2)
#
# **Reproduces:** Table 2 of Xu, Irving & Holliger (CG2026): peak GPU memory and time-stepping
# throughput of three storage layouts of the same operator,
#
# | variant | $\Psi$ | E, H | peak memory (GB) | throughput (Gpts/s) |
# |---|---|---|---|---|
# | `cpml_type1` | full grid | 2 slots | 17.8 | 2.31 |
# | `cpml_type2` | slabs | 2 slots | 10.8 | 2.51 |
# | `cpml_type3` | slabs | 1 slot | 7.02 | 2.57 |
#
# and the text's "factor of about 2.5" (17.8 / 7.02) and "+11 %" (2.57 / 2.31).
#
# **Workload:** a 512^3 vacuum model with a 10-cell CPML on every face (532^3 cells), one centred
# Ez dipole (dense Gaussian footprint), spatial order 4, fp32, 600 steps. Each run is a fresh
# process with an empty Devito compile cache; each layout runs twice, interleaved (1 2 3 1 2 3).
# Throughput is Devito's "Global performance <w/o setup>"; peak memory is the largest
# `nvidia-smi` reading of the run's own processes, sampled every 0.5 s (1 GB = 10^9 bytes).
#
# **Hardware (timing):** one NVIDIA Quadro RTX 8000 (48 GB), the GPU model of the paper's
# measurement; no other process on that GPU; `nvc` (NVIDIA HPC SDK). Throughput is specific to
# the GPU model. **Runtime:** about 15 minutes.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_models": ["Quadro RTX 8000"], "gpu_mem_gb": 40, "programs": ["nvc", "nvidia-smi"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. One cold run per layout, with the device memory sampled during the run

# %%
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time

import psutil

OUT = pathlib.Path("out") / "3_2_storage_layouts"
OUT.mkdir(parents=True, exist_ok=True)
ARM = pathlib.Path("3_2_storage_layouts_arm.py").resolve()
LAYOUTS = ("cpml_type1", "cpml_type2", "cpml_type3")
MIB = 2 ** 20


def device_peak_mib(pid, stop, result):
    """Largest summed GPU memory (MiB) of the process tree of pid, read from nvidia-smi every 0.5 s."""
    peak = 0
    while not stop.is_set():
        try:
            tree = {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
        except psutil.NoSuchProcess:
            break
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout
        used = sum(int(m) for p, m in (l.split(",") for l in q.strip().splitlines() if l.strip())
                   if int(p) in tree)
        peak = max(peak, used)
        time.sleep(0.5)
    result["peak_mib"] = peak


def run_arm(pde, rep):
    env = dict(os.environ, TMPDIR=tempfile.mkdtemp(prefix=f"t3_{pde}_{rep}_"))   # empty JIT cache
    t0 = time.time()
    p = subprocess.Popen([sys.executable, str(ARM), "--pde", pde], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, env=env)
    stop, res = threading.Event(), {}
    th = threading.Thread(target=device_peak_mib, args=(p.pid, stop, res)); th.start()
    log, _ = p.communicate()
    stop.set(); th.join()
    (OUT / f"log_{pde}_rep{rep}.txt").write_text(log)
    assert p.returncode == 0, f"{pde} rep {rep} failed:\n{log[-3000:]}"
    wo = re.findall(r"Global performance <w/o setup>: \[([\d.]+) s, ([\d.]+) GPts/s\]", log)
    assert wo, "no 'Global performance <w/o setup>' line in the log"
    return {"pde": pde, "rep": rep, "loop_s": float(wo[-1][0]), "gpts_s": float(wo[-1][1]),
            "peak_mib": res["peak_mib"], "peak_gb": res["peak_mib"] * MIB / 1e9, "wall_s": time.time() - t0}


runs = []
for rep in (1, 2):
    for pde in LAYOUTS:
        r = run_arm(pde, rep)
        runs.append(r)
        print(f"{pde} rep {rep}: {r['gpts_s']:.2f} Gpts/s, peak {r['peak_gb']:.2f} GB ({r['peak_mib']} MiB), "
              f"loop {r['loop_s']:.1f} s, wall {r['wall_s']:.0f} s")

table = {}
for pde in LAYOUTS:
    rr = [r for r in runs if r["pde"] == pde]
    table[pde] = {"peak_gb": max(r["peak_gb"] for r in rr), "gpts_s": sum(r["gpts_s"] for r in rr) / len(rr),
                  "gpts_s_runs": [r["gpts_s"] for r in rr], "peak_mib_runs": [r["peak_mib"] for r in rr]}
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
(OUT / "table2.json").write_text(json.dumps({"runs": runs, "table": table, "gpu": gpu.strip()}, indent=2))

# %% [markdown]
# ## 2. Table 2

# %%
print(f"{'variant':12s} {'peak memory (GB)':>17s} {'throughput (Gpts/s)':>20s}")
for pde in LAYOUTS:
    print(f"{pde:12s} {table[pde]['peak_gb']:17.2f} {table[pde]['gpts_s']:20.2f}")
mem_factor = table["cpml_type1"]["peak_gb"] / table["cpml_type3"]["peak_gb"]
speedup = table["cpml_type3"]["gpts_s"] / table["cpml_type1"]["gpts_s"] - 1
print(f"memory factor type1/type3 = {mem_factor:.2f}, throughput gain type3 vs type1 = {100 * speedup:.0f} %")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].bar(LAYOUTS, [table[p]["peak_gb"] for p in LAYOUTS], color="#0072B2")
axes[0].set_ylabel("peak GPU memory (GB)")
axes[1].bar(LAYOUTS, [table[p]["gpts_s"] for p in LAYOUTS], color="#D55E00")
axes[1].set_ylabel("throughput (Gpts/s)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig(OUT / "table2_storage_layouts.png", dpi=150)
plt.close(fig)

# %% [markdown]
# ## 3. Check against the paper
#
# Peak memory is a property of the allocation and must match to 3 %; throughput is a timing on one
# GPU model and must match to 5 %.

# %%
PAPER = {"cpml_type1": (17.8, 2.31), "cpml_type2": (10.8, 2.51), "cpml_type3": (7.02, 2.57)}
TOL_MEM, TOL_GPTS = 0.03, 0.05
ok = True
for pde, (mem, gpts) in PAPER.items():
    dm = table[pde]["peak_gb"] / mem - 1
    dg = table[pde]["gpts_s"] / gpts - 1
    ok &= abs(dm) < TOL_MEM and abs(dg) < TOL_GPTS
    print(f"CHECK {pde}: memory {table[pde]['peak_gb']:.2f} GB (paper {mem}, {100 * dm:+.1f} %), "
          f"throughput {table[pde]['gpts_s']:.2f} Gpts/s (paper {gpts}, {100 * dg:+.1f} %)")
print(f"CHECK memory factor {mem_factor:.2f} (paper about 2.5); throughput gain {100 * speedup:.0f} % (paper 11 %)")
assert ok, "Table 2 differs from the paper beyond the stated tolerances"
print("CHECK OK")
