# %% [markdown]
# # Section 4.2: cross-validation against gprMax 4.0.0
#
# **Reproduces:** Section 4.2 of Xu, Irving & Holliger (CG2026). GeoHawk and the independently
# developed gprMax 4.0.0 run the same dipole scene with second-order spatial differences, the same
# dx and dt, the same source pulse and the same receivers, in a lossless and a conductive medium.
# The gprMax traces are converted by the two source conventions, with no fit: a factor 1/dx (gprMax
# multiplies its current waveform by the dipole length dx) and a delay of dt/4 (gprMax's
# forward-difference pulse leads GeoHawk's midpoint-centred one, Supplementary Section S4).
#
# **Paper value:** the normalised L2 difference between the Ez traces stays below 1e-4 at every
# receiver from 0.05 to 5 m, in both media. For the archived traces, the maxima are 7.54e-5
# in vacuum and 9.32e-5 in the conductive medium (28 receivers, matched positions).
#
# **Where the two codes sample Ez.** gprMax stores Ez of cell (i, j, k) at (i dx, j dx, (k + 1/2) dx):
# its dipole and receivers along +x lie half a cell in +z from the
# centre plane. GeoHawk takes station coordinates literally and interpolates each station onto the
# staggered Ez samples. The comparison is therefore made with GeoHawk's source and receivers at the
# same physical points as gprMax's, z = 7.5 m + dx/2 ("matched"). For reference, the run with
# GeoHawk's stations on the node plane z = 7.5 m ("node", an alternative placement) is
# shown too: with the current library it samples a different point, half a cell away from gprMax's.
#
# **Scene:** 15 m cube, 300^3 cells, dx = 5 cm, dt about 40 ps (gprMax's step is forced down to
# GeoHawk's), 30 ns, 100 MHz Blackman-Harris z-dipole at (7.5, 7.5, 7.525) m for matched runs,
# sigma = 0 and 3.34 mS/m, fp32, no absorbing boundary on the GeoHawk side. Of the 32 archived
# receivers along +x, the comparison uses the 28 with offsets from 0.05 to 5 m. It retains the
# first 750 of 752 gprMax samples to match GeoHawk (Supplementary Section S4).
#
# **Hardware and software:** one NVIDIA GPU with at least 8 GB and `nvc` (GeoHawk), at least 8
# CPU cores (gprMax runs on the CPU), and a separate Python environment with gprMax 4.0.0 and
# h5py, named by the environment variable `GPRMAX_PYTHON` (path to that environment's `python`;
# install with `pip install gprMax==4.0.0`). **Runtime:** about 10 minutes.

# %%
from paper_hardware import require_hardware
import os

GPRMAX_PYTHON = os.environ.get("GPRMAX_PYTHON", "python-with-gprMax-4.0.0")
REQUIREMENTS = {"gpu_mem_gb": 8, "cpu_cores": 8, "programs": ["nvc", GPRMAX_PYTHON]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. gprMax 4.0.0 (CPU, its own environment)

# %%
import json
import pathlib
import subprocess

import numpy as np

NAME = "4_3_crossval_gprmax"
OUT = pathlib.Path("out") / NAME
OUT.mkdir(parents=True, exist_ok=True)
WORK = pathlib.Path(os.environ.get("CG2026_SCRATCH", "scratch")) / NAME
WORK.mkdir(parents=True, exist_ok=True)

env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}     # never shadow the installed gprMax
env["MPLBACKEND"] = "Agg"                       # the Jupyter kernel's inline backend is unknown to gprMax's matplotlib
env["OMP_NUM_THREADS"] = str(len(os.sched_getaffinity(0)))
run = subprocess.run([GPRMAX_PYTHON, str(pathlib.Path(f"{NAME}_gprmax.py").resolve()), str(WORK.resolve())],
                     env=env, capture_output=True, text=True)
(OUT / "gprmax_log.txt").write_text(run.stdout[-20000:] + run.stderr[-20000:])
assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
print("\n".join(l for l in run.stdout.splitlines() if l.startswith(("gprMax", "[", "wrote"))))
gm = np.load(WORK / "gprmax_traces.npz")

# %% [markdown]
# ## 2. GeoHawk at order 2, on gprMax's time step, with the stations matched and on the node plane

# %%
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, Acquisition_MultiComponent_physical_space
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

DX, SHAPE, F0, SIGMA, ORDER = 0.05, (300, 300, 300), 100e6, 3.34e-3, 2
R = np.asarray(gm["r_fdtd"])
DT = float(gm["dt"])
NT = int(round(30e-9 / DT))
print(f"shared dt = {DT:.6e} s, NT = {NT}")
centre = np.array(SHAPE) * DX / 2.0
grid = Grid(shape=SHAPE, spacing=(DX,) * 3, nt=NT, dt=DT)
wavelet = create_blackman_harris_pulse(F0, DT, NT)
PLACEMENTS = {"matched": DX / 2, "node": 0.0}            # z offset of source and receivers from the centre plane
gh = {}
for place, dz in PLACEMENTS.items():
    z = centre[2] + dz
    src = Acquisition_MultiComponent_physical_space(locations=[[centre[0], centre[1], z]],
                                                    waveforms={"Ez": wavelet[:, None]}, dt=DT)
    for name, sigma in (("lossless", 0.0), ("conductive", SIGMA)):
        materials = MaterialGrid(epsilon=np.full(SHAPE, epsilon_0), mu=np.full(SHAPE, mu_0),
                                 sigma=np.full(SHAPE, sigma), spacing=(DX,) * 3)
        rec = Acquisition_MultiComponent_physical_space(
            locations=[[centre[0] + r, centre[1], z] for r in R], waveforms={"Ez": np.zeros((NT, len(R)))}, dt=DT)
        res = MaxwellDevito(grid, materials, pde_type="cpml", space_order=ORDER).fwd(
            sparse_injections=[src], sparse_extractions=[rec])
        gh[(place, name)] = np.asarray(res.sparse_extractions[0].waveforms["Ez"], np.float64)
np.savez(OUT / "traces.npz", r=R, dt=DT, dx=DX,
         **{f"geohawk_{name}": gh[("matched", name)] for name in ("lossless", "conductive")},
         **{f"geohawk_node_{name}": gh[("node", name)] for name in ("lossless", "conductive")},
         **{f"gprmax_{name}": np.asarray(gm[f"ez_{name}"], np.float64) for name in ("lossless", "conductive")})

# %% [markdown]
# ## 3. Convert the gprMax traces (1/dx, delay dt/4) and compare, receiver by receiver

# %%
def spectral_shift(x, frac):
    """Advance x by `frac` samples: x[n] -> x(t = (n + frac) dt); exact for a band-limited signal."""
    f = np.fft.rfftfreq(x.shape[0], d=1.0)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(1j * 2 * np.pi * f * frac)[:, None], n=x.shape[0], axis=0)


keep = R <= 5.0
diff = {}
for (place, name), trace in gh.items():
    b = trace[:, keep]
    a = np.asarray(gm[f"ez_{name}"], np.float64)[:b.shape[0], keep]      # gprMax writes two extra samples
    a = spectral_shift(a / DX, -0.25)                                   # x(1/dx), delay by dt/4
    diff[(place, name)] = [float(np.linalg.norm(a[:, i] - b[:, i]) / np.linalg.norm(b[:, i])) for i in range(b.shape[1])]
    print(f"[{place:7s} {name:10s}] max normalised L2 difference over {b.shape[1]} receivers (0.05-5 m): "
          f"{max(diff[(place, name)]):.2e}  (r >= 1 m: {max(np.array(diff[(place, name)])[R[keep] >= 1.0]):.2e})")
(OUT / "crossval.json").write_text(json.dumps({"r": R[keep].tolist(),
                                               "rel_l2": {f"{p}_{n}": v for (p, n), v in diff.items()},
                                               "max": {f"{p}_{n}": max(v) for (p, n), v in diff.items()}}, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
t = np.arange(NT) * DT * 1e9
i2 = int(np.argmin(abs(R - 2.0)))
axes[0].plot(t, gh[("matched", "lossless")][:, i2], color="#0072B2", lw=1.6, label="GeoHawk, order 2")
axes[0].plot(t, spectral_shift(np.asarray(gm["ez_lossless"], np.float64)[:NT] / DX, -0.25)[:, i2], "--",
             color="#D55E00", lw=1.2, label="gprMax 4.0.0, converted")
axes[0].set_xlabel("t (ns)"); axes[0].set_ylabel("$E_z$ at r = 2 m"); axes[0].legend(fontsize=8)
for (place, name), ls in ((("matched", "lossless"), "-o"), (("matched", "conductive"), "--s"),
                          (("node", "lossless"), ":^"), (("node", "conductive"), ":v")):
    axes[1].semilogy(R[keep], diff[(place, name)], ls, ms=3, label=f"{name}, stations {place}")
axes[1].axhline(1e-4, color="0.5", lw=0.8, ls=":")
axes[1].set_xlabel("source-receiver distance (m)"); axes[1].set_ylabel("normalised $L_2$ difference")
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "crossval_gprmax.png", dpi=150)
plt.close(fig)

# %% [markdown]
# ## 4. Check against the paper (stations at the same physical points in both codes)

# %%
PAPER_BOUND = 1e-4
for name in ("lossless", "conductive"):
    print(f"CHECK [{name}] max normalised L2 difference {max(diff[('matched', name)]):.2e} "
          f"(paper: below {PAPER_BOUND:.0e} at every receiver)")
    print(f"      [{name}] stations on the node plane instead: {max(diff[('node', name)]):.2e}")
assert all(max(diff[("matched", n)]) < PAPER_BOUND for n in ("lossless", "conductive")), \
    "GeoHawk and gprMax differ by more than 1e-4"
print("CHECK OK")
