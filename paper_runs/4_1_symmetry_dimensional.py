# %% [markdown]
# # Section 4.1: symmetry and dimensional consistency (Figure S1)
#
# The archived check prints rounded reference values. See Section S3.4 for the measured residuals.
#
# **Reproduces:** Section 4.1 of Xu, Irving & Holliger (CG2026) and Supplementary Section S3.4 (Figure S1).
#
# 1. *Reflection symmetry.* A z-directed dipole at a staggered Ez node near the centre of a homogeneous conductive cube
#    radiates a field with exact mirror symmetries. The normalised residual
#    max|f - S f| / max|f| of the recorded Ez slices (mirrors in x, y, z and the x-y transposition)
#    must sit at single-precision round-off. **Paper:** approximately 2.43e-6 in the conductive medium.
# 2. *Coordinate exchange.* On the central x-y plane, Ex(x, y) and Ey(y, x) are **bit-identical**
#    (and Ez = Ez^T, Hx = -Hy^T).
# 3. *Figure S1:* the six field components on the central x-z plane at t = 21.6 ns.
# 4. *Dimensional consistency.* A y-invariant line source in the 3D solver against the native 2D TM
#    solver: **paper** global relative L2 difference of the receiver traces 1.66e-15 (fp64).
#
# **Setup (1-3):** 15 m cube, 300^3 cells, dx = 5 cm, dt = 40 ps, 750 steps, 100 MHz
# Blackman-Harris z-dipole at (7.5, 7.5, 7.525) m (see
# section 1), sigma = 3.34 mS/m, order 22, fp32, no absorbing boundary
# (reflection-free within the record). **Setup (4):** 300 x 360 x 300 cells, dx = 5 cm, order 8,
# 10-cell CPML, fp64, 700 steps.
#
# **Hardware:** one NVIDIA GPU with at least 16 GB, `nvc`; about 1.5 GB of free disk for the
# volumes (written to `$CG2026_SCRATCH/4_1_symmetry_dimensional/`, default `scratch/` here).
# **Runtime:** about 10 minutes.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 16, "programs": ["nvc"], "free_disk_gb": 2}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. The conductive-medium run: Ez slices at three times and six-component volumes at 21.6 ns

# %%
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")

import json
import pathlib

import numpy as np
from scipy.constants import epsilon_0, mu_0, c as C0

from GeoHawk.containers import (Grid, PMLParams, Acquisition_MultiComponent_physical_space,
                                Wavefield_MultiComponent_Params, Wavefield_MultiComponent_slices_Params)
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

NAME = "4_1_symmetry_dimensional"
OUT = pathlib.Path("out") / NAME
OUT.mkdir(parents=True, exist_ok=True)
WORK = pathlib.Path(os.environ.get("CG2026_SCRATCH", "scratch")) / NAME
WORK.mkdir(parents=True, exist_ok=True)
Acq = Acquisition_MultiComponent_physical_space

DX, N = 0.05, 300
SHAPE = (N, N, N)
DT, NT, F0, ORDER, SIGMA = 4.0e-11, 750, 100e6, 22, 3.34e-3
MID = N // 2
T_SLICES = (200, 410, 620)                    # 8, 16.4, 24.8 ns
T_VOL = 540                                   # 21.6 ns, Figure S1
COMPS = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]

grid = Grid(shape=SHAPE, spacing=(DX,) * 3, nt=NT, dt=DT)
centre = np.array(SHAPE) * DX / 2.0
wavelet = create_blackman_harris_pulse(F0, DT, NT)
# The dipole sits ON the Ez sample k = 150 of the centre column, at z = 7.5 m + dx/2 (Ez is staggered half a
# cell in z). A source placed at the node z = 7.5 m would instead be linearly interpolated onto the two
# adjacent Ez samples (7.475 m and 7.525 m), which moves the symmetry centre to the node and leaves an
# interpolation residual of about 2e-5 in the cells next to the source.
src = Acq(locations=[[centre[0], centre[1], centre[2] + DX / 2]], waveforms={"Ez": wavelet[:, None]}, dt=DT)
materials = MaterialGrid(epsilon=np.full(SHAPE, epsilon_0), mu=np.full(SHAPE, mu_0),
                         sigma=np.full(SHAPE, SIGMA), spacing=(DX,) * 3)
slices = Wavefield_MultiComponent_slices_Params(
    components=["Ez"], time_snapshot_indexes=list(T_SLICES), spatial_slice_indexes={"y": [MID], "z": [MID]},
    spatial_step_interval=(1, 1, 1), directory=str(WORK), base_filename="slice")
vols = Wavefield_MultiComponent_Params(
    components=COMPS, time_snapshot_indexes=np.array([T_VOL]), spatial_step_interval=(1, 1, 1),
    directory=str(WORK), base_filename="vol", dtype=np.float32)
solver = MaxwellDevito(grid, materials, pde_type="cpml", space_order=ORDER)   # no absorbing boundary
solver.fwd(sparse_injections=[src], slice_extractions=[slices], wavefield_extractions=[vols])
print(sorted(p.name for p in WORK.iterdir()))

# %% [markdown]
# ## 2. Symmetry residuals
#
# The source sits on sample 150 of every 300-sample axis (in z: the Ez sample at 7.525 m), so the exact
# mirror on every axis is i -> 300 - i, evaluated on i = 1..299. The x-y transposition needs no index
# shift. Besides the whole plane, the residual is also reported outside a 3-cell neighbourhood of the
# source.

# %%
def asym(a, b, mask=None):
    d = np.abs(a - b) if mask is None else np.where(mask, np.abs(a - b), 0.0)
    return float(np.max(d) / np.max(np.abs(a)))


xz = np.load(WORK / f"slice_Ez_y{MID}.npy")     # [t, x, z]
xy = np.load(WORK / f"slice_Ez_z{MID}.npy")     # [t, x, y]
ii = np.arange(N)
away_xz = ~((abs(ii[1:, None] - MID) < 3) & (abs(ii[None, 1:] - MID) < 3))
rows = {}
for it, step in enumerate(T_SLICES):
    a, b = xz[it], xy[it]
    rows[f"step{step}"] = {"xz_mirror_x": asym(a[1:, :], a[1:, :][::-1, :]),
                           "xz_mirror_z": asym(a[:, 1:], a[:, 1:][:, ::-1]),
                           "xy_mirror_x": asym(b[1:, :], b[1:, :][::-1, :]),
                           "xy_mirror_y": asym(b[:, 1:], b[:, 1:][:, ::-1]),
                           "xy_transpose": asym(b, b.T),
                           "xz_mirror_z_away_from_source": asym(a[1:, 1:], a[1:, 1:][:, ::-1], away_xz)}
worst_slice = max(v for r in rows.values() for k, v in r.items() if not k.endswith("away_from_source"))
worst_away = max(r["xz_mirror_z_away_from_source"] for r in rows.values())

V = {c: np.load(WORK / f"vol_{c}.npy")[0] for c in COMPS}          # fp32, as recorded
plane = {c: V[c][:, :, MID] for c in COMPS}                        # central x-y plane
exchange = {"Ex_vs_EyT": float(np.abs(plane["Ex"] - plane["Ey"].T).max()),
            "Ez_vs_EzT": float(np.abs(plane["Ez"] - plane["Ez"].T).max()),
            "Hx_vs_minus_HyT": float(np.abs(plane["Hx"] + plane["Hy"].T).max())}
sym = {"slice_residuals": rows, "worst_slice_residual": worst_slice,
       "worst_z_mirror_residual_away_from_source": worst_away, "xy_exchange_max_abs_difference": exchange}
(OUT / "symmetry.json").write_text(json.dumps(sym, indent=2))
print(f"worst reflection/transposition residual on the conductive Ez slices: {worst_slice:.2e}")
print(f"worst z-mirror residual outside 3 cells of the source: {worst_away:.2e}")
print("coordinate exchange on the x-y plane (max |difference|, 0.0 = bit-identical):", exchange)

# %% [markdown]
# ## 3. Figure S1: the six components on the central x-z plane at t = 21.6 ns

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

xg, yg = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
far = np.hypot(xg - MID, yg - MID) * DX > 0.75          # keep the near-field singularity out of the scale
vmax = {g: max(np.abs(V[c][:, :, MID][far]).max() for c in cs) for g, cs in (("E", COMPS[:3]), ("H", COMPS[3:]))}
L = N * DX
fig, axes = plt.subplots(3, 2, figsize=(7.0, 10.8))
for r in range(3):
    for col, comp in ((0, COMPS[r]), (1, COMPS[3 + r])):
        ax = axes[r, col]
        im = ax.imshow(V[comp][:, MID, :].T / vmax["E" if col == 0 else "H"], origin="lower", extent=[0, L, 0, L],
                       cmap="RdBu_r", vmin=-1, vmax=1, interpolation="bilinear")
        ax.set_title(f"${comp[0]}_{comp[1]}$", fontsize=16, pad=4)
        ax.text(0.04, 0.96, f"({'abcdef'[r + 3 * col]})", transform=ax.transAxes, fontsize=13, va="top")
        ax.set_xticks([0, 5, 10, 15]); ax.set_yticks([0, 5, 10, 15])
        if r == 2:
            ax.set_xlabel("x (m)")
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("z (m)")
            ax.annotate("conduction\nresidual", xy=(MID * DX, MID * DX), xytext=(0.8, 2.2), fontsize=9,
                        arrowprops=dict(arrowstyle="->", lw=0.7))
        else:
            ax.set_yticklabels([])
        if r == 2:
            fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.18,
                         label=("$E$" if col == 0 else "$H$") + " (normalised)", ticks=[-1, 0, 1])
fig.tight_layout()
fig.savefig(OUT / "fig5_field_components.png", dpi=170)
plt.close(fig)

# %% [markdown]
# ## 4. Dimensional consistency: 3D line source against the native 2D TM solver
#
# The 3D domain is deep enough along y (NY/2 dy = 9 m > c NT dt = 8.1 m) that the centre plane is
# untouched by the y-faces within the record; receivers sit 3 m below the source.

# %%
N3, NY, ORDER3, W_PML = 300, 360, 8, 10
DT3 = 0.4 * DX / (C0 * np.sqrt(3.0))
NT3 = 700
C, CY = N3 // 2, NY // 2
Z_REC = C + 60
XS = [90, 150, 210]
PMLKW = dict(width=W_PML, R_0=1e-4, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0)
wav3 = np.asarray(create_blackman_harris_pulse(F0, DT3, NT3))[:, None]

shape3 = (N3, NY, N3)
s3 = MaxwellDevito(Grid(shape=shape3, spacing=(DX,) * 3, nt=NT3, dt=DT3),
                   MaterialGrid(epsilon=np.full(shape3, epsilon_0), mu=np.full(shape3, mu_0),
                                sigma=np.zeros(shape3), spacing=(DX,) * 3),
                   pde_type="cpml", space_order=ORDER3, dtype="float64",
                   boundary_condition=[PMLParams(faces=("x-", "x+", "y-", "y+", "z-", "z+"), **PMLKW)])
line = Acq(locations=[[C * DX, CY * DX, C * DX]], waveforms={"Ey": wav3}, dt=DT3, geometry="line", line_axis="y")
rec3 = Acq(locations=[[x * DX, CY * DX, Z_REC * DX] for x in XS], waveforms={"Ey": np.zeros((NT3, len(XS)))}, dt=DT3)
a = np.asarray(s3.fwd(sparse_injections=[line], sparse_extractions=[rec3]).sparse_extractions[0].waveforms["Ey"], np.float64)
del s3

shape2 = (N3, 1, N3)
s2 = MaxwellDevito(Grid(shape=shape2, spacing=(DX,) * 3, nt=NT3, dt=DT3),
                   MaterialGrid(epsilon=np.full(shape2, epsilon_0), mu=np.full(shape2, mu_0),
                                sigma=np.zeros(shape2), spacing=(DX,) * 3),
                   pde_type="tm", space_order=ORDER3, dtype="float64",
                   boundary_condition=[PMLParams(faces=("x-", "x+", "z-", "z+"), **PMLKW)])
src2 = Acq(locations=[[C * DX, 0.0, C * DX]], waveforms={"Ey": wav3}, dt=DT3)
rec2 = Acq(locations=[[x * DX, 0.0, Z_REC * DX] for x in XS], waveforms={"Ey": np.zeros((NT3, len(XS)))}, dt=DT3)
b = np.asarray(s2.fwd(sparse_injections=[src2], sparse_extractions=[rec2]).sparse_extractions[0].waveforms["Ey"], np.float64)

dim = {"rel_l2_global": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
       "rel_l2_per_receiver": [float(np.linalg.norm(a[:, r] - b[:, r]) / np.linalg.norm(b[:, r])) for r in range(len(XS))]}
np.savez(OUT / "dim_consistency_gathers.npz", gather_3d=a, gather_2d=b, dt=DT3)
(OUT / "dim_consistency.json").write_text(json.dumps(dim, indent=2))
print(json.dumps(dim, indent=2))

# %% [markdown]
# ## 5. Check against the paper
#
# Round-off criteria: the symmetry residual must stay below 1e-5 (fp32: a few times 1e-7 per
# operation, accumulated over 750 steps); the coordinate exchange must be exact; the 3D/2D
# difference must stay below 1e-12 (fp64).

# %%
PAPER = {"worst_slice_residual": 2.43e-6, "rel_l2_global": 1.66e-15}
print(f"CHECK reflection/transposition residual {worst_slice:.2e} (paper about {PAPER['worst_slice_residual']:.2e}; tolerance < 1e-5)")
print(f"      (z mirror outside 3 cells of the source: {worst_away:.2e})")
print(f"CHECK Ex(x,y) vs Ey(y,x): max |difference| = {exchange['Ex_vs_EyT']} (paper: bit-identical)")
print(f"CHECK 3D vs 2D TM global rel L2 {dim['rel_l2_global']:.2e} (paper about {PAPER['rel_l2_global']:.2e}; tolerance < 1e-12)")
assert worst_slice < 1e-5
assert exchange["Ex_vs_EyT"] == 0.0 and exchange["Ez_vs_EzT"] == 0.0 and exchange["Hx_vs_minus_HyT"] == 0.0
assert dim["rel_l2_global"] < 1e-12
print("CHECK OK")
