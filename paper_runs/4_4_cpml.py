# %% [markdown]
# # Section 4.3: absorbing boundary performance (Figures 7 and 8)
#
# The snapshot configuration in saved outputs corresponds to Figure 8.
#
# **Reproduces:** Section 4.3 of Xu, Irving & Holliger (CG2026): Figure 7 (normalized boundary residual
# |R| versus the prescribed reflection target R0) and Figure 8 (Ez snapshots, PEC box versus CFS-CPML).
#
# **Paper values:** across R0 = 1e-4 ... 0.5, the CFS-CPML residual stays below 4e-4 for a 0.5-wavelength
# layer and below 5e-6 for a 1.0-wavelength layer; CFS-CPML is below the plain PML at every R0 and
# thickness; the configuration of Figure 8 (0.5 wavelength, CFS-CPML, R0 = 1e-4) has |R| = 4.0e-6.
#
# **Hardware:** one NVIDIA GPU with at least 16 GB, the NVIDIA HPC SDK compiler `nvc`, double precision.
# **Runtime:** about 1 hour (38 forward runs of a 181^3 box plus one 361^3 reference).
#
# **Setup (Supplementary Section S5).** A central z-directed dipole with a Gaussian footprint (width 3 dx) excites a 100 MHz
# Blackman-Harris pulse in a 9.00 m vacuum cube: 181^3 points, dx = 0.05 m, fourth-order differences,
# dt = 0.08 ns, 50 ns, double precision. A receiver 1.0 m along +x records Ez. CPML layers of 30 cells
# (0.5 wavelength) or 60 cells (1.0 wavelength) are added outward, so the physical interior is fixed.
# An 18.0 m reference cube (361^3, no boundary return reaches the receiver during the record) gives E_ref; a PEC shell
# around the same interior gives the fully reflecting baseline. The residual is
# |R| = max|E_CPML - E_ref| / max|E_PEC - E_ref| over 20 ns <= t < 50 ns. Plain PML: kappa_max = 1, alpha_max = 0;
# CFS-CPML: kappa_max = 7, alpha_max/eps0 = 1e9 1/s; power 2.5 for sigma and kappa, linear alpha.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 16, "programs": ["nvc"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Setup

# %%
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")
os.environ.setdefault("DEVITO_LOGGING", "ERROR")

import json
import pathlib
import time

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, PMLParams, Footprint, WavefieldSliceParams, \
    Acquisition_MultiComponent_physical_space as Acquisition
from GeoHawk.simulations.maxwell.forward import MaxwellDevito, PECParams
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

OUT = pathlib.Path("out") / "4_4_cpml"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()

DX, DT, NT, F0, ORDER = 0.05, 8.0e-11, 625, 100e6, 4
N, N_REF = 181, 361                       # 9.00 m test box, 18.00 m reflection-free reference
SIGMA_SRC = 3 * DX
T_LATE = 250                              # 20 ns
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
PEC_ALL = PECParams(faces=FACES, width=2, sigma=1.0e6)
WIDTHS = (30, 60)                         # 0.5 and 1.0 wavelength (lambda = 3 m)
R0S = (0.5, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4)
STRETCH = {"plain": dict(kappa_max=1.0, kappa_power=2.5, a_max=0.0),
           "cfs": dict(kappa_max=7.0, kappa_power=2.5, a_max=1e9)}


def run(n, bc, nt=NT, slices=None):
    """One fp64 forward run of an n^3 vacuum box (odd n: exact centre node); Ez at +20 cells in x."""
    shape = (n, n, n)
    grid = Grid(shape=shape, spacing=(DX,) * 3, nt=nt, dt=DT)
    mat = MaterialGrid(epsilon=np.full(shape, epsilon_0), mu=np.full(shape, mu_0), sigma=np.zeros(shape),
                       spacing=(DX,) * 3)
    wav = create_blackman_harris_pulse(F0, DT, nt)
    c = n // 2 * DX
    src = Acquisition(locations=[[c, c, c]], waveforms={"Ez": np.asarray(wav)[:, None]}, dt=DT,
                      footprint=Footprint("gaussian", SIGMA_SRC, method="dense"))
    rec = Acquisition(locations=[[c + 20 * DX, c, c]], waveforms={"Ez": np.zeros((nt, 1))}, dt=DT)
    solver = MaxwellDevito(grid, mat, pde_type="cpml", space_order=ORDER, boundary_condition=bc, dtype="float64")
    res = solver.fwd(sparse_injections=[src], sparse_extractions=[rec],
                     **({"slice_extractions": [slices]} if slices else {}))
    return np.asarray(res.sparse_extractions[0].waveforms["Ez"], np.float64)[:, 0]

# %% [markdown]
# ## 2. Figure 7: residual versus R0
#
# The reference and PEC runs first, then 2 stretch configurations x 2 thicknesses x 9 targets.

# %%
truth = run(N_REF, [PEC_ALL])
pec = run(N, [PEC_ALL])
pec_amp = float(np.max(np.abs((pec - truth)[T_LATE:])))
print(f"PEC late-time residual amplitude {pec_amp:.4g} ({time.time() - T0:.0f} s)")
results = {}
for cfg, stretch in STRETCH.items():
    results[cfg] = {}
    for width in WIDTHS:
        results[cfg][str(width)] = {}
        for r0 in R0S:
            pml = PMLParams(width=width, faces=FACES, R_0=r0, power=2.5, n=1.0, **stretch)
            R = float(np.max(np.abs((run(N, [pml]) - truth)[T_LATE:])) / pec_amp)
            results[cfg][str(width)][f"{r0:g}"] = R
            print(f"[{cfg:5s} width {width} R0 {r0:g}] |R| = {R:.3e}   ({time.time() - T0:.0f} s)", flush=True)
(OUT / "box_results.json").write_text(json.dumps(results, indent=2))

# %% [markdown]
# ## 3. Figure 8: snapshots at 24, 32 and 40 ns
#
# The PEC box and the 0.5-wavelength CFS-CPML box (R0 = 1e-4), Ez on the central x-y plane.

# %%
T_IDX = (300, 400, 500)
GOOD = PMLParams(width=30, faces=FACES, R_0=1e-4, power=2.5, n=1.0, **STRETCH["cfs"])
snap = {}
for name, bc, pad in (("pec", [PEC_ALL], PEC_ALL.width), ("cpml", [GOOD], 30)):
    d = OUT / f"slices_{name}"
    d.mkdir(exist_ok=True)
    idx = N // 2 + pad
    run(N, bc, nt=550, slices=WavefieldSliceParams(components=["Ez"], time_snapshot_indexes=list(T_IDX),
                                                   spatial_slice_indexes={"z": [idx]}, spatial_step_interval=(1, 1, 1),
                                                   directory=str(d), base_filename="slice"))
    snap[name] = np.load(d / f"slice_Ez_z{idx}.npy")
    print(name, snap[name].shape)

# %% [markdown]
# ## 4. Figures 7 and 8

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

fig, ax = plt.subplots(figsize=(7.0, 5.6))
for width, col, wl in ((30, "#0072B2", "0.5$\\lambda$"), (60, "#D55E00", "1.0$\\lambda$")):
    for cfg, style, lab in (("plain", dict(ls=(0, (5, 4)), marker="o", mfc="none", mew=1.3, ms=6), "plain PML ($\\kappa\\!=\\!1$)"),
                            ("cfs", dict(ls="-", marker="s", mfc=col, ms=5.5), "$\\kappa_{\\max}\\!=\\!7$ + CFS")):
        d = results[cfg][str(width)]
        r0 = np.array([float(k) for k in d]); R = np.array(list(d.values())); o = np.argsort(r0)
        ax.plot(r0[o], R[o], color=col, lw=1.5, label=f"{wl} · {lab}", **style)
star = results["cfs"]["30"]["0.0001"]
ax.plot([1e-4], [star], "*", color="red", ms=15, mec="darkred", mew=0.6, zorder=5,
        label=f"Wavefield snapshot configuration ($|R|={star:.1e}$)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("prescribed reflection target $R_0$"); ax.set_ylabel("measured $|R|$")
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig8_cpml_residual.png", dpi=200)
plt.close(fig)

TOTAL, W, WP = N + 60, 30, PEC_ALL.width
L = (TOTAL - 1) * DX
pec_c = np.zeros((len(T_IDX), TOTAL, TOTAL))
pec_c[:, W - WP:W + N + WP, W - WP:W + N + WP] = snap["pec"]
xg, yg = np.meshgrid(np.arange(TOTAL) * DX, np.arange(TOTAL) * DX, indexing="ij")
far = np.hypot(xg - L / 2, yg - L / 2) > 0.75
fig, axes = plt.subplots(2, 3, figsize=(10.9, 7.4), sharex=True, sharey=True)
for col, t_ns in enumerate((24, 32, 40)):
    vmax = np.abs(pec_c[col][far]).max()
    for row, arr in enumerate((pec_c, snap["cpml"])):
        ax = axes[row, col]
        ax.imshow(arr[col].T, origin="lower", extent=(0, L, 0, L), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.add_patch(Rectangle((W * DX, W * DX), N * DX - DX, N * DX - DX, fc="none", ec="0.15", lw=1.1))
        if row == 1:
            for rect in ((0, 0, L, W * DX), (0, L - W * DX, L, W * DX), (0, W * DX, W * DX, L - 2 * W * DX),
                         (L - W * DX, W * DX, W * DX, L - 2 * W * DX)):
                ax.add_patch(Rectangle(rect[:2], rect[2], rect[3], fc="#2ca25f", ec="none", alpha=0.16))
        ax.set_title(f"({'abcdef'[row * 3 + col]}) {'PEC' if row == 0 else 'CFS-CPML'}, t = {t_ns} ns", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig9_snapshots.png", dpi=200)
plt.close(fig)

# %% [markdown]
# ## 5. Check against the paper
#
# The bounds of the text are checked as stated; the Figure 8 value with a relative tolerance of 10 %.

# %%
cfs30, cfs60 = results["cfs"]["30"].values(), results["cfs"]["60"].values()
below = all(results["cfs"][w][r] < results["plain"][w][r] for w in ("30", "60") for r in results["cfs"][w])
checks = [("max |R|, 0.5 wavelength CFS-CPML (< 4e-4)", max(cfs30), max(cfs30) < 4e-4),
          ("max |R|, 1.0 wavelength CFS-CPML (< 5e-6)", max(cfs60), max(cfs60) < 5e-6),
          ("CFS-CPML below plain PML at every R0 and thickness", float(below), below),
          ("|R| of the Figure 8 configuration (paper 4.0e-6, 10 %)", star, abs(star - 4.0e-6) <= 0.4e-6)]
for name, got, ok in checks:
    print(f"CHECK {name:58s} {got:.3e}  {'OK' if ok else 'DIFFERS'}")
print(f"total runtime {time.time() - T0:.0f} s")
assert all(ok for *_, ok in checks), "differs from the paper"
print("CHECK OK")
