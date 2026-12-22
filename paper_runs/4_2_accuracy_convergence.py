# %% [markdown]
# # Section 4.1: accuracy and convergence against exact solutions (Figures 5 and 6)
#
# In saved outputs, the error curves are now Figure 5 and the convergence panels are now Figure 6.
#
# **Reproduces:** Section 4.1 of Xu, Irving & Holliger (CG2026), Figure 5 (waveform error versus
# source-receiver distance) and Figure 6 (convergence in the conductive medium, double precision).
# Figure 5 also carries the gprMax 4.0.0 order-2 curves of Section 4.2: they are computed here from the
# gprMax traces written by `4_3_crossval_gprmax` (shipped in `out/4_3_crossval_gprmax/traces.npz`).
#
# **Paper values:**
# - Figure 5, lossless medium at 5 m: relative L2 error 2.15 % at order 2 and 0.14 % at order 22;
#   close to the source (below 1 m) up to about 40 % at order 2 and 34 % at order 22.
# - Figure 5: the gprMax and GeoHawk order-2 curves nearly overlap (they differ by at most about 0.01
#   percentage points).
# - Figure 6a, fixed Courant number S = 0.35: standing-wave slope 2.04.
# - Figure 6b, fixed time step: spatial slopes 1.97, 3.91 and 7.04 for orders 2, 4 and 8 (order 8 fitted
#   between 12 and 24 points per wavelength); temporal error floor near 5e-8.
#
# **Hardware:** one CPU node with at least 48 cores and 400 GB of RAM (the paper used two AMD EPYC 7402,
# 48 cores, 512 GB). Devito's OpenMP backend with GCC. **Runtime:** about 15 minutes.
#
# **Setup.** Figure 5: a z-directed Hertzian dipole driven by a 100 MHz Blackman-Harris pulse at
# (7.5, 7.5, 7.525) m in a 15 m cube (300^3 cells, dx = 0.05 m, dt = 0.04 ns, 750 steps = 30 ns), receivers on the +x
# axis from 0.05 to 5 m, vacuum and a conductive medium (sigma = 3.34 mS/m). The source acts dt/2 after
# its nominal time stamp (Section 4.1), so each trace is advanced by dt/2 before it is
# compared with the exact solution. Source and receivers lie on staggered Ez nodes.
# The conductive reference uses 2048 samples including zero padding (Supplementary Section S3.2).
# There is no fitted shift or amplitude. Section S3.3 specifies both standing-wave tests.
# Figure 6: the same 15 m box and medium (sigma = 3.34 mS/m), refined at S = 0.35 from 6 to 96 points per
# 3 m wavelength, with a source-free standing wave (exact E and H seed); and a
# 4 m x 3 m x 3 m box with a 1 m wavelength refined from 6 to 48 points per wavelength at the fixed small
# time step of 3072 points per wavelength, standing wave only. Double precision, no absorbing boundary.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"cpu_cores": 48, "ram_gb": 400, "programs": ["gcc"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Setup
#
# This notebook runs on the CPU, as in the paper: the Devito backend is set to OpenMP here, overriding
# any GPU setting of the environment.

# %%
import os
NCORES = len(os.sched_getaffinity(0))
os.environ.update({"DEVITO_LANGUAGE": "openmp", "DEVITO_PLATFORM": "cpu64", "DEVITO_ARCH": "gcc",
                   "DEVITO_LOGGING": "ERROR", "OMP_NUM_THREADS": str(NCORES),
                   "OMP_PROC_BIND": "true", "OMP_PLACES": "cores"})

import json
import pathlib
import time

import numpy as np
from scipy.constants import epsilon_0, mu_0

from GeoHawk.containers import Grid, Acquisition_MultiComponent_physical_space as Acquisition, PlaneWaveInjection
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.simulations.maxwell.benchmark import HertzianDipole3D, LossyHertzianDipole3D
from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse

C0 = 1.0 / np.sqrt(epsilon_0 * mu_0)
SIGMA = 3.34e-3                                # conductive medium (S/m)
OUT = pathlib.Path("out") / "4_2_accuracy_convergence"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
print(f"OpenMP on {NCORES} cores")


def exact_dipole(sigma):
    return (HertzianDipole3D(epsilon=epsilon_0, mu=mu_0) if sigma == 0.0
            else LossyHertzianDipole3D(epsilon=epsilon_0, mu=mu_0, sigma=sigma))


def analytic_gather(shape, dx, dt, nt, wav, src_loc, rec_locs, sigma, npad):
    """Exact dipole Ez [nt, nrec] at rec_locs, evaluated on a zero-padded axis (no FFT wrap-around)."""
    npad = max(npad, 1 << int(np.ceil(np.log2(2 * nt))))
    grid_pad = Grid(shape=shape, spacing=(dx,) * 3, nt=npad, dt=dt)
    wpad = np.zeros(npad)
    wpad[:nt] = np.asarray(wav).ravel()
    src = Acquisition(locations=[list(src_loc)], waveforms={"Ez": wpad[:, None]}, dt=dt)
    rec = Acquisition(locations=rec_locs, waveforms={"Ez": np.zeros((npad, len(rec_locs)))}, dt=dt)
    ana = exact_dipole(sigma).evaluate_Ez(grid_pad, src, rec, update_receivers=False)["waveforms"]
    return np.asarray(ana, np.float64)[:nt]


def spectral_shift(x, frac):
    """Advance x by `frac` samples (x[n] -> x((n + frac) dt)); exact for a band-limited record."""
    f = np.fft.rfftfreq(x.shape[0], d=1.0)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(2j * np.pi * f * frac)[:, None], n=x.shape[0], axis=0)


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def slope(x, y, sel=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(y) & (y > 3e-14)
    x, y = x[m], y[m]
    if sel is not None:
        x, y = x[sel[0]:sel[1]], y[sel[0]:sel[1]]
    return float(-np.polyfit(np.log(x), np.log(y), 1)[0])        # error ~ ppw^-slope

# %% [markdown]
# ## 2. Figure 5: waveform error versus distance, orders 2 and 22
#
# One forward run per order and medium. Each FDTD trace is advanced by dt/2 (the prescribed source
# timing, Section 4.1) and compared with the exact dipole field at the same receiver.
#
# The source and the receivers sit on Ez samples, z = (k + 1/2) dx: a point between two samples is linearly
# interpolated over the two neighbouring Ez samples, which is a different source than the ideal point dipole
# of the analytic reference.

# %%
DX, SHAPE, DT, NT, F0 = 0.05, (300, 300, 300), 4.0e-11, 750, 100e6
R_REC = np.round(np.concatenate([np.arange(0.05, 0.51, 0.05), np.arange(0.75, 5.01, 0.25)]), 2)
centre = np.array(SHAPE) * DX / 2.0 + np.array([0.0, 0.0, DX / 2])   # z on the Ez sample (k + 1/2) dx
wav6 = create_blackman_harris_pulse(F0, DT, NT)
rec_locs6 = [[centre[0] + r, centre[1], centre[2]] for r in R_REC]
fig6 = {"r_m": R_REC.tolist()}
for medium, sigma in (("lossless", 0.0), ("conductive", SIGMA)):
    ana = analytic_gather(SHAPE, DX, DT, NT, wav6, centre, rec_locs6, sigma, 2048)
    for order in (2, 22):
        grid = Grid(shape=SHAPE, spacing=(DX,) * 3, nt=NT, dt=DT)
        mat = MaterialGrid(epsilon=np.full(SHAPE, epsilon_0), mu=np.full(SHAPE, mu_0),
                           sigma=np.full(SHAPE, sigma), spacing=(DX,) * 3)
        src = Acquisition(locations=[list(centre)], waveforms={"Ez": wav6[:, None]}, dt=DT)
        rec = Acquisition(locations=rec_locs6, waveforms={"Ez": np.zeros((NT, len(R_REC)))}, dt=DT)
        solver = MaxwellDevito(grid, mat, pde_type="cpml", space_order=order, pml=None)
        res = solver.fwd(sparse_injections=[src], sparse_extractions=[rec])
        ez = spectral_shift(np.asarray(res.sparse_extractions[0].waveforms["Ez"], np.float64), +0.5)
        err = [rel_l2(ez[:, i], ana[:, i]) for i in range(len(R_REC))]
        fig6[f"{medium}_o{order}"] = err
        print(f"[{medium} order {order:2d}] error at 0.05 m {err[0] * 100:.1f} %, "
              f"max below 1 m {max(e for e, r in zip(err, R_REC) if r < 1) * 100:.1f} %, at 5 m {err[-1] * 100:.3f} %")

# The gprMax 4.0.0 order-2 curves (Section 4.2). gprMax ran the same scene on its own time step
# (dt = 3.999998e-11 s, 752 samples); its traces are converted by the two source conventions of Section 4.2
# (multiply by 1/dx, delay by dt/4), then registered and compared exactly like GeoHawk's. For the overlap
# check, GeoHawk's order-2 traces on gprMax's time step (written by the same notebook) are compared the same way.
CROSS = pathlib.Path("out") / "4_3_crossval_gprmax" / "traces.npz"
cross = np.load(CROSS)
DT_GM, R_GM = float(cross["dt"]), np.asarray(cross["r"])
keep_gm = R_GM <= 5.0 + 1e-9
NT_GM = int(round(30e-9 / DT_GM))
wav_gm = create_blackman_harris_pulse(F0, DT_GM, NT_GM)
rec_gm = [[centre[0] + r, centre[1], centre[2]] for r in R_GM[keep_gm]]
fig6["r_gprmax_m"] = R_GM[keep_gm].tolist()
for medium, sigma in (("lossless", 0.0), ("conductive", SIGMA)):
    ana = analytic_gather(SHAPE, DX, DT_GM, NT_GM, wav_gm, centre, rec_gm, sigma, 2048)
    gm = spectral_shift(np.asarray(cross[f"gprmax_{medium}"], np.float64)[:NT_GM, keep_gm] / DX, -0.25)
    gh = np.asarray(cross[f"geohawk_{medium}"], np.float64)[:NT_GM, keep_gm]
    for name, tr in (("gprmax_o2", gm), ("geohawk_o2_gprmax_dt", gh)):
        tr = spectral_shift(tr, +0.5)
        fig6[f"{medium}_{name}"] = [rel_l2(tr[:, i], ana[:, i]) for i in range(tr.shape[1])]
    gap = max(abs(a - b) for a, b in zip(fig6[f"{medium}_gprmax_o2"], fig6[f"{medium}_geohawk_o2_gprmax_dt"])) * 100
    fig6[f"{medium}_gprmax_geohawk_o2_max_gap_pp"] = gap
    print(f"[{medium} gprMax order 2] error at 5 m {fig6[f'{medium}_gprmax_o2'][-1] * 100:.3f} %; "
          f"largest gap to GeoHawk order 2 on the same time step {gap:.4f} percentage points")
(OUT / "fig6_errors.json").write_text(json.dumps(fig6, indent=1))

# %% [markdown]
# ## 3. Figure 6a: fixed Courant number, order 2
#
# The 15 m box at S = 0.35, refined from 6 to 96 points per 3 m wavelength. Standing wave: the exact
# conductive-medium standing wave seeded in both fields (`PlaneWaveInjection(kind="standing_mode")`: Ez at
# t = 0, the exact Hy at t = -dt/2), compared with the analytic trace at a mid-domain antinode. No fits.

# %%
LAM, S, L15, N_WAVE = 3.0, 0.35, 15.0, 5
PPW_CC = (6, 12, 24, 48, 72, 96)


def make_solver(shape, dx, nt, dt, sigma, order):
    grid = Grid(shape=shape, spacing=(dx,) * 3, nt=nt, dt=dt)
    mat = MaterialGrid(epsilon=np.full(shape, epsilon_0), mu=np.full(shape, mu_0),
                       sigma=np.full(shape, sigma), spacing=(dx,) * 3)
    return grid, MaxwellDevito(grid, mat, pde_type="cpml", space_order=order, pml=None, dtype="float64")


def standing_wave_error(n_shape, dx, dt, lx, lam, n_wave, sigma, order, xr, d_min):
    """Relative L2 error of the source-free standing wave at the receiver xr (exact E and H seed)."""
    k = 2 * n_wave * np.pi / ((n_shape[0] + 1) * dx)          # discrete Dirichlet eigenmode
    omega, gamma = C0 * k, sigma / (2 * epsilon_0)
    omega_d = np.sqrt(omega ** 2 - gamma ** 2)
    phase = k * dx - 0.5 * np.pi
    nt = min(int(round((2 * np.pi / omega) / dt)), int(0.95 * d_min / C0 / dt))
    grid, solver = make_solver(n_shape, dx, nt, dt, sigma, order)
    cy, cz = dx * (n_shape[1] // 2), dx * (n_shape[2] // 2)
    rec = Acquisition(locations=[[xr, cy, cz]], waveforms={"Ez": np.zeros((nt, 1))}, dt=dt)
    res = solver.fwd(wavefield_injections=[PlaneWaveInjection(component="Ez", k=(k, 0.0, 0.0),
                                                               kind="standing_mode", phase=phase, partner="Hy")],
                     sparse_extractions=[rec])
    ez = np.asarray(res.sparse_extractions[0].waveforms["Ez"], np.float64)[1:, 0]   # level 0 is never written
    t = np.arange(1, nt) * dt
    A = np.exp(-gamma * t) * (np.cos(omega_d * t) - gamma / omega_d * np.sin(omega_d * t))
    return rel_l2(ez, np.cos(k * xr + phase) * A)


def cc_standing(ppw, order):
    dx = LAM / ppw
    dt = S * dx / C0
    n = int(round(L15 / dx))
    c = dx * (n // 2)
    xr = round((L15 / 2 - LAM / 4) / dx) * dx
    return standing_wave_error((n, n, n), dx, dt, L15, LAM, N_WAVE, SIGMA, order, xr, min(xr, L15 - xr, c, c))


fig7a = {"ppw": list(PPW_CC), "standing": []}
for p in PPW_CC:
    fig7a["standing"].append(cc_standing(p, 2))
    print(f"[S = 0.35, order 2, {p:3d} ppw] standing wave {fig7a['standing'][-1]:.3e}   ({time.time() - T0:.0f} s)",
          flush=True)
fig7a["slope_standing"] = slope(PPW_CC, fig7a["standing"])
(OUT / "fig7a.json").write_text(json.dumps(fig7a, indent=1))
print(f"slope: standing wave {fig7a['slope_standing']:.2f}")

# %% [markdown]
# ## 4. Figure 6b: fixed time step, orders 2, 4 and 8
#
# A 4 m x 3 m x 3 m box, wavelength 1 m, refined from 6 to 48 points per wavelength while the time step
# stays at the Courant step of 3072 points per wavelength. The O(dt^2) temporal error is then a fixed
# floor and each order shows its spatial slope until it reaches that floor.

# %%
LAM_B, PPW_B, PPW_REF, LX, LT, NW_B = 1.0, (6, 12, 24, 48), 3072, 4.0, 3.0, 4
DT_FIXED = S * (LAM_B / PPW_REF) / C0


def sp_standing(ppw, order):
    dx = LAM_B / ppw
    nx, ntr = int(round(LX / dx)), int(round(LT / dx))
    c = dx * (ntr // 2)
    xr = round((LX / 2 - LAM_B / 4) / dx) * dx
    return standing_wave_error((nx, ntr, ntr), dx, DT_FIXED, LX, LAM_B, NW_B, SIGMA, order, xr,
                               min(xr, LX - xr, c, c))


fig7b = {"ppw": list(PPW_B), "dt_fixed_s": DT_FIXED}
for order in (2, 4, 8):
    fig7b[f"o{order}"] = [sp_standing(p, order) for p in PPW_B]
    print(f"[fixed dt, order {order}] errors", ["%.3e" % e for e in fig7b[f"o{order}"]], f"({time.time() - T0:.0f} s)",
          flush=True)
fig7b["slope_o2"] = slope(PPW_B, fig7b["o2"])
fig7b["slope_o4"] = slope(PPW_B, fig7b["o4"])
fig7b["slope_o8"] = slope(PPW_B, fig7b["o8"], sel=(1, 3))      # 12 -> 24 points per wavelength
fig7b["floor"] = fig7b["o8"][-1]
(OUT / "fig7b.json").write_text(json.dumps(fig7b, indent=1))
print(f"slopes: order 2 {fig7b['slope_o2']:.2f}, order 4 {fig7b['slope_o4']:.2f}, order 8 {fig7b['slope_o8']:.2f};"
      f" floor {fig7b['floor']:.2e}")

# %% [markdown]
# ## 5. Figures 5 and 6

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

fig, ax = plt.subplots(figsize=(5.2, 4.9))
nearfar = C0 / F0 / (2 * np.pi)
ax.axvspan(0.043, nearfar, color="#D55E00", alpha=0.07, zorder=0)
ax.axvspan(nearfar, 5.9, color="#2ca25f", alpha=0.08, zorder=0)
ax.axvline(nearfar, color="0.55", lw=0.9, ls="--")
for order, col in ((22, "#0072B2"), (2, "#009E73")):
    for medium, ls in (("lossless", "-"), ("conductive", "--")):
        ax.plot(R_REC, np.array(fig6[f"{medium}_o{order}"]) * 100, ls=ls, marker="o", mfc="none", color=col,
                ms=5 if order == 22 else 7, label=f"GeoHawk (order {order}), {medium}")
for medium, ms in (("lossless", 8), ("conductive", 5.5)):
    ax.plot(fig6["r_gprmax_m"], np.array(fig6[f"{medium}_gprmax_o2"]) * 100, lw=0, marker="*", ms=ms,
            color="#D00000", alpha=1.0 if medium == "lossless" else 0.75, zorder=4,
            label=f"gprMax (order 2), {medium}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.043, 5.9)
ax.set_xlabel("source-receiver distance $r$ (m)"); ax.set_ylabel("relative $L_2$ waveform error (%)")
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig6_error_curves.png", dpi=200)
plt.close(fig)

fig, (axa, axb) = plt.subplots(2, 1, figsize=(5.2, 7.9))
axa.plot(PPW_CC, fig7a["standing"], "-o", color="#0072B2", label="standing wave (source-free), order 2")
axa.text(30, 1.0e-2, f"slope {fig7a['slope_standing']:.2f} (expected 2)", fontsize=8, color="#0072B2")
for order, col in ((2, "#000000"), (4, "#0072B2"), (8, "#009E73")):
    axb.plot(PPW_B, fig7b[f"o{order}"], "-o", color=col, label=f"order {order} (slope {fig7b[f'slope_o{order}']:.2f})")
axb.axhline(fig7b["floor"], color="0.45", lw=1, ls="--", alpha=0.7)
for ax, tag, ppw in ((axa, "(a)", PPW_CC), (axb, "(b)", PPW_B)):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", ls=":", alpha=0.35)
    # label the sampled points per wavelength only (log-axis minor labels overlap on a narrow decade)
    ax.xaxis.set_major_locator(FixedLocator(ppw)); ax.set_xticklabels([str(p) for p in ppw])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("points per wavelength"); ax.set_ylabel("relative $L_2$ error")
    ax.legend(fontsize=8.5, loc="lower left")
    ax.text(0.97, 0.96, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="right")
fig.tight_layout()
fig.savefig(OUT / "fig7_convergence.png", dpi=200)
plt.close(fig)

# %% [markdown]
# ## 6. Check against the paper
#
# Tolerances: error percentages within 20 % of the paper's value (they are single numbers read from one
# run); slopes within 0.15 (0.3 for the order-8 slope, fitted on two points); the floor within a factor 2.

# %%
near = R_REC < 1.0
checks = [
    ("Fig. 5 lossless order 2 at 5 m (%)", fig6["lossless_o2"][-1] * 100, 2.15, "rel", 0.20),
    ("Fig. 5 lossless order 22 at 5 m (%)", fig6["lossless_o22"][-1] * 100, 0.14, "rel", 0.20),
    ("Fig. 5 lossless order 2, max below 1 m (%)", max(np.array(fig6["lossless_o2"])[near]) * 100, 40.0, "rel", 0.20),
    ("Fig. 5 lossless order 22, max below 1 m (%)", max(np.array(fig6["lossless_o22"])[near]) * 100, 34.0, "rel", 0.20),
    ("Fig. 5 gprMax vs GeoHawk order 2, lossless gap (pp)", fig6["lossless_gprmax_geohawk_o2_max_gap_pp"], 0.0100, "abs", 0.01),
    ("Fig. 5 gprMax vs GeoHawk order 2, conductive gap (pp)", fig6["conductive_gprmax_geohawk_o2_max_gap_pp"], 0.0089, "abs", 0.01),
    ("Fig. 6a standing-wave slope", fig7a["slope_standing"], 2.04, "abs", 0.15),
    ("Fig. 6b order-2 spatial slope", fig7b["slope_o2"], 1.97, "abs", 0.15),
    ("Fig. 6b order-4 spatial slope", fig7b["slope_o4"], 3.91, "abs", 0.15),
    ("Fig. 6b order-8 spatial slope", fig7b["slope_o8"], 7.04, "abs", 0.30),
    ("Fig. 6b temporal error floor", fig7b["floor"], 5e-8, "factor", 2.0),
]
bad = []
for name, got, paper, kind, tol in checks:
    ok = (abs(got - paper) <= tol * abs(paper) if kind == "rel" else
          abs(got - paper) <= tol if kind == "abs" else paper / tol <= got <= paper * tol)
    print(f"CHECK {name:48s} {got:10.4g}   (paper {paper:g}; {kind} tolerance {tol:g})  {'OK' if ok else 'DIFFERS'}")
    if not ok:
        bad.append(name)
(OUT / "checks.json").write_text(json.dumps({n: g for n, g, *_ in checks}, indent=1))
print(f"total runtime {time.time() - T0:.0f} s")
assert not bad, f"differs from the paper: {bad}"
print("CHECK OK")
