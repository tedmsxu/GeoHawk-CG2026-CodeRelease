# %% [markdown]
# # Section 6: post-stack RTM of a complex 3D synthetic model (Figures 16 and 17)
#
# **Reproduces:** Section 6 of Xu, Irving & Holliger (CG2026): the synthetic model (SEG/EAGE salt body replaced by an air-filled cavity) and its
# migration background (Figure 16), and the post-stack RTM of the 13,225-trace survey with
# the selected configuration (Figure 17).
#
# **Paper values:** 13,225 traces; every trace advanced by 5.6 ns (the centre of the injected
# Blackman-Harris wavelet); 22nd-order spatial differences, Gaussian trace injection with
# sigma = 0.25 m along the acquisition axes, a soft aperture taper over the outer 15 % at each end of
# both acquisition axes; the image resolves the ground surface, the cavity roof and floor and a deep
# reflector near 23 m; the migration of all traces takes a stated time on one NVIDIA H100 (the operator
# time, i.e. the time march reported by Devito, without code generation and compilation).
#
# **Hardware:** one NVIDIA GPU with at least 24 GB, 32 GB of RAM, the NVIDIA HPC SDK compiler `nvc`.
# The migration itself runs on any such GPU; the **timing** belongs to an NVIDIA H100, so the timing
# CHECK is applied only when the GPU is an H100 (on another GPU the times are printed, not checked).
# It compares the operator time (Devito's "Operator `MaxwellPoststackRTM` ran in"), which excludes code
# generation and compilation; the paper's value was measured on an exclusive H100 node.
# **Runtime:** about 8 minutes on an H100, 22 minutes on an RTX 3090 (Figure 16 about 1 minute on the CPU).
#
# **Data:** the Zenodo dataset (DOI 10.5281/zenodo.24534734) unpacked into `cavity_gpr_data/` (or set `CG2026_DATA_DIR`): `data/`
# (13,225 traces), `model/eps_r.npz` (the true model) and `direct_wave_air.npy`. The forward modelling of
# the survey (several hundred GPU hours) is not run here; its script ships as `6_synthetic_acquire_data.py`.
# The 475 MB image is written to `CG2026_IMAGE_DIR` (default: this notebook's `out/6_synthetic_rtm/`).

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 24, "ram_gb": 32, "programs": ["nvc"]}
HW = require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Inputs

# %%
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")

import importlib
import json
import pathlib

import numpy as np

g = importlib.import_module("6_synthetic_common")
OUT = pathlib.Path("out") / "6_synthetic_rtm"
OUT.mkdir(parents=True, exist_ok=True)
IMAGE_DIR = pathlib.Path(os.environ.get("CG2026_IMAGE_DIR", str(OUT)))
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

N_SHOTS = g.check_inputs()
eps_r, N_AIR = g.load_model()
NX, NY, NZ = eps_r.shape
print(f"data {g.data_dir()}: {N_SHOTS} shots; model {NX} x {NY} x {NZ} cells of {g.DX} m, {N_AIR} air cells")

# %% [markdown]
# ## 2. Figure 16: the model and the migration background
#
# The background keeps the air layer exact and the air/ground interface sharp (both can be measured in
# the field); only the subsurface is smoothed by a 1 m Gaussian.

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import gaussian_filter
from skimage import measure

eps_mig = g.migration_background(eps_r, N_AIR)
DX = g.DX
LX, LY, LZ = NX * DX, NY * DX, NZ * DX
xc, yc = NX // 2, NY // 2
zsurf = int(np.argmax(eps_r[2, 2, :] > 1.5))
zcut = 130
norm = Normalize(vmin=1, vmax=9)
S = 3


def style(ax):
    ax.set_box_aspect((LX, LY, LZ * 1.6))
    ax.set_xlabel("x (m)", labelpad=2); ax.set_ylabel("y (m)", labelpad=2); ax.set_zlabel("z (m)", labelpad=2)
    ax.set_xlim(0, LX); ax.set_ylim(0, LY); ax.set_zlim(LZ, 0)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.97, 0.97, 0.98)); pane.set_edgecolor("0.85")
    ax.tick_params(labelsize=8, pad=0)


def quad(ax, plane, level, urange, vrange):
    u = np.arange(urange[0], urange[1], S); v = np.arange(vrange[0], vrange[1], S)
    U, V = np.meshgrid(u * DX, v * DX, indexing="ij"); W = np.full_like(U, level * DX)
    if plane == "x":
        tex = eps_r[level, urange[0]:urange[1]:S, vrange[0]:vrange[1]:S]; X, Y, Z = W, U, V
    elif plane == "y":
        tex = eps_r[urange[0]:urange[1]:S, level, vrange[0]:vrange[1]:S]; X, Y, Z = U, W, V
    else:
        tex = eps_r[urange[0]:urange[1]:S, vrange[0]:vrange[1]:S, level]; X, Y, Z = U, V, W
    ax.plot_surface(X, Y, Z, facecolors=cm.viridis(norm(tex)), shade=False, rstride=1, cstride=1,
                    linewidth=0, antialiased=False)


sub = gaussian_filter(eps_r[::2, ::2, ::2], sigma=1.2)
v_cav, f_cav, _, _ = measure.marching_cubes(sub[:, :, 40:], level=2.0, spacing=(2 * DX,) * 3)
v_cav[:, 2] += 40 * 2 * DX

fig = plt.figure(figsize=(14.5, 8.2))
gs = fig.add_gridspec(2, 3, width_ratios=[1.18, 1.0, 1.0], left=0.04, right=0.9, top=0.97, bottom=0.07,
                      wspace=0.38, hspace=0.30)
ax = fig.add_subplot(gs[0, 0], projection="3d")
quad(ax, "y", 0, (0, xc), (zsurf, NZ)); quad(ax, "y", 0, (xc, NX), (zcut, NZ))
quad(ax, "x", NX - 1, (yc, NY), (zsurf, NZ)); quad(ax, "x", NX - 1, (0, yc), (zcut, NZ))
quad(ax, "z", zsurf, (0, xc), (0, NY)); quad(ax, "z", zsurf, (xc, NX), (yc, NY))
quad(ax, "x", xc, (0, yc), (zsurf, zcut)); quad(ax, "y", yc, (xc, NX), (zsurf, zcut))
quad(ax, "z", zcut, (xc, NX), (0, yc))
style(ax); ax.view_init(elev=24, azim=-58)
ax.text2D(0.02, 0.92, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")
ax = fig.add_subplot(gs[1, 0], projection="3d")
tris = v_cav[f_cav]
nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
lum = 0.30 + 0.70 * np.abs(nrm @ np.array([-0.45, 0.6, -0.66]))
dpt = Normalize(tris[:, :, 2].mean(1).min(), tris[:, :, 2].mean(1).max())(tris[:, :, 2].mean(1))
cols = np.clip(lum[:, None] * np.array(matplotlib.colors.to_rgb("#d9a441"))[None, :] * (1 - 0.25 * dpt)[:, None], 0, 1)
ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, linewidth=0))
for s0, s1 in (((0, 0, 0), (LX, 0, 0)), ((0, 0, 0), (0, LY, 0)), ((LX, 0, 0), (LX, LY, 0)), ((0, LY, 0), (LX, LY, 0)),
               ((0, 0, LZ), (LX, 0, LZ)), ((0, 0, LZ), (0, LY, LZ)), ((LX, 0, LZ), (LX, LY, LZ)),
               ((0, LY, LZ), (LX, LY, LZ)), ((0, 0, 0), (0, 0, LZ)), ((LX, 0, 0), (LX, 0, LZ)),
               ((0, LY, 0), (0, LY, LZ)), ((LX, LY, 0), (LX, LY, LZ))):
    ax.plot(*zip(s0, s1), color="0.75", lw=0.6)
style(ax); ax.view_init(elev=20, azim=-58)
ax.text2D(0.02, 0.92, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")
for r, c, vol, xlab, cut2d, tag, title in (
        (0, 1, eps_r, "x (m)", lambda a: a[:, yc, :].T, "(c)", "true model"),
        (0, 2, eps_mig, "x (m)", lambda a: a[:, yc, :].T, "(e)", "migration model"),
        (1, 1, eps_r, "y (m)", lambda a: a[xc, :, :].T, "(d)", None),
        (1, 2, eps_mig, "y (m)", lambda a: a[xc, :, :].T, "(f)", None)):
    ax = fig.add_subplot(gs[r, c])
    sl = cut2d(vol)
    ax.imshow(sl, cmap="viridis", norm=norm, aspect="auto", extent=[0, sl.shape[1] * DX, sl.shape[0] * DX, 0])
    ax.set_xlabel(xlab, fontsize=9); ax.set_ylabel("z (m)", fontsize=9); ax.tick_params(labelsize=8)
    ax.text(0.02, 0.95, tag, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", color="white")
    if title:
        ax.set_title(title, fontsize=10)
cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=fig.axes, fraction=0.025, pad=0.02, shrink=0.8)
cb.set_label(r"relative permittivity $\varepsilon_r$", fontsize=10)
fig.savefig(OUT / "fig16_synthetic_model.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print(f"ground surface at z = {zsurf * DX:.2f} m; slices at x = y = {xc * DX:.1f} m")

# %% [markdown]
# ## 3. Data preparation
#
# 1. subtract the direct wave modelled in an air-only grid (tapered to zero over 50-60 ns); the
#    subtraction is accepted only if what it leaves in 0-10 ns is below 1e-5 of the direct-wave peak;
# 2. advance every trace by T0, the centroid of the sampled Blackman-Harris bell (one Fourier-domain shift);
# 3. no mute.

# %%
wf, rec, DT = g.load_zero_offset_cube()
NT = wf.shape[0]
wf, T0, RESIDUAL = g.remove_direct_wave_and_shift(wf, DT)
print(f"{wf.shape[1]} traces x {NT} samples, dt = {DT * 1e9:.4f} ns, record {NT * DT * 1e9:.0f} ns")
print(f"direct-wave residual in 0-10 ns: {RESIDUAL:.2e} of its peak; every trace advanced by T0 = {T0 * 1e9:.4f} ns")

# %% [markdown]
# ## 4. Post-stack RTM with the selected configuration
#
# Order 22, Gaussian injection with sigma = 0.25 m on the two acquisition axes (none along the
# surface normal), Tukey aperture taper alpha = 0.3, CFS-CPML of Section 4.4. The time is the wall
# time of the `poststack_rtm` call (code generation and compilation included), as in the paper.

# %%
CFG = g.CONFIGS["best"]
image, WALL = g.migrate(wf, rec, DT, eps_mig, CFG)
OPERATOR_S = g.LAST_OPERATOR_S
np.save(IMAGE_DIR / "image_best.npy", image)
print(f"migration: order {CFG['order']}, footprint {CFG['gaussian']} m, taper {CFG['taper']}: operator {OPERATOR_S:.1f} s, "
      f"poststack_rtm call {WALL:.0f} s; "
      f"image written to {IMAGE_DIR / 'image_best.npy'}")

# %% [markdown]
# ## 5. Figure 17
#
# Central x-z and y-z slices, muted above 4.7 m for display, one 96th-percentile clip for both
# panels. Blue dashed lines: the true cavity boundary (eps_r < 1.5 below the air layer). The arrows
# point at the event depths measured on this image (largest envelope peak inside the event's depth window).
#
# This is a quick-look of the migration slices. The paper's Figure 17 (B-scans (a, b) above the
# migration slices (c, d) at y = 33.5 m and x = 34.0 m) is drawn from the image written above by
# `python 6_synthetic_fig17.py` (CPU, about a minute).

# %%
disp = image * g.depth_taper(NZ).astype(np.float32)[None, None, :]
clip = g.display_clip(disp)
cavity = (eps_r < 1.5).astype(np.float32)
cavity[:, :, :N_AIR] = 0.0
rows = [("x (m)", lambda a: a[:, yc, :].T, lambda a, i: a[i, yc, :]),
        ("y (m)", lambda a: a[xc, :, :].T, lambda a, i: a[xc, i, :])]
WINDOWS = {"ground surface": (4.5, 6.0), "cavity roof": (10.0, 12.5), "cavity floor": (14.5, 17.0),
           "deep reflector": (21.5, 24.0)}
ARROWS = [  # (event, lateral position of the arrow tip in m, text position) for panels (a) and (b)
    [("ground surface", 55, (42, 2.0)), ("cavity roof", 38, (18, 8.5)), ("cavity floor", 40, (20, 20.0)),
     ("deep reflector", 55, (42, 19.5))],
    [("ground surface", 55, (42, 2.2)), ("cavity roof", 28, (10, 7.5)), ("cavity floor", 30, (12, 21.0)),
     ("deep reflector", 55, (42, 19.5))]]
depths = {}
fig, axes = plt.subplots(2, 1, figsize=(5.6, 8.6))
for p, (ax, (xlabel, cut, column)) in enumerate(zip(axes, rows)):
    sl = cut(disp)
    ax.imshow(sl, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=[0, sl.shape[1] * DX, sl.shape[0] * DX, 0])
    ax.axhline(g.ZR * DX, color="#D55E00", ls=":", lw=1.6)
    m = cut(cavity)
    ax.contour(np.arange(m.shape[1]) * DX, np.arange(m.shape[0]) * DX, m, levels=[0.5], colors="#56B4E9",
               linewidths=1.0, linestyles="--")
    for event, lat, xt in ARROWS[p]:
        z_ev = g.event_depth(column(disp, int(round(lat / DX))), *WINDOWS[event])
        depths[f"{'xz' if p == 0 else 'yz'} {event} at {lat} m"] = z_ev
        ax.annotate(event, xy=(lat, z_ev), xytext=xt, fontsize=8, color="w",
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="w"))
    ax.set_xlabel(xlabel); ax.set_ylabel("depth z (m)")
    ax.text(0.02, 0.98, f"({'ab'[p]})", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left", color="w")
fig.tight_layout()
fig.savefig(OUT / "fig17_synthetic_rtm.png", dpi=170)
plt.close(fig)
print(json.dumps(depths, indent=2))

# %% [markdown]
# ## 6. Check against the paper
#
# Besides the values quoted in the text, the image is compared with the paper's image (the central
# slices of the H100 run of 2026-10-08 ship as `6_synthetic_rtm_paper_slices.npz`). The paper image was
# made with an earlier library version; changes since then to the CPML damping profile, the
# staggered-grid coordinates and the station coordinates may move the image slightly, so the
# correlation is required to be high, not 1.

# %%
paper = np.load("6_synthetic_rtm_paper_slices.npz")
corr_xz = g.correlation(image[:, yc, :], paper["xz"])
corr_yz = g.correlation(image[xc, :, :], paper["yz"])
paper_disp_xz = paper["xz"] * g.depth_taper(NZ)[None, :]
deep_paper = g.event_depth(paper_disp_xz[550, :], *WINDOWS["deep reflector"])
results = {"n_traces": int(wf.shape[1]), "T0_ns": T0 * 1e9, "direct_wave_residual": RESIDUAL, "wall_s": WALL,
           "operator_s": OPERATOR_S,
           "gpu": HW["gpus"], "event_depths_m": depths, "deep_reflector_paper_image_m": deep_paper,
           "corr_xz_vs_paper": corr_xz, "corr_yz_vs_paper": corr_yz, "streak_fraction": g.streak_fraction(image),
           "streak_fraction_paper": float(paper["streak"])}
(OUT / "results.json").write_text(json.dumps(results, indent=2))
deep = depths["xz deep reflector at 55 m"]
on_h100 = any("H100" in name for name, _ in HW["gpus"])
print(f"CHECK traces              {results['n_traces']}   (paper 13,225)")
print(f"CHECK time zero           {T0 * 1e9:.2f} ns   (paper 5.6 ns; tolerance 0.05 ns)")
print(f"CHECK deep reflector      {deep:.2f} m at x = 55 m   (paper text: near 23 m, tolerance 0.5 m; paper image measured the same way: {deep_paper:.2f} m, tolerance 0.2 m)")
print(f"CHECK surface             {depths['xz ground surface at 55 m']:.2f} m   (model surface {zsurf * DX:.2f} m; tolerance 0.15 m)")
print(f"CHECK image vs paper      corr x-z {corr_xz:.6f}, y-z {corr_yz:.6f}   (tolerance > 0.95)")
print(f"CHECK streak fraction     {results['streak_fraction']:.4f}   (paper image {results['streak_fraction_paper']:.4f})")
# the paper's operator time on one exclusive H100 node, s: Devito's own timing of the migration operator,
# without model setup and code compilation (cluster/6_synthetic_timing_h100.sbatch, job 66708363: 193.38 s and
# 193.45 s on GeoHawk a6f8f0d)
PAPER_OPERATOR_S = 193.0
TOL_TIME = 0.15
paper_txt = "pending" if PAPER_OPERATOR_S is None else f"{PAPER_OPERATOR_S:.0f} s"
if on_h100 and PAPER_OPERATOR_S is not None:
    print(f"CHECK migration operator  {OPERATOR_S:.1f} s on an H100   (paper {paper_txt} on one H100; tolerance 15 %; "
          f"poststack_rtm call {WALL:.0f} s)")
else:
    why = "not an H100" if not on_h100 else "paper value pending"
    print(f"      migration operator  {OPERATOR_S:.1f} s   (paper {paper_txt} on one H100; not checked: {why}; "
          f"poststack_rtm call {WALL:.0f} s)")
assert results["n_traces"] == 13225
assert abs(T0 * 1e9 - 5.6) < 0.05
assert abs(deep - 23.0) <= 0.5 and abs(deep - deep_paper) <= 0.2
assert abs(depths["xz ground surface at 55 m"] - zsurf * DX) < 0.15
assert corr_xz > 0.95 and corr_yz > 0.95
if on_h100 and PAPER_OPERATOR_S is not None:
    assert abs(OPERATOR_S - PAPER_OPERATOR_S) / PAPER_OPERATOR_S < TOL_TIME
print("CHECK OK")
