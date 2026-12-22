# %% [markdown]
# # Appendix A: numerical choices for post-stack RTM (Figure A.1)
#
# **Reproduces:** Appendix A of Xu, Irving & Holliger (CG2026) and its Figure A.1: three migrations of
# the Section 6 survey that differ from the selected configuration in the spatial order, the
# injection footprint, or both. All three use the aperture taper:
#
# | panel | spatial order | trace injection |
# |---|---|---|
# | (a) | 4 | point |
# | (b) | 22 | point |
# | (c) | 4 | Gaussian, sigma = 0.25 m on the acquisition axes |
#
# The fourth combination, order 22 with Gaussian injection, is Figure 16 (notebook `6_synthetic_rtm`).
#
# **Paper statements:** with fourth-order differences, oscillatory bands surround the cavity and
# obscure the deep reflector (a); order 22 suppresses this ringing (b); point injection on the 0.5 m
# lattice leaves diagonal streaks across the reflecting interfaces (b), which Gaussian injection
# substantially suppresses (a, c). The checks below measure the streaks with the streak fraction of
# the paper's footprint study (high-wavenumber energy in the +-45 deg sectors of the x-z image spectrum)
# and compare each image with the one the paper used.
#
# **Hardware:** one NVIDIA GPU with at least 24 GB, 32 GB of RAM, the NVIDIA HPC SDK compiler `nvc`.
# **Runtime:** 26 minutes on one Quadro RTX 8000 (measured: 267 s, 750 s and 442 s for the three
# migrations, plus reading the data); shorter on an A100 or H100.
#
# **Data:** as `6_synthetic_rtm` (`cavity_gpr_data/` or `CG2026_DATA_DIR`). Images (475 MB each) go to
# `CG2026_IMAGE_DIR` (default: this notebook's `out/A_rtm_choices/`).

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 24, "ram_gb": 32, "programs": ["nvc"]}
HW = require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Inputs and data preparation (identical to Section 6)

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
OUT = pathlib.Path("out") / "A_rtm_choices"
OUT.mkdir(parents=True, exist_ok=True)
IMAGE_DIR = pathlib.Path(os.environ.get("CG2026_IMAGE_DIR", str(OUT)))
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

g.check_inputs()
eps_r, N_AIR = g.load_model()
eps_mig = g.migration_background(eps_r, N_AIR)
wf, rec, DT = g.load_zero_offset_cube()
wf, T0, RESIDUAL = g.remove_direct_wave_and_shift(wf, DT)
print(f"{wf.shape[1]} traces, T0 = {T0 * 1e9:.4f} ns, direct-wave residual {RESIDUAL:.2e}")

# %% [markdown]
# ## 2. Three migrations

# %%
PANELS = [("o4_point_taper", "order 4, point injection"),
          ("o22_point_taper", "order 22, point injection"),
          ("o4_gauss_taper", "order 4, Gaussian injection")]
slices, walls, streaks = {}, {}, {}
for cfg, title in PANELS:
    img, walls[cfg] = g.migrate(wf, rec, DT, eps_mig, g.CONFIGS[cfg])
    np.save(IMAGE_DIR / f"image_{cfg}.npy", img)
    streaks[cfg] = g.streak_fraction(img)
    disp = img * g.depth_taper(img.shape[2]).astype(np.float32)[None, None, :]
    slices[cfg] = (img[:, img.shape[1] // 2, :].copy(), disp[:, disp.shape[1] // 2, :].T.copy(), g.display_clip(disp))
    print(f"{cfg}: {walls[cfg]:.0f} s, streak fraction {streaks[cfg]:.4f}")
    del img, disp

# %% [markdown]
# ## 3. Figure A.1
#
# Central x-z slice, muted above 4.7 m for display; each panel is clipped at its own 96th percentile.

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(3, 1, figsize=(5.6, 11.4), sharex=True)
for ax, (cfg, title), tag in zip(axes, PANELS, "abc"):
    _, sl, clip = slices[cfg]
    ax.imshow(sl, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=[0, sl.shape[1] * g.DX, sl.shape[0] * g.DX, 0])
    ax.axhline(g.ZR * g.DX, color="#D55E00", ls=":", lw=1.4)
    ax.set_title(title, fontsize=10); ax.set_ylabel("depth z (m)")
    ax.text(0.02, 0.98, f"({tag})", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left", color="w")
axes[-1].set_xlabel("x (m)")
fig.tight_layout()
fig.savefig(OUT / "fig18_rtm_choices.png", dpi=200)
plt.close(fig)

# %% [markdown]
# ## 4. Check against the paper
#
# The paper's three images (made with an earlier library version, shipped as central slices in
# `A_rtm_choices_paper_slices.npz`) are the reference. Later changes to the CPML damping profile,
# the staggered-grid coordinates and the station coordinates may move the images slightly, so the
# correlation is required to be high, not 1.

# %%
paper = np.load("A_rtm_choices_paper_slices.npz")
results = {"T0_ns": T0 * 1e9, "wall_s": walls, "streak_fraction": streaks, "gpu": HW["gpus"],
           "streak_fraction_paper": {k: float(paper[f"{k}_streak"]) for k, _ in PANELS},
           "corr_xz_vs_paper": {k: g.correlation(slices[k][0], paper[f"{k}_xz"]) for k, _ in PANELS}}
(OUT / "results.json").write_text(json.dumps(results, indent=2))
for k, title in PANELS:
    print(f"CHECK ({title}) image vs paper: corr x-z {results['corr_xz_vs_paper'][k]:.6f} (tolerance > 0.95); "
          f"streak fraction {streaks[k]:.4f} (paper image {results['streak_fraction_paper'][k]:.4f})")
r_inj = streaks["o4_point_taper"] / streaks["o4_gauss_taper"]
print(f"CHECK Gaussian injection suppresses the streaks: (a)/(c) = {r_inj:.1f} (paper images "
      f"{results['streak_fraction_paper']['o4_point_taper'] / results['streak_fraction_paper']['o4_gauss_taper']:.1f}; required > 2)")
assert all(v > 0.95 for v in results["corr_xz_vs_paper"].values())
assert r_inj > 2
print("CHECK OK")
