# %% [markdown]
# # Supplementary S4: relative source timing in the gprMax comparison
#
# **Reproduces:** Supplementary Section S4 of Xu, Irving & Holliger (CG2026) (Figure S2).
# Both solvers advance with the same step dt of about 0.04 ns, but build their derivative source
# pulses at different sampling intervals: GeoHawk at delta = dt, the gprMax excitation file at
# delta = 0.02 ns, about dt/2. A forward difference over delta represents the derivative at the
# midpoint of its interval, D_delta B(t) = B'(t + delta/2) + O(delta^2), so at the common injection
# time gprMax uses a pulse value about dt/4 later than GeoHawk. Its traces lead GeoHawk's by dt/4.
#
# The fit below checks the source conventions independently. The comparison in Section 4.2
# uses the prescribed scale and delay from Equation (S38), with no fitted parameters.
# This notebook (1) draws the timing figure, (2) checks the midpoint identity numerically on the
# 100 MHz Blackman-Harris window, and (3) measures the offset directly on the code-to-code traces of
# notebook `4_3_crossval_gprmax`: one global shift and one global scale fitted to map the gprMax traces
# onto GeoHawk's, with no analytical solution involved.
#
# **Paper values:** relative advance dt/4 (a fitted shift of -0.25 samples); amplitude factor 1/dx = 20.
#
# **Hardware:** CPU only (any machine). **Needs:** `out/4_3_crossval_gprmax/traces.npz`, written by
# notebook `4_3_crossval_gprmax` (run it first). **Runtime:** under a minute.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"cpu_cores": 1}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. The timing figure

# %%
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = "S4_gprmax_source_timing"
OUT = pathlib.Path("out") / NAME
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#68717A"
fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
ax.set_title("Source sampling and injection time", loc="left", fontsize=11, pad=13)
ax.set_xlim(-.43, 1.13); ax.set_ylim(-.18, 1.12); ax.axis("off")
ax.axvline(.5, ymin=.19, ymax=.86, color=GREY, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(.5, 1.04, "Both inject here", ha="center", color=GREY, fontsize=10)
ax.annotate("", xy=(.5, .93), xytext=(.5, 1.0), arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 1})
for y, start, end, mid, name, delta, color in [(.78, 0., 1., .5, "GeoHawk", r"$\delta=\Delta t$", BLUE),
                                               (.36, .5, 1., .75, "gprMax", r"$\delta=\Delta t/2$", ORANGE)]:
    ax.text(-.40, y + .025, name, ha="left", va="center", color=color, weight="bold")
    ax.text(-.40, y - .075, delta, ha="left", va="center", color=color, fontsize=10)
    ax.plot([0, 1], [y, y], color="#E4E7EA", lw=1.4, zorder=0)
    ax.plot([start, end], [y, y], color=color, lw=3, solid_capstyle="butt")
    ax.plot([start, end], [y, y], "|", ms=13, mew=1.7, color=color)
    ax.plot(mid, y, "o", ms=9, mec="white", mew=1.0, color=color, zorder=4)
    ax.text(mid, y + .10, "Effective pulse time", ha="center", va="bottom", fontsize=9, color=color)
ax.annotate("", xy=(.75, .14), xytext=(.5, .14),
            arrowprops={"arrowstyle": "<->", "color": ORANGE, "lw": 1.2, "shrinkA": 0, "shrinkB": 0})
ax.text(.625, .17, r"$\Delta t/4$", ha="center", color=ORANGE, fontsize=11)
ax.annotate("", xy=(1.09, -.005), xytext=(-.04, -.005), arrowprops={"arrowstyle": "->", "color": "#454C52", "lw": .9})
for x, label in [(0, r"$t_n$"), (.5, r"$t_n+\Delta t/2$"), (.75, r"$t_n+3\Delta t/4$"), (1, r"$t_n+\Delta t$")]:
    ax.plot([x, x], [-.02, .01], color="#454C52", lw=.8)
    ax.text(x, -.055, label, ha="center", va="top", fontsize=9)
fig.savefig(OUT / "figS_gprmax_timing.png", dpi=300, facecolor="white")
plt.close(fig)

# %% [markdown]
# ## 2. The midpoint identity on the Blackman-Harris window
#
# For delta = dt and dt/2, the forward difference of the window is compared with the exact derivative
# evaluated at t, at t + delta/2 and at t + delta; the error must be smallest at the midpoint and
# shrink as delta^2.

# %%
F0, DT = 100e6, 4.0e-11
A = np.array([0.35322222, -0.488, 0.145, -0.010222222])
T_BH = 1.14 / F0


def window(t):
    n = np.arange(4)[:, None]
    w = np.sum(A[:, None] * np.cos(2 * n * np.pi * np.atleast_1d(t)[None, :] / T_BH), axis=0)
    return np.where((t >= 0) & (t < T_BH), w, 0.0)


def dwindow(t):
    n = np.arange(4)[:, None]
    d = np.sum(-A[:, None] * (2 * n * np.pi / T_BH) * np.sin(2 * n * np.pi * np.atleast_1d(t)[None, :] / T_BH), axis=0)
    return np.where((t >= 0) & (t < T_BH), d, 0.0)


identity = {}
for label, delta in (("dt", DT), ("dt/2", DT / 2)):
    t = np.arange(0, T_BH - delta, delta)
    fd = (window(t + delta) - window(t)) / delta
    scale = np.abs(dwindow(t)).max()
    identity[label] = {where: float(np.abs(fd - dwindow(t + off)).max() / scale)
                       for where, off in (("at t", 0.0), ("at t+delta/2", delta / 2), ("at t+delta", delta))}
    print(f"delta = {label}: max |D_delta B - B'| / max|B'|:", {k: f"{v:.2e}" for k, v in identity[label].items()})
ratio = identity["dt"]["at t+delta/2"] / identity["dt/2"]["at t+delta/2"]
print(f"midpoint error ratio delta=dt / delta=dt/2: {ratio:.2f} (second order: 4)")

# %% [markdown]
# ## 3. The offset measured on the code-to-code traces of 4_3
#
# One global shift s (samples) and one global scale c are fitted so that c * gprMax(t + s dt) best
# matches GeoHawk over the 28 receivers from 0.05 to 5 m (band-limited shift, least squares).

# %%
from scipy.optimize import minimize_scalar

src = pathlib.Path("out") / "4_3_crossval_gprmax" / "traces.npz"
assert src.exists(), f"{src} not found: run notebook 4_3_crossval_gprmax first"
tr = np.load(src)
keep = tr["r"] <= 5.0


def spectral_shift(x, frac):
    f = np.fft.rfftfreq(x.shape[0], d=1.0)
    return np.fft.irfft(np.fft.rfft(x, axis=0) * np.exp(1j * 2 * np.pi * f * frac)[:, None], n=x.shape[0], axis=0)


fit = {}
for name in ("lossless", "conductive"):
    b = tr[f"geohawk_{name}"][:, keep]
    a = tr[f"gprmax_{name}"][:b.shape[0], keep]

    def cost(s):
        x = spectral_shift(a, s)
        c = np.sum(x * b) / np.sum(x * x)
        return np.sum((c * x - b) ** 2)

    s = minimize_scalar(cost, bounds=(-1.5, 1.5), method="bounded", options={"xatol": 1e-5}).x
    x = spectral_shift(a, s)
    c = float(np.sum(x * b) / np.sum(x * x))
    fit[name] = {"shift_samples": float(s), "scale": c, "one_over_dx": 1.0 / float(tr["dx"])}
    print(f"[{name}] fitted shift {s:+.4f} samples, scale {c:.6f} (1/dx = {1 / float(tr['dx']):.1f})")
(OUT / "timing.json").write_text(json.dumps({"midpoint_identity": identity, "midpoint_error_ratio": ratio,
                                             "code_to_code_fit": fit}, indent=2))

# %% [markdown]
# ## 4. Check against the paper

# %%
for name, f in fit.items():
    print(f"CHECK [{name}] fitted shift {f['shift_samples']:+.4f} samples (paper: gprMax leads by dt/4 = -0.25; tolerance 0.01)")
    print(f"CHECK [{name}] fitted scale {f['scale']:.4f} (paper 1/dx = {f['one_over_dx']:.0f}; tolerance 0.1 %)")
print(f"CHECK midpoint identity: error at t+delta/2 smallest, second order (ratio {ratio:.2f}, expected 4 +- 0.5)")
assert all(abs(f["shift_samples"] + 0.25) < 0.01 and abs(f["scale"] / f["one_over_dx"] - 1) < 1e-3 for f in fit.values())
assert all(v["at t+delta/2"] < min(v["at t"], v["at t+delta"]) for v in identity.values()) and abs(ratio - 4) < 0.5
print("CHECK OK")
