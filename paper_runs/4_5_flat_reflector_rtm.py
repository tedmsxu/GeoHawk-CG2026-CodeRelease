# %% [markdown]
# # Section 4.4: flat-reflector RTM verification (Figure 9)
#
# **Reproduces:** Section 4.4 of Xu, Irving & Holliger (CG2026) and its Figure 9. An analytical
# zero-offset section with one flat event is migrated with `MaxwellDevito.poststack_rtm`; the
# migrated peak must sit at the depth predicted by the exploding-reflector convention.
#
# **Paper values:** predicted depth 0.400 m below the receivers; migrated peak 0.401 m; error 0.05 grid
# cells (parabolic sub-cell interpolation). Checked at the end with a tolerance of 0.1 cell.
#
# **Hardware:** one NVIDIA GPU with at least 4 GB, the NVIDIA HPC SDK compiler `nvc` (Devito's
# OpenACC backend), double precision. **Runtime:** under 2 minutes.
#
# **Setup:** the model is a 100^3 vacuum cube, dx = 0.02 m, eighth-order spatial differences, a
# 10-cell CPML on every face. An 811.34 MHz Ricker wavelet centred at the two-way time t_e = 2.669 ns
# is identical on a 100 x 100 receiver plane at z = 0.12 m. The wavelet is zero-phase and centred
# at the event time itself, so there is no source delay and no time-zero correction.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 4, "programs": ["nvc"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. Model, solver and the analytical zero-offset section

# %%
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")

import json
import pathlib

import numpy as np
from scipy.constants import epsilon_0, mu_0, c as C0

from GeoHawk.containers import Grid, PMLParams, Acquisition_MultiComponent_physical_space, \
    Wavefield_MultiComponent_Params
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid

OUT = pathlib.Path("out") / "4_5_flat_reflector_rtm"
OUT.mkdir(parents=True, exist_ok=True)

N, DX, ORDER, W_PML = 100, 0.02, 8, 10
DT = 0.4 * DX / (C0 * np.sqrt(3.0))
NT = 280
Z_SURF = 6                                     # receiver plane, interior z index
Z0_CELLS = 20                                  # reflector depth below the receiver plane
T_EVENT = 2 * Z0_CELLS * DX / C0               # two-way time of the flat event
F0 = 1.0 / (80 * DT)                           # about 9 cells per wavelength at HALF velocity


def ricker(nt, dt, f0, t0):
    t = np.arange(nt) * dt
    arg = (np.pi * f0 * (t - t0)) ** 2
    return (1 - 2 * arg) * np.exp(-arg)


shape = (N, N, N)
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=DT)
materials = MaterialGrid(epsilon=np.full(shape, epsilon_0), mu=np.full(shape, mu_0),
                         sigma=np.zeros(shape), spacing=(DX,) * 3)
pml = PMLParams(width=W_PML, R_0=1e-5, power=3.0, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
solver = MaxwellDevito(grid, materials, pde_type="cpml", space_order=ORDER,
                       boundary_condition=[pml], dtype="float64")

wav = ricker(NT, DT, F0, T_EVENT)
locs = [[i * DX, j * DX, Z_SURF * DX] for i in range(N) for j in range(N)]
section = Acquisition_MultiComponent_physical_space(
    locations=locs, waveforms={"Ey": np.tile(wav[:, None], (1, N * N))}, dt=DT)
print(f"f0 = {F0 / 1e6:.0f} MHz, t_e = {T_EVENT * 1e9:.2f} ns, receivers at z = {Z_SURF * DX:.2f} m")

# %% [markdown]
# ## 2. Post-stack RTM
#
# The image is, by definition, the frame at propagation step `nt`. The returned volume covers the
# padded grid (the CPML is added on every face), so it is cropped back to the interior.

# %%
res = solver.poststack_rtm(
    sparse_injections=[section],
    wavefield_extractions=[Wavefield_MultiComponent_Params(
        components=["Ey"], time_snapshot_indexes=[NT], spatial_step_interval=(1, 1, 1), storage="memory")])
image = np.asarray(res.wavefield_extractions[0]["Ey"][-1], np.float64)[W_PML:-W_PML, W_PML:-W_PML, W_PML:-W_PML]

profile = np.abs(image[N // 2, N // 2, :])
peak = int(np.argmax(profile))
num = profile[peak - 1] - profile[peak + 1]
den = profile[peak - 1] - 2 * profile[peak] + profile[peak + 1]
peak_sub = peak + 0.5 * num / den              # parabola through the three samples around the maximum
z_pred = Z_SURF + (C0 / 2) * T_EVENT / DX      # = Z_SURF + Z0_CELLS by construction
err = peak_sub - z_pred
np.savez(OUT / "image.npz", image=image, z_surf=Z_SURF, z_pred=z_pred, dx=DX, dt=DT, nt=NT, f0=F0,
         t_event=T_EVENT, order=ORDER)
results = {"peak_subcell": float(peak_sub), "predicted_cell": float(z_pred), "error_cells": float(err),
           "predicted_depth_below_receivers_m": float((z_pred - Z_SURF) * DX),
           "peak_depth_below_receivers_m": float((peak_sub - Z_SURF) * DX)}
(OUT / "results.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

# %% [markdown]
# ## 3. Figure 9

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

sl = image[N // 2, :, :]
prof = image[N // 2, N // 2, :] / np.abs(image[N // 2, N // 2, :]).max()
z = np.arange(N) * DX
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
vmax = np.abs(sl).max()
axes[0].imshow(sl.T, cmap="gray", vmin=-vmax, vmax=vmax, extent=[0, N * DX, N * DX, 0], interpolation="nearest")
axes[0].axhline(z_pred * DX, color="w", ls="--", lw=1.6,
                path_effects=[pe.Stroke(linewidth=3.0, foreground="0.15"), pe.Normal()])
axes[0].text(0.03 * N * DX, z_pred * DX - 0.04, "predicted depth", fontsize=9, va="bottom", color="w",
             path_effects=[pe.Stroke(linewidth=2.2, foreground="0.15"), pe.Normal()])
axes[0].set_xlabel("x (m)"); axes[0].set_ylabel("z (m)")
axes[1].axvline(0.0, color="0.82", lw=0.8)
axes[1].plot(prof, z, color="#0072B2", lw=1.4)
axes[1].axhline(z_pred * DX, color="#D55E00", ls="--", lw=1.2, label="predicted depth")
axes[1].invert_yaxis(); axes[1].set_xlabel("normalised $E_y$"); axes[1].set_ylabel("z (m)")
axes[1].legend(loc="lower right", fontsize=9)
for ax, tag in zip(axes, "ab"):
    ax.text(0.02, 0.98, f"({tag})", transform=ax.transAxes, fontsize=12, fontweight="bold", va="top", ha="left")
fig.tight_layout()
fig.savefig(OUT / "fig10_flat_reflector.png", dpi=200)
plt.close(fig)

# %% [markdown]
# ## 4. Check against the paper

# %%
PAPER = {"error_cells": 0.05, "predicted_depth_below_receivers_m": 0.400, "peak_depth_below_receivers_m": 0.401}
TOL_CELLS = 0.1
print(f"CHECK predicted depth {results['predicted_depth_below_receivers_m']:.3f} m   (paper {PAPER['predicted_depth_below_receivers_m']:.3f} m)")
print(f"CHECK migrated peak   {results['peak_depth_below_receivers_m']:.3f} m   (paper {PAPER['peak_depth_below_receivers_m']:.3f} m)")
print(f"CHECK depth error     {err:+.3f} cells (paper {PAPER['error_cells']:.2f}; tolerance |error| < {TOL_CELLS})")
assert abs(err) < TOL_CELLS, f"migrated peak off by {err:+.3f} cells"
print("CHECK OK")
