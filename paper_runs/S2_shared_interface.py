# %% [markdown]
# # Supplementary S2: the shared interface of the physics engines (Listing S1)
#
# **Reproduces:** Supplementary Section S2 of Xu, Irving & Holliger (CG2026): the claim that
# GeoHawk's engines share one modelling and migration interface. Listing S1 runs the telegrapher
# engine with the same grid, materials and absorbing-layer objects as the Maxwell engine, a forward
# simulation followed by a post-stack RTM of what it recorded. This notebook does exactly that for
# both engines on one small 3-D model and checks that each migrates a flat reflector to its true depth.
#
# **Listing S1 as printed vs this library version:** the listing imports
# `GeoHawk.simulations.telegrapher_devito`; since the engine split that module is
# `GeoHawk.simulations.telegrapher.forward`. The verbs (`forward_propagation`, `poststack_rtm`) and
# their channel arguments are unchanged.
#
# **Setup:** a 60^3 grid, dx = 0.02 m, vacuum above a flat interface 0.40 m below the receiver plane
# (eps_r = 4 below it), a 30-cell absorbing layer on every face (CPML for Maxwell, the sponge of the
# telegrapher's `damping` formulation; with 10 cells the sponge's reflection of the up-going echo,
# present only in the run with the interface, survives the direct-wave subtraction and images below the
# reflector). Sources and receivers coincide on a 30 x 30 grid of points
# on the plane z = 0.12 m, all fired together, so for a flat interface every trace is a zero-offset
# trace. The direct wave is removed by subtracting a run without the interface; the traces are
# advanced by the wavelet delay; the migration background is the vacuum above the interface. The
# telegrapher equation is second order in time, so for that engine the source wavelet and the migrated
# section are differentiated once each (section 1 says why); the calls themselves are identical.
#
# **Check:** for each engine the image peak below the receivers sits at the interface depth
# (0.40 m = 20 cells) within one cell.
#
# **Hardware:** one NVIDIA GPU with at least 4 GB and the NVIDIA HPC SDK compiler `nvc`.
# **Runtime:** about 3 minutes.

# %%
from paper_hardware import require_hardware

REQUIREMENTS = {"gpu_mem_gb": 4, "programs": ["nvc"]}
require_hardware(REQUIREMENTS)

# %% [markdown]
# ## 1. One grid, one set of materials, one absorbing layer, two engines

# %%
import os
os.environ.setdefault("DEVITO_LANGUAGE", "openacc")
os.environ.setdefault("DEVITO_PLATFORM", "nvidiaX")
os.environ.setdefault("DEVITO_ARCH", "nvc")

import json
import pathlib

import numpy as np
from scipy.constants import epsilon_0, mu_0, c as C0

from GeoHawk.containers import Grid, PMLParams, Acquisition_MultiComponent_physical_space as Acquisition, \
    Wavefield_MultiComponent_Params as WavefieldParams
from GeoHawk.simulations.maxwell.forward import MaxwellDevito
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
from GeoHawk.simulations.telegrapher.forward import TelegrapherDevito

OUT = pathlib.Path("out") / "S2_shared_interface"
OUT.mkdir(parents=True, exist_ok=True)

N, DX, W = 60, 0.02, 30
DT = 0.4 * DX / (C0 * np.sqrt(3.0))
Z_REC = 6                                   # receiver plane, interior z index (0.12 m)
Z_IF = 26                                   # first cell of the eps_r = 4 half-space
F0 = 600e6
T_DELAY = 1.2 / F0                          # the Ricker wavelet is centred at this time
NT = int(np.ceil((2 * (Z_IF - Z_REC) * DX / C0 + 2 * T_DELAY + 1.0e-9) / DT))
shape = (N, N, N)
grid = Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=DT)
pml = PMLParams(width=W, R_0=1e-5, power=3.0, faces=("x-", "x+", "y-", "y+", "z-", "z+"))


def materials(with_interface):
    eps = np.full(shape, epsilon_0, np.float32)
    if with_interface:
        eps[:, :, Z_IF:] = 4 * epsilon_0
    return MaterialGrid(epsilon=eps, mu=np.full(shape, mu_0, np.float32), sigma=np.zeros(shape, np.float32),
                        spacing=(DX,) * 3)


t = np.arange(NT) * DT
arg = (np.pi * F0 * (t - T_DELAY)) ** 2
wavelet = ((1 - 2 * arg) * np.exp(-arg)).astype(np.float32)
pts = [[i * DX, j * DX, Z_REC * DX] for i in range(0, N, 2) for j in range(0, N, 2)]
print(f"{len(pts)} coincident sources/receivers, nt = {NT}, dt = {DT * 1e12:.2f} ps, f0 = {F0 / 1e6:.0f} MHz")

# The telegrapher equation is second order in time: a plane of point sources radiates the time
# INTEGRAL of the source, and the migration integrates the injected section once more. For that engine
# the source wavelet and the section are therefore differentiated once each (the last entry below), so
# that both engines see a Ricker-shaped plane wave. Maxwell's first-order system needs no such step.
ENGINES = {"maxwell": (MaxwellDevito, dict(pde_type="cpml"), "Ey", False),
           "telegrapher": (TelegrapherDevito, dict(pde_type="damping"), "E", True)}


def ddt(x):
    """Time derivative along axis 0 (centred differences)."""
    return np.gradient(np.asarray(x, np.float64), DT, axis=0)

# %% [markdown]
# ## 2. Forward simulation, then post-stack RTM of what was recorded (Listing S1, for both engines)

# %%
images, results = {}, {}
for name, (Engine, kw, comp, second_order) in ENGINES.items():
    w = (ddt(wavelet) / (2 * np.pi * F0)).astype(np.float32) if second_order else wavelet
    src = Acquisition(locations=pts, waveforms={comp: np.tile(w[:, None], (1, len(pts)))}, dt=DT)
    rec = Acquisition(locations=pts, waveforms={comp: np.zeros((NT, len(pts)), np.float32)}, dt=DT)
    traces = {}
    for with_if in (True, False):
        solver = Engine(grid, materials(with_if), space_order=4, boundary_condition=[pml], dtype="float32", **kw)
        res = solver.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
        traces[with_if] = np.asarray(res.sparse_extractions[0].waveforms[comp], np.float64)
    refl = traces[True] - traces[False]                          # the interface's echo only
    f = np.fft.rfftfreq(NT, DT)                                  # advance by the wavelet delay
    refl = np.fft.irfft(np.fft.rfft(refl, axis=0) * np.exp(2j * np.pi * f * T_DELAY)[:, None], NT, axis=0)
    if second_order:
        refl = ddt(refl) / (2 * np.pi * F0)
    section = Acquisition(locations=pts, waveforms={comp: refl.astype(np.float32)}, dt=DT)
    migrator = Engine(grid, materials(False), space_order=4, boundary_condition=[pml], dtype="float32", **kw)
    res = migrator.poststack_rtm(
        sparse_injections=[section],
        wavefield_extractions=[WavefieldParams(components=[comp], time_snapshot_indexes=[NT],
                                               spatial_step_interval=(1, 1, 1), storage="memory")])
    img = np.asarray(res.wavefield_extractions[0][comp][-1], np.float64)[W:-W, W:-W, W:-W]
    images[name] = img
    prof = np.abs(img[N // 2, N // 2, :])
    k = Z_REC + 3 + int(np.argmax(prof[Z_REC + 3:]))
    sub = k + 0.5 * (prof[k - 1] - prof[k + 1]) / (prof[k - 1] - 2 * prof[k] + prof[k + 1])
    results[name] = {"peak_cell": float(sub), "depth_below_receivers_cells": float(sub - Z_REC),
                     "depth_below_receivers_m": float((sub - Z_REC) * DX)}
    print(f"{name}: image peak at z = {sub:.2f} cells, {(sub - Z_REC) * DX:.3f} m below the receivers")
(OUT / "results.json").write_text(json.dumps(results, indent=2))

# %% [markdown]
# ## 3. Images

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, img) in zip(axes, images.items()):
    sl = img[:, N // 2, :].T
    v = np.abs(sl[Z_REC + 3:]).max()
    ax.imshow(sl, cmap="gray", vmin=-v, vmax=v, extent=[0, N * DX, N * DX, 0])
    ax.axhline(Z_IF * DX, color="#D55E00", ls="--", lw=1.0, label="interface")
    ax.axhline(Z_REC * DX, color="#56B4E9", ls=":", lw=1.0, label="receivers")
    ax.set_title(f"{name} engine"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
    ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "figS2_shared_interface.png", dpi=150)
plt.close(fig)

# %% [markdown]
# ## 4. Check

# %%
TRUE_CELLS = Z_IF - Z_REC
for name, r in results.items():
    print(f"CHECK {name:11s} reflector imaged {r['depth_below_receivers_cells']:.2f} cells below the receivers "
          f"(true {TRUE_CELLS} cells, the interface; tolerance 1 cell)")
    assert abs(r["depth_below_receivers_cells"] - TRUE_CELLS) < 1.0
print("CHECK OK")
