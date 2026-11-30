# %% [markdown]
# # Scalar GPR post-stack reverse-time migration with the telegrapher equation (2-D): one point target, three traces
#
# Runtime (CPU, measured): 9 s wall, linan-Precision-7670, 24 threads, f6cb995, 2026-10-19
#
# (Whole script on the CPU, library at f6cb995, on an idle machine (no other simulation running,
# load below 2), fresh compile included: Devito's compiled-code cache was empty, so its 2 operators
# were built during the run (their cost is within the run-to-run noise); 17 s of CPU time;
# 0.25 GB peak memory; 8 simulations of 416 x 285 nodes (model + 8 m sponge on each side) x 988
# steps. On one GPU (RTX 3090, 2026-10-19): 10 s wall.)
#
# **Where this tutorial sits.** It follows `packages/geohawk-telegrapher/tutorials/telegrapher/forward.py` and uses exactly the
# same model: a 25.6 m x 12.5 m section of dry sand with ONE small target in the middle, three
# radar shots (left, centre, right), each recorded at one receiver 0.8 m below its source. It is
# also the same set-up as the Maxwell tutorial `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py`, solved with
# the simpler scalar equation of this engine. Here we turn the three traces into a **depth image**
# with post-stack (exploding-reflector) reverse-time migration (RTM), and check that the image
# puts the target where it really is.
#
# The data are computed again in this file (it does not read the forward tutorial's output), so
# you can run it on its own. Steps:
#
# 1. simulate the three shots with and without the target; the difference is the target's echo;
# 2. treat the three echoes as a **zero-offset section** (one trace per position, as if source
#    and receiver were at the same point) and correct their time zero;
# 3. inject the three traces, played backwards in time, TOGETHER in ONE simulation at half the
#    wave speed: the energy re-focuses on the target;
# 4. check the position of the focus against the true target, with a tolerance fixed in advance.
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-telegrapher/tutorials/telegrapher/poststack_rtm.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers; you do not
# need the `jupytext` package). Everything it writes goes to `tutorials/_out/telegrapher/`. It uses
# a GPU if a usable one is found, otherwise the CPU (section 2).
#
# **What you should know first:** the forward tutorial (the telegrapher equation, line source,
# scattered field = target run minus background run), and what a zero-offset (common-offset)
# radargram is.

# %% [markdown]
# ## 1. The idea: migration with an exploding reflector
#
# **The equation, in one line.** The telegrapher engine solves one scalar wave equation for one
# electric-field component E (V/m): mu eps d2E/dt2 + mu sigma dE/dt - Laplacian(E) = S, with
# sigma = 0 inside our model. It is 2-D TM without the separate magnetic field (forward tutorial,
# section 1): the speed is v = 1/sqrt(mu eps), and a source waveform IS the right-hand side S.
#
# **Zero-offset data.** In a zero-offset survey the transmitter and the receiver sit at the same
# point m. A wave goes down to a reflector point q and comes back up the same way, so the echo
# arrives at the two-way time
#
#     t(m) = 2 |m - q| / v.
#
# For a point target the arrival times along a profile form a hyperbola (a "diffraction
# hyperbola"). Migration collapses that hyperbola back to its apex, the target.
#
# **The exploding-reflector trick.** Imagine that at t = 0 every reflector "explodes" and sends
# a wave up to the surface. If that wave travelled at HALF the true speed, v/2, its ONE-way time
# |m - q| / (v/2) would be exactly the TWO-way time above. So a zero-offset section looks like a
# recording of exploding reflectors in a half-speed earth. To find the reflectors we run that
# experiment backwards: we play each recorded trace backwards in time (last sample first) as a
# source at its position m, and let the wave propagate in the half-speed earth. A wave equation
# without losses can be run backwards in time, so after the whole record has been played back, the
# waves have travelled back to where they started: the reflectors. **The field at that moment
# (t = 0 of the explosion) is the image.** This is post-stack RTM.
#
# **How the focus forms with only three traces.** Each played-back trace is a source at ONE point
# M_i, so it radiates a circular wave that GROWS from M_i. Its strongest part was recorded at the
# two-way time 2|M_i - q|/v, so at step nt (all of the record played back) that part has travelled
# |M_i - q| at speed v/2: it lies on the circle of radius |M_i - q| around M_i, which passes
# through the target. That circle holds every point that could have produced the same echo
# time; one trace alone cannot tell where on it the target is. Three circles around three
# different points cross at one place only: the target. With a dense profile (a trace every few
# centimetres) the circles add up at the target and cancel everywhere else (Huygens' principle),
# and the picture becomes "the recorded wave travels back down to the reflector".
#
# **What the library does (read from the docstring of `TelegrapherDevito.poststack_rtm` and the
# code of `telegrapher_poststack_rtm_devito`):**
#
# * you build the engine on the **background (migration) model**, the true speeds of the ground
#   *without* the target (in practice you do not know the target; you know the background speed);
# * the engine copies that model and multiplies the permittivity by 4. The speed is
#   v = 1/sqrt(eps mu), so 4 eps halves it: v_mig = v/2 = 0.075 m/ns here. You do NOT halve the
#   speed yourself (the optional `velocity_scale` would scale v_mig further; we leave it at 1);
# * it reverses your traces in time (row nt-1 first) and injects them as 'E' sources at the
#   positions you give, with the same scaling as a forward source (the waveform becomes the
#   right-hand side S), then runs the ordinary update for nt time steps; the absorbing sponge
#   stays on;
# * the image is the E frame at **propagation step nt**; you ask for it as a snapshot whose
#   `time_snapshot_indexes` contains nt. Earlier steps are frames of the "migration movie".
#
# The image amplitude is not a reflection coefficient (the injected traces are treated as source
# terms, so the image has the units of the field, V/m, but an arbitrary scale): only the
# **position** of the focus is meaningful.
#
# **Our three traces are almost zero-offset.** Each receiver sits 0.8 m below its source, on the
# same vertical line. The true path is source -> target -> receiver, length |s - q| + |q - r|.
# We use the **midpoint** m = (s + r)/2, i.e. (x_i, 0.6 m), as the zero-offset position and
# replace that length by 2 |m - q|. For the centre trace source, receiver, midpoint and target lie
# on one vertical line, so the two lengths are equal exactly. For the side traces the target is
# off to the side and the two legs differ a little; the difference is a second-order effect of
# the offset (it grows like offset^2 / distance): 11 mm of path, 73 ps of time, 0.7 % of a wavelet
# period. Section 4 checks this number. The midpoint is the natural choice because for a small
# offset h the exact path length is 2|m - q| + O(h^2) about the midpoint, while about any other
# point (the source, say) the error is first order in h.
#
# **Time zero.** In the exploding-reflector picture the reflector fires at t = 0 with a pulse
# centred on t = 0. Our simulated radar instead fires a Ricker whose peak comes 1.5/f0 = 15 ns
# after t = 0. (This engine applies a source sample at its own time n*dt, without the half time
# step of the Maxwell engine; the forward tutorial measured that.) In GPR processing one removes
# that delay with a **time-zero correction**: shift every trace earlier by the delay. We do that
# in section 5, and in section 8 we show what happens if you forget it.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where the simulation runs.
#
# **CPU or GPU?** GeoHawk does not run the time loop in Python. A compiler layer called Devito
# writes the update equation as C code, compiles it and runs it, either on the CPU's cores
# (OpenMP) or on an NVIDIA graphics card (GPU, OpenACC). The physics, the grid, the time step
# and the checks are the same on both; only the hardware that does the arithmetic changes, so
# the results agree up to round-off.
#
# The choice is automatic and made BEFORE Devito is imported, because Devito reads its settings
# once, at import:
#
# * a GPU is used only if an NVIDIA card is visible (`nvidia-smi` lists one) AND the NVIDIA
#   compiler `nvc`, which Devito needs to build GPU code, is on the PATH; with several cards the
#   one with the least memory in use is taken;
# * otherwise the CPU is used, and the cell prints why;
# * your own choice always wins: set `GEOHAWK_TUTORIAL_DEVICE=cpu` or `=gpu` before starting, or
#   set the `DEVITO_*` variables yourself (then nothing is changed). With
#   `CUDA_VISIBLE_DEVICES` already set, that card is used.
#
# After the import the cell prints the configuration Devito ACTUALLY uses (read back from Devito,
# not from the variables we set), so you can see what you got.

# %%
import contextlib
import dataclasses
import io
import os
import resource
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path


def _nvidia_cards():
    """List of (index, name, memory used in MiB) of the visible NVIDIA cards; [] if none."""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
    except Exception:
        return []
    if out.returncode != 0:
        return []
    cards = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[2].isdigit():
            cards.append((parts[0], parts[1], int(parts[2])))
    return cards


def choose_device():
    """Set the Devito variables for CPU or GPU BEFORE Devito is imported; return a one-line reason."""
    os.environ.setdefault("DEVITO_LOGGING", "WARNING")
    already = {k: os.environ[k] for k in ("DEVITO_LANGUAGE", "DEVITO_PLATFORM", "DEVITO_ARCH")
               if k in os.environ}
    if already:
        return f"{already} already set by you; nothing changed"
    wish = os.environ.get("GEOHAWK_TUTORIAL_DEVICE", "auto").strip().lower()
    why_not = None
    if wish == "cpu":
        why_not = "GEOHAWK_TUTORIAL_DEVICE=cpu"
    else:
        cards = _nvidia_cards()
        if not cards:
            why_not = "no NVIDIA card visible (nvidia-smi missing or lists no GPU)"
        elif shutil.which("nvc") is None:
            why_not = "an NVIDIA card is visible, but the NVIDIA compiler 'nvc' is not on the PATH"
        elif "torch" in sys.modules:
            why_not = "PyTorch is already loaded; its OpenMP library breaks Devito's GPU code"
    if why_not is None:
        os.environ["DEVITO_LANGUAGE"] = "openacc"
        os.environ["DEVITO_PLATFORM"] = "nvidiaX"
        os.environ["DEVITO_ARCH"] = "nvc"
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")     # number cards as nvidia-smi does
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            return f"GPU: using CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} (set by you)"
        idx, name, used = min(cards, key=lambda c: c[2])               # the least busy card
        os.environ["CUDA_VISIBLE_DEVICES"] = idx
        return (f"GPU: card {idx} ({name}, {used} MiB in use) chosen from "
                + "; ".join(f"{c[0]}: {c[1]} {c[2]} MiB" for c in cards))
    if wish == "gpu":
        print(f"WARNING: GEOHAWK_TUTORIAL_DEVICE=gpu but {why_not}; using the CPU instead.")
    os.environ["DEVITO_LANGUAGE"] = "openmp"
    os.environ["DEVITO_PLATFORM"] = "cpu64"
    os.environ["DEVITO_ARCH"] = "gcc"
    return f"CPU (OpenMP): {why_not}"


DEVICE_REASON = choose_device()
print("compute device:", DEVICE_REASON)


def _find_repo_root():
    """Return the top folder of the GeoHawk repository (or release) this tutorial sits in, or None.

    That folder is recognised by the file CITATION.cff, which every GeoHawk repository and every
    exported release carries at its top. When GeoHawk is split into several installable parts, each
    part keeps its own folder packages/<part>/ inside the repository; such a folder is skipped, so the
    search goes on up to the repository itself. Only the output folder (OUT below) and the banner use
    the result: GeoHawk itself is imported from wherever Python finds it. In an exported GeoHawk
    release that is the copy its README installs (one pip install command that names every part,
    packages/<part>). In the GeoHawk development repository nothing is installed: the environment
    variable PYTHONPATH (the list of folders Python searches when it meets an import line) names the
    library folders packages/<part>/src. GeoHawk cannot be installed from PyPI, the public package
    index, yet."""
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    for p in (start, *start.parents):
        if (p / "CITATION.cff").is_file() and p.parent.name != "packages":
            return p
    return None


REPO = _find_repo_root()

import numpy as np                                  # noqa: E402
import matplotlib                                   # noqa: E402
matplotlib.use("Agg")                               # write PNG files; no screen needed
import matplotlib.pyplot as plt                     # noqa: E402
import matplotlib.patches                           # noqa: E402

import GeoHawk                                      # noqa: E402  (its __path__ shows where GeoHawk is read from)
# The one public import of the telegrapher engine: the engine class, the material container, the
# grid, the absorbing layer, the acquisition (sources/receivers), snapshot settings and the result.
# The engine's post-stack migration is the method TelegrapherDevito.poststack_rtm.
from GeoHawk.simulations.telegrapher.forward import (   # noqa: E402
    TelegrapherDevito, MaterialGrid, Grid, PMLParams, AcquisitionPhysicalSpace, WavefieldParams,
    SimulationResult)
# The Ricker wavelet (a model-building tool shared by all engines).
from GeoHawk.data_processing.wavelets import create_ricker_wavelet   # noqa: E402

import devito                                       # noqa: E402  (only to read its settings back)

# Where GeoHawk is read from. GeoHawk can be installed as one part or as several (one per engine), and
# then its files sit in several folders: GeoHawk.__path__ lists every one of them. Each folder is shown
# relative to this repository when it lies inside it, and as a full path when it does not.
_gh_dirs = [Path(d).resolve() for d in GeoHawk.__path__]
_gh_here = [REPO is not None and REPO in d.parents for d in _gh_dirs]
print("GeoHawk imported from:", ", ".join(d.relative_to(REPO).as_posix() if inside else str(d)
                                          for d, inside in zip(_gh_dirs, _gh_here)),
      "(this repository)" if all(_gh_here) else
      "(an installed copy, not this repository)" if not any(_gh_here) else
      "(WARNING: partly this repository, partly another copy)")
DEVITO_ACTUAL = {key: str(devito.configuration[key]) for key in ("language", "platform", "compiler")}
print("Devito actually uses:", DEVITO_ACTUAL,
      f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})"
      if DEVITO_ACTUAL["language"] == "openacc" else "")
T_START_WALL = time.time()
T_START_CPU = time.process_time()

OUT = (REPO / "tutorials" / "_out" if REPO is not None else Path.cwd() / "_out")
(OUT / "telegrapher").mkdir(parents=True, exist_ok=True)
# Keep every product out of version control: the folder ignores itself.
(OUT / ".gitignore").write_text("*\n")
OUT = OUT / "telegrapher"

# Physical constants (CODATA 2018, the same values as scipy.constants).
EPS0 = 8.8541878128e-12      # vacuum permittivity, F/m
MU0 = 1.25663706212e-6       # vacuum permeability, H/m

# A fixed set of plot colours: data / image, sources, guide lines, receivers / extra series.
C_NUM, C_REF, C_ERR, C_3 = "#2a78d6", "#eb6834", "#52514e", "#1baf7a"
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.titlesize": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


def check(name, ok, detail):
    """Print one falsifiable check as 'CHECK <name> OK|FAIL  <numbers>' and remember it."""
    CHECKS.append((name, bool(ok), detail))
    print(f"CHECK {name} {'OK' if ok else 'FAIL'}  {detail}")


CHECKS = []

# %% [markdown]
# ## 3. The model, the acquisition and the injection points
#
# Exactly as in the forward tutorial (and, except for the absorbing layer, as in the Maxwell one):
#
# * Grid: 256 x 125 cells in (x, z), dx = dz = 10 cm (25.6 m x 12.5 m); x horizontal, z down,
#   z = 0 the top of the model. Absorbing sponge of 80 cells (8 m) outside the model on all four
#   sides, so the top is not a free surface. (The forward tutorial, section 6, shows that a 2 m
#   sponge reflects about 4 % of the direct wave; the Maxwell engine's CPML needs only 2 m.)
# * Background: dry sand, eps_r = 4, mu_r = 1, sigma = 0; speed v = c0/2 = 0.150 m/ns.
# * Wavelet: Ricker, f0 = 100 MHz, peak at 1.5/f0 = 15 ns; wavelength 1.5 m = 15 cells.
# * Target: one grid node at cell (128, 62) = (12.80, 6.20) m, eps_r = 4.8, mu_r = 1.05; the
#   telegrapher sees only mu_r*eps_r = 5.04 there (background 4).
# * Sources S0, S1, S2 at x = 43, 128, 213 cells (4.30, 12.80, 21.30 m), z = 2 cells (0.20 m);
#   receiver R_i 0.8 m directly below S_i (z = 1.00 m); shot i is recorded at R_i only: 3 traces.
# * Numerics: space_order = 8; the time step of the Maxwell tutorial (183.37 ps), which is half
#   of the largest stable step of the telegrapher too (forward tutorial, section 3). The MIGRATION
#   runs at half the speed with the same dt, so it is even further from the stability limit.
#
# New here: the **injection points** of the migration, the midpoints M_i = (x_i, 0.60 m), i.e.
# z = 6 cells, half way between S_i and R_i.

# %%
DX0 = 0.10                       # grid spacing dx = dz, m (15 cells per wavelength at f0)
NX0, NZ0 = 256, 125              # grid size in cells (x, z): 25.6 m x 12.5 m
DY = 1.0                         # spacing of the invariant axis, m (=1 so that waveform = line source q in V/m)
EPS_R_BG, MU_R_BG = 4.0, 1.0     # background relative permittivity and permeability
D_EPS_R, D_MU_R = 0.8, 0.05      # target contrast: eps_r 4 -> 4.8, mu_r 1 -> 1.05
TARGET_CELL = (128, 62)          # the one target node (z = 62 is the centre row of 0..124)
TARGET = np.array([TARGET_CELL[0] * DX0, TARGET_CELL[1] * DX0])   # (x, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 0.2 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 1.0 m, 0.8 m below their source
STATION_X_CELLS = (43, 128, 213) # 1/6, 1/2, 5/6 of the width
SOURCES = np.array([[ix * DX0, SOURCE_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])      # m
RECEIVERS = np.array([[ix * DX0, RECEIVER_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])  # m
MIDPOINTS = 0.5 * (SOURCES + RECEIVERS)  # zero-offset positions = injection points, (x_i, 0.6 m)
F0 = 100e6                       # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 8.0              # absorbing sponge thickness, m (80 cells; see the forward tutorial, section 6)
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT_MAXWELL = 0.5            # the Maxwell tutorial's dt = 0.5 x ITS largest stable step (see DT below)

V_BG = 1.0 / np.sqrt(EPS_R_BG * EPS0 * MU_R_BG * MU0)         # background speed, m/s
EPS_BG, MU_BG = EPS_R_BG * EPS0, MU_R_BG * MU0                # absolute values, F/m and H/m
LAMBDA = V_BG / F0                                            # wavelength at f0, m
V_MIG = V_BG / 2.0                                            # exploding-reflector speed, m/s


def dist(p, q):
    """Distance in metres between two (x, z) points."""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def t_echo(k):
    """Straight-ray travel time (s) of the target echo, source k -> target -> receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / V_BG


def t_zero_offset(k):
    """Zero-offset two-way time (s) at midpoint k: 2 |m_k - q| / v."""
    return 2.0 * dist(MIDPOINTS[k], TARGET) / V_BG


# Record length as in the forward tutorial: wavelet peak + longest echo + 3/f0 for the tail.
T_RECORD = T_PEAK + max(t_echo(k) for k in range(3)) + 3.0 / F0


def staggered_weight_sum(order):
    """Sum of |c_k| of the STAGGERED first-derivative weights of the given (even) order (used by
    the Maxwell engine; we need it only to reproduce the forward tutorials' time step).

    The weights c_k (k = 1..order/2) of df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx
    follow from matching the Taylor series: sum_k c_k (2k-1)^(2j-1) = 1 for j = 1, 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return float(np.abs(np.linalg.solve(A, rhs)).sum())


# The time step of the forward tutorials: half of the Maxwell (staggered) limit dx / (v sqrt(2)) / S,
# S = 1.2863 for order 8; it is also 0.496 x the telegrapher's own limit (forward tutorial).
DT = COURANT_MAXWELL * DX0 / (V_BG * np.sqrt(2.0)) / staggered_weight_sum(SPACE_ORDER)
NT = int(np.ceil(T_RECORD / DT)) + 1
t = np.arange(NT) * DT                                        # time of row n of a trace, s
SHAPE = (NX0, 1, NZ0)
GRID = Grid(shape=SHAPE, spacing=(DX0, DY, DX0), nt=NT, dt=DT)
with contextlib.redirect_stdout(io.StringIO()):          # PMLParams prints its settings
    PML = PMLParams(width=int(round(PML_THICKNESS / DX0)), faces=("x-", "x+", "z-", "z+"))


def materials(with_target):
    """MaterialGrid of the background (with_target=False) or of the model with the target node."""
    eps = np.full(SHAPE, EPS_BG)
    mu = np.full(SHAPE, MU_BG)
    if with_target:
        eps[TARGET_CELL[0], 0, TARGET_CELL[1]] = (EPS_R_BG + D_EPS_R) * EPS0   # the ONE target node
        mu[TARGET_CELL[0], 0, TARGET_CELL[1]] = (MU_R_BG + D_MU_R) * MU0
    return MaterialGrid(epsilon=eps, mu=mu, sigma=np.zeros(SHAPE), spacing=(DX0, DY, DX0))


def engine(with_target):
    """A 2-D telegrapher engine (float64) on the tutorial grid."""
    with contextlib.redirect_stdout(io.StringIO()):          # hide the engine's set-up messages
        return TelegrapherDevito(GRID, materials(with_target), space_order=SPACE_ORDER,
                                 pml=PML, dtype="float64")


print(f"background speed {V_BG / 1e9:.4f} m/ns, migration speed {V_MIG / 1e9:.4f} m/ns; "
      f"wavelength at f0 {LAMBDA:.3f} m = {LAMBDA / DX0:.1f} cells")
print(f"dt = {DT * 1e12:.2f} ps, nt = {NT}, record length {T_RECORD * 1e9:.2f} ns, "
      f"absorbing sponge {PML.width} cells")
for k in range(3):
    print(f"  trace {k}: S{k} ({SOURCES[k, 0]:.2f}, {SOURCES[k, 1]:.2f}) m, R{k} ({RECEIVERS[k, 0]:.2f}, "
          f"{RECEIVERS[k, 1]:.2f}) m, injected at M{k} ({MIDPOINTS[k, 0]:.2f}, {MIDPOINTS[k, 1]:.2f}) m; "
          f"echo {t_echo(k) * 1e9:6.3f} ns, zero-offset 2|M-q|/v {t_zero_offset(k) * 1e9:6.3f} ns")

# %% [markdown]
# ## 3a. The data containers this tutorial uses
#
# GeoHawk passes the model and the survey around in a few small "containers": Python objects
# that hold numbers with a fixed meaning, layout and unit. Six of them appear in this file (the
# same six as in the forward tutorial). Each one is introduced below with what it holds, how it
# is made, and a printed example taken from the model of section 3. Two rules hold for all of
# them: lengths are in metres, times in seconds, and every array is indexed (x, y, z), even in
# 2-D, where y has length 1.

# %% [markdown]
# ### Grid: the computational grid and the time axis
#
# `Grid(shape=(nx, ny, nz), spacing=(dx, dy, dz), origin=(x0, y0, z0), nt=..., dt=...)` holds the
# number of grid nodes along x, y, z, the node spacing in m, the position of node (0, 0, 0) in m
# (default 0), the number of time steps `nt` and the time step `dt` in s. A 2-D model is a grid
# with ny = 1; dy (here 1 m) is the thickness that turns the source waveform into a line source
# q = w/dy (forward tutorial, section 1). You make it yourself (`GRID` above); the engine makes its own padded copy.
# Station coordinates are absolute: node (i, j, k) sits at origin + (i dx, j dy, k dz), and every
# source and receiver position is given in these same coordinates, `origin` included.

# %%
g = GRID
print(f"Grid: shape {g.shape} nodes (x, y, z), spacing {g.spacing} m, origin {g.origin} m, "
      f"nt = {g.nt} steps of dt = {g.dt * 1e12:.2f} ps -> {g.nt * g.dt * 1e9:.1f} ns")

# %% [markdown]
# ### MaterialGrid: the ground model
#
# `MaterialGrid(epsilon=..., mu=..., sigma=..., spacing=...)` holds three arrays of shape
# (nx, ny, nz), one value per grid node: the permittivity epsilon in F/m (eps_r times
# eps0 = 8.854e-12 F/m), the permeability mu in H/m (mu_r times mu0 = 1.2566e-6 H/m) and the
# conductivity sigma in S/m. Its spacing must equal the grid's. It is the same container class as
# the Maxwell engine's. You make it yourself (in `materials()` above), with one node changed for
# the target model. The telegrapher uses eps and mu only through their product (the speed).

# %%
mat = materials(True)
print(f"MaterialGrid: epsilon {mat.epsilon.shape} F/m, eps_r from {mat.epsilon.min() / EPS0:.2f} to "
      f"{mat.epsilon.max() / EPS0:.2f}; mu {mat.mu.shape} H/m, mu_r from {mat.mu.min() / MU0:.2f} to "
      f"{mat.mu.max() / MU0:.2f}; sigma {mat.sigma.shape} S/m, max {mat.sigma.max():.1f}")
print("node(s) that differ from the background:",
      np.argwhere(mat.epsilon[:, 0, :] != EPS_BG).tolist(), "(x, z) index")

# %% [markdown]
# ### PMLParams: the absorbing layer, and what "padded" means
#
# `PMLParams(width=..., faces=(...))` says how many cells of absorbing layer to put on which faces
# ('x-' is the face at small x, 'z+' the bottom, ...). The telegrapher engine builds a SPONGE
# from it, not a CPML: an extra conductivity that rises like (depth into the layer / width)^power
# towards the outer face; `R_0` is the reflection it is designed for (dimensionless; for a
# sponge a target, not a guarantee). The engine adds the layer OUTSIDE your model: it makes padded copies of the
# grid and the materials, `width` cells larger on each listed face, and converts the source and
# receiver positions itself, so you always give positions in the coordinates of YOUR model. You
# never see the padded copies, with one exception: snapshots of the whole field
# (WavefieldParams below) come back on the PADDED grid, so `migrate` (section 6) cuts `width`
# cells off each side to get back to the model.

# %%
pml = PML
print(f"PMLParams: width {pml.width} cells = {pml.width * DX0:.1f} m, faces {pml.faces}, "
      f"R_0 = {pml.R_0}, power = {pml.power}")
with contextlib.redirect_stdout(io.StringIO()):          # building the engine runs nothing yet
    _eng = engine(True)
print(f"your grid: shape {GRID.shape} nodes; the engine's padded copy: shape {_eng.grid.shape} "
      f"nodes (+{pml.width} on each of the faces {pml.faces})")
del _eng

# %% [markdown]
# ### AcquisitionPhysicalSpace: sources and receivers
#
# One container type is used for both. `locations` is an array (n_points, 3) of positions
# (x, y, z) in m (y = 0 in 2-D); `waveforms` is a dictionary {field component: array (nt,
# n_points)}; `dt`, `nt` must match the grid, and `t0` (default 0 s) is the time of row 0. The
# telegrapher has one field, so the component is always 'E'.
# * As a SOURCE it is passed to `forward_propagation(sparse_injections=[...])`; the waveform is the
#   right-hand side S times the cell volume, in V*m (forward tutorial, section 1).
# * As a RECEIVER it is passed to `sparse_extractions=[...]` with zero waveforms; the engine
#   returns a copy with the recorded field filled in (E in V/m, row n at t = n*dt).
# * As the ZERO-OFFSET SECTION of the migration (section 6) it is passed to
#   `poststack_rtm(sparse_injections=[...])`: three points (the midpoints M_i) and one waveform
#   column per point, the recorded echoes in V/m in normal time order (the engine plays them
#   backwards itself).
#
# "Physical space" means positions are given in metres, not as cell indices; a point between
# nodes would be interpolated (ours are all on nodes).

# %%
_w = create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)
_src = AcquisitionPhysicalSpace(locations=[[SOURCES[1, 0], 0.0, SOURCES[1, 1]]],
                                waveforms={"E": _w[:, None]}, dt=DT, nt=NT)
_rec = AcquisitionPhysicalSpace(locations=[[RECEIVERS[1, 0], 0.0, RECEIVERS[1, 1]]],
                                waveforms={"E": np.zeros((NT, 1))}, dt=DT, nt=NT)
_zo = AcquisitionPhysicalSpace(locations=[[m[0], 0.0, m[1]] for m in MIDPOINTS],
                               waveforms={"E": np.zeros((NT, 3))}, dt=DT, nt=NT)
for label, acq in (("source of shot 1", _src), ("receiver of shot 1", _rec),
                   ("zero-offset section (empty here)", _zo)):
    print(f"{label}: locations {acq.locations.tolist()} m, waveforms "
          f"{ {k: v.shape for k, v in acq.waveforms.items()} } (nt, n_points), dt = {acq.dt * 1e12:.2f} ps, "
          f"nt = {acq.nt}, t0 = {acq.t0} s")

# %% [markdown]
# ### WavefieldParams: snapshots of the whole field
#
# `WavefieldParams(components=[...], time_snapshot_indexes=[...], spatial_step_interval=(1, 1, 1),
# storage="memory")` asks for pictures of whole field components at chosen time steps (step n is
# t = n*dt; the indexes must be in increasing order). `spatial_step_interval` keeps every
# k-th node (1 = all) and `storage="memory"` returns the arrays instead of writing files. It is
# passed to `poststack_rtm(wavefield_extractions=[...])` (section 6); the frames come back on the
# padded grid (see PMLParams), as an array (n_snapshots, nx_padded, nz_padded) in V/m.

# %%
_wp = WavefieldParams(components=["E"], time_snapshot_indexes=[100, 200],
                      spatial_step_interval=(1, 1, 1), storage="memory")
print(f"WavefieldParams: components {_wp.components}, steps {[int(n) for n in _wp.time_snapshot_indexes]} "
      f"(t = {[round(float(n * DT * 1e9), 2) for n in _wp.time_snapshot_indexes]} ns), stride "
      f"{_wp.spatial_step_interval}, storage {_wp.storage!r}; each frame will be "
      f"{(GRID.shape[0] + 2 * pml.width, GRID.shape[2] + 2 * pml.width)} (padded x, z)")

# %% [markdown]
# ### SimulationResult: what a simulation returns
#
# Every simulation verb returns one `SimulationResult`. Each field is filled only if you asked for
# that output, and stays None otherwise. In this file:
# * from `forward_propagation` (section 4): `sparse_extractions[i]`, a copy of your i-th receiver
#   container with `waveforms['E']` of shape (nt, n_receivers) filled in, V/m;
# * from `poststack_rtm` (section 6): `wavefield_extractions[i]`, a dictionary {component: array
#   (n_snapshots, nx_padded, nz_padded)}, V/m, for the i-th WavefieldParams: the migration frames;
# * `wall_time`: the run time in s.
# The other fields belong to other verbs (e.g. `image` for imaging, `checkpoints` for
# re-computing the wavefield backwards).

# %%
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])
print("an empty result (nothing requested):", {k: v for k, v in vars(SimulationResult()).items()})

# %% [markdown]
# ### Figure 1: model, acquisition and injection points
#
# The target is a single 10 cm cell, so the panel below the model zooms on it. Grey lines mark
# every 5th cell. The green diamonds are the midpoints where the migration injects the traces;
# the dotted lines are the zero-offset rays M_i -> target, along which the exploding-reflector
# wave travels.

# %%
fig = plt.figure(figsize=(11.0, 8.0))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.46])          # main panel: the whole model
ins = fig.add_axes([0.41, 0.09, 0.22, 0.25])         # zoom on the target, BELOW the main panel
epsr = np.asarray(materials(True).epsilon)[:, 0, :].T / EPS0
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ax.plot(SOURCES[:, 0], SOURCES[:, 1], "v", ms=10, color=C_REF, label="sources (fired one at a time)")
ax.plot(RECEIVERS[:, 0], RECEIVERS[:, 1], "^", ms=10, color=C_NUM, label="receivers (one per shot, 0.8 m below it)")
ax.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", ms=6, color=C_3,
        label="migration injection points (midpoints, z = 0.6 m)")
ax.plot(*TARGET, "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k, (s, r, m) in enumerate(zip(SOURCES, RECEIVERS, MIDPOINTS)):
    ax.annotate(f"S{k} ({s[0]:.2f}, {s[1]:.2f}) m", s, xytext=(9, 2), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.annotate(f"M{k} ({m[0]:.2f}, {m[1]:.2f}) m", m, xytext=(9, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8, color="#127a55")
    ax.annotate(f"R{k} ({r[0]:.2f}, {r[1]:.2f}) m", r, xytext=(9, -2), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.plot([m[0], TARGET[0]], [m[1], TARGET[1]], lw=0.8, ls=":", color=C_ERR)
ax.annotate(f"target ({TARGET[0]:.2f}, {TARGET[1]:.2f}) m", TARGET, xytext=(10, -4),
            textcoords="offset points", ha="left", va="top", fontsize=8)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -0.06)
ax.xaxis.tick_top()                                   # x axis on top, as on a depth section
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Dry sand, eps_r = 4, with one target node (eps_r = 4.8, mu_r = 1.05); "
             f"grid {NX0} x {NZ0} cells of {DX0 * 100:.0f} cm\n(grey lines every 5 cells); "
             "dotted: zero-offset rays from the injection points M_i to the target",
             fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
for i in range(0, NX0 + 1, 5):                        # every 5th cell boundary
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
xb0, zb = 0.06 * NX0 * DX0, 0.70 * NZ0 * DX0          # scale bar: one wavelength at f0
ax.plot([xb0, xb0 + LAMBDA], [zb, zb], color="k", lw=3, solid_capstyle="butt", zorder=3)
ax.text(xb0, zb - 0.8 * DX0, f"one wavelength at {F0 / 1e6:.0f} MHz:\n{LAMBDA:.2f} m "
        f"= {LAMBDA / DX0:.0f} cells", ha="left", va="bottom", fontsize=8, zorder=3,
        bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.5))
zoom = 3                                              # half-width of the zoom, in cells
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
XX, ZZ = np.meshgrid(np.arange(TARGET_CELL[0] - zoom, TARGET_CELL[0] + zoom + 1) * DX0,
                     np.arange(TARGET_CELL[1] - zoom, TARGET_CELL[1] + zoom + 1) * DX0)
ins.plot(XX, ZZ, ".", color=C_ERR, ms=3)
for v in np.arange(-zoom - 0.5, zoom + 1.0):           # every cell boundary in the zoom
    ins.axvline(TARGET[0] + v * DX0, color="#7a7a7a", lw=0.5)
    ins.axhline(TARGET[1] + v * DX0, color="#7a7a7a", lw=0.5)
ins.plot(*TARGET, "o", color="k", ms=5)
ins.set_xlabel(f"x (m)\nzoom: grid nodes (dots), cell boundaries (lines); dark square = the target cell, "
               f"{DX0 * 100:.0f} cm x {DX0 * 100:.0f} cm", fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):                 # dash-dot leader lines that never cross
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
fig.savefig(OUT / "psrtm_fig1_model_acquisition.png")
plt.close(fig)

# %% [markdown]
# ## 4. The data: three shots, with and without the target
#
# For each shot S_i we run the target model and the background model and keep the trace at R_i.
# Their difference (target - background) is the **scattered field**, the echo of the target alone:
# subtracting the background run removes the direct wave S_i -> R_i, which is about a thousand
# times stronger and would otherwise be migrated too (it would image as a strong artefact around
# the antennas). With real data you cannot run a "no-target" earth; there one removes the direct
# wave by processing (e.g. subtracting the mean trace). Here the subtraction is exact.
#
# We also check the zero-offset approximation of section 1: the exact echo time
# (|s - q| + |q - r|)/v against the zero-offset time 2|m - q|/v. Threshold 200 ps = 2 % of the
# 10 ns period (a phase error of 7 degrees at f0), fixed before running; geometry predicts 73 ps.

# %%
THR_ZO = 200e-12                                  # s, zero-offset approximation tolerance


def ricker_waveform():
    """Source waveform, rows n = 0..nt-1 at t = n*dt: Ricker of peak 1 V*m (line source q = w/dy of
    peak 1 V/m, dy = 1 m), peak at 1.5/f0."""
    return create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)


def run_three_shots(with_target):
    """Fire S0, S1, S2 one after the other; return E (V/m) at R_i for shot i, shape (3, nt)."""
    eng = engine(with_target)
    w = ricker_waveform()
    traces = []
    for s, r in zip(SOURCES, RECEIVERS):
        src = AcquisitionPhysicalSpace(locations=[[s[0], 0.0, s[1]]], waveforms={"E": w[:, None]},
                                       dt=DT, nt=NT)
        rec = AcquisitionPhysicalSpace(locations=[[r[0], 0.0, r[1]]], waveforms={"E": np.zeros((NT, 1))},
                                       dt=DT, nt=NT)
        with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
            res = eng.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
        traces.append(np.asarray(res.sparse_extractions[0].waveforms["E"], dtype=np.float64)[:, 0])
    return np.stack(traces)


tic = time.time()
BG = run_three_shots(False)
TG = run_three_shots(True)
SC = TG - BG                                      # scattered field (the echoes), (3, nt), V/m
print(f"forward runs (2 models x 3 shots): {time.time() - tic:.1f} s wall")

n_direct = np.linalg.norm(BG, axis=1)
n_echo = np.linalg.norm(SC, axis=1)
print("  trace | ||background|| V/m | ||echo|| V/m | echo/direct")
for k in range(3):
    print(f"   {k}    | {n_direct[k]:12.4e}       | {n_echo[k]:11.4e} | {n_echo[k] / n_direct[k]:.2e}")
check("echo_nonzero", n_echo.min() > 1e-6 * n_direct.max(),
      f"min ||echo|| = {n_echo.min():.3e} V/m > floor {1e-6 * n_direct.max():.1e} V/m "
      f"(1e-6 x ||direct||); echo/direct {(n_echo / n_direct).min():.1e}..{(n_echo / n_direct).max():.1e}")
zo_err = np.array([t_echo(k) - t_zero_offset(k) for k in range(3)])
check("zero_offset_approx", np.abs(zo_err).max() <= THR_ZO,
      f"max |(|s-q|+|q-r|)/v - 2|m-q|/v| = {np.abs(zo_err).max() * 1e12:.1f} ps <= "
      f"{THR_ZO * 1e12:.0f} ps (per trace: " + ", ".join(f"{e * 1e12:.1f}" for e in zo_err) + " ps)")

# %% [markdown]
# ## 5. Time-zero correction and the zero-offset section
#
# The radar fires at t = 0, but its Ricker pulse peaks 1.5/f0 = 15 ns later (this engine applies
# a source sample at its own time, with no extra half step: forward tutorial, section 6). So an
# echo of two-way time tau is centred near tau + 15 ns. The exploding-reflector picture needs the
# pulse centred on tau. We therefore shift every trace earlier by
#
#     n0 = round((1.5/f0) / dt)  samples
#
# (the rounding error is below dt/2 = 92 ps, under 1 % of a period), dropping the first n0
# samples and filling the end with zeros so the record keeps nt rows. This is the ordinary GPR
# "time-zero correction", a step on the data, not on the solver. (The Maxwell tutorial adds dt/2
# for its engine's half step; here round(81.8) and the Maxwell round(82.3) happen to give the same
# 82 samples.)
#
# The echo is not a copy of the Ricker. In a scalar 2-D world a point scatterer re-radiates the
# second time derivative of the incident field, and two cylindrical spreadings (source -> target,
# target -> receiver) each add a "half integration"; together the echo looks like MINUS the first
# time derivative of the Ricker: two lobes of opposite sign, just before and just after tau
# (compare the Maxwell tutorial, whose echo is one derivative further and so looks like a Ricker
# again). This shifts the image by a fraction of a wavelength at most; the tolerance in section 7
# allows for it.
#
# ### Figure 2: the three echoes as a zero-offset section
#
# A radargram has position along the horizontal axis and time downwards. Each wiggle is one
# corrected echo, drawn at its midpoint x_i and scaled by the same factor. The dashed curve is the
# diffraction hyperbola t(x) = 2 sqrt((x - x_q)^2 + (z_q - 0.6 m)^2) / v that a full zero-offset
# profile along z = 0.6 m would record; our three traces sample it at three points only.

# %%
N0 = int(round(T_PEAK / DT))                      # time-zero shift, samples (no half step in this engine)
DATA_ZO = np.zeros_like(SC)                       # time-zero-corrected scattered traces, (3, nt)
DATA_ZO[:, :NT - N0] = SC[:, N0:]
print(f"time-zero correction: {N0} samples = {N0 * DT * 1e9:.3f} ns "
      f"(1.5/f0 = {T_PEAK * 1e9:.3f} ns)")
peak_t = t[np.argmax(np.abs(DATA_ZO), axis=1)]
for k in range(3):
    print(f"  trace {k}: |echo| peak at {peak_t[k] * 1e9:7.3f} ns after correction; "
          f"zero-offset time 2|M-q|/v = {t_zero_offset(k) * 1e9:7.3f} ns; "
          f"difference {(peak_t[k] - t_zero_offset(k)) * 1e9:+.3f} ns")

fig, a = plt.subplots(figsize=(9.0, 6.0))
xs = np.linspace(0, (NX0 - 1) * DX0, 400)
hyp = 2.0 * np.hypot(xs - TARGET[0], TARGET[1] - MIDPOINTS[0, 1]) / V_BG
a.plot(xs, hyp * 1e9, ls="--", color=C_ERR, lw=1.0,
       label="diffraction hyperbola 2|m - q|/v of a full profile at z = 0.6 m")
scale = 2.0 / np.abs(DATA_ZO).max()                # 2 m of x per largest amplitude, same for all traces
for k in range(3):
    xk = MIDPOINTS[k, 0]
    wig = xk + scale * DATA_ZO[k]
    a.plot(wig, t * 1e9, color=C_NUM, lw=1.0)
    a.fill_betweenx(t * 1e9, xk, wig, where=wig > xk, color=C_NUM, alpha=0.5, lw=0)
    a.axvline(xk, color=C_ERR, lw=0.4)
    a.plot(xk, t_zero_offset(k) * 1e9, "D", color=C_3, ms=6)
    a.annotate(f"M{k}, x = {xk:.2f} m\nmax |E| {np.abs(DATA_ZO[k]).max():.2e} V/m", (xk, 2),
               xytext=(4, 0), textcoords="offset points", fontsize=8, va="top")
a.plot([], [], "D", color=C_3, label="2|M_i - q|/v at the three traces")
a.set_ylim(T_RECORD * 1e9, 0)
a.set_xlim(0, (NX0 - 1) * DX0)
a.set_xlabel("midpoint x (m)")
a.set_ylabel("two-way time after time-zero correction (ns)")
a.set_title("Fig. 2  Zero-offset section: scattered E (target - background), time-zero corrected;\n"
            f"wiggles scaled by {scale:.3g} m per V/m (same for all three; filled = positive)")
a.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig2_zero_offset_section.png")
plt.close(fig)

# %% [markdown]
# ## 6. Migration: one run, three traces injected together
#
# We build a NEW engine on the background model (no target: the migration only knows the
# background speed) and call `poststack_rtm` once with all three corrected traces, placed at
# their midpoints M_i. The engine halves the speed itself (eps x 4) and plays the traces
# backwards. We ask for the E frames at three steps of the "migration movie" and at step nt,
# which is the image. With a time-zero-corrected record, the frame at step nt - j is j steps
# before the end of the playback: the circle from trace i has then reached the radius
# |M_i - q| - (v/2) j dt, i.e. it is still (v/2) j dt short of the target. We choose j so that
# the circles are 3.0 m, 1.5 m and 0.5 m short of the target.
#
# Snapshots come back on the padded grid (model + absorbing layer); we cut the layer away.

# %%
MOVIE_DIST = (3.0, 1.5, 0.5)                      # m, how far the circles are still short of the target
MOVIE_STEPS = [NT - int(round(d / V_MIG / DT)) for d in MOVIE_DIST]


def migrate(traces, steps):
    """Post-stack RTM of a (3, nt) zero-offset section injected at the midpoints.

    Returns the E frames (V/m, arbitrary scale) at the propagation steps ``steps`` (increasing),
    cut to the model interior, shape (len(steps), nx, nz)."""
    eng = engine(False)                           # the migration model = background
    section = AcquisitionPhysicalSpace(
        locations=[[m[0], 0.0, m[1]] for m in MIDPOINTS],
        waveforms={"E": np.ascontiguousarray(traces.T)},     # (nt, 3 traces), in time order
        dt=DT, nt=NT)
    with contextlib.redirect_stdout(io.StringIO()):
        res = eng.poststack_rtm(
            sparse_injections=[section],
            wavefield_extractions=[WavefieldParams(components=["E"], time_snapshot_indexes=list(steps),
                                                   spatial_step_interval=(1, 1, 1), storage="memory")])
    raw = np.asarray(res.wavefield_extractions[0]["E"], dtype=np.float64)
    p = PML.width
    return raw.reshape(raw.shape[0], raw.shape[-2], raw.shape[-1])[:, p:-p, p:-p]


tic = time.time()
FRAMES = migrate(DATA_ZO, MOVIE_STEPS + [NT])
IMAGE = FRAMES[-1]                                # the migrated image: frame at step nt, (nx, nz)
print(f"migration (one run, 3 traces): {time.time() - tic:.1f} s wall; image shape {IMAGE.shape}")

# %% [markdown]
# ## 7. Check: does the image focus on the target?
#
# **Acceptance, fixed before the first migration was run**: the node of
# largest |E| in the image, searched over the WHOLE model (absorbing layer removed), must lie
# within
#
#     R_tol = lambda / 4 = 0.375 m  (3.75 cells)
#
# of the target node. Why lambda/4:
#
# * **Depth.** The image maps depth with half the speed, so one period of the wavelet spans
#   (v/2)/f0 = lambda/2 = 0.75 m of depth. A band-limited focus is a short wavelet in depth whose
#   lobes lie within +-lambda/4 of the true point; with the phase of the scalar 2-D echo
#   (section 5) and the extra cylindrical spreading of the migration itself, the image pulse at
#   the target is neither symmetric nor antisymmetric in depth (a phase of about 45 degrees), so
#   the largest lobe can be off-centre by about lambda/16..lambda/8 (0.1..0.2 m; we predict
#   0.1..0.3 m). Beyond lambda/4 the maximum would be on another lobe or on another event.
# * **Lateral.** With only three traces the lateral focus comes from the two side traces, which
#   see the target at an angle with sin(theta) = 8.5/10.18 = 0.84: lateral resolution about
#   lambda/(4 sin theta) = 0.45 m. The geometry is symmetric about x = 12.8 m, so we predict no
#   lateral error at all (at most one cell).
#
# We also report the **focus contrast**: the largest |E| within R_tol of the target divided by
# the largest |E| farther than one wavelength from it. Each trace alone images as a circle around
# its injection point (all positions with the right two-way time); the three circles cross only at
# the target, so there the three add up. Prediction (fixed in advance): about 1.4, the value the
# Maxwell tutorial measured for the same geometry (the side circles are weaker: longer paths, more
# spreading). The check only asks for > 1, i.e. no single circle or side lobe is stronger than the
# focus; the 1.4 is a prediction, not a gate.

# %%
R_TOL = LAMBDA / 4.0                              # m, acceptance radius around the target
XN = np.arange(NX0) * DX0                         # node x, m
ZN = np.arange(NZ0) * DX0                         # node z, m
RR = np.hypot(XN[:, None] - TARGET[0], ZN[None, :] - TARGET[1])   # distance of each node to the target, m


def focus(img):
    """(x, z) in m of the node of max |img|, its distance to the target (m) and the max |img|."""
    i, j = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return np.array([XN[i], ZN[j]]), float(RR[i, j]), float(np.abs(img[i, j]))


FOCUS, FOCUS_ERR, FOCUS_VAL = focus(IMAGE)
contrast = np.abs(IMAGE[RR <= R_TOL]).max() / np.abs(IMAGE[RR > LAMBDA]).max()
print(f"image maximum |E| = {FOCUS_VAL:.4e} V/m (arbitrary scale) at ({FOCUS[0]:.2f}, {FOCUS[1]:.2f}) m; "
      f"target at ({TARGET[0]:.2f}, {TARGET[1]:.2f}) m; dx = {FOCUS[0] - TARGET[0]:+.2f} m, "
      f"dz = {FOCUS[1] - TARGET[1]:+.2f} m, distance {FOCUS_ERR:.3f} m")
prof = IMAGE[TARGET_CELL[0], :] / FOCUS_VAL              # depth profile through the target
jp, jn = int(np.argmax(prof)), int(np.argmin(prof))
print(f"depth profile at x = {TARGET[0]:.2f} m: largest positive lobe {prof[jp]:+.2f} at z = {ZN[jp]:.2f} m, "
      f"largest negative lobe {prof[jn]:+.2f} at z = {ZN[jn]:.2f} m (values / max |image|)")
check("image_nonzero", FOCUS_VAL > 0 and np.isfinite(IMAGE).all(),
      f"max |image| = {FOCUS_VAL:.3e} V/m, all values finite")
check("image_max_at_target", FOCUS_ERR <= R_TOL,
      f"max |image| at ({FOCUS[0]:.2f}, {FOCUS[1]:.2f}) m, {FOCUS_ERR:.3f} m from the target "
      f"<= R_tol = lambda/4 = {R_TOL:.3f} m")
check("focus_contrast", contrast > 1.0,
      f"max |image| within lambda/4 of the target / max |image| farther than lambda = {contrast:.2f} > 1 "
      f"(predicted ~1.4)")

# %% [markdown]
# ### Figure 3: the migration movie
#
# Frames of the played-back record at half speed. Each injected trace makes a circular wave
# that grows from its injection point (green diamond); the strong circle is the centre trace,
# the faint ones the side traces (longer paths, weaker echoes). The dashed circles have radius
# |M_i - q| - d around each M_i, where the strongest part of each wave should be when it is
# still d short of the target. At step nt (right) all three circles pass through the target.

# %%
fig, axs = plt.subplots(1, 4, figsize=(15.0, 3.0), sharey=True)
ext_n = [0, (NX0 - 1) * DX0, (NZ0 - 1) * DX0, 0]
vm = np.abs(FRAMES).max()
for n, a in enumerate(axs):
    a.imshow(FRAMES[n].T, extent=ext_n, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
    a.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", color=C_3, ms=4)
    a.plot(*TARGET, "o", mfc="none", mec="k", ms=6)
    if n < 3:
        for m in MIDPOINTS:
            a.add_patch(matplotlib.patches.Circle(m, dist(m, TARGET) - MOVIE_DIST[n], fill=False,
                                                  ls="--", lw=0.7, ec=C_ERR))
        a.set_title(f"step nt - {NT - MOVIE_STEPS[n]}: circles {MOVIE_DIST[n]:.1f} m short of the target")
    else:
        a.set_title("step nt: the image")
    a.set_xlim(ext_n[0], ext_n[1])                    # keep the dashed circles inside the model frame
    a.set_ylim(ext_n[2], ext_n[3])
    a.set_xlabel("x (m)")
    a.grid(False)
axs[0].set_ylabel("z (m)")
fig.suptitle(f"Fig. 3  Migration movie, E (one colour scale, |max| = {vm:.2e} V/m, arbitrary units)", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig3_migration_movie.png", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ### Figure 4: the migrated image
#
# The whole section, with a zoom on the target below it (same style as Figure 1). This is an
# honest picture of what three traces can do: the focus at the target is where three circles
# cross; each circle remains visible as a "smile" through the whole section (its parts away from
# the target have nothing to cancel them, because there are no neighbouring traces), and the focus
# has side lobes. A dense profile (many traces) would cancel the circles everywhere except at the
# target. The dashed circle in the zoom is the acceptance radius lambda/4; the cross is the image
# maximum.

# %%
fig = plt.figure(figsize=(11.0, 8.0))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.46])
ins = fig.add_axes([0.38, 0.06, 0.28, 0.28])
vm = np.abs(IMAGE).max()
im = ax.imshow(IMAGE.T, extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
for k, m in enumerate(MIDPOINTS):
    ax.add_patch(matplotlib.patches.Circle(m, dist(m, TARGET), fill=False, ls=":", lw=0.7, ec=C_ERR))
ax.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", color=C_3, ms=6, label="injection points M_i")
ax.plot(*TARGET, "o", ms=9, mfc="none", mec="k", label="true target")
ax.plot(*FOCUS, "x", ms=8, color="k", label="image maximum")
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -0.06)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title("Fig. 4  Post-stack RTM image of the three traces (E at step nt, arbitrary units); "
             "dotted: circles |x - M_i| = |M_i - q|\n"
             f"image maximum at ({FOCUS[0]:.2f}, {FOCUS[1]:.2f}) m, {FOCUS_ERR:.2f} m from the target",
             fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
cb.set_label("E (V/m, arbitrary scale)", fontsize=8)
zoom = 12                                             # half-width of the zoom, cells (1.2 m)
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(IMAGE.T, extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
ins.add_patch(matplotlib.patches.Circle(TARGET, R_TOL, fill=False, ls="--", lw=1.0, ec="k"))
ins.plot(*TARGET, "o", ms=7, mfc="none", mec="k")
ins.plot(*FOCUS, "x", ms=8, color="k")
ins.set_xlabel(f"x (m)\nzoom +-{zoom * DX0:.1f} m; dashed: acceptance radius lambda/4 = {R_TOL:.3f} m",
               fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
fig.savefig(OUT / "psrtm_fig4_image.png")
plt.close(fig)

# %% [markdown]
# ### Figure 5: profiles through the target
#
# Left: the image along the vertical line x = 12.80 m (depth profile). Right: along the
# horizontal line z = 6.20 m (lateral profile). Both are divided by the image maximum. The grey
# band is +-lambda/4 around the target. In depth the focus is a short wavelet (period lambda/2 =
# 0.75 m in the image); laterally it is wider, because the lateral resolution comes only from the
# two side traces.

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 3.8))
ixq, izq = TARGET_CELL
a1.axvspan(TARGET[1] - R_TOL, TARGET[1] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a1.plot(ZN, IMAGE[ixq, :] / vm, color=C_NUM)
a1.axvline(TARGET[1], color="k", lw=0.8, ls="--")
a1.set_xlabel("depth z (m)")
a1.set_ylabel("E / max |E|")
a1.set_title(f"depth profile at x = {TARGET[0]:.2f} m (dashed: target depth)")
a2.axvspan(TARGET[0] - R_TOL, TARGET[0] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a2.plot(XN, IMAGE[:, izq] / vm, color=C_NUM)
a2.axvline(TARGET[0], color="k", lw=0.8, ls="--")
a2.set_xlabel("x (m)")
a2.set_title(f"lateral profile at z = {TARGET[1]:.2f} m (dashed: target x)")
fig.suptitle("Fig. 5  Image profiles through the target; grey band: +-lambda/4")
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig5_profiles.png")
plt.close(fig)

# %% [markdown]
# ## 8. What if you forget the time-zero correction?
#
# We migrate the UNcorrected traces (the scattered field as recorded, pulse peak 15 ns late) and
# look at two frames of the same run:
#
# * **step nt** (what you would call "the image"): the record now ends 15 ns "too late", so the
#   backward wave runs 15 ns too long, passes the focus and keeps going: at half speed that is
#   (v/2) x 15 ns = 1.1 m. The circles no longer cross at one point; the image is smeared and
#   its maximum lands deeper than the target. Prediction (fixed in advance): more than lambda/4
#   too deep.
# * **step nt - n0**: stopping n0 steps early is exactly the same as shifting the data n0 samples
#   earlier (the equations are linear and start from rest, so a delayed input gives the same
#   output, delayed). This frame must equal the image of section 6 to round-off. This also
#   confirms that the library does no time-zero correction of its own.
#
# Note: the geometry is symmetric about x = 12.80 m, so the smeared uncorrected image has two
# equally strong maxima, mirror images left and right of x = 12.80 m. Which of the two is
# reported depends on the last digits of the arithmetic (CPU and GPU pick different ones); the
# check therefore tests only the depth.

# %%
RAW = migrate(SC, [NT - N0, NT])
focus_raw, err_raw, _ = focus(RAW[1])
print(f"uncorrected data, frame at step nt: maximum at ({focus_raw[0]:.2f}, {focus_raw[1]:.2f}) m, "
      f"{err_raw:.2f} m from the target (predicted ~{V_MIG * N0 * DT:.2f} m too deep)")
check("time_zero_matters", focus_raw[1] - TARGET[1] > R_TOL,
      f"without time-zero correction the image maximum is {focus_raw[1] - TARGET[1]:+.2f} m deeper than "
      f"the target (> lambda/4 = {R_TOL:.3f} m; predicted ~{V_MIG * N0 * DT:.2f} m)")
equiv = np.abs(RAW[0] - IMAGE).max() / np.abs(IMAGE).max()
check("time_zero_equivalence", equiv <= 1e-12,
      f"max |frame(nt - n0, raw data) - image(corrected data)| / max |image| = {equiv:.2e} <= 1e-12")

fig, axs = plt.subplots(1, 2, figsize=(13.0, 3.9), sharey=True)
for a, img, ttl, fp in ((axs[0], IMAGE, "with time-zero correction (section 6)", FOCUS),
                        (axs[1], RAW[1], "WITHOUT time-zero correction, frame at step nt", focus_raw)):
    v = np.abs(img).max()
    a.imshow(img.T, extent=ext, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper")
    a.plot(*TARGET, "o", ms=8, mfc="none", mec="k")
    a.plot(*fp, "x", ms=8, color="k")
    a.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", color=C_3, ms=4)
    a.set_title(f"{ttl}\nmaximum (x) at ({fp[0]:.2f}, {fp[1]:.2f}) m; circle: true target")
    a.set_xlabel("x (m)")
    a.grid(False)
axs[0].set_ylabel("z (m)")
fig.suptitle("Fig. 6  Time zero matters (each panel on its own colour scale)", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig6_time_zero.png", bbox_inches="tight")
plt.close(fig)

np.savez(OUT / "poststack_rtm.npz", t=t, background=BG, target=TG, scattered=SC, data_zero_offset=DATA_ZO,
         image=IMAGE, image_uncorrected=RAW[1], x=XN, z=ZN, midpoints_m=MIDPOINTS, target_m=TARGET,
         time_zero_shift_samples=N0)

# %% [markdown]
# ## 9. Summary
#
# * Three scattered traces (target run minus background run, the direct wave removed exactly)
#   were treated as a zero-offset section at the source-receiver midpoints. The zero-offset
#   approximation costs 73 ps on the side traces (0.7 % of a period) and nothing on the centre one.
# * After a time-zero correction of 82 samples (15.04 ns; this engine has no half-step source
#   delay) the three traces were played back together in ONE run of
#   `TelegrapherDevito.poststack_rtm`, which halves the speed itself (eps x 4) and returns the
#   image as the frame at step nt.
# * The image maximum lies at (12.80, 6.30) m, 0.10 m (one cell) below the target node
#   (12.80, 6.20) m, inside the acceptance radius lambda/4 = 0.375 m fixed in advance. Laterally
#   it is exact, as the symmetric geometry predicts. In depth the focus is a lopsided wavelet
#   (+1.00 at 6.30 m, -0.70 at 6.00 m): the target sits between the two lobes, closer to the
#   stronger one. (The Maxwell tutorial found the same maximum, with lobes of nearly equal size:
#   its TM echo carries one more time derivative.)
# * Three traces give an honest but sparse image: the three circles stay visible through the
#   whole section, and the focus is 1.66 times stronger than the strongest single circle
#   (we predicted about 1.4). More traces would cancel the circles away from the target.
# * Forgetting the time-zero correction moves the image maximum 1.2 m too deep and smears it.
# * Same answer on CPU and GPU (developer's measurement, 2026-10-19, RTX 3090): the image agreed
#   with the CPU image to 3e-12 of its maximum, and every CHECK line was identical.
#
# **Try it yourself:** set `velocity_scale=1.1` in `poststack_rtm` (a 10 % too fast migration
# speed) and see where the focus goes; or add traces between the three midpoints and watch the
# circles cancel.

# %%
wall = time.time() - T_START_WALL
cpu_self = time.process_time() - T_START_CPU
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
cpu_children = ru.ru_utime + ru.ru_stime
print(f"Runtime: {wall:.0f} s wall, {cpu_self:.0f} s CPU in this process (all threads) + "
      f"{cpu_children:.0f} s CPU in compiler sub-processes; host {socket.gethostname()}, "
      f"device: {DEVITO_ACTUAL}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'unset')}, "
      f"{os.cpu_count()} logical CPUs")
n_fail = sum(not ok for _, ok, _ in CHECKS)
print(f"{len(CHECKS)} checks, {n_fail} FAIL")
print(f"figures and data written to {OUT.relative_to(REPO) if REPO is not None else OUT}")
