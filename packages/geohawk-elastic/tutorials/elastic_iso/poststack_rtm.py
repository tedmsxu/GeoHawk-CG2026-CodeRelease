# %% [markdown]
# # Elastic post-stack reverse-time migration in 2-D: imaging one point target with three traces
#
# Runtime (CPU, measured): 95 s wall, linan-Precision-7670, 24 threads, 92ce332, 2026-10-20
#
# (Whole script on the CPU through `python`, all 24 hardware threads (OMP_NUM_THREADS=24), library
# at 92ce332, on an otherwise idle machine, with a COLD Devito compile cache (an empty cache folder,
# so every operator was compiled: 6 s of compiler CPU time). 8 simulations of 296 x 165 cells x
# 1420 steps; 0.28 GB peak memory.)
#
# **Where this tutorial sits.** It follows `packages/geohawk-elastic/tutorials/elastic_iso/forward.py` and uses exactly the
# same model: a 1024 m x 500 m section of sediment (vp = 2000 m/s, vs = 1150 m/s, rho = 2000
# kg/m^3) with ONE small stiff and dense target in the middle, three explosive shots (left,
# centre, right), each recorded at one receiver 32 m below its source. Here we turn those three
# traces into a **depth image** with post-stack (exploding-reflector) reverse-time migration
# (RTM), and check that the image puts the target where it really is.
#
# The data are computed again in this file (it does not read the forward tutorial's output), so
# you can run it on its own. Steps:
#
# 1. simulate the three shots with and without the target, recording the **pressure**; the
#    difference is the target's echo;
# 2. treat the three echoes as a **zero-offset section** (one trace per position, as if source
#    and receiver were at the same point) and correct their time zero;
# 3. inject the three traces, played backwards in time, TOGETHER in ONE simulation at half the
#    wave speeds: the energy re-focuses on the target;
# 4. predict, BEFORE migrating, how strongly the three traces can focus (the "focus contrast"),
#    then check the position of the focus against the true target, with a tolerance fixed in
#    advance, and the contrast against its prediction.
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-elastic/tutorials/elastic_iso/poststack_rtm.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers; you do not
# need the `jupytext` package). Everything it writes goes to `tutorials/_out/elastic_iso/`. It
# uses a GPU if a usable one is found, otherwise the CPU (section 2).
#
# **What you should know first:** the forward tutorial (velocity-stress equations, P and S waves,
# explosive line source, scattered field = target run minus background run), and what a
# zero-offset (common-offset) section is.

# %% [markdown]
# ## 1. The idea: migration with an exploding reflector
#
# **Zero-offset data.** In a zero-offset survey the source and the receiver sit at the same point
# m. A wave goes down to a reflector point q and comes back up the same way, so the echo arrives
# at the two-way time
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
# through the target. That circle holds every point that could have produced the same echo time;
# one trace alone cannot tell where on it the target is. Three circles around three different
# points cross at one place only: the target. With a dense profile (a trace every few metres) the
# circles add up at the target and cancel everywhere else.
#
# **Which wave, which data? (the elastic part).** A solid carries two waves, and the exploding
# reflector picture needs ONE speed. In the forward tutorial the echoes came back as a P echo
# (P down, P up) and, on the side traces, a converted echo (P down, S up), whose two-way time
# mixes vp and vs. Neither "half vp" nor "half vs" puts the converted echo at the right place, so
# migrating it would draw a second, wrong circle. We therefore record **pressure**,
# p = -(txx + tyy + tzz)/3 (the mean of the three normal stresses, with the sign of a fluid
# pressure: positive when the rock is squeezed). An S wave does not change the volume, so it
# leaves the normal stresses' sum at zero: **pressure records the P echo only**. This is what a
# hydrophone measures, and it is the "pressure-type" data that the engine's exploding reflector
# expects.
#
# **What the library does (read from the docstring and the code of `ElasticDevito.poststack_rtm`
# and `elastic_poststack_rtm_devito` in `elastic_iso/poststack_rtm.py`):**
#
# * you build the engine on the **background (migration) model**, the true speeds of the ground
#   *without* the target (in practice you do not know the target; you know the background);
# * the engine copies that model and multiplies **both vp and vs** by 1/2 (vp/2 = 1000 m/s here).
#   You do NOT halve the speeds yourself (the optional `velocity_scale` would scale them further;
#   we leave it at 1);
# * data under the key 'p' are injected as an **explosion** (the same stress-glut coupling as the
#   forward source 'p': subtracted from the three normal stresses), the "exploding reflector"; an
#   explosion in a homogeneous solid radiates only P, so the halved vs plays no role here;
# * it reverses your traces in time (row nt-1 first), runs the ordinary solver for nt time steps,
#   and the image is the field at **propagation step nt**. You ask for it as a snapshot whose
#   `time_snapshot_indexes` contains nt; earlier steps are frames of the "migration movie". We
#   ask for txx, tyy, tzz and form the pressure ourselves, exactly as the engine's own derived
#   'p' image does.
#
# The image amplitude is not a reflection coefficient (the injected traces are treated as source
# strengths, so the image has the units of stress, Pa, but an arbitrary scale): only the
# **position** of the focus, and how strongly it stands out, are meaningful.
#
# **Our three traces are almost zero-offset.** Each receiver sits 32 m below its source, on the
# same vertical line. The true path is source -> target -> receiver, length |s - q| + |q - r|.
# We use the **midpoint** m = (s + r)/2, i.e. (x_i, 24 m), as the zero-offset position and
# replace that length by 2 |m - q|. For the centre trace source, receiver, midpoint and target lie
# on one vertical line, so the two lengths are equal exactly. For the side traces the target is
# off to the side and the two legs differ a little; the difference is a second-order effect of
# the offset (it grows like offset^2 / distance). Section 4 checks this number. The midpoint is
# the natural choice because for a small offset h the exact path length is 2|m - q| + O(h^2)
# about the midpoint, while about any other point (the source, say) the error is first order in h.
#
# **Time zero.** In the exploding-reflector picture the reflector fires at t = 0 with a pulse
# centred on t = 0. Our simulated shot instead fires a Ricker whose peak comes 1.5/f0 = 75 ms
# after t = 0. In seismic processing one removes such a delay with a **time-zero correction**
# (for a known source wavelet: shift every trace earlier by the delay). We do that in section 5,
# and in section 8 we show what happens if you forget it.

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
# The one public import of the isotropic elastic engine: the engine class, the material container
# (vp, vs, rho), the grid, the absorbing layer, the acquisition (sources/receivers), snapshot
# settings and the result. The engine's post-stack migration is the method
# ElasticDevito.poststack_rtm.
from GeoHawk.simulations.elastic_iso.forward import (  # noqa: E402
    ElasticDevito, MaterialGrid, Grid, PMLParams, AcquisitionPhysicalSpace, WavefieldParams,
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
(OUT / "elastic_iso").mkdir(parents=True, exist_ok=True)
# Keep every product out of version control: the folder ignores itself.
(OUT / ".gitignore").write_text("*\n")
OUT = OUT / "elastic_iso"

# A fixed set of plot colours: numerical result, analytic reference, error, extra series.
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
# Exactly as in the forward tutorial:
#
# * Grid: 256 x 125 cells in (x, z), dx = dz = 4 m (1024 m x 500 m); x horizontal, z down,
#   z = 0 the top of the model. Absorbing layers (CPML) of 20 cells (80 m) outside the model on
#   all four sides, so the top is not a free surface.
# * Background: vp = 2000 m/s, vs = 1150 m/s, rho = 2000 kg/m^3.
# * Wavelet: Ricker, f0 = 20 Hz, peak at 1.5/f0 = 75 ms; P wavelength 100 m = 25 cells, S
#   wavelength 57.5 m = 14.4 cells (dx = 4 m was chosen for about 15 cells per S wavelength).
# * Target: one grid node at cell (128, 62) = (512, 248) m, vp 2200 m/s (+10 %), vs 1380 m/s
#   (+20 %), rho 2300 kg/m^3 (+15 %).
# * Explosive sources S0, S1, S2 at x = 43, 128, 213 cells (172, 512, 852 m), z = 2 cells (8 m);
#   receiver R_i 32 m directly below S_i (z = 40 m); shot i is recorded at R_i only: 3 traces,
#   here of the pressure.
# * Numerics: space_order = 8, time step half of the largest stable one.
#
# New here: the **injection points** of the migration, the midpoints M_i = (x_i, 24 m), i.e.
# z = 6 cells, half way between S_i and R_i.
#
# A note on the grid: the migration runs at half the speeds, so the P wavelength there is only
# 50 m = 12.5 cells at f0. That is coarser than the forward runs but still enough for the
# 8th-order differences to place the focus to within a cell. (The halved S wavelength, 7.2 cells,
# does not matter: the exploding reflector radiates no S wave.)

# %%
DX0 = 4.0                        # grid spacing dx = dz, m (14.4 cells per S wavelength at f0)
NX0, NZ0 = 256, 125              # grid size in cells (x, z): 1024 m x 500 m
DY = 1.0                         # spacing of the invariant axis, m (=1 so that waveform = line-source strength)
VP_BG, VS_BG, RHO_BG = 2000.0, 1150.0, 2000.0     # background P speed, S speed (m/s), density (kg/m^3)
VP_TG, VS_TG, RHO_TG = 2200.0, 1380.0, 2300.0     # the one target node: +10 %, +20 %, +15 %
TARGET_CELL = (128, 62)          # the one target node (z = 62 is the centre row of 0..124)
TARGET = np.array([TARGET_CELL[0] * DX0, TARGET_CELL[1] * DX0])   # (x, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 8 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 40 m, 32 m below their source
STATION_X_CELLS = (43, 128, 213) # 1/6, 1/2, 5/6 of the width
SOURCES = np.array([[ix * DX0, SOURCE_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])      # m
RECEIVERS = np.array([[ix * DX0, RECEIVER_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])  # m
MIDPOINTS = 0.5 * (SOURCES + RECEIVERS)  # zero-offset positions = injection points, (x_i, 24 m)
F0 = 20.0                        # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 80.0             # absorbing layer thickness, m (20 cells)
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT = 0.5                    # dt = 0.5 x the largest stable time step

LAMBDA = VP_BG / F0                                           # P wavelength at f0, m
V_MIG = VP_BG / 2.0                                           # exploding-reflector (P) speed, m/s


def dist(p, q):
    """Distance in metres between two (x, z) points."""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def t_echo(k):
    """Straight-ray travel time (s) of the P echo, source k -> target -> receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / VP_BG


def t_converted(k):
    """Straight-ray travel time (s) of the converted echo, P from source k to the target, S back."""
    return dist(SOURCES[k], TARGET) / VP_BG + dist(TARGET, RECEIVERS[k]) / VS_BG


def t_zero_offset(k):
    """Zero-offset two-way time (s) at midpoint k: 2 |m_k - q| / vp."""
    return 2.0 * dist(MIDPOINTS[k], TARGET) / VP_BG


# Record length as in the forward tutorial: wavelet peak + latest echo (the converted one) + 3/f0.
T_RECORD = T_PEAK + max(t_converted(k) for k in range(3)) + 3.0 / F0


def staggered_weight_sum(order):
    """Sum of |c_k| of the staggered finite-difference first derivative of the given (even) order.

    The weights c_k (k = 1..order/2) of df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx
    follow from matching the Taylor series: sum_k c_k (2k-1)^(2j-1) = 1 for j = 1, 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return float(np.abs(np.linalg.solve(A, rhs)).sum())


# Largest stable time step in 2-D: dt_max = dx / (vp sqrt(2)) / S, S the sum of the magnitudes of
# the staggered derivative weights (1.2863 for order 8). We use half of it for the background vp
# (the target node then runs at 0.55 of its own limit).
DT = COURANT * DX0 / (VP_BG * np.sqrt(2.0)) / staggered_weight_sum(SPACE_ORDER)
NT = int(np.ceil(T_RECORD / DT)) + 1
t = np.arange(NT) * DT                                        # time of row n of a trace, s
SHAPE = (NX0, 1, NZ0)
GRID = Grid(shape=SHAPE, spacing=(DX0, DY, DX0), nt=NT, dt=DT)
with contextlib.redirect_stdout(io.StringIO()):               # the container prints its settings
    PML = PMLParams(width=int(round(PML_THICKNESS / DX0)), faces=("x-", "x+", "z-", "z+"))


def materials(with_target):
    """MaterialGrid of the background (with_target=False) or of the model with the target node."""
    vp, vs, rho = np.full(SHAPE, VP_BG), np.full(SHAPE, VS_BG), np.full(SHAPE, RHO_BG)
    if with_target:
        i, j = TARGET_CELL
        vp[i, 0, j], vs[i, 0, j], rho[i, 0, j] = VP_TG, VS_TG, RHO_TG   # the ONE target node
    with contextlib.redirect_stdout(io.StringIO()):               # the container prints its shape
        return MaterialGrid(vp=vp, vs=vs, rho=rho, spacing=(DX0, DY, DX0))


def engine(with_target):
    """A 2-D isotropic elastic engine (float64) on the tutorial grid."""
    with contextlib.redirect_stdout(io.StringIO()):               # hide the engine's messages
        return ElasticDevito(GRID, materials(with_target), space_order=SPACE_ORDER, pml=PML,
                             dtype="float64")


print(f"background vp {VP_BG:.0f} m/s, vs {VS_BG:.0f} m/s; migration (P) speed {V_MIG:.0f} m/s; "
      f"P wavelength at f0 {LAMBDA:.1f} m = {LAMBDA / DX0:.1f} cells")
print(f"dt = {DT * 1e3:.4f} ms, nt = {NT}, record length {T_RECORD * 1e3:.2f} ms, "
      f"absorbing layer {PML.width} cells")
for k in range(3):
    print(f"  trace {k}: S{k} ({SOURCES[k, 0]:.0f}, {SOURCES[k, 1]:.0f}) m, R{k} ({RECEIVERS[k, 0]:.0f}, "
          f"{RECEIVERS[k, 1]:.0f}) m, injected at M{k} ({MIDPOINTS[k, 0]:.0f}, {MIDPOINTS[k, 1]:.0f}) m; "
          f"P echo {t_echo(k) * 1e3:7.3f} ms, zero-offset 2|M-q|/vp {t_zero_offset(k) * 1e3:7.3f} ms")

# %% [markdown]
# ## 3a. The data containers this tutorial uses
#
# The same six containers as in the forward tutorial (see its section 3a for each one in detail):
# `Grid` (nodes, spacing in m, nt, dt in s), `MaterialGrid` (vp, vs in m/s and rho in kg/m^3 per
# node), `PMLParams` (absorbing layer, added OUTSIDE your model), `AcquisitionPhysicalSpace`
# (absolute positions in m, `Grid.origin` included, and waveforms {component: (nt, n_points)}),
# `WavefieldParams` (snapshots, which come back on the padded grid) and `SimulationResult`. Two of
# them are used in a new way here:
#
# * the receivers record the three normal stresses 'txx', 'tyy', 'tzz' (Pa; on the grid nodes, so
#   no interpolation; row n is the stress at (n + 1) dt, see section 5), from which we form the
#   pressure;
# * the zero-offset section is ONE `AcquisitionPhysicalSpace` with the three midpoints as
#   locations and waveforms {'p': (nt, 3)}, passed to `poststack_rtm(sparse_injections=[...])`.
#   The key 'p' tells the engine to inject the traces as explosions (exploding reflectors).

# %%
print(f"Grid: shape {GRID.shape}, spacing {GRID.spacing} m, nt = {GRID.nt}, dt = {GRID.dt * 1e3:.4f} ms")
_m = materials(True)
print(f"MaterialGrid: vp {_m.vp.min():.0f}..{_m.vp.max():.0f} m/s, vs {_m.vs.min():.0f}..{_m.vs.max():.0f} m/s, "
      f"rho {_m.rho.min():.0f}..{_m.rho.max():.0f} kg/m^3, spacing {_m.spacing} m")
print(f"PMLParams: width {PML.width} cells = {PML.width * DX0:.0f} m, faces {PML.faces}, R_0 = {PML.R_0}")
_sec = AcquisitionPhysicalSpace(locations=[[m[0], 0.0, m[1]] for m in MIDPOINTS],
                                waveforms={"p": np.zeros((NT, 3))}, dt=DT, nt=NT)
print(f"zero-offset section container: locations {_sec.locations.tolist()} m, waveforms "
      f"{ {k: v.shape for k, v in _sec.waveforms.items()} } (nt, traces)")
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])

# %% [markdown]
# ### Figure 1: model, acquisition and injection points
#
# As in the forward tutorial, plus the injection points M_i (green diamonds) and, dashed, the
# circles |x - M_i| = |M_i - q| on which each trace alone would put the target.

# %%
fig = plt.figure(figsize=(11.0, 8.0))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.46])
ins = fig.add_axes([0.41, 0.09, 0.22, 0.25])
vsp = _m.vs[:, 0, :].T
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(vsp, extent=ext, cmap="Greys", vmin=900, vmax=1500, origin="upper")
ax.plot(SOURCES[:, 0], SOURCES[:, 1], "v", ms=10, color=C_REF, label="explosive sources (fired one at a time)")
ax.plot(RECEIVERS[:, 0], RECEIVERS[:, 1], "^", ms=10, color=C_NUM, label="pressure receivers (32 m below)")
ax.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", ms=7, color=C_3, label="injection points M_i (midpoints)")
ax.plot(*TARGET, "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k, m in enumerate(MIDPOINTS):
    ax.add_patch(matplotlib.patches.Circle(m, dist(m, TARGET), fill=False, ls="--", lw=0.7, ec=C_ERR))
    ax.annotate(f"M{k} ({m[0]:.0f}, {m[1]:.0f}) m", m, xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8)
ax.annotate(f"target ({TARGET[0]:.0f}, {TARGET[1]:.0f}) m", TARGET, xytext=(10, -4),
            textcoords="offset points", ha="left", va="top", fontsize=8)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -3.0)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Sediment, vp = {VP_BG:.0f} m/s, vs = {VS_BG:.0f} m/s, rho = {RHO_BG:.0f} kg/m^3, one target "
             f"node (vp {VP_TG:.0f}, vs {VS_TG:.0f}, rho {RHO_TG:.0f}); grid {NX0} x {NZ0} cells of "
             f"{DX0:.0f} m\n(colour: vs; grey lines every 5 cells); dashed: circles |x - M_i| = |M_i - q|",
             fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
for i in range(0, NX0 + 1, 5):
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
zoom = 3
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(vsp, extent=ext, cmap="Greys", vmin=900, vmax=1500, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
xs = np.arange(TARGET_CELL[0] - zoom, TARGET_CELL[0] + zoom + 1) * DX0
zs = np.arange(TARGET_CELL[1] - zoom, TARGET_CELL[1] + zoom + 1) * DX0
XX, ZZ = np.meshgrid(xs, zs)
ins.plot(XX, ZZ, ".", color=C_ERR, ms=3)
for v in np.arange(-zoom - 0.5, zoom + 1.0):
    ins.axvline(TARGET[0] + v * DX0, color="#7a7a7a", lw=0.5)
    ins.axhline(TARGET[1] + v * DX0, color="#7a7a7a", lw=0.5)
ins.plot(*TARGET, "o", color="k", ms=5)
ins.set_xlabel(f"x (m)\nzoom: grid nodes (dots), cell boundaries (lines); dark square = the target cell, "
               f"{DX0:.0f} m x {DX0:.0f} m", fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
fig.savefig(OUT / "psrtm_fig1_model_acquisition.png")
plt.close(fig)

# %% [markdown]
# ## 4. The data: three shots, with and without the target
#
# For each shot S_i we run the target model and the background model and keep the pressure at
# R_i. Their difference (target - background) is the **scattered field**, the echo of the target
# alone: subtracting the background run removes the direct wave S_i -> R_i, which is thousands of
# times stronger and would otherwise be migrated too (it would image as a strong artefact around
# the sources). With real data you cannot run a "no-target" earth; there one removes the direct
# wave by processing (e.g. muting it). Here the subtraction is exact.
#
# We also check two things fixed before running:
#
# * the zero-offset approximation of section 1: the exact echo time (|s - q| + |q - r|)/vp against
#   the zero-offset time 2|m - q|/vp. Threshold 1 ms = 2 % of the 50 ms period (a phase error of
#   7 degrees at f0); geometry predicts 0.22 ms on the side traces, 0 on the centre one;
# * that the pressure carries **no converted (S) echo**: on the side traces the energy in the
#   window of the converted echo (t_PS .. t_PS + 2.8/f0) must be below 10 % of the energy in the
#   P echo window (t_PP .. t_PP + 2.8/f0). (In vz, the forward tutorial shows a strong converted
#   echo there.) What is left in that window is only the tail of the P echo.

# %%
THR_ZO = 1.0e-3                                   # s, zero-offset approximation tolerance
THR_NO_S = 0.10                                   # max ||pressure in converted window|| / ||P echo||
W_ECHO = 2.8 / F0                                 # echo window length, s (as in the forward tutorial)


def ricker_source():
    """Source waveform, rows n = 0..nt-1 at t = n*dt: Ricker of peak 1 (moment rate per metre of
    line s = w/dy, dy = 1 m), peak at 1.5/f0."""
    return create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)


def run_three_shots(with_target):
    """Fire S0, S1, S2 one after the other; return the pressure p = -(txx+tyy+tzz)/3 (Pa) at R_i
    for shot i, shape (3, nt)."""
    eng = engine(with_target)
    w = ricker_source()
    traces = []
    for s, r in zip(SOURCES, RECEIVERS):
        src = AcquisitionPhysicalSpace(locations=[[s[0], 0.0, s[1]]], waveforms={"p": w[:, None]},
                                       dt=DT, nt=NT)
        rec = AcquisitionPhysicalSpace(locations=[[r[0], 0.0, r[1]]],
                                       waveforms={c: np.zeros((NT, 1)) for c in ("txx", "tyy", "tzz")},
                                       dt=DT, nt=NT)
        with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
            res = eng.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
        out = res.sparse_extractions[0].waveforms
        traces.append(-sum(np.asarray(out[c], dtype=np.float64)[:, 0] for c in ("txx", "tyy", "tzz")) / 3.0)
    return np.stack(traces)


tic = time.time()
BG = run_three_shots(False)
TG = run_three_shots(True)
SC = TG - BG                                      # scattered pressure (the echoes), (3, nt), Pa
print(f"forward runs (2 models x 3 shots): {time.time() - tic:.1f} s wall")


def window(t_arr, length=W_ECHO):
    """Boolean mask of the samples t_arr <= n*dt <= t_arr + length."""
    return (t >= t_arr) & (t <= t_arr + length)


n_direct = np.linalg.norm(BG, axis=1)
n_echo = np.linalg.norm(SC, axis=1)
n_pp = np.array([np.linalg.norm(SC[k, window(t_echo(k))]) for k in range(3)])
n_ps = np.array([np.linalg.norm(SC[k, window(t_converted(k))]) for k in range(3)])
SIDES = (0, 2)
print("  trace | ||background|| Pa | ||echo|| Pa  | echo/direct | ||conv. window|| / ||P window||")
for k in range(3):
    print(f"   {k}    | {n_direct[k]:12.4e}      | {n_echo[k]:11.4e} | {n_echo[k] / n_direct[k]:.2e}    | "
          f"{n_ps[k] / n_pp[k]:.1e}")
check("echo_nonzero", n_echo.min() > 1e-6 * n_direct.max(),
      f"min ||echo|| = {n_echo.min():.3e} Pa > floor {1e-6 * n_direct.max():.1e} Pa "
      f"(1e-6 x ||direct||); echo/direct {(n_echo / n_direct).min():.1e}..{(n_echo / n_direct).max():.1e}")
check("pressure_has_no_converted_echo", max(n_ps[k] / n_pp[k] for k in SIDES) <= THR_NO_S,
      f"side traces: ||pressure in the converted-echo window|| / ||P echo|| = "
      f"{', '.join(f'{n_ps[k] / n_pp[k]:.1e}' for k in SIDES)} <= {THR_NO_S}")
zo_err = np.array([t_echo(k) - t_zero_offset(k) for k in range(3)])
check("zero_offset_approx", np.abs(zo_err).max() <= THR_ZO,
      f"max |(|s-q|+|q-r|)/vp - 2|m-q|/vp| = {np.abs(zo_err).max() * 1e3:.3f} ms <= "
      f"{THR_ZO * 1e3:.1f} ms (per trace: " + ", ".join(f"{e * 1e3:.3f}" for e in zo_err) + " ms)")

# %% [markdown]
# ## 5. Time-zero correction and the zero-offset section
#
# The shot fires at t = 0, but its Ricker pulse peaks 1.5/f0 = 75 ms later. One more detail of
# the elastic engine's clock (forward tutorial, section 1): the source row n acts half a step late,
# at (n + 1/2) dt, and a STRESS receiver records row n at (n + 1) dt, so row n of a pressure trace
# is the pressure at (n + 1/2) dt of a source on time. An echo of two-way time tau therefore peaks
# near row (tau + 1.5/f0)/dt - 1/2. We shift every trace earlier by
#
#     n0 = round((1.5/f0 - dt/2) / dt)  samples
#
# (the rounding error is below dt/2 = 0.27 ms, half a percent of a period), dropping the first n0
# samples and filling the end with zeros so the record keeps nt rows. This is the ordinary
# "time-zero correction", a step on the data, not on the solver.
#
# The echo is not exactly a Ricker centred on tau: the target scatters the passing wave like a
# small force and a small explosion (forward tutorial, section 7), a line source spreads on
# cylinders, and the 2-D Green's function has a long tail. Its largest peak therefore does not sit
# exactly at tau even after the correction (the printout below shows by how much). This shifts the
# image by a fraction of a wavelength at most; the tolerance in section 7 allows for it.
#
# ### Figure 2: the three echoes as a zero-offset section
#
# A seismic section has position along the horizontal axis and time downwards. Each wiggle is one
# corrected echo, drawn at its midpoint x_i and scaled by the same factor. The dashed curve is the
# diffraction hyperbola t(x) = 2 sqrt((x - x_q)^2 + (z_q - 24 m)^2) / vp that a full zero-offset
# profile along z = 24 m would record; our three traces sample it at three points only.

# %%
N0 = int(round((T_PEAK - DT / 2) / DT))           # time-zero shift, samples
DATA_ZO = np.zeros_like(SC)                       # time-zero-corrected scattered traces, (3, nt)
DATA_ZO[:, :NT - N0] = SC[:, N0:]
print(f"time-zero correction: {N0} samples = {N0 * DT * 1e3:.3f} ms (1.5/f0 - dt/2 = "
      f"{(T_PEAK - DT / 2) * 1e3:.3f} ms)")
peak_t = t[np.argmax(np.abs(DATA_ZO), axis=1)]
for k in range(3):
    print(f"  trace {k}: |echo| peak at {peak_t[k] * 1e3:8.3f} ms after correction; "
          f"zero-offset time 2|M-q|/vp = {t_zero_offset(k) * 1e3:8.3f} ms; "
          f"difference {(peak_t[k] - t_zero_offset(k)) * 1e3:+.3f} ms")

fig, a = plt.subplots(figsize=(9.0, 6.0))
xs = np.linspace(0, (NX0 - 1) * DX0, 400)
hyp = 2.0 * np.hypot(xs - TARGET[0], TARGET[1] - MIDPOINTS[0, 1]) / VP_BG
a.plot(xs, hyp * 1e3, ls="--", color=C_ERR, lw=1.0,
       label="diffraction hyperbola 2|m - q|/vp of a full profile at z = 24 m")
scale = 90.0 / np.abs(DATA_ZO).max()               # 90 m of x per largest amplitude, same for all traces
for k in range(3):
    xk = MIDPOINTS[k, 0]
    wig = xk + scale * DATA_ZO[k]
    a.plot(wig, t * 1e3, color=C_NUM, lw=1.0)
    a.fill_betweenx(t * 1e3, xk, wig, where=wig > xk, color=C_NUM, alpha=0.5, lw=0)
    a.axvline(xk, color=C_ERR, lw=0.4)
    a.plot(xk, t_zero_offset(k) * 1e3, "D", color=C_3, ms=6)
    a.annotate(f"M{k}, x = {xk:.0f} m\nmax |p| {np.abs(DATA_ZO[k]).max():.2e} Pa", (xk, 8),
               xytext=(4, 0), textcoords="offset points", fontsize=8, va="top")
a.plot([], [], "D", color=C_3, label="2|M_i - q|/vp at the three traces")
a.set_ylim(T_RECORD * 1e3, 0)
a.set_xlim(0, (NX0 - 1) * DX0)
a.set_xlabel("midpoint x (m)")
a.set_ylabel("two-way time after time-zero correction (ms)")
a.set_title("Fig. 2  Zero-offset section: scattered pressure (target - background), time-zero corrected;\n"
            f"wiggles scaled by {scale:.3g} m per Pa (same for all three; filled = positive)")
a.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig2_zero_offset_section.png")
plt.close(fig)

# %% [markdown]
# ## 6. How strongly can three traces focus? A prediction made before migrating
#
# The check of section 7 looks for the LARGEST value of the image and asks whether it sits on the
# target. That only means something if the focus at the target clearly beats everything else in
# the image. Away from the target the strongest thing is the circle of the centre trace alone (it
# is the strongest trace). At the target the three circles add. So, if the three contributions
# arrive in phase,
#
#     C = (focus at the target) / (strongest single circle) = 1 + rho_0 + rho_2,
#
# rho_i being the contribution of side trace i at the target divided by that of the centre
# trace. Both come from amplitude decay with distance, which in 2-D goes like 1/sqrt(distance)
# for each leg of travel: the recorded echo travelled down and up (two legs, r_i each, so
# 1/r_i), and the migration carries it back down one more leg (1/sqrt(r_i)), r_i = |M_i - q|:
#
#     rho_i = (r_1 / r_i)^(3/2)
#
# (the scattering strength is the same for the three traces, because each sees the target almost
# straight back along its own ray). If C were close to 1, a side lobe or a single circle could
# win the argmax by chance and the position check would be meaningless; we require a
# **predicted C of at least 1.3** before trusting the check, and the measured C must reach 1.3
# too (section 7). We also print the same estimate with the measured echo amplitudes in place of
# the 1/r_i of the data.

# %%
C_GATE = 1.3                                      # minimum focus contrast for a meaningful argmax
R_I = np.array([dist(m, TARGET) for m in MIDPOINTS])   # |M_i - q|, m
k_c = 1                                           # the centre trace
RHO_GEOM = (R_I[k_c] / R_I) ** 1.5
C_PRED = 1.0 + sum(RHO_GEOM[k] for k in SIDES)
amp = np.abs(DATA_ZO).max(axis=1)                 # measured echo peak amplitudes, Pa
RHO_DATA = (amp / amp[k_c]) * (R_I[k_c] / R_I) ** 0.5
C_PRED_DATA = 1.0 + sum(RHO_DATA[k] for k in SIDES)
print(f"|M_i - q| = {', '.join(f'{r:.1f}' for r in R_I)} m; rho_i from geometry: "
      f"{', '.join(f'{v:.3f}' for v in RHO_GEOM)}; predicted contrast C = {C_PRED:.2f}")
print(f"with the measured echo peaks ({', '.join(f'{v:.3e}' for v in amp)} Pa): rho_i = "
      f"{', '.join(f'{v:.3f}' for v in RHO_DATA)}, C = {C_PRED_DATA:.2f}")
check("focus_contrast_predicted", C_PRED >= C_GATE,
      f"predicted focus contrast 1 + rho_0 + rho_2 = {C_PRED:.2f} >= {C_GATE} (geometry; "
      f"{C_PRED_DATA:.2f} with the measured echo amplitudes)")

# %% [markdown]
# ## 6a. Migration: one run, three traces injected together
#
# We build a NEW engine on the background model (no target: the migration only knows the
# background) and call `poststack_rtm` once with all three corrected traces, placed at their
# midpoints M_i. The engine halves the speeds itself and plays the traces backwards. We ask for
# the three normal stresses at three steps of the "migration movie" and at step nt, which is the
# image, and form the pressure. With a time-zero-corrected record, the frame at step nt - j is j
# steps before the end of the playback: the circle from trace i has then reached the radius
# |M_i - q| - (vp/2) j dt, i.e. it is still (vp/2) j dt short of the target. We choose j so that the
# circles are 150 m, 75 m and 25 m short of the target.
#
# Snapshots come back on the padded grid (model + absorbing layer); we cut the layer away.

# %%
MOVIE_DIST = (150.0, 75.0, 25.0)                  # m, how far the circles are still short of the target
MOVIE_STEPS = [NT - int(round(d / V_MIG / DT)) for d in MOVIE_DIST]


def migrate(traces, steps):
    """Post-stack RTM of a (3, nt) zero-offset section injected at the midpoints.

    Returns the pressure frames -(txx+tyy+tzz)/3 (Pa, arbitrary scale) at the propagation steps
    ``steps`` (increasing), cut to the model interior, shape (len(steps), nx, nz)."""
    eng = engine(False)                           # the migration model = background
    section = AcquisitionPhysicalSpace(
        locations=[[m[0], 0.0, m[1]] for m in MIDPOINTS],
        waveforms={"p": np.ascontiguousarray(traces.T)},      # (nt, 3 traces), in time order
        dt=DT, nt=NT)
    with contextlib.redirect_stdout(io.StringIO()):
        res = eng.poststack_rtm(
            sparse_injections=[section],
            wavefield_extractions=[WavefieldParams(components=["txx", "tyy", "tzz"],
                                                   time_snapshot_indexes=list(steps),
                                                   spatial_step_interval=(1, 1, 1), storage="memory")])
    p = PML.width
    frames = 0.0
    for c in ("txx", "tyy", "tzz"):
        raw = np.asarray(res.wavefield_extractions[0][c], dtype=np.float64)
        frames = frames - raw.reshape(raw.shape[0], raw.shape[1], raw.shape[-1])[:, p:-p, p:-p] / 3.0
    return frames


tic = time.time()
FRAMES = migrate(DATA_ZO, MOVIE_STEPS + [NT])
IMAGE = FRAMES[-1]                                # the migrated image: frame at step nt, (nx, nz)
print(f"migration (one run, 3 traces): {time.time() - tic:.1f} s wall; image shape {IMAGE.shape}")

# %% [markdown]
# ## 7. Check: does the image focus on the target?
#
# **Acceptance, fixed before the first migration was run**: the node of largest |p| in the image,
# searched over the WHOLE model (absorbing layer removed), must lie within
#
#     R_tol = lambda_P / 4 = 25 m  (6.25 cells)
#
# of the target node. Why lambda/4:
#
# * **Depth.** The image maps depth with half the P speed, so one period of the wavelet spans
#   (vp/2)/f0 = lambda/2 = 50 m of depth. A band-limited focus is a short wavelet in depth whose
#   lobes lie within +-lambda/4 of the true point; with the 2-D phase of the echo (section 5) the
#   largest lobe can be off-centre by up to about lambda/8..lambda/4 in depth. Beyond lambda/4 the
#   maximum would be on another lobe or on another event.
# * **Lateral.** With only three traces the lateral focus comes from the two side traces, which
#   see the target at an angle with sin(theta) = 340/407 = 0.84: lateral resolution about
#   lambda/(4 sin theta) = 30 m. The geometry is symmetric about x = 512 m, so we predict no
#   lateral error at all (at most one cell).
#
# The **focus contrast** C: the largest |p| within R_tol of the target divided by the largest
# |p| farther than one wavelength from it. Section 6 predicted it; the check asks for C >= 1.3.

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
print(f"image maximum |p| = {FOCUS_VAL:.4e} Pa (arbitrary scale) at ({FOCUS[0]:.1f}, {FOCUS[1]:.1f}) m; "
      f"target at ({TARGET[0]:.1f}, {TARGET[1]:.1f}) m; dx = {FOCUS[0] - TARGET[0]:+.1f} m, "
      f"dz = {FOCUS[1] - TARGET[1]:+.1f} m, distance {FOCUS_ERR:.2f} m")
prof = IMAGE[TARGET_CELL[0], :] / FOCUS_VAL              # depth profile through the target
jp, jn = int(np.argmax(prof)), int(np.argmin(prof))
print(f"depth profile at x = {TARGET[0]:.0f} m: largest positive lobe {prof[jp]:+.2f} at z = {ZN[jp]:.0f} m, "
      f"largest negative lobe {prof[jn]:+.2f} at z = {ZN[jn]:.0f} m (values / max |image|)")
check("image_nonzero", FOCUS_VAL > 0 and np.isfinite(IMAGE).all(),
      f"max |image| = {FOCUS_VAL:.3e} Pa, all values finite")
check("image_max_at_target", FOCUS_ERR <= R_TOL,
      f"max |image| at ({FOCUS[0]:.1f}, {FOCUS[1]:.1f}) m, {FOCUS_ERR:.2f} m from the target "
      f"<= R_tol = lambda/4 = {R_TOL:.1f} m")
check("focus_contrast", contrast >= C_GATE,
      f"max |image| within lambda/4 of the target / max |image| farther than lambda = {contrast:.2f} "
      f">= {C_GATE} (predicted {C_PRED:.2f} from geometry, {C_PRED_DATA:.2f} with the measured echo amplitudes)")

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
        a.set_title(f"step nt - {NT - MOVIE_STEPS[n]}: circles {MOVIE_DIST[n]:.0f} m short of the target")
    else:
        a.set_title("step nt: the image")
    a.set_xlim(ext_n[0], ext_n[1])                    # keep the dashed circles inside the model frame
    a.set_ylim(ext_n[2], ext_n[3])
    a.set_xlabel("x (m)")
    a.grid(False)
axs[0].set_ylabel("z (m)")
fig.suptitle(f"Fig. 3  Migration movie, pressure (one colour scale, |max| = {vm:.2e} Pa, arbitrary units)", y=1.0)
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
ax.set_ylim(ext[2], -3.0)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title("Fig. 4  Post-stack RTM image of the three pressure traces (pressure at step nt, arbitrary "
             "units); dotted: circles |x - M_i| = |M_i - q|\n"
             f"image maximum at ({FOCUS[0]:.0f}, {FOCUS[1]:.0f}) m, {FOCUS_ERR:.1f} m from the target; "
             f"focus contrast {contrast:.2f} (predicted {C_PRED:.2f})", fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
cb.set_label("p (Pa, arbitrary scale)", fontsize=8)
zoom = 15                                             # half-width of the zoom, cells (60 m)
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(IMAGE.T, extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
ins.add_patch(matplotlib.patches.Circle(TARGET, R_TOL, fill=False, ls="--", lw=1.0, ec="k"))
ins.plot(*TARGET, "o", ms=7, mfc="none", mec="k")
ins.plot(*FOCUS, "x", ms=8, color="k")
ins.set_xlabel(f"x (m)\nzoom +-{zoom * DX0:.0f} m; dashed: acceptance radius lambda/4 = {R_TOL:.0f} m",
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
# Left: the image along the vertical line x = 512 m (depth profile). Right: along the horizontal
# line z = 248 m (lateral profile). Both are divided by the image maximum. The grey band is
# +-lambda/4 around the target. In depth the focus is a short wavelet (period lambda/2 = 50 m in
# the image); laterally it is wider, because the lateral resolution comes only from the two side
# traces.

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 3.8))
ixq, izq = TARGET_CELL
a1.axvspan(TARGET[1] - R_TOL, TARGET[1] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a1.plot(ZN, IMAGE[ixq, :] / vm, color=C_NUM)
a1.axvline(TARGET[1], color="k", lw=0.8, ls="--")
a1.set_xlabel("depth z (m)")
a1.set_ylabel("p / max |p|")
a1.set_title(f"depth profile at x = {TARGET[0]:.0f} m (dashed: target depth)")
a2.axvspan(TARGET[0] - R_TOL, TARGET[0] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a2.plot(XN, IMAGE[:, izq] / vm, color=C_NUM)
a2.axvline(TARGET[0], color="k", lw=0.8, ls="--")
a2.set_xlabel("x (m)")
a2.set_title(f"lateral profile at z = {TARGET[1]:.0f} m (dashed: target x)")
fig.suptitle("Fig. 5  Image profiles through the target; grey band: +-lambda/4")
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig5_profiles.png")
plt.close(fig)

# %% [markdown]
# ## 8. What if you forget the time-zero correction?
#
# We migrate the UNcorrected traces (the scattered pressure as recorded, pulse peak 75 ms late)
# and look at two frames of the same run:
#
# * **step nt** (what you would call "the image"): the record now ends 75 ms "too late", so the
#   backward wave runs 75 ms too long, passes the focus and keeps going: at half the P speed that
#   is (vp/2) x 75 ms = 75 m. The circles no longer cross at one point; the image is smeared and
#   its maximum lands deeper than the target. Prediction (fixed in advance): more than lambda/4
#   too deep.
# * **step nt - n0**: stopping n0 steps early is exactly the same as shifting the data n0 samples
#   earlier (the equations are linear and start from rest, so a delayed input gives the same
#   output, delayed). This frame must equal the image of section 6a to round-off. This also
#   confirms that the library does no time-zero correction of its own.
#
# Note: the geometry is symmetric about x = 512 m, so a smeared image can have two equally strong
# maxima, mirror images left and right of x = 512 m. Which of the two is reported depends on the
# last digits of the arithmetic; the check therefore tests only the depth.

# %%
RAW = migrate(SC, [NT - N0, NT])
focus_raw, err_raw, _ = focus(RAW[1])
print(f"uncorrected data, frame at step nt: maximum at ({focus_raw[0]:.1f}, {focus_raw[1]:.1f}) m, "
      f"{err_raw:.1f} m from the target (predicted ~{V_MIG * T_PEAK:.0f} m too deep)")
check("time_zero_matters", focus_raw[1] - TARGET[1] > R_TOL,
      f"without time-zero correction the image maximum is {focus_raw[1] - TARGET[1]:+.1f} m deeper than "
      f"the target (> lambda/4 = {R_TOL:.0f} m; predicted ~{V_MIG * T_PEAK:.0f} m)")
equiv = np.abs(RAW[0] - IMAGE).max() / np.abs(IMAGE).max()
check("time_zero_equivalence", equiv <= 1e-12,
      f"max |frame(nt - n0, raw data) - image(corrected data)| / max |image| = {equiv:.2e} <= 1e-12")

fig, axs = plt.subplots(1, 2, figsize=(13.0, 3.9), sharey=True)
for a, img, ttl, fp in ((axs[0], IMAGE, "with time-zero correction (section 6a)", FOCUS),
                        (axs[1], RAW[1], "WITHOUT time-zero correction, frame at step nt", focus_raw)):
    v = np.abs(img).max()
    a.imshow(img.T, extent=ext, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper")
    a.plot(*TARGET, "o", ms=8, mfc="none", mec="k")
    a.plot(*fp, "x", ms=8, color="k")
    a.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", color=C_3, ms=4)
    a.set_title(f"{ttl}\nmaximum (x) at ({fp[0]:.0f}, {fp[1]:.0f}) m; circle: true target")
    a.set_xlabel("x (m)")
    a.grid(False)
axs[0].set_ylabel("z (m)")
fig.suptitle("Fig. 6  Time zero matters (each panel on its own colour scale)", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm_fig6_time_zero.png", bbox_inches="tight")
plt.close(fig)

np.savez(OUT / "poststack_rtm.npz", t=t, background_p=BG, target_p=TG, scattered_p=SC, data_zero_offset=DATA_ZO,
         image=IMAGE, image_uncorrected=RAW[1], x=XN, z=ZN, midpoints_m=MIDPOINTS, target_m=TARGET,
         time_zero_shift_samples=N0)

# %% [markdown]
# ## 9. Summary
#
# * Three scattered PRESSURE traces (target run minus background run, the direct wave removed
#   exactly) were treated as a zero-offset section at the source-receiver midpoints. Pressure sees
#   only P waves: in the window of the converted echo it holds less than 1e-4 of the P echo,
#   while vz shows a clear converted echo there (forward tutorial). The zero-offset approximation
#   costs 0.22 ms on the side traces (0.4 % of a period) and nothing on the centre one.
# * After a time-zero correction of 136 samples (74.76 ms) the three traces were played back
#   together in ONE run of `ElasticDevito.poststack_rtm`, which halves vp and vs itself and
#   returns the image as the frame at step nt.
# * Before migrating, the geometry predicted a focus contrast of 1.82 (the two side traces add
#   0.41 each of the centre trace at the target); the image reached 1.73, comfortably above the
#   1.3 needed for the image maximum to mean something.
# * The image maximum lies at (512, 252) m, 4 m (one cell) below the target node (512, 248) m,
#   inside the acceptance radius lambda/4 = 25 m fixed in advance. Laterally it is exact, as the
#   symmetric geometry predicts. In depth the focus is a two-lobed wavelet (-1.00 at 252 m, +0.74
#   at 236 m): the target sits between the two lobes, the 2-D phase of the echo at work.
# * Forgetting the time-zero correction moves the image maximum 76 m too deep (predicted 75 m)
#   and smears it.
#
# **Try it yourself:** migrate the vz traces of the forward tutorial instead of the pressure (key
# 'vz' in the zero-offset section) and look for the second, misplaced circle of the converted
# echo; or set `velocity_scale=1.1` in `poststack_rtm` and see where the focus goes.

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
