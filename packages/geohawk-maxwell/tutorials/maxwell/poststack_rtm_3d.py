# %% [markdown]
# # GPR post-stack reverse-time migration in 3-D: imaging one point target with five traces in a cross
#
# Runtime (GPU, measured): 496 s wall, linan-Precision-7670, NVIDIA RTX A4500 Laptop GPU, f6c336f, 2026-10-19
#
# (Whole script on one 16 GB GPU (the card was chosen with CUDA_VISIBLE_DEVICES), library at f6c336f,
# fresh compile included; at most 2.8 GB in use on the card and 3.7 GB of host memory. The ten 3-D
# forward runs of section 4 take about 4 minutes, each of the ten migration runs 20 to 30 s. On a
# computer without a usable GPU the file also runs, on the CPU, but much more slowly; 3-D tutorials
# are timed on a GPU only.)
#
# **Where this tutorial sits.** It is the 3-D twin of `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py` (the
# 2-D TM migration tutorial; read that one first) and it uses the model and the wavelet of
# `packages/geohawk-maxwell/tutorials/maxwell/forward_3d.py`: 25.6 m x 6.4 m x 12.5 m of dry sand with ONE small target cell
# in the middle. The acquisition is this tutorial's own: FIVE radar stations laid out as a cross
# seen from above (a centre station above the target, two stations along the survey line, two
# across it), each one shot recorded at one receiver 0.8 m below its source. Why not the three
# stations on one line of the forward tutorial? Three stations on one straight line can only image
# a RING around that line, not a point (section 1 explains why, and section 7 shows it). Here we
# turn the five traces into a 3-D **depth image** with post-stack (exploding-reflector) reverse-time
# migration (RTM), and check that the image puts the target where it really is.
#
# The data are computed again in this file (it does not read the forward tutorial's output), so
# you can run it on its own. Steps, as in 2-D:
#
# 1. simulate the five shots with and without the target; the difference is the target's echo;
# 2. treat the five echoes as a **zero-offset section** (one trace per position, as if source
#    and receiver were at the same point) and correct their time zero;
# 3. migrate each trace ALONE (five small images, to measure how much each station contributes),
#    then all five TOGETHER in ONE 3-D simulation at half the wave speed: the energy re-focuses on
#    the target;
# 4. check the position and the strength of the focus against the true target, with tolerances
#    fixed in advance, and check that the image FAILS these tests when a necessary ingredient is
#    left out (one trace only, no cross arms, no time-zero correction, no background subtraction).
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_3d.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers). Everything it
# writes goes to `tutorials/_out/maxwell/` (file names start with `psrtm3d_`). It uses a GPU if a
# usable one is found, otherwise the CPU (section 2). A 3-D run has about 5 million grid cells
# instead of 50 thousand, so expect minutes, not seconds.
#
# **What you should know first:** the 2-D post-stack RTM tutorial and the 3-D forward tutorial
# (point dipole source, scattered field = target run minus background run).

# %% [markdown]
# ## 1. The idea in 3-D, and what changes from 2-D
#
# **Exploding reflector (recap of the 2-D tutorial).** In a zero-offset survey transmitter and
# receiver sit at the same point m; the echo of a reflector point q arrives at the two-way time
# t(m) = 2 |m - q| / v. Pretend every reflector "explodes" at t = 0 and sends a wave up at HALF the
# true speed, v/2: its one-way time |m - q| / (v/2) equals that two-way time. So we play each
# recorded trace backwards in time (last sample first) as a source at its position m, in a
# half-speed earth. After the whole record has been played back, the waves have travelled back to
# where they started, the reflectors: **the field at that moment is the image**.
#
# **Spheres instead of circles.** A played-back trace is a source at ONE point M_i; in 3-D it
# radiates a SPHERICAL wave. At the end of the playback the strongest part of it lies on the sphere
# of radius |M_i - q| around M_i, which passes through the target. Every point of that sphere could
# have produced the same echo time.
#
# **Three points on a line cannot pin down a point in 3-D: the focusing ring.** Suppose the
# injection points lie on one straight line (the survey line, along x at y = 3.2 m, z = 0.6 m), as
# in the forward tutorial. Three spheres whose centres lie on one line all contain the same CIRCLE:
# the circle around the line, in the plane x = 12.8 m through the target, of radius 5.6 m (the
# target's distance from the line). Every point of that circle is at exactly the same distance from
# every injection point as the target is, so no amount of arithmetic with these traces can tell the
# target from the other points of the circle. Along the line (x) and in depth the image is focused
# as in 2-D; ACROSS the line (y) it is smeared along this circle, the **focusing ring**. The y-dipole
# antennas favour the bottom of the ring only very weakly (by about the factor 1 - n_y^2, n_y the
# y-component of the unit vector from the antenna to the point: 0.94 at 1.5 m to the side), and on a
# grid even that preference is lost in the sampling: the image is a short wavelet in depth (period
# about 0.53 m = 5.3 cells, see section 3) and the ring crosses the grid at a different fraction of a
# cell at each y, so
# the value at the node nearest to the ring varies by several per cent along it. An earlier version
# of this tutorial used three stations on one line and found the largest value of the image 0.9 m
# to the side of the target, on the ring.
#
# **Two more stations across the line break the ring.** We add two stations on the line ACROSS the
# survey line through the centre station (x = 12.8 m, at y = 0.8 m and y = 5.6 m): seen from above,
# the five stations form a cross. The centre station and the two cross arms again lie on one line,
# so they too share a ring: the circle of radius 5.6 m around the cross line, which lies in the
# vertical plane y = 3.2 m of the survey line. The two rings meet only at the target (and at its
# mirror point above the surface, outside the model). So:
#
# * at the target all five spheres add up: amplitude A_C (1 + rho_X- + rho_X+ + rho_Y- + rho_Y+),
#   where A_C is the contribution of the centre trace and rho_i = A_i / A_C that of station i;
# * on the ring of the survey line only the centre and the two line arms add: A_C (1 + rho_X- + rho_X+);
# * on the ring of the cross line only the centre and the two cross arms add: A_C (1 + rho_Y- + rho_Y+).
#
# The **focus contrast**, the image at the target divided by the strongest image anywhere else, is
# therefore predicted to be
#
#     C_pred = (1 + rho_X- + rho_X+ + rho_Y- + rho_Y+) / (1 + max(rho_X- + rho_X+, rho_Y- + rho_Y+)).
#
# With three stations on a line C is about 1 (the ring is as strong as the focus); with the cross it
# can approach 2. How large are the rho_i? A station farther from the target contributes less: the
# echo of a point scatterer decays with distance r as 1/r^2 (spreading on the way down and on the
# way up) and the migration spreads it once more (1/r), so A_i ~ r_i^-3, times a factor <= 1 for the
# antenna pattern. The line arms are at r = 7.06 m (centre 5.60 m): rho_X ~ (5.6/7.06)^3 = 0.50; the
# cross arms are at r = 6.09 m but see the target 23 degrees off the vertical, partly along their
# dipole axis, which costs some pattern: rho_Y ~ 0.5 to 0.66. Then C_pred ~ 1.4 to 1.5. These are
# shapes, not measured constants; section 6 MEASURES each rho_i by migrating every trace alone.
# (Measured, see the summary: the line arms give rho_X = 0.62, i.e. an effective decay r^-2.0
# rather than r^-3, and C_pred is an upper bound for the contrast actually seen on the grid.)
#
# **Why the cross arms are only 2.4 m to the side.** The model is only 6.4 m wide in y. The arms at
# y = 0.8 m and 5.6 m are 0.8 m (about half a wavelength) from the absorbing layer; this is as far
# out as this grid allows.
#
# **What the library does (read from the docstring of `MaxwellDevito.poststack_rtm` and the code
# of `maxwell_poststack_rtm_devito`):**
#
# * you build the engine on the **background (migration) model**, the true speeds of the ground
#   *without* the target;
# * the engine copies that model and multiplies the permittivity by 4, so v_mig = v/2 =
#   0.075 m/ns; you do NOT halve the speed yourself (`velocity_scale` stays 1);
# * it reverses your traces in time and injects them as E_y sources at the positions you give,
#   then runs the ordinary forward solver for nt time steps;
# * the image is the E_y volume at **propagation step nt**; you ask for it as a snapshot whose
#   `time_snapshot_indexes` contains nt. Earlier steps are frames of the "migration movie".
#
# Only the **position** of the focus is meaningful; the image amplitude (V/m) has an arbitrary
# scale.
#
# **The absorbing layer: pde_type 'cpml' = 'cpml_type3', also for the migration.** As in the 3-D
# forward tutorial the engine is built with `pde_type='cpml'`, which today means 'cpml_type3': the
# CPML memory variables only inside the layer, and E and H on ONE time slot each (each step
# overwrites the previous one). The forward tutorial explains which verbs need the previous time
# level: the reconstruction verbs, checkpointing and the Jacobians build their own two-slot copy of
# the fields and accept type 3, and only saving a boundary band and the frequency-domain Jacobian
# refuse it. Post-stack RTM needs no previous level at all: it is an ordinary forward simulation of
# the reversed data and never reads an earlier time level. The verb's docstring says so ("'type3' (fields on one time slot, least memory) is
# allowed here because this verb never reads an earlier time level"), and its table of CPML
# storage generations maps 'cpml_type3' to the generation 'type3'. Section 8b checks this: the
# image with the generation named explicitly is bit-identical, and the reference generation
# 'type0' gives the same image up to round-off.
#
# **Midpoints and time zero (as in 2-D).** Each receiver sits 0.8 m below its source; we use the
# midpoint M_i = (S_i + R_i)/2 = (x_i, y_i, 0.6 m) as the zero-offset position (path error at
# most 9 mm, second order in the offset; section 4 checks it). The simulated radar fires a Ricker whose
# peak comes 1.5/f0 = 15 ns after t = 0 (plus half a time step, see the forward tutorial); the
# exploding-reflector picture needs the pulse centred on t = 0. We remove the delay with a
# **time-zero correction** on the data (section 5), and in section 8 we show what happens if you
# forget it.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where
# the simulation runs, exactly as in the 3-D forward tutorial:
#
# * a GPU is used only if an NVIDIA card is visible (`nvidia-smi` lists one) AND the NVIDIA
#   compiler `nvc`, which Devito needs to build GPU code, is on the PATH; with several cards the
#   one with the least memory in use is taken;
# * otherwise the CPU is used (OpenMP threads on all cores), and the cell prints why;
# * your own choice always wins: set `GEOHAWK_TUTORIAL_DEVICE=cpu` or `=gpu` before starting, or
#   set the `DEVITO_*` variables yourself (then nothing is changed). With
#   `CUDA_VISIBLE_DEVICES` already set, that card is used.
#
# The choice is made BEFORE Devito (the compiler layer that turns the update equations into C code)
# is imported, because Devito reads its settings once, at import. After the import the cell prints
# the configuration Devito ACTUALLY uses, read back from Devito.

# %%
import contextlib
import dataclasses
import gc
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
# This is a 3-D tutorial: it is timed on one GPU (the header line above); the repository's quick
# tutorial checks read this marker to know which header form to expect.
TUTORIAL_DIMENSION = 3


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
# The one public import of the Maxwell engine: the engine class, the material container, the
# grid, the absorbing layer, the acquisition (sources/receivers), snapshot settings and the result.
# The engine's post-stack migration is the method MaxwellDevito.poststack_rtm.
from GeoHawk.simulations.maxwell.forward import (   # noqa: E402
    MaxwellDevito, MaterialGrid, Grid, PMLParams, AcquisitionPhysicalSpace, WavefieldParams,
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
# the name of the card in use (for the runtime line at the end), or None on the CPU
GPU_NAME = None
if DEVITO_ACTUAL["language"] == "openacc":
    _vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()   # an index or a GPU-... UUID
    try:
        _rows = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
    except Exception:
        _rows = []
    GPU_NAME = next((r.split(",", 2)[2].strip() for r in _rows
                     if len(r.split(",", 2)) == 3 and _vis in (r.split(",")[0].strip(), r.split(",")[1].strip())),
                    "unknown card")
T_START_WALL = time.time()

OUT = (REPO / "tutorials" / "_out" if REPO is not None else Path.cwd() / "_out")
(OUT / "maxwell").mkdir(parents=True, exist_ok=True)
# Keep every product out of version control: the folder ignores itself.
(OUT / ".gitignore").write_text("*\n")
OUT = OUT / "maxwell"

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
# The model, the wavelet and the numerics are exactly those of the 3-D forward tutorial; the
# stations are this tutorial's cross:
#
# * Grid: 256 x 64 x 125 nodes in (x, y, z), dx = dy = dz = 10 cm (25.6 m x 6.4 m x 12.5 m); x
#   along the survey line, y across it, z down, z = 0 the top of the model. CPML layers of 20 cells
#   (2 m) outside the model on all six faces, so the top is not a free surface.
# * Background: dry sand, eps_r = 4, mu_r = 1, sigma = 0; speed v = c0/2 = 0.150 m/ns.
# * Wavelet: Ricker, f0 = 100 MHz, peak at 1.5/f0 = 15 ns; wavelength 1.5 m = 15 cells.
# * Target: one grid node at (128, 32, 62) = (12.80, 3.20, 6.20) m, eps_r = 4.8, mu_r = 1.05: a
#   10 cm cube, a point scatterer.
# * Five stations, given as (x, y) cell indices: C (128, 32) = (12.80, 3.20) m above the target;
#   the line arms X- (85, 32) and X+ (171, 32), 4.3 m along the survey line y = 3.2 m; the cross
#   arms Y- (128, 8) and Y+ (128, 56), 2.4 m across it at x = 12.8 m. At each station: a y-directed
#   dipole source S_i at z = 2 cells (0.20 m) and an E_y receiver R_i 0.8 m directly below it
#   (z = 10 cells, 1.00 m); shot i is recorded at R_i only: 5 shots, 5 traces.
# * Numerics: space_order = 8, time step half of the largest stable one (3-D limit).
#
# New here: the **injection points** of the migration, the midpoints M_i = (x_i, y_i, 0.60 m),
# i.e. z = 6 cells, half way between S_i and R_i. **They must sit exactly on grid nodes**, and
# the cell below checks it before anything is simulated. The reason: a point source half way
# between two nodes is spread by the library over both (half on each), so the image becomes the
# average of the image and the same image shifted by one cell -- a real blurring of the image, as
# explained next. The image is a very short wavelet in depth. A point target much smaller
# than the wavelength scatters the high frequencies more strongly (echo spectrum ~ frequency^2 times
# the incident spectrum, Rayleigh scattering), and the dipole source adds one more factor of
# frequency, so the effective frequency of the echo is about sqrt(2) f0 = 140 MHz rather than
# 100 MHz. At the migration speed v/2 = 0.075 m/ns its depth period is 0.075 / 0.14 = 0.53 m, about
# 5.3 cells: one cell is about 68 degrees of phase. Averaging the image with its one-cell shift
# therefore lowers the focus to (1 + cos 68 deg)/2 = 0.69 of its value -- a real smoothing of the
# image, not a sampling accident -- and the focus contrast of section 7 by about 17 %, to the level
# of the unfocused twin (ii). Our source at z = 2 cells and receiver at z = 10 cells put every
# midpoint on the node z = 6, and `migrate` (section 6) refuses injection points that are not on
# nodes.

# %%
DX0 = 0.10                       # grid spacing dx = dy = dz, m (15 cells per wavelength at f0)
NX0, NY0, NZ0 = 256, 64, 125     # grid size in nodes (x, y, z): 25.6 m x 6.4 m x 12.5 m
SHAPE = (NX0, NY0, NZ0)
EPS_R_BG, MU_R_BG = 4.0, 1.0     # background relative permittivity and permeability
D_EPS_R, D_MU_R = 0.8, 0.05      # target contrast: eps_r 4 -> 4.8, mu_r 1 -> 1.05
TARGET_CELL = (128, 32, 62)      # the one target node (x, y, z index)
TARGET = np.array(TARGET_CELL) * DX0                       # (x, y, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 0.2 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 1.0 m, 0.8 m below their source
# The five stations, (x, y) cell indices: the centre, two arms along the survey line (x), two
# arms across it (y). Seen from above they form a cross centred above the target.
STATION_NAMES = ("C", "X-", "X+", "Y-", "Y+")
STATION_CELLS = ((128, 32), (85, 32), (171, 32), (128, 8), (128, 56))
NS = len(STATION_CELLS)          # number of stations = shots = traces
LINE = [0, 1, 2]                 # the stations on the survey line y = 3.2 m: C, X-, X+
CROSS = [0, 3, 4]                # the stations on the cross line x = 12.8 m: C, Y-, Y+
SOURCES = np.array([[ix * DX0, iy * DX0, SOURCE_DEPTH_CELLS * DX0]
                    for ix, iy in STATION_CELLS])           # m
RECEIVERS = np.array([[ix * DX0, iy * DX0, RECEIVER_DEPTH_CELLS * DX0]
                      for ix, iy in STATION_CELLS])         # m; shot k -> receiver k only
MIDPOINTS = 0.5 * (SOURCES + RECEIVERS)  # zero-offset positions = injection points, (x_i, y_i, 0.6) m
F0 = 100e6                       # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 2.0              # absorbing layer thickness, m (20 cells)
PML_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT = 0.5                    # dt = 0.5 x the largest stable time step
PDE_TYPE = "cpml"                # the fastest 3-D CPML; the engine resolves the name (section 1)

V_BG = 1.0 / np.sqrt(EPS_R_BG * EPS0 * MU_R_BG * MU0)         # background speed, m/s
EPS_BG, MU_BG = EPS_R_BG * EPS0, MU_R_BG * MU0                # absolute values, F/m and H/m
LAMBDA = V_BG / F0                                            # wavelength at f0, m
V_MIG = V_BG / 2.0                                            # exploding-reflector speed, m/s
# radius of the focusing ring of the survey line (= of the cross line): the target's distance from
# the centre injection point M_C, 5.6 m
RING_RADIUS = float(np.hypot(TARGET[1] - MIDPOINTS[0, 1], TARGET[2] - MIDPOINTS[0, 2]))


def dist(p, q):
    """Distance in metres between two (x, y, z) points."""
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def t_echo(k):
    """Straight-ray travel time (s) of the target echo, source k -> target -> receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / V_BG


def t_zero_offset(k):
    """Zero-offset two-way time (s) at midpoint k: 2 |m_k - q| / v."""
    return 2.0 * dist(MIDPOINTS[k], TARGET) / V_BG


# Record length as in the forward tutorial: wavelet peak + longest echo + 3/f0 for the tail.
T_RECORD = T_PEAK + max(t_echo(k) for k in range(NS)) + 3.0 / F0


def staggered_weight_sum(order):
    """Sum of |c_k| of the staggered finite-difference first derivative of the given (even) order.

    The weights c_k (k = 1..order/2) of df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx
    follow from matching the Taylor series: sum_k c_k (2k-1)^(2j-1) = 1 for j = 1, 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return float(np.abs(np.linalg.solve(A, rhs)).sum())


# Largest stable time step of the staggered scheme in 3-D: dt_max = dx / (v sqrt(3)) / S, S the
# sum of the magnitudes of the derivative weights (1.2863 for order 8). We use half of it.
DT = COURANT * DX0 / (V_BG * np.sqrt(3.0)) / staggered_weight_sum(SPACE_ORDER)
NT = int(np.ceil(T_RECORD / DT)) + 1
t = np.arange(NT) * DT                                        # time of row n of a trace, s
GRID = Grid(shape=SHAPE, spacing=(DX0, DX0, DX0), nt=NT, dt=DT)
PML = PMLParams(width=int(round(PML_THICKNESS / DX0)), faces=PML_FACES)


def materials(with_target):
    """MaterialGrid of the background (with_target=False) or of the model with the target node."""
    eps = np.full(SHAPE, EPS_BG)
    mu = np.full(SHAPE, MU_BG)
    if with_target:
        eps[TARGET_CELL] = (EPS_R_BG + D_EPS_R) * EPS0          # the ONE target node
        mu[TARGET_CELL] = (MU_R_BG + D_MU_R) * MU0
    return MaterialGrid(epsilon=eps, mu=mu, sigma=np.zeros(SHAPE), spacing=(DX0, DX0, DX0))


def engine(with_target):
    """A 3-D Maxwell engine (float64) on the tutorial grid; building it compiles nothing yet."""
    with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's set-up messages
        return MaxwellDevito(GRID, materials(with_target), pde_type=PDE_TYPE, space_order=SPACE_ORDER,
                             pml=PML, dtype="float64")


print(f"background speed {V_BG / 1e9:.4f} m/ns, migration speed {V_MIG / 1e9:.4f} m/ns; "
      f"wavelength at f0 {LAMBDA:.3f} m = {LAMBDA / DX0:.1f} cells")
print(f"dt = {DT * 1e12:.2f} ps, nt = {NT}, record length {T_RECORD * 1e9:.2f} ns, "
      f"absorbing layer {PML.width} cells")
for k in range(NS):
    print(f"  station {STATION_NAMES[k]:2s}: S ({SOURCES[k, 0]:.2f}, {SOURCES[k, 1]:.2f}, {SOURCES[k, 2]:.2f}) m, "
          f"R z = {RECEIVERS[k, 2]:.2f} m, injected at M ({MIDPOINTS[k, 0]:.2f}, {MIDPOINTS[k, 1]:.2f}, "
          f"{MIDPOINTS[k, 2]:.2f}) m; distance to the target {dist(MIDPOINTS[k], TARGET):.2f} m; echo "
          f"{t_echo(k) * 1e9:7.3f} ns, zero-offset 2|M-q|/v {t_zero_offset(k) * 1e9:7.3f} ns")



def require_injection_on_nodes(points, label="injection points"):
    """Raise ValueError unless every point (x, y, z) in m lies on a grid node (coordinates / dx are
    integers to 1e-9). Post-stack injection points must sit on nodes: a half-cell offset spreads each
    trace over two nodes, which averages the image with its one-cell shift (the image is a short
    depth wavelet, about 5.3 cells per period, so one cell is about 68 degrees of phase) and lowers
    the focus by about 30 % and the focus contrast by about 17 %."""
    cells = np.asarray(points, float) / DX0
    off = np.abs(cells - np.round(cells))
    if off.max() > 1e-9:
        raise ValueError(
            f"{label} must sit on grid nodes: largest offset {off.max():.3f} cells. A half-cell offset averages "
            "the image with its one-cell shift (a depth wavelet of about 5.3 cells per period) and lowers the "
            "focus by about 30 %.")
    return float(off.max())


# Check the model and the acquisition before simulating anything.
_mat = materials(True)
NODE_OFFSET = require_injection_on_nodes(MIDPOINTS, "the five midpoints")   # raises if one is off a node
changed = np.argwhere((_mat.epsilon != EPS_BG) | (_mat.mu != MU_BG))
check("model_geometry",
      changed.shape[0] == 1 and tuple(changed[0]) == TARGET_CELL and len(SOURCES) == NS == 5
      and len(RECEIVERS) == NS and np.allclose(RECEIVERS[:, :2], SOURCES[:, :2])
      and np.allclose(RECEIVERS[:, 2] - SOURCES[:, 2], 0.8) and np.allclose(MIDPOINTS[:, 2], 0.6)
      and np.allclose(MIDPOINTS[0, :2], TARGET[:2])
      and np.allclose(MIDPOINTS[LINE, 1], TARGET[1]) and np.allclose(MIDPOINTS[CROSS, 0], TARGET[0]),
      f"non-background nodes={changed.tolist()}, {NS} traces, each receiver 0.80 m below its source, "
      f"midpoints at z = 0.60 m: C above the target, X-/X+ on the survey line y = {TARGET[1]:.2f} m, "
      f"Y-/Y+ on the cross line x = {TARGET[0]:.2f} m; midpoints on grid nodes (largest offset "
      f"{NODE_OFFSET:.1e} cells <= 1e-9), midpoint cells {np.round(MIDPOINTS / DX0).astype(int).tolist()} "
      "(this checks the relations between the positions; the cells themselves are the constants above)")
_eng = engine(True)
print(f"pde_type: you asked for {PDE_TYPE!r}, the engine resolved it to {_eng.pde_type!r}")
check("pde_type_resolved", _eng.pde_type == "cpml_type3",
      f"'cpml' -> {_eng.pde_type!r} (single time slot for E and H, memory variables only in the layer)")
PADDED = _eng.grid.shape
del _eng, _mat

# %% [markdown]
# ## 3a. The data containers this tutorial uses
#
# The same six containers as in the 2-D migration tutorial and the 3-D forward tutorial. Lengths are
# in metres, times in seconds, and every array is indexed (x, y, z).

# %% [markdown]
# ### Grid: the computational grid and the time axis
#
# `Grid(shape=(nx, ny, nz), spacing=(dx, dy, dz), origin=(x0, y0, z0), nt=..., dt=...)` holds the
# number of nodes along x, y, z, the node spacing in m, the position of node (0, 0, 0) in m
# (default 0), the number of time steps `nt` and the time step `dt` in s. A 3-D model has ny > 1.
# You make it yourself (`GRID` above); the engine makes its own padded copy. The migration uses the
# SAME nt and dt: it plays back the whole record, one time step per recorded sample.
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
# (nx, ny, nz), one value per node: eps in F/m (eps_r times eps0 = 8.854e-12 F/m), mu in H/m (mu_r
# times mu0 = 1.2566e-6 H/m) and sigma in S/m. The forward runs use the model with and without the
# target node; the migration uses the background only (the engine itself multiplies its eps by 4).

# %%
mat = materials(True)
print(f"MaterialGrid: epsilon {mat.epsilon.shape} F/m, eps_r from {mat.epsilon.min() / EPS0:.2f} to "
      f"{mat.epsilon.max() / EPS0:.2f}; mu {mat.mu.shape} H/m, mu_r from {mat.mu.min() / MU0:.2f} to "
      f"{mat.mu.max() / MU0:.2f}; sigma {mat.sigma.shape} S/m, max {mat.sigma.max():.1f}")
print("node(s) that differ from the background:", np.argwhere(mat.epsilon != EPS_BG).tolist(),
      "(x, y, z) index")
del mat

# %% [markdown]
# ### PMLParams: the absorbing layer, and what "padded" means
#
# `PMLParams(width=..., faces=(...))` says how many cells of CPML to put on which faces; in 3-D
# all six: 'x-', 'x+', 'y-', 'y+', 'z-' (the top) and 'z+' (the bottom). `R_0` is the reflection the
# layer is designed for at normal incidence and `power` the grading of its damping profile. The
# engine adds the layer OUTSIDE your model (padded copies, `width` cells larger on each listed
# face) and converts the station positions itself, so you always give positions in the coordinates
# of YOUR model. The migration snapshots come back on the PADDED grid, so `migrate` (section 6)
# cuts `width` cells off each side.

# %%
pml = PML
print(f"PMLParams: width {pml.width} cells = {pml.width * DX0:.1f} m, faces {pml.faces}, "
      f"R_0 = {pml.R_0}, power = {pml.power}")
print(f"your grid: shape {GRID.shape} nodes; the engine's padded copy: shape {PADDED} nodes "
      f"(+{pml.width} on each face)")

# %% [markdown]
# ### AcquisitionPhysicalSpace: sources, receivers and the zero-offset section
#
# One container type is used for all three. `locations` is an array (n_points, 3) of positions
# (x, y, z) in m; `waveforms` is a dictionary {field component: array (nt, n_points)}; `dt`, `nt`
# must match the grid, and `t0` (default 0 s) is the time of row 0.
# * As a SOURCE it goes to `forward_propagation(sparse_injections=[...])`; the component is the
#   dipole direction ('Ey') and the waveform the current moment in A*m.
# * As a RECEIVER it goes to `sparse_extractions=[...]` with zero waveforms; the engine returns a
#   copy with the recorded field filled in (E_y in V/m, row n at t = n*dt).
# * As the ZERO-OFFSET SECTION of the migration (section 6) it goes to
#   `poststack_rtm(sparse_injections=[...])`: one point per trace (the midpoints M_i, five of them,
#   or one when a trace is migrated alone) and one waveform column per point, the recorded echoes in V/m in normal time order (the engine plays them
#   backwards itself).

# %%
_w = create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)
_src = AcquisitionPhysicalSpace(locations=[list(SOURCES[1])], waveforms={"Ey": _w[:, None]}, dt=DT, nt=NT)
_rec = AcquisitionPhysicalSpace(locations=[list(RECEIVERS[1])], waveforms={"Ey": np.zeros((NT, 1))},
                                dt=DT, nt=NT)
_zo = AcquisitionPhysicalSpace(locations=[list(m) for m in MIDPOINTS], waveforms={"Ey": np.zeros((NT, NS))},
                               dt=DT, nt=NT)
for label, acq in (("source of shot 1", _src), ("receiver of shot 1", _rec),
                   ("zero-offset section (empty here)", _zo)):
    print(f"{label}: locations {np.round(acq.locations, 6).tolist()} m, waveforms "
          f"{ {k: v.shape for k, v in acq.waveforms.items()} } (nt, n_points), dt = {acq.dt * 1e12:.2f} ps, "
          f"nt = {acq.nt}, t0 = {acq.t0} s")
del _w, _src, _rec, _zo

# %% [markdown]
# ### WavefieldParams: snapshots of the whole field
#
# `WavefieldParams(components=[...], time_snapshot_indexes=[...], spatial_step_interval=(1, 1, 1),
# storage="memory")` asks for whole field components at chosen time steps (increasing order).
# For `poststack_rtm` the steps are steps of the migration run, and step nt is the image. In 3-D
# one frame is a full volume, (nx, ny, nz) of the padded grid, about 40 MB in double precision
# here; for the five-trace migration we ask for four frames (three movie frames and the image),
# for the single-trace migrations only the image.

# %%
_wp = WavefieldParams(components=["Ey"], time_snapshot_indexes=[100, 200],
                      spatial_step_interval=(1, 1, 1), storage="memory")
print(f"WavefieldParams: components {_wp.components}, steps {[int(n) for n in _wp.time_snapshot_indexes]}, "
      f"stride {_wp.spatial_step_interval}, storage {_wp.storage!r}; each frame will be {PADDED} "
      f"(padded x, y, z) = {np.prod(PADDED) * 8 / 1e6:.0f} MB")
del _wp

# %% [markdown]
# ### SimulationResult: what a simulation returns
#
# Every simulation verb returns one `SimulationResult`; each field is filled only if you asked for
# that output. Here: from `forward_propagation`, `sparse_extractions[i]` (your i-th receiver
# container with `waveforms['Ey']` filled in, V/m); from `poststack_rtm`,
# `wavefield_extractions[i]` (a dictionary {component: array (n_snapshots, nx_padded, ny_padded,
# nz_padded)}, V/m); and `wall_time` (s).

# %%
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])
print("an empty result (nothing requested):", {k: v for k, v in vars(SimulationResult()).items()})

# %% [markdown]
# ### Figure 1: model, acquisition and injection points
#
# Top: the vertical section through the survey line (y = 3.2 m), with the three stations on that
# line (C, X-, X+). The green diamonds are the midpoints where the migration injects the traces;
# the dotted lines are the zero-offset rays M_i -> target. The target is a single 10 cm cell, so the
# panel below zooms on it (dash-dot leader lines). Bottom right: the plan view (seen from above):
# the five stations form a cross centred above the target; the two cross arms Y- and Y+ lie
# outside the section of the top panel.

# %%
fig = plt.figure(figsize=(11.0, 8.6))
ax = fig.add_axes([0.07, 0.45, 0.90, 0.43])          # main panel: the section y = 3.2 m
ins = fig.add_axes([0.30, 0.08, 0.20, 0.25])         # zoom on the target, BELOW the main panel
pv = fig.add_axes([0.60, 0.08, 0.37, 0.25])          # plan view
epsr = np.full((NZ0, NX0), EPS_R_BG)                 # eps_r in the section y = 3.2 m, (z, x)
epsr[TARGET_CELL[2], TARGET_CELL[0]] = EPS_R_BG + D_EPS_R
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ax.plot(SOURCES[LINE, 0], SOURCES[LINE, 2], "v", ms=10, color=C_REF, label="sources (y-dipoles, fired one at a time)")
ax.plot(RECEIVERS[LINE, 0], RECEIVERS[LINE, 2], "^", ms=10, color=C_NUM,
        label="receivers (one per shot, 0.8 m below it)")
ax.plot(MIDPOINTS[LINE, 0], MIDPOINTS[LINE, 2], "D", ms=6, color=C_3,
        label="migration injection points (midpoints, z = 0.6 m)")
ax.plot(TARGET[0], TARGET[2], "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k in LINE:
    s_, r_, m_ = SOURCES[k], RECEIVERS[k], MIDPOINTS[k]
    ax.annotate(f"S {STATION_NAMES[k]} ({s_[0]:.2f}, {s_[1]:.2f}, {s_[2]:.2f}) m", (s_[0], s_[2]), xytext=(9, 2),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.annotate(f"M {STATION_NAMES[k]} ({m_[0]:.2f}, {m_[1]:.2f}, {m_[2]:.2f}) m", (m_[0], m_[2]), xytext=(9, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8, color="#127a55")
    ax.annotate(f"R {STATION_NAMES[k]} ({r_[0]:.2f}, {r_[1]:.2f}, {r_[2]:.2f}) m", (r_[0], r_[2]), xytext=(9, -2),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.plot([m_[0], TARGET[0]], [m_[2], TARGET[2]], lw=0.8, ls=":", color=C_ERR)
ax.annotate(f"target ({TARGET[0]:.2f}, {TARGET[1]:.2f}, {TARGET[2]:.2f}) m", (TARGET[0], TARGET[2]),
            xytext=(10, -4), textcoords="offset points", ha="left", va="top", fontsize=8)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -0.06)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Section y = {TARGET[1]:.2f} m through a 3-D model of dry sand, eps_r = 4, with one target node "
             f"(eps_r = 4.8, mu_r = 1.05);\ngrid {NX0} x {NY0} x {NZ0} nodes of {DX0 * 100:.0f} cm (grey lines "
             "every 5 cells); dotted: zero-offset rays from the injection points M_i to the target",
             fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
for i in range(0, NX0 + 1, 5):
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
xb0, zb = 0.06 * NX0 * DX0, 0.70 * NZ0 * DX0          # scale bar: one wavelength at f0
ax.plot([xb0, xb0 + LAMBDA], [zb, zb], color="k", lw=3, solid_capstyle="butt", zorder=3)
ax.text(xb0, zb - 0.8 * DX0, f"one wavelength at {F0 / 1e6:.0f} MHz:\n{LAMBDA:.2f} m = {LAMBDA / DX0:.0f} cells",
        ha="left", va="bottom", fontsize=8, zorder=3, bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.5))
zoom = 3                                              # half-width of the zoom, in cells
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[2] - zoom * DX0, TARGET[2] + zoom * DX0
ins.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
XX, ZZ = np.meshgrid(np.arange(TARGET_CELL[0] - zoom, TARGET_CELL[0] + zoom + 1) * DX0,
                     np.arange(TARGET_CELL[2] - zoom, TARGET_CELL[2] + zoom + 1) * DX0)
ins.plot(XX, ZZ, ".", color=C_ERR, ms=3)
for v in np.arange(-zoom - 0.5, zoom + 1.0):
    ins.axvline(TARGET[0] + v * DX0, color="#7a7a7a", lw=0.5)
    ins.axhline(TARGET[2] + v * DX0, color="#7a7a7a", lw=0.5)
ins.plot(TARGET[0], TARGET[2], "o", color="k", ms=5)
ins.set_xlabel(f"x (m)\nzoom: nodes (dots), cell boundaries (lines);\ndark square = the target cell, "
               f"{DX0 * 100:.0f} cm on each side", fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
# zoom box on the main panel and two dash-dot leader lines (left corner to left corner, right to
# right, so they never cross)
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
# plan view: x-y, seen from above
pv.add_patch(matplotlib.patches.Rectangle((-DX0 / 2, -DX0 / 2), NX0 * DX0, NY0 * DX0, fc="#e6e6e6", ec="k", lw=0.8))
pv.plot(SOURCES[:, 0], SOURCES[:, 1], "v", ms=7, color=C_REF)
pv.plot(MIDPOINTS[:, 0], MIDPOINTS[:, 1], "D", ms=4, color=C_3)
pv.plot(TARGET[0], TARGET[1], "o", ms=6, mfc="none", mec="k")
pv.axhline(TARGET[1], color=C_3, lw=0.8, ls="--")
pv.axvline(TARGET[0], color=C_3, lw=0.8, ls=":")
pv.text(0.3, TARGET[1] + 0.25, "survey line (C, X-, X+)", fontsize=8, color="#127a55")
pv.text(TARGET[0] + 0.3, 0.15, "cross line (C, Y-, Y+)", fontsize=8, color="#127a55")
for k in range(NS):
    pv.annotate(STATION_NAMES[k], (SOURCES[k, 0], SOURCES[k, 1]), xytext=(-4, 5), textcoords="offset points",
                fontsize=7, ha="right")
pv.set_xlim(-1.0, NX0 * DX0 + 0.5)
pv.set_ylim(-0.5, NY0 * DX0 + 0.5)
pv.set_aspect("equal")
pv.set_xlabel("x (m)", fontsize=8)
pv.set_ylabel("y (m)", fontsize=8)
pv.set_title(f"plan view: model {NX0 * DX0:.1f} m x {NY0 * DX0:.1f} m; five stations in a cross\n"
             f"centred above the target (receivers lie under the sources)", fontsize=8)
pv.tick_params(labelsize=7)
pv.grid(False)
fig.savefig(OUT / "psrtm3d_fig1_model_acquisition.png")
plt.close(fig)

# %% [markdown]
# ## 4. The data: five shots, with and without the target
#
# For each shot S_i we run the target model and the background model and keep the trace at R_i.
# Their difference (target - background) is the **scattered field**, the echo of the target alone:
# subtracting the background run removes the direct wave S_i -> R_i, which is about 10^5 times
# stronger in 3-D (spreading on both legs) and would otherwise be migrated too. With real data you
# cannot run a "no-target" earth; there one removes the direct wave by processing (section 8a shows
# what happens to the image if the direct wave is NOT removed). Ten 3-D runs: one of the two
# expensive cells of the file.
#
# We also check the zero-offset approximation of section 1: the exact echo time
# (|s - q| + |q - r|)/v against the zero-offset time 2|m - q|/v. Threshold 200 ps = 2 % of the
# 10 ns period (a phase error of 7 degrees at f0), fixed before running; geometry predicts 56 ps on
# the line arms, 27 ps on the cross arms and 0 at the centre.

# %%
THR_ZO = 200e-12                                  # s, zero-offset approximation tolerance


def run_shots(with_target):
    """Fire the five sources one after the other; return E_y (V/m) at R_i for shot i, shape (5, nt)."""
    eng = engine(with_target)
    w = create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)
    traces = []
    for s, r in zip(SOURCES, RECEIVERS):
        src = AcquisitionPhysicalSpace(locations=[list(s)], waveforms={"Ey": w[:, None]}, dt=DT, nt=NT)
        rec = AcquisitionPhysicalSpace(locations=[list(r)], waveforms={"Ey": np.zeros((NT, 1))}, dt=DT, nt=NT)
        with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
            res = eng.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
        traces.append(np.asarray(res.sparse_extractions[0].waveforms["Ey"], dtype=np.float64)[:, 0])
    del eng
    gc.collect()        # free the engine's 3-D arrays before the next model is built
    return np.stack(traces)


tic = time.time()
BG = run_shots(False)
TG = run_shots(True)
SC = TG - BG                                      # scattered field (the echoes), (5, nt), V/m
T_FWD = time.time() - tic
print(f"forward runs (2 models x {NS} shots): {T_FWD:.1f} s wall ({T_FWD / (2 * NS):.1f} s per 3-D run of "
      f"{NT} steps)")

n_direct = np.linalg.norm(BG, axis=1)
n_echo = np.linalg.norm(SC, axis=1)
print("  station | ||background|| V/m | ||echo|| V/m | echo/direct")
for k in range(NS):
    print(f"   {STATION_NAMES[k]:2s}     | {n_direct[k]:12.4e}       | {n_echo[k]:11.4e} | "
          f"{n_echo[k] / n_direct[k]:.2e}")
check("echo_nonzero", n_echo.min() > 1e-6 * n_direct.max(),
      f"min ||echo|| = {n_echo.min():.3e} V/m > floor {1e-6 * n_direct.max():.1e} V/m "
      f"(1e-6 x ||direct||); echo/direct {(n_echo / n_direct).min():.1e}..{(n_echo / n_direct).max():.1e}")
zo_err = np.array([t_echo(k) - t_zero_offset(k) for k in range(NS)])
check("zero_offset_approx", np.abs(zo_err).max() <= THR_ZO,
      f"max |(|s-q|+|q-r|)/v - 2|m-q|/v| = {np.abs(zo_err).max() * 1e12:.1f} ps <= "
      f"{THR_ZO * 1e12:.0f} ps (per station " + ", ".join(f"{STATION_NAMES[k]} {e * 1e12:.1f}"
                                                         for k, e in enumerate(zo_err)) + " ps)")

# %% [markdown]
# ## 5. Time-zero correction and the zero-offset section
#
# As in 2-D, an echo of two-way time tau peaks near tau + 1.5/f0 + dt/2, and the
# exploding-reflector picture needs the pulse centred on tau. We shift every trace earlier by
#
#     n0 = round((1.5/f0 + dt/2) / dt)  samples
#
# (the rounding error is below dt/2 = 75 ps, under 1 % of a period), dropping the first n0
# samples and filling the end with zeros so the record keeps nt rows. This is the ordinary GPR
# "time-zero correction", a step on the data, not on the solver.
#
# **The 3-D echo has a cleaner shape than the 2-D one** (no long tail of the 2-D Green's function),
# but it is not a Ricker either: far from the antenna the incident field is the time DERIVATIVE of
# the source current, and a scatterer much smaller than the wavelength re-radiates the SECOND
# derivative of the field that hits it (Rayleigh scattering, amplitude ~ f^2). So the echo is
# roughly the third derivative of the Ricker: an odd wavelet that crosses zero at tau, with its
# two largest lobes just before and just after. The migration re-radiates once more (one more
# derivative), which makes the image an EVEN wavelet again, centred on the target. So we predict the
# image maximum ON the target (to within a cell), not one lobe off.
#
# ### Figure 2: the five echoes as a zero-offset section
#
# One wiggle per station, side by side (the stations are not on one line, so we plot them in
# station order rather than against x), time downwards; each wiggle is one corrected echo, all
# scaled by the same factor. The green diamond on each trace is its zero-offset time 2|M_i - q|/v:
# the centre trace arrives first and is strongest, the cross arms (6.09 m) come next, the line arms
# (7.06 m) last and weakest. These delays and amplitudes are what the migration turns into a focus.

# %%
N0 = int(round((T_PEAK + DT / 2) / DT))           # time-zero shift, samples
DATA_ZO = np.zeros_like(SC)                       # time-zero-corrected scattered traces, (5, nt)
DATA_ZO[:, :NT - N0] = SC[:, N0:]
print(f"time-zero correction: {N0} samples = {N0 * DT * 1e9:.3f} ns "
      f"(1.5/f0 + dt/2 = {(T_PEAK + DT / 2) * 1e9:.3f} ns)")
peak_t = t[np.argmax(np.abs(DATA_ZO), axis=1)]
for k in range(NS):
    print(f"  station {STATION_NAMES[k]:2s}: |echo| peak at {peak_t[k] * 1e9:7.3f} ns after correction; "
          f"zero-offset time 2|M-q|/v = {t_zero_offset(k) * 1e9:7.3f} ns; "
          f"difference {(peak_t[k] - t_zero_offset(k)) * 1e9:+.3f} ns")

fig, a = plt.subplots(figsize=(9.0, 6.0))
scale = 0.4 / np.abs(DATA_ZO).max()                # 0.4 trace spacings per largest amplitude, same for all
for k in range(NS):
    wig = k + scale * DATA_ZO[k]
    a.plot(wig, t * 1e9, color=C_NUM, lw=1.0)
    a.fill_betweenx(t * 1e9, k, wig, where=wig > k, color=C_NUM, alpha=0.5, lw=0)
    a.axvline(k, color=C_ERR, lw=0.4)
    a.plot(k, t_zero_offset(k) * 1e9, "D", color=C_3, ms=6)
    a.annotate(f"{STATION_NAMES[k]}: M = ({MIDPOINTS[k, 0]:.1f}, {MIDPOINTS[k, 1]:.1f}) m\n"
               f"max |E_y| {np.abs(DATA_ZO[k]).max():.2e} V/m", (k, 2), xytext=(4, 0), textcoords="offset points",
               fontsize=7, va="top")
a.plot([], [], "D", color=C_3, label="zero-offset time 2|M_i - q|/v")
a.set_ylim(T_RECORD * 1e9, 0)
a.set_xlim(-0.5, NS - 0.2)
a.set_xticks(range(NS))
a.set_xticklabels(STATION_NAMES)
a.set_xlabel("station")
a.set_ylabel("two-way time after time-zero correction (ns)")
a.set_title("Fig. 2  Zero-offset section: scattered E_y (target - background), time-zero corrected;\n"
            f"wiggles scaled by {scale:.3g} trace spacings per V/m (same for all five; filled = positive)")
a.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "psrtm3d_fig2_zero_offset_section.png")
plt.close(fig)

# %% [markdown]
# ## 6. Migration: each trace alone, then all five together
#
# **The migration function.** `migrate` below builds a NEW engine on the background model and calls
# `poststack_rtm` once with the corrected traces of the stations you list, each placed at its
# midpoint M_i. The engine halves the speed itself (eps x 4) and plays the traces backwards. We ask
# for the E_y volume at step nt, which is the image, and for the five-trace run also at three
# earlier steps (the migration movie). With a time-zero-corrected record, the frame at step nt - j
# is j steps before the end of the playback: the sphere from trace i has then reached the radius
# |M_i - q| - (v/2) j dt, still (v/2) j dt short of the target. We choose j so that the spheres
# are 3.0 m, 1.5 m and 0.5 m short of the target.
#
# **From the staggered grid to the nodes.** The volumes come back on the padded grid; we cut the
# absorbing layer away. E_y is stored half a cell along y from the nodes (sample j at
# y = (j + 1/2) dy of the padded grid), so we average the two samples on either side of each node,
# exactly what the receivers do: the image is then E_y on the nodes of YOUR model, (nx, ny, nz).
#
# **Step 1: each trace alone (section 1's rho_i, measured).** We migrate every trace on its own,
# five runs of one trace each, and read each single-trace image I_i at the target node. The ratio
# rho_i = |I_i(target)| / |I_C(target)| is how much station i adds at the target, relative to the
# centre station. From the measured rho_i we compute the predicted focus contrast C_pred of
# section 1, and from it the threshold of the contrast check of section 7,
#
#     C_vol >= max(1.2, 1 + (C_pred - 1) / 2),
#
# i.e. at least half of the predicted gain over a single sphere, and never less than 1.2. (When this
# rule was written we expected a single sphere to look at most about 1.12 times stronger at one
# place than at another, from the node-sampling ripple. Section 7 measures more: the centre sphere
# alone is about 1.35 times stronger 43 degrees off the vertical than straight below. See there.)
# This threshold is printed BEFORE the five-trace image exists.
#
# **Step 2: all five traces in one run.** The image of the cross. Because the wave equation is
# linear and starts from rest, this image must equal the SUM of the five single-trace images, to
# round-off; we check that too (it also shows that the rho_i were measured with the same operator
# that makes the image).

# %%
MOVIE_DIST = (3.0, 1.5, 0.5)                      # m, how far the spheres are still short of the target
MOVIE_STEPS = [NT - int(round(d / V_MIG / DT)) for d in MOVIE_DIST]
ALL = list(range(NS))


def migrate(traces, steps, stations=ALL, cpml_variant=None, offset=(0.0, 0.0, 0.0)):
    """Post-stack RTM of a zero-offset section (one trace per listed station, shape (len(stations), nt)).

    The trace of station k is injected at its midpoint M_k (plus ``offset``, in m; non-zero only in
    the refusal check below). Returns the E_y volumes (V/m, arbitrary scale) at the propagation steps
    ``steps`` (increasing), on the model's nodes, shape (len(steps), nx, ny, nz). ``cpml_variant``
    None keeps the engine's own CPML storage generation (section 8b names one explicitly).
    The injection points are checked to lie on grid nodes BEFORE anything is built (section 3)."""
    locations = [MIDPOINTS[k] + np.asarray(offset, float) for k in stations]
    require_injection_on_nodes(locations, "the injection points handed to poststack_rtm")
    eng = engine(False)                           # the migration model = background
    section = AcquisitionPhysicalSpace(
        locations=[list(m) for m in locations],
        waveforms={"Ey": np.ascontiguousarray(np.asarray(traces).T)},   # (nt, number of traces), in time order
        dt=DT, nt=NT)
    kw = {} if cpml_variant is None else {"cpml_variant": cpml_variant}
    with contextlib.redirect_stdout(io.StringIO()):
        res = eng.poststack_rtm(
            sparse_injections=[section],
            wavefield_extractions=[WavefieldParams(components=["Ey"], time_snapshot_indexes=list(steps),
                                                   spatial_step_interval=(1, 1, 1), storage="memory")],
            **kw)
    raw = np.asarray(res.wavefield_extractions[0]["Ey"], dtype=np.float64)   # (n, padded x, y, z)
    del eng, res
    gc.collect()
    p = PML.width
    below = raw[:, p:p + NX0, p - 1:p - 1 + NY0, p:p + NZ0]   # E_y sample half a cell below each node in y
    above = raw[:, p:p + NX0, p:p + NY0, p:p + NZ0]           # ... and half a cell above it
    return 0.5 * (below + above)


# The node requirement, seen to fire: injection points 0.05 m (half a cell) deeper must be refused by
# migrate() itself, before any simulation is built.
try:
    migrate(DATA_ZO[[0]], [NT], stations=[0], offset=(0.0, 0.0, 0.05))
    _refusal = None
except ValueError as err:
    _refusal = str(err)
check("off_node_injection_is_refused", _refusal is not None,
      f"migrate() with the injection point 0.05 m deeper -> ValueError: {_refusal}")

# Step 1: five single-trace migrations, image only.
tic = time.time()
SINGLE = np.stack([migrate(DATA_ZO[[k]], [NT], stations=[k])[0] for k in ALL])   # (5, nx, ny, nz)
T_SINGLE = time.time() - tic
AT_TARGET = np.abs(SINGLE[(slice(None),) + TARGET_CELL])          # |I_i| at the target node, V/m
RHO = AT_TARGET / AT_TARGET[0]                                    # rho_i; rho_C = 1 by definition
RHO_X, RHO_Y = RHO[1] + RHO[2], RHO[3] + RHO[4]                   # line arms, cross arms
C_PRED = (1.0 + RHO_X + RHO_Y) / (1.0 + max(RHO_X, RHO_Y))
THR_CONTRAST = max(1.2, 1.0 + (C_PRED - 1.0) / 2.0)
print(f"single-trace migrations ({NS} runs, one trace each): {T_SINGLE:.1f} s wall")
for k in ALL:
    print(f"  station {STATION_NAMES[k]:2s}: |I_i| at the target {AT_TARGET[k]:.4e} V/m, rho = {RHO[k]:.3f} "
          f"(distance r = {dist(MIDPOINTS[k], TARGET):.2f} m; spreading alone, (r_C / r)^3 = "
          f"{(dist(MIDPOINTS[0], TARGET) / dist(MIDPOINTS[k], TARGET)) ** 3:.3f})")
print(f"predicted contrast C_pred = (1 + {RHO_X:.3f} + {RHO_Y:.3f}) / (1 + max({RHO_X:.3f}, {RHO_Y:.3f})) "
      f"= {C_PRED:.3f}; contrast threshold max(1.2, 1 + (C_pred - 1)/2) = {THR_CONTRAST:.3f} "
      f"(fixed at {time.strftime('%H:%M:%S')}, before the five-trace image is computed)")

# Step 2: the five traces together, one run.
tic = time.time()
FRAMES = migrate(DATA_ZO, MOVIE_STEPS + [NT])
IMAGE = FRAMES[-1]                                # the migrated image: E_y at step nt, (nx, ny, nz)
T_MIG = time.time() - tic
print(f"migration (one run, {NS} traces, {NT} steps): {T_MIG:.1f} s wall; image shape {IMAGE.shape} (x, y, z)")
lin = np.abs(SINGLE.sum(axis=0) - IMAGE).max() / np.abs(IMAGE).max()
check("image_is_sum_of_single_station_images", lin <= 1e-12,
      f"max |sum of the {NS} single-trace images - five-trace image| / max |image| = {lin:.2e} <= 1e-12 "
      "(linear equations, zero initial state)")

# %% [markdown]
# ## 7. Checks: does the image focus on the target, and only there?
#
# All distances are measured from the target node, on the nodes of the model (absorbing layer
# removed). When we search the volume we leave out the **station balls**, all nodes within one
# wavelength (1.5 m) of any of the five injection points. The reason: the samples played LAST are
# the earliest samples of each trace, and their waves are still close to the injection point when
# the playback stops. For our clean scattered traces those samples are nearly zero, but anything
# that arrives early in a trace (the direct wave, if it is not removed: section 8a) is imaged right
# next to the antennas, and the check is about the target, not about the antennas.
#
# **Acceptance**, with the tolerance R_tol = lambda / 4 = 0.375 m (3.75 cells):
#
# * **position in the volume:** the node of largest |E_y| in the whole volume (station balls left
#   out) lies within R_tol of the target;
# * **position in the plane of the survey line** (y = 3.2 m): the node of largest |E_y| in that
#   plane lies within R_tol of the target (the check of the earlier three-station version, kept
#   as it was);
# * **focus contrast in the volume:** C_vol = (largest |E_y| within R_tol of the target) /
#   (largest |E_y| farther than one wavelength from the target, station balls left out) must reach
#   the threshold computed in section 6 from the measured rho_i. The "elsewhere" starts at one
#   wavelength, not at lambda/2, because near the target the focus is stretched along the old ring
#   (half-width about (lambda/4)/sin 23 deg = 0.95 m across the line, see below), and a lambda/2
#   ball would count that stretched focus as "elsewhere";
# * the same contrast in the plane of the survey line must be > 1 (as before).
#
# Why lambda/4: **depth** -- the image maps depth with half the speed, so one period of a 100 MHz
# wavelet spans (v/2)/f0 = lambda/2 = 0.75 m of depth; the lobes of a band-limited focus lie within
# +-lambda/4 of the true point. (The measured image wavelet is even shorter, about 0.53 m, section 3,
# so this radius is on the safe side.) **Along the line** -- the line arms see the target 37.5 degrees off
# the vertical: resolution about lambda/(4 sin 37.5 deg) = 0.6 m. **Across the line** -- the cross
# arms see it only 23 degrees off the vertical: about 0.95 m. So the focus is a spot stretched
# across the line, not a round point; but it is ONE spot, not a ring.
#
# **The red twins: the same checks on images that must FAIL them.** A check that has never been
# seen to fail tells us nothing. Each twin leaves out one ingredient:
#
# * (i) the **centre trace alone** (I_C from section 6): one sphere, which has no reason to be
#   stronger at the target than elsewhere on it, so C_vol <= 1.15 is required (no focus);
# * (ii) **no cross arms**, only the three stations on the survey line, C, X- and X+ at +-4.3 m
#   (the earlier three-station version had its side stations at +-8.5 m) (I_C + I_X- + I_X+, the sum of three
#   single-trace images, which equals their joint migration by the linearity check): the focusing
#   ring is back, so C_vol <= 1.15 is required. On that twin we also keep the ring check of the
#   earlier version: 1.5 m to each side of the target on the ring (y = 1.7 m and 4.7 m, x = 12.8 m,
#   within +-lambda/4 of the ring depth there, z = 0.6 + sqrt(5.6^2 - 1.5^2) = 6.00 m) the image
#   must keep >= 0.8 of its maximum (prediction 0.93: only the antenna pattern falls off). For the
#   five-trace image the same number is printed: it should have dropped to about 0.6;
# * (iii) **no time-zero correction** (section 8) and (iv) **no background subtraction**
#   (section 8a).
#
# **One sphere is not equally bright all round.** The cell below also prints the peak of the
# centre trace's sphere along its circle in the plane y = 3.2 m, by angle from the vertical. In the
# plane of the survey line the y-dipole radiates equally in all directions, so one might expect a
# flat curve. It is not flat: it rises from 1.00 straight below to 1.35 at 40-50 degrees and falls
# back to 1.00 at 90 degrees, symmetric about 45 degrees. A curve that is the same along the two grid
# axes and largest on the diagonal points to the grid, not to the physics: the finite-difference
# wave speed depends slightly on the direction of travel (numerical dispersion, largest along the
# axes and smallest along the diagonals), and the short, high-frequency image wavelet is sharpest
# where the dispersion is smallest. A test supports this: with the traces low-passed to below
# 100 MHz before migration the same curve is flat to 1 % (measured by the developer of this file,
# not computed here). This is why twin (i) reads C_vol = 0.74 rather than about 1.
#
# **What the contrast threshold means.** The strongest image away from the target lies on one of
# the two rings where three spheres coincide: the survey line's ring (centre + line arms, uniform
# value 1 + rho_X- + rho_X+ = 2.245 times the centre trace at the target) or the cross line's ring
# (centre + cross arms, 2.054), each multiplied by how much brighter the spheres are there than
# straight below (an angular gain g). At the target all five add up: 1 + sum rho = 3.300. With no
# angular gain the contrast would be 3.300 / 2.245 = 1.47; with the largest measured gain, 1.346,
# on the larger ring it would be 3.300 / (2.245 x 1.346) = 1.09. So the contrast expected from the
# measured rho_i lies in [1.09, 1.47] (correction by the architect, GH_architect, 2026-10-19). The
# measured denominator sits on the cross line's ring, 43 degrees off the vertical, at 2.547 =
# 2.054 x 1.24. The threshold 1.235 (registered before the run, not moved) lies inside that interval,
# so the contrast check is a regression pin on this one configuration, not a proof of focusing. The
# evidence that the cross focuses where the line alone does not is the pair of twins (i) and (ii).
#
# **How to read a red contrast check.** The contrast clears its threshold only by about 5 %, and
# moving one station by one cell changes it by up to 11 % (summary, section 9). If the check ever
# turns red while twins (i) and (ii) stay at or below 1.15, read it as a change in how the grid
# renders the sharp focus, not as lost focusing: do not lower the threshold; measure again and
# report it.

# %%
R_TOL = LAMBDA / 4.0                              # m, acceptance radius around the target
XN, YN, ZN = (np.arange(n) * DX0 for n in SHAPE)  # node coordinates, m


def node_distance(p):
    """Distance (m) of every node of the model to the point p = (x, y, z), shape (nx, ny, nz)."""
    return np.sqrt((XN[:, None, None] - p[0]) ** 2 + (YN[None, :, None] - p[1]) ** 2
                   + (ZN[None, None, :] - p[2]) ** 2)


RR = node_distance(TARGET)                        # distance of each node to the target, m
STATION_BALLS = np.zeros(SHAPE, dtype=bool)       # nodes within one wavelength of an injection point
for m in MIDPOINTS:
    STATION_BALLS |= node_distance(m) <= LAMBDA
IX, IY, IZ = TARGET_CELL
RING_DY = 1.5                                     # m, how far to the side we look along the ring
THR_RING = 0.8
THR_TWIN = 1.15                                   # a twin with C_vol above this would look focused


def focus(img, exclude=None):
    """(x, y, z) in m of the node of max |img| (nodes in ``exclude`` left out), its distance to the
    target (m) and that max |img|."""
    a = np.abs(img) if exclude is None else np.where(exclude, 0.0, np.abs(img))
    i, j, k = np.unravel_index(np.argmax(a), img.shape)
    return np.array([XN[i], YN[j], ZN[k]]), float(RR[i, j, k]), float(a[i, j, k])


def focus_in_line_plane(img):
    """Like focus(), but searched only in the vertical plane of the survey line, y = y_q."""
    plane_only = np.zeros_like(img)
    plane_only[:, IY, :] = img[:, IY, :]
    return focus(plane_only)


def contrast_volume(img):
    """C_vol: max |img| within lambda/4 of the target / max |img| farther than lambda, station balls out."""
    return float(np.abs(img[RR <= R_TOL]).max() / np.abs(img[(RR > LAMBDA) & ~STATION_BALLS]).max())


def contrast_line_plane(img):
    """The same ratio in the plane y = y_q only (no station balls left out, as in the earlier version)."""
    pl, rp = img[:, IY, :], RR[:, IY, :]
    return float(np.abs(pl[rp <= R_TOL]).max() / np.abs(pl[rp > LAMBDA]).max())


def ring_value(img, dy):
    """Largest |img| in the plane x = x_q at y = y_q +- dy, within +-lambda/4 of the depth of the
    survey line's focusing ring there (the smaller of the two sides)."""
    z_ring = MIDPOINTS[0, 2] + np.sqrt(RING_RADIUS ** 2 - dy ** 2)
    near = np.abs(ZN - z_ring) <= R_TOL
    jj = [int(round((TARGET[1] - dy) / DX0)), int(round((TARGET[1] + dy) / DX0))]
    return min(float(np.abs(img[IX, j, near]).max()) for j in jj), z_ring


def describe(label, img):
    """Print where the maximum of an image lies and its contrasts; return (vol. distance, C_vol)."""
    fv, ev, _ = focus(img, STATION_BALLS)
    fp, ep, _ = focus_in_line_plane(img)
    cv, cp = contrast_volume(img), contrast_line_plane(img)
    print(f"{label}: volume max at ({fv[0]:.2f}, {fv[1]:.2f}, {fv[2]:.2f}) m, {ev:.3f} m from the target; "
          f"plane-y max at ({fp[0]:.2f}, {fp[2]:.2f}) m (x, z), {ep:.3f} m; C_vol = {cv:.3f}, C_plane = {cp:.3f}")
    return ev, cv


TWIN_CENTRE = SINGLE[0]                           # (i) the centre trace alone
TWIN_LINE = SINGLE[LINE].sum(axis=0)              # (ii) no cross arms: the three stations on the survey line
VOL_FOCUS, VOL_FOCUS_ERR, VOL_FOCUS_VAL = focus(IMAGE, STATION_BALLS)   # checked: the volume
FOCUS, FOCUS_ERR, _ = focus_in_line_plane(IMAGE)                         # checked: the plane y = 3.2 m
FOCUS_VAL = float(np.abs(IMAGE).max())            # max |image| anywhere (the colour scale of the figures)
plane = IMAGE[:, IY, :]                           # the vertical plane of the survey line, (x, z)
contrast_vol = contrast_volume(IMAGE)
contrast_plane = contrast_line_plane(IMAGE)
cv_centre, cv_line = contrast_volume(TWIN_CENTRE), contrast_volume(TWIN_LINE)
ring_val, z_ring = ring_value(TWIN_LINE, RING_DY)
ring_ratio_line = ring_val / np.abs(TWIN_LINE).max()
ring_ratio_full = ring_value(IMAGE, RING_DY)[0] / FOCUS_VAL
for label, fp, fe in (("in the volume (station balls out)", VOL_FOCUS, VOL_FOCUS_ERR),
                      ("in the plane of the survey line  ", FOCUS, FOCUS_ERR)):
    d_cells = (fp - TARGET) / DX0
    print(f"image maximum {label}: |E_y| = {np.abs(IMAGE[tuple(np.round(fp / DX0).astype(int))]):.4e} V/m "
          f"at ({fp[0]:.2f}, {fp[1]:.2f}, {fp[2]:.2f}) m; offset from the target ({d_cells[0]:+.0f}, "
          f"{d_cells[1]:+.0f}, {d_cells[2]:+.0f}) cells, distance {fe:.3f} m")
print(f"value at the target node / max |image| outside the station balls: "
      f"{np.abs(IMAGE[TARGET_CELL]) / VOL_FOCUS_VAL:.3f}")
prof = IMAGE[IX, IY, :] / VOL_FOCUS_VAL           # depth profile through the target
jp, jn = int(np.argmax(prof)), int(np.argmin(prof))
print(f"depth profile at the target: largest positive lobe {prof[jp]:+.2f} at z = {ZN[jp]:.2f} m, "
      f"largest negative lobe {prof[jn]:+.2f} at z = {ZN[jn]:.2f} m (values / max |image|)")
print(f"focus contrast: C_vol = {contrast_vol:.3f} (C_pred from the measured rho_i {C_PRED:.3f}), "
      f"C_plane = {contrast_plane:.3f} in the plane y = {TARGET[1]:.2f} m")
_den = np.where((RR > LAMBDA) & ~STATION_BALLS, np.abs(IMAGE), 0.0)
_i, _j, _k = np.unravel_index(np.argmax(_den), SHAPE)
DEN_POS = np.array([XN[_i], YN[_j], ZN[_k]])
_rel = DEN_POS - MIDPOINTS[0]                     # relative to the centre injection point M_C
print(f"contrast denominator (largest |image| farther than lambda, station balls out) at ({DEN_POS[0]:.2f}, "
      f"{DEN_POS[1]:.2f}, {DEN_POS[2]:.2f}) m = {_den[_i, _j, _k] / AT_TARGET[0]:.3f} x |I_C(target)|; distance from "
      f"M_C {np.linalg.norm(_rel):.2f} m (sphere radius {RING_RADIUS:.2f} m); offset from M_C in x {_rel[0]:+.2f} m, "
      f"in y {_rel[1]:+.2f} m; angle off the vertical below M_C in the x-z plane "
      f"{np.degrees(np.arctan2(abs(_rel[0]), _rel[2])):.1f} deg, in the y-z plane "
      f"{np.degrees(np.arctan2(abs(_rel[1]), _rel[2])):.1f} deg")
print(f"on the survey line's ring {RING_DY} m to each side (depth {z_ring:.2f} m): {ring_ratio_line:.3f} of the "
      f"maximum without the cross arms (predicted 0.93), {ring_ratio_full:.3f} with them (predicted ~0.6)")
describe("twin (i) centre trace alone  ", TWIN_CENTRE)
describe("twin (ii) no cross arms       ", TWIN_LINE)


def shell_curve(img, ref, angles=range(0, 91, 5)):
    """Peak |img| along the centre station's sphere in the plane y = y_q, by angle from the vertical
    below M_C (bins of +-2.5 deg, radial window +-lambda/4 around 5.6 m), divided by ``ref``."""
    dx_, dz_ = XN[:, None] - MIDPOINTS[0, 0], ZN[None, :] - MIDPOINTS[0, 2]
    ang = np.degrees(np.arctan2(np.abs(dx_), dz_))
    on_shell = np.abs(np.hypot(dx_, dz_) - RING_RADIUS) <= R_TOL
    pl = np.abs(img[:, IY, :])
    return [(a, float(pl[on_shell & (np.abs(ang - a) <= 2.5)].max() / ref)) for a in angles]


SHELL = shell_curve(TWIN_CENTRE, AT_TARGET[0])
print("centre trace alone, peak along its sphere in the plane y = 3.20 m / value at the target, by angle from "
      "the vertical: " + ", ".join(f"{a} deg {g:.3f}" for a, g in SHELL))
check("image_nonzero", FOCUS_VAL > 0 and np.isfinite(IMAGE).all(),
      f"max |image| = {FOCUS_VAL:.3e} V/m, all values finite")
check("image_max_at_target_in_line_plane", FOCUS_ERR <= R_TOL,
      f"plane y = {TARGET[1]:.2f} m: max |image| at ({FOCUS[0]:.2f}, {FOCUS[2]:.2f}) m (x, z), {FOCUS_ERR:.3f} m "
      f"from the target <= R_tol = lambda/4 = {R_TOL:.3f} m")
check("image_max_at_target_in_volume", VOL_FOCUS_ERR <= R_TOL,
      f"whole volume, station balls left out: max |image| at ({VOL_FOCUS[0]:.2f}, {VOL_FOCUS[1]:.2f}, "
      f"{VOL_FOCUS[2]:.2f}) m, {VOL_FOCUS_ERR:.3f} m from the target <= R_tol = {R_TOL:.3f} m")
check("focus_contrast_volume", contrast_vol >= THR_CONTRAST,
      f"C_vol = {contrast_vol:.3f} >= max(1.2, 1 + (C_pred - 1)/2) = {THR_CONTRAST:.3f} "
      f"(C_pred = {C_PRED:.3f} from the measured rho_i)")
check("focus_contrast_in_line_plane", contrast_plane > 1.0,
      f"plane y = {TARGET[1]:.2f} m: max |image| within lambda/4 of the target / max |image| farther than "
      f"lambda = {contrast_plane:.3f} > 1")
check("ring_without_cross_arms", ring_ratio_line >= THR_RING,
      f"twin (ii), no cross arms: |image| on the survey line's ring {RING_DY} m to each side / max = "
      f"{ring_ratio_line:.3f} >= {THR_RING} (the ring exists; with the cross arms {ring_ratio_full:.3f})")
check("red_twin_centre_only", cv_centre <= THR_TWIN,
      f"twin (i), centre trace alone: C_vol = {cv_centre:.3f} <= {THR_TWIN} (one sphere does not focus)")
check("red_twin_no_cross_arms", cv_line <= THR_TWIN,
      f"twin (ii), C + X- + X+ only: C_vol = {cv_line:.3f} <= {THR_TWIN} (one line images a ring, not a point)")

# %% [markdown]
# ### Figure 3: the migration movie
#
# Frames of the played-back record at half speed. Top row: the vertical plane of the survey line
# (y = 3.2 m), as in 2-D. Each injected trace makes a spherical wave that grows from its injection
# point (green diamonds: the stations in this plane); the strong one is the centre trace. Bottom
# row: the plane ACROSS the line through the target (x = 12.8 m), with the centre and the two cross
# arms. The dashed circles are where each sphere cuts the plane when it is still d short of the
# target (radius |M_i - q| - d around M_i). At step nt all of them pass through the target; the
# dotted circle (bottom right) is the focusing ring that the three stations of the survey line would
# leave on their own (section 1).

# %%
def sphere_cuts(a, axis_cut, d, coords):
    """Draw, on axes a, where the sphere of each station (radius |M_i - q| - d around M_i) cuts the
    plane x = x_q (axis_cut=0) or y = y_q (axis_cut=1); ``coords`` = the two in-plane axes of M."""
    for m in MIDPOINTS:
        rad = dist(m, TARGET) - d
        cut2 = rad ** 2 - (TARGET[axis_cut] - m[axis_cut]) ** 2
        if cut2 > 0:
            a.add_patch(matplotlib.patches.Circle((m[coords[0]], m[coords[1]]), np.sqrt(cut2), fill=False,
                                                  ls="--", lw=0.7, ec=C_ERR))


fig, axs = plt.subplots(2, 4, figsize=(15.0, 6.4), gridspec_kw={"height_ratios": [1.0, 1.15]})
ext_xz = [0, (NX0 - 1) * DX0, (NZ0 - 1) * DX0, 0]
ext_yz = [0, (NY0 - 1) * DX0, (NZ0 - 1) * DX0, 0]
vm = np.abs(FRAMES).max()
for n in range(4):
    top, bot = axs[0, n], axs[1, n]
    top.imshow(FRAMES[n][:, IY, :].T, extent=ext_xz, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper",
               aspect="auto")
    bot.imshow(FRAMES[n][IX, :, :].T, extent=ext_yz, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
    top.plot(MIDPOINTS[LINE, 0], MIDPOINTS[LINE, 2], "D", color=C_3, ms=4)
    top.plot(TARGET[0], TARGET[2], "o", mfc="none", mec="k", ms=6)
    bot.plot(MIDPOINTS[CROSS, 1], MIDPOINTS[CROSS, 2], "D", color=C_3, ms=4)
    bot.plot(TARGET[1], TARGET[2], "o", mfc="none", mec="k", ms=6)
    d = MOVIE_DIST[n] if n < 3 else 0.0
    sphere_cuts(top, 1, d, (0, 2))
    sphere_cuts(bot, 0, d, (1, 2))
    if n == 3:
        bot.add_patch(matplotlib.patches.Circle((MIDPOINTS[0, 1], MIDPOINTS[0, 2]), RING_RADIUS, fill=False,
                                                ls=":", lw=1.2, ec="k"))
    top.set_title(f"step nt - {NT - MOVIE_STEPS[n]}: spheres {MOVIE_DIST[n]:.1f} m short" if n < 3
                  else "step nt: the image", fontsize=9)
    for a, e in ((top, ext_xz), (bot, ext_yz)):
        a.set_xlim(e[0], e[1])
        a.set_ylim(e[2], e[3])
        a.grid(False)
    top.set_xlabel("x (m)")
    bot.set_xlabel("y (m)")
axs[0, 0].set_ylabel(f"z (m)\nplane y = {TARGET[1]:.2f} m")
axs[1, 0].set_ylabel(f"z (m)\nplane x = {TARGET[0]:.2f} m")
fig.suptitle(f"Fig. 3  Migration movie of the five traces, E_y (one colour scale, |max| = {vm:.2e} V/m, arbitrary "
             "units); dashed: sphere cuts; dotted (bottom right): the ring of the survey line alone", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm3d_fig3_migration_movie.png", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ### Figure 4: the migrated image, three slices through the target
#
# Top: the vertical plane of the survey line (x-z at y = 3.2 m), with a zoom on the target below it
# (dash-dot leader lines; dashed circle = the acceptance radius lambda/4, cross = the image maximum
# in the volume). As in 2-D the circles of the single traces stay visible as "smiles": there are no
# neighbouring traces to cancel them; in this plane the centre circle is reinforced by the two
# cross arms, whose spheres cut it in the same circle. Bottom middle: the plane across the line
# (y-z at x = 12.8 m). Bottom right: the horizontal plane at the target depth (x-y at z = 6.2 m),
# seen from above: one spot, longer across the line than along it.

# %%
fig = plt.figure(figsize=(11.0, 9.6))
ax = fig.add_axes([0.08, 0.50, 0.82, 0.37])           # x-z plane of the line
ins = fig.add_axes([0.07, 0.15, 0.25, 0.26])          # zoom on the target, BELOW the main panel
ayz = fig.add_axes([0.41, 0.15, 0.21, 0.26])          # y-z plane through the target
axy = fig.add_axes([0.70, 0.15, 0.27, 0.26])          # x-y plane through the target
vm = VOL_FOCUS_VAL
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
im = ax.imshow(plane.T, extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper", aspect="auto")
sphere_cuts(ax, 1, 0.0, (0, 2))
ax.plot(MIDPOINTS[LINE, 0], MIDPOINTS[LINE, 2], "D", color=C_3, ms=6, label="injection points in this plane")
ax.plot(TARGET[0], TARGET[2], "o", ms=9, mfc="none", mec="k", label="true target")
ax.plot(VOL_FOCUS[0], VOL_FOCUS[2], "x", ms=8, color="k", label="image maximum in the volume (checked)")
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -0.06)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Fig. 4  3-D post-stack RTM image of the five traces (E_y at step nt, arbitrary units; colour scale "
             f"= max outside the station balls), plane y = {TARGET[1]:.2f} m;\ndashed: where the five spheres "
             f"|x - M_i| = |M_i - q| cut this plane;\nimage maximum in the volume at ({VOL_FOCUS[0]:.2f}, "
             f"{VOL_FOCUS[1]:.2f}, {VOL_FOCUS[2]:.2f}) m ({VOL_FOCUS_ERR:.2f} m from the target), "
             f"focus contrast C_vol = {contrast_vol:.2f}", fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
cb.set_label("E_y (V/m, arbitrary scale)", fontsize=8)
zoom = 12                                             # half-width of the zoom, cells (1.2 m)
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[2] - zoom * DX0, TARGET[2] + zoom * DX0
ins.imshow(plane.T, extent=ext, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
ins.add_patch(matplotlib.patches.Circle((TARGET[0], TARGET[2]), R_TOL, fill=False, ls="--", lw=1.0, ec="k"))
ins.plot(TARGET[0], TARGET[2], "o", ms=7, mfc="none", mec="k")
ins.plot(VOL_FOCUS[0], VOL_FOCUS[2], "x", ms=8, color="k")
ins.set_xlabel(f"x (m)\nzoom +-{zoom * DX0:.1f} m, plane y = {TARGET[1]:.2f} m;\ndashed: acceptance radius "
               f"lambda/4 = {R_TOL:.3f} m", fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):                 # dash-dot leader lines that never cross
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
ext_yz = [-DX0 / 2, (NY0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ayz.imshow(IMAGE[IX, :, :].T, extent=ext_yz, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="upper")
sphere_cuts(ayz, 0, 0.0, (1, 2))
ayz.add_patch(matplotlib.patches.Circle((MIDPOINTS[0, 1], MIDPOINTS[0, 2]), RING_RADIUS, fill=False,
                                        ls=":", lw=1.0, ec="k"))
ayz.plot(MIDPOINTS[CROSS, 1], MIDPOINTS[CROSS, 2], "D", color=C_3, ms=5)
ayz.plot(TARGET[1], TARGET[2], "o", ms=7, mfc="none", mec="k")
ayz.plot(VOL_FOCUS[1], VOL_FOCUS[2], "x", ms=8, color="k")
ayz.set_xlim(ext_yz[0], ext_yz[1])
ayz.set_ylim(ext_yz[2], ext_yz[3])
ayz.set_xlabel(f"y (m), across the line\nplane x = {TARGET[0]:.2f} m; dashed: sphere cuts;\n"
               "dotted: the ring of the survey line alone", fontsize=8)
ayz.set_ylabel("z (m)", fontsize=8)
ayz.tick_params(labelsize=7)
ayz.grid(False)
ext_xy = [-DX0 / 2, (NX0 - 0.5) * DX0, -DX0 / 2, (NY0 - 0.5) * DX0]
axy.imshow(IMAGE[:, :, IZ].T, extent=ext_xy, cmap="RdBu_r", vmin=-vm, vmax=vm, origin="lower")
axy.plot(TARGET[0], TARGET[1], "o", ms=7, mfc="none", mec="k")
axy.plot(VOL_FOCUS[0], VOL_FOCUS[1], "x", ms=8, color="k")
axy.set_xlim(TARGET[0] - 3.2, TARGET[0] + 3.2)        # same width as the model in y: equal scales
axy.set_ylim(ext_xy[2], ext_xy[3])
axy.set_aspect("equal")
axy.set_xlabel(f"x (m), along the line\nplane z = {TARGET[2]:.2f} m (target depth), +-3.2 m in x;\n"
               "x: image maximum in the volume (seen from above)", fontsize=8)
axy.set_ylabel("y (m)", fontsize=8)
axy.tick_params(labelsize=7)
axy.grid(False)
fig.savefig(OUT / "psrtm3d_fig4_image_slices.png")
plt.close(fig)

# %% [markdown]
# ### Figure 5: profiles through the target
#
# The image along the three axes through the target node, divided by its maximum outside the
# station balls; the grey band is +-lambda/4 around the target. Depth (left): a short even wavelet
# (period about 0.53 m in the image, section 3) centred on the target. Along the line (middle): a narrow
# focus, its width set by the line arms. Across the line (right): the straight profile at the target
# depth (blue), and the image followed ALONG the ring of the survey line (largest |E_y| within
# +-lambda/4 of the ring's depth at each y), once for the five traces (green) and once for twin (ii)
# without the cross arms (grey, divided by its own maximum). Without the cross arms the ring stays
# high across the whole model; with them it falls off on both sides of the target.

# %%
def ring_envelope(img):
    """Largest |img| near the survey line's ring, at each y of the plane x = x_q, / max |img|."""
    env = []
    for j in range(NY0):
        zr = MIDPOINTS[0, 2] + np.sqrt(RING_RADIUS ** 2 - (YN[j] - TARGET[1]) ** 2)
        env.append(np.abs(img[IX, j, np.abs(ZN - zr) <= R_TOL]).max())
    return np.array(env) / np.abs(np.where(STATION_BALLS, 0.0, img)).max()


fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(14.0, 3.8))
a1.axvspan(TARGET[2] - R_TOL, TARGET[2] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a1.plot(ZN, IMAGE[IX, IY, :] / vm, color=C_NUM)
a1.axvline(TARGET[2], color="k", lw=0.8, ls="--")
a1.set_xlabel("depth z (m)")
a1.set_ylabel("E_y / max |E_y|")
a1.set_title(f"depth profile at x = {TARGET[0]:.2f} m, y = {TARGET[1]:.2f} m")
a2.axvspan(TARGET[0] - R_TOL, TARGET[0] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a2.plot(XN, IMAGE[:, IY, IZ] / vm, color=C_NUM)
a2.axvline(TARGET[0], color="k", lw=0.8, ls="--")
a2.set_xlabel("x (m), along the line")
a2.set_title(f"profile along the line at y = {TARGET[1]:.2f} m, z = {TARGET[2]:.2f} m")
a3.axvspan(TARGET[1] - R_TOL, TARGET[1] + R_TOL, color=C_ERR, alpha=0.12, lw=0)
a3.plot(YN, IMAGE[IX, :, IZ] / vm, color=C_NUM, label=f"straight profile at z = {TARGET[2]:.2f} m")
a3.plot(YN, ring_envelope(IMAGE), color=C_3, lw=2, label="along the ring, five traces")
a3.plot(YN, ring_envelope(TWIN_LINE), color=C_ERR, lw=1.5, label="along the ring, no cross arms (twin ii)")
a3.axvline(TARGET[1], color="k", lw=0.8, ls="--")
a3.set_xlabel("y (m), across the line")
a3.set_title(f"across the line at x = {TARGET[0]:.2f} m")
a3.legend(fontsize=7, loc="lower center")
fig.suptitle("Fig. 5  Image profiles through the target; grey band: +-lambda/4; dashed: the target")
fig.tight_layout()
fig.savefig(OUT / "psrtm3d_fig5_profiles.png")
plt.close(fig)

# %% [markdown]
# ### Figure 6: what each part of the cross does
#
# The plane across the line (x = 12.8 m, top) and the horizontal plane at the target depth
# (z = 6.2 m, bottom) for three images: the centre trace alone (twin i), the three stations of the
# survey line (twin ii), and all five. Each image on its own colour scale (its maximum outside the
# station balls). One trace: a sphere. Three traces on a line: a ring around the line, as bright to
# the side as at the target. Five traces in a cross: the ring breaks up and one spot remains at the
# target.

# %%
fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.4), gridspec_kw={"height_ratios": [1.6, 1.0]})
for c, (img, ttl) in enumerate(((TWIN_CENTRE, "twin (i): centre trace alone"),
                                (TWIN_LINE, "twin (ii): C, X-, X+ (no cross arms)"),
                                (IMAGE, "all five traces (the cross)"))):
    v = np.abs(np.where(STATION_BALLS, 0.0, img)).max()
    top, bot = axs[0, c], axs[1, c]
    top.imshow(img[IX, :, :].T, extent=ext_yz, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper", aspect="auto")
    top.plot(TARGET[1], TARGET[2], "o", ms=8, mfc="none", mec="k")
    top.set_title(f"{ttl}\nC_vol = {contrast_volume(img):.2f}; plane x = {TARGET[0]:.2f} m", fontsize=9)
    top.set_xlabel("y (m)")
    top.set_ylim(TARGET[2] + 2.0, TARGET[2] - 4.0)
    bot.imshow(img[:, :, IZ].T, extent=ext_xy, cmap="RdBu_r", vmin=-v, vmax=v, origin="lower")
    bot.plot(TARGET[0], TARGET[1], "o", ms=8, mfc="none", mec="k")
    bot.set_xlim(TARGET[0] - 3.2, TARGET[0] + 3.2)
    bot.set_aspect("equal")
    bot.set_xlabel(f"x (m); plane z = {TARGET[2]:.2f} m")
    for a in (top, bot):
        a.grid(False)
axs[0, 0].set_ylabel("z (m)")
axs[1, 0].set_ylabel("y (m)")
fig.suptitle("Fig. 6  Sphere, ring, point: the image of one trace, of three traces on a line, and of the cross",
             y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm3d_fig6_cross_arms.png", bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## 8. What if you forget the time-zero correction? (red twin iii)
#
# We migrate the UNcorrected traces (the scattered field as recorded, pulse peak 15 ns late) and
# look at two frames of the same run:
#
# * **step nt** (what you would call "the image"): the record now ends 15 ns "too late", so the
#   backward wave runs 15 ns too long, passes the focus and keeps going: at half speed that is
#   (v/2) x 15.07 ns = 1.13 m. The spheres no longer meet at the target; the image is smeared.
#   Check, in the plane of the line as in the earlier three-station version of this tutorial: the
#   maximum lies more than lambda/4 from the target. (That version predicted "about 1 m too deep",
#   as in 2-D; with only three traces on a line the maximum went 5.1 m along the line and 1.1 m
#   SHALLOWER instead, because the over-run spheres no longer met anywhere and the strongest
#   leftover was elsewhere. So the check asks only for the distance, not the direction.)
# * **step nt - n0**: stopping n0 steps early is exactly the same as shifting the data n0 samples
#   earlier (the equations are linear and start from rest, so a delayed input gives the same
#   output, delayed). This frame must equal the image of section 6 to round-off. This also confirms
#   that the library does no time-zero correction of its own.

# %%
RAW = migrate(SC, [NT - N0, NT])
focus_raw, err_raw, _ = focus_in_line_plane(RAW[1])
print(f"uncorrected data, frame at step nt: maximum in the plane of the line at ({focus_raw[0]:.2f}, "
      f"{focus_raw[2]:.2f}) m (x, z), {err_raw:.2f} m from the target, {focus_raw[2] - TARGET[2]:+.2f} m in depth")
err_raw_vol, cv_raw = describe("twin (iii) no time-zero correction", RAW[1])
check("time_zero_matters_in_line_plane", err_raw > R_TOL,
      f"without time-zero correction the image maximum in the plane y = {TARGET[1]:.2f} m is {err_raw:.2f} m "
      f"from the target ({focus_raw[2] - TARGET[2]:+.2f} m in depth) > lambda/4 = {R_TOL:.3f} m")
equiv = np.abs(RAW[0] - IMAGE).max() / np.abs(IMAGE).max()
check("time_zero_equivalence", equiv <= 1e-12,
      f"max |frame(nt - n0, raw data) - image(corrected data)| / max |image| = {equiv:.2e} <= 1e-12")

fig, axs = plt.subplots(2, 2, figsize=(13.0, 7.6), gridspec_kw={"width_ratios": [2.6, 1.0]})
for row, (img, ttl, fp) in enumerate(((IMAGE, "with time-zero correction (section 6)", FOCUS),
                                      (RAW[1], "WITHOUT time-zero correction, frame at step nt", focus_raw))):
    v = np.abs(np.where(STATION_BALLS, 0.0, img)).max()
    a, b = axs[row]
    a.imshow(img[:, IY, :].T, extent=ext, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper", aspect="auto")
    a.plot(TARGET[0], TARGET[2], "o", ms=8, mfc="none", mec="k")
    a.plot(fp[0], fp[2], "x", ms=8, color="k")
    a.plot(MIDPOINTS[LINE, 0], MIDPOINTS[LINE, 2], "D", color=C_3, ms=4)
    a.set_title(f"{ttl}, plane y = {TARGET[1]:.2f} m\nmaximum in this plane (x) at ({fp[0]:.2f}, {fp[1]:.2f}, "
                f"{fp[2]:.2f}) m; circle: true target")
    a.set_xlabel("x (m)")
    a.set_ylabel("z (m)")
    a.grid(False)
    b.imshow(img[IX, :, :].T, extent=ext_yz, cmap="RdBu_r", vmin=-v, vmax=v, origin="upper", aspect="auto")
    b.plot(TARGET[1], TARGET[2], "o", ms=8, mfc="none", mec="k")
    b.set_xlim(ext_yz[0], ext_yz[1])
    b.set_ylim(ext_yz[2], ext_yz[3])
    b.set_title(f"plane x = {TARGET[0]:.2f} m")
    b.set_xlabel("y (m)")
    b.grid(False)
fig.suptitle("Fig. 7  Time zero matters (each row on its own colour scale)", y=1.0)
fig.tight_layout()
fig.savefig(OUT / "psrtm3d_fig7_time_zero.png", bbox_inches="tight")
plt.close(fig)
del RAW
gc.collect()

# %% [markdown]
# ## 8a. What if you do not remove the direct wave? (red twin iv)
#
# Section 4 subtracted the background run from the target run, which removes the direct wave
# S_i -> R_i, about 10^5 times stronger than the echo. Here we migrate the target-run traces as
# recorded (time-zero corrected, direct wave still in them) with exactly the same steps. The direct
# wave arrives at almost zero time, so the migration images it next to the antennas, about 10^5
# times stronger than the echo of the target. The acceptance of section 7 (volume position within
# lambda/4 AND C_vol above its threshold) must FAIL for this image, even with the station balls
# left out.

# %%
DATA_TG = np.zeros_like(TG)                       # target-run traces, time-zero corrected, direct wave kept
DATA_TG[:, :NT - N0] = TG[:, N0:]
NO_BG = migrate(DATA_TG, [NT])[0]
err_nobg, cv_nobg = describe("twin (iv) no background subtraction", NO_BG)
check("red_twin_no_background_subtraction", not (err_nobg <= R_TOL and cv_nobg >= THR_CONTRAST),
      f"direct wave not removed: volume max {err_nobg:.2f} m from the target, C_vol = {cv_nobg:.3g} -> the "
      f"acceptance (<= {R_TOL:.3f} m AND C_vol >= {THR_CONTRAST:.3f}) fails, as it must")
del NO_BG
gc.collect()

# %% [markdown]
# ## 8b. The absorbing layer of the migration: type 3 is used, and it does not change the image
#
# `poststack_rtm` has an optional argument `cpml_variant` that overrides the CPML storage generation
# for one migration; by default (None) it uses the generation that belongs to the engine's pde_type,
# here 'type3' (section 1). We migrate the same corrected section twice more:
#
# * with `cpml_variant='type3'` named explicitly: the frames must be **bit-identical** to the default
#   run (difference exactly 0), which shows that the default really is type 3;
# * with `cpml_variant='type0'`, the reference generation (memory variables on the whole grid, two
#   time slots): the same physics stored differently, so the image must agree to round-off. Our
#   threshold, 1e-10 of the image maximum, is far above float64 round-off (about 1e-15 per step)
#   and far below anything visible.

# %%
F_T3 = migrate(DATA_ZO, MOVIE_STEPS + [NT], cpml_variant="type3")
d_t3 = np.abs(F_T3 - FRAMES).max() / np.abs(FRAMES).max()
del F_T3
F_T0 = migrate(DATA_ZO, MOVIE_STEPS + [NT], cpml_variant="type0")
d_t0 = np.abs(F_T0 - FRAMES).max() / np.abs(FRAMES).max()
del F_T0
gc.collect()
check("cpml_type3_default", d_t3 == 0.0,
      f"frames with cpml_variant='type3' vs the default run: max |difference| / max |frame| = {d_t3:.1e} (== 0)")
check("cpml_type0_same_physics", d_t0 <= 1e-10,
      f"frames with cpml_variant='type0' (reference generation) vs the default (type 3): max |difference| / "
      f"max |frame| = {d_t0:.2e} <= 1e-10")

np.savez(OUT / "psrtm3d.npz", t=t, background=BG, target=TG, scattered=SC, data_zero_offset=DATA_ZO,
         image_xz=IMAGE[:, IY, :], image_yz=IMAGE[IX, :, :], image_xy=IMAGE[:, :, IZ], x=XN, y=YN, z=ZN,
         station_names=np.array(STATION_NAMES), midpoints_m=MIDPOINTS, target_m=TARGET,
         time_zero_shift_samples=N0, rho=RHO, c_pred=C_PRED, contrast_threshold=THR_CONTRAST,
         contrast_volume=contrast_vol, single_trace_images_yz=SINGLE[:, IX, :, :])

# %% [markdown]
# ## 9. Summary
#
# * Five scattered traces (target run minus background run, the direct wave removed exactly; the
#   echo is only 6e-6 to 1e-5 of the direct wave in 3-D) from five stations laid out as a cross were
#   treated as a zero-offset section at the source-receiver midpoints (the zero-offset approximation
#   costs at most 56 ps). After a time-zero correction of 101 samples (15.12 ns) they were migrated
#   with `MaxwellDevito(pde_type='cpml').poststack_rtm`, which halves the speed itself (eps x 4) and
#   returns the image as the frame at step nt.
# * **Each station's share, measured.** Migrating every trace alone gave rho = 0.62 for the line
#   arms and 0.53 for the cross arms. The r^-3 rule of section 1 predicted 0.50 and, with the dipole
#   pattern, 0.51. The line arms show that the amplitude actually decays about as r^-2.0
#   (0.62 = (5.6/7.06)^2.0); the cross arms fit r^-2 times the dipole-pattern loss of about 0.66.
#   (Correction by the architect, GH_architect, 2026-10-19: the r^-3 shape was refuted by these
#   constants; the gate uses the measured rho, so the design is unaffected.) With the measured rho the
#   predicted focus contrast is C_pred = 1.47, and the contrast threshold was fixed at 1.235 before
#   the five-trace image was computed. The five-trace image equals the sum of the five single-trace images to 1.6e-15.
# * **The image maximum is on the target node** (12.80, 3.20, 6.20) m, both in the whole volume and
#   in the plane of the survey line. The focus contrast is C_vol = 1.30: the focus is 1.3 times
#   stronger than anything else farther than one wavelength away (we predicted 1.4 to 1.5). The
#   strongest value elsewhere lies 43 degrees off the vertical on the circle where the centre and
#   cross-arm spheres meet in the plane of the survey line, 2.55 times the centre trace's value at
#   the target: the uniform 2.054 of that ring times an angular gain of 1.24, because the spheres
#   are brighter there than straight below (section 7). With that, the expected contrast lies
#   between 1.09 and 1.47 (architect's correction, same date); the threshold
#   1.235, registered before the run and not moved, lies inside this interval, so the check is a
#   regression pin, and the focusing evidence is twins (i) and (ii). In depth the focus is an even
#   wavelet centred on the
#   target (+1.00 at 6.20 m, -0.83 at 6.00 m), as predicted from the extra time derivative of the
#   re-radiation.
# * **Sphere, ring, point (Fig. 6).** The centre trace alone images a sphere (C_vol = 0.74, its
#   largest value 4 m away from the target); the three stations of the survey line image a ring
#   around the line (C_vol = 1.06; 1.5 m to the side on the ring it keeps 0.94 of its maximum); the
#   two cross arms break the ring (0.58 there) and leave one spot at the target, stretched across
#   the line because the cross arms see the target only 23 degrees off the vertical.
# * **How robust is the contrast?** C_vol = 1.30 clears its threshold 1.235 by 5 %. Measured by
#   the developer of this file on 2026-10-19 by changing it (not computed here), moving whole
#   stations (source and receiver together, so the injection points stay on nodes) keeps every check
#   green: the centre station +1 cell in x: C_vol +11 %; the line arm X+ +1 cell in x: -1 %; all five
#   stations +1 cell deeper: +1 %; the centre station alone +1 cell deeper: +1 %; the image maximum
#   stayed on the target node every time. Injection points half way between two nodes are a
#   different matter: moving all five 0.05 m deeper dropped C_vol by 17 %, to 1.07 -- about the level
#   of the unfocused twin (ii) -- and moved the maximum 0.2 m up to the negative lobe, while moving
#   them a full cell (0.1 m, onto the next node) left C_vol at exactly 1.30. At the target node the
#   image fell to (1 + 0.408)/2 = 0.704 of its value (0.408 is the image one cell above the peak),
#   as section 3 explains. That is why `migrate` refuses injection points off the nodes (the check
#   `off_node_injection_is_refused` shows it firing). If the contrast check turns red while twins (i)
#   and (ii) stay <= 1.15, keep the threshold, measure again and report it.
# * Forgetting the time-zero correction moves the maximum 0.95 m from the target, 0.90 m too deep,
#   close to the 1.13 m over-run predicted from the 15 ns delay (and to the 0.9 m measured in 2-D).
#   Forgetting the background subtraction is much worse: the direct wave is imaged next to the
#   antennas, and the largest value lies 8 m from the target.
# * The migration runs on the cheapest absorbing layer, type 3 (one time slot for E and H): the
#   image is bit-identical when 'type3' is named explicitly and agrees with the reference
#   generation 'type0' to 2e-15.
#
# **Try it yourself:** remove the two cross arms from `STATION_CELLS` (and from `CROSS`) and watch the
# ring come back; move the cross arms closer to the centre (iy = 20 and 44) and compare the measured
# rho_Y with the (r_C/r)^3 rule; or set `velocity_scale=1.1` in `poststack_rtm` (a 10 % too fast
# migration speed) and see where the focus goes.
#
# **Next:** the reconstruction tutorials (`packages/geohawk-maxwell/tutorials/maxwell/boundary_reconstruction_tm.py` (not in this release),
# `checkpoint_reconstruction_tm.py` (not in this release), `hybrid_reconstruction_tm.py` (not in this release)) show how the source wavefield is
# rebuilt backwards in time, the step that PRE-stack reverse-time migration and full-waveform
# inversion need.

# %%
wall = time.time() - T_START_WALL
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"Runtime: {wall:.0f} s wall on {GPU_NAME or 'the CPU (not a timed configuration for this 3-D tutorial)'}; "
      f"host {socket.gethostname()}, device: {DEVITO_ACTUAL}; peak host memory of this process {peak_gb:.2f} GB")
n_fail = sum(not ok for _, ok, _ in CHECKS)
print(f"{len(CHECKS)} checks, {n_fail} FAIL")
print(f"figures and data written to {OUT.relative_to(REPO) if REPO is not None else OUT}")
