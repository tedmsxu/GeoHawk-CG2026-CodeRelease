# %% [markdown]
# # Elastic forward modelling in 2-D: one point target, three shots, five traces
#
# Runtime (CPU, measured): 288 s wall, linan-Precision-7670, 24 threads, 92ce332, 2026-10-20
#
# (Whole script on the CPU through `python`, all 24 hardware threads (OMP_NUM_THREADS=24), library
# at 92ce332, on an otherwise idle machine, with a COLD Devito compile cache (an empty cache folder,
# so every operator was compiled: 10 s of compiler CPU time). 2213 s of CPU time over the threads;
# 0.61 GB peak memory. The grid-refinement study of section 8 takes most of the time.)
#
# **Where this tutorial sits.** It is the first tutorial of the isotropic elastic engine
# (`ElasticDevito`: particle velocity and stress on a staggered grid, first order in time). You
# build a 1024 m x 500 m section of sediment with ONE small stiff and dense target in the middle,
# fire three explosive shots (left, centre, right) one after the other, and record each shot at
# one receiver 32 m below its source, and the centre shot also at the two other receivers: five
# traces of the vertical particle velocity. Then you check them:
#
# 1. the direct wave against the exact field of an explosive line source in a homogeneous solid
#    (a 2-D elastic Green's function you can write on paper), sample by sample, in absolute units;
# 2. the weak echoes of the point target (target run minus background run) against the arrival
#    times predicted by straight rays: a **P echo** (P down, P up) and a **converted S echo**
#    (P down, S up) on the two traces where the target sends S strongly.
#
# The point is not only to make pictures. A simulation is only useful if you know *how wrong* it
# is, so this file measures the error and states the threshold it accepts, with the reason for
# that threshold, before calling a check "OK".
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-elastic/tutorials/elastic_iso/forward.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers; you do not
# need the `jupytext` package). Everything it writes goes to `tutorials/_out/elastic_iso/`. It
# uses a GPU if a usable one is found, otherwise the CPU (section 2).
#
# **What you should know first:** P and S waves at undergraduate level (Hooke's law, Newton's law
# for a small volume of rock), the idea of a finite difference, and the Fourier transform. The
# acoustic tutorial `packages/geohawk-acoustic/tutorials/acoustic/forward.py` does the same experiment for a fluid, and the
# Maxwell tutorial `packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py` for radar waves; reading them is not needed, but
# the files are built the same way so that you can compare them.

# %% [markdown]
# ## 1. The physics: P and S waves in 2-D
#
# The engine solves the **velocity-stress** equations of an isotropic elastic solid: Newton's law
# for the particle velocity v = (vx, vy, vz) (m/s) and Hooke's law, written as a rate, for the
# stress tensor tau (Pa):
#
#     rho dv_i/dt    = sum_j d tau_ij / dx_j                                  (force balance)
#     d tau_ij / dt  = lambda (div v) delta_ij + mu (dv_i/dx_j + dv_j/dx_i)    (Hooke's law)
#
# rho is the density (kg/m^3), mu = rho vs^2 the shear modulus and lambda = rho (vp^2 - 2 vs^2)
# the other Lame parameter (Pa). You give the model as vp, vs and rho, as they come from well logs;
# the engine computes lambda and mu from them. Two kinds of wave travel in such a solid:
#
# * **P waves** (compressional): the particles move ALONG the direction of travel, the volume
#   changes (div v is not zero), speed vp;
# * **S waves** (shear): the particles move ACROSS the direction of travel, the volume does not
#   change, speed vs < vp.
#
# We use a **2-D model**: nothing changes along the horizontal axis y (into the page). The grid has
# length 1 along y and the engine solves the equations in the x-z plane. Then the nine fields split
# into two groups that never talk to each other: **P-SV** (vx, vz, txx, tzz, txz: P waves and S
# waves polarised in the x-z plane) and **SH** (vy, txy, tyz: S waves polarised along y). Our
# source excites only P-SV; vy stays zero.
#
# **The source: an explosion along a line.** The engine offers two kinds of point source: a
# *moment-rate* source (component 'p', an "explosion": it pushes the rock outwards equally in all
# directions) and a *body force* (components 'fx', 'fy', 'fz': it pushes the rock in one
# direction). **We use the explosion 'p'.** Why: in a homogeneous solid an explosion radiates
# ONLY P waves, while a force radiates P and S together. So with 'p' the direct wave is a pure P
# wave with a simple exact solution (section 5), and **every S wave in our records must have been
# made by the target**, by converting part of the incident P wave into S. That conversion is the
# "S signature" of the target. Because nothing changes along y, the source is an infinitely long
# line of identical explosions along y (think of a long line of explosive cord).
#
# **How the library feeds the source (read from its code, `elastic_iso/forward_propagators.py`
# and `elastic_iso/forward_utils.py`):**
#
# * The engine SUBTRACTS `dt w[n] / (dx dy dz)` from each of the three normal stresses txx, tyy,
#   tzz in the update that makes the stresses at time (n+1) dt, w being the waveform you pass.
#   Subtracting is the sign of an explosion: a sudden negative (compressive) stress in the source
#   cell pushes the rock outwards. Physically w is the **moment rate** dM/dt of the explosion, in
#   N m/s; dividing by the cell volume makes it a density per unit volume (one cell is the grid's
#   version of the delta function). In 2-D, one cell is dx by dz in the plane and dy thick, so the
#   line source has the moment rate **s(t) = w(t) / dy per metre of line**. We set **dy = 1 m**,
#   so s = w (unit N/s).
# * **Timing (staggered in time).** Velocities and stresses are not stored at the same times: the
#   leapfrog scheme updates the velocities at the half steps (n + 1/2) dt from the stresses at n dt,
#   then the stresses at (n + 1) dt from those new velocities. Two consequences, worked out from
#   the update equations:
#   1. the source row n is added between the stress levels n and n+1, i.e. it acts at the middle
#      of that step, at (n + 1/2) dt: half a step LATE;
#   2. the engine records a velocity receiver while it computes the new velocities, so row n of a
#      velocity trace is v at (n + 1/2) dt: half a step late as well. (The engine does NOT shift
#      the trace afterwards, unlike the acoustic engine.)
#
#   The two half steps cancel: a source that acts dt/2 late, seen dt/2 late, looks like a source
#   on time, seen on time. So **row n of a velocity trace is the velocity at t = n dt for a source
#   whose row n acts at t = n dt**: we compare with theory without any time shift. Section 6
#   checks this by trying the two half-step alternatives as well. (Stress traces are different:
#   row n is the stress at (n + 1) dt, so they carry half a step of delay; we do not record stress
#   here.)
# * **Grid**: the normal stresses (and the explosion) live on the grid nodes; vx is shifted half a
#   cell along x and vz half a cell along z (a "staggered grid": every derivative in the equations
#   then lands exactly where it is needed). A receiver placed on a node reads vz by linear
#   interpolation between the two vz points above and below it. That is a small error that
#   shrinks like dx^2, and it is part of the measured error below.
#
# **The receiver: vertical particle velocity vz.** This is what a vertical geophone measures.
# Directly below an explosion the P wave moves the rock straight down, so vz sees the direct wave
# fully. An S wave moves the rock across its path: a converted S wave coming up steeply moves the
# rock mostly sideways, one coming up at an angle moves it partly up and down, so vz also sees
# it (a pressure sensor would not: an S wave does not change the volume). Section 7 uses this.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where the simulation runs.
#
# **CPU or GPU?** GeoHawk does not run the time loop in Python. A compiler layer called Devito
# writes the update equation of section 1 as C code, compiles it and runs it, either on the
# CPU's cores (OpenMP) or on an NVIDIA graphics card (GPU, OpenACC). A GPU has thousands of small
# arithmetic units and is fast when the same update is repeated on every grid cell, which is
# exactly what a finite-difference time step is. The physics, the grid, the time step and the
# checks are the same on both; only the hardware that does the arithmetic changes, so the
# results agree up to round-off (tiny differences in the last digits, because the sums are done
# in a different order).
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
import matplotlib.ticker                            # noqa: E402
import matplotlib.patches                           # noqa: E402
from scipy.special import hankel2                   # noqa: E402  (Hankel functions, analytic only)

import GeoHawk                                      # noqa: E402  (its __path__ shows where GeoHawk is read from)
# The one public import of the isotropic elastic engine: the engine class, the material container
# (vp, vs, rho), the grid, the absorbing layer, the acquisition (sources/receivers), snapshot
# settings and the result.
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
# ## 3. The model and the acquisition
#
# * Grid: 256 x 125 cells in (x, z), dx = dz = 4 m, so the model is 1024 m wide and 500 m deep.
#   x is horizontal, z points down, z = 0 is the top of the model. Absorbing layers (CPML, a
#   layer that swallows outgoing waves without reflecting them) of 20 cells (80 m) are added
#   *outside* the model on all four sides by the engine, so the top is not a free surface.
# * Background: a sediment with vp = 2000 m/s, vs = 1150 m/s, rho = 2000 kg/m^3.
# * Wavelet: Ricker, peak frequency f0 = 20 Hz, peak at t = 1.5/f0 = 75 ms. At f0 the P wavelength
#   is 2000/20 = 100 m = 25 cells and the S wavelength 1150/20 = 57.5 m = **14.4 cells**. The S
#   wave is the shorter one, so it sets the grid: we chose dx = 4 m for about 15 cells per S
#   wavelength (57.5 m / 4 m = 14.4, the nearest whole-metre spacing), the same resolution as the
#   Maxwell and acoustic tutorials.
# * Target: **one grid node** at cell (128, 62), i.e. x = 512 m, z = 248 m, with vp = 2200 m/s
#   (+10 %), vs = 1380 m/s (+20 %) and rho = 2300 kg/m^3 (+15 %). z = 62 is the exact centre of
#   the 125 rows 0..124; the 256 columns have no single middle node, and we take x = 128, the right
#   one of the two. The target is a point in the x-z section (a thin line along y in the real
#   world), not a disc or a cylinder.
# * Three explosive sources, left / centre / right, at 1/6, 1/2 and 5/6 of the width: x = 43,
#   128, 213 cells (42.67 and 213.33 rounded), i.e. 172, 512, 852 m, all at z = 2 cells (8 m),
#   fired one at a time. The centre source S1 is directly above the target.
# * **One receiver per shot**, 8 cells (32 m) directly below its source, recording vz: shot k is
#   recorded at receiver k. R1 lies on the straight path between S1 and the target: the wave from
#   S1 passes R1 on its way down, and the echo passes it again on its way up.
# * **Plus two cross traces:** the centre shot S1 is ALSO recorded at R0 and R2 (the same
#   receivers, nothing new is placed). So 3 + 2 = **5 traces**. Why section 7 needs them: seen
#   from the target, a side receiver R0 lies almost straight back along the ray from its own
#   source S0 (the scattering angle is 176 degrees), and in that direction the target sends almost
#   no converted S wave. From S1, the target sees R0 and R2 at a scattering angle of 121.5
#   degrees, where the converted S wave is strong.
# * Numerics: 8th-order accurate space differences (space_order = 8), the time step half of the
#   largest stable one.
#
# All positions are given in metres below; the cell numbers only explain where they come from.

# %%
DX0 = 4.0                        # tutorial grid spacing dx = dz, m (14.4 cells per S wavelength at f0)
NX0, NZ0 = 256, 125              # tutorial grid size in cells (x, z): 1024 m x 500 m
DY = 1.0                         # spacing of the invariant axis, m (=1 so that waveform = line-source strength)
VP_BG, VS_BG, RHO_BG = 2000.0, 1150.0, 2000.0     # background P speed, S speed (m/s), density (kg/m^3)
VP_TG, VS_TG, RHO_TG = 2200.0, 1380.0, 2300.0     # the one target node: +10 %, +20 %, +15 %
TARGET_CELL = (128, 62)          # the one target node: z = 62 is the exact centre of 0..124;
                                 # x = 128 is the right one of the two central nodes 127, 128
TARGET = np.array([TARGET_CELL[0] * DX0, TARGET_CELL[1] * DX0])   # (x, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 2 cells = 8 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 10 cells = 40 m: 8 cells (32 m) below each source
STATION_X_CELLS = (43, 128, 213) # 1/6, 1/2, 5/6 of the width (42.67 -> 43, 128, 213.33 -> 213)
SOURCES = np.array([[ix * DX0, SOURCE_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])      # m
RECEIVERS = np.array([[ix * DX0, RECEIVER_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])  # m
# shot k is recorded by receiver k (the one right below it); shot 1 also by R0 and R2 (cross traces)
F0 = 20.0                        # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 80.0             # absorbing layer thickness, m (20 cells on the tutorial grid)
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT = 0.5                    # dt = 0.5 x the largest stable time step


def dist(p, q):
    """Distance in metres between two (x, z) points."""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def t_direct(k):
    """Straight-ray travel time (s) of the direct P wave, source k -> receiver k."""
    return dist(SOURCES[k], RECEIVERS[k]) / VP_BG


def t_pp(k):
    """Straight-ray travel time (s) of the P echo: P from source k to the target, P back to receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / VP_BG


def t_ps(k):
    """Straight-ray travel time (s) of the converted echo: P from source k to the target, S back to receiver k."""
    return dist(SOURCES[k], TARGET) / VP_BG + dist(TARGET, RECEIVERS[k]) / VS_BG


# Record length: the latest event we analyse is the converted (P down, S up) echo of the longest
# path. Wavelet peak (1.5/f0) + its travel time + 3/f0 for the wavelet's tail.
T_LATEST = max(t_ps(k) for k in range(3))
T_RECORD = T_PEAK + T_LATEST + 3.0 / F0
print(f"background vp {VP_BG:.0f} m/s, vs {VS_BG:.0f} m/s; wavelength at f0: P {VP_BG / F0:.1f} m = "
      f"{VP_BG / F0 / DX0:.1f} cells, S {VS_BG / F0:.1f} m = {VS_BG / F0 / DX0:.1f} cells")
print(f"latest analysed event (converted echo, longest path) {T_LATEST * 1e3:.2f} ms; record length "
      f"{T_RECORD * 1e3:.2f} ms")
for k in range(3):
    print(f"  shot {k}: source ({SOURCES[k, 0]:.0f}, {SOURCES[k, 1]:.0f}) m -> receiver "
          f"({RECEIVERS[k, 0]:.0f}, {RECEIVERS[k, 1]:.0f}) m: direct P {t_direct(k) * 1e3:6.2f} ms, "
          f"P echo {t_pp(k) * 1e3:6.2f} ms, converted (P->S) echo {t_ps(k) * 1e3:6.2f} ms")


def staggered_weight_sum(order):
    """Sum of |c_k| of the staggered finite-difference first derivative of the given (even) order.

    The weights c_k (k = 1..order/2) of df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx
    follow from matching the Taylor series: sum_k c_k (2k-1)^(2j-1) = 1 for j = 1, 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return float(np.abs(np.linalg.solve(A, rhs)).sum())


def make_setup(refine=1, with_target=False, t_record=None):
    """Build grid, materials and time axis for one model.

    Parameters
    ----------
    refine : int
        Refinement factor m. The cell size is dx = 4 m / m; m = 1 is the tutorial grid. The finer
        grids (m = 2, 3, 4) are used only for the background model, in section 8.
    with_target : bool
        True: put the one-node target at node (128, 62); tutorial grid only.
        False: homogeneous background.
    t_record : float or None
        Record length in s; None = T_RECORD (long enough for every echo).

    Returns
    -------
    dict with 'grid', 'materials', 'dx', 'dt', 'nt', 'pml', 'vp', 'vs', 'rho'.
    """
    dx = DX0 / refine
    nx, nz = NX0 * refine, NZ0 * refine
    shape = (nx, 1, nz)
    # Largest stable time step in 2-D: dt_max = dx / (vp_max sqrt(2)) / S, S being the sum of the
    # magnitudes of the staggered first-derivative weights (S = 1, 7/6, 1.2863 for orders 2, 4, 8).
    # The FASTEST wave (P) sets it. We use half of it for the background vp; the target node
    # (vp = 2200 m/s) then runs at 0.5 x 2200/2000 = 0.55 of its own limit, still stable, and the
    # target and background runs share the same dt.
    dt = COURANT * dx / (VP_BG * np.sqrt(2.0)) / staggered_weight_sum(SPACE_ORDER)
    nt = int(np.ceil((T_RECORD if t_record is None else t_record) / dt)) + 1
    vp, vs, rho = np.full(shape, VP_BG), np.full(shape, VS_BG), np.full(shape, RHO_BG)
    if with_target:
        if refine != 1:
            raise ValueError("the target model is defined on the tutorial grid only (refine=1)")
        i, j = TARGET_CELL
        vp[i, 0, j], vs[i, 0, j], rho[i, 0, j] = VP_TG, VS_TG, RHO_TG   # the ONE target node
    with contextlib.redirect_stdout(io.StringIO()):     # the container prints its shape; hide it
        materials = MaterialGrid(vp=vp, vs=vs, rho=rho, spacing=(dx, DY, dx))
    grid = Grid(shape=shape, spacing=(dx, DY, dx), nt=nt, dt=dt)
    with contextlib.redirect_stdout(io.StringIO()):     # the container prints its settings; hide it
        pml = PMLParams(width=int(round(PML_THICKNESS / dx)), faces=("x-", "x+", "z-", "z+"))
    return {"grid": grid, "materials": materials, "dx": dx, "dt": dt, "nt": nt, "pml": pml,
            "vp": vp, "vs": vs, "rho": rho}


def ricker_source(dt, nt):
    """The source waveform, rows n = 0..nt-1 at t = n*dt: a Ricker wavelet of peak 1 (moment rate
    per metre of line s = w/dy in N/s, because dy = 1 m), peak at 1.5/f0."""
    return create_ricker_wavelet(center_frequency=F0, time_step=dt, num_samples=nt,
                                 dtype=np.float64)


def run_three_shots(setup, snapshot_levels=None, snapshot_shot=1, at_target=False):
    """Fire the three explosive shots one after the other; shot k is recorded at receiver k, and
    the centre shot S1 also at R0 and R2 (the cross traces).

    Parameters
    ----------
    at_target : bool
        Also record (vx, vz) at the target node for every shot (used by the refinement study of
        section 8 to measure the timing error over a long path; only meaningful without target).

    Returns
    -------
    traces : dict {'vx', 'vz'} of ndarrays (3 shots, nt), particle velocity in m/s at the shot's
             receiver; row n is t = n*dt. 'vx_c', 'vz_c' (3 receivers, nt): shot S1 at R0, R1,
             R2 (row 1 equals row 1 of 'vx'/'vz'). With at_target, also 'vx_q', 'vz_q' at the
             target node.
    snaps : dict {'vx', 'vz'} of ndarrays (n_levels, nx, nz), m/s, for shot ``snapshot_shot``,
            interior only, or None.
    """
    dt, nt = setup["dt"], setup["nt"]
    with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
        engine = ElasticDevito(setup["grid"], setup["materials"], space_order=SPACE_ORDER,
                               pml=setup["pml"], dtype="float64")
    w = ricker_source(dt, nt)
    traces = {key: [] for key in (("vx", "vz", "vx_q", "vz_q") if at_target else ("vx", "vz"))}
    cross = {}
    snaps = None
    for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
        src = AcquisitionPhysicalSpace(locations=[[s[0], 0.0, s[1]]],
                                       waveforms={"p": w[:, None]}, dt=dt, nt=nt)
        points = [[r[0], 0.0, r[1]]] + ([[TARGET[0], 0.0, TARGET[1]]] if at_target else [])
        if k == 1:                                   # the centre shot also records R0 and R2
            points += [[RECEIVERS[0, 0], 0.0, RECEIVERS[0, 1]], [RECEIVERS[2, 0], 0.0, RECEIVERS[2, 1]]]
        rec = AcquisitionPhysicalSpace(locations=points,
                                       waveforms={c: np.zeros((nt, len(points))) for c in ("vx", "vz")},
                                       dt=dt, nt=nt)
        kw = {}
        if snapshot_levels is not None and k == snapshot_shot:
            kw["wavefield_extractions"] = [WavefieldParams(
                components=["vx", "vz"], time_snapshot_indexes=list(snapshot_levels),
                spatial_step_interval=(1, 1, 1), storage="memory")]
        with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
            res = engine.forward_propagation(sparse_injections=[src], sparse_extractions=[rec], **kw)
        out = res.sparse_extractions[0].waveforms
        for c in ("vx", "vz"):
            traces[c].append(np.asarray(out[c], dtype=np.float64)[:, 0])
            if at_target:
                traces[c + "_q"].append(np.asarray(out[c], dtype=np.float64)[:, 1])
            if k == 1:                               # R0, R1, R2 for the centre shot
                rec_c = np.asarray(out[c], dtype=np.float64)
                cross[c + "_c"] = np.stack([rec_c[:, -2], rec_c[:, 0], rec_c[:, -1]])
        if kw:
            # snapshots come back on the padded grid; cut the absorbing layer away
            p = setup["pml"].width
            snaps = {}
            for c in ("vx", "vz"):
                raw = np.asarray(res.wavefield_extractions[0][c], dtype=np.float64)
                snaps[c] = raw.reshape(raw.shape[0], raw.shape[1], raw.shape[-1])[:, p:-p, p:-p]
    out_traces = {key: np.stack(v) for key, v in traces.items()}
    out_traces.update(cross)
    return out_traces, snaps


# Check the model and the acquisition before simulating anything.
S1 = make_setup(1, with_target=True)
changed = np.argwhere((S1["vp"][:, 0, :] != VP_BG) | (S1["vs"][:, 0, :] != VS_BG)
                      | (S1["rho"][:, 0, :] != RHO_BG))
below = RECEIVERS - SOURCES                          # receiver position minus its source, m
all_points = np.vstack([SOURCES, RECEIVERS])
n_distinct = len({(round(p[0], 6), round(p[1], 6)) for p in all_points})
check("model_geometry",
      changed.shape[0] == 1 and tuple(changed[0]) == TARGET_CELL and len(SOURCES) == 3
      and len(RECEIVERS) == 3 and np.allclose(below[:, 0], 0.0)
      and np.allclose(below[:, 1], (RECEIVER_DEPTH_CELLS - SOURCE_DEPTH_CELLS) * DX0)
      and np.allclose(SOURCES[1, 0], TARGET[0]) and n_distinct == 6,
      f"non-background nodes={changed.tolist()}, 3 shots x their own receiver + S1 at R0 and R2 = 5 "
      f"traces, each receiver "
      f"{below[0, 1]:.0f} m directly below its source, S1 above the target, distinct positions="
      f"{n_distinct}/6")
print(f"tutorial grid: dt = {S1['dt'] * 1e3:.4f} ms, nt = {S1['nt']}, "
      f"absorbing layer {S1['pml'].width} cells")

# %% [markdown]
# ## 3a. The data containers this tutorial uses
#
# GeoHawk passes the model and the survey around in a few small "containers": Python objects
# that hold numbers with a fixed meaning, layout and unit. Six of them appear in this file. Each
# one is introduced below with what it holds, how it is made, and a printed example taken from
# the model of section 3. Two rules hold for all of them: lengths are in metres, times in
# seconds, and every array is indexed (x, y, z), even in 2-D, where y has length 1.

# %% [markdown]
# ### Grid: the computational grid and the time axis
#
# `Grid(shape=(nx, ny, nz), spacing=(dx, dy, dz), origin=(x0, y0, z0), nt=..., dt=...)` holds the
# number of grid nodes along x, y, z, the node spacing in m, the position of node (0, 0, 0) in m
# (default 0), the number of time steps `nt` and the time step `dt` in s. A 2-D model is a grid
# with ny = 1; dy (here 1 m) is the thickness that turns the source waveform into a line-source
# strength (section 1). You make it yourself (in `make_setup`); the engine makes its own padded
# copy and checks that dt is stable for the fastest speed of the model (vp).
# Station coordinates are absolute: node (i, j, k) sits at origin + (i dx, j dy, k dz), and every
# source and receiver position is given in these same coordinates, `origin` included.

# %%
g = S1["grid"]
print(f"Grid: shape {g.shape} nodes (x, y, z), spacing {g.spacing} m, origin {g.origin} m, "
      f"nt = {g.nt} steps of dt = {g.dt * 1e3:.4f} ms -> {g.nt * g.dt * 1e3:.1f} ms")

# %% [markdown]
# ### MaterialGrid: the ground model
#
# `MaterialGrid(vp=..., vs=..., rho=..., spacing=...)` (the isotropic elastic engine's own
# container) holds the P speed and the S speed in m/s and the density in kg/m^3, each an array of
# shape (nx, ny, nz), one value per grid node. Its spacing must equal the grid's. It refuses an
# unphysical rock (vp^2 < 2 vs^2, which would make lambda negative). It also offers the Lame
# parameters the equations use, `mu` = rho vs^2 and `lam` = rho (vp^2 - 2 vs^2), in Pa. You make
# it yourself (in `make_setup`), here with one node changed for the target.

# %%
mat = S1["materials"]
print(f"MaterialGrid: vp {mat.vp.shape} m/s from {mat.vp.min():.0f} to {mat.vp.max():.0f}; "
      f"vs from {mat.vs.min():.0f} to {mat.vs.max():.0f}; rho from {mat.rho.min():.0f} to "
      f"{mat.rho.max():.0f} kg/m^3; spacing {mat.spacing} m")
i, j = TARGET_CELL
print(f"background: mu = {mat.mu[0, 0, 0]:.4e} Pa, lambda = {mat.lam[0, 0, 0]:.4e} Pa; "
      f"target node: mu = {mat.mu[i, 0, j]:.4e} Pa, lambda = {mat.lam[i, 0, j]:.4e} Pa")
print("node(s) that differ from the background:", changed.tolist(), "(x, z) index")

# %% [markdown]
# ### PMLParams: the absorbing layer, and what "padded" means
#
# `PMLParams(width=..., faces=(...))` says how many cells of absorbing layer (CPML) to put on
# which faces ('x-' is the face at small x, 'z+' the bottom, ...). `R_0` is the reflection the
# layer is designed for at normal incidence (dimensionless) and `power` the grading of its
# damping profile. The engine adds the layer OUTSIDE your model: it makes padded copies of the
# grid and the materials, `width` cells larger on each listed face, and converts the source and
# receiver positions itself, so you always give positions in the coordinates of YOUR model. You
# never see the padded copies, with one exception: snapshots of the whole field
# (WavefieldParams below) come back on the PADDED grid, so `run_three_shots` cuts `width` cells
# off each side to get back to the model.

# %%
pml = S1["pml"]
print(f"PMLParams: width {pml.width} cells = {pml.width * DX0:.0f} m, faces {pml.faces}, "
      f"R_0 = {pml.R_0}, power = {pml.power}")
with contextlib.redirect_stdout(io.StringIO()):          # building the engine runs nothing yet
    _eng = ElasticDevito(S1["grid"], S1["materials"], space_order=SPACE_ORDER, pml=pml,
                         dtype="float64")
print(f"your grid: shape {S1['grid'].shape} nodes; the engine's padded copy: shape {_eng.grid.shape} "
      f"nodes (+{pml.width} on each of the faces {pml.faces})")
del _eng

# %% [markdown]
# ### AcquisitionPhysicalSpace: sources and receivers
#
# One container type is used for both. `locations` is an array (n_points, 3) of positions
# (x, y, z) in m (y = 0 in 2-D); `waveforms` is a dictionary {field component: array (nt,
# n_points)}; `dt`, `nt` must match the grid, and `t0` (default 0 s) is the time of row 0.
# * As a SOURCE it is passed to `forward_propagation(sparse_injections=[...])`; the key of the
#   waveform says which kind of source it is: 'p' = explosion (moment rate, section 1), 'fx', 'fy',
#   'fz' = body force.
# * As a RECEIVER it is passed to `sparse_extractions=[...]` with zero waveforms; the keys say
#   which fields to record (any of vx vy vz txx tyy tzz txy txz tyz), and the engine returns a
#   copy with the recorded fields filled in (velocities in m/s, row n at t = n*dt, section 1). We
#   record vx and vz; the checks use vz.
#
# "Physical space" means positions are given in metres, not as cell indices; a point between the
# points where a field is stored is interpolated (for vz on a node: between the vz points dz/2
# above and below).

# %%
_w = ricker_source(S1["dt"], S1["nt"])
_src = AcquisitionPhysicalSpace(locations=[[SOURCES[1, 0], 0.0, SOURCES[1, 1]]],
                                waveforms={"p": _w[:, None]}, dt=S1["dt"], nt=S1["nt"])
_rec = AcquisitionPhysicalSpace(locations=[[RECEIVERS[1, 0], 0.0, RECEIVERS[1, 1]]],
                                waveforms={c: np.zeros((S1["nt"], 1)) for c in ("vx", "vz")},
                                dt=S1["dt"], nt=S1["nt"])
for label, acq in (("source of shot 1", _src), ("receiver of shot 1", _rec)):
    print(f"{label}: locations {acq.locations.tolist()} m, waveforms "
          f"{ {k: v.shape for k, v in acq.waveforms.items()} } (nt, n_points), dt = {acq.dt * 1e3:.4f} ms, "
          f"nt = {acq.nt}, t0 = {acq.t0} s")

# %% [markdown]
# ### WavefieldParams: snapshots of the whole field
#
# `WavefieldParams(components=[...], time_snapshot_indexes=[...], spatial_step_interval=(1, 1, 1),
# storage="memory")` asks for pictures of whole field components at chosen time steps (step n; the
# indexes must be in increasing order). `spatial_step_interval` keeps every k-th node (1 = all)
# and `storage="memory"` returns the arrays instead of writing files. It is passed to
# `forward_propagation(wavefield_extractions=[...])`; the frames come back on the padded grid
# (see PMLParams), one array (n_snapshots, nx_padded, nz_padded) per component, in m/s.

# %%
_wp = WavefieldParams(components=["vx", "vz"], time_snapshot_indexes=[100, 200],
                      spatial_step_interval=(1, 1, 1), storage="memory")
print(f"WavefieldParams: components {_wp.components}, steps {[int(n) for n in _wp.time_snapshot_indexes]} "
      f"(t = {[round(float(n * S1['dt'] * 1e3), 2) for n in _wp.time_snapshot_indexes]} ms), stride "
      f"{_wp.spatial_step_interval}, storage {_wp.storage!r}; each frame will be "
      f"{(S1['grid'].shape[0] + 2 * pml.width, S1['grid'].shape[2] + 2 * pml.width)} (padded x, z)")

# %% [markdown]
# ### SimulationResult: what a simulation returns
#
# Every simulation verb returns one `SimulationResult`. Each field is filled only if you asked for
# that output, and stays None otherwise. For `forward_propagation` here:
# * `sparse_extractions[i]`: a copy of your i-th receiver container with `waveforms['vx']`,
#   `waveforms['vz']` of shape (nt, n_receivers) filled in, m/s;
# * `wavefield_extractions[i]`: a dictionary {component: array (n_snapshots, nx_padded,
#   nz_padded)}, m/s, for the i-th WavefieldParams;
# * `wall_time`: the run time in s.
# The other fields belong to other verbs (e.g. `image` for imaging, `checkpoints` for
# re-computing the wavefield backwards).

# %%
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])
print("an empty result (nothing requested):", {k: v for k, v in vars(SimulationResult()).items()})

# %% [markdown]
# ### Figure 1: model and acquisition
#
# The target is a single 4 m cell, far too small to see at full scale, so the panel below the
# model zooms on it. Grey lines mark every 5th cell (single cells are too thin to draw at this
# scale; the zoom shows them). The dotted lines are the straight rays source -> target ->
# receiver used for the arrival times; note that R1 lies on the ray from S1 to the target. The
# green dashed lines are the up-going legs of the two cross traces (S1 recorded at R0 and R2). The
# colour is the S speed (the target differs in vp, vs and rho; the zoom prints all three).

# %%
fig = plt.figure(figsize=(11.0, 8.0))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.46])          # main panel: the whole model
ins = fig.add_axes([0.41, 0.09, 0.22, 0.25])         # zoom on the target, BELOW the main panel
vsp = S1["vs"][:, 0, :].T
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(vsp, extent=ext, cmap="Greys", vmin=900, vmax=1500, origin="upper")
ax.plot(SOURCES[:, 0], SOURCES[:, 1], "v", ms=10, color=C_REF, label="explosive sources (fired one at a time)")
ax.plot(RECEIVERS[:, 0], RECEIVERS[:, 1], "^", ms=10, color=C_NUM,
        label="vz receivers (one per shot, 32 m below it)")
ax.plot(*TARGET, "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
    ax.annotate(f"S{k} ({s[0]:.0f}, {s[1]:.0f}) m", s, xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.annotate(f"R{k} ({r[0]:.0f}, {r[1]:.0f}) m", r, xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.plot([s[0], TARGET[0], r[0]], [s[1], TARGET[1], r[1]], lw=0.8, ls=":", color=C_ERR)
for k in (0, 2):                                      # the two cross traces: S1 -> target -> R0 / R2
    ax.plot([TARGET[0], RECEIVERS[k, 0]], [TARGET[1], RECEIVERS[k, 1]], lw=1.0, ls="--", color=C_3,
            label="cross traces: S1 recorded at R0 and R2" if k == 0 else None)
ax.annotate(f"target ({TARGET[0]:.0f}, {TARGET[1]:.0f}) m", TARGET, xytext=(10, -4),
            textcoords="offset points", ha="left", va="top", fontsize=8)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -3.0)
ax.xaxis.tick_top()                                   # x axis on top, as on a depth section
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Sediment, vp = {VP_BG:.0f} m/s, vs = {VS_BG:.0f} m/s, rho = {RHO_BG:.0f} kg/m^3, with one "
             f"target node (vp {VP_TG:.0f}, vs {VS_TG:.0f}, rho {RHO_TG:.0f}); grid {NX0} x {NZ0} cells "
             f"of {DX0:.0f} m\n(colour: vs; grey lines every 5 cells; single cells are shown in the zoom); "
             "dotted: straight rays source -> target -> own receiver; dashed: S1's cross traces", fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
# make the grid visible: thin lines on the cell boundaries (each node sits in the middle of a cell)
ax.grid(False)
for i in range(0, NX0 + 1, 5):                        # every 5th cell boundary (single cells
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)   # are too thin to draw at this scale)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
# scale bars: one P and one S wavelength at the peak frequency
xb0, zb = 0.06 * NX0 * DX0, 0.70 * NZ0 * DX0          # lower left, clear of rays and leader lines
for n, (lam, lab) in enumerate(((VP_BG / F0, "P"), (VS_BG / F0, "S"))):
    zz = zb + n * 9 * DX0
    ax.plot([xb0, xb0 + lam], [zz, zz], color="k", lw=3, solid_capstyle="butt", zorder=3)
    ax.text(xb0 + lam + 2 * DX0, zz, f"one {lab} wavelength at {F0:.0f} Hz: {lam:.1f} m = {lam / DX0:.1f} cells",
            ha="left", va="center", fontsize=8, zorder=3, bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.5))
zoom = 3                                              # half-width of the zoom, in cells
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(vsp, extent=ext, cmap="Greys", vmin=900, vmax=1500, origin="upper")
ins.set_xlim(x0, x1)
ins.set_ylim(z1, z0)
xs = np.arange(TARGET_CELL[0] - zoom, TARGET_CELL[0] + zoom + 1) * DX0
zs = np.arange(TARGET_CELL[1] - zoom, TARGET_CELL[1] + zoom + 1) * DX0
XX, ZZ = np.meshgrid(xs, zs)
ins.plot(XX, ZZ, ".", color=C_ERR, ms=3)
for v in np.arange(-zoom - 0.5, zoom + 1.0):           # every cell boundary in the zoom
    ins.axvline(TARGET[0] + v * DX0, color="#7a7a7a", lw=0.5)
    ins.axhline(TARGET[1] + v * DX0, color="#7a7a7a", lw=0.5)
ins.plot(*TARGET, "o", color="k", ms=5)
ins.set_xlabel(f"x (m)\nzoom: grid nodes (dots), cell boundaries (lines); dark square = the target cell, "
               f"{DX0:.0f} m x {DX0:.0f} m:\nvp {VP_TG:.0f} m/s, vs {VS_TG:.0f} m/s, rho {RHO_TG:.0f} kg/m^3",
               fontsize=8)
ins.set_ylabel("z (m)", fontsize=8)
ins.tick_params(labelsize=7)
ins.grid(False)
# zoom box on the main panel and two dash-dot leader lines: left corner to left corner, right
# corner to right corner, so they never cross
ax.add_patch(matplotlib.patches.Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", lw=1.0))
for xb, xi in ((x0, 0.0), (x1, 1.0)):
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        xyA=(xb, z1), coordsA=ax.transData, xyB=(xi, 1.0), coordsB=ins.transAxes,
        ls="-.", lw=1.0, color="k"))
fig.savefig(OUT / "fig1_model_acquisition.png")
plt.close(fig)

# %% [markdown]
# ## 4. Run the simulations
#
# For every shot we run two models: the **target** model and the **background** model (no
# target). Their difference, target minus background, is the **scattered field**: the echo of the
# point target alone, without the much stronger direct wave. We also save snapshots of vx and vz
# for the centre shot.

# %%
S0 = make_setup(1)
DT, NT = S0["dt"], S0["nt"]
t = np.arange(NT) * DT                               # time of row n of a velocity trace, s
t_hit = T_PEAK + dist(SOURCES[1], TARGET) / VP_BG    # wavelet peak reaches the target (centre shot)
# snapshot times, in increasing order as the engine requires: just before and just after the
# direct P wave passes the target, and 100 ms later, when the scattered P and S waves have
# separated into two rings
SNAP_TIMES = [t_hit - 0.3 / F0, t_hit + 0.6 / F0, t_hit + 2.0 / F0]
SNAP_LEVELS = [int(round(ts / DT)) for ts in SNAP_TIMES]

tic = time.time()
BG, SNAP_BG = run_three_shots(S0, SNAP_LEVELS)
TG, SNAP_TG = run_three_shots(S1, SNAP_LEVELS)
print(f"background + target, 3 shots each: {time.time() - tic:.1f} s wall")
SC = TG["vz"] - BG["vz"]                             # scattered vz, (3 shots, nt), m/s
print(f"largest |vx| at the receivers in the background runs: {np.abs(BG['vx']).max():.1e} m/s "
      f"(zero by symmetry: each receiver is straight below its source); largest |vz|: "
      f"{np.abs(BG['vz']).max():.3e} m/s")

# %% [markdown]
# ### Figure 2: the wavelet and snapshots of the wave
#
# Top: the source waveform and its spectrum. The highest useful frequency is about 2.5 f0 =
# 50 Hz, where the S wavelength is 23 m = 5.75 cells: our 8th-order grid still resolves it.
# Middle: the total vz for the centre shot as the direct P wave passes the target (a single ring:
# the explosion makes no S wave). Bottom: the scattered field (target - background) 100 ms after
# the direct wave hit the target, vz on the left and vx on the right. Two rings leave the target:
# the outer, faster one is the scattered **P** wave (particles move along the radius: vz is
# strongest above and below the target, vx to the sides), the inner, slower one is the converted
# **S** wave (particles move across the radius: the pattern is turned by 90 degrees, and it is
# zero straight above and below the target). Compare the colour scales: the scattered field is
# much weaker than the direct wave.

# %%
w_plot = ricker_source(DT, NT)
spec = np.abs(np.fft.rfft(w_plot, 8 * NT))
freq = np.fft.rfftfreq(8 * NT, DT)
fig = plt.figure(figsize=(12.0, 10.0))
gs = fig.add_gridspec(3, 2, height_ratios=[0.7, 1.0, 1.0])
a1 = fig.add_subplot(gs[0, 0])
a1.plot(t * 1e3, w_plot, color=C_NUM)
a1.set_xlim(0, 3.0 / F0 * 1e3)
a1.set_xlabel("time t (ms)  [row n acts at n dt]")
a1.set_ylabel("moment rate s (N/s per m of line)")
a1.set_title(f"Ricker source, f0 = {F0:.0f} Hz")
a2 = fig.add_subplot(gs[0, 1])
a2.plot(freq, spec / spec.max(), color=C_NUM)
a2.axvline(F0, color=C_ERR, lw=0.8, ls="--")
a2.axvline(2.5 * F0, color=C_ERR, lw=0.8, ls=":")
a2.set_xlim(0, 4.0 * F0)
a2.set_xlabel("frequency (Hz)")
a2.set_ylabel("normalised amplitude")
a2.set_title("Spectrum (dashed: f0, dotted: 2.5 f0)")
ext = [0, (NX0 - 1) * DX0, (NZ0 - 1) * DX0, 0]
panels = [("total vz", SNAP_TG["vz"][0], SNAP_TIMES[0]), ("total vz", SNAP_TG["vz"][1], SNAP_TIMES[1]),
          ("scattered vz", SNAP_TG["vz"][2] - SNAP_BG["vz"][2], SNAP_TIMES[2]),
          ("scattered vx", SNAP_TG["vx"][2] - SNAP_BG["vx"][2], SNAP_TIMES[2])]
for n, (lab, img, ts) in enumerate(panels):
    a = fig.add_subplot(gs[1 + n // 2, n % 2])
    vmax = np.abs(img).max()
    im = a.imshow(img.T, extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
    a.plot(SOURCES[1, 0], SOURCES[1, 1], "v", color=C_REF, ms=6)
    a.plot(RECEIVERS[1, 0], RECEIVERS[1, 1], "^", color=C_NUM, ms=5)
    a.plot(*TARGET, "o", mfc="none", mec="k", ms=6)
    if n >= 2:                                       # where the scattered P and S rings should be
        for v, ls, nm in ((VP_BG, "--", "P"), (VS_BG, ":", "S")):
            rad = v * (ts - t_hit)
            a.add_patch(matplotlib.patches.Circle(TARGET, rad, fill=False, ls=ls, lw=0.8, ec=C_ERR))
            a.annotate(nm, (TARGET[0] + rad * 0.71, TARGET[1] - rad * 0.71), fontsize=8, color=C_ERR)
    a.set_xlim(ext[0], ext[1])
    a.set_ylim(ext[2], ext[3])
    a.set_title(f"{lab}, centre shot, t = {ts * 1e3:.1f} ms")
    a.set_xlabel("x (m)")
    a.set_ylabel("z (m)")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, shrink=0.85)
    cb.set_label("m/s", fontsize=8)
    cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig2_wavelet_snapshots.png")
plt.close(fig)

# %% [markdown]
# ## 5. Theory: the field of an explosive line source in a homogeneous solid
#
# An explosion sends out only a P wave, so we can describe the displacement u by a potential:
# u = grad phi (a displacement with no rotation, i.e. pure P). Section 1 says the engine adds
# -s(t) delta(x - x_s) to the rate of each normal stress; integrated in time that is a stress
# -M(t) delta (with dM/dt = s), and Newton's law gives
#
#     (1/vp^2) d^2 phi/dt^2 - lap phi = -M(t) delta(x - x_s) / (rho vp^2).
#
# For a time dependence exp(+j omega t) (the electrical-engineering convention, which matches
# numpy's FFT pair: `rfft` uses exp(-j omega t) to analyse, so `irfft` builds the signal from
# exp(+j omega t)) this is a Helmholtz equation with k = omega/vp, whose outgoing 2-D solution is
# phi = (j/4) H0^(2)(k r) M(omega) / (rho vp^2), r the distance from the line. The particle
# velocity points along the radius and is v_r = j omega d phi/dr. With dH0/dx = -H1 (NIST DLMF
# 10.6.3) and M(omega) = S(omega)/(j omega):
#
#     V_r(r, omega) = -(j k / 4) * H1^(2)(k r) * S(omega) / (rho vp^2)
#
# H1^(2) is the Hankel function of the second kind and order 1 (an outgoing cylindrical wave in
# this convention; NIST DLMF Section 10.2). This is the 2-D version of the explosion
# ("centre of dilatation") of K. Aki and P. G. Richards, *Quantitative Seismology*, 2nd ed.,
# University Science Books 2002, Section 4.2; the Hankel form is Lamb's 2-D line-source solution
# for a full space (H. Lamb, Phil. Trans. R. Soc. A 203, 1904). Two sanity checks you can do on
# paper: far away, H1^(2)(x) ~ sqrt(2/(pi x)) exp(-j(x - 3 pi/4)), so v_r is the half-derivative
# of s, delayed by r/vp, decaying like 1/sqrt(r), and **positive (outwards) for a positive s:
# an explosion pushes the rock away**; and the same formula is what you get by adding up the
# 3-D point explosions (Aki and Richards eq. 4.23) all along the line.
#
# Straight below the source the radius points down, so **vz = v_r** at our receivers.
#
# Conditions for this formula, and how the simulation meets them:
#
# * homogeneous, loss-free, unbounded: background model; the absorbing layer replaces "unbounded"
#   (it is not perfect, a small reflection is part of the measured error);
# * line source of zero width: the engine spreads s over one dx*dz cell; seen from 8 cells away
#   (our receivers) this is equivalent to a line, up to the grid error;
# * same clock: source row n acts at n dt and velocity row n is v at n dt (section 1), so we
#   evaluate the Ricker formula at the sample times without any shift and use exactly the same dt
#   as the simulation;
# * same units: s in N/s per metre (dy = 1 m), rho vp^2 in Pa, v in m/s. **No trace is rescaled
#   or shifted to fit.**
#
# We compute V_r(r, omega) for each frequency of the FFT, multiply by the spectrum of the source
# and transform back. The time axis is zero-padded to 8 times the record so that the periodic FFT
# does not wrap the late tail onto the start. The cell also defines the comparison tools used in
# sections 6 to 8.

# %%
def ricker(tt):
    """Ricker wavelet value at times tt (s): (1 - 2 a) exp(-a), a = (pi f0 (tt - 1.5/f0))^2."""
    a = (np.pi * F0 * (tt - T_PEAK)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def analytic_vr(dt, nt, r, source_delay=0.0):
    """Analytic radial particle velocity (m/s) at distance r (m) from the explosive line source,
    rows n = 0..nt-1 at t = n*dt, for the source waveform delayed by source_delay (s)."""
    npad = 8 * nt
    tt = np.arange(npad) * dt
    s = ricker(tt - source_delay) / DY                     # moment rate per metre of line, N/s
    S_f = np.fft.rfft(s)                                   # its spectrum
    omega = 2 * np.pi * np.fft.rfftfreq(npad, dt)          # angular frequency, rad/s
    k = omega / VP_BG                                      # P wavenumber, 1/m
    pos = k > 0                                            # skip omega = 0 (no DC in a Ricker)
    G = np.zeros(k.shape, dtype=complex)
    G[pos] = (-1j * k[pos] / 4.0) * hankel2(1, k[pos] * r) / (RHO_BG * VP_BG ** 2)
    return np.fft.irfft(G * S_f, npad)[:nt]


def analytic_background(dt, nt, source_delay=0.0):
    """Analytic vz (m/s) at receiver k for shot k, shape (3 shots, nt): straight below the
    source vz is the radial velocity."""
    return np.stack([analytic_vr(dt, nt, dist(SOURCES[k], RECEIVERS[k]), source_delay)
                     for k in range(3)])


def window(dt, nt, t_arr, length=4.0 / F0):
    """Boolean mask of the samples t_arr <= n*dt <= t_arr + length."""
    tt = np.arange(nt) * dt
    return (tt >= t_arr) & (tt <= t_arr + length)


def lag(x, y, dt, either_sign=False):
    """Time (s) by which trace x is late with respect to trace y (cross-correlation peak, refined
    between samples by a parabola). either_sign=True also accepts x ~ -y (largest |correlation|)."""
    cc = np.correlate(x, y, "full")
    if either_sign:
        cc = cc * np.sign(cc[int(np.argmax(np.abs(cc)))])
    i = int(np.argmax(cc))
    frac = 0.0
    if 0 < i < len(cc) - 1:
        frac = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1])
    return (i - (len(y) - 1) + frac) * dt


def compare_pair(x_full, y_full, dt, t_arr):
    """Norms (m/s), lag (s) and relative L2 error of x against the reference y in the window
    t_arr .. t_arr + 4/f0."""
    m = window(dt, len(x_full), t_arr)
    x, y = x_full[m], y_full[m]
    return np.linalg.norm(x), np.linalg.norm(y), lag(x, y, dt), np.linalg.norm(x - y) / np.linalg.norm(y)


def compare(num, ref, dt):
    """Norms, arrival-time differences and relative L2 errors of the 3 direct-wave traces.

    Returns a dict of (3,) arrays: 'n_num', 'n_ref' (m/s), 'lag' (s), 'l2' (dimensionless)."""
    out = {key: np.zeros(3) for key in ("n_num", "n_ref", "lag", "l2")}
    for k in range(3):
        vals = compare_pair(num[k], ref[k], dt, t_direct(k))
        for key, v in zip(("n_num", "n_ref", "lag", "l2"), vals):
            out[key][k] = v
    return out


def compare_long(traces, dt):
    """The direct P wave at the TARGET node (background runs only): radial velocity (the
    component of (vx, vz) along the ray from the source) against the analytic one. Long paths:
    240 m straight down for S1, 416 m at 55 degrees for S0 and S2. Returns 'r' (m) and 'lag' (s),
    'l2' arrays of shape (3,)."""
    out = {key: np.zeros(3) for key in ("r", "lag", "l2")}
    for k in range(3):
        d = TARGET - SOURCES[k]
        r = float(np.hypot(*d))
        radial = (traces["vx_q"][k] * d[0] + traces["vz_q"][k] * d[1]) / r
        _, _, out["lag"][k], out["l2"][k] = compare_pair(radial, analytic_vr(dt, len(radial), r), dt, r / VP_BG)
        out["r"][k] = r
    return out


BG_REF = analytic_background(DT, NT)                          # source and receiver on the same clock
BG_REF_EARLY = analytic_background(DT, NT, -0.5 * DT)         # if row n were v at (n + 1/2) dt
BG_REF_LATE = analytic_background(DT, NT, +0.5 * DT)          # if row n were v at (n - 1/2) dt

# %% [markdown]
# ## 6. Check 1: background simulation against the analytic line-source field
#
# How we compare:
#
# * **Absolute size first.** We print the L2 norm (square root of the sum of squares, m/s) of the
#   numerical and analytic traces. Both must be clearly non-zero before any ratio means anything.
# * **Time window.** The direct wave arrives at t_d = |r - s| / vp (here 32 m / 2000 m/s = 16 ms);
#   the wavelet peak comes about 1.5/f0 later. We compare in the window t_d <= t <= t_d + 4/f0
#   (200 ms), which holds the whole pulse and the start of its 2-D tail. (The background model has
#   no target, so no echo can fall in it. The small reflection from the absorbing layer above the
#   source does arrive inside the window; it is part of the error.)
# * **Arrival-time difference.** The time shift that best aligns the numerical with the analytic
#   trace (the maximum of their cross-correlation, refined between samples by a parabola), in
#   milliseconds. Positive = the simulation is late.
# * **Waveform error.** Relative L2 error ||numerical - analytic|| / ||analytic|| in the window.
#   It compares amplitude AND phase together: a 10 % amplitude error or a phase error of
#   0.1 rad at f0 both give about 0.1.
#
# **Thresholds and where they come from.** There is no published tolerance for exactly this
# set-up, so the thresholds come from an error budget. Before writing these checks we ran the
# same comparison on grids 2, 3 and 4 times finer (same physical model, same Courant number;
# section 8 repeats that study), fitted error = C h^p, predicted the error on the tutorial grid
# from the fine grids only, and froze **threshold = 2 x prediction**, rounded up. The factor 2
# covers the uncertainty of the extrapolation to a coarse grid. The thresholds were not tuned to
# the errors measured here. They are student thresholds for this one model, not library
# regression tolerances.

# %%
THR_BG_L2 = 0.03       # predicted 0.0124 on the tutorial grid by the dx/2, dx/3, dx/4 study
THR_BG_LAG = 0.08e-3    # s; predicted -0.036 ms

CMP_BG = compare(BG["vz"], BG_REF, DT)
print("Background: numerical vs analytic line-source field, vz (window t_d .. t_d + 4/f0)")
print("  shot -> receiver |  ||num|| m/s   ||ref|| m/s | lag (ms) | rel. L2")
for k in range(3):
    print(f"   S{k} -> R{k}         | {CMP_BG['n_num'][k]:12.4e} {CMP_BG['n_ref'][k]:12.4e} |"
          f" {CMP_BG['lag'][k] * 1e3:8.4f} | {CMP_BG['l2'][k]:.5f}")
floor = 1e-6 * CMP_BG["n_ref"].max()
check("background_signal_nonzero",
      CMP_BG["n_num"].min() > floor and CMP_BG["n_ref"].min() > floor,
      f"min ||num|| = {CMP_BG['n_num'].min():.3e} m/s, min ||ref|| = {CMP_BG['n_ref'].min():.3e} m/s "
      f"(floor {floor:.1e})")
check("background_arrival_time", np.abs(CMP_BG["lag"]).max() <= THR_BG_LAG,
      f"max |lag| = {np.abs(CMP_BG['lag']).max() * 1e3:.4f} ms <= {THR_BG_LAG * 1e3:.3f} ms "
      f"(dt = {DT * 1e3:.4f} ms, period 1/f0 = {1e3 / F0:.0f} ms)")
check("background_waveform_L2", CMP_BG["l2"].max() <= THR_BG_L2,
      f"max rel. L2 = {CMP_BG['l2'].max():.5f} (min {CMP_BG['l2'].min():.5f}) <= {THR_BG_L2}")

# The half-step timing of section 1 is not a detail: had the source and the receiver NOT been on
# the same clock, the simulation would match a reference shifted by half a step.
CMP_EARLY = compare(BG["vz"], BG_REF_EARLY, DT)
CMP_LATE = compare(BG["vz"], BG_REF_LATE, DT)
print(f"if row n were v at (n + 1/2) dt: lags {CMP_EARLY['lag'].min() * 1e3:.4f} .. "
      f"{CMP_EARLY['lag'].max() * 1e3:.4f} ms, rel. L2 up to {CMP_EARLY['l2'].max():.4f}; "
      f"if row n were v at (n - 1/2) dt: lags {CMP_LATE['lag'].min() * 1e3:.4f} .. "
      f"{CMP_LATE['lag'].max() * 1e3:.4f} ms, rel. L2 up to {CMP_LATE['l2'].max():.4f}")
check("time_registration",
      bool(np.all((np.abs(CMP_BG["lag"]) < np.abs(CMP_EARLY["lag"]))
                  & (np.abs(CMP_BG["lag"]) < np.abs(CMP_LATE["lag"])))),
      "every trace is closer in time to the reference read as 'row n = v at n dt' than to both "
      "half-step alternatives '(n + 1/2) dt' and '(n - 1/2) dt'")

# %% [markdown]
# ### Figures 3 and 4: the three background traces and their errors
#
# Figure 3 overlays the simulation (solid) and the theory (dashed). Figure 4 shows their
# difference, on its own scale. The grey band is the comparison window. The three traces are
# the same physics (same 32 m source-receiver distance in a homogeneous medium), so they agree
# with each other too. Where does the remaining error come from? From the grid: waves on a grid
# travel at a slightly wrong speed that depends on frequency (numerical dispersion), the receiver
# reads vz by interpolating between two staggered vz points, and the absorbing layer above the
# source is not perfect. Section 8 shows that the error shrinks like dx^2 on finer grids.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
fig4, axs4 = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
fig.suptitle("Fig. 3  Background vz: simulation (solid) vs analytic explosive line source (dashed)")
fig4.suptitle("Fig. 4  Background error: simulation minus analytic")
for k in range(3):
    td = t_direct(k)
    for a in (axs[k], axs4[k]):
        a.axvspan(td * 1e3, (td + 4 / F0) * 1e3, color=C_ERR, alpha=0.08, lw=0)
        a.set_xlim(0, (td + 6 / F0) * 1e3)
        a.set_title(f"S{k} -> R{k} (x = {SOURCES[k, 0]:.0f} m, 32 m below)")
        a.set_xlabel("time (ms)")
    axs[k].plot(t * 1e3, BG["vz"][k], color=C_NUM, lw=1.4, label="simulation")
    axs[k].plot(t * 1e3, BG_REF[k], color=C_REF, lw=1.2, ls="--", label="analytic")
    axs[k].text(0.98, 0.05, f"lag {CMP_BG['lag'][k] * 1e3:.3f} ms\nrel. L2 {CMP_BG['l2'][k]:.4f}",
                transform=axs[k].transAxes, ha="right", va="bottom", fontsize=8)
    axs4[k].plot(t * 1e3, BG["vz"][k] - BG_REF[k], color=C_ERR, lw=1.0)
    axs4[k].text(0.98, 0.05, f"rel. L2 {CMP_BG['l2'][k]:.4f}",
                 transform=axs4[k].transAxes, ha="right", va="bottom", fontsize=8)
axs[0].set_ylabel("vz (m/s)")
axs4[0].set_ylabel("vz difference (m/s)")
axs[0].legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig3_background_vs_analytic.png")
fig4.tight_layout()
fig4.savefig(OUT / "fig4_background_error.png")
plt.close(fig)
plt.close(fig4)

# %% [markdown]
# ## 7. The echoes of the point target: P and S signatures
#
# The scattered field is the target run minus the background run (same grid, same time samples,
# same source): only the echo of the one target node is left, without the direct wave, which is
# thousands of times stronger. The incident wave is a pure P wave. The target differs from the
# background in all three parameters (vp, vs and rho), and each difference makes the target
# re-radiate part of the passing wave in its own pattern: a density difference pushes back like a
# small force (P and S), a stiffness difference like a small explosion (P only, from lambda) or a
# small "shear source" (P and S, from mu). Two echoes therefore come back:
#
# * the **P echo** (P down, P up), arriving at t_PP = (|s - q| + |q - r|) / vp;
# * the **converted echo** (P down, S up), arriving at t_PS = |s - q| / vp + |q - r| / vs, later,
#   because S is slower.
#
# (s source, q target, r receiver.) **How much converted S comes back depends on the scattering
# angle**, the angle between the incident ray (source -> target) and the outgoing ray (target ->
# receiver). For a small scatterer the converted S wave of both the force part and the shear part
# is proportional to sin(scattering angle): it vanishes straight back along the incident ray.
#
# * **Own traces S_k -> R_k:** each receiver sits right below its source, so the echo goes almost
#   straight back: 180 degrees for R1, 176 degrees for R0 and R2. These traces are dominated by
#   the P echo. On R0 and R2 a weak converted echo is still visible, but it is only sin(3.7 deg)
#   = 6.5 % of what the same target sends sideways, so the parts of the scattered field that decay
#   faster with distance (the "near field", which the sin rule does not suppress) make up 30 to
#   50 % of it. Its waveform and timing are therefore not those of a single ray, and no simple
#   timing measurement has a threshold we can derive. We only PRINT it, for information.
# * **Cross traces S1 -> R0 and S1 -> R2:** the incident ray goes straight down, the outgoing one
#   up to the side: a scattering angle of 121.5 degrees, sin = 0.85. Here the converted echo is
#   strong, the near field only about 4 %, and its arrival time can be checked. On vz it appears
#   with the projection 0.85 of the S motion. **This is the S signature of the target we check.**
# * **R1** (straight above, 180 degrees): an S wave arriving straight from below moves the rock
#   sideways only, so by physics it has no vz component there. The window t_PS .. t_PS + 2.8/f0
#   opens only 77 ms after the P echo arrives, right at the P echo's peak, so it overlaps the P
#   echo and its tail (it holds about 60 % of the P echo's norm; after 370 ms only about 8 %
#   remains, the 2-D tail of the scattered P wave).
#
# **What is checked.** The exact shape of a 2-D echo (a cylindrical wave scattered into a second
# cylindrical wave) puts its peak somewhat away from t + 1.5/f0, by an amount that depends on the
# waveform, not on the geometry, so we compare echoes with each other (windows t <= t' <= t + 2.8/f0;
# 2.8/f0 = 140 ms holds the pulse and ends before the converted echo begins, 147 ms later):
#
# 1. **P moveout** (own traces): the time shift that best aligns the P echo of a side trace with the
#    P echo of the centre trace (cross-correlation), against the difference of the straight-ray
#    times (183 ms);
# 2. **P-S delay** (cross traces): the delay of the converted echo against a clean P echo used as
#    the template. The template is the P echo of the centre shot at its OWN receiver R1 (straight
#    back, no cancellation), not the P echo of the cross trace itself: at 121.5 degrees the P echo
#    is near a null of its own (the density part, which pushes like a force, and the stiffness
#    part, which acts like a small explosion plus shear source, nearly cancel: ratio -1.04), so it
#    is weak (14 % of R1's) and its waveform is distorted. The ray prediction of the delay is
#    t_PS(S1 -> R0) - t_PP(S1 -> R1) = 466.6 - 224.0 = 242.6 ms. We fit the converted echo with the P echo, shifted by a
#    delay tau, in the form a P(t - tau) + b H[P](t - tau), H being the Hilbert transform (a copy
#    of the wiggle with every frequency turned by 90 degrees of phase). The best tau is the delay;
#    phi = atan2(b, a) is the phase rotation between the two waveforms, and a may have either sign
#    (polarity). A plain cross-correlation is the special case b = 0;
# 3. **P-S rotation** (cross traces): |phi| must stay small. In the far field the two echoes have
#    the same waveform (phi = 0); a large phi would mean the converted echo is not a clean ray
#    arrival and the delay could not be trusted;
# 4. **mirror symmetry**: S1, the target, and R0 / R2 are mirror images about x = 512 m, so the two
#    scattered vz traces must be equal, with one honest exception. The model is NOT exactly
#    symmetric: 256 columns with the target at column 128 leave 128 cells to its left and 127 to its
#    right, so the absorbing layers sit 4 m closer on the right. The absorbing layer depends only on
#    the speeds inside the layer, and the target is far from it, so the target run and the background
#    run have the same layer: in target - background the direct wave and all its edge reflections
#    cancel exactly. Only the scattered field is left, and its first
#    left/right-different path (target -> the near edge of the absorbing layer -> receiver, by the
#    image method) reaches R2 at 474 ms and R0 at 477 ms. So: **before 470 ms** (the whole P echo of
#    the cross traces, 319..459 ms, lies there) the two traces must agree to round-off; over the
#    **whole trace** they may differ by the small reflections of the absorbing layers. Figure 5b
#    shows the difference against time;
# 5. **P-S delay twins**: the two cross-trace delays must agree with each other.
#
# **Thresholds (fixed before the echo times were measured).** P moveout and P-S delay add up:
# numerical dispersion along the paths (2 x the rate measured by the refinement study of section 8
# on long paths for P; for S the rate of the discrete scheme, which the P measurement confirms),
# the near-field phase of a cylindrical wave ((4 nu^2 - 1)/(8 k r) radians with nu = 1, NIST DLMF
# 10.17.3, converted to time at f0, for the legs involved), and dt/4 for locating a peak between
# two samples:
#
# * P moveout: dispersion 2 x 0.216 microseconds/m (P) over the longest P echo path, 815 m:
#   0.352 ms; near field of the two legs of the reference trace S1 -> target -> R1 (240 m and
#   208 m, P): 0.198 + 0.228 = 0.426 ms; dt/4 = 0.137 ms. Sum 0.915 ms, rounded up: **1.0 ms**.
# * P-S delay: the converted echo and the R1 template share the down-going P leg (240 m) and differ
#   in the up-going leg: S over 399 m against P over 208 m. Dispersion 2 x |0.519 x 399 - 0.216 x
#   208| microseconds = 0.32 ms (0.519 = the S group-delay rate of the scheme at f0); near field of
#   the two up legs, P 208 m 0.23 ms against S 0.07 ms, difference 0.16 ms; dt/4 = 0.137 ms; what is
#   left of the near field after the rotation fit, 0.1 ms. Sum 0.72 ms; threshold **1.0 ms** (kept
#   from the first version of this check, not loosened). Expected reading -0.15 +- 0.25 ms (the S
#   leg runs slightly early on the grid).
# * P-S rotation: |phi| <= **8 degrees** (expected <= 4 degrees from the 4 % near field).
# * Mirror symmetry, t < 470 ms: relative L2 difference <= **1e-11** (round-off of sums done in the
#   mirrored order, about 1e-13..1e-12 expected); whole trace: <= **1e-3** (the scattered wave's
#   own absorbing-layer reflections, which differ left and right; measured about 1e-7).
# * P-S delay twins: |tau(R0) - tau(R2)| <= **0.1 ms** (expected <= 0.01 ms).
#
# One period of the wavelet is 50 ms.
#
# **Honest record.** This P-S check went through three versions. (1) Its threshold was fixed in
# advance for a plain cross-correlation on the own side traces R0 and R2; that FAILED (1.31 ms
# against 1.0 ms). (2) An envelope-peak measurement replaced it after the failure (0.30 ms), but an
# independent first-order scattering calculation showed the envelope is biased on those traces
# too. (3) The cause is the geometry above (the side traces sit near the converted-S null), so the
# check was moved to the cross traces with the rotated fit. (4) That version, written down before
# its first run, used the cross trace's own P echo as the template and FAILED too (-1.87 ms, 29
# degrees): that P echo is near its own null. The template was then changed to R1's P echo; its
# numbers (-0.35 ms, 0.2 degrees) had already been seen when this was decided, so this final
# version is not a blind prediction either; the thresholds were never changed. The side-trace
# numbers are still printed below.

# %%
THR_ECHO_PP = 1.0e-3   # s; see the budget above
THR_ECHO_PS = 1.0e-3   # s; see the budget above
THR_PS_ROT = 8.0       # degrees; see the text above
THR_MIRROR_WIN = 1e-11    # relative L2 difference S1 -> R0 vs S1 -> R2 for t < T_MIRROR
THR_MIRROR_ALL = 1e-3     # the same over the whole trace
T_MIRROR = 0.470          # s, before the first left/right-different scattered path arrives (474 ms)
THR_PS_TWIN = 0.1e-3      # s, |tau(R0) - tau(R2)|
W_ECHO = 2.8 / F0              # echo window length, s

T_PP = np.array([t_pp(k) for k in range(3)])       # straight-ray P echo times, own traces, s
T_PS = np.array([t_ps(k) for k in range(3)])       # straight-ray converted echo times, own traces, s
k_ref = int(np.argmin(T_PP))                       # the shortest echo path (S1 -> R1)
SIDES = [k for k in range(3) if k != k_ref]
# cross traces: S1 -> target -> R0 / R2
T_PP_C = np.array([(dist(SOURCES[1], TARGET) + dist(TARGET, RECEIVERS[k])) / VP_BG for k in range(3)])
T_PS_C = np.array([dist(SOURCES[1], TARGET) / VP_BG + dist(TARGET, RECEIVERS[k]) / VS_BG for k in range(3)])


def windowed(trace, t_arr):
    """The trace with every sample outside t_arr .. t_arr + W_ECHO set to zero."""
    out = np.zeros_like(trace)
    m = window(DT, NT, t_arr, W_ECHO)
    out[m] = trace[m]
    return out


def analytic_signal(x):
    """x + j H[x] (H = Hilbert transform), computed with the FFT on a zero-padded copy."""
    n = 2 * len(x)
    h = np.zeros(n)
    h[0] = 1.0
    h[1:n // 2] = 2.0
    h[n // 2] = 1.0
    return np.fft.ifft(np.fft.fft(x, n) * h)[:len(x)]


def rotated_delay(ps, pp, t_ps_ray, t_pp_ray, search=0.04):
    """Fit the converted-echo window of ``ps`` with a P(t - tau) + b H[P](t - tau), P being the
    P-echo window of ``pp``. Returns (tau in s, phase rotation phi in degrees, polarity +1/-1);
    tau is searched within +-``search`` s of the ray delay and refined between samples by a
    parabola through the fit residual."""
    x = windowed(ps, t_ps_ray)
    y = windowed(pp, t_pp_ray)
    z = analytic_signal(y)
    yr, yh = np.concatenate([z.real, np.zeros(len(y))]), np.concatenate([z.imag, np.zeros(len(y))])
    s0 = int(round((t_ps_ray - t_pp_ray) / DT))
    shifts = np.arange(s0 - int(search / DT), s0 + int(search / DT) + 1)
    resid, coefs = [], []
    for s in shifts:
        A = np.stack([np.roll(yr, s)[:len(x)], np.roll(yh, s)[:len(x)]], axis=1)
        c, *_ = np.linalg.lstsq(A, x, rcond=None)
        resid.append(np.sum((x - A @ c) ** 2))
        coefs.append(c)
    resid = np.array(resid)
    i = int(np.argmin(resid))
    frac = 0.5 * (resid[i - 1] - resid[i + 1]) / (resid[i - 1] - 2 * resid[i] + resid[i + 1])
    a, b = coefs[i]
    pol = 1.0 if a >= 0 else -1.0
    phi = np.degrees(np.arctan2(pol * b, pol * a))
    return (shifts[i] + frac) * DT, float(phi), pol


SC_C = TG["vz_c"] - BG["vz_c"]                     # scattered vz of shot S1 at R0, R1, R2, m/s
pp_norm = np.array([np.linalg.norm(windowed(SC[k], T_PP[k])) for k in range(3)])
ps_norm = np.array([np.linalg.norm(windowed(SC[k], T_PS[k])) for k in range(3)])
pp_norm_c = np.array([np.linalg.norm(windowed(SC_C[k], T_PP_C[k])) for k in SIDES])
ps_norm_c = np.array([np.linalg.norm(windowed(SC_C[k], T_PS_C[k])) for k in SIDES])
moveout_ray = T_PP - T_PP[k_ref]
moveout_meas = np.array([lag(windowed(SC[k], T_PP[k]), windowed(SC[k_ref], T_PP[k_ref]), DT)
                         for k in range(3)])
moveout_err = moveout_meas - moveout_ray
delay_ray_c = T_PS_C - T_PP[k_ref]                 # converted echo of S1 -> R0 / R2 after R1's P echo
rot_c = {k: rotated_delay(SC_C[k], SC[k_ref], T_PS_C[k], T_PP[k_ref]) for k in SIDES}   # template: R1's P echo
delay_err_c = np.array([rot_c[k][0] - delay_ray_c[k] for k in SIDES])
phi_c = np.array([rot_c[k][1] for k in SIDES])
def mirror_l2(t_end):
    """Relative L2 difference of the two cross traces over 0 <= t < t_end."""
    m = t < t_end
    return np.linalg.norm((SC_C[0] - SC_C[2])[m]) / np.linalg.norm(SC_C[0][m])


mirror_win, mirror_500, mirror_all = mirror_l2(T_MIRROR), mirror_l2(0.500), mirror_l2(np.inf)
twin = abs(rot_c[0][0] - rot_c[2][0])
# for information: the own side traces (near the converted-S null)
rot_side = {k: rotated_delay(SC[k], SC[k], T_PS[k], T_PP[k]) for k in SIDES}
xcorr_side = {k: lag(windowed(SC[k], T_PS[k]), windowed(SC[k], T_PP[k]), DT, either_sign=True)
              - (T_PS[k] - T_PP[k]) for k in SIDES}

print(f"Echoes in vz (reference trace for the moveout: S{k_ref} -> R{k_ref}, shortest echo path)")
print("  trace            | ||P echo|| m/s | P echo/direct | ||conv. window|| m/s | conv./P | P moveout ray / meas. (ms)")
for k in range(3):
    print(f"   S{k} -> R{k}         | {pp_norm[k]:13.4e}  | {pp_norm[k] / CMP_BG['n_num'][k]:12.2e}  |"
          f" {ps_norm[k]:18.4e}  | {ps_norm[k] / pp_norm[k]:7.3f} | {moveout_ray[k] * 1e3:9.3f} / "
          f"{moveout_meas[k] * 1e3:9.3f}")
print("  cross trace      | ||P echo|| m/s | ||conv. echo|| m/s | conv./P | P-S delay ray / fit (ms) | rotation phi | polarity")
for n, k in enumerate(SIDES):
    print(f"   S1 -> R{k}         | {pp_norm_c[n]:13.4e}  | {ps_norm_c[n]:16.4e}   | {ps_norm_c[n] / pp_norm_c[n]:7.3f} |"
          f" {delay_ray_c[k] * 1e3:8.3f} / {rot_c[k][0] * 1e3:8.3f}       | {rot_c[k][1]:+7.2f} deg | {rot_c[k][2]:+.0f}")
floor = 1e-6 * CMP_BG["n_ref"].max()
check("echo_signal_nonzero", pp_norm.min() > floor and ps_norm_c.min() > floor,
      f"min ||P echo|| (own traces) = {pp_norm.min():.3e} m/s, min ||converted echo|| (cross traces) = "
      f"{ps_norm_c.min():.3e} m/s (floor {floor:.1e}); P echo/direct norm ratio "
      f"{(pp_norm / CMP_BG['n_num']).min():.1e}..{(pp_norm / CMP_BG['n_num']).max():.1e}")
check("echo_P_moveout", np.abs(moveout_err).max() <= THR_ECHO_PP,
      f"max |measured - straight-ray P moveout| = {np.abs(moveout_err).max() * 1e3:.3f} ms <= "
      f"{THR_ECHO_PP * 1e3:.2f} ms over ray-time differences up to {moveout_ray.max() * 1e3:.1f} ms")
check("echo_PS_delay", np.abs(delay_err_c).max() <= THR_ECHO_PS,
      f"cross traces S1 -> R0, R2, rotated fit: |measured - straight-ray (t_PS - t_PP)| = "
      f"{', '.join(f'{v * 1e3:+.3f}' for v in delay_err_c)} ms <= {THR_ECHO_PS * 1e3:.2f} ms "
      f"(template: R1's P echo; ray delay {delay_ray_c[SIDES[0]] * 1e3:.1f} ms; expected -0.15 +- 0.25 ms)")
check("echo_PS_rotation", np.abs(phi_c).max() <= THR_PS_ROT,
      f"cross traces: phase rotation of the converted echo against the P echo "
      f"{', '.join(f'{v:+.2f}' for v in phi_c)} deg, |phi| <= {THR_PS_ROT:.0f} deg (expected <= 4 deg)")
check("mirror_symmetry_window", mirror_win <= THR_MIRROR_WIN,
      f"t < {T_MIRROR * 1e3:.0f} ms: ||S1 -> R0 - S1 -> R2|| / ||S1 -> R0|| = {mirror_win:.2e} <= "
      f"{THR_MIRROR_WIN:.0e} (expected <= 1e-12)")
check("mirror_symmetry_whole_trace", mirror_all <= THR_MIRROR_ALL,
      f"whole trace: relative L2 difference {mirror_all:.2e} <= {THR_MIRROR_ALL:.0e} (the scattered "
      f"wave's own absorbing-layer reflections; the window pushed to 500 ms reads {mirror_500:.2e})")
check("echo_PS_delay_twins", twin <= THR_PS_TWIN,
      f"|tau(S1 -> R0) - tau(S1 -> R2)| = {twin * 1e3:.4f} ms <= {THR_PS_TWIN * 1e3:.1f} ms (expected <= 0.01 ms)")
print("for information, the own side traces S0 -> R0 and S2 -> R2 (scattering angle 176 deg, near the "
      "converted-S null): rotated fit delay error "
      + ", ".join(f"{(rot_side[k][0] - (T_PS[k] - T_PP[k])) * 1e3:+.3f} ms / phi {rot_side[k][1]:+.1f} deg" for k in SIDES)
      + "; plain cross-correlation " + ", ".join(f"{xcorr_side[k] * 1e3:+.3f} ms" for k in SIDES))

# %% [markdown]
# ### A detail: the absorbing layer and target - background
#
# The engine sizes the damping of its absorbing layer (CPML) from the FASTEST P speed of the rock
# INSIDE the layer (the layer is filled by copying the model's outermost ring of cells outward):
# the damping rate grows from 0 at the inner edge of the layer to
# d_max = (power + 1) vp_max ln(1/R_0) / (2 x layer thickness) at the outer wall (docstrings of
# `layer_max` in `simulations/common/forward_utils.py` and `compute_cpml_1d_arrays_elastic` in
# `elastic_iso/forward_utils.py`). Our target is a single
# node in the middle of the model, far from the layer, so the target run and the background run
# have exactly the same layer. That is what makes target - background clean: the direct wave AND
# its (small) reflections from the layer are the same in both runs and cancel exactly, leaving the
# scattered field alone. The mirror-symmetry check above relies on it: before 470 ms, R0 and R2
# agree to round-off. (Figure 5b shows the difference against time.)

# %% [markdown]
# ### Figure 5: the five echo traces
#
# Scattered vz (target - background). Top row: each shot at its own receiver; bottom row: the
# centre shot S1 at R0 and R2 (the cross traces). The dotted lines are the straight-ray arrivals of
# the P echo (blue band: its window) and of the converted echo (green band, where a converted echo
# is expected or checked), the dashed lines 1.5/f0 later (where the wavelet peak would be).
# Compare the scale with Figure 3: the echoes are thousands of times weaker than the direct wave.
# On the cross traces the converted (S) echo is about 8 times stronger than the P echo (which is
# near its own null there); on the own side traces it is small (near the converted-S null). At R1
# the converted-echo window overlaps the tail of the P echo, and an S wave arriving straight from
# below has no vz component, by physics.

# %%
fig = plt.figure(figsize=(13, 7.4))
gsf = fig.add_gridspec(2, 6)
fig.suptitle("Fig. 5  Scattered vz (target - background), simulation; straight-ray arrivals (dotted) and "
             "+1.5/f0 (dashed)\nof the P echo (blue band) and of the converted P->S echo (green band)")
panels = [(gsf[0, 0:2], SC[0], T_PP[0], T_PS[0], "S0 -> R0 (own; 176 deg)",
           f"P moveout error {moveout_err[0] * 1e3:.3f} ms"),
          (gsf[0, 2:4], SC[1], T_PP[1], None, "S1 -> R1 (own; 180 deg)\n(vz cannot see an S echo arriving straight from below)",
           f"P moveout reference"),
          (gsf[0, 4:6], SC[2], T_PP[2], T_PS[2], "S2 -> R2 (own; 176 deg)",
           f"P moveout error {moveout_err[2] * 1e3:.3f} ms"),
          (gsf[1, 1:3], SC_C[0], T_PP_C[0], T_PS_C[0], "S1 -> R0 (cross trace; 121.5 deg)",
           f"P-S delay error {delay_err_c[0] * 1e3:+.3f} ms\nrotation {phi_c[0]:+.1f} deg"),
          (gsf[1, 3:5], SC_C[2], T_PP_C[2], T_PS_C[2], "S1 -> R2 (cross trace; 121.5 deg)",
           f"P-S delay error {delay_err_c[1] * 1e3:+.3f} ms\nrotation {phi_c[1]:+.1f} deg")]
for n, (slot, tr, tpp_, tps_, title, note) in enumerate(panels):
    a = fig.add_subplot(slot)
    for ts, col in ((tpp_, C_NUM), (tps_, C_3)):
        if ts is None:
            continue
        a.axvspan(ts * 1e3, (ts + W_ECHO) * 1e3, color=col, alpha=0.10, lw=0)
        a.axvline(ts * 1e3, color=C_ERR, lw=0.8, ls=":")
        a.axvline((ts + T_PEAK) * 1e3, color=col, lw=1.0, ls="--")
    a.plot(t * 1e3, tr, color=C_NUM, lw=1.4)
    a.set_xlim(0, T_RECORD * 1e3)
    a.set_title(title)
    a.set_xlabel("time (ms)")
    if n in (0, 3):
        a.set_ylabel("vz (m/s)")
    a.text(0.02, 0.05, note, transform=a.transAxes, ha="left", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig5_scattered_arrivals.png")
plt.close(fig)

# %% [markdown]
# ### Figure 5b: when do the two mirror traces start to differ?
#
# |S1 -> R0 - S1 -> R2| against time (log scale), next to |S1 -> R0| itself. Before about 474 ms the
# difference is round-off; then the reflections of the scattered wave from the absorbing layers,
# which are 4 m closer on the right, arrive (dashed: 474 ms at R2, 477 ms at R0, by the image
# method), and the difference jumps.

# %%
fig, a = plt.subplots(figsize=(9.0, 3.8))
a.semilogy(t * 1e3, np.abs(SC_C[0]) + 1e-40, color=C_NUM, lw=1.0, label="|S1 -> R0| (scattered vz)")
a.semilogy(t * 1e3, np.abs(SC_C[0] - SC_C[2]) + 1e-40, color=C_REF, lw=1.0, label="|S1 -> R0  -  S1 -> R2|")
for tm in (0.474, 0.477):
    a.axvline(tm * 1e3, color=C_ERR, lw=0.8, ls="--")
a.axvline(T_MIRROR * 1e3, color=C_3, lw=1.0, ls=":", label=f"end of the round-off window ({T_MIRROR * 1e3:.0f} ms)")
a.axvspan(T_PP_C[0] * 1e3, (T_PP_C[0] + W_ECHO) * 1e3, color=C_NUM, alpha=0.08, lw=0)
a.set_ylim(1e-32, 3 * np.abs(SC_C[0]).max())
a.set_xlim(0, T_RECORD * 1e3)
a.set_xlabel("time (ms)")
a.set_ylabel("m/s")
a.set_title("Fig. 5b  Mirror traces: difference against time (blue band: P echo window of the cross traces)")
a.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig5b_mirror_difference.png")
plt.close(fig)

# %% [markdown]
# ## 8. Where the thresholds come from: grid refinement
#
# Here we repeat the background comparison of section 6 on grids 2, 3 and 4 times finer: the
# same sources and receivers in metres, the same 80 m absorbing layer, and dt shrinking with dx
# (same Courant number). The record is shortened to what the comparison window needs. If the
# simulation is right, the error must fall like h^2 (h = cell size relative to 4 m): the time
# stepping is second order with dt proportional to dx, and so is the linear interpolation of the
# staggered vz at the receiver. (Finer grids would cost more than this tutorial is meant to take;
# dx/2 to dx/4 already show the trend clearly.) In the same runs we also record the direct P wave
# at the target node, 240 m and 416 m from the sources, to measure how the timing error grows
# with the path length; that rate enters the echo thresholds of section 7.
#
# From the three fine grids alone we fit error = C h^p (waveform error) and error = L + C h^2
# (arrival time, signed), and predict the error on the tutorial grid (h = 1). These predictions
# are the error budget behind the frozen thresholds of section 6 (threshold = 2 x prediction,
# rounded up). The check `error_budget_consistent` fails if the budget ever grows past half of
# the frozen threshold, e.g. after a change in the library.

# %%
REFINES = (1, 2, 3, 4)
T_SHORT = max(t_direct(k) for k in range(3)) + 4.0 / F0      # end of the direct-wave window, s
T_SHORT = max(T_SHORT, max(dist(s, TARGET) for s in SOURCES) / VP_BG + 4.0 / F0) + 1.0 / F0
STUDY, LONG = {1: CMP_BG}, {}
tic = time.time()
for m in REFINES:
    sb = make_setup(m, t_record=T_SHORT)
    bg_m, _ = run_three_shots(sb, at_target=True)
    LONG[m] = compare_long(bg_m, sb["dt"])
    if m > 1:
        STUDY[m] = compare(bg_m["vz"], analytic_background(sb["dt"], sb["nt"]), sb["dt"])
    print(f"refinement {m}: dx = {DX0 / m:.3f} m, nt = {sb['nt']}, background rel. L2 max "
          f"{STUDY[m]['l2'].max():.6f}, max |lag| {np.abs(STUDY[m]['lag']).max() * 1e3:.5f} ms; at the "
          f"target: lags {', '.join(f'{v * 1e3:+.4f}' for v in LONG[m]['lag'])} ms "
          f"({time.time() - tic:.0f} s so far)")

h = np.array([1.0 / m for m in REFINES[1:]])         # cell size relative to the tutorial grid


def predict(table, key, power_law):
    """Predict each trace's metric on the tutorial grid (h = 1) from the three finer grids only.

    power_law=True : fit e = C h^p (an error that vanishes as h -> 0); returns (prediction, p).
    power_law=False: fit e = L + C h^2 (a signed quantity); returns (prediction, L)."""
    y = np.stack([table[m][key] for m in REFINES[1:]])         # (3 grids, 3 traces)
    pred, extra = np.zeros(3), np.zeros(3)
    for k in range(3):
        if power_law:
            p, logc = np.polyfit(np.log(h), np.log(y[:, k]), 1)
            pred[k], extra[k] = np.exp(logc), p
        else:
            A = np.vstack([np.ones(3), h ** 2]).T
            (L, C), *_ = np.linalg.lstsq(A, y[:, k], rcond=None)
            pred[k], extra[k] = L + C, L
    return pred, extra


pred_bg, p_bg = predict(STUDY, "l2", True)
pred_bg_lag, _ = predict(STUDY, "lag", False)
pred_long_lag, _ = predict(LONG, "lag", False)
rate_p = np.max(np.abs(pred_long_lag) / LONG[1]["r"])     # s per m, the largest of the 3 paths
budget = {"background rel. L2": (pred_bg.max(), THR_BG_L2, 1.0, "-"),
          "background lag": (np.abs(pred_bg_lag).max(), THR_BG_LAG, 1e3, "ms")}
print("Error budget for the tutorial grid, predicted from the dx/2, dx/3, dx/4 grids only:")
for name, (b, thr, sc, unit) in budget.items():
    print(f"  {name:20s}: predicted {b * sc:8.4g}   frozen threshold {thr * sc:6.4g}  ({unit})")
print(f"  P timing error at the target (long paths): predicted lags "
      f"{', '.join(f'{v * 1e3:+.4f}' for v in pred_long_lag)} ms (measured on the tutorial grid: "
      f"{', '.join(f'{v * 1e3:+.4f}' for v in LONG[1]['lag'])} ms); rate {rate_p * 1e9:.3f} microseconds per km "
      f"-> used in section 7: 216 microseconds per km")
check("refinement_order",
      bool(np.all((p_bg > 1.5) & (p_bg < 2.5))),
      f"background error falls like h^p with p = {p_bg.min():.2f}..{p_bg.max():.2f}; expected 2 "
      f"(second-order leapfrog in time with dt proportional to dx, linear interpolation of the "
      f"staggered vz), accepted 1.5..2.5")
check("error_budget_consistent",
      all(2 * b <= thr * (1 + 1e-9) for b, thr, _, _ in budget.values()),
      "2 x predicted background error <= frozen threshold for both metrics")

# %% [markdown]
# ### Figure 6: grid refinement
#
# The waveform error of the direct wave (largest of the three traces) against the cell size,
# with the h^2 slope and the frozen threshold. The tutorial grid is the right-most point.

# %%
fig, a2 = plt.subplots(figsize=(6.4, 4.4))
hh = np.array([DX0 / m for m in REFINES])
e_bg = [STUDY[m]["l2"].max() for m in REFINES]
a2.loglog(hh, e_bg, "o-", color=C_NUM, lw=2, ms=8, label="direct wave vs analytic (max of 3)")
a2.loglog(hh, e_bg[-1] * (hh / hh[-1]) ** 2, color=C_ERR, ls=":", lw=1, label="slope h^2")
a2.axhline(THR_BG_L2, color=C_REF, lw=1.0, ls="--", label="frozen threshold")
a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a2.set_xticks(list(hh))
a2.set_xticklabels([f"{v:.3g}" for v in hh])
a2.set_xlabel("cell size dx (m)")
a2.set_ylabel("relative L2 error")
a2.set_title("Fig. 6  Background error under grid refinement")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig6_background_refinement.png")
plt.close(fig)

np.savez(OUT / "forward_traces.npz", t=t, background_vz=BG["vz"], target_vz=TG["vz"], scattered_vz=SC,
         scattered_vz_S1_at_R0_R1_R2=SC_C,
         background_vx=BG["vx"], target_vx=TG["vx"], analytic_background_vz=BG_REF,
         sources_m=SOURCES, receivers_m=RECEIVERS, target_m=TARGET)

# %% [markdown]
# ## 9. Summary
#
# * **Direct wave.** On the tutorial grid (14.4 cells per S wavelength and 25 per P wavelength at
#   f0, 8th-order space differences) the simulated vz of the explosive line source matches the
#   exact 2-D elastic solution in absolute units, without any rescaling, to 1.2 % in waveform and
#   0.036 ms in time (the time step is 0.55 ms, the period 50 ms). The error shrinks like dx^2 on
#   finer grids (measured order 2.00), and its size was predicted from the finer grids alone
#   (0.0124 predicted, 0.0124 measured).
# * **Timing.** Source and velocity receiver are each half a time step late, and the two half
#   steps cancel: row n of a velocity trace is v at n dt. Reading it half a step off either way
#   would cost 0.24 to 0.31 ms of time error and 3.8 to 4.8 % of waveform error.
# * **P and S signatures.** The explosion radiates only P; every S wave in the records was made by
#   the target. The P echo (1300 to 4700 times weaker than the direct wave) is on all three own
#   traces, and its moveout follows the straight rays to within 0.34 ms. How much converted S
#   comes back depends on the scattering angle: almost none straight back (own traces, 176 and
#   180 degrees), a strong converted echo at 121.5 degrees (the cross traces S1 -> R0, R2), where
#   its delay after the P echo follows the straight rays to within 0.35 ms (template: the clean P
#   echo at R1; phase rotation 0.2 degrees).
# * **Target - background is clean.** The absorbing layer depends only on the rock inside it, so
#   the target run and the background run share it, and the direct wave and its layer reflections
#   cancel exactly; the two mirror cross traces agree to round-off until the scattered wave's own
#   layer reflections arrive (474 ms).
# * **Limits.** This is a 2-D (line source, line target) model without a free surface. Real shots
#   are points in 3-D, and at the real ground surface an explosion also makes surface waves. This
#   tutorial checks the arrival times of the echoes, not their amplitudes.
#
# **Next tutorial:** `packages/geohawk-elastic/tutorials/elastic_iso/poststack_rtm.py` images the same point target.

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
