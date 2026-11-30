# %% [markdown]
# # GPR forward modelling in 2-D TM: one point target, three shots, one receiver per shot
#
# Runtime (CPU, measured): 82 s wall, linan-Precision-7670, 24 threads, 71e905b, 2026-10-18
#
# (Whole script on the CPU, library at 71e905b, where pde_type='tm' means 'tm_cpml_type3'; Devito's
# compile cache was warm (4 s of compiler CPU time); 441 s of CPU time summed over the 24 OpenMP
# threads; 0.36 GB peak memory; every check identical to the run with 'tm_cpml_type2'. On one GPU
# (RTX A4500, picked automatically; measured 2026-10-16 with the library at 2b55dd9, when 'tm' was
# 'tm_cpml_type2'): 79 s wall. The finer grids of section 8 take most of the time.)
#
# **Where this tutorial sits.** It is the first tutorial of the Maxwell (GPR) engine. You build a
# 25.6 m x 12.5 m section of dry sand with ONE small target in the middle, fire three radar shots
# (left, centre, right) one after the other, and record each shot at one receiver 0.8 m below
# its source: three traces. Then you check them:
#
# 1. the direct wave against the exact field of a line source in a homogeneous ground (a 2-D
#    Green's function you can write on paper), sample by sample, in absolute units;
# 2. the weak echo of the point target (target run minus background run) against the arrival
#    times predicted by straight rays from the source to the target and on to the receiver.
#
# The point is not only to make pictures. A simulation is only useful if you know *how wrong* it
# is, so this file measures the error and states the threshold it accepts, with the reason for
# that threshold, before calling a check "OK".
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers; you do not
# need the `jupytext` package). Everything it writes goes to `tutorials/_out/maxwell/`. It uses a
# GPU if a usable one is found, otherwise the CPU (section 2).
#
# **What you should know first:** Maxwell's equations at undergraduate level, the idea of a
# finite difference, and the Fourier transform.

# %% [markdown]
# ## 1. The physics: what "2-D TM" means
#
# GeoHawk's Maxwell engine solves Faraday's and Ampere's laws in a ground with permittivity
# eps (F/m), permeability mu (H/m) and conductivity sigma (S/m). Here sigma = 0 everywhere
# (a loss-free ground, so we do not discuss attenuation in this tutorial).
#
# We use a **2-D model**: nothing changes along the horizontal axis y (into the page). The grid
# then has length 1 along y, and the engine keeps only three field components, the
# **TM mode** of GeoHawk: the electric field E_y points out of the x-z plane, and the magnetic
# field (H_x, H_z) lies in the plane. With d/dy = 0 the equations are
#
#     mu  dH_x/dt =  dE_y/dz
#     mu  dH_z/dt = -dE_y/dx
#     eps dE_y/dt =  dH_x/dz - dH_z/dx - J_y
#
# E_y in V/m, H in A/m, J_y the source current density in A/m^2. (Careful: much of the GPR
# literature calls this same case "TE". Always check which field points out of the plane.)
#
# **The source is a line, not a point.** Because nothing changes along y, the source is an
# infinitely long wire carrying a current I(t) (in amperes) along y. Its wave spreads on
# cylinders, so the amplitude decays like 1/sqrt(r), not 1/r as for a 3-D antenna.
#
# **How the library feeds the source (read from its documentation and code):**
#
# * The waveform w(t) you pass is a current moment in A*m. The engine divides it by the volume of
#   one cell, dx*dy*dz, to get J_y. In 2-D this is a line current I(t) = w(t)/dy flowing through
#   one dx-by-dz cell. We set **dy = 1 m**, so the waveform is simply the line current in amperes.
# * **Timing.** Row n of the wavelet is used in the update that moves E_y from time n*dt to
#   (n+1)*dt, so it acts as the current at the middle of that step, t = (n + 1/2)*dt. Row n of
#   a recorded E_y trace is E_y at t = n*dt. So the current that really drives the model is the
#   wavelet *delayed by dt/2*. Our analytic reference must use the same delay; section 6
#   shows what happens if you forget it.
# * **Staggered grid** (Yee grid): E_y is stored on the grid nodes and H_x, H_z half a cell away,
#   and H half a time step away from E (like the leapfrog positions of a 1-D string simulation).
#   Sources and receivers here sit on E_y nodes, so no interpolation is involved.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where the simulation runs.
#
# **CPU or GPU?** GeoHawk does not run the time loop in Python. A compiler layer called Devito
# writes the update equations of section 1 as C code, compiles it and runs it, either on the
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
# The one public import of the Maxwell engine: the engine class, the material container, the
# grid, the absorbing layer, the acquisition (sources/receivers), snapshot settings and the result.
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
T_START_WALL = time.time()
T_START_CPU = time.process_time()

OUT = (REPO / "tutorials" / "_out" if REPO is not None else Path.cwd() / "_out")
(OUT / "maxwell").mkdir(parents=True, exist_ok=True)
# Keep every product out of version control: the folder ignores itself.
(OUT / ".gitignore").write_text("*\n")
OUT = OUT / "maxwell"

# Physical constants (CODATA 2018, the same values as scipy.constants).
EPS0 = 8.8541878128e-12      # vacuum permittivity, F/m
MU0 = 1.25663706212e-6       # vacuum permeability, H/m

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
# * Grid: 256 x 125 cells in (x, z), dx = dz = 10 cm, so the model is 25.6 m wide and 12.5 m deep.
#   x is horizontal, z points down, z = 0 is the top of the model. Absorbing layers (CPML, a
#   layer that swallows outgoing waves without reflecting them) of 20 cells (2 m) are added
#   *outside* the model on all four sides by the engine, so the top is not a free surface.
# * Background: dry sand, relative permittivity eps_r = 4, mu_r = 1, sigma = 0. Wave speed
#   v = c0/sqrt(eps_r mu_r) = 0.15 m/ns.
# * Wavelet: Ricker, peak frequency f0 = 100 MHz, peak at t = 1.5/f0 = 15 ns. The wavelength at f0
#   is 0.15/0.1 = 1.5 m = 15 cells.
# * Target: **one grid node** at cell (128, 62), i.e. x = 12.80 m, z = 6.20 m, with eps_r = 4.8
#   (+20 %) and mu_r = 1.05 (+5 %). z = 62 is the exact centre of the 125 rows 0..124; the 256
#   columns have no single middle node, and we take x = 128, the right one of the two. The target
#   is a point in the x-z section (a thin line along y in the real world), not a disc or a cylinder.
# * Three sources, left / centre / right, at 1/6, 1/2 and 5/6 of the width: x = 43, 128, 213 cells
#   (42.67 and 213.33 rounded), i.e. 4.30, 12.80, 21.30 m, all at z = 2 cells (0.20 m), fired one
#   at a time. The centre source S1 is directly above the target.
# * **One receiver per shot**, 8 cells (0.80 m, about half a wavelength) directly below its source:
#   shot k is recorded only at receiver k. 3 shots x 1 receiver = 3 traces. R1 lies on the
#   straight path between S1 and the target: the wave from S1 passes R1 on its way down, and the
#   echo passes it again on its way up.
# * Numerics: 8th-order accurate space differences (space_order = 8), the time step half of the
#   largest stable one.
#
# All positions are given in metres below; the cell numbers only explain where they come from.

# %%
DX0 = 0.10                       # tutorial grid spacing dx = dz, m (15 cells per wavelength at f0)
NX0, NZ0 = 256, 125              # tutorial grid size in cells (x, z): 25.6 m x 12.5 m
DY = 1.0                         # spacing of the invariant axis, m (=1 so that waveform = line current in A)
EPS_R_BG, MU_R_BG = 4.0, 1.0     # background relative permittivity and permeability
D_EPS_R, D_MU_R = 0.8, 0.05      # target contrast: eps_r 4 -> 4.8, mu_r 1 -> 1.05
TARGET_CELL = (128, 62)          # the one target node: z = 62 is the exact centre of 0..124;
                                 # x = 128 is the right one of the two central nodes 127, 128
TARGET = np.array([TARGET_CELL[0] * DX0, TARGET_CELL[1] * DX0])   # (x, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 2 cells = 0.2 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 10 cells = 1.0 m: 8 cells (0.8 m, ~half a wavelength) below each source
STATION_X_CELLS = (43, 128, 213) # 1/6, 1/2, 5/6 of the width (42.67 -> 43, 128, 213.33 -> 213)
SOURCES = np.array([[ix * DX0, SOURCE_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])      # m
RECEIVERS = np.array([[ix * DX0, RECEIVER_DEPTH_CELLS * DX0] for ix in STATION_X_CELLS])  # m
# shot k is recorded only by receiver k (the one right below it)
F0 = 100e6                       # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 2.0              # absorbing layer thickness, m (20 cells on the tutorial grid)
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT = 0.5                    # dt = 0.5 x the largest stable time step

V_BG = 1.0 / np.sqrt(EPS_R_BG * EPS0 * MU_R_BG * MU0)         # background speed, m/s
EPS_BG, MU_BG = EPS_R_BG * EPS0, MU_R_BG * MU0                # absolute values, F/m and H/m


def dist(p, q):
    """Distance in metres between two (x, z) points."""
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def t_direct(k):
    """Straight-ray travel time (s) of the direct wave, source k -> receiver k."""
    return dist(SOURCES[k], RECEIVERS[k]) / V_BG


def t_echo(k):
    """Straight-ray travel time (s) of the target echo, source k -> target -> receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / V_BG


# Record length: the latest event we analyse is the target echo of the longest path.
# Wavelet peak (1.5/f0) + longest echo travel time + 3/f0 for the wavelet's tail.
T_ECHO_MAX = max(t_echo(k) for k in range(3))
T_RECORD = T_PEAK + T_ECHO_MAX + 3.0 / F0
print(f"background speed {V_BG / 1e9:.4f} m/ns; wavelength at f0 {V_BG / F0:.3f} m "
      f"= {V_BG / F0 / DX0:.1f} cells")
print(f"longest echo path travel time {T_ECHO_MAX * 1e9:.2f} ns; record length {T_RECORD * 1e9:.2f} ns")
for k in range(3):
    print(f"  shot {k}: source ({SOURCES[k, 0]:.2f}, {SOURCES[k, 1]:.2f}) m -> receiver "
          f"({RECEIVERS[k, 0]:.2f}, {RECEIVERS[k, 1]:.2f}) m: direct {t_direct(k) * 1e9:6.2f} ns, "
          f"echo {t_echo(k) * 1e9:6.2f} ns")


def staggered_weight_sum(order):
    """Sum of |c_k| of the staggered finite-difference first derivative of the given (even) order.

    The weights c_k (k = 1..order/2) of df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx
    follow from matching the Taylor series: sum_k c_k (2k-1)^(2j-1) = 1 for j = 1, 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return float(np.abs(np.linalg.solve(A, rhs)).sum())


def make_setup(refine=1, with_target=False):
    """Build grid, materials and time axis for one model.

    Parameters
    ----------
    refine : int
        Refinement factor m. The cell size is dx = 10 cm / m; m = 1 is the tutorial grid. The finer
        grids (m = 2, 3, 4) are used only for the background model, in section 8.
    with_target : bool
        True: put the one-node target (eps_r 4.8, mu_r 1.05) at node (128, 62); tutorial grid only.
        False: homogeneous background.

    Returns
    -------
    dict with 'grid', 'materials', 'dx', 'dt', 'nt', 'pml', 'eps', 'mu'.
    """
    dx = DX0 / refine
    nx, nz = NX0 * refine, NZ0 * refine
    shape = (nx, 1, nz)
    # Largest stable time step of the staggered scheme in 2-D:
    # dt_max = dx / (v * sqrt(2)) / S, S being the sum of the magnitudes of the staggered
    # derivative weights (S = 1, 7/6, 1.2863 for orders 2, 4, 8). We use half of it.
    dt = COURANT * dx / (V_BG * np.sqrt(2.0)) / staggered_weight_sum(SPACE_ORDER)
    nt = int(np.ceil(T_RECORD / dt)) + 1
    eps = np.full(shape, EPS_BG)
    mu = np.full(shape, MU_BG)
    if with_target:
        if refine != 1:
            raise ValueError("the target model is defined on the tutorial grid only (refine=1)")
        eps[TARGET_CELL[0], 0, TARGET_CELL[1]] = (EPS_R_BG + D_EPS_R) * EPS0   # the ONE target node
        mu[TARGET_CELL[0], 0, TARGET_CELL[1]] = (MU_R_BG + D_MU_R) * MU0
    materials = MaterialGrid(epsilon=eps, mu=mu, sigma=np.zeros(shape), spacing=(dx, DY, dx))
    grid = Grid(shape=shape, spacing=(dx, DY, dx), nt=nt, dt=dt)
    pml = PMLParams(width=int(round(PML_THICKNESS / dx)), faces=("x-", "x+", "z-", "z+"))
    return {"grid": grid, "materials": materials, "dx": dx, "dt": dt, "nt": nt, "pml": pml,
            "eps": eps, "mu": mu}


def ricker_line_current(dt, nt):
    """The source waveform, rows n = 0..nt-1 at t = n*dt: a Ricker wavelet of peak 1 A
    (line current, because dy = 1 m), peak at 1.5/f0."""
    return create_ricker_wavelet(center_frequency=F0, time_step=dt, num_samples=nt,
                                 dtype=np.float64)


def run_three_shots(setup, snapshot_levels=None, snapshot_shot=1):
    """Fire the three shots one after the other; shot k is recorded at receiver k only.

    Returns
    -------
    traces : ndarray, shape (3 shots, nt), E_y in V/m at the shot's receiver; row n is t = n*dt.
    snaps : ndarray (n_levels, nx, nz) of E_y (V/m) for shot ``snapshot_shot``, interior only,
            or None.
    """
    dt, nt = setup["dt"], setup["nt"]
    engine = MaxwellDevito(setup["grid"], setup["materials"], pde_type="tm",
                           space_order=SPACE_ORDER, pml=setup["pml"], dtype="float64")
    w = ricker_line_current(dt, nt)
    traces, snaps = [], None
    for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
        src = AcquisitionPhysicalSpace(locations=[[s[0], 0.0, s[1]]],
                                       waveforms={"Ey": w[:, None]}, dt=dt, nt=nt)
        rec = AcquisitionPhysicalSpace(locations=[[r[0], 0.0, r[1]]],
                                       waveforms={"Ey": np.zeros((nt, 1))}, dt=dt, nt=nt)
        kw = {}
        if snapshot_levels is not None and k == snapshot_shot:
            kw["wavefield_extractions"] = [WavefieldParams(
                components=["Ey"], time_snapshot_indexes=list(snapshot_levels),
                spatial_step_interval=(1, 1, 1), storage="memory")]
        with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
            res = engine.forward_propagation(sparse_injections=[src], sparse_extractions=[rec], **kw)
        traces.append(np.asarray(res.sparse_extractions[0].waveforms["Ey"], dtype=np.float64)[:, 0])
        if kw:
            # snapshots come back on the padded grid; cut the absorbing layer away
            p = setup["pml"].width
            raw = np.asarray(res.wavefield_extractions[0]["Ey"], dtype=np.float64)
            snaps = raw.reshape(raw.shape[0], raw.shape[-2], raw.shape[-1])[:, p:-p, p:-p]
    return np.stack(traces), snaps


# Check the model and the acquisition before simulating anything.
S1 = make_setup(1, with_target=True)
changed = np.argwhere((S1["eps"][:, 0, :] != EPS_BG) | (S1["mu"][:, 0, :] != MU_BG))
below = RECEIVERS - SOURCES                          # receiver position minus its source, m
all_points = np.vstack([SOURCES, RECEIVERS])
n_distinct = len({(round(p[0], 6), round(p[1], 6)) for p in all_points})
check("model_geometry",
      changed.shape[0] == 1 and tuple(changed[0]) == TARGET_CELL and len(SOURCES) == 3
      and len(RECEIVERS) == 3 and np.allclose(below[:, 0], 0.0)
      and np.allclose(below[:, 1], (RECEIVER_DEPTH_CELLS - SOURCE_DEPTH_CELLS) * DX0)
      and np.allclose(SOURCES[1, 0], TARGET[0]) and n_distinct == 6,
      f"non-background nodes={changed.tolist()}, 3 shots x 1 receiver = 3 traces, each receiver "
      f"{below[0, 1]:.2f} m directly below its source, S1 above the target, distinct positions="
      f"{n_distinct}/6")
print(f"tutorial grid: dt = {S1['dt'] * 1e12:.2f} ps, nt = {S1['nt']}, "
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
# (default 0), the number of time steps `nt` and the time step `dt` in s. A 2-D TM model is a grid
# with ny = 1; dy (here 1 m) is the thickness that turns the source's current moment into a line
# current (section 1). You make it yourself (in `make_setup`); the engine makes its own padded copy.
# Station coordinates are absolute: node (i, j, k) sits at origin + (i dx, j dy, k dz), and every
# source and receiver position is given in these same coordinates, `origin` included.

# %%
g = S1["grid"]
print(f"Grid: shape {g.shape} nodes (x, y, z), spacing {g.spacing} m, origin {g.origin} m, "
      f"nt = {g.nt} steps of dt = {g.dt * 1e12:.2f} ps -> {g.nt * g.dt * 1e9:.1f} ns")

# %% [markdown]
# ### MaterialGrid: the ground model
#
# `MaterialGrid(epsilon=..., mu=..., sigma=..., spacing=...)` holds three arrays of shape
# (nx, ny, nz), one value per grid node: the permittivity epsilon in F/m (eps_r times
# eps0 = 8.854e-12 F/m), the permeability mu in H/m (mu_r times mu0 = 1.2566e-6 H/m) and the
# conductivity sigma in S/m. Its spacing must equal the grid's. You make it yourself (in
# `make_setup`), here with one node changed for the target.

# %%
mat = S1["materials"]
print(f"MaterialGrid: epsilon {mat.epsilon.shape} F/m, eps_r from {mat.epsilon.min() / EPS0:.2f} to "
      f"{mat.epsilon.max() / EPS0:.2f}; mu {mat.mu.shape} H/m, mu_r from {mat.mu.min() / MU0:.2f} to "
      f"{mat.mu.max() / MU0:.2f}; sigma {mat.sigma.shape} S/m, max {mat.sigma.max():.1f}")
print("node(s) that differ from the background:",
      np.argwhere(mat.epsilon[:, 0, :] != EPS_BG).tolist(), "(x, z) index")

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
print(f"PMLParams: width {pml.width} cells = {pml.width * DX0:.1f} m, faces {pml.faces}, "
      f"R_0 = {pml.R_0}, power = {pml.power}")
with contextlib.redirect_stdout(io.StringIO()):          # building the engine runs nothing yet
    _eng = MaxwellDevito(S1["grid"], S1["materials"], pde_type="tm", space_order=SPACE_ORDER,
                         pml=pml, dtype="float64")
print(f"your grid: shape {S1['grid'].shape} nodes; the engine's padded copy: shape {_eng.grid.shape} "
      f"nodes (+{pml.width} on each of the faces {pml.faces})")
# pde_type='tm' is the short name that floats to one 2-D TM type. Since 2026-10-18 that is 'tm_cpml_type3': the
# CPML memory lives on the absorbing layer only, and E_y, H_x, H_z are kept on ONE time slot -- a forward
# run only ever needs the current level, so the result is bitwise that of 'tm_cpml_type2' with less memory.
print(f"pde_type='tm' resolves to {_eng.pde_type!r} (fields on one time slot: half the field memory)")
del _eng

# %% [markdown]
# ### AcquisitionPhysicalSpace: sources and receivers
#
# One container type is used for both. `locations` is an array (n_points, 3) of positions
# (x, y, z) in m (y = 0 in 2-D); `waveforms` is a dictionary {field component: array (nt,
# n_points)}; `dt`, `nt` must match the grid, and `t0` (default 0 s) is the time of row 0.
# * As a SOURCE it is passed to `forward_propagation(sparse_injections=[...])`; the component is
#   the antenna polarisation ('Ey' here) and the waveform the current moment in A*m (section 1).
# * As a RECEIVER it is passed to `sparse_extractions=[...]` with zero waveforms; the engine
#   returns a copy with the recorded field filled in (E_y in V/m, row n at t = n*dt).
#
# "Physical space" means positions are given in metres, not as cell indices; a point between
# nodes would be interpolated (ours are all on E_y nodes).

# %%
_w = ricker_line_current(S1["dt"], S1["nt"])
_src = AcquisitionPhysicalSpace(locations=[[SOURCES[1, 0], 0.0, SOURCES[1, 1]]],
                                waveforms={"Ey": _w[:, None]}, dt=S1["dt"], nt=S1["nt"])
_rec = AcquisitionPhysicalSpace(locations=[[RECEIVERS[1, 0], 0.0, RECEIVERS[1, 1]]],
                                waveforms={"Ey": np.zeros((S1["nt"], 1))}, dt=S1["dt"], nt=S1["nt"])
for label, acq in (("source of shot 1", _src), ("receiver of shot 1", _rec)):
    print(f"{label}: locations {acq.locations.tolist()} m, waveforms "
          f"{ {k: v.shape for k, v in acq.waveforms.items()} } (nt, n_points), dt = {acq.dt * 1e12:.2f} ps, "
          f"nt = {acq.nt}, t0 = {acq.t0} s")

# %% [markdown]
# ### WavefieldParams: snapshots of the whole field
#
# `WavefieldParams(components=[...], time_snapshot_indexes=[...], spatial_step_interval=(1, 1, 1),
# storage="memory")` asks for pictures of whole field components at chosen time steps (step n is
# t = n*dt for E; the indexes must be in increasing order). `spatial_step_interval` keeps every
# k-th node (1 = all) and `storage="memory"` returns the arrays instead of writing files. It is
# passed to `forward_propagation(wavefield_extractions=[...])`; the frames come back on the padded
# grid (see PMLParams), as an array (n_snapshots, nx_padded, nz_padded) in V/m.

# %%
_wp = WavefieldParams(components=["Ey"], time_snapshot_indexes=[100, 200],
                      spatial_step_interval=(1, 1, 1), storage="memory")
print(f"WavefieldParams: components {_wp.components}, steps {[int(n) for n in _wp.time_snapshot_indexes]} "
      f"(t = {[round(float(n * S1['dt'] * 1e9), 2) for n in _wp.time_snapshot_indexes]} ns), stride "
      f"{_wp.spatial_step_interval}, storage {_wp.storage!r}; each frame will be "
      f"{(S1['grid'].shape[0] + 2 * pml.width, S1['grid'].shape[2] + 2 * pml.width)} (padded x, z)")

# %% [markdown]
# ### SimulationResult: what a simulation returns
#
# Every simulation verb returns one `SimulationResult`. Each field is filled only if you asked for
# that output, and stays None otherwise. For `forward_propagation` here:
# * `sparse_extractions[i]`: a copy of your i-th receiver container with `waveforms['Ey']` of
#   shape (nt, n_receivers) filled in, V/m;
# * `wavefield_extractions[i]`: a dictionary {component: array (n_snapshots, nx_padded,
#   nz_padded)}, V/m, for the i-th WavefieldParams;
# * `wall_time`: the run time in s.
# The other fields belong to other verbs (e.g. `image` for imaging, `checkpoints` for
# re-computing the wavefield backwards).

# %%
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])
print("an empty result (nothing requested):", {k: v for k, v in vars(SimulationResult()).items()})

# %% [markdown]
# ### Figure 1: model and acquisition
#
# The target is a single 10 cm cell, far too small to see at full scale, so the panel below the
# model zooms on it. Grey lines mark every 5th cell (single cells are too thin to draw at this
# scale; the zoom shows them). The dotted lines are the straight rays source -> target ->
# receiver used for the arrival times; note that R1 lies on the ray from S1 to the target.

# %%
fig = plt.figure(figsize=(11.0, 8.0))
ax = fig.add_axes([0.07, 0.42, 0.90, 0.46])          # main panel: the whole model
ins = fig.add_axes([0.41, 0.09, 0.22, 0.25])         # zoom on the target, BELOW the main panel
epsr = S1["eps"][:, 0, :].T / EPS0
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ax.plot(SOURCES[:, 0], SOURCES[:, 1], "v", ms=10, color=C_REF, label="sources (fired one at a time)")
ax.plot(RECEIVERS[:, 0], RECEIVERS[:, 1], "^", ms=10, color=C_NUM, label="receivers (one per shot, 0.8 m below it)")
ax.plot(*TARGET, "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
    ax.annotate(f"S{k} ({s[0]:.2f}, {s[1]:.2f}) m", s, xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.annotate(f"R{k} ({r[0]:.2f}, {r[1]:.2f}) m", r, xytext=(8, 0), textcoords="offset points",
                ha="left", va="center", fontsize=8)
    ax.plot([s[0], TARGET[0], r[0]], [s[1], TARGET[1], r[1]], lw=0.8, ls=":", color=C_ERR)
ax.annotate(f"target ({TARGET[0]:.2f}, {TARGET[1]:.2f}) m", TARGET, xytext=(10, -4),
            textcoords="offset points", ha="left", va="top", fontsize=8)
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], -0.06)
ax.xaxis.tick_top()                                   # x axis on top, as on a depth section
ax.xaxis.set_label_position("top")
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Dry sand, eps_r = 4, with one target node (eps_r = 4.8, mu_r = 1.05); "
             f"grid {NX0} x {NZ0} cells of {DX0 * 100:.0f} cm\n(grey lines every 5 cells; single cells "
             "are shown in the zoom); dotted: straight rays source -> target -> receiver",
             fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
# make the grid visible: thin lines on the cell boundaries (each node sits in the middle of a cell)
ax.grid(False)
for i in range(0, NX0 + 1, 5):                        # every 5th cell boundary (single cells
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)   # are too thin to draw at this scale)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
# scale bar: one background wavelength at the peak frequency
lam = V_BG / F0
xb0, zb = 0.06 * NX0 * DX0, 0.77 * NZ0 * DX0          # lower left, clear of rays and leader lines
ax.plot([xb0, xb0 + lam], [zb, zb], color="k", lw=3, solid_capstyle="butt", zorder=3)
ax.text(xb0, zb - 0.8 * DX0, f"one wavelength at {F0 / 1e6:.0f} MHz:\n{lam:.2f} m "
        f"= {lam / DX0:.0f} cells", ha="left", va="bottom", fontsize=8, zorder=3,
        bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.5))
zoom = 3                                              # half-width of the zoom, in cells
x0, x1 = TARGET[0] - zoom * DX0, TARGET[0] + zoom * DX0
z0, z1 = TARGET[1] - zoom * DX0, TARGET[1] + zoom * DX0
ins.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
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
               f"{DX0 * 100:.0f} cm x {DX0 * 100:.0f} cm",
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
# point target alone, without the much stronger direct wave. We also save snapshots of the
# whole E_y field for the centre shot.

# %%
S0 = make_setup(1)
DT, NT = S0["dt"], S0["nt"]
t = np.arange(NT) * DT                            # time of row n of an E_y trace, s
t_hit = T_PEAK + dist(SOURCES[1], TARGET) / V_BG  # wavelet peak reaches the target (centre shot)
# snapshot times, in increasing order as the engine requires: just before and just after the
# direct wave passes the target, and when the echo reaches the receiver R1
SNAP_TIMES = [t_hit - 0.3 / F0, t_hit + 0.75 / F0, t_hit + 3.5 / F0]
SNAP_LEVELS = [int(round(ts / DT)) for ts in SNAP_TIMES]

tic = time.time()
BG, SNAP_BG = run_three_shots(S0, SNAP_LEVELS)
TG, SNAP_TG = run_three_shots(S1, SNAP_LEVELS)
print(f"background + target, 3 shots each: {time.time() - tic:.1f} s wall")
SC = TG - BG                                      # scattered field, (3 shots, nt), V/m

# %% [markdown]
# ### Figure 2: the wavelet and snapshots of the wave
#
# Top: the source current and its spectrum. The highest useful frequency is about 2.5 f0 =
# 250 MHz, where the wavelength is 0.6 m = 6 cells: our 8th-order grid still resolves it.
# Below: E_y for the centre shot. The top row shows the total field as the direct wave passes the
# target; the bottom row shows only the scattered field (target - background), a small circular
# wave that starts at the target, about a thousand times weaker than the direct wave.

# %%
w_plot = ricker_line_current(DT, NT)
spec = np.abs(np.fft.rfft(w_plot, 8 * NT))
freq = np.fft.rfftfreq(8 * NT, DT)
fig = plt.figure(figsize=(12.0, 10.0))
gs = fig.add_gridspec(3, 2, height_ratios=[0.7, 1.0, 1.0])
a1 = fig.add_subplot(gs[0, 0])
a1.plot((t + DT / 2) * 1e9, w_plot, color=C_NUM)
a1.set_xlim(0, 3.0 / F0 * 1e9)
a1.set_xlabel("time t (ns)  [row n acts at (n + 1/2) dt]")
a1.set_ylabel("line current I (A)")
a1.set_title(f"Ricker line current, f0 = {F0 / 1e6:.0f} MHz")
a2 = fig.add_subplot(gs[0, 1])
a2.plot(freq / 1e6, spec / spec.max(), color=C_NUM)
a2.axvline(F0 / 1e6, color=C_ERR, lw=0.8, ls="--")
a2.axvline(2.5 * F0 / 1e6, color=C_ERR, lw=0.8, ls=":")
a2.set_xlim(0, 4.0 * F0 / 1e6)
a2.set_xlabel("frequency (MHz)")
a2.set_ylabel("normalised amplitude")
a2.set_title("Spectrum (dashed: f0, dotted: 2.5 f0)")
ext = [0, (NX0 - 1) * DX0, (NZ0 - 1) * DX0, 0]
panels = [("total E_y", SNAP_TG[0], SNAP_TIMES[0]), ("total E_y", SNAP_TG[1], SNAP_TIMES[1]),
          ("scattered E_y", SNAP_TG[1] - SNAP_BG[1], SNAP_TIMES[1]),
          ("scattered E_y", SNAP_TG[2] - SNAP_BG[2], SNAP_TIMES[2])]
for n, (lab, img, ts) in enumerate(panels):
    a = fig.add_subplot(gs[1 + n // 2, n % 2])
    vmax = np.abs(img).max()
    im = a.imshow(img.T, extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="upper")
    a.plot(SOURCES[1, 0], SOURCES[1, 1], "v", color=C_REF, ms=6)
    a.plot(RECEIVERS[1, 0], RECEIVERS[1, 1], "^", color=C_NUM, ms=5)
    a.plot(*TARGET, "o", mfc="none", mec="k", ms=6)
    a.set_title(f"{lab}, centre shot, t = {ts * 1e9:.1f} ns")
    a.set_xlabel("x (m)")
    a.set_ylabel("z (m)")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, shrink=0.85)
    cb.set_label("V/m", fontsize=8)
    cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig2_wavelet_snapshots.png")
plt.close(fig)

# %% [markdown]
# ## 5. Theory: the field of a line source in a homogeneous ground
#
# For a time dependence exp(+j omega t) (the electrical-engineering convention, which matches
# numpy's FFT pair: `rfft` uses exp(-j omega t) to analyse, so `irfft` builds the signal from
# exp(+j omega t)), the electric field of an infinitely long line current I(omega) along y in a
# homogeneous, loss-free, unbounded medium is
#
#     E_y(rho, omega) = -(omega mu / 4) * H0^(2)(k rho) * I(omega),     k = omega / v
#
# rho is the distance from the line (m), H0^(2) the Hankel function of the second kind and
# order 0 (an outgoing cylindrical wave in this convention). Source: C. A. Balanis, *Advanced
# Engineering Electromagnetics*, 2nd ed., Wiley 2012, Section 11.2 (electric line source):
# E_z = -(beta^2 I_e / (4 omega eps)) H0^(2)(beta rho), which is the same formula because
# beta^2 / (omega eps) = omega mu. Hankel functions: NIST DLMF, Section 10.2 (definition) and
# 10.6.3 (d H0/dx = -H1). In the time domain it is the convolution with the 2-D Green's function
# 1 / (2 pi sqrt(t^2 - rho^2/v^2)) for t > rho/v: a pulse with a long 1/t tail, unlike in 3-D.
#
# Conditions for this formula, and how the simulation meets them:
#
# * homogeneous, loss-free, unbounded: background model; the absorbing layer replaces "unbounded"
#   (it is not perfect, a small reflection is part of the measured error);
# * line source of zero width: the engine spreads I over one dx*dz cell; seen from 8 cells away
#   (our receivers) this is equivalent to a line, up to the grid error;
# * the current is the wavelet delayed by dt/2 (section 1). We evaluate the Ricker formula at
#   t - dt/2 and use exactly the same sampling dt as the simulation;
# * same units: I in A (dy = 1 m), E_y in V/m. **No trace is rescaled or shifted to fit.**
#
# We compute E_y(rho, omega) for each frequency of the FFT, multiply by the spectrum of the
# current and transform back. The time axis is zero-padded to 8 times the record so that the
# periodic FFT does not wrap the late tail onto the start.

# %%
def ricker(tt):
    """Ricker wavelet value at times tt (s): (1 - 2 a) exp(-a), a = (pi f0 (tt - 1.5/f0))^2."""
    a = (np.pi * F0 * (tt - T_PEAK)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def analytic_background(dt, nt, current_delay):
    """Analytic E_y (V/m) at receiver k for shot k, shape (3 shots, nt)."""
    npad = 8 * nt
    tt = np.arange(npad) * dt
    current = ricker(tt - current_delay) / DY             # line current I = w / dy, in A (w in A*m)
    I_f = np.fft.rfft(current)                             # spectrum of the line current
    omega = 2 * np.pi * np.fft.rfftfreq(npad, dt)          # angular frequency, rad/s
    k = omega / V_BG                                       # wavenumber, 1/m
    pos = k > 0                                            # skip omega = 0 (no DC in a Ricker)
    out = np.zeros((3, nt))
    for shot in range(3):
        rho = dist(SOURCES[shot], RECEIVERS[shot])
        G = np.zeros(k.shape, dtype=complex)
        G[pos] = -(omega[pos] * MU_BG / 4.0) * hankel2(0, k[pos] * rho)   # E_y per ampere
        out[shot] = np.fft.irfft(G * I_f, npad)[:nt]
    return out


BG_REF = analytic_background(DT, NT, DT / 2)          # with the engine's half-step delay
BG_REF_NO_DELAY = analytic_background(DT, NT, 0.0)    # the same, if you forgot the half step

# %% [markdown]
# ## 6. Check 1: background simulation against the analytic line-source field
#
# How we compare:
#
# * **Absolute size first.** We print the L2 norm (square root of the sum of squares, V/m) of the
#   numerical and analytic traces. Both must be clearly non-zero before any ratio means anything.
# * **Time window.** The direct wave arrives at t_d = |r - s| / v (here 0.8 m / 0.15 m/ns =
#   5.3 ns); the wavelet peak comes 1.5/f0 later. We compare in the window
#   t_d <= t <= t_d + 4/f0 (40 ns), which holds the whole pulse and the start of its 2-D tail.
#   (The background model has no target, so no echo can fall in it. The small reflection from the
#   absorbing layer above the source does arrive inside the window; it is part of the error.)
# * **Arrival-time difference.** The time shift that best aligns the numerical with the analytic
#   trace (the maximum of their cross-correlation, refined between samples by a parabola), in
#   picoseconds. Positive = the simulation is late.
# * **Waveform error.** Relative L2 error ||numerical - analytic|| / ||analytic|| in the window.
#   It compares amplitude AND phase together: a 10 % amplitude error or a phase error of
#   0.1 rad at f0 both give about 0.1.
#
# **Thresholds and where they come from.** There is no published tolerance for exactly this
# set-up, so the thresholds come from an error budget. Before writing these checks we ran the
# same comparison on grids 2, 3 and 4 times finer (same physical model, same Courant number;
# section 8 repeats that study), fitted error = C h^p (p came out 2.00, the order of the
# second-order time stepping), predicted the error on the tutorial grid from the fine grids only,
# and froze **threshold = 2 x prediction**, rounded up. The factor 2 covers the uncertainty of the
# extrapolation to a coarse grid. The thresholds were not tuned to the errors measured here.
# They are student thresholds for this one model, not library regression tolerances.

# %%
THR_BG_L2 = 0.02        # predicted 0.0051 on the tutorial grid by the dx/2, dx/3, dx/4 study
THR_BG_LAG = 20e-12     # s; predicted 5.9 ps


def window(dt, nt, t_arr):
    """Boolean mask of the samples t_arr <= n*dt <= t_arr + 4/f0."""
    tt = np.arange(nt) * dt
    return (tt >= t_arr) & (tt <= t_arr + 4.0 / F0)


def lag(x, y, dt):
    """Time (s) by which trace x is late with respect to trace y (cross-correlation peak)."""
    cc = np.correlate(x, y, "full")
    i = int(np.argmax(cc))
    frac = 0.0
    if 0 < i < len(cc) - 1:
        frac = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1])
    return (i - (len(y) - 1) + frac) * dt


def compare(num, ref, dt):
    """Norms, arrival-time differences and relative L2 errors of the 3 direct-wave traces.

    Returns a dict of (3,) arrays: 'n_num', 'n_ref' (V/m), 'lag' (s), 'l2' (dimensionless)."""
    out = {key: np.zeros(3) for key in ("n_num", "n_ref", "lag", "l2")}
    for k in range(3):
        m = window(dt, num.shape[1], t_direct(k))
        x, y = num[k, m], ref[k, m]
        out["n_num"][k] = np.linalg.norm(x)
        out["n_ref"][k] = np.linalg.norm(y)
        out["lag"][k] = lag(x, y, dt)
        out["l2"][k] = np.linalg.norm(x - y) / np.linalg.norm(y)
    return out


CMP_BG = compare(BG, BG_REF, DT)
print("Background: numerical vs analytic line-source field (window t_d .. t_d + 4/f0)")
print("  shot -> receiver |   ||num|| V/m   ||ref|| V/m | lag (ps) | rel. L2")
for k in range(3):
    print(f"   S{k} -> R{k}         | {CMP_BG['n_num'][k]:12.4e} {CMP_BG['n_ref'][k]:12.4e} |"
          f" {CMP_BG['lag'][k] * 1e12:8.2f} | {CMP_BG['l2'][k]:.5f}")
floor = 1e-6 * CMP_BG["n_ref"].max()
check("background_signal_nonzero",
      CMP_BG["n_num"].min() > floor and CMP_BG["n_ref"].min() > floor,
      f"min ||num|| = {CMP_BG['n_num'].min():.3e} V/m, min ||ref|| = {CMP_BG['n_ref'].min():.3e} V/m "
      f"(floor {floor:.1e})")
check("background_arrival_time", np.abs(CMP_BG["lag"]).max() <= THR_BG_LAG,
      f"max |lag| = {np.abs(CMP_BG['lag']).max() * 1e12:.2f} ps <= {THR_BG_LAG * 1e12:.0f} ps "
      f"(dt = {DT * 1e12:.1f} ps, period 1/f0 = {1e9 / F0:.0f} ns)")
check("background_waveform_L2", CMP_BG["l2"].max() <= THR_BG_L2,
      f"max rel. L2 = {CMP_BG['l2'].max():.5f} (min {CMP_BG['l2'].min():.5f}) <= {THR_BG_L2}")

# The half-step delay is not a detail: without it the reference is dt/2 too early.
CMP_BG_ND = compare(BG, BG_REF_NO_DELAY, DT)
print(f"without the dt/2 source delay the lags would be {CMP_BG_ND['lag'].min() * 1e12:.1f} .. "
      f"{CMP_BG_ND['lag'].max() * 1e12:.1f} ps and the rel. L2 up to {CMP_BG_ND['l2'].max():.4f}")
check("time_zero_half_step",
      bool(np.all(np.abs(CMP_BG["lag"]) < np.abs(CMP_BG_ND["lag"]))),
      "every trace is closer in time to the reference WITH the dt/2 current delay than without it")

# %% [markdown]
# ### Figures 3 and 4: the three background traces and their errors
#
# Figure 3 overlays the simulation (solid) and the theory (dashed). Figure 4 shows their
# difference, on its own scale. The grey band is the comparison window. The three traces are
# the same physics (same 0.8 m source-receiver distance in a homogeneous ground), so they agree
# with each other too. Where does the remaining error come from? Mostly **numerical dispersion**:
# on a grid, waves travel at a slightly wrong speed that depends on frequency. Two effects
# compete: the space differences make short waves too slow, the leapfrog time stepping makes
# them too fast. With 8th-order space differences the time stepping wins, so the simulated pulse
# arrives a few picoseconds EARLY (negative lag). A smaller part is the imperfect absorbing
# layer just above the source.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
fig4, axs4 = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
fig.suptitle("Fig. 3  Background E_y: simulation (solid) vs analytic line-source field (dashed)")
fig4.suptitle("Fig. 4  Background error: simulation minus analytic")
for k in range(3):
    td = t_direct(k)
    for a in (axs[k], axs4[k]):
        a.axvspan(td * 1e9, (td + 4 / F0) * 1e9, color=C_ERR, alpha=0.08, lw=0)
        a.set_xlim(0, (td + 6 / F0) * 1e9)
        a.set_title(f"S{k} -> R{k} (x = {SOURCES[k, 0]:.2f} m, 0.8 m below)")
        a.set_xlabel("time (ns)")
    axs[k].plot(t * 1e9, BG[k], color=C_NUM, lw=1.4, label="simulation")
    axs[k].plot(t * 1e9, BG_REF[k], color=C_REF, lw=1.2, ls="--", label="analytic")
    axs[k].text(0.98, 0.05, f"lag {CMP_BG['lag'][k] * 1e12:.1f} ps\nrel. L2 {CMP_BG['l2'][k]:.4f}",
                transform=axs[k].transAxes, ha="right", va="bottom", fontsize=8)
    axs4[k].plot(t * 1e9, BG[k] - BG_REF[k], color=C_ERR, lw=1.0)
    axs4[k].text(0.98, 0.05, f"rel. L2 {CMP_BG['l2'][k]:.4f}",
                 transform=axs4[k].transAxes, ha="right", va="bottom", fontsize=8)
axs[0].set_ylabel("E_y (V/m)")
axs4[0].set_ylabel("E_y difference (V/m)")
axs[0].legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig3_background_vs_analytic.png")
fig4.tight_layout()
fig4.savefig(OUT / "fig4_background_error.png")
plt.close(fig)
plt.close(fig4)

# %% [markdown]
# ## 7. The echo of the point target: arrival times
#
# The scattered field is the target run minus the background run (same grid, same time samples,
# same source): only the echo of the one target node is left, without the direct wave, which is
# about a thousand times stronger. Here we compare it with nothing but **straight-ray travel
# times**: the echo should start at
#
#     t_s = (|s - q| + |q - r|) / v
#
# (s source, q target, r receiver, v = 0.15 m/ns), with its strongest part near t_s + 1.5/f0,
# because the wavelet peaks 1.5/f0 after it starts.
#
# **What is checked: the moveout.** The exact shape of a 2-D echo (a cylindrical wave scattered
# into a second cylindrical wave) puts its peak a little after t_s + 1.5/f0, by an amount that
# depends on the waveform, not on the geometry. Far from the target (many wavelengths; here 3.5
# to 7 wavelengths) that shift is nearly the same on all three traces, so it cancels when we
# compare traces with each other. We therefore measure, for the left and right shots, the time
# shift that best aligns their echo with the echo of the centre shot S1 -> R1 (the shortest echo
# path, 11.2 m), by cross-correlation in the windows t_s <= t <= t_s + 4/f0, and compare that
# shift with the difference of the ray times (61 ns).
#
# **Threshold (fixed before the echo times were measured), three parts:**
#
# 1. *Grid dispersion.* On a grid, waves travel at a slightly wrong speed (section 6), so the
#    timing error grows with the path length. The refinement study (section 8, run on all
#    source-receiver pairs before this tutorial was frozen) predicts 7.4 ps per metre in every
#    direction; with the same factor 2 as the background thresholds, 14.8 ps/m over the longest
#    echo path, 20.4 m: 302 ps.
# 2. *Near field.* The first correction to the far-field phase of a cylindrical wave is
#    (4 nu^2 - 1)/(8 k r) radians (nu = 0 or 1 is the order of the Hankel function, NIST DLMF
#    10.17.3); with nu = 1 and converted to time at f0 it is 23.8 ps for the 6.0 m leg S1 ->
#    target and 27.4 ps for the 5.2 m leg target -> R1 of the reference trace: 51.2 ps.
# 3. *Sampling.* dt/4 = 46 ps for locating a peak between two time samples.
#
# Sum 399 ps, rounded up: **400 ps**. One period of the wavelet is 10 ns = 10 000 ps.
#
# We also print the absolute norms of the echoes first (they must be clearly non-zero), and,
# for information only, how far each echo peak sits from t_s + 1.5/f0.

# %%
THR_ECHO_MOVEOUT = 400e-12   # s; dispersion 302 + near field 51.2 + dt/4 45.8 ps, see the text above

T_S = np.array([t_echo(k) for k in range(3)])     # straight-ray echo times, s
k_ref = int(np.argmin(T_S))                       # the shortest echo path (S1 -> R1)
echo_norm = np.zeros(3)
moveout_meas = np.zeros(3)
peak_offset = np.zeros(3)
m_ref = window(DT, NT, T_S[k_ref])
for k in range(3):
    m = window(DT, NT, T_S[k])
    echo_norm[k] = np.linalg.norm(SC[k, m])
    # put both echo windows on a common time axis, then cross-correlate
    x = np.zeros(NT)
    y = np.zeros(NT)
    x[m] = SC[k, m]
    y[m_ref] = SC[k_ref, m_ref]
    moveout_meas[k] = lag(x, y, DT)
    peak_offset[k] = t[m][np.argmax(np.abs(SC[k, m]))] - (T_S[k] + T_PEAK)
moveout_ray = T_S - T_S[k_ref]
moveout_err = moveout_meas - moveout_ray

print(f"Echoes (reference trace for the moveout: S{k_ref} -> R{k_ref}, shortest echo path)")
print("  shot -> receiver | ||echo|| V/m | echo/direct | ray t_s (ns) | moveout ray / measured (ps)"
      " | error (ps) | peak - (t_s + 1.5/f0) (ps)")
for k in range(3):
    print(f"   S{k} -> R{k}         | {echo_norm[k]:11.4e} | {echo_norm[k] / CMP_BG['n_num'][k]:10.2e}  |"
          f" {T_S[k] * 1e9:11.3f}  | {moveout_ray[k] * 1e12:9.1f} / {moveout_meas[k] * 1e12:9.1f}"
          f"     | {moveout_err[k] * 1e12:9.2f}  | {peak_offset[k] * 1e12:8.1f}")
floor = 1e-6 * CMP_BG["n_ref"].max()
check("echo_signal_nonzero", echo_norm.min() > floor,
      f"min ||echo|| = {echo_norm.min():.3e} V/m (floor {floor:.1e}); echo/direct norm ratio "
      f"{(echo_norm / CMP_BG['n_num']).min():.1e}..{(echo_norm / CMP_BG['n_num']).max():.1e}")
check("echo_arrival_moveout", np.abs(moveout_err).max() <= THR_ECHO_MOVEOUT,
      f"max |measured - straight-ray moveout| = {np.abs(moveout_err).max() * 1e12:.1f} ps <= "
      f"{THR_ECHO_MOVEOUT * 1e12:.0f} ps over ray-time differences up to "
      f"{moveout_ray.max() * 1e9:.2f} ns")

# %% [markdown]
# ### Figure 5: the three echoes
#
# Scattered E_y (target - background) for each shot at its receiver. The dotted line is the
# straight-ray arrival t_s, the dashed line t_s + 1.5/f0 (where the wavelet peak would be), the
# grey band the window used for the moveout. Compare the scale with Figure 3: the echo is about a
# thousand times weaker than the direct wave. Nothing is plotted on top: in this tutorial the
# echo is checked by its timing only.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
fig.suptitle("Fig. 5  Scattered E_y (target - background), simulation; "
             "straight-ray arrival (dotted) and +1.5/f0 (dashed)")
for k in range(3):
    a = axs[k]
    ts = T_S[k]
    a.axvspan(ts * 1e9, (ts + 4 / F0) * 1e9, color=C_ERR, alpha=0.08, lw=0)
    a.axvline(ts * 1e9, color=C_ERR, lw=0.8, ls=":")
    a.axvline((ts + T_PEAK) * 1e9, color=C_REF, lw=1.0, ls="--")
    a.plot(t * 1e9, SC[k], color=C_NUM, lw=1.4)
    a.set_xlim(0, T_RECORD * 1e9)
    a.set_title(f"S{k} -> R{k}: t_s = {ts * 1e9:.2f} ns")
    a.set_xlabel("time (ns)")
    a.text(0.02, 0.05, f"||echo|| {echo_norm[k]:.3g} V/m\nmoveout error {moveout_err[k] * 1e12:.1f} ps",
           transform=a.transAxes, ha="left", va="bottom", fontsize=8)
axs[0].set_ylabel("E_y (V/m)")
fig.tight_layout()
fig.savefig(OUT / "fig5_scattered_arrivals.png")
plt.close(fig)

# %% [markdown]
# ## 8. Where the background thresholds come from: grid refinement
#
# Here we repeat the background comparison of section 6 on grids 2, 3 and 4 times finer: the
# same sources and receivers in metres, the same 2 m absorbing layer, and dt shrinking with dx
# (same Courant number). If the simulation is right, the error must fall like h^2 (h = cell size
# relative to 10 cm), because the time stepping is second order and dt is proportional to dx.
# (Finer grids such as dx/7 would cost more than this whole tutorial is allowed, about half an
# hour of CPU; dx/2 to dx/4 already show the trend clearly.)
#
# From the three fine grids alone we fit error = C h^p (waveform error) and error = L + C h^2
# (arrival time, signed), and predict the error on the tutorial grid (h = 1). These predictions
# are the error budget behind the frozen thresholds of section 6 (threshold = 2 x prediction,
# rounded up). The check `error_budget_consistent` fails if the budget ever grows past half of
# the frozen threshold, e.g. after a change in the library.

# %%
REFINES = (1, 2, 3, 4)
STUDY = {1: CMP_BG}
tic = time.time()
for m in REFINES[1:]:
    sb = make_setup(m)
    bg_m, _ = run_three_shots(sb)
    STUDY[m] = compare(bg_m, analytic_background(sb["dt"], sb["nt"], sb["dt"] / 2), sb["dt"])
    print(f"refinement {m}: dx = {DX0 / m * 100:.2f} cm, nt = {sb['nt']}, background rel. L2 max "
          f"{STUDY[m]['l2'].max():.6f}, max |lag| {np.abs(STUDY[m]['lag']).max() * 1e12:.3f} ps "
          f"({time.time() - tic:.0f} s so far)")

h = np.array([1.0 / m for m in REFINES[1:]])         # cell size relative to the tutorial grid


def predict(key, power_law):
    """Predict each trace's metric on the tutorial grid (h = 1) from the three finer grids only.

    power_law=True : fit e = C h^p (an error that vanishes as h -> 0); returns (prediction, p).
    power_law=False: fit e = L + C h^2 (a signed quantity); returns (prediction, L)."""
    y = np.stack([STUDY[m][key] for m in REFINES[1:]])         # (3 grids, 3 traces)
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


pred_bg, p_bg = predict("l2", True)
pred_bg_lag, _ = predict("lag", False)
budget = {"background rel. L2": (pred_bg.max(), THR_BG_L2, 1.0, "-"),
          "background lag": (np.abs(pred_bg_lag).max(), THR_BG_LAG, 1e12, "ps")}
print("Error budget for the tutorial grid, predicted from the dx/2, dx/3, dx/4 grids only:")
for name, (b, thr, sc, unit) in budget.items():
    print(f"  {name:20s}: predicted {b * sc:8.4g}   frozen threshold {thr * sc:6.4g}  ({unit})")
check("refinement_order",
      bool(np.all((p_bg > 1.5) & (p_bg < 2.5))),
      f"background error falls like h^p with p = {p_bg.min():.2f}..{p_bg.max():.2f}; expected 2 "
      f"(second-order leapfrog in time, dt proportional to dx), accepted 1.5..2.5")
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
hh = np.array([DX0 / m * 100 for m in REFINES])
e_bg = [STUDY[m]["l2"].max() for m in REFINES]
a2.loglog(hh, e_bg, "o-", color=C_NUM, lw=2, ms=8, label="direct wave vs analytic (max of 3)")
a2.loglog(hh, e_bg[-1] * (hh / hh[-1]) ** 2, color=C_ERR, ls=":", lw=1, label="slope h^2")
a2.axhline(THR_BG_L2, color=C_REF, lw=1.0, ls="--", label="frozen threshold")
a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a2.set_xticks(list(hh))
a2.set_xticklabels([f"{v:.3g}" for v in hh])
a2.set_xlabel("cell size dx (cm)")
a2.set_ylabel("relative L2 error")
a2.set_title("Fig. 6  Background error under grid refinement")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig6_background_refinement.png")
plt.close(fig)

np.savez(OUT / "forward_traces.npz", t=t, background=BG, target=TG, scattered=SC,
         analytic_background=BG_REF, sources_m=SOURCES, receivers_m=RECEIVERS, target_m=TARGET)

# %% [markdown]
# ## 9. Summary
#
# * **Direct wave.** On the tutorial grid (15 cells per wavelength at f0, 8th-order space
#   differences) the simulated field of the line source matches the exact 2-D solution in
#   absolute units, without any rescaling, to 0.5 % in waveform and 6 ps in time (the time step
#   is 183 ps, the period 10 ns). The error is numerical dispersion: it shrinks like dx^2 on finer
#   grids.
# * **Echo of the point target.** The echo of the one-cell target is a few thousand times weaker
#   than the direct wave, yet target-minus-background isolates it cleanly, and the arrival-time
#   difference between the centre shot and the side shots (61 ns) follows the straight rays
#   source -> target -> receiver to within 0.1 ns. This tutorial checks only the timing of the
#   echo, not its amplitude.
# * **Units and timing matter.** The source is a line current I = w/dy; it acts half a time step
#   after its sample time. Forgetting the half step moves every reference by dt/2.
# * **Same answer on CPU and GPU.** Measured by the developer on 2026-10-16 (this file on an
#   RTX A4500 vs. on the CPU, not computed by this file): the traces agreed to 4e-13 of their
#   size, the same physics summed in a different order.
# * **Limits.** This is a 2-D (line source, line target) model. Real GPR antennas are 3-D: the
#   amplitude decays like 1/r and the pulse shape is different, so do not compare these
#   amplitudes with field data without a 2-D to 3-D correction.
#
# **Next tutorial:** `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py` images the same point target.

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
