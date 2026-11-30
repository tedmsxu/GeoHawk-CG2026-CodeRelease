# %% [markdown]
# # GPR forward modelling in 3-D: one point target, three shots, one receiver per shot
#
# Runtime (GPU, measured): 386 s wall, linan-Precision-7670, NVIDIA RTX A4500 Laptop GPU, f5677ea, 2026-10-17
#
# (Whole script on one GPU, picked automatically (16 GB card), library at f5677ea, fresh compile
# included; at most 6.8 GB in use on the card and 5.8 GB of host memory, both during the finest
# grid of section 8. The six 3-D runs of section 4 take about 3 minutes, the refinement study of
# section 8 about 3.5. On a computer without a usable GPU the file also runs, on the CPU, but
# much more slowly; 3-D tutorials are timed on a GPU only.)
#
# **Where this tutorial sits.** It is the 3-D twin of `packages/geohawk-maxwell/tutorials/maxwell/forward_tm.py` (the 2-D TM
# tutorial; read that one first). The ground model, the wavelet and the survey are the same, but
# the model now also has a width along y: 25.6 m x 6.4 m x 12.5 m of dry sand with ONE small
# target cell in the middle. Three radar shots (left, centre, right) are fired one after the other
# and each is recorded at one receiver 0.8 m below its source: three traces. Then you check them:
#
# 1. the direct wave against the exact field of an electric point dipole (a small antenna) in a
#    homogeneous ground, a formula you can write on paper, sample by sample, in absolute units;
# 2. the weak echo of the point target (target run minus background run) against the arrival
#    times predicted by straight rays from the source to the target and on to the receiver.
#
# As in 2-D, every check states its threshold and where that threshold comes from before it
# says "OK".
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-maxwell/tutorials/maxwell/forward_3d.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers). Everything it
# writes goes to `tutorials/_out/maxwell/` (file names start with `forward_3d_`). It uses a GPU if a
# usable one is found, otherwise the CPU (section 2). A 3-D run is much bigger than a 2-D one:
# about 5 million grid cells instead of 50 thousand, so expect minutes, not seconds.
#
# **What you should know first:** the 2-D tutorial, Maxwell's equations at undergraduate level,
# and the Fourier transform.

# %% [markdown]
# ## 1. The physics in 3-D, and the absorbing layer used here
#
# GeoHawk's Maxwell engine solves Faraday's and Ampere's laws in a ground with permittivity
# eps (F/m), permeability mu (H/m) and conductivity sigma (S/m; here 0 everywhere):
#
#     mu  dH/dt = -curl E
#     eps dE/dt =  curl H - J
#
# In 3-D nothing is assumed constant along any axis, so the engine keeps all **six field
# components** E_x, E_y, E_z (V/m) and H_x, H_y, H_z (A/m) on a 3-D grid. J (A/m^2) is the source
# current density.
#
# **The source is a point dipole.** In 2-D the source was an infinitely long wire. In 3-D it is a
# tiny piece of wire, one grid cell long, carrying a current along y: an *electric dipole*, the
# simplest model of a GPR antenna. Its wave spreads on spheres, so far away the amplitude decays
# like 1/r. Close to it (within a wavelength or so) two more terms matter, decaying like 1/r^2 and
# 1/r^3 (section 5). Our receivers are only 0.8 m (about half a wavelength) from the source, so
# those near-field terms are not small, and the analytic reference must include them.
#
# **How the library feeds the source (read from its documentation and code):**
#
# * The waveform w(t) you pass is a current moment in A*m (current times wire length). The engine
#   divides it by the volume of one cell, dx*dy*dz, to get J_y in A/m^2, and adds "- J" to the E_y
#   update: E[n+1] = E[n] + (dt/eps) (curl H - J) (for sigma = 0).
# * **Timing.** Row n of the wavelet is used in the update that moves E_y from time n*dt to
#   (n+1)*dt, so it acts as the current at t = (n + 1/2)*dt. Row n of a recorded E_y trace is E_y at
#   t = n*dt. The analytic reference must therefore use the wavelet *delayed by dt/2*.
# * **Staggered grid** (Yee grid): each field component is stored half a cell away from the grid
#   nodes along its own direction (E_y half a cell along y, H_x half a cell along y and z, ...), and
#   H half a time step away from E. Our stations sit on grid nodes, which is NOT where E_y is
#   stored: the engine shifts every station so that it acts exactly at the coordinate you give
#   ("stagger compensation"). For a node position that means the E_y source is split into two
#   halves, at y - dy/2 and y + dy/2, and the receiver averages the two E_y samples there. Seen
#   from 8 cells away this is a point dipole, up to a small grid error that shrinks like dy^2.
#
# **The absorbing layer: pde_type 'cpml', which today means 'cpml_type3'.** The model is
# surrounded on all six faces by a CPML (convolutional perfectly matched layer): a 2 m thick layer
# that swallows outgoing waves without reflecting them. Inside it the engine keeps extra
# "memory variables" (psi) that remember the recent history of the field derivatives; that is how
# the layer absorbs. GeoHawk can store all this in several ways that give the same physics
# ("types"). Type 3, the one this file uses, is the most economical:
#
# * the memory variables exist only inside the layer (a few slabs at the faces), not in the whole
#   model;
# * each field component is kept in ONE array only (one "time slot"): every time step overwrites
#   the old E with the new E, and the old H with the new H, in place.
#
# That saves memory, and it is all a forward simulation needs. But it means the field of the
# previous time step is gone once the step is done. The verbs that need the previous time level --
# the reconstruction verbs (rebuilding the source wavefield backwards in time, which reverse-time
# migration and full waveform inversion need, see the reconstruction tutorials), checkpointing,
# the time-domain Jacobian and the streaming Born and gradient -- build their own two-slot copy of
# the fields, so they accept type 3 and give exactly the type 2 answer. Two things refuse type 3
# and tell you to pass `pde_type='cpml_type2'` (the same layer with two time slots): saving a
# boundary band (`boundary_extractions`) and the frequency-domain Jacobian. This tutorial only
# runs forward, so type 3 is the right choice. The engine resolves the short name itself; the cell in section 3
# prints what it resolved to.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where
# the simulation runs, exactly as in the 2-D tutorial:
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
import matplotlib.ticker                            # noqa: E402
import matplotlib.patches                           # noqa: E402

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
# * Grid: 256 x 64 x 125 nodes in (x, y, z), dx = dy = dz = 10 cm, so the model is 25.6 m long
#   (x), 6.4 m wide (y) and 12.5 m deep (z). x is along the survey line, y across it, z points
#   down, z = 0 is the top of the model. CPML layers of 20 cells (2 m) are added *outside* the
#   model on all six faces, so the top is not a free surface (there is no air).
# * Background: dry sand, eps_r = 4, mu_r = 1, sigma = 0; wave speed v = c0/sqrt(eps_r mu_r) =
#   0.15 m/ns.
# * Wavelet: Ricker, peak frequency f0 = 100 MHz, peak at t = 1.5/f0 = 15 ns; wavelength at f0
#   1.5 m = 15 cells.
# * Target: **one grid node** at (128, 32, 62), i.e. x = 12.80 m, y = 3.20 m, z = 6.20 m, with
#   eps_r = 4.8 (+20 %) and mu_r = 1.05 (+5 %). In 3-D this is a small cube of 10 cm, a true point
#   scatterer (in 2-D it was a line along y).
# * Three sources, left / centre / right, at x = 43, 128, 213 cells = 4.30, 12.80, 21.30 m, all at
#   y = 32 (3.20 m, the centre plane) and z = 2 (0.20 m), fired one at a time. Each is a y-directed
#   dipole (current along y, across the survey line, like the 2-D tutorial's E_y line source).
# * **One receiver per shot**, 8 cells (0.80 m) directly below its source (z = 10, 1.00 m),
#   recording E_y: shot k is recorded only at receiver k, 3 traces.
# * Numerics: 8th-order accurate space differences, the time step half of the largest stable one.
#   In 3-D that limit is sqrt(3/2) smaller than in 2-D, so dt is smaller and there are more steps.
#
# All positions are given in metres below; the cell numbers only explain where they come from.

# %%
DX0 = 0.10                       # tutorial grid spacing dx = dy = dz, m (15 cells per wavelength at f0)
NX0, NY0, NZ0 = 256, 64, 125     # tutorial grid size in nodes (x, y, z): 25.6 m x 6.4 m x 12.5 m
EPS_R_BG, MU_R_BG = 4.0, 1.0     # background relative permittivity and permeability
D_EPS_R, D_MU_R = 0.8, 0.05      # target contrast: eps_r 4 -> 4.8, mu_r 1 -> 1.05
TARGET_CELL = (128, 32, 62)      # the one target node (x, y, z index)
TARGET = np.array(TARGET_CELL) * DX0                       # (x, y, z) of the target node, m
SOURCE_DEPTH_CELLS = 2           # sources at z = 2 cells = 0.2 m
RECEIVER_DEPTH_CELLS = 10        # receivers at z = 10 cells = 1.0 m: 0.8 m below each source
STATION_X_CELLS = (43, 128, 213) # 1/6, 1/2, 5/6 of the length (42.67 -> 43, 128, 213.33 -> 213)
STATION_Y_CELL = 32              # all stations in the centre plane y = 3.2 m
SOURCES = np.array([[ix * DX0, STATION_Y_CELL * DX0, SOURCE_DEPTH_CELLS * DX0]
                    for ix in STATION_X_CELLS])             # m
RECEIVERS = np.array([[ix * DX0, STATION_Y_CELL * DX0, RECEIVER_DEPTH_CELLS * DX0]
                      for ix in STATION_X_CELLS])           # m; shot k -> receiver k only
F0 = 100e6                       # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                # wavelet peak time, s
PML_THICKNESS = 2.0              # absorbing layer thickness, m (20 cells on the tutorial grid)
PML_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
SPACE_ORDER = 8                  # 8th-order accurate spatial derivatives
COURANT = 0.5                    # dt = 0.5 x the largest stable time step
PDE_TYPE = "cpml"                # today 'cpml_type3' (E, H on one time slot); the engine resolves the name

V_BG = 1.0 / np.sqrt(EPS_R_BG * EPS0 * MU_R_BG * MU0)         # background speed, m/s
EPS_BG, MU_BG = EPS_R_BG * EPS0, MU_R_BG * MU0                # absolute values, F/m and H/m


def dist(p, q):
    """Distance in metres between two (x, y, z) points."""
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def t_direct(k):
    """Straight-ray travel time (s) of the direct wave, source k -> receiver k."""
    return dist(SOURCES[k], RECEIVERS[k]) / V_BG


def t_echo(k):
    """Straight-ray travel time (s) of the target echo, source k -> target -> receiver k."""
    return (dist(SOURCES[k], TARGET) + dist(TARGET, RECEIVERS[k])) / V_BG


T_ECHO_MAX = max(t_echo(k) for k in range(3))
T_RECORD = T_PEAK + T_ECHO_MAX + 3.0 / F0       # wavelet peak + longest echo + 3/f0 of tail
print(f"background speed {V_BG / 1e9:.4f} m/ns; wavelength at f0 {V_BG / F0:.3f} m "
      f"= {V_BG / F0 / DX0:.1f} cells")
print(f"longest echo path travel time {T_ECHO_MAX * 1e9:.2f} ns; record length {T_RECORD * 1e9:.2f} ns")
for k in range(3):
    print(f"  shot {k}: source ({SOURCES[k, 0]:.2f}, {SOURCES[k, 1]:.2f}, {SOURCES[k, 2]:.2f}) m -> receiver "
          f"({RECEIVERS[k, 0]:.2f}, {RECEIVERS[k, 1]:.2f}, {RECEIVERS[k, 2]:.2f}) m: direct "
          f"{t_direct(k) * 1e9:6.2f} ns, echo {t_echo(k) * 1e9:6.2f} ns")


def staggered_weights(order):
    """Weights c_k (k = 1..order/2) of the staggered first derivative
    df/dx ~ sum_k c_k (f(x + (k-1/2)dx) - f(x - (k-1/2)dx)) / dx, from matching the Taylor series:
    sum_k c_k (2k-1)^(2j-1) = 1 for j = 1 and 0 for j > 1."""
    M = order // 2
    A = np.array([[(2 * k - 1) ** (2 * j - 1) for k in range(1, M + 1)] for j in range(1, M + 1)], float)
    rhs = np.zeros(M)
    rhs[0] = 1.0
    return np.linalg.solve(A, rhs)


def time_step(dx):
    """dt = COURANT x the largest stable step of the 3-D staggered scheme, dx / (v sqrt(3) S),
    S = sum of |c_k| (1, 7/6, 1.2863 for orders 2, 4, 8)."""
    return COURANT * dx / (V_BG * np.sqrt(3.0)) / float(np.abs(staggered_weights(SPACE_ORDER)).sum())


def build(shape, dx, nt, eps=None, mu=None):
    """Grid, materials and absorbing layer for a model of `shape` nodes with spacing dx (m)."""
    eps = np.full(shape, EPS_BG) if eps is None else eps
    mu = np.full(shape, MU_BG) if mu is None else mu
    materials = MaterialGrid(epsilon=eps, mu=mu, sigma=np.zeros(shape), spacing=(dx, dx, dx))
    grid = Grid(shape=shape, spacing=(dx, dx, dx), nt=nt, dt=time_step(dx))
    pml = PMLParams(width=int(round(PML_THICKNESS / dx)), faces=PML_FACES)
    return {"grid": grid, "materials": materials, "dx": dx, "dt": time_step(dx), "nt": nt,
            "pml": pml, "eps": eps, "mu": mu}


def make_setup(with_target=False):
    """The tutorial model (homogeneous, or with the one target node), full record length."""
    shape = (NX0, NY0, NZ0)
    dt = time_step(DX0)
    nt = int(np.ceil(T_RECORD / dt)) + 1
    eps, mu = np.full(shape, EPS_BG), np.full(shape, MU_BG)
    if with_target:
        eps[TARGET_CELL] = (EPS_R_BG + D_EPS_R) * EPS0          # the ONE target node
        mu[TARGET_CELL] = (MU_R_BG + D_MU_R) * MU0
    return build(shape, DX0, nt, eps, mu)


def ricker_moment(dt, nt):
    """The source waveform, rows n = 0..nt-1 at t = n*dt: a Ricker current moment of peak 1 A*m."""
    return create_ricker_wavelet(center_frequency=F0, time_step=dt, num_samples=nt,
                                 dtype=np.float64)


def make_engine(setup):
    """The Maxwell engine for one model (building it compiles nothing yet)."""
    with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's set-up messages
        return MaxwellDevito(setup["grid"], setup["materials"], pde_type=PDE_TYPE,
                             space_order=SPACE_ORDER, pml=setup["pml"], dtype="float64")


def run_shot(engine, setup, s, r, snapshot_levels=None):
    """One shot: E_y dipole at s, E_y receiver at r (both (x, y, z) in m).

    Returns the trace (nt,) in V/m (row n at t = n*dt) and, if asked, the E_y snapshots in the
    plane y = s[1] as an array (n_levels, nx, nz) of the model (absorbing layer cut away)."""
    dt, nt = setup["dt"], setup["nt"]
    w = ricker_moment(dt, nt)
    src = AcquisitionPhysicalSpace(locations=[list(s)], waveforms={"Ey": w[:, None]}, dt=dt, nt=nt)
    rec = AcquisitionPhysicalSpace(locations=[list(r)], waveforms={"Ey": np.zeros((nt, 1))}, dt=dt, nt=nt)
    kw = {}
    if snapshot_levels is not None:
        kw["wavefield_extractions"] = [WavefieldParams(
            components=["Ey"], time_snapshot_indexes=list(snapshot_levels),
            spatial_step_interval=(1, 1, 1), storage="memory")]
    with contextlib.redirect_stdout(io.StringIO()):     # hide the engine's progress messages
        res = engine.forward_propagation(sparse_injections=[src], sparse_extractions=[rec], **kw)
    trace = np.asarray(res.sparse_extractions[0].waveforms["Ey"], dtype=np.float64)[:, 0]
    if not kw:
        return trace, None
    # Snapshots come back on the PADDED grid (absorbing layer included). E_y sample j sits at
    # y = (j + 1/2) dy, so the plane y = s[1] lies between samples j0 and j0 + 1: average them.
    p = setup["pml"].width
    raw = np.asarray(res.wavefield_extractions[0]["Ey"], dtype=np.float64)
    j0 = p + int(round(s[1] / setup["dx"])) - 1
    plane = 0.5 * (raw[:, :, j0, :] + raw[:, :, j0 + 1, :])
    return trace, plane[:, p:-p, p:-p]


def run_three_shots(setup, snapshot_levels=None, snapshot_shot=1):
    """Fire the three shots one after the other; shot k is recorded at receiver k only.

    Returns traces (3, nt) in V/m and the snapshots of shot `snapshot_shot` (or None)."""
    engine = make_engine(setup)
    traces, snaps = [], None
    for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
        tr, sn = run_shot(engine, setup, s, r, snapshot_levels if k == snapshot_shot else None)
        traces.append(tr)
        if sn is not None:
            snaps = sn
    del engine
    gc.collect()        # free the engine's 3-D arrays before the next model is built
    return np.stack(traces), snaps


# Check the model and the acquisition before simulating anything.
S1 = make_setup(with_target=True)
changed = np.argwhere((S1["eps"] != EPS_BG) | (S1["mu"] != MU_BG))
below = RECEIVERS - SOURCES                          # receiver position minus its source, m
n_distinct = len({tuple(np.round(p, 6)) for p in np.vstack([SOURCES, RECEIVERS])})
check("model_geometry",
      changed.shape[0] == 1 and tuple(changed[0]) == TARGET_CELL and len(SOURCES) == 3
      and len(RECEIVERS) == 3 and np.allclose(below[:, :2], 0.0)
      and np.allclose(below[:, 2], (RECEIVER_DEPTH_CELLS - SOURCE_DEPTH_CELLS) * DX0)
      and np.allclose(SOURCES[1, :2], TARGET[:2]) and n_distinct == 6,
      f"non-background nodes={changed.tolist()}, 3 shots x 1 receiver = 3 traces, each receiver "
      f"{below[0, 2]:.2f} m directly below its source, S1 above the target, distinct positions="
      f"{n_distinct}/6")
_eng = make_engine(S1)
print(f"pde_type: you asked for {PDE_TYPE!r}, the engine resolved it to {_eng.pde_type!r}")
check("pde_type_resolved", _eng.pde_type == "cpml_type3",
      f"'cpml' -> {_eng.pde_type!r} (single time slot for E and H, memory variables only in the layer)")
padded = _eng.grid.shape
del _eng
n_cells = int(np.prod(padded))
print(f"tutorial grid: dt = {S1['dt'] * 1e12:.2f} ps, nt = {S1['nt']}, absorbing layer {S1['pml'].width} "
      f"cells; {NX0 * NY0 * NZ0:,} model nodes, {n_cells:,} with the layer; "
      f"{n_cells * S1['nt'] / 1e9:.1f} x 10^9 cell updates per shot")

# %% [markdown]
# ## 3a. The data containers this tutorial uses
#
# They are the same six containers as in the 2-D tutorial; only the shapes change, because no
# axis has length 1 any more. Lengths are in metres, times in seconds, and every array is
# indexed (x, y, z).

# %% [markdown]
# ### Grid: the computational grid and the time axis
#
# `Grid(shape=(nx, ny, nz), spacing=(dx, dy, dz), origin=(x0, y0, z0), nt=..., dt=...)` holds the
# number of nodes along x, y, z, the node spacing in m, the position of node (0, 0, 0) in m
# (default 0), the number of time steps `nt` and the time step `dt` in s. A 3-D model simply has
# ny > 1 (in 2-D, ny = 1). You make it yourself (in `build`); the engine makes its own padded copy.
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
# (nx, ny, nz), one value per node: eps in F/m (eps_r times eps0 = 8.854e-12 F/m), mu in H/m (mu_r
# times mu0 = 1.2566e-6 H/m) and sigma in S/m. Here one node differs, the target. (The engine
# averages a node property onto the staggered field positions around it, so the target acts on
# the E and H samples that surround its node.)

# %%
mat = S1["materials"]
print(f"MaterialGrid: epsilon {mat.epsilon.shape} F/m, eps_r from {mat.epsilon.min() / EPS0:.2f} to "
      f"{mat.epsilon.max() / EPS0:.2f}; mu {mat.mu.shape} H/m, mu_r from {mat.mu.min() / MU0:.2f} to "
      f"{mat.mu.max() / MU0:.2f}; sigma {mat.sigma.shape} S/m, max {mat.sigma.max():.1f}")
print("node(s) that differ from the background:", np.argwhere(mat.epsilon != EPS_BG).tolist(),
      "(x, y, z) index")

# %% [markdown]
# ### PMLParams: the absorbing layer, and what "padded" means
#
# `PMLParams(width=..., faces=(...))` says how many cells of CPML to put on which faces; in 3-D
# all six: 'x-', 'x+', 'y-', 'y+', 'z-' (the top) and 'z+' (the bottom). `R_0` is the reflection the
# layer is designed for at normal incidence and `power` the grading of its damping profile. The
# engine adds the layer OUTSIDE your model (padded copies of grid and materials, `width` cells
# larger on each listed face) and converts the station positions itself, so you always give
# positions in the coordinates of YOUR model. Snapshots come back on the PADDED grid, so
# `run_shot` cuts `width` cells off each side.

# %%
pml = S1["pml"]
print(f"PMLParams: width {pml.width} cells = {pml.width * DX0:.1f} m, faces {pml.faces}, "
      f"R_0 = {pml.R_0}, power = {pml.power}")
print(f"your grid: shape {S1['grid'].shape} nodes; the engine's padded copy: shape {padded} nodes "
      f"(+{pml.width} on each face)")

# %% [markdown]
# ### AcquisitionPhysicalSpace: sources and receivers
#
# One container type is used for both. `locations` is an array (n_points, 3) of positions
# (x, y, z) in m; `waveforms` is a dictionary {field component: array (nt, n_points)}; `dt`, `nt`
# must match the grid, and `t0` (default 0 s) is the time of row 0.
# * As a SOURCE it goes to `forward_propagation(sparse_injections=[...])`; the component is the
#   dipole direction ('Ey' here) and the waveform the current moment in A*m (section 1).
# * As a RECEIVER it goes to `sparse_extractions=[...]` with zero waveforms; the engine returns a
#   copy with the recorded field filled in (E_y in V/m, row n at t = n*dt).

# %%
_w = ricker_moment(S1["dt"], S1["nt"])
_src = AcquisitionPhysicalSpace(locations=[list(SOURCES[1])], waveforms={"Ey": _w[:, None]},
                                dt=S1["dt"], nt=S1["nt"])
_rec = AcquisitionPhysicalSpace(locations=[list(RECEIVERS[1])], waveforms={"Ey": np.zeros((S1["nt"], 1))},
                                dt=S1["dt"], nt=S1["nt"])
for label, acq in (("source of shot 1", _src), ("receiver of shot 1", _rec)):
    print(f"{label}: locations {np.round(acq.locations, 6).tolist()} m, waveforms "
          f"{ {k: v.shape for k, v in acq.waveforms.items()} } (nt, n_points), dt = {acq.dt * 1e12:.2f} ps, "
          f"nt = {acq.nt}, t0 = {acq.t0} s")

# %% [markdown]
# ### WavefieldParams: snapshots of the whole field
#
# `WavefieldParams(components=[...], time_snapshot_indexes=[...], spatial_step_interval=(1, 1, 1),
# storage="memory")` asks for whole field components at chosen time steps (increasing order).
# In 3-D one frame is a full volume, (nx, ny, nz) of the padded grid, about 40 MB in double
# precision here; we keep only three frames and cut out the plane y = 3.2 m for the pictures.

# %%
_wp = WavefieldParams(components=["Ey"], time_snapshot_indexes=[100, 200],
                      spatial_step_interval=(1, 1, 1), storage="memory")
print(f"WavefieldParams: components {_wp.components}, steps {[int(n) for n in _wp.time_snapshot_indexes]} "
      f"(t = {[round(float(n * S1['dt'] * 1e9), 2) for n in _wp.time_snapshot_indexes]} ns), stride "
      f"{_wp.spatial_step_interval}, storage {_wp.storage!r}; each frame will be {padded} "
      f"(padded x, y, z) = {np.prod(padded) * 8 / 1e6:.0f} MB")

# %% [markdown]
# ### SimulationResult: what a simulation returns
#
# Every simulation verb returns one `SimulationResult`; each field is filled only if you asked
# for that output. Here: `sparse_extractions[i]` (your i-th receiver container with
# `waveforms['Ey']` filled in, V/m), `wavefield_extractions[i]` (a dictionary {component: array
# (n_snapshots, nx_padded, ny_padded, nz_padded)}, V/m) and `wall_time` (s).

# %%
print("SimulationResult fields:", [f.name for f in dataclasses.fields(SimulationResult)])
print("an empty result (nothing requested):", {k: v for k, v in vars(SimulationResult()).items()})

# %% [markdown]
# ### Figure 1: model and acquisition
#
# Top: the vertical section through the stations (y = 3.2 m). The target is a single 10 cm cell,
# far too small to see at full scale, so the panel below zooms on it. Bottom right: the plan view
# (seen from above), which shows the model's width along y and that all stations and the target
# lie in the centre plane. Dotted lines are the straight rays source -> target -> receiver used for
# the arrival times.

# %%
fig = plt.figure(figsize=(11.0, 8.6))
ax = fig.add_axes([0.07, 0.45, 0.90, 0.43])          # main panel: the section y = 3.2 m
ins = fig.add_axes([0.30, 0.08, 0.20, 0.25])         # zoom on the target, BELOW the main panel
pv = fig.add_axes([0.60, 0.08, 0.37, 0.25])          # plan view
jy = STATION_Y_CELL
epsr = S1["eps"][:, jy, :].T / EPS0
ext = [-DX0 / 2, (NX0 - 0.5) * DX0, (NZ0 - 0.5) * DX0, -DX0 / 2]
ax.imshow(epsr, extent=ext, cmap="Greys", vmin=3.5, vmax=5.0, origin="upper")
ax.plot(SOURCES[:, 0], SOURCES[:, 2], "v", ms=10, color=C_REF, label="sources (y-dipoles, fired one at a time)")
ax.plot(RECEIVERS[:, 0], RECEIVERS[:, 2], "^", ms=10, color=C_NUM, label="receivers (one per shot, 0.8 m below it)")
ax.plot(TARGET[0], TARGET[2], "o", ms=9, mfc="none", mec="k", label="point target (one node)")
for k, (s, r) in enumerate(zip(SOURCES, RECEIVERS)):
    ax.annotate(f"S{k} ({s[0]:.2f}, {s[1]:.2f}, {s[2]:.2f}) m", (s[0], s[2]), xytext=(8, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.annotate(f"R{k} ({r[0]:.2f}, {r[1]:.2f}, {r[2]:.2f}) m", (r[0], r[2]), xytext=(8, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.plot([s[0], TARGET[0], r[0]], [s[2], TARGET[2], r[2]], lw=0.8, ls=":", color=C_ERR)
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
             "every 5 cells); dotted: straight rays source -> target -> receiver", fontsize=9, pad=10)
ax.legend(loc="lower left", fontsize=8)
ax.grid(False)
for i in range(0, NX0 + 1, 5):
    ax.axvline((i - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
for k in range(0, NZ0 + 1, 5):
    ax.axhline((k - 0.5) * DX0, color="#7a7a7a", lw=0.5, zorder=1)
lam = V_BG / F0                                       # scale bar: one wavelength at f0
xb0, zb = 0.06 * NX0 * DX0, 0.77 * NZ0 * DX0
ax.plot([xb0, xb0 + lam], [zb, zb], color="k", lw=3, solid_capstyle="butt", zorder=3)
ax.text(xb0, zb - 0.8 * DX0, f"one wavelength at {F0 / 1e6:.0f} MHz:\n{lam:.2f} m = {lam / DX0:.0f} cells",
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
pv.plot(TARGET[0], TARGET[1], "o", ms=6, mfc="none", mec="k")
for s in SOURCES:                                     # the dipole direction, drawn 2.4 m long
    pv.annotate("", xy=(s[0], s[1] + 1.2), xytext=(s[0], s[1] - 1.2), zorder=5,
                arrowprops=dict(arrowstyle="<->", color=C_REF, lw=1.5, shrinkA=0, shrinkB=0))
pv.text(SOURCES[0, 0] + 0.5, SOURCES[0, 1] + 0.9, "dipoles along y", fontsize=8, color=C_REF)
pv.set_xlim(-1.0, NX0 * DX0 + 0.5)
pv.set_ylim(-0.5, NY0 * DX0 + 0.5)
pv.set_aspect("equal")
pv.set_xlabel("x (m)", fontsize=8)
pv.set_ylabel("y (m)", fontsize=8)
pv.set_title(f"plan view: model {NX0 * DX0:.1f} m x {NY0 * DX0:.1f} m; stations and target at y = "
             f"{TARGET[1]:.2f} m\n(receivers lie under the sources)", fontsize=8)
pv.tick_params(labelsize=7)
pv.grid(False)
fig.savefig(OUT / "forward_3d_fig1_model_acquisition.png")
plt.close(fig)

# %% [markdown]
# ## 4. Run the simulations
#
# For every shot we run the **target** model and the **background** model (no target). Their
# difference, target minus background, is the **scattered field**: the echo of the point target
# alone. We also keep three snapshots of E_y for the centre shot. Six 3-D runs: this is the
# expensive cell of the file.

# %%
S0 = make_setup(with_target=False)
DT, NT = S0["dt"], S0["nt"]
t = np.arange(NT) * DT                            # time of row n of an E_y trace, s
t_hit = T_PEAK + dist(SOURCES[1], TARGET) / V_BG  # wavelet peak reaches the target (centre shot)
SNAP_TIMES = [t_hit - 0.3 / F0, t_hit + 0.75 / F0, t_hit + 3.5 / F0]
SNAP_LEVELS = [int(round(ts / DT)) for ts in SNAP_TIMES]

tic = time.time()
BG, SNAP_BG = run_three_shots(S0, SNAP_LEVELS)
t_bg = time.time() - tic
TG, SNAP_TG = run_three_shots(S1, SNAP_LEVELS)
T_SIM = time.time() - tic
print(f"background 3 shots: {t_bg:.1f} s wall; background + target, 3 shots each: {T_SIM:.1f} s wall "
      f"({T_SIM / 6:.1f} s per 3-D run of {NT} steps)")
SC = TG - BG                                      # scattered field, (3 shots, nt), V/m

# %% [markdown]
# ### Figure 2: the wavelet and snapshots of the wave
#
# Top: the source current moment and its spectrum (highest useful frequency about 2.5 f0 =
# 250 MHz, wavelength 0.6 m = 6 cells). Below: E_y in the vertical plane y = 3.2 m for the centre
# shot. The top row shows the total field as the direct wave passes the target; the bottom row
# only the scattered field (target - background), a small spherical wave that starts at the
# target. Note the pattern of the direct wave: a y-dipole radiates most strongly perpendicular to
# its axis, i.e. in this whole x-z plane, equally in every direction of the plane.

# %%
w_plot = ricker_moment(DT, NT)
spec = np.abs(np.fft.rfft(w_plot, 8 * NT))
freq = np.fft.rfftfreq(8 * NT, DT)
fig = plt.figure(figsize=(12.0, 10.0))
gs = fig.add_gridspec(3, 2, height_ratios=[0.7, 1.0, 1.0])
a1 = fig.add_subplot(gs[0, 0])
a1.plot((t + DT / 2) * 1e9, w_plot, color=C_NUM)
a1.set_xlim(0, 3.0 / F0 * 1e9)
a1.set_xlabel("time t (ns)  [row n acts at (n + 1/2) dt]")
a1.set_ylabel("current moment M (A m)")
a1.set_title(f"Ricker dipole current moment, f0 = {F0 / 1e6:.0f} MHz")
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
    a.plot(SOURCES[1, 0], SOURCES[1, 2], "v", color=C_REF, ms=6)
    a.plot(RECEIVERS[1, 0], RECEIVERS[1, 2], "^", color=C_NUM, ms=5)
    a.plot(TARGET[0], TARGET[2], "o", mfc="none", mec="k", ms=6)
    a.set_title(f"{lab}, plane y = {SOURCES[1, 1]:.2f} m, centre shot, t = {ts * 1e9:.1f} ns")
    a.set_xlabel("x (m)")
    a.set_ylabel("z (m)")
    a.grid(False)
    cb = fig.colorbar(im, ax=a, shrink=0.85)
    cb.set_label("V/m", fontsize=8)
    cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "forward_3d_fig2_wavelet_snapshots.png")
plt.close(fig)

# %% [markdown]
# ## 5. Theory: the field of an electric point dipole in a homogeneous ground
#
# A y-directed dipole of current moment M(t) (A*m) at the origin, in a homogeneous, loss-free,
# unbounded medium. We need E_y at a point at distance r in a direction PERPENDICULAR to the
# dipole (our receivers are straight below the source, the dipole is horizontal). There the
# field has only a y component, and with tau = t - r/v (the time the signal left the source)
#
#     E_y(r, t) = -(1 / (4 pi eps)) * [ Q(tau) / r^3  +  M(tau) / (v r^2)  +  M'(tau) / (v^2 r) ]
#
# Q(t) is the integral of M over time (the charge moment, A*m*s), M' the time derivative of M.
# The three terms are the **near field** (1/r^3, the field of the separated charges, like a static
# dipole), the **intermediate field** (1/r^2, the induction field of the current, like the
# Biot-Savart law) and the **far field** (1/r, the radiation, which carries energy to infinity).
# For the far field note 1/(eps v^2) = mu: E_y = -mu M'(tau) / (4 pi r), the radiation of an
# antenna.
#
# Sources: C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley 2016, Section 4.2,
# Eq. (4-10b), the infinitesimal dipole of current I0 and length l (I0 l = our M):
#
#     E_theta = j eta k I0 l sin(theta) / (4 pi r) * [1 + 1/(j k r) - 1/(k r)^2] * exp(-j k r)
#
# for a time dependence exp(+j omega t) (the convention of numpy's inverse FFT, as in the 2-D
# tutorial), eta = sqrt(mu/eps), k = omega/v; perpendicular to the dipole theta = 90 deg and the
# unit vector theta-hat points against the dipole, so E_y = -E_theta. Replacing j omega by d/dt
# gives the time-domain formula above, the form of J. D. Jackson, *Classical Electrodynamics*,
# 3rd ed., Wiley 1999, Eq. (9.18). Both books write the formula for vacuum; in a homogeneous
# medium eps0 -> eps and c -> v.
#
# For a Ricker M(t) = (1 - 2a) exp(-a), a = (pi f0 (t - 1.5/f0))^2, all three pieces have closed
# forms: Q(t) = (t - 1.5/f0) exp(-a), and M'(t) = -2 pi^2 f0^2 (t - 1.5/f0) (3 - 2a) exp(-a). So
# the reference is a formula evaluated sample by sample: no numerical method is involved. As a
# guard against a slip when translating the book formula, we also evaluate Balanis' frequency-
# domain form with the FFT, and both must agree (`analytic_forms_agree`).
#
# Conditions for the formula, and how the simulation meets them:
#
# * homogeneous, loss-free, unbounded: background model; the CPML replaces "unbounded" (its small
#   reflection, mostly from the top face 0.2 m above the source, is part of the measured error);
# * point dipole: the engine's dipole is one cell long and split over two E_y samples (section 1);
#   seen from 8 cells away it is a point, up to a grid error that shrinks like dx^2;
# * the current moment is the wavelet delayed by dt/2 (section 1); same sampling dt;
# * same units: M in A*m, E_y in V/m. **No trace is rescaled or shifted to fit.**

# %%
def ricker(tt):
    """Ricker current moment M (A*m) at times tt (s): (1 - 2a) exp(-a), a = (pi f0 (tt - 1.5/f0))^2."""
    a = (np.pi * F0 * (tt - T_PEAK)) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def ricker_integral(tt):
    """Q(tt) = integral of the Ricker from -infinity to tt (A*m*s): (tt - 1.5/f0) exp(-a)."""
    a = (np.pi * F0 * (tt - T_PEAK)) ** 2
    return (tt - T_PEAK) * np.exp(-a)


def ricker_derivative(tt):
    """dM/dt of the Ricker (A*m/s): -2 pi^2 f0^2 (tt - 1.5/f0) (3 - 2a) exp(-a)."""
    s = tt - T_PEAK
    a = (np.pi * F0 * s) ** 2
    return -2.0 * np.pi ** 2 * F0 ** 2 * s * (3.0 - 2.0 * a) * np.exp(-a)


def dipole_terms(r, dt, nt, current_delay):
    """The near, intermediate and far terms of E_y (V/m) at distance r (m) perpendicular to a
    y-dipole, sampled at t = n*dt; returns an array (3, nt)."""
    tau = np.arange(nt) * dt - r / V_BG - current_delay
    c = -1.0 / (4.0 * np.pi * EPS_BG)
    return np.stack([c * ricker_integral(tau) / r ** 3,
                     c * ricker(tau) / (V_BG * r ** 2),
                     c * ricker_derivative(tau) / (V_BG ** 2 * r)])


def dipole_field(r, dt, nt, current_delay):
    """E_y (V/m) at distance r (m) perpendicular to a y-dipole: the sum of the three terms."""
    return dipole_terms(r, dt, nt, current_delay).sum(axis=0)


def dipole_field_fft(r, dt, nt, current_delay):
    """The same field from Balanis Eq. (4-10b) in the frequency domain (independent route)."""
    npad = 8 * nt                                        # zero padding against FFT wrap-around
    tt = np.arange(npad) * dt
    M_f = np.fft.rfft(ricker(tt - current_delay))
    omega = 2 * np.pi * np.fft.rfftfreq(npad, dt)
    k = omega / V_BG
    eta = np.sqrt(MU_BG / EPS_BG)                        # wave impedance, ohm
    G = np.zeros(k.shape, dtype=complex)
    pos = k > 0                                          # skip omega = 0 (no DC in a Ricker)
    kr = k[pos] * r
    E_theta = 1j * eta * k[pos] / (4 * np.pi * r) * (1 + 1 / (1j * kr) - 1 / kr ** 2) * np.exp(-1j * kr)
    G[pos] = -E_theta                                    # E_y = -E_theta at theta = 90 deg
    return np.fft.irfft(G * M_f, npad)[:nt]


def analytic_background(dt, nt, current_delay):
    """Analytic E_y (V/m) at receiver k for shot k, shape (3 shots, nt)."""
    return np.stack([dipole_field(dist(SOURCES[k], RECEIVERS[k]), dt, nt, current_delay) for k in range(3)])


BG_REF = analytic_background(DT, NT, DT / 2)          # with the engine's half-step delay
BG_REF_NO_DELAY = analytic_background(DT, NT, 0.0)    # the same, if you forgot the half step
_r = dist(SOURCES[1], RECEIVERS[1])
_fft = dipole_field_fft(_r, DT, NT, DT / 2)
_diff = np.linalg.norm(_fft - BG_REF[1]) / np.linalg.norm(BG_REF[1])
check("analytic_forms_agree", _diff <= 1e-6,
      f"closed-form time-domain dipole vs Balanis (4-10b) by FFT: rel. L2 difference {_diff:.2e} <= 1e-6")

# %% [markdown]
# ## 6. Check 1: background simulation against the analytic dipole field
#
# How we compare (as in 2-D):
#
# * **Absolute size first**: the L2 norms (V/m) of numerical and analytic traces, both clearly
#   non-zero before any ratio means anything.
# * **Time window** t_d <= t <= t_d + 4/f0, t_d = 0.8 m / v = 5.3 ns: the whole pulse.
# * **Arrival-time difference**: the shift that best aligns the numerical with the analytic
#   trace (cross-correlation maximum, refined by a parabola), in ps. Positive = simulation late.
# * **Waveform error**: relative L2 error ||numerical - analytic|| / ||analytic|| in the window.
#
# **Thresholds and where they come from.** There is no published tolerance for this set-up, so
# the thresholds come from an error budget fixed BEFORE this model was run on the tutorial grid:
# the same comparison on grids 1.5, 2, 2.5 and 3 times finer (same Courant number, same 2 m
# CPML; section 8 repeats that study), a fit error = C h^p, the prediction for the tutorial grid
# from the fine grids only (the larger of the fit and of "p = 2 from the finest grid"), and
# **threshold = 2 x prediction**, rounded up. The factor 2 covers the uncertainty of the
# extrapolation to a coarser grid. Student thresholds for this one model, not library tolerances.
#
# Why can the fine grids use a smaller box (section 8)? The 3-D model at half the cell size already
# needs about 6 GB of memory, at a third about 20 GB. Inside our time window only waves that
# travelled less than v (t_d + 4/f0) = 6.8 m can reach the receiver. The x faces (path at least
# 8.6 m, for the left shot) and the bottom face are farther away than that, so the box may be
# shorter in x and shallower. The top face (0.2 m above the source) and the two y faces (3.1 and
# 3.2 m to the side: reflected paths of about 6.3 to 6.5 m, inside the window) ARE seen, so the box
# keeps them exactly: the same top and the full 6.4 m width. Section 8 MEASURES this equivalence
# instead of trusting it.

# %%
THR_BG_L2 = 0.04          # rel. L2; predicted 0.0155 on the tutorial grid by the dx/1.5 .. dx/3 study
THR_BG_LAG = 30e-12       # s; predicted 10.8 ps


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


def compare(num, ref, dt, t_arr):
    """Norms, arrival-time differences and relative L2 errors of direct-wave traces (n, nt) in the
    window starting at t_arr. Returns a dict of (n,) arrays: 'n_num', 'n_ref' (V/m), 'lag' (s), 'l2'."""
    n = num.shape[0]
    out = {key: np.zeros(n) for key in ("n_num", "n_ref", "lag", "l2")}
    m = window(dt, num.shape[1], t_arr)
    for k in range(n):
        x, y = num[k, m], ref[k, m]
        out["n_num"][k] = np.linalg.norm(x)
        out["n_ref"][k] = np.linalg.norm(y)
        out["lag"][k] = lag(x, y, dt)
        out["l2"][k] = np.linalg.norm(x - y) / np.linalg.norm(y)
    return out


T_D = t_direct(1)                                   # the same 0.8 m for all three shots
CMP_BG = compare(BG, BG_REF, DT, T_D)
print("Background: numerical vs analytic dipole field (window t_d .. t_d + 4/f0)")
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

CMP_BG_ND = compare(BG, BG_REF_NO_DELAY, DT, T_D)
print(f"without the dt/2 source delay the lags would be {CMP_BG_ND['lag'].min() * 1e12:.1f} .. "
      f"{CMP_BG_ND['lag'].max() * 1e12:.1f} ps and the rel. L2 up to {CMP_BG_ND['l2'].max():.4f}")
check("time_zero_half_step",
      bool(np.all(np.abs(CMP_BG["lag"]) < np.abs(CMP_BG_ND["lag"]))),
      "every trace is closer in time to the reference WITH the dt/2 current delay than without it")

# How much do the near-field terms matter at 0.8 m? Leave them out and compare again.
TERMS = dipole_terms(_r, DT, NT, DT / 2)
_m = window(DT, NT, T_D)
far_only = np.linalg.norm(BG[1, _m] - TERMS[2, _m]) / np.linalg.norm(TERMS[2, _m])
print(f"term sizes at r = {_r:.2f} m (norm in the window, V/m): near (1/r^3) {np.linalg.norm(TERMS[0, _m]):.3e}, "
      f"intermediate (1/r^2) {np.linalg.norm(TERMS[1, _m]):.3e}, far (1/r) {np.linalg.norm(TERMS[2, _m]):.3e}; "
      f"against the far term alone the centre trace would differ by rel. L2 {far_only:.2f}")

# %% [markdown]
# ### Figures 3 and 4: the three background traces, their errors, and the three dipole terms
#
# Figure 3 overlays the simulation (solid) and the theory (dashed); the fourth panel splits the
# theory of the centre trace into its near, intermediate and far terms: at half a wavelength
# from the antenna they are all of comparable size, and a "far-field only" reference would be
# badly wrong. Figure 4 shows simulation minus theory on its own scale (grey band = window).
# Where does the remaining error come from? Mostly from the **one-cell split of source and
# receiver** (section 1): E_y is stored half a cell off the nodes along y, so the engine feeds a
# node-position dipole as two half-dipoles at y - dy/2 and y + dy/2 and reads the receiver as the
# mean of the two samples there (that is how it puts a station exactly at the coordinate you
# give). Seen from 0.8 m this differs from a point dipole by about 1.7 % and makes the pulse look
# about 15 ps late (measured by the developer with a reference built from the four half-dipole
# pairs; not computed in this file). The smaller remainder, about 0.4 % and a few ps EARLY, is
# **numerical dispersion** (on a grid waves travel at a slightly wrong, frequency-dependent speed;
# with 8th-order space differences the leapfrog time stepping dominates and makes them slightly
# fast), plus the imperfect CPML just above the source. Both parts shrink like dx^2.

# %%
fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
fig4, axs4 = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
fig.suptitle("Fig. 3  Background E_y: simulation (solid) vs analytic dipole field (dashed); right: the three terms")
fig4.suptitle("Fig. 4  Background error: simulation minus analytic")
for k in range(3):
    for a in (axs[k], axs4[k]):
        a.axvspan(T_D * 1e9, (T_D + 4 / F0) * 1e9, color=C_ERR, alpha=0.08, lw=0)
        a.set_xlim(0, (T_D + 6 / F0) * 1e9)
        a.set_title(f"S{k} -> R{k} (x = {SOURCES[k, 0]:.2f} m, 0.8 m below)")
        a.set_xlabel("time (ns)")
    axs[k].plot(t * 1e9, BG[k], color=C_NUM, lw=1.4, label="simulation")
    axs[k].plot(t * 1e9, BG_REF[k], color=C_REF, lw=1.2, ls="--", label="analytic")
    axs[k].text(0.98, 0.05, f"lag {CMP_BG['lag'][k] * 1e12:.1f} ps\nrel. L2 {CMP_BG['l2'][k]:.4f}",
                transform=axs[k].transAxes, ha="right", va="bottom", fontsize=8)
    axs4[k].plot(t * 1e9, BG[k] - BG_REF[k], color=C_ERR, lw=1.0)
    axs4[k].text(0.98, 0.05, f"rel. L2 {CMP_BG['l2'][k]:.4f}", transform=axs4[k].transAxes,
                 ha="right", va="bottom", fontsize=8)
axs[0].set_ylabel("E_y (V/m)")
axs4[0].set_ylabel("E_y difference (V/m)")
axs[0].legend(fontsize=8, loc="upper right")
a = axs[3]
for lab, tr, col, ls in (("near, 1/r^3", TERMS[0], C_3, "-"), ("intermediate, 1/r^2", TERMS[1], C_NUM, "-"),
                         ("far, 1/r", TERMS[2], C_REF, "-"), ("sum", TERMS.sum(axis=0), "k", "--")):
    a.plot(t * 1e9, tr, color=col, lw=1.1, ls=ls, label=lab)
a.set_xlim(T_D * 1e9, (T_D + 3.5 / F0) * 1e9)
a.set_title(f"analytic terms, S1 -> R1 (r = {_r:.2f} m)")
a.set_xlabel("time (ns)")
a.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "forward_3d_fig3_background_vs_analytic.png")
fig4.tight_layout()
fig4.savefig(OUT / "forward_3d_fig4_background_error.png")
plt.close(fig)
plt.close(fig4)

# %% [markdown]
# ## 7. The echo of the point target: arrival times
#
# The scattered field (target run minus background run) holds only the echo of the one target
# node. We compare it with nothing but **straight-ray travel times**: the echo should start at
#
#     t_s = (|s - q| + |q - r|) / v
#
# (s source, q target, r receiver), with its strongest part near t_s + 1.5/f0.
#
# **What is checked: the moveout.** The exact shape of the echo (the target turns the incoming
# wave into a small oscillating electric dipole, from its eps contrast, and a small magnetic
# dipole, from its mu contrast, which then radiate) shifts its peak a little, by an amount that
# depends on the waveform and the near-field terms, not on the geometry. That shift is nearly the
# same on all three traces and cancels when traces are compared with each other. So, as in 2-D,
# we measure for the left and right shots the time shift that best aligns their echo with the
# echo of the centre shot S1 -> R1 (the shortest echo path, 11.2 m), by cross-correlation in the
# windows t_s <= t <= t_s + 4/f0, and compare it with the difference of the ray times (61 ns).
#
# **Threshold (fixed before any simulation of this model was run), three parts, all from
# formulas:**
#
# 1. *Grid dispersion.* The scheme's dispersion relation (the discrete version of
#    omega = v k: (2/(v dt))^2 sin^2(omega dt/2) = sum over x, y, z of
#    [(2/dx) sum_k c_k sin((2k-1) k_i dx/2)]^2) gives the wave speed on the grid for each
#    frequency and direction. For each frequency from 0.5 f0 to 2 f0 we add up the slowness error
#    (phase and group) times the length of each ray leg, and take the difference between a side
#    trace and the centre trace: at most 277.5 ps (group slowness, 2 f0). With the same factor 2
#    as above: 555.1 ps.
# 2. *Near field.* The phase of the dipole factor [1 + 1/(jkr) - 1/(kr)^2] (electric) or
#    [1 + 1/(jkr)] (magnetic) at f0 is a small time shift, largest for the shortest legs, those of
#    the reference trace (6.0 m and 5.2 m): 63.3 + 73.1 = 136.5 ps.
# 3. *Sampling.* dt/4 = 37.4 ps for locating a peak between two samples.
#
# Sum 729.0 ps, rounded up: **800 ps** (one period of the wavelet is 10 000 ps).

# %%
THR_ECHO_MOVEOUT = 800e-12   # s; dispersion 555.1 + near field 136.5 + dt/4 37.4 ps, see the text above

T_S = np.array([t_echo(k) for k in range(3)])     # straight-ray echo times, s
k_ref = int(np.argmin(T_S))                       # the shortest echo path (S1 -> R1)
echo_norm = np.zeros(3)
moveout_meas = np.zeros(3)
peak_offset = np.zeros(3)
m_ref = window(DT, NT, T_S[k_ref])
for k in range(3):
    m = window(DT, NT, T_S[k])
    echo_norm[k] = np.linalg.norm(SC[k, m])
    x = np.zeros(NT)                              # both echo windows on a common time axis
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
      f"{THR_ECHO_MOVEOUT * 1e12:.0f} ps over ray-time differences up to {moveout_ray.max() * 1e9:.2f} ns")

# %% [markdown]
# ### Figure 5: the three echoes
#
# Scattered E_y (target - background) for each shot at its receiver. Dotted: the straight-ray
# arrival t_s; dashed: t_s + 1.5/f0; grey band: the moveout window. In 3-D the echo is weaker
# than in 2-D compared with the direct wave: both legs spread on spheres (1/r each), not on
# cylinders. Its shape also differs: far from source and target each leg's radiation takes one
# more time derivative of the current (section 5), so the echo looks like the second derivative
# of the Ricker, and its biggest lobe is not exactly at t_s + 1.5/f0 (last column of the table
# above). Nothing is plotted on top: the echo is checked by its timing only.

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
fig.savefig(OUT / "forward_3d_fig5_scattered_arrivals.png")
plt.close(fig)

# %% [markdown]
# ## 8. Where the background thresholds come from: grid refinement in a smaller box
#
# Here we repeat the background comparison on grids 1.5, 2, 2.5 and 3 times finer. To fit in
# memory (section 6) these runs use a box of 7.2 m x 6.4 m x 4.4 m with one source at
# (3.6, 3.2, 0.2) m and its receiver 0.8 m below: the same distance to the top face and to the
# two y faces (the full 6.4 m width, both seen inside the window), the same 2 m CPML, and the x and
# bottom faces too far away to be seen inside the window. The record is cut
# 2 ns after the window ends (later samples cannot change earlier ones). The box is first run on
# the tutorial grid too, and its trace must equal the three tutorial traces in the window
# (`box_equivalent`, rel. L2 <= 1e-6): that is the measured proof that the box is the same
# problem.
#
# If the simulation is right, the error must fall like h^2 (h = cell size relative to 10 cm):
# the time stepping is second order and dt is proportional to dx. From the four fine grids alone
# we fit error = C h^p (waveform) and error = L + C h^2 (arrival time, signed), and predict the
# tutorial grid (h = 1). These predictions are the error budget behind the frozen thresholds of
# section 6 (threshold = 2 x prediction, rounded up). `error_budget_consistent` fails if the
# budget ever grows past half of a frozen threshold, e.g. after a change in the library.

# %%
BOX = (7.2, 6.4, 4.4)                            # box size (x, y, z), m
BOX_SRC = np.array([3.6, 3.2, SOURCES[0, 2]])    # source 0.2 m deep, 3.6 m from the x faces
BOX_REC = BOX_SRC + (RECEIVERS[0] - SOURCES[0])  # 0.8 m below it
T_SHORT = T_D + 4.0 / F0 + 2e-9                  # window end + 2 ns


def box_trace(refine):
    """Background E_y trace (nt,) in the box on a grid `refine` times finer than 10 cm; and dt."""
    dx = DX0 / refine
    shape = tuple(int(round(L / dx)) + 1 for L in BOX)
    nt = int(np.ceil(T_SHORT / time_step(dx))) + 1
    setup = build(shape, dx, nt)
    engine = make_engine(setup)
    n_cells_padded = int(np.prod(engine.grid.shape))
    tr, _ = run_shot(engine, setup, BOX_SRC, BOX_REC)
    del engine, setup
    gc.collect()        # free the 3-D arrays before the next, finer grid
    return tr, time_step(dx), n_cells_padded


tic = time.time()
tr1, dt1, _ = box_trace(1)
m1 = window(dt1, len(tr1), T_D)
box_diff = np.array([np.linalg.norm(tr1[m1] - BG[k, :len(tr1)][m1]) / np.linalg.norm(BG[k, :len(tr1)][m1])
                     for k in range(3)])
check("box_equivalent", box_diff.max() <= 1e-6,
      f"box trace vs the three tutorial traces in the window, tutorial grid: rel. L2 {box_diff.max():.2e} <= 1e-6")

REFINES = (1.5, 2.0, 2.5, 3.0)
STUDY = {}
for mfac in REFINES:
    tr, dtm, ncell = box_trace(mfac)
    ref = dipole_field(dist(BOX_SRC, BOX_REC), dtm, len(tr), dtm / 2)[None, :]
    STUDY[mfac] = compare(tr[None, :], ref, dtm, T_D)
    print(f"refinement {mfac}: dx = {DX0 / mfac * 100:.2f} cm, {ncell:,} cells, nt = {len(tr)}, rel. L2 "
          f"{STUDY[mfac]['l2'][0]:.6f}, lag {STUDY[mfac]['lag'][0] * 1e12:.3f} ps ({time.time() - tic:.0f} s so far)")

h = np.array([1.0 / mfac for mfac in REFINES])   # cell size relative to the tutorial grid
e_fine = np.array([STUDY[mfac]["l2"][0] for mfac in REFINES])
lag_fine = np.array([STUDY[mfac]["lag"][0] for mfac in REFINES])
p_fine, logc = np.polyfit(np.log(h), np.log(e_fine), 1)
pred_l2 = max(np.exp(logc), e_fine[-1] * (1.0 / h[-1]) ** 2)        # fit, or p = 2 from the finest grid
(L_lag, C_lag), *_ = np.linalg.lstsq(np.vstack([np.ones_like(h), h ** 2]).T, lag_fine, rcond=None)
pred_lag = abs(L_lag + C_lag)
# order including the tutorial grid, trace by trace
p_all = np.array([np.polyfit(np.log(np.r_[1.0, h]), np.log(np.r_[CMP_BG["l2"][k], e_fine]), 1)[0]
                  for k in range(3)])
budget = {"background rel. L2": (pred_l2, THR_BG_L2, 1.0, "-"),
          "background lag": (pred_lag, THR_BG_LAG, 1e12, "ps")}
print("Error budget for the tutorial grid, predicted from the four fine grids only:")
for name, (b, thr, sc, unit) in budget.items():
    print(f"  {name:20s}: predicted {b * sc:8.4g}   frozen threshold {thr * sc:6.4g}  ({unit})")
check("refinement_order",
      bool(1.5 < p_fine < 2.5 and np.all((p_all > 1.5) & (p_all < 2.5))),
      f"background error falls like h^p: p = {p_fine:.2f} on the four fine grids, {p_all.min():.2f}.."
      f"{p_all.max():.2f} with the tutorial grid; expected 2, accepted 1.5..2.5")
check("error_budget_consistent",
      all(2 * b <= thr * (1 + 1e-9) for b, thr, _, _ in budget.values()),
      "2 x predicted background error <= frozen threshold for both metrics")

# %% [markdown]
# ### Figure 6: grid refinement
#
# The waveform error of the direct wave against the cell size, with the h^2 slope and the frozen
# threshold. The tutorial grid (10 cm, the three traces) is the right-most point.

# %%
fig, a2 = plt.subplots(figsize=(6.4, 4.4))
hh = np.array([DX0 / mfac * 100 for mfac in (1.0,) + REFINES])
e_all = np.r_[CMP_BG["l2"].max(), e_fine]
a2.loglog(hh, e_all, "o-", color=C_NUM, lw=2, ms=8, label="direct wave vs analytic dipole")
a2.loglog(hh, e_all[-1] * (hh / hh[-1]) ** 2, color=C_ERR, ls=":", lw=1, label="slope h^2")
a2.axhline(THR_BG_L2, color=C_REF, lw=1.0, ls="--", label="frozen threshold")
a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
a2.set_xticks(list(hh))
a2.set_xticklabels([f"{v:.3g}" for v in hh])
a2.set_xlabel("cell size dx (cm)")
a2.set_ylabel("relative L2 error")
a2.set_title("Fig. 6  Background error under grid refinement")
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "forward_3d_fig6_background_refinement.png")
plt.close(fig)

np.savez(OUT / "forward_3d_traces.npz", t=t, background=BG, target=TG, scattered=SC,
         analytic_background=BG_REF, sources_m=SOURCES, receivers_m=RECEIVERS, target_m=TARGET)

# %% [markdown]
# ## 9. Summary
#
# * **Direct wave.** On the tutorial grid (15 cells per wavelength at f0, 8th-order space
#   differences) the simulated field of the dipole matches the exact 3-D solution, near,
#   intermediate and far terms together, in absolute units and without any rescaling, to 1.5 %
#   in waveform and 11 ps in time (dt = 150 ps, period 10 ns). The error shrinks like dx^2 on
#   finer grids (p = 1.99). It is mostly the split of the source and the receiver over the two
#   E_y samples half a cell to each side (section 6); numerical dispersion is the smaller rest.
# * **Near field matters.** 0.8 m from the antenna (half a wavelength) the 1/r^2 and 1/r^3 terms
#   change the trace by about 30 % (rel. L2 0.29 against the far term alone). GPR antennas and
#   receivers are often this close.
# * **Echo of the point target.** The echo of the one-cell target is about 1e-5 of the direct
#   wave at the receivers (3-D spreading on both legs), yet target-minus-background isolates it
#   cleanly, and the arrival-time difference between the centre and the side shots (61.2 ns)
#   follows the straight rays to within 0.1 ns. Only the timing of the echo is checked here.
# * **Units and timing matter.** The source is a current moment M (A*m) spread over one cell; it
#   acts half a time step after its sample time.
# * **Same answer on GPU and CPU.** Measured by the developer on 2026-10-17 (this file on the GPU
#   vs. on the CPU, not computed by this file): the traces agreed to 1e-15 of their size, the
#   echoes to 1e-11 of theirs: the same physics summed in a different order.
# * **cpml_type3** (what 'cpml' means today) keeps one time slot for E and H and the absorbing
#   memory only in the layer: the cheapest choice in memory. Saving a boundary band and the
#   frequency-domain Jacobian refuse it and need 'cpml_type2'; every other verb accepts it (the ones
#   that need the previous time level build their own two-slot workspace and give results equal to
#   'cpml_type2').
#
# **Next:** the 2-D tutorials `packages/geohawk-maxwell/tutorials/maxwell/poststack_rtm_tm.py` (imaging) and the three
# reconstruction tutorials show what happens after the forward run.

# %%
wall = time.time() - T_START_WALL
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"Runtime: {wall:.0f} s wall on {GPU_NAME or 'the CPU (not a timed configuration for this 3-D tutorial)'}; "
      f"host {socket.gethostname()}, device: {DEVITO_ACTUAL}; peak host memory of this process {peak_gb:.2f} GB")
n_fail = sum(not ok for _, ok, _ in CHECKS)
print(f"{len(CHECKS)} checks, {n_fail} FAIL")
print(f"figures and data written to {OUT.relative_to(REPO) if REPO is not None else OUT}")
