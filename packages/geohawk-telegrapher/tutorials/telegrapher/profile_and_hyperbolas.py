# %% [markdown]
# # A GPR profile over two buried pipes (2-D telegrapher): hyperbolas, soil velocity and polarity
#
# Runtime (CPU, measured): 65 s wall, linan-Precision-7670, 24 threads, 017c6d0, 2026-10-21
#
# (Whole script on the CPU, library at 017c6d0, fresh compile included: Devito's compiled-code cache
# was empty, so its operators were built during the run; 164 s of CPU time summed over the 24
# OpenMP threads; 0.3 GB peak memory; load average 9.56 just before the start.
# The 62 simulations take most of the time, the exact theory of sections 6 and 8 about 15 s.)
#
# **Where this tutorial sits.** It is the third tutorial of the telegrapher engine. The first one,
# `packages/geohawk-telegrapher/tutorials/telegrapher/forward.py`, checks the engine against the exact field of a line source and
# explains the equation, the containers and the absorbing sponge; read it first if the telegrapher
# engine is new to you. This one does what a GPR crew does in the field: it drags a radar antenna
# along a line, records one trace every 10 cm, and reads the buried objects off the resulting
# picture (a **radargram**). The model is a uniform soil with two buried pipes of different depth and
# different filling. We then check, with numbers:
#
# 1. that **background removal** (pipes run minus no-pipes run) is sound: both runs get the very same
#    absorbing layer, and their difference is exactly zero before the pipes can have any effect
#    (section 5);
# 2. that each pipe's echo is strongest right above it, at the two-way time **2 d / v** to the top of
#    the pipe, after a small correction that the exact theory of a round pipe gives (section 7);
# 3. that the **shape of the hyperbola** gives back the soil velocity v, within 3 % (section 8);
# 4. that the **polarity** of the echo tells a pipe that is slower than the soil (mud-filled) from one
#    that is faster (air-filled) (section 7);
# 5. that the two pipes show up as two separate hyperbolas (section 9).
#
# **How to run it.** From the repository root, once Python can find GeoHawk (the installation
# section of the README says how):
#
#     python packages/geohawk-telegrapher/tutorials/telegrapher/profile_and_hyperbolas.py
#
# or open it cell by cell in Jupyter / VS Code (the `# %%` lines are cell markers). Everything it
# writes goes to `tutorials/_out/telegrapher/`. It uses a GPU if a usable one is found, otherwise the
# CPU (section 2).
#
# **What you should know first:** the wave equation, reflection coefficients at normal incidence,
# Pythagoras, and least-squares fitting. Bessel functions appear once, in section 6, and you can
# use that section as a black box if you have not met them yet.

# %% [markdown]
# ## 1. The physics: a radar profile, and why a pipe becomes a hyperbola
#
# **The equation.** As in the first telegrapher tutorial, the engine solves one scalar wave equation
# for one component E (V/m) of the electric field, the one along the pipes (the y axis, out of the
# picture):
#
#     mu eps d2E/dt2 + mu sigma dE/dt - Laplacian(E) = S
#
# with permittivity eps = eps_r eps0 (F/m), permeability mu = mu0 (H/m: soils are not magnetic),
# conductivity sigma (S/m; zero everywhere here, so the ground is loss-free) and the source term S.
# The radar wave speed is v = 1/sqrt(mu eps) = c0/sqrt(eps_r), with c0 = 0.2998 m/ns the speed of
# light. Nothing changes along y, so the antenna is a line source and each pipe a long cylinder:
# this is a 2-D model.
#
# **A zero-offset profile.** A real GPR antenna holds a transmitter and a receiver a few
# centimetres apart; we put both on the SAME grid node (zero offset). At each of 31 positions along
# the line we fire one pulse and record one trace; the 31 traces side by side, time increasing
# downwards, are the radargram.
#
# **Why a hyperbola.** Put a small object at horizontal position x0, depth D below the antenna line.
# An antenna at x receives its echo after the two-way time
#
#     t(x) = 2 sqrt((x - x0)^2 + D^2) / v,
#
# i.e. t(x)^2 = t0^2 + (2 (x - x0) / v)^2 with t0 = 2 D / v: a hyperbola in the (x, t) picture, with
# its apex (earliest point) right above the object. The apex gives t0 = 2D/v; the flanks give v (far
# from the apex t grows like 2|x - x0|/v). One hyperbola is therefore enough to measure the
# velocity of the soil, and from it eps_r = (c0/v)^2. This is how GPR users calibrate depth.
#
# **A pipe is not a point.** Our pipes have a radius a = 15 cm. The echo comes from the point of the
# pipe NEAREST to the antenna, which lies a closer than the pipe's axis, so
#
#     t(x) = 2 (sqrt((x - x0)^2 + D^2) - a) / v,     D = depth of the AXIS.
#
# Adding the constant 2a/v back gives the point hyperbola of the axis. The radius only shifts all
# times by the same amount, so the **moveout** t(x) - t(x0) (how much later the echo arrives away from
# the apex) does not depend on a. We fit the moveout (section 8). Section 8 also shows what goes wrong
# when the radius is ignored.
#
# **Polarity.** At normal incidence on a flat boundary between media 1 and 2, the reflected field is
# R times the incident one, R = (n1 - n2)/(n1 + n2), n = sqrt(eps_r). Our soil has n1 = 2.5.
# * mud-filled pipe, eps_r = 16, n2 = 4: R = -0.23 (slower inside): the echo has the OPPOSITE sign of
#   the incident pulse;
# * air-filled pipe, eps_r = 1, n2 = 1: R = +0.43 (faster inside): the echo has the SAME sign.
# A pipe is curved, not flat. Section 6 computes its exact echo and shows that this rule still holds
# for our pipes (they are about one wavelength across). For a much smaller object it can fail.
#
# **Background removal.** At zero offset the receiver sits on the source, so every raw trace starts
# with the huge outgoing pulse itself, thousands of times stronger than the pipe echoes. We run every
# shot twice: with the pipes, and in the same soil without them (the **background**). Target minus
# background leaves the pipes' echoes alone. Real data have no background run; section 4 shows the
# field substitute (subtract the average trace) and what it does to the picture.

# %% [markdown]
# ## 2. Setup: imports, CPU or GPU, constants
#
# The cell below shows which GeoHawk Python imports and from where (GeoHawk must be
# installed first; the repository's README says how), and chooses where the simulation runs.
#
# **CPU or GPU?** GeoHawk does not run the time loop in Python. A compiler layer called Devito writes
# the update equation as C code, compiles it and runs it, either on the CPU's cores (OpenMP) or on an
# NVIDIA graphics card (GPU, OpenACC). The physics, the grid, the time step and the checks are the
# same on both; the results agree up to round-off.
#
# The choice is automatic and made BEFORE Devito is imported, because Devito reads its settings once,
# at import:
#
# * a GPU is used only if an NVIDIA card is visible (`nvidia-smi` lists one) AND the NVIDIA compiler
#   `nvc` is on the PATH; with several cards the one with the least memory in use is taken;
# * otherwise the CPU is used, and the cell prints why;
# * your own choice always wins: set `GEOHAWK_TUTORIAL_DEVICE=cpu` or `=gpu` before starting, or set
#   the `DEVITO_*` variables yourself (then nothing is changed).
#
# After the import the cell prints the configuration Devito ACTUALLY uses (read back from Devito).

# %%
import contextlib
import io
import os
import resource
import shutil
import socket
import subprocess
import sys
import time
import warnings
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
# Bessel and Hankel functions and their derivatives, for the exact theory of section 6 only
from scipy.special import jv, jvp, hankel2, h2vp    # noqa: E402

import GeoHawk                                      # noqa: E402  (its __path__ shows where GeoHawk is read from)
# The public import of the telegrapher engine: the engine class, the material container, the grid,
# the absorbing layer, the acquisition (sources/receivers), and the function that builds the
# absorbing sponge (used once, in section 5, to look at the sponge itself).
from GeoHawk.simulations.telegrapher.forward import (   # noqa: E402
    TelegrapherDevito, MaterialGrid, Grid, PMLParams, AcquisitionPhysicalSpace, sponge_damping_profile)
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
C0 = 1.0 / np.sqrt(EPS0 * MU0)   # speed of light, m/s

# A fixed set of plot colours: numerical result, analytic reference, error/guides, extra series.
C_NUM, C_REF, C_ERR, C_3 = "#2a78d6", "#eb6834", "#52514e", "#1baf7a"
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.titlesize": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})


def check(name, ok, detail):
    """Print one falsifiable check as 'CHECK <name> OK|FAIL  <numbers>' and remember it."""
    CHECKS.append((name, bool(ok), detail))
    print(f"CHECK {name} {'OK' if ok else 'FAIL'}  {detail}")


CHECKS = []

# %% [markdown]
# ## 3. The model and the survey
#
# * **Grid:** 201 x 111 nodes in (x, z), dx = dz = 2 cm: 4.0 m wide, 2.2 m deep. x is horizontal, z
#   points down, z = 0 is the top of the model. dy = 1 m along the pipes (it only sets the units of
#   the line source, see the first telegrapher tutorial).
# * **Soil:** eps_r = 6.25 (a moist sand), mu_r = 1, sigma = 0: v = c0/2.5 = 0.1199 m/ns.
# * **No air layer.** The soil continues ABOVE the top of the model, into the absorbing layer: the
#   antennas sit in a soil without end upwards. Real antennas sit on the ground surface, in air; the
#   ground surface would add a strong reflection and bend the rays, so the simple hyperbola formula
#   would no longer be exact. Leaving the air out keeps only the pipes in the picture (try adding it:
#   see "Try" at the end).
# * **Pipe 1, mud-filled:** a plastic drain pipe full of wet mud (eps_r = 16; we ignore the thin
#   pipe wall and the mud's conductivity), axis at x = 0.90 m, z = 0.56 m, radius 15 cm. Its top is at
#   z = 0.41 m.
# * **Pipe 2, air-filled:** an empty plastic pipe (eps_r = 1), axis at x = 3.10 m, z = 1.06 m, radius
#   15 cm. Its top is at z = 0.91 m, half a metre deeper than pipe 1.
#   A pipe is the set of grid nodes within 15 cm of its axis. Each pipe top lies half-way
#   between two node rows (0.40/0.42 m and 0.90/0.92 m), so the staircase of nodes puts the top
#   where we say it is, to within half a cell.
# * **Survey:** 31 antenna positions from x = 0.5 m to 3.5 m every 10 cm, at z = 0.10 m (5 cells below
#   the top of the model), source and receiver on the same node. Positions are absolute coordinates
#   (`Grid.origin` included; we keep the default origin 0, so they are also distances from node 0).
# * **Wavelet:** Ricker, peak frequency f0 = 400 MHz (a common antenna for finding pipes), peak at
#   t = 1.5/f0 = 3.75 ns. Wavelength at f0 in the soil: 0.30 m = 15 cells; the pipes are one
#   wavelength across.
# * **Absorbing layer:** a sponge of 80 cells (1.6 m, 5.3 wavelengths at f0) on all four sides. The
#   first telegrapher tutorial measured that a sponge 5.3 wavelengths thick reflects about 0.05 %,
#   below the grid error, while a thin one (1.3 wavelengths) reflects about 4 %.
# * **Numerics:** 8th-order space differences, float64, time step half of the largest stable one.
#   The fastest medium (air inside pipe 2, at c0) sets that limit. Record length 40 ns.

# %%
DX = 0.02                          # grid spacing dx = dz, m
NX, NZ = 201, 111                  # grid size in nodes (x, z): 4.0 m x 2.2 m
DY = 1.0                           # spacing of the invariant axis y, m (=1: waveform = line source in V/m)
EPS_R_SOIL = 6.25                  # soil relative permittivity (moist sand)
V_SOIL = C0 / np.sqrt(EPS_R_SOIL)  # radar velocity in the soil, m/s
F0 = 400e6                         # Ricker peak frequency, Hz
T_PEAK = 1.5 / F0                  # wavelet peak time, s
T_RECORD = 40e-9                   # record length, s
Z_ANT = 0.10                       # depth of the antenna line, m
X_ANT = np.round(np.arange(0.5, 3.5 + 1e-9, 0.10), 2)   # the 31 antenna positions, m
PIPES = [  # name, axis position (m), radius (m), relative permittivity inside
    dict(name="mud-filled", x0=0.90, z0=0.56, a=0.15, eps_r=16.0),
    dict(name="air-filled", x0=3.10, z0=1.06, a=0.15, eps_r=1.0),
]
SPONGE_CELLS = 80                  # absorbing layer (sponge) thickness in cells (1.6 m)
SPACE_ORDER = 8                    # 8th-order accurate spatial derivatives

for p in PIPES:
    p["d"] = p["z0"] - p["a"] - Z_ANT      # depth of the pipe TOP below the antenna line, m
    p["D"] = p["z0"] - Z_ANT               # depth of the pipe AXIS below the antenna line, m
    n1, n2 = np.sqrt(EPS_R_SOIL), np.sqrt(p["eps_r"])
    p["R"] = (n1 - n2) / (n1 + n2)         # flat-boundary reflection coefficient, soil -> pipe
    p["t2d"] = 2 * p["d"] / V_SOIL         # two-way time to the pipe top, s
    p["i_apex"] = int(np.argmin(np.abs(X_ANT - p["x0"])))   # the antenna position right above it


def second_derivative_weight_sum(order):
    """|a_0| + 2 sum_k |a_k| of the CENTRED second-derivative weights of the given (even) order.

    d2f/dx2 ~ (a_0 f(x) + sum_k a_k (f(x + k dx) + f(x - k dx))) / dx^2, k = 1..order/2. The a_k
    follow from the Taylor series (sum_k a_k k^(2j) = 1 for j = 1, 0 for j > 1), a_0 = -2 sum_k a_k.
    For the shortest wave on the grid the stencil gives -(this sum)/dx^2, the largest value the
    Laplacian can take, which sets the stability limit of the time stepping."""
    M = order // 2
    A = np.array([[float(k) ** (2 * j) for k in range(1, M + 1)] for j in range(1, M + 1)])
    rhs = np.zeros(M)
    rhs[0] = 1.0
    a = np.linalg.solve(A, rhs)
    return float(2.0 * abs(a.sum()) + 2.0 * np.abs(a).sum()), a


W_SUM, A_K = second_derivative_weight_sum(SPACE_ORDER)
# Largest stable step of the loss-free leapfrog in 2-D: dt^2 v^2 * 2 W / dx^2 <= 4, with v the
# FASTEST speed in the model (c0, inside the air-filled pipe).
DT_MAX = 2.0 * DX / (C0 * np.sqrt(2.0 * W_SUM))
DT = 0.5 * DT_MAX
NT = int(np.ceil(T_RECORD / DT)) + 1
t = np.arange(NT) * DT                               # time of row n of a trace, s

x_nodes = np.arange(NX) * DX
z_nodes = np.arange(NZ) * DX
XN, ZN = np.meshgrid(x_nodes, z_nodes, indexing="ij")   # (NX, NZ) node coordinates, m
EPS_R = np.full((NX, NZ), EPS_R_SOIL)                   # relative permittivity WITH the pipes
PIPE_ID = np.zeros((NX, NZ), dtype=int)                 # 0 = soil, 1 / 2 = pipe number
for k, p in enumerate(PIPES):
    inside = (XN - p["x0"]) ** 2 + (ZN - p["z0"]) ** 2 <= p["a"] ** 2 + 1e-12
    EPS_R[inside] = p["eps_r"]
    PIPE_ID[inside] = k + 1


def materials(eps_r):
    """The library's MaterialGrid for a (NX, NZ) map of eps_r: absolute eps (F/m), mu0, sigma = 0."""
    shape = (NX, 1, NZ)
    with contextlib.redirect_stdout(io.StringIO()):
        return MaterialGrid(epsilon=(eps_r * EPS0).reshape(shape), mu=np.full(shape, MU0),
                            sigma=np.zeros(shape), spacing=(DX, DY, DX))


print(f"soil velocity {V_SOIL / 1e9:.5f} m/ns; wavelength at f0 {V_SOIL / F0:.3f} m = "
      f"{V_SOIL / F0 / DX:.1f} cells; dt = {DT * 1e12:.3f} ps, nt = {NT}")
for k, p in enumerate(PIPES):
    print(f"pipe {k + 1} ({p['name']}): axis ({p['x0']:.2f}, {p['z0']:.2f}) m, radius {p['a']:.2f} m, "
          f"eps_r {p['eps_r']:g}, {np.sum(PIPE_ID == k + 1)} nodes; top {p['d']:.2f} m below the antennas, "
          f"2d/v = {p['t2d'] * 1e9:.3f} ns; flat-boundary R = {p['R']:+.3f}")

ant_on_nodes = np.allclose(X_ANT / DX, np.round(X_ANT / DX)) and np.isclose(Z_ANT / DX, round(Z_ANT / DX))
check("model_geometry",
      [int(np.sum(PIPE_ID == k + 1)) for k in range(2)] == [177, 177] and len(X_ANT) == 31
      and ant_on_nodes and all(np.isclose(X_ANT[p["i_apex"]], p["x0"]) for p in PIPES)
      and np.all(EPS_R[PIPE_ID == 0] == EPS_R_SOIL),
      f"2 pipes of {[int(np.sum(PIPE_ID == k + 1)) for k in range(2)]} nodes, 31 antenna positions on "
      f"nodes, one of them right above each pipe axis, everything else soil")
check("time_step_stable", DT <= 0.55 * DT_MAX,
      f"dt = {DT * 1e12:.3f} ps = {DT / DT_MAX:.3f} x the largest stable step {DT_MAX * 1e12:.2f} ps "
      f"(set by c0 in the air-filled pipe)")

# %% [markdown]
# ### Figure 1: model and survey
#
# Relative permittivity of the model: the uniform soil, the slow mud-filled pipe (bright) and the
# fast air-filled pipe (dark). The orange triangles are the 31 antenna positions. Each pipe is drawn
# as the grid nodes it consists of; the thin circle is the round pipe they stand for.

# %%
fig, ax = plt.subplots(figsize=(10.0, 5.2))
ext = [-DX / 2, (NX - 0.5) * DX, (NZ - 0.5) * DX, -DX / 2]
im = ax.imshow(EPS_R.T, extent=ext, cmap="viridis", origin="upper", vmin=0, vmax=17)
fig.colorbar(im, ax=ax, shrink=0.8, label="relative permittivity eps_r")
ax.plot(X_ANT, np.full_like(X_ANT, Z_ANT), "v", ms=5, color=C_REF, label="antenna positions (zero offset)")
for k, p in enumerate(PIPES):
    ax.add_patch(plt.Circle((p["x0"], p["z0"]), p["a"], fill=False, ec="w", lw=0.8, ls="--"))
    ax.annotate(f"pipe {k + 1}: {p['name']}, eps_r = {p['eps_r']:g}\ntop {p['d']:.2f} m below the antennas",
                (p["x0"], p["z0"] + p["a"]), xytext=(0, 12), textcoords="offset points", ha="center",
                va="top", color="w", fontsize=8)
lam = V_SOIL / F0
ax.plot([0.2, 0.2 + lam], [2.0, 2.0], color="w", lw=3)
ax.text(0.2, 1.95, f"one wavelength at {F0 / 1e6:.0f} MHz: {lam:.2f} m", color="w", fontsize=8, va="bottom")
ax.set_xlim(ext[0], ext[1])
ax.set_ylim(ext[2], ext[3])
ax.set_xlabel("x (m)")
ax.set_ylabel("depth z (m)")
ax.set_title(f"Fig. 1  Soil eps_r = {EPS_R_SOIL:g} (v = {V_SOIL / 1e9:.4f} m/ns) with two pipes; "
             f"grid {NX} x {NZ} nodes of {DX * 100:.0f} cm")
ax.legend(loc="lower right", fontsize=8)
ax.grid(False)
fig.tight_layout()
fig.savefig(OUT / "profile_fig1_model.png")
plt.close(fig)

# %% [markdown]
# ## 4. Run the profile
#
# Two engines are built: one on the model with the pipes (the **target**), one on the same soil without
# them (the **background**). Each runs the 31 shots one after the other: at antenna position x the
# source and the receiver are the same node (x, 0.10 m). We keep the 31 + 31 recorded traces. An engine
# is built once and reused for every shot; Devito compiles the update code only the first time.
#
# **A warning from the library, and what it means here.** Before each run the engine estimates the
# shortest wavelength in the model: the highest frequency the source contains (where its spectrum
# has fallen by 20 dB, about 870 MHz for our Ricker) in the slowest medium. The slowest medium here is
# the mud inside pipe 1 (eps_r = 16, v = 0.075 m/ns), with about 4 grid points per wavelength there,
# fewer than the 5 that 8th-order differences want. So the engine warns. The soil itself has about 7
# points per wavelength at that frequency, and 15 at f0. The consequence is that waves travelling INSIDE
# the mud pipe are computed less accurately than waves in the soil; section 8 shows a measurable trace
# of this. We catch the warning and print it once instead of 31 times.

# %%
GRID = Grid(shape=(NX, 1, NZ), spacing=(DX, DY, DX), nt=NT, dt=DT)
with contextlib.redirect_stdout(io.StringIO()):          # PMLParams prints its settings
    SPONGE = PMLParams(width=SPONGE_CELLS, faces=("x-", "x+", "z-", "z+"))
WAVELET = create_ricker_wavelet(center_frequency=F0, time_step=DT, num_samples=NT, dtype=np.float64)


def run_profile(eps_r, label):
    """Fire the 31 zero-offset shots on the model eps_r. Return the traces, shape (31, NT), V/m, and
    the sponge conductivity (S/m) on the engine's padded grid, rebuilt with the engine's own padded
    grid and materials and its sponge settings (section 5). Warnings of the library are collected
    and each different one is printed once."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):  # hide the engine's set-up messages
            engine = TelegrapherDevito(GRID, materials(eps_r), space_order=SPACE_ORDER, pml=SPONGE,
                                       dtype="float64")
        traces = np.zeros((len(X_ANT), NT))
        for i, xa in enumerate(X_ANT):
            here = [[xa, 0.0, Z_ANT]]
            src = AcquisitionPhysicalSpace(locations=here, waveforms={"E": WAVELET[:, None]}, dt=DT, nt=NT)
            rec = AcquisitionPhysicalSpace(locations=here, waveforms={"E": np.zeros((NT, 1))}, dt=DT, nt=NT)
            with contextlib.redirect_stdout(io.StringIO()):  # hide the engine's progress messages
                res = engine.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
            traces[i] = np.asarray(res.sparse_extractions[0].waveforms["E"], dtype=np.float64)[:, 0]
        with contextlib.redirect_stdout(io.StringIO()):
            sponge = sponge_damping_profile(grid=engine.grid, materials=engine.materials,
                                            width=SPONGE.width, faces=list(SPONGE.faces),
                                            power=SPONGE.power, R0=SPONGE.R_0)
    messages = [str(w.message) for w in caught]
    for msg in dict.fromkeys(messages):                  # each different message once, in order
        print(f"library warning during the {label} runs ({messages.count(msg)} times): {msg}")
    return traces, np.asarray(sponge)


tic = time.time()
TG, SPONGE_TG = run_profile(EPS_R, "target")              # with the pipes
BG, SPONGE_BG = run_profile(np.full((NX, NZ), EPS_R_SOIL), "background")   # the same soil, no pipes
SC = TG - BG                                              # the pipes' echoes alone, (31, NT), V/m
print(f"31 target + 31 background shots: {time.time() - tic:.1f} s wall; sponge {SPONGE.width} cells, "
      f"R_0 = {SPONGE.R_0}, power = {SPONGE.power}")

# %% [markdown]
# ### Figures 2 and 3: what background removal does
#
# **Figure 2** shows one raw trace, right above the mud-filled pipe. The outgoing pulse at the antenna
# (left, the same in both runs) is far stronger than anything else; the pipe's echo is invisible on
# that scale. The difference trace (right, 1000 times magnified scale) shows the echo.
#
# **Figure 3** shows three radargrams with the same colour rules (grey scale, white = positive,
# clipped at a fraction of each panel's largest value):
# * left: the raw data; the outgoing pulse is a flat band at the top of every trace, hiding the pipes;
# * middle: what a field geophysicist can do without a background run: subtract the AVERAGE of all
#   31 traces from each trace. Everything that is the same on every trace (the outgoing pulse)
#   disappears, so the hyperbolas appear; but the average also contains a little of the pipe echoes,
#   which is now subtracted everywhere as faint flat bands;
# * right: target minus background, the exact echoes. The dashed curves are the predicted times of
#   the pulse PEAK, 2 (sqrt((x - x0)^2 + D^2) - a)/v + 1.5/f0.

# %%
i1 = PIPES[0]["i_apex"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 3.8))
a1.plot(t * 1e9, TG[i1], color=C_NUM, lw=1.6, label="with the pipes")
a1.plot(t * 1e9, BG[i1], color=C_REF, lw=1.0, ls="--", label="background (no pipes)")
a1.set_title(f"raw traces at x = {X_ANT[i1]:.2f} m (above the mud-filled pipe)")
a2.plot(t * 1e9, SC[i1], color=C_NUM, lw=1.4, label="with pipes - background")
a2.axvline((PIPES[0]["t2d"] + T_PEAK) * 1e9, color=C_ERR, ls=":", lw=1.0, label="2d/v + 1.5/f0")
a2.set_ylim(np.array([-1.2, 1.2]) * np.abs(SC[i1]).max())
a2.set_title(f"difference: the echo; largest |difference| / largest |raw| = "
             f"{np.abs(SC[i1]).max() / np.abs(TG[i1]).max():.1e}")
for a in (a1, a2):
    a.set_xlabel("time (ns)")
    a.set_ylabel("E (V/m)")
    a.legend(fontsize=8)
fig.suptitle("Fig. 2  One zero-offset trace before and after background removal")
fig.tight_layout()
fig.savefig(OUT / "profile_fig2_trace.png")
plt.close(fig)


def hyperbola_peak_time(p, x):
    """Predicted time (s) of the echo's PEAK at antenna x: two-way time to the nearest point of the pipe
    plus the wavelet's peak delay 1.5/f0."""
    return 2 * (np.hypot(x - p["x0"], p["D"]) - p["a"]) / V_SOIL + T_PEAK


MEAN_REMOVED = TG - TG.mean(axis=0, keepdims=True)        # field-style processing, no background run
fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.0), sharey=True)
panels = [(TG, "raw data (with pipes)"), (MEAN_REMOVED, "average trace removed (field method)"),
          (SC, "target - background (exact echoes)")]
for a, (sec, title) in zip(axs, panels):
    clip = 0.3 * np.abs(sec[:, t > 2.5 * T_PEAK]).max()   # clip on the part below the outgoing pulse
    a.imshow(sec.T, cmap="gray", vmin=-clip, vmax=clip, aspect="auto",
             extent=[X_ANT[0] - 0.05, X_ANT[-1] + 0.05, t[-1] * 1e9, 0])
    a.set_title(title)
    a.set_xlabel("antenna position x (m)")
    a.grid(False)
for p in PIPES:
    axs[2].plot(X_ANT, hyperbola_peak_time(p, X_ANT) * 1e9, "--", color=C_REF, lw=1.0)
axs[0].set_ylabel("two-way time (ns)")
fig.suptitle("Fig. 3  Radargrams (white = positive E, black = negative); dashed: predicted peak times")
fig.tight_layout()
fig.savefig(OUT / "profile_fig3_radargrams.png")
plt.close(fig)

# %% [markdown]
# ## 5. Checks: the absorbing layer is the same in both runs, and background removal is exact
#
# Background removal assumes that the two runs of a shot differ ONLY in the pipe nodes: same grid, same
# source, same time step, and the same absorbing layer. The last point needs care. The library sizes
# the sponge's conductivity cell by cell, from the wave impedance sqrt(mu/eps) of the cell it sits in
# (see `sponge_damping_profile`). The pipes are far from the edges, so both runs should get exactly
# the same sponge. If the sponge were sized from a property of the WHOLE model instead (say its slowest
# speed, which the mud pipe changes), the two sponges would differ, and part of "target minus
# background" would be a sponge artefact, not an echo.
#
# **Check 1, the sponge itself.** We rebuild the sponge for both models with the library's own
# function, from each engine's padded grid and materials and the same settings, and compare the two
# arrays bit for bit. They must be identical, and not zero (an empty sponge would make the comparison
# meaningless).
#
# **Why not just look at the traces?** One might hope that a sponge difference shows up in the traces
# long before any echo. It does not, at least not early: the sponge rises slowly from its inner edge
# (the first sponge cell has 1/80^3 of the peak conductivity) and the field there is tiny at early times.
# When the author tried a deliberately broken library whose sponge was sized from the whole model, the
# traces first differed only 47 to 69 steps after the start, after the window of check 2 below. Check 2 alone
# therefore could not have caught that broken library; check 1 does.
#
# **Check 2, exact background removal before the grid allows any influence.** In one time step the
# 8th-order Laplacian reads 4 nodes left, right, up and down, so information moves at most 4 nodes per
# step along x or along z. From the antenna to a pipe node that is (dx_nodes/4 + dz_nodes/4) steps,
# rounded up per axis, and the same back. Before twice that number of steps, the receiver cannot hold
# a single bit that depends on the pipes, so target - background must be EXACTLY zero, not just small.
# We test this with a safety margin of 2 steps (one for the source and one for the receiver, in case
# either touches a neighbouring node). This grid rule is much faster than the wave (about 36 times),
# so it is a statement about the computation, not about the physics: between this step and the
# physical arrival 2d/v the difference is tiny but non-zero, a numerical "precursor" of the scheme.
# We print it, but do not check it. The check also demands that target - background is NOT zero
# later on (otherwise "exactly zero" would prove nothing).

# %%
R_STEP = SPACE_ORDER // 2                    # nodes per time step along one axis (8th order: 4)
ia_nodes = np.round(X_ANT / DX).astype(int)
ka_node = int(round(Z_ANT / DX))
ip, kp = np.nonzero(PIPE_ID > 0)
s_min = np.array([np.min(np.ceil(np.abs(ip - ia) / R_STEP) + np.ceil(np.abs(kp - ka_node) / R_STEP))
                  for ia in ia_nodes]).astype(int)     # fewest steps antenna -> nearest pipe node
N_SAFE = 2 * s_min - 2                       # steps 0 .. N_SAFE-1 must be exactly identical
first_nonzero = np.array([int(np.argmax(SC[i] != 0)) if np.any(SC[i] != 0) else -1 for i in range(len(X_ANT))])
before = np.array([np.abs(SC[i, :N_SAFE[i]]).max() for i in range(len(X_ANT))])
t_phys = np.array([min(2 * (np.hypot(xa - p["x0"], p["D"]) - p["a"]) / V_SOIL for p in PIPES) for xa in X_ANT])
echo_peak = np.abs(SC).max()
precursor = np.array([np.abs(SC[i, t < t_phys[i]]).max() for i in range(len(X_ANT))])
print(f"steps that must be identical: {N_SAFE.min()}..{N_SAFE.max()} (= {N_SAFE.min() * DT * 1e12:.0f} ps .. "
      f"{N_SAFE.max() * DT * 1e9:.2f} ns); physical arrival of the first echo: {t_phys.min() * 1e9:.2f} ns or later")
print(f"first non-zero step of target - background minus the grid bound 2*s_min: "
      f"{(first_nonzero - 2 * s_min).min()} .. {(first_nonzero - 2 * s_min).max()} steps")
print(f"before the physical arrival (precursor of the scheme): max |difference| / largest echo = "
      f"{precursor.max() / echo_peak:.1e}")
sponge_diff = int(np.count_nonzero(SPONGE_TG != SPONGE_BG))
check("sponge_identical",
      SPONGE_TG.shape == SPONGE_BG.shape and sponge_diff == 0 and SPONGE_TG.max() > 0,
      f"sponge of the target and of the background model: {SPONGE_TG.shape} cells (padded), "
      f"{sponge_diff} differ (must be 0); peak conductivity {SPONGE_TG.max():.3g} S/m (must be > 0)")
check("background_subtraction_exact",
      bool(np.all(before == 0.0)) and bool(np.all(first_nonzero >= 0)),
      f"max |target - background| over the first {N_SAFE.min()}..{N_SAFE.max()} steps of all 31 traces = "
      f"{before.max()!r} (must be exactly 0.0); non-zero afterwards on every trace (first non-zero step "
      f"{first_nonzero.min()}..{first_nonzero.max()})")

# %% [markdown]
# ## 6. Theory: the direct pulse, and the exact echo of a round pipe
#
# **The incident pulse after a distance rho.** For the loss-free equation with a line source of
# strength q(t) (V/m), the field at distance rho in a uniform medium is, for each angular frequency
# omega (time dependence exp(+j omega t), k = omega/v),
#
#     E(rho, omega) = -(j/4) H0^(2)(k rho) q(omega),
#
# with H0^(2) the Hankel function of the second kind (see the first telegrapher tutorial, section 5,
# where the engine matches this formula to 0.3 %). We call G(rho)*q the **direct pulse after rho**:
# what a perfect flat mirror (R = +1) at depth d would send back to the antenna is G(2d)*q,
# arriving at exactly 2d/v. A flat boundary with coefficient R would return R G(2d)*q.
#
# **The exact echo of a round pipe.** A pipe of radius a and permittivity eps_2 in a soil eps_1 has an
# exact solution as a sum over angular orders n (a "Mie series" for a cylinder; C. A. Balanis,
# *Advanced Engineering Electromagnetics*, 2nd ed., Wiley 2012, chapter 11; addition theorem of
# Hankel functions, NIST DLMF 10.23.7). Expand the incident wave around the pipe axis, write the field
# inside as sum b_n J_n(k2 r) and the scattered field outside as sum c_n H_n^(2)(k1 r), and demand
# that E and dE/dr are continuous at r = a (our equation has the plain Laplacian, so both are
# continuous). This gives
#
#     c_n = -[k1 J_n'(k1 a) J_n(k2 a) - k2 J_n(k1 a) J_n'(k2 a)]
#           / [k1 H_n'(k1 a) J_n(k2 a) - k2 H_n(k1 a) J_n'(k2 a)]
#
# and, for a source and receiver on the same point at distance rho from the axis,
#
#     E_echo(rho, omega) = -(j/4) q(omega) sum_{n=-inf..inf} c_n [H_n^(2)(k1 rho)]^2
#
# (c_-n = c_n, so the sum is the n = 0 term plus twice the n >= 1 terms). It depends only on the
# distance rho to the axis, by symmetry. The terms fall off quickly once n is larger than k2 a, so a
# few dozen are enough.
#
# **What it tells us before we look at the simulation.** We compare the exact echo at the apex with
# the flat-mirror pulse R G(2d)*q: the time shift that best aligns them (cross-correlation, searched
# within half a period) is the correction Delta to "apex time = 2d/v" that comes from the pipe being
# round, and the sign of their correlation says whether the flat-boundary polarity rule still holds.
#
# Both formulas are evaluated with the FFT on the simulation's own time samples, padded to 8 times
# the record so that the long 2-D tail does not wrap around.

# %%
NPAD = 8 * NT
_tt = np.arange(NPAD) * DT
_a = (np.pi * F0 * (_tt - T_PEAK)) ** 2
Q_F = np.fft.rfft((1.0 - 2.0 * _a) * np.exp(-_a) / DY)       # spectrum of the line source q = w/dy
OMEGA = 2 * np.pi * np.fft.rfftfreq(NPAD, DT)
BAND = (OMEGA > 0) & (OMEGA < 2 * np.pi * 6 * F0)           # the Ricker has nothing above 6 f0
K1 = OMEGA[BAND] / V_SOIL                                   # wavenumber in the soil, 1/m


def direct_pulse(rho):
    """G(rho)*q: the field (V/m) of the line source at distance rho (m) in the soil, shape (NT,)."""
    spec = np.zeros(OMEGA.shape, dtype=complex)
    spec[BAND] = (-1j / 4.0) * hankel2(0, K1 * rho) * Q_F[BAND]
    return np.fft.irfft(spec, NPAD)[:NT]


def exact_pipe_echo(p, rho):
    """Exact zero-offset echo (V/m) of pipe p seen from distance rho (m) to its axis, shape (NT,)."""
    k2 = K1 * np.sqrt(p["eps_r"] / EPS_R_SOIL)               # wavenumber inside the pipe
    a = p["a"]
    n_need = np.ceil(np.maximum(K1, k2) * a).astype(int) + 20   # orders that matter, per frequency
    total = np.zeros(K1.shape, dtype=complex)
    for n in range(int(n_need.max()) + 1):
        use = n <= n_need                                  # skip negligible orders (avoids overflow)
        k1u, k2u = K1[use], k2[use]
        num = k1u * jvp(n, k1u * a) * jv(n, k2u * a) - k2u * jv(n, k1u * a) * jvp(n, k2u * a)
        den = k1u * h2vp(n, k1u * a) * jv(n, k2u * a) - k2u * hankel2(n, k1u * a) * jvp(n, k2u * a)
        term = -(num / den) * hankel2(n, k1u * rho) ** 2
        total[use] += term if n == 0 else 2 * term
    if not np.all(np.isfinite(total)):
        raise FloatingPointError("the cylinder series overflowed")
    spec = np.zeros(OMEGA.shape, dtype=complex)
    spec[BAND] = (-1j / 4.0) * total * Q_F[BAND]
    return np.fft.irfft(spec, NPAD)[:NT]


def echo_window(t_onset):
    """Boolean mask of the echo's main pulse: from t_onset + 0.25/f0 to t_onset + 2.75/f0 (the
    Ricker peaks 1.5/f0 after its onset and is below 2 % of its peak outside +-0.85/f0)."""
    return (t >= t_onset + 0.25 / F0) & (t <= t_onset + 2.75 / F0)


def shift_and_corr(x, y, max_shift, positive=False):
    """Time (s) by which trace x is late w.r.t. trace y, searched within +-max_shift, and the
    normalised correlation there. positive=True: largest positive correlation (same polarity);
    otherwise largest |correlation|. Refined between samples by a parabola through 3 points."""
    cc = np.correlate(x, y, "full")
    lags = np.arange(len(cc)) - (len(y) - 1)
    idx = np.where(np.abs(lags * DT) <= max_shift)[0]
    i = idx[np.argmax(cc[idx] if positive else np.abs(cc[idx]))]
    frac = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1])
    return (lags[i] + frac) * DT, cc[i] / (np.linalg.norm(x) * np.linalg.norm(y))


for p in PIPES:
    m = echo_window(p["t2d"])
    p["mirror"] = np.where(m, direct_pulse(2 * p["d"]), 0.0)       # G(2d)*q, R = +1, windowed
    p["exact"] = exact_pipe_echo(p, p["D"])                         # the exact echo at the apex
    p["delta_th"], p["corr_th"] = shift_and_corr(np.where(m, p["exact"], 0.0), p["mirror"], 0.5 / F0)
    print(f"{p['name']}: exact round-pipe echo vs flat mirror at the apex: shift Delta = "
          f"{p['delta_th'] * 1e12:+.1f} ps, correlation {p['corr_th']:+.3f} (flat-boundary R = {p['R']:+.3f})")

# %% [markdown]
# ## 7. Checks at the apex: the echo is there, its time is 2d/v, its polarity follows R
#
# For each pipe we take the trace right above it (the apex trace), cut the echo window that starts at
# 2d/v, and compare the simulated echo with the direct pulse after 2d (the flat-mirror reference of
# section 6), in the same way as the theory:
#
# * **signal:** the echo must be clearly non-zero (norm above 1e-6 of the largest raw value);
# * **apex time:** t_apex = 2d/v + (shift that best aligns the echo with the reference). The theory
#   says the shift should equal Delta of section 6 (a few tens of picoseconds). We accept a difference
#   of **185 ps**, from an error budget fixed before the simulation was run:
#   1. *Where is the pipe top on the grid?* The round pipe is a staircase of nodes; its boundary
#      lies somewhere between the last soil node and the first pipe node, so its position is uncertain
#      by up to half a cell, dx/2 = 1 cm, i.e. dx/v = 166.8 ps in two-way time;
#   2. *Sampling:* dt/2 = 9.3 ps for locating a correlation peak between samples;
#   3. *Grid dispersion:* the discrete wave travels at a slightly wrong speed. From the dispersion
#      relation of this scheme (leapfrog in time, 8th order in space) between f0/2 and 2.5 f0, along
#      an axis and along a diagonal: at most 4.6 ps per metre, so 2.8 ps (mud pipe, 2d = 0.62 m) and
#      7.4 ps (air pipe, 2d = 1.62 m).
#   Sum 178.9 and 183.5 ps, rounded up to one threshold of 185 ps. (One period of the wavelet is
#   2500 ps.)
# * **polarity:** the sign of the correlation between the echo and the direct pulse: negative for the
#   mud-filled pipe (R < 0), positive for the air-filled one (R > 0).
#
# For information we also print how far the apex time is from the plain 2d/v, and the relative
# difference between the simulated and the exact echo. The theory treats a perfectly round pipe; the
# simulation sees a staircase of nodes, so the waveforms differ a little. This difference has no
# threshold: we have no error budget for the staircase shape, only for the position of the top.

# %%
THR_APEX = 185e-12      # s; half-cell 166.8 + dt/2 9.3 + dispersion <= 7.4 ps, see the text above


def dispersion_time_per_metre():
    """Largest |travel-time error per metre| (s/m) of the discrete scheme in the soil, for
    frequencies f0/2 .. 2.5 f0, along an axis and along a diagonal.

    A plane wave exp(j(omega t - kappa x)) satisfies the leapfrog + 8th-order update exactly if
    (2/dt)^2 sin^2(omega dt/2) = v^2 sum_axes sum_k 2 a_k (1 - cos(k kappa_axis dx)) / dx^2.
    For each omega we solve this for the numerical wavenumber kappa (bisection); the travel time
    per metre is kappa/omega instead of the exact 1/v."""
    worst = 0.0
    kk = np.arange(1, SPACE_ORDER // 2 + 1)
    for f in np.linspace(F0 / 2, 2.5 * F0, 21):
        w = 2 * np.pi * f
        lhs = (2 / DT * np.sin(w * DT / 2)) ** 2 / V_SOIL ** 2
        for theta in (0.0, np.pi / 4):
            def symbol(kap):
                return sum(np.sum(2 * A_K * (1 - np.cos(kk * kc * DX))) / DX ** 2
                           for kc in (kap * np.cos(theta), kap * np.sin(theta)))
            lo, hi = 0.5 * w / V_SOIL, 1.5 * w / V_SOIL
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if symbol(mid) < lhs else (lo, mid)
            worst = max(worst, abs(0.5 * (lo + hi) / w - 1 / V_SOIL))
    return worst


DISP = dispersion_time_per_metre()
for p in PIPES:
    budget = DX / V_SOIL + DT / 2 + DISP * 2 * p["d"]
    print(f"apex-time budget, {p['name']} pipe: half-cell {DX / V_SOIL * 1e12:.1f} + dt/2 {DT / 2 * 1e12:.1f} + "
          f"dispersion {DISP * 1e12:.2f} ps/m x {2 * p['d']:.2f} m = {budget * 1e12:.1f} ps (threshold "
          f"{THR_APEX * 1e12:.0f} ps)")

floor = 1e-6 * np.abs(TG).max()
for p in PIPES:
    m = echo_window(p["t2d"])
    echo = np.where(m, SC[p["i_apex"]], 0.0)
    p["echo_norm"] = np.linalg.norm(echo)
    p["shift"], p["corr"] = shift_and_corr(echo, p["mirror"], 0.5 / F0)
    p["t_apex"] = p["t2d"] + p["shift"]
    p["l2_vs_exact"] = np.linalg.norm(echo - np.where(m, p["exact"], 0.0)) / np.linalg.norm(p["exact"][m])
    print(f"{p['name']} pipe, apex trace x = {X_ANT[p['i_apex']]:.2f} m: ||echo|| = {p['echo_norm']:.3e} V/m; "
          f"t_apex = {p['t_apex'] * 1e9:.4f} ns, t_apex - 2d/v = {p['shift'] * 1e12:+.1f} ps (theory "
          f"{p['delta_th'] * 1e12:+.1f} ps); correlation with the direct pulse {p['corr']:+.3f} (theory "
          f"{p['corr_th']:+.3f}); rel. difference to the exact round-pipe echo {p['l2_vs_exact']:.3f}")

check("signal_nonzero", all(p["echo_norm"] > floor for p in PIPES),
      f"||echo|| at the apex = {PIPES[0]['echo_norm']:.3e}, {PIPES[1]['echo_norm']:.3e} V/m (floor {floor:.1e})")
err_apex = [abs(p["shift"] - p["delta_th"]) for p in PIPES]
check("apex_times", max(err_apex) <= THR_APEX,
      f"|t_apex - (2d/v + Delta)| = {err_apex[0] * 1e12:.1f} ps (mud), {err_apex[1] * 1e12:.1f} ps (air) <= "
      f"{THR_APEX * 1e12:.0f} ps; 2d/v = {PIPES[0]['t2d'] * 1e9:.3f}, {PIPES[1]['t2d'] * 1e9:.3f} ns")
check("polarity", PIPES[0]["corr"] < 0 < PIPES[1]["corr"],
      f"correlation of the apex echo with the direct pulse: mud-filled {PIPES[0]['corr']:+.3f} (R = "
      f"{PIPES[0]['R']:+.2f}, must be < 0), air-filled {PIPES[1]['corr']:+.3f} (R = {PIPES[1]['R']:+.2f}, must be > 0)")

# %% [markdown]
# ### Figure 4: the two apex echoes
#
# Simulated echo (target - background), the exact echo of a round pipe (section 6) and the flat-mirror
# reference R G(2d)*q, on the apex trace of each pipe. The dotted line is 2d/v, the dashed line
# 2d/v + 1.5/f0 (where the peak of a flat-mirror echo would be). Note the opposite polarity of the
# two pipes.

# %%
fig, axs = plt.subplots(1, 2, figsize=(12.0, 3.9))
for a, p in zip(axs, PIPES):
    sel = (t >= p["t2d"] - 1.0 / F0) & (t <= p["t2d"] + 4.0 / F0)
    a.plot(t[sel] * 1e9, SC[p["i_apex"], sel], color=C_NUM, lw=2.0, label="simulation")
    a.plot(t[sel] * 1e9, p["exact"][sel], color=C_REF, lw=1.2, ls="--", label="exact round pipe")
    a.plot(t[sel] * 1e9, p["R"] * direct_pulse(2 * p["d"])[sel], color=C_ERR, lw=1.0, ls=":",
           label=f"flat mirror, R = {p['R']:+.2f}")
    a.axvline(p["t2d"] * 1e9, color=C_ERR, lw=0.8, ls=":")
    a.axvline((p["t2d"] + T_PEAK) * 1e9, color=C_ERR, lw=0.8, ls="--")
    a.set_title(f"{p['name']} pipe, x = {p['x0']:.2f} m: t_apex - 2d/v = {p['shift'] * 1e12:+.0f} ps")
    a.set_xlabel("time (ns)")
    a.legend(fontsize=8)
axs[0].set_ylabel("E (V/m)")
fig.suptitle("Fig. 4  Apex echoes: simulation, exact theory and the flat-boundary picture")
fig.tight_layout()
fig.savefig(OUT / "profile_fig4_apex_echoes.png")
plt.close(fig)

# %% [markdown]
# ## 8. Check: the soil velocity from the shape of each hyperbola
#
# **Picking.** For each pipe we use the 11 traces within 0.6 m of its apex. On each trace we cut the
# echo window around the expected arrival (the window only selects the echo; the time is then
# measured) and find the time shift that best aligns it with the apex echo (largest positive
# cross-correlation: same polarity, same pipe). These shifts are the **moveout** dt(x) = t(x) - t(apex).
# Within 0.6 m the other pipe's echo is at least 3 ns away from the window, so each pick sees one pipe.
#
# **Fitting.** The moveout of a pipe with axis at (x0, D) is
#
#     dt(x) = (2/v) [ sqrt((x - x0)^2 + D^2) - sqrt((x_apex - x0)^2 + D^2) ],
#
# with no radius in it (section 1). For given x0 and D this is a straight line through the origin in
# the unknown 1/v, so the best 1/v has a closed form (least squares); we search x0 (within +-0.2 m of
# the apex trace) and D (0.1 to 2 m) on a grid of 2 mm, then on a grid of 0.05 mm around the best
# point, and keep the (x0, D, v) with the smallest squared misfit.
#
# **Check:** the fitted v must be within **3 %** of the true soil velocity for both pipes; 3 % is a
# student tolerance, about the accuracy a careful field interpretation reaches. Before the simulation
# was run, the same picking and fitting was applied to the exact echoes of section 6: they return v
# within 0.08 % for both pipes, so the method itself is not the limit.
#
# **What limits it, then?** For information we pick the exact echoes here as well (section 6, one
# per antenna position) and print, trace by trace, how much later the simulated echo arrives than
# the exact one. For the deep air-filled pipe the two agree within about a picosecond. For the
# shallow mud-filled pipe the simulated echoes arrive up to about 35 ps late away from the apex,
# growing with the angle, while the apex itself agrees. The hyperbola of a shallow pipe is short in
# time (5 ns of moveout over 0.6 m), and depth and velocity trade off against each other in the fit,
# so these few tens of picoseconds move the fitted velocity by about 2 %. (When this tutorial was
# written the author predicted at most 1 %. The prediction failed for this pipe, and the threshold
# stayed at 3 %.) We have not proved the cause. Two candidates are the staircase shape of the pipe,
# seen at an angle, and the low number of grid points per wavelength inside the mud (section 4).
# Both belong to this pipe only. Which one is it? See "Try".
#
# **For information: the radius ignored.** Many users fit the textbook point hyperbola
# t(x)^2 = t0^2 + (2 (x - x0)/v)^2 straight to the arrival times, as if the echo came from a point.
# For our 15-cm pipes this is a large error, because the radius is comparable to the depth. We print
# what that fit gives, with the same picks.

# %%
APERTURE = 0.6          # m, half-width of the fitted part of each hyperbola
THR_V = 0.03            # relative velocity error accepted


def fit_moveout(xs, dts, x_apex, two_way=2.0):
    """Least-squares (x0, D, v) of the moveout dts(xs) of a pipe; see the text. two_way = 2 is the
    two-way travel time of a zero-offset survey."""
    best = None
    for coarse in (True, False):
        if coarse:                                           # first pass: 2 mm grid
            x0s = np.arange(x_apex - 0.2, x_apex + 0.2 + 1e-9, 0.002)
            Ds = np.arange(0.1, 2.0, 0.002)
        else:                                                # second pass: 0.05 mm around the best
            x0s = np.arange(best[0] - 0.004, best[0] + 0.004, 0.00005)
            Ds = np.arange(best[1] - 0.004, best[1] + 0.004, 0.00005)
        X0, DD = np.meshgrid(x0s, Ds, indexing="ij")
        g = two_way * (np.sqrt((xs - X0[..., None]) ** 2 + DD[..., None] ** 2)
                       - np.sqrt((x_apex - X0[..., None]) ** 2 + DD[..., None] ** 2))
        slowness = (g * dts).sum(-1) / (g * g).sum(-1)       # best 1/v for each (x0, D)
        misfit = ((slowness[..., None] * g - dts) ** 2).sum(-1)
        i = np.unravel_index(np.argmin(misfit), misfit.shape)
        best = (X0[i], DD[i], 1.0 / slowness[i])
    return best


for p in PIPES:
    sel = np.where(np.abs(X_ANT - p["x0"]) <= APERTURE + 1e-9)[0]
    ref = np.where(echo_window(p["t2d"]), SC[p["i_apex"]], 0.0)
    picks = []
    for i in sel:
        t_onset = 2 * (np.hypot(X_ANT[i] - p["x0"], p["D"]) - p["a"]) / V_SOIL
        picks.append(shift_and_corr(np.where(echo_window(t_onset), SC[i], 0.0), ref, 1.0, positive=True)[0])
    p["sel"], p["picks"] = sel, np.array(picks)
    p["x0_fit"], p["D_fit"], p["v_fit"] = fit_moveout(X_ANT[sel], p["picks"], X_ANT[p["i_apex"]])
    p["v_oneway"] = fit_moveout(X_ANT[sel], p["picks"], X_ANT[p["i_apex"]], two_way=1.0)[2]
    # the textbook point hyperbola on absolute times: t^2 = A + B x + C x^2, linear least squares
    t_abs = p["t_apex"] + p["picks"]
    A = np.vstack([np.ones(len(sel)), X_ANT[sel], X_ANT[sel] ** 2]).T
    cA, cB, cC = np.linalg.lstsq(A, t_abs ** 2, rcond=None)[0]
    p["v_point"] = 2.0 / np.sqrt(cC)
    print(f"{p['name']} pipe: {len(sel)} traces x = {X_ANT[sel][0]:.1f}..{X_ANT[sel][-1]:.1f} m, moveout up to "
          f"{p['picks'].max() * 1e9:.2f} ns; fit: v = {p['v_fit'] / 1e9:.5f} m/ns ({(p['v_fit'] / V_SOIL - 1) * 100:+.2f} %), "
          f"x0 = {p['x0_fit']:.4f} m (true {p['x0']:.2f}), axis depth D = {p['D_fit']:.4f} m (true {p['D']:.2f}); "
          f"eps_r from v: {(C0 / p['v_fit']) ** 2:.3f} (true {EPS_R_SOIL})")
    print(f"    radius ignored (point hyperbola on absolute times): v {(p['v_point'] / V_SOIL - 1) * 100:+.1f} %")
    # the same picks on the exact round-pipe echoes of section 6 (information only)
    m0 = echo_window(p["t2d"])
    ref_exact = np.where(m0, p["exact"], 0.0)
    exact_picks = []
    for i in sel:
        rho = np.hypot(X_ANT[i] - p["x0"], p["D"])
        exact_picks.append(shift_and_corr(np.where(echo_window(2 * (rho - p["a"]) / V_SOIL),
                                                   exact_pipe_echo(p, rho), 0.0), ref_exact, 1.0, positive=True)[0])
    p["exact_picks"] = np.array(exact_picks)
    v_exact = fit_moveout(X_ANT[sel], p["exact_picks"], X_ANT[p["i_apex"]])[2]
    print(f"    exact-theory picks: fit v {(v_exact / V_SOIL - 1) * 100:+.3f} %; simulated minus exact pick per "
          f"trace (ps): " + " ".join(f"{d * 1e12:.0f}" for d in p["picks"] - p["exact_picks"]))

check("hyperbola_velocity", all(abs(p["v_fit"] / V_SOIL - 1) <= THR_V for p in PIPES),
      f"fitted v / true v - 1 = {(PIPES[0]['v_fit'] / V_SOIL - 1) * 100:+.3f} % (mud), "
      f"{(PIPES[1]['v_fit'] / V_SOIL - 1) * 100:+.3f} % (air); accepted +-{THR_V * 100:.0f} %")

# %% [markdown]
# ### Figure 5: picks and fitted hyperbolas
#
# Left: the background-removed radargram with the picked arrival times (the apex time plus the
# moveout, circles) and the fitted hyperbolas t(x) = 2 (sqrt((x - x0)^2 + D^2) - a)/v (lines) over the
# fitted aperture; each line is moved in time so that it passes through the apex pick (the fit
# determines the moveout, not the absolute time). Right: the misfit of each
# pick to its fitted hyperbola, in picoseconds (one time sample is 18.5 ps).

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
clip = 0.3 * np.abs(SC).max()
a1.imshow(SC.T, cmap="gray", vmin=-clip, vmax=clip, aspect="auto",
          extent=[X_ANT[0] - 0.05, X_ANT[-1] + 0.05, t[-1] * 1e9, 0])
a1.grid(False)
for p, col in zip(PIPES, (C_REF, C_3)):
    xs = X_ANT[p["sel"]]
    fit_t = 2 * (np.hypot(xs - p["x0_fit"], p["D_fit"]) - p["a"]) / p["v_fit"]
    t_meas = p["t_apex"] + p["picks"]
    off = fit_t[np.argmin(np.abs(xs - X_ANT[p["i_apex"]]))] - p["t_apex"]   # align the curve to the apex pick
    a1.plot(xs, t_meas * 1e9, "o", mfc="none", color=col, ms=5, label=f"picks, {p['name']} pipe")
    a1.plot(xs, (fit_t - off) * 1e9, "-", color=col, lw=1.2,
            label=f"fit: v = {p['v_fit'] / 1e9:.4f} m/ns ({(p['v_fit'] / V_SOIL - 1) * 100:+.2f} %)")
    model_dt = 2 * (np.hypot(xs - p["x0_fit"], p["D_fit"]) - np.hypot(X_ANT[p["i_apex"]] - p["x0_fit"], p["D_fit"])) / p["v_fit"]
    a2.plot(xs - p["x0"], (p["picks"] - model_dt) * 1e12, "o-", color=col, ms=4, label=f"{p['name']} pipe")
a1.set_ylim(25, 0)
a1.set_xlabel("antenna position x (m)")
a1.set_ylabel("two-way time (ns)")
a1.legend(fontsize=7, loc="lower center")
a2.axhline(0, color=C_ERR, lw=0.8)
a2.set_xlabel("x - x_pipe (m)")
a2.set_ylabel("pick - fitted moveout (ps)")
a2.legend(fontsize=8)
fig.suptitle("Fig. 5  Picked echo times and the fitted hyperbolas")
fig.tight_layout()
fig.savefig(OUT / "profile_fig5_hyperbola_fit.png")
plt.close(fig)

# %% [markdown]
# ## 9. Check: the two pipes are resolved
#
# Two objects can be told apart on a radargram when their echoes do not overlap. Here the pipes are
# 2.2 m apart sideways and half a metre apart in depth: their apex times differ by 2 x 0.5 m / v =
# 8.3 ns, more than three periods of the wavelet (1/f0 = 2.5 ns). The check demands that the measured
# apex times differ by more than one period, and that the two fitted axes are where the pipes are
# (printed above). With a smaller depth difference the two hyperbolas would start to merge near the
# crossing of their flanks (see "Try").

# %%
dt_apex = abs(PIPES[1]["t_apex"] - PIPES[0]["t_apex"])
check("two_pipes_resolved", dt_apex > 1.0 / F0,
      f"apex times {PIPES[0]['t_apex'] * 1e9:.3f} and {PIPES[1]['t_apex'] * 1e9:.3f} ns differ by "
      f"{dt_apex * 1e9:.3f} ns > one period {1e9 / F0:.2f} ns; fitted axes at x = {PIPES[0]['x0_fit']:.3f} and "
      f"{PIPES[1]['x0_fit']:.3f} m")

np.savez(OUT / "profile_traces.npz", t=t, x_antenna=X_ANT, target=TG, background=BG, echoes=SC,
         eps_r=EPS_R, dx=DX, z_antenna=Z_ANT)

# %% [markdown]
# ## 10. Summary
#
# * **A radargram is built one antenna position at a time.** 31 zero-offset shots, each a separate
#   simulation; at zero offset every raw trace is dominated by the outgoing pulse itself.
# * **Background removal.** Pipes run minus no-pipes run is exactly zero (bit for bit) until the grid
#   could carry any information about the pipes, and the absorbing sponge, built cell by cell, is
#   identical in both runs (checked directly on the sponge: the traces alone would not show a
#   difference early). After that it is the pipes' echoes alone. Without a background run,
#   subtracting the average trace does most of the job but leaves flat ghosts of the echoes.
# * **Apex time.** Right above each pipe the echo arrives at 2d/v to the pipe top, corrected by a few
#   tens of picoseconds because a pipe is round, not flat; the simulation agrees with the exact
#   round-pipe theory to well within the half-cell uncertainty of where the top of a node staircase lies.
# * **Velocity.** The moveout of each hyperbola gives the soil velocity back within 3 %: to better
#   than 0.1 % from the deep air-filled pipe, to about 2 % from the shallow mud-filled one, whose
#   off-apex echoes the grid delays by a few tens of picoseconds (section 8). The fit must use the
#   pipe's radius (or only the moveout): a point-hyperbola fit overestimates v by 8 to 15 % for
#   pipes this large and this shallow.
# * **Polarity.** The mud-filled pipe (slower than the soil) returns an inverted echo, the air-filled
#   pipe (faster) an upright one, as the flat-boundary coefficient R says, because these pipes are
#   about a wavelength across.
# * **Limits.** 2-D (line source, infinitely long pipes), scalar field (no antenna pattern,
#   no polarisation), no air layer, no losses, no pipe walls. Real data add all of these.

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

# %% [markdown]
# ## Try
#
# Open questions to explore on your own (nothing here is checked; if you change the model, expect some
# CHECK lines above to fail, because their thresholds belong to the model as written):
#
# 1. **Change the model, predict first.** Move the air-filled pipe 0.5 m deeper, or set `EPS_R_SOIL` to
#    4 (dry sand) or 20 (wet clay). Before running, predict the new apex times and whether the
#    hyperbolas get flatter or sharper; which pipe changes its polarity in wet clay, and why? Then put
#    an air layer above the antennas (eps_r = 1 for z < 0.12 m, antennas at 0.10 m): what new events
#    appear in the raw data, and is the hyperbola formula still exact?
# 2. **Read the velocity off the picture.** On Figure 3, read the apex time t0 of the mud-filled pipe
#    and the time t1 of its echo 0.5 m to the side. Using t(x) = 2 (sqrt(x^2 + D^2) - a)/v with
#    a = 0.15 m, solve for v and for eps_r = (c0/v)^2. Repeat while ignoring the radius (a = 0): how
#    wrong is the soil you infer?
# 3. **Find the cause of the 2 %.** Section 8 found the mud pipe's off-apex echoes a few tens of
#    picoseconds late. Halve the grid spacing (double the number of nodes) and see whether the
#    simulated-minus-exact picks shrink, and how fast; or keep the grid and lower eps_r inside the mud
#    pipe to 9 (more grid points per wavelength inside it). Which of the two explanations of section 8
#    survives?
