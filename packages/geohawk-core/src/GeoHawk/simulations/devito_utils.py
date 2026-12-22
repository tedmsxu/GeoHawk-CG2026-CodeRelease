# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Affero General Public License for
# more details.  You should have received a copy of the GNU Affero General
# Public License along with GeoHawk.  If not, see
# <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

"""Shared Devito machinery for every GeoHawk Devito engine (maxwell, acoustic, elastic...).

PHYSICS-AGNOSTIC ONLY. Everything here works through generic hooks -- a ``field_map``
(component name -> Devito field), a ``scaling_for(comp)`` callback, a components dict --
and knows nothing about which wave equation is being solved. Field-update equations,
material handling and anything containing physics stays in the engine files.

Layering contract (mirror of GeoHawk.containers):
  * imports devito + numpy + GeoHawk.mpi_init/containers ONLY -- NEVER an engine
    module (engines import US, not the reverse);
  * admission rule: a piece of machinery moves here only when it is physics-free AND
    at least two engines need it (or verbatim-identical copies already exist).

The authoritative table of contents is ``__all__`` at the end of
this file -- CPML/damping profiles, PML subdomain geometry, source/receiver term
builders, snapshot streaming + MPI stitching, async band I/O, and the setup guards
(dispersion check, dFD key validation).

NOTE: the acoustic engine (simulations/acoustic/) still carries its own ADAPTED variants of
several of these (trimmed signatures, similarity 0.3-0.6) -- converging them onto this module
is a per-function semantic review with its own regression, tracked in LIBRARY_CHANGELOG.
"""

from typing import Tuple, Optional, Union
import copy
import difflib
import math
import os
import time
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from GeoHawk.simulations.injection_coloring import ColoredSparse   # O133
from tqdm import tqdm
import sympy
from devito import (Function, Inc, SubDomain, SubDimension, SparseFunction,
                    PrecomputedSparseTimeFunction, PrecomputedSparseFunction,
                    TimeFunction, SparseTimeFunction, Dimension, Eq,
                    ConditionalDimension)
from examples.seismic import PointSource, Receiver
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, get_mpi_rank, mpi_print, COMM as _comm
from GeoHawk.containers import _as_numpy, Grid, SharedWaveform, FootprintGroups


#############################################################################
# NUMA page placement (opt-in interleave + advisory hint)
#############################################################################
# WHY THIS EXISTS: Devito zero-initializes its Function data on the master
# thread, so under Linux first-touch every page lands on ONE socket and a
# whole-node CPU run is capped at a single socket's memory bandwidth
# (measured 1.5x loss on a 2x EPYC 7443 node; see the GeoHawk-vs-gprMax
# wall-clock study, 2026-08-14). Interleaving pages across sockets removes
# the cap for single-process whole-node runs. Interleave HURTS single-socket
# runs and MPI rank-per-socket runs, where pages should stay socket-local, so
# for a long time the library only hinted and never decided (opt-in).
#
# 2026-09-22 (user order): an AUTO policy now exists, and the reason the old
# ruling gave is exactly what AUTO tests -- it interleaves only when the CPUs
# this process is allowed to run on span two or more NUMA nodes, i.e. only
# when the process can actually consume more than one socket's bandwidth.
# AUTO IS the default since 2026-09-26 (see `_NUMA_DEFAULT_MODE`), flipped on the
# user's ruling once the measurement that separates "auto engaged and helped" from
# "auto never engaged" existed: 65141397 read MPOL_INTERLEAVE from the kernel in the
# marching process and 44/56 pages per node against 2.6/97.4 with it off, at 1.32x.
# So the paragraph above now describes what a DEFAULT run does. The cost it removes
# is real and measured: a library that places nothing by itself leaves a whole-node
# CPU run on one socket's bandwidth, which is the case this predicate exists for.
# A rank pinned to one socket (rank-per-socket MPI) and a single-socket
# machine both see one node and are therefore left alone -- the harmful cases
# are excluded by the predicate, not by asking the user to remember a switch.
# `GEOHAWK_NUMA_INTERLEAVE` remains as the override: on / off / auto.
#
# PAGE-LEVEL EVIDENCE for the sentence above (2026-09-22, curnagl dna027,
# 2x EPYC 7402, two NUMA nodes, cpml_type2 at 320^3 x 313 steps, the pages of
# the running process read from /proc/<pid>/numa_maps 22 s into the march):
#   as shipped                    node0   0.0 %   node1 100.0 %
#   GEOHAWK_NUMA_INTERLEAVE=1     node0  44.3 %   node1  55.7 %
#   numactl --interleave=all      node0  49.7 %   node1  50.3 %
# Only the per-node SHARES are quoted, and only they are comparable between
# arms: one sample at a fixed wall-clock offset lands at a different point of
# each arm's pipeline (the faster arms had gone further), and the resident
# totals and the mapping layout differed between arms for reasons this
# experiment did not resolve.  The shares come from one sample each, so read
# 0 % / 100 % as "one socket", not as three significant figures.
# So the one-socket placement is measured, not inferred, and on that machine
# the opt-in switch bought the same time-stepping cost as the external tool
# (9.71 / 9.76 s vs 9.65 / 9.36 s, two repetitions each, as-shipped
# 11.14 / 12.00 s).  Those seconds are that CPU, that tree and that solver
# path only -- they are not comparable with the numbers measured on the
# 2x EPYC 7443 node quoted above, nor with the cpml_type1 runs of the
# GeoHawk-vs-gprMax study.
#
# DO NOT REACH FOR devito's own first touch (DEVITO_FIRST_TOUCH=1) to fix
# this.  It cannot work for the cpml_type2 boundary memory variables and the
# failure is silent memory corruption, not an error: devito zero-initializes
# a freshly allocated Function by building `Eq(f, 0)` (devito 4.8.21,
# types/dense.py:149 calls builtins.assign), and that equation carries none
# of the index shift a Function living on a SubDimension needs.  The slab psi
# arrays are allocated only `width` cells thick along their face axis while
# devito addresses them in PARENT grid coordinates (the T1 trap recorded in
# maxwell.forward_utils.declare_tm_slab_psi), so on a '+' face the generated
# loop runs `for (x = x_M - x_rtkn0 + 1; x <= x_M; x++)` -- measured on a
# 16-wide parent with a 4-thick slab: parent indices 12..15 written into an
# array whose extent is 0..3.  A small case aborts inside glibc ("corrupted
# size vs. prev_size"); a large one writes past its arrays and keeps going.
# Whatever NUMA placement is wanted, it has to come from the page policy in
# force when the arrays are allocated (as above), never from that path.

_MPOL_INTERLEAVE = 3
_SYS_SET_MEMPOLICY, _SYS_GET_MEMPOLICY = 238, 239   # x86_64 syscall numbers
_NUMA_MASK_BITS = 1024


def _numa_node_count():
    try:
        import re as _re
        nodes = [d for d in os.listdir("/sys/devices/system/node")
                 if _re.fullmatch(r"node\d+", d)]
        return max(len(nodes), 1)
    except OSError:
        return 1


def _current_mempolicy():
    """The calling thread's NUMA policy mode, or None if undeterminable."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        mode = ctypes.c_int(-1)
        ret = libc.syscall(_SYS_GET_MEMPOLICY, ctypes.byref(mode),
                           None, ctypes.c_ulong(0), None, ctypes.c_ulong(0))
        return mode.value if ret == 0 else None
    except Exception:
        return None


def set_numa_interleave():
    """Interleave all future page allocations across every NUMA node
    (the programmatic equivalent of ``numactl --interleave=all``). Returns
    True on success. Call BEFORE large arrays are allocated; the import-time
    policy hook does this automatically when the process spans two or more NUMA
    nodes (see :func:`numa_interleave_decision`)."""
    n = _numa_node_count()
    if n <= 1:
        return True                                   # single socket: no-op
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        mask = (ctypes.c_ulong * (_NUMA_MASK_BITS // 64))()
        for i in range(n):
            mask[i // 64] |= 1 << (i % 64)
        ret = libc.syscall(_SYS_SET_MEMPOLICY, _MPOL_INTERLEAVE, mask,
                           ctypes.c_ulong(_NUMA_MASK_BITS))
        if ret == 0:
            mpi_print(f"NUMA: interleaving page allocations across {n} nodes "
                      "(GEOHAWK_NUMA_INTERLEAVE).")
            return True
        mpi_print(f"NUMA: set_mempolicy failed (errno {ctypes.get_errno()}); "
                  "falling back to default placement.")
    except Exception as exc:                          # non-Linux, sandbox, ...
        mpi_print(f"NUMA: interleave unavailable ({type(exc).__name__}); "
                  "falling back to default placement.")
    return False


def _parse_cpulist(text):
    """CPU ids from a sysfs cpulist string such as "0-23" or "0,2,4-6"."""
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")[:2]
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _numa_node_cpus():
    """{node id: set of its CPU ids} read from sysfs, or {} if unreadable."""
    out = {}
    try:
        import re as _re
        base = "/sys/devices/system/node"
        for d in os.listdir(base):
            m = _re.fullmatch(r"node(\d+)", d)
            if not m:
                continue
            with open(os.path.join(base, d, "cpulist")) as fh:
                out[int(m.group(1))] = _parse_cpulist(fh.read())
    except OSError:
        return {}
    return out


def numa_interleave_decision(affinity, node_cpus, override="", platform="", source="env"):
    """Should this process interleave its pages? ``(interleave, n_nodes, reason)``.

    Pure function of the inputs so the policy can be tested without a machine
    that has the topology in question: ``affinity`` is the set of CPUs the
    process may run on (``os.sched_getaffinity``), ``node_cpus`` maps NUMA node
    id to its CPUs (sysfs), ``override`` is ``GEOHAWK_NUMA_INTERLEAVE``.

    WHY THE PREDICATE IS "CPUs SPAN >= 2 NODES" and not "the machine has >= 2
    nodes": interleaving only pays when the process can read from more than one
    socket's memory controllers, and it HURTS when it cannot (a rank pinned to
    one socket then reads half its pages across the interconnect). Both harmful
    cases -- single-socket machines and rank-per-socket MPI -- present exactly
    one node in the affinity set, so one predicate excludes both. Measured on
    the two-socket case this decides for (curnagl dna027, cpml_type2 320^3):
    interleaved 9.71/9.76 s with pages 44/56 % per node, left alone 11.14/12.00 s
    with 100 % of pages on one node.
    """
    # WHERE the override came from is not inferable from its VALUE: "off" reads the same
    # whether a person exported it or it fell through from _NUMA_DEFAULT_MODE. The caller
    # knows and this function cannot, so the caller says. Why it matters enough to be an
    # argument rather than prose: this reason string is the library's own record of what it
    # did and why -- it is read back as the primary provenance line of any measurement of
    # this policy -- and "forced off by GEOHAWK_NUMA_INTERLEAVE" printed on a machine where
    # nobody set that variable is a false provenance in the one place a reader would trust.
    src = "GEOHAWK_NUMA_INTERLEAVE" if source == "env" else "the library default (_NUMA_DEFAULT_MODE)"
    ov = str(override).strip().lower()
    if ov in ("0", "off", "false", "no"):
        return False, 0, f"forced off by {src}"
    if ov in ("1", "on", "true", "yes"):
        return True, 0, f"forced on by {src}"
    if ov not in ("", "auto"):
        return False, 0, f"unrecognised GEOHAWK_NUMA_INTERLEAVE={override!r}, left alone"
    # A device backend does its own allocation on the card; host page placement
    # is not what limits it, so never touch the policy of a GPU run.
    if "nvidia" in platform or "amd" in platform:
        return False, 0, f"device backend ({platform}), host page placement moot"
    if not node_cpus:
        return False, 0, "NUMA topology unreadable, left alone"
    visible = {n for n, cpus in node_cpus.items() if affinity & cpus}
    n = len(visible)
    if n >= 2:
        return True, n, f"CPUs of this process span {n} NUMA nodes"
    if n == 1:
        return False, 1, ("CPUs of this process live on one NUMA node "
                          "(single socket, or a rank pinned to one socket)")
    return False, 0, "no NUMA node claims the CPUs of this process, left alone"


#: What an unset ``GEOHAWK_NUMA_INTERLEAVE`` means. Flipping this one word to
#: "auto" hands the decision in :func:`numa_interleave_decision` to every run;
#: it stays "off" -- today's behaviour, nothing placed automatically -- until
#: the three acceptance readings the flip was made conditional on exist:
#: (1) two sockets, one process, 48 threads -> decides ON and steps faster;
#: (2) rank-per-socket MPI -> decides OFF, unchanged against today;
#: (3) a single socket -> decides OFF, unchanged against today.
#: The evidence has to precede the irreversible step, not follow it.
#: FLIPPED TO "auto" 2026-09-26 on the user's ruling, AFTER the measurement that ruling
#: made it conditional on. What that measurement had to show, and did (SLURM 65141397,
#: one exclusive two-socket zen2 node, five arms, warm-up then ABBA so a monotone drift
#: in the node cannot be read as an effect):
#:   * that "auto" ENGAGES, from the kernel rather than from the library's intent --
#:     get_mempolicy() == MPOL_INTERLEAVE in the marching process on the auto arms and
#:     NOT on the off arms, read at the same pid that produced the traces;
#:   * that the PAGES MOVE -- 44.3/55.7 and 44.2/55.8 per node on auto, against 2.7/97.3
#:     and 2.6/97.4 on off. Bit-identical counts between arms were pre-registered as the
#:     signature of a dead sampler, i.e. as a VOID condition, not as a result; they did
#:     not occur. The 2026-09-22 tables that DID show that signature stay void.
#:   * what it cost -- auto [9.58, 9.93] s against off [12.62, 13.13] s, intervals not
#:     overlapping, min against min 12.62/9.58 = 1.32x.
#: Quote that 1.32x apart from the older 1.19x: different arms (as-shipped against a
#: forced-on variable, across jobs) measuring a related but different thing.
#: An earlier version of this block read 'FLIPPED TO "auto"
#: 2026-09-23 ... with the readings in hand' and named the two-arm 1720-id regression as
#: the reading that licensed it. THAT CITATION IS WITHDRAWN, and the withdrawal is the
#: point of this paragraph rather than a tidy-up: the arm carrying this patch ran a copy
#: whose default was "off", with GEOHAWK_NUMA_INTERLEAVE unset, so BOTH arms resolved to
#: "no interleave". Their agreement was guaranteed by construction -- the comparison had
#: no input that could make the two sides differ on the auto path, and that path never
#: executed. It does bound something real: the new code neither breaks at import nor
#: disturbs the off path. It bounds nothing about auto.
#: What IS measured and may be quoted: wall clock, three arms, each with its own off
#: control, taken on the 5b6abdd base -- two-socket zen2 11.57 -> 9.74 s and zen3
#: 10.63 -> 8.94 s, both 1.19x -- plus the three acceptance decisions above.
#: What had never been measured until 65141397, and is the reason this flip waited: that
#: the pages actually land interleaved. That is read
#: from numa_maps, not from a green suite, and the 2026-09-22 placement tables are VOID
#: (all three arms printed "sample MISSED" and then a table anyway, and two different
#: machines returned bit-identical counts). Until that reading exists, the two arms of
#: any measurement here must select the policy through GEOHAWK_NUMA_INTERLEAVE
#: explicitly, never by editing this constant -- otherwise the arms differ by a source
#: edit and the run cannot be reproduced from one checkout.
_NUMA_DEFAULT_MODE = "auto"


def _numa_advise_on_import():
    """Apply the page-placement policy once, before any large array exists."""
    try:
        try:
            affinity = os.sched_getaffinity(0)
        except AttributeError:                        # non-Linux
            affinity = set()
        requested = os.environ.get("GEOHAWK_NUMA_INTERLEAVE", "")
        explicit = requested.strip() != ""      # SET BY A PERSON, as opposed to fallen through
        mode = requested or _NUMA_DEFAULT_MODE
        interleave, n, reason = numa_interleave_decision(
            affinity, _numa_node_cpus(), override=mode,
            platform=os.environ.get("DEVITO_PLATFORM", ""),
            # The caller is the only one who knows whether `mode` was exported by a person
            # or fell through from the default; see the note in the decision function.
            source="env" if explicit else "default")
        if not interleave and mode == "off" and explicit:
            # EXPLICIT OPT-OUT path, and the third conjunct is what makes it that. An earlier
            # version guarded on `mode == "off"` alone, after a conjunct on _NUMA_DEFAULT_MODE
            # was dropped as "never true" while the default happened to be "auto". When the
            # default returned to "off" that guard began firing on the DEFAULT path, telling
            # every ordinary run "GEOHAWK_NUMA_INTERLEAVE=off was set explicitly" when nobody
            # had set anything. The lesson is in the shape, not the typo: a condition that
            # asks "was this set by a person?" must read the ENVIRONMENT, which is where that
            # fact lives, and never the resolved value -- the resolved value is the same
            # string in both cases, so it cannot carry the distinction no matter what the
            # default is. Written this way the branch is correct under any future default.
            # Who it is for: someone who set GEOHAWK_NUMA_INTERLEAVE=off, possibly long ago,
            # on a machine where AUTO would help. Say what AUTO would have done, once.
            would, n_would, why = numa_interleave_decision(
                affinity, _numa_node_cpus(), override="auto",
                platform=os.environ.get("DEVITO_PLATFORM", ""))
            if would:
                mpi_print(f"NUMA: nodes visible = {n_would}, interleave = off "
                          f"(GEOHAWK_NUMA_INTERLEAVE={requested!r} was set explicitly; the "
                          f"library default is {_NUMA_DEFAULT_MODE!r}), reason = {why}; "
                          f"this run would go faster "
                          "without that setting. The reading behind that claim, stated so "
                          "it needs no other file: on a two-socket zen2 node, whole node, "
                          "one process, 11.57 -> 9.74 s as the MEAN OF TWO repetitions "
                          "(the first repetition alone read 11.14 -> 9.71 s). Otherwise "
                          "the serial initialization places every page on one socket.")
                return
        if interleave and _current_mempolicy() == _MPOL_INTERLEAVE:
            # the caller already interleaves (numactl): say so, change nothing
            mpi_print(f"NUMA: nodes visible = {n}, interleave = on "
                      "(already set by the caller), reason = policy already MPOL_INTERLEAVE.")
            return
        applied = set_numa_interleave() if interleave else False
        # One line, always: the placement decides whether a whole-node CPU run
        # sees one socket's bandwidth or two, so it must be in the log of every
        # run rather than only when it is switched on.
        mpi_print(f"NUMA: nodes visible = {n}, "
                  f"interleave = {'on' if applied else 'off'}, reason = {reason}"
                  + ("" if interleave == applied else "; set_mempolicy failed"))
    except Exception as exc:                          # never fatal: this is placement, not physics
        mpi_print(f"NUMA: policy not applied ({type(exc).__name__}); default placement.")


_numa_advise_on_import()


#############################################################################
# Boundary Condition Utilities
#############################################################################

def damping_profile(grid: "Grid", width, faces, power, sigma_max) -> np.ndarray:
    """
    Build the artificial-conductivity SPONGE absorber -- the simple alternative to CPML.

    Why this exists: not every solver carries the 12 CPML memory variables. The lossy /
    telegrapher solvers absorb outgoing waves the cheap way instead: grade an artificial
    conductivity up inside the boundary shell so waves decay as they travel through it
    (a "sponge"). It needs NO extra state, but absorbs far less per cell than CPML
    (expect -30..-50 dB vs CPML's -80+), so it is the budget option, not the default.
    This function builds that 3D conductivity array; the solver simply adds it to sigma.

    The damping profile follows a polynomial scaling function:
        sigma(d) = sigma_max * (d / L)^n
    where 'd' is the depth into the damping layer, 'L' is the total width,
    and 'n' is the polynomial power.

    Args:
        grid (Grid): The simulation grid object containing shape and spacing.
                     Note: It is assumed the grid shape already INCLUDES the PML padding.
        width (int): The width of the PML layer.
        faces (list): The faces of the grid where the PML is applied.
        power (float): The polynomial power for the damping profile.
        sigma_max (float): The maximum conductivity value for the damping profile.

    Returns:
        np.ndarray: A 3D array of shape grid.shape containing the artificial conductivity values.
    """
    mpi_print(f"Generating damping profile for faces {faces} with width {width}...")

    # Initialize a zero array of the full grid shape
    # We use float32 as the standard for FDTD unless specified otherwise
    damping = np.zeros(grid.shape, dtype=np.float32)

    if width == 0 or not faces:
        return damping

    # Helper function to generate the 1D polynomial profile
    # d goes from 1 (inner edge) to 'width' (outer edge)
    def _get_1d_profile(w):
        depths = np.arange(1, w + 1, dtype=np.float64)      # spatial depth axis: fp64
        return sigma_max * (depths / w) ** power

    profile_1d = _get_1d_profile(width)

    # Apply the 1D profile to the requested faces by broadcasting

    # --- X-Axis Damping ---
    if 'x-' in faces:
        # Flip the profile so max damping is at index 0
        profile_x_minus = np.flip(profile_1d, axis=0)
        # Reshape to (width, 1, 1) to broadcast across Y and Z
        damping[:width, :, :] += profile_x_minus.reshape(-1, 1, 1)

    if 'x+' in faces:
        # Profile max damping is at the last index
        # Reshape to (width, 1, 1) to broadcast across Y and Z
        damping[-width:, :, :] += profile_1d.reshape(-1, 1, 1)

    # --- Y-Axis Damping ---
    if 'y-' in faces:
        profile_y_minus = np.flip(profile_1d, axis=0)
        # Reshape to (1, width, 1) to broadcast across X and Z
        damping[:, :width, :] += profile_y_minus.reshape(1, -1, 1)

    if 'y+' in faces:
        # Reshape to (1, width, 1) to broadcast across X and Z
        damping[:, -width:, :] += profile_1d.reshape(1, -1, 1)

    # --- Z-Axis Damping ---
    if 'z-' in faces:
        profile_z_minus = np.flip(profile_1d, axis=0)
        # Reshape to (1, 1, width) to broadcast across X and Y
        damping[:, :, :width] += profile_z_minus.reshape(1, 1, -1)

    if 'z+' in faces:
        # Reshape to (1, 1, width) to broadcast across X and Y
        damping[:, :, -width:] += profile_1d.reshape(1, 1, -1)

    mpi_print(f"Damping profile generated. Max value applied: {np.max(damping):.4e}")

    return damping


def compute_cpml_1d_arrays(N: int, width: int, spacing: float, 
                           face_minus: bool, face_plus: bool, 
                           c_max: float, eps_bg: float,
                           dt: float, power: float, R_0: float, 
                           a_max: float, n: float,
                           shift: float = 0.0,
                           kappa_max: float = 1.0,
                           kappa_power: float = None,
                           QC_plot: bool = False,
                           axis_label: str = 'X') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the 1-D CPML coefficient arrays (kappa, b, c) for ONE axis of a
    first-order FDTD solver (Maxwell, acoustic, ... -- the CPML mathematics is identical).

    -------------------------------------------------------------------------
    Why do we need this? (the problem)
    -------------------------------------------------------------------------
    Our computational grid is finite, but we almost always want to model an
    *infinite* medium. If we do nothing special, a wave that reaches the edge
    of the grid bounces off and travels back inward, polluting the solution
    with artificial reflections. A Perfectly Matched Layer (PML) is a thin
    "sponge" wrapped around the edges of the grid that absorbs outgoing waves
    almost perfectly, so the boundary behaves as if the medium continued
    forever. This routine builds the numbers that make one such layer work
    along a single axis (x, y, or z).

    -------------------------------------------------------------------------
    How a CFS-PML works: complex coordinate stretching
    -------------------------------------------------------------------------
    The core trick: *inside the layer only*, we pretend the spatial coordinate
    w (= x, y, or z) is complex. Every derivative d/dw in the governing first-order equations
    is divided by a complex "stretch factor" s_w:

                                  sigma_w
            s_w  =  kappa_w  +  --------------------------
                                  alpha_w + i * omega * eps0

        where   omega = angular frequency,
                eps0  = vacuum permittivity,
                i     = sqrt(-1).

    Making the substitution  d/dw  ->  (1 / s_w) * d/dw  turns a wave that
    would normally oscillate forever into one that DECAYS exponentially as it
    goes deeper into the layer -- and it does so without changing the wave's
    speed and without reflecting it at the interface (that is the "perfectly
    matched" part). The three quantities sigma_w, kappa_w and alpha_w are the
    knobs that shape this decay; each does something different (see below).

    Outside the PML all three take their "off" values (sigma = 0, kappa = 1,
    alpha = 0), which gives s_w = 1, so the equations reduce to their ordinary
    un-stretched form and nothing is absorbed.

    -------------------------------------------------------------------------
    What each knob does (the important part)
    -------------------------------------------------------------------------
    sigma_w  -- the absorber ("conductivity")
        An artificial electrical conductivity that lives only in the layer. It
        is the part of s_w that actually removes energy from the wave, making
        the field amplitude die away exponentially. Larger sigma -> stronger
        absorption; sigma = 0 -> the layer does nothing. This is the main
        absorber for ordinary propagating waves.

    kappa_w  -- the real stretch (kappa >= 1)
        The purely real part of s_w. It literally dilates the effective grid
        spacing deep in the layer. By itself it adds no loss, but it is what
        lets the layer also absorb EVANESCENT waves and waves that strike the
        boundary at a shallow (grazing) angle -- situations a sigma-only PML
        handles poorly. kappa = 1 means "no stretch" (the classic PML).

    alpha_w  -- the complex-frequency shift (CFS)
        Sits right next to i*omega*eps0, so it shifts the pole of s_w off the
        real-frequency axis. Practically, it keeps the layer well-behaved at
        low frequency / DC and over long simulations: it suppresses the slow,
        late-time spurious reflections and numerical drift that a plain PML can
        slowly build up. alpha = 0 recovers the non-shifted PML.

    -------------------------------------------------------------------------
    How the knobs change through the layer (spatial grading)
    -------------------------------------------------------------------------
    Let d be the normalized depth into the layer: d = 0 at the INNER edge
    (touching the physical domain) and d = 1 at the OUTER wall. The profiles
    ramp smoothly so the layer is nearly invisible at the inner edge and
    strongest at the wall:

        sigma(d) = sigma_max * d**power                 # 0 at inner edge -> max at wall
        kappa(d) = 1 + (kappa_max - 1) * d**kappa_power  # 1 at inner edge -> kappa_max at wall
        alpha(d) = alpha_max * (1 - d)**n                # max at inner edge -> 0 at wall

    Note alpha grades the OPPOSITE way to sigma and kappa -- that is intentional
    and standard. sigma_max is not given directly; it is computed from the
    target reflection coefficient R_0 (a smaller R_0 asks for a stronger
    absorber). If kappa_max == 1 the kappa line is skipped entirely so kappa
    stays exactly 1.0.

    -------------------------------------------------------------------------
    What this function returns
    -------------------------------------------------------------------------
    Three 1-D NumPy arrays of length N (one value per grid point along this
    axis; later broadcast across the other two axes):

        kappa : the real-stretch profile kappa(d) above.
        b, c  : the per-cell update coefficients for the CPML "memory" variable
                psi, which stores the running history of the stretched
                derivative. Each time step the solver does
                    psi   <-  b * psi  +  c * d(field)/dw
                and uses, in place of the plain derivative,
                    (1 / kappa) * d(field)/dw  +  psi.
                b and c are derived from sigma, kappa and alpha via the
                standard Roden & Gedney recursion:
                    a = alpha/eps0 + sigma/(kappa*eps0)          (1/s)
                    b = exp(-a * dt)
                    c = sigma / (kappa**2 * eps0 * a) * (b - 1)
                (Outside the PML b = 1 and c = 0, so psi never changes there.)

    -------------------------------------------------------------------------
    Args
    -------------------------------------------------------------------------
    N (int): Total number of grid points along the axis (including the PML).
    width (int): Thickness of the PML region in grid points.
    spacing (float): Grid spacing along the axis (metres).
    face_minus (bool): Put a PML on the minus (low-index) face of this axis.
    face_plus (bool): Put a PML on the plus (high-index) face of this axis.
    c_max (float): Maximum wave speed inside the absorbing layer, m/s (used to size
        sigma_max). The engines pass the largest speed over the layer cells, not over the
        whole model: the damping acts only in the layer, so a fast target deep inside the
        model must not change it (CPML_LAYER_VELOCITY, common.forward_utils.layer_max).
    eps_bg (float): Background permittivity, F/m (used to size sigma_max). The damping
        rate is d = sigma / eps0 with sigma_max = (power + 1) * c_max * eps_bg * ln(1/R_0) /
        (2 * width * spacing); the Maxwell engine passes eps_bg = eps0, so that
        d_max = (power + 1) * c_max * ln(1/R_0) / (2 * width * spacing) in 1/s, the same
        rule as the acoustic and elastic engines (O140).
    dt (float): Time-step size.
    power (float): Polynomial grading exponent for sigma. Typically 2-4.
    R_0 (float): Target reflection coefficient, e.g. 1e-5. Smaller = stronger
        absorber; this is what sets sigma_max internally.
    a_max (float): Peak of the alpha (CFS) profile in 1/s (the code multiplies it by
        eps0, so alpha/eps0 = a_max). 0 switches the frequency shift off, which is the
        PMLParams default.
    n (float): Polynomial grading exponent for alpha.
    shift (float, optional): Half-cell offset for staggered (Yee) grids.
        Use 0.0 for fields sampled on integer nodes and 0.5 for the
        half-shifted ones. Default 0.0.
    kappa_max (float, optional): Peak real stretch at the outer wall.
        kappa_max = 1.0 disables the stretch (and reproduces the old
        conductivity-only PML exactly); values around 5-15 are typical for
        suppressing evanescent / grazing waves. Must be >= 1.0. Default 1.0.
    kappa_power (float, optional): Polynomial grading exponent for kappa.
        If None, reuses ``power`` (so sigma and kappa share one exponent).
        Default None.
    QC_plot (bool, optional): If True, plot the kappa, b and c profiles for
        inspection. Default False.
    axis_label (str, optional): Axis name used in the QC plot titles. Default 'X'.

    Returns:
        (kappa, b, c) : three 1-D np.ndarray of length N. See "What this
        function returns" above.
    """

    EPSILON_0 = 8.8541878128e-12

    if kappa_max < 1.0:
        raise ValueError(f"kappa_max must be >= 1.0, got {kappa_max!r}.")
    if kappa_power is None:
        kappa_power = power

    # When the stretch is disabled (kappa_max == 1) leave kappa at its exact
    # np.ones() initialization rather than evaluating 1 + (kappa_max-1)*d**p, so
    # kappa is bit-exactly 1.0 with no chance of round-off.
    apply_kappa = kappa_max != 1.0

    # float64 throughout: these coefficients are consumed by a solver that may be running in
    # float64, and building them in float32 silently caps the boundary at float32 precision.
    # (Devito casts them down to sim_dtype on assignment, so an fp32 run is unaffected.)
    sigma = np.zeros(N, dtype=np.float64)
    alpha = np.zeros(N, dtype=np.float64)
    kappa = np.ones(N,  dtype=np.float64)
    b     = np.ones(N,  dtype=np.float64)
    c     = np.zeros(N, dtype=np.float64) 

    if width == 0:
        return kappa, b, c

    eta = 1.0 / (c_max * eps_bg)
    pml_depth = width * spacing

    # Theoretical max conductivity
    sigma_max = -(power + 1) * np.log(R_0) / (2.0 * eta * pml_depth)

    # Scale a_max by EPSILON_0 to prevent a_x from blowing up
    alpha_max_scaled = a_max * EPSILON_0

    # face_minus: inner boundary is at width-1. Outer boundary is at 0.
    if face_minus:
        for i in range(width):
            # Calculate depth strictly accounting for the staggered grid shift
            d_minus = (width - i - shift) / width
            d_minus = max(0.0, min(1.0, d_minus)) # Clamp between 0 and 1

            sigma[i] = sigma_max * (d_minus ** power)
            if apply_kappa:
                kappa[i] = 1.0 + (kappa_max - 1.0) * (d_minus ** kappa_power)
            alpha[i] = alpha_max_scaled * ((1.0 - d_minus) ** n)

    # face_plus: inner boundary is at N-width. Outer is at N-1.
    # A staggered (HALF) field sits at (idx + shift) in x, i.e. HALF A CELL DEEPER into the +x
    # PML, so its depth must be d = (i + 1 + shift)/width. The old code used (i + 1 - shift),
    # making the +x staggered profile ~1 cell too shallow -> the right PML absorbed less than the
    # left -> a strong left/right boundary-reflection asymmetry (NODE, shift=0, is unaffected).
    #
    # The loop starts at i = -1, i.e. ONE CELL INSIDE the slab: a staggered sample there sits at
    # N-width-1+shift, whose depth shift/width is already > 0, so it belongs to the sigma support.
    # Restricting the loop to the slab (i >= 0) left that sample at sigma = 0, so sigma JUMPED at
    # every '+' interface while the '-' interface stayed smooth -- measured: the '+' faces reflected
    # 1.77x more than the '-' faces (-71.7 dB vs -76.7 dB).
    #
    # For shift == 0 (NODE) i = -1 gives d = 0, which must be SKIPPED: sigma and kappa take their
    # initial values there anyway, but alpha grades the OPPOSITE way (max at the inner edge), so
    # writing it would put alpha = alpha_max on one cell OUTSIDE the slab -- a support the '-' face
    # does not have. That broke the exact '-'/'+' mirror of the NODE b/c arrays by ~2e-11 whenever
    # a_max != 0 (found 2026-07-13 by the mirror unit test; physically negligible, but the mirror
    # invariant is what catches real registration bugs, so it is kept exact).
    if face_plus:
        for i in range(-1, width):
            idx_plus = N - width + i
            if idx_plus < 0:
                continue
            d_plus = (i + 1 + shift) / width
            d_plus = max(0.0, min(1.0, d_plus))
            if d_plus == 0.0:
                continue

            sigma[idx_plus] = sigma_max * (d_plus ** power)
            if apply_kappa:
                kappa[idx_plus] = 1.0 + (kappa_max - 1.0) * (d_plus ** kappa_power)
            alpha[idx_plus] = alpha_max_scaled * ((1.0 - d_plus) ** n)

    # The core math evaluates perfectly stably
    a_x = (alpha / EPSILON_0) + (sigma / (kappa * EPSILON_0))

    idx = a_x > 1e-15 
    b[idx] = np.exp(-a_x[idx] * dt)
    c[idx] = (sigma[idx] / (kappa[idx]**2 * EPSILON_0 * a_x[idx])) * (b[idx] - 1.0)

    # ---------------------------------------------------------
    # QC Plotting Block
    # ---------------------------------------------------------
    if QC_plot:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 4))

        # Kappa Plot
        plt.subplot(1, 3, 1)
        plt.plot(kappa, label=f'kappa_{axis_label.lower()}')
        plt.title(f'CPML kappa_{axis_label.lower()} Profile')
        plt.xlabel(f'Grid Index ({axis_label}-axis)')
        plt.ylabel(f'kappa_{axis_label.lower()} Value')
        plt.grid()
        plt.legend()

        # b Plot
        plt.subplot(1, 3, 2)
        plt.plot(b, label=f'b_{axis_label.lower()}', color='orange')
        plt.title(f'CPML b_{axis_label.lower()} Profile')
        plt.xlabel(f'Grid Index ({axis_label}-axis)')
        plt.ylabel(f'b_{axis_label.lower()} Value')
        plt.grid()
        plt.legend()

        # c Plot
        plt.subplot(1, 3, 3)
        plt.plot(c, label=f'c_{axis_label.lower()}', color='green')
        plt.title(f'CPML c_{axis_label.lower()} Profile')
        plt.xlabel(f'Grid Index ({axis_label}-axis)')
        plt.ylabel(f'c_{axis_label.lower()} Value')
        plt.grid()
        plt.legend()

        plt.tight_layout()
        plt.show()

    return kappa, b, c



def pin_unpaired_plus_sample(kappa, b, c):
    """Freeze the UNPAIRED '+' sample of a HALF-stagger (shift 0.5) CPML profile (O137).

    THE GEOMETRY. A field staggered along an axis is stored with as many samples as the node
    grid, N; its sample i sits at i + 1/2, so the last one, N-1, sits at N - 1/2 -- half a cell
    BEYOND the last node, on the '+' outer wall. Its mirror position, -1/2, is not on the lattice
    (Devito's halo holds it at zero). Left live, that one sample makes the '+' end of the grid a
    different termination from the '-' end: a mirror-symmetric problem stops being symmetric as
    soon as anything reaches the '+' wall (measured, BACKLOG P3: 1.2e-3 of the global peak in the
    CPML, 1.5e-5 of the direct arrival at the receivers; evidence_CPML_asymmetry/), and a BARE '+'
    face behaves like an approximate pressure release while the bare '-' face is rigid.

    THE RULE. Return copies with ``kappa[N-1] = inf`` (the stored 1/kappa is then exactly 0.0) and
    ``c[N-1] = 0.0``; ``b`` is left as built. Every update INTO a sample at N - 1/2 along this
    axis is a derivative along this axis multiplied by 1/kappa_half, and its CPML memory is driven
    by c_half, so that sample -- and with it the whole plane at N - 1/2 of fields staggered along
    this axis, whose in-plane couplings only feed each other -- stays exactly 0 for all time.
    The '+' end then terminates exactly like the '-' end: a rigid (zero normal particle velocity /
    zero tangential H) wall half a cell beyond the last node, the convention the O99/O121 model
    edge already uses. Measured: mirror residual 0.0 bitwise in every engine and CPML type.

    WHERE IT APPLIES -- the caller's job, because only the engine knows its faces: to the HALF
    arrays of every axis whose '+' face is a PML face or a BARE face. NEVER on an axis whose '+'
    face is an IMAGE face (FreeSurfaceParams / RigidWallParams, O102/O121): there the sample at
    N - 1/2 is a legal degree of freedom of the image construction. NODE arrays are never pinned.
    ``compute_cpml_1d_arrays`` itself does not call this (its default output -- used by the
    deprecated cpml_type0 path and by the profile unit tests -- stays bitwise unchanged).
    """
    kappa = np.array(kappa, dtype=np.float64, copy=True)
    c = np.array(c, dtype=np.float64, copy=True)
    kappa[-1] = np.inf
    c[-1] = 0.0
    return kappa, np.asarray(b, dtype=np.float64), c


class PMLSubDomain(SubDomain):
    """
    One face-slab of the PML shell, as a Devito iteration region (may OVERLAP neighbours).

    Why this exists: the CPML psi recursions must run ONLY inside the absorbing shell --
    running them on the whole grid would waste compute and memory on a region where
    psi is identically zero. Devito's mechanism for "run these equations only here" is
    the SubDomain, so each PML face gets one. These per-face slabs OVERLAP at edges and
    corners (a corner cell belongs to 2-3 slabs); that is fine for the reference solver,
    which assigns (rather than increments) there. Solvers that ADD psi contributions
    (`Inc`, type1) must instead use the NON-overlapping :class:`PMLFieldRegion`
    staircase, where every cell is visited exactly once.

    Parameters:
    - pml_width (int): The thickness of the PML layer in grid points.
    - axis (int): The dimension index (0 for X, 1 for Y, 2 for Z).
    - side (str): 'left' for the minus face, 'right' for the plus face.
    """
    def __init__(self, pml_width, axis, side):
        super().__init__()
        self.pml_width = pml_width
        self.axis = axis
        self.side = side

        # Devito requires a unique 'name' attribute for the C-code generator.
        # We dynamically build names like 'pml_x_left' or 'pml_y_right'.
        axis_label = {0: 'x', 1: 'y', 2: 'z'}.get(axis, f"dim{axis}")
        self.name = f"pml_{axis_label}_{side}"

    def define(self, dimensions):
        # Devito expects a definition for every grid dimension.
        # Non-target dimensions are passed through unchanged (spanning the full domain).
        definition = {}
        for i, dim in enumerate(dimensions):
            if i == self.axis:
                definition[dim] = (self.side, self.pml_width)
            else:
                definition[dim] = dim
        return definition


class InteriorSubDomain(SubDomain):
    """
    The physical model zone: everything EXCEPT the PML shell, as a Devito iteration region.

    Why this exists: it is the complement of the PML regions, letting a solver split its
    work into "cheap physics everywhere it is exact" vs "expensive absorber math only
    where needed". Inside this region kappa == 1 and psi == 0, so the update degenerates
    to the plain loss-free leapfrog -- evaluating it here costs nothing extra and stays
    bit-identical to a boundary-free solver. Together with the PML regions it tiles the
    whole grid: `plus_extra` mirrors the widened '+' faces of the staircase (see
    :func:`build_pml_field_regions`) so the tiling stays exact, with no gap and no overlap.
    """
    name = 'interior'

    def __init__(self, pml_width: int, pml_faces: list, plus_extra: int = 0, labels=None):
        super().__init__()
        self.pml_width = pml_width
        self.pml_faces = pml_faces
        # Every '+' PML region is `plus_extra` cells thicker (see build_pml_field_regions), so the
        # interior must give those cells back or the two would overlap.
        self.plus_extra = plus_extra
        # Physical label of each grid axis IN ORDER. None -> the 3D default (x, y, z). A collapsed
        # lower-dimensional grid (elastic 1D/2D) must pass its ACTIVE labels, e.g. ('x', 'z'),
        # because Devito names a 2D grid's dimensions 'x','y' by POSITION -- not by physics.
        self.labels = tuple(labels) if labels is not None else None

    def define(self, dimensions):
        # ('middle', left_trim, right_trim) isolates the interior; trim a face only if a PML sits
        # on it. Generic over 1D/2D/3D -- with the default labels it reproduces the 3D result
        # dimension-for-dimension.
        labels = self.labels if self.labels is not None else ('x', 'y', 'z')[:len(dimensions)]
        w_plus = self.pml_width + self.plus_extra
        out = {}
        for lab, dim in zip(labels, dimensions):
            left = self.pml_width if f'{lab}-' in self.pml_faces else 0
            right = w_plus if f'{lab}+' in self.pml_faces else 0
            out[dim] = ('middle', left, right)
        return out


class PMLFieldRegion(SubDomain):
    """
    A single box-shaped, NON-overlapping PML region for the heavy CPML *field*
    updates.

    The classic ``PMLSubDomain`` slabs each span the full transverse plane, so
    they overlap in edges/corners and a cell there gets its field written 2-3x.
    Building one ``PMLFieldRegion`` per face as a 'staircase' partition (axis
    priority x>y>z: each face region excludes the PML of higher-priority axes)
    makes the 6 regions disjoint and exactly tile the whole PML shell, so every
    cell's field is updated once. Results are unchanged because the same
    (auto-reducing) ``cur`` expression is applied, just without the redundancy.

    Parameters
    ----------
    name : str
        Unique Devito subdomain name.
    spec : dict[int, tuple]
        Maps axis index (0=x,1=y,2=z) to one of:
        ``('left', w)`` / ``('right', w)`` (PML slab on that face),
        ``('middle', lo, hi)`` (interior part, excluding lo/hi PML cells), or
        ``('full',)`` (span the whole dimension). Axes absent from ``spec``
        default to ``('full',)``.
    """
    def __init__(self, name, spec):
        super().__init__()
        self.name = name
        self._spec = spec

    def define(self, dimensions):
        out = {}
        for i, dim in enumerate(dimensions):
            s = self._spec.get(i, ('full',))
            if s[0] == 'full':
                out[dim] = dim
            elif s[0] == 'middle':
                out[dim] = ('middle', s[1], s[2])
            else:  # 'left' or 'right'
                out[dim] = (s[0], s[1])
        return out


class AnchoredPMLIncRegion(SubDomain):
    """End-anchored, UNIQUELY-NAMED iteration region for the slab-psi (cpml_type2) Inc.

    Why this exists (MPI_3RANK_COLLAPSE.md, fix campaign 2026-08-31): the middle-form
    Inc regions kept devito from fusing an Inc with the next psi recursion (trap T4),
    but a middle SubDimension is non-local: on an MPI rank whose localized range is
    empty, the OpenACC runtime path of that section costs ~1.4 s/step (12-200x
    collapse when a PML face sits on a decomposition axis). An end-anchored
    ('left'/'right') region localizes to thickness 0 on non-owning ranks and is
    skipped for free -- the type1-staircase behaviour, measured healthy at 3 ranks.

    The naive ('left', w) spec CANNOT be used instead (fix attempt #1, rolled back):
    devito's SubDomain finalize names every spec-built SubDimension ``i<dim>`` and
    caches symbols by (name, parent, thickness), so a same-side same-thickness Inc
    region receives THE SAME SubDimension object as the recursion slab -- identical
    iteration space -- and T4's illegal fusion returns (measured: the two equations
    land in one loop nest). This class instead builds its face-axis SubDimension
    MANUALLY with a unique name (``i<dim>_<region name>``), which devito's finalize
    accepts as-is (the ``isinstance(v, Dimension)`` branch): distinct symbol, no
    fusion, and still the local (cheap-empty-rank) left/right runtime path. Same
    cells as the middle form it replaces: left = [0, w), right = [n-w, n).
    """
    def __init__(self, name, axis, side, thickness):
        super().__init__()
        self.name = name
        self.axis = axis
        self.side = side            # 'left' | 'right'
        self.thickness = thickness

    def define(self, dimensions):
        out = {}
        for i, dim in enumerate(dimensions):
            if i == self.axis:
                ctor = {'left': SubDimension.left,
                        'right': SubDimension.right}[self.side]
                out[dim] = ctor(f'i{dim.name}_{self.name}', dim, self.thickness)
            else:
                out[dim] = dim
        return out



def build_pml_field_regions(pml_width: int, pml_faces, axis_names: Tuple[str, ...] = ('x', 'y', 'z'),
                            plus_extra: int = 0) -> list:
    """
    Partition the PML shell into NON-overlapping boxes (the 'staircase') -- the
    exactly-once iteration geometry that increment-style CPML solvers require.

    Why this exists: the simple per-face slabs (:class:`PMLSubDomain`) overlap at edges
    and corners, so a solver that ADDS its psi contribution (`Inc`, as type1 does) would
    add a corner cell 2-3 times -- wrong physics, silently. This function re-cuts the
    shell into disjoint boxes so every PML cell is visited exactly ONCE; the price is
    more (but smaller) regions, hence 'staircase'. Returns a list of
    ``PMLFieldRegion`` (possibly empty). Axis priority follows ``axis_names`` order:
    each face region keeps its own PML slab, excludes the PML of higher-priority
    axes (so it doesn't double-cover their slabs), and spans lower-priority axes
    fully. Together with the interior subdomain they tile the whole grid.

    ``axis_names`` maps each Devito grid axis (by position) to the PHYSICAL axis label
    used in ``pml_faces``. The 3D default is the identity ('x','y','z'). The 2D TM solver
    runs on the two non-singleton physical axes, so it passes e.g. ``('x','z')``: Devito
    axis 0 is physical x and Devito axis 1 is physical z, and the faces are looked up
    under their physical names.
    """
    if pml_width <= 0:
        return []

    # `plus_extra` grows every '+' region inward by that many cells (see the note in the 2D TM
    # solver): a staggered field's psi on a '+' face lives one cell further in than the slab, so
    # without it the '+' and '-' faces are not exact mirrors. The 'middle' trims below use the
    # same widened extent, so the regions stay a NON-overlapping partition of the PML shell.
    def trim(j):  # interior extent of axis j (exclude its PML faces)
        lo = pml_width if f'{axis_names[j]}-' in pml_faces else 0
        hi = (pml_width + plus_extra) if f'{axis_names[j]}+' in pml_faces else 0
        return ('middle', lo, hi)

    regions = []
    for ax in range(len(axis_names)):
        for side, tag in (('left', '-'), ('right', '+')):
            if f'{axis_names[ax]}{tag}' not in pml_faces:
                continue
            w = pml_width + plus_extra if side == 'right' else pml_width
            spec = {ax: (side, w)}
            for j in range(ax):                 # higher-priority axes -> exclude their PML
                spec[j] = trim(j)
            # lower-priority axes (j > ax) default to ('full',)
            regions.append(PMLFieldRegion(f'pmlfld_{axis_names[ax]}_{side}', spec))
    return regions


#############################################################################
# Source Utilities
#############################################################################

def gaussian_source_functions(devito_grid, nt, name, waveform, locations,
                               spacing, sigma, sim_dtype):
    """
    Trade the point source's grid noise for a finite, band-limited source footprint.

    Why this exists: a 1-cell Dirac source excites every wavelength the grid can carry,
    including the barely-resolved ones near Nyquist -- they disperse, ring, and depend on
    where the source sits relative to the staggered nodes. Spreading the injection over a
    small Gaussian blob (a few cells of sigma) keeps the same radiated wavelet but cuts
    that high-wavenumber noise at the cost of a slightly smeared near field. Activated by
    ``dFD['source_gaussian_sigma']``.

    Build (src_time, src_space) Devito Functions for a spatially-smoothed Gaussian
    point source -- a regularized alternative to the Dirac-delta PointSource.

    Removing the point-source singularity keeps the whole computational domain
    differentiable, which restores the formal spatial convergence order of the
    finite-difference scheme.  Use it via dFD['source_type'] = 'gaussian'.

    Returns
    -------
    src_time  : 1D Devito Function over the time axis holding the source wavelet.
    src_space : Devito Function over the grid holding a NORMALIZED (sum == 1)
                Gaussian footprint summed over all source points.  Unit-sum
                normalization makes the total injected moment identical to the
                point source (independent of sigma and grid resolution), so the
                smoothed source converges to the ideal point source at O(sigma^2).

    Notes
    -----
    `sigma` is either a scalar (isotropic footprint, the default) or one value per grid
    axis (an ellipsoidal footprint) -- see the body. `locations` must already be projected
    onto the devito-grid dimensions, and `spacing` is the per-dimension spacing of the devito
    grid, so the Gaussian is evaluated in the same relative coordinate frame as the field
    nodes.  The Inc expression is built by the caller (each solver supplies its own amplitude
    scaling, replacing the PointSource `src` with `src_time * src_space`).
    """
    # Time-axis Function: indexed by the grid time dimension, full length nt.
    time_dim = devito_grid.time_dim
    src_time = Function(name=f'src_time_{name}', dimensions=(time_dim,),
                        shape=(int(nt),), dtype=sim_dtype)
    wf = _as_numpy(waveform, dtype=sim_dtype)
    if wf.ndim == 2:
        # All Gaussian footprints of this component share a single time wavelet.
        wf = wf[:, 0]
    src_time.data[:] = wf

    # Spatial Function: normalized Gaussian footprint over the (active) grid.
    # space_order=1, NOT 0 (2026-08-20): the staggered target field averages this
    # array at [i]+[i+1], and a halo-less full-grid Function makes devito SHRINK the
    # whole operator's iteration maximum (x_M/y_M/z_M) to keep that read in bounds.
    # Every region anchored to the iteration maximum then silently moves: the
    # cpml_type2 middle-form psi-Inc regions lost their innermost space_order+1 PML
    # cells (the dielectric-box 25x absorption regression, DEFECT_dielectric_
    # absorption.md), and the domain's far-end cells froze for EVERY pde_type. The
    # one-cell halo (allocated zero) restores the full iteration span.
    src_space = Function(name=f'src_space_{name}', grid=devito_grid,
                         space_order=1, dtype=sim_dtype)
    shape = tuple(devito_grid.shape)
    axes = [np.arange(n, dtype=np.float64) * float(s) for n, s in zip(shape, spacing)]
    mesh = np.meshgrid(*axes, indexing='ij')

    # sigma may be a scalar (ISOTROPIC, the default) or one value PER AXIS (anisotropic):
    # an ellipsoidal footprint. Anisotropy is useful when the physical smoothing scale differs
    # by direction -- e.g. a source spread along a bedding plane, or a footprint that must stay
    # narrow across a thin layer but may be wide along it.
    sig = np.asarray(sigma, dtype=np.float64)
    sig = np.full(len(shape), float(sig)) if sig.ndim == 0 else sig
    if sig.shape != (len(shape),):
        raise ValueError(f"gaussian source sigma must be a scalar or {len(shape)} per-axis values, "
                         f"got shape {sig.shape}.")
    if np.any(sig <= 0):
        raise ValueError(f"gaussian source sigma must be positive on every axis, got {sig}.")
    footprint = np.zeros(shape, dtype=np.float64)
    for loc in _as_numpy(locations, dtype=np.float64):
        r2 = sum((mesh[d] - float(loc[d])) ** 2 / (2.0 * sig[d] ** 2) for d in range(len(shape)))
        G = np.exp(-r2)
        G = G / np.sum(G)        # unit-sum normalization -> matches point-source moment
        footprint += G
    src_space.data[:] = footprint.astype(sim_dtype)

    return src_time, src_space


def initial_field(field_map, grid, dFD, sim_dtype, active_dims=None):
    """Preset a single-wavenumber plane-wave INITIAL CONDITION (NOT a source).

    This is a *field pre-load* (writes the t=0 field buffers before the Operator
    runs), distinct from the `Inc` forcing built by `build_source_terms`. Its main
    use is numerical-dispersion validation: a single spatial Fourier mode oscillates
    in time at the scheme's numerical angular frequency omega(k), so recording any
    receiver and reading its temporal frequency yields v_num/c = omega/(c|k|), to be
    compared against the analytical von Neumann dispersion relation. No source, and
    (for a domain-fitting wavenumber) no broadband/Nyquist contamination.

    Activated by ``dFD['initial_field']`` (dict):
      kind      : 'cosine' (default) -> seed ONE E component = amp*cos(k.x), H=0
                  (a standing single mode; its temporal frequency IS omega(k),
                  robust to the E/H impedance and to direction).
                  'plane_wave'       -> travelling eigenmode: also seed a partner H
                  with the half-time-step leapfrog phase (needs 'partner','omega').
      component : field component to seed (engine-defined name, e.g. 'Ez').
      k         : (kx,ky,kz) wavevector [rad/m].
      amplitude : peak amplitude (default 1.0).
      phase     : spatial phase offset [rad] added inside the cosine (default 0.0).
                  Use phase=-pi/2 to seed amp*sin(k.x) -- a CAVITY eigenmode that
                  vanishes at a domain wall (k=n*pi/L), so it is consistent with the
                  zero-halo (PEC-like) boundary and does NOT inject boundary error,
                  unlike the cosine antinode-at-wall. Required for a clean bounded-box
                  standing-mode convergence test.
      partner / omega / eta : REQUIRED for kind='plane_wave'; eta is the medium's wave
                  impedance pairing the two components (engine-supplied -- EM: sqrt(mu/eps)).
                  direction : optional (default +1.0).

    ``active_dims`` (None -> (0, 1, 2)) selects the physical axes carried by the Devito
    grid, so ``k`` and ``spacing`` are always given in the full 3D frame even when the
    2D TM solver runs on two of the axes.
    """
    spec = dFD.get('initial_field')
    if not spec:
        return
    if active_dims is None:
        active_dims = (0, 1, 2)
    active_dims = tuple(active_dims)
    spacing = tuple(float(grid.spacing[i]) for i in active_dims)

    def stagger_coords(field):
        """Physical coords of `field`'s own grid points (half-cell offset where staggered).

        On a staggered grid each field component lives at its own position: a component
        staggered along x sits at x = (i + 1/2) dx, half a cell from the grid node i dx.
        A plane wave seeded at the node positions instead is a DIFFERENT mode (phase off by
        k_x dx / 2), so the partner field of a 'plane_wave' seed would not be an eigenmode.

        Devito reports ``field.staggered`` as one 0/1 FLAG per entry of ``field.dimensions``,
        time included: TimeFunction(staggered=(x, z)) -> (0, 1, 1), staggered=x -> (0, 1, 0),
        NODE -> all zeros, CELL -> all ones (time too), None -> (). It does NOT return the
        Dimension objects, so a test ``d in set(field.staggered)`` is False for every axis --
        that was the STAGGER-COORDS-FIX bug (2026-10-20): the half-cell shift was never applied.
        Here the flags are paired with the field's own dimensions and only the SPACE axes
        are read; the time flag (set by CELL) is ignored.
        """
        dims = field.grid.dimensions
        flags = tuple(field.staggered or ())
        if flags and len(flags) != len(field.dimensions):
            raise RuntimeError(
                f"cannot pair staggered flags {flags} of {field.name!r} with its dimensions "
                f"{field.dimensions}; refusing to guess which axis is shifted.")
        shifted = {d for d, s in zip(field.dimensions, flags) if s}
        return [np.arange(field.grid.shape[i], dtype=np.float64) * spacing[i]
                + (0.5 * spacing[i] if d in shifted else 0.0)
                for i, d in enumerate(dims)]

    comp = spec['component']
    f = field_map[comp]
    amp = float(spec.get('amplitude', 1.0))
    phase = float(spec.get('phase', 0.0))
    kvec_full = np.asarray(spec['k'], dtype=np.float64)
    kvec = [kvec_full[i] for i in active_dims]
    nd = len(active_dims)

    XE = np.meshgrid(*stagger_coords(f), indexing='ij')
    phiE = sum(kvec[d] * XE[d] for d in range(nd))
    f.data[0] = (amp * np.cos(phiE + phase)).astype(sim_dtype)

    if spec.get('kind', 'cosine') == 'plane_wave':
        g = field_map[spec['partner']]
        if 'eta' not in spec:
            raise ValueError("initial_field kind='plane_wave' requires 'eta' -- the medium's wave "
                             "impedance pairing the two seeded components (EM: sqrt(mu/eps)). "
                             "There is no physics-neutral default.")
        eta = float(spec['eta'])
        omega = float(spec['omega']); s = float(spec.get('direction', 1.0))
        XH = np.meshgrid(*stagger_coords(g), indexing='ij')
        phiH = sum(kvec[d] * XH[d] for d in range(nd))
        # leapfrog: H stored half a step behind E
        g.data[0] = (s * amp / eta * np.cos(phiH + phase + 0.5 * omega * grid.dt)).astype(sim_dtype)


# ------------------------------------------------------------------------------------------
# O154: material factors of a point injection are read at the node that receives the weight.
#
# Devito 4.8.21's linear injection ``src.inject(field, expr=src * scale)`` evaluates every grid
# Function inside ``scale`` (vel2, buoyancy, mu*eps, Ce_b, ...) ONCE per point, at the base
# corner posx = floor((x - o) / h) of the 2^d interpolation window, and uses that one value for
# all corners. For a station exactly on node k, (x - o) / h is often k - 1e-15 in floating point:
# floor gives k - 1, px ~ 1, the weight still lands on node k, but the material is read from
# cell k - 1. Whether it rounds below depends on the compiler's arithmetic (gcc -ffast-math
# multiplies by 1/h, nvc divides), so CPU and GPU were each wrong at DIFFERENT stations:
# measured on 48 on-node stations at h = 4e-5 m, 22 wrong cells on CPU and 6 on GPU; at
# h = 0.05, 0 on CPU and 8 on GPU (O141's telegrapher gate, eps 1 % off). Receivers are not
# affected: their expression carries no material.
#
# The rule (user ruling 2026-10-08, O154 option A): on the host, sample each such Function at
# the node the weight lands on -- the nearest node when the station is within 1e-9 cells of a
# node, otherwise floor, exactly as before -- and hand the kernel those values as a per-point
# array on the injection's own sparse dimension. The expression tree is otherwise unchanged.
# One hook on Devito's LinearInterpolator covers every coordinate-based injection site in the
# library (45 at the time of writing), and applies only to calls made from GeoHawk modules: user
# Devito code is untouched. The precomputed footprint path (integer grid points chosen on the
# host) does not go through it and is unchanged.
#
# Coordinates and material values must be final when ``inject`` is called -- they are at every
# site (coordinates are assigned on the line before, materials when the workspace is built).
_NODE_TOL = 1e-9
_NODE_SAMPLING = True        # module switch for the O154 strike test only; not a user option
_NODE_SAMPLING_SKIPPED = set()   # (name, indices) of grid Functions met at a shifted index (the O154 tests require none)
_PER_NODE_MATERIAL = True    # O165-A: per-corner material (True); False = O154's one value per point -- gates/strikes only


def _node_index(coords, devito_grid):
    """Per-point integer node indices: nearest node within ``_NODE_TOL`` cells, else floor."""
    q = (np.asarray(coords, dtype=np.float64) - np.asarray(devito_grid.origin, dtype=np.float64)) \
        / np.asarray(devito_grid.spacing, dtype=np.float64)
    r = np.rint(q)
    return np.where(np.abs(q - r) < _NODE_TOL, r, np.floor(q)).astype(np.int64)


def _values_at_nodes(fn, k):
    """``fn`` (a grid Function) at global node indices ``k`` (npoint, ndim), on every rank.
    Under MPI each rank fills the nodes it owns and the sum is shared."""
    dist = fn.grid.distributor
    k = np.clip(k, 0, np.asarray(fn.grid.shape) - 1)
    if dist.nprocs == 1:
        return np.asarray(fn.data)[tuple(k.T)].copy()
    loc = np.asarray(fn.data._local)
    start = np.array([int(g[0]) if len(g) else 0 for g in dist.glb_numb])
    own = np.all((k >= start) & (k < start + np.array(loc.shape)), axis=1)
    vals = np.zeros(k.shape[0], dtype=np.float64)
    vals[own] = loc[tuple((k[own] - start).T)]
    from mpi4py import MPI
    return dist.comm.allreduce(vals, op=MPI.SUM).astype(fn.dtype)


def _global_node_index(sparse):
    """Node indices of every point of ``sparse``, in global point order, on every rank. Under
    MPI a SparseFunction holds a contiguous block of the points per rank, in rank order (Devito
    4.8.21's sparse decomposition); the blocks are gathered and checked against that."""
    k = _node_index(np.asarray(sparse.coordinates.data), sparse.grid)
    dist = sparse.grid.distributor
    if dist.nprocs > 1:
        k = np.concatenate([b.reshape(-1, k.shape[1]) for b in dist.comm.allgather(k)])
    if k.shape[0] != sparse.npoint_global:
        raise RuntimeError(f"O154 node sampling: gathered {k.shape[0]} points for {sparse.name}, "
                           f"expected {sparse.npoint_global}")
    return k


def sample_scale_at_injection_nodes(sparse, expr):
    """Return ``expr`` with every space-only grid Function replaced by its value at the node
    each point of ``sparse`` injects into (see the O154 note above). ``expr`` is returned
    unchanged (the same object) when it carries no such Function."""
    from devito.symbolics import retrieve_functions
    grid = sparse.grid
    space = tuple(grid.dimensions)
    found = {}
    for f in retrieve_functions(expr):
        fn = f.function
        if (fn is sparse or getattr(fn, 'is_SparseFunction', False) or getattr(fn, 'is_TimeFunction', False)
                or getattr(fn, 'grid', None) is not grid or tuple(fn.dimensions) != space):
            continue
        # at its own (possibly staggered) location, b(x, z + h/2) for a z-staggered b, Devito reads
        # data index [posx][posz] -- the node index; any other shift is recorded, not guessed
        if tuple(f.indices) != tuple(fn.indices_ref):
            _NODE_SAMPLING_SKIPPED.add((fn.name, str(tuple(f.indices))))
            continue
        found[f] = fn
    if not found:
        return expr
    cache = sparse.__dict__.setdefault('_o154_samples', {})
    k = None
    sub = {}
    # O156: take the material properties in ALPHABETICAL order of their names. Under MPI every
    # process (rank) fills each "property at the station" array through a collective sum
    # (_values_at_nodes), so all ranks must ask for the SAME property at the same moment. The
    # order Devito lists them in is not fixed -- it changes from process to process and from run
    # to run (it follows Python's internal hashing) -- so two ranks could ask for mu and epsilon in
    # opposite orders and get them swapped. For the telegrapher source
    # dt^2/(mu*eps + mu*sigma*dt) that changed the source strength by about sigma*dt/eps (7-8 %
    # measured at 2-3 ranks, different from run to run). A fixed order removes the swap.
    for f, fn in sorted(found.items(), key=lambda kv: kv[1].name):
        if fn.name not in cache:
            if k is None:
                k = _global_node_index(sparse)
            s = SparseFunction(name=f'{fn.name}_at_{sparse.name}', grid=grid, npoint=sparse.npoint_global,
                               dimensions=(sparse._sparse_dim,), coordinates=sparse.coordinates,
                               dtype=fn.dtype)
            s.data[:] = _values_at_nodes(fn, k)
            cache[fn.name] = s
        sub[f] = cache[fn.name]
    return expr.xreplace(sub)


def material_at_field(expr, field):
    """Move every material coefficient in the source expression ``expr`` to the position of the
    staggered component ``field``, averaged exactly as that component's own update averages it.

    Physics
    -------
    A source must be multiplied by the same coefficient the field update uses at the sample it
    feeds. A Maxwell E component sits half a cell off the nodes along its own axis, so its update
    uses the coefficient averaged onto the sample, C_bar = (C[k] + C[k+1]) / 2 (e.g. Ce_b for
    Ex). This function makes the source use C_bar too, instead of the node value C[k].

    Parameters
    ----------
    expr : Devito expression
        The source scaling, e.g. ``Ce_b`` (a node Function) times numbers.
    field : Devito TimeFunction
        The component the source is injected into.

    Returns
    -------
    ``expr`` with each node material Function replaced by its average at ``field``'s position;
    unchanged where the material already sits where the field does (node fields, the elastic
    engine's staggered buoyancies).

    Why it is done this way
    -----------------------
    It uses Devito's own rule for moving a Function to another field's position (``_eval_at``),
    the one the update equations use, so the average is the update's own and not a second copy
    that could drift from it. ``material_at_injection_corners`` then reads each node of that
    average at the node the source weight lands on.

    Notes for maintainers
    ---------------------
    O165-A, architect ruling on O43 (2026-10-10). Pinned by
    ``test_the_model_side_factor_uses_the_averaged_coefficient_not_the_node_one``. Reading the
    node value C[k] is wrong to first order in the model and showed as a Taylor slope of 1 in the
    3-D sync gates (O43). Applied to ELECTRIC components only (see build_source_terms).
    """
    from devito.symbolics import retrieve_functions
    grid = getattr(field, 'grid', None)
    space = tuple(grid.dimensions) if grid is not None else ()
    sub = {}
    for f in retrieve_functions(expr):
        fn = f.function
        if (getattr(fn, 'is_SparseFunction', False) or getattr(fn, 'is_TimeFunction', False)
                or getattr(fn, 'grid', None) is not grid or tuple(fn.dimensions) != space
                or tuple(f.indices) != tuple(fn.indices_ref)):
            continue
        moved = f._eval_at(field)
        if moved is not f:
            sub[f] = moved.evaluate
    return expr.xreplace(sub) if sub else expr


def _whole_node_shifts(f, fn):
    """True when the material read ``f`` (of Function ``fn``) is taken at a whole number of nodes
    away from its own position (x, x + dx, x - 2 dx, ...), i.e. it is still a node value.

    That is what an average onto a staggered point looks like after Devito expands it
    (0.5 C(x) + 0.5 C(x + dx)), so :func:`material_at_injection_corners` can handle each term.
    (O165-A, architect ruling on O43: the injection multiplies by the same stagger-averaged
    coefficient the update uses.)"""
    import sympy
    for i, ref, d in zip(f.indices, fn.indices_ref, fn.dimensions):
        # ``ref`` is the Function's own position (x, or x + h_x/2 for a staggered one); ``d`` its dimension
        k = sympy.simplify((i - ref) / d.spacing)
        if not (k.is_integer or (k.is_number and float(k).is_integer())):
            return False
    return True


def material_at_injection_corners(interp, field, expr, sparse):
    """Make a point source between grid nodes use each node's OWN material: read every material
    Function in ``expr`` at the node (cell corner) that each injection weight lands on.

    Physics
    -------
    A point source between nodes is shared among the 2 (1-D), 4 (2-D) or 8 (3-D) surrounding
    nodes with linear weights w_k that add up to 1. The update multiplies its whole right-hand
    side by a material coefficient m at each node (for Maxwell E: Ce_b, averaged onto the
    sample), so node k must receive  m_k * w_k * s,  with its own m_k. Without this, every node
    would get the value at one corner, m_corner * w_k * s, which is wrong to first order when the
    material changes across the cell: a source moving across a layer face would jump in strength
    by about |m2 - m1| / m. A station exactly on a node has a single weight 1, so nothing changes
    there.

    Parameters
    ----------
    interp : Devito interpolator of the sparse object
    field : Devito TimeFunction the source is injected into
    expr : Devito expression, the source scaling
    sparse : Devito SparseTimeFunction holding the source positions and traces

    Returns
    -------
    ``expr`` with the material reads moved to each weight's node (the same object if it holds
    no material Function).

    Notes for maintainers
    ---------------------
    The detailed record follows (O165-A, user-approved, architect-reviewed design).

    THE PHYSICS. The engines march u <- u + dt^2 * m * (L u + f): the material m (velocity squared,
    1/P, the electric update coefficient, a buoyancy ...) multiplies the whole right-hand side AT EACH
    NODE. A point source between nodes is shared among the 2 (1-D), 4 (2-D) or 8 (3-D) nodes around
    it with linear weights w_k (they add up to 1), so node k must receive  dt^2 * m_k * w_k * s  --
    its OWN material. Devito reads every material inside an injected expression once per point, at
    the base corner of the window, and uses that one value for every corner ("vp[posx] at all points",
    Devito's comment); O154 then sampled one value per point on the host. Both give m_corner * w_k * s.
    Measured consequences of the one-value form (evidence_O165): the time Jacobians' transpose misses
    by 1e-4 .. 2e-3 for off-node stations, the telegrapher Jacobian is wrong to first order for an
    off-node shot, and the injected amplitude jumps by about |m2 - m1| / m when a shot crosses a cell
    face (O165-A gate 4). O40 (maxwell transmitter's material factor) is the same defect.

    THE MECHANISM. Devito substitutes the injected FIELD's indices by (window base + corner offset),
    one corner per term; a Function it finds inside ``expr`` gets the base only. Here each material
    Function is pre-substituted with exactly the substitution Devito applies to the field, so it is
    read at the same corner as the field it is added to. A station exactly ON a node has one weight
    1 at its own node -- the same value O154 sampled -- so on-node runs are unchanged PROVIDED the node
    coordinate is exactly representable (a coordinate that rounds a few ulp off the node shares weight with the
    neighbour, O154's rounding class -- e.g. a 3-D H source at dx = 0.05 moves by 6.4e-16); O154's rounding
    case (a coordinate k - 1e-15) now reads node k for the weight-1 corner by construction.

    Which Functions: the same rule as O154 -- grid Functions of the injection's own grid with all its
    space dimensions and no time dimension, read at their reference indices; any other index shift is
    recorded in _NODE_SAMPLING_SKIPPED, not guessed. ``expr`` is returned unchanged (the same object)
    when it carries no such Function."""
    from devito.symbolics import retrieve_functions
    from devito.operations.interpolators import _extract_subdomain
    from devito.tools import as_tuple
    grid = sparse.grid
    space = tuple(grid.dimensions)
    found = []
    for f in retrieve_functions(expr):
        fn = f.function
        if (fn is sparse or getattr(fn, 'is_SparseFunction', False) or getattr(fn, 'is_TimeFunction', False)
                or getattr(fn, 'grid', None) is not grid or tuple(fn.dimensions) != space):
            continue
        if not _whole_node_shifts(f, fn):
            _NODE_SAMPLING_SKIPPED.add((fn.name, str(tuple(f.indices))))
            continue
        found.append(f)
    if not found:
        return expr
    # Devito 4.8.21's own substitution for the injected field (WeightedInterpolator._interp_idx):
    # grid dimension d -> (radius dimension r_d) + (window base pos_d), for d and its root.
    rdim = interp._rdim(subdomain=_extract_subdomain(as_tuple(field)))
    pos = sparse._position_map.values()
    subs = {ki: c + p for ((k, c), p) in zip(rdim.getters.items(), pos, strict=True) for ki in {k, k.root}}
    return expr.xreplace({f: f.subs(subs) for f in found})


def _called_from_geohawk():
    """True when the nearest caller outside Devito (and outside this hook) is a GeoHawk module.
    This is what keeps the hook to GeoHawk's own injections: a user's ``src.inject(...)`` in their
    own Devito code reaches the original Devito method untouched (user ruling 2026-10-08)."""
    import sys
    f = sys._getframe(2)
    while f is not None:
        mod = f.f_globals.get('__name__', '')
        if not (mod == 'devito' or mod.startswith('devito.')):
            return mod == 'GeoHawk' or mod.startswith('GeoHawk.')
        f = f.f_back
    return False


def inject_node_sampled(sparse, field, expr, **kw):
    """``sparse.inject(field, expr, **kw)`` with the O154 node sampling applied -- the explicit
    entry point for code outside GeoHawk that wants GeoHawk's injection rule (tests, scripts)."""
    return sparse.inject(field=field, expr=expr, **kw)


def _install_node_sampled_injection():
    """Route GeoHawk's linear injections through ``sample_scale_at_injection_nodes``.

    Every one of the library's coordinate-based injection sites (45 at the time of writing, in
    eight modules) calls Devito's ``inject`` directly. Editing each one would collide with the
    packages in flight on build_source_terms, so the rule is applied at Devito's single entry
    point instead, and ONLY when the call comes from a GeoHawk module (``_called_from_geohawk``).
    Any other caller gets Devito's own method with the same arguments -- bitwise the same kernel
    as without GeoHawk imported (gated in test_injection_node_sampling_o154.py)."""
    from devito.operations.interpolators import LinearInterpolator
    if getattr(LinearInterpolator.inject, '_o154', False):
        return
    base = LinearInterpolator.inject

    def inject(self, field, expr, implicit_dims=None):
        if _NODE_SAMPLING and _called_from_geohawk():
            # O165-A (architect-reviewed design, evidence_O165A/tex): each grid material inside the
            # injected expression is read at the node that receives each weight, s * w_k * m_k.
            # _PER_NODE_MATERIAL = False restores O154's one value per point (gates and strikes only).
            # the sparse object OF THE INTERPOLATOR BEING CALLED (with colouring: the colour object being
            # injected) -- the one legitimate reader, see test_injection_coloring.SFUNCTION_ALLOWED
            sf = self.sfunction

            def one(e):
                if _PER_NODE_MATERIAL:
                    return material_at_injection_corners(self, field, e, sf)
                return sample_scale_at_injection_nodes(sf, e)
            expr = type(expr)(one(e) for e in expr) if isinstance(expr, (list, tuple)) else one(expr)
        return base(self, field, expr, implicit_dims=implicit_dims)
    inject._o154 = True
    inject._o154_base = base
    LinearInterpolator.inject = inject


_install_node_sampled_injection()


class _TimeLockedAmplitudes(SparseFunction):
    """The per-point amplitudes of a SharedWaveform injection (O106): a time-independent
    SparseFunction whose injection loop must still run INSIDE the time loop.

    WHY THE SUBCLASS. Devito 4.8.21 orders an injection's iteration space as
    ``sfunction.dimensions + implicit_dims`` when the sparse dimension is last
    (``_sparse_position == -1``, the default), and as ``implicit_dims + sfunction.dimensions``
    otherwise (operations/interpolators.py, ``_augment_implicit_dims``). A plain SparseFunction
    has only its point dimension, so even with ``implicit_dims=(time,)`` the generated code put
    the POINT loop outermost and the time loop inside it -- a separate loop nest AFTER the
    whole march, injecting into the rolling buffer once the simulation was over (measured: a
    spike source gave an all-zero trace; a multi-point source an O(1) wrong one). With one
    dimension, position 0 IS the point dimension, so declaring it 0 changes nothing but the
    order: ``(time, p)``, the same nest a PointSource gets. Verified in the generated C and by
    the amp = 1 bitwise gate against the expanded array."""
    _sparse_position = 0


def shared_waveform_injection(wav, locs, devito_grid, key, target, scale, sign=+1.0, wav_name=None):
    """Injection terms for a SharedWaveform source (O106): ``target += sign * amp[i] * w[t] * scale``
    at the points ``locs`` (already in the operator's active dimensions, stagger-compensated by the
    caller), without ever forming the (nt, npoint) array. The points carry only their amplitude
    (a time-independent sparse function, npoint numbers) and the wavelet is a 1-D function of the
    time dimension (nt numbers): memory nt + npoint instead of nt * npoint (4.9 GB -> 1 MB for
    11000 points x 112000 steps).

    ONE expression shape for every amplitude value: the operator is never changed by inspecting
    the data (the library's "declared, never detected" rule; architect review O106 round 2 --
    a v1 special case that dropped the factor when all amplitudes were 1 was removed).

    Agreement with the array path (a PointSource carrying W = a w) is a ROUND-OFF statement, not
    a bitwise one: ``scale`` is itself a product (dt times a material factor), so the injected
    term has more than two non-trivial factors and SymPy orders Mul(amp, wav, scale...) and
    Mul(src, scale...) differently; the printed (and on a device, executed) multiplication order
    can then differ by one rounding, and for random amplitudes the shared term is
    weight * w * a while the array term is weight * fl(a * w). Measured (O106): <= 3.3e-15
    relative on the propagated fields, CPU and device; the gate threshold is 1e-13. Bitwise
    agreement at amp = 1 is often observed on the CPU and is a bonus, not a property.
    ``wav_name`` names the 1-D wavelet function (default ``src_<key>``)."""
    w = np.asarray(wav.wavelet)
    amp = ColoredSparse(_TimeLockedAmplitudes(dtype=np.float64, name=f'amp_{key}', grid=devito_grid,
                                              npoint=locs.shape[0]))          # O133: coloured injection
    amp.coordinates.data[:] = locs
    amp.data[:] = wav.amplitude_array().astype(np.float64)
    wfun = Function(name=wav_name or f'src_{key}', dimensions=(devito_grid.time_dim,),
                    shape=(int(w.shape[0]),), dtype=np.float64)
    wfun.data[:] = w.astype(np.float64)
    prod = amp * wfun
    expr = -prod * scale if sign < 0 else prod * scale
    return amp.inject(field=target, expr=expr, implicit_dims=(devito_grid.time_dim,))


def expand_line_source(locations, waveform, grid, dFD, axis='y'):
    """Emulate a true 2D simulation inside the 3D engine (2.5D line source).

    Why this exists: a 2D (TM) wavefield is exactly a 3D field that does not vary along
    one axis. Rather than maintain a separate 2D code path for validation, we make the 3D
    solver PRODUCE that field: replicate the source at every node along the invariant
    axis so the excitation itself is axis-invariant. Used by the 2D-vs-3D validation
    chain and the Hilbert thin-slab RTM.

    Mechanics: replicate each input point at EVERY interior grid node
    along ``axis`` (default 'y'), injecting the SAME trace, so the resulting field is invariant
    along that axis in the interior. Used for source_type='line' (and line receivers in RTM), the
    idiomatic Devito way to build a line source (many co-linear point injections).

    Parameters
    ----------
    locations : (npoint, 3) array   -- point coordinates in the PML-padded solver frame.
    waveform  : (nt, npoint) array  -- per-point traces, column-aligned to ``locations``
                (a 1D (nt,) trace is treated as a single column).
    axis      : 'x' | 'y' | 'z'     -- the invariant axis to tile over.

    Returns
    -------
    (locations_line, waveform_line) with ``npoint * n_nodes`` columns. Node coordinates use the
    padded-frame convention (padded_index * spacing), so 'line' with one (x, z) point reproduces an
    explicit interior line source built by hand (e.g. one point per interior y). PML nodes on the
    tiled axis are excluded, matching a hand-built interior line.
    """
    ax = {'x': 0, 'y': 1, 'z': 2}[axis]
    pml = int(dFD.get('pml_width', 0)); faces = list(dFD.get('pml_faces', []))
    n_pad = int(grid.shape[ax]); sp = float(grid.spacing[ax])
    lo = pml if f'{axis}-' in faces else 0
    hi = n_pad - (pml if f'{axis}+' in faces else 0)
    node_coords = np.arange(lo, hi, dtype=np.float64) * sp        # interior node coords, padded frame
    if node_coords.size == 0:
        raise ValueError(f"source_type='line' along '{axis}': no interior nodes to tile over "
                         f"(grid.shape[{ax}]={n_pad}, pml_width={pml}).")
    locs = np.atleast_2d(np.asarray(locations, dtype=np.float64))
    n_node = node_coords.size
    locs_line = np.repeat(locs, n_node, axis=0)                   # (npoint*n_node, 3)
    locs_line[:, ax] = np.tile(node_coords, locs.shape[0])
    if isinstance(waveform, SharedWaveform):                      # O106: repeat the amplitudes, keep one wavelet
        return locs_line, waveform.with_points(np.repeat(np.arange(locs.shape[0]), n_node))
    W = np.asarray(waveform)
    if W.ndim == 1:
        W = W[:, None]
    W_line = np.repeat(W, n_node, axis=1)                         # (nt, npoint*n_node)
    return locs_line, W_line


def auto_gaussian_sigma(locations, spacing, active_dims=(0, 1, 2)):
    """The DEFAULT footprint width for :func:`build_source_terms`'s 'gaussian_footprint'.
    Returns ONE SIGMA PER AXIS (metres); 0 on an axis means "no footprint there".

        sigma_d = max(h_d / 2, dx_d)   on every axis the points form a LATTICE in
        sigma_d = 0                    on any axis they do NOT (all points share one coordinate)

    where h_d = median spacing of the distinct coordinates the points take along axis d.

    WHY PER-AXIS. The footprint is an ANTI-ALIAS operator for the ACQUISITION LATTICE, and a
    surface survey's lattice is 2D: the traces are spaced h apart in x and y, but they all sit
    at the SAME z. There is no sampling interval along z, hence nothing to anti-alias there --
    and smearing the injection along z is not free, it convolves the section in DEPTH, which for
    an exploding-reflector image directly broadens the reflector wavelet. Measured (glacier
    0.5 m, order 22): an isotropic 3D footprint at sigma = 0.25 m broadened the reflector by 17%
    and, pushed to sigma = 0.83 m, produced MORE artefact than plain Dirac injection (1.19x) --
    the vertical smear had turned into the dominant error. Footprinting only the lattice axes
    removes that entire failure mode. The surface-normal axis falls back to linear interpolation,
    i.e. exactly what plain point injection does.

    WHY h/2 on the lattice axes. FWHM = 2.355 sigma ~= 1.18 h, so ADJACENT FOOTPRINTS MEET AT
    THEIR HALF-MAXIMUM: the comb of injected spikes becomes a continuous injection sheet. That is
    the least smoothing that removes the lattice grating lobes. Rules based on the wavelength
    (1x, 1.5x lambda) were tested and are much too wide -- they degrade the image.

    The floor at one cell keeps the footprint resolvable when the lattice is finer than the grid.
    If the survey is badly under-sampled (h > wavelength) this rule still returns the anti-alias
    sigma it must; the resolution loss is then real, not an artefact of the rule.
    """
    locs = _as_numpy(locations, dtype=np.float64)[:, list(active_dims)]
    sp = np.asarray(spacing, dtype=np.float64)
    sig = np.zeros(locs.shape[1])
    for d in range(locs.shape[1]):
        dx = float(sp[d])
        # distinct coordinates along this axis (quantised to a tenth of a cell: fp noise is not
        # a lattice). One distinct value -> the points are a plane/line normal to d -> no lattice.
        u = np.unique(np.round(locs[:, d] / (0.1 * dx)).astype(np.int64)) * (0.1 * dx)
        if u.size < 2:
            continue
        h = float(np.median(np.diff(np.sort(u))))
        sig[d] = max(0.5 * h, dx)
    return sig


#############################################################################
# Footprint projection (O107): ONE definition of the spatial weights of a sparse station
#############################################################################
#: Kaiser-window beta for a windowed-sinc interpolator of half-width r nodes (2r nodes per axis),
#: Hicks (2002, Geophysics 67(1), Table 2). The half-width and beta go together: ACM's prototype
#: (M0s4 tilted element, 2026-10-04) measured that keeping beta = 6.31 while widening to r = 6
#: made the rotated-element misfit WORSE, i.e. beta must follow r.
KAISER_HICKS_BETA = {1: 1.24, 2: 2.94, 3: 4.53, 4: 6.31, 5: 7.91, 6: 9.42, 7: 10.95,
                     8: 12.53, 9: 14.09, 10: 14.18}
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_KAISER_DEV_CACHE = {}


def _phi(u, interpolation, r):
    """The interpolation kernel phi at offsets ``u`` (node units), UNnormalised: the linear hat,
    or the Kaiser-windowed sinc of half-width r (the same window kaiser_sinc_weights uses for
    2r nodes)."""
    u = np.asarray(u, dtype=np.float64)
    if interpolation == 'hat':
        return np.clip(1.0 - np.abs(u), 0.0, None)
    from scipy.special import i0 as _bessel_i0
    q = np.clip(u / float(r), -1.0, 1.0)
    win = _bessel_i0(KAISER_HICKS_BETA[r] * np.sqrt(np.maximum(0.0, 1.0 - q * q))) / _bessel_i0(KAISER_HICKS_BETA[r])
    return np.where(np.abs(u) < r, np.sinc(u) * win, 0.0)


def kaiser_partition_deviation(r):
    """max over the position x of |sum_j phi(x - j) - 1| for the Kaiser sinc of half-width r: the
    window's theoretical departure from a partition of unity (computed once, 4001 positions)."""
    if r not in _KAISER_DEV_CACHE:
        x = np.linspace(0.0, 1.0, 4001)
        j = np.arange(-r - 1, r + 2)
        _KAISER_DEV_CACHE[r] = float(np.abs(_phi(x[:, None] - j[None, :], 'kaiser', r).sum(axis=1) - 1.0).max())
    return _KAISER_DEV_CACHE[r]


def _axis_projection(u0, kind, half, interpolation, r, trunc):
    """1-D footprint weights on ONE axis, in node units.

    u0 (npt,) station positions; kind 'box' (half = half-width) or 'gaussian' (half = sigma);
    trunc = Gaussian truncation half-width (node units). Returns (gp, offsets, W): W[p, i] is the
    weight of node gp[p] + offsets[i], before normalisation (the caller sums a row for the raw sum).

    w(d) = integral phi(t) K(d - t) dt over phi's support, d = node - station, split at every
    integer t (phi's kinks / window edges) and at the kernel's own breakpoints, 32-point
    Gauss-Legendre per piece: exact for the hat x box (piecewise polynomial), machine precision
    for the smooth pieces. Both kernels are EVEN, so w is evaluated at |d|: a station on a node
    gets a bitwise mirror-symmetric table by construction."""
    rphi = 1 if interpolation == 'hat' else r
    L = float(half) if kind == 'box' else float(trunc)
    R = int(np.ceil(L + rphi + 1.5))
    gp = np.rint(u0).astype(np.int64)
    offs = np.arange(-R + 1, R + 1)
    d = np.abs((gp[:, None] + offs[None, :]) - u0[:, None])            # (npt, 2R)
    # HOST MEMORY (O107-A fix, hub 2026-10-05, Section 7.2 glacier migration: peak RSS 15.4 -> 36.1 GB):
    # the quadrature below holds a (rows, 2R, pieces, 32) buffer -- ~2 MB per station per axis for a
    # Gaussian of 2.5 cells -- so evaluating all 13,225 stations at once built ~28 GB of temporaries
    # and spent ~100 s. Two changes, neither touching a weight:
    #  * the weights depend on the station only through its row d of node-to-station distances, so
    #    each DISTINCT row is integrated once (a survey lattice has a handful) and scattered back;
    #  * distinct rows are integrated in blocks of at most _FOOTPRINT_QUAD_BLOCK, bounding the buffer.
    # Every row is computed by exactly the same element-wise arithmetic as before (reductions run
    # along the last, contiguous axes of each row), so the table is bitwise the da988c1 table --
    # gated in test_footprint_o107.py against a frozen md5.
    rows, inverse = np.unique(d, axis=0, return_inverse=True)
    W_rows = np.empty_like(rows)
    for lo in range(0, rows.shape[0], _FOOTPRINT_QUAD_BLOCK):
        W_rows[lo:lo + _FOOTPRINT_QUAD_BLOCK] = _axis_quadrature(
            rows[lo:lo + _FOOTPRINT_QUAD_BLOCK], kind, half, interpolation, r, rphi, L)
    W = W_rows[np.asarray(inverse).reshape(-1)]
    return gp, offs, W


#: distinct station rows integrated together in _axis_projection: bounds the quadrature buffer to
#: ~block x 2 MB (Gaussian of a few cells, r = 6), i.e. ~130 MB at 64.
_FOOTPRINT_QUAD_BLOCK = 64


def _axis_quadrature(d, kind, half, interpolation, r, rphi, L):
    """The quadrature of _axis_projection for a block of distance rows d (rows, 2R): unchanged
    arithmetic, split out so it runs on bounded blocks of distinct rows."""
    base = np.arange(-rphi, rphi + 1, dtype=np.float64)                 # phi breakpoints
    extra = [d - L, d + L]
    if kind == 'gaussian':                                              # resolve a narrow Gaussian
        extra += [d + k * float(half) for k in range(-8, 9)]
    bps = np.concatenate([np.broadcast_to(base, d.shape + base.shape),
                          np.clip(np.stack(extra, axis=-1), -rphi, rphi)], axis=-1)
    bps.sort(axis=-1)
    a, b = bps[..., :-1], bps[..., 1:]                                  # pieces
    t = 0.5 * (a + b)[..., None] + 0.5 * (b - a)[..., None] * _GL_X     # (npt, 2R, npc, 32)
    s = d[..., None, None] - t                                          # kernel argument
    if kind == 'box':
        K = np.where(np.abs(s) <= L, 1.0 / (2.0 * L), 0.0)
    else:
        sg = float(half)
        K = np.where(np.abs(s) <= L, np.exp(-0.5 * (s / sg) ** 2) / (sg * np.sqrt(2.0 * np.pi)), 0.0)
    return (0.5 * (b - a) * (_phi(t, interpolation, r) * K * _GL_W).sum(axis=-1)).sum(axis=-1)


def _axis_point(u0, interpolation, r):
    """1-D weights of a POINT (zero aperture on this axis): phi itself. 'kaiser' uses the
    library's kaiser_sinc_weights on the 2r nodes around the station (the Kaiser point source
    of record), 'hat' the linear hat. Returns (gp, offs, W) on a window that holds them."""
    from GeoHawk.simulations.common.forward_utils import kaiser_sinc_weights
    rphi = 1 if interpolation == 'hat' else r
    R = rphi + 2
    gp = np.rint(u0).astype(np.int64)
    offs = np.arange(-R + 1, R + 1)
    W = np.zeros((u0.size, offs.size))
    for p, x in enumerate(u0):
        if interpolation == 'hat':
            W[p] = np.clip(1.0 - np.abs(gp[p] + offs - x), 0.0, None)
        else:
            f = int(np.floor(x))
            nodes = np.arange(2 * r, dtype=np.float64)                  # f-r+1 .. f+r
            w = kaiser_sinc_weights(x - (f - r + 1), nodes, beta=KAISER_HICKS_BETA[r])
            idx = (f - r + 1 + np.arange(2 * r)) - (gp[p] - R + 1)
            W[p, idx] = w
    return gp, offs, W


def footprint_coefficients(locs, footprint, spacing, sizes, radius_cells=None, lattice_axes=()):
    """THE single source of footprint weights (O107; architect review sections 2, 9, 11, 12).
    Every injection (source), extraction (receiver), both sides of an adjoint and the line
    expansion take their coefficients from here, so a transpose pair is built from the same
    numbers by construction.

    locs     (npt, nd) station coordinates in the operator's active frame (metres, already
             stagger-compensated for the target field, origin at node 0)
    sizes    (nd,) aperture per active axis (metres): box full width, gaussian sigma; 0 = point
             along that axis (phi itself)
    lattice_axes  active-axis indices that are NOT projected: axes whose station positions are grid
             nodes BY CONSTRUCTION -- today only the own axis of a 2.5-D line source, which
             expand_line_source lays down one station per node. There is nothing to interpolate
             there (sinc(n) = hat(n) = delta_n at integer offsets), so the weight is the unit
             delta at that node. The construction is CHECKED, not assumed: a position more than
             1e-9 cells off its node raises (a library defect). This is NOT a snap of float
             coordinates that happen to equal a node: user coordinates always take the default
             kernel (the 1-ulp position trap, B2-7). Why it exists: a Kaiser table evaluated on an
             exact node leaves sinc residues of ~3e-17 on the other 2r-1 nodes of its window, and at
             r = 6 the end stations of a line reached past the grid (architect review section 13
             follow-up; test_maxwell_solver_consistency::test_line_gaussian_matches_2d_tm_gaussian).
    Returns (gridpoints (npt, nd) int, coeffs (npt, nd, 2R), R, info) in the layout of Devito's
    PrecomputedSparseTimeFunction (slot i of point p sits at cell gridpoints[p, d] - R + 1 + i).

    Sum rule per axis (the product then sums to 1): the raw sum is recorded and the table
    normalised; a raw sum that departs from its prediction -- 1 minus the Gaussian truncation
    tail, times at most the window's partition-of-unity deviation -- by more than twice that
    deviation (+1e-12) raises: the window would have cut the kernel."""
    from scipy.special import erfc
    locs = np.atleast_2d(np.asarray(locs, dtype=np.float64))
    npt, nd = locs.shape
    interp, r = footprint.interpolation, int(footprint.kaiser_half_width)
    eps = 0.0 if interp == 'hat' else kaiser_partition_deviation(r)
    tables, raw_sums = [], []
    for k in range(nd):
        u0 = locs[:, k] / float(spacing[k])
        sz = float(sizes[k]) / float(spacing[k])
        if k in lattice_axes:
            # a lattice axis: unit delta at the node the construction put the station on
            gp = np.rint(u0).astype(np.int64)
            off_node = np.abs(u0 - gp).max() if u0.size else 0.0
            if off_node > 1e-9:
                raise ValueError(f"footprint_coefficients: axis {k} was declared a lattice axis but a station "
                                 f"sits {off_node:.3e} cells off its node -- library defect, not a user error.")
            offs = np.arange(0, 2)
            W = np.zeros((u0.size, offs.size))
            W[:, 0] = 1.0
            expected = 1.0
        elif sz == 0.0 or footprint.kind == 'point':
            gp, offs, W = _axis_point(u0, interp, r)
            expected = 1.0
        elif footprint.kind == 'box':
            gp, offs, W = _axis_projection(u0, 'box', 0.5 * sz, interp, r, None)
            expected = 1.0
        else:                                                           # gaussian, sigma = sz
            T = float(radius_cells) if radius_cells is not None else float(max(2, int(np.ceil(3.0 * sz))))
            gp, offs, W = _axis_projection(u0, 'gaussian', sz, interp, r, T)
            expected = 1.0 - float(erfc(T / (sz * np.sqrt(2.0))))
        raw = W.sum(axis=1)
        dev = np.abs(raw - expected)
        if np.any(dev > 2.0 * eps * expected + 1e-12):
            raise ValueError(f"footprint weights on axis {k}: raw sum departs from {expected:.15f} by "
                             f"{dev.max():.3e} (allowed {2.0 * eps * expected + 1e-12:.3e}) -- the window "
                             f"cut the kernel. This is a library defect, not a user error.")
        # a point axis keeps phi's own table: the library's kaiser_sinc_weights is already
        # normalised (re-dividing by a sum of 1 +- ulp would break 'size 0 = Kaiser point source,
        # bitwise'), and the hat is the exact linear point source
        point_axis = sz == 0.0 or footprint.kind == 'point' or k in lattice_axes
        tables.append((gp, offs, W if point_axis else W / raw[:, None]))
        raw_sums.append(raw)
    R = max(int(-t[1][0]) + 1 for t in tables)
    coeffs = np.zeros((npt, nd, 2 * R))
    gps = np.zeros((npt, nd), dtype=np.int64)
    for k, (gp, offs, Wn) in enumerate(tables):
        gps[:, k] = gp
        coeffs[:, k, (offs + R - 1)] = Wn
    return gps, coeffs, R, {'raw_sums': raw_sums, 'kaiser_deviation': eps}


def classify_footprint_nodes(gridpoints, coeffs, R, shape, dFD, footprint, what):
    """The boundary rule (architect review section 4, written once for both paths). The nodes a
    footprint actually touches (non-zero weight) must lie
      1. inside the active grid -- else raise (a window cut by the grid edge would silently
         change the aperture);
      2. anywhere in an acoustic_vd free-surface image band -- LEGAL (the fold returns any
         weight that lands there, O102/O105);
      3. outside PEC cells -- else raise (the wall pins or traps what lands there); acoustic_vd
         rigid walls are image bands since O121 and fall under 2;
      4. in a PML -- allowed, as for a point source (that part of the aperture radiates inside
         the absorber).
    A 'kaiser' footprint refused under 1 or 3 is told it could use interpolation='hat'."""
    gridpoints = np.asarray(gridpoints)
    nd = gridpoints.shape[1]
    walls = dFD.get('footprint_forbidden_cells') or {}
    for k in range(nd):
        nz = np.abs(coeffs[:, k, :]) > 0
        slot = np.arange(coeffs.shape[2])
        cells = gridpoints[:, k][:, None] - R + 1 + slot[None, :]
        lo = np.where(nz, cells, np.iinfo(np.int64).max).min()
        hi = np.where(nz, cells, np.iinfo(np.int64).min).max()
        n = int(shape[k])
        wlo, whi = walls.get(k, (0, 0))
        _r = int(getattr(footprint, 'kaiser_half_width', 6))
        hint = (f" With interpolation='kaiser' (half-width {_r}) the footprint reaches {_r} nodes past "
                f"the aperture. Two ways out: kaiser_half_width=4 reaches 4 nodes, and "
                f"interpolation='hat' reaches one (their costs: see the Footprint docstring)."
                if footprint.interpolation == 'kaiser' else "")
        if lo < 0 or hi > n - 1:
            raise ValueError(f"{what}: footprint reaches node {lo if lo < 0 else hi} on active axis {k}, "
                             f"outside the grid [0, {n - 1}] -- move the station inward or shrink the "
                             f"aperture.{hint}")
        if lo < wlo or hi > n - 1 - whi:
            raise ValueError(f"{what}: footprint touches rigid-wall / PEC cells on active axis {k} "
                             f"(touched [{lo}, {hi}], wall cells [0, {wlo}) and ({n - 1 - whi}, {n - 1}]); a "
                             f"source cannot sit in a wall.{hint}")


def resolve_footprint(acq):
    """The Acquisition's footprint as a Footprint, honouring the gaussian_sigma alias; None for
    a plain station."""
    from GeoHawk.containers import Footprint
    fp = getattr(acq, 'footprint', None)
    if fp is not None:
        return fp
    gs = getattr(acq, 'gaussian_sigma', None)
    if gs is None:
        return None
    if np.isscalar(gs):
        return Footprint(kind='gaussian', size=float(gs), _legacy_scalar=True)
    g = [float(v) for v in gs]
    return Footprint(kind='gaussian', size=tuple(g) if len(g) == 3 else float(g[0]), _legacy_scalar=len(g) != 3)


def footprint_sizes(footprint, src_locs3, spacing3, active_dims, line_axis=None):
    """Per-ACTIVE-axis aperture sizes (metres) for a footprint. An explicit (x, y, z) triple
    is taken as given (invariant-axis entries must be 0). A legacy scalar (gaussian_sigma=s)
    keeps the pre-O107 meanings it had, now under the one projection definition:
      * a line source: s on every transverse active axis (the old 'line_gaussian');
      * a station set that forms a LATTICE on some axes (a survey line or grid): s on those axes
        only, 0 on the others (the old 'gaussian_footprint' rule: a scalar must never smear the
        surface-normal axis, auto_gaussian_sigma);
      * a station set with NO lattice (a single source, scattered stations): s on every active
        axis (the old dense 'gaussian', which was isotropic).
    A line source's own axis is forced to 0 (it is already continuous)."""
    sz = footprint.size
    if np.isscalar(sz):
        lat = (np.zeros(len(active_dims)) if line_axis is not None
               else auto_gaussian_sigma(src_locs3, [spacing3[i] for i in active_dims], active_dims))
        out = (np.where(lat > 0, float(sz), 0.0) if np.any(lat > 0)
               else np.full(len(active_dims), float(sz)))
    else:
        full = np.asarray(sz, dtype=np.float64)
        bad = [i for i in range(3) if i not in active_dims and full[i] != 0]
        if bad:
            raise ValueError(f"footprint size is non-zero on invariant axis {['xyz'[i] for i in bad]}; "
                             f"an aperture can only extend along the active axes.")
        out = full[list(active_dims)].copy()
    if line_axis is not None and line_axis in active_dims:
        out[list(active_dims).index(line_axis)] = 0.0
    return out


class _NeedsNodeMap(Exception):
    """Raised inside footprint_table when a station's footprint does not factor axis by axis; the
    caller (footprint_plan) then builds the station-to-node weight map instead."""


def footprint_frames(fp, npt, active_dims):
    """Per-station element frames (normals (npt, 3), tangents (npt, 3) or None), or None for an
    unoriented footprint. Angles (architect 14.2 / 14.3) or the canonical vectors (14.6), each a
    scalar (shared) or one per element. 2-D angles live on the model's two active axes (a, b) in
    increasing index order: n = -sin(alpha) e_a + cos(alpha) e_b, t = cos(alpha) e_a + sin(alpha) e_b.
    A 2-D normal given as a vector gets the same convention's tangent, t = n_b e_a - n_a e_b."""
    from GeoHawk.simulations import footprint_subpoint as FS
    if fp is None or not getattr(fp, 'oriented', False):
        return None
    act = sorted(active_dims)
    if fp.tilt_deg is not None:
        if len(act) == 2:
            if fp.azimuth_deg is not None or fp.roll_deg is not None:
                raise ValueError("a 2-D element takes one angle, tilt_deg; azimuth_deg / roll_deg orient 3-D "
                                 "elements.")
            n, t = FS.frame_2d(fp.tilt_deg, (act[0], act[1]))
        elif len(act) == 3:
            n, t = FS.frame_3d(fp.tilt_deg, 0.0 if fp.azimuth_deg is None else fp.azimuth_deg,
                               0.0 if fp.roll_deg is None else fp.roll_deg)
        else:
            raise ValueError("an oriented element needs a 2-D or 3-D model.")
    else:
        n = np.atleast_2d(np.asarray(fp.normal, dtype=np.float64))
        t = None if fp.tangent is None else np.atleast_2d(np.asarray(fp.tangent, dtype=np.float64))
        if t is None and len(act) == 2:
            a, b = act
            t = np.zeros_like(n)
            t[:, a], t[:, b] = n[:, b], -n[:, a]
    n = np.broadcast_to(n, (npt, 3)).copy()
    t = None if t is None else np.broadcast_to(t, (npt, 3)).copy()
    return n, t


def _station_footprint(fp, normal, tangent=None):
    """The footprint of one element, with its own normal (and, where it matters, tangent) as single
    vectors (canonical form)."""
    from GeoHawk.containers import Footprint
    return Footprint(kind=fp.kind, size=fp.size, normal=tuple(float(v) for v in normal),
                     tangent=None if tangent is None else tuple(float(v) for v in tangent),
                     interpolation=fp.interpolation, method=fp.method, radius=fp.radius,
                     kaiser_half_width=fp.kaiser_half_width)


def _station_tangents(fp, frames, nd):
    """Per-element tangents to hand to _station_footprint, or None. The tangent orients a 3-D box only;
    with angles it is R e_x (roll 0 unless given), and it is passed when it can matter -- an (a, b)
    edge pair, or an explicit tangent / roll, which a per-grid-axis triple then refuses (architect B2)."""
    if frames is None or frames[1] is None or nd != 3:
        return None
    pair = fp.kind == 'box' and np.ndim(fp.size) == 1 and len(fp.size) == 2
    if fp.tangent is not None or pair or (fp.tilt_deg is not None and fp.roll_deg is not None):
        return frames[1]
    return None


def shared_orientation(fp, npt, active_dims):
    """The footprint as ONE canonical footprint when every element has the same orientation (or none);
    None when orientations differ per element (the entry then takes the sub-point path whole,
    architect 14.5: no automatic regrouping)."""
    fr = footprint_frames(fp, npt, active_dims)
    if fr is None:
        return fp
    n, _ = fr
    t = _station_tangents(fp, fr, len(active_dims))
    if not np.all(n == n[0]) or (t is not None and not np.all(t == t[0])):
        return None
    return _station_footprint(fp, n[0], None if t is None else t[0])


def _element_tangent(n, tangent, what):
    """The first edge t1 of a 3-D box: the given tangent, made orthogonal to the unit normal n (left as
    given when already exactly orthogonal, so a 90-degree turn of exact vectors stays exact), or by
    default +x projected onto the element plane (+y when n is along x) -- architect, B2.
    This default is for the VECTOR input (normal= without tangent=) only. With ANGLES the first edge
    is always R e_x (roll 0 unless given; Footprint docstring, architect 14.3): the roll's zero is
    fixed by the Euler angles and does not follow the azimuth, so the two rules differ in general."""
    if tangent is None:
        e = np.array([1.0, 0.0, 0.0]) if (n[1] != 0.0 or n[2] != 0.0) else np.array([0.0, 1.0, 0.0])
    else:
        e = np.asarray(tangent, dtype=np.float64)
    dot = e[0] * n[0] + e[1] * n[1] + e[2] * n[2]
    t = e if dot == 0.0 else e - dot * n
    nrm = np.sqrt(t @ t)
    if not nrm > 1e-12:
        raise ValueError(f"{what}: the tangent is parallel to the element normal.")
    return t if nrm == 1.0 else t / nrm


def _same_spacing(vals, rtol):
    """Equal grid spacings up to ``rtol`` relative (O133): a Devito grid recomputes its spacing in
    its own dtype from the extent, so on a float32 grid two axes of the same nominal spacing can
    differ by a few float32 ulps -- rounding, not anisotropy (measured: 5.999999848e-05 vs
    6.000000212e-05 for 0.06 mm)."""
    v = [float(x) for x in vals]
    return max(v) - min(v) <= rtol * max(abs(x) for x in v)


def _spacing_note(vals, rtol):
    v = [float(x) for x in vals]
    rel = (max(v) - min(v)) / max(abs(x) for x in v)
    return f" (spacings {[repr(x) for x in v]}, relative difference {rel:.2e}, tolerance {rtol:.1e})"


def oriented_plan(fp, active_dims, spacing, what, line_ax=None, spacing_rtol=0.0):
    """How a Footprint is evaluated on this grid (O107 stage B1):
      ('separable', fp_axis_aligned, None)  -- per-axis 1-D tables (stage A). A ``normal`` exactly
          along a grid axis lands here as the equivalent normal=None footprint, so its weights are
          the axis-aligned ones BITWISE (architect 10.4 (4)).
      ('segment', fp, {'tangent': (2,), 'half': node units})  -- an oblique 2-D element.
      ('disc', fp, {'normal_axis': k, 'radius': node units})  -- a disc in a grid plane (3-D).
      ('tilted', fp, {'normal': (3,), 'tangent': (3,) or None, 'size': node units})  -- a 3-D box or
          disc whose normal is not along a grid axis (stage B2); size = (a, b) edges or the diameter.
    3-D box sizes (architect, B2): an (a, b) PAIR is the edge lengths in the element's own frame, a
    along t1 = tangent and b along t2 = n x t1; a missing tangent is +x projected onto the element
    plane (+y when the normal is along x). A per-grid-axis TRIPLE keeps its stage-A meaning and is
    legal only for a normal along a grid axis, without a tangent / roll (it would not turn with them).
    Rules (architect 10.3, 10.4): the normal may only have components on active axes; along the
    normal the thickness is zero and not a parameter; 'tangent' exists only for a tilted 3-D box;
    an oblique element needs the same spacing on its two in-plane axes."""
    from GeoHawk.containers import Footprint
    act = list(active_dims)
    nd = len(act)
    sp = [float(v) for v in spacing]

    def same(kind=None, size=None):
        return Footprint(kind=kind or fp.kind, size=size, interpolation=fp.interpolation, method=fp.method,
                         radius=fp.radius, kaiser_half_width=fp.kaiser_half_width)
    if fp.normal is None and fp.kind != 'disc':
        return 'separable', fp, None
    if fp.kind == 'point':
        # a point has no aperture: its normal is only the push / reading direction of 'f_normal' / 'v_normal'
        return 'separable', same(size=None), None
    if line_ax is not None:
        raise ValueError(f"{what}: an oriented or disc footprint is a point-geometry element; a line source "
                         f"takes a per-axis footprint.")
    if fp.normal is None:                                   # disc given by a per-axis size
        sz = np.asarray(fp.size, dtype=np.float64)
        if sz.ndim == 0:
            raise ValueError(f"{what}: kind='disc' needs normal= (with a scalar diameter) or a per-axis size "
                             f"with two equal non-zero entries (the disc's plane).")
        nz = [k for k in range(3) if sz[k] != 0.0]
        if len(nz) != 2 or sz[nz[0]] != sz[nz[1]]:
            raise ValueError(f"{what}: a disc's per-axis size needs exactly two equal non-zero entries, got {fp.size}.")
        n_axis = [k for k in range(3) if k not in nz][0]
        diameter = float(sz[nz[0]])
    n = np.asarray(fp.normal if fp.normal is not None else [float(k == n_axis) for k in range(3)])
    off = [k for k in range(3) if k not in act and n[k] != 0.0]
    if off:
        raise ValueError(f"{what}: the element normal has a component on the invariant axis "
                         f"{['xyz'[k] for k in off]}; in this model it must lie in the active plane.")
    nz = [k for k in act if n[k] != 0.0]
    if fp.kind == 'disc':
        if nd != 3:
            raise ValueError(f"{what}: kind='disc' is a 3-D element; in a 2-D model an element is a segment "
                             f"(kind='box').")
        if fp.normal is not None:
            if np.ndim(fp.size) != 0:
                raise ValueError(f"{what}: with normal=, a disc's size is its diameter (a scalar).")
            diameter = float(fp.size)
        if len(nz) != 1:                                    # tilted disc (O107 B2)
            if not _same_spacing(sp, spacing_rtol):
                raise NotImplementedError(f"{what}: a tilted footprint (stage one) requires an isotropic grid -- equal "
                                      f"spacing on the three axes; an implementation limit, not a physical one." + _spacing_note(sp, spacing_rtol))
            return 'tilted', fp, {'normal': n / np.sqrt(n @ n), 'tangent': None, 'size': diameter / sp[0]}
        k_n = nz[0]
        plane = [k for k in act if k != k_n]
        if not _same_spacing((sp[act.index(plane[0])], sp[act.index(plane[1])]), spacing_rtol):
            raise NotImplementedError(f"{what}: a disc needs equal spacing on its two in-plane axes."
                                      + _spacing_note((sp[act.index(plane[0])], sp[act.index(plane[1])]), spacing_rtol))
        return 'disc', fp, {'normal_axis': act.index(k_n), 'radius': 0.5 * diameter / sp[act.index(plane[0])]}
    if fp.tangent is not None and nd == 2:
        raise ValueError(f"{what}: tangent= orients a tilted 3-D box; a 2-D element is fixed by its normal.")
    size = fp.size
    if np.ndim(size) != 0 and len(size) == 2:               # (a, b): a 3-D box's edges in its own frame
        if nd != 3 or fp.kind != 'box':
            raise ValueError(f"{what}: an (a, b) edge pair is the size of a 3-D box; a 2-D element takes a scalar "
                             f"width.")
        nu = n / np.sqrt(n @ n)
        t1 = _element_tangent(nu, fp.tangent, what)
        t2 = np.array([nu[1] * t1[2] - nu[2] * t1[1], nu[2] * t1[0] - nu[0] * t1[2], nu[0] * t1[1] - nu[1] * t1[0]])
        a, b = float(size[0]), float(size[1])
        if len(nz) == 1 and np.count_nonzero(t1) == 1:     # an axis-aligned rectangle: the grid triple, exactly
            tri = [0.0, 0.0, 0.0]
            tri[int(np.nonzero(t1)[0][0])] = a
            tri[int(np.nonzero(t2)[0][0])] = b
            return 'separable', same(size=tuple(tri)), None
        if not _same_spacing(sp, spacing_rtol):
            raise NotImplementedError(f"{what}: a tilted footprint (stage one) requires an isotropic grid -- equal "
                                      f"spacing on the three axes; an implementation limit, not a physical one." + _spacing_note(sp, spacing_rtol))
        return 'tilted', fp, {'normal': nu, 'tangent': t1, 'size': (a / sp[0], b / sp[0])}
    if np.ndim(size) != 0:
        sz = np.asarray(size, dtype=np.float64)
        if nd == 3 and len(nz) != 1:
            raise ValueError(f"{what}: a per-grid-axis size triple only describes an element whose normal is along a "
                             f"grid axis; a tilted 3-D box takes its (a, b) edge pair (element frame: a along the "
                             f"tangent, b along normal x tangent).")
        if fp.tangent is not None:
            raise ValueError(f"{what}: a per-grid-axis size triple does not turn with tangent= / roll_deg=; give the "
                             f"(a, b) edge pair (element frame) instead.")
        if any(sz[k] != 0.0 for k in nz):
            raise ValueError(f"{what}: an element has zero thickness along its normal (not a parameter); the "
                             f"size has a non-zero entry on the normal axis.")
        if len(nz) == 1:
            return 'separable', same(size=tuple(sz)), None
        raise ValueError(f"{what}: an oblique element takes its in-plane size as a scalar.")
    if len(nz) == 1:                                        # axis-aligned with a scalar in-plane size
        if nd == 3:
            raise ValueError(f"{what}: a 3-D box takes its (a, b) edge pair (element frame) or a per-axis (x, y, z) "
                             f"size with 0 on the normal axis; a scalar is a disc's diameter (kind='disc').")
        tri = [0.0, 0.0, 0.0]
        tri[[k for k in act if k != nz[0]][0]] = float(size)
        return 'separable', same(size=tuple(tri)), None
    if nd == 3:
        if fp.kind == 'box':
            raise ValueError(f"{what}: a tilted 3-D box takes its (a, b) edge pair (element frame: a along the "
                             f"tangent, b along normal x tangent), not a scalar.")
        raise NotImplementedError(f"{what}: a tilted 3-D {fp.kind!r} element is not implemented (O107 stage B2 covers "
                                  f"kind='box' and kind='disc').")
    if not _same_spacing(sp[:2], spacing_rtol):
        raise NotImplementedError(f"{what}: an oblique element needs equal spacing on its two in-plane axes."
                                  + _spacing_note(sp[:2], spacing_rtol))
    t = np.array([n[act[1]], -n[act[0]]])                  # architect 14.2: t = n_b e_a - n_a e_b
    half = (0.5 * float(size) if fp.kind == 'box' else float(size)) / sp[0]
    return 'segment', fp, {'tangent': t, 'half': half}


def footprint_node_map(footprint, locs, locs3, spacing, active_dims, dFD, what, line_ax=None):
    """Sub-point map for footprints that do not factor axis by axis, or whose orientation differs per
    element (O107 B1, architect 14.5): (subpoints (ns, nd) int64 node indices, W scipy.sparse.csr
    (npoint, ns), one non-zero per column = the owning element's weight). Element p's weights sum to
    1. Axis-aligned elements in such an entry are expanded from their stage-A tables (outer
    product), so every element is the same operator whichever path the entry takes."""
    import scipy.sparse as _sp
    from GeoHawk.containers import Footprint
    from GeoHawk.simulations import footprint_subpoint as FS
    from scipy.special import erfc
    spacing = tuple(float(v) for v in spacing)
    groups = (footprint.groups if isinstance(footprint, FootprintGroups)
              else [(0, locs.shape[0], footprint)])
    rows, keys, vals = [], [], []
    for lo, hi, fp0 in groups:
        fp0 = fp0 if fp0 is not None else Footprint('point', interpolation='hat')
        frames = footprint_frames(fp0, hi - lo, active_dims)
        tans = _station_tangents(fp0, frames, len(active_dims)) if frames is not None else None
        r = int(fp0.kaiser_half_width)
        eps = 0.0 if fp0.interpolation == 'hat' else kaiser_partition_deviation(r)
        for p in range(lo, hi):
            fp = fp0 if frames is None else _station_footprint(fp0, frames[0][p - lo],
                                                               None if tans is None else tans[p - lo])
            kind_, fp_eff, prm = oriented_plan(fp, active_dims, spacing, what, line_ax,
                                               spacing_rtol=dFD.get('_spacing_rtol', 0.0))
            u0 = locs[p] / np.asarray(spacing)
            if kind_ == 'separable':
                tab = footprint_table(fp_eff, locs[p:p + 1], locs3[p:p + 1], spacing, active_dims, dFD, what, line_ax)
                if tab is None:                              # a hat point: the linear point weights
                    gp, c, R, _ = footprint_coefficients(locs[p:p + 1], fp_eff, spacing,
                                                         np.zeros(len(active_dims)))
                else:
                    gp, c, R = tab
                per_axis = []
                for k in range(len(active_dims)):
                    sl = np.nonzero(c[0, k])[0]
                    per_axis.append((gp[0, k] - R + 1 + sl, c[0, k, sl]))
                grids = np.meshgrid(*[a for a, _ in per_axis], indexing='ij')
                wts = per_axis[0][1]
                for _, wk in per_axis[1:]:                  # outer product of the 1-D tables
                    wts = np.multiply.outer(wts, wk)
                nodes = np.stack([g.ravel() for g in grids], axis=1)
                w = np.asarray(wts).ravel()
            elif kind_ == 'segment':
                nodes, w, raw = FS.segment_weights_2d(u0, prm['tangent'], fp.kind, prm['half'], fp.interpolation, r,
                                                      trunc=(fp.radius if fp.radius is not None else None))
                expected = 1.0
                if fp.kind == 'gaussian':
                    T = float(fp.radius) if fp.radius is not None else float(max(2, int(np.ceil(3.0 * prm['half']))))
                    expected = 1.0 - float(erfc(T / (prm['half'] * np.sqrt(2.0))))
                tol = 2.0 * (2.0 * eps + eps * eps) * expected + 1e-12
                if abs(raw - expected) > tol:
                    raise ValueError(f"{what}: oblique element weights sum to {raw:.15f}, expected {expected:.15f} "
                                     f"within {tol:.2e} -- library defect.")
            elif kind_ == 'tilted':                          # O107 B2: box / disc, normal off the grid axes
                if len(active_dims) != 3:
                    raise ValueError(f"{what}: a tilted element is a 3-D one.")
                nodes, w, raw = FS.tilted_weights_3d(u0, prm['normal'], fp.kind, prm['size'], prm['tangent'],
                                                     fp.interpolation, r)
                # Phi is a product of three phi factors here: the raw sum may depart from 1 by up to the
                # window's partition deviation cubed (hat: exactly a partition of unity)
                tol = 2.0 * ((1.0 + eps) ** 3 - 1.0) + 1e-12
                if abs(raw - 1.0) > tol:
                    raise ValueError(f"{what}: tilted element weights sum to {raw:.15f}, expected 1 within {tol:.2e} "
                                     f"-- library defect.")
            else:                                            # disc in a grid plane
                kn = prm['normal_axis']
                plane = [k for k in range(len(active_dims)) if k != kn]
                pn, pw = FS.disc_weights_plane(u0[plane], prm['radius'], fp.interpolation, r)
                raw = pw.sum()
                tol = 2.0 * (2.0 * eps + eps * eps) + 1e-12
                if abs(raw - 1.0) > tol:
                    raise ValueError(f"{what}: disc weights sum to {raw:.15f}, expected 1 within {tol:.2e} -- "
                                     f"library defect.")
                gpn, offn, Wn = _axis_point(u0[kn:kn + 1], fp.interpolation, r)
                nzn = np.nonzero(Wn[0])[0]
                cells_n, wn = gpn[0] + offn[nzn], Wn[0, nzn]
                nodes = np.zeros((pn.shape[0] * cells_n.size, len(active_dims)), dtype=np.int64)
                nodes[:, plane[0]] = np.repeat(pn[:, 0], cells_n.size)
                nodes[:, plane[1]] = np.repeat(pn[:, 1], cells_n.size)
                nodes[:, kn] = np.tile(cells_n, pn.shape[0])
                w = np.multiply.outer(pw / raw, wn).ravel()
            rows.append(np.full(w.size, p)); keys.append(nodes); vals.append(w)
    # architect 14.5: every (element, node) pair is its own sub-point -- nodes shared by two elements
    # are NOT merged (merging changes the rounding and blurs which element an adjoint reading belongs
    # to); the injection does the summing. W[p, j] is element p's weight on sub-point j.
    allk = np.concatenate(keys, axis=0).astype(np.int64)
    allr = np.concatenate(rows)
    W = _sp.csr_matrix((np.concatenate(vals), (allr, np.arange(allk.shape[0]))),
                       shape=(locs.shape[0], allk.shape[0]))
    uniq = np.unique(allk, axis=0)
    # boundary rule on the node set, with the footprint whose interpolation decides the message
    first = next(fp for _, _, fp in groups if fp is not None) if any(fp is not None for _, _, fp in groups) else None
    one_hot = np.zeros((uniq.shape[0], len(active_dims), 2))
    one_hot[:, :, 0] = 1.0
    classify_footprint_nodes(uniq, one_hot, 1, dFD['_devito_shape'], dFD,
                             first if first is not None else Footprint('point', interpolation='hat'), what)
    return allk, W


def footprint_plan(footprint, locs, locs3, devito_grid, dFD, what, active_dims, line_ax=None):
    """('points', None) | ('separable', (gp, coeffs, R)) | ('nodes', (nodes, W)) for a station set."""
    d = dict(dFD or {})
    d['_devito_shape'] = tuple(int(n) for n in devito_grid.shape)
    # O133: equal-spacing checks tolerate the grid dtype's own rounding of the spacing (8 ulp)
    d['_spacing_rtol'] = 8.0 * float(np.finfo(np.dtype(devito_grid.dtype)).eps)
    try:
        tab = footprint_table(footprint, locs, locs3, devito_grid.spacing, active_dims, d, what, line_ax)
    except _NeedsNodeMap:
        return 'nodes', footprint_node_map(footprint, locs, locs3, devito_grid.spacing, active_dims, d, what, line_ax)
    return ('points', None) if tab is None else ('separable', tab)


class _TimeLockedPrecomputed(PrecomputedSparseFunction):
    """Per-point amplitudes carried on PRECOMPUTED weights (a footprint table or unit node weights),
    with the injection loop inside the time loop -- the PrecomputedSparse twin of
    _TimeLockedAmplitudes (O106; same Devito ordering reason, sparse position 0)."""
    _sparse_position = 0


def _named_precomputed(cls, name, devito_grid, gp, coeffs, R, sim_dtype, **kw):
    """A PrecomputedSparse(Time)Function whose coefficient window axis carries its own name (see
    footprint_sparse: Devito otherwise names every one 'i' and two widths cannot share an Operator)."""
    from devito import Dimension as _Dim
    from devito.types import SubFunction as _SubF
    ic = _SubF(name=f'{name}_ic0', dtype=sim_dtype, space_order=0, shape=coeffs.shape,
               dimensions=(_Dim(name=f'p_{name}'), _Dim(name='d'), _Dim(name=f'i_{name}')))
    ic.data[:] = coeffs.astype(sim_dtype)
    return cls(name=name, grid=devito_grid, r=int(R), npoint=int(gp.shape[0]),  # sparse-dtype: exempt
               gridpoints=gp.astype(np.int32), interpolation_coeffs=ic, **kw)


def _unit_node_coeffs(n, nd):
    c = np.zeros((n, nd, 2))
    c[:, :, 0] = 1.0                       # slot 0 of a radius-1 window is the node itself
    return c


def footprint_injection(plan, waveform, locs, devito_grid, time_range, grid, name, target, scale, sign,
                        sim_dtype):
    """Injection terms for a footprint plan, with an (nt, npoint) array or a SharedWaveform
    (one wavelet, per-station amplitudes: memory nt + points, never nt x points)."""
    kind, obj = plan
    shared = isinstance(waveform, SharedWaveform)
    wav = None if shared else _as_numpy(waveform)

    def wfun():
        w = np.asarray(waveform.wavelet)
        f = Function(name=f'w_{name}', dimensions=(devito_grid.time_dim,), shape=(int(w.shape[0]),),
                     dtype=np.float64)
        f.data[:] = w.astype(np.float64)
        return f
    if kind == 'points':
        if shared:
            return shared_waveform_injection(waveform, locs, devito_grid, name, target, scale, sign,
                                             wav_name=f'w_{name}')
        src = ColoredSparse(PointSource(dtype=np.float64, name=name, grid=devito_grid, time_range=time_range,
                                        npoint=locs.shape[0]))
        src.coordinates.data[:] = locs
        src.data[:] = wav
        return src.inject(field=target, expr=(-src * scale if sign < 0 else src * scale))
    if kind == 'separable':
        gp, coeffs, R = obj
        if not shared:
            src = ColoredSparse(_named_precomputed(PrecomputedSparseTimeFunction, name, devito_grid, gp, coeffs, R,
                                                   sim_dtype, nt=int(grid.nt)))
            src.data[:] = wav
            return src.inject(field=target, expr=(-src * scale if sign < 0 else src * scale))
        amp = ColoredSparse(_named_precomputed(_TimeLockedPrecomputed, name, devito_grid, gp, coeffs, R, sim_dtype,
                                               dtype=np.float64))
        amp.data[:] = waveform.amplitude_array().astype(np.float64)
    else:
        nodes, W = obj
        Wc = W.tocsc()
        owner = Wc.indices                        # one non-zero per column: the element of sub-point j
        wj = Wc.data
        unit = _unit_node_coeffs(nodes.shape[0], nodes.shape[1])
        if not shared:
            src = ColoredSparse(_named_precomputed(PrecomputedSparseTimeFunction, name, devito_grid, nodes, unit, 1,
                                                   sim_dtype, nt=int(grid.nt)))
            src.data[:] = np.asarray(wav, dtype=np.float64)[:, owner] * wj[None, :]     # a_i(t) w_ij
            return src.inject(field=target, expr=(-src * scale if sign < 0 else src * scale))
        amp = ColoredSparse(_named_precomputed(_TimeLockedPrecomputed, name, devito_grid, nodes, unit, 1, sim_dtype,
                                               dtype=np.float64))
        amp.data[:] = waveform.amplitude_array().astype(np.float64)[owner] * wj          # a_i w_ij
    prod = amp * wfun()
    return amp.inject(field=target, expr=(-prod * scale if sign < 0 else prod * scale),
                      implicit_dims=(devito_grid.time_dim,))


class NodeMapReceiver:
    """Recordings of footprint receivers on the sub-point path: the field is read at the nodes
    (unit weights) and each station's trace is its node traces weighted by W after the run --
    the transpose of the node injection, same map. Exposes ``.data`` like a Devito receiver."""
    def __init__(self, node_fn, W):
        self.node_fn, self.W = node_fn, W

    @property
    def data(self):
        return np.asarray(self.W.dot(np.asarray(self.node_fn.data, dtype=np.float64).T).T)


def footprint_table(footprint, locs, locs3, spacing, active_dims, dFD, what, line_ax=None):
    """Coefficient table (gridpoints, coeffs, R) for a Footprint or FootprintGroups at ``locs``
    (active frame, stagger-compensated; ``locs3`` the same stations in the 3-axis frame, for the
    size rule). Returns None when every station is a zero-aperture hat point (the caller then
    uses the library's PointSource / Receiver, bitwise). Runs the boundary classifier."""
    from GeoHawk.containers import Footprint
    spacing = tuple(float(v) for v in spacing)
    spacing3 = [1.0, 1.0, 1.0]
    for k, a in enumerate(active_dims):
        spacing3[a] = spacing[k]
    groups = (footprint.groups if isinstance(footprint, FootprintGroups)
              else [(0, locs.shape[0], footprint)])
    parts = []
    for lo, hi, fp in groups:
        fp = fp if fp is not None else Footprint('point', interpolation='hat')
        fp = shared_orientation(fp, hi - lo, active_dims)
        if fp is None:                          # orientation differs per element: sub-point path, whole entry
            raise _NeedsNodeMap()
        kind_, fp, _ = oriented_plan(fp, active_dims, spacing, what, line_ax,
                                     spacing_rtol=dFD.get('_spacing_rtol', 0.0))
        if kind_ != 'separable':
            raise _NeedsNodeMap()
        sizes = footprint_sizes(fp, locs3[lo:hi], spacing3, active_dims, line_ax)
        parts.append((fp, sizes))
    if not isinstance(footprint, FootprintGroups) and parts[0][0].interpolation == 'hat' \
            and not np.any(parts[0][1] > 0):
        return None
    tabs = []
    for (lo, hi, _), (fp, sizes) in zip(groups, parts):
        gp, c, R, _ = footprint_coefficients(
            locs[lo:hi], fp, spacing, sizes,
            radius_cells=fp.radius if fp.radius is not None else dFD.get('source_gaussian_radius'),
            lattice_axes=((list(active_dims).index(line_ax),)
                      if line_ax is not None and line_ax in active_dims else ()))
        classify_footprint_nodes(gp, c, R, dFD['_devito_shape'], dFD, fp, what)
        tabs.append((gp, c, R))
    Rm = max(t[2] for t in tabs)
    gps = np.concatenate([t[0] for t in tabs], axis=0)
    coeffs = np.zeros((gps.shape[0], len(active_dims), 2 * Rm))
    row = 0
    for gp, c, R in tabs:                       # same cell <-> slot map: slot shifts by Rm - R
        coeffs[row:row + gp.shape[0], :, Rm - R:Rm + R] = c
        row += gp.shape[0]
    return gps, coeffs, Rm


def footprint_sparse(name, footprint, locs, locs3, devito_grid, nt, dFD, what, active_dims,
                     sim_dtype, line_ax=None):
    """A PrecomputedSparseTimeFunction carrying the footprint weights of ``locs`` -- the one
    object both injection and extraction use; None if every station is a hat point."""
    d = dict(dFD or {})
    d['_devito_shape'] = tuple(int(n) for n in devito_grid.shape)
    tab = footprint_table(footprint, locs, locs3, devito_grid.spacing, active_dims, d, what, line_ax)
    if tab is None:
        return None
    gp, coeffs, R = tab
    # Devito names the coefficient axis of EVERY PrecomputedSparse function 'i', so two of them
    # with different window widths cannot share one Operator (InvalidArgument: i_size clash) --
    # and a footprint source and a footprint receiver, or two entries' footprints, differ in
    # width as a rule. Handing Devito a coefficient SubFunction whose window axis carries the
    # function's own name keeps each width independent (the sparse axis is rebuilt to the
    # parent's on construction; the data are kept).
    from devito import Dimension as _Dim
    from devito.types import SubFunction as _SubF
    ic = _SubF(name=f'{name}_ic0', dtype=sim_dtype, space_order=0, shape=coeffs.shape,
               dimensions=(_Dim(name=f'p_{name}'), _Dim(name='d'), _Dim(name=f'i_{name}')))
    ic.data[:] = coeffs.astype(sim_dtype)
    return PrecomputedSparseTimeFunction(  # sparse-dtype: exempt
        name=name, grid=devito_grid, r=R, nt=int(nt), npoint=int(gp.shape[0]),
        gridpoints=gp.astype(np.int32), interpolation_coeffs=ic)


def refuse_footprint_source_under_mpi(plan, devito_grid, what):
    """Fail closed on a footprint SOURCE under an MPI domain decomposition (O134).

    A footprint whose plan is 'separable' or 'nodes' is injected through a Devito
    PrecomputedSparse(Time)Function (``footprint_sparse`` / ``footprint_injection``). Under a
    decomposed grid that path is not supported by this library. Measured on f00e6fb, 2-D, 2 ranks,
    CPU (GPR_FWI_WORKSPACE/evidence_O134_footprint_mpi/base_matrix/): 13 of 24 runs of a separable
    footprint source (six engines, array and SharedWaveform, two positions) died with SIGSEGV
    (rc 139) or a glibc heap abort (rc 134) -- the heap is corrupted, so whether and where it dies
    varies run to run -- and one run that finished (acoustic_vd, source a few cells inside rank 0)
    returned a trace 1.1e-7 relative off the 1-rank trace with no error. Found by bob in O133
    (rc 139, evidence_O133_injection_atomic/mpi_base/fp_k2.log). The receiver side refuses its
    sub-point path the same way (build_receiver_terms); this is the transmit-side counterpart,
    stricter because a wrong source corrupts the whole wavefield.

    Keyed on the Devito grid's own distributor (``nprocs > 1``) -- the property that makes the
    PrecomputedSparse objects rank-local -- not on the launcher's world size: two independent
    processes under mpirun without DEVITO_MPI each own the whole grid and are not affected. A
    'points' plan (zero aperture + hat) is built as the ordinary PointSource and is not refused.
    Called on every rank before any Devito object is built, so every rank raises the same error
    and no rank is left waiting in a collective."""
    if plan[0] == 'points':
        return
    nprocs = int(getattr(getattr(devito_grid, 'distributor', None), 'nprocs', 1) or 1)
    if nprocs > 1:
        raise NotImplementedError(
            f"{what}: a footprint (finite-aperture) source under MPI domain decomposition ({nprocs} "
            f"ranks) is not implemented -- its PrecomputedSparse injection is not rank-safe (measured: "
            f"segmentation fault, or a silently wrong wavefield, O134). Run a footprint source in a "
            f"single process, or use point sources (no footprint= / gaussian_sigma=) under MPI.")


def _component_columns(sources, comp, waveform):
    """The merged columns that component ``comp`` is injected from (merge_sparse_entries ->
    AcquisitionPhysicalSpace._component_columns, carried through the engines' per-family
    rebuilds by _rebuild_acquisition), or None when nothing is to be sliced: a single entry (passed through the
    merge untouched), a SharedWaveform (every entry carries a shared component), or a component
    every entry has -- today's path, bitwise."""
    cols = getattr(sources, '_component_columns', None)
    if cols is None or comp not in cols or isinstance(waveform, SharedWaveform):
        return None
    cols = np.asarray(cols[comp], dtype=np.int64)
    if cols.shape[0] == int(np.asarray(sources.locations).shape[0]):
        return None
    return cols


def _rebuild_acquisition(sources, **changes):
    """The engines' per-family rebuild of a (merged) acquisition -- the same locations, new
    waveforms / fields -- keeping the INTERNAL per-component column sets (_component_columns)
    that a plain constructor call would drop. Every such rebuild in the propagators goes through
    here (structural gate in test_injection_coloring.py)."""
    return type(sources)(locations=_as_numpy(sources.locations),        # torch-safe, as the maxwell site was
                         _component_columns=getattr(sources, '_component_columns', None), **changes)


def _footprint_for_columns(fp, cols):
    """A FootprintGroups re-ranged to the columns ``cols`` of one component (entries without the
    component drop out, the ranges close up); any other footprint is returned as is."""
    if cols is None or not isinstance(fp, FootprintGroups):
        return fp
    groups, lo = [], 0
    for glo, ghi, f in fp.groups:
        n = int(((cols >= glo) & (cols < ghi)).sum())
        if n:
            groups.append((lo, lo + n, f))
            lo += n
    return FootprintGroups(groups)


def build_source_terms(sources, field_map, devito_grid, time_range,
                        grid, dFD, scaling_for, sim_dtype, name_prefix='',
                        active_dims=None, sign=-1.0, stagger_compensate=False, sparse_out=None):
    """
    Build the source terms (what is added to the field at each time step) for every engine.

    Physics
    -------
    A source trace s(t) at a point is added to the component it drives at the next time
    level, multiplied by the same coefficient the update applies to the right-hand side there
    and divided by the cell volume:

        added to field[n+1] = sign * s[n] * scaling_for(comp) / (dx * dy * dz)

    For Maxwell the trace is a current moment (A*m); divided by the cell volume it becomes a
    current density J (A/m^2), and with sign = -1 and scaling_for = Ce_b (E) or Ch_b (H) this is
    exactly the "- J" term of the update E[n+1] = Ce_a E[n] + Ce_b (curl H - J). An electric
    source's coefficient is first averaged onto the staggered sample, as the update does
    (``material_at_field``); a source between nodes uses each node's own coefficient
    (``material_at_injection_corners``). Every Maxwell call passes ``stagger_compensate=True``,
    so a station acts exactly at the coordinate given, see :func:`stagger_coordinate_shift`
    (MX-STAGGER, 2026-10-13).

    The point/gaussian injection structure is identical across solvers; only the
    per-component multiplicative coefficient differs, because it comes from each
    solver's own field-update scheme. That coefficient is supplied by the
    ``scaling_for`` callback, and the injected expression is

        expr = sign * <src> * scaling_for(comp) * (1 / cell_volume)

    Parameters
    ----------
    field_map : dict[str, TimeFunction]
        Maps each engine-defined component name to its Devito field (e.g. 'Ex'..'Hz' for
        Maxwell, 'p' for acoustic, 'E' for the telegrapher).
    scaling_for : callable(comp_key) -> devito expr
        The solver's update coefficient for that component, e.g.
        ``grid.dt * eps_inv`` (pure solver), ``Ce_b`` (lossy / CPML solvers) or
        ``grid.dt**2 / (mu*eps + mu*sigma*dt)`` (telegrapher: dt^2 divided by the factor P
        that multiplies E at the new time step, sigma including the sponge; see
        ``telegrapher.forward_utils.injection_scaling``, which explains why it is not
        dt^2 / (mu*eps)).
    active_dims : sequence[int] or None
        Physical axes carried by the Devito grid. None (default) -> (0, 1, 2), the
        3D case. The 2D TM solver passes its two non-singleton axes, so the source
        coordinates are projected onto the Devito dimensions. ``vol_scale`` keeps
        the FULL 3-axis cell volume in 2D as well: the singleton axis' spacing acts
        as the slab thickness, which is what makes the 2D amplitude match a 3D
        thin-slab run of the same physical problem.
    sign : float
        Which side of the PDE the injected waveform sits on -- the two solver families
        inject DIFFERENT physical quantities, so this is not a cosmetic knob:
          -1 (default) : the first-order Maxwell family. The waveform is a current
                         density J, which enters the curl equation on the RHS, so the
                         field update carries ``-J``.
          +1           : the scalar second-order telegrapher, whose PDE is
                         ``mu*eps*E_tt + mu*sigma*E_t - Lap(E) = S``. The waveform IS the
                         right-hand side S, so it is added, not subtracted.
        The two conventions differ by more than a sign (physically S = -mu * dJ/dt);
        unifying them is a separate decision, not something to paper over here.

    Timing (TIMING CONVENTION block in :mod:`GeoHawk.simulations.maxwell.forward_utils`): wavelet row n is injected
    into the update that produces E[n+1], i.e. it acts as the current of the interval midpoint
    (n+1/2)*dt -- dt/2 LATER than its nominal timestamp. Since the receiver side became
    level-indexed (2026-08-15) this source offset is the ONLY term left in the observed
    registration, so it is now measured directly: the E-trace lags the analytic by +dt/2
    (lag-vs-dt slope +0.43 in the QC, previously -0.57 when the two terms partly cancelled).

    Returns
    -------
    list
        The src_term list to append to the Operator equations.
    """
    src_term = []
    if sources is None:
        return src_term
    # "Never wider than the engine": an Acquisition is built before any engine exists, so the
    # rule can only be enforced here, where both are in hand. Narrower is a legitimate memory
    # trade and passes; equal or follow-the-engine (dtype=None) passes; wider is refused with
    # the same reasoning as a snapshot request (an fp32 march gains nothing from an fp64
    # payload, and the caller who typed it is relying on precision that will not exist).
    source_payload_dtype(sources, sim_dtype, footprint_ok=True)
    # O107 catch-all: an entry that CARRIES a footprint must arrive with dFD saying so; a route
    # that never mapped it (apply_source_geometry with the real dFD) would otherwise inject the
    # stations as points -- refused instead.
    if resolve_footprint(sources) is not None and dFD.get('source_type', 'point') not in (
            'footprint', 'line_footprint', 'dense_gaussian'):
        raise ValueError("this route builds a source that carries a footprint, but its dFD was never "
                         "given the footprint (apply_source_geometry with the route's real dFD); "
                         "refused rather than injected as points.")

    if active_dims is None:
        active_dims = (0, 1, 2)
    active_dims = tuple(active_dims)

    # Volumetric scaling converts the lumped source into a current density
    # by dividing out the cell volume (dl = 1.0 for a unit point source).
    vol_scale = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])
    active_spacing = tuple(grid.spacing[i] for i in active_dims)
    source_type = dFD.get('source_type', 'point')
    line_axis = dFD.get('line_axis', 'y')

    if source_type == 'line' and len(active_dims) < 3:
        raise ValueError("source_type='line' is a 2.5D construct (a line source in a 3D grid) and "
                         "is meaningless on a 2D grid. Use source_type='point'.")

    for comp_key, waveform in sources.waveforms.items():
        target_field = field_map[comp_key]
        # O165-A (architect ruling on O43): an ELECTRIC transmitter is multiplied by the coefficient its target
        # field's own update uses at the sample (material_at_field). Scope is the electric components only:
        # a magnetic-current source keeps the node coefficient -- the Maxwell instruments' permeability leg
        # injects magnetic sources and is built on that convention (MEASURED: averaging there turned the 2-D TM
        # mu column's Taylor slope from 2 to 1, evidence_O165A/logs/g3p). Every other engine's components
        # (p, fz, E of the telegrapher, ...) either do not start with 'E' or sit on the node, where this is a
        # no-op.
        scale = scaling_for(comp_key)
        if comp_key.startswith('E'):
            scale = material_at_field(scale, target_field)
        scale = scale * vol_scale

        if source_type in ('point', 'line'):
            # Point (Dirac-delta) source, or -- for source_type == 'line' -- a 2.5D line source:
            # the input point(s) are replicated along `line_axis` into co-linear point injections
            # (see expand_line_source), so the field is invariant along that axis in the interior.
            locs = _as_numpy(sources.locations)
            wav = waveform if isinstance(waveform, SharedWaveform) else _as_numpy(waveform)
            cols = _component_columns(sources, comp_key, waveform)
            if cols is not None:                       # O133: this component's own points only
                locs, wav = locs[cols], wav[:, cols]
            if source_type == 'line':
                locs, wav = expand_line_source(locs, wav, grid, dFD, axis=line_axis)
            locs = locs[:, active_dims].astype(np.float64)
            if stagger_compensate:
                _shift = np.array(stagger_coordinate_shift(target_field, devito_grid, active_dims), dtype=np.float64)
                if source_type == 'line':
                    # MX-STAGGER (spec MAXWELL_STATION_STAGGER section 11): a line's points along its invariant
                    # axis are generated by SAMPLE INDEX (expand_line_source: one copy per interior node), not
                    # given as physical coordinates, so they are registered by index there: zero shift along the
                    # line axis, the full half-cell shift on the transverse axes -- the same rule as the
                    # line-footprint route below (zero-aperture line footprint == ordinary point line, bitwise).
                    _la = {'x': 0, 'y': 1, 'z': 2}[line_axis]
                    if _la in active_dims:
                        _shift[list(active_dims).index(_la)] = 0.0
                locs = locs - _shift
            if isinstance(wav, SharedWaveform):
                # O106: one wavelet for every point -- see shared_waveform_injection.
                if sparse_out is not None:
                    raise NotImplementedError("sparse_out: a SharedWaveform injection keeps its carrier inside "
                                              "shared_waveform_injection; its data cannot be rewritten later")
                src_term += shared_waveform_injection(wav, locs, devito_grid, f'{name_prefix}{comp_key}',
                                                      target_field.forward, scale, sign)
                continue
            src = ColoredSparse(PointSource(dtype=np.float64, name=f'src_{name_prefix}{comp_key}', grid=devito_grid,
                                            time_range=time_range, npoint=locs.shape[0]))
            if sparse_out is not None:
                sparse_out.append(src)
            src.coordinates.data[:] = locs
            src.data[:] = wav
            # Branch (rather than multiplying by a float sign) so the sign == -1 path builds
            # the exact same expression tree as before this parameter existed.
            expr = -src * scale if sign < 0 else src * scale
            src_term += src.inject(field=target_field.forward, expr=expr)

        elif isinstance(waveform, SharedWaveform) and source_type not in ('footprint', 'line_footprint'):
            # TypeError, like every other refusal of a SharedWaveform: the O106 through-gate admits
            # exactly two outcomes per consumer (consistent with expand(), or this TypeError).
            # O107 B1: the projection footprint takes it (one wavelet x per-station amplitude).
            raise TypeError(
                f"source_type={source_type!r} does not take a SharedWaveform (it does on 'point', 'line' "
                f"and the projection footprint); pass SharedWaveform.expand() if the memory is acceptable.")
        elif source_type in ('gaussian', 'gaussian_footprint', 'line_gaussian'):
            raise ValueError(
                f"source_type={source_type!r} was renamed in O107: the projection footprint is "
                f"source_type='footprint' / 'line_footprint' (dFD['source_footprint'] = a Footprint), the "
                f"pre-O107 whole-grid Gaussian is source_type='dense_gaussian'. Set them through the "
                f"Acquisition (footprint=Footprint(...) or gaussian_sigma=), not by hand.")

        elif source_type == 'dense_gaussian':
            # The pre-O107 whole-grid Gaussian, kept as an EXPLICIT choice (Footprint(method='dense'),
            # user ruling 2026-10-04): one grid Function (node-sampled exp, renormalised over the
            # grid) times ONE wavelet, injected once per step at O(grid) cost, independent of the
            # number of stations. It used to take wf[:, 0] silently when given several traces;
            # that is now refused -- the dense footprint is a single-wavelet operator.
            if isinstance(waveform, SharedWaveform):
                raise TypeError("source_type='dense_gaussian' with a SharedWaveform is O107 stage B; "
                                "pass SharedWaveform.expand() of a single station meanwhile.")
            _wf = _as_numpy(waveform)
            if _wf.ndim == 2 and _wf.shape[1] > 1:
                raise ValueError(f"Footprint(method='dense') injects ONE wavelet through one whole-grid "
                                 f"footprint, and this component carries {_wf.shape[1]} traces. Use the "
                                 f"projection footprint (the default), which keeps every trace.")
            sigma = dFD.get('source_gaussian_sigma', 3.0 * min(grid.spacing))
            cols = _component_columns(sources, comp_key, waveform)
            g_locs, g_wav = _as_numpy(sources.locations), waveform
            if cols is not None:                       # O133: this component's own points only
                g_locs, g_wav = g_locs[cols], _as_numpy(waveform)[:, cols]
            src_time, src_space = gaussian_source_functions(
                devito_grid, grid.nt, comp_key, g_wav,
                g_locs[:, active_dims], active_spacing, sigma, sim_dtype)
            expr = (-src_time * src_space * scale) if sign < 0 else (src_time * src_space * scale)
            src_term += [Inc(target_field.forward, expr)]

        elif source_type in ('footprint', 'line_footprint'):
            # The projection footprint (O107): every station keeps its own trace (or, with a
            # SharedWaveform, one wavelet times its amplitude) and is spread by
            # w_j = (K * phi)(x_j - x_0); footprint_coefficients / footprint_subpoint are the one
            # source of the numbers, here and on the receiver / adjoint side.
            fp = dFD['source_footprint']
            src_locs = _as_numpy(sources.locations, dtype=np.float64)
            shared = isinstance(waveform, SharedWaveform)
            wav = waveform if shared else _as_numpy(waveform)
            cols = _component_columns(sources, comp_key, waveform)
            if cols is not None:                       # O133: this component's own points only
                src_locs, wav, fp = src_locs[cols], wav[:, cols], _footprint_for_columns(fp, cols)
            line_ax = None
            if source_type == 'line_footprint':
                line_ax = {'x': 0, 'y': 1, 'z': 2}[dFD.get('line_axis', 'y')]
                src_locs, wav = expand_line_source(src_locs, wav, grid, dFD, axis=dFD.get('line_axis', 'y'))
            locs = src_locs[:, active_dims].astype(np.float64)
            if stagger_compensate:
                _shift = stagger_coordinate_shift(target_field, devito_grid, active_dims)
                if line_ax is not None and line_ax in active_dims:
                    # MX-STAGGER (spec section 11): a line footprint tiles its invariant axis with one point per
                    # lattice node (by sample index, not a physical coordinate), and footprint_plan requires exactly
                    # that; so the line axis is registered by index (zero shift) and the transverse axes take the full
                    # half-cell shift -- the same rule as the point-line route above.
                    _shift = np.array(_shift, dtype=np.float64)
                    _shift[list(active_dims).index(line_ax)] = 0.0
                locs = locs - _shift
            plan = footprint_plan(fp, locs, src_locs, devito_grid, dFD, f'source {comp_key!r}', active_dims,
                                  line_ax)
            # O134: refused here -- after the plan (a zero-aperture hat footprint is a plain
            # PointSource and stays legal) and BEFORE the dispatch, so all three PrecomputedSparse
            # builders below (footprint_sparse; footprint_injection separable / sub-point) are behind it.
            refuse_footprint_source_under_mpi(plan, devito_grid, f'source {comp_key!r}')
            if plan[0] == 'separable' and not shared:
                # stage A path, unchanged: the operator's own frame (devito_grid.spacing) on both the
                # source and the receiver side, so a source and a receiver footprint at one station
                # are bit-identical numbers
                src = ColoredSparse(footprint_sparse(f'fsrc_{name_prefix}{comp_key}', fp, locs, src_locs, devito_grid,
                                                     grid.nt, dFD, f'source {comp_key!r}', active_dims, sim_dtype,
                                                     line_ax))
                if sparse_out is not None:
                    sparse_out.append(src)
                src.data[:] = wav
                expr = (-src * scale) if sign < 0 else (src * scale)
                src_term += src.inject(field=target_field.forward, expr=expr)
                continue
            if plan[0] == 'points' and not shared:
                # zero aperture + hat = the library's ordinary point source, bitwise (same object)
                src = ColoredSparse(PointSource(dtype=np.float64, name=f'src_{name_prefix}{comp_key}',
                                                grid=devito_grid, time_range=time_range, npoint=locs.shape[0]))
                if sparse_out is not None:
                    sparse_out.append(src)
                src.coordinates.data[:] = locs
                src.data[:] = wav
                src_term += src.inject(field=target_field.forward,
                                       expr=(-src * scale if sign < 0 else src * scale))
                continue
            # O107 B1: a SharedWaveform on any footprint, and every sub-point (oblique / disc) footprint
            if sparse_out is not None:
                raise NotImplementedError("sparse_out: this footprint path keeps its sparse object inside "
                                          "footprint_injection; its data cannot be rewritten later")
            src_term += footprint_injection(plan, wav, locs, devito_grid, time_range, grid,
                                            f'fsrc_{name_prefix}{comp_key}', target_field.forward, scale, sign,
                                            sim_dtype)

        else:
            raise ValueError(f"Unknown source_type '{source_type}'. Use 'point', 'line', 'footprint', "
                             f"'line_footprint' or 'dense_gaussian' (set through the Acquisition's "
                             f"footprint= / gaussian_sigma=).")

    return src_term


#############################################################################
# Receiver Utilities
#############################################################################

def stagger_coordinate_shift(field, devito_grid, active_dims=(0, 1, 2)):
    """The half-cell shift (m) that puts a source or receiver on the TRUE position of a staggered
    field component.

    Devito places a station by treating every field's samples as if they sat on the nodes. A
    component staggered along x really has its sample i at (i + 1/2) dx, so a station at x = P
    is read or fed at the sample physically at P + dx/2. Subtracting the returned shift from the
    coordinates removes that half cell. It is opt-in per call: the elastic, variable-density
    acoustic and Maxwell engines apply it at every station site (Maxwell since MX-STAGGER,
    2026-10-13), so a station acts exactly at the coordinate given.

    Parameters
    ----------
    field : Devito Function or TimeFunction
    devito_grid : Devito Grid
    active_dims : tuple of int
        The physical axes the Devito grid carries ((0, 1, 2) in 3-D).

    Returns
    -------
    ndarray, shape (len(active_dims),)
        dx/2 on each staggered axis, 0 elsewhere, in m; SUBTRACT it from the coordinates.

    Notes for maintainers
    ---------------------
    Why this exists (measured 2026-07-13): Devito's sparse interpolation/injection
    treats a Function's data as NODE-positioned -- it ignores ``staggered``. A field
    staggered along x stores its samples at (i+1/2)dx, so interpolating "at P" actually
    returns the value at P + dx/2: a systematic half-cell position bias along every
    staggered axis (glaring in the elastic near field: a mirror pair of receivers reads
    r-dx/2 vs r+dx/2 -- tens of percent at 1/r^2). Subtracting dx/2 from the sparse
    coordinates along each staggered axis makes the node-convention interpolation land
    on the TRUE physical point.

    Returns the per-active-dim shift vector to SUBTRACT from physical coordinates.
    Opt-in per call; every elastic, variable-density acoustic and (since MX-STAGGER, 2026-10-13) Maxwell station
    site passes stagger_compensate=True.
    """
    import numpy as _np
    stag = getattr(field, 'staggered', None)
    shift = _np.zeros(len(active_dims))
    if stag is None:
        return shift
    # Devito's .staggered is a Staggering FLAG tuple aligned with field.dimensions
    # (e.g. (0, 1, 0, 0) for a TimeFunction staggered along x: time, x, y, z).
    # Older/other paths may hand back Dimension objects -- handle both.
    staggered_names = set()
    try:
        fdims = field.dimensions
        if hasattr(stag, '__len__') and len(stag) == len(fdims) and not hasattr(stag[0], 'name'):
            for d, s in zip(fdims, stag):
                if bool(s):
                    staggered_names.add(getattr(d, 'name', str(d)))
        else:
            raise TypeError
    except (TypeError, IndexError):
        stag_dims = stag if isinstance(stag, (tuple, list)) else (stag,)
        for d in stag_dims:
            staggered_names.add(getattr(d, 'name', str(d)))
    # Index the Devito grid by POSITION k, not by the physical axis ax: on a collapsed lower-D
    # grid (elastic 1D/2D) the k-th Devito dimension IS active_dims[k], and there is no dimension
    # at physical index ax=2. For a full 3D grid active_dims=(0,1,2) so k==ax and this is identical.
    for k, ax in enumerate(active_dims):
        if devito_grid.dimensions[k].name in staggered_names:
            shift[k] = 0.5 * float(devito_grid.spacing[k])
    return shift


def build_receiver_terms(receivers, field_map, devito_grid, time_range, active_dims=None,
                          sample_forward=True, stagger_compensate=False, dFD=None):
    """
    Build the Devito receiver-interpolation terms shared by every solver in this module.

    ``active_dims`` (None -> (0, 1, 2)) projects the receiver coordinates onto the
    Devito dimensions, so the same helper serves the 3D solvers and the 2D TM solver.

    ``sample_forward`` picks the time level the receiver reads:
      True  (default) -- ``field.forward``, the level a first-order leapfrog engine has
                         just written; what the first-order solvers have always used.
      False           -- ``field``, the CURRENT level. The second-order telegrapher samples
                         here, so its traces sit one step earlier than a first-order trace.
    The two conventions differ by exactly one sample; unifying them would shift every existing
    telegrapher trace, so it is a deliberate decision, not a default.

    ``stagger_compensate`` (default False = legacy): subtract the half-cell stagger
    offset from the sparse coordinates so staggered fields are sampled at the TRUE
    physical point (see :func:`stagger_coordinate_shift`). The elastic, variable-density
    acoustic and (since MX-STAGGER, 2026-10-13) Maxwell engines turn this ON.

    Timing (TIMING CONVENTION block in :mod:`GeoHawk.simulations.maxwell.forward_utils`). This helper builds the
    IN-KERNEL sampling only: with sample_forward=True the interpolated expression is
    ``field.forward``, so the RAW device buffer row n holds E[n+1] / H[n+1/2]. That raw
    registration is NOT what a caller sees: since 2026-08-15 every Maxwell forward path shifts
    the gather with :func:`maxwell_level_index_traces` on the way out, so the DELIVERED trace
    row n holds E[n] / H[n-1/2] -- level-indexed, and that is what :func:`maxwell_trace_times`
    documents. Use that function for the time axis when aligning with analytic solutions or
    field data; do not read the raw statement above as the caller's convention.

    Returns
    -------
    (rec_term, receivers_devito) : (list, dict[str, Receiver])
        rec_term goes into the Operator; receivers_devito is later passed to
        :func:`mpi_gather_receiver_data` to collect the recorded traces.
    """
    rec_term = []
    receivers_devito = {}
    if receivers is None:
        return rec_term, receivers_devito

    if active_dims is None:
        active_dims = (0, 1, 2)
    active_dims = tuple(active_dims)

    for comp_key in receivers.waveforms.keys():
        if isinstance(receivers.waveforms[comp_key], SharedWaveform):
            raise TypeError(f"sparse_extractions entry: component {comp_key!r} carries a SharedWaveform; a "
                            f"recording has one trace per station, so an extraction entry takes an "
                            f"(nt, num_points) array (or components=(...) for zeros).")
        field = field_map[comp_key]
        coords = _as_numpy(receivers.locations)[:, active_dims].astype(np.float64)
        if stagger_compensate:
            coords = coords - stagger_coordinate_shift(field, devito_grid, active_dims)
        fp = resolve_footprint(receivers)
        if fp is not None:
            # A finite receiver aperture (O107, architect 3b): the SAME footprint operator as a
            # source, read transposed -- footprint_coefficients supplies the numbers, so a
            # footprint receiver is exactly the adjoint of a footprint source at that station.
            if fp.method == 'dense' or getattr(receivers, 'geometry', 'point') != 'point':
                raise ValueError("a receiver footprint must be a point-geometry projection footprint "
                                 "(method='dense' and line receivers have no transposed form here).")
            loc3 = _as_numpy(receivers.locations, dtype=np.float64)
            plan = footprint_plan(fp, coords, loc3, devito_grid, dFD, f'receiver {comp_key!r}', active_dims)
            if plan[0] == 'nodes':
                # O107 B1, sub-point receiver: read the field at the element's nodes (unit weights) and
                # weight them by the same map the injection uses -- the transpose, by construction
                if GLOBAL_SIZE > 1:
                    raise NotImplementedError("sub-point (oblique / disc) receiver footprints under MPI "
                                              "domain decomposition are not implemented.")
                nodes, W = plan[1]
                nf = _named_precomputed(PrecomputedSparseTimeFunction, f'frec_{comp_key}', devito_grid, nodes,
                                        _unit_node_coeffs(nodes.shape[0], nodes.shape[1]), 1, np.float64,
                                        nt=int(time_range.num))
                rec_term += nf.interpolate(expr=field.forward if sample_forward else field)
                receivers_devito[comp_key] = NodeMapReceiver(nf, W)
                continue
            rec = footprint_sparse(f'frec_{comp_key}', fp, coords, loc3, devito_grid, time_range.num,
                                   dFD, f'receiver {comp_key!r}', active_dims, np.float64)
            if rec is not None:
                rec_term += rec.interpolate(expr=field.forward if sample_forward else field)
                receivers_devito[comp_key] = rec
                continue
        rec = Receiver(dtype=np.float64, name=f'rec_{comp_key}', grid=devito_grid,
                       time_range=time_range, npoint=receivers.locations.shape[0])
        rec.coordinates.data[:] = coords
        rec_term += rec.interpolate(expr=field.forward if sample_forward else field)
        receivers_devito[comp_key] = rec

    return rec_term, receivers_devito


#############################################################################
# Simulation Execution + Data Streaming
#############################################################################

def source_payload_dtype(sources, sim_dtype, read_as=None, footprint_ok=False):
    """THE one place the library applies the source-dtype policy (O108): a source payload is
    NEVER WIDER than the engine. Every route that reads source waveforms -- the shared
    ``build_source_terms`` and every engine's direct-read paths (band save, band / hybrid
    reverse undo, post-stack reversal, checkpoint recompute, strip reverse, the Born
    transmitter term, the Hilbert companion) -- obtains the dtype it reads the payload at
    from this function, so the refusal cannot be bypassed by a route that casts for itself.
    A structural test (test_source_dtype_policy.py) greps the library for reads that do not.

    Policy, keyed on the entry's DECLARED ``dtype`` (``AcquisitionPhysicalSpace.dtype``), the
    same way :func:`resolve_storage_dtype` keys a snapshot request:
      * ``None``                 follow the engine: the payload is read at the engine's dtype;
      * equal to the engine      the same, stated explicitly;
      * NARROWER (float32 into a float64 engine)   accepted: the payload is promoted to the
        engine's dtype at injection, which is exact -- narrowing was the caller's memory
        trade, promoting it back fabricates nothing;
      * WIDER (float64 into a float32 engine)      REFUSED, ValueError, the message template
        of ``resolve_storage_dtype`` -- the extra digits would be fabricated by the march.
    An entry with ``dtype=None`` whose ARRAY happens to be float64 is accepted (it declared
    nothing) and read at the engine dtype, as every route has always done.

    Returns the numpy dtype the caller reads the payload at: the engine's, or ``read_as``
    for a route that computes a reference in a stated precision (the strip-reverse scalar
    path reads float64 by design) -- the refusal is applied either way."""
    if sources is not None:
        resolve_storage_dtype(sources, sim_dtype, 'sparse_injections entry')
        # O107: a route that reads the payload ITSELF cannot honour a footprint (only
        # build_source_terms can); it refuses here instead of injecting the stations as points.
        # Routes that only time-reverse the payload and then inject through build_source_terms
        # (post-stack migration) pass footprint_ok=True.
        if not footprint_ok and resolve_footprint(sources) is not None:
            raise ValueError("this route reads the source waveform directly and does not honour a "
                             "source footprint (the Acquisition carries footprint/gaussian_sigma); "
                             "only routes that build their injection through build_source_terms do.")
    return np.dtype(read_as if read_as is not None else sim_dtype)


def storage_request_dtype(request, sim_dtype, label, kind):
    """THE one place the reconstruction routes apply the storage-precision rule (O113).

    Before O113 only the forward run's streaming output read a storage request's precision; the
    checkpoint, band and hybrid reconstructions of five engines read the request's components and
    times and IGNORED its dtype in both directions (measured 2026-10-05, evidence_O113_recon_dtype/):
    a float32 engine asked for float64 snapshots ran and returned float32 -- the caller believing
    in digits that were never computed -- and a float64 engine asked for float32 snapshots to save
    memory ran and returned float64. Every reconstruction entry now obtains the precision from here.

    ``kind='snapshot'`` (a WavefieldParams of wavefield_extractions): EXACTLY the forward rule,
    :func:`resolve_storage_dtype` -- None follows the engine, narrower is honoured (the frames are
    converted on the way out, as the forward run does), wider is refused. One request means the
    same thing on the forward run and on a reconstruction (architect ruling O113, policy A).

    ``kind='checkpoint'`` / ``'band'`` (CheckpointParams / BoundaryBandParams): only "follow the
    engine" is implemented. None or the engine's own precision is accepted; anything else --
    narrower included -- is refused. Storing a checkpoint or a band at another precision is not a
    conversion on the way out: the stored state is what the replay marches from, so its rounding
    enters the reconstructed wavefield, and that is a feature with its own gates (not built).
    Accepting such a request silently, as before O113, is the worst of the options.

    Returns the numpy dtype to use (for a snapshot: the dtype the frames are returned in)."""
    sim = np.dtype(sim_dtype)
    if kind == 'snapshot':
        return resolve_storage_dtype(request, sim_dtype, label)
    if kind not in ('checkpoint', 'band'):
        raise ValueError(f"storage_request_dtype: unknown kind {kind!r}")
    req = getattr(request, 'dtype', None)
    if req is None or np.dtype(req) == sim:
        return sim
    req = np.dtype(req)
    what = 'checkpoint store' if kind == 'checkpoint' else 'boundary band store'
    raise ValueError(
        f"{label}: dtype={req.name} differs from the engine's {sim.name} -- refused.\n"
        f"A {what} is always kept at the engine's precision: the stored state is what the "
        f"reconstruction marches from, so storing it at another precision would put that "
        f"rounding into the reconstructed wavefield. Narrower {what}s are not implemented, "
        f"and a wider one would hold digits the march never computed.\n"
        f"TO FIX: omit dtype (or pass dtype=None) to follow the engine, or pass "
        f"dtype={sim.name}.")

def resolve_storage_dtype(wp, sim_dtype, label):
    """The storage dtype of a wavefield/slice request: DEFAULT = the engine's, may be LOWER,
    never HIGHER.

    ``WavefieldParams.dtype`` had been declared since the container was written and read by
    nothing -- the buffers were always allocated at ``sim_dtype`` (found 2026-08-25). A
    parameter that exists and does nothing is worse than one that does not exist: a caller who
    asks for fp32 snapshots of an fp64 run to halve the memory gets fp64 and no warning, and a
    caller who asks for fp64 snapshots of an fp32 run believes they have precision they never
    had. Both are now honoured or refused.

    The rule, and why it is asymmetric: lowering is a legitimate STORAGE choice (the snapshots
    are output, not state -- the march is unaffected), so fp64 engine + fp32 request is allowed
    and casts on the way out. Raising is not a choice at all: an fp32 march cannot be made more
    accurate by widening the container it is copied into, so fp32 engine + fp64 request would
    manufacture digits that were never computed. That is refused loudly rather than silently
    downgraded, because the caller who typed it is relying on the precision.

    ``dtype=None`` (the recommended value) means "follow the engine".
    """
    sim = np.dtype(sim_dtype)
    req = getattr(wp, 'dtype', None)
    if req is None:
        return sim
    req = np.dtype(req)
    if req == sim:
        return sim
    if req.itemsize > sim.itemsize:
        raise ValueError(
            f"{label}: dtype={req.name} is WIDER than the engine's {sim.name} -- refused.\n"
            f"\n"
            f"WHY. Precision is produced by the MARCH, not by the container the numbers are\n"
            f"copied into. A {sim.name} engine computes {sim.name} values; putting them in\n"
            f"{req.name} appends zeros, not information. The extra digits would be fabricated,\n"
            f"and everything downstream would take them at face value -- a dot-product gate\n"
            f"would report a precision the run never had, a Taylor test would chase a floor\n"
            f"that is not there, an optimiser tolerance would be met by noise. Narrowing is a\n"
            f"different thing entirely: it discards digits that DO exist, in exchange for\n"
            f"memory, which is a trade you are entitled to make. Widening trades nothing.\n"
            f"\n"
            f"ACCEPTED COMBINATIONS (engine dtype x requested dtype):\n"
            f"    float64 engine + dtype=None      -> float64   follow the engine (recommended)\n"
            f"    float64 engine + dtype=float64   -> float64   the same, stated explicitly\n"
            f"    float64 engine + dtype=float32   -> float32   narrowing: half the memory\n"
            f"    float32 engine + dtype=None      -> float32   follow the engine (recommended)\n"
            f"    float32 engine + dtype=float32   -> float32   the same, stated explicitly\n"
            f"    float32 engine + dtype=float64   -> REFUSED    <- this call\n"
            f"\n"
            f"TO FIX, pick one:\n"
            f"  * drop the dtype argument (or pass dtype=None): you get {sim.name}, the\n"
            f"    engine's own precision, and the code keeps working if the engine changes;\n"
            f"  * pass dtype={sim.name} if you want it stated rather than inferred;\n"
            f"  * build the engine with dtype='{req.name}' if you genuinely need {req.name}\n"
            f"    results. That is the ONLY way to obtain them, and it costs roughly double\n"
            f"    the field memory and (on consumer GPUs) far more than double the time.")
    if req.kind != sim.kind:
        raise ValueError(
            f"{label}: dtype={req.name} is not a floating-point narrowing of the engine's "
            f"{sim.name}. This parameter selects STORAGE PRECISION only -- the accepted values "
            f"are None (follow the engine), {sim.name}, or a narrower float such as float32. "
            f"An integer or complex dtype is not a precision choice and cannot hold the "
            f"march's output.")
    return req


class _RankLocalSnapshotScope:
    """What :func:`rank_local_memory_storage` yields: ``boxes`` gets one entry per
    :func:`run_and_stream` call that kept a ``storage='memory'`` full-volume stream, a list
    aligned with that call's ``record_wavefield_params`` (None for a disk entry), each a dict
    ``{component: (offsets, local_shape, global_shape)}`` in the field's own active axes."""

    def __init__(self):
        self.boxes = []


_RANK_LOCAL_SCOPES = []


class rank_local_memory_storage:
    """INTERNAL STORAGE vs A GLOBAL SNAPSHOT FOR THE USER (O136).

    Under MPI, ``storage='memory'`` on a public verb would have to hand the caller one global
    array, and no in-RAM stitch exists: :func:`run_and_stream` refuses it, unchanged. A library
    caller that only STORES the wavefield for its own use (a Jacobian builder forming its
    weights) does not need the global array; inside this context, a ``storage='memory'``
    full-volume stream is allowed under MPI and hands back THIS RANK'S BLOCK -- the domain of
    ``f.data`` on this rank, no halo, shape ``(n_times, *local_shape)`` -- and the yielded
    scope records the block's position (``scope.boxes``). Slice streams and spatial strides other
    than 1 stay refused under MPI here too: a strided local block does not line up with the
    global stride. On one rank the context changes nothing but the recording.

    Use ``with rank_local_memory_storage() as scope:`` around the engine call(s); nesting is
    allowed (the innermost scope records)."""

    def __enter__(self):
        sc = _RankLocalSnapshotScope()
        _RANK_LOCAL_SCOPES.append(sc)
        return sc

    def __exit__(self, *exc):
        _RANK_LOCAL_SCOPES.pop()
        return False


def rank_local_scope():
    """The innermost active :class:`rank_local_memory_storage` scope, or None."""
    return _RANK_LOCAL_SCOPES[-1] if _RANK_LOCAL_SCOPES else None


def refuse_global_snapshot_under_mpi(where: str):
    """THE ONE MARKER for every route that hands frames back in ``res.wavefield_extractions``
    (O136). Under MPI a frame is this rank's block; handing it to a USER would look like the
    global field and is refused -- unless the caller is a library builder inside
    :func:`rank_local_memory_storage`, which asked for internal, rank-local storage. Engine verbs
    whose frames do not come through :func:`run_and_stream` (checkpoint replay, revolve, band
    reverse march) call this before their first propagation; the condition is the same on every
    rank, so the refusal is collective. A no-op on one rank."""
    if GLOBAL_SIZE > 1 and rank_local_scope() is None:
        raise ValueError(
            f"{where}: wavefield_extractions under MPI would return each rank's own block, not "
            f"the global field, so they are refused (no in-RAM MPI stitch). Use "
            f"storage='disk_stream' through forward_propagation for a global snapshot, or run "
            f"on one process.")


def record_rank_local_boxes(field_map, components):
    """Record, on the active rank-local scope, where this rank's block of each component sits:
    one ``{comp: (offsets, local_shape, global_shape)}`` entry appended to ``scope.boxes`` (as a
    one-element list, the shape :func:`run_and_stream` uses). Returns the dict; does nothing
    and returns None outside a scope. For verbs whose frames come from ``f.data`` directly."""
    sc = rank_local_scope()
    if sc is None:
        return None
    boxes = {}
    for comp in components:
        _f = field_map[comp]
        _g = tuple(int(v) for v in _f.grid.shape)
        _dec = local_field_decomposition(_f, _g)
        boxes[comp] = ((0,) * len(_g), _g, _g) if _dec is None else (
            tuple(_dec[0]), tuple(_dec[1]), _g)
    sc.boxes.append([boxes])
    return boxes


def run_and_stream(op, grid, devito_grid, field_map, active_dims,
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params, dFD, sim_dtype, receivers,
                    autotune=None, memory_sink=None):
    """
    The shared run-loop epilogue of EVERY solver: execute the compiled Operator,
    stream requested wavefield snapshots to disk (or RAM), perform mid-march slice
    injections, and reassemble MPI pieces.

    2026-07-31 (cut A3): ``record_wavefield_params`` and ``record_wavefield_slices_params``
    each accept None, ONE params object, or a LIST of them -- every entry is an independent
    stream with its own files/times/components/storage. ``source_wavefield_params`` remains
    as the legacy second slot (telegrapher still passes it) and is folded in as one more
    stream. storage='memory' results are handed back per entry on
    ``memory_sink['wavefield_streams']`` / ``['slice_streams']`` (lists aligned with the
    request lists; None for disk entries); the sink may also arrive via
    ``dFD['_memory_sink']`` so executors need no signature change.

    Returns a wall-clock timestamp taken right after execution (before the stitch).
    """
    rank = get_mpi_rank()
    axis_dim_map = {'x': 0, 'y': 1, 'z': 2}
    ad = tuple(active_dims) if active_dims is not None else (0, 1, 2)

    def _as_list(x):
        return [] if x is None else (list(x) if isinstance(x, (list, tuple)) else [x])

    rec_list = _as_list(record_wavefield_params)
    slc_list = _as_list(record_wavefield_slices_params)
    n_rec = len(rec_list)                                   # entries mirrored on the sink
    if source_wavefield_params is not None:
        rec_list = rec_list + [source_wavefield_params]     # legacy 2nd slot = one more stream

    if memory_sink is None:
        memory_sink = dFD.get('_memory_sink')
    any_mem = any(getattr(wp, 'storage', 'disk_stream') == 'memory' for wp in rec_list + slc_list)
    # O136: the refusal is about RETURNING A GLOBAL SNAPSHOT, which stays refused under MPI. A
    # library caller inside rank_local_memory_storage() asks for INTERNAL storage instead and
    # gets its own block back. Every condition below is the same on every rank, so a refusal is
    # raised by all of them together.
    _rl_scope = rank_local_scope()
    if any_mem and GLOBAL_SIZE > 1:
        if _rl_scope is None:
            raise ValueError("storage='memory' is single-rank only (no in-RAM MPI stitch); "
                             "use storage='disk_stream' under MPI.")
        _bad = [k for k, wp in enumerate(slc_list) if getattr(wp, 'storage', '') == 'memory']
        _bad_stride = [k for k, wp in enumerate(rec_list)
                       if getattr(wp, 'storage', '') == 'memory'
                       and any(int(wp.spatial_step_interval[i]) != 1 for i in ad)]
        if _bad or _bad_stride:
            raise ValueError(
                f"rank-local storage='memory' under MPI covers full-volume streams with spatial "
                f"stride 1 only; got memory slice streams {_bad} and strided full-volume streams "
                f"{_bad_stride}. A strided or sliced rank block does not line up with the global "
                f"lattice.")
    if any_mem and memory_sink is None:
        memory_sink = {}   # still collect so nothing is silently dropped
    _apply_kw = {} if autotune is None else {'autotune': autotune}

    # --- Mid-march SLICE INJECTION (dFD['slice_inject_params']): SET saved 2D planes into the
    #     field at their recorded steps DURING the march; the write mirrors slice extraction.
    slice_inject = dFD.get('slice_inject_params')
    inject_events = {}
    inject_frames_data = None
    if slice_inject is not None:
        if not dFD.get('is_forward', True):
            raise ValueError("slice injection is a forward-march capability "
                             "(is_forward=False run cannot consume it).")
        if len(ad) != 3:
            raise ValueError("slice injection requires a strictly 3D active domain "
                             f"(got active_dims={ad}).")
        inject_times = [int(t) for t in slice_inject.time_snapshot_indexes]
        if inject_times != sorted(inject_times):
            raise ValueError("slice_injections time_snapshot_indexes must be ascending.")
        if inject_times and (min(inject_times) < 0 or max(inject_times) > grid.nt - 1):
            raise ValueError(f"slice_injections time indexes must be in [0, {grid.nt - 1}].")
        inject_frames_data = load_wavefield_slice_frames(slice_inject, field_map, sim_dtype)
        inject_events = {t: i for i, t in enumerate(inject_times)}

    # --- FAST PATH: nothing to record or inject -> run the whole time axis in RAM.
    if not rec_list and not slc_list and slice_inject is None:
        mpi_print("Running full simulation in RAM without wavefield recording...")
        # time_m=0 EXPLICITLY (2026-08-10). Devito's default first index is derived from
        # the stencil -- 1 for a 2nd-order-in-time field -- so leaving it out made this path
        # skip step 0 and never inject the source's FIRST sample, while the streaming path
        # below (which always passes time_m=0) injected it. Two ways of running the same
        # forward then disagreed by ~2e-6 in fp64, silently, depending only on whether a
        # snapshot happened to be requested. Same first-sample trap as the acoustic band
        # saver's g=1 bug (fixed 2026-07-31): the record starts at 0. With this the two
        # paths are bit-identical -- pinned by test_forward_paths_agree.
        op.apply(time_m=0, time_M=grid.nt - 1, dt=grid.dt, **_apply_kw)
        return time.time()

    mpi_print("Executing simulation with Memmap (.npy) wavefield streaming...")
    is_forward = dFD.get('is_forward', True)
    mpi_print(f"Simulation direction: {'Forward' if is_forward else 'Backward/Adjoint'}")

    def _validate_time_order(saved_steps, label):
        if len(saved_steps) <= 1:
            return
        ok = (all(saved_steps[i] < saved_steps[i + 1] for i in range(len(saved_steps) - 1))
              if is_forward else
              all(saved_steps[i] > saved_steps[i + 1] for i in range(len(saved_steps) - 1)))
        if not ok:
            order = "ascending" if is_forward else "descending"
            raise ValueError(
                f"For {'forward' if is_forward else 'backward'} simulation, "
                f"{label}.time_snapshot_indexes must be strictly {order} without duplicates."
            )

    # --- Full-volume streams: one record per entry (allocate buffers, write at the entry's
    #     times, stitch or hand back at the end). The N-th stream is just the N-th list item.
    full_streams = []
    _rl_boxes = []
    for si, wp in enumerate(rec_list):
        label = (f"record_wavefield_params[{si}]" if si < n_rec else "source_wavefield_params")
        mem = getattr(wp, 'storage', 'disk_stream') == 'memory'
        stride = tuple(wp.spatial_step_interval[i] for i in ad)
        time_steps = _as_numpy(wp.time_snapshot_indexes).tolist()
        _validate_time_order(time_steps, label)
        if not mem:
            os.makedirs(wp.directory, exist_ok=True)
        np_dtype = resolve_storage_dtype(wp, sim_dtype, label)
        buffers = {}
        for comp in wp.components:
            local_spatial_shape = field_map[comp].data.shape[1:]  # drop the time axis
            saved_spatial_shape = tuple(len(range(0, s, st))
                                        for s, st in zip(local_spatial_shape, stride))
            shp = (len(time_steps), *saved_spatial_shape)
            if mem:
                buffers[comp] = np.zeros(shp, dtype=np_dtype)
            else:
                path = os.path.join(wp.directory, f"{wp.base_filename}_{comp}_rank{rank}.npy")
                buffers[comp] = np.lib.format.open_memmap(
                    path, mode='w+', dtype=np_dtype, shape=shp)
        if mem and _rl_scope is not None:
            st_boxes = {}
            for comp in wp.components:
                _f = field_map[comp]
                _g = tuple(int(v) for v in _f.grid.shape)
                _dec = local_field_decomposition(_f, _g)
                st_boxes[comp] = ((0,) * len(_g), _g, _g) if _dec is None else (
                    tuple(_dec[0]), tuple(_dec[1]), _g)
            _rl_boxes.append(st_boxes)
        else:
            _rl_boxes.append(None)
        full_streams.append({'wp': wp, 'is_source_slot': si >= n_rec, 'mem': mem,
                             'buffers': buffers,
                             'stride_slices': tuple(slice(None, None, st) for st in stride),
                             'time_set': set(time_steps), 'counter': 0})
        mpi_print(f"{'Source-wavefield' if si >= n_rec else 'Full-volume'} "
                  f"{'in-RAM' if mem else 'streaming'}: components {list(wp.components)}, "
                  f"stride {stride}")

    # --- 2D-slice streams: same treatment, buffers keyed (comp, axis, index) per entry ---
    # entries that opted into the chunked device buffer are driven by the chunk path below
    chunk_handles = dFD.get('_slice_chunk_buffers') or []
    chunk_sps = {id(h['sp']) for h in chunk_handles}
    slc_order = [(i, sp) for i, sp in enumerate(slc_list)]        # ORIGINAL request order
    slc_list = [sp for i, sp in slc_order if id(sp) not in chunk_sps]
    slc_index_of = {id(sp): i for i, sp in slc_order}

    slice_streams = []
    if slc_list and len(ad) != 3:
        raise ValueError(
            "record_wavefield_slices_params requires a strictly 3D active domain "
            f"(got active_dims={ad})."
        )
    for si, sp in enumerate(slc_list):
        mem = getattr(sp, 'storage', 'disk_stream') == 'memory'
        time_steps = _as_numpy(sp.time_snapshot_indexes).tolist()
        _slc_label = f"record_wavefield_slices_params[{si}]"
        _validate_time_order(time_steps, _slc_label)
        if not mem:
            os.makedirs(sp.directory, exist_ok=True)
        np_dtype_s = resolve_storage_dtype(sp, sim_dtype, _slc_label)
        buffers = {}
        for comp in sp.components:
            for axis, slice_indices in sp.spatial_slice_indexes.items():
                axis_dim = axis_dim_map[axis]
                remaining_dims = [d for d in range(3) if d != axis_dim]
                saved_2d_shape = tuple(
                    len(range(0, field_map[comp].data.shape[1 + d], sp.spatial_step_interval[d]))
                    for d in remaining_dims)
                for s_idx in slice_indices:
                    shp = (len(time_steps), *saved_2d_shape)
                    if mem:
                        buffers[(comp, axis, s_idx)] = np.zeros(shp, dtype=np_dtype_s)
                    else:
                        path = os.path.join(sp.directory,
                                            f"{sp.base_filename}_{comp}_{axis}{s_idx}_rank{rank}.npy")
                        buffers[(comp, axis, s_idx)] = np.lib.format.open_memmap(
                            path, mode='w+', dtype=np_dtype_s, shape=shp)
        slice_streams.append({'sp': sp, 'mem': mem, 'buffers': buffers,
                              'time_set': set(time_steps), 'counter': 0,
                              'req_index': slc_index_of[id(sp)]})

    # --- chunked slice streams: same output containers as the per-step path (identical .npy
    #     layout / filenames / memory semantics), fed one BLOCK at a time from the device buffer.
    chunk_streams = []
    for h in chunk_handles:
        sp = h['sp']
        mem = getattr(sp, 'storage', 'disk_stream') == 'memory'
        time_steps = _as_numpy(sp.time_snapshot_indexes).tolist()
        _slc_label = f"record_wavefield_slices_params[{h['stream_index']}]"
        _validate_time_order(time_steps, _slc_label)
        if not mem:
            os.makedirs(sp.directory, exist_ok=True)
        np_dtype_s = resolve_storage_dtype(sp, sim_dtype, _slc_label)
        buffers, writers = {}, {}
        for (comp, axis, s_idx), _buf in h['buffers'].items():
            a = axis_dim_map[axis]
            rem = [d for d in range(3) if d != a]
            saved_2d = tuple(len(range(0, field_map[comp].data.shape[1 + d],
                                       sp.spatial_step_interval[d])) for d in rem)
            shp = (len(time_steps), *saved_2d)
            if mem:
                buffers[(comp, axis, s_idx)] = np.zeros(shp, dtype=np_dtype_s)
            else:
                path = os.path.join(sp.directory,
                                    f"{sp.base_filename}_{comp}_{axis}{s_idx}_rank{rank}.npy")
                mm = np.lib.format.open_memmap(path, mode='w+', dtype=np_dtype_s, shape=shp)
                buffers[(comp, axis, s_idx)] = mm
                writers[(comp, axis, s_idx)] = AsyncChunkWriter(
                    mm, max_pending=int(getattr(sp, 'max_pending', 2) or 2))
        chunk_streams.append({'sp': sp, 'h': h, 'mem': mem, 'buffers': buffers,
                              'writers': writers, 'times': time_steps,
                              'time_set': set(time_steps), 'n_chunk': h['n_chunk'],
                              'counter': 0, 'last_pull': 0})
        mpi_print(f"2D-slice CHUNKED {'in-RAM' if mem else 'streaming'} (n_chunk={h['n_chunk']}): "
                  f"components {list(sp.components)}")

    def _harvest(st, upto):
        """Pull the device buffer ONCE and write every requested level in (last_pull, upto]."""
        lvls = [L for L in st['times'] if st['last_pull'] < L <= upto]
        st['last_pull'] = upto
        if not lvls:
            return
        sp = st['sp']
        for key, buf in st['h']['buffers'].items():
            comp, axis, s_idx = key
            a = axis_dim_map[axis]
            rem = [d for d in range(3) if d != a]
            sub = tuple(slice(None, None, sp.spatial_step_interval[d]) for d in rem)
            dev = np.asarray(buf.data)                       # ONE device->host pull per block
            rows = np.stack([dev[(L - 1) % st['n_chunk']][sub] for L in lvls]).astype(
                np.dtype(sim_dtype), copy=False)
            c0 = st['counter_of'][key]
            if st['mem']:
                st['buffers'][key][c0:c0 + len(lvls)] = rows
            else:
                st['writers'][key].submit(c0, c0 + len(lvls), rows.copy())
            st['counter_of'][key] = c0 + len(lvls)

    for st in chunk_streams:
        st['counter_of'] = {k: 0 for k in st['h']['buffers']}
        if 0 in st['time_set']:                              # level 0 is never produced by a step
            sp = st['sp']
            for key in st['h']['buffers']:
                comp, axis, s_idx = key
                a = axis_dim_map[axis]
                rem = [d for d in range(3) if d != a]
                idx = [slice(None, None, sp.spatial_step_interval[d]) for d in range(3)]
                idx[a] = s_idx
                cur = field_map[comp].data[0]
                st['buffers'][key][0] = np.asarray(cur[tuple(idx)])
                st['counter_of'][key] = 1
            st['last_pull'] = 0

    # --- Unified time loop over every requested stop (extraction times + injection times) ---
    stream_times = set()
    for st in full_streams:
        stream_times |= st['time_set']
    for st in slice_streams:
        stream_times |= st['time_set']
    for st in chunk_streams:                     # stop ONLY at block boundaries: the device
        last = max(st['times']) if st['times'] else 0        # buffer must be pulled before reuse,
        stream_times |= {min(k, last) for k in                # and requested levels inside a block
                         range(st['n_chunk'], last + st['n_chunk'], st['n_chunk'])}
    all_target_times = sorted(stream_times | set(inject_events), reverse=not is_forward)
    current_time = 0
    iterator = tqdm(all_target_times, desc="Simulating & Streaming Wavefield") if rank == 0 else all_target_times
    for loop_idx, target_time in enumerate(iterator):
        if target_time > current_time:
            op.apply(time_m=current_time, time_M=target_time - 1, dt=grid.dt, **_apply_kw)
            current_time = target_time

        if target_time in inject_events:
            fi = inject_events[target_time]
            for comp in slice_inject.components:
                f = field_map[comp]
                buf = f.data.shape[0]
                for axis, slice_indices in slice_inject.spatial_slice_indexes.items():
                    for s_idx in slice_indices:
                        idx = [slice(None, None, int(st_))
                               for st_ in slice_inject.spatial_step_interval]
                        idx[axis_dim_map[axis]] = s_idx
                        f.data[target_time % buf][tuple(idx)] = np.asarray(
                            inject_frames_data[(comp, axis, s_idx)][fi], dtype=sim_dtype)

        for st in full_streams:
            if target_time in st['time_set']:
                for comp in st['wp'].components:
                    f = field_map[comp]
                    cur = f.data[target_time % f.data.shape[0]]
                    st['buffers'][comp][st['counter']] = cur[st['stride_slices']]
                st['counter'] += 1

        for st in slice_streams:
            if target_time in st['time_set']:
                sp = st['sp']
                for comp in sp.components:
                    f = field_map[comp]
                    cur = f.data[target_time % f.data.shape[0]]
                    for axis, slice_indices in sp.spatial_slice_indexes.items():
                        for s_idx in slice_indices:
                            idx = [slice(None, None, st_) for st_ in sp.spatial_step_interval]
                            idx[axis_dim_map[axis]] = s_idx
                            st['buffers'][(comp, axis, s_idx)][st['counter']] = cur[tuple(idx)]
                st['counter'] += 1

        for st in chunk_streams:                 # one pull per block, off the per-step path
            if target_time - st['last_pull'] >= st['n_chunk'] or target_time >= max(st['times']):
                _harvest(st, target_time)

        flush_interval = dFD.get('periodic_flush_interval', 0)
        if flush_interval and loop_idx > 0 and loop_idx % flush_interval == 0:
            for st in full_streams + slice_streams:
                if not st['mem']:
                    for buf in st['buffers'].values():
                        buf.flush()

    for st in chunk_streams:                     # everything still pending BEFORE the tail march
        _harvest(st, current_time)
        for w in st['writers'].values():
            w.drain()
        if not st['mem']:
            for b in st['buffers'].values():
                b.flush()

    # Finish remaining steps so receiver traces -- and any on-the-fly DFT accumulators, which
    # live in the SAME operator and accumulate per applied step -- cover the full time axis.
    # Until 2026-08-13 this ran only for receivers: combining frequency_wavefield_extractions
    # with an early snapshot truncated U(x,f) at the snapshot time and returned it anyway
    # (measured rel diff 1.0), and even a snapshot at nt-1 lost the final step (1e-3). Gated by
    # test_frequency_extraction.py::test_dft_is_unchanged_by_a_snapshot_request.
    # `< grid.nt`, not `< grid.nt - 1`: the streaming loop applies only up to target-1 for a
    # snapshot at `target`, so after a snapshot at nt-1 the march has run [0, nt-2] and ONE step
    # remains. The old bound skipped it, so a receiver trace or DFT combined with a final-frame
    # snapshot silently lost its last sample (measured on the DFT: 1e-3 at nt=240).
    if current_time < grid.nt and (receivers is not None or dFD.get('_dft_active')):
        mpi_print(f"Finishing simulation from step {current_time} to {grid.nt - 1} "
                  "to complete receiver recordings/DFT accumulation...")
        op.apply(time_m=current_time, time_M=grid.nt - 1, dt=grid.dt, **_apply_kw)

    for st in full_streams + slice_streams:
        if not st['mem']:
            for buf in st['buffers'].values():
                buf.flush()

    t_exec = time.time()

    if _rl_scope is not None and any(b is not None for b in _rl_boxes):
        _rl_scope.boxes.append(_rl_boxes[:n_rec])

    # --- storage='memory': per-entry hand-back, mirroring the request lists ---
    if memory_sink is not None:
        memory_sink['wavefield_streams'] = [
            (dict(st['buffers']) if st['mem'] else None)
            for st in full_streams if not st['is_source_slot']]
        _slice_all = sorted(
            [(st['h']['stream_index'], st) for st in chunk_streams]
            + [(st['req_index'], st) for st in slice_streams], key=lambda kv: kv[0])
        memory_sink['slice_streams'] = [
            (dict(st['buffers']) if st['mem'] else None) for _i, st in _slice_all]
        for st in full_streams:                     # legacy key for the old source slot
            if st['is_source_slot'] and st['mem']:
                memory_sink['source'] = dict(st['buffers'])

    # --- Stitch per-rank files into global arrays (rank 0 only) ---
    if GLOBAL_SIZE > 1 and _comm is not None:
        _comm.Barrier()

    if rank == 0:
        mpi_print("Assembling final wavefield files...")
        decomp_topology = tuple(devito_grid.distributor.topology) if GLOBAL_SIZE > 1 else None

        for st in full_streams:
            if st['mem']:
                continue
            wp = st['wp']
            tag = ' source wavefield' if st['is_source_slot'] else ''
            for comp in wp.components:
                global_path = os.path.join(wp.directory, f"{wp.base_filename}_{comp}.npy")
                rank0_file = os.path.join(wp.directory, f"{wp.base_filename}_{comp}_rank0.npy")
                if GLOBAL_SIZE == 1:
                    os.rename(rank0_file, global_path)
                else:
                    mpi_stitch_wavefield(wp.directory, wp.base_filename, comp,
                                     num_ranks=GLOBAL_SIZE, decomp_topology=decomp_topology,
                                     output_path=global_path)
                    for r in range(GLOBAL_SIZE):
                        rf = os.path.join(wp.directory, f"{wp.base_filename}_{comp}_rank{r}.npy")
                        if os.path.exists(rf):
                            os.remove(rf)
                mpi_print(f"  Saved{tag}: {global_path}")

        for st in slice_streams + chunk_streams:
            if st['mem']:
                continue
            sp = st['sp']
            for comp in sp.components:
                for axis, slice_indices in sp.spatial_slice_indexes.items():
                    for s_idx in slice_indices:
                        global_path = os.path.join(sp.directory,
                                                   f"{sp.base_filename}_{comp}_{axis}{s_idx}.npy")
                        rank0_file = os.path.join(sp.directory,
                                                  f"{sp.base_filename}_{comp}_{axis}{s_idx}_rank0.npy")
                        if GLOBAL_SIZE == 1:
                            os.rename(rank0_file, global_path)
                        else:
                            mpi_stitch_wavefield(sp.directory, sp.base_filename, comp,
                                             num_ranks=GLOBAL_SIZE, decomp_topology=decomp_topology,
                                             output_path=global_path, axis=axis, s_idx=s_idx)
                            for r in range(GLOBAL_SIZE):
                                rf = os.path.join(sp.directory,
                                                  f"{sp.base_filename}_{comp}_{axis}{s_idx}_rank{r}.npy")
                                if os.path.exists(rf):
                                    os.remove(rf)
                        mpi_print(f"  Saved: {global_path}")

    if GLOBAL_SIZE > 1 and _comm is not None:
        _comm.Barrier()

    return t_exec


def apply_source_geometry(dFD, sources, engine='', geometries=('point', 'line'), gaussian=True):
    """Translate a SELF-DESCRIBING source Acquisition (geometry / line_axis / footprint, or the
    gaussian_sigma alias) into the executors' dFD injection keys (source_type / line_axis /
    source_footprint / source_gaussian_sigma). ``gaussian`` says whether the calling ROUTE builds
    its sources through build_source_terms (and so honours a footprint); a route that reads the
    waveform itself passes False and a footprint dies LOUDLY here instead of being injected as a
    point (O107; the 2026-08-13 audit lock, now per route instead of per engine).

    Mapping (user rulings 2026-10-04): a footprint -- including gaussian_sigma=s -- becomes the
    projection footprint, source_type 'footprint' ('line_footprint' with geometry='line'), default
    interpolation 'kaiser'; Footprint(method='dense') is the explicit pre-O107 whole-grid Gaussian,
    source_type 'dense_gaussian' (point geometry, one wavelet)."""
    if sources is None:
        return
    if getattr(sources, 'mode', None) == 'set':
        raise ValueError(f"{engine or 'this engine'}: sparse mode='set' (FDTD hard source -- the "
                         "waveform OVERWRITES the field at the points) is not implemented; "
                         "sparse injection is additive (mode='add'/None, a soft source).")
    geom = getattr(sources, 'geometry', 'point')
    fp = resolve_footprint(sources)
    if geom not in geometries:
        raise ValueError(f"{engine or 'this engine'} supports source geometry {tuple(geometries)}, "
                         f"got {geom!r}.")
    if fp is not None and not gaussian:
        raise ValueError(f"{engine or 'this engine'} does not support a source footprint on this route "
                         f"(the source Acquisition carries footprint/gaussian_sigma); this route reads the "
                         f"waveform itself instead of building the injection through build_source_terms.")
    if geom == 'line':
        dFD['source_type'] = 'line'
        dFD['line_axis'] = getattr(sources, 'line_axis', 'y')
    if fp is None:
        return
    if fp.method == 'dense':
        if geom != 'point':
            raise ValueError("Footprint(method='dense') is a point-geometry option.")
        sz = fp.size
        dFD['source_gaussian_sigma'] = float(sz) if np.isscalar(sz) else list(sz)
        dFD['source_type'] = 'dense_gaussian'
        return
    dFD['source_footprint'] = fp
    dFD['source_type'] = 'line_footprint' if geom == 'line' else 'footprint'


#############################################################################
# CHUNKED + ASYNC slice extraction (2026-08-02)
#############################################################################
# The per-step slice path stops the time loop at every requested step and copies the plane
# host-side -- fine for a handful of frames, but a migration movie (a frame per step) pays one
# kernel launch + one device->host sync per step. This is the boundary-band recipe applied to
# slices: a DEVICE-RESIDENT (n_chunk, plane) buffer is filled by a Devito Eq every step (so the
# time loop never stops), pulled ONCE per n_chunk steps and handed to the same AsyncChunkWriter
# background thread that the band saver uses.
#
# The buffer is indexed by ABSOLUTE time modulo n_chunk -- a custom Dimension written through
# ``buf.indexed[time % n_chunk, ...]``. That is what lets the march keep its absolute time
# ranges: no per-chunk restart, hence no state carrying (the band saver can restart because it
# owns every stateful field; run_and_stream is generic and does not). Verified constructions:
#   Function(dimensions=(cd, a, b)) + indexed[time % n]  -> correct across chunks   [USED]
#   TimeFunction(save=Buffer(n))                          -> Devito rejects time_M >= n
#   ModuloDimension(...)                                  -> not user-constructible here
#
# Level mapping (pinned by the bit-identity gate): after applying absolute steps [n0, n1], row
# (L-1) % n_chunk holds LEVEL L for every L in [n0+1, n1+1]. Level 0 is the initial state and is
# read host-side before the march, exactly as the band saver submits its row 0 separately.
#
# The buffer is allocated at FULL plane resolution; ``spatial_step_interval`` is applied host-side
# when the rows are written, so a strided request costs device memory but stays bit-identical.

def build_slice_chunk_buffers(dFD, slices_params, field_map, devito_grid, active_dims, sim_dtype):
    """Build the device buffers + save Eqs for every slice entry that carries ``n_chunk``.

    Returns the Eqs to append to the engine's Operator (empty list when no entry opted in, so
    the default n_chunk=None path is byte-for-byte the old per-step behaviour). The handles are
    stashed in ``dFD['_slice_chunk_buffers']`` so run_and_stream needs no signature change.
    """
    entries = ([] if slices_params is None else
               (list(slices_params) if isinstance(slices_params, (list, tuple)) else [slices_params]))
    chunked = [(i, sp) for i, sp in enumerate(entries) if getattr(sp, 'n_chunk', None)]
    if not chunked:
        dFD.pop('_slice_chunk_buffers', None)
        return []
    if GLOBAL_SIZE > 1:
        raise ValueError("chunked slice extraction (n_chunk) is single-rank only today; "
                         "drop n_chunk to fall back to the per-step path under MPI.")
    ad = tuple(active_dims) if active_dims is not None else (0, 1, 2)
    if len(ad) != 3:
        raise ValueError("slice extraction requires a strictly 3D active domain "
                         f"(got active_dims={ad}).")
    axis_dim_map = {'x': 0, 'y': 1, 'z': 2}
    time = devito_grid.time_dim
    dims = devito_grid.dimensions
    eqs, handles = [], []
    for si, sp in chunked:
        n_chunk = int(sp.n_chunk)
        if n_chunk < 1:
            raise ValueError(f"slice n_chunk must be >= 1, got {n_chunk}.")
        bufs = {}
        for comp in sp.components:
            if comp not in field_map:
                raise ValueError(f"slice component {comp!r} not in field_map {sorted(field_map)}.")
            f = field_map[comp]
            for axis, slice_indices in sp.spatial_slice_indexes.items():
                a = axis_dim_map[axis]
                plane_dims = tuple(d for k, d in enumerate(dims) if k != a)
                plane_shape = tuple(int(devito_grid.shape[k]) for k in range(3) if k != a)
                for s_idx in slice_indices:
                    nm = f"slcbuf{si}_{comp}_{axis}{int(s_idx)}"
                    cd = Dimension(name=f"{nm}_c")
                    buf = Function(name=nm, dimensions=(cd,) + plane_dims,
                                   shape=(n_chunk,) + plane_shape, grid=devito_grid,
                                   dtype=sim_dtype)
                    eqs.append(Eq(buf.indexed[(time % n_chunk,) + plane_dims],
                                  f.forward.subs({dims[a]: int(s_idx)})))
                    bufs[(comp, axis, s_idx)] = buf
        handles.append({'sp': sp, 'stream_index': si, 'n_chunk': n_chunk, 'buffers': bufs})
    dFD['_slice_chunk_buffers'] = handles
    return eqs


#############################################################################
# Injection/extraction channels (the 2026-07-30 symmetric fwd/adj API)
#############################################################################
# Every way data enters or leaves a marching simulation falls into one of four
# dual families, each carried by ONE container class used in BOTH directions:
#   sparse    (points x every step)        Acquisition            inject + extract
#   wavefield (full field x chosen steps)  Wavefield_Params       inject + extract
#   slice     (2D plane x chosen steps)    Wavefield_slices_Params inject + extract
#   boundary  (thin shell x every step)    BoundaryBandParams     extract (fwd) / inject (adj)
# fwd()/adj() expose these as LIST-valued channel parameters (sparse_injections=,
# wavefield_extractions=, ...). The helpers below are the shared facade plumbing:
# normalize a channel, merge N sparse entries into the single Acquisition the
# executors take today, and split the merged result back per entry.

def normalize_channel(entries, name, max_entries=None):
    """A channel value must be None (off) or a list/tuple of container entries.
    Returns a plain list. A bare container is rejected LOUDLY -- channels are lists
    by contract ([acq], not acq) so that "several parallel entries" is never a
    special case. ``max_entries`` states an engine's current mechanical limit.

    EXTRACTION channels (name ends in '_extractions') additionally reject entries that
    carry an injection ``mode`` -- extraction never modifies the field, so a set mode on
    an extraction entry is a caller mix-up that must not pass silently."""
    if entries is None:
        return []
    if not isinstance(entries, (list, tuple)):
        raise TypeError(f"{name}= takes a LIST of entries (e.g. {name}=[obj]), got "
                        f"{type(entries).__name__}. Channels are lists so several parallel "
                        "entries are first-class.")
    entries = list(entries)
    if any(e is None for e in entries):
        raise ValueError(f"{name}= entries must not be None.")
    if max_entries is not None and len(entries) > max_entries:
        raise ValueError(f"{name}= supports at most {max_entries} entr"
                         f"{'y' if max_entries == 1 else 'ies'} per run today, got {len(entries)}.")
    if name.endswith('_extractions'):
        for e in entries:
            if getattr(e, 'mode', None) is not None:
                raise ValueError(f"{name}=: entry carries mode={getattr(e, 'mode')!r}, but mode "
                                 "is an INJECTION property -- extraction never modifies the "
                                 "field. Leave mode=None on extraction entries.")
    return entries


#: component names of an ORIENTED force source / velocity receiver (O107 B1; user ruling 2026-10-05):
#: 'f_normal' = force along the element normal, 'v_normal' = n . v at the element.
ORIENTED_FORCE, ORIENTED_VELOCITY = 'f_normal', 'v_normal'


def _element_normals(e, comp, active_dims):
    """(npt, 3): each element's normal (its push / reading direction), from angles or vectors."""
    fp = resolve_footprint(e)
    if fp is None or not getattr(fp, 'oriented', False):
        raise ValueError(f"component {comp!r} is the force / velocity along the element normal and needs a "
                         f"footprint with an orientation (tilt_deg ... or normal=; the push direction).")
    if fp.tilt_deg is not None and active_dims is None:
        raise ValueError(f"component {comp!r} with angle-given orientation: this engine does not pass its "
                         f"active axes to the merge; it has no oriented force channel.")
    npt = int(np.asarray(e.locations).shape[0])
    return footprint_frames(fp, npt, active_dims if active_dims is not None else (0, 1, 2))[0]


class _PlanEntry(tuple):
    """A merge-plan entry (comps, lo, hi) that also carries the element normals of a 'v_normal' receiver."""
    normals = None


def expand_oriented_components(e, name, active_dims=None):
    """An entry carrying 'f_normal' (sources) or 'v_normal' (receivers) as the ordinary per-axis components
    (O107 B1, architect 10.1): 'f_normal' with waveform w becomes f_c = n_c w for every axis with
    n_c != 0, each injected on its own staggered nodes through the engine's ordinary force path (so
    the acoustic_vd per-cell buoyancy carrier and the free-surface adjoint mask apply unchanged);
    'v_normal' becomes the velocity components it is read from (combined after the run by
    split_sparse_outputs). Entries without them are returned untouched (same object)."""
    keys = list(e.waveforms.keys())
    if ORIENTED_FORCE not in keys and ORIENTED_VELOCITY not in keys:
        return e
    out = copy.deepcopy(e)
    wf = dict(out.waveforms)
    for comp, prefix in ((ORIENTED_FORCE, 'f'), (ORIENTED_VELOCITY, 'v')):
        if comp not in wf:
            continue
        n = _element_normals(e, comp, active_dims)               # (npt, 3), one per element
        w = wf.pop(comp)
        for k, ax in enumerate('xyz'):
            if not np.any(n[:, k] != 0.0):
                continue
            c = prefix + ax
            if c in wf:
                raise ValueError(f"{name}=: an entry may give {comp!r} or {c!r}, not both.")
            if comp == ORIENTED_VELOCITY:
                wf[c] = np.zeros_like(np.asarray(w))
            elif isinstance(w, SharedWaveform):
                wf[c] = SharedWaveform(wavelet=w.wavelet, amplitudes=w.amplitude_array() * n[:, k])
            else:
                wa = np.asarray(w)
                wf[c] = wa * n[:, k].astype(wa.dtype)[None, :]
        if comp == ORIENTED_VELOCITY:
            out._oriented_normals = n
    out.waveforms = wf
    return out


def refuse_stations_outside_the_grid(acq, grid, what='sparse entry'):
    """Refuse a station that lies outside the grid the engine places it on (O122 package 1).

    Called by every engine's ``_padded_acq`` on the stations AFTER they were moved into the placement frame
    (``common.forward_utils.to_placement_frame``: the model origin taken off, the absorbing layer added),
    i.e. in the frame the engine actually places them in: the padded grid's first node sits at
    coordinate 0 and its last node at (n - 1) * spacing on each active axis. ``grid`` is the PADDED grid;
    its ``origin`` (the absolute position of that first node) is used only to report the station and the
    grid in absolute coordinates, the frame the caller wrote them in (GRID_ORIGIN_ABSOLUTE).
    A station outside that interval is not an error Devito reports -- the sparse loop simply never
    touches the field, and the run returns an all-zero trace with no warning (O120, measured on
    acoustic with origin -40 dx and a station at physical -30 dx, at a time when the origin was not
    taken off: that station was placed 10 cells before the grid. Since GRID_ORIGIN_ABSOLUTE it is
    placed on node 10 of the model and records normally). A station ON the last
    node is inside; the tolerance is 1e-9 of a cell, to absorb round-off in the padding arithmetic.
    Invariant (single-cell) axes are not checked: their coordinate is projected away. The message keeps
    the wording of the acoustic_vd / elastic input validation ("locations exceed the physical grid"),
    which checks the same frame later in those two engines: one refusal, one wording, in every engine."""
    if acq is None:
        return
    locs = np.asarray(acq.locations, dtype=np.float64)
    for k, (n, h) in enumerate(zip(grid.shape, grid.spacing)):
        if int(n) <= 1:
            continue
        lo, hi = 0.0, (int(n) - 1) * float(h)
        tol = 1e-9 * float(h)
        bad = np.nonzero((locs[:, k] < lo - tol) | (locs[:, k] > hi + tol))[0]
        if bad.size:
            i = int(bad[0])
            # GRID_ORIGIN_ABSOLUTE (user ruling 2026-10-20): the caller gave ABSOLUTE coordinates, so the
            # message also states the station and the grid in that frame. The padded grid's origin is the
            # absolute position of its first node (Grid.pad_pml), so absolute = frame + origin. The test
            # itself is unchanged: it is made in the placement frame, where the grid is [0, (n-1) h].
            o = float(grid.origin[k])
            raise ValueError(
                f"{what} (components {sorted(acq.waveforms)}): station {i} lies outside the grid on axis "
                f"{'xyz'[k]} -- absolute coordinate {locs[i, k] + o:.6g} m, while the grid (including any "
                f"absorbing layer) spans [{lo + o:.6g}, {hi + o:.6g}] m in absolute coordinates (coordinates are "
                f"absolute: node i of your grid is at origin + i * spacing); in the engine's placement frame "
                f"(padded grid, first node at 0) that is {locs[i, k]:.6g} m against [{lo:.6g}, {hi:.6g}] m; "
                f"{bad.size} station(s) outside -- the locations exceed the physical grid. A station off the "
                f"grid would record / inject nothing, silently.")


def merge_sparse_entries(entries, name, active_dims=None):
    """Merge N sparse entries (self-describing Acquisitions) into the ONE Acquisition the
    executors take, plus a split plan [(comps, col_lo, col_hi), ...] for the results.

    len==1 passes the entry through UNTOUCHED (bit-identical to the pre-channel API).
    Merging concatenates locations; each component's waveforms get the entry's columns
    where present and zeros elsewhere (a zero injection / discarded recording is a no-op).
    All entries must share dt/nt and -- because the geometry keys are per-run -- the same
    (geometry, line_axis, gaussian_sigma). Mixed geometries in one run are a future,
    executor-level capability and die loudly here."""
    if not entries:
        return None, None
    entries = [expand_oriented_components(e, name, active_dims) for e in entries]   # O107 B1: 'f_normal' / 'v_normal'
    plan = []
    lo = 0
    for e in entries:
        n = int(np.asarray(e.locations).shape[0])
        pe = _PlanEntry((tuple(e.waveforms.keys()), lo, lo + n))
        pe.normals = getattr(e, '_oriented_normals', None)
        plan.append(pe)
        lo += n
    if len(entries) == 1:
        return entries[0], plan
    # O107 B1: entries may be merged when, component by component, EVERY entry carries a
    # SharedWaveform with the bitwise-same wavelet (a supershot of oriented elements: one pulse,
    # per-element amplitudes) -- the merge concatenates the amplitudes and stays nt + points.
    # Anything else that mixes in a SharedWaveform still refuses (it would have to expand).
    shared_comps = {c for e in entries for c, w in e.waveforms.items() if isinstance(w, SharedWaveform)}
    for c in shared_comps:
        ws = [e.waveforms.get(c) for e in entries]
        if not (all(isinstance(w, SharedWaveform) for w in ws)
                and all(np.array_equal(np.asarray(w.wavelet), np.asarray(ws[0].wavelet))
                        and np.asarray(w.wavelet).dtype == np.asarray(ws[0].wavelet).dtype for w in ws)):
            raise TypeError(
                f"{name}=: merging several entries when one carries a SharedWaveform is supported only "
                f"when every entry gives that component as a SharedWaveform with the same wavelet "
                f"(the merge would otherwise expand it back to an (nt, num_points) array, which is "
                f"what SharedWaveform exists to avoid). Run that entry on its own, or pass "
                f"SharedWaveform.expand().")
    e0 = entries[0]
    for e in entries[1:]:
        if not (np.isclose(e.dt, e0.dt) and e.nt == e0.nt):
            raise ValueError(f"{name}=: all entries must share dt and nt.")
        if (getattr(e, 'geometry', 'point'), getattr(e, 'line_axis', 'y'),
                getattr(e, 'mode', None)) != \
           (getattr(e0, 'geometry', 'point'), getattr(e0, 'line_axis', 'y'),
                getattr(e0, 'mode', None)):
            raise ValueError(f"{name}=: entries with DIFFERENT geometry/line_axis/mode in one run "
                             "are not supported yet; split the runs.")
    # O107 (spec v2): entries may carry DIFFERENT footprints (bottom elements along x, side-wall
    # elements along z, plain points) -- each keeps its own, as per-station groups.
    fps = [resolve_footprint(e) for e in entries]
    mixed_fp = any(f != fps[0] for f in fps[1:])
    if mixed_fp:
        if getattr(e0, 'geometry', 'point') != 'point':
            raise ValueError(f"{name}=: entries with different footprints must be point geometry.")
        if any(f is not None and (f.method == 'dense' or (np.isscalar(f.size) and f.kind != 'point'
                                                          and not f.oriented and f.kind != 'disc'))
               for f in fps):
            raise ValueError(f"{name}=: entries with different footprints must each give a per-axis "
                             f"projection footprint (no method='dense', no scalar gaussian_sigma: its "
                             f"lattice rule is defined on one station set).")
    locations = np.concatenate([np.asarray(e.locations, np.float64) for e in entries], axis=0)
    total = locations.shape[0]
    nt = e0.nt
    comps = []                                   # union, first-seen order
    for e in entries:
        comps += [c for c in e.waveforms.keys() if c not in comps]
    dtype = next((w.dtype for w in e0.waveforms.values() if not isinstance(w, SharedWaveform)), None)
    waveforms = {}
    for c in comps:
        if c in shared_comps:
            ws = [e.waveforms[c] for e in entries]
            waveforms[c] = SharedWaveform(wavelet=ws[0].wavelet,
                                          amplitudes=np.concatenate([w.amplitude_array() for w in ws]))
            continue
        w = np.zeros((nt, total), dtype=dtype)
        for e, (_, clo, chi) in zip(entries, plan):
            if c in e.waveforms:
                w[:, clo:chi] = np.asarray(e.waveforms[c])
        waveforms[c] = w
    merged = copy.deepcopy(e0)
    merged.locations = locations
    merged.waveforms = waveforms
    if mixed_fp:
        merged.gaussian_sigma = None
        merged.footprint = FootprintGroups([(lo_, hi_, f) for (_, lo_, hi_), f in zip(plan, fps)])
    # O133 (user ruling 2026-10-07): each component's point source carries ONLY the points of the
    # entries that have that component. The merged table keeps its full width (the extraction side
    # and the split plan read it); build_source_terms slices by these columns. Before: every
    # component's source held all N points with zero traces where an entry lacked it, which
    # stacked the explicit instruments' lattices 17-deep on the same nodes (27216 points for 4248
    # distinct ones, k = 84) and made their operators ~25x slower to build.
    merged._component_columns = {
        c: np.concatenate([np.arange(clo, chi) for e, (_, clo, chi) in zip(entries, plan) if c in e.waveforms])
        for c in comps}
    return merged, plan


def split_sparse_outputs(merged_out, entries, plan):
    """Give each input entry its own result Acquisition: a deep copy of the entry (so
    coordinates stay in USER space) with its waveforms columns cut from the merged run."""
    if merged_out is None:
        return None
    oriented = [ORIENTED_VELOCITY in e.waveforms for e in entries]
    if len(entries) == 1 and not oriented[0]:
        return [merged_out]
    outs = []
    for e, (comps, lo, hi), ori in zip(entries, plan, oriented):
        o = copy.deepcopy(e)
        o.waveforms = {c: np.asarray(merged_out.waveforms[c])[:, lo:hi] for c in comps}
        if ori:
            # O107 B1: n . v per element, summed in the fixed order x, y, z
            n = next(pe.normals for ee, pe in zip(entries, plan) if ee is e)
            parts = [(n[:, k][None, :], o.waveforms.pop('v' + ax)) for k, ax in enumerate('xyz')
                     if np.any(n[:, k] != 0.0)]
            acc = parts[0][0] * parts[0][1]
            for nk, v in parts[1:]:
                acc = acc + nk * v
            o.waveforms[ORIENTED_VELOCITY] = acc
        outs.append(o)
    return outs


def resolve_wavefield_injections(entries, engine=''):
    """Validate a fwd wavefield_injections channel. The only entry species with a consuming
    verb today is PlaneWaveInjection (the analytic t=0 state pre-load). Recorded-frame
    entries (WavefieldParams) lost their consumer when the exploding-
    reflector verb was removed (2026-07-31) and die loudly until a verb returns for them;
    mode='add' (distributed/Born virtual source) likewise. Returns the entry or None."""
    from GeoHawk.containers import PlaneWaveInjection, WavefieldParams
    plane = None
    for e in entries:
        if isinstance(e, PlaneWaveInjection):
            if plane is not None:
                raise ValueError("wavefield_injections=: at most one PlaneWaveInjection entry.")
            plane = e
        elif isinstance(e, WavefieldParams):
            raise ValueError(f"{engine or 'this engine'}: recorded-frame wavefield injection has "
                             "no consuming verb today (the exploding-reflector verb was removed).")
        else:
            raise TypeError(f"wavefield_injections= entries must be PlaneWaveInjection, "
                            f"got {type(e).__name__}.")
    return plane


def resolve_slice_injections(entries, engine='', allowed=False):
    """Validate a fwd slice_injections channel (entries are
    WavefieldSliceParams; SET semantics, the plane twin of frame injection).
    ``allowed`` states whether the engine's current fwd_type implements it. Returns the single
    entry or None."""
    from GeoHawk.containers import WavefieldSliceParams
    if not entries:
        return None
    e = entries[0]
    if not isinstance(e, WavefieldSliceParams):
        raise TypeError(f"slice_injections= entries must be WavefieldSliceParams, "
                        f"got {type(e).__name__}.")
    if getattr(e, 'mode', None) == 'add':
        raise ValueError("slice_injections=: mode='add' (additive plane source) is not "
                         "implemented; slice injection is a state write (mode='set'/None).")
    if not allowed:
        raise ValueError(f"{engine or 'this engine'}: slice injection is not supported on "
                         "this path.")
    return e


#############################################################################
# Wavefield INJECTION (the write-side mirror of run_and_stream's recording)
#############################################################################

def load_wavefield_frames(inject_params, field_map, sim_dtype):
    """Load the per-component frame stacks a ``WavefieldParams`` points to -- the
    exact files ``run_and_stream`` wrote for ``storage='disk_stream'``: ``<dir>/<base>_<comp>.npy``,
    shape ``(n_times, *strided_spatial)``. Returns ``{comp: ndarray}``. This is the INVERSE handle of
    recording: the same params that recorded frames reads them back for injection."""
    frames = {}
    for comp in inject_params.components:
        if comp not in field_map:
            raise ValueError(f"inject component {comp!r} not in field_map {sorted(field_map)}.")
        path = os.path.join(inject_params.directory, f"{inject_params.base_filename}_{comp}.npy")
        if not os.path.exists(path):
            raise FileNotFoundError(f"wavefield-injection frame not found: {path} "
                                    f"(write it with a storage='disk_stream' snapshot first).")
    # LAZY, and the dtype conversion moved to the point of use (audit 2026-08-14, S4#18).
    # `np.load(path).astype(sim_dtype)` did two wasteful things in one line: it pulled the WHOLE
    # stack into RAM, and `astype` copies unconditionally -- even when the dtype already matches,
    # which is the normal case (the frames were written by this same engine at this same
    # precision). Peak was therefore 2x the stack: 100 frames of 400^3 fp32 = 25.6 GB -> 51.2 GB,
    # times the number of components. Both consumers use each frame exactly once, in time order
    # (`frames[key][i]`), so a memmap is the right shape: the OS pages a frame in on demand and
    # can drop it again, and `np.asarray(..., dtype=)` at the use site is a no-op when the dtype
    # already matches. Peak falls from "the whole stack, twice" to "one frame".
        frames[comp] = np.load(path, mmap_mode='r')
    return frames


def load_wavefield_slice_frames(sp, field_map, sim_dtype):
    """Load the per-(component, axis, index) slice stacks a
    ``WavefieldSliceParams`` points to -- the exact files ``run_and_stream``
    wrote for slice extraction: ``<dir>/<base>_<comp>_<axis><idx>.npy``, shape
    ``(n_times, *strided_2d)``. Returns ``{(comp, axis, idx): ndarray}`` -- the INVERSE handle
    of slice recording."""
    frames = {}
    n_times = len(sp.time_snapshot_indexes)
    for comp in sp.components:
        if comp not in field_map:
            raise ValueError(f"slice-inject component {comp!r} not in field_map {sorted(field_map)}.")
        for axis, slice_indices in sp.spatial_slice_indexes.items():
            for s_idx in slice_indices:
                path = os.path.join(sp.directory, f"{sp.base_filename}_{comp}_{axis}{s_idx}.npy")
                if not os.path.exists(path):
                    raise FileNotFoundError(f"slice-injection frames not found: {path} "
                                            "(write them with a slice_extractions entry first).")
                arr = np.load(path, mmap_mode='r')     # lazy; see load_wavefield_frames
                if arr.shape[0] != n_times:
                    raise ValueError(f"{path}: {arr.shape[0]} frames on disk but the entry asks "
                                     f"for {n_times} time indexes.")
                frames[(comp, axis, s_idx)] = arr
    return frames


def march_with_wavefield_injection(op, grid, field_map, active_dims, inject_params, sim_dtype,
                                   inject_slices_params=None):
    """Forward march that INJECTS wavefield frames -- full volumes (``inject_params``, a
    WavefieldParams) and/or 2D slices (``inject_slices_params``, a
    WavefieldSliceParams) -- at their recorded time steps: the write-side
    mirror of ``run_and_stream``'s read-side recording. At each ``time_snapshot_indexes[i]``
    (ascending), each saved frame is written INTO ``field.data[t % buffer]`` at exactly the
    cells its extraction read (full lattice, or the ``axis=index`` plane at the entry's
    ``spatial_step_interval``). Multi-frame / multi-component / strided are all supported,
    symmetric to extraction. Any receiver terms compiled into ``op`` record across the whole
    ``[0, nt-1]`` march. Fields must be pre-zeroed by the caller.

    Injection is a SET (overwrite of the field buffer at those cells), the exact inverse of
    reading the state out -- so a single frame at t=0 is the classic exploding-reflector
    initial condition, while later indexes re-seed the field (or one plane of it) mid-march."""
    nt = int(grid.nt)
    ad = tuple(active_dims)
    axis_dim_map = {'x': 0, 'y': 1, 'z': 2}

    def _times_of(params, label):
        times = [int(t) for t in params.time_snapshot_indexes]
        if times != sorted(times):
            raise ValueError(f"{label} time_snapshot_indexes must be ascending (forward convention).")
        if times and (min(times) < 0 or max(times) > nt - 1):
            raise ValueError(f"{label} time_snapshot_indexes must be in [0, {nt - 1}]; got {times}.")
        return times

    events = {}                                     # t -> [('full'|'slice', frame_index), ...]
    frames = slice_frames = stride_slices = None
    if inject_params is not None:
        stride = tuple(int(inject_params.spatial_step_interval[i]) for i in ad)
        stride_slices = tuple(slice(None, None, s) for s in stride)
        frames = load_wavefield_frames(inject_params, field_map, sim_dtype)
        for i, t in enumerate(_times_of(inject_params, "inject")):
            events.setdefault(t, []).append(('full', i))
    if inject_slices_params is not None:
        if len(ad) != 3:
            raise ValueError("slice injection requires a strictly 3D active domain "
                             f"(got active_dims={ad}).")
        slice_frames = load_wavefield_slice_frames(inject_slices_params, field_map, sim_dtype)
        for i, t in enumerate(_times_of(inject_slices_params, "slice-inject")):
            events.setdefault(t, []).append(('slice', i))
    if not events:
        raise ValueError("march_with_wavefield_injection: nothing to inject "
                         "(no frames and no slices).")
    current = 0
    for t in sorted(events):
        if t > current:
            op.apply(time_m=current, time_M=t - 1, dt=grid.dt)
            current = t
        for kind, i in events[t]:
            if kind == 'full':
                for comp in inject_params.components:
                    buf = field_map[comp].data.shape[0]
                    field_map[comp].data[t % buf][stride_slices] = np.asarray(
                        frames[comp][i], dtype=sim_dtype)
            else:
                sp = inject_slices_params
                for comp in sp.components:
                    buf = field_map[comp].data.shape[0]
                    for axis, slice_indices in sp.spatial_slice_indexes.items():
                        for s_idx in slice_indices:
                            idx = [slice(None, None, int(st)) for st in sp.spatial_step_interval]
                            idx[axis_dim_map[axis]] = s_idx
                            field_map[comp].data[t % buf][tuple(idx)] = slice_frames[(comp, axis, s_idx)][i]
    if current < nt - 1:
        op.apply(time_m=current, time_M=nt - 1, dt=grid.dt)


#############################################################################
# MPI Utilities
#############################################################################

def mpi_stitch_wavefield(directory, base_filename, comp, num_ranks,
                     decomp_topology, output_path, axis=None, s_idx=None):
    """
    Reassemble one global wavefield file from the per-rank pieces an MPI run leaves behind.

    Why this exists: under MPI each rank owns only a slab of the domain, and during the
    time loop each rank streams ITS slab to its own ``.npy`` memmap -- gathering the full
    volume over the network at every snapshot would serialize the run. The price is that
    an MPI run finishes with N partial files; this offline pass (rank 0 only) places each
    slab at its offset in the global array and writes the single file every downstream
    tool expects. Serial runs skip it (their one file is already global).

    Memory-efficient: the output is written as a memmap so only one rank's
    chunk is loaded into RAM at a time. Peak memory ≈ size of one rank file.

    Works for both 2D and 3D Devito grids (topology length 2 or 3).

    For full wavefield (omit axis/s_idx):
        Files: {base_filename}_{comp}_rank{rank}.npy
    For 2D slice wavefield from a 3D sim (provide axis and s_idx):
        Files: {base_filename}_{comp}_{axis}{s_idx}_rank{rank}.npy

    Parameters
    ----------
    directory : str         – folder containing rank files
    base_filename : str     – e.g. "wavefield"
    comp : str              – field component, e.g. "Ez"
    num_ranks : int         – total MPI ranks used
    decomp_topology : tuple – Devito topology, e.g. (2, 2) for 2D or (2, 2, 1) for 3D
    output_path : str       – destination .npy file for the stitched result
    axis : str, optional    – 'x', 'y', or 'z' (for 2D slices from 3D sims)
    s_idx : int, optional   – slice index along `axis`
    """
    topo = list(decomp_topology)
    ndim = len(topo)
    is_slice = axis is not None

    # 1. Open all rank files as read-only memmaps (no RAM cost)
    rank_data = {}
    for r in range(num_ranks):
        if is_slice:
            fname = f"{base_filename}_{comp}_{axis}{s_idx}_rank{r}.npy"
        else:
            fname = f"{base_filename}_{comp}_rank{r}.npy"
        rank_data[r] = np.load(os.path.join(directory, fname), mmap_mode='r')

    # 2. Compute rank index from N-dimensional topology position
    def get_rank_id(pos):
        """Convert N-dim topology position to flat rank index (C-order)."""
        rank = 0
        for i in range(ndim):
            stride = 1
            for j in range(i + 1, ndim):
                stride *= topo[j]
            rank += pos[i] * stride
        return rank

    # 3. Determine which topology dimensions are active
    if is_slice:
        axis_map = {'x': 0, 'y': 1, 'z': 2}
        active_dims = [i for i in range(ndim) if i != axis_map[axis]]
    else:
        active_dims = list(range(ndim))

    # 4. Compute the global output shape by summing local sizes along each active dim
    dim_sizes = {}  # {level: [size_for_pos_0, size_for_pos_1, ...]}
    for level, dim in enumerate(active_dims):
        spatial_axis = level + 1  # axis 0 is time
        sizes = []
        for i in range(topo[dim]):
            pos = [0] * ndim
            pos[dim] = i
            r = get_rank_id(pos)
            sizes.append(rank_data[r].shape[spatial_axis])
        dim_sizes[level] = sizes

    nt = rank_data[0].shape[0]
    global_shape = [nt] + [sum(dim_sizes[level]) for level in range(len(active_dims))]
    dtype = rank_data[0].dtype

    # 5. Create the output memmap on disk
    out = np.lib.format.open_memmap(output_path, mode='w+', dtype=dtype, shape=tuple(global_shape))

    # 6. Copy each rank's chunk into the correct position (one at a time)
    def copy_chunks(level, pos, offsets):
        """Recursively walk the topology and copy each rank chunk into `out`."""
        if level == len(active_dims):
            r = get_rank_id(pos)
            chunk = rank_data[r]  # still a memmap, loaded on access
            slices = [slice(None)]  # time axis: all
            for lv in range(len(active_dims)):
                slices.append(slice(offsets[lv], offsets[lv] + chunk.shape[lv + 1]))
            out[tuple(slices)] = chunk[:]  # chunk[:] reads into RAM, copies to out memmap
            return

        dim = active_dims[level]
        offset = 0
        for i in range(topo[dim]):
            p = list(pos)
            p[dim] = i
            new_offsets = list(offsets)
            new_offsets[level] = offset
            copy_chunks(level + 1, p, tuple(new_offsets))
            offset += dim_sizes[level][i]

    copy_chunks(0, [0] * ndim, tuple([0] * len(active_dims)))

    # 7. Flush to disk
    out.flush()


def local_global_columns(rec_obj):
    """The GLOBAL point-index range ``[lo, hi)`` that this rank's ``rec_obj.data`` columns are.

    Devito partitions a sparse function's points by INDEX, in contiguous ascending blocks, and
    keeps every rank's ``.data`` in that global order -- it does NOT reorder points by spatial
    location, and it does not renumber them. ``local_indices`` is where it records the split;
    its last entry is the sparse-point dimension. Measured on devito 4.8, 2/3/4 ranks with a
    point count not divisible by the rank count::

        RANKS=3 npoint=7   rank 0: global[0,2)   rank 1: global[2,4)   rank 2: global[4,7)

    contiguous, ascending with rank, covering exactly ``range(npoint)`` in every case -- and a
    point whose coordinates lie in another rank's spatial half stays on the rank its INDEX puts
    it on (the operator scatters/gathers internally; ``.data`` is the index-local view).

    Raising rather than falling back is deliberate: the caller cannot detect a wrong answer here,
    so a devito version that stops exposing this must stop the run, not silently reorder badly.
    """
    li = getattr(rec_obj, 'local_indices', None)
    if not li:
        raise RuntimeError(
            f"{type(rec_obj).__name__} '{getattr(rec_obj, 'name', '?')}' exposes no "
            f"`local_indices`, so its local-to-global point map is unknown; MPI receiver "
            f"gathering cannot be done correctly. (devito changed its sparse-function API.)")
    sl = li[-1]
    lo, hi = int(sl.start), int(sl.stop)
    # A rank that owns NO points is encoded by devito as ``slice(0, -1)`` with a
    # zero-width ``.data`` (measured on devito 4.8.21, 2 ranks, npoint=1: the empty rank
    # reports exactly that; every non-empty rank reports an ordinary ascending slice).
    # Taken literally that claims the range [0, -1) and the width check downstream
    # explodes -- which is how a SINGLE receiver under MPI crashed every engine
    # (found 2026-08-19 while probing the TM march). Normalise it to the empty claim.
    if hi < lo:
        return (0, 0)
    return lo, hi


def place_gathered_columns(parts, n_total):
    """Assemble ``(nt, n_total)`` from per-rank ``(lo, hi, block)`` pieces, by GLOBAL INDEX.

    Pure function of its arguments -- no MPI, no devito -- so the placement rule can be gated
    directly, including the failure modes below, which are unreachable through a live run.

    Every column must be claimed EXACTLY once. Both halves of that are checked:

    * an overlap means two ranks believe they own the same receiver, so one trace would
      overwrite another and the loser would silently vanish;
    * a gap means some receiver was never recorded, and the output would carry whatever the
      buffer happened to hold.

    This replaces (audit 2026-08-13 #19) a nearest-coordinate ``argmin`` match, which was
    O(N_total * N_total) per component AND -- the reason it had to go -- WRONG for coincident
    receivers: two receivers at the same position make ``argmin`` return the same column for
    both, duplicating one trace and dropping the other. It cannot fail loudly, because
    ``argmin`` always returns a valid index. Coincident receivers are not exotic: multi-component
    acquisitions place several channels at one station, and a survey geometry rounded onto a
    coarse grid produces them by accident.
    """
    if not parts:
        raise RuntimeError("no receiver blocks were gathered")
    nt = parts[0][2].shape[0]
    dtype = parts[0][2].dtype
    out = np.empty((nt, n_total), dtype=dtype)
    owner = np.full(n_total, -1, dtype=np.int64)
    for rank, (lo, hi, block) in enumerate(parts):
        if block.shape[0] != nt:
            raise RuntimeError(
                f"rank {rank} gathered {block.shape[0]} time samples, rank 0 has {nt}")
        if hi - lo != block.shape[1]:
            raise RuntimeError(
                f"rank {rank} claims global receiver columns [{lo},{hi}) but carries "
                f"{block.shape[1]} of them")
        if lo < 0 or hi > n_total:
            raise RuntimeError(
                f"rank {rank} claims global receiver columns [{lo},{hi}), outside [0,{n_total})")
        clash = np.flatnonzero(owner[lo:hi] >= 0)
        if clash.size:
            j = int(lo + clash[0])
            raise RuntimeError(
                f"receiver column {j} is claimed by both rank {owner[j]} and rank {rank}; "
                f"the local-to-global map is inconsistent and traces would be silently "
                f"overwritten")
        out[:, lo:hi] = block
        owner[lo:hi] = rank
    missing = np.flatnonzero(owner < 0)
    if missing.size:
        raise RuntimeError(
            f"{missing.size} receiver column(s) were owned by no rank (first: "
            f"{int(missing[0])}); the gathered traces would be uninitialised memory")
    return out


def mpi_gather_receiver_data(receivers, receivers_devito, active_dims):
    """Gather MPI-distributed receiver data onto rank 0, in the caller's original ordering.

    Under MPI each rank holds only its own block of the receiver points. This collects them and
    rebuilds the full ``(nt, N_total)`` array, matching points by their GLOBAL INDEX
    (:func:`local_global_columns`) rather than by coordinate proximity -- exact, O(N_total), and
    completely unaffected by receivers that share a position. See
    :func:`place_gathered_columns` for what the old coordinate match got wrong.

    ``active_dims`` is unused now that matching is index-based; it is kept in the signature
    because it is part of this function's contract with five propagator modules.

    Every rank (O130, user ruling 2026-10-06: every process returns the full data): the columns are
    gathered onto rank 0 and placed there, then the assembled (nt, N_total) array is broadcast, so every
    rank's ``receivers.waveforms`` holds the same array, bitwise, and every rank returns ``receivers``.
    Before O130 only rank 0 did; the other ranks returned None, or (in the engines that fell back on the
    input container) a zero-filled array of the full shape -- silently wrong.
    """
    if GLOBAL_SIZE == 1:
        # Single-rank case: no gathering needed
        for comp, rec_obj in receivers_devito.items():
            receivers.waveforms[comp] = np.array(rec_obj.data, copy=True)
        return receivers

    n_total = int(_as_numpy(receivers.locations).shape[0])
    for comp, rec_obj in receivers_devito.items():
        lo, hi = local_global_columns(rec_obj)
        parts = _comm.gather((lo, hi, np.array(rec_obj.data, copy=True)), root=0)
        full = np.ascontiguousarray(place_gathered_columns(parts, n_total)) if GLOBAL_RANK == 0 else None
        shape, dtype = _comm.bcast((full.shape, full.dtype.str) if GLOBAL_RANK == 0 else None, root=0)
        if GLOBAL_RANK != 0:
            full = np.empty(shape, dtype=np.dtype(dtype))
        _comm.Bcast(full, root=0)                      # the same bytes on every rank
        receivers.waveforms[comp] = full

    return receivers


#############################################################################
# Source Wavefield Reconstruction Utilities
#############################################################################

class AsyncChunkWriter:
    """Overlap DISK WRITES with GPU compute during a chunked boundary-band save (forward run).

    Why this exists
    ---------------
    The effective-boundary reconstruction method (Yang 2014) needs the FORWARD run to save a
    thin shell ("band") of the wavefield at EVERY time step -- an array of shape
    (nt, n_fields, band_points) that easily reaches tens of GB, far too large for GPU or host
    RAM. The forward loop therefore runs in chunks: simulate ``n_chunk`` steps on the GPU,
    pull that chunk's band slice to the host, write it into an on-disk ``np.memmap``, repeat.
    Done naively (synchronous writes) the GPU sits IDLE during every disk write, and for a
    large band the run spends a sizeable fraction of its wall-clock waiting on the
    filesystem. This class hides that cost: ONE background thread performs the
    ``memmap[lo:hi] = buf`` + flush while the GPU is already computing the NEXT chunk, so
    wall-clock approaches max(compute, I/O) instead of compute + I/O.

    (History: the acoustic engine, simulations/acoustic/, implemented this first. The Maxwell
    engine reserved the same design -- ``boundary_wavefield_params.max_pending``, "sync IO for
    now" -- but its band save is still synchronous; adopting this class there is a recorded
    TODO.)

    Usage protocol
    --------------
        writer = AsyncChunkWriter(band_memmap, max_pending=2)
        for each chunk:
            buf = chunk_band_on_host.copy()   # MUST be a private copy -- see rules
            writer.submit(lo, hi, buf)        # returns immediately unless backlogged
        writer.drain()                        # mandatory: wait, flush, shutdown

    Rules
    -----
    * ``buf`` ownership: the worker writes ``buf`` LATER, on its own thread. The caller
      must hand over a private copy; mutating or re-submitting the same array while a
      write is in flight silently corrupts the band on disk (data race).
    * ``max_pending`` is BACK-PRESSURE, not parallelism: it caps how many chunk-sized host
      buffers may be alive at once (host-RAM bound = max_pending x chunk bytes). If the
      disk falls behind, ``submit`` blocks on the oldest write -- the producer is
      throttled instead of RAM growing without bound.
    * Exactly ONE worker thread, deliberately: writes complete in submission order and the
      filesystem sees sequential I/O (fastest for a memmap laid out along time).
    * ``drain()`` is mandatory before reading the band back (or exiting): skipping it can
      lose the trailing chunks that are still queued.
    """
    def __init__(self, memmap, max_pending=2):
        self.mm = memmap
        self.ex = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.max_pending = max(1, int(max_pending))

    def _write(self, lo, hi, buf):
        self.mm[lo:hi] = buf
        self.mm.flush()

    def submit(self, lo, hi, buf):
        """Queue an async write of ``buf`` into memmap[lo:hi]; blocks only when backlogged."""
        while len(self.pending) >= self.max_pending:
            self.pending.popleft().result()      # back-pressure: bound host RAM
        self.pending.append(self.ex.submit(self._write, lo, hi, buf))

    def drain(self):
        """Wait for every queued write, flush the memmap, shut the worker down. Mandatory."""
        for f in self.pending:
            f.result()
        self.pending.clear()
        self.mm.flush()
        self.ex.shutdown()


class AsyncChunkReader:
    """Overlap DISK READS with GPU compute during the chunked reverse-time reconstruction.

    The mirror image of :class:`AsyncChunkWriter`, for the REVERSE pass: reconstruction
    marches backward in chunks and must re-inject the saved band at every step, so each
    chunk needs its band slice loaded from the on-disk memmap. Reading synchronously would
    stall the GPU at every chunk boundary; this class PREFETCHES upcoming chunks on a
    background thread while the GPU works on the current one.

    Usage protocol (prefetch pipeline)
    ----------------------------------
        reader = AsyncChunkReader(band_memmap, max_pending=2)
        while reconstructing:
            while reader.room():             # keep the pipeline full...
                reader.submit(lo, hi)        # ...prefetch the NEXT chunks (FIFO)
            buf = reader.get()               # oldest prefetched chunk (blocks only if
            ...inject buf, run the chunk...  #  the disk hasn't caught up yet)
        reader.shutdown()

    ``submit``/``get`` are strictly FIFO -- the caller controls WHICH slices are read and
    in what order; this class only hides their latency. ``room()`` gates submission so at
    most ``max_pending`` chunk buffers exist at once (same host-RAM bound as the writer).
    ``shutdown()`` cancels whatever was still queued (used on early exit).
    """
    def __init__(self, memmap, max_pending=2):
        self.mm = memmap
        self.ex = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.max_pending = max(1, int(max_pending))

    def _read(self, lo, hi):
        return np.asarray(self.mm[lo:hi]).copy()

    def room(self):
        """True while fewer than ``max_pending`` prefetches are in flight (submit gate)."""
        return len(self.pending) < self.max_pending

    def submit(self, lo, hi):
        """Queue a background prefetch of memmap[lo:hi] into a fresh host buffer."""
        self.pending.append(self.ex.submit(self._read, lo, hi))

    def get(self):
        """Return the OLDEST prefetched buffer (FIFO); blocks only if it is not ready yet."""
        return self.pending.popleft().result()

    def shutdown(self):
        """Cancel outstanding prefetches and stop the worker (used on early exit)."""
        for f in self.pending:
            f.cancel()
        self.ex.shutdown()


def omega_eff(f, dt):
    """The angular frequency a LEAPFROG time march actually realises, ``(2/dt) sin(pi f dt)``.

    Every engine here steps time with a centred (staggered) difference, whose Fourier
    symbol is not ``i*omega`` but ``i*omega_eff``::

        DFT{ u^(n+1/2) - u^(n-1/2) }  =  2i sin(omega dt / 2) * U(f)
        DFT{ u^(n+1) - 2u^n + u^(n-1) } = -4 sin^2(omega dt / 2) * U(f)
                                        = -dt^2 * omega_eff^2 * U(f)

    so anywhere a FREQUENCY-DOMAIN quantity is derived from the discrete march -- a Born
    kernel, an explicit Jacobian, a dispersion estimate -- the frequency that belongs in
    the formula is this one, not ``2*pi*f``. It is a property of the scheme, not a
    correction applied on top of it, and it appears without being put in as soon as the
    symbol above is written down.

    COST OF USING ``2*pi*f`` INSTEAD: a relative bias of ``(omega dt)^2 / 12``. That is
    invisible in a waveform and fatal to anything second-order, e.g. it degrades an
    explicit Gauss-Newton step to a first-order one. Measured on the acoustic engine by
    deliberately substituting ``omega``: 8.2e-5 at 5 Hz and 2.1e-3 at 25 Hz with
    dt = 1 ms, matching ``(omega dt)^2/12`` to two significant figures
    (GPR_FWI_WORKSPACE/jacobian_onthefly_dft_acoustic, gate B ablation, 2026-08-14).

    Pairs with :class:`~GeoHawk.containers.WavefieldFrequencyParams`
    and :func:`build_dft_accumulators`, which supply ``U(f)`` itself.

    Parameters
    ----------
    f : ordinary frequency in Hz (not angular), matching the frequency channel.
    dt : the march's time step in seconds.

    Returns
    -------
    float -- rad/s. Tends to ``2*pi*f`` as ``dt -> 0``, and to ``2/dt`` at Nyquist.
    """
    return (2.0 / float(dt)) * math.sin(math.pi * float(f) * float(dt))


def _dft_stride_dims(freq_params, devito_grid, grid, pad, staggered_by_comp):
    """Subsampled accumulator geometry, or None when the stride is trivial.

    Returns ``(dims, shape, subs, model_axes, time_cd)``.  ``dims``/``shape`` build the
    accumulator ``Function``; ``subs`` maps each grid dimension to the fine index the
    accumulation reads; ``model_axes[i]`` says which model axis (0=x, 1=y, 2=z) the i-th
    devito dimension is, since the engine drops size-1 axes.

    LOOP COARSE AND GATHER -- do NOT loop fine and guard.  The obvious construction is
    ``ConditionalDimension(parent=d, factor=s)``, which walks every fine cell and keeps
    one in s.  It is correct, and on the GPU it is unusable: with ONE subsampled axis
    devito proves the writes distinct and emits a plain parallel loop, but with TWO or
    more it gives up and emits ``#pragma acc parallel loop reduction(+:acc[0:...])``,
    an OpenACC ARRAY reduction that asks nvc to privatise the whole accumulator per
    gang.  That dies as ``CUDA_ERROR_ILLEGAL_ADDRESS`` -- measured on devito 4.8.21,
    reproducible in thirty lines with no GeoHawk in sight, and deterministic: (2,1) and
    (1,2) pass, (2,2), (3,2), (4,4) all crash.

    Iterating the COARSE lattice and reading ``u[xs*s + off]`` instead makes every
    iteration write a distinct cell, so there is nothing to reduce; the generated code
    is ``parallel loop collapse(n) present(acc,u)`` over the coarse dimensions only.  It
    is also the cheaper of the two -- it never touches the s^d - 1 cells it would throw
    away.

    THE OFFSET IS WHAT ANCHORS THE LATTICE ON THE MODEL.  Model cell 0 sits at padded
    index ``p``, and the saved lattice must be model cells 0, s, 2s, ... so that stride 1
    reproduces the model's own grid.  Writing the index ourselves buys that for a modulo:
    ``off = p % s`` puts padded index ``p`` on the lattice whatever ``p`` is.  (The
    ConditionalDimension route could not: it anchors at index 0 of the array, and there
    is no way to shift it -- ``SubDimension`` as parent raises, and ``factor`` together
    with ``condition=Eq(Mod(d-p, s), 0)`` accumulates identically zero WITHOUT RAISING.
    That route would have had to refuse every ``p`` not divisible by ``s``.)
    """
    stride = tuple(freq_params.stride)
    if all(s == 1 for s in stride):
        return None
    if pad is None:
        raise NotImplementedError(
            f"stride={stride} was requested on the frequency channel, but this engine "
            "does not pass its absorbing-layer pad to build_dft_accumulators, so the "
            "saved lattice could not be anchored on the model grid. Strided "
            "accumulation is wired for the acoustic engine only; use stride=1 here.")
    if GLOBAL_SIZE > 1:
        raise NotImplementedError(
            f"stride={stride} on the frequency channel is not available under MPI "
            f"({GLOBAL_SIZE} ranks): the accumulator is built on its own dimensions "
            "rather than on the grid, so it carries no domain decomposition and each "
            "rank would return its own local lattice as if it were the global one. "
            "Use stride=1, or run on one rank.")
    # `.staggered` is normalised by devito to a tuple of per-axis shift FLAGS, not to
    # the sentinel that was passed in: None -> (), NODE -> (0, 0, 0), x -> (0, 1, 0).
    # So a real half-cell shift is "some flag is nonzero", and NODE -- where an
    # unshifted accumulator already lives -- is not one.
    #
    # A STAGGERED COMPONENT IS NO LONGER REFUSED, it gets COMPANIONS. The reason it was
    # refused is not the half-node itself, which the gather handles: it is that anything
    # consuming a staggered field has to carry the node-centred product
    #
    #     to_node(ur * us)(k) = 1/2 sum_delta ur(k-delta) us(k-delta)
    #
    # over delta in {0,1} per staggered axis -- and a strided accumulator holds k but not
    # k-1. So for each staggered axis we save a second lattice shifted one FINE cell
    # back. E gains one companion, H three; storage x2 and x4 against a stride saving of
    # s^3, so stride 2 is still 2.7x and stride 4 is 21x.
    shape3 = tuple(int(n) for n in grid.shape)          # PADDED, 3 axes
    model_axes = tuple(i for i, n in enumerate(shape3) if n > 1)
    # DFT_STRIDE_LIMITS (backlog DFT-TIME-ONLY-STRIDE): companions exist because a THINNED axis drops
    # the k-1 neighbour. A time-only stride (1, 1, 1, s_t) keeps every cell, so no component needs a
    # companion and nothing below applies. Before this, pad % 1 == 0 refused every staggered
    # component under a time-only stride, against the user ruling of 2026-10-12 that time and space
    # can both be decimated.
    space_thinned = any(stride[a] > 1 for a in model_axes)
    for comp, stag in staggered_by_comp.items():
        axes = _stagger_model_axes(stag, model_axes)
        if not axes or not space_thinned:
            continue
        # MIXED: this component is shifted along an axis that keeps every cell while another axis is
        # thinned. Its node average along the unthinned axis would need the stride-1 average, and the
        # Jacobians handle a strided component only through companions -- the two are not wired
        # together, so this is refused by name (hub ruling 2026-10-15, B2 Q3).
        flat = [a for a in axes if stride[a] == 1]
        if flat:
            raise NotImplementedError(
                f"stride={stride} thins axis/axes {[a for a in model_axes if stride[a] > 1]} but keeps every "
                f"cell along axis/axes {flat}, and staggered component {comp!r} (shift {tuple(stag)}) is "
                f"shifted half a cell along {flat}. A strided frequency extraction carries a staggered "
                f"component's node average only through companion lattices on thinned axes; an unthinned "
                f"staggered axis next to a thinned one is not supported. Use the same stride > 1 on every "
                f"axis this component is staggered along, or a time-only stride (1, 1, 1, s_t).")
        bad = [a for a in axes if int(pad[a][0]) % stride[a] == 0]
        if bad:
            raise NotImplementedError(
                f"stride={stride} on staggered component {comp!r} (shift {tuple(stag)}) "
                f"needs a companion lattice one fine cell back along axis/axes {bad}, and "
                f"there the model-anchored offset pad%stride is 0, so that lattice would "
                f"start at fine index -1. Pad one more cell on those faces (pml_width+1), "
                f"or use a stride that leaves a non-zero offset. Refused rather than "
                f"clamped: a clamp would return the wrong cell and look healthy.")

    dev_dims = devito_grid.dimensions
    if len(dev_dims) != len(model_axes):
        raise RuntimeError(
            f"cannot map devito dimensions {[d.name for d in dev_dims]} onto model axes "
            f"{model_axes} of padded shape {shape3}; refusing to guess which stride "
            "belongs to which axis.")

    dims, shape, subs = [], [], {}
    for d, a in zip(dev_dims, model_axes):
        s, n_pad, off = stride[a], shape3[a], int(pad[a][0]) % stride[a]
        cd = Dimension(name=f'dft_{d.name}')
        dims.append(cd)
        shape.append((n_pad - off + s - 1) // s)
        subs[d] = cd * s + off
    time_cd = (ConditionalDimension(name='dft_t', parent=devito_grid.time_dim,
                                    factor=stride[3]) if stride[3] > 1 else None)
    return tuple(dims), tuple(shape), subs, model_axes, time_cd


def _stagger_model_axes(stag, model_axes):
    """Which MODEL axes a devito ``.staggered`` tuple actually shifts.

    Two translations, and getting either wrong is an off-by-one that reads a
    neighbouring cell and looks entirely healthy:

      * devito prepends the TIME dimension, so a 3-D field reports a 4-tuple --
        ``Ex -> (0, 1, 0, 0)`` is a shift along x, not along y;
      * the remaining entries index the grid's ACTIVE dimensions, which for a 2-D
        problem on a (N, 1, N) model are axes (0, 2), not (0, 1).
    """
    flags = tuple(stag or ())
    if not flags:
        return ()                               # None: not staggered at all
    if len(flags) == len(model_axes) + 1:
        flags = flags[1:]                       # drop the time dimension
    if len(flags) != len(model_axes):
        raise RuntimeError(
            f"cannot map staggered flags {flags} onto model axes {model_axes}; "
            "refusing to guess which flag belongs to which axis.")
    return tuple(model_axes[i] for i, f in enumerate(flags) if f)


def _safe(name):
    """A devito Function name has to be an identifier; the companion keys are not."""
    return ''.join(ch if ch.isalnum() else '_' for ch in str(name))


def build_dft_accumulators(freq_params, field_map, devito_grid, grid, sim_dtype, pad=None):
    """ON-THE-FLY DFT: equations that accumulate U(x, f) while the time loop runs.

    Engine-agnostic (2026-08-10). For every requested (component, frequency) it creates
    two whole-grid real ``Function``s -- the real and imaginary accumulators -- and one
    ``Inc`` each, appended to the operator. The field-update equations are untouched, so
    the march itself stays bit-identical to a run without this channel.

    CONVENTION (must match any offline transform it is compared against)::

        U(x, f) = sum_{n=1..nt}  u(x, t_n) * exp(-2i*pi*f*t_n) * dt,     t_n = n*dt

    The ``time+1`` in the phase is not a typo and is the single easiest thing to get
    wrong here: at inner step ``time`` the operator writes ``u.forward``, which IS level
    ``time+1``. Getting it wrong leaves the amplitudes looking perfectly healthy and
    corrupts only the phase -- which is exactly what a frequency-domain method uses.

    TWO CONVENTIONS MEASURED 2026-08-14 (acoustic; the workspace folder
    ``jacobian_onthefly_dft_acoustic`` has the runs). Both were got WRONG by reasoning
    from the code structure, and both are phase-only, so nothing about an amplitude
    would have caught either:

    * SOURCE REGISTRATION IS ZERO. It is natural to reason that ``inject`` reads
      ``src[time]`` while writing ``u.forward`` = level ``time+1``, hence that the field
      lags the wavelet by one sample and ``U(f)`` carries ``exp(-i w dt)`` relative to
      the wavelet's own transform. It does not: devito's injection into ``u.forward``
      carries the FIELD's time index, so wavelet sample L lands in level L and there is
      NO registration phase. Measured to 1e-3 of a sample in 1D/2D/3D at two
      frequencies each, against ``w dt = 6.3e-2`` rad, by comparing the extracted
      Green's function against the analytic one.
    * RECORD LENGTH IS NOT SET BY THE TIME-DOMAIN ENVELOPE. What matters for a
      frequency-domain method is whether truncating the record changes U AT THE
      FREQUENCY IN USE, i.e. ``|U_T(f) - U_full(f)|``. A slowly decaying tail carries
      almost no energy at a mid-band frequency and cancels oscillatorily, so the
      envelope badly over-estimates the requirement. Measured at T = 4 s with matched
      dt/nt/offset: 1.5e-13 in 1D, 1.1e-11 in 3D, 9.7e-7 in 2D. The 2D case is NOT a
      solver defect and thickening the absorbing layer does not touch it: in an EVEN
      number of space dimensions Huygens' principle fails and a point source leaves a
      wake (G_2D ~ 1/t), which for a Ricker leaves a t^-3 tail. Do round-off-level
      work in 1D or 3D; in 2D judge a residual by how it scales with T instead.

    Both are stated for the ACOUSTIC engine. Another engine must RE-MEASURE them rather
    than inherit these values -- the first depends on how its source term is built, the
    second on its dimensionality and its wavelet.

    Parameters
    ----------
    freq_params : one WavefieldFrequencyParams, or None (-> no-op).
    field_map : {component: TimeFunction} of the engine's marching fields.

    Returns
    -------
    (eqs, handles) -- ``handles`` is ``{comp: [(f, U_re, U_im), ...]}`` for the harvest;
    both are empty when nothing was requested.
    """
    if freq_params is None:
        return [], {}
    dt = float(grid.dt)
    nt = int(grid.nt)
    nyq = 0.5 / dt
    time = devito_grid.time_dim
    df, report = freq_params.bin_report(nt, dt)

    for f, k, nearest in report:
        if f >= nyq:
            raise ValueError(
                f"requested frequency {f:g} Hz is at or above the Nyquist limit "
                f"1/(2*dt) = {nyq:g} Hz -- it cannot be represented by this time step.")
        if f < 2.0 * df:
            warnings.warn(
                f"frequency {f:g} Hz completes only {f/df:.2f} periods in the record "
                f"(nt*dt = {nt*dt:g} s). The transform is poorly resolved there; "
                f"lengthen the record or raise the frequency.", UserWarning)
        elif abs(k - round(k)) > 1e-6:
            lo, hi = int(np.floor(k)) * df, int(np.ceil(k)) * df
            warnings.warn(
                f"frequency {f:g} Hz does not land on this record's DFT grid "
                f"(spacing df = 1/(nt*dt) = {df:g} Hz; it sits at bin {k:.4f}). "
                f"An off-grid frequency leaks unless the field has decayed to zero by "
                f"the end of the record. Nearest on-grid frequencies: {lo:g} / {hi:g} Hz.",
                UserWarning)

    missing = [c for c in freq_params.components if c not in field_map]
    if missing:
        raise ValueError(f"frequency extraction component {missing[0]!r} is not a field of "
                         f"this engine (have {sorted(field_map)}).")
    # STRIDE: thin the accumulator DURING the march. Resolved once, before any Function is
    # built, so a refusal costs nothing and cannot leave half an operator behind.
    _strided = _dft_stride_dims(
        freq_params, devito_grid, grid, pad,
        {c: getattr(field_map[c], 'staggered', None) for c in freq_params.components})
    # A strided accumulator lives on its OWN dimensions, not the grid's -- hence no
    # grid=, and space_order=0 because a gathered read needs no halo of its own.
    _extra = (dict(grid=devito_grid) if _strided is None else
              dict(dimensions=_strided[0], shape=_strided[1], space_order=0))
    _gather = (lambda e: e) if _strided is None else (lambda e: e.subs(_strided[2]))
    _time_cd = None if _strided is None else _strided[4]
    _idims = {} if _time_cd is None else dict(implicit_dims=(_time_cd,))
    # ``s_t`` retains levels 1, 1+s_t, ...; the phase keeps each level's own t_n, so the
    # only change is the quadrature weight -- the error is quadrature, never registration.
    quad = dt * int(freq_params.stride[3])

    eqs, handles = [], {}

    def _accumulate(u, key, gather):
        """One (U_re, U_im) pair per frequency for one field and one gather."""
        per = []
        for i_f, f in enumerate(freq_params.frequencies):
            w = 2.0 * np.pi * float(f)
            # STAGGERING: the accumulator is declared AT THE FIELD'S OWN POSITION. On a
            # staggered engine U(x,f) for vz must live where vz lives, exactly as that
            # component's time-domain snapshots do -- otherwise the transform would
            # describe a different point than every other product of the same run.
            _stag = getattr(u, 'staggered', None)
            # float64 ALWAYS, independent of sim_dtype (audit 2026-08-13, S1#3): with fp32
            # accumulators the phase constant was lowered into the generated C at fp32 and
            # the phase grows linearly with time, and an fp32 running sum over nt terms
            # loses digits to cancellation. Gated by
            # test_frequency_extraction.py::test_fp32_run_keeps_fp64_phase.
            _kw = dict(dtype=np.float64, **_extra)
            if _strided is None:
                _kw['staggered'] = _stag
            # NAME = field key + the frequency's position in the request (MPI-KERNEL-DETERMINISM, spec v1.1 sec. 7).
            # It was abs(hash((key, f))) % 10**6: Python seeds string hashes per process, so every MPI rank (and
            # every run) gave these accumulators different names -- Devito then printed a different C kernel on
            # each rank (measured, evidence_MPI_KERNEL_DETERMINISM) and recompiled it in every new process -- and
            # two (key, f) pairs could share a tag (a 1-in-10**6 chance per pair) and so a name. The position is
            # the same on every process and unique within one request (one request = one operator). The names
            # are only labels inside the generated program; the harvest reads the returned objects, never a name.
            tag = i_f
            U_re = Function(name=f'dft_re_{_safe(key)}_{tag}', **_kw)
            U_im = Function(name=f'dft_im_{_safe(key)}_{tag}', **_kw)
            U_re.data[:] = 0.0
            U_im.data[:] = 0.0
            phase = w * (time + 1) * dt                     # u.forward IS level time+1
            src = gather(u.forward)
            eqs.append(Inc(U_re, src * sympy.cos(phase) * quad, **_idims))
            eqs.append(Inc(U_im, -src * sympy.sin(phase) * quad, **_idims))
            per.append((float(f), U_re, U_im))
        return per

    for comp in freq_params.components:
        u = field_map[comp]
        # Under a stride, a staggered component is saved on its own lattice AND on one
        # shifted lattice per staggered axis (all 2^m combinations), because the
        # node-centred product the consumer forms needs k-1 as well as k. Keyed
        # 'Ez@0,0,-1' so the harvest and every downstream consumer keep their shape:
        # what they see is extra COMPONENTS, which they already loop over.
        stag_axes = ()
        if _strided is not None:
            stag_axes = _stagger_model_axes(getattr(u, 'staggered', None),
                                            _strided[3])
            # only THINNED axes need a companion (a time-only stride keeps every cell; a mixed
            # stride was refused in _dft_stride_dims), DFT_STRIDE_LIMITS
            stag_axes = tuple(a for a in stag_axes if int(freq_params.stride[a]) > 1)
        shifts = [(0, 0, 0)]
        for a in stag_axes:
            shifts = shifts + [tuple(-1 if i == a else d[i] for i in range(3))
                               for d in shifts]
        for shift in shifts:
            if not any(shift):
                handles[comp] = _accumulate(u, comp, _gather)
                continue
            subs_here = dict(_strided[2])
            for d, a in zip(devito_grid.dimensions, _strided[3]):
                if shift[a]:
                    subs_here[d] = subs_here[d] + shift[a]
            key = f"{comp}@{shift[0]},{shift[1]},{shift[2]}"
            handles[key] = _accumulate(
                u, key, lambda e, _m=subs_here: e.subs(_m))

    # count the ACCUMULATORS, not the requested components: with companions there are
    # more of the former, and a memory line that under-reports is worse than none
    nbytes = int(2 * len(freq_params.frequencies) * len(handles)
                 * int(np.prod(devito_grid.shape if _strided is None else _strided[1]))
                 * np.dtype(np.float64).itemsize)
    _extra_n = len(handles) - len(freq_params.components)
    _sfx = ("" if _strided is None else
            f", stride {tuple(freq_params.stride)} -> saved lattice {_strided[1]}"
            + (f" (+{_extra_n} companion lattices for the staggered components)"
               if _extra_n else ""))
    mpi_print(f"  on-the-fly DFT: {len(freq_params.frequencies)} frequencies x "
              f"{len(handles)} accumulators, resident for the "
              f"whole run ({nbytes/1e6:.1f} MB){_sfx}")
    return eqs, handles


class DFTAccumulators(dict):
    """What :func:`harvest_dft_accumulators` returns: an ordinary ``{comp: ndarray}`` dict that
    also says WHICH PART OF THE GRID each array is (O136 P3, 2026-10-07).

    Under MPI a devito ``Function``'s ``.data`` is the rank-LOCAL block of the domain (no halo),
    so inside a builder's :func:`rank_local_memory_storage` scope every array in here is this
    rank's slab, not the global field (outside it the harvest gathers, O136 P3b). ``layout[comp]`` is
    ``(global_offsets, local_shape, global_shape)`` over the accumulator's own (active) axes; on
    one rank the offsets are zero and ``local_shape == global_shape``. A consumer that needs the
    global field calls :func:`gather_dft_accumulators` -- explicitly, because it costs a copy of
    the whole volume on every rank and is exactly what a distributed Jacobian must NOT do with
    its per-run fields (the defect this class exists for: every DFT Jacobian builder reshaped
    the slab to the global shape and died, INVENTORY_O136 point 7).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layout = {}


def gather_dft_accumulators(harvest, comm=None):
    """The GLOBAL transforms on EVERY rank, from rank-local :class:`DFTAccumulators`.

    Collective (every rank must call it). On one rank, or without a layout, it returns the
    arrays unchanged. Placement is by the recorded offsets, so the result is bitwise the
    single-rank field whatever the decomposition: nothing is summed, only copied.
    """
    if harvest is None:
        return None
    if comm is None:
        from GeoHawk.mpi_init import COMM as comm
    layout = getattr(harvest, 'layout', None) or {}
    if comm is None or comm.Get_size() == 1 or not layout:
        return {k: np.asarray(v) for k, v in harvest.items()}
    out = DFTAccumulators()
    for comp in sorted(harvest):
        arr = np.asarray(harvest[comp])
        off, loc, glob = layout[comp]
        pieces = comm.allgather((tuple(off), tuple(loc), arr))
        lead = arr.shape[:arr.ndim - len(glob)]
        full = np.zeros(tuple(lead) + tuple(glob), dtype=arr.dtype)
        for o, l, a in pieces:
            full[(Ellipsis,) + tuple(slice(oi, oi + li) for oi, li in zip(o, l))] = a
        out[comp] = full
        out.layout[comp] = (tuple(0 for _ in glob), tuple(glob), tuple(glob))
    return out


def harvest_dft_accumulators(handles, freq_params, grid=None):
    """Assemble the finished transforms: {comp: complex ndarray [n_freq, *saved_shape]}.

    UNDER MPI (O136 P3/P3b): inside :func:`rank_local_memory_storage` (a library builder's
    internal storage) the returned :class:`DFTAccumulators` holds this rank's slab of every
    accumulator and records where it sits (``.layout``). Outside it -- a user's call -- the
    slabs are gathered (:func:`gather_dft_accumulators`, collective, copy-only) and every rank
    returns the global transform, bitwise the single-rank one.

    ``saved_shape`` is the padded active grid already thinned by ``stride`` -- the
    thinning is done by the accumulator's own dimensions during the march, so there is
    nothing to slice here.  (It used to slice at this point, which saved neither memory
    nor bandwidth and, worse, anchored the sublattice on the padded array rather than the
    model, so a pad that was not a multiple of the stride shifted every saved field
    without any sign of it.)

    For ``storage='disk'`` this writes ``<directory>/<base_filename>_<comp>.npy`` and
    returns None for that entry (the accumulator was always in RAM -- see the container
    docstring for why nothing streams).
    """
    if not handles:
        return None
    out = DFTAccumulators()
    for comp, per_comp in handles.items():
        out[comp] = np.stack([np.asarray(U_re.data) + 1j * np.asarray(U_im.data)
                              for _f, U_re, U_im in per_comp])
        _U0 = per_comp[0][1]
        _glob = tuple(int(v) for v in getattr(_U0, 'shape_global', _U0.shape))
        _dec = local_field_decomposition(_U0, _glob)
        out.layout[comp] = ((tuple(0 for _ in _glob), _glob, _glob) if _dec is None
                            else (_dec[0], _dec[1], _glob))
    if freq_params.storage == 'disk':
        os.makedirs(freq_params.directory, exist_ok=True)
        for comp, arr in out.items():
            path = os.path.join(freq_params.directory,
                                f"{freq_params.base_filename}_{comp}.npy")
            np.save(path, arr)
            mpi_print(f"  on-the-fly DFT written: {path}  {arr.shape} {arr.dtype}")
        return None
    # O136 P3b (user ruling 2026-10-07): under MPI a USER gets the GLOBAL transform on every
    # rank -- the same contract as the gathered traces (O130). The full array then lands on every
    # rank (memory: n_freq x components x the whole padded grid, per rank). A library builder
    # that keeps only its own cells runs inside rank_local_memory_storage() and gets the slab.
    if GLOBAL_SIZE > 1 and rank_local_scope() is None:
        return gather_dft_accumulators(out)
    return out












#############################################################################
# Quality Control Utilities
#############################################################################

def _source_f_max_20db(sources, dt) -> float:
    """The highest frequency (Hz) the sources really radiate: where the amplitude spectrum falls to
    -20 dB (one tenth) of its peak, taken over every source component and every source point.

    In plain words: a Ricker wavelet of peak frequency f0 still has some energy far above f0, but
    below a tenth of the peak amplitude that energy no longer matters for what the grid has to
    resolve. This is the frequency the dispersion check (``check_grid_dispersion``) judges the grid
    against, and the one the frequency-domain Jacobians' stride limits are computed from
    (specs/DFT_STRIDE_LIMITS.md section 1) -- one rule, one place.

    Parameters
    ----------
    sources : acquisition with ``waveforms`` {component: array (nt,) or (nt, n_points), or a
        SharedWaveform}. Each waveform is sampled every ``dt`` seconds.
    dt : float
        Time step in s.

    Returns
    -------
    float
        f_max in Hz; 0.0 when there is no source or every waveform is identically zero (the
        callers decide what that means: the dispersion check skips, the stride limits refuse).
    """
    dt = float(dt)
    f_max = 0.0
    if sources is None or not getattr(sources, 'waveforms', None):
        return f_max
    for wav in sources.waveforms.values():
        if isinstance(wav, SharedWaveform):
            # O106: every point carries a_i * w(t), so the peak-over-points spectrum is
            # max|a_i| * |W(f)| and the -20 dB support is the wavelet's own.
            w = np.asarray(wav.wavelet)[:, None] * float(np.abs(wav.amplitude_array()).max(initial=0.0))
        else:
            w = _as_numpy(wav)
        if w.ndim == 1:
            w = w[:, None]
        spec = np.abs(np.fft.rfft(w, axis=0)).max(axis=1)     # peak over source points
        if spec.max() <= 0:
            continue
        freqs = np.fft.rfftfreq(w.shape[0], dt)
        above = freqs[spec >= 0.1 * spec.max()]               # -20 dB support
        if above.size:
            f_max = max(f_max, float(above.max()))
    return f_max


def check_grid_dispersion(grid, velocity, sources, FD_space_order: int) -> float:
    """Warn when the grid under-resolves the source spectrum (numerical-dispersion guardrail).

    WHY THIS EXISTS: the CFL check above catches INSTABILITY, but nothing catches numerical
    DISPERSION -- a run at 3 cells per wavelength completes without any error and produces
    reflections that arrive late, ring, and sit at slightly wrong depths. Those artifacts look
    exactly like geology, so the person reading the section has no reason to distrust them.
    The bug is silent by construction, which is why the library must speak up here, at setup
    time, the only moment the mistake is still cheap.

    Method: f_max is taken where the source amplitude spectrum falls to -20 dB of its peak
    (below that the spectral content is too weak to matter for dispersion); the shortest
    wavelength lives in the SLOWEST medium (c_min = min(velocity) -- pass the phase-velocity
    array, e.g. ``materials.velocity``, which every engine's MaterialGrid exposes); sampling is
    judged on the COARSEST active axis. Thresholds follow standard FDTD practice: ~10 points
    per wavelength for 2nd-order stencils, ~5 for 4th order and higher (the plane-wave
    dispersion study in the workspace 'iso-accuracy vs FD order' experiment supports these).

    Returns the points-per-wavelength figure (also useful for QC scripts); only warns, never
    raises -- deliberately under-resolved runs (e.g. our own boundary stress tests) are legal.
    """
    if sources is None or not getattr(sources, 'waveforms', None):
        return float('inf')

    # DFT_STRIDE_LIMITS: the -20 dB rule lives in _source_f_max_20db, so that the frequency
    # Jacobians' stride limits use the SAME f_max as this check (spec section 1). Same arithmetic.
    f_max = _source_f_max_20db(sources, float(grid.dt))
    if f_max <= 0:
        return float('inf')

    c_min = float(np.min(_as_numpy(velocity)))                # slowest medium -> shortest lambda
    active_spacings = [sp for n, sp in zip(grid.shape, grid.spacing) if n > 1]
    lambda_min = c_min / f_max
    ppw = lambda_min / max(active_spacings)

    ppw_needed = 10.0 if FD_space_order <= 2 else 5.0
    if ppw < ppw_needed:
        msg = (f"Numerical-dispersion warning: the source spectrum reaches f_max = {f_max:.3e} Hz "
               f"(-20 dB point), giving only {ppw:.1f} points per wavelength in the slowest "
               f"medium (c_min = {c_min:.3e} m/s, lambda_min = {lambda_min:.3e} m) on the "
               f"coarsest axis. Order-{FD_space_order} FDTD wants >= {ppw_needed:.0f}. "
               f"Reflections will arrive late and ring; the artifacts LOOK like geology. "
               f"Refine the grid or lower the source frequency.")
        warnings.warn(msg)
        mpi_print(f"WARNING: {msg}")
    else:
        mpi_print(f"Grid resolution OK: {ppw:.1f} points per wavelength at the source's "
                  f"-20 dB f_max = {f_max:.3e} Hz (need >= {ppw_needed:.0f} for order "
                  f"{FD_space_order}).")
    return ppw


def check_pml_width_against_order(pml, FD_space_order: int, engine: str = '') -> None:
    """Refuse an absorbing layer thinner than the stencil that has to reach through it.

    WHY THIS EXISTS: ``PMLParams`` validates that ``width`` is a non-negative integer and nothing
    more -- it cannot do more, because the dataclass never sees the spatial order. So an 8-cell
    CPML under a 22nd-order stencil (half-stencil reach 11) is accepted and the run COMPLETES:
    the outer taps of the stencil sample cells that lie outside the layer, the absorber leaks,
    and the reflections arrive late and small. Nothing raises. The artefacts look like structure,
    which is the same failure mode ``check_grid_dispersion`` exists for one screen above.

    Worse for a test suite: two arms built the same wrong way still compare BITWISE EQUAL, so a
    comparison gate stays green while saying nothing about the configuration it claims to cover.
    That is how this was found -- the 2026-09-28 poststack bitwise gate ran ``W_PML = 8`` at order
    22 and passed.

    THE THRESHOLD is the stencil's reach, ``space_order // 2`` -- the library's own definition,
    reused rather than re-derived (see ``common/forward_utils.py``: "the threshold is
    EXACTLY ``space_order // 2`` -- the reverse stencil's reach").

    CHECKED ONLY when an absorber was actually requested (``width > 0`` and a non-empty ``faces``).
    ``PMLParams(width=0, faces=())`` is the honest way to say "no absorbing layer", and its
    historical twin ``PMLParams(width=1, faces=())`` is still constructed by
    simulations/acoustic/forward.py; a guard that refused either would break the very call it is
    meant to protect.

    RAISES, unlike ``check_grid_dispersion`` which only warns. The difference is deliberate: a
    deliberately under-resolved grid is a legitimate experiment, a too-thin absorber is not. User
    ruling, 2026-09-29.

    Scope note (2026-09-29): called from MaxwellDevito only in this batch; the other five engines
    have the identical construction-time shape and are scheduled separately -- one call each, no
    second implementation.
    """
    if pml is None:
        return
    width = int(getattr(pml, 'width', 0) or 0)
    faces = tuple(getattr(pml, 'faces', ()) or ())
    if width <= 0 or not faces:
        return                      # "no absorbing layer" -- the sentinel, deliberately exempt
    reach = max(1, int(FD_space_order) // 2)
    if width < reach:
        raise ValueError(
            f"{engine + ' ' if engine else ''}pml width={width} < stencil reach {reach} "
            f"(space_order={int(FD_space_order)}): the absorbing layer is thinner than the "
            f"half-stencil that reaches through it, so the outer taps sample cells outside the "
            f"layer and the absorber leaks silently -- two arms built this way still compare "
            f"bitwise-equal. Use width >= {reach}, or declare no absorber with "
            f"PMLParams(width=0, faces=()).")


def hilbert_fir_kernel(M):
    """Odd-length (2M+1) windowed FIR approximation of the Hilbert transform, used for the
    in-propagation SPATIAL Hilbert along z. Ideal Hilbert impulse response is h[k]=0 for even
    k and 2/(pi*k) for odd k; a Hamming window tapers the truncation ripple. Larger M -> more
    accurate Hz but needs a larger field halo (space_order)."""
    k = np.arange(-M, M + 1)
    h = np.zeros(2 * M + 1, dtype=np.float64)
    odd = (k % 2) != 0
    h[odd] = 2.0 / (np.pi * k[odd])
    return h * np.hamming(2 * M + 1)


def avg2(arr, axis):
    """Radius-1 (two-point) average of a NODE array along `axis`, i.e. sample it at i+1/2.

    This is exactly the interpolation Devito performs when a NODE coefficient multiplies a field
    that lives at a staggered point (the generated C reads BOTH ``Ce_b[...][z+2]`` and
    ``[z+3]``). The last index has no i+1 neighbour and keeps its NODE value -- it sits on the
    outer wall, inside the absorbing layer, where the field is already dead.
    """
    a = np.asarray(arr, dtype=np.float64)
    out = a.copy()
    lo = [slice(None)] * a.ndim; lo[axis] = slice(0, -1)
    hi = [slice(None)] * a.ndim; hi[axis] = slice(1, None)
    out[tuple(lo)] = 0.5 * (a[tuple(lo)] + a[tuple(hi)])
    return out


def material_at_stagger(arr, shift, kind='harmonic'):
    """Sample a NODE material array at a Yee offset ``shift`` = (sx, sy, sz), each 0.0 or 0.5.

    A staggered field must see the material AT ITS OWN LOCATION. Feeding it the NODE value of the
    same index displaces the material by half a cell, which shows up as a mis-registered interface
    (measured: a dx-independent 0.25-1.0 cell shift of the reflection, and 7-107% trace error for a
    vertical dipole over a horizontal interface -- see test_devito_material_interface_QC/).

    ``kind='harmonic'`` for eps/mu -- and that is not a taste: the other solvers hold the NODE
    coefficient 1/eps (or dt/eps) and let Devito average IT, and

        dt / harmonic_mean(eps)  ==  dt * (1/eps1 + 1/eps2)/2  ==  mean(dt/eps1, dt/eps2)

    so a harmonic mean of eps here reproduces their effective material EXACTLY (bit-for-bit when
    sigma == 0). ``kind='arithmetic'`` for conductivities, which enter the update additively.
    """
    out = np.asarray(arr, dtype=np.float64)
    if kind == 'harmonic':
        out = 1.0 / out
    for axis, s in enumerate(shift):
        if s:
            out = avg2(out, axis)
    return 1.0 / out if kind == 'harmonic' else out

__all__ = [
    # CPML / damping profiles
    "damping_profile", "compute_cpml_1d_arrays", "pin_unpaired_plus_sample",
    # PML subdomain geometry
    "PMLSubDomain", "InteriorSubDomain", "PMLFieldRegion", "build_pml_field_regions",
    # source / receiver term builders
    "gaussian_source_functions", "initial_field", "expand_line_source",
    "build_source_terms", "build_receiver_terms",
    # execution + snapshot streaming (MPI-aware)
    "run_and_stream", "mpi_stitch_wavefield", "mpi_gather_receiver_data",
    "local_global_columns", "place_gathered_columns", "local_field_decomposition",
    "rank_local_memory_storage", "rank_local_scope", "refuse_global_snapshot_under_mpi",
    "record_rank_local_boxes",
    # asynchronous boundary-band I/O
    "AsyncChunkWriter", "AsyncChunkReader",
    # Hilbert wavefield decomposition (used by forward AND adjoint, any engine)
    "hilbert_fir_kernel",   # build_direction_receivers lives in maxwell/direction_separation.py (Maxwell-specific)
    # staggered-material averaging (Yee-style engines: maxwell, elastic)
    "avg2", "material_at_stagger", "auto_gaussian_sigma",
    # setup guards
    "check_grid_dispersion", "check_pml_width_against_order", "resolve_storage_dtype",
    "storage_request_dtype",   # O113: the reconstruction routes' storage-precision rule
    # exact adjoint propagation (G^T): the time-reversal operator J + the shared verb
    
    # on-the-fly DFT: the frequency the leapfrog actually realises
    "omega_eff",
]










































def local_field_decomposition(field, field_shape):
    """``(global_offsets, local_shape)`` of the slab of ``field`` this rank owns -- or None.

    None means "not distributed", and every caller then behaves exactly as it did before MPI
    entered the picture, which is what keeps the single-rank path bit-identical.

    Under MPI a devito ``Function``'s ``.data`` is the rank-LOCAL block, while ``field_shape``
    (the padded active shape the engines pass around) is GLOBAL. Anything that sizes a buffer
    from the latter and fills it from the former is broken by construction -- that was audit #29
    for the boundary band and the same defect in :class:`PackedCheckpointStore`, which died with
    ``could not broadcast (197173,) into (389017,)``, 389017 being 73^3.

    ``local_indices`` is where devito records the split: for a grid Function it is one global
    slice per dimension (a TimeFunction carries the time dimension first, hence the tail slice).
    Measured, 2 ranks on a 12^3 grid::

        rank 0  (slice(0, 6),  slice(0, 12), slice(0, 12))
        rank 1  (slice(6, 12), slice(0, 12), slice(0, 12))
    """
    if GLOBAL_SIZE == 1:
        return None
    li = getattr(field, 'local_indices', None)
    if not li:
        raise RuntimeError(
            f"{type(field).__name__} '{getattr(field, 'name', '?')}' exposes no `local_indices`, "
            f"so the rank-local extent of its data is unknown and a checkpoint store cannot be "
            f"sized correctly. (devito changed its Function API.)")
    spatial = tuple(li)[-len(field_shape):]
    return (tuple(int(s.start) for s in spatial),
            tuple(int(s.stop) - int(s.start) for s in spatial))












def parse_boundary_condition(pml, boundary_condition):
    """Normalize the (pml=, boundary_condition=) keyword pair for the engines whose only
    boundary class is ``PMLParams``: acoustic, elastic, elastic-TTI and telegrapher. Returns
    the one PMLParams or None.

    The shared layer holds only what EVERY engine implements (user ruling 2026-10-03, O103).
    An engine with a boundary class of its own -- ``RigidWallParams`` and ``FreeSurfaceParams``
    of the variable-density acoustic engine, ``PECParams`` of the Maxwell engine -- defines
    that class in its own module, picks it out of the list itself and parses the rest; this
    parser refuses anything but PMLParams by name, so an object handed to the wrong engine is
    an error that names what the engine accepts, never a wall silently left out (the raw
    truncation reflects with the WRONG sign on every '+' face -- an error that looks like
    geology).

    ``pml=X`` is the single-PML shorthand for ``boundary_condition=[X]``; the two keywords
    are mutually exclusive. A ``boundary_condition`` list holds at most one PMLParams. No face
    may be claimed twice; faces left unclaimed keep the raw staggered truncation, which is not
    a clean wall, and draw a warning.
    """
    from GeoHawk.containers import PMLParams
    ALL_FACES = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')

    if boundary_condition is None:
        return pml
    if pml is not None:
        raise ValueError("give pml= OR boundary_condition=, not both "
                         "(pml=X is shorthand for boundary_condition=[X]).")
    pmls = [b for b in boundary_condition if isinstance(b, PMLParams)]
    others = [b for b in boundary_condition if not isinstance(b, PMLParams)]
    if others:
        raise TypeError(f"boundary_condition accepts PMLParams entries only for this engine; "
                        f"got {[type(b).__name__ for b in others]}. RigidWallParams and "
                        f"FreeSurfaceParams belong to AcousticVDDevito, PECParams to MaxwellDevito.")
    if len(pmls) > 1:
        raise ValueError("boundary_condition may contain at most one PMLParams "
                         "(one PML spec covers any subset of faces).")
    claimed = {}
    for spec in pmls:
        for f in spec.faces:
            if f in claimed:
                raise ValueError(f"face {f!r} is claimed twice ({claimed[f]} and "
                                 f"{type(spec).__name__}); each face may have at most "
                                 f"one boundary condition.")
            claimed[f] = type(spec).__name__
    uncovered = [f for f in ALL_FACES if f not in claimed]
    if uncovered:
        warnings.warn(
            f"boundary_condition leaves faces {uncovered} unclaimed; they keep the raw "
            f"staggered truncation, which is not a clean absorbing or conductor wall.",
            UserWarning)
    return pmls[0] if pmls else None



# PERMANENT ALIASES (rule 8). These two were renamed on 2026-08-16 -- they are generic async
# chunk I/O over a memmap (`run_and_stream` uses the writer for SNAPSHOT streaming, which has
# nothing to do with bands), and the old names were the only reverse dependency from the rest of
# this module into the reconstruction family. The names predate today, so unlike the same-day
# renames they keep aliases forever; they are deliberately NOT in __all__, so new code picks up
# the accurate names.
AsyncBandWriter = AsyncChunkWriter
AsyncBandReader = AsyncChunkReader

# The reverse-time reconstruction family that devito_utils used to re-export lives, since WRU-SPLIT,
# in simulations/common/forward_utils.py (what a forward run stores) and
# simulations/common/wavefield_reconstruction.py (the backward march that reads it).


def check_slab_psi_mpi_topology(devito_grid, pml_faces, labels):
    """RETIRED CONTRACT (2026-08-31): every MPI topology is accepted for slab-psi (type2).

    History: from 2026-08-23 to 2026-08-31 this function REFUSED any decomposition that
    split a PML-carrying axis more than twice, because the middle-form Inc regions paid a
    measured 12-200x throughput collapse on the OpenACC backend whenever a rank's local
    range was empty (forensic ledger: LXU_CG2026/paper_runs/6_performance/
    MPI_3RANK_COLLAPSE.md). The anchored-Inc fix (AnchoredPMLIncRegion, campaign
    2026-08-31, same ledger: "repair attempt #2") removed the middle form from every engine and
    the pathology with it -- verdict matrix on 3x RTX8000, 640^3, x- face, 20 steps:
    type2-middle 60.5 s vs type2-anchored 3.9 s vs type1 5.12 s, with the 2-rank healthy
    tier unchanged (5.33 s both) and fields bit-identical. The refusal therefore has no
    remaining referent.

    The function survives as an explicit ACCEPTANCE seam: it is still called at every
    slab-layout grid build, and test_slab_psi_topology_accepts_any_split pins the new
    contract (a re-introduced refusal turns that test red). It intentionally checks
    nothing -- if a future backend regresses, put the new measured contract here and flip
    the test back with its ledger entry.
    """
    return


# --- O129: the rank-split contract for absorbing layers (PERMANENT, user ruling 2026-10-06) -------

def _pml_layer_extents(devito_grid):
    """Every absorbing layer the grid's own SubDomains declare, as {(axis, side): thickness}.

    Read from the regions themselves (PMLSubDomain, AnchoredPMLIncRegion, the left/right parts of
    PMLFieldRegion), so each engine's own '+'-face extra cell is included without this function
    knowing about it; the widest region per face wins."""
    out = {}
    for sd in getattr(devito_grid, '_subdomains', ()):
        if isinstance(sd, PMLSubDomain):
            items = [(sd.axis, sd.side, sd.pml_width)]
        elif isinstance(sd, AnchoredPMLIncRegion):
            items = [(sd.axis, sd.side, sd.thickness)]
        elif isinstance(sd, PMLFieldRegion):
            items = [(ax, spec[0], spec[1]) for ax, spec in sd._spec.items()
                     if spec[0] in ('left', 'right')]
        else:
            continue
        for ax, side, t in items:
            if int(t) > 0:
                out[(int(ax), side)] = max(int(t), out.get((int(ax), side), 0))
    return out


def stencil_read_radius(eqs, devito_grid):
    """{axis index: the largest distance, in whole cells, at which any of ``eqs`` reads a field
    along that axis} -- computed from the equations themselves, not from space_order.

    Each equation's derivatives are expanded (``Eq.evaluate``) and every function access
    ``f(..., e, ...)`` is measured against that function's OWN reference position along the axis
    (``indices_ref``: ``d`` for a node field, ``d + h_d/2`` for one staggered along d), so the
    offset is the memory-index offset the generated code reads; a residual half cell is rounded
    up. Offsets that are not numbers are slab-psi storage shifts (a right-face slab Function
    indexed ``d - (d_M - thickness + 1)``): same-point reads, not stencil reach."""
    import sympy
    from devito.symbolics import retrieve_functions
    from devito.types import Dimension
    roots = list(devito_grid.dimensions)
    radius = {i: 0 for i in range(len(roots))}
    for eq in eqs:
        ev = eq.evaluate
        for f in retrieve_functions([ev.lhs, ev.rhs]):
            refs = getattr(getattr(f, 'function', f), 'indices_ref', None)
            for pos, idx in enumerate(getattr(f, 'indices', ())):
                dims = [s for s in idx.free_symbols if isinstance(s, Dimension) and not s.is_Time]
                if len(dims) != 1:
                    continue
                d = dims[0]
                root = getattr(d, 'root', d)
                if root not in roots:
                    continue
                ref = refs[pos] if refs is not None and pos < len(refs) else d
                ref = ref.subs({s: d for s in ref.free_symbols if isinstance(s, Dimension)
                                and getattr(s, 'root', s) is root})
                off = sympy.simplify((idx - ref) / root.spacing)
                if off.is_number:
                    i = roots.index(root)
                    radius[i] = max(radius[i], int(sympy.ceiling(abs(off))))
    return radius


def _layer_split_ok(n, side, t, ranges, r):
    """True when every rank's local range [lo, hi] on this axis either holds no cell of the layer,
    or holds the WHOLE layer with its inner edge at least ``r`` cells from the rank's inward
    boundary (r = the stencil read radius; O129). Nothing else is safe: a local-SubDimension loop
    reads a stale halo within r cells of a rank boundary, and its writes there never reach the
    neighbour's halo."""
    first, last = (0, t - 1) if side == 'left' else (n - t, n - 1)
    for lo, hi in ranges:
        if hi < first or lo > last:
            continue
        if not (lo <= first and hi >= last):
            return False
        if side == 'left' and hi - last < r:
            return False
        if side == 'right' and first - lo < r:
            return False
    return True


def check_pml_layers_rank_split(devito_grid, eqs):
    """Refuse an MPI decomposition that puts any cell of an absorbing layer within the stencil read
    radius of a rank boundary (O129; a PERMANENT contract, user ruling 2026-10-06).

    Why: the CPML regions are LOCAL (end-anchored) SubDimensions. Devito places no halo exchange
    before a loop over a local SubDimension (its reads near a rank boundary see the previous
    exchange's halo) and does not count its writes when it schedules an exchange (the neighbour
    receives the uncorrected layer cells). Either gives silently wrong results -- 1e-7 .. 1e-3
    relative to one rank, every engine, cpml_type1/2/3, on any decomposed axis. No equation order
    avoids it: Devito schedules by data dependence, and the recursions only READ the field
    (evidence GPR_FWI_WORKSPACE/evidence_O129_pml_mpi_split/, pure-Devito reproduction
    pure_devito/repro_local.py, z-split readings fix/range2/).

    The safe condition, per decomposed axis and rank: the rank holds none of the layer, or all of
    it with its inner edge at least R cells from the rank's inward boundary, where R is the
    stencil read radius of ``eqs`` along that axis (:func:`stencil_read_radius`; space_order/2 for
    first-derivative staggered stencils). Measured, the error vanishes one cell earlier, at
    space_order/2 - 1 (acoustic_vd and elastic, orders 4 and 8, split along x and along z:
    evidence rscan/R_summary.txt) -- a staggered first derivative reaches only space_order/2 - 1
    whole cells on one side -- so R is conservative by one cell, deliberately: it is derived from
    the equations, not fitted to one stencil shape. The decomposition is read from the grid's distributor --
    the ACTUAL topology, never DEVITO_TOPOLOGY, which Devito silently ignores when its length does
    not match the grid's dimension count. Every rank reaches the same verdict, so all raise
    together (none is left waiting in a collective)."""
    dist = getattr(devito_grid, 'distributor', None)
    if dist is None or getattr(dist, 'nprocs', 1) <= 1:
        return
    layers = _pml_layer_extents(devito_grid)
    if not layers:
        return
    split_axes = {ax for (ax, _s) in layers
                  if len([a for a in dist.decomposition[ax] if len(a)]) > 1}
    if not split_axes:
        return
    radius = stencil_read_radius(eqs, devito_grid)
    shape = devito_grid.shape
    lines = []
    for ax in sorted(split_axes):
        n = int(shape[ax])
        r = radius[ax]
        ranges = [(int(a[0]), int(a[-1])) for a in dist.decomposition[ax] if len(a)]
        here = {s: t for (a, s), t in layers.items() if a == ax}
        bad = [(s, t) for s, t in sorted(here.items()) if t < n and not _layer_split_ok(n, s, t, ranges, r)]
        if not bad:
            continue
        safe = [k for k in range(1, min(n, 16) + 1)
                if all(_layer_split_ok(n, s, t, [(int(c[0]), int(c[-1]))
                                                 for c in np.array_split(np.arange(n), k)], r)
                       for s, t in here.items() if t < n)]
        dname = devito_grid.dimensions[ax].name
        for s, t in bad:
            lines.append(f"  axis {ax} ('{dname}', {n} cells, split {ranges}): the {s} absorbing "
                         f"layer ({t} cells) is not inside one rank with {r} interior cells "
                         f"(the stencil read radius) between it and the rank boundary.")
        lines.append(f"  axis {ax}: equal splits that are safe use {safe} ranks along it.")
    if lines:
        raise ValueError(
            "This MPI decomposition puts absorbing (CPML) layer cells within the stencil read "
            "radius of a rank boundary; the solver would give silently wrong results there "
            "(O129).\n" + "\n".join(lines) + "\n"
            "Safe condition: on every decomposed axis, each rank must hold either none of a layer, "
            "or the whole layer with at least R interior cells between its inner edge and the rank "
            "boundary (R = stencil read radius). Change the number of ranks or the topology "
            "(Grid / Distributor topology; DEVITO_TOPOLOGY is ignored unless its length matches "
            "the grid), or the model size or layer width.")
