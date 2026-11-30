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

"""Reverse-time SOURCE-WAVEFIELD RECONSTRUCTION -- physics-agnostic machinery, every engine.

Split out of ``devito_utils.py`` on 2026-08-16: it was 1,225 lines of a 4,300-line module and,
measured with a call graph before the move, it called NOTHING else in that module -- a clean,
one-directional cut. The relocation is VERBATIM (every definition byte-identical, gated by a
source comparison against the pre-split file), because a move and an edit cannot be told apart
in a green regression.

Two routes reconstruct a forward source wavefield backwards in time; every engine needs the same
scaffolding for both. The physics stays in the engine layers -- everything here is geometry,
storage and scheduling.

  'band'        Yang, Gao & Wang (2014), Computers & Geosciences 68, 64-72. The forward saves a
                thin shell ("effective boundary") at every level; the reverse marches the EXACT
                ALGEBRAIC INVERSE of the forward stencil with the absorbing boundary switched
                OFF, restoring the shell each step. The interior is bit-reversible, so it
                reconstructs to round-off.
  'checkpoint'  Griewank & Walther (2000) Algorithm 799 / Symes (2007) Geophysics 72(5). The
                forward captures a few full states; the reverse RE-RUNS the forward between
                them -- bit-identical to the forward, and immune to dissipation the inverse
                route would amplify.

They share this module rather than getting one each because the HYBRID verb uses BOTH (a band
reverse march reseeded from checkpoint frames); splitting them would tear that route in half.

Riding on the band is a third mode: DECIMATED stores, where the shell is written below the CFL
rate and interpolated back (Yang, Brossier & Virieux 2016). A SECOND MODE, never a replacement:
a dense band reconstructs to round-off and a decimated one cannot.

WHERE THE PIECES LIVE (WRU-SPLIT, 2026-10). This module is the BACKWARD half: the reverse march
through a stored band, the check that a store matches what the reverse expects (the manifest),
reading and interpolating a decimated band, the checkpoint schedule (revolve), and -- further
down -- the one-point strip route (Mulder 2018). What the FORWARD run writes for these routes
(the band save loop, the band width, the strip settings, the seeds, the manifest, the checkpoint
capture) is in ``forward_utils.py`` of this folder, because a release that ships forward
modelling alone still writes those stores. The address of a band store on disk (its
"identity"), which only the time-domain Jacobians use, is in ``jacobian_time.py`` of this folder.

LAYERING: imports devito + numpy + GeoHawk.mpi_init/containers + ``devito_utils`` +
``common/forward_utils`` only, never an engine module. Nothing re-exports these names: import
them from this module.

THE ONE-POINT STRIP ROUTE
-------------------------
Rebuild the source wavefield backwards in time from ONE stored layer of grid points (Mulder 2018).

Imaging and gradients need the source wavefield p(x, t) at every time step, but in reverse
time order (they are combined with the receiver-side field, which runs backwards). Storing
p everywhere at every step is far too much memory, so the library re-computes it: run the
leapfrog update backwards from the last two time levels, and feed in, at every step, the values
that the backward run cannot compute itself -- the field next to the absorbing layer, where
the backward run would be unstable. This file implements the cheapest version of that idea:
only ONE ring of grid points (a "strip", the one-point-thick layer just inside the absorbing
layer) is stored at every step, and the values outside it that the stencil needs are
recovered from the wave equation itself. Used by the constant-density acoustic and the
telegrapher engines (route 'strip' of their reconstruction verbs). Glossary:
*reconstruction (source wavefield)* (docs/GLOSSARY.md); the other routes
(thicker stored band, checkpoints) are in the first half of this module.

Physics
-------
The engines march the second-order wave equation p_tt = v^2 Laplacian(p) + s with the leapfrog

    p[n+1] = 2 p[n] - p[n-1] + dt^2 v^2 Lap(p[n]) + S[n],

where p is pressure (acoustic, Pa) or the electric field (telegrapher, V/m), v the wave speed
(m/s), dt the time step (s), Lap the finite-difference Laplacian and S[n] the injected source
term. Solved for the OLDER level it runs backwards exactly:

    p[n-1] = 2 p[n] - p[n+1] + dt^2 v^2 Lap(p[n]) + S[n].

Near the strip, Lap needs points OUTSIDE it (in the absorbing layer) that were not stored.
Mulder's observation: on the strip, the same wave equation gives the second derivative across
the strip from quantities known along it,

    d2p/dn2 = (1/v^2) d2p/dt2 - (second derivatives along the strip),

and repeating this gives the 4th, 6th, ... derivatives across the strip. Here these are taken
with the scheme's own finite-difference operators, so the relation holds exactly for the
discrete field (measured to 2.6e-17), not only approximately. The even derivatives across the
strip are thus known from the stored time series; the odd ones are fitted to the field just
inside; together they give a polynomial (Taylor) extrapolation of the few points outside the
strip that the stencil reaches. The march then takes one backward step and overwrites the strip
with its stored values.

Contents
--------
composed_d2_weights   the second-derivative stencil of the acoustic (split, staggered) scheme
strip_reverse_scalar  the backward march itself

Why it is done this way
-----------------------
* Memory: the store is the strip only, 8 * (nt + 1) * n_strip bytes in float64, plus the
  per-face derivative series (Mt + 1 copies of each face) and three full frames of the active
  grid. Nothing of size (nt + 1) x (number of grid points) is ever allocated.
* Plain numpy on the CPU: correctness first. Frames live in host memory; there is no GPU or
  device-buffer output, and the run time is CPU-bound.
* The strip code uses numpy and the strip helpers of this module and common/forward_utils.py only --
  no Devito, no engine module -- so it cannot touch the absorbing-layer memory variables of a
  simulation; its only inputs are the stored strip and the arrays passed in.

Pitfalls
--------
* Point source exactly on a grid node only: the backward run re-injects the forward source at
  one node. The two engines' strip routes refuse a source off a node.
* The march extrapolates past ALL faces of the active grid, i.e. it assumes an absorbing
  layer of pml_width cells on every face, and needs pml_width >= the stencil half-width
  (`reach`; checked here). No free-surface or rigid-wall face.
* Lossless only: both engines call this with gamma = 0. The telegrapher refuses a model with
  conductivity sigma != 0 before calling it, unless the user sets allow_lossy=True (then the
  backward run is still the loss-free one).
* Single process only: the strip store is refused under MPI when it is written.

References
----------
W. A. Mulder (2018), Geophysics 83(1), T31-T38.

Notes for maintainers
---------------------
* numpy v1 = correctness-first landing of the validated Phase A algorithm (STRIP_BOUNDARY_PLAN.md;
  test_devito_strip_boundary/RESULTS.md, workspace files outside this repository). The in-operator
  Devito version (exterior-ring Eqs fed per chunk) is the registered follow-up.
* Mulder's eq. 2 as a discrete identity under the scheme's own operators: gate A3, 2.6e-17.
* Memory formula: the second read caught a v0 dense transient of (nt+1)*N^d that would have been
  19 GiB at 801^2 / nt = 4000.
* gamma: written for the telegrapher as gamma = (sigma/eps)*dt/2 folded into the time-row
  combination (lossy identity re-verified at 3.4e-17, gate A10-id; loss immunity of the
  field-proportional error measured flat to sigma*T/eps = 30, handoff 3.2). Neither engine passes
  gamma != 0 today.
* The "can it produce a positive" probe of the second read: `import devito` anywhere in this file
  would be the red.
"""
import numpy as np

from GeoHawk.simulations.common.forward_utils import (
    boundary_band_mask, strip_line_mask, STRIP_SUPPORTED_ORDERS)
import os
from GeoHawk.simulations.devito_utils import AsyncChunkReader
from GeoHawk.mpi_init import collective_guard
from GeoHawk.simulations.common.forward_utils import (
    band_dense_margin, band_interp_grid, band_shell_reach, band_stored_levels, kaiser_sinc_weights,
    refuse_strip_under_mpi, strip_extension_default, strip_inset_default, validate_strip_params)

# staggered first-derivative coefficients (node->half), orders 2..8; the scheme's Laplacian is
# the COMPOSITION of two of these per axis (reach so-1 -- the measured acoustic shell table),
# so the strip machinery must use the composed weights, not the plain central ones.
_STAG1 = {2: [-1.0, 1.0],
          4: [1 / 24, -27 / 24, 27 / 24, -1 / 24],
          6: [-3 / 640, 25 / 384, -75 / 64, 75 / 64, -25 / 384, 3 / 640],
          8: [5 / 7168, -49 / 5120, 245 / 3072, -1225 / 1024, 1225 / 1024,
              -245 / 3072, 49 / 5120, -5 / 7168]}


# the tables and the validator's clause 5 are locked to the same tuple: a mismatch is an
# import-time error, not an end-of-forward KeyError (second read, P1-b follow-through).
if tuple(sorted(_STAG1)) != tuple(STRIP_SUPPORTED_ORDERS):
    raise ImportError(f"strip stencil table orders {sorted(_STAG1)} != STRIP_SUPPORTED_ORDERS "
                      f"{STRIP_SUPPORTED_ORDERS}")


def composed_d2_weights(space_order):
    """Return the second-derivative stencil of the acoustic engine's staggered scheme, times h^2.

    The acoustic engine takes a first derivative from the nodes to the half-cell points and a
    second one back to the nodes; the resulting second-derivative stencil is the first-
    derivative stencil convolved with itself. Its half-width ("reach") is space_order - 1, wider
    than a plain central second derivative (space_order / 2), so the strip extrapolation must
    use these weights for the acoustic engine.

    Parameters
    ----------
    space_order : int
        Finite-difference order, 2, 4, 6 or 8.

    Returns
    -------
    numpy.ndarray, float64, shape (2 * space_order - 1,)
        Weights w such that d2p/dx2 ~ sum_j w_j p[i + j - reach] / h^2 (dimensionless).

    Raises
    ------
    ValueError
        For an order without a stencil table (use the shell band or checkpoint route).
    RuntimeError
        If the composed reach is not space_order - 1 (corrupted table).

    Examples
    --------
    >>> composed_d2_weights(2).tolist()
    [1.0, -2.0, 1.0]
    """
    so = int(space_order)
    if so not in _STAG1:
        raise ValueError(f"strip: no staggered stencil table for space_order={so} "
                         f"(orders {', '.join(map(str, STRIP_SUPPORTED_ORDERS))}); use the shell "
                         f"band or checkpoint route.")
    c = np.asarray(_STAG1[so], dtype=np.float64)
    w = np.convolve(c, c)
    if (len(w) - 1) // 2 != so - 1:
        raise RuntimeError("composed weight reach != space_order-1 -- table corrupted")
    return w


_CENTRAL2 = {2: [1.0, -2.0, 1.0],
             4: [-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12],
             6: [1 / 90, -3 / 20, 3 / 2, -49 / 18, 3 / 2, -3 / 20, 1 / 90],
             8: [-1 / 560, 8 / 315, -1 / 5, 8 / 5, -205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560]}


if tuple(sorted(_CENTRAL2)) != tuple(STRIP_SUPPORTED_ORDERS):
    raise ImportError("strip central stencil table orders != STRIP_SUPPORTED_ORDERS")


def strip_reverse_scalar(*, bw, band, seeds, active_shape, spacing, pml_width, dt, vel2,
                         space_order, src_idx, src_wave, src_scale, gamma=0.0,
                         d2_kind='composed', save_times=None, start_level=None, stop_level=0,
                         reverse_step_callback=None, engine=''):
    """March the wavefield backwards in time from the two last levels, using the stored strip.

    Works on the ACTIVE padded grid: the axes of length > 1, absorbing layers included. The
    update is the one in the module docstring; at each step the points outside the strip are
    extrapolated from the derivative series, one backward leapfrog step is taken, the source
    term is added back, and the strip is overwritten with its stored values.

    Parameters
    ----------
    bw : band settings object
        Read for strip_time_derivs (Mt, the number of even derivative orders used),
        strip_interior (ni, interior points used in the fit), strip_extension and strip_inset.
    band : numpy.ndarray, shape (nt + 1, n_strip)
        Stored strip values at every time level, in the column order of the ring mask
        (``strip_line_mask``).
    seeds : tuple of two arrays, shape active_shape
        (p[SL], p[SL - 1]): the two latest levels to start from.
    active_shape : tuple of int
        Shape of the active padded grid.
    spacing : tuple of float, m
        Grid spacing of each active axis.
    pml_width : int
        Absorbing-layer thickness in cells (must be >= the stencil reach).
    dt : float, s
        Time step.
    vel2 : numpy.ndarray, (m/s)^2, shape active_shape
        Squared wave speed.
    space_order : int
        Finite-difference order (2, 4, 6 or 8).
    src_idx : tuple of int
        Grid indices (active axes) of the source node.
    src_wave : numpy.ndarray, shape (nt,), or None
        Source wavelet, in the unit the engine injects.
    src_scale : float
        The forward run's injection factor dt^2 * v^2(source) / dV, passed by the engine so that
        the forward and backward runs use the same number.
    gamma : float
        Loss term (dimensionless). Both engines pass 0 (see Pitfalls of the module).
    d2_kind : {'composed', 'central'}
        'composed' = the acoustic split staggered Laplacian (reach space_order - 1);
        'central' = the plain central Laplacian of the telegrapher (reach space_order / 2).
    save_times : iterable of int, optional
        Time levels to return.
    start_level : int, optional
        SL, the level of seeds[0]; default nt.
    stop_level : int
        The march stops when it reaches this level (default 0).
    reverse_step_callback : callable, optional
        Called as f(level, field) after every backward step.
    engine : str
        Engine name, used in error messages.

    Returns
    -------
    dict
        'frames' {level: array, shape active_shape} for the requested save_times, 'route'
        'strip', 'strip_time_derivs' Mt, 'strip_interior' ni.

    Raises
    ------
    ValueError
        Unsupported space_order or d2_kind; pml_width smaller than the stencil reach; a declared
        strip geometry that does not match the number of stored columns.
    """
    nd = len(active_shape)
    P = int(pml_width)
    so = int(space_order)
    # the reach IS the engine's second-derivative structure: 'composed' (split staggered
    # scheme, acoustic) reaches so-1; 'central' (plain .laplace, telegrapher) reaches so/2.
    if so not in STRIP_SUPPORTED_ORDERS:
        raise ValueError(f"{engine} strip: space_order={so} has no stencil table (orders "
                         f"{', '.join(map(str, STRIP_SUPPORTED_ORDERS))}); use the shell band or "
                         f"the checkpoint route.")
    if d2_kind == 'composed':
        wbase = composed_d2_weights(so)
    elif d2_kind == 'central':
        wbase = np.asarray(_CENTRAL2[so], dtype=np.float64)
    else:
        raise ValueError(f"{engine} strip: d2_kind must be 'composed' or 'central', got {d2_kind!r}")
    reach = (len(wbase) - 1) // 2
    if P < reach:
        # exterior ring index P-m would go NEGATIVE and numpy would wrap it to the far face:
        # a silent contamination, so it is refused here (second read, P2).
        raise ValueError(f"{engine} strip: pml_width={P} < stencil reach {reach}; the exterior "
                         f"ring needs at least `reach` absorbing cells on every face.")
    Mt, ni = int(bw.strip_time_derivs), int(bw.strip_interior)
    nt = band.shape[0] - 1
    SL = int(nt if start_level is None else start_level)
    save_times = set(int(t) for t in (save_times or []))
    w2 = [wbase] * nd
    ext = int(getattr(bw, 'strip_extension', 0) or 0)                 # O19: stored line extension
    ins = int(getattr(bw, 'strip_inset', 0) or 0)                     # O21: ring inset from the model-zone edge
    mask = strip_line_mask(active_shape, P, ext, ins)
    P = P + ins            # from here on the strip geometry is measured from the INSET ring; the
                           # `reach` cells outside it are model-zone solution (the F1 mechanism)
    idx = np.argwhere(mask)
    # REGISTRATION SELF-CHECK 1 (O21 second read): the declared geometry (pml, extension, inset)
    # must reproduce the store's column count. The mask and every face expectation below are
    # derived from the SAME declared values, so they cannot catch a wrong declaration on their
    # own; the band's own width is the independent authority.
    if band.shape[1] != idx.shape[0]:
        raise ValueError(
            f"{engine} strip reverse: the declared strip geometry (pml_width {P}, extension {ext}, "
            f"inset {ins}) addresses {idx.shape[0]} ring points but the band holds "
            f"{band.shape[1]} columns -- the declared geometry does not match the store.")
    # scatter strip columns back onto the ring: build per-level accessor
    ring_pos = tuple(idx.T)

    # model-zone bounds per axis: [P, n-1-P]; faces = (axis, side)
    faces = [(a, s) for a in range(nd) for s in (-1, +1)]
    C, D = strip_extrap_ops(reach, Mt, ni)

    def face_index(a, s):
        return P if s < 0 else active_shape[a] - 1 - P

    # per-face strip series (nt+1, *face_shape) sliced DIRECTLY from the band by column maps
    # built once from `idx` -- never a dense (nt+1, *active_shape) transient (second read, P1-a).
    mz = tuple(slice(P, n - P) for n in active_shape)
    betas = {}
    for a, s in faces:
        fi = face_index(a, s)
        cols = np.nonzero(idx[:, a] == fi)[0]
        others = [b for b in range(nd) if b != a]
        # REGISTRATION SELF-CHECK (O21 second read): the order-2 exactness gates cannot see the
        # exterior geometry -- at reach 1 an interior point reads only the ring, never the
        # extrapolated exterior -- so an off-by-one between the stored ring (the mask) and the
        # face index this march uses would pass them silently. The face line the march expects
        # must be exactly the stored line: same count, same extent.
        _expect = int(np.prod([active_shape[b] - 2 * P + 2 * ext for b in others]))
        if cols.size != _expect:
            raise ValueError(
                f"{engine} strip reverse: face {('-', '+')[s > 0]} on axis {a} expects {_expect} stored "
                f"columns at index {fi} (pml {P - ins} + inset {ins}, extension {ext}) but the band "
                f"holds {cols.size} there -- the declared strip geometry does not match the store.")
        # the stored line is the model-zone face plus `ext` samples beyond each end (O19); the
        # beta series gets the whole line and returns the model-zone centre (n_model)
        face_shape = tuple(active_shape[b] - 2 * P + 2 * ext for b in others)
        coords = tuple(idx[cols][:, b] - (P - ext) for b in others)
        fs = np.zeros((nt + 1,) + face_shape)
        fs[(slice(None),) + coords] = band[:, cols]
        sel = [slice(None)] * nd
        sel[a] = fi
        # v^2 along the WHOLE stored line (model zone + the O19 extension into the PML zone,
        # where the padded grid carries the true material), so the beta series' scale matches
        # the line it is applied to
        v2f = np.asarray(vel2, dtype=np.float64)[tuple(sel)][
            tuple(slice(P - ext, active_shape[b] - P + ext) for b in others)]
        inv = spacing[a] ** 2 / (v2f * dt * dt)
        ratio2 = [spacing[a] ** 2 / spacing[b] ** 2 for b in others]
        b = strip_beta_series(fs, w2[a], inv, Mt, gamma=gamma, spacing_ratio2=ratio2)
        # the beta series ran on the EXTENDED face (line in 2-D, plane in 3-D); the reverse uses
        # the model-zone part only -- crop `ext` on both sides of every in-plane axis (O19)
        betas[(a, s)] = b[(slice(None), slice(None)) + tuple(slice(ext, n - ext) for n in face_shape)]

    p_next = np.asarray(seeds[0], dtype=np.float64).copy()
    p_cur = np.asarray(seeds[1], dtype=np.float64).copy()
    frames = {}
    if SL in save_times:
        frames[SL] = p_next.copy()
    if SL - 1 in save_times:
        frames[SL - 1] = p_cur.copy()
    dt2 = dt * dt
    interior = tuple(slice(P + 1, n - P - 1) for n in active_shape)
    for n in range(SL - 1, int(stop_level), -1):
        # --- exterior ring writes: extrapolate reach layers past each face ---
        for a, s in faces:
            fi = face_index(a, s)
            step = -s
            V = np.stack([np.take(p_cur, fi + step * (-j), axis=a)[
                tuple(mz[b] for b in range(nd) if b != a)] for j in range(-1, -ni - 1, -1)])
            bg = betas[(a, s)][:, n]
            Vf = V.reshape(ni, -1)
            bgf = bg.reshape(Mt + 1, -1)
            ext = (C @ Vf + D @ bgf).reshape((reach,) + bg.shape[1:])
            for m in range(1, reach + 1):
                sel = [slice(None)] * nd
                sel[a] = fi + s * m                      # m cells OUTWARD of the strip layer
                sub = p_cur[tuple(sel)]                  # integer index -> view, writes through
                sub[tuple(mz[b] for b in range(nd) if b != a)] = ext[m - 1]
        # --- composed Laplacian over the interior (strip layer excluded) ---
        lap = np.zeros_like(p_cur)
        for a in range(nd):
            lap += _conv_full(p_cur, w2[a], a) / spacing[a] ** 2
        p_prev = 2.0 * p_cur - (1.0 + gamma) * p_next + dt2 * np.asarray(vel2) * lap
        if src_wave is not None and n < len(src_wave):
            p_prev[tuple(src_idx)] += src_scale * float(src_wave[n])
        if gamma:
            p_prev /= (1.0 - gamma)
        out = np.zeros_like(p_prev)
        out[interior] = p_prev[interior]
        out[ring_pos] = band[n - 1]
        p_next, p_cur = p_cur, out
        if reverse_step_callback is not None:
            reverse_step_callback(n - 1, p_cur)
        if (n - 1) in save_times:
            frames[n - 1] = p_cur.copy()
    return {'frames': frames, 'route': 'strip', 'strip_time_derivs': Mt, 'strip_interior': ni}


def _conv_full(a, w, axis):
    """Apply the stencil ``w`` along ``axis`` where it fits entirely inside the array; zero elsewhere.

    Only the model zone is read afterwards, and its stencils already see the extrapolated
    points written outside the strip."""
    Hh = (len(w) - 1) // 2
    out = np.zeros_like(a)
    n = a.shape[axis]
    sl_out = [slice(None)] * a.ndim
    sl_out[axis] = slice(Hh, n - Hh)
    acc = None
    for j, wj in enumerate(w):
        sl = [slice(None)] * a.ndim
        sl[axis] = slice(j, j + n - 2 * Hh)
        term = wj * a[tuple(sl)]
        acc = term if acc is None else acc + term
    out[tuple(sl_out)] = acc
    return out


def run_chunked_reverse(*, band, n_chunk, max_pending, start_hi, stop_level,
                        cut_levels, per_step,
                        fill_band, fill_sources, seed_block, zero_extras,
                        apply_block, apply_step, on_step, at_block_bottom,
                        carry, on_block_start=None):
    """Engine-agnostic DESCENDING chunked reverse scheduler (wave 2 of the 2026-08-06
    dedup). Owns the shared machinery of the four engines' reverse reconstruct loops:
    the descending block table (cut so that every requested frame level and every
    hybrid segment seed lands ON a block boundary -- frames are grabbed at block
    bottoms, seeds applied at block tops; n_chunk stays the MAX block length), the
    :class:`AsyncChunkReader` prefetch window, and the per-block sequence. All physics
    and all result collection stay with the caller as closures:

      fill_band(seg, steps)      seg = band[lo:lo+steps] rows into the reverse receivers
                                 (row t of the buffer holds the quantities of level lo+t-1)
      fill_sources(lo, steps)    source rows -- ALIGNMENT IS ENGINE-SPECIFIC (leapfrog
                                 engines re-inject S^{lo+t-1}, 2nd-order engines S^{lo+t})
      seed_block(steps, ov)      write the block-top seed state (ov = the value returned
                                 by on_block_start, e.g. an exact checkpoint frame for
                                 hybrid re-seeding; None = carry the reconstructed state)
      zero_extras()              zero probes / receiver buffers before the applies
      apply_block(steps) /       the fast one-apply-per-block path / the per-step path
      apply_step(t)              (per_step=True only when a callback consumes every level)
      on_step(lvl, t)            per-step collection (trace sample, frame, callback)
      at_block_bottom(lo, steps) fast-path collection (probe rows -> trace, frame at lo)
      carry()                    capture the block-bottom state as the next block's seed

    Returns None -- every result flows through the closures into caller-owned state."""
    blocks = []
    hi = int(start_hi)
    stop_level = int(stop_level)
    cuts = set(int(c) for c in (cut_levels or ()))
    while hi > stop_level:
        steps = min(int(n_chunk), hi - stop_level)
        if cuts:
            below = [l for l in cuts if stop_level < l < hi]
            if below:
                steps = min(steps, hi - max(below))
        blocks.append((hi, hi - steps, steps))
        hi -= steps
    reader = AsyncChunkReader(band, max_pending=int(max_pending))
    bi = 0
    while bi < min(int(max_pending), len(blocks)):     # prime the prefetch window
        _h, _l, _s = blocks[bi]; reader.submit(_l, _l + _s); bi += 1
    for (hi, lo, steps) in blocks:
        seg = reader.get()                             # band[lo:lo+steps]
        if bi < len(blocks):                           # keep the window full
            _h, _l, _s = blocks[bi]; reader.submit(_l, _l + _s); bi += 1
        fill_band(seg, steps)
        fill_sources(lo, steps)
        seed_block(steps, on_block_start(hi) if on_block_start is not None else None)
        zero_extras()
        if per_step:
            for t in range(steps, 0, -1):
                apply_step(t)
                on_step(lo + t - 1, t)
        else:
            apply_block(steps)
        at_block_bottom(lo, steps)
        carry()
    reader.shutdown()


def strip_extrap_ops(reach, Mt, ni):
    """Extrapolation operators: exterior value at m cells past the strip (m = 1..reach) is
        C[m-1, :] @ (interior values at 1..ni cells inside)  +  D[m-1, :] @ (beta_0..beta_Mt),
    with beta_k = h^{2k} (Dxx)^k p / (2k)! from `strip_beta_series`. C embeds the solve
    against the interior values (his eq. between 2 and 3: even coefficients given, odd + higher
    fitted); D carries the given-even part. Conditioning measured at cond~8e7 for (1,7):
    polynomial exactness to 4e-7 (gate A4); RAW extrapolation error is large by construction
    (the product factor -- gate A4a note) and is judged END TO END only."""
    k_g = list(range(0, 2 * Mt + 1, 2))
    k_u = list(range(1, 2 * Mt + 2, 2))
    nxt = 2 * Mt + 2
    while len(k_u) < ni:
        k_u.append(nxt)
        nxt += 1
    k_u = k_u[:ni]
    xi = np.arange(1, ni + 1, dtype=np.float64)
    A = np.stack([xi ** k for k in k_u], axis=1)
    G = np.stack([xi ** k for k in k_g], axis=1)
    mm = -np.arange(1, reach + 1, dtype=np.float64)
    Eu = np.stack([mm ** k for k in k_u], axis=1)
    Eg = np.stack([mm ** k for k in k_g], axis=1)
    Ainv = np.linalg.inv(A)
    return Eu @ Ainv, Eg - Eu @ Ainv @ G


def strip_beta_series(series, w2_inplane, inv_c2dt2, Mt, n_model=None, gamma=0.0,
                      spacing_ratio2=None):
    """beta_{2k}(t, *face) = h^{2k} (Dxx)^k p / (2k)! on a strip FACE, k = 0..Mt, via k
    applications of B = inv_c2dt2 * Dtt - Dinplane using the scheme's OWN operators -- under
    which Mulder's eq. (2) is a DISCRETE IDENTITY (2.6e-17 field-relative, gate A3), not an
    approximation. THE single implementation: `strip_reverse_scalar` (in this file) calls this for every face.

    series: (nt+1, *face_shape) -- a 1-D line (2-D runs) or a 2-D plane (3-D runs); when the
    line is longer than `n_model` the extra is an even extension and the centre `n_model`
    columns are returned (prototype geometry); with no extension (library CPML geometry) the
    in-plane stencils are END-CLAMPED by edge replication -- first order, localized at the
    corners, gated not assumed (plan B2 geometry note).
    w2_inplane: the engine's h^2-scaled second-derivative weights (composed staggered for the
    split-Laplacian acoustic scheme, plain central for telegrapher's .laplace).
    inv_c2dt2: h_n^2/(v^2 dt^2) on the face -- scalar or an array matching face_shape
    (heterogeneous v is pointwise exact for k=1, i.e. every M_t <= 1).
    gamma: the telegrapher's (sigma/eps)*dt/2 folded into the time row combination
    (Dtt + gamma*(p^{t+1}-p^{t-1})); 0 for acoustic. Lossy identity verified 3.4e-17 (A10-id).
    spacing_ratio2: h_n^2/h_b^2 per in-plane axis for anisotropic spacing (None = 1).
    Rows within Mt of t=0/nt are end-clamped (first order, gate A3e)."""
    from math import factorial
    w = np.asarray(w2_inplane, dtype=np.float64)
    Hh = (len(w) - 1) // 2
    S = np.asarray(series, dtype=np.float64)
    if S.ndim < 1:
        raise ValueError("strip_beta_series: series must be (nt+1, *face_shape)")
    nfa = S.ndim - 1
    ratios = [1.0] * nfa if spacing_ratio2 is None else list(spacing_ratio2)
    if len(ratios) != nfa:
        raise ValueError("spacing_ratio2 must have one entry per in-plane axis")
    out = np.zeros((Mt + 1,) + S.shape)
    out[0] = S
    G = S.copy()
    scale = np.asarray(inv_c2dt2, dtype=np.float64)
    for k in range(1, Mt + 1):
        d = np.zeros_like(G)
        if G.shape[0] >= 3:
            d[1:-1] = G[2:] - 2 * G[1:-1] + G[:-2]
            if gamma:
                d[1:-1] += gamma * (G[2:] - G[:-2])
            d[0], d[-1] = d[1], d[-2]                # record-end clamp (gate A3e)
        d *= scale                                   # broadcasts scalar or face array
        ip = np.zeros_like(G)
        for ax in range(nfa):
            n = G.shape[1 + ax]
            pad = [(0, 0)] * G.ndim
            pad[1 + ax] = (Hh, Hh)
            Gp = np.pad(G, pad, mode='edge')         # end clamp (corner treatment)
            sl = [slice(None)] * G.ndim
            acc = np.zeros_like(G)
            for j, wj in enumerate(w):
                sl[1 + ax] = slice(j, j + n)
                acc += wj * Gp[tuple(sl)]
            ip += ratios[ax] * acc
        G = d - ip
        out[k] = G / factorial(2 * k)
    if n_model is not None and S.ndim == 2 and S.shape[1] != int(n_model):
        ext = (S.shape[1] - int(n_model)) // 2
        out = out[:, :, ext:ext + int(n_model)]
    return out


# Fields a caller may leave as None and ADOPT from the store: only DERIVABLE DEFAULTS (caller
# None == "use the defaults", and capture pinned the resolved defaults into the manifest).
# IDENTITY fields -- components, seed_levels, and the engine field O15 adds -- must NEVER enter
# this tuple: adopting an identity is the same as not checking it, which is exactly the O15
# pathology (a 3-component acoustic_vd store read as a 1-component acoustic 'p' with no error).
# The assertion below is the executable form of that rule (lesson: rules become assertions).
_ADOPTABLE_DEFAULTS = ('strip_time_derivs', 'strip_interior')


# ONE source for "what is a store identity" (O15): the manifest fields the reverse must never
# adopt from the store and must hard-check against the CONSUMER's expectation. The content-
# address identity `BAND_IDENTITY_FIELDS` (common/jacobian_time.py) is the shot-level superset used
# for addressing; it must contain the engine/components pair, which the guards next to it
# enforces so the two lists cannot drift apart silently.
MANIFEST_IDENTITY_FIELDS = ('engine', 'components', 'seed_levels', 'material_folding',
                            'variant', 'dtype', 'shape', 'nt', 'strip_extension', 'strip_inset')


_IDENTITY_FIELDS = MANIFEST_IDENTITY_FIELDS


if set(_ADOPTABLE_DEFAULTS) & set(_IDENTITY_FIELDS):
    # `raise`, not `assert`: an assert is the one form of "executable rule" that `python -O`
    # deletes, and the second read showed exactly that (whitelist adopting 'components'
    # imported silently under -O). Same lesson as composed_d2_weights, applied consistently.
    raise RuntimeError("identity fields may never be adopted from a store -- see the O15 note above")


def _adopt_from_store(field, mine):
    """THE adoption rule, in one place so it can be gated directly: a caller value is taken
    from the store only when it is None AND the field is a derivable default. Identity fields
    return False even when None -- adopting an identity is not checking it (O15)."""
    return mine is None and field in _ADOPTABLE_DEFAULTS and field not in _IDENTITY_FIELDS


def validate_band_manifest(bw, grid, sim_dtype, engine='', require_seeds=True, space_order=None,
                           expect_components=None, expect_seed_levels=None,
                           expect_material_folding=None, expect_variant=None):
    """Collective front of :func:`_validate_band_manifest_local` (O136).

    The checks read per-rank files (each rank's band slab and seeds), so under MPI they can fail
    on some ranks only; the verdict is therefore taken collectively and every rank raises the same
    message. On one rank this is exactly the local validator, exception and message unchanged."""
    with collective_guard(f"validate_band_manifest({engine or 'band store'})"):
        return _validate_band_manifest_local(
            bw, grid, sim_dtype, engine=engine, require_seeds=require_seeds,
            space_order=space_order, expect_components=expect_components,
            expect_seed_levels=expect_seed_levels,
            expect_material_folding=expect_material_folding, expect_variant=expect_variant)


def _validate_band_manifest_local(bw, grid, sim_dtype, engine='', require_seeds=True,
                                  space_order=None, expect_components=None,
                                  expect_seed_levels=None, expect_material_folding=None,
                                  expect_variant=None):
    """Refuse to consume a band store that does not match this run (audit 2026-08-13, S2#9).

    The container docstring promised "the adjoint validates against them before trusting the
    store" since the band machinery landed; until 2026-08-13 no engine actually did -- every
    reverse checked only that the band FILE existed. Two silent-corruption paths follow from
    that: (a) a forward killed mid-run leaves the previous run's manifest next to a truncated
    band whose unwritten tail reads as zeros (open_memmap pre-allocates), so the reconstruction
    quietly returns zero fields for the missing levels; (b) a store from a different grid/nt/
    dtype is consumed with mis-indexed seeds and levels. Both now fail loudly here.

    The killed-forward case is closed by ORDER, not by checksums: `run_chunked_band_save`
    deletes the manifest BEFORE truncating the band and `fill_band_manifest` rewrites it only
    after the save completes, so manifest-present now implies band-complete."""
    mp = bw.manifest_path()
    if not os.path.exists(mp):
        raise FileNotFoundError(
            f"{engine} band store has no manifest: {mp}. Either the forward band save never ran "
            f"in this directory, or it was KILLED mid-run (the manifest is written only after "
            f"the band completes) -- any band/seeds files present are not trustworthy. Re-run "
            f"the forward band save.")
    ref = type(bw).load(mp)
    problems = []
    # --- STORE IDENTITY vs the CONSUMER (O15). Three hard checks. The store's own manifest is
    # never the reference for these -- that was the defect: a 3-component acoustic_vd store was
    # self-consistent and nobody compared it with the 1-component consumer. A LEGACY store (no
    # engine recorded) is NOT waved through: it is judged on components/seed_levels, which every
    # consuming engine states here. Refusals name the way out.
    _writer = str(getattr(ref, 'engine', '') or '')
    if engine and _writer and _writer != engine:
        raise ValueError(
            f"{engine} cannot reconstruct from a band store written by the {_writer!r} engine "
            f"(directory {bw.directory!r}). Reverse it with {_writer!r}, or re-save the forward "
            f"with {engine!r}. A band is only the inverse of the march that wrote it.")
    if expect_components is not None:
        _have = tuple(str(c) for c in ref.components)
        if isinstance(expect_components, (set, frozenset)):
            _ok = len(_have) > 0 and set(_have) <= set(expect_components)
            _want_txt = f"a non-empty subset of {sorted(expect_components)}"
        else:
            _ok = _have == tuple(str(c) for c in expect_components)
            _want_txt = f"{tuple(expect_components)}"
        if not _ok:
            raise ValueError(
                f"{engine or 'this engine'} expects band components {_want_txt} but the store "
                f"holds {_have} (written by {_writer or 'an engine that recorded no identity'}). "
                f"Reverse it with the engine that wrote it, or re-save the forward with this one.")
    if expect_seed_levels is not None and int(ref.seed_levels) != int(expect_seed_levels):
        raise ValueError(
            f"{engine or 'this engine'} needs seed_levels={int(expect_seed_levels)} (its time order) "
            f"but the store carries seed_levels={int(ref.seed_levels)} (written by "
            f"{_writer or 'an engine that recorded no identity'}). Reverse it with the engine that "
            f"wrote it, or re-save the forward with this one.")
    if expect_variant is not None:
        # O15.2: the solver VARIANT is an identity field (it selects the reverse march that is
        # the inverse of the store) and is CHECKED against the consumer's own, never adopted
        # from the store. Compared only when the store recorded one; a legacy store with no
        # variant is still judged on engine/components/seed_levels above.
        _var = str(getattr(ref, 'variant', '') or '')
        if isinstance(expect_variant, (set, frozenset)):       # a FAMILY of invertible variants
            _var_ok, _var_txt = _var in {str(v) for v in expect_variant}, f"one of {sorted(expect_variant)}"
        else:
            _var_ok, _var_txt = _var == str(expect_variant), repr(str(expect_variant))
        if _var and not _var_ok:
            raise ValueError(
                f"{engine or 'this engine'} runs the {_var_txt} solver variant but the "
                f"band store was written by variant {_var!r} (written by "
                f"{_writer or 'an engine that recorded no identity'}); a band is only the inverse "
                f"of the march that wrote it. Reverse it with a {_var!r} solver, or re-save the "
                f"forward with this one.")
    if expect_material_folding is not None:
        _fold = str(getattr(ref, 'material_folding', '') or '')
        if _fold and _fold != str(expect_material_folding):
            raise ValueError(
                f"{engine or 'this engine'} runs under material folding {expect_material_folding!r} "
                f"but the store was written under {_fold!r}; the reverse would not be the inverse "
                f"of that forward. Re-save the forward under this folding, or build the reverse "
                f"with the store's material declaration.")
    if ref.nt is not None and int(ref.nt) != int(grid.nt):
        problems.append(f"nt: store {ref.nt} vs this run {grid.nt}")
    if ref.shape is not None and tuple(int(x) for x in ref.shape) != tuple(int(x) for x in grid.shape):
        problems.append(f"padded shape: store {tuple(ref.shape)} vs this run {tuple(grid.shape)}")
    if np.dtype(ref.dtype) != np.dtype(sim_dtype):
        problems.append(f"dtype: store {np.dtype(ref.dtype).name} vs this run "
                        f"{np.dtype(sim_dtype).name}")
    # The store layout the CALLER believes in must match the one the forward wrote. Without this
    # a dr=16 store read through a dr=1 object passes every other check -- the shape test below
    # is computed from the manifest, so it agrees with itself -- and the reverse then treats
    # store row k as dense level k: every level misaligned, no error anywhere.
    for _f, _d in (('nominal_decimate_ratio', 1), ('fir_radius', 4), ('fir_kind', 'sinc'),
                   ('band_kind', 'shell'), ('strip_time_derivs', None),
                   ('strip_interior', None)):
        _mine, _theirs = getattr(bw, _f, _d), getattr(ref, _f, _d)
        if _adopt_from_store(_f, _mine):
            # None means "the defaults" on the caller's side; capture PINNED the resolved
            # defaults into the manifest, so a fresh params object built with the same
            # defaults must be accepted and adopt the pinned values, not refused for
            # "None vs 0" (defect found by the memory probe, 2026-09-02: every e2e test had
            # reused the mutated capture object and never built a fresh one).
            setattr(bw, _f, _theirs)
            continue
        if str(_mine) != str(_theirs):
            problems.append(f"{_f}: this run {_mine!r} vs store {_theirs!r}")
    # The write side is gated by resolve_band_width, but a store can be handed to a DIFFERENT
    # run than the one that wrote it, and then two independent things must hold: the shell has
    # to cover THIS operator's reach, and the band values themselves have to come from the same
    # discrete operator (exact reversibility is a property of the stencil pair, so a store
    # written at order 4 cannot be reversed at order 8 even if the shell happens to be thick
    # enough). Both are silent failures otherwise.
    if space_order is not None:
        _so = int(space_order)
        _need = band_shell_reach(_so, engine)
        if getattr(ref, 'band_kind', 'shell') == 'strip':
            refuse_strip_under_mpi(engine, 'reverse')            # not rank-aware (2026-09-02)
            # the strip contract replaces the thickness contract: width is 1 by definition
            # and the missing reach is recovered by the normal-derivative machinery; what
            # must instead hold is that (a) THIS engine can run that machinery at all, and
            # (b) the stored (M_t, n_i) are valid for THIS order. (a) is the four-engine
            # refuse of STRIP_BOUNDARY_PLAN B4, placed at the one choke point every
            # engine's reverse passes through: maxwell/elastic/elastic_tti/acoustic_vd are
            # first-order (staggered) systems, Mulder's eq. 2 does not apply to them, and a
            # width-1 store fed to their shell march would return plausible wrong fields.
            if engine not in ('acoustic', 'telegrapher'):
                raise ValueError(
                    f"{engine or 'this'} engine cannot reconstruct from a band_kind='strip' "
                    f"store (Mulder 2018 needs a second-order scalar update; this engine is "
                    f"a first-order staggered system). Re-save the forward with the default "
                    f"band_kind='shell', or use the checkpoint route.")
            validate_strip_params(_so, ref.strip_time_derivs, ref.strip_interior,
                                  engine=engine)
            _want_ext = strip_extension_default(_so, engine)
            _have_ext = int(getattr(ref, 'strip_extension', 0) or 0)
            if _have_ext != _want_ext:
                # O19 (user ruling 2026-09-02: refuse, do not emulate the old clamp): a strip
                # store without the line extension can only be reversed with the end-clamped
                # beta series, whose floor (~3e-4 at order 8) does not shrink with resolution.
                raise ValueError(
                    f"{engine or 'this engine'} strip store at {bw.directory!r} carries "
                    f"strip_extension={_have_ext} but this order needs {_want_ext} samples "
                    f"beyond each line end (pre-O19 stores have 0: their reverse end-clamped "
                    f"the in-plane stencil, a floor of ~3e-4 that resolution cannot remove). "
                    f"Re-save the forward with band_kind='strip'; the store is not reused.")
            _want_ins = strip_inset_default(_so, engine)
            _have_ins = int(getattr(ref, 'strip_inset', 0) or 0)
            if _have_ins != _want_ins:
                raise ValueError(
                    f"{engine or 'this engine'} strip store at {bw.directory!r} carries "
                    f"strip_inset={_have_ins} but this order needs {_want_ins} (halo + reach - 1: "
                    f"the ring, the reverse's update zone and the reach-1 exterior cells it reads "
                    f"must all be plain-scheme cells, outside the CPML halo -- O21-D derivation; "
                    f"pre-O21 stores have 0 and their floor tracks the PML strength). Re-save the "
                    f"forward with band_kind='strip'.")
            _need = 1
        if int(ref.band_width) < _need:
            problems.append(
                f"band_width: store {ref.band_width} < {_need} needed by {engine or 'this engine'} "
                f"at space_order {_so} -- the shell does not cover the reverse stencil's reach")
        if ref.fd_order is not None and int(ref.fd_order) != _so:
            problems.append(f"fd_order: store {ref.fd_order} vs this run {_so} -- the band was "
                            f"written by a different operator, so the reverse is not its inverse")
    if not os.path.exists(bw.band_path()):
        problems.append(f"band file missing: {bw.band_path()}")
    else:
        band = np.load(bw.band_path(), mmap_mode='r')
        # A decimated store holds band_stored_levels(), not nt+1 rows -- checking it against the dense
        # count would reject every decimated store, and checking nothing would let a store
        # written at one dr be read at another (which misaligns every interpolated level).
        _dr = int(getattr(ref, 'nominal_decimate_ratio', 1) or 1)
        n_lev = (int(ref.nt) + 1 if _dr <= 1 else
                 band_stored_count(int(ref.nt), _dr, int(getattr(ref, 'fir_radius', 4))))
        # the consumer's component count, not the store's own: the store compared with itself
        # is the self-referential gate O15 removed (a legacy store with no engine field is still
        # caught here whenever the consumer states its roster)
        _ncomp = (len(ref.components) if expect_components is None
                  else (len(ref.components) if isinstance(expect_components, (set, frozenset))
                        else len(expect_components)))
        want = (n_lev, _ncomp, int(ref.band_points))
        if tuple(band.shape) != want:
            problems.append(f"band file shape {tuple(band.shape)} vs manifest {want}"
                            + (f" (decimated: dr={_dr}, radius={ref.fir_radius})"
                               if _dr > 1 else ""))
    if require_seeds and not os.path.exists(bw.seed_path()):
        problems.append("seeds file missing")
    if problems:
        raise ValueError(
            f"{engine} band store at {bw.directory!r} does not match this run:\n  "
            + "\n  ".join(problems)
            + "\n  (a reconstruction from a mismatched store returns plausible wrong fields, "
              "which is why this is a refusal rather than a warning)")
    return ref


def band_shell_boxes(padded_shape, pml_width, band_width):
    """The band shell cut into DISJOINT COMPLETE rectangles -- the CPML staircase, applied here.

    Axis priority x > y > z, exactly as :func:`build_pml_field_regions` cuts the PML: the x
    boxes span the other axes fully (so they own the corners), the y boxes exclude x's slabs,
    the z boxes exclude both. Together they tile the shell, no overlap, no gap.

    Why rectangles rather than "6 faces + 12 edges + 8 corners": a ragged face admits neither a
    2-D transform nor a regular decimation grid, and the edge/corner classification also gives
    the wrong answer for what an in-plane decimation costs (it counts a corner as a separate
    object when the staircase has already absorbed it). With complete boxes, decimating a face
    is exactly the product of two 1-D decimations -- see :func:`band_store_estimate`.

    Returns ``[(name, (nx, ny, nz), thickness_axis), ...]``; the thickness axis is the one whose
    extent is ``band_width`` and is the one that must NEVER be decimated (it is the reverse
    stencil's reach).
    """
    lo = [int(pml_width)] * 3
    hi = [int(padded_shape[a]) - int(pml_width) for a in range(3)]
    w = int(band_width)
    out = []
    for ax in range(3):
        for side in ('-', '+'):
            dims = []
            for j in range(3):
                if j == ax:
                    dims.append(w)
                elif j < ax:                       # higher-priority axis: its slabs excluded
                    dims.append(hi[j] - lo[j] - 2 * w)
                else:                              # lower-priority axis: spans the model zone
                    dims.append(hi[j] - lo[j])
            out.append((f"{('x', 'y', 'z')[ax]}{side}", tuple(dims), ax))
    return out


def band_stored_count(nt, dr, radius):
    """Number of levels a decimated store holds."""
    return int(band_stored_levels(nt, dr, radius).size)


def band_compression_ratio(nt, dr, radius):
    """EFFECTIVE compression: dense levels / stored levels.

    Always below the nominal ``dr`` because of the dense end margins; the gap closes as ``nt``
    grows (measured 4.1x against a nominal 8x at nt=480, 7.2x at nt=4000). THIS is the number to
    report -- quoting ``dr`` as the saving overstates it, and at small ``nt`` the margins can
    swallow the whole record.
    """
    return (int(nt) + 1) / float(band_stored_count(nt, dr, radius))


def band_halo_span(lo, steps, nt, dr, radius):
    """Contiguous store-index range ``(k_beg, k_end)`` needed for dense ``[lo, lo+steps)``.

    This is the HALO computation. ``k_end`` is exclusive. Pure integer arithmetic, so it can be
    tested exhaustively without floating-point noise -- which matters because getting the halo
    wrong corrupts only the block boundaries, i.e. it looks like a physical artefact.
    """
    lo, steps = int(lo), int(steps)
    nt, dr, radius = int(nt), int(dr), int(radius)
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}.")
    if lo < 0 or lo + steps > nt + 1:
        raise ValueError(f"[{lo}, {lo + steps}) is outside the record [0, {nt + 1}).")
    if steps == 0:
        return 0, 0
    lev = band_stored_levels(nt, dr, radius)
    uni = band_interp_grid(nt, dr)
    hi = lo + steps - 1

    def _window_lo(j):
        a = max(0, j // dr - (radius - 1))
        return int(uni[a])

    def _window_hi(j):
        b = min(uni.size - 1, j // dr + radius)
        return int(uni[b])

    low = min(lo, _window_lo(lo))
    high = max(hi, _window_hi(hi))
    k_beg = int(np.searchsorted(lev, low, side='left'))
    k_end = int(np.searchsorted(lev, high, side='right'))
    return k_beg, k_end


def lagrange_weights(x, nodes):
    """Lagrange basis of ``nodes`` evaluated at ``x`` (same units).

    Exact to round-off for any polynomial of degree < len(nodes), and invariant under a rescaling
    of the node spacing -- which is why a test that exercises only Lagrange cannot catch the node
    -spacing bug that :func:`kaiser_sinc_weights` documents.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    w = np.ones(nodes.size, dtype=np.float64)
    for k in range(nodes.size):
        for j in range(nodes.size):
            if j != k:
                w[k] *= (x - nodes[j]) / (nodes[k] - nodes[j])
    return w


def band_interp_weights(kind, dr, radius, **kw):
    """``(dr, 2*radius)`` weights; row ``m`` serves every level with ``j % dr == m``.

    Row 0 is never used (those levels are stored and copied exactly). Node coordinates are the
    stencil indices 0..2R-1 and the target sits at ``(radius-1) + m/dr``, i.e. between nodes
    ``radius-1`` and ``radius``.
    """
    dr, radius = int(dr), int(radius)
    kind = str(kind).lower()
    offs = np.arange(2 * radius, dtype=np.float64)
    W = np.zeros((dr, 2 * radius), dtype=np.float64)
    for m in range(1, dr):
        x = (radius - 1) + m / dr
        if kind == 'lagrange':
            W[m] = lagrange_weights(x, offs)
        elif kind in ('sinc', 'kaiser', 'kaiser_sinc'):
            W[m] = kaiser_sinc_weights(x, offs, **kw)
        else:
            raise ValueError(
                f"unknown interpolator {kind!r}; use 'lagrange' or 'sinc'. ('dft' is a GLOBAL "
                f"operator -- it cannot be evaluated inside the chunked reverse loop.)")
    return W


def band_interp_levels(stored, k_beg, levels, nt, dr, radius, kind='sinc', W=None, **kw):
    """Rebuild the dense ``levels`` from a loaded store block.

    ``stored``  the slice store[k_beg:k_end]; any trailing shape (e.g. (n_comp, n_band)) is
                carried through untouched.
    ``k_beg``   store index of ``stored[0]`` -- what :func:`band_halo_span` returned.
    ``levels``  dense level indices to produce, any order.
    ``W``       precomputed weight matrix; built on demand when omitted.

    A level that IS stored is copied exactly, never interpolated, so a decimated store reproduces
    its own samples bit-for-bit.
    """
    stored = np.asarray(stored)
    nt, dr, radius = int(nt), int(dr), int(radius)
    lev = band_stored_levels(nt, dr, radius)
    uni = band_interp_grid(nt, dr)
    k_beg = int(k_beg)
    k_end = k_beg + stored.shape[0]
    levels = np.atleast_1d(np.asarray(levels, dtype=np.int64))
    if W is None:
        W = band_interp_weights(kind, dr, radius, **kw)
    Wt = W.astype(stored.dtype, copy=False)

    out = np.empty((levels.size,) + stored.shape[1:], dtype=stored.dtype)
    pos = np.searchsorted(lev, levels)
    is_stored = (pos < lev.size) & (lev[np.minimum(pos, lev.size - 1)] == levels)
    for m, j in enumerate(levels):
        if is_stored[m]:
            k = int(pos[m])
            if not (k_beg <= k < k_end):
                raise IndexError(f"level {j} (store index {k}) outside the loaded "
                                 f"block [{k_beg}, {k_end}).")
            out[m] = stored[k - k_beg]
            continue
        a = int(j) // dr - (radius - 1)
        if a < 0 or a + 2 * radius > uni.size:
            raise RuntimeError(f"level {j} has no centred stencil (dr={dr}, radius={radius}) "
                               f"-- the dense end margin is wrong.")
        idx = np.searchsorted(lev, uni[a:a + 2 * radius])
        if idx[0] < k_beg or idx[-1] >= k_end:
            raise IndexError(f"level {j} needs store [{idx[0]}, {idx[-1]}] but only "
                             f"[{k_beg}, {k_end}) is loaded -- halo too small.")
        out[m] = np.tensordot(Wt[int(j) % dr], stored[idx - k_beg], axes=(0, 0))
    return out


def band_resample(stored, nt, dr, radius, kind='sinc', block=None, **kw):
    """Rebuild the whole dense axis [0, nt] from a decimated store.

    ``block=None`` does it in one pass; an integer processes the axis in DESCENDING blocks of
    that size with the correct halo -- exactly what the reverse march does. The two paths must
    agree bit-for-bit; that is the halo gate.
    """
    stored = np.asarray(stored)
    nt, dr, radius = int(nt), int(dr), int(radius)
    n_dense = nt + 1
    W = band_interp_weights(kind, dr, radius, **kw)
    out = np.empty((n_dense,) + stored.shape[1:], dtype=stored.dtype)
    if block is None:
        k_beg, k_end = band_halo_span(0, n_dense, nt, dr, radius)
        out[:] = band_interp_levels(stored[k_beg:k_end], k_beg, np.arange(n_dense),
                                    nt, dr, radius, kind=kind, W=W)
        return out
    block = int(block)
    if block < 1:
        raise ValueError(f"block must be >= 1, got {block}.")
    hi = n_dense
    while hi > 0:                                   # descending, as the reverse march
        steps = min(block, hi)
        lo = hi - steps
        k_beg, k_end = band_halo_span(lo, steps, nt, dr, radius)
        out[lo:hi] = band_interp_levels(stored[k_beg:k_end], k_beg, np.arange(lo, hi),
                                        nt, dr, radius, kind=kind, W=W)
        hi = lo
    return out


class DecimatedBandReader:
    """A DENSE-LOOKING read view over a decimated band store.

    The reverse scheduler asks :class:`AsyncChunkReader` for ``band[lo:hi]`` in DENSE levels and
    knows nothing else about the store. This class satisfies exactly that interface over a store
    that holds only :func:`band_stored_levels`: each read loads the halo the block needs and
    interpolates it back. Nothing downstream changes, and because :class:`AsyncChunkReader` does
    its reads on a background thread, the interpolation lands there too -- it overlaps with GPU
    compute instead of stalling it.

    Slicing the component axis (``band[:, 0, :]``, which the scalar engines do) returns another
    lazy view with that trailing index remembered, not a materialised record.
    """
    def __init__(self, store, nt, dr, radius, kind='sinc', post=(), **kw):
        self.store = store
        self.nt, self.dr, self.radius = int(nt), int(dr), int(radius)
        self.kind = str(kind)
        self.post = tuple(post)
        self._kw = dict(kw)
        if self.dr < 1:
            raise ValueError(f"dr must be >= 1, got {dr}.")
        want = band_stored_count(self.nt, self.dr, self.radius)
        if int(store.shape[0]) != want:
            raise ValueError(
                f"decimated store has {store.shape[0]} levels but dr={self.dr}, "
                f"radius={self.radius} at nt={self.nt} needs {want}. The store and the manifest "
                f"disagree about the decimation; reconstructing from it would silently misalign "
                f"every level.")
        self._W = band_interp_weights(self.kind, self.dr, self.radius, **self._kw)
        probe = np.empty((0,) + tuple(store.shape[1:]), dtype=store.dtype)
        self._tail = probe[(slice(None),) + self.post].shape[1:]

    @property
    def shape(self):
        return (self.nt + 1,) + self._tail

    @property
    def dtype(self):
        return self.store.dtype

    def __len__(self):
        return self.nt + 1

    def _dense(self, lo, hi):
        lo, hi = int(lo), int(hi)
        steps = hi - lo
        if steps <= 0:
            return np.empty((0,) + self._tail, dtype=self.store.dtype)
        k_beg, k_end = band_halo_span(lo, steps, self.nt, self.dr, self.radius)
        out = band_interp_levels(np.asarray(self.store[k_beg:k_end]), k_beg, np.arange(lo, hi),
                                 self.nt, self.dr, self.radius, kind=self.kind, W=self._W)
        return out[(slice(None),) + self.post] if self.post else out

    def __getitem__(self, key):
        if isinstance(key, tuple):
            lev_key, rest = key[0], key[1:]
            if isinstance(lev_key, slice) and lev_key == slice(None):
                return DecimatedBandReader(self.store, self.nt, self.dr, self.radius,
                                           kind=self.kind, post=self.post + rest, **self._kw)
            sub = self[lev_key]
            return sub[(slice(None),) + rest] if isinstance(lev_key, slice) else sub[rest]
        if isinstance(key, slice):
            lo, hi, step = key.indices(self.nt + 1)
            if step != 1:
                raise ValueError("a decimated band store is read in contiguous descending "
                                 f"blocks; strided slicing ({step}) is not supported.")
            return self._dense(lo, hi)
        k = int(key)
        k = k + self.nt + 1 if k < 0 else k
        return self._dense(k, k + 1)[0]


def open_band(bw, mmap_mode='r'):
    """Open a band store for the reverse march: the memmap itself, or a dense-looking view.

    Every engine's reverse used to do ``np.load(bw.band_path(), mmap_mode='r')`` directly, which
    silently assumes the store holds one row per dense level. Going through this function is what
    lets a DECIMATED store be consumed by the same scheduler: the choice is made from the
    manifest the forward wrote, never from a caller-side flag, so a store cannot be read under a
    decimation it was not written with.
    """
    store = np.load(bw.band_path(), mmap_mode=mmap_mode)
    dr = int(getattr(bw, 'nominal_decimate_ratio', 1) or 1)
    if dr <= 1:
        return store
    return DecimatedBandReader(store, nt=int(bw.nt), dr=dr,
                               radius=int(getattr(bw, 'fir_radius', 4)),
                               kind=str(getattr(bw, 'fir_kind', 'sinc')))


def band_decimation_grid_search(nt, fir_radii=(2, 4, 6, 8), report=True):
    """For each FIR radius, the decimation ratio that stores the least -- in closed form.

    There is nothing to search: the store count of :func:`band_compression_ratio` has one
    interior minimum, so each radius has exactly ONE best ratio and a 2-D scan over
    (ratio, radius) would spend most of its cells on configurations that are strictly worse than
    another cell in their own row. The optimum is

        dr* = sqrt(nt / 2R),    peak compression ~ sqrt(nt / 8R)

    (derivation in CG2026_recon/DECIMATED_BOUNDARY.tex 4.2: the levels saved by decimating and
    the levels spent on the two dense margins are worth the same there).

    TWO THINGS THIS TABLE IS NOT.

    * It is not an accuracy ranking, and DELIBERATELY carries no predicted-accuracy column.
      Accuracy is set by the band's spectrum, which is a property of the MODEL -- change the
      medium, the source or the box and the same (ratio, radius) lands somewhere else. This
      function sees only geometry and arithmetic; a column of "expected error" here would be one
      configuration's measurement dressed up as a general prediction, which is worse than no
      column at all. What it does give is the CEILING: accuracy degrades monotonically in ``dr``
      while compression peaks, so the usable operating point sits BELOW the row's ratio, past
      which you pay twice -- in accuracy and in space. (The study's own point, dr=16 at nt=3200,
      sits under its row's 19 for exactly that reason.)
    * It is not a single-point optimum. ``|store|`` is integer-valued, so the minimum is a short
      PLATEAU of ratios with an IDENTICAL store; the row reports its lower edge, because among
      equally-compressing ratios the smallest one aliases least. That is free accuracy, and
      rounding dr* to the nearest integer would throw it away (at nt=6400, R=2 the plateau is
      37..43 -- seven ratios, one store, and the difference between its ends is not small).

    ``nt`` is the last index of the axis, so a SPATIAL axis of n points is passed as n-1; the
    arithmetic is the same in time and in space (see :func:`band_store_estimate`).

    Returns a list of dicts; ``report=True`` also prints the table.
    """
    rows = []
    for R in fir_radii:
        R = int(R)
        star = np.sqrt(int(nt) / (2.0 * R))
        hi = max(4, int(4 * star) + 3)
        counts = {d: band_stored_count(nt, d, R) for d in range(2, hi)}
        best = min(counts.values())
        plateau = sorted(d for d, c in counts.items() if c == best)
        d0 = plateau[0]
        rows.append(dict(fir_radius=R, dr_star=star, plateau=plateau, recommended=d0,
                         ratio=band_compression_ratio(nt, d0, R),
                         margin=band_dense_margin(d0, R), store=best))
    if report:
        print(f"\nDECIMATION CEILING PER FIR RADIUS   nt={int(nt)}   "
              f"(dr* = sqrt(nt/2R); the row is the MOST a radius can compress, not what to run)")
        print(f"  {'R':>3} {'dr* (closed form)':>18} {'integer plateau':>22} {'use dr':>7} "
              f"{'compression':>12} {'margin/end':>11} {'store':>7}")
        for r in rows:
            pl = str(r['plateau']) if len(r['plateau']) <= 5 else \
                f"[{r['plateau'][0]}..{r['plateau'][-1]}]"
            print(f"  {r['fir_radius']:>3} {r['dr_star']:>18.1f} {pl:>22} {r['recommended']:>7} "
                  f"{r['ratio']:>11.2f}x {r['margin']:>11} {r['store']:>7}")
        print("  the plateau's LOWER edge is reported: identical store, least aliasing.\n")
    return rows


def band_store_estimate(padded_shape, nt, *, pml_width, band_width, n_comp=6,
                        dtype=np.float32, seed_levels=1,
                        nominal_decimate_ratio=1, fir_radius=4,
                        spatial_nominal_ratio=1, spatial_fir_radius=None,
                        report=True):
    """Size a boundary-band store BEFORE running anything, and price the decimation options.

    Pure arithmetic on the geometry -- no solver, no devito objects, no disk -- so the two
    questions a user has at planning time ("how big is this going to be" and "is decimating
    worth it") can be answered before a single time step is taken. Both are expensive to get
    wrong: a band store is the largest artefact these workflows produce.

    ``padded_shape`` is the grid INCLUDING the PML (the same convention as
    ``BoundaryBandParams.shape``). Passing the interior shape silently under-counts.

      nominal_decimate_ratio / fir_radius          TIME  -- the BoundaryBandParams fields
      spatial_nominal_ratio  / spatial_fir_radius  the two IN-PLANE axes of every shell box;
                                                   the band_width-thick axis is never decimated

    Three things the report makes visible that no single ratio can:

    * the SAME nominal ratio buys wildly different compression at different nt, because the
      dense end margins cost 2*fir_radius*ratio levels regardless of record length (at nt=600 a
      nominal 16 buys 3.8x; at nt=3200 it buys 9.97x);
    * time and space are independent factors of the same (levels x shell points) array, so they
      MULTIPLY -- the report counts both axes rather than asserting it;
    * the SEED is a full volume that does not shrink with nt and cannot be decimated at all (it
      is the reverse march's initial condition, where an error propagates through every
      subsequent step). Compress the band hard enough and the seed becomes the floor -- which
      :func:`band_compression_ratio` cannot show, since it counts levels on one axis.

    Returns a dict (per-box rows, ratios, MB per configuration); ``report=True`` prints it.
    """
    padded_shape = tuple(int(s) for s in padded_shape)
    nt, itemsize = int(nt), np.dtype(dtype).itemsize
    rt, r_fir = int(nominal_decimate_ratio), int(fir_radius)
    rs = int(spatial_nominal_ratio)
    rs_fir = int(fir_radius if spatial_fir_radius is None else spatial_fir_radius)

    def _mb(n_pts):
        return n_pts * n_comp * itemsize / 2 ** 20

    rows = []
    for name, dims, ax in band_shell_boxes(padded_shape, pml_width, band_width):
        dec = tuple(d if j == ax else band_stored_count(d - 1, rs, rs_fir)
                    for j, d in enumerate(dims))
        rows.append(dict(name=name, dims=dims, points=int(np.prod(dims)), dec_dims=dec,
                         dec_points=int(np.prod(dec)), thickness_axis=('x', 'y', 'z')[ax]))
    n_dense = sum(r['points'] for r in rows)
    n_space = sum(r['dec_points'] for r in rows)
    for r in rows:
        r['share'] = r['points'] / n_dense
        r['dec_share'] = r['dec_points'] / n_space
        r['ratio'] = r['points'] / r['dec_points']

    time_ratio = band_compression_ratio(nt, rt, r_fir)
    space_ratio = n_dense / n_space
    # The seed stores the MODEL ZONE, not the padded volume (2026-08-19): `BandSeed.capture`
    # slices the absorbing rim out at capture time. Same inset rule as `boundary_band_mask` --
    # every axis with room for it, whatever faces carry a PML -- so this agrees with the shell
    # geometry above by construction rather than by coincidence.
    _zone = [s - 2 * pml_width if s > 2 * pml_width else s for s in padded_shape]
    seed_mb = seed_levels * n_comp * float(np.prod(_zone)) * itemsize / 2 ** 20
    seed_untrimmed_mb = seed_levels * n_comp * float(np.prod(padded_shape)) * itemsize / 2 ** 20
    dense_mb = _mb(n_dense) * (nt + 1)
    band_mb = {'dense': dense_mb, 'time only': dense_mb / time_ratio,
               'space only': dense_mb / space_ratio,
               'both': dense_mb / (time_ratio * space_ratio)}
    est = dict(rows=rows, nt=nt, n_dense=n_dense, n_space=n_space,
               levels_dense=nt + 1, levels_stored=band_stored_count(nt, rt, r_fir),
               time_ratio=time_ratio, space_ratio=space_ratio, seed_mb=seed_mb,
               seed_untrimmed_mb=seed_untrimmed_mb, seed_zone=tuple(_zone),
               per_level_mb=_mb(n_dense), band_mb=band_mb,
               total_mb={k: v + seed_mb for k, v in band_mb.items()})
    if report:
        _print_band_estimate(est, padded_shape, pml_width, band_width, n_comp, dtype,
                             seed_levels, rt, r_fir, rs, rs_fir)
    return est


def _print_band_estimate(e, padded_shape, pml_width, band_width, n_comp, dtype,
                         seed_levels, rt, r_fir, rs, rs_fir):
    """The human-readable half of :func:`band_store_estimate` (kept separate so the numbers can
    be consumed programmatically without parsing text)."""
    nt = e['nt']

    def _mb(n):
        return n * n_comp * np.dtype(dtype).itemsize / 2 ** 20

    print(f"\nBOUNDARY-BAND STORE ESTIMATE   padded {padded_shape}, PML {pml_width}, "
          f"shell {band_width} cells, {n_comp} comps, {np.dtype(dtype).name}, nt={nt}")
    print(f"  time  : nominal ratio {rt}, fir_radius {r_fir}  -> {e['time_ratio']:.2f}x")
    print(f"  space : nominal ratio {rs}, fir_radius {rs_fir}  -> {e['space_ratio']:.2f}x"
          f"   (in-plane only; the {band_width}-cell thickness is never decimated)\n")
    print(f"  {'box':>4} {'dims':>16} {'points':>9} {'share':>7} {'MB/level':>9} "
          f"{'MB total':>10} {'ratio':>7}")
    for r in e['rows']:
        print(f"  {r['name']:>4} {str(r['dims']):>16} {r['points']:>9,} "
              f"{100*r['share']:>6.1f}% {_mb(r['points']):>9.2f} "
              f"{_mb(r['points'])*(nt+1):>10,.1f}")
        print(f"  {'':>4} {str(r['dec_dims']):>16} {r['dec_points']:>9,} "
              f"{100*r['dec_share']:>6.1f}% {_mb(r['dec_points']):>9.2f} "
              f"{_mb(r['dec_points'])*(nt+1):>10,.1f} {r['ratio']:>6.2f}x")
    print(f"  {'total':>4} {'':>16} {e['n_dense']:>9,} {100.0:>6.1f}% "
          f"{_mb(e['n_dense']):>9.2f} {_mb(e['n_dense'])*(nt+1):>10,.1f}")
    print(f"  {'':>4} {'':>16} {e['n_space']:>9,} {100.0:>6.1f}% "
          f"{_mb(e['n_space']):>9.2f} {_mb(e['n_space'])*(nt+1):>10,.1f} "
          f"{e['space_ratio']:>6.2f}x")

    # The band is (levels x shell points). Counting BOTH axes is what shows the two factors
    # composing; the last two ratios must agree, which is a self-check on the arithmetic.
    lv0, lv1, p0, p1 = e['levels_dense'], e['levels_stored'], e['n_dense'], e['n_space']
    print(f"\n  {'':>20} {'before':>16} {'after':>16} {'ratio':>8}")
    for tag, a, b in (("levels (time)", lv0, lv1), ("shell points (space)", p0, p1),
                      ("total points", lv0 * p0, lv1 * p1)):
        print(f"  {tag:>20} {a:>16,} {b:>16,} {a/b:>7.2f}x")
    print(f"  {'band MB':>20} {_mb(p0)*lv0:>16,.1f} {_mb(p1)*lv1:>16,.1f} "
          f"{(_mb(p0)*lv0)/(_mb(p1)*lv1):>7.2f}x")
    print(f"\n    time {e['time_ratio']:.2f}x  x  space {e['space_ratio']:.2f}x  =  "
          f"{e['time_ratio']*e['space_ratio']:.2f}x on the BAND")

    print(f"\n  {'configuration':>14} {'band MB':>11} {'seed MB':>9} {'total MB':>11} "
          f"{'total ratio':>12} {'seed share':>11}")
    base = e['total_mb']['dense']
    for k in ('dense', 'time only', 'space only', 'both'):
        tot = e['total_mb'][k]
        print(f"  {k:>14} {e['band_mb'][k]:>11,.1f} {e['seed_mb']:>9,.1f} {tot:>11,.1f} "
              f"{base/tot:>11.2f}x {100*e['seed_mb']/tot:>10.1f}%")
    print(f"\n  the seed is {seed_levels} frame(s) of the MODEL ZONE {e['seed_zone']} -- the "
          f"absorbing rim is not stored\n  ({e['seed_untrimmed_mb']:,.1f} MB padded -> "
          f"{e['seed_mb']:,.1f} MB, "
          f"{100*(1-e['seed_mb']/max(e['seed_untrimmed_mb'], 1e-30)):.0f}% off, LOSSLESS: the "
          f"reverse march never\n  reads outside the shell). It does not shrink with nt and is "
          f"not decimated, so it\n  sets the floor once the band is compressed.\n")
