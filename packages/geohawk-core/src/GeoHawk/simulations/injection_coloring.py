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

"""Deterministic multi-source injection: colour the sources so that no two in one colour write a
common grid cell (O133, 2026-10-06; user ruling: on by default, CPU and device).

Why: Devito injects a sparse function with one parallel loop over its points and an atomic add per
written cell (`omp atomic update` on the CPU, `acc atomic update` on the device). Where two points'
supports overlap, the order of the atomic adds to a shared cell follows the thread schedule, so a
float sum differs from run to run (float32: 3e-7 .. 8e-7 relative; evidence
GPR_FWI_WORKSPACE/evidence_O133_injection_atomic/). Injecting colour 1, then colour 2, ... as
SEPARATE sparse functions (separate loops, run in program order), each colour without any shared
cell, makes every cell's sum order fixed: one writer per cell within a colour, a fixed colour order.

The write set of point p is the box [gp_d - r + 1, gp_d + r] on every axis d (gp = the point's
grid index, r = the sparse function's interpolation half-width: 1 for the linear 'hat', the window
half-width for a Precomputed footprint). Two points conflict iff their boxes intersect on every
axis, i.e. |gp_a - gp_b| < 2r on every axis. Colours are assigned greedily in point-index order
(the smallest colour not used by an earlier conflicting point), so the result depends only on the
geometry and the order of the points: two builds of the same geometry give the same colouring.
"""
import math
from fractions import Fraction

import numpy as np


# --- O133-BORN-BUILD F1: point lattices that sit EXACTLY on grid nodes need no colouring ---------------
# How Devito 4.8.21 injects a point (LinearInterpolator._weights / _position_map, SparseFunction):
# on each axis it computes pos = (x - o) / h in the coordinate dtype, with o the GLOBAL grid origin;
# p = pos - floor(pos); the two box nodes get the weights (1 - p) and p. Under MPI Devito does not
# build a per-rank origin: on the host it subtracts the rank's offset i0 * h from the coordinates
# (sparse.py, `sfuncd - dist_origin`) and the kernel still uses the global o. And the compiler may
# rewrite the division: with -ffast-math gcc computes x * (1/h) instead of x / h, which measurably
# changes p for spacings such as h = 0.1 (O133 F1 review: 27 of 196 points differ).
#
# A point whose p is exactly 0 on every axis gives its own node (its "primary" node) the weight 1 and
# every other node of its box a weight of exactly zero. Those neighbour cells then receive only terms
# that are exactly zero, and a sum of exact zeros is +0.0 whatever the order (unless every term is
# -0.0), so the result does not depend on the order of the additions: such points cannot race with
# each other (unless two share a primary node, which is excluded). Colouring them only multiplies the
# operator's sparse objects -- the Born runs of the explicit Jacobians: six such lattices, 8 colours
# each, 42 extra sparse objects, a Born Operator 4x slower to build (O133-BORN-BUILD).
#
# WHAT CARRIES THE GUARANTEE (O133 F1 review): the host PRE-SCREEN (exact_on_node_indices). When it
# holds -- every spacing a power of two, the origin a whole number of cells, and in the sparse object's
# coordinate dtype x - o exact and (x - o)/h an exact integer -- then x and o are both whole multiples
# of h, so every form the arithmetic can take is exact: the host subtraction x - i0 h under MPI, x - o,
# the division by h, the multiplication by 1/h, a fused multiply-add. p is then exactly 0 on every
# backend, every rank and every compiler. ("Whole-cell origin" is sufficient, not necessary; it is
# kept as a conservative rule.) The one exception is a pathological magnitude, |o|/h >= 2**24 in float32,
# where the points themselves would no longer sit on distinct nodes -- the coloured path is just as
# wrong there.
#
# The SELF-PROOF (exact_on_node_self_proof) is defence in depth, NEVER used alone: it runs the
# configured backend's single-process kernel and checks the weights it produces, but it does not see
# the per-rank host subtraction and is a different compiled operator from the run's own. Measured in
# the review: with h = 0.1 and the pre-screen bypassed, the self-proof says True on every rank while
# the kernel on ranks 1 and 2 has p = 0.99999988, and on non-power-of-two lattices its answer changes
# between hosts. So colouring is dropped only when the pre-screen AND the self-proof both pass, on
# EVERY rank: the decision is a collective vote (a rank that colours and a rank that does not would
# exchange different numbers of sparse objects and hang).
_EXACT_PROOFS = {}             # cache of LOCAL self-proof results: (dtypes, grid geometry, coordinates)
_IN_PROOF = [0]                # > 0 while a self-proof builds its Operator: the operator hook stays out


def _power_of_two(v):
    """True for a positive float whose binary mantissa is exactly 1/2 (that is, v = 2**e)."""
    return v > 0 and math.frexp(v)[0] == 0.5


def exact_on_node_indices(coords, origin, spacing, dtype):
    """Host pre-screen -- what carries the guarantee (see the note above). Returns the (npoint, ndim)
    integer node index of every point if EVERY point is certified to sit exactly on a node in the
    arithmetic of ``dtype`` (the sparse object's coordinate dtype), else None. Fails closed: anything
    not proven exact is not certified. Conditions: every spacing a power of two; the origin a whole
    number of cells (sufficient, not necessary -- a conservative rule); per point, x - o exact in
    ``dtype`` and (x - o)/h an exact integer (checked with exact rational arithmetic)."""
    dt = np.dtype(dtype)
    c = np.asarray(coords, dtype=np.float64).astype(dt)            # O108: cast first, then compute
    o = np.asarray([float(v) for v in origin], dtype=np.float64).astype(dt)
    h = np.asarray([float(v) for v in spacing], dtype=np.float64).astype(dt)
    if c.ndim != 2 or c.shape[1] != h.shape[0] or not c.shape[0]:
        return None
    if not all(_power_of_two(float(v)) for v in h):
        return None
    out = np.empty(c.shape, dtype=np.int64)
    for a in range(c.shape[1]):
        Fo, Fh = Fraction(float(o[a])), Fraction(float(h[a]))
        if (Fo / Fh).denominator != 1:
            return None
        vals, inv = np.unique(c[:, a], return_inverse=True)
        q = np.empty(vals.shape[0], dtype=np.int64)
        for i, x in enumerate(vals):
            d = dt.type(x) - o[a]                       # the subtraction, in the coordinate dtype
            exact = Fraction(float(x)) - Fo
            if Fraction(float(d)) != exact:
                return None
            qa = exact / Fh
            if qa.denominator != 1:
                return None
            q[i] = qa.numerator
        out[:, a] = q[np.asarray(inv).reshape(-1)]
    return out


def exact_on_node_self_proof(full, coords, nodes, field_dtype):
    """Self-proof on the configured backend -- defence in depth, never used alone (see the note above).
    Returns this process's answer; the caller turns it into a collective decision.

    The weight of a point is a product of per-axis weights, each depending only on that axis's
    position, so the proof is done axis by axis: for every axis a small 1-D grid with the same origin,
    spacing and dtype as the real grid (spacing compared bitwise), just long enough to hold the
    primary nodes, and a SparseTimeFunction of the real object's dtype (its coordinate dtype checked
    equal) holding each distinct coordinate value of that axis. Each injects a constant 1 into a zero
    field, in two groups (even and odd primary nodes, so two points of a group are at least 2 nodes
    apart and a stray weight -- one node from its own primary node -- can never land on another
    point's primary node and hide under its 1.0). Every primary node must read exactly 1.0 and every
    other cell exactly 0.0. Small (no global-shape field), and private to the process (no collective
    inside). Cached per (dtypes, grid geometry, coordinates)."""
    from devito import Grid, TimeFunction, Operator
    from devito.types import SparseTimeFunction
    g = full.grid
    cdt = np.dtype(full.coordinates.dtype)
    c = np.asarray(coords, dtype=np.float64).astype(cdt)
    key = (str(cdt), str(np.dtype(full.dtype)), str(np.dtype(field_dtype)), tuple(float(v) for v in g.spacing),
           tuple(float(v) for v in g.origin), str(np.dtype(g.dtype)),
           type(getattr(full, 'interpolator', None)).__name__, c.tobytes())
    if key in _EXACT_PROOFS:
        return _EXACT_PROOFS[key]
    ok = type(getattr(full, 'interpolator', None)).__name__ == 'LinearInterpolator'
    # The proof grids are private to this process: whenever the JOB has several processes they get a
    # one-process communicator, whatever the real grid's decomposition -- the library's rule for
    # private probe grids (acoustic_vd/jacobian_time.py, maxwell/jacobian_frequency.py). Keying it on the
    # real grid instead (nprocs > 1) hung a serial grid inside an MPI job: the proof grid then fell
    # back to COMM_WORLD and its collective set-up waited for ranks that never came (O133 F1 review 2, M3).
    kw = {}
    from GeoHawk.mpi_init import GLOBAL_SIZE
    if GLOBAL_SIZE > 1:
        from mpi4py import MPI
        kw['comm'] = MPI.COMM_SELF
    nodes = np.asarray(nodes, dtype=np.int64)
    for a in range(c.shape[1]) if ok else ():
        vals, first = np.unique(c[:, a], return_index=True)
        qa = nodes[first, a]
        if qa.min() < 0:
            ok = False
            break
        n = int(qa.max()) + 2
        h, o = g.spacing[a], g.origin[a]
        pg = Grid(shape=(n,), extent=(float(h) * (n - 1),), origin=(float(o),), dtype=g.dtype, **kw)
        if np.asarray(pg.spacing[0], dtype=g.dtype) != np.asarray(h, dtype=g.dtype):
            ok = False
            break
        u = TimeFunction(name='o133proof_u', grid=pg, time_order=1, space_order=2, dtype=field_dtype)
        for parity in (0, 1):
            ix = np.flatnonzero(qa % 2 == parity)
            if not len(ix):
                continue
            s = SparseTimeFunction(name=f'o133proof_s{a}{parity}', grid=pg, npoint=len(ix), nt=2, dtype=full.dtype)
            if np.dtype(s.coordinates.dtype) != cdt:
                ok = False
                break
            s.coordinates.data[:] = vals[ix].reshape(-1, 1)
            s.data[:] = 1
            u.data[:] = 0
            _IN_PROOF[0] += 1
            try:
                op = Operator([s.inject(field=u.forward, expr=s)], name='O133ExactNodeProof')
            finally:
                _IN_PROOF[0] -= 1
            op.apply(time_m=0, time_M=0)
            got = np.array(u.data[1], dtype=np.float64)
            want = np.zeros(got.shape)
            want[qa[ix]] = 1.0
            if not np.array_equal(got, want):
                ok = False
                break
        if not ok:
            break
    _EXACT_PROOFS[key] = ok
    return ok


def color_by_overlap(gridpoints, r):
    """Greedy colouring of points whose write boxes overlap.

    gridpoints: (npoint, ndim) integer grid indices; r: interpolation half-width (int >= 1), or an
    (ndim,) sequence for per-axis half-widths. Returns an int array (npoint,) of colours 0..k-1.
    One colour (all zeros) when no two boxes overlap."""
    gp = np.asarray(gridpoints, dtype=np.int64)
    if gp.ndim != 2:
        raise ValueError(f"gridpoints must be (npoint, ndim), got shape {gp.shape}")
    n, nd = gp.shape
    rr = np.broadcast_to(np.asarray(r, dtype=np.int64), (nd,))
    if np.any(rr < 1):
        raise ValueError(f"interpolation half-width must be >= 1, got {r}")
    width = 2 * rr                                     # conflict iff |delta| < width on every axis
    colors = np.full(n, -1, dtype=np.int64)
    buckets = {}
    keys = gp // width                                 # a conflict partner sits in a neighbouring bucket
    offsets = np.array(np.meshgrid(*[(-1, 0, 1)] * nd, indexing='ij')).reshape(nd, -1).T
    for i in range(n):
        used = set()
        for off in offsets:
            for j in buckets.get(tuple(keys[i] + off), ()):
                if np.all(np.abs(gp[i] - gp[j]) < width):
                    used.add(int(colors[j]))
        c = 0
        while c in used:
            c += 1
        colors[i] = c
        buckets.setdefault(tuple(keys[i]), []).append(i)
    return colors


def color_groups(colors):
    """[indices of colour 0, indices of colour 1, ...], each in ascending point order."""
    colors = np.asarray(colors)
    return [np.flatnonzero(colors == c) for c in range(int(colors.max()) + 1)] if colors.size else []


# --- the operator-parameter budget (architect, O133 option B) --------------------------------------
#: ctypes refuses a call with more than 1024 arguments; colour objects are budgeted to stay below
#: PARAM_BUDGET in total, and an operator found above PARAM_LIMIT after construction is rebuilt with
#: fewer parallel colours (more points in the serial overflow object).
PARAM_BUDGET = 900
PARAM_LIMIT = 1000
#: first-round estimate of an operator's OTHER parameters (fields, coefficients, dimensions, ...);
#: measured, see the O133 evidence; a wrong estimate only costs a rebuild, never a failure
B_RESERVE = 300
#: operator parameters one extra colour object adds (measured: PointSource 4, precomputed 5)
COST_PER_OBJECT = {'coordinates': 4, 'precomputed': 5}
#: wrappers whose injections are not yet in a constructed operator, in injection order. STRONG
#: references: the library builds its terms in helpers whose local wrapper (`src`, `cs`) goes out of
#: scope long before the Operator is built, and the parameter budget of the next wrapper and the
#: over-limit rebuild of the operator both need the earlier wrappers (O133 review round 2: a weak
#: set lost them, and two dense injections then overflowed ctypes' 1024-argument limit). Entries
#: leave when an operator containing them is built, and all of them when GeoHawk builds an
#: operator (as in round 1), so a wrapper whose operator is never built cannot hold budget past the
#: library's next operator.
#: SCOPE (hub ruling A, 2026-10-09; follow-up BACKLOG O166): such a never-built wrapper exists only
#: when an exception interrupts a run between building its source terms and building its operator.
#: Until the library's next operator is built, it still holds its share of the budget, so a
#: dense injection in that next forward run (same Python process) may be given fewer parallel
#: colours and run more of its sum in the serial overflow loop. That run is still reproducible
#: run to run, but its traces can differ from a fresh process by the rounding of a reordered sum
#: (measured by the O133 reviewer: 3.1e-12 relative). The registry is released after that
#: operator, so nothing accumulates.
_REGISTRY = []


def _as_list(eqs):
    """Devito's ``inject`` returns a list of equations, or ONE Injection object on some paths: the
    equations an injection call handed to its caller, always as a list."""
    return list(eqs) if isinstance(eqs, (list, tuple)) else [eqs]


def release_injections(terms=None):
    """Take the coloured injections in ``terms`` off the waiting list (the parameter budget), or every
    waiting injection when ``terms`` is None.

    The library budgets colour objects per OPERATOR: an injection waits in the registry from the
    moment its terms are built until an Operator containing them is built, and the next injection's
    budget counts everything that is waiting. An engine that RE-USES an already compiled operator
    for a new shot (O152) builds the shot's source terms -- so it registers new wrappers -- but no
    Operator, so nothing would ever release them: the waiting list would grow by one wrapper per
    shot, the budget of later shots would shrink, and their colouring would stop matching the
    kept operator (measured, O133 x O152 cross-check). Such an engine calls this with the shot's
    terms as soon as it knows it will not build from them, and with no argument when it drops its
    kept workspace. Any engine that gains operator re-use later must do the same."""
    if terms is None:
        del _REGISTRY[:]
        return
    ids = {id(e) for e in _as_list(terms)}
    _REGISTRY[:] = [w for w in _REGISTRY if not any(id(e) in ids for c in w._calls for e in _as_list(c[3]))]


def _ledger_used():
    """Operator parameters already handed out to colour objects that are waiting for their
    operator: the sum of the extra objects' cost over every registered wrapper."""
    return sum(w._cost for w in list(_REGISTRY))


SERIAL_DIMS = set()              # sparse dimensions whose injection loop must run on one thread
VALIDATED_DEVITO = ('4.8.21',)


class ColoredSparse:
    """An injection sparse object that injects its points colour by colour (O133).

    Wraps the ORIGINAL sparse object (PointSource / SparseTimeFunction / PrecomputedSparse(Time)
    Function / the time-locked amplitude carriers). The colouring is decided at the first
    ``inject`` -- the coordinates are written after construction -- from the points' grid indices:

    * k = 1 (no two write boxes overlap): ``inject`` is the original object's, untouched, so the
      generated code is the code of today, character for character;
    * k >= 2: one sparse object per colour (same class, ``<name>_c<g>``, its own sparse dimension,
      so Devito can neither fuse nor interleave two colours), injected colour 1, 2, ... in program
      order. Data written afterwards goes to the colour objects by GLOBAL column number;
    * more colours than the operator-parameter budget allows (dense injections, e.g. the explicit
      Jacobian instruments: 27216 points, k = 84): the largest colours keep their own parallel
      objects and ALL the others go into ONE overflow object (points ordered by colour, then by
      index) whose injection loop runs on ONE thread (CPU) / one gang-worker-vector lane (device),
      after the parallel colours -- every cell's sum order stays fixed (user ruling: option B).

    CLOSED FAILURE (architect ruling): only the members the library uses are implemented, and
    there is no attribute pass-through -- any other access raises AttributeError, instead of
    silently landing on one colour or on the original object. Reads of ``data`` return a
    READ-ONLY copy in the original column order, so a write into a read copy raises instead of
    being lost. Coordinates may not change after the colouring."""

    __slots__ = ('_full', '_coords', '_groups', '_k', '_kind', '_mirror', '_keep', '_colours',
                 '_calls', '_pre', '_uniq', '_nu', '_ucoords', '_cost', '_exact', '__weakref__')

    def __init__(self, full):
        self._full = full
        self._coords = None             # the global coordinate array, as written by the caller
        self._groups = None             # None until the first inject; then [(indices, object), ...]
        self._k = None                  # number of colours
        self._keep = None               # number of colours with their own parallel object
        self._colours = None            # colour of every point
        self._calls = []                # every inject call: [field, expr, kw, eqs]
        self._cost = 0                  # operator parameters the extra colour objects add
        self._exact = None              # F1: certified exactly on nodes (None = not examined)
        self._kind = ('precomputed' if hasattr(full, 'interpolation_coeffs') else 'coordinates')
        # Under MPI each rank's full.data holds its OWN points only, so every write is also kept in
        # a global mirror (colour objects are filled from it, also when they are rebuilt)
        self._mirror = None
        self._pre = None                # precomputed kind: (gridpoints, coefficients) of ALL points
        # coincident points (option A): column -> distinct point, their number, their coordinates
        self._uniq, self._nu, self._ucoords = None, None, None

    # --- read-only metadata used by the library --------------------------------------------------
    @property
    def dtype(self):
        return self._full.dtype

    @property
    def k(self):
        """Number of colours (None before the first inject)."""
        return self._k

    @property
    def n_parallel(self):
        """Colours injected by their own parallel object (k when nothing overflows)."""
        return self._keep

    @property
    def serial_overflow(self):
        """True when some colours were merged into the one serial overflow object."""
        return self._keep is not None and self._k is not None and self._keep < self._k

    # --- symbolic use in the injected expression (``+cs * scale``, ``-cs * k``, ``amp * wfun``) --
    # The expression is built on the ORIGINAL object; ``inject`` substitutes each colour object.
    def __mul__(self, other):
        return self._full * other

    def __rmul__(self, other):
        return other * self._full

    def __truediv__(self, other):
        return self._full / other

    def __neg__(self):
        return -self._full

    def __pos__(self):
        return self._full

    # --- coordinates ---------------------------------------------------------------------------
    @property
    def coordinates(self):
        return _CoordProxy(self)

    # --- data ----------------------------------------------------------------------------------
    @property
    def data(self):
        return _DataProxy(self)

    def write_columns(self, key, value):
        """The single write entry: ``key`` as for numpy (rows first, then the GLOBAL point
        columns); supported forms: ``[:]``, ``[rows]``, ``[rows, :]``, ``[rows, j]`` with rows an
        int or a slice (and ``[:]`` / ``[j]`` for a data array without a time axis)."""
        rows, cols = _split_key(key, len(self._full.shape_global))
        merged = self._uniq is not None
        if not self._single_process() or merged:
            if self._mirror is None:
                self._mirror = np.zeros(self._global_shape(), dtype=self._full.dtype)
            self._mirror[key] = value
        if self._groups is None or (self._k == 1 and not merged):
            self._full.data[key] = value
            return
        if merged:
            self._write_merged(rows, cols)
            return
        npoint = sum(len(ix) for ix, _ in self._groups)
        val = np.asarray(value)
        for ix, obj in self._groups:
            if cols is None:                                      # every column
                sub = val[..., ix] if (val.ndim and val.shape[-1] == npoint) else val
                k2 = (rows, slice(None)) if rows is not None else slice(None)
            else:                                                 # one global column j
                hit = np.flatnonzero(ix == cols)
                if not hit.size:
                    continue
                sub = val
                k2 = (rows, int(hit[0])) if rows is not None else int(hit[0])
            obj.data[k2] = sub

    def _merge(self, src):
        """Sum the columns of ``src`` that share a distinct point, in column order (sequential:
        ufunc.at is unbuffered and walks the index array in order), from zero."""
        out = np.zeros(src.shape[:-1] + (self._nu,), dtype=src.dtype)
        np.add.at(out, (slice(None),) * (src.ndim - 1) + (self._uniq,), src)
        return out

    def _write_merged(self, rows, cols):
        """After a mirror write: refresh the merged columns the write touched, in the colour
        objects (every column, or the one distinct point that column ``cols`` belongs to)."""
        m = self._mirror
        if cols is None:
            out = self._merge(m if rows is None else m[rows])
            for ix, obj in self._groups:
                obj.data[slice(None) if rows is None else (rows, slice(None))] = out[..., ix]
            return
        u = int(self._uniq[cols])
        members = np.flatnonzero(self._uniq == u)                   # ascending: the _merge order
        src = (m if rows is None else m[rows])[..., members]
        acc = np.zeros(src.shape[:-1], dtype=src.dtype)
        for j in range(src.shape[-1]):
            acc = acc + src[..., j]
        for ix, obj in self._groups:
            hit = np.flatnonzero(ix == u)
            if hit.size:
                obj.data[int(hit[0]) if rows is None else (rows, int(hit[0]))] = acc

    def read_all(self):
        """The data in the original column order, as a read-only copy."""
        if not self._single_process() or self._uniq is not None:
            if self._mirror is None:
                raise NotImplementedError(f"{self._full.name}: no data written yet")
            out = np.array(self._mirror, copy=True)
            out.flags.writeable = False
            return out
        if self._groups is None or self._k == 1:
            out = np.array(self._full.data, copy=True)
        else:
            npoint = sum(len(ix) for ix, _ in self._groups)
            first = np.asarray(self._groups[0][1].data)
            out = np.empty(first.shape[:-1] + (npoint,), dtype=first.dtype)
            for ix, obj in self._groups:
                out[..., ix] = np.asarray(obj.data)
        out.flags.writeable = False
        return out

    # --- injection -----------------------------------------------------------------------------
    def inject(self, field, expr, **kw):
        if self._groups is None:
            self._colour(field)
        eqs = self._inject_groups(field, expr, kw)
        self._calls.append([field, expr, kw, eqs])
        if not any(w is self for w in _REGISTRY):
            _REGISTRY.append(self)
        return eqs

    def _inject_groups(self, field, expr, kw):
        if self._k == 1 and self._uniq is None:
            return self._full.inject(field=field, expr=expr, **kw)
        eqs = []
        for _ix, obj in self._groups:
            eqs += obj.inject(field=field, expr=expr.xreplace({self._full: obj}), **kw)
        return eqs

    def _global_shape(self):
        """The data shape over ALL points (under MPI, shape_global gives the sparse axis of a rank
        that owns no point as 0): the sparse axis is npoint_global."""
        full = self._full
        shp = [int(n) for n in full.shape_global]
        shp[list(full.dimensions).index(full._sparse_dim)] = int(full.npoint_global)
        return tuple(shp)

    def _single_process(self):
        dist = getattr(self._full.grid, 'distributor', None)
        return dist is None or getattr(dist, 'nprocs', 1) <= 1

    def _precomputed_global(self):
        """(gridpoints, interpolation coefficients) of ALL points. Under MPI each rank's
        SubFunction data holds a contiguous block of the points in rank order (Devito's
        SparseDistributor), so an allgather in rank order is the global array. Collective: every
        rank reaches it at the same place (first colouring)."""
        if self._pre is None:
            full = self._full
            gp, co = np.asarray(full.gridpoints.data), np.asarray(full.interpolation_coeffs.data)
            n = int(full.npoint_global)
            if not self._single_process():
                # gather BOTH always and decide from the gathered lists (the same on every rank, so no
                # rank can skip a collective): a block per rank -> concatenate; a SubFunction made
                # without a grid (devito_utils._named_precomputed's coefficients) is replicated -> as is
                comm = full.grid.distributor.comm
                def glob(a):
                    parts = comm.allgather(np.array(a, copy=True))
                    if sum(p.shape[0] for p in parts) == n:
                        return np.concatenate(parts, axis=0)
                    if all(p.shape[0] == n and np.array_equal(p, parts[0]) for p in parts):
                        return parts[0]
                    raise RuntimeError(f"{full.name}: per-rank blocks {[p.shape[0] for p in parts]} are "
                                       f"neither a partition of nor a copy of {n} points")
                gp, co = glob(gp), glob(co)
            if gp.shape[0] != n or co.shape[0] != n:
                raise RuntimeError(f"{full.name}: gathered {gp.shape[0]} / {co.shape[0]} points, "
                                   f"expected {n}")
            self._pre = (np.array(gp, copy=True), np.array(co, copy=True))
        return self._pre

    def _gridpoints(self):
        """(grid indices of every point, exact?) -- exact = Devito's own indices (no margin needed)."""
        full = self._full
        if self._kind == 'precomputed':
            return np.asarray(self._precomputed_global()[0], dtype=np.int64), True
        if self._single_process():
            gp = np.asarray(full.gridpoints, dtype=np.int64)                # Devito's own floor
            return (gp[self._firsts()] if self._uniq is not None else gp), True
        if self._coords is None:
            raise RuntimeError(f"{full.name}: inject before the coordinates were written")
        g = full.grid
        o = np.asarray([float(v) for v in g.origin])
        h = np.asarray([float(v) for v in g.spacing])
        # under MPI each rank's Devito indices cover its own points only: recompute all of them
        coords = self._ucoords if self._uniq is not None else self._coords
        return np.floor((np.asarray(coords, dtype=np.float64) - o) / h).astype(np.int64), False

    def _firsts(self):
        """First column of every distinct point."""
        n = len(self._uniq)
        f = np.full(self._nu, n, dtype=np.int64)
        np.minimum.at(f, self._uniq, np.arange(n))
        return f

    def _merge_map(self):
        """Coincident points -- identical coordinates, exactly -- are injected as ONE point whose
        trace is their sum in column order (option A, 2026-10-07). Linear and in a fixed order, so
        still bitwise run to run. The explicit instruments stack whole lattices on the same nodes
        (27216 points, 4248 distinct), which gave k = 84, an operator of ~150 sparse objects and a
        Python colouring of 27k points: 63 s -> 3570 s. Points that are all distinct take today's
        path unchanged."""
        if self._kind != 'coordinates':
            return
        full = self._full
        if self._coords is None:
            if not self._single_process():
                return                                                  # _gridpoints raises
            coords = np.asarray(full.coordinates.data, dtype=np.float64)
        else:
            coords = np.asarray(self._coords, dtype=np.float64)
        u, inv = np.unique(coords, axis=0, return_inverse=True)
        if u.shape[0] == coords.shape[0]:
            return
        self._uniq, self._nu, self._ucoords = inv.reshape(-1), int(u.shape[0]), u
        if self._mirror is None:                       # single process: the data written so far
            self._mirror = np.array(full.data, copy=True)

    def _colour(self, field=None):
        full = self._full
        self._merge_map()
        if self._exact_lattice(field):
            # O133-BORN-BUILD F1: certified to sit exactly on nodes -- one object, as if uncoloured. Checked
            # BEFORE colouring: a certified lattice never pays for the greedy colouring (under MPI, with
            # its safety margin, several seconds per lattice per Born run)
            n = int(full.npoint_global)
            self._colours = np.zeros(n, dtype=np.int64)
            self._k = self._keep = 1
            self._groups = [(np.arange(n), full)]
            return
        gp, exact = self._gridpoints()
        r = int(getattr(full, 'r', 1))
        # recomputed indices (MPI) may differ from Devito's by one at a cell boundary: one cell of
        # margin there, since a missed conflict would bring the race back (an extra colour only
        # costs a loop)
        colours = color_by_overlap(gp, r if exact else r + 1) if len(gp) else np.zeros(0, np.int64)
        # rank the colours by size, largest first (ties by colour number): the parallel objects get
        # the most points when the budget forces an overflow
        k = int(colours.max()) + 1 if colours.size else 1
        sizes = np.bincount(colours, minlength=k) if colours.size else np.zeros(1, int)
        order = sorted(range(k), key=lambda c: (-int(sizes[c]), c))
        rank = np.empty(k, dtype=np.int64)
        rank[order] = np.arange(k)
        self._colours = rank[colours] if colours.size else colours
        self._k = k
        if k == 1 and self._uniq is None:
            self._keep = 1
            self._groups = [(np.arange(len(gp)), full)]
            return
        cost = COST_PER_OBJECT[self._kind]
        allowed = max(0, (PARAM_BUDGET - B_RESERVE - _ledger_used()) // cost)
        keep = k if k <= allowed else max(0, allowed - 1)           # one object for the overflow
        self._build(keep)
        self._cost = cost * (len(self._groups) - 1)

    def _exact_lattice(self, field):
        """F1: True when every point is certified -- pre-screen AND self-proof -- to write only its own
        node, on EVERY rank. Coordinate-based objects only, no coincident points, a known target field.

        Under MPI the decision is collective: each rank forms its own answer (any exception counts as
        False, so a rank-local failure such as a memory error cannot make one rank skip the vote),
        then one allgather on the grid's communicator; colouring is dropped only if every rank said
        True. A rank that coloured while another did not would exchange different numbers of sparse
        objects and hang (O133 F1 review, M1). This mirrors mpi_init.collective_refuse, except that the
        safe outcome of a failed vote is "colour", not an error. The vote runs on the GRID'S OWN
        communicator: the ranks that share this grid (and so exchange its sparse objects) must agree;
        a serial grid -- also one built on a one-process communicator inside an MPI job -- shares its
        objects with nobody and decides alone."""
        if self._kind != 'coordinates' or self._uniq is not None or field is None or self._coords is None:
            return False
        full = self._full
        try:
            nodes = exact_on_node_indices(self._coords, full.grid.origin, full.grid.spacing,
                                          full.coordinates.dtype)
            ok = nodes is not None and len(nodes) >= 2 and len(np.unique(nodes, axis=0)) == len(nodes)
            if ok:
                fdt = getattr(getattr(field, 'function', field), 'dtype', full.dtype)
                ok = bool(exact_on_node_self_proof(full, self._coords, nodes, fdt))
        except Exception:                                  # noqa: BLE001 -- a failure means "colour"
            ok = False
        dist = getattr(full.grid, 'distributor', None)
        if dist is not None and getattr(dist, 'nprocs', 1) > 1:
            ok = all(dist.comm.allgather(bool(ok)))
        self._exact = ok
        return ok

    def _build(self, keep):
        """(Re)build the colour objects with ``keep`` parallel colours and one serial overflow
        object for the rest (none when keep == k)."""
        full = self._full
        self._keep = keep
        if self._uniq is not None:
            data = self._merge(self._mirror)
        elif self._single_process():
            data = np.asarray(full.data) if self._groups is None else self.read_all()
        else:
            data = self._mirror if self._mirror is not None else np.zeros(self._global_shape(), dtype=full.dtype)
        ranks = self._colours
        parts = [np.flatnonzero(ranks == c) for c in range(min(keep, self._k))]
        if keep < self._k:
            over = np.flatnonzero(ranks >= keep)
            over = over[np.lexsort((over, ranks[over]))]           # by colour rank, then by index
            parts.append(over)
        out = []
        for g, ix in enumerate(parts):
            serial = keep < self._k and g == len(parts) - 1
            name = f'{full.name}_ovf' if serial else f'{full.name}_c{g}'
            # each colour gets its OWN sparse dimension: sharing the original's would give Devito
            # one dimension with several sizes, and separate dimensions are what keeps the colour
            # loops apart (never fused, run in program order)
            from devito import Dimension
            sdim = Dimension(name=f'p_{name}')
            dims = tuple(sdim if d is full._sparse_dim else d for d in full.dimensions)
            kw = dict(name=name, npoint=len(ix), dimensions=dims)
            if self._kind == 'precomputed':
                gp, co = self._precomputed_global()      # global: ix are global point numbers
                kw['gridpoints'] = gp[ix]
                kw['interpolation_coeffs'] = co[ix]
            else:                       # _rebuild keeps the parent's coordinate shape unless given
                kw['coordinates'] = (self._ucoords if self._uniq is not None else np.asarray(self._coords))[ix]
            obj = full._rebuild(**kw)
            obj.data[:] = data[..., ix]
            if serial:
                _require_validated_devito()
                SERIAL_DIMS.add(sdim.name)
            out.append((ix, obj))
        self._groups = out

    def _rebuild_tighter(self):
        """Halve the parallel colours (towards 0: everything in the serial overflow) and
        regenerate every recorded injection. Returns {id(old eq): [new eqs]} per call, or None
        when nothing can be tightened."""
        if self._k is None or self._k == 1 or self._keep == 0:
            return None
        self._build(self._keep // 2)
        out = []
        for call in self._calls:
            field, expr, kw, old = call
            new = self._inject_groups(field, expr, kw)
            call[3] = new
            out.append((old, new))
        return out


class _CoordProxy:
    __slots__ = ('_w',)

    def __init__(self, w):
        self._w = w

    @property
    def data(self):
        return _CoordDataProxy(self._w)


class _CoordDataProxy:
    __slots__ = ('_w',)

    def __init__(self, w):
        self._w = w

    def __setitem__(self, key, value):
        w = self._w
        if w._groups is not None:
            raise RuntimeError(f"{w._full.name}: coordinates written after the injection was coloured "
                               f"(the colouring depends on them); write them before building the operator")
        if not (isinstance(key, slice) and key == slice(None)):
            raise TypeError(f"{w._full.name}: coordinates are written whole ([:] = array), got {key!r}")
        w._full.coordinates.data[:] = value
        # GLOBAL shape: under MPI coordinates.data is the rank's own points only
        w._coords = np.array(value, dtype=np.float64, copy=True).reshape(int(w._full.npoint_global),
                                                                         len(w._full.grid.dimensions))


class _DataProxy:
    __slots__ = ('_w',)

    def __init__(self, w):
        self._w = w

    def __setitem__(self, key, value):
        self._w.write_columns(key, value)

    def __array__(self, dtype=None, copy=None):
        a = self._w.read_all()
        return a if dtype is None else a.astype(dtype)

    @property
    def dtype(self):
        return self._w._full.dtype

    @property
    def shape(self):
        return self._w.read_all().shape


def _split_key(key, ndim):
    """(rows, column) of a supported data key; column None = every column. Anything else raises."""
    full = slice(None)
    if ndim == 1:                                   # no time axis: [:] or [j]
        if isinstance(key, slice) and key == full:
            return None, None
        if isinstance(key, (int, np.integer)):
            return None, int(key)
        raise TypeError(f"unsupported data key {key!r} for a data array without a time axis")
    if isinstance(key, slice):
        return (None, None) if key == full else (key, None)
    if isinstance(key, (int, np.integer)):
        return int(key), None
    if isinstance(key, tuple) and len(key) == 2:
        r, c = key
        if not isinstance(r, (slice, int, np.integer)):
            raise TypeError(f"unsupported row index {r!r}")
        if isinstance(c, slice) and c == full:
            return r, None
        if isinstance(c, (int, np.integer)):
            return r, int(c)
    raise TypeError(f"unsupported data key {key!r}: use [:], [rows], [rows, :] or [rows, j]")


# --- Devito hooks (O133): the serial overflow loop, and the parameter-budget rebuild --------------
def _require_validated_devito():
    import devito
    if devito.__version__ not in VALIDATED_DEVITO:
        raise RuntimeError(
            f"O133: a serial overflow injection relies on Devito internals validated for "
            f"{VALIDATED_DEVITO} only (the parallel-tree builders); this is Devito {devito.__version__}. "
            f"Re-validate (tests/GeoHawk/simulations/test_injection_coloring.py) before extending the list.")


def _built_by_geohawk():
    """True when the nearest caller outside Devito (and outside this module) is a GeoHawk module --
    the same test O154's injection hook uses, so a user's own Devito code is never acted on."""
    import sys
    f = sys._getframe(2)
    while f is not None:
        mod = f.f_globals.get('__name__', '')
        if not (mod == 'devito' or mod.startswith('devito.') or mod == __name__):
            return mod == 'GeoHawk' or mod.startswith('GeoHawk.')
        f = f.f_back
    return False


# --- Devito hooks (MPI-KERNEL-DETERMINISM, 2026-10-14): one kernel on every rank, or a named error ---------
# Background for the student. Under MPI the model is cut into slabs, one per process ("rank"). Each rank
# updates its own slab, and before a finite-difference stencil reaches across the cut, the neighbouring
# ranks copy each other's edge cells (a "halo exchange": a send and a matching receive). Devito writes the
# C program ("kernel") of every rank from the same equations, and it removes halo exchanges it can prove
# redundant (devito/passes/iet/mpi.py, ``_merge_halospots``). The ranks only work together if every
# rank's kernel performs the SAME sequence of exchanges: a rank that waits for one more message than its
# neighbour sends waits for ever -- the run hangs without any error.
#
# The defect (measured, evidence_MX_TX_COUPLING_TM/r2_cfb1c3c/M4_DIAGNOSIS.md): Devito 4.8.21 decides
# "is the second exchange of field f at the same time level as the first one?" in
# ``_semantical_eq_loc_indices`` by pairing two Python SETS of time-index expressions with ``zip``. The
# order of a set is not fixed from one process to the next, so each rank paired different expressions and
# decided on its own whether to drop the exchange. With an explicit rank layout ("topology") the 3-rank
# TM Born kernel differed between ranks in every hung run and was identical in every run that finished
# (173/173); the same runs with the two sets sorted before the zip gave 48/48 identical kernels, 0 hangs.
#
# What we do (spec MPI_KERNEL_DETERMINISM.md, sections 1-2, 7 and 9, revision v1.3):
#  (A) the comparison is made field by field and axis by axis (a dictionary lookup by the axis), never
#      by pairing set members, so it no longer depends on any iteration order. The test for one pair of
#      index expressions is Devito's own (the same expression, or both on a one-slot time buffer).
#      This changes only WHERE halo exchanges sit and how many there are; no arithmetic of any update
#      changes, and on one process there are no halo exchanges at all, so a one-process kernel is
#      byte-for-byte the kernel of before.
#  (B) a tripwire: right after a GeoHawk operator is built, every rank fingerprints the communication
#      schedule of its C kernel (every line that sends, receives or copies a message, with the loops
#      and branches around them; Devito's numbering of the time slots, which legitimately differs
#      between ranks, does not count -- see _kernel_fingerprints) and the ranks exchange the
#      fingerprints. If they differ, EVERY rank raises MPIKernelMismatchError at the same moment -- a
#      named error within seconds instead of a hang.
#      A rank that raised alone would leave its neighbours waiting: the hang again.
# Order with the O133 hooks above: Devito's own pass order fixes it (halo placement in ``mpiize``, the
# parallel loops later in the parallelizer); the two hooks read none of each other's state.
#
# Scope, as for O133 (hub ruling 2026-10-09): only operators built by GeoHawk code (the nearest caller
# outside Devito is a GeoHawk module) get (A) and (B); a user's own Devito operators are compiled exactly
# as if GeoHawk were not imported.

class MPIKernelMismatchError(RuntimeError):
    """The MPI ranks generated different C kernels for the same GeoHawk operator.

    Different kernels perform different halo exchanges (copies of the neighbour's edge cells), so the
    run would wait for ever for a message that is never sent. Raised on EVERY rank at once, right
    after the operator is built and before it runs. The message lists each rank's three kernel
    fingerprints (raw text / normalised text / communication schedule), the operator name and the
    first line of the schedule that differs. It points to a Devito code-generation defect, not to
    the model or the survey: report it with the message."""


_BY_KEY_HALO_MERGE = True     # module switch for the red-twin gates only (False = Devito 4.8.21's zip); not a user option
_GEOHAWK_BUILD = [0]          # > 0 while a GeoHawk-built operator is being compiled: (A) applies only then
_HALO_MERGE_FALLBACKS = [0]   # times the sorted fallback of (A) was taken (expected 0; the gates read it)


def _same_loc_value(v0, v1):
    """Devito 4.8.21's own test for ONE pair of time-index expressions (the loop body of
    ``devito.passes.iet.mpi._semantical_eq_loc_indices``, copied unchanged): the same expression,
    or two expressions that both live on a one-slot time buffer (``modulo == 1``) and therefore
    address the same storage whatever the time step."""
    if v0 is v1:
        return True
    try:
        return v0.modulo == v1.modulo == 1
    except AttributeError:
        return False


def _sorted_loc_values(hsf):
    """The time-index expressions of a halo scheme in a FIXED order (SymPy's canonical sort key),
    for the fallback below only."""
    from sympy.core.sorting import default_sort_key
    return sorted(hsf.loc_values, key=default_sort_key)


def _semantical_eq_loc_indices_by_key(hsf0, hsf1):
    """Is every halo exchange that ``hsf1`` asks for already done, at the same time level, by ``hsf0``?

    ``hsf0`` / ``hsf1`` are Devito HaloSchemes: for each field f, the cells to copy and, per
    non-split axis d (in practice the time axis), the index expression of the time level to copy
    (``fmapper[f].loc_indices[d]``, e.g. ``t0`` or ``t1`` for the two slots of a leapfrog buffer).
    True means the exchange of ``hsf1`` is redundant and Devito drops it.

    Devito 4.8.21 compares the two SETS of all such expressions by pairing them with ``zip``; the
    pairing follows each process's set order, so different ranks reached different answers (see
    the note above). Here the comparison is made per field and per axis, by key: the same axes, and
    on each axis the same time level by Devito's own pair test. Nothing depends on an iteration
    order. Devito's first check (the same set of axes overall) is kept unchanged.

    Fallback (never reached from ``_merge_halospots``, which projects ``hsf1`` on one field that
    ``hsf0`` also holds; counted in ``_HALO_MERGE_FALLBACKS``): a field of ``hsf1`` missing from
    ``hsf0`` -- the two sets are put in a fixed order before pairing, and must be equally long."""
    if hsf0.loc_indices != hsf1.loc_indices:            # Devito's own first line, unchanged
        return False
    for f, hse1 in hsf1.fmapper.items():
        hse0 = hsf0.fmapper.get(f)
        if hse0 is None:
            _HALO_MERGE_FALLBACKS[0] += 1
            a, b = _sorted_loc_values(hsf0), _sorted_loc_values(hsf1)
            if len(a) != len(b):
                raise RuntimeError(
                    f"MPI-KERNEL-DETERMINISM: halo-merge fallback with {len(a)} vs {len(b)} time-index "
                    f"expressions ({a} vs {b}); pairing them would silently drop some. Report this case.")
            return all(_same_loc_value(v0, v1) for v0, v1 in zip(a, b))
        if set(hse0.loc_indices) != set(hse1.loc_indices):
            return False
        if not all(_same_loc_value(hse0.loc_indices[d], v1) for d, v1 in hse1.loc_indices.items()):
            return False
    return True


def _require_validated_devito_mpi():
    """(A) and (B) rest on Devito 4.8.21's halo pass, read line by line. Another Devito version may
    have changed it (or fixed it): refuse to run a multi-rank GeoHawk operator until the gates of
    tests/GeoHawk/simulations/test_mpi_kernel_determinism.py have been re-run on it."""
    import devito
    if devito.__version__ not in VALIDATED_DEVITO:
        raise RuntimeError(
            f"MPI-KERNEL-DETERMINISM: the multi-rank kernel check and the halo-merge fix are validated for "
            f"Devito {VALIDATED_DEVITO} only; this is Devito {devito.__version__}. Re-validate "
            f"(tests/GeoHawk/simulations/test_mpi_kernel_determinism.py) before extending the list.")


def _kernel_comm(op):
    """The group of MPI ranks that run ``op`` together (its Grid's communicator), or None when the
    operator runs on one process (no MPI, a one-rank job, or a private one-process grid). The
    first distributed grid in the operator's input order is used; Devito itself refuses to run an
    operator with two different grids under MPI."""
    for f in op.input:
        g = getattr(f, 'grid', None)
        if g is None:
            continue
        g = getattr(g, 'root', g)
        dist = getattr(g, 'distributor', None)
        if dist is not None and dist.nprocs > 1:
            return dist.comm
    return None


def _kernel_fingerprints(ccode, main=None, functions=None):
    """Three fingerprints of a C kernel (spec MPI_KERNEL_DETERMINISM, sections 7 and 9, revision v1.3): what
    the ranks must agree on, and what they may legitimately disagree on.

    What must agree between ranks is the COMMUNICATION SCHEDULE: which messages a kernel sends and
    receives (halo exchanges, the gather/scatter copies into message buffers), of which field, of which
    time level, in which order, inside which loops and branches. A rank that performs one more exchange
    than its neighbour, or the same two exchanges in the other order, waits for ever; a rank that
    exchanges another time level computes with the wrong data. Other parts of the C text legitimately
    differ between ranks of a run that works (measured on octopus, evidence_MPI_KERNEL_DETERMINISM):
    Devito numbers the time-buffer slots t0, t1, ... in a set order of its own (``t0`` may be
    ``time % 2`` on one rank and ``time % 3`` on another), and the arithmetic lines and the kernel's
    argument list follow from that. Those differences do not change a single message.

    How the schedule is extracted, from the text alone:
      * the communication helpers H are found, not listed by hand: every function whose body calls an
        MPI routine (``MPI_Isend(`` ...), every function that calls one of those (closure upwards, e.g.
        haloupdate -> sendrecv), and every function called from a body that calls MPI directly (the
        copies into and out of the message buffers, e.g. gather/scatter). The operator's own function
        (``main``) is not a helper: its argument list is not part of the schedule;
      * L = every whole line that calls an MPI routine or a helper of H (calls, helper definitions and
        declarations), plus the bare loop/branch structure of the whole text (``for``, ``if``, ``else``
        and braces, without loop bounds); arithmetic lines and pragmas are left out;
      * the one normalisation: each time-slot symbol is replaced by its definition (``t3`` ->
        ``((time)%(2))``) and the definitions are dropped from the loop header, so a renumbering of the
        slots does not count but a different slot does.
    Names are NOT normalised (spec v1.3 sec. 9). Renaming every identifier by its order of first
    appearance would make the fingerprint blind to any consistent swap of names inside L -- and two
    real hazards are exactly such swaps: the two neighbour directions of the sendrecv calls of one
    halo update swapped (a deadlock), or two fields exchanged at the same time slot in the other order
    (each rank receives the wrong field). If a name inside L ever differs between ranks, the fix belongs
    where the name is made (as was done for the DFT accumulators, devito_utils.build_dft_accumulators),
    not in the fingerprint: an unexplained difference raises a named error, it never passes silently.
    Returns a dict: 'raw' (md5 of the text as is), 'full' (md5 of the whole text after the slot
    normalisation), 'comm' (md5 of L after the slot normalisation) and 'lines' (L itself, for messages).
    ``functions`` (optional) are the names the operator says it holds (Devito's ``op._func_table``); one
    that the text parse does not find enters L as a marker, so a parse failure cannot hide a difference."""
    import hashlib
    import re
    mpi_call = re.compile(r'\bMPI_\w+\s*\(')
    header = re.compile(r'^(?:static\s+)?[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\(')
    lines = ccode.splitlines()

    # function blocks: a header at brace depth 0 not ending in ';', then its body up to depth 0 again
    bodies, depth, current = {}, 0, None
    for ln in lines:
        s = ln.strip()
        if depth == 0:
            m = header.match(s)
            if m and not s.endswith(';'):
                current = m.group(1)
                bodies.setdefault(current, [])
        elif current is not None:
            bodies[current].append(s)
        depth += s.count('{') - s.count('}')
        if depth == 0 and s == '}':
            current = None
    if main is None:
        main = next((n for n in bodies if any(l.strip().startswith(f'int {n}(') for l in lines)), None)

    def calls(body, names):
        return any(re.search(rf'\b{re.escape(n)}\s*\(', l) for l in body for n in names)
    direct = {n for n, b in bodies.items() if n != main and any(mpi_call.search(l) for l in b)}
    helpers = set(direct)
    while True:
        more = {n for n, b in bodies.items() if n != main and n not in helpers and calls(b, helpers)}
        more |= {n for n in bodies if n != main and n not in helpers and any(calls(bodies[d], [n]) for d in direct)}
        if not more:
            break
        helpers |= more
    helper_call = re.compile(r'\b(' + '|'.join(sorted(map(re.escape, helpers))) + r')\s*\(') if helpers else None

    # normalisation 1 (time slots) line by line, and selection of L
    slots, inlined, schedule = {}, [], []
    for ln in lines:
        s = ln.strip()
        if s.startswith(('for (', 'for(')):
            init = s[s.index('(') + 1:].split(';')[0]
            for part in init.split(','):
                m = re.match(r'\s*(?:int\s+)?(t\d+)\s*=\s*(.+?)\s*$', part)
                if m:
                    slots[m.group(1)] = m.group(2)
            # the slot definitions are consumed by the inlining below: drop them from the loop header, so the
            # order in which Devito happened to list them does not count
            for t, d in slots.items():
                s = s.replace(f', {t} = {d}', '')
        s1 = re.sub(r'\bt\d+\b', lambda m: f'({slots[m.group(0)]})' if m.group(0) in slots else m.group(0), s)
        inlined.append(s1)
        if s.startswith('#'):
            continue
        if mpi_call.search(s) or (helper_call is not None and helper_call.search(s)):
            schedule.append(s1)
        elif s.startswith(('for (', 'for(')):
            schedule.append('for')
        elif s.startswith(('if (', 'if(')):
            schedule.append('if')
        elif s.startswith('else'):
            schedule.append('else')
        elif s in ('{', '}'):
            schedule.append(s)
    for n in sorted(set(functions or ()) - set(bodies)):
        schedule.append(f'<function {n} not found in the text>')

    return {'raw': hashlib.md5(ccode.encode()).hexdigest(),
            'full': hashlib.md5('\n'.join(inlined).encode()).hexdigest(),
            'comm': hashlib.md5('\n'.join(schedule).encode()).hexdigest(),
            'lines': schedule}


def check_kernels_identical(op):
    """The tripwire (B): compare this operator's communication schedule over all ranks that run it.

    One collective call (every rank sends its three fingerprints, see ``_kernel_fingerprints``, and
    receives everyone's), so every rank sees the same list and takes the same branch:
      * schedules differ -> every rank raises MPIKernelMismatchError (a second collective call fetches
        the schedules, so the message can show the first line that differs);
      * schedules agree but the normalised full texts differ -> only logged (it cannot hang and it
        cannot send wrong data in a message; raising would stop long production runs for nothing --
        the arithmetic is the business of the one-rank comparison gates);
      * all agree -> nothing.
    Free on one process (returns at once, no communication)."""
    comm = _kernel_comm(op)
    if comm is None:
        return
    _require_validated_devito_mpi()
    fp = _kernel_fingerprints(str(op.ccode), main=op.name, functions=list(getattr(op, '_func_table', {}) or {}))
    every = comm.allgather((fp['raw'], fp['full'], fp['comm']))
    if len({e[2] for e in every}) != 1:
        schedules = comm.allgather(fp['lines'])
        first = ''
        for i in range(max(len(x) for x in schedules)):
            row = [x[i] if i < len(x) else '<end>' for x in schedules]
            if len(set(row)) > 1:
                first = f"; first differing line of the schedule (#{i}, per rank): {row}"
                break
        raise MPIKernelMismatchError(
            f"operator {op.name}: the {len(every)} MPI ranks generated C kernels with different communication "
            f"schedules (per rank, md5 raw/normalised/schedule: {every}){first}. The run would hang waiting for "
            f"a message one rank never sends, or exchange the wrong time level. This is a Devito code-generation "
            f"defect (MPI-KERNEL-DETERMINISM).")
    if len({e[1] for e in every}) != 1:
        import logging
        logging.getLogger(__name__).info(
            "operator %s: the ranks' kernels differ outside the communication schedule (per rank md5 "
            "raw/normalised/schedule: %s); same messages, so the run continues", op.name, every)


def _install_hooks():
    import devito
    from devito.passes.iet.parpragma import PragmaShmTransformer
    from devito.passes.iet.languages.openacc import DeviceAccizer, DeviceAccIteration
    from devito.types.parallel import NThreadsBase
    from devito.ir.iet import FindNodes, Transformer
    from devito.operator.operator import Operator
    from devito.tools import flatten

    if getattr(PragmaShmTransformer, '_o133_installed', False):
        return

    class NThreadsSerial(NThreadsBase):
        """The thread count of a serial overflow injection loop: always 1."""
        name = 'nthreads_serial'

        def _arg_defaults(self, **kwargs):
            return {self.name: 1}

    one = NThreadsSerial()

    def marked(candidates):
        # True only for a loop over a sparse dimension that THIS process registered as a GeoHawk
        # overflow object ('p_<name>_ovf', set in ColoredSparse._build); every other loop, in
        # GeoHawk's operators or in a user's own Devito code, goes to Devito's builder unchanged
        return any(getattr(i.dim, 'name', None) in SERIAL_DIMS for i in candidates)

    # CPU: the marked loop gets its own thread count, fixed to 1 at run time
    host = PragmaShmTransformer._make_partree

    def host_make_partree(self, candidates, nthreads=None, *a, **k):
        if marked(candidates):
            return host(self, candidates, one, *a, **k)
        return host(self, candidates, nthreads, *a, **k)
    PragmaShmTransformer._make_partree = host_make_partree

    # device (OpenACC): still an offloaded loop -- Devito's own present(...) clause, never a host
    # loop -- executed by one gang, one worker, one vector lane
    class SerialDeviceAccIteration(DeviceAccIteration):
        @classmethod
        def _make_clauses(cls, **kwargs):
            return super()._make_clauses(**kwargs) + ['num_gangs(1) num_workers(1) vector_length(1)']

    dev = DeviceAccizer._make_partree

    def dev_make_partree(self, candidates, nthreads=None):
        root, partree = dev(self, candidates, nthreads)
        if partree is not None and marked(candidates):
            olds = FindNodes(DeviceAccIteration).visit(partree)
            if not olds:
                raise RuntimeError("O133: a serial overflow injection loop was not offloaded to the device")
            mapper = {}
            for o in olds:
                args = dict(o.args)
                args.pop('pragmas', None)
                mapper[o] = SerialDeviceAccIteration(**args)
            partree = Transformer(mapper).visit(partree)
        return root, partree
    DeviceAccizer._make_partree = dev_make_partree

    # Operator construction: above PARAM_LIMIT, rebuild with fewer parallel colours.
    # ONLY for an operator that contains GeoHawk's own coloured injections: any other operator --
    # a user's own Devito code, or a GeoHawk operator without colour objects -- goes straight to
    # Devito's constructor with its arguments untouched, exactly as if GeoHawk were not imported
    # (hub ruling 2026-10-09 after the O133 review, same principle as the user's O154 ruling). Such
    # an operator may legitimately have 1001 .. 1024 parameters (ctypes' limit is 1024), and the
    # registry and the parameter ledger are left alone for the operator that will contain them.
    new = Operator.__new__

    def o133_new(cls, expressions=None, **kwargs):
        if expressions is None or _IN_PROOF[0]:          # F1's self-proof: not a GeoHawk operator build
            return new(cls, expressions, **kwargs)
        exprs = list(flatten([expressions]))
        pos = {id(e): i for i, e in enumerate(exprs)}
        mine = [w for w in list(_REGISTRY) if any(id(e) in pos for c in w._calls for e in _as_list(c[3]))]
        if not mine:
            if _built_by_geohawk():
                # a GeoHawk operator with no coloured injection in it: as before O133's review, the
                # wrappers waiting so far are released (their operator is not this one, or was built
                # from transformed equations), so a stale entry cannot shrink later budgets
                del _REGISTRY[:]
            return new(cls, expressions, **kwargs)
        # a fixed order: where each wrapper's first equation sits in this operator
        mine.sort(key=lambda w: min(pos[id(e)] for c in w._calls for e in _as_list(c[3]) if id(e) in pos))
        try:
            while True:
                op = new(cls, exprs, **kwargs)
                n = len(op.parameters)
                if n <= PARAM_LIMIT:
                    return op
                swapped = False
                for w in mine:
                    pairs = w._rebuild_tighter()
                    if pairs is None:
                        continue
                    for old, newe in pairs:
                        idx = [i for i, e in enumerate(exprs) if any(e is o for o in _as_list(old))]
                        if not idx:
                            continue
                        exprs = exprs[:idx[0]] + _as_list(newe) + [e for i, e in enumerate(exprs)
                                                               if i > idx[0] and i not in idx]
                    swapped = True
                if not swapped:
                    raise RuntimeError(
                        f"O133: operator {op.name} has {n} parameters (> {PARAM_LIMIT}; ctypes refuses "
                        f"> 1024) even with every overflowing injection in one serial object")
        finally:
            # these injections now belong to a built operator; a GeoHawk-built operator releases
            # every waiting wrapper (round-1 behaviour), anything else only its own
            if _built_by_geohawk():
                del _REGISTRY[:]
            else:
                _REGISTRY[:] = [w for w in _REGISTRY if not any(w is m for m in mine)]

    # MPI-KERNEL-DETERMINISM (A): Devito's halo-merge pass looks the helper up by its module-level name at
    # every call, so replacing that name reaches it. Installed only on the validated Devito version; on any
    # other version the tripwire below refuses multi-rank GeoHawk operators instead.
    import devito.passes.iet.mpi as devito_mpi
    zip_eq = devito_mpi._semantical_eq_loc_indices

    def semantical_eq_loc_indices(hsf0, hsf1):
        if _GEOHAWK_BUILD[0] and _BY_KEY_HALO_MERGE:
            return _semantical_eq_loc_indices_by_key(hsf0, hsf1)
        return zip_eq(hsf0, hsf1)       # a user's own operator: Devito's code, untouched
    semantical_eq_loc_indices.devito_original = zip_eq      # kept reachable for the red-twin tests
    if devito.__version__ in VALIDATED_DEVITO:
        devito_mpi._semantical_eq_loc_indices = semantical_eq_loc_indices

    def operator_new(cls, expressions=None, **kwargs):
        # (A) is switched on for the duration of a GeoHawk build only; (B) runs once on the finished
        # operator (after O133's rebuilds, if any), before anything can apply it
        if expressions is None or not _built_by_geohawk():
            return o133_new(cls, expressions, **kwargs)
        _GEOHAWK_BUILD[0] += 1
        try:
            op = o133_new(cls, expressions, **kwargs)
        finally:
            _GEOHAWK_BUILD[0] -= 1
        check_kernels_identical(op)
        return op
    Operator.__new__ = operator_new
    PragmaShmTransformer._o133_installed = True


_install_hooks()
