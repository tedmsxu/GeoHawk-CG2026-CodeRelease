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

# source: GeoHawk/verification.py
"""Checks that a simulation and its "backward" (adjoint) version really are transposes of each other.

In imaging and inversion we run every wave simulation twice: forward (source -> receivers,
this is the modelling operator F) and backward (receivers -> model, the adjoint F^T, which is
what reverse-time migration and every gradient use). If the backward run is not EXACTLY the
transpose of the forward one, migration images are subtly wrong and an inversion converges to
the wrong model, often without any visible error. This module holds the reusable tests for that
property. It is pure numpy and knows no physics: an operator comes in as a Python function on
1-D arrays, so the same test serves a 3 x 3 matrix and a 3-D finite-difference simulation.
The words are explained in docs/GLOSSARY.md (entries *adjoint (G^T)*, *dot-product test*).

Physics
-------
Any linear operator the library runs (a simulation with a fixed model, a migration, a
Jacobian) is one big real matrix F. Its adjoint is the transpose F^T, defined by

    <F a, b>  ==  <a, F^T b>        for every pair of vectors a, b,

where <x, y> = sum_i x_i * y_i is the ordinary dot product. Nothing physical enters this
identity: not the medium, not the boundary, not the absorbing-layer coefficients (the test
passes even with random, unphysical absorbing-layer coefficients). So in float64 with clean
inputs the two sides must agree to machine precision (relative difference 1e-13 or better) for
any operator pair, at any problem size. A worse reading is a programming defect (an input
silently rounded, a precision dropped, an overflow), never a "numerical effect" to be hidden by
a looser threshold.

Why random vectors are enough: write E = (claimed adjoint) - F^T. The test measures a^T E b,
which is zero for random a, b only on a set of probability zero. One draw therefore detects
E != 0, at the cost of one forward and one adjoint run.

Contents
--------
representable          round a vector to values a float32 store keeps exactly
machine_tolerance      the pass threshold for a given precision (float64 / float32)
dot_product_test       one dot-product trial; returns an AdjointGateResult
assert_adjoint_pair    the same, raising AssertionError with a diagnosis on failure
assert_machine_precision  the strict form: demand machine precision (float64 only)
additivity_error / assert_additive   is F(a + b) = F(a) + F(b)? (a dot-product test cannot tell)
guarded_ratio / GuardedRatio   a ratio that refuses to compare two numbers that are both noise

Why it is done this way
-----------------------
Two rules keep the test at machine precision (both measured on the acoustic engine):

1. Feed values that survive the storage precision of the input. ``AcquisitionPhysicalSpace``
   stores waveforms as float32, so a raw float64 random vector is rounded (relative change
   about 6e-8) on the way in and the test then reads about 2e-8: the rounding, not the
   adjoint. Drawing the vectors through a float32 round trip (``representable``) restores
   2.2e-16. An impulse (values 0.0 and 1.0) is exact at any precision, which is why
   impulse-based checks never show this failure, and why comparing the two locates it.
2. Judge each precision against its own floor. In float32 the test detects only gross
   (order-one) errors; a certificate of exactness needs float64.

How to read a failure: an order-one error = wrong sign, a time index shifted by one, or a
coefficient applied on the wrong side of a derivative; about 1e-8 in float64 = an input was
rounded to float32 somewhere upstream; both dot products about 0 = the source never reached
the receivers (the magnitude check turns this into a failure instead of a false pass).

Measured results of this test on the engines (operator level, homogeneous model, float64):
acoustic 2.2e-16, Maxwell Ey->Ey 1.3e-15, elastic fz->vz 1.1e-15, telegrapher E->E 2.3e-15.
The tests that use this module for every engine are in
tests/GeoHawk/simulations/test_adjoint_gate.py.

Pitfalls
--------
* A passing dot-product test proves only that the pair are transposes. It says nothing about
  whether F itself is linear (use ``assert_additive``) or whether F is the right physics (that
  needs a comparison with an exact solution or a Taylor test).

Notes for maintainers
---------------------
Rules 1 and 2 were measured on 2026-08-24 (acoustic). The verb-level floors measured then:
float64 2.2e-16 (tolerance 1e-12 used at the time), float32 about 1.5e-6 (tolerance 1e-4). The
thresholds the code applies now are DEFAULT_TOL below (1e-13 / 1e-5).
The full failure-signature table is in the workspace tutorial
GPR_FWI_WORKSPACE/jacobian_time_acoustic/acoustic_adjoint_tutorial.pdf, section 7.8 (outside
this repository); the assertion messages below still cite it.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

__all__ = ["GuardedRatio", "guarded_ratio",
           "AdjointGateResult", "representable", "machine_tolerance",
           "dot_product_test", "assert_adjoint_pair", "assert_machine_precision",
           "additivity_error", "assert_additive"]

# PASS thresholds on the NORMALISED residual (see `eps` below): measured flat at 4e-17..6e-16
# in fp64 and ~1e-7 in fp32, independent of nt and of how much the inner product cancels, so a
# single constant per dtype serves every operator at every size. Headroom ~2-3 orders.
DEFAULT_TOL = {"float64": 1e-13, "float32": 1e-5}


def representable(x, dtype=np.float32):
    """Round a vector to values that a ``dtype`` store (default float32) keeps exactly.

    The waveform container stores traces in float32. If the test vector has more digits than
    float32 holds, the operator sees a rounded copy while the dot products use the original,
    and the test measures that rounding (about 1e-8) instead of the operator. Rounding the
    vector first makes both see the same numbers, so that error term is exactly zero.

    Parameters
    ----------
    x : array_like
        Any vector or array (any unit; this is pure arithmetic).
    dtype : numpy dtype, optional
        The storage precision to round to. Default float32.

    Returns
    -------
    numpy.ndarray, float64, same shape as ``x``
        ``x`` rounded to ``dtype`` and converted back to float64.

    Examples
    --------
    >>> import numpy as np
    >>> float(representable(np.array([0.1]))[0]) == 0.1
    False
    >>> y = representable(np.array([0.1]))
    >>> bool((representable(y) == y).all())
    True
    """
    x = np.asarray(x, dtype=np.float64)
    return x.astype(dtype).astype(np.float64)


def machine_tolerance(dtype) -> float:
    """Return the pass threshold of the dot-product test for an operator running at ``dtype``.

    Parameters
    ----------
    dtype : numpy dtype or str
        Precision the operator computes in: float64 or float32.

    Returns
    -------
    float
        1e-13 for float64, 1e-5 for float32 (``DEFAULT_TOL``), dimensionless. They apply to the
        normalised residual ``eps`` of ``dot_product_test``.

    Raises
    ------
    ValueError
        For any other dtype: no floor has been measured for it.

    Examples
    --------
    >>> machine_tolerance("float64")
    1e-13
    """
    key = np.dtype(dtype).name
    if key not in DEFAULT_TOL:
        raise ValueError(f"no adjoint-gate tolerance on record for dtype {key!r}; "
                         f"known: {sorted(DEFAULT_TOL)}. Measure a floor first.")
    return DEFAULT_TOL[key]


@dataclass
class AdjointGateResult:
    """The result of one dot-product trial: both dot products, the derived errors and the verdict.

    Attributes
    ----------
    ip_forward, ip_adjoint : float
        <F a, b> and <a, F^T b>.
    ratio : float
        ip_forward / ip_adjoint.
    expected_ratio : float
        What that ratio should be: 1.0 for a true transpose pair.
    eps : float
        |ip_forward - ip_adjoint * expected_ratio| / (||F a|| * ||b||), dimensionless. THE value
        compared with ``tol``. Dividing by the product of the two norms (and not by the dot
        product itself) keeps it at about 1e-16 however much the sum cancels.
    eps_ratio : float
        |1 - ratio / expected_ratio|, the intuitive reading; reported for diagnosis only,
        because it grows with the cancellation.
    magnitude : float
        |ip_forward| / (||F a|| * ||b||). Near zero means the two operators never "met"
        (e.g. the wave never reached the receivers); the trial then fails.
    cancellation : float
        sum |(F a)_i * b_i| / |ip_forward|: how strongly the dot product cancels.
    machine_floor : float
        Machine epsilon of ``dtype`` (2.2e-16 for float64). (The comment at the field says
        "cancellation * eps(dtype)"; the code stores eps(dtype) alone.)
    dtype : str
        Precision of the operator.
    tol, min_magnitude : float
        The thresholds used for ``eps`` and ``magnitude``.
    passed : bool
        True when eps < tol and magnitude > min_magnitude.
    """
    ip_forward: float          # <F a, b>
    ip_adjoint: float          # <a, F^T b>
    ratio: float               # ip_forward / ip_adjoint
    expected_ratio: float      # 1.0 at verb level; e.g. v^2(x_B)/v^2(x_A) at a bare level
    eps: float                 # |ip_f - ip_a| / (||F a|| ||b||)  -- THE GATE VALUE (normalised
                               # by the norm product, so it is flat in nt; see the note below)
    eps_ratio: float           # |1 - ratio/expected_ratio| -- the intuitive "ratio" reading,
                               # reported as a DIAGNOSTIC only: it carries the conditioning
    magnitude: float           # |ip_forward| / (||F a|| ||b||)  -- the 0/0 guard
    cancellation: float        # sum|terms| / |ip_forward| -- how much the inner product cancels
    machine_floor: float       # cancellation * eps(dtype): the BEST eps this trial could show
    dtype: str
    tol: float
    min_magnitude: float
    passed: bool

    def __str__(self):
        return (f"<Fa,b>={self.ip_forward:+.8e}  <a,F^T b>={self.ip_adjoint:+.8e}  "
                f"eps={self.eps:.3e} (tol {self.tol:.0e}, {self.dtype})  "
                f"[ratio-reading {self.eps_ratio:.1e}, cancel {self.cancellation:.0f}x]  "
                f"mag={self.magnitude:.1e}  {'PASS' if self.passed else 'FAIL'}")


def dot_product_test(forward: Callable, adjoint: Callable, n_in: int,
                     n_out: Optional[int] = None, *,
                     dtype="float64", expected_ratio: float = 1.0,
                     seed: int = 1, representable_dtype=np.float32,
                     tol: Optional[float] = None,
                     min_magnitude: float = 1e-9) -> AdjointGateResult:
    """Run ONE dot-product test on an operator pair: is ``adjoint`` the transpose of ``forward``?

    Physics
    -------
    Draws random vectors a (length n_in) and b (length n_out), computes d = F a and
    m = F^T b, and compares <d, b> with <a, m>. For an exact transpose pair they are equal up
    to rounding. The verdict uses

        eps = |<d, b> - <a, m> * expected_ratio| / (||d|| * ||b||)

    which by the Cauchy-Schwarz inequality is bounded by machine epsilon however much the sum
    cancels, so one threshold per precision serves every operator and every record length.

    Parameters
    ----------
    forward, adjoint : callables on 1-D float64 numpy arrays
        ``forward``: length ``n_in`` -> length ``n_out``;
        ``adjoint``: length ``n_out`` -> length ``n_in``. Anything with a flat-vector view of
        its domain and range fits -- a verb wrapped in three lines, a matrix, a Jacobian. Time
        reversal, scalings, trace registrations all belong INSIDE the callables: the gate sees
        the operator pair as the caller's users see it.
    n_in, n_out : domain / range lengths (``n_out`` defaults to ``n_in``).
    dtype : the precision the OPERATOR runs at -- selects the PASS threshold
        (``machine_tolerance``), overridable via ``tol``.
    expected_ratio : what <Fa,b>/<a,F^T b> should equal. 1.0 unless the pair is deliberately
        unbalanced (e.g. a bare propagator whose transpose carries v^2(x_B)/v^2(x_A)).
    representable_dtype : the vectors are drawn i.i.d. Gaussian, then rounded to values exactly
        representable at this dtype (None = raw float64) -- rule 1 in the module docstring.
    min_magnitude : reject the 0/0 spurious pass: |<Fa,b>| / (||Fa|| ||b||) must exceed this,
        else the operators never coupled (wrong geometry, too-short record) and the ratio means
        nothing. That case FAILS -- silence is not a pass. Default 1e-9.
    seed : int
        Seed of the random generator (default 1), so a trial is reproducible.
    tol : float, optional
        Override of the threshold for ``eps``.

    Returns
    -------
    AdjointGateResult
        Both dot products, ``eps``, the diagnostics and ``passed``.

    Raises
    ------
    ValueError
        If ``forward`` or ``adjoint`` returns an array of the wrong length.

    Examples
    --------
    A matrix and its transpose pass; a matrix paired with itself (not symmetric) fails:

    >>> import numpy as np
    >>> A = np.arange(6.0).reshape(3, 2)
    >>> dot_product_test(lambda x: A @ x, lambda y: A.T @ y, n_in=2, n_out=3).passed
    True
    >>> B = np.array([[1.0, 2.0], [0.0, 1.0]])
    >>> dot_product_test(lambda x: B @ x, lambda y: B @ y, n_in=2).passed
    False

    Pitfalls
    --------
    * Time reversal, scalings and trace bookkeeping belong INSIDE the two functions: the test
      sees the pair exactly as a user calls it.
    * A pass says nothing about linearity: a distortion applied identically on both sides
      cancels. Use ``assert_additive`` for that.
    """
    n_out = n_in if n_out is None else n_out
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n_in)
    b = rng.standard_normal(n_out)
    if representable_dtype is not None:
        a = representable(a, representable_dtype)
        b = representable(b, representable_dtype)

    d = np.asarray(forward(a), dtype=np.float64).reshape(-1)
    m = np.asarray(adjoint(b), dtype=np.float64).reshape(-1)
    if d.shape != (n_out,) or m.shape != (n_in,):
        raise ValueError(f"shape contract broken: forward returned {d.shape} (want ({n_out},)), "
                         f"adjoint returned {m.shape} (want ({n_in},)).")

    ip1 = float(np.dot(d, b))
    ip2 = float(np.dot(a, m))
    # CONDITIONING. An inner product that cancels by a factor C cannot be resolved below
    # C * eps(dtype), no matter how exact the operators are -- this is the arithmetic of the
    # SUM, not a property of the adjoint. Reporting it turns "why is this engine 200x worse"
    # from a mystery into a number (measured 2026-08-25: maxwell C=512 -> floor 1.1e-13, while
    # the same engine at a better-conditioned nt gives C=4 and eps=1.1e-16).
    terms = np.abs(d * b).sum()
    cancellation = float(terms / abs(ip1)) if ip1 != 0.0 else float("inf")
    machine_floor = float(np.finfo(np.dtype(dtype)).eps)
    scale = float(np.linalg.norm(d) * np.linalg.norm(b))
    magnitude = abs(ip1) / scale if scale > 0.0 else 0.0
    ratio = ip1 / ip2 if ip2 != 0.0 else float("inf")
    eps_ratio = abs(1.0 - ratio / expected_ratio)
    # THE GATE VALUE. Normalise the residual by the NORM PRODUCT, not by the inner product.
    # By Cauchy-Schwarz the round-off in either inner product is at most
    # eps(dtype) * sum|d_i b_i| <= eps(dtype) * ||d|| ||b||, so this quotient is bounded by
    # machine epsilon NO MATTER how much the sum cancels -- measured flat at ~1e-16 for
    # nt = 150 ... 6000 while the ratio reading rose 6.7e-16 -> 1.5e-13 over the same span.
    # Dividing by |ip| instead (the intuitive choice, kept as eps_ratio) multiplies the answer
    # by the cancellation factor, which turns the threshold into a function of nt and of the
    # source/receiver pair -- i.e. a statement about the TEST rather than about the operator.
    eps = abs(ip1 - ip2 * expected_ratio) / scale if scale > 0.0 else float("inf")
    tol = machine_tolerance(dtype) if tol is None else float(tol)
    passed = bool(eps < tol and magnitude > min_magnitude)
    return AdjointGateResult(ip_forward=ip1, ip_adjoint=ip2, ratio=ratio,
                             expected_ratio=expected_ratio, eps=eps, eps_ratio=eps_ratio,
                             magnitude=magnitude,
                             cancellation=cancellation, machine_floor=machine_floor,
                             dtype=np.dtype(dtype).name, tol=tol,
                             min_magnitude=min_magnitude, passed=passed)


def assert_adjoint_pair(forward: Callable, adjoint: Callable, n_in: int,
                        n_out: Optional[int] = None, *, name: str = "operator",
                        **kwargs) -> AdjointGateResult:
    """Run ``dot_product_test`` and raise AssertionError, with a diagnosis, if it fails.

    This is the check every engine's adjoint route, and every future linear operator that
    claims a transpose, goes through in its test file.

    Parameters
    ----------
    forward, adjoint, n_in, n_out
        As in ``dot_product_test``.
    name : str
        Label used in the error message.
    **kwargs
        Passed on to ``dot_product_test`` (dtype, seed, tol, ...).

    Returns
    -------
    AdjointGateResult
        Returned on success, so a test can also print or pin the number.

    Raises
    ------
    AssertionError
        If both dot products are about zero (the operators never coupled: check the geometry
        and the record length), or if ``eps`` is above the threshold.
    """
    r = dot_product_test(forward, adjoint, n_in, n_out, **kwargs)
    if r.passed:
        return r
    if r.magnitude <= r.min_magnitude:
        raise AssertionError(
            f"[{name}] both inner products are ~0 (magnitude {r.magnitude:.1e} <= "
            f"{r.min_magnitude:.0e}): the two operators never coupled. Check the geometry and "
            f"the record length -- do NOT read the ratio ({r.ratio:.3e}) as meaningful. {r}")
    raise AssertionError(
        f"[{name}] dot-product test FAILED: eps={r.eps:.3e} vs tol {r.tol:.0e} ({r.dtype}). "
        f"A real adjointness break is O(1) (sign / shifted index / coefficient on the wrong "
        f"side); ~1e-8 in fp64 means the INPUT was silently truncated upstream (historical "
        f"case: the Acquisition container stores waveforms in float32 -- feed "
        f"`representable` values). Signature table: GPR_FWI_WORKSPACE/"
        f"jacobian_time_acoustic/acoustic_adjoint_tutorial.pdf S7.8. {r}")


def assert_machine_precision(forward: Callable, adjoint: Callable, n_in: int,
                             n_out: Optional[int] = None, *, name: str = "operator",
                             margin: float = 50.0, **kwargs) -> AdjointGateResult:
    """The STRONG form of the gate: demand machine precision, conditioning accounted for.

    ``assert_adjoint_pair`` uses a fixed generous tolerance and answers "is this pair adjoint at
    all". This asks the sharper question -- "is it adjoint to the limit of the arithmetic" --
    which catches a slow drift long before it reaches the generous tolerance.

    Because ``eps`` is normalised by the norm product it is already flat in nt and immune to
    cancellation, so the bar is simply ``margin * eps(dtype)`` -- a constant. (An EARLIER design
    normalised by the inner product and therefore had to carry a ``cancellation`` factor in the
    bar; the normalisation removes the need. ``cancellation`` and ``eps_ratio`` are still
    reported, because when someone computes the ratio by hand and gets 1e-13 at large nt, those
    two numbers are the explanation.)

    float64 only by intent: in float32 the floor is ~1e-7 and there is no machine precision left
    to assert. Use ``assert_adjoint_pair`` there.

    Parameters
    ----------
    forward, adjoint, n_in, n_out, name
        As in ``assert_adjoint_pair``.
    margin : float
        The bar is margin * eps(dtype); default 50, i.e. 1.1e-14 in float64.
    **kwargs
        Passed on to ``dot_product_test``; ``dtype`` defaults to float64.

    Returns
    -------
    AdjointGateResult

    Raises
    ------
    AssertionError
        If the operators never coupled, or if eps >= margin * eps(dtype).
    """
    kwargs.setdefault("dtype", "float64")
    r = dot_product_test(forward, adjoint, n_in, n_out, **kwargs)
    bar = margin * r.machine_floor
    if r.magnitude <= r.min_magnitude:
        raise AssertionError(f"[{name}] the operators never coupled; {r}")
    if r.eps >= bar:
        raise AssertionError(
            f"[{name}] NOT at machine precision: eps={r.eps:.3e} >= {margin:g} x "
            f"eps_{r.dtype} = {bar:.3e}. The adjoint "
            f"identity is algebraic, so a well-conditioned fp64 pair reaches ~1e-16; a value "
            f"near 1e-8 means the INPUT was truncated upstream (rule 1 in this module), not "
            f"that round-off accumulated. {r}")
    return r


def additivity_error(op: Callable, n_in: int, *, seed: int = 11,
                     representable_dtype=np.float32) -> float:
    """Measure how far an operator is from linear: the relative error of F(a + b) = F(a) + F(b).

    THE GAP THIS CLOSES. A dot-product test certifies a TRANSPOSE; it does not certify
    LINEARITY, and it cannot: both sides run the operator once, so any per-run distortion
    shared by F and F^T cancels out of the ratio and the gate reads machine precision while the
    operator is not linear at all. That blind spot is not hypothetical: when
    ``AcquisitionPhysicalSpace`` stored waveforms in float32, every trace entering a solver was
    rounded, yet the adjoint test read 1e-16, because the ONE injection was rounded identically
    on both sides. It showed only when the time-domain Jacobian began combining SEVERAL runs of
    the same operator, where the rounding no longer cancels.

    WHY THIS TEST AND NOT ANOTHER. Rounding is HOMOGENEOUS but not ADDITIVE:
    ``R(2x) = 2R(x)`` exactly (binary scaling shifts the exponent and leaves the mantissa
    alone) while ``R(x+y) != R(x)+R(y)``. So a scaling check passes through a truncation and
    tells you nothing; only additivity exposes it. When this returns ~1e-8 in an fp64 run, look
    for a float32 store on the input path -- do not look for accumulated round-off, which is
    orders smaller.

    Run it on any operator that will be used more than once per problem: a Jacobian, a Born
    modeller, anything an optimiser will call in a loop.

    Parameters
    ----------
    op : callable
        The operator, on 1-D float64 arrays of length ``n_in``.
    n_in : int
        Length of the input vector.
    seed : int
        Random seed (default 11).
    representable_dtype : numpy dtype or None
        Round the random inputs to this precision first (default float32; see ``representable``).

    Returns
    -------
    float
        max |F(a + b) - F(a) - F(b)| / max |F(a + b)|, dimensionless.

    Raises
    ------
    AssertionError
        If F(a + b) is identically zero (nothing was produced, so no ratio can be formed).

    Examples
    --------
    >>> import numpy as np
    >>> additivity_error(lambda x: 2.0 * x, 4) < 1e-15
    True

    Notes for maintainers
    ---------------------
    The float32 waveform store was found on 2026-08-25 (additivity 5.4e-8, L/L^T 1.5e-10;
    with the payload kept in float64, 2.9e-15 and 3.3e-17).
    """
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n_in)
    b = rng.standard_normal(n_in)
    if representable_dtype is not None:
        a, b = representable(a, representable_dtype), representable(b, representable_dtype)
    fa = np.asarray(op(a), dtype=np.float64).reshape(-1)
    fb = np.asarray(op(b), dtype=np.float64).reshape(-1)
    fab = np.asarray(op(a + b), dtype=np.float64).reshape(-1)
    scale = np.abs(fab).max()
    if scale == 0.0:
        raise AssertionError("additivity_error: F(a+b) is identically zero; the operator never "
                             "produced anything, so the number below would be meaningless.")
    return float(np.abs(fab - (fa + fb)).max() / scale)


def assert_additive(op: Callable, n_in: int, *, name: str = "operator",
                    tol: Optional[float] = None, dtype="float64", **kwargs):
    """Raise AssertionError unless the operator is linear to the precision of the arithmetic.

    See ``additivity_error`` for why a dot-product test cannot replace this check.

    Parameters
    ----------
    op, n_in
        As in ``additivity_error``.
    name : str
        Label for the error message.
    tol : float, optional
        Threshold; default ``machine_tolerance(dtype)`` (1e-13 for float64).
    dtype : str
        Precision of the operator; selects the default ``tol``.
    **kwargs
        Passed on to ``additivity_error``.

    Returns
    -------
    float
        The measured additivity error.

    Raises
    ------
    AssertionError
        If the error is >= tol (a value near 1e-7..1e-8 in a float64 run points to a float32
        store on the input path).
    """
    tol = machine_tolerance(dtype) if tol is None else float(tol)
    e = additivity_error(op, n_in, **kwargs)
    if e >= tol:
        raise AssertionError(
            f"[{name}] NOT linear: |F(a+b) - F(a) - F(b)| / |F(a+b)| = {e:.3e} >= {tol:.0e}. "
            f"Rounding is homogeneous but not additive, so a value near float32 epsilon "
            f"(1e-7..1e-8) in an fp64 run means the INPUT PATH stores at float32 somewhere -- "
            f"not that round-off accumulated. A dot-product test cannot see this: it runs the "
            f"operator once per side and the distortion cancels.")
    return e


# --------------------------------------------------------------------------- guarded ratios
class GuardedRatio:
    """The result of ``guarded_ratio``: a ratio value OR the verdict "cannot be measured".

    ``indeterminate`` is a THIRD outcome, deliberately distinct from pass and fail: a yes/no
    check forces "could not measure" into one of two wrong boxes. Using the object as a truth
    value (``if r:``) raises TypeError, so indeterminate can never be silently read as either.

    Attributes
    ----------
    value : float or None
        num / den, or None when indeterminate.
    indeterminate : bool
        True when both magnitudes, or the denominator alone, are below the floor.
    reason : str
        Why it is indeterminate ('' otherwise).
    num, den, floor : float
        |num|, |den| and the floor that were compared.
    """

    __slots__ = ("value", "indeterminate", "reason", "num", "den", "floor")

    def __init__(self, value, indeterminate, reason, num, den, floor):
        self.value, self.indeterminate, self.reason = value, indeterminate, reason
        self.num, self.den, self.floor = num, den, floor

    def __bool__(self):
        raise TypeError("GuardedRatio has three outcomes; test `.indeterminate` explicitly "
                        "and then use `.value`.")

    def __repr__(self):
        if self.indeterminate:
            return (f"GuardedRatio(INDETERMINATE: {self.reason}; |num|={self.num:.3e}, "
                    f"|den|={self.den:.3e}, floor={self.floor:.3e})")
        return (f"GuardedRatio({self.value:.6e}; |num|={self.num:.3e}, |den|={self.den:.3e}, "
                f"floor={self.floor:.3e})")


def guarded_ratio(num, den, *, floor, what: str = "") -> GuardedRatio:
    """``num/den`` with a mandatory noise floor, or an INDETERMINATE verdict -- never dust/dust.

    THE TRAP THIS CLOSES: a ratio of two quantities that are both numerical noise ("dust",
    e.g. 1e-25 / 1e-25) reads order one -- or 1e283 -- and a check built on it confidently
    reports pass or fail, when the truth is "this comparison never took place". Example: two
    traces that should both be exactly zero, 3.2e-25 and 3.4e-25, compared as a ratio, look
    like an 11 % disagreement.

    ``floor`` is REQUIRED and has no default, on purpose: the floor must come from the scale of
    the OPERATOR under test (e.g. some ``rel * |L|_max``), which only the caller knows. A
    built-in default would be this trap reborn one layer up.

    Returns a :class:`GuardedRatio`. When ``|num|`` and ``|den|`` are both below ``floor`` the
    verdict is INDETERMINATE -- not pass, not fail -- with both magnitudes in the reason. When
    only the denominator is below the floor the ratio is likewise refused (it would be
    unbounded noise). Both magnitudes are always carried, so a caller can print what was
    actually compared instead of only the verdict.

    Parameters
    ----------
    num, den : float
        Numerator and denominator (same unit; the ratio is dimensionless).
    floor : float, > 0
        Noise level below which a magnitude counts as zero, in the unit of num and den.
    what : str
        Optional label added to the reason text.

    Returns
    -------
    GuardedRatio
        ``.value`` = num/den, or None with ``.indeterminate`` True and a ``.reason``.

    Raises
    ------
    ValueError
        If floor is not positive.

    Examples
    --------
    >>> guarded_ratio(3.2e-25, 3.4e-25, floor=1e-12).indeterminate
    True
    >>> guarded_ratio(2.0, 4.0, floor=1e-12).value
    0.5

    Notes for maintainers
    ---------------------
    Written after the trap struck four times on 2026-08-26 (three times the same person
    re-tripping a guard already written elsewhere): 3.2e-25/3.4e-25 reported as an 11.4 %
    failure; 0.0/1e-300 printed 3.5e+283 and declared a design gate OPEN; 3.9e-40 vs 5.1e-40
    reported 4.8e-2 against an exact ``== 0`` coverage check; and an ``np.allclose`` whose
    default atol exceeded the data. Prose rules did not survive being carried between files; a
    function gets imported.
    """
    import numpy as _np
    a, b, f = float(_np.abs(num)), float(_np.abs(den)), float(floor)
    if not f > 0.0:
        raise ValueError(f"floor must be a positive scale taken from the operator under test; "
                         f"got {floor!r}." + (f" ({what})" if what else ""))
    tag = f" ({what})" if what else ""
    if a < f and b < f:
        return GuardedRatio(None, True, f"both magnitudes below the floor{tag}: dust/dust "
                            f"reads O(1) and means nothing", a, b, f)
    if b < f:
        return GuardedRatio(None, True, f"denominator below the floor{tag}: the ratio would "
                            f"be unbounded noise", a, b, f)
    return GuardedRatio(float(num) / float(den), False, "", a, b, f)

