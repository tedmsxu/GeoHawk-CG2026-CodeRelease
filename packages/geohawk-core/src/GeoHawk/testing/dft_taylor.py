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

"""One Taylor ladder, shared by the seven frequency-domain Jacobian columns.

WHAT THIS ANSWERS, AND WHAT IT DOES NOT
---------------------------------------
Each frequency-domain column already carries a dot-product gate: the sensitivity
operator and its adjoint agree to round-off. That is evidence about the CODE -- the
two loops sum the same numbers in a different order -- and none at all about the
PHYSICS. If the sensitivity kernel is off by a constant, misses a term, or applies
the chain rule one cell across, its adjoint inherits the same error in conjugate
mirror and the dot-product gate still reads 1e-16. This module supplies the gate
that can see such an error: perturb the earth model, re-run the full nonlinear
forward, and ask whether the change in the recorded spectrum is the one the
sensitivity operator predicts, to second order in the size of the perturbation.

CLASS OF GATE (spec DFT_JACOBIAN_TAYLOR_GATES.md section 1.2, and the three-way
classification the project uses): this is a CLASS 2 gate -- it asks whether the
linearised operator is the derivative OF THIS DISCRETE FORWARD. It says nothing
about whether that forward resolves the wave: an under-resolved model that is
consistently under-resolved on both sides still gives slope 2. Do not quote a green
reading here as evidence that the wavefield is solved accurately.

THE STATISTIC
-------------
With a model perturbation direction dm and steps h, h/2, h/4, h/8,

    e2(h) = || F(m + h dm) - F(m) - h * J dm ||     -> O(h^2) iff J is the derivative
    e1(h) = || F(m + h dm) - F(m)         ||        -> O(h),   the control that the
                                                       perturbation was felt at all

and the verdict is the least-squares slope of log e2 against log h, which must be at
least 1.9 (the library's standing figure for its four derivative gates; not relaxed
here). Reported alongside but NEVER asserted: eps_J = e2(h_last)/(h_last*||J dm||),
an upper bound on the relative error of J -- slope 2 says the two agree up to the
curvature term, eps_J says to how many digits.

WHY THERE IS EXACTLY ONE ASSERTED NUMBER PER GATE. A test function with two
independent verdicts loses the second reading whenever the first one goes red, and a
blank is read as "no problem". Everything except the slope is printed into READINGS.

THE ANCHOR, AND WHY IT LIVES IN THIS FILE RATHER THAN IN EACH FIXTURE
---------------------------------------------------------------------
Every engine in this library sizes its absorbing boundary from ONE scalar of the
model -- the fastest wave speed over the cells of the absorbing layer for the acoustic,
variable-density and elastic families (`layer_max` of common/forward_utils.py, called for
`v_max` in build_acoustic_cpml_workspace of acoustic/forward_utils.py, in
build_acoustic_vd_cpml_workspace of acoustic_vd/forward_utils.py and in
build_elastic_cpml_workspace of elastic_iso/forward_utils.py), and 1/sqrt(min(mu*eps)) over
the same layer cells for the Maxwell family (`layer_min`, in build_maxwell_cpml_setup of
maxwell/forward_utils.py). Since CPML_LAYER_VELOCITY (2026-10-19) the layer is filled by
copying the model's outer ring outward, so this scalar is set by the outer ring of the model,
not by its interior. That scalar is a maximum (or a minimum), and a
maximum is not a smooth function of the model: the moment a rung of the ladder moves
it, the absorbing layer is rebuilt and THAT RUNG MARCHED A DIFFERENT OPERATOR. The
slope would then be a number without a premise rather than a failed reading.

The remedy the time-domain elastic column already pays for is a small anchor of
extreme material inside the guard ring, on cells the perturbation cannot reach
(test_jacobian_time_explicit_elastic.py, section 'Taylor, with its anchor'). The remedy that does NOT work is "only ever
perturb downwards": for the acoustic column a positive step in the m = v^2
parameterisation raises the wave speed while a positive step in slowness squared
lowers it, so one probe cannot be one-signed in every chain variant at once.

So each column hands this module a `forward` that returns its own anchor scalar
alongside the spectrum, and the LADDER asserts, bitwise, that the scalar did not
move on any rung. Putting the assertion here rather than in each fixture means the
question "did the anchor actually hold" is answered by the measurement itself, not
by the fixture author remembering to ask.

NO FLOOR UNDER THE LOGARITHM. The time-domain template fits
``np.log(np.maximum(e2, 1e-300))``. The direction is safe, but it turns "the probe
was never felt" into a number instead of a refusal. Here the non-degeneracy of e1
and the strict positivity of e2 are asserted FIRST, and the logarithm is then taken
bare -- the checks that give the reading its resolution run before the verdict, so a
gate that has gone blind cannot pass on its way to them.
"""

import numpy as np

__all__ = ['taylor_ladder', 'assert_taylor', 'degenerate_by_geometry',
           'format_readings', 'DEGENERATE_RATIO', 'SLOPE_FLOOR']

# The slope every derivative gate in this library is held to. Not a knob.
SLOPE_FLOOR = 1.9

# A parameter whose predicted datum perturbation is this far below the datum itself
# is not being tested by this fixture -- in a thin-slab model most of the 21 tilted
# stiffnesses are of that kind. Reported by name and skipped; never silently green.
DEGENERATE_RATIO = 1e-12


def _norm(a):
    """2-norm over every receiver, component and frequency at once, complex included."""
    return float(np.linalg.norm(np.asarray(a).reshape(-1)))


def degenerate_by_geometry(J, dm, derivative_wrt, F0):
    """(is_degenerate, ratio). Costs no solver run -- call it before the ladder.

    A stiffness that does not enter the equations of motion of a thin slab produces
    an identically zero predicted perturbation, so e2 is zero on every rung and the
    slope is undefined. That is a fact about the fixture's geometry, not about the
    operator, and the spec's rule is to name such a parameter and skip it.
    """
    ratio = _norm(J.apply_fwd(dm, derivative_wrt=derivative_wrt)) / _norm(F0)
    return ratio < DEGENERATE_RATIO, ratio


def taylor_ladder(forward, F0, anchor0, J, dm, derivative_wrt, h0, n_rungs=4,
                  keep_residuals=False):
    """Run the ladder. ``forward(h) -> (spectrum, anchor_scalar)``.

    ``keep_residuals=True`` also returns the complex residual vectors R(h) = F(m+h dm) - F(m) - h J dm,
    one per rung, under ``'residuals'``. The 3-D Maxwell record-length rule (spec section 1.5(6))
    reads the Richardson difference D(h) = ||R(h) - 4 R(h/2)||, which cancels the h^2 term exactly
    and can only be formed from the vectors, not from their norms. Off by default so the six
    existing columns call this unchanged and return the same dictionary as before.

    ``forward`` rebuilds the earth model at ``m + h*dm``, rebuilds the engine,
    marches one shot and returns the recorded spectrum in the same shape and order
    as ``J.apply_fwd`` -- (n_src, n_rec, n_freq) complex -- together with the scalar
    its own absorbing layer is sized from.

    ``F0``/``anchor0`` are the unperturbed run, passed in rather than recomputed:
    every gate on one column shares it, so a column of k gates costs 1 + 4k marches
    instead of 5k.
    """
    Jdm = np.asarray(J.apply_fwd(dm, derivative_wrt=derivative_wrt))
    F0 = np.asarray(F0)
    if Jdm.shape != F0.shape:
        raise AssertionError(
            f"the predicted perturbation has shape {Jdm.shape} while the recorded "
            f"spectrum has {F0.shape}. These are two different orderings of the "
            f"same data and comparing them elementwise would be meaningless; fix "
            f"the forward helper, do not reshape.")
    hs = [float(h0) / (2.0 ** k) for k in range(int(n_rungs))]
    e1, e2, anchors, residuals = [], [], [], []
    for h in hs:
        Fh, anchor = forward(h)
        Fh = np.asarray(Fh)
        anchors.append(anchor)
        # Bitwise, not np.isclose: the absorbing layer is rebuilt from this scalar,
        # so any move at all means this rung marched a different operator.
        if not (anchor == anchor0):
            raise AssertionError(
                f"the scalar the absorbing layer is sized from moved "
                f"{anchor0!r} -> {anchor!r} at h = {h:g}. This rung marched a "
                f"DIFFERENT discrete operator, so its residual is not a reading "
                f"about the sensitivity operator at all. Raise the anchor inside "
                f"the guard ring or shrink the step -- do not relax anything here.")
        e1.append(_norm(Fh - F0))
        R = Fh - F0 - h * Jdm
        e2.append(_norm(R))
        if keep_residuals:
            residuals.append(np.array(R, dtype=np.complex128, copy=True))
    out = {'h': hs, 'e1': e1, 'e2': e2, 'anchors': anchors,
           'norm_F0': _norm(F0), 'norm_Jdm': _norm(Jdm),
           'derivative_wrt': derivative_wrt}
    if keep_residuals:
        # Also Jdm itself: the D rule normalises D(h) by h*||J dm||, and the endpoint pre-registration
        # (A1-A6) compares residual phases against (J dm)_k bin by bin.
        out['residuals'] = residuals
        out['Jdm'] = np.array(Jdm, dtype=np.complex128, copy=True)
    return out


def _slope(hs, e2):
    return float(np.polyfit(np.log(np.asarray(hs, dtype=np.float64)),
                            np.log(np.asarray(e2, dtype=np.float64)), 1)[0])


def format_readings(gate, lad, slope, eps_J, config):
    """The READINGS block. Same shape as the time-domain columns' A2-5 lines."""
    ratios = [lad['e2'][k] / lad['e2'][k + 1] for k in range(len(lad['e2']) - 1)]
    return (
        f"\nTaylor [{gate}]\n"
        f"  config : {config}\n"
        f"  h      : " + "  ".join(f"{h:.6e}" for h in lad['h']) + "\n"
        f"  e2     : " + "  ".join(f"{v:.6e}" for v in lad['e2']) + "\n"
        f"  e1     : " + "  ".join(f"{v:.6e}" for v in lad['e1']) + "\n"
        f"  e2 successive ratios (4 if the residual is quadratic): "
        + "  ".join(f"{r:.3f}" for r in ratios) + "\n"
        f"  |F(m)| = {lad['norm_F0']:.6e}   |J dm| = {lad['norm_Jdm']:.6e}\n"
        f"  anchor scalar (bitwise equal on every rung): {lad['anchors'][0]!r}\n"
        f"  slope  = {slope:.4f}   (floor {SLOPE_FLOOR})   eps_J = {eps_J:.3e}\n"
        f"  NOTE: class-2 gate -- it constrains the sensitivity operator against THIS\n"
        f"        discrete forward and says nothing about how well that forward\n"
        f"        resolves the wave.\n")


def assert_taylor(lad, gate, config, capsys_print=print):
    """The single verdict, with its resolution checks running BEFORE it.

    Failure directions, pre-registered (spec section 1.2):
      slope ~ 2  the sensitivity operator is the derivative;
      slope ~ 1  the linearisation drops a term -- a source-cell term, a staggered
                 cross-term, or one component of the chain rule;
      slope ~ 0  it is off by a constant, and e2/(h*|J dm|) names that constant
                 (a one-sample registration phase, a missing cell volume, a sign);
      2 then 1   a fixed relative error eps in the operator, eps being the value the
                 ratio settles at. In double precision the curvature term is nowhere
                 near the rounding floor after only three halvings, so a collapse at
                 small h is a property of the operator, not of the arithmetic.
    """
    e1, e2, hs = lad['e1'], lad['e2'], lad['h']

    # -- resolution checks first: a blind gate must not be able to pass ---------
    if lad['norm_F0'] <= 0.0:
        raise AssertionError(f"{gate}: the unperturbed record is identically zero -- "
                             "nothing was recorded, so nothing is being tested.")
    if e1[0] <= DEGENERATE_RATIO * lad['norm_F0']:
        raise AssertionError(
            f"{gate}: DEGENERATE -- the largest step changed the record by "
            f"{e1[0]:.3e} against a record of {lad['norm_F0']:.3e}, i.e. the probe "
            f"was not felt. A residual that small is not evidence of a good "
            f"derivative; it is evidence that nothing was perturbed.")
    if lad['norm_Jdm'] <= 0.0:
        raise AssertionError(f"{gate}: the predicted perturbation is identically zero; "
                             "eps_J would be a division by zero and the slope would "
                             "describe the record's own curvature, not the operator.")
    if not all(v > 0.0 for v in e2):
        raise AssertionError(
            f"{gate}: e2 has a zero entry {e2!r}. The logarithm is taken bare here "
            "on purpose -- a floor would turn this into a slope instead of a "
            "refusal. Either the perturbation is not felt at that rung or the two "
            "sides are bit-identical, and both need reading, not fitting.")

    # -- the one verdict --------------------------------------------------------
    slope = _slope(hs, e2)
    eps_J = e2[-1] / (hs[-1] * lad['norm_Jdm'])
    capsys_print(format_readings(gate, lad, slope, eps_J, config))
    assert slope >= SLOPE_FLOOR, (
        f"{gate}: the residual falls as h^{slope:.3f}, not h^2 -- the sensitivity "
        f"operator is not the derivative of this forward.\n"
        f"  e2 = {['%.4e' % v for v in e2]}\n"
        f"  successive ratios = "
        f"{['%.3f' % (e2[k] / e2[k + 1]) for k in range(len(e2) - 1)]} (4 = quadratic)\n"
        f"  e2/(h |J dm|)     = "
        f"{['%.4e' % (e2[k] / (hs[k] * lad['norm_Jdm'])) for k in range(len(e2))]}\n"
        f"  Read it: a flat ratio near 1 names a missing constant; a ratio of 2 "
        f"between rungs means a term is missing; a value that is quadratic at large "
        f"h and flattens at small h is a fixed relative error in the operator of "
        f"about the flattened value.\n"
        f"  config = {config}")
    return slope, eps_J
