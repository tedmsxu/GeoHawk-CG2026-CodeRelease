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

"""The fault -> gate coverage matrix, as a first-class artifact (Part II §17.2).

Each entry names a plausible, REAL mistake, how to inject it, and which gate(s) must fail on it.
Three properties are enforced by ``test_vti_faults.py`` rather than assumed:

  1. every fault is caught by at least one gate that EXISTS and is enabled;
  2. every gate is exercised by at least one fault;
  3. the injection still applies -- a source anchor that no longer matches raises
     :class:`MutationError`, which is a red result, not a skip.

``status`` is honest about coverage:
  ``'proven'``  the gate exists and the fault test runs today.
  ``'pending'`` the CATCHING GATE is not written yet (tier 2). The fault stays in the matrix so
                the hole is visible; Part II is explicit that a fault no gate catches is a
                missing gate, not an acceptable risk.
  ``'blocked'`` the fault cannot occur because the feature does not exist (the free surface, D-2).
                Recorded with the reason instead of quietly deleted, so it comes back with the
                feature.
"""
from collections import namedtuple

Fault = namedtuple('Fault', 'name kind spec caught_by status note')

#: Anchors are exact source text from elastic_iso/forward_utils.py. They are deliberately verbose:
#: an anchor that could match twice is refused by the harness.
_SHEAR_TERMS_ANCHOR = """_SHEAR_TERMS = {'txy': [('vx', 'y'), ('vy', 'x')],
                'txz': [('vx', 'z'), ('vz', 'x')],
                'tyz': [('vy', 'z'), ('vz', 'y')]}"""

_SHEAR_STIFFNESS_ANCHOR = "_SHEAR_STIFFNESS = {'txy': 'c66', 'txz': 'c44', 'tyz': 'c44'}"

_DIAG_STIFFNESS_ANCHOR = """_DIAG_STIFFNESS = {
    'txx': {'x': 'c11', 'y': 'c12', 'z': 'c13'},
    'tyy': {'x': 'c12', 'y': 'c11', 'z': 'c13'},
    'tzz': {'x': 'c13', 'y': 'c13', 'z': 'c33'},
}"""

_HARMONIC_ANCHOR = """        out = material_at_stagger(np.where(fluid, 1.0, arr), shift, 'harmonic')"""


FAULTS = [
    # ---------------------------------------------------------------- model-level (free)
    Fault('c12_sign', 'model',
          dict(cls='MaterialGridVTI', attr='c12',
               make=lambda: property(lambda self: self.c11 + 2.0 * self.c66)),
          ('g0_1_voigt_structure', 'g1_5_uniform_dilatation'), 'proven',
          'c12 = c11 + 2 c66 instead of c11 - 2 c66: the classic porting sign error. Structural, '
          'so G0.1 catches it instantly; G1.5 confirms it reaches the equations.'),

    Fault('vmax_from_vp0', 'model',
          dict(cls='MaterialGridVTI', attr='velocity',
               make=lambda: property(lambda self: __import__('numpy').sqrt(self.c33 / self.rho))),
          ('g0_6_vmax_is_the_angular_maximum',), 'proven',
          'CFL bound taken from the vertical P velocity instead of the angular maximum. Safe for '
          'most media and catastrophic for a few -- exactly the failure G0.6 exists for.'),

    Fault('vmin_from_vs0', 'model',
          dict(cls='MaterialGridVTI', attr='velocity_min',
               make=lambda: property(lambda self: __import__('numpy').sqrt(self.c44 / self.rho))),
          ('g0_6_vmin_is_the_qsv_group_minimum',), 'proven',
          'Dispersion guardrail fed Vs0 instead of the qSV group minimum: under-resolves by up '
          'to 1.75x under triplication, and the artifacts look like geology.'),

    Fault('c13_wrong_root', 'model',
          dict(cls='MaterialGridVTI', attr='c13', make=None),   # built in the test from the model
          ('g2_5_qp_polarization_angle_matches_the_christoffel_prediction',), 'proven',
          'c13 -> -c13 - 2 c44 leaves EVERY phase and group velocity unchanged (eq. 32 depends on '
          '(c13+c44)^2) and reverses the qP polarization. Only a polarization gate can see it; '
          'G2.5 is tier 2.'),

    Fault('eps_delta_swap', 'model', dict(swap=('epsilon', 'delta')),
          ('g2_6_qp_wavefront_matches_the_exact_group_velocity',), 'proven',
          'Swapping epsilon and delta survives G0.x, G1.x and G2.1-G2.4 completely intact. Only '
          'the elliptical/wavefront-shape gate sees it.'),

    # ---------------------------------------------------------------- source-level
    Fault('shear_sign', 'source',
          dict(module='elastic_iso.forward_utils',
               subs=[(_SHEAR_TERMS_ANCHOR,
                      _SHEAR_TERMS_ANCHOR.replace("'txz': [('vx', 'z'), ('vz', 'x')]",
                                                  "'txz': [('vx', 'z')]"))]),
          ('g1_4_rigid_rotation',), 'proven',
          "d_t sigma_xz built from only one of its two velocity gradients. The medium still "
          "propagates plausible waves; the strain rate is no longer symmetric, so a rigid "
          "rotation generates stress and G1.4 -- the only gate that sees errors present in the "
          "isotropic limit too -- fails."),

    Fault('c44_c66_swap', 'source',
          dict(module='elastic_iso.forward_utils',
               subs=[(_SHEAR_STIFFNESS_ANCHOR,
                      "_SHEAR_STIFFNESS = {'txy': 'c44', 'txz': 'c66', 'tyz': 'c66'}")]),
          ('g1_5_pure_shear', 'g2_3_azimuthal_isotropy'), 'proven',
          'c44 and c66 filled into the wrong shear slots. The three slots already exist in the '
          'isotropic engine and all held mu, so this is the most natural VTI mistake there is; '
          'it is invisible in an isotropic medium and invisible in 2D P-SV.'),

    Fault('stiffness_transpose', 'source',
          dict(module='elastic_iso.forward_utils',
               subs=[(_DIAG_STIFFNESS_ANCHOR,
                      _DIAG_STIFFNESS_ANCHOR.replace("'txx': {'x': 'c11', 'y': 'c12', 'z': 'c13'}",
                                                     "'txx': {'x': 'c11', 'y': 'c13', 'z': 'c12'}"))]),
          ('g1_5_uniaxial_strain',), 'proven',
          'c12 and c13 exchanged in the sigma_xx row: a transposed stiffness assembly. SINGLE '
          'COVERAGE, and the fault suite is what established that: the hydrostatic/dilatation '
          'gate measures only the ROW SUM c11 + c12 + c13, which a permutation WITHIN the row '
          'leaves invariant (measured: 1.93e-10 healthy, 1.93e-10 broken -- identical). Only the '
          'uniaxial-strain gate, which drives one axis at a time, isolates individual entries. '
          'Treat its removal or weakening as a serious change.'),

    Fault('arithmetic_shear_average', 'source',
          dict(module='elastic_iso.forward_utils',
               subs=[(_HARMONIC_ANCHOR,
                      _HARMONIC_ANCHOR.replace("'harmonic'", "'arithmetic'"))]),
          ('g4_3_interface_convergence_order',), 'proven',
          'Arithmetic instead of harmonic averaging of the shear stiffness. Completely invisible '
          'on a smooth or grid-conforming model -- it only degrades the interface convergence '
          'order from 2 to 1, so G4.3 is the ONLY gate that can see it (single coverage).'),

    Fault('poststack_rtm_vti_untested', 'blocked', {},
          ('g_vti_poststack_kinematics',), 'blocked',
          'RTM with an anisotropic material is OUT OF SCOPE by user decision (2026-08-11), so no '
          'gate exercises the poststack verb with a VTI medium. The verb ACCEPTS such a material '
          '-- one constitutive path -- and scale_velocity is dimensionally correct for it '
          '(D-14), which makes this the dangerous kind of hole: it runs and produces a picture. '
          'Recorded here so the absence of coverage is visible rather than inferred from silence.'),

    # ---------------------------------------------------------------- blocked by a missing feature
    Fault('isotropic_free_surface_coefficient', 'blocked', {},
          ('g5_2_layered_vs_reflectivity',), 'blocked',
          'The engine has no free surface (D-2), so the c11 - c13^2/c33 coefficient has nothing '
          'to be wrong in and the fault cannot occur. G5.2 -- its only catcher -- is therefore '
          'blocked-by-feature, not green. Restore both together when a free surface lands.'),
]


def coverage_report():
    """Fault -> gate matrix as text, with the holes visible. Printed by the fault-suite so the
    numbers land in the run log rather than living only in this file."""
    lines = [f"{'fault':32s} {'status':8s} caught by"]
    for f in FAULTS:
        lines.append(f"{f.name:32s} {f.status:8s} {', '.join(f.caught_by)}")
    n = {s: sum(1 for f in FAULTS if f.status == s) for s in ('proven', 'pending', 'blocked')}
    lines.append(f"-- {n['proven']} proven, {n['pending']} pending (catching gate is tier 2), "
                 f"{n['blocked']} blocked by a missing feature")
    return "\n".join(lines)
