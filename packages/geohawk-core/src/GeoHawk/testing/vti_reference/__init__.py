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

"""INDEPENDENT reference implementations for the elastic VTI verification gates.

THE ONE RULE: nothing in this package may import from ``GeoHawk``.

A gate that computes its expected value with a routine taken from the code under test is a
tautology -- it will agree with a wrong solver exactly as happily as with a right one. The
solver needs a Christoffel solve of its own (for the anisotropic CFL bound); this package
therefore holds a SECOND, deliberately duplicated implementation, written from the equations
in ``VTI_elastic_devito/doc/VTI_DEVITO_PDE.tex`` Part I rather than from the solver source.
That duplication is the point, not an oversight -- see divergence D-3.

A CI lint (``test_vti_reference_is_independent``) asserts the rule mechanically.

Modules
-------
christoffel : phase velocities (Part I eq. 31-33), group velocity (35), polarization (34),
              Thomsen <-> stiffness (10-15), stability conditions (39), the angular scans that
              set V_max / V_min, and the Becache PML admissibility criterion.
dispersion  : the staggered modified wavenumber (47), the leapfrog modified frequency (48) and
              the exact discrete Christoffel relation (49) -- the basis of gate G4.1.
energy      : the discrete energy functional (26) in its correctly staggered form -- gate G3.1.
"""
