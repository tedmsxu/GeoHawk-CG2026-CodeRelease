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

"""Fault injection for the elastic VTI gates -- Part II §17, divergence D-8.

    For every gate G there must exist at least one injected fault F such that G FAILS on F;
    and every plausible fault must be caught by at least one gate. A fault that no gate
    catches is a MISSING GATE, not an acceptable risk.

The assertion is inverted relative to a normal test: here, a gate that PASSES under an injected
fault is the failure. A gate never observed to fail carries no information.

Two mechanisms, because two kinds of bug exist:

``model``   perturb the material handed to the solver (wrong c12 sign, wrong c13 root, swapped
            epsilon/delta). Free -- no library code is touched.
``source``  compile a TEXT-PATCHED copy of a library module and run the gate against that. This
            is what it takes to inject a sign error inside an equation, and Part II is explicit
            that the harness must exist rather than the corresponding gates being left unproven.
            The production source is never modified: the patched module is built in memory from
            the original text and thrown away afterwards.
"""
from .harness import inject_model_fault, source_mutant, MutationError   # noqa: F401
from .catalogue import FAULTS, coverage_report                          # noqa: F401
