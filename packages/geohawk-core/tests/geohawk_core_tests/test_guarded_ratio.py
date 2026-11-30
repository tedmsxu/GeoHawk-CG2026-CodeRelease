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

# source: tests/GeoHawk/test_guarded_ratio.py
"""`guarded_ratio`, pinned against the four incidents that motivated it.

Each test below reproduces one REAL reading from 2026-08-26 that a bare division turned into a
confident wrong verdict. They are regression tests for an instrument, so the numbers are the
historical ones, not synthetic: an instrument gate that would not have caught the actual
incident guards nothing.
"""
import numpy as np
import pytest

from GeoHawk.verification import GuardedRatio, guarded_ratio


# ---------------------------------------------------------------- the four incidents
def test_dust_over_dust_is_indeterminate_not_an_11_percent_failure():
    """Incident 1: 3.2e-25 vs 3.4e-25 (both ~1e-19 of the largest leg) was reported as an
    11.4% failure. Dust over dust reads O(1) and means nothing."""
    r = guarded_ratio(3.2e-25, 3.4e-25, floor=3.7e-19 * 1e-3, what="mu_yy leg")
    assert r.indeterminate
    assert "dust/dust" in r.reason


def test_zero_over_denormal_is_indeterminate_not_3e283():
    """Incident 2: 0.0 / 1e-300 printed 3.5e+283 and declared a design gate OPEN."""
    r = guarded_ratio(0.0, 1e-300, floor=1e-12)
    assert r.indeterminate
    assert r.value is None


def test_e40_pair_is_indeterminate_against_an_operator_floor():
    """Incident 3: <Fa,b> = 3.9e-40 vs 5.1e-40 reported a 4.8e-2 'failure' on a column whose
    coverage check said exactly zero. Forty orders below the operator is not a reading."""
    r = guarded_ratio(3.9e-40, 5.1e-40, floor=1.8e-24 * 1e-6, what="x-z c66 column")
    assert r.indeterminate


def test_a_real_signal_pair_passes_through_untouched():
    """The counterpart: magnitudes far above the floor must give the plain ratio, exactly."""
    r = guarded_ratio(-1.03137343e-3, 1.0e-3, floor=1e-9)
    assert not r.indeterminate
    assert r.value == -1.03137343


# ---------------------------------------------------------------- the contract itself
def test_the_floor_is_mandatory_and_must_be_positive():
    """No default floor, ever: a built-in default would be the same trap one layer up."""
    with pytest.raises(TypeError):
        guarded_ratio(1.0, 2.0)                      # no floor kwarg at all
    with pytest.raises(ValueError, match="floor must be a positive scale"):
        guarded_ratio(1.0, 2.0, floor=0.0)


def test_a_dead_denominator_under_a_live_numerator_is_refused():
    """num above the floor, den below it: the ratio would be unbounded noise, not a verdict."""
    r = guarded_ratio(1.0, 1e-30, floor=1e-12)
    assert r.indeterminate
    assert "unbounded" in r.reason


def test_truthiness_is_disabled_so_indeterminate_cannot_be_swallowed():
    """`if r:` must refuse to run: three outcomes do not fit a boolean, and the whole point is
    that 'could not measure' never silently lands in the pass or the fail box."""
    r = guarded_ratio(1.0, 2.0, floor=1e-9)
    with pytest.raises(TypeError, match="three outcomes"):
        bool(r)


def test_both_magnitudes_are_always_reported():
    """The verdict alone is not enough: the caller must be able to print what was actually
    compared. Both reprs carry |num|, |den| and the floor."""
    dead = guarded_ratio(1e-30, 2e-30, floor=1e-12)
    live = guarded_ratio(3.0, 2.0, floor=1e-12)
    for r in (dead, live):
        text = repr(r)
        assert "num" in text and "den" in text and "floor" in text
