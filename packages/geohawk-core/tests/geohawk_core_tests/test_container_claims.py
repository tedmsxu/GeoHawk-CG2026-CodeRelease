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

"""Two falsifiable claims in `containers.py` that were true but ungated.

Audit 2026-08-13, item S4#24. Both are the shape that `material_at_stagger`'s
"bit-for-bit when sigma == 0" was in before 2026-08-12: a precise, checkable statement written
in a docstring, correct at the time of writing, with nothing in the suite holding it there.

* `fk_directional_decompose`: the docstring says the two opposite faces on an axis "partition
  the field exactly, so the other direction is simply ``total - this``" -- and one of its own
  comments claims this is "verified by the direction test". No such test exists anywhere in the
  repository; the function had ZERO callers outside its definition. Measured here.
* `ModelGrid.resample`: "upsampling / equal resampling is bit-identical
  regardless of this flag" (the `anti_alias` flag). `anti_alias` appears nowhere in the tests.

Neither needed a library change -- both statements hold. What they needed is a gate, so that the
next edit cannot quietly make them false.
"""
import numpy as np
import pytest

from GeoHawk.containers import ModelGrid


def _movie(nx=12, ny=1, nz=16, nt=24, seed=7):
    """A 4D (space+time) volume: the wavefield 'movie' the decomposition is written for."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((nx, ny, nz, nt)).astype(np.float64)


@pytest.mark.parametrize("axis", ["x", "z"])
def test_fk_directional_faces_partition_the_field(axis):
    """The '+' and '-' components of one axis must sum back to the total field.

    This is the docstring's own justification for returning only one direction ("the other is
    simply total - this"). If the two quadrant masks ever overlap or leave a gap -- the easy
    mistake being the zero-wavenumber and Nyquist lines, which belong to neither direction and
    must be split or assigned exactly once -- the sum stops reproducing the input and every
    caller's 'other direction' becomes wrong by that difference."""
    data = _movie()
    g = ModelGrid(shape=data.shape, spacing=(5.0, 5.0, 5.0, 1e-3),
                                 data={'Ez': data.copy()})
    plus = np.asarray(g.fk_directional_decompose(f'{axis}+').data['Ez'])
    minus = np.asarray(g.fk_directional_decompose(f'{axis}-').data['Ez'])
    total = plus + minus
    err = float(np.max(np.abs(total - data))) / float(np.max(np.abs(data)))
    print(f"\nfk partition {axis}+/{axis}-: max residual {err:.3e} "
          f"(output dtype {plus.dtype})")
    # THE TOLERANCE IS SET BY THE FUNCTION'S OWN PRECISION, NOT THE INPUT'S. The whole chain is
    # single precision internally (`astype(np.float32)`, `complex64` masks, a float32 output
    # buffer), so a float64 input is silently downcast and the partition can only close to fp32
    # round-off. Measured: 1.6e-7 with fp64 input -- which is exactly eps32 * a few, not a
    # partition defect. Asserting 1e-10 here (as a first version did) fails on correct code.
    assert plus.dtype == np.float32, (
        "the decomposition no longer returns float32; if it has been widened, tighten this "
        "gate's tolerance to match -- the number below is an fp32 round-off floor")
    assert err < 1e-6, (
        f"the two opposite faces do not partition the field ({err:.3e}); the docstring's "
        f"'the other direction is simply total - this' no longer holds, so every caller that "
        f"relies on it is silently wrong by this amount")


def test_resample_upsampling_ignores_anti_alias():
    """`anti_alias` must be a no-op when no decimation happens.

    Anti-alias filtering exists to stop energy above the new Nyquist from folding back, which
    can only occur when the target grid is COARSER. Applying it while upsampling (or at equal
    size) would smooth the data for no reason -- and silently, since the result still looks
    plausible. The docstring promises bit-identity; this holds it there."""
    rng = np.random.default_rng(3)
    src = rng.standard_normal((9, 1, 11)).astype(np.float64)
    g = lambda: ModelGrid(shape=src.shape, spacing=(2.0, 2.0, 2.0),
                                         data={'v': src.copy()})
    # resample MUTATES IN PLACE and returns None (signature: `-> None`), so each variant needs
    # its own object and the result is read off that object.
    for target in [(17, 1, 21), (9, 1, 11)]:            # upsample, then equal
        outs = {}
        for flag in (True, False, 'auto'):
            obj = g()
            obj.resample(target_shape=target, anti_alias=flag)
            outs[flag] = np.asarray(obj.data['v'])
        assert np.array_equal(outs[True], outs[False]), (
            f"target {target}: anti_alias changed an upsample/equal resample -- it must only "
            f"act when the target is coarser")
        assert np.array_equal(outs['auto'], outs[False]), (
            f"target {target}: anti_alias='auto' differs from False on a non-decimating "
            f"resample")


def test_resample_anti_alias_does_act_when_decimating():
    """The complement, so the gate above cannot pass on an anti_alias that does nothing at all:
    on a genuine DECIMATION the flag must change the result."""
    rng = np.random.default_rng(11)
    src = rng.standard_normal((64, 1, 64)).astype(np.float64)
    g = lambda: ModelGrid(shape=src.shape, spacing=(1.0, 1.0, 1.0),
                                         data={'v': src.copy()})
    oa, ob = g(), g()
    oa.resample(target_shape=(16, 1, 16), anti_alias=True)
    ob.resample(target_shape=(16, 1, 16), anti_alias=False)
    a, b = np.asarray(oa.data['v']), np.asarray(ob.data['v'])
    diff = float(np.max(np.abs(a - b)))
    print(f"\nresample 64->16 with/without anti_alias: max |diff| = {diff:.3e}")
    assert diff > 1e-6, (
        "anti_alias made no difference on a 4x decimation of white noise -- the flag is inert, "
        "so the no-op gate above proves nothing")
