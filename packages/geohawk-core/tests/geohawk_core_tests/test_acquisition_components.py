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

"""R2-M9a receiver sugar: ``components=("Ey",)`` replaces the zero-array
ceremony. The gate is STRUCTURAL equivalence: after construction the sugared
object must be indistinguishable from the explicit-zeros one, so every engine
path is provably untouched without running a solver."""
import numpy as np
import pytest

from GeoHawk.containers import AcquisitionPhysicalSpace as Acq

LOCS = [[1.0, 2.0, 3.0], [1.5, 2.0, 3.0]]
NT, DT = 40, 1e-10


def test_components_builds_zero_waveforms():
    rec = Acq(locations=LOCS, components=("Ey",), nt=NT, dt=DT)
    assert set(rec.waveforms) == {"Ey"}
    assert rec.waveforms["Ey"].shape == (NT, 2)
    # float64 since 2026-08-25: waveform storage follows the engine (dtype=None) instead of
    # being truncated to float32 at construction. The truncation was not a precision nicety --
    # it made every solver's input path non-additive, which put a ~1e-8 floor under any method
    # that combines several runs (Born, Jacobian, an optimiser step). Pass dtype=np.float32
    # explicitly if a large survey needs the memory back.
    assert rec.waveforms["Ey"].dtype == np.float64
    assert not rec.waveforms["Ey"].any()


def test_components_is_structurally_identical_to_explicit_zeros():
    sugar = Acq(locations=LOCS, components=("Ey", "Hz"), nt=NT, dt=DT)
    explicit = Acq(locations=LOCS,
                   waveforms={"Ey": np.zeros((NT, 2)), "Hz": np.zeros((NT, 2))},
                   nt=NT, dt=DT)
    assert set(sugar.waveforms) == set(explicit.waveforms)
    for comp in sugar.waveforms:
        a, b = sugar.waveforms[comp], explicit.waveforms[comp]
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.array_equal(a, b)
    assert np.array_equal(sugar.locations, explicit.locations)
    assert sugar.nt == explicit.nt and sugar.dt == explicit.dt


def test_components_without_nt_dies_loudly():
    with pytest.raises(ValueError, match="nt and dt"):
        Acq(locations=LOCS, components=("Ey",), dt=DT)


def test_explicit_waveform_wins_over_components():
    wav = np.ones((NT, 2), np.float32)
    acq = Acq(locations=LOCS, waveforms={"Ey": wav}, components=("Ey", "Hz"),
              nt=NT, dt=DT)
    assert np.array_equal(acq.waveforms["Ey"], wav)      # not clobbered
    assert not acq.waveforms["Hz"].any()                  # sugared zeros


def test_default_path_unchanged():
    rec = Acq(locations=LOCS, waveforms={"Ey": np.zeros((NT, 2))}, dt=DT)
    assert rec.components is None
    assert rec.nt == NT


# ---------------------------------------------------------------------------
# The two Acquisition containers are NEAR-TWINS and must carry the same storage
# contract. On 2026-08-25 the dtype rule was applied to the gridded twin's
# __post_init__ but the FIELD was only added to the point twin, so every
# construction of AcquisitionGridSpace raised AttributeError. Nothing in
# tests/GeoHawk/simulations builds a gridded acquisition, so the whole
# simulation suite stayed green while Kirchhoff, static correction and the
# station-coordinate tests all died -- 78 failures that only a full-library run
# could see. These gates are parameterised OVER BOTH TWINS on purpose: a rule
# that lives in one of them and not the other is the failure mode.
# ---------------------------------------------------------------------------
from GeoHawk.containers import AcquisitionGridSpace as AcqGrid


def _point(**kw):
    return Acq(locations=LOCS, dt=DT, **kw)


def _grid(**kw):
    return AcqGrid(shape=(2, 1), spacing=(1.0, 1.0), dt=DT, **kw)


def _wave(kind, dtype):
    return (np.ones((NT, 2), dtype) if kind == "point"
            else np.ones((2, 1, NT), dtype))


TWINS = [("point", _point), ("grid", _grid)]


@pytest.mark.parametrize("kind,build", TWINS)
def test_both_twins_default_to_follow_the_engine(kind, build):
    """dtype=None is the default on BOTH containers, and it preserves fp64."""
    acq = build(waveforms={"Ez": _wave(kind, np.float64)})
    assert acq.dtype is None
    assert acq.waveforms["Ez"].dtype == np.float64


@pytest.mark.parametrize("kind,build", TWINS)
def test_both_twins_narrow_on_explicit_request(kind, build):
    acq = build(waveforms={"Ez": _wave(kind, np.float64)}, dtype=np.float32)
    assert acq.waveforms["Ez"].dtype == np.float32


@pytest.mark.parametrize("kind,build", TWINS)
def test_both_twins_promote_narrower_than_float32(kind, build):
    """Integers and float16 are promoted, so downstream arithmetic is defined."""
    acq = build(waveforms={"Ez": _wave(kind, np.int32)})
    assert acq.waveforms["Ez"].dtype == np.float64


@pytest.mark.parametrize("kind,build", TWINS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_both_twins_round_trip_preserves_precision(kind, build, dtype, tmp_path):
    """save() must not re-introduce the truncation __post_init__ stopped doing.
    Forcing float32 on the way to disk would silently downgrade a survey the
    caller believes is fp64 -- and it would do it where no construction-time
    gate can see it."""
    wav = np.asarray(np.random.default_rng(0).standard_normal(
        (NT, 2) if kind == "point" else (2, 1, NT)), dtype=dtype)
    acq = build(waveforms={"Ez": wav})
    path = str(tmp_path / f"{kind}.npz")
    acq.save(path)
    back = type(acq).load(path)
    assert back.waveforms["Ez"].dtype == dtype
    assert np.array_equal(back.waveforms["Ez"], wav)      # bitwise, not close
