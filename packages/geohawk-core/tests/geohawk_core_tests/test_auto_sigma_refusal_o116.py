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

"""O116: gaussian_sigma has no string form. 'auto' used to construct silently and fail only at save()
or at the first propagation with a bare float-conversion error; it is now refused at construction
(and in an archive, at load) with a message that names the library's lattice rule,
devito_utils.auto_gaussian_sigma(locations, spacing), and the two calls that use it. The last gate
checks that the message's own recipe works: built that way, the footprint the engines resolve is the
function's return value, bitwise."""
import numpy as np
import pytest

# Devito precondition (audit A-1, 2026-10-25). This line used to import MD from GeoHawk.testing.tinycase, kept
# only for its side effects: MD (the Maxwell engine module) was never used here. The devito backend itself is chosen by
# GeoHawk.testing.pytest_plugin (geohawk-core) before any test module is imported, so the one effect still needed is
# "this module needs devito". tinycase.py belongs to geohawk-maxwell, so the old import also made this test need the
# Maxwell engine, which it does not use. Without devito the old import failed at collection (ModuleNotFoundError: devito,
# raised through em_tinycase -> simulations/common/forward_utils.py before tinycase's own skip was reached); this plain
# import fails the same way at the same line, so the outcome without devito is unchanged.
import devito  # noqa: F401  # devito precondition, formerly via GeoHawk.testing.tinycase (maxwell)
from GeoHawk.containers import AcquisitionPhysicalSpace as Acq, Footprint
from GeoHawk.simulations.devito_utils import auto_gaussian_sigma, footprint_sizes, resolve_footprint

XS = np.arange(5) * 0.5
LOCS = np.array([[x, y, 3.0] for y in XS for x in XS])        # a 0.5 m lattice on the plane z = 3 m
W = np.zeros((4, LOCS.shape[0]), np.float32)
SP = (0.1, 0.1, 0.1)


@pytest.mark.parametrize("value", ['auto', 'AUTO', 'Auto ', 'gauss'])
def test_a_string_gaussian_sigma_is_refused_at_construction_and_names_the_rule(value):
    with pytest.raises(ValueError) as ei:
        Acq(locations=LOCS, waveforms={'Ey': W}, dt=1e-10, gaussian_sigma=value)
    msg = str(ei.value)
    assert "auto_gaussian_sigma(locations, (dx, dy, dz))" in msg and "max(h/2, dx)" in msg, msg


def test_an_archive_holding_a_string_gaussian_sigma_is_refused_at_load(tmp_path):
    p = str(tmp_path / 'a.npz')
    Acq(locations=LOCS, waveforms={'Ey': W}, dt=1e-10, gaussian_sigma=0.25).save(p)
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d['gaussian_sigma'] = np.asarray('auto')                    # as an archive written with the string
    np.savez(p, **d)
    with pytest.raises(ValueError) as ei:                       # the reason itself, not an OSError around it
        Acq.load(p)
    assert type(ei.value).__name__ == '_ArchiveRefused'
    assert "auto_gaussian_sigma(locations, (dx, dy, dz))" in str(ei.value) and p in str(ei.value)


def test_the_recipe_in_the_message_gives_the_function_value_bitwise():
    sig = auto_gaussian_sigma(LOCS, SP)
    a = Acq(locations=LOCS, waveforms={'Ey': W}, dt=1e-10, gaussian_sigma=sig)
    b = Acq(locations=LOCS, waveforms={'Ey': W}, dt=1e-10, footprint=Footprint('gaussian', size=tuple(sig)))
    sa = footprint_sizes(resolve_footprint(a), LOCS, SP, (0, 1, 2))
    sb = footprint_sizes(resolve_footprint(b), LOCS, SP, (0, 1, 2))
    print(f"\nauto_gaussian_sigma {sig.tolist()} -> via gaussian_sigma {sa.tolist()}, via Footprint {sb.tolist()}")
    assert np.array_equal(sa, sig) and np.array_equal(sb, sig) and sig[2] == 0.0 and sig[0] > 0


@pytest.mark.parametrize("value", [0.25, (0.25, 0.25, 0.0), None])
def test_numeric_widths_are_unchanged_through_save_and_load(value, tmp_path):
    p = str(tmp_path / 'a.npz')
    Acq(locations=LOCS, waveforms={'Ey': W}, dt=1e-10, gaussian_sigma=value).save(p)
    b = Acq.load(p)
    want = None if value is None else (value if np.ndim(value) == 0 else list(value))
    assert b.gaussian_sigma == want
