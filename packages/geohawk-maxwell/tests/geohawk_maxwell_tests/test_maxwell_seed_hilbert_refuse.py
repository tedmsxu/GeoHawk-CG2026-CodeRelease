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

"""source_hilbert cannot be combined with a seed or a slice injection: MAXWELL-SEED-HILBERT-REFUSE
(user ruling 2026-10-21, option A, "refuse by name").

WHAT source_hilbert DOES. With ``source_hilbert=True`` the 3-D Maxwell engine marches a SECOND,
"companion" set of fields beside the ordinary one. The companion is driven by the Hilbert transform
of the source wavelet (the same pulse with every frequency shifted by 90 degrees), so at every
instant it holds UH, the time-Hilbert transform of the ordinary field U = Ey. Combining U with a
short spatial Hilbert filter of UH along depth splits the recorded field into its down-going and
up-going parts: Udown = (U - Hz[UH]) / 2 and Uup = (U + Hz[UH]) / 2.

THE SILENT WRONG RESULT THIS FILE PINS. Only the SOURCE is copied into the companion. A starting
field (``wavefield_injections``: PlaneWaveInjection 'cosine' / 'plane_wave' / 'standing_mode' or a
WavefieldState) and a plane written in during the run (``slice_injections``) go into the ordinary
fields only, so the companion never sees them. Measured on 3cf3881 (evidence_MAXWELL_SEED_HILBERT):
the part of UH caused by the seed or by the slice was exactly 0.0, and the part of Udown and of Uup was
exactly half of U each, instead of the directional split. For a one-way plane wave, the wrong-direction
output read 0.50 of max|U| where it should read 0.002. Udown + Uup still equals U, so nothing looks wrong.
The library rule is "honour or refuse", so the combinations are refused by name.

A third case is refused as well. ``source_hilbert=True`` with no source died inside the solver with a bare
``AttributeError: 'NoneType' object has no attribute 'waveforms'``. It is now a named refusal.

On the base (3cf3881) the 12 seed checks and the 3 slice checks are red with "DID NOT RAISE", and
the 3 no-source checks are red with the AttributeError. The three controls at the end are green on the base
and on the patch: they show that the refusal is not wider than the defect.
"""
import numpy as np
import pytest

pytest.importorskip("GeoHawk.simulations.maxwell.forward", reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
import GeoHawk.simulations.maxwell.forward as MX                      # noqa: E402
from GeoHawk.containers import (                                     # noqa: E402
    AcquisitionPhysicalSpace, PlaneWaveInjection, PMLParams, WavefieldState, WavefieldSliceParams)

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
C0 = 1.0 / np.sqrt(EPS0 * MU0)
N, NT, W, DX = 12, 8, 4, 0.05
DT = 0.4 * DX / C0 / np.sqrt(3)
KX = 2 * np.pi / (6 * DX)                     # six cells per wavelength along x
TYPES_3D = ('cpml_type1', 'cpml_type2', 'cpml_type3')


def _solver(pde_type):
    """A small vacuum box with an absorbing layer on the two x faces."""
    tm = pde_type.startswith('tm')
    shape = (N, 1, N) if tm else (N, N, N)
    g = MX.Grid(shape=shape, spacing=(DX,) * 3, origin=(0.0,) * 3, nt=NT, dt=DT)
    m = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0), sigma=np.zeros(shape),
                        spacing=(DX,) * 3, origin=(0.0,) * 3)
    return MX.MaxwellDevito(grid=g, materials=m, pde_type=pde_type, space_order=4, dtype='float64',
                            pml=PMLParams(width=W, faces=('x-', 'x+')))


def _station(comp='Ez', tm=False):
    """One point in the middle of the box; as a source it carries a short Gaussian pulse."""
    t = np.arange(NT) * DT
    y = 0.0 if tm else 6 * DX
    return AcquisitionPhysicalSpace(locations=[[6 * DX, y, 6 * DX]],
                                    waveforms={comp: np.exp(-((t - 3 * DT) / DT) ** 2)[:, None]},
                                    dt=DT, nt=NT)


def _seed(kind):
    """One seed of each kind: an Ez wave varying along x (its magnetic partner is Hy)."""
    if kind == 'cosine':
        return PlaneWaveInjection(component='Ez', k=(KX, 0.0, 0.0))
    if kind == 'plane_wave':
        return PlaneWaveInjection(component='Ez', partner='Hy', k=(KX, 0.0, 0.0), kind='plane_wave',
                                  omega=C0 * KX, eta=float(np.sqrt(MU0 / EPS0)))
    if kind == 'standing_mode':
        return PlaneWaveInjection(component='Ez', partner='Hy', k=(KX, 0.0, 0.0), kind='standing_mode')
    return WavefieldState(fields={'Ez': lambda x, y, z: np.cos(KX * x) + 0 * y + 0 * z})


@pytest.mark.parametrize('kind', ['cosine', 'plane_wave', 'standing_mode', 'state'])
@pytest.mark.parametrize('pde_type', TYPES_3D)
def test_seed_with_source_hilbert_is_refused(pde_type, kind):
    """A seed reaches the ordinary fields only; the Hilbert companion would start from zero."""
    with pytest.raises(ValueError, match=r"source_hilbert=True cannot be combined with "
                                         r"wavefield_injections") as exc:
        _solver(pde_type).fwd(sparse_injections=[_station()], sparse_extractions=[_station()],
                              wavefield_injections=[_seed(kind)], source_hilbert=True)
    assert 'Hilbert companion' in str(exc.value) and 'Udown' in str(exc.value)


@pytest.mark.parametrize('pde_type', TYPES_3D)
def test_slice_injection_with_source_hilbert_is_refused(pde_type, tmp_path):
    """A plane SET into the ordinary Ey mid-run is never written into the companion."""
    plane = np.zeros((1, N + 2 * W, N))         # one frame of the y = 6 plane of the padded grid
    np.save(tmp_path / "plane_Ez_y6.npy", plane)
    slc = WavefieldSliceParams(components=['Ez'], time_snapshot_indexes=[2],
                               spatial_step_interval=(1, 1, 1), spatial_slice_indexes={'y': [6]},
                               directory=str(tmp_path), base_filename='plane', storage='disk_stream')
    with pytest.raises(ValueError, match=r"source_hilbert=True cannot be combined with "
                                         r"slice_injections") as exc:
        _solver(pde_type).fwd(sparse_injections=[_station()], sparse_extractions=[_station()],
                              slice_injections=[slc], source_hilbert=True)
    assert 'Hilbert companion' in str(exc.value)


@pytest.mark.parametrize('pde_type', TYPES_3D)
def test_source_hilbert_without_a_source_is_refused(pde_type):
    """No source means nothing to Hilbert-transform: a named refusal, not a bare AttributeError."""
    with pytest.raises(ValueError, match=r"source_hilbert=True needs a source"):
        _solver(pde_type).fwd(sparse_extractions=[_station()], source_hilbert=True)


# ---------------------------------------------------------------- controls (green on base and patch)
def test_control_source_hilbert_with_a_source_still_runs():
    """The ordinary use (a source, no seed) is not refused and still returns the split traces."""
    res = _solver('cpml_type2').fwd(sparse_injections=[_station()], sparse_extractions=[_station()],
                                    source_hilbert=True)
    w = res.sparse_extractions[0].waveforms
    assert {'Udown', 'Uup', 'UH'} <= set(w)
    assert np.abs(np.asarray(w['Ez'])).max() > 0


def test_control_seed_without_source_hilbert_still_runs():
    """A seed alone is not refused: the receiver records the seeded wave."""
    res = _solver('cpml_type2').fwd(sparse_extractions=[_station()],
                                    wavefield_injections=[_seed('plane_wave')])
    assert np.abs(np.asarray(res.sparse_extractions[0].waveforms['Ez'])).max() > 0


def test_control_tm_keeps_its_own_source_hilbert_refusal():
    """2-D TM has no companion at all; its existing refusal still fires first, unchanged."""
    with pytest.raises(ValueError, match=r"\(2-D TM\) does not implement source_hilbert"):
        _solver('tm_cpml_type2').fwd(sparse_injections=[_station('Ey', tm=True)],
                                     wavefield_injections=[PlaneWaveInjection(component='Ey',
                                                                              k=(KX, 0.0, 0.0))],
                                     source_hilbert=True)
