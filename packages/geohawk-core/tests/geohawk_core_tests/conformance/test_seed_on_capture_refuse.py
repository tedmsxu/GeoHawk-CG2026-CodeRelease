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

"""A seeded run cannot be captured: SEED-ON-CAPTURE-REFUSE (user ruling 2026-10-20, "refuse by name").

WHAT A SEED IS. ``wavefield_injections=[PlaneWaveInjection(...)]`` starts the forward run from a
known wave field (a cosine, a travelling plane wave, an elastic eigenmode) instead of from rest.
It is used to measure numerical dispersion: the scheme is started on an exact wave and we watch
how its phase drifts.

WHAT A CAPTURE IS. ``boundary_extractions`` saves a thin band of the field next to the model edge
at every time step, and ``checkpoint_extractions`` saves the complete field at a few time steps.
Both are stores from which the source wavefield is later rebuilt backwards in time (for RTM and
gradients).

THE SILENT WRONG RESULT THIS FILE PINS. The band save and the checkpoint capture are separate
time loops, and none of them loads the seed: before this package such a call returned normally,
the checkpoint run recorded a trace of exact zeros where the plain seeded run records the wave, and
the band files were bitwise identical with and without the seed. A store written from the sources
alone, labelled as the seeded run, is the worst kind of error: nothing looks wrong. The library
rule is "honour or refuse"; honouring the seed in these loops is a separate future item, so the
combination is refused by name.

Each case below is a combination measured on the base (017c6d0) to return normally with the
seed dropped (evidence_SEED_ON_CAPTURE_REFUSE/README.md). On the base each check is red with
"DID NOT RAISE". The engines that never accept a seed (acoustic, acoustic_vd: no such channel;
elastic TTI: refuses the channel and both captures) are not listed: there is nothing to drop.
"""
import numpy as np
import pytest

from GeoHawk.containers import (
    AcquisitionPhysicalSpace, BoundaryBandParams, CheckpointParams, PlaneWaveInjection, PMLParams)
from GeoHawk.testing.conformance import conformance_params, lazy_engine_module, requires_engines

# WHY THE ENGINES ARE NOT IMPORTED HERE (CORE-TESTS-M0, architect ruling CLAUDE_R0_PLACEMENT section 20).
# This file ships with geohawk-core, the part every GeoHawk installation has, because it checks one rule (a seed
# with a capture is refused) on four engines: Maxwell, telegrapher, isotropic elastic and VTI elastic; any of them
# may be absent from an installation. The file used to skip ITSELF as a whole when Maxwell was absent
# (pytest.importorskip at the top), so every case vanished without saying which engine was missing -- the
# telegrapher and elastic cases included. Now no engine is imported when the file is read: MX, TG, EL, EV and EVU
# are "lazy" handles that import the engine module the first time a name of it is used, i.e. inside a test. Each
# case carries the conformance mark of the engines it runs (the VTI cases also build their grid with the isotropic
# elastic module, so they name both); when one is not installed, that case alone is skipped with the reason
# "conformance: engine not installed: <engine>".
MX = lazy_engine_module('maxwell', 'forward')
TG = lazy_engine_module('telegrapher', 'forward')
EL = lazy_engine_module('elastic_iso', 'forward')
EV = lazy_engine_module('elastic_vti', 'forward')
EVU = lazy_engine_module('elastic_vti', 'forward_utils')     # MaterialGridVTI

#: The engines of an elastic case, keyed by its `vti` value (False: isotropic, True: VTI).
_ELASTIC_OF = {False: 'elastic_iso', True: ('elastic_iso', 'elastic_vti')}

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
C0 = 1.0 / np.sqrt(EPS0 * MU0)
N, NT = 12, 8


def _source(comp, loc, dt):
    """A one-sample pulse: the captures are refused before any time step, so its shape is moot."""
    w = np.zeros((NT, 1)); w[2, 0] = 1.0
    return AcquisitionPhysicalSpace(locations=[loc], waveforms={comp: w}, dt=dt, nt=NT)


def _maxwell(pde_type):
    """Loss-free vacuum box (sigma = 0, which the band save requires), absorbing layer on x."""
    tm = pde_type.startswith('tm')
    shape, sp = ((N, 1, N) if tm else (N, N, N)), (0.05,) * 3
    dt = 0.4 * sp[0] / C0 / np.sqrt(3)
    g = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    m = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0), sigma=np.zeros(shape),
                        spacing=sp, origin=(0.0,) * 3)
    sol = MX.MaxwellDevito(grid=g, materials=m, pde_type=pde_type, space_order=4, dtype='float64',
                           pml=PMLParams(width=4, faces=('x-', 'x+')))
    comp, partner = ('Ey', 'Hz') if tm else ('Ez', 'Hy')
    y = 0.0 if tm else 6 * sp[1]
    return sol, comp, partner, _source(comp, [6 * sp[0], y, 6 * sp[2]], dt)


def _maxwell_seed(kind, comp, partner):
    """A cosine in E along x; 'plane_wave' also seeds the H partner of a wave travelling in +x."""
    kx = 2 * np.pi / (8 * 0.05)
    if kind == 'cosine':
        return PlaneWaveInjection(component=comp, k=(kx, 0.0, 0.0), kind='cosine', phase=0.3)
    return PlaneWaveInjection(component=comp, k=(kx, 0.0, 0.0), kind='plane_wave', phase=0.3,
                              partner=partner, omega=C0 * kx, eta=float(np.sqrt(MU0 / EPS0)))


def _capture(route, tmp_path):
    if route == 'checkpoint':
        return dict(checkpoint_extractions=[CheckpointParams(backend='disk', directory=str(tmp_path))])
    return dict(boundary_extractions=[BoundaryBandParams(directory=str(tmp_path), base_filename='bb',
                                                         fd_order=2, dtype='float64')])


def _message(route):
    name = 'checkpoint_extractions' if route == 'checkpoint' else 'boundary_extractions'
    return (rf"wavefield_injections=\[.*\] cannot be combined with {name}: the capture march does "
            rf"not load an initial field")


# --------------------------------------------------------------------------------------- Maxwell
MAXWELL_CASES = [
    # (pde_type, route): every combination measured on 017c6d0 to return with the seed dropped
    ('cpml_type1', 'checkpoint'), ('cpml_type1', 'boundary'),
    ('cpml_type2', 'checkpoint'), ('cpml_type2', 'boundary'),
    ('cpml_type3', 'checkpoint'),
    ('tm_cpml_type1', 'checkpoint'), ('tm_cpml_type1', 'boundary'),
    ('tm_cpml_type2', 'checkpoint'), ('tm_cpml_type2', 'boundary'),
    ('tm_cpml_type3', 'checkpoint'),
]


@requires_engines('maxwell')
@pytest.mark.parametrize("kind", ['cosine', 'plane_wave'])
@pytest.mark.parametrize("pde_type,route", MAXWELL_CASES)
def test_maxwell_refuses_a_seed_with_a_capture(pde_type, route, kind, tmp_path):
    """Maxwell 3-D and 2-D TM: a 'cosine' or 'plane_wave' seed with a band or checkpoint capture
    raises, naming the seed and the capture. Red on 017c6d0 and 7791d9a: DID NOT RAISE."""
    sol, comp, partner, src = _maxwell(pde_type)
    with pytest.raises(ValueError, match=_message(route)):
        sol.fwd(sparse_injections=[src], wavefield_injections=[_maxwell_seed(kind, comp, partner)],
                **_capture(route, tmp_path))


# ----------------------------------------------------------------------------------- telegrapher
def _telegrapher(pml):
    shape, sp = (N, 1, N), (0.05,) * 3
    dt = 0.4 * sp[0] / ((1 / np.sqrt(3.2 * EPS0 * MU0)) * np.sqrt(3.0))
    g = TG.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    m = TG.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    sol = TG.TelegrapherDevito(grid=g, materials=m, space_order=4, dtype='float64',
                               pml=(PMLParams(width=4, faces=('x-', 'x+')) if pml else None))
    return sol, _source('E', [6 * sp[0], 0.0, 6 * sp[2]], dt)


@requires_engines('telegrapher')
@pytest.mark.parametrize("pml", [True, False], ids=['pml', 'no_pml'])
@pytest.mark.parametrize("route", ['checkpoint', 'boundary'])
def test_telegrapher_refuses_a_seed_with_a_capture(route, pml, tmp_path):
    """Telegrapher: a 'cosine' seed of E with a band or checkpoint capture raises.
    Red on 017c6d0 and 7791d9a: DID NOT RAISE."""
    sol, src = _telegrapher(pml)
    seed = PlaneWaveInjection(component='E', k=(2 * np.pi / 0.4, 0.0, 0.0), kind='cosine', phase=0.3)
    with pytest.raises(ValueError, match=_message(route)):
        sol.fwd(sparse_injections=[src], wavefield_injections=[seed], **_capture(route, tmp_path))


# --------------------------------------------------------------------------------------- elastic
def _elastic(vti):
    dxe = 10.0
    shape, sp = (N, 1, N), (dxe,) * 3
    dt = 0.25 * dxe / (3000.0 * np.sqrt(3) * 1.2)
    g = EL.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    o = np.ones(shape)
    if vti:
        rho, c33, c44 = 2200.0, 2200.0 * 3000.0 ** 2, 2200.0 * 1700.0 ** 2
        m = EVU.MaterialGridVTI(c11=o * 1.1 * c33, c13=o * (c33 - 2 * c44), c33=o * c33, c44=o * c44,
                                c66=o * 1.05 * c44, rho=o * rho, spacing=sp, origin=(0.0,) * 3)
        cls = EV.ElasticVTIDevito
    else:
        m = EL.MaterialGrid(vp=o * 3000.0, vs=o * 1700.0, rho=o * 2200.0, spacing=sp,
                            origin=(0.0,) * 3)
        cls = EL.ElasticDevito
    sol = cls(grid=g, materials=m, space_order=4, dtype='float64',
              pml=PMLParams(width=4, faces=('x-', 'x+')))
    return sol, _source('p', [6 * dxe, 0.0, 6 * dxe], dt)


@pytest.mark.parametrize("vti", conformance_params([False, True], _ELASTIC_OF), ids=['iso', 'vti'])
@pytest.mark.parametrize("route", ['checkpoint', 'boundary'])
def test_elastic_refuses_a_seed_with_a_capture(route, vti, tmp_path):
    """Elastic (isotropic and VTI): an 'eigenmode' seed with a band or checkpoint capture raises.
    Red on 017c6d0 and 7791d9a: DID NOT RAISE."""
    sol, src = _elastic(vti)
    seed = PlaneWaveInjection(component='', k=(2 * np.pi / 80.0, 0.0, 0.0), kind='eigenmode',
                              omega=2 * np.pi * 20.0, amplitudes={'vz': 1.0 + 0j, 'txz': 0.5 + 0j})
    with pytest.raises(ValueError, match=_message(route)):
        sol.fwd(sparse_injections=[src], wavefield_injections=[seed], **_capture(route, tmp_path))


# ------------------------------------------- a seed the engine cannot use: its own refusal first --
# Review r1 (item A). The capture refusal advises "run the seeded forward without the capture".
# For a seed the engine cannot use at all, that advice would send the caller to a call that fails
# too, so the engine's own refusal must come first:
#   * kind='standing_mode' on telegrapher / elastic -> the MAXWELL_EH_PRELOAD "Maxwell engine only"
#     refusal (on 017c6d0 / 7791d9a the checkpoint route returned with the seed silently dropped,
#     because that branch returns before the kind is read);
#   * elastic kind='plane_wave' -> the engine's own "not supported by the elastic engine" refusal,
#     which names the two kinds it can seed (ELASTIC-PLANEWAVE-REFUSE, user ruling A 2026-10-21).
_SM_MAKERS = {'telegrapher': lambda: _telegrapher(True), 'iso': lambda: _elastic(False),
              'vti': lambda: _elastic(True)}
_SM_NAMES = {'telegrapher': 'TelegrapherDevito', 'iso': 'ElasticDevito', 'vti': 'ElasticVTIDevito'}
_SM_ENGINES = {'telegrapher': 'telegrapher', 'iso': 'elastic_iso', 'vti': ('elastic_iso', 'elastic_vti')}


@pytest.mark.parametrize("engine", conformance_params(sorted(_SM_MAKERS), _SM_ENGINES))
@pytest.mark.parametrize("route", ['checkpoint', 'boundary'])
def test_standing_mode_with_a_capture_gets_the_maxwell_only_refusal(route, engine, tmp_path):
    """standing_mode + a capture on telegrapher / elastic: the "Maxwell engine only" refusal,
    not the capture refusal's advice. Red on 7791d9a + the first round of this package: the
    capture message instead; red on 7791d9a itself (checkpoint): DID NOT RAISE."""
    sol, src = _SM_MAKERS[engine]()
    seed = PlaneWaveInjection(component='E', k=(1.0, 0.0, 0.0), kind='standing_mode', partner='H')
    with pytest.raises(ValueError, match=rf"{_SM_NAMES[engine]}: PlaneWaveInjection\(kind="
                                         rf"'standing_mode'\) is implemented for the Maxwell "
                                         rf"engine only"):
        sol.fwd(sparse_injections=[src], wavefield_injections=[seed], **_capture(route, tmp_path))


@pytest.mark.parametrize("vti", conformance_params([False, True], _ELASTIC_OF), ids=['iso', 'vti'])
@pytest.mark.parametrize("route", ['checkpoint', 'boundary'])
def test_elastic_plane_wave_with_a_capture_names_the_seedable_kinds(route, vti, tmp_path):
    """Elastic kind='plane_wave' + a capture: the engine's own plane_wave refusal comes first
    (ELASTIC-PLANEWAVE-REFUSE, user ruling A 2026-10-21) and names the kinds the elastic seeder
    can use ('eigenmode', 'cosine'). Red on aeb4606: the capture refusal's message instead."""
    sol, src = _elastic(vti)
    seed = PlaneWaveInjection(component='vz', k=(2 * np.pi / 80.0, 0.0, 0.0), kind='plane_wave',
                              partner='txz', omega=2 * np.pi * 20.0, eta=2200.0 * 1700.0)
    name = 'ElasticVTIDevito' if vti else 'ElasticDevito'
    with pytest.raises(ValueError, match=rf"^{name}: PlaneWaveInjection\(kind='plane_wave'\) is "
                                         rf"not supported by the elastic engine.*implements only "
                                         rf"kind='eigenmode' and kind='cosine'"):
        sol.fwd(sparse_injections=[src], wavefield_injections=[seed], **_capture(route, tmp_path))


@pytest.mark.parametrize("vti", conformance_params([False, True], _ELASTIC_OF), ids=['iso', 'vti'])
@pytest.mark.parametrize("route", ['checkpoint', 'boundary'])
def test_elastic_cosine_with_a_capture_says_run_it_without(route, vti, tmp_path):
    """Elastic kind='cosine' + a capture: refused with the same advice as an eigenmode seed,
    "Run the seeded forward without <capture>", because a plain cosine run now works
    (ELASTIC-COSINE-OMEGA). Red on 3cf3881: the advice said the engine seeds only 'eigenmode'."""
    sol, src = _elastic(vti)
    seed = PlaneWaveInjection(component='vz', k=(2 * np.pi / 80.0, 0.0, 0.0), kind='cosine')
    with pytest.raises(ValueError, match=_message(route) + r".*Run the seeded forward without "):
        sol.fwd(sparse_injections=[src], wavefield_injections=[seed], **_capture(route, tmp_path))
