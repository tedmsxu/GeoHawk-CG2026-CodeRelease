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

"""The migrated image on the single-slot workspace ('type3') is bitwise the image on the
slab-psi double-buffer one ('type1' == the cpml_type2 family), under the GLACIER conditions.

Why a second bitwise gate, when test_type3_forward_bitwise.py already marched type3 against
type2.  That gate is the forward march at order 2 with the fixture's absorber; the glacier
migration (paper_runs/7_2_glacier/run_migration.py, "best") runs poststack_rtm at order 22,
with the CFS alpha on (a_max=1e9), kappa 7 and a Gaussian re-injection footprint.  A time-slot
change that survives order 2 can still move the schedule at a 22-point stencil, and the
exploding-reflector march injects a whole receiver plane rather than one source.  The user's
order (2026-09-28) is to remigrate the glacier on type3; this is the gate that has to be green
before a single cluster hour is spent on it.

Same shape as the forward gate: same solver, one variable changed (``cpml_variant``), six
things asserted -- liveness of both images, the feature's own reading (time_size 1 vs 2, taken
by wrapping the builder in THIS process), and byte equality.  Three active axes and a time loop:
cluster only.
"""
import hashlib

import numpy as np
import pytest
from scipy.constants import c as C0, epsilon_0, mu_0

import GeoHawk.simulations.maxwell.forward_propagators as MP
import GeoHawk.simulations.maxwell.poststack_rtm as MP_poststack_rtm
import GeoHawk.simulations.maxwell.forward_utils as MU
from GeoHawk.containers import AcquisitionPhysicalSpace, Grid, PMLParams, WavefieldParams
from GeoHawk.simulations.maxwell.forward import MaterialGrid, MaxwellDevito

from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

pytestmark = [pytest.mark.xdist_group("type3_poststack_bitwise"), cluster_only_marker()]

# The glacier "best" configuration, scaled to a job-sized grid: order 22 reaches 11 cells on
# every face, so both the interior and the absorber must be wider than one stencil.  The width
# itself is argued at the constant below, not here -- one place, so the two cannot drift apart.
_ORDER, _W_PML, _N, _NT, _DX = 22, 12, 24, 60, 0.1
#: W_PML = 12 is NOT free choice: order 22 reaches 11 cells, so an 8-cell absorber would be
#: thinner than the stencil that reaches through it.  The library does not guard this (it
#: checks width >= 1 and the unpad bounds, nothing about the order), so it would not raise --
#: both arms would simply get a poor absorber, and two equally-reflecting images compare
#: bitwise-equal while saying nothing about the configuration the glacier actually uses.
#: Ratios from the runs that were right: forward gate (order 4, W 4) = 1.0x half-stencil,
#: glacier (order 22, W 20) = 1.8x.  Interior stays 24, so the padded grid is 48^3.
_GAUSS = 0.25           # run_migration.py "best": gaussian=0.25
_COMPS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def _dt():
    # order-22 stencil: the engine divides dt_max by its own CFL factor; 0.3 x the order-2
    # bound is safely inside it for any order the library ships, and both arms share it.
    return 0.3 * _DX / (C0 * np.sqrt(3.0))


def _solver():
    shape = (_N,) * 3
    x = (np.arange(_N) + 0.5) * _DX
    # a two-layer permittivity (air over ice-like), smoothed as the script smooths its model:
    # the reflector is what an exploding-reflector image focuses on, so the arms have content
    eps_r = np.where(x[None, None, :] < 0.4 * _N * _DX, 1.0, 3.2).astype(np.float32)
    eps_r = np.broadcast_to(eps_r, shape).copy()
    grid = Grid(shape=shape, spacing=(_DX,) * 3, nt=_NT, dt=_dt())
    mats = MaterialGrid((eps_r * epsilon_0).astype(np.float32), np.full(shape, mu_0, np.float32),
                        np.zeros(shape, np.float32), spacing=(_DX,) * 3)
    pml = PMLParams(width=_W_PML, R_0=1e-5, power=2.5, kappa_max=7.0, kappa_power=2.5,
                    a_max=1e9, n=1.0, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
    return MaxwellDevito(grid, mats, pde_type="cpml_type2", space_order=_ORDER, pml=pml,
                         dtype="float32")


def _section():
    """A deterministic zero-offset section on a receiver plane just below the top face."""
    n_side = 5
    xs = (np.linspace(0.3, 0.7, n_side) * _N * _DX)
    locs = np.array([[a, b, 2.5 * _DX] for a in xs for b in xs], dtype=np.float64)
    t = np.arange(_NT)
    wf = np.zeros((_NT, len(locs)), np.float32)
    for k in range(len(locs)):
        d0 = 18 + 3 * (k % 4)
        a = ((t - d0) / 4.0) ** 2
        wf[:, k] = ((1 - 2 * a) * np.exp(-a)).astype(np.float32)
    return AcquisitionPhysicalSpace(locations=locs, waveforms={"Ey": wf}, dt=_dt(), nt=_NT,
                                    gaussian_sigma=_GAUSS)


def _single_threaded_marches():
    """Pin the two migrations to ONE thread, and record what every march actually received (O111).

    WHY. The Gaussian-footprint injection is a multithreaded scatter whose float32 sums land in an
    order that is not fixed between runs: on a CPU session with 4 threads the SAME variant migrated
    twice already differs by 7.3e-7 relative (79030 of 110592 samples), while with one thread, or with
    point injection, both type1/type1 and type1/type3 are bitwise
    (GPR_FWI_WORKSPACE/evidence_type3_cpu_red/DIAG.md). The footprint is one of the glacier conditions
    this gate exists for, so it is kept and the thread count is fixed instead -- as the gate's own
    design already said ("runs it there, single-threaded") but did not enforce.

    devito reads OMP_NUM_THREADS when each new Operator resolves its arguments, and every migration
    builds new Operators, so setting it here reaches them; that is asserted, not assumed: each apply's
    resolved ``nthreads`` and ``nthreads_nonaffine`` are recorded from the operator's own argument
    processing. Uses its own patch context, because ``_migrate`` undoes the caller's."""
    import contextlib
    import devito

    @contextlib.contextmanager
    def ctx():
        seen = []
        real = devito.Operator.apply

        def recording_apply(self, **kw):
            args = self.arguments(**kw)
            seen.append((self.name, args.get('nthreads'), args.get('nthreads_nonaffine')))
            return real(self, **kw)
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("OMP_NUM_THREADS", "1")
            mp.setattr(devito.Operator, "apply", recording_apply)
            yield seen
    return ctx()


def _assert_single_threaded(seen):
    assert seen, "no march was recorded, so the thread count of the migrations is unknown"
    wrong = sorted({s for s in seen if s[1] != 1 or s[2] != 1})
    assert not wrong, (f"a march ran with more than one thread {wrong}: the footprint scatter's sum "
                       f"order is then not fixed and the bitwise comparison carries no information")


def _migrate(solver, variant, monkeypatch):
    """One arm: the image at step nt on the requested generation, plus the workspace itself and its
    own time_size per component, read in the process that produced the image.

    The SOLVER is passed in, not built here: the forward bitwise gate builds its engine once and
    hands it to both arms so that ``variant`` is the only variable.  Building one per arm would put
    a second MaterialGrid / PMLParams construction inside a bitwise comparison.

    The workspace is returned because the caller has to assert the two arms did not get the SAME
    devito objects -- see _both_arms.
    """
    seen = {}
    real = MU.build_maxwell_cpml_workspace

    def recording(dFD, grid, materials, sim_dtype, variant="type0"):
        ws = real(dFD, grid, materials, sim_dtype, variant=variant)
        seen["ws"] = ws
        seen["slots"] = {k: int(ws["field_map"][k].time_size) for k in _COMPS}
        return ws

    monkeypatch.setattr(MP, "build_maxwell_cpml_workspace", recording)
    monkeypatch.setattr(MP_poststack_rtm, "build_maxwell_cpml_workspace", recording)
    res = solver.poststack_rtm(
        sparse_injections=[_section()],
        wavefield_extractions=[WavefieldParams(components=["Ey"], time_snapshot_indexes=[_NT],
                                               spatial_step_interval=(1, 1, 1), storage="memory")],
        cpml_variant=variant)
    monkeypatch.undo()
    assert "ws" in seen, ("the builder was never called through the patched name, so this arm's "
                          "variant was never observed and the slots below would be invented")
    img = np.asarray(res.wavefield_extractions[0]["Ey"][-1])
    return img, seen["slots"], seen["ws"]


def _both_arms(monkeypatch):
    """Both arms of the migration, and a check that they are genuinely two arms.

    devito caches symbols by name, and both workspaces declare fields called Ex..Hz on the same
    grid.  If the cache handed the second arm the FIRST arm's objects, the second migration would
    start from the first's final state and the comparison would still "succeed".  Asserted rather
    than assumed, in the same form as the forward gate: a shared object is a reading this gate
    cannot interpret, and it must say so instead of reporting a colour.
    """
    solver = _solver()                       # ONE engine; variant is the only variable
    with _single_threaded_marches() as seen:     # O111: fixed sum order for the footprint scatter
        img1, s1, ws1 = _migrate(solver, "type1", monkeypatch)   # cpml_type2's own generation
        img3, s3, ws3 = _migrate(solver, "type3", monkeypatch)
    _assert_single_threaded(seen)
    for c in _COMPS:
        assert ws1["field_map"][c] is not ws3["field_map"][c], (
            f"the two arms share the {c} object, so the second migration did not start from a "
            f"cleared state and the comparison below would be meaningless")
    return (img1, s1), (img3, s3)


def _assert_live(img, label):
    assert np.isfinite(img).all(), f"{label}: non-finite samples"
    assert np.abs(img).max() > 0, f"{label}: the image is all zero -- two zero arrays are bitwise equal, a green with no content"


def _skip_unless_host():
    """A BITWISE gate is a host gate. On a device the fp32 accumulation order of the Gaussian-footprint
    scatter is not fixed from one run to the next, so two arms that run the same equations differ in the
    last bits whatever the code does: measured on the 3090, 2026-10-02 (O100 subset run), max|diff| 3.43e-5
    against |type2|max 35.7, 87305 of 110592 samples different -- relative 1e-6, i.e. summation order, not
    a defect. The gate is defined on the host (type3_poststack_gate.sbatch runs it there, single-threaded)
    and is skipped, with this reason, when the session's solver platform is a device. The platform is READ
    BACK from the solver's configuration, not from the environment, since the two can disagree."""
    import devito
    from devito.arch.archinfo import Device
    plat = devito.configuration['platform']
    if isinstance(plat, Device):
        pytest.skip(f"bitwise gate on a device platform ({plat}): on a card the fp32 accumulation order of "
                    f"the Gaussian-footprint scatter is not fixed between two runs (measured 2026-10-02: "
                    f"87305/110592 samples differ at 1e-6), so bit-for-bit equality is not a property of the "
                    f"code there. Run this gate in a host session (DEVITO_PLATFORM=cpu64); its evidence "
                    f"path is still the cluster CPU job type3_poststack_gate.sbatch (last run 65206512 GREEN).")


def test_type3_poststack_image_is_bitwise_type2_under_glacier_conditions(monkeypatch):
    _skip_unless_host()
    (img1, s1), (img3, s3) = _both_arms(monkeypatch)
    _assert_live(img1, "type1/type2 arm")
    _assert_live(img3, "type3 arm")
    assert set(s1.values()) == {2}, f"control arm is not double-slot: {s1}"
    assert set(s3.values()) == {1}, f"type3 arm did not march single-slot fields: {s3}"
    h1, h3 = hashlib.md5(img1.tobytes()).hexdigest(), hashlib.md5(img3.tobytes()).hexdigest()
    if h1 != h3:
        d = np.abs(img1.astype(np.float64) - img3.astype(np.float64))
        pytest.fail(
            f"type3 image is NOT bitwise the type2 image at order {_ORDER}, CFS on, Gaussian "
            f"footprint {_GAUSS}: max|diff| {d.max():.17e}, |type2|max {np.abs(img1).max():.17e}, "
            f"differing samples {int((img1 != img3).sum())} of {img1.size}. Both migrations ran on one "
            f"thread (asserted), so the footprint scatter summed in a fixed order, and the two arms run "
            f"the same equations in the same order, differing only in how many time slots E/H occupy: "
            f"any difference means the schedule moved. (With several threads the SAME variant twice "
            f"differs by ~1e-6 relative from the scatter's sum order alone -- O111.)")


def test_the_two_arms_are_not_the_same_cell():
    """The gate compares 'type1' against 'type3'; if someone re-points one arm at the other
    the comparison passes trivially.  Pin the two names in the file."""
    src = open(__file__, encoding="utf-8").read()
    assert '_migrate(solver, "type1"' in src and '_migrate(solver, "type3"' in src
