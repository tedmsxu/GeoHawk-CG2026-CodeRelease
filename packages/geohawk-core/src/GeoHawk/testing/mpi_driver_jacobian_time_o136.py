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

"""O136 P4b driver: the acoustic and telegrapher time-domain Jacobians on several MPI processes.
NOT a pytest module: launched by `mpirun` (see test_mpi_jacobian_time_acoustic_telegrapher.py), by its module name:

    DEVITO_MPI=1 mpirun -n <k> python -m GeoHawk.testing.mpi_driver_jacobian_time_o136 <out.npz> <engine> <route>

route = full | checkpoint (build J and apply it) | public_checkpoint (call the PUBLIC checkpoint verb
for frames, outside any rank-local scope -- the refusal probe) | full_conductive (telegrapher only:
the 'full' route on the same model with a uniform conductivity SIGMA_CONDUCTIVE; since O156c it builds
under MPI and must equal one process) | full_conductive_reversed (the same, with Devito's list of rock-property
Functions reversed on the odd processes when the O154 source sampler asks -- the O156 lever. It reverses each
odd process's own listing; the payload records, per process, the listing the sampler saw, the order it fetched
the Functions in, how often the lever fired, the process grid and each process's index ranges, so a gate can
CHECK that the processes disagreed instead of assuming it).

Fixture: 2-D, 24 x 24 model cells, dx = 2^-4 exactly (every station on a node, so the O125
rank-local-origin rounding cannot enter), CPML 6 cells on all four faces, space_order 4: padded 36 x 36,
split 18/18 at 2 processes and 12/12/12 at 3 along x, every absorbing layer inside one process (O129).
The source and two receivers sit in the first model cells (process 0); the third receiver sits at
model x = 20 (padded 26), i.e. on the LAST process -- so the receiver gather is exercised from a
process other than 0.

nt = 120 is not cosmetic. At nt = 80 the record ends barely past the wavelet's peak, the Born data
are small against a random residual, and <J dm, r> is a cancellation: |lhs| / (|d||r|) = 4.6e-4, so
the dot-product ratio read 2.9e-13 at ONE process on the unpatched tree too (normalised 1.3e-16). At
nt = 120 (the O136 inventory fixture) it reads 7.9e-16 (acoustic) and 1.6e-15 (telegrapher).

Every process builds J, applies it to the same dm and r, and sends rank 0 what it holds: d, g, the two
inner products, its W, which cells it owns. Rank 0 writes one npz. An exception is caught and sent too,
so every process finishes the same way (a refusal shows as err on every rank, a hang as a timeout).

WHY IT LIVES IN GeoHawk.testing (toolbox P2 rehearsal 1; architect ruling E3/E4). It was
tests/GeoHawk/simulations/mpi_drivers/driver_jacobian_time_o136.py, started by its file path; the
frequency-domain driver (mpi_driver_dft_jacobian_mpi) copies its O156 sampler pattern. Once GeoHawk is split into
distributions a path next to one test is wrong for another place, so the driver is a module of the installed
package, started with ``python -m``. It needs only the core library; the two engines it runs (their forward and
time-domain Jacobian modules) are loaded through the engine registry, listed in ENGINE_OF.
"""
import sys
import traceback

import numpy as np

DX = 2.0 ** -4
N, W_PML, SO, NT = 24, 6, 4, 120
SP = (DX, DX, DX)
FACES = ("x-", "x+", "z-", "z+")
EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
SRC_IK = (3, 2)
REC_IK = [(1, 4), (20, 4), (2, 1)]          # (20, 4) lies on the last process at 2 and 3 processes
#: S/m. sigma*dt/eps ~ 0.1 on this grid: clearly conductive. The value measured 7-8% off one process in
#: the engine's adjoint under MPI before the O156 repair (evidence_O136_P4b/rebase_win4, evidence_O156).
SIGMA_CONDUCTIVE = 0.04
#: The engines this driver runs, per `engine` argument (engine registry names): its conformance mark set.
#: test_mpi_jacobian_time_acoustic_telegrapher.py hands it to GeoHawk.testing.conformance (a case whose engine,
#: or that engine's jacobian_time module, is not installed is skipped by name), so the engine loads below are
#: enumeration, not a dependency of the core distribution (toolbox P1-e, architect ruling (a)).
ENGINE_OF = {'acoustic': 'acoustic', 'telegrapher': 'telegrapher'}


def _ricker(nt, dt, f0):
    t = np.arange(nt) * dt
    a = (np.pi * f0 * (t - 1.2 / f0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _ramp(axis):
    r = np.arange(N) / (N - 1.0)
    return (r.reshape(N, 1, 1) if axis == 0 else r.reshape(1, 1, N)) * np.ones((N, 1, N))


def _acq(comp, nt, dt, wavelet=None):
    from GeoHawk.containers import AcquisitionPhysicalSpace
    if wavelet is not None:
        return AcquisitionPhysicalSpace(locations=[[SRC_IK[0] * DX, 0.0, SRC_IK[1] * DX]],
                                        waveforms={comp: wavelet.reshape(-1, 1)}, dt=dt, nt=nt)
    locs = [[i * DX, 0.0, k * DX] for i, k in REC_IK]
    return AcquisitionPhysicalSpace(locations=locs, waveforms={comp: np.zeros((nt, len(locs)))},
                                    dt=dt, nt=nt)


def _setup(engine, sigma=0.0):
    from GeoHawk.containers import Grid, PMLParams
    from GeoHawk.simulations.common.engine_registry import engine_module
    pml = PMLParams(width=W_PML, faces=FACES, R_0=1e-6, power=3.0)
    if engine == 'acoustic':
        AC = engine_module('acoustic', 'forward')
        AcousticDevito, MaterialGrid = AC.AcousticDevito, AC.MaterialGrid
        vel = 2000.0 * (1.0 + 0.08 * _ramp(2))
        dt = 0.30 * DX / (vel.max() * np.sqrt(2) * 1.5)
        e = AcousticDevito(grid=Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                           materials=MaterialGrid(velocity=vel, spacing=SP), pde_type='cpml_type1',
                           space_order=SO, pml=pml, dtype='float64')
        comp, f0 = 'p', 2000.0 / (5 * DX)
    elif engine == 'telegrapher':
        TG = engine_module('telegrapher', 'forward')
        TelegrapherDevito, MaterialGrid = TG.TelegrapherDevito, TG.MaterialGrid
        eps = EPS0 * 4.0 * (1.0 + 0.5 * _ramp(0))
        c = 1.0 / np.sqrt(MU0 * EPS0 * 4.0)
        dt = 0.35 * DX / (c * np.sqrt(2) * 7.0 / 6.0)
        e = TelegrapherDevito(grid=Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                              materials=MaterialGrid(epsilon=eps, mu=np.full((N, 1, N), MU0),
                                                     sigma=np.full((N, 1, N), float(sigma)), spacing=SP),
                              pde_type='damping', space_order=SO, pml=pml, dtype='float64')
        comp, f0 = 'E', c / np.sqrt(1.5) / (5 * DX)
    else:
        raise KeyError(engine)
    return e, _acq(comp, NT, dt, _ricker(NT, dt, f0)), _acq(comp, NT, dt), comp


#: What O154's source sampler (devito_utils.sample_scale_at_injection_nodes) did on THIS process, for
#: the O156c gates: the order in which Devito listed the rock-property Functions to it (after the
#: lever, if any), the order in which it then fetched them with its collective sum, how often the
#: lever reversed a listing, and how the grid is split between the processes.
_SAMPLER = dict(listed=[], fetched=[], lever_fired=0, topology=None, local_ranges=None)


def _watch_the_source_sampler(reverse_here):
    """Record the sampler's listing and fetch order on this process; with ``reverse_here`` also apply
    the O156 lever: Devito's list of Functions is handed to the sampler REVERSED (on the odd processes,
    chosen by the caller). The lever only reverses this process's own listing; whether the processes
    then really disagree is not assumed but read back by the gate from ``listed`` on each process."""
    import devito.symbolics as dsym
    import GeoHawk.simulations.devito_utils as DU
    listing, fetch = dsym.retrieve_functions, DU._values_at_nodes

    def listed_for_the_sampler(*args, **kwargs):
        found = listing(*args, **kwargs)
        if sys._getframe(1).f_code.co_name != 'sample_scale_at_injection_nodes':
            return found
        found = list(found)
        if reverse_here:
            found = found[::-1]
            _SAMPLER['lever_fired'] += 1
        names = []
        for f in found:
            fn = getattr(f, 'function', f)
            if getattr(fn, 'is_SparseFunction', False) or getattr(fn, 'is_TimeFunction', False):
                continue
            if fn.name not in names:
                names.append(fn.name)
        _SAMPLER['listed'].append(','.join(names))
        return found

    def fetched(fn, k):
        _SAMPLER['fetched'].append(fn.name)
        if _SAMPLER['topology'] is None:
            dist = fn.grid.distributor
            _SAMPLER['topology'] = tuple(int(t) for t in dist.topology)
            _SAMPLER['local_ranges'] = [(int(g[0]), int(g[-1])) if len(g) else (-1, -1) for g in dist.glb_numb]
        return fetch(fn, k)

    dsym.retrieve_functions = listed_for_the_sampler
    DU._values_at_nodes = fetched


class _Done(Exception):
    """The public-verb probe finished without refusing (expected on one process only)."""


def main(out_path, engine, route):
    from GeoHawk.simulations.common.engine_registry import engine_module
    #: engine -> its time-domain Jacobian module, one literal registry load each (so the scan follows every one).
    #: Only the engines _setup can build are listed: any other name stops in _setup with the KeyError it gave before.
    jacobian_time = {'acoustic': lambda: engine_module('acoustic', 'jacobian_time'),
                     'telegrapher': lambda: engine_module('telegrapher', 'jacobian_time')}
    payload = {}
    try:
        reverse = route.endswith('_reversed')
        if reverse:
            route = route[:-len('_reversed')]
        from GeoHawk.mpi_init import GLOBAL_RANK as _rank_here
        # O165-A: the per-node injection (default) reads each material on the device and makes no collective call,
        # so the rank-order hazard this lever probes cannot arise there. O154's per-point sampler is still in the
        # library (devito_utils._PER_NODE_MATERIAL = False) and its collective sum is what the lever pins: the
        # lever cases run that path, on EVERY rank. Stations are on nodes, where the two paths agree bit for bit.
        if reverse:
            import GeoHawk.simulations.devito_utils as _DU
            _DU._PER_NODE_MATERIAL = False
        _watch_the_source_sampler(reverse_here=reverse and _rank_here % 2 == 1)
        sigma = SIGMA_CONDUCTIVE if route.endswith('_conductive') else 0.0
        route = route[:-len('_conductive')] if route.endswith('_conductive') else route
        e, src, rec, comp = _setup(engine, sigma)
        if route == 'public_checkpoint':
            # the USER-facing verb, no rank-local scope: under MPI it must refuse on every process
            from GeoHawk.containers import CheckpointParams, WavefieldParams
            snap = WavefieldParams(components=[comp], time_snapshot_indexes=[NT // 2, NT],
                                   spatial_step_interval=(1, 1, 1), storage='memory')
            fr = e.checkpoint_wavefield_reconstruction(
                checkpoint_injections=[CheckpointParams(n_checkpoints=8, backend='ram')],
                sparse_injections=[src], wavefield_extractions=[snap]).wavefield_extractions[0][comp]
            mine = dict(n_frames=int(np.asarray(fr).shape[0]))
            raise _Done
        M = jacobian_time[engine]()
        J = M.build_time_jacobian(e, src, rec, data_component=comp, source_wavefield_route=route,
                                  n_checkpoints=8)
        rng = np.random.default_rng(7)
        dm = rng.standard_normal((J.n_param, J.n_cell))
        r = rng.standard_normal((J.n_src, int(J.nt), J.n_rec))
        d = np.asarray(J.apply_fwd(dm), dtype=np.float64)
        g = np.asarray(J.apply_adj(r), dtype=np.float64)
        mine = dict(d=d, g=g, lhs=float(np.sum(d * r)), rhs=float(np.sum(dm.reshape(-1) * g.reshape(-1))),
                    W=np.asarray(J.W), owned=np.asarray(J.owned_cells), n_cell=J.n_cell)
    except _Done:
        pass
    except Exception as exc:                                         # every process finishes alike
        mine = dict(err=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc()[-3000:])
    mine.update(sampler_listed=np.array(_SAMPLER['listed']), sampler_fetched=np.array(_SAMPLER['fetched']),
                lever_fired=_SAMPLER['lever_fired'],
                topology=np.array(_SAMPLER['topology'] if _SAMPLER['topology'] is not None else ()),
                local_ranges=np.array(_SAMPLER['local_ranges'] if _SAMPLER['local_ranges'] is not None else ()))
    from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM
    allp = COMM.gather(mine, root=0) if GLOBAL_SIZE > 1 else [mine]
    if GLOBAL_RANK == 0:
        import GeoHawk.containers
        payload['tree'] = GeoHawk.containers.__file__
        payload['nranks'] = GLOBAL_SIZE
        for k, p in enumerate(allp):
            for key, val in p.items():
                payload[f'r{k}_{key}'] = val
        np.savez(out_path, **payload)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
    from GeoHawk.testing.mpi_driver_common import finalize_mpi
    finalize_mpi()
