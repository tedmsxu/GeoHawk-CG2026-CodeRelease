# SPDX-License-Identifier: AGPL-3.0-or-later
# This file is part of GeoHawk (AGPL-3.0-or-later; see the LICENSE file at the repository root).
"""MPI driver for the cpml_type2 (slab psi) gates. Run under mpirun by
test_maxwell_cpml_type2.py; saves, at rank 0:

  - the global l2^2 / max checksum of the final Ew frame for tm_cpml_type1 AND
    tm_cpml_type2, marched by the SAME workspace machinery the fwd verb uses;
  - a SINGLE-receiver fwd trace (the npoint=1 gather edge, fixed 2026-08-19:
    an empty rank's ownership arrives as slice(0, -1) and must normalise to
    the empty claim);
  - that PackedCheckpointStore ACCEPTS a ('raw', shape) kind at >1 rank
    (since 2026-08-19 debt (1): the kind is built from each rank's LOCAL
    f.data.shape, so per-rank pack/restore is faithful by construction; the
    end-to-end referee is test_mpi_receiver_gather[maxwell_checkpoint]).
"""
import sys
import numpy as np

import GeoHawk.simulations.maxwell.forward as MD
from GeoHawk.simulations.maxwell.forward_propagators import build_tm_cpml_workspace
from GeoHawk.simulations.common.forward_utils import PackedCheckpointStore
from GeoHawk.mpi_init import GLOBAL_SIZE, get_mpi_rank
from devito import Operator

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
N, NT, DX, P = 61, 160, 0.03, 8


def _march(pde, return_local=False):
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3))
    g = MD.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=dt)
    m = MD.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = MD.PMLParams(width=P, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    sol = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4, pml=pml,
                           dtype='float64')
    ws = build_tm_cpml_workspace(dict(sol._dFD), sol.grid, sol.materials, np.float64)
    Ew = ws['field_map'][ws['comps'][0]]
    n = sol.grid.shape[0]
    i = np.arange(n)
    X, Z = np.meshgrid(i, i, indexing='ij')
    Ew.data[0] = np.exp(-((X - 30.0) ** 2 + (Z - 25.0) ** 2) / (2 * 4.0 ** 2))
    Operator(ws['eqs'], name=f'mpi_{pde}').apply(time_M=NT - 1)
    # the last level marched: slot NT % 2 of a two-slot field, slot 0 of a single-slot one (tm_cpml_type3)
    loc = np.asarray(Ew.data[(NT % 2) if Ew.time_size == 2 else 0], dtype=np.float64)
    if return_local:
        return loc.copy(), int(Ew.time_size)
    l2, mx = float((loc ** 2).sum()), float(np.abs(loc).max())
    if GLOBAL_SIZE > 1:
        from mpi4py import MPI
        l2 = MPI.COMM_WORLD.allreduce(l2, op=MPI.SUM)
        mx = MPI.COMM_WORLD.allreduce(mx, op=MPI.MAX)
    return l2, mx


def _single_receiver_trace():
    """fwd with ONE receiver: the npoint=1 edge that crashed the gather on every
    engine until 2026-08-19 (empty-rank ownership encoded as slice(0, -1)). Returns
    the gathered trace's l2^2 and max at rank 0 -- the crash was the failure mode,
    and a wrong gather returns zeros or garbage, so shape+amplitude gate it."""
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3))
    g = MD.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=dt)
    m = MD.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = MD.PMLParams(width=P, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    t = np.arange(NT) * dt
    f0 = c0 / (16 * DX)
    a = (np.pi * f0 * (t - 1.2 / f0)) ** 2
    src = MD.AcquisitionPhysicalSpace(locations=[[25 * DX, 0.0, 20 * DX]],
                                      waveforms={"Ey": ((1 - 2 * a) * np.exp(-a))[:, None]},
                                      dt=dt, nt=NT)
    rx = MD.AcquisitionPhysicalSpace(locations=[[40 * DX, 0.0, 35 * DX]],
                                     waveforms={"Ey": np.zeros((NT, 1))}, dt=dt, nt=NT)
    sol = MD.MaxwellDevito(grid=g, materials=m, pde_type='tm', space_order=4, pml=pml,
                           dtype='float64')
    res = sol.fwd(sparse_injections=[src], sparse_extractions=[rx])
    if get_mpi_rank() == 0:
        tr = np.asarray(res.sparse_extractions[0].waveforms['Ey'], dtype=np.float64)
        assert tr.shape == (NT, 1), tr.shape
        return float((tr ** 2).sum()), float(np.abs(tr).max())
    return 0.0, 0.0


def main(out):
    l2_tm, mx_tm = _march('tm_cpml_type1')
    l2_t2, mx_t2 = _march('tm_cpml_type2')
    l2_1rx, mx_1rx = _single_receiver_trace()
    # TM_CPML_TYPE3 G1': the single-slot march under the same decomposition, BITWISE against type2 --
    # each rank compares its own block, under IEEE arithmetic (devito safe-math: the default -ffast-math
    # may reorder the two arms' loop bodies differently, O111), and the verdict is reduced over ranks.
    from devito import configuration
    _prev = configuration['safe-math']
    configuration['safe-math'] = True
    try:
        loc2, slots2 = _march('tm_cpml_type2', return_local=True)
        loc3, slots3 = _march('tm_cpml_type3', return_local=True)
    finally:
        configuration['safe-math'] = _prev
    t3_equal = int(np.array_equal(loc2, loc3))
    t3_live = int(np.abs(loc2).max() > 0) if loc2.size else 1
    if GLOBAL_SIZE > 1:
        from mpi4py import MPI
        t3_equal = MPI.COMM_WORLD.allreduce(t3_equal, op=MPI.MIN)
        t3_live = MPI.COMM_WORLD.allreduce(t3_live, op=MPI.MAX)
    raw_ok = -1                                         # -1 = not applicable (single rank)
    if GLOBAL_SIZE > 1:
        try:
            PackedCheckpointStore(n_slots=1, state_kinds=[('raw', (P, N))],
                                  field_shape=(N, N), pml_width=P, pml_faces=['x-'],
                                  dtype='float64', backend='ram')
            raw_ok = 1                                  # debt (1) cleared: raw is MPI-capable
        except ValueError:
            raw_ok = 0
    if get_mpi_rank() == 0:
        np.savez(out, l2_tm=l2_tm, mx_tm=mx_tm, l2_t2=l2_t2, mx_t2=mx_t2,
                 l2_1rx=l2_1rx, mx_1rx=mx_1rx,
                 raw_ok=raw_ok, nranks=int(GLOBAL_SIZE),
                 t3_equal=t3_equal, t3_live=t3_live, slots2=slots2, slots3=slots3)


if __name__ == '__main__':
    main(sys.argv[1])
    from GeoHawk.testing.mpi_driver_common import finalize_mpi               # noqa: E402
    finalize_mpi()                # devito disables mpi4py's atexit hook; see common docstring
