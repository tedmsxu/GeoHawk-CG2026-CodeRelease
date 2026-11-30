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

"""O133-BORN-BUILD F1 under MPI: the decision to inject an exact on-node lattice uncoloured must be the
SAME on every rank, also when one rank's own check says otherwise. NOT a pytest module: launched by
test_injection_coloring.py under `mpirun -n 3` with a timeout, by its module name:

    DEVITO_MPI=1 mpirun -n 3 python -m GeoHawk.testing.mpi_driver_f1_collective <out.npz> <mode> [engine]

WHY IT LIVES IN GeoHawk.testing (toolbox P2 rehearsal 1; architect ruling E3/E4). It was
tests/GeoHawk/simulations/mpi_drivers/driver_f1_collective.py, started by its file path from the test. When
GeoHawk is split into distributions the test and the driver were placed in different test folders, and the path
named a file that was not there ("No such file"). A driver started from more than one place, or whose place can
differ from its test's, is a shared test helper: it lives in the installed package and is started with
``python -m``, which finds it wherever the library is installed. Its own imports are the core library plus the
two engines it runs, which it loads through the engine registry (see ENGINE_OF), so it belongs to the core
distribution.

engine = 'acoustic' (default) or 'acoustic_vd'. acoustic scales the injection by the node's velocity,
so a split decision trips O154's node-sampling gather (an error on every rank); acoustic_vd injects
pressure with a bare time step (no material), so a split decision goes straight to the sparse exchange
between ranks -- the reviewer's hang. Both are the same defect; the gate covers both symptoms.
2-D, spacing 2**-4 m (a power of two), 24 x 8 model + CPML 4, split along x on 3 ranks; a
lattice of 16 x 4 point sources exactly on nodes, spanning the rank boundaries (so every rank holds
points and the colour objects, if any, are exchanged between ranks). Modes:
  none   -- nothing struck: every rank certifies the lattice (k = 1);
  split  -- only rank 1's pre-screen rejects the lattice (as a rank-local disagreement would);
  raise  -- only rank 1's self-proof raises MemoryError (a rank-local failure, e.g. out of memory).
  serial -- raw Devito, no engine (O133 F1 review 2, M3): ranks 0 and 1 build a grid on their own
            2-process sub-communicator and rank 1's pre-screen rejects (so the pair must colour,
            together); rank 2 builds a SERIAL grid on a one-process communicator and must certify
            alone. Each rank also runs the same shot with F1 switched off and compares the fields.
Without a collective decision 'split' and 'raise' hang (one rank colours, the others do not, and the
ranks exchange different numbers of sparse objects). With it every rank colours and the run finishes.
Rank 0 saves the colouring decisions of every rank and the receiver traces."""
import sys

import numpy as np

H, NX, NZ, W = 2.0 ** -4, 24, 8, 4

#: The engines this driver runs, per `engine` argument (engine registry names). This is the driver's
#: conformance mark set: test_injection_coloring.py hands it to GeoHawk.testing.conformance, so a case whose
#: engine is not installed is skipped by name, and the two engine loads below (engine_module('acoustic', ...),
#: engine_module('acoustic_vd', ...)) are that enumeration, not a dependency of the core distribution
#: (toolbox P1-e, architect ruling (a); checked by test_distribution_graph.py).
ENGINE_OF = {'acoustic': 'acoustic', 'acoustic_vd': 'acoustic_vd'}


def serial(out):
    """Mode 'serial' (see the module docstring)."""
    from mpi4py import MPI
    import GeoHawk.simulations.injection_coloring as IC
    from devito import Grid, TimeFunction, Operator, Eq
    from examples.seismic import PointSource, TimeAxis
    W = MPI.COMM_WORLD
    rank = W.Get_rank()
    nx, ny = 24, 12
    nodes = np.array([[i, j] for i in range(2, 22) for j in range(3, 9)])
    xy = (nodes * H).astype(np.float32)
    sub = W.Split(color=0 if rank < 2 else 1, key=rank)
    comm = sub if rank < 2 else MPI.COMM_SELF
    pre = IC.exact_on_node_indices

    def shot(f1):
        IC.exact_on_node_indices = pre if f1 else (lambda *a, **kw: None)
        if f1 and rank == 1:
            IC.exact_on_node_indices = lambda *a, **kw: None          # rank 1 disagrees
        g = Grid(shape=(nx, ny), extent=(H * (nx - 1), H * (ny - 1)), comm=comm)
        u = TimeFunction(name='u', grid=g, space_order=2)
        s = IC.ColoredSparse(PointSource(name='s', grid=g, npoint=len(xy),
                                         time_range=TimeAxis(start=0.0, stop=5.0, step=1.0)))
        s.coordinates.data[:] = xy
        s.data[:] = np.random.default_rng(7).standard_normal((6, len(xy))).astype(np.float32)
        Operator([Eq(u.forward, u + 0.1 * H * H * u.laplace)] + s.inject(field=u.forward, expr=s * 0.5)).apply(time_M=4)
        return s, np.array(u.data_ro_domain, copy=True), int(g.distributor.nprocs)
    s1, u1, nprocs = shot(True)
    info = dict(k=int(s1.k), exact=bool(s1._exact), nprocs=nprocs)
    _, u0, _ = shot(False)
    info['same_as_coloured'] = bool(np.array_equal(u1, u0)) and bool(np.abs(u1).max() > 0)
    IC.exact_on_node_indices = pre
    allinfo = W.allgather(info)
    if rank == 0:
        np.savez(out, tr=np.zeros(1), seen=np.array(repr(allinfo)), nranks=np.array(len(allinfo)))


def main(out, mode, engine='acoustic'):
    if mode == 'serial':
        return serial(out)
    from GeoHawk.mpi_init import GLOBAL_RANK, COMM
    import GeoHawk.simulations.injection_coloring as IC
    from GeoHawk.containers import Grid, PMLParams, AcquisitionPhysicalSpace as Acq
    from GeoHawk.simulations.common.engine_registry import engine_module
    seen = []
    orig = IC.ColoredSparse._colour

    def spy(self, *a):
        orig(self, *a)
        g = self._full.grid
        dist = g.distributor
        # M5: the geometry the gate claims -- the decomposition, and how many stations lie in THIS rank's
        # own part of the grid. Counted from the stations' positions (their node index inside this rank's
        # global index range on every axis), not from Devito's npoint, which is only an initial block
        # split of the list of points and says nothing about where they are (O133 F1 review 3).
        q = np.floor((np.asarray(self._coords, dtype=np.float64) - np.asarray(g.origin, dtype=np.float64))
                     / np.asarray(g.spacing, dtype=np.float64)).astype(np.int64)
        inside = np.ones(len(q), dtype=bool)
        for a, idx in enumerate(dist.glb_numb):
            idx = np.asarray(idx)
            inside &= (q[:, a] >= idx.min()) & (q[:, a] <= idx.max()) if idx.size else False
        seen.append((self._full.name, int(self._k), bool(self._exact) if self._exact is not None else None,
                     tuple(int(v) for v in dist.topology), int(inside.sum())))
    IC.ColoredSparse._colour = spy
    if mode == 'split' and GLOBAL_RANK == 1:
        IC.exact_on_node_indices = lambda *a, **kw: None
    if mode == 'raise' and GLOBAL_RANK == 1:
        def boom(*a, **kw):
            raise MemoryError("struck: rank 1's self-proof runs out of memory")
        IC.exact_on_node_self_proof = boom
    nt = 30
    dt = 0.25 * H / (2500.0 * np.sqrt(2) * 7 / 6)
    pml = PMLParams(width=W, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    if engine == 'acoustic_vd':
        AV = engine_module('acoustic_vd', 'forward')
        eng = AV.AcousticVDDevito(grid=Grid(shape=(NX, 1, NZ), spacing=(H,) * 3, nt=nt, dt=dt),
                                  materials=AV.MaterialGrid(velocity=2500.0 * np.ones((NX, 1, NZ)),
                                                            density=1000.0 * np.ones((NX, 1, NZ)), spacing=(H,) * 3),
                                  pde_type='cpml_type2', space_order=4, dtype='float64', pml=pml)
    else:
        AC = engine_module('acoustic', 'forward')
        eng = AC.AcousticDevito(grid=Grid(shape=(NX, 1, NZ), spacing=(H,) * 3, nt=nt, dt=dt),
                                materials=AC.MaterialGrid(velocity=2500.0 * np.ones((NX, 1, NZ)), spacing=(H,) * 3),
                                pde_type='cpml_type1', space_order=4, dtype='float64', pml=pml)
    locs = [[i * H, 0.0, k * H] for i in range(4, 20) for k in range(2, 6)]
    w = np.random.default_rng(3).standard_normal((nt, len(locs)))
    rec = [[2 * H, 0.0, 7 * H], [12 * H, 0.0, 7 * H], [21 * H, 0.0, 7 * H]]
    res = eng.forward_propagation(
        sparse_injections=[Acq(locations=locs, waveforms={'p': w}, dt=dt, nt=nt)],
        sparse_extractions=[Acq(locations=rec, waveforms={'p': np.zeros((nt, 3))}, dt=dt, nt=nt)])
    tr = np.asarray(res.sparse_extractions[0].waveforms['p'], dtype=np.float64)
    allseen = COMM.allgather(seen) if COMM is not None else [seen]
    if GLOBAL_RANK == 0:
        np.savez(out, tr=tr, seen=np.array(repr(allseen)), nranks=np.array(len(allseen)))


if __name__ == '__main__':
    main(*sys.argv[1:])
    from GeoHawk.testing.mpi_driver_common import finalize_mpi
    finalize_mpi()
