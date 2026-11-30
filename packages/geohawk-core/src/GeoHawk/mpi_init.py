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

"""MPI detection and rank-aware printing, shared by every GeoHawk module.

This is the ONLY place mpi4py is touched. Import layering: stdlib only (mpi4py
lazily, and only under a real mpirun/srun launch) -- everything else in GeoHawk
(containers, engines, tools) imports rank helpers from here, never re-detects.

Behaviour (identical to the blocks this replaces -- previously copy-pasted at
the top of the Maxwell engine's user-layer file, the acoustic engine's user-layer file (now
simulations/acoustic/forward.py) and containers.py):
  * an MPI launch is recognised by the launcher's environment variables
    (Open MPI / MPICH-PMI / SLURM). Under mpirun we import mpi4py and force
    MPI.Init() if needed;
  * WITHOUT a launcher we do NOT import mpi4py at all -- touching it can abort
    at the C level on laptop installs -- and report rank 0 of 1.

GLOBAL_RANK / GLOBAL_SIZE are constants after import; COMM is the COMM_WORLD
communicator (None when not running under MPI).
"""

import os

_is_mpi_run = any(k in os.environ for k in [
    'OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_SIZE', 'PMI_RANK', 'SLURM_PROCID'
])

if _is_mpi_run:
    from mpi4py import MPI

    # Force MPI initialization if the environment didn't do it automatically
    if not MPI.Is_initialized():
        MPI.Init()

    COMM = MPI.COMM_WORLD
    GLOBAL_RANK = COMM.Get_rank()
    GLOBAL_SIZE = COMM.Get_size()
else:
    # No mpirun detected. Do NOT touch mpi4py to prevent C-level aborts on laptops.
    COMM = None
    GLOBAL_RANK = 0
    GLOBAL_SIZE = 1


def mpi_print(*args, **kwargs) -> None:
    """
    Global print function.
    Only prints on the master node (Rank 0) to prevent console spam.
    """
    if GLOBAL_RANK == 0:
        print(*args, **kwargs)


def get_mpi_rank() -> int:
    """Returns the current MPI rank for file-saving logic."""
    return GLOBAL_RANK


# ---------------------------------------------------------------------------- collective decisions
# O136 (2026-10-07). Under MPI a refusal or an error that fires on SOME ranks only is worse than a
# failure: the ranks that did not raise walk on into the next collective (a halo exchange, a gather)
# and wait there forever, so the job HANGS instead of failing (measured: the acoustic checkpoint
# route, the telegrapher checkpoint replay and the 3-D Maxwell DFT landing probe all hung this way
# at 2 and 3 ranks, evidence_O136_mpi_jacobian/). The two helpers below turn a per-rank decision
# into a collective one: every rank votes, and either every rank raises THE SAME message or every
# rank continues.
#
# CONTRACT: call them only from code that EVERY rank executes, the same number of times and in the
# same order -- they are collectives themselves. On one rank (or without mpirun) they make no MPI
# call at all and behave exactly like the plain code they wrap, so a single-rank run is unchanged
# bit for bit.

#: exception types re-raised as themselves by :func:`collective_guard`; anything else is reported
#: as a RuntimeError naming the original type (the type must be constructible from one message).
_SAME_TYPE = (ValueError, TypeError, IndexError, KeyError, FileNotFoundError, NotImplementedError,
              RuntimeError, AssertionError)


def _comm_size(comm):
    return 1 if comm is None else int(comm.Get_size())


def collective_refuse(cond, msg, exc_type=ValueError, comm=None):
    """Raise ``exc_type`` on EVERY rank if ``cond`` holds on ANY rank; otherwise return.

    The message is the one from the lowest rank where ``cond`` held, plus the list of those
    ranks, so all ranks raise an identical message. ``msg`` is evaluated by the caller on every
    rank (it is an argument), which is the price of making the vote a single allgather."""
    comm = COMM if comm is None else comm
    flag = bool(cond)
    n = _comm_size(comm)
    if n == 1:
        if flag:
            raise exc_type(msg)
        return
    votes = comm.allgather((flag, str(msg) if flag else None))
    bad = [r for r, (f, _m) in enumerate(votes) if f]
    if bad:
        raise exc_type(f"{votes[bad[0]][1]}\n[collective refusal (O136): the condition held on "
                       f"rank(s) {bad} of {n}; raised on all {n} ranks so that none is left "
                       f"waiting in a collective]")


class collective_guard:
    """Context manager: run a RANK-LOCAL block; if it raises on any rank, raise on all of them.

    Use it around code whose failure depends on rank-local data (a ``.data`` slab, a per-rank
    file) and which is FOLLOWED by a collective. The block must not itself contain a collective
    that a failing rank could skip -- otherwise the healthy ranks wait inside the block and never
    reach the vote. On one rank it is a no-op and the original exception propagates unchanged."""

    def __init__(self, what, comm=None):
        self.what = str(what)
        self.comm = COMM if comm is None else comm

    def __enter__(self):
        return self

    def __exit__(self, etype, exc, tb):
        n = _comm_size(self.comm)
        if n == 1:
            return False                         # propagate (or not) exactly as without the guard
        if etype is not None and not issubclass(etype, Exception):
            return False                         # KeyboardInterrupt / SystemExit: do not vote
        mine = None if exc is None else (etype.__name__, str(exc))
        votes = self.comm.allgather(mine)
        bad = [r for r, v in enumerate(votes) if v is not None]
        if not bad:
            return False
        tname, tmsg = votes[bad[0]]
        text = (f"{self.what}: {tname} on rank(s) {bad} of {n}: {tmsg}\n[collective error (O136): "
                f"raised on all {n} ranks so that none is left waiting in a collective]")
        cls = next((t for t in _SAME_TYPE if t.__name__ == tname), RuntimeError)
        raise cls(text) from exc


def refuse_under_mpi(what, comm=None):
    """Collective refusal of a route that has no multi-rank implementation yet (O136 P1).

    Every rank raises the same ``NotImplementedError`` when the run has more than one rank.
    Called as the FIRST statement of every Jacobian builder and of the time-domain applies,
    before any engine call, so that no rank-local failure further down can split the ranks."""
    comm = COMM if comm is None else comm
    n = _comm_size(comm)
    collective_refuse(n > 1,
                      f"MPI is not supported for this Jacobian route yet (O136): {what} was called "
                      f"under {n} MPI ranks. Its source-wavefield storage, frequency fields and "
                      f"receiver hand-back are single-rank today; run it on one rank.",
                      exc_type=NotImplementedError, comm=comm)


__all__ = ["GLOBAL_RANK", "GLOBAL_SIZE", "COMM", "mpi_print", "get_mpi_rank",
           "collective_refuse", "collective_guard", "refuse_under_mpi"]
