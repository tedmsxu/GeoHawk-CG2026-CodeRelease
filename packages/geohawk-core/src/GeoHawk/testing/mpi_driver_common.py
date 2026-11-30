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

"""Shared by the `mpirun` drivers of the simulation tests (tests/GeoHawk/simulations/mpi_drivers/). Not a
pytest module, not library code: a shared test helper (GeoHawk.testing). It was mpi_drivers/mpi_driver_common.py
until P2-prep-4b (architect ruling E2, rehearsal 1): drivers of eight future distributions import it, so it lives
where every distribution can import it.

TWO devito/MPI init-order facts live here, because both cost a debugging session and neither is
discoverable from a traceback:

1. devito sets ``mpi4py.rc.initialize = False`` and initialises MPI itself when the first Grid
   is built. Touching ``MPI.COMM_WORLD`` before an engine exists aborts the run with
   "MPI_Comm_rank() called before MPI_INIT".
2. The same setting turns off mpi4py's atexit finalize hook, so a driver that finishes perfectly
   still exits without MPI_FINALIZE and mpirun returns nonzero with "called init, but exited
   without calling finalize" -- AFTER the results are safely on disk. See :func:`finalize_mpi`.
"""


def finalize_mpi():
    """Explicit MPI_FINALIZE, so a successful driver run exits 0 and the status can be trusted."""
    from mpi4py import MPI
    if MPI.Is_initialized() and not MPI.Is_finalized():
        MPI.Finalize()
