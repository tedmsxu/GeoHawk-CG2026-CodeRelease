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
"""Run a test's MPI driver script under ``mpirun``, and skip when MPI is not installed.

Moved from ``tests/GeoHawk/simulations/test_mpi_receiver_gather.py`` (toolbox P1-d, TESTING-HELPERS,
2026-10-23), where twelve other test files imported it from. The body of ``mpirun`` is that file's
``_mpirun`` unchanged, except that the folder holding the driver scripts is now an argument: the
drivers stay next to the tests that launch them, and an installed package cannot know where that is.
A test file binds it once::

    from GeoHawk.testing.mpi import mpi_required, mpirun_for
    _mpirun = mpirun_for(__file__)       # drivers in <this test's folder>/mpi_drivers

``mpi_required`` is the skip mark for machines without ``mpirun`` or ``mpi4py``.

A driver that is a module of this package (used from more than one test, so it cannot live next to any one
of them; toolbox P2 rehearsal 1, architect ruling E3/E4) is started by its module name instead::

    from GeoHawk.testing.mpi import mpirun_module
    z = mpirun_module('GeoHawk.testing.mpi_driver_x', nranks, out)     # python -m GeoHawk.testing.mpi_driver_x

Python then finds the driver the same way it finds the library, so it works however GeoHawk is installed
(an editable install, a PYTHONPATH, an isolated environment, or split into distributions).
"""
import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def drivers_dir(test_file):
    """The ``mpi_drivers`` folder next to the test file ``test_file`` (pass ``__file__``)."""
    return Path(test_file).resolve().parent / "mpi_drivers"


def mpirun(drivers, driver, nranks, out, timeout=900, cases=()):
    """Launch a driver under mpirun on the CPU, in a CLEAN devito environment.

    Every ``DEVITO_*`` and ``CUDA_*`` variable is STRIPPED from the inherited environment before
    the CPU backend is pinned. Overriding only the three that matter is not enough and was not:
    when the suite is invoked on `simulations/` the top-level conftest selects the GPU backend,
    which also exports ``DEVITO_ARCH=nvc``. That one survived the override, and nvc was then
    asked to build cpu64 OpenMP code -- `codepy.CompileError: module compilation failed`, from a
    driver that runs perfectly from a shell. Inheriting a partial configuration is worse than
    inheriting none.

    These gates stay on the CPU deliberately: several ranks contending for one card is a
    different experiment from the one being run here, and the machine's GPU 0 must not be
    touched at all.
    """
    env, cmd = _mpirun_prefix(nranks)
    # `cases` narrows the driver to named cases (it already accepts them as trailing arguments); O66 layer 3
    # uses it to launch the two- and three-dimensional cases as separate subprocesses.
    cmd += [sys.executable, str(Path(drivers) / driver), str(out)] + list(cases)
    return _run(cmd, env, driver, nranks, out, timeout)


def _mpirun_prefix(nranks):
    """(environment, mpirun command line without the program) shared by mpirun and mpirun_module: the clean
    CPU devito environment described in :func:`mpirun`."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('DEVITO_', 'CUDA_'))}
    pinned = {'DEVITO_MPI': '1', 'DEVITO_LANGUAGE': 'openmp', 'DEVITO_PLATFORM': 'cpu64',
              'DEVITO_LOGGING': 'ERROR', 'OMP_NUM_THREADS': '2'}
    env.update(pinned)
    # '--bind-to none'. By default Open MPI 4 ties ('binds') each rank to fixed processor cores: with 1 or 2 ranks,
    # rank 0 to core 0 and rank 1 to core 1 (with 3 or more ranks, each rank to one CPU socket). This happens for
    # EVERY mpirun on the machine, and all OpenMP threads of a rank share its one core. When several mpiruns run
    # at once (pytest-xdist workers, other MPI gates, other users' jobs) the small runs all crowd onto cores 0 and 1
    # while the other cores sit idle, and a gate can run out of its time budget. Measured on octopus nodes
    # (evidence_TX3D_MPI_TIMEOUT, evidence_MPI_BIND_NONE): three concurrent 2-rank runs took about 3 times longer
    # bound than unbound. Unbound, the operating system spreads the ranks over the free cores. Binding changes
    # WHERE a rank runs, not WHAT it computes: the outputs were bitwise the same either way.
    cmd = ['mpirun', '--oversubscribe', '--bind-to', 'none', '-n', str(nranks), '--quiet']
    for k, v in pinned.items():
        cmd += ['-x', f'{k}={v}']            # OpenMPI does not forward the parent environment
    return env, cmd


def _run(cmd, env, label, nranks, out, timeout):
    """Run the mpirun command line `cmd`; red unless it exits 0 and wrote `out`; the loaded npz."""
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    assert r.returncode == 0, (
        f"{label} at {nranks} rank(s) exited {r.returncode}\n"
        f"--- stdout ---\n{r.stdout[-3000:]}\n--- stderr ---\n{r.stderr[-3000:]}")
    assert out.exists(), f"{label} at {nranks} rank(s) produced no output\n{r.stdout[-2000:]}"
    return np.load(out)


def mpirun_module(module, nranks, out, timeout=900, cases=()):
    """Launch the driver MODULE `module` (a dotted name, ``python -m <module> <out> <cases...>``) under mpirun.

    Everything else is :func:`mpirun`'s: the same clean CPU environment and pinned devito settings, the same
    ``--bind-to none``, the same checks of the exit code and of the output file. One addition: PYTHONPATH,
    when the session has one, is forwarded to the ranks explicitly (``-x``), so a run whose library comes
    from PYTHONPATH alone (an isolated environment, the octopus kits) finds the driver module on every rank."""
    env, cmd = _mpirun_prefix(nranks)
    if env.get('PYTHONPATH'):
        cmd += ['-x', f"PYTHONPATH={env['PYTHONPATH']}"]
    cmd += [sys.executable, '-m', module, str(out)] + list(cases)
    return _run(cmd, env, module, nranks, out, timeout)


mpi_required = pytest.mark.skipif(
    shutil.which('mpirun') is None or
    __import__('importlib').util.find_spec('mpi4py') is None,
    reason="needs mpirun and mpi4py (the project's own `hpc` extra)")


def mpirun_for(test_file):
    """``mpirun`` bound to the driver folder of ``test_file``: ``_mpirun(driver, nranks, out, ...)``."""
    return functools.partial(mpirun, drivers_dir(test_file))
