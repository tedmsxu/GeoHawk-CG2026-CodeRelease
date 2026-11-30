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

"""Check, before any simulation starts, that the control file given on the command line exists.

Every engine can be run from a terminal as well as from Python. On the command line you give
it a "control file": a small text file in JSON format that lists the model, the survey
geometry and the run settings (for example ``python -m GeoHawk.simulations.acoustic.forward
run.json``, or ``GH_acoustic_devito run.json`` once GeoHawk is installed with pip). This module
holds the one check that all engines share: if that file does not exist, stop at once with a
clear one-line message, instead of failing later with a long Python error listing.

Contents
--------
require_control_file
    Return the path if the file exists; otherwise print one line and stop with exit status 2.

Why it is done this way
-----------------------
A program that stops reports a number to the terminal, its "exit status": 0 means success,
anything else means failure. We use 2, the usual value for "the command line was wrong"
(Python's own argument reader, ``argparse``, uses it too). A crash would also give a non-zero
status (1), so a script checking only "did it fail?" cannot tell a mistyped file name from a
real error inside the simulation. A deliberate status 2 with one readable line can be told
apart, by a person and by a test. Before this check existed, a missing file ended in an
uncaught FileNotFoundError listing (exit status 1, the path buried in the last line), and the
command-line test accepted that because "a crash also exits non-zero". A refusal is a rule we
chose; a crash is an accident. The test is in tests/GeoHawk/simulations/test_cli_engines.py.

Notes for maintainers
---------------------
* Deliberate refusal (exit status 2, ONE line on stderr naming engine and path) instead of a
  FileNotFoundError traceback: ticket O2b, 2026-09-03.
"""
import os
import sys

__all__ = ["require_control_file"]


def require_control_file(path, engine):
    """Stop the program with a clear message if the control file does not exist.

    Parameters
    ----------
    path : str or path-like
        The control file named on the command line (a JSON file).
    engine : str
        Short engine name used in the message, e.g. 'acoustic' or 'maxwell'.

    Returns
    -------
    path
        The same object that was passed in, unchanged, when it names an existing file.

    Raises
    ------
    SystemExit
        With exit status 2, after writing the single line
        ``<engine>: control file not found: <path>`` to stderr (the error channel of the
        terminal), when ``path`` is not an existing file.

    Examples
    --------
    >>> require_control_file(__file__, 'acoustic') == __file__
    True

    Pitfalls
    --------
    * The test is "is this an existing regular file". A path that names a folder is refused
      with the same "not found" message, although the folder exists.
    * Only existence is checked. A file that exists but is not valid JSON passes here and
      fails later, when the engine reads it.
    """
    if not os.path.isfile(str(path)):
        sys.stderr.write(f"{engine}: control file not found: {path}\n")
        raise SystemExit(2)
    return path
