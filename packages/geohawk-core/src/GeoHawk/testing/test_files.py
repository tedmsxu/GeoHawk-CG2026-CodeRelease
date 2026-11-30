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

"""Find another distribution's test file on disk, whatever the repository layout (toolbox P1-e3 r2).

A few cross-engine tests run ANOTHER test file in a child pytest -- for example gate 3 of
test_per_node_injection_o165a.py runs each column's own transpose and Taylor gates with every station moved off
its node. Today all test files sit in one folder (tests/GeoHawk/simulations); after the split into
distributions (toolbox plan, phase P2) each distribution has its own test folder
(packages/<distribution>/tests/<distribution>_tests/), so "the file next to me" is no longer where the other
file is. This helper looks in both places, nearest first, and never guesses: two candidates are an error.
"""
from pathlib import Path


def find_test_file(name, near):
    """The path of test file ``name`` for caller ``near`` (pass ``__file__``), or None if absent.

    Prefer the caller's own folder. Otherwise search within the test packages of the nearest repository
    layout, including nested folders such as ``conformance/``. More than one candidate in that layout is
    ambiguous and raises LookupError. A missing target never borrows a test from an outer repository.
    Paths that leave a declared test package through a symbolic link are not candidates.
    """
    name = str(name)
    if name in ('', '.', '..') or '/' in name or '\\' in name:
        return None                     # this interface takes one filename, not a path outside the tests
    here = Path(near).resolve().parent
    adjacent = here / name
    if adjacent.is_file() and adjacent.resolve().is_relative_to(here):
        return adjacent
    for root in (here, *here.parents):
        packages = root / 'packages'
        if packages.is_dir():
            if not packages.resolve().is_relative_to(root.resolve()):
                return None
            found = []
            for test_root in sorted(packages.glob('*/tests/*')):
                if not test_root.is_dir() or not test_root.resolve().is_relative_to(packages.resolve()):
                    continue
                # P2 also places shared tests below conformance/. Keep all depths in the same candidate
                # set: a shallow and a deep match are just as ambiguous as two distribution matches.
                for candidate in test_root.rglob('*'):
                    if candidate.name == name and candidate.is_file() \
                            and candidate.resolve().is_relative_to(test_root.resolve()):
                        found.append(candidate)
            if len(found) > 1:
                raise LookupError(f'{name}: {len(found)} candidates under {packages}: {[str(f) for f in found]}')
            return found[0] if found else None
        # The single-src repository is also a boundary when that checkout has no packages yet. A
        # distribution's own pyproject is inside packages/, so it must not hide sibling test packages.
        if (root / '.git').exists() or ((root / 'pyproject.toml').is_file() and root.parent.name != 'packages'):
            return None
    return None
