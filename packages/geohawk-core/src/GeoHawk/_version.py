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

"""Which release of GeoHawk this is: one version number shared by every GeoHawk package.

Why this file exists (toolbox plan, package P3-b; spec dev_planning/specs/GEOHAWK_TOOLBOX_P3_SPLIT.md).
GeoHawk is installed as several separate packages ("distributions"): ``geohawk-core`` with the shared
machinery (containers, wavelets, the common propagation tools), one package per wave-equation engine
(acoustic, elastic, Maxwell for ground-penetrating radar, ...), their inversion packages, and so on. The
user ruled (2026-10-25) that all of them are released together with ONE version number ("lockstep"):
``geohawk-maxwell 0.3.0`` only works with ``geohawk-core 0.3.0``, never with another release, so the
combination you install is always one that was tested together.

Where the number comes from. Inside the development repository the single source of the number is the
one-line text file ``dev_planning/VERSION`` (for example ``0.3.0``). That folder is never shipped, so an
installed package cannot read it; the number is therefore also written here, as the plain text
``__version__``, so that ``import GeoHawk._version`` works in any installation. The two copies are
compared by a test of the development repository (the "lockstep gate", spec section 4 G2), which also
checks that the version written in every package description (``pyproject.toml``) is the same number and
that every package asks for its GeoHawk neighbours at exactly that number (``geohawk-core==0.3.0``).
When a new release is made, ``dev_planning/VERSION`` and ``__version__`` are changed together; the gate is
red until both agree.

Usage::

    from GeoHawk._version import __version__
    print(__version__)                    # '0.3.0'

This module is deliberately NOT imported by ``GeoHawk/__init__.py``: that file must stay empty, because
``GeoHawk`` is a folder shared by all the packages (a "namespace package"), and no single package may put
code into it.

Standard library only, so that it can be read in any environment, including one without the numerical
libraries installed.
"""
import re
from pathlib import Path

#: The release number of this copy of GeoHawk, "major.minor.patch". User ruling 2026-10-26 13:55: 0.3.0 is
#: the first release of the split into separate packages (it replaces the earlier rulings 0.2.0 and 1.0.0);
#: the single package before the split was 0.1.0.
__version__ = "0.3.0"

#: Where the single source of the version lives inside the development repository (hub ruling
#: 2026-10-25, spec section 0). Relative to the repository folder.
VERSION_FILE = "dev_planning/VERSION"

# What the VERSION file must contain, byte for byte: three whole numbers "major.minor.patch" without
# leading zeros, then exactly one line end, nothing else. The rule is strict on purpose: a trailing space,
# a missing line end or a second line is refused instead of being cleaned up, so that what is written in
# the file is exactly what every package receives (a silently "repaired" number is a second source).
_RELEASE_LINE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\n\Z")


def version_of_tree(repo):
    """The version number written in ``dev_planning/VERSION`` of the repository folder ``repo``.

    Parameters
    ----------
    repo : str or pathlib.Path
        The top folder of a GeoHawk development repository (the folder that holds ``dev_planning/``).

    Returns
    -------
    str
        The number without its line end, e.g. ``'0.3.0'``.

    Raises
    ------
    FileNotFoundError
        The repository has no ``dev_planning/VERSION`` (an installed package never has one: the number
        of an installation is ``__version__``).
    ValueError
        The file is not exactly one line ``major.minor.patch`` followed by one line end (see
        ``_RELEASE_LINE`` above for why nothing is tolerated).
    """
    path = Path(repo) / VERSION_FILE
    raw = path.read_bytes()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not plain ASCII text: {raw[:40]!r}") from None
    if not _RELEASE_LINE.match(text):
        raise ValueError(f"{path}: expected exactly one line 'major.minor.patch' and one line end "
                         f"(e.g. b'0.3.0\\n'), got {raw[:40]!r}")
    return text[:-1]
