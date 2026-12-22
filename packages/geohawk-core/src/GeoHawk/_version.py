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

"""All GeoHawk distributions share the same version number.

Install the core and the wave-equation packages from the same release.
An installed package exposes its version without requiring a development checkout.

Usage::

    from GeoHawk._version import __version__
    print(__version__)                    # '0.3.1'
"""

import re
from pathlib import Path

#: Release number shared by all distributions.
__version__ = "0.3.1"

#: Path relative to the root of a development checkout.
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
        The number without its line end, e.g. ``'0.3.1'``.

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
