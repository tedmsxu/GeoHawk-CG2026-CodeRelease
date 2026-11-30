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

"""Which wave engines are installed: the engine registry.

GeoHawk solves seven wave equations, each in its own folder under ``GeoHawk/simulations/`` (an
"engine"): ``acoustic`` (constant-density sound waves, pressure only), ``acoustic_vd`` (sound
waves when the density varies), ``elastic_iso`` (P and S waves in an isotropic solid),
``elastic_vti`` and ``elastic_tti`` (the same in a layered, anisotropic solid whose symmetry axis is
vertical or tilted), ``maxwell`` (radar waves: the full electric and magnetic fields) and
``telegrapher`` (radar waves in the scalar, damped "telegrapher" approximation).

GeoHawk is going to be installed in parts: a student who only needs ground-penetrating radar can
install the core of the library and the Maxwell engine, and nothing else. Code that works with
EVERY engine -- above all the cross-engine tests, which check that all seven engines obey the same
rules -- must then ask which engines are actually there, instead of importing all seven and
crashing on the first one that is missing. This module answers that question.

How it finds out. Python can tell whether a module could be imported without importing it: it
looks for the module's file on disk (``importlib.util.find_spec``). An engine is installed when its
folder ``GeoHawk/simulations/<engine>/`` can be found that way. One engine module (for example the
Maxwell time-domain Jacobian, ``GeoHawk.simulations.maxwell.jacobian_time``) can be loaded with
:func:`engine_module`; if it is not installed, the call raises :class:`EngineNotInstalled` with a
message that names the missing part, and the cross-engine tests turn that into a "skipped".

The list of engine NAMES is written below (:data:`ENGINES`): the registry knows the seven names
and checks which of them are present. (Later, once each engine is its own installable package,
the packages may announce themselves instead; the questions this module answers stay the same.)
"""
import importlib
import importlib.util

__all__ = ['ENGINES', 'DISTRIBUTIONS', 'REQUIRES', 'DEFINING_MODULE', 'EngineNotInstalled', 'engine_package', 'is_installed',
           'installed_engines', 'missing_engines', 'engine_module']

#: The seven engines, by the name of their folder under GeoHawk/simulations/.
ENGINES = ('acoustic', 'acoustic_vd', 'elastic_iso', 'elastic_vti', 'elastic_tti', 'maxwell', 'telegrapher')

#: The installable part ("distribution") that brings each engine's forward modelling, by the names
#: the user chose for them (2026-10-23). The inversion tools of an engine (Born modelling, gradients,
#: Jacobians) come in a second part, ``<distribution>-inversion``.
DISTRIBUTIONS = {
    'acoustic': 'geohawk-acoustic',
    'acoustic_vd': 'geohawk-acoustic-vd',
    'elastic_iso': 'geohawk-elastic',
    'elastic_vti': 'geohawk-elastic-vti',
    'elastic_tti': 'geohawk-elastic-tti',
    'maxwell': 'geohawk-maxwell',
    'telegrapher': 'geohawk-telegrapher',
}

#: Engines that are built on other engines and cannot work without them: the anisotropic elastic engines
#: reuse the isotropic elastic engine's machinery (VTI) and both (TTI). An engine counts as installed only
#: when the engines it requires are installed too (an installation cannot hold VTI without elastic).
REQUIRES = {
    'elastic_vti': ('elastic_iso',),
    'elastic_tti': ('elastic_iso', 'elastic_vti'),
}

#: The module whose presence makes an engine "installed": its forward modelling, which every engine has
#: and which its own distribution ships (the engine class lives there).
DEFINING_MODULE = 'forward'


class EngineNotInstalled(ModuleNotFoundError):
    """An engine, or one module of an engine, is not installed in this copy of GeoHawk.

    It is a ``ModuleNotFoundError`` (the module really cannot be imported), so code that already
    handles a missing module keeps working; the message says which engine part is missing.
    """


def _check_name(engine):
    if engine not in ENGINES:
        raise ValueError(f'unknown engine {engine!r}: the engines are {", ".join(ENGINES)}')


def engine_package(engine):
    """The Python package of an engine: ``'maxwell'`` -> ``'GeoHawk.simulations.maxwell'``."""
    _check_name(engine)
    return f'GeoHawk.simulations.{engine}'


def _find_spec(name):
    """Where module `name` would be loaded from, or None when it is not installed.

    A thin wrapper around ``importlib.util.find_spec`` (kept separate so that a test can pretend an
    engine is missing). Looking for ``GeoHawk.simulations.maxwell.born`` needs the engine package
    ``GeoHawk.simulations.maxwell`` itself; if that is missing, the answer is None as well. If a present
    package fails while it is imported, its error is raised, not turned into None."""
    try:
        return importlib.util.find_spec(name)
    except ModuleNotFoundError as e:
        # Only "the module we asked about, or a package above it, is not there" means "not installed".
        # Any other missing module was imported by an engine file that IS present (for example an
        # engine's __init__.py importing a module that does not exist): that file is broken, and the
        # error must reach the user unchanged (P1-e r2, reviewer M1).
        parts = name.split('.')
        if e.name in {'.'.join(parts[:k]) for k in range(1, len(parts) + 1)}:
            return None
        raise


def is_installed(engine, module=None):
    """True when the engine (or, with `module`, that one module of the engine) can be imported.

    ``is_installed('maxwell')`` asks for the Maxwell engine's forward-modelling module
    (:data:`DEFINING_MODULE`, ``forward.py``; and, for an engine listed in :data:`REQUIRES`, for
    the engines it is built on). A folder alone is not an engine: a partial copy of GeoHawk can hold
    an engine folder with only a README or with a few files another part needed, and Python then
    finds the folder as a "namespace package" although the engine cannot run (P1-e r3, reviewer R1).
    ``is_installed('maxwell', 'jacobian_time')`` asks in addition for that one file (an inversion
    module comes with the engine's inversion part, which may be installed separately). An unknown
    engine name is an error, not False: a typing mistake must not look like a missing engine."""
    pkg = engine_package(engine)
    if module is not None and not (isinstance(module, str) and module and all(p.isidentifier() for p in module.split('.'))):
        raise ValueError(f'not a module name: {module!r}')
    if _find_spec(pkg) is None or _find_spec(f'{pkg}.{DEFINING_MODULE}') is None \
            or not all(is_installed(r) for r in REQUIRES.get(engine, ())):
        return False
    return module is None or _find_spec(f'{pkg}.{module}') is not None


def installed_engines():
    """The engines that are installed, in the order of :data:`ENGINES`."""
    return tuple(e for e in ENGINES if is_installed(e))


def missing_engines():
    """The engines that are not installed, in the order of :data:`ENGINES` (empty in the full library)."""
    return tuple(e for e in ENGINES if not is_installed(e))


def engine_module(engine, module):
    """Import and return one module of an engine, e.g. ``engine_module('maxwell', 'forward')``.

    This is the same module object that ``import GeoHawk.simulations.maxwell.forward`` gives. When
    the engine or that module is not installed, :class:`EngineNotInstalled` is raised, naming the
    part to install; any other error while importing a module that IS present is raised unchanged
    (a present but broken file must never look like a missing one)."""
    pkg = engine_package(engine)
    name = f'{pkg}.{module}'
    if not is_installed(engine, module):
        dist = DISTRIBUTIONS[engine]
        part = dist if not is_installed(engine) else f'{dist} or {dist}-inversion, whichever holds {module}'
        raise EngineNotInstalled(f'{name} is not installed (install {part})', name=name)
    return importlib.import_module(name)
