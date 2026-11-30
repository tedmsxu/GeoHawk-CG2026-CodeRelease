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

"""How an engine class is put together from its capability modules.

Each engine lives in its own folder, ``GeoHawk/simulations/<engine>/``, with one file per
capability: ``forward.py`` (forward modelling, always there), and ``poststack_rtm.py``,
``adjoint.py``, ``born.py``, ``gradient.py``, ``wavefield_reconstruction.py``,
``jacobian_time.py``, ``jacobian_frequency.py`` for the imaging and inversion tools. A release
of GeoHawk made for a particular paper or user may ship only some of these files.

A capability that the user calls as a METHOD of the engine (for example
``engine.poststack_rtm(...)``) is written in its file as a small class (a "mixin") that holds
just those methods. The engine class in ``forward.py`` is declared as::

    class MaxwellDevito(*engine_capabilities('maxwell')):

and ``engine_capabilities`` returns the mixin of every capability file that is present, so the
engine has exactly the methods of the files that were shipped. The methods behave exactly as
if they were written inside the engine class.

When a file was deliberately left out of a release, the release also contains
``<engine>/_omitted.py`` with a dictionary ``OMITTED = {method name: capability label}``
(written by the export tool). Calling such a method then raises :class:`NotIncludedError`
with a message that says what is missing, instead of Python's generic "has no attribute".
A misspelled method name still gives the ordinary ``AttributeError``. In the full library
``_omitted.py`` does not exist and nothing is omitted.
"""
import importlib

__all__ = ['NotIncludedError', 'CAPABILITY_MODULES', 'engine_capabilities', 'OmittedCapabilityHook']

#: The capability files that add METHODS to the engine class, in the order their mixins are
#: added. (Born modelling, the gradient and the two Jacobians are plain functions and classes
#: that take an engine; their files are imported by whoever calls them, never here, so that
#: importing an engine does not import the inversion tools.) No two mixins define the same
#: method, so the order does not change which method answers; it is fixed only so that the
#: class is the same on every machine.
CAPABILITY_MODULES = ('poststack_rtm', 'adjoint', 'wavefield_reconstruction')


class NotIncludedError(AttributeError):
    """A capability that exists in GeoHawk but was left out of this release.

    It is an ``AttributeError`` (the method is really absent), so ``hasattr(engine, name)``
    answers False, but the message names the missing capability.
    """


def _package_of(engine):
    return f'GeoHawk.simulations.{engine}'


def _omitted(package):
    """The ``OMITTED`` table of an engine package, or {} when the package ships everything."""
    name = package + '._omitted'
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        return {}
    return dict(getattr(mod, 'OMITTED', {}))


class OmittedCapabilityHook:
    """Last base of every engine class: turns a call to a left-out capability into a clear error.

    Python calls ``__getattr__`` only when normal attribute lookup has already failed, so this
    hook never changes what an existing method or attribute returns.
    """

    #: the engine package whose ``_omitted.py`` is read; set by :func:`engine_capabilities`
    _engine_package = None

    def __getattr__(self, name):
        table = _omitted(self._engine_package) if self._engine_package else {}
        if name in table:
            raise NotIncludedError(f"{name!r} ({table[name]}) is not included in this release of GeoHawk.")
        # Python also lands here when a PROPERTY of the engine raises AttributeError inside itself
        # (for example a property that reads ``self.pde_type`` on a half-built engine). The name then
        # exists on the class, and the useful message is the one from inside the property. Evaluate
        # the property again without this hook, so that its own error reaches the caller unchanged,
        # exactly as it does for a class without a __getattr__ (reviewer item R2, 2026-10-14).
        for klass in type(self).__mro__:
            if name in vars(klass):
                return object.__getattribute__(self, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}", name=name, obj=self)


def engine_capabilities(engine):
    """The base classes of an engine class: one mixin per capability file present, then the hook.

    ``engine`` is the folder name under ``GeoHawk/simulations`` (e.g. ``'maxwell'``). A
    capability file that is absent is skipped; any other import error is raised as it is,
    because a file that is present but broken must not silently disappear from the engine.
    """
    pkg = _package_of(engine)
    bases = []
    for cap in CAPABILITY_MODULES:
        name = f'{pkg}.{cap}'
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise
            continue
        mixin = getattr(mod, 'MIXIN', None)
        if mixin is not None:
            bases.append(mixin)
    if pkg not in _HOOKS:
        _HOOKS[pkg] = type('OmittedCapabilityHook', (OmittedCapabilityHook,),
                           {'_engine_package': pkg, '__module__': __name__,
                            '__doc__': f'The omitted-capability hook of {pkg}.'})
    return tuple(bases) + (_HOOKS[pkg],)


#: one hook class per engine package, made once
_HOOKS = {}
