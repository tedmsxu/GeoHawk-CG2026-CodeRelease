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

"""Cross-engine ("conformance") tests: one test case per engine, skipped when that engine is absent.

Many GeoHawk tests check that ALL engines obey one rule -- the absorbing boundary is placed the same
way, a station between two grid nodes is sampled the same way, the adjoint of every engine passes
the dot-product test, and so on. Such a test lists its engines as pytest parameters, one test case
per engine (``test_x[acoustic]``, ``test_x[maxwell]``, ...).

When GeoHawk is installed in parts, some engines are absent. The helpers here attach to every test
case the engines it needs (read from the engine registry,
:mod:`GeoHawk.simulations.common.engine_registry`):

  * the marker ``conformance_engine(<engine>, ...)`` names them, so a test run can count, for each
    engine, how many test cases it has;
  * when one of them is not installed, the case is SKIPPED with a reason that starts with
    :data:`SKIP_PREFIX` -- it is never silently dropped and never fails for that reason.

The test ids do not change: a case keeps the values (and the explicit id, if it had one) it was
written with; only marks are added. In the full library every engine is installed, so nothing is
skipped, and a gate (``tests/GeoHawk/simulations/test_conformance_registry.py``) checks exactly that:
"all seven engines present and no conformance case skipped".
"""
import pytest

from GeoHawk.simulations.common import engine_registry

__all__ = ['MARKER', 'SKIP_PREFIX', 'engine_marks', 'conformance_params', 'requires_engines', 'lazy_engine_module',
           'engine_module_or_skip']

#: Name of the marker that records which engines a test case needs.
MARKER = 'conformance_engine'
#: Start of the skip reason of a case whose engine is missing (what the gate counts).
SKIP_PREFIX = 'conformance: engine not installed:'

_ParameterSet = type(pytest.param(None))


def _as_engines(engines):
    out = (engines,) if isinstance(engines, str) else tuple(engines)
    if not out:
        raise ValueError('a conformance case must name at least one engine')
    for e in out:
        engine_registry.engine_package(e)          # unknown name -> ValueError at collection
    return out


def engine_marks(engines, module=None):
    """The marks for a test case that needs `engines` (one name or several).

    Always the ``conformance_engine`` marker; in addition a skip mark when one of the engines (or,
    with `module`, that module of every engine named) is not installed. Use it as
    ``pytest.param(..., marks=engine_marks('maxwell'))`` or ``@pytest.mark.<...>`` on a test that
    is not parametrised."""
    names = _as_engines(engines)
    marks = [getattr(pytest.mark, MARKER)(*names)]
    missing = [e if module is None else f'{e}.{module}' for e in names
               if not engine_registry.is_installed(e, module)]
    if missing:
        marks.append(pytest.mark.skip(reason=f'{SKIP_PREFIX} {", ".join(missing)}'))
    return marks


def conformance_params(cases, engines, nargs=1, module=None):
    """`cases` as a list of ``pytest.param`` objects with the engine marks added (ids unchanged).

    `cases` is what the test used to hand to ``pytest.mark.parametrize``: plain values, or, when the
    test parametrises `nargs` > 1 argument names at once (``"engine,pde"``), tuples of `nargs` values;
    ``pytest.param`` objects that already carry an id or marks are kept as they are, marks added.
    `engines` says which engines each case needs: a dictionary or a function, looked up with the
    case's value -- for several argument names, with the first one -- giving one engine name or a
    tuple of names. `module` (optional): the engine module every case needs, e.g. ``'jacobian_time'``
    for a test of the time-domain Jacobians, which come with the engine's inversion part."""
    out = []
    for c in cases:
        if isinstance(c, _ParameterSet):
            values, marks, pid = tuple(c.values), list(c.marks), c.id
        else:
            values, marks, pid = ((c,) if nargs == 1 else tuple(c)), [], None
        if len(values) != nargs:
            raise ValueError(f'case {c!r} has {len(values)} values, the test parametrises {nargs}')
        key = values[0]
        need = engines(key) if callable(engines) else engines[key]
        out.append(pytest.param(*values, marks=marks + engine_marks(need, module), id=pid))
    return out


def requires_engines(engines, module=None):
    """Decorator for a test function that is not parametrised over engines but needs `engines`:
    adds the same marks as :func:`engine_marks` (the ``conformance_engine`` marker, and a skip when one
    of them is not installed)."""
    marks = engine_marks(engines, module)

    def decorate(fn):
        for m in reversed(marks):
            fn = m(fn)
        return fn
    return decorate


class _LazyEngineModule:
    """An engine module that is imported the first time one of its names is used (see lazy_engine_module)."""

    def __init__(self, engine, module):
        engine_registry.engine_package(engine)                  # unknown name -> ValueError at once
        object.__setattr__(self, '_where', (engine, module))

    def __getattr__(self, name):
        engine, module = object.__getattribute__(self, '_where')
        return getattr(engine_registry.engine_module(engine, module), name)

    def __setattr__(self, name, value):
        raise AttributeError('a lazy engine module handle is read-only: patch the module itself '
                             f'(engine_module{object.__getattribute__(self, "_where")!r})')

    def __repr__(self):
        engine, module = object.__getattribute__(self, '_where')
        return f'<lazy engine module GeoHawk.simulations.{engine}.{module}>'


def lazy_engine_module(engine, module):
    """A handle on one engine module that imports it only when a name of it is first used.

    A cross-engine test file used to write ``import GeoHawk.simulations.maxwell.forward as MX`` at the top;
    in an installation without Maxwell that line fails while pytest COLLECTS the file, so even the
    acoustic cases never run. ``MX = lazy_engine_module('maxwell', 'forward')`` is used the same way
    (``MX.MaxwellDevito(...)``), but the import happens inside the Maxwell cases -- which are skipped by
    name when Maxwell is absent (toolbox P1-e2). Each attribute read asks the engine registry, which returns
    the module Python already imported, so the objects are the very same as with a plain import."""
    return _LazyEngineModule(engine, module)


def engine_module_or_skip(engine, module):
    """``GeoHawk.simulations.<engine>.<module>`` read through the engine registry, or a SKIP of the calling test.

    For a test that needs one module of ANOTHER installable part only inside some of its cases -- for example
    an acoustic_vd test that compares against the acoustic engine. Writing
    ``pytest.importorskip('GeoHawk.simulations.acoustic.forward')`` there would hide that need from the static
    placement of test files, so the test could ship to an installation without the acoustic part and skip there
    without anyone counting it (architect record R0_PLACEMENT section 42.2). This call is the allowed form
    instead: the registry is asked (``is_installed``), and when the module is absent the case is skipped with a
    reason that starts with :data:`SKIP_PREFIX` and names ``<engine>.<module>``, so a test run can count such
    skips by their reason. When the module is present it is returned, the very same module object a plain
    import gives."""
    if not engine_registry.is_installed(engine, module):
        pytest.skip(f'{SKIP_PREFIX} {engine}.{module}')
    return engine_registry.engine_module(engine, module)
