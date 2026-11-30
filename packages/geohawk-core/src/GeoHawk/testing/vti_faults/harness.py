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

"""The two injection mechanisms. See the package docstring for why both are needed."""
import importlib
import importlib.util
import inspect
import sys
import types
from contextlib import contextmanager

__all__ = ["inject_model_fault", "source_mutant", "MutationError"]


class MutationError(RuntimeError):
    """A fault could not be injected -- e.g. its anchor text no longer occurs in the source.

    This is NOT a test failure to be skipped past: it means the fault catalogue has drifted away
    from the code, so the gates it was supposed to exercise are no longer proven. Treat it the
    same way as a red gate."""


@contextmanager
def inject_model_fault(cls, name, replacement):
    """Temporarily replace an attribute (usually a property) on a material class.

    Used for faults that live in the MODEL rather than in the kernel: a wrong c12 sign, the wrong
    root of eq. (15), swapped Thomsen parameters. Restores the original on exit, including the
    case where the attribute was inherited rather than owned."""
    sentinel = object()
    original = cls.__dict__.get(name, sentinel)
    setattr(cls, name, replacement)
    try:
        yield
    finally:
        if original is sentinel:
            delattr(cls, name)
        else:
            setattr(cls, name, original)


def source_mutant(module, substitutions, name_suffix='_mutant'):
    """Compile a TEXT-PATCHED copy of ``module`` and return it as a NEW module object.

    ``substitutions`` is a list of ``(old, new)`` pairs. Each ``old`` must occur EXACTLY ONCE in
    the source: an anchor that matches twice would inject a different fault from the one the
    catalogue claims, and one that matches zero times would inject nothing while the test still
    reported a healthy gate. Both cases raise :class:`MutationError` rather than proceeding.

    The returned module is independent -- it is never inserted into ``sys.modules`` and the file
    on disk is untouched -- so a caller uses it by taking the functions it needs from it:

        from GeoHawk.simulations.elastic_iso import forward_utils as EU
        mut = source_mutant(EU, [(good, bad)])
        probe = ConstitutiveProbe(materials, workspace_fn=mut.build_elastic_cpml_workspace,
                                  eqs_fn=mut.elastic_forward_eqs)

    This deliberately avoids patching ``sys.modules``: a half-swapped module leaks into every
    later test in the session, and the failure then looks like a flaky gate somewhere else.
    """
    src = inspect.getsource(module)
    for old, new in substitutions:
        n = src.count(old)
        if n != 1:
            raise MutationError(
                f"the anchor for a source mutation of {module.__name__} occurs {n} times, "
                f"expected exactly 1. The fault catalogue has drifted from the code, so the "
                f"gates this fault was meant to exercise are NO LONGER PROVEN. Anchor:\n"
                f"  {old!r}")
        src = src.replace(old, new, 1)

    mod = types.ModuleType(module.__name__ + name_suffix)
    mod.__file__ = getattr(module, '__file__', '<mutant>')
    mod.__dict__['__name__'] = module.__name__ + name_suffix
    # Give the mutant the same package context so its relative imports resolve.
    mod.__dict__['__package__'] = getattr(module, '__package__', None)
    code = compile(src, mod.__file__ + name_suffix, 'exec')
    exec(code, mod.__dict__)
    return mod
