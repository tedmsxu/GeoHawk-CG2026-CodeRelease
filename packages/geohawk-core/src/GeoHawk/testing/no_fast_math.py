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

"""Compile a test's Devito operators WITHOUT -ffast-math (user ruling 2026-10-12, gate4 of the 3-D sync file).

WHY. -ffast-math lets the C compiler re-associate floating-point sums and products. The 3-D Born / gradient
transpose pair is an exact identity only up to the order of its round-off, and with re-association that round-off
reached 1e-13 on the eps column (reviewer, O165-A round 1: <= 3.6e-15 on both trees with fast-math off).

HOW, and why not the configuration or an environment variable. Devito does not compile with
``configuration['compiler']``: every Operator builds a fresh copy (``Compiler.__new_with__``) that re-adds the
default flags. So the flags are stripped in the constructor every copy goes through.

WHY A FRESH DIRECTORY PER SCOPE, AND WHY THE READ-BACK IS ON THE LOADED OBJECTS (O165-A review round 2, reproduced
by the reviewer). Devito names a compiled object by its code alone (``<jit dir>/<soname>``), while codepy's cache
key also holds the command line. Two flag sets sharing one directory therefore overwrite ONE .so file, and a later
cache hit for the clean flags loads whatever the last writer left: with r3's fixed 'no-fast-math' directory a
clean run read 5.4e-14 / 9.5e-14 (fast-math numbers) while every recorded flag set was clean. Hence:

- every scope compiles into a temporary directory of its own, created on entry, so nothing compiled outside the
  scope -- by any flags -- can be loaded inside it. On exit the directory is removed BEST EFFORT: on a network file
  system (NFS, e.g. octopus /work) a shared library the process still has loaded cannot be deleted -- the server keeps
  a `.nfs...` placeholder until the process exits -- so the directory may be left behind. That is harmless for the
  gate (the next scope creates a fresh directory of its own), and it is said, not hidden: a warning is issued and
  ``ScopeRecord.removed`` is False;
- the read-back covers what was LOADED: every object loaded inside the scope must have been compiled
  (``recompiled``) inside this same scope, and every Operator applied inside the scope must have been loaded
  inside it (an Operator compiled before the scope and re-applied inside would otherwise run silently).

The directory differs per process, so the scope refuses an MPI session (every rank must see one directory); the
refusal comes before anything is created or hooked.
"""
import contextlib
import shutil
import tempfile
import warnings
from pathlib import Path

#: GCC's fast-math and its parts, plus the other back-ends' spellings of it (so a run on another compiler goes red on
#: the flag assertion rather than passing silently).
FAST_MATH = ('-ffast-math', '-funsafe-math-optimizations', '-fassociative-math', '-Ofast',
             '-fast', '--use_fast_math', '-fp-model=fast', '-DHIP_FAST_MATH')


class ScopeRecord:
    """What happened inside one no-fast-math scope."""

    def __init__(self, root):
        self.root = Path(root)
        self.compiled = []        # (flags, soname, recompiled, built_in_scope) per jit_compile call
        self.loaded = []          # (soname, path) per shared object loaded
        self.preloaded = []       # names of Operators applied inside the scope but loaded before it
        self.removed = None       # after exit: was the scope's own directory removed? (best effort, see above)

    # list-like view of the flags, as in r3 (len(), truthiness, indexing in the gate's print)
    def __len__(self):
        return len(self.compiled)

    def __getitem__(self, i):
        return self.compiled[i][0]


@contextlib.contextmanager
def no_fast_math(strike=False, root=None):
    """Inside the block every Devito compiler is built without fast-math and compiles into this scope's own
    directory. Yields a :class:`ScopeRecord`; check it with :func:`assert_no_fast_math`.

    ``strike=True`` leaves fast-math in (the strike of the flag assertion). ``root`` is for the poisoning gate
    only: it replaces the fresh directory by a given one (shared between scopes, as in r3) and is not removed."""
    import devito.arch.compiler as DC
    from devito import Operator, configuration
    if configuration['mpi']:
        raise RuntimeError("no_fast_math() compiles into a per-process directory; it refuses an MPI session")
    fresh = root is None
    root = Path(tempfile.mkdtemp(prefix='gh-no-fast-math-')) if fresh else Path(root)
    rec = ScopeRecord(root)
    in_scope = set()
    loaded_ops = set()
    orig_init, orig_jit, orig_load, orig_apply = (DC.Compiler.__init__, DC.Compiler.jit_compile,
                                                  DC.Compiler.load, Operator.apply)

    def init(self, *a, **k):
        orig_init(self, *a, **k)
        if not strike:
            for flag in FAST_MATH:
                while flag in self.cflags:
                    self.cflags.remove(flag)
        jit, codepy = root.joinpath('jit'), root.joinpath('codepy')
        jit.mkdir(parents=True, exist_ok=True)
        codepy.mkdir(parents=True, exist_ok=True)
        self.get_jit_dir = lambda: jit
        self.get_codepy_dir = lambda: codepy
        in_scope.add(id(self))

    def jit_compile(self, soname, code):
        out = orig_jit(self, soname, code)
        rec.compiled.append((tuple(self.cflags), soname, bool(out[0]), id(self) in in_scope))
        return out

    def load(self, soname):
        rec.loaded.append((soname, str(self.get_jit_dir().joinpath(soname))))
        return orig_load(self, soname)

    def apply(self, **kwargs):
        if self._lib is not None and id(self) not in loaded_ops:
            rec.preloaded.append(self.name)
        out = orig_apply(self, **kwargs)
        loaded_ops.add(id(self))
        return out

    DC.Compiler.__init__, DC.Compiler.jit_compile, DC.Compiler.load, Operator.apply = init, jit_compile, load, apply
    try:
        yield rec
    finally:
        DC.Compiler.__init__, DC.Compiler.jit_compile, DC.Compiler.load, Operator.apply = (orig_init, orig_jit,
                                                                                           orig_load, orig_apply)
        if fresh:
            # best effort (see the module docstring): NFS keeps .nfs placeholders of still-loaded libraries. Every
            # error rmtree meets is collected (not ignored), so the warning names the real cause.
            errors = []
            shutil.rmtree(root, onerror=lambda func, path, exc: errors.append(f"{func.__name__}({path}): {exc[1]!r}"))
            rec.removed = not root.exists()
            if not rec.removed:
                why = "; ".join(errors[:3]) + (f" (+{len(errors) - 3} more)" if len(errors) > 3 else "") \
                    if errors else "no error was reported"
                warnings.warn(f"no_fast_math(): could not remove the scope directory {root} completely ({why}). "
                              f"On NFS, libraries this process still has loaded leave .nfs placeholders. The "
                              f"directory is left behind and is harmless -- every scope compiles into a fresh "
                              f"directory of its own")


def assert_no_fast_math(rec):
    """Everything that RAN inside the scope was compiled inside it, without fast-math.

    - at least one operator was JIT-compiled inside the scope;
    - no compilation carried a fast-math flag, and every one came from a compiler built inside the scope;
    - every shared object loaded inside the scope lies in the scope's directory AND was compiled (not fetched from
      a cache) inside this scope -- a cache hit could be an object another flag set wrote under the same name;
    - no Operator applied inside the scope had been loaded before it."""
    assert rec.compiled, "no operator was JIT-compiled inside the no-fast-math scope: the gate compiled nothing there"
    bad = [c[0] for c in rec.compiled if any(f in c[0] for f in FAST_MATH)]
    assert not bad, f"{len(bad)} of {len(rec.compiled)} compilations kept fast-math, e.g. {bad[0]}"
    outside = [c[1] for c in rec.compiled if not c[3]]
    assert not outside, f"{len(outside)} compilations came from a compiler built outside the scope, e.g. {outside[0]}"
    built_here = {c[1] for c in rec.compiled if c[2]}
    root = str(rec.root)
    foreign = [(s, p) for s, p in rec.loaded if s not in built_here or not p.startswith(root)]
    assert not foreign, (f"{len(foreign)} of {len(rec.loaded)} loaded objects were not compiled inside this scope "
                         f"(a cache hit may hold another flag set's object), e.g. {foreign[0]}")
    assert not rec.preloaded, (f"operators applied inside the scope but loaded before it: {rec.preloaded}; "
                               f"their code was compiled with whatever flags were in force then")
