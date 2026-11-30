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

"""GeoHawk's pytest plugin: the session setup every GeoHawk test session needs, in one installed module.

WHY A PLUGIN (toolbox plan section 7, addendum A(ii) and the architect's rehearsal-1 rulings, P2-prep-4). This
code was tests/conftest.py and tests/GeoHawk/simulations/conftest.py. A conftest.py only acts on the tests
below its own folder, and once GeoHawk is split into distributions each one ships its tests in its own
folder (packages/<dist>/tests/...), below neither of those two files. So the logic moved here, into
GeoHawk.testing (installed with the library), and a conftest that needs it holds one line:

    pytest_plugins = ['GeoHawk.testing.pytest_plugin']

pytest registers a plugin named this way once, however many conftests name it, so no hook runs twice and the
command-line option --scope-base is added once. (P2/P3 may replace the line by a pytest11 entry point.)

WHERE THE SIMULATION TESTS ARE. The mother repository's conftest supplies the simulation folders and
its private tier machinery through setup(). This installed plugin never searches for private planning
or scheduler files. A release can load it without any mother repository on disk; until setup supplies
simulation folders, its conservative backend selection is CPU and no mother-only tier policy applies.

What the plugin does is unchanged from the two conftest files; their explanation follows.

"Session-wide setup. The one thing that matters here: PyTorch and devito-on-GPU cannot coexist.

Torch's bundled libgomp has no offload support, and once it is loaded an nvc-compiled devito kernel
binds to it and the process dies with `libgomp: no device found` -- a hard abort, no traceback.
Importing torch is enough. On the data side torch is unavoidable (GeoHawk.data_processing.agc IS a torch
module), so the two families of tests must not share a process:

    pytest tests/GeoHawk/simulations     -> devito, on the GPU        (the solver regression)
    pytest tests/                           -> everything, on the CPU    (safe; devito falls back)
    ./run_tests.sh                          -> both, in separate processes (GPU for the solvers)

The rule below is deliberately conservative: the GPU is selected only when every path the session
was pointed at lives under the simulations directory. Anything else -- including a bare
`pytest tests/` -- runs devito on the CPU rather than risking the abort.

WHY THE BACKEND IS CHOSEN AT MODULE IMPORT AND NOT IN ``pytest_configure`` (fixed 2026-08-12)
---------------------------------------------------------------------------------------------
Devito freezes its configuration when it is IMPORTED; ``DEVITO_LANGUAGE`` and friends have no
effect after that. The selection therefore has to happen before anything can import devito.

``pytest_configure`` is too late. pytest loads the conftest files along the paths named on the
command line as INITIAL conftests, during argument parsing -- before ``pytest_configure`` runs --
and ``tests/GeoHawk/simulations/conftest.py`` imported ``GeoHawk.testing.tinycase`` at its top (until toolbox
P1-e2; it now imports it inside the ``tiny`` fixture), which imports an engine at module level, which imports
devito. So the environment was being set after devito had already read it, and any conftest or plugin may
import devito that early again.

The symptom was not an error. Every simulations run since then reported ``devito backend: openacc
(GPU 1)`` in its header and executed OpenMP on the CPU: the header printed the environment
variable rather than what devito had actually configured. Measured on the running suite: the JIT
sources it had loaded carried 26 ``#pragma omp`` and zero ``#pragma acc``, the process had no CUDA
library mapped, and the card sat at 0%.

Two changes keep it honest:

* the selection runs HERE, at import of the top-level conftest -- which pytest loads before the
  deeper ones, so it precedes any engine import;
* ``pytest_report_header`` reports ``devito.configuration``, i.e. what devito is really doing, and
  ``pytest_configure`` ABORTS if the environment asked for the GPU and devito disagrees. A run
  that silently degrades to the CPU while claiming the GPU is worse than one that fails.
"""

import sys
from pathlib import Path

import pytest

from GeoHawk.testing import devito_env as _devito_env
from GeoHawk.testing import three_d_guard as _three_d_guard

#: The simulation test folders (absolute) and the tier machinery (tests/_tiers.py) of this session, given by
#: setup(). Empty / None until then: no folder is a simulation folder, no tier is applied.
_SIM_DIRS = ()
_TIERS = None


def _cap_export_worker_threads():
    """The existing export-only THREAD_CAP, before numerical imports; explicit env wins."""
    import os
    workers = int(os.environ.get('PYTEST_XDIST_WORKER_COUNT') or 0)
    if workers > 1:
        try:
            cores = len(os.sched_getaffinity(0))
        except AttributeError:
            cores = os.cpu_count() or 1
        share = os.environ.get('OMP_NUM_THREADS') or str(max(1, cores // workers))
        for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ.setdefault(var, share)


def setup(sim_dirs, tiers=None):
    """Remember the simulation test folders and the tier machinery, and choose the devito backend.

    Call it from the conftest that loads this plugin, at that conftest's import: the backend must be set
    before devito is imported (see the module docstring). Returns the backend ('openacc' or 'openmp')."""
    global _SIM_DIRS, _TIERS, _WANT_GPU, _BACKEND
    requested_dirs = tuple(Path(d).resolve() for d in sim_dirs)
    if _BACKEND is not None:
        if requested_dirs == _SIM_DIRS and tiers is _TIERS:
            return _BACKEND
        raise pytest.UsageError('GeoHawk mother setup must precede public plugin registration; '
                                'backend policy is already initialized')
    if 'devito' in sys.modules:
        raise pytest.UsageError('GeoHawk setup must run before Devito is imported')
    _SIM_DIRS = requested_dirs
    _TIERS = tiers
    _WANT_GPU = _devito_only_argv(sys.argv)
    # The old mother conftest had no export thread cap. Preserve that boundary via the
    # existing private-policy injection, rather than guessing from a host filesystem.
    if tiers is None:
        _cap_export_worker_threads()
    _BACKEND = _devito_env.configure(want_gpu=_WANT_GPU)
    return _BACKEND


def _in_sim_dir(item):
    """Is this collected test a simulation test?

    In the mother repository (the tier plugin `_TIERS` is given) the answer is the tier plugin's, which asks
    tests/_layout.py: below a simulation test folder and not in the non-simulation table. It is the same answer
    `_devito_only_argv` below uses to choose the GPU backend (classification audit B-9, 2026-10-25: this
    function used to compare against the folders alone and disagreed on 45 files of the split rehearsal tree).
    Without the tier plugin (an exported release), the folders given to setup() decide, as before."""
    try:
        p = Path(str(item.path)).resolve()
    except Exception:
        return False
    if _TIERS is not None:
        try:
            return bool(_TIERS._in_sim_dir(item))
        except Exception:
            return False
    return any(p == d or d in p.parents for d in _SIM_DIRS)


def _devito_only_argv(argv):
    """True iff every path named on the command line is inside a simulation test folder.

    Works off ``sys.argv`` rather than pytest's parsed ``config.args`` because it must run before
    pytest exists. An argument counts as a path only if it EXISTS on disk, which is what keeps an
    option value (``-k``'s expression, ``-p``'s plugin name) from being mistaken for one; a session
    with no path argument at all falls back to the CPU, as it always did.
    """
    paths, ignored = [], []
    args = iter(argv[1:])
    for a in args:
        if a == '--ignore':
            value = next(args, None)
            if value is None:
                return False
            ignored.append(Path(value).resolve())
            continue
        if a.startswith('--ignore='):
            ignored.append(Path(a.split('=', 1)[1]).resolve())
            continue
        if a.startswith('-'):
            continue
        p = Path(a.split("::")[0])
        try:
            if p.exists():
                paths.append(p.resolve())
        except OSError:
            return False
    if _TIERS is not None:
        return _TIERS._simulation_paths_only(paths, ignored=ignored)
    return bool(paths) and all(any(p == d or d in p.parents for d in _SIM_DIRS) for p in paths)


#: Set by setup(), which the conftest that loads this plugin calls at its own import -- before any engine, and
#: therefore before devito, can be imported.
_WANT_GPU = False
_BACKEND = None

#: Filled in by pytest_load_initial_conftests when it turns a run parallel; reported in the header.
_AUTO_PARALLEL = None

AUTO_N = 6                  # measured optimum on this machine; 12 was no better (see below)


def _auto_parallel_args(args):
    """Return the xdist flags to ADD to this invocation, or None to leave it serial.

    THE RULE: a whole DIRECTORY run is a regression and goes parallel; naming a file or a single
    test is development and stays serial. The two want opposite defaults and `addopts` cannot
    tell them apart, which is why this is a hook and not a config line:

        pytest tests/GeoHawk/simulations                -> ~19 min, parallel
        pytest .../test_vti_accuracy.py::test_g4_3 --pdb   -> serial, debuggable

    Measured 2026-08-15: serial ~70 min, `-n 6 --dist loadgroup` 18.9 min, `-n 12` 19.6 min (no
    better -- one card saturates), and both GPUs via run_simulations_parallel.sh 10.1 min. All
    configurations produced byte-for-byte the same 347 outcomes.

    `--dist loadgroup`, never `loadfile`: loadfile pins a file to one worker and
    test_vti_accuracy.py alone is a ~25 min serial chain, so the wall clock becomes that one file
    and MORE workers make it SLOWER (measured: -n 12 was 28% worse than -n 6 under loadfile).

    IT NEVER FIRES SILENTLY. The header says it happened and how to turn it off. This project has
    already paid once for a test session that did something other than what it claimed -- the
    backend selector that printed "GPU" while running on the CPU -- and the lesson was not about
    backends, it was that an automatic choice must announce itself.

    Escape hatches, all of which mean "the user is doing something deliberate": an explicit -n
    (including `-n 0`), --pdb or -x (debugging), --collect-only, or GEOHAWK_NO_AUTO_XDIST=1.
    """
    import os
    if os.environ.get('PYTEST_XDIST_WORKER') or os.environ.get('GEOHAWK_NO_AUTO_XDIST'):
        return None
    try:
        import xdist                                     # noqa: F401
    except ImportError:
        return None                                      # declared in the dev extra; not fatal
    dirs = [a for a in args
            if not a.startswith('-') and '::' not in a and Path(a).is_dir()]
    if not dirs:
        return None
    return ['-n', str(AUTO_N), '--dist', 'loadgroup']


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """Turn a whole-directory run parallel, by setting the options xdist is about to read.

    WHERE THIS HAS TO LIVE, and why the obvious place does not work. The first attempt appended
    `-n 6 --dist loadgroup` to `args` from `pytest_load_initial_conftests` -- and nothing
    happened, because that hook is what LOADS the conftests: by the time a conftest can implement
    it, it has already run. The flags were added to a list nobody read again.

    The order that does work, read off xdist's own plugin rather than guessed:

        1. initial conftests are loaded          <- this module is imported, its hooks registered
        2. `pytest_cmdline_main` hooks run       <- xdist turns `numprocesses` into `tx`
        3. `pytest_configure` hooks run          <- xdist builds the distributed session from `tx`

    So step 2 is the last moment that matters, and conftest hooks are called BEFORE xdist's there
    (plugins are invoked in reverse registration order, and a conftest registers after an entry
    point). Setting the options here is therefore both early enough and late enough.
    `pytest_cmdline_main` is a firstresult hook, so this MUST return None or the session dies.

    The escape hatches are read off the parsed config, not off raw argv: `-n`/`--dist` already
    given (including `-n 0`), --pdb, -x, or --collect-only. Each means the caller is doing
    something deliberate, and xdist itself already forces serial under --pdb.
    """
    global _AUTO_PARALLEL
    opt = config.option
    if getattr(opt, 'numprocesses', None) is not None or getattr(opt, 'dist', 'no') != 'no':
        return None                                      # the caller already chose
    if (config.getoption('usepdb', False) or config.getoption('exitfirst', False)
            or config.getoption('collectonly', False)):
        return None
    extra = _auto_parallel_args(list(config.args))
    if extra:
        opt.numprocesses = AUTO_N
        opt.dist = 'loadgroup'
        _AUTO_PARALLEL = " ".join(extra)
    return None


def _actual_backend():
    """What devito ACTUALLY configured, or None if devito was never imported."""
    devito = sys.modules.get('devito')
    if devito is None:
        return None
    return str(devito.configuration['language'])


def pytest_configure(config):
    """Fail loudly if the environment asked for the GPU and devito did not comply.

    This can only happen if something imported devito before this file was imported -- a plugin, a
    `-p` module, or a conftest above this one. That is precisely the failure this file exists to
    prevent, and it is invisible in the results: the run is simply slow and correct."""
    # The three-active-axes marker (GeoHawk/testing/three_d_guard.py). Since 2026-10-02 (user ruling, O100)
    # it is a LABEL only: it selects the checks that advance a wavefield along three axes
    # (`-m three_active_axes`) and nothing skips, refuses or records them. The run-time guard
    # that refused such marches on this workstation (O66, 2026-09-04 .. 2026-10-02) is gone.
    config.addinivalue_line(
        "markers", f"{_three_d_guard.MARK_NAME}: advances a wavefield along three active axes "
                   f"(label only since 2026-10-02; runs wherever the suite runs)")
    # `always` (tests/_tiers.py, spec T1_SCOPE_SELECT P4b): registered here and not in pyproject.toml
    # because pyproject.toml is outside that package's file ownership. Selection only, like the tiers.
    config.addinivalue_line(
        "markers", "always: a tier1 test the T1 scope selection never leaves out (structural gate, "
                   "bitwise baseline or refusal gate; tests/_tiers.py, table tests/tiers.tsv).")
    # `conformance_engine` (toolbox P1-e): the engines a cross-engine test case needs, attached by
    # GeoHawk.testing.conformance from the engine registry; such a case is skipped when one is absent.
    config.addinivalue_line(
        "markers", "conformance_engine(*engines): the engines this cross-engine test case needs "
                   "(GeoHawk.testing.conformance); skipped by name when one of them is not installed.")
    actual = _actual_backend()
    if _BACKEND == 'openacc' and actual not in (None, 'openacc'):
        raise SystemExit(
            f"devito was already imported before the backend was selected, so DEVITO_LANGUAGE="
            f"{_BACKEND!r} was ignored and devito is running {actual!r} on the CPU. The run would "
            f"be correct but silently ~2x slower than the header claims. Find what imports devito "
            f"ahead of tests/conftest.py.")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Give every simulations test its regression tier (tests/_tiers.py) BEFORE `-m` deselects.

    tryfirst because the `-m` selection is itself a collection_modifyitems hook: a tier marker added
    after it would select nothing. A simulations test with no tier is a collection error."""
    if _TIERS is not None:
        _TIERS.apply(config, items)


def pytest_addoption(parser):
    """--scope-base <sha>: run only the T1 tests a change since <sha> can affect (tests/_tiers.py).

    Spec T1_SCOPE_SELECT v1.1. Without it (and without GEOHAWK_T1_SCOPE_BASE) nothing is
    deselected and a run collects exactly what it collected before the option existed."""
    if _BACKEND is None:
        setup(sim_dirs=())
    parser.addoption('--scope-base', action='store', default=None, metavar='SHA', dest='scope_base',
                     help="T1 scope selection: deselect the simulations tests that the change between "
                          "SHA and the working tree cannot affect (tests/_tiers.py; env "
                          "GEOHAWK_T1_SCOPE_BASE; GEOHAWK_T1_SCOPE=full forces the whole selection).")


@pytest.hookimpl(trylast=True, specname='pytest_collection_modifyitems')
def pytest_collection_modifyitems_t1_scope(config, items):
    """T1 scope selection, AFTER `-m tier1` has deselected the other tiers.

    WHY trylast and not the tier hook above: the tier markers must exist BEFORE `-m` reads them
    (tryfirst), while the scope selection must see what `-m` left, so that its "selected N of
    the T1 ids" counts T1 ids and not the whole suite. Same hook, the other end of the queue
    (`specname` lets one file implement one hook twice; two functions with the hook's own name
    would silently keep only the second, and pytest only looks at functions whose name starts
    with `pytest_`, hence the long name)."""
    if _TIERS is not None:
        _TIERS.apply_scope(config, items)


def pytest_terminal_summary(terminalreporter, config):
    """Print the scope decision at the end of a serial run (xdist workers write it to a file)."""
    d = getattr(config, '_t1_scope_decision', None)
    if d is not None:
        terminalreporter.write_line(d.text())


def _parallel_hint(config):
    """Say -- every run, in the header -- which road this session is on.

    Two cases, and the FIRST is the one that matters: when the conftest turned a run parallel by
    itself, it must say so. An automatic choice that stays quiet is how this project once ran the
    whole suite on the CPU for weeks while its header said GPU. The second case is the mirror: a
    serial run that could have been parallel is told what it is paying, at the only moment that
    is actionable.
    """
    if _AUTO_PARALLEL:
        return (f"AUTO-PARALLEL: added `{_AUTO_PARALLEL}` (whole-directory run). "
                f"~19 min instead of ~70; same 347 outcomes, measured. "
                f"Disable with `-n 0`, --pdb, -x, or GEOHAWK_NO_AUTO_XDIST=1.")
    if not _WANT_GPU:                      # not the simulations suite; the numbers don't apply
        return None
    try:
        import xdist                       # noqa: F401
    except ImportError:
        return None
    if config.getoption('numprocesses', None):
        return None                        # already parallel, and not by us
    return ("NOTE: SERIAL run (~70 min for the full suite). `-n 6 --dist loadgroup` does the same "
            "347 outcomes in ~19 min, ./run_simulations_parallel.sh in ~10 min on both GPUs. "
            "Serial is still the single-device baseline -- just know which one you are running.")


def pytest_report_header(config):
    """Report what devito configured, never what the environment asked for."""
    import os
    actual = _actual_backend()
    if actual is None:
        head = f"devito backend: {_BACKEND} requested (devito not imported yet)"
    elif actual == 'openacc':
        head = (f"devito backend: openacc (GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '?')}), "
                f"platform {sys.modules['devito'].configuration['platform']}")
    else:
        head = (f"devito backend: {actual} on the CPU"
                + ("" if _WANT_GPU else " (a torch-importing test is in this session)"))
    hint = _parallel_hint(config)
    return [head, hint] if hint else head


@pytest.fixture(scope="session", autouse=True)
def _card_identity(request):
    """Verify IN-PROCESS which card this session actually got (O31, user order 2026-09-03).

    A session fixture, not a test, and that is the point: the dual-card runner launches TWO
    pytest sessions, so this verifies BOTH cards, while a single test would run in whichever half
    collected it and verify one.

    Checked twice. At session start there is normally no CUDA context, so the honest answer is
    UNVERIFIED; at session end there is one if any kernel ran. Without the second check a session
    that never touched a card would pass by having nothing to say.

    THE LINE IS WRITTEN TO A FILE, NOT ONLY PRINTED. pytest-xdist swallows worker stdout --
    measured: the print appears twice under -n 0 and ZERO times under -n 2, and the runner uses
    -n 6. The user's order is that the line be printed and quoted in the report, so printing
    alone would have produced no evidence in exactly the runs this exists for.
    """
    # Public products deliberately have no mother SIM inventory. An explicit/actual OpenACC session
    # still owes the same O31 identity evidence (ARCH LIVE 2026-10-25 J2); this does not classify items.
    if not any(_in_sim_dir(it) for it in request.session.items) \
            and _BACKEND != 'openacc' and _actual_backend() != 'openacc':
        yield
        return
    for when in ("session start", "session end"):
        if when == "session end":
            yield
        # Recheck after execution as well as pytest_configure: a late import/configuration change
        # cannot turn an explicit GPU request into a CPU success with an unrelated CUDA context.
        # An explicit `if ... raise`, never `assert`: this module is imported by the shipped conftest and
        # registered by hand, so pytest does not rewrite it, and `python -O` deletes every assert in it.
        # The refusal must hold in an optimised interpreter too (reviewer J8a97 canonical -O red, 2026-10-25;
        # tests/GeoHawk/test_card_identity_optimized.py).
        actual = _actual_backend()
        if _BACKEND == 'openacc' and actual not in (None, 'openacc'):
            raise AssertionError(f'GPU was requested but the actual Devito backend is {actual!r}')
        import json
        import os
        config = sys.modules['devito'].configuration if actual is not None else None
        observed = {'pid': os.getpid(), 'actual_backend': actual,
                    'platform': str(config['platform']) if config is not None else None,
                    'compiler': str(config['compiler']) if config is not None else None}
        backend_line = f'[backend identity @ {when}] ' + json.dumps(observed, sort_keys=True)
        _devito_env.write_card_identity(backend_line)
        print('\n' + backend_line, flush=True)
        ok, msg = _devito_env.card_identity_report()
        line = f"[card identity @ {when}] {msg}"
        path = _devito_env.write_card_identity(line)
        print(f"\n{line}" + (f"  (also written to {path})" if path else ""), flush=True)
        # Same reason as above: the wrong-card refusal (O31) was an `assert ok, msg` that `python -O` erased
        # (inherited from before J8a97, listed separately by the reviewer). AssertionError keeps the exact
        # exception type and message a normal-Python session has always reported.
        if not ok:
            raise AssertionError(msg)
