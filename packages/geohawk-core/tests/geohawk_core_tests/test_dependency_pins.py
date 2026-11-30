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

"""DEPS-PIN: what ``pip install geohawk-core`` installs must be what the library is validated on.

Why this file exists. A student installed a GeoHawk export from scratch, exactly as its README
said (``pip install -e .``). Two things went wrong (evidence_KY_EXPORT_TEST/):

* the package description allowed any Devito 4.8.x, so pip chose the newest one, 4.8.23. From 4.8.22 on,
  Devito changed how staggered sources are injected and receivers interpolated, and turned the
  private ``_position_map`` from a property into a method. On 4.8.23 the tutorials crash at once,
  and about 13 gates give wrong numbers WITHOUT an error. The library is validated on Devito
  4.8.21 only (user ruling, evidence_DEVITO_4823_TRIAL/), so the pin must be exact.
* pytest was listed only in the ``dev`` extra, but Devito's ``examples/seismic/model.py`` (which
  every GeoHawk engine imports) imports pytest under ``suppress(ImportError)`` and then applies
  ``@pytest.mark.parametrize`` at module level. Without pytest,
  ``import GeoHawk.simulations.maxwell.forward`` raises ``NameError: name 'pytest' is not defined``.
  So pytest is a run-time dependency and belongs in the core list.

Which file holds the pins (toolbox spec dev_planning/specs/GEOHAWK_TOOLBOX_P3_SPLIT.md, package P3-f).
GeoHawk is now installed as about twenty separate packages ("distributions"): ``geohawk-core`` with the
shared machinery, one package per wave-equation engine (acoustic, elastic, Maxwell for ground-penetrating
radar, ...), their inversion packages, and a few more. Devito, pytest and pytest-xdist are needed by every
engine, so they are requirements of ``geohawk-core``, and every engine package gets them through its
dependency on core. The pins are therefore read from the description of the core package, the
``pyproject.toml`` two folders above this file: ``packages/geohawk-core/pyproject.toml`` in the development
repository, and the top-level ``pyproject.toml`` of the core source archive (sdist), which ships this test
under ``tests/geohawk_core_tests/``. Both places are the same relative position, so the test reads the
right file in both, and it refuses to read a description that is not geohawk-core's.

The checks read the package descriptions as text (CPU only, nothing is simulated) and ask:

1. the core Devito requirement is exactly ``==4.8.21``;
2. the Devito running this test is that release (an environment built some other way, for example
   by hand, would otherwise run the suite on an unvalidated Devito without anyone noticing);
3. every ``devito[...]`` requirement in the core extras carries the same pin, and the ``[nvidia]``
   extra (Devito's GPU support) is one of them;
4. pytest is a core dependency, and so is pytest-xdist (user ruling 2026-10-22): the test
   configuration makes a whole-directory run parallel by default, so wherever pytest is installed
   xdist must be too, or that run silently falls back to the slow serial path;
5. neither of the two is declared a second time in an extra;
6. the pip lock file, where it exists (development repository only), pins the same Devito;
7. the version written in the core description is the version the core library reports
   (``__version__`` in ``GeoHawk/_version.py`` next to it);
8. in the development repository: the package descriptions are exactly those of the distributions of
   ``dev_planning/modules.toml`` plus the meta package ``geohawk``; every one carries the one release number of
   ``dev_planning/VERSION``, asks for each GeoHawk neighbour at exactly that number (``==``, user
   ruling 2026-10-25: all packages are released together, "lockstep"), and none of them asks for a
   Devito other than ``==4.8.21``.

Checks 6 and 8 need files that only the development repository has (the lock file, ``dev_planning/``
and the other packages' folders). Outside that repository (a source archive or an export: neither ships
``tests/_layout.py``, by which the repository is recognised) they report "skipped" with the reason. Inside
the repository a missing lock file, ``dev_planning/VERSION``, ``dev_planning/modules.toml`` or ``packages/``
is a FAILURE, never a skip:
a check that quietly skips when its input is missing would read as green exactly when the pins are not
being checked at all (review P3F_36A00D5, finding F1 and note N1).
The lockstep rule of check 8 is also the subject of the gate G2 (tests/mother_repo_tests/simulations/
test_version_lockstep.py); check 8 is a second, independent reading, written for the pins.
"""
import ast
import pathlib
import re
import sys

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10 has no tomllib; tomli is the same parser, published separately
    tomllib = pytest.importorskip('tomli')

from packaging.requirements import Requirement
from packaging.version import Version

#: The one Devito release the regression suite and the paper figures are validated on.
VALIDATED_DEVITO = '4.8.21'

#: The name of the package whose description holds the pins.
CORE = 'geohawk-core'
#: The meta package (no code; it asks for the others): the one package folder without a [dist.*] row in
#: dev_planning/modules.toml (the same constant as META in tools/packaging/build_dists.py and test_version_lockstep.py).
META = 'geohawk'


def _repo_root():
    """The development repository: the first folder above this file holding tests/_layout.py, walked up so the
    answer does not depend on how deep this file sits (P2-prep-4b, rehearsal-1 item R9); None when there is none
    (a source archive or an installed copy). Only the folder is needed, so nothing is loaded (a load by a
    computed path would make the T1 scope selection and the P2 move script read this test as importing an
    unknown module)."""
    for d in pathlib.Path(__file__).resolve().parents:
        if (d / 'tests' / '_layout').with_suffix('.py').is_file():
            return d
    return None


#: The folder of the core package: packages/geohawk-core/ in the repository, the archive's top folder in an
#: sdist. This file sits in <that folder>/tests/geohawk_core_tests/, hence two folders up.
CORE_DIR = pathlib.Path(__file__).resolve().parents[2]
PYPROJECT = CORE_DIR / 'pyproject.toml'
#: The development repository, or None (then the checks that need it are skipped, with the reason).
ROOT = _repo_root()
PIP_LOCK = ROOT / 'environment' / 'requirements-pip.lock' if ROOT else None


def _norm(name):
    """A distribution name compared the pip way (PEP 503: case and the runs of - _ . do not matter)."""
    return re.sub(r'[-_.]+', '-', name).lower()


def _load(path):
    with open(path, 'rb') as fh:
        return tomllib.load(fh)


def _project():
    """The [project] table of the core description; refuses to answer for any other package, so that a
    moved file can never check the pins of the wrong description and pass."""
    project = _load(PYPROJECT)['project']
    if _norm(project.get('name', '')) != CORE:
        raise RuntimeError(f'{PYPROJECT} describes {project.get("name")!r}, not {CORE}: this test must sit in '
                           f'the core package, at <core>/tests/geohawk_core_tests/')
    return project


def _core_requirements():
    return [Requirement(s) for s in _project()['dependencies']]


def _named(reqs, name):
    """The requirements in ``reqs`` for distribution ``name``."""
    return [r for r in reqs if _norm(r.name) == _norm(name)]


def test_the_pins_are_read_from_the_core_package():
    # The anchor of every other check: a wrong file here would make all of them read the wrong pins.
    assert _norm(_project()['name']) == CORE
    if ROOT is not None and (ROOT / 'packages').is_dir():
        assert CORE_DIR == (ROOT / 'packages' / CORE).resolve(), (
            f'in the development repository the pins live in packages/{CORE}/pyproject.toml, '
            f'but this test reads {PYPROJECT}')


def test_core_devito_requirement_is_exactly_the_validated_release():
    devito = _named(_core_requirements(), 'devito')
    assert len(devito) == 1, f'expected one core devito requirement, found {[str(r) for r in devito]}'
    assert str(devito[0].specifier) == f'=={VALIDATED_DEVITO}', (
        f'{CORE} dependency is {devito[0]}; it must be devito=={VALIDATED_DEVITO}: '
        f'a range lets pip pick 4.8.22+, which crashes the tutorials and silently changes gate numbers')


def test_running_devito_is_the_pinned_release():
    devito = pytest.importorskip('devito')
    # compare the release numbers only, so a local build suffix (4.8.21+abc) does not count as a mismatch
    assert Version(devito.__version__).release == Version(VALIDATED_DEVITO).release, (
        f'this environment runs devito {devito.__version__}, but GeoHawk is validated on '
        f'{VALIDATED_DEVITO} only (evidence_DEVITO_4823_TRIAL/)')


def test_devito_in_every_extra_carries_the_same_pin():
    extras = _project().get('optional-dependencies', {})
    seen = []
    for extra, specs in extras.items():
        for r in _named([Requirement(s) for s in specs], 'devito'):
            seen.append(extra)
            assert str(r.specifier) == f'=={VALIDATED_DEVITO}', (
                f'extra [{extra}] lists {r}; repeat the core pin =={VALIDATED_DEVITO} there so the '
                f'extra can never ask pip for a different Devito')
    assert seen, 'no extra names devito any more; if that is intended, delete this check'
    # [nvidia] is the extra that brings Devito's GPU support (devito[nvidia]); it must be among the pinned ones,
    # not merely "some extra" -- otherwise dropping its pin and adding another pinned extra would stay green.
    assert 'nvidia' in seen, f'extra [nvidia] must list devito[nvidia]=={VALIDATED_DEVITO}; extras naming devito: {seen}'


def test_pytest_is_a_core_dependency():
    assert _named(_core_requirements(), 'pytest'), (
        f"pytest must be in the {CORE} dependencies: devito's examples.seismic uses it at import "
        "time, so without it no GeoHawk engine can be imported")


def test_pytest_xdist_is_a_core_dependency():
    assert _named(_core_requirements(), 'pytest-xdist'), (
        f'pytest-xdist must be in the {CORE} dependencies next to pytest: the test configuration runs a '
        'whole-directory session in parallel by default and falls back to serial without xdist')


@pytest.mark.parametrize('name', ['pytest', 'pytest-xdist'])
def test_test_runners_are_not_declared_twice(name):
    extras = _project().get('optional-dependencies', {})
    twice = [e for e, specs in extras.items() if _named([Requirement(s) for s in specs], name)]
    assert not twice, f'{name} is a core dependency; do not list it again in extras {twice}'


def test_pip_lock_pins_the_same_devito():
    if ROOT is None:  # a source archive or an export: no development repository, so no lock files
        pytest.skip('not the development repository (no tests/_layout.py above this file): no lock file to compare')
    # Inside the repository the lock must be there: a missing lock is a failure, not a skip.
    assert PIP_LOCK.is_file(), f'{PIP_LOCK} is missing from the development repository'
    pins = re.findall(r'^devito==(\S+)', PIP_LOCK.read_text(), flags=re.M)
    assert pins == [VALIDATED_DEVITO], f'{PIP_LOCK.name} pins devito {pins}, expected [{VALIDATED_DEVITO}]'


def _version_written_in_module(path):
    """The text of ``__version__ = "..."`` in ``path``, read from the file (not imported), so the copy in the
    tree under test is the one compared; None when there is no such single plain assignment."""
    found = [node.value.value for node in ast.parse(path.read_text(encoding='utf-8')).body
             if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id == '__version__'
             and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)]
    return found[0] if len(found) == 1 else None


def test_core_description_version_is_the_version_the_library_reports():
    module = CORE_DIR / 'src' / 'GeoHawk' / '_version.py'
    assert module.is_file(), f'{CORE} must hold GeoHawk/_version.py (the installed copy of the release number)'
    written = _version_written_in_module(module)
    assert written is not None, f'{module}: expected exactly one plain line __version__ = "<number>"'
    assert _project().get('version') == written, (
        f'{PYPROJECT} says version {_project().get("version")!r} but GeoHawk/_version.py says {written!r}: '
        f'pip would install one number and the library would report another')


def _repository_descriptions():
    """{distribution folder name: [project] table} for every packages/<d>/pyproject.toml of the development
    repository, and the release number of dev_planning/VERSION; skips when this is not that repository."""
    if ROOT is None:  # a source archive or an export: dev_planning/ and packages/ are not shipped
        pytest.skip('not the development repository (no tests/_layout.py above this file): '
                    'dev_planning/VERSION and packages/ exist only there')
    # Inside the repository both inputs must be there: missing ones are a failure, not a skip.
    version_file = ROOT / 'dev_planning' / 'VERSION'
    assert version_file.is_file(), f'{version_file} is missing from the development repository'
    assert (ROOT / 'packages').is_dir(), f'{ROOT / "packages"} is missing from the development repository'
    text = version_file.read_text(encoding='ascii')
    assert re.fullmatch(r'\d+\.\d+\.\d+\n', text), f'{version_file}: expected one line major.minor.patch, got {text!r}'
    projects = {p.parent.name: _load(p)['project'] for p in sorted((ROOT / 'packages').glob('*/pyproject.toml'))}
    assert CORE in projects, f'no packages/{CORE}/pyproject.toml in {ROOT}'
    # The set of descriptions read must be complete: every distribution of dev_planning/modules.toml plus the meta
    # package, no more, no fewer. Without this the checks of rule 8 read only the descriptions that happen to exist,
    # so deleting one (or all 19 but core) left them green (review P3F_1F857D3_r2, not-blocking note 3). The gate
    # G2 (test_version_lockstep.py, its check 3) holds the same set; this is the pins' own, independent reading.
    modules_toml = ROOT / 'dev_planning' / 'modules.toml'
    assert modules_toml.is_file(), f'{modules_toml} is missing from the development repository'
    wanted = set(_load(modules_toml).get('dist', {})) | {META}
    assert len(wanted) > 1 and set(projects) == wanted, (
        f'packages/*/pyproject.toml != the distributions of {modules_toml} plus the meta package {META}: '
        f'missing {sorted(wanted - set(projects))}, not in the table {sorted(set(projects) - wanted)}')
    return text.strip(), projects


def test_every_package_description_carries_the_one_release_number():
    version, projects = _repository_descriptions()
    wrong = {d: p.get('version') for d, p in projects.items() if p.get('version') != version}
    assert not wrong, f'dev_planning/VERSION says {version}; these package descriptions say otherwise: {wrong}'


def test_every_geohawk_requirement_is_pinned_to_the_one_release():
    version, projects = _repository_descriptions()
    known = {_norm(p.get('name', '')) for p in projects.values()}
    counted, problems = {}, []
    for folder, project in projects.items():
        lists = [('dependencies', project.get('dependencies', []))]
        lists += [(f'[{e}]', specs) for e, specs in project.get('optional-dependencies', {}).items()]
        for where, specs in lists:
            for r in map(Requirement, specs):
                if not _norm(r.name).startswith('geohawk'):
                    continue
                counted[folder] = counted.get(folder, 0) + 1
                if _norm(r.name) not in known:
                    problems.append(f'{folder} {where}: {r} names no GeoHawk package of this repository')
                elif str(r.specifier) != f'=={version}' or r.extras or r.marker:
                    problems.append(f'{folder} {where}: {r} must be exactly {r.name}=={version}')
    assert not problems, '\n'.join(problems)
    # Cannot pass by finding nothing: every package other than core itself asks for at least one GeoHawk
    # package (each engine needs core; the meta package's extras list all of them).
    empty = sorted(set(projects) - {CORE} - set(counted))
    assert not empty, f'these package descriptions ask for no GeoHawk package at all: {empty}'


def test_no_package_description_asks_for_another_devito():
    _, projects = _repository_descriptions()
    problems = []
    for folder, project in projects.items():
        specs = list(project.get('dependencies', []))
        for extra in project.get('optional-dependencies', {}).values():
            specs += extra
        problems += [f'{folder}: {r}' for r in _named(map(Requirement, specs), 'devito')
                     if str(r.specifier) != f'=={VALIDATED_DEVITO}']
    assert not problems, f'every devito requirement must be =={VALIDATED_DEVITO}: {problems}'
