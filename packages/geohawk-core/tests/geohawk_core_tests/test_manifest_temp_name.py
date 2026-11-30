# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.  You should have received a copy of the GNU General Public
# License along with GeoHawk.  If not, see <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

"""PID-TEMP-NAME: the files that describe a band store (the manifest, the identity) are written
under a temporary name and then renamed into place, so a reader never sees half a file. Until
this package the temporary name was built from the process id (pid) alone. Under MPI on several
machines that share one disk (NFS), ranks on two different nodes can have the SAME pid, and they
all write the same shared file. They then write into ONE temporary file, and the second rename
finds it already gone (FileNotFoundError on that rank only), or a reader gets a file two writers
interleaved.

Two sites write that way, and both take their temporary name from containers._temp_sibling_path:
``BoundaryBandParams.save`` (the manifest) and ``common.forward_utils.atomic_path``
(the identity, the seeds). Every test below runs on both.

The concurrency gate reproduces the NFS case on one machine: two processes are made to report the
same pid (``os.getpid`` patched), write the same file at the same moment, and wait for each other
between writing and renaming (a file handshake), so both temporary files exist before either
rename. Both writes must succeed and the final file must load whole, as one of the two writes. On
the base the second rename failed every time (measured, evidence_PID_TEMP_NAME/).
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

SITES = ('manifest', 'atomic_path')

_WRITER = textwrap.dedent('''
    import os, sys, time
    import numpy as np
    site, me, other, d = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    final = os.path.join(d, 'shared_manifest.npz' if site == 'manifest' else 'shared_identity.npz')
    os.getpid = lambda: 4242                       # both writers report the same pid
    real_replace = os.replace
    seen = []

    def replace(src, dst, *a, **k):
        # the temp file is written; announce it, then wait until the other writer's is written too
        if os.path.abspath(dst) == os.path.abspath(final):
            seen.append(os.path.basename(src))
            open(os.path.join(d, f'ready.{me}'), 'w').close()
            t0 = time.time()
            while not os.path.exists(os.path.join(d, f'ready.{other}')) and time.time() - t0 < 20:
                time.sleep(0.01)
        return real_replace(src, dst, *a, **k)
    os.replace = replace
    try:
        if site == 'manifest':
            from GeoHawk.containers import BoundaryBandParams
            bw = BoundaryBandParams(components=('p',), directory=d, base_filename='shared',
                                    dtype=np.float64, n_chunk=4)
            bw.variant = f'writer_{me}'
            bw.save(overwrite=True)
        else:
            from GeoHawk.simulations.common.forward_utils import atomic_path
            with atomic_path(final) as tmp:
                with open(tmp, 'wb') as fh:          # the way write_band_identity writes
                    np.savez(fh, writer=np.asarray(f'writer_{me}'))
        print('OK', seen[0] if seen else '-', flush=True)
    except Exception as exc:
        print('RAISED', type(exc).__name__, exc, flush=True)
        sys.exit(3)
''')


def _final(tmp_path, site):
    return tmp_path / ('shared_manifest.npz' if site == 'manifest' else 'shared_identity.npz')


def _read_writer(path, site):
    if site == 'manifest':
        from GeoHawk.containers import BoundaryBandParams
        bw = BoundaryBandParams.load(str(path))
        assert tuple(bw.components) == ('p',)
        return bw.variant
    return str(np.load(path)['writer'])


@pytest.mark.parametrize("site", SITES)
def test_two_writers_with_one_pid_both_publish_an_intact_file(tmp_path, site):
    script = tmp_path / 'writer.py'
    script.write_text(_WRITER)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('DEVITO_', 'CUDA_'))}
    env.update(DEVITO_PLATFORM='cpu64', DEVITO_LANGUAGE='openmp', CUDA_VISIBLE_DEVICES='')
    procs = [subprocess.Popen([sys.executable, str(script), site, me, other, str(tmp_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
             for me, other in (('A', 'B'), ('B', 'A'))]
    outs = [p.communicate(timeout=300)[0] for p in procs]
    codes = [p.returncode for p in procs]
    # the handshake really happened: each writer reached its rename (it announced itself)
    assert (tmp_path / 'ready.A').exists() and (tmp_path / 'ready.B').exists(), outs
    assert codes == [0, 0], outs
    last = [o.strip().splitlines()[-1].split() for o in outs]
    assert '4242' in last[0][1] and '4242' in last[1][1], ("the patched pid is in the name", last)
    assert last[0][1] != last[1][1], ("both writers used ONE temporary name", last)
    assert _read_writer(_final(tmp_path, site), site) in ('writer_A', 'writer_B')
    leftovers = sorted(p.name for p in tmp_path.iterdir() if '.tmp' in p.name)
    assert not leftovers, leftovers


@pytest.mark.parametrize("site", SITES)
def test_a_failed_write_removes_only_its_own_temporary_file(tmp_path, monkeypatch, site):
    """If writing the temporary file fails (a full disk, a quota), THIS write's temporary file is
    removed and the published file is left as it was, while other writers' temporary files -- one
    named the way a writer with THIS pid named it before the package, one in the new form -- are
    never touched."""
    final = _final(tmp_path, site)
    if site == 'manifest':
        from GeoHawk.containers import BoundaryBandParams
        bw = BoundaryBandParams(components=('p',), directory=str(tmp_path), base_filename='shared',
                                dtype=np.float64, n_chunk=4)
        bw.variant = 'first'
        bw.save(overwrite=True)
        old_form = tmp_path / f'.{final.name}.tmp{os.getpid()}.npz'
    else:
        from GeoHawk.simulations.common.forward_utils import atomic_path
        with atomic_path(final) as tmp:
            with open(tmp, 'wb') as fh:
                np.savez(fh, writer=np.asarray('first'))
        old_form = tmp_path / f'.{final.name}.tmp{os.getpid()}'
    before = final.read_bytes()
    foreign = {old_form: b'other writer, old form',
               tmp_path / f'.{final.name}.tmp{os.getpid()}.0123456789ab.npz': b'other writer'}
    for f, payload in foreign.items():
        f.write_bytes(payload)

    if site == 'manifest':
        def failing_savez(file, *a, **k):
            with open(file, 'wb') as fh:                 # a partial file, as a full disk leaves
                fh.write(b'PK\x03\x04 partial')
            raise OSError(28, 'injected: no space left on device')
        import GeoHawk.containers as C
        monkeypatch.setattr(C.np, 'savez', failing_savez)
        bw.variant = 'second'
        with pytest.raises(OSError, match='no space left'):
            bw.save(overwrite=True)
    else:
        with pytest.raises(OSError, match='no space left'):
            with atomic_path(final) as tmp:
                with open(tmp, 'wb') as fh:
                    fh.write(b'PK\x03\x04 partial')
                raise OSError(28, 'injected: no space left on device')

    assert final.read_bytes() == before
    for f, payload in foreign.items():
        assert f.exists() and f.read_bytes() == payload, f"another writer's temp was touched: {f.name}"
    leftovers = sorted(p.name for p in tmp_path.iterdir() if '.tmp' in p.name and p not in foreign)
    assert not leftovers, leftovers


def test_both_sites_take_their_temporary_name_from_the_one_rule():
    """One naming rule, one place: both atomic writers call containers._temp_sibling_path, and the
    name carries the pid plus 12 random hex digits."""
    import inspect
    import re
    from GeoHawk.containers import BoundaryBandParams, _temp_sibling_path
    from GeoHawk.simulations.common.forward_utils import atomic_path
    assert '_temp_sibling_path(' in inspect.getsource(BoundaryBandParams.save)
    assert '_temp_sibling_path(' in inspect.getsource(atomic_path)
    a, b = _temp_sibling_path('/x/y_manifest.npz', '.npz'), _temp_sibling_path('/x/y_manifest.npz', '.npz')
    pat = rf'^/x/\.y_manifest\.npz\.tmp{os.getpid()}\.[0-9a-f]{{12}}\.npz$'
    assert re.match(pat, a) and re.match(pat, b) and a != b, (a, b)
