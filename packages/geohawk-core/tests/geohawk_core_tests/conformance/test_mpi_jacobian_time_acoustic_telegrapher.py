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

"""The acoustic and telegrapher time-domain Jacobians on several MPI processes (O136 P4b).

WHAT IS CLAIMED. With the reference wavefield taken by either route (full or checkpoint), each process keeps
the weight W only on the model cells inside its own slab of the padded grid, and still returns the SAME
Born data and the SAME gradient as one process does -- bitwise, on every process. Measured on this
fixture (2026-10-07, evidence_O136_P4b): d and g bitwise at 2 and 3 processes for both engines; the
per-process W is 288/288 cells at 2 processes and 144/288/144 at 3 (the edge processes hold the
absorbing layers), and the pieces cover the model exactly once.

WHY BITWISE IS THE RIGHT BAR HERE. Domain decomposition may legitimately reassociate floating-point sums
(test_mpi_receiver_gather.py records 1e-15 drift for telegrapher forward traces in another fixture).
This fixture is chosen so that it does not: dx = 2^-4 and every station on a node, which removes the
O125 rank-local-origin rounding. The bitwise reading is therefore a measured property of the fixture,
and a change that breaks it is something to understand, not noise to tolerate.

THE GATES (each has a strike in evidence_O136_P4b that turns it red):
* rank invariance: every process's d and g equal the 1-process d and g;
* the dot-product identity <J dm, r> = <dm, J^T r> holds on every process, at the 1-process precision;
* storage: each process's W holds exactly its owned cells, the owned sets partition the model, and
  each process's W equals the 1-process W on those cells.

Both routes are gated: 'full' (the forward's snapshot kept rank-local inside O136 P2's
rank_local_memory_storage scope) and 'checkpoint' (recompute from the rank-aware checkpoint store).
A fourth gate checks the user-facing side of the same rule (user ruling 2026-10-07): the PUBLIC
checkpoint verb asked for wavefield_extractions under MPI refuses on every process instead of
handing back one process's block as if it were the field. The ownership helpers themselves are gated
in test_rank_local_storage_o136.py (O136 P2). The 'boundary' route under MPI waits for O138 (O136 P1
adds its refusal).

A fifth gate (ticket O156): in a CONDUCTIVE medium (sigma > 0) the telegrapher Jacobian on several
processes equals one process and passes the dot product. Until the O156 repair of the source sampler
(devito_utils.sample_scale_at_injection_nodes) this case was refused; O156c lifted the refusal.
"""
import numpy as np
import pytest

from GeoHawk.testing.conformance import conformance_params
from GeoHawk.testing.mpi import mpi_required, mpirun_module
# The driver is the module GeoHawk.testing.mpi_driver_jacobian_time_o136, started with python -m (toolbox P2
# rehearsal 1: drivers named from more than one place are shared test helpers). Its ENGINE_OF table names the
# engine of each case, for the conformance marks.
from GeoHawk.testing.mpi_driver_jacobian_time_o136 import ENGINE_OF

pytestmark = pytest.mark.xdist_group("mpi_gather")

DRIVER = 'GeoHawk.testing.mpi_driver_jacobian_time_o136'


# --------------------------------------------------------------------------------------
# Real MPI
# --------------------------------------------------------------------------------------

_REF = {}


def _run(tmp_path_factory, engine, route, nranks):
    key = (engine, route, nranks)
    if key not in _REF:
        out = tmp_path_factory.mktemp(f'o136_{engine}_{route}') / f'n{nranks}.npz'
        _REF[key] = dict(mpirun_module(DRIVER, nranks, out, timeout=600, cases=(engine, route)))
    return _REF[key]


def _rank(res, k):
    err = res.get(f'r{k}_err')
    assert err is None, f"process {k} raised: {err}\n{res.get(f'r{k}_tb')}"
    return {key[len(f'r{k}_'):]: v for key, v in res.items() if key.startswith(f'r{k}_')}


@mpi_required
@pytest.mark.parametrize("nranks", [2, 3])
@pytest.mark.parametrize("engine", conformance_params(["acoustic", "telegrapher"], ENGINE_OF, module='jacobian_time'))
@pytest.mark.parametrize("route", ["full", "checkpoint"])
def test_jacobian_is_rank_invariant_bitwise(tmp_path_factory, route, engine, nranks):
    ref = _rank(_run(tmp_path_factory, engine, route, 1), 0)
    res = _run(tmp_path_factory, engine, route, nranks)
    assert int(res['nranks']) == nranks
    assert np.max(np.abs(ref['d'])) > 0 and np.max(np.abs(ref['g'])) > 0, "dead reference run"
    for k in range(nranks):
        p = _rank(res, k)
        dd = float(np.max(np.abs(p['d'] - ref['d'])))
        gd = float(np.max(np.abs(p['g'] - ref['g'])))
        print(f"\n{route} {engine} n={nranks} process {k}: max|d-d1| = {dd:.3e} (|d1| {np.max(np.abs(ref['d'])):.3e}),"
              f" max|g-g1| = {gd:.3e} (|g1| {np.max(np.abs(ref['g'])):.3e}), owned {len(p['owned'])}")
        assert np.array_equal(p['d'], ref['d']), f"process {k}: Born data differ from one process by {dd:.3e}"
        assert np.array_equal(p['g'], ref['g']), f"process {k}: gradient differs from one process by {gd:.3e}"


@mpi_required
@pytest.mark.parametrize("nranks", [2, 3])
@pytest.mark.parametrize("engine", conformance_params(["acoustic", "telegrapher"], ENGINE_OF, module='jacobian_time'))
@pytest.mark.parametrize("route", ["full", "checkpoint"])
def test_jacobian_dot_product_on_every_process(tmp_path_factory, route, engine, nranks):
    res = _run(tmp_path_factory, engine, route, nranks)
    for k in range(nranks):
        p = _rank(res, k)
        lhs, rhs = float(p['lhs']), float(p['rhs'])
        assert lhs != 0.0
        rel = abs(lhs - rhs) / abs(lhs)
        print(f"\n{route} {engine} n={nranks} process {k}: <Jdm,r> = {lhs!r}, <dm,JTr> = {rhs!r}, rel {rel:.3e}")
        assert rel <= 1e-13, f"process {k}: transpose identity off by {rel:.3e}"


@mpi_required
@pytest.mark.parametrize("nranks", [2, 3])
@pytest.mark.parametrize("engine", conformance_params(["acoustic", "telegrapher"], ENGINE_OF, module='jacobian_time'))
@pytest.mark.parametrize("route", ["full", "checkpoint"])
def test_jacobian_weight_is_held_on_owned_cells_only(tmp_path_factory, route, engine, nranks):
    ref = _rank(_run(tmp_path_factory, engine, route, 1), 0)
    res = _run(tmp_path_factory, engine, route, nranks)
    n_cell = int(ref['n_cell'])
    owned_all, total = [], 0
    for k in range(nranks):
        p = _rank(res, k)
        own, W = np.asarray(p['owned']), np.asarray(p['W'])
        assert W.shape == ref['W'].shape[:2] + (len(own),) + ref['W'].shape[3:], (
            f"process {k}: W {W.shape} is not (n_param, n_src, n_owned={len(own)}, nt)")
        assert len(own) < n_cell, f"process {k} holds W on every cell: storage does not shrink"
        assert np.array_equal(W, ref['W'][:, :, own, :]), f"process {k}: W differs on its owned cells"
        owned_all.append(own)
        total += W.nbytes
    allc = np.concatenate(owned_all)
    assert np.array_equal(np.sort(allc), np.arange(n_cell)), "owned cells do not partition the model"
    assert total == ref['W'].nbytes


@mpi_required
@pytest.mark.parametrize("engine", conformance_params(["acoustic", "telegrapher"], ENGINE_OF))
def test_public_checkpoint_verb_refuses_frames_on_every_process(tmp_path_factory, engine):
    """Outside a builder's rank-local scope, frames under MPI would be one process's block passing for
    the field: the verb refuses, on EVERY process, before any propagation (so nothing hangs). The
    same call on one process returns frames (the control: the refusal is about MPI, not the call)."""
    one = _run(tmp_path_factory, engine, 'public_checkpoint', 1)
    assert one.get('r0_err') is None and int(one['r0_n_frames']) > 0, one.get('r0_err')
    res = _run(tmp_path_factory, engine, 'public_checkpoint', 2)
    for k in range(2):
        err = str(res.get(f'r{k}_err'))
        print(f"\n{engine} n=2 process {k}: {err[:160]}")
        assert err.startswith('ValueError') and 'checkpoint_wavefield_reconstruction' in err \
            and 'under MPI' in err, f"process {k}: {err}"


#: (process count, route): the conductive model as Devito lists its Functions, and with the list reversed for the
#: source sampler on the odd processes (the O156 lever). Tiers: the two 2-process reversed ids are tier1 (~25 s
#: each; they replace the tier1 refusal test of O136 P4b), the rest tier2.
_CONDUCTIVE = [(n, r) for n in (2, 3) for r in ('full_conductive', 'full_conductive_reversed')]


def _cid(case):
    return f"n{case[0]}_{'reversed_on_odd_processes' if case[1].endswith('_reversed') else 'as_listed'}"


def _tiered(cases):
    return [pytest.param(c, id=_cid(c), marks=getattr(pytest.mark, 'tier1' if c == (2, 'full_conductive_reversed')
                                                           else 'tier2')) for c in cases]


def _check_the_lever(res, case):
    """Print what the source sampler saw on every process (process grid, each process's index ranges,
    the listing Devito handed it, the order it fetched the rock properties in) and, in the reversed
    cases, CHECK that the lever did what the gate relies on: it fired on process 1, and processes 0 and
    1 were handed different listings. Without that check a change in Devito's own order could turn the
    reversed case into a second as-listed case, green on a broken sampler (reviewer, O156c round 1)."""
    nranks, route = case
    recs = [_rank(res, k) for k in range(nranks)]
    print(f"\n{_cid(case)}: process grid {tuple(recs[0]['topology'])}, index ranges per axis on each "
          f"process: " + "; ".join(f"p{k} {[tuple(r) for r in recs[k]['local_ranges']]}" for k in range(nranks)))
    for k, p in enumerate(recs):
        print(f"  process {k}: lever fired {int(p['lever_fired'])}x; listings {list(p['sampler_listed'])}; "
              f"fetch order {list(p['sampler_fetched'])}")
    if route.endswith('_reversed'):
        assert int(recs[1]['lever_fired']) >= 1, "the lever never fired on process 1: the case tests nothing"
        assert list(recs[0]['sampler_listed']) != list(recs[1]['sampler_listed']), (
            "processes 0 and 1 were handed the same listings although process 1 was reversed: the case "
            "would not exercise a disagreement")


@mpi_required
@pytest.mark.parametrize("case", _tiered(_CONDUCTIVE))
def test_telegrapher_jacobian_in_a_conductive_model_equals_one_process(tmp_path_factory, case):
    """O156c (user ruling 2026-10-08: refuse until fixed, lift once fixed). In a conductive medium
    (sigma = 0.04 S/m, sigma*dt/eps ~ 0.1) the telegrapher Jacobian on 2 and 3 MPI processes gives the
    one-process Born data J dm and gradient J^T r, bit for bit, on every process. Before O156 the source
    sampler could exchange mu and epsilon on one process and these differed by up to tens of percent.
    The reversed cases hand process 1 the reversed listing and CHECK (``_check_the_lever``) that processes
    0 and 1 were then handed different listings, so with the sampler repair reverted they read wrong
    data whenever that disagreement exchanges two properties (measured: red in every run so far,
    evidence_O156). The as-listed cases go red without the repair only by chance (the reviewer's probe
    read one bitwise green on the reverted tree)."""
    nranks, route = case
    ref = _rank(_run(tmp_path_factory, 'telegrapher', 'full_conductive', 1), 0)
    res = _run(tmp_path_factory, 'telegrapher', route, nranks)
    assert int(res['nranks']) == nranks
    _check_the_lever(res, case)
    assert np.max(np.abs(ref['d'])) > 0 and np.max(np.abs(ref['g'])) > 0, "dead reference run"
    for k in range(nranks):
        p = _rank(res, k)
        dd = float(np.max(np.abs(p['d'] - ref['d'])))
        gd = float(np.max(np.abs(p['g'] - ref['g'])))
        print(f"\n{_cid(case)} process {k}: max|d-d1| = {dd:.3e} (|d1| {np.max(np.abs(ref['d'])):.3e}),"
              f" max|g-g1| = {gd:.3e} (|g1| {np.max(np.abs(ref['g'])):.3e})")
        assert np.array_equal(p['d'], ref['d']), f"process {k}: Born data differ from one process by {dd:.3e}"
        assert np.array_equal(p['g'], ref['g']), f"process {k}: gradient differs from one process by {gd:.3e}"


@mpi_required
@pytest.mark.parametrize("case", _tiered([(1, 'full_conductive')] + _CONDUCTIVE))
def test_telegrapher_jacobian_in_a_conductive_model_passes_the_dot_product(tmp_path_factory, case):
    """<J dm, r> = <dm, J^T r> to 1e-13 on every process, conductive model, 1, 2 and 3 processes."""
    nranks, route = case
    res = _run(tmp_path_factory, 'telegrapher', route, nranks)
    _check_the_lever(res, case)
    for k in range(nranks):
        p = _rank(res, k)
        lhs, rhs = float(p['lhs']), float(p['rhs'])
        assert lhs != 0.0
        rel = abs(lhs - rhs) / abs(lhs)
        print(f"\n{_cid(case)} process {k}: <Jdm,r> = {lhs!r}, <dm,JTr> = {rhs!r}, rel {rel:.3e}")
        assert rel <= 1e-13, f"process {k}: transpose identity off by {rel:.3e}"
