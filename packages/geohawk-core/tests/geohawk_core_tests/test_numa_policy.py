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

"""Which runs get their memory pages spread across sockets, and which are left alone.

On a machine with more than one CPU socket, the memory attached to each socket is
reached at full speed only by that socket's cores; the other socket's memory comes
over an interconnect. A run that fills both sockets with threads therefore wants its
field arrays SPREAD over both memory banks (twice the bandwidth), while a run confined
to one socket wants every page on ITS OWN bank (no interconnect hop). Getting this
backwards is measurable: on a two-socket node the spread run stepped in 9.71 s and the
one-bank run in 11.14 s, with the pages 44/56 % versus 100/0 % per bank
(curnagl dna027, cpml_type2 at 320^3, 2026-09-22).

These checks pin the decision itself, on invented topologies, so the rule can be tested
without owning a machine of each shape. They do not run a wavefield: the decision is a
function of the CPUs the process may use and of which socket each CPU belongs to.
"""
import pytest

from GeoHawk.simulations.devito_utils import _parse_cpulist, numa_interleave_decision

#: two sockets, 24 cores each -- the shape of the benchmark node
TWO_SOCKETS = {0: set(range(0, 24)), 1: set(range(24, 48))}
#: one socket, 48 cores
ONE_SOCKET = {0: set(range(0, 48))}


def test_a_run_spanning_both_sockets_gets_its_pages_spread():
    """The case worth 11.14 s -> 9.71 s: threads on both sockets, so use both banks."""
    spread, nodes, reason = numa_interleave_decision(set(range(48)), TWO_SOCKETS)
    assert spread is True
    assert nodes == 2
    assert "span" in reason


def test_a_single_socket_machine_is_left_alone():
    """Nothing to spread across: spreading here only adds interconnect hops."""
    spread, nodes, reason = numa_interleave_decision(set(range(48)), ONE_SOCKET)
    assert spread is False
    assert nodes == 1


def test_a_rank_pinned_to_one_socket_is_left_alone():
    """Rank-per-socket MPI: this rank sees socket 1 only, so its pages stay there.

    This is the case the library refused to decide automatically before 2026-09-22,
    and the reason the default could not simply be "always spread".
    """
    spread, nodes, reason = numa_interleave_decision(set(range(24, 48)), TWO_SOCKETS)
    assert spread is False
    assert nodes == 1
    assert "one NUMA node" in reason


@pytest.mark.parametrize("override,expected", [("on", True), ("1", True), ("yes", True),
                                               ("off", False), ("0", False), ("no", False)])
def test_the_operator_can_overrule_the_machine(override, expected):
    """The override wins over the topology, in both directions."""
    # affinity/topology chosen to DISAGREE with the override, so a decision that
    # ignored the override would come out the other way
    affinity, topo = ((set(range(24)), TWO_SOCKETS) if expected
                      else (set(range(48)), TWO_SOCKETS))
    spread, _, reason = numa_interleave_decision(affinity, topo, override=override)
    assert spread is expected
    assert "forced" in reason


def test_a_gpu_run_is_never_touched():
    """The card does its own allocation; host page placement is not the limit there."""
    spread, _, reason = numa_interleave_decision(set(range(48)), TWO_SOCKETS,
                                                 platform="nvidiaX")
    assert spread is False
    assert "device backend" in reason


def test_an_unreadable_topology_is_left_alone():
    """No sysfs (container, non-Linux): change nothing rather than guess."""
    spread, _, reason = numa_interleave_decision(set(range(48)), {})
    assert spread is False
    assert "unreadable" in reason


def test_an_unrecognised_override_does_not_silently_mean_on():
    """A typo must not turn into a policy change."""
    spread, _, reason = numa_interleave_decision(set(range(48)), TWO_SOCKETS,
                                                 override="yess")
    assert spread is False
    assert "unrecognised" in reason


@pytest.mark.parametrize("text,expected", [
    ("0-3", {0, 1, 2, 3}),
    ("0,2,4", {0, 2, 4}),
    ("0-1,4-5", {0, 1, 4, 5}),
    ("7", {7}),
    ("", set()),
])
def test_the_socket_cpu_lists_are_read_as_the_kernel_writes_them(text, expected):
    """sysfs writes both ranges and comma lists; a mis-parse would mis-classify a node."""
    assert _parse_cpulist(text) == expected


def test_the_default_places_pages_by_itself_and_only_after_the_readings_existed():
    """Flipping the default was the irreversible step, so it waited for evidence.

    RENAMED 2026-09-26 together with the flip. The old name -- "...is still the old
    behaviour until the acceptance readings exist" -- became a false statement the moment
    the readings existed and the constant moved, and a check whose NAME asserts something
    untrue is worse than the NEW/VANISHED pair a rename costs a regression table: the name
    is what a reader trusts without opening the file.

    The decision function is complete and tested above; what this pins is which way an
    UNSET environment variable falls, so that the default cannot move again without a
    commit that says so.

    What licensed the flip (SLURM 65141397, one exclusive two-socket zen2 node, warm-up
    then ABBA): get_mempolicy() == MPOL_INTERLEAVE in the marching process on the auto
    arms and not on the off arms, read at the pid that produced the traces; pages 44.3/55.7
    and 44.2/55.8 per node against 2.7/97.3 and 2.6/97.4 with it off; auto [9.58, 9.93] s
    against off [12.62, 13.13] s, intervals not overlapping, 1.32x on min against min.
    Bit-identical page counts between arms were pre-registered as the signature of a dead
    sampler -- a VOID condition, not a result -- and did not occur.

    An earlier version of this docstring justified a flip to "auto" by "a two-arm cluster
    regression whose arms differ only by this policy, 1720 node ids each, zero outcome
    differences". THAT JUSTIFICATION IS WITHDRAWN. The arm carrying the patch ran a copy
    whose default was "off", with GEOHAWK_NUMA_INTERLEAVE unset, so both arms resolved to
    "no interleave" and could not have differed: the agreement was guaranteed by
    construction, and the auto path never executed. It bounds import-time breakage and the
    off path; it bounds nothing about auto. The speed readings (zen2 11.57 -> 9.74 s, zen3
    10.63 -> 8.94 s, each against its own off control) stand, but they were taken with the
    variable forced on, which is a different question from what an unset variable does.

    What would license the flip, and does not exist yet: a run that shows auto ENGAGED --
    get_mempolicy reporting MPOL_INTERLEAVE in the process, and a numa_maps page count
    that differs between the two arms. The 2026-09-22 placement tables cannot serve: all
    three arms printed "sample MISSED" and a table anyway, and two different machines
    returned bit-identical counts.

    This assertion is not ceremony either way: the default decides what the library does
    on a machine nobody configured, and that is exactly the kind of change that is easy to
    make and hard to notice being made. What it does NOT check is behaviour -- it reads a
    constant, so it would stay green if the decision function stopped being called at all.
    """
    from GeoHawk.simulations import devito_utils
    assert devito_utils._NUMA_DEFAULT_MODE == "auto"


# ---------------------------------------------------------------------------------------
# The checks above are a function of nothing but their arguments. The three below RUN the
# import-time advisor, because the two defects they exist for lived in the branch that
# decides what to SAY, and nothing above ever executed it: the advisor was mentioned in
# none of the eighteen, so the suite could not have caught either one no matter how green
# it was. Both defects are recorded in the commit that introduces these checks.
#
# The machine is invented here too (monkeypatched affinity and node map), so these stay
# runnable on a single-socket laptop; and every arm drives an OFF path, so no real
# set_mempolicy is ever issued by the test suite.
# ---------------------------------------------------------------------------------------

def _advise(monkeypatch, env, node_cpus=None, affinity=None):
    """Run `_numa_advise_on_import` against an invented machine; return the lines it printed."""
    from GeoHawk.simulations import devito_utils as du
    lines = []
    monkeypatch.setattr(du, "mpi_print", lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(du, "_numa_node_cpus", lambda: node_cpus or TWO_SOCKETS)
    monkeypatch.setattr(du.os, "sched_getaffinity",
                        lambda _pid: set(affinity if affinity is not None else range(48)))
    monkeypatch.delenv("GEOHAWK_NUMA_INTERLEAVE", raising=False)
    monkeypatch.delenv("DEVITO_PLATFORM", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    du._numa_advise_on_import()
    return lines


def test_a_default_run_is_not_told_that_someone_set_the_variable(monkeypatch):
    """The opt-out message may only appear when a person actually exported the variable.

    The defect this exists for: the branch guarded on the RESOLVED value being "off". That
    value is the same string whether it was exported or fell through from the default, so
    once the default returned to "off" the branch fired on every ordinary run and told it
    "GEOHAWK_NUMA_INTERLEAVE=off was set explicitly" -- with nobody having set anything.

    Negative reading, stated so it is not over-read: this asserts what is NOT said. The
    liveness assertion below is what stops it passing for the wrong reason -- without it,
    an advisor that printed nothing at all (or was never called) would also be green.
    """
    lines = _advise(monkeypatch, {})
    assert any(l.startswith("NUMA:") for l in lines), (
        "the advisor printed nothing, so this check measured nothing: %r" % (lines,))
    assert not any("set explicitly" in l for l in lines), lines


def test_an_explicit_opt_out_is_still_told_what_auto_would_have_done(monkeypatch):
    """The other side of the same branch: when it IS exported, the message must appear.

    Kept in the same commit as the check above because the two together pin the branch's
    edge. A guard that never fires would satisfy the first one alone.
    """
    from GeoHawk.simulations import devito_utils
    lines = _advise(monkeypatch, {"GEOHAWK_NUMA_INTERLEAVE": "off"})
    said = [l for l in lines if "set explicitly" in l]
    assert said, lines
    assert "'off'" in said[0], said[0]          # the value it was actually given
    # Compared against the LIVE constant, never against a frozen literal. The first
    # version of this line read `"library default is 'off'"`, which pinned in an
    # assertion the one value the constant exists to let move: flipping the default to
    # "auto" on 2026-09-26 turned this check red although the message was correct and
    # the behaviour it guards was untouched. A check that has to be edited every time
    # the thing it reports changes is not pinning that thing, it is duplicating it.
    assert f"library default is {devito_utils._NUMA_DEFAULT_MODE!r}" in said[0], said[0]


@pytest.mark.parametrize("source,expected", [("env", "GEOHAWK_NUMA_INTERLEAVE"),
                                             ("default", "the library default")])
def test_the_reason_names_where_the_override_came_from(source, expected):
    """`reason` is read back as the provenance line of any measurement of this policy.

    "off" carries no trace of whether a person chose it, so the caller has to say. The
    defect: the reason read "forced off by GEOHAWK_NUMA_INTERLEAVE" on machines where that
    variable was never set -- a false provenance in the one line a reader would trust.
    """
    spread, _, reason = numa_interleave_decision(set(range(48)), TWO_SOCKETS,
                                                 override="off", source=source)
    assert spread is False
    assert expected in reason, reason
