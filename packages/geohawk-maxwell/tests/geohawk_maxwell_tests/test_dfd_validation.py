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

"""The constructor signature IS the schema (architecture 2026-07-13, D6).

The old dFD dict + KNOWN_DFD_KEYS registry are gone: a mistyped parameter now dies as a
NATIVE TypeError from Python itself, and invalid enum values (pde_type / fwd_type /
adj_type) raise ValueError listing the valid set. These tests need no devito operator.

The checks that call a reverse-time wavefield reconstruction (boundary band, checkpoint or hybrid)
were moved unchanged to test_dfd_validation_reconstruction.py on 2026-10-16, so that a release
without the reconstruction tools can still ship this file. The shared helpers stay here.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, EPS0, MU0


from GeoHawk.testing.dfd_validation_fixtures import (  # noqa: F401  (moved by toolbox P1-d; used by this file and its importers)
    _gm)


def test_mistyped_constructor_kwarg_is_a_native_typeerror():
    g, m = _gm()
    with pytest.raises(TypeError, match="pml_widht"):
        MD.MaxwellDevito(grid=g, materials=m, pml_widht=8)


def test_unknown_pde_type_lists_the_valid_set():
    g, m = _gm()
    # TM_CPML_TYPE3 (hub ruling 2026-10-19): the message no longer says "fastest"; it names the alias target
    with pytest.raises(ValueError, match=r"'cpml' -> 3D CPML \(now 'cpml_type3'\)"):
        MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type9")


def test_aliases_float_to_the_fastest_and_type0_is_explicit():
    """NAMING RULING 2026-08-19 (supersedes 2026-08-04's "'cpml' is canonical"):
    explicit names ('cpml_type0/1/2', 'tm_cpml_type1/2') pin FIXED implementations
    forever; the aliases 'cpml' (3D) and 'tm' (2D) FLOAT to one member of their family --
    today the single-slot type3 generation ('cpml_type3', 'tm_cpml_type3'; half the field memory). 'cpml_type1' is a
    real explicit name again (it was an alias of 'cpml' between 2026-08-04 and
    2026-08-19). The reference type0 stays EXPLICIT-ONLY."""
    g, m = _gm()
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml").pde_type == "cpml_type3"
    assert MD.MaxwellDevito(grid=g, materials=m).pde_type == "cpml_type3"           # default
    # The alias now floats to the single-slot generation (user ruling 2026-09-29); the
    # reverse-time FAMILY is reached by naming cpml_type2 explicitly, which is checked below.
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml")._variant == "type3"
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type2")._variant == "type1"
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type1").pde_type == "cpml_type1"
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type1")._variant == "type1"
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type0")._variant == "type0"


def test_a_pde_type_with_no_declared_storage_generation_raises(monkeypatch):
    """MUTATION READING for the _variant tripwire (type3 spec Section 3).

    The positive control for a whitelist is NOT "a listed member passes" -- that only shows
    it recognises what it already matched.  It is "an unlisted member is REFUSED".  So this
    test builds exactly the future state the tripwire exists for: a pde_type registered in
    PDE_TYPES (so the constructor accepts it) whose CPML storage generation nobody declared.

    Under the old `return 'type1' if ... else 'type0'` this returned 'type0' in silence: the
    run worked, the numbers matched the reference bit for bit, and the generation the caller
    asked for was simply never used.  Nothing in the suite could tell that apart from success,
    which is why this gate needs a reading that shows it FIRING, not just a green one."""
    g, m = _gm()
    # cpml_type9: the name must stay UNDECLARED for this gate to have an opponent. It used
    # to be cpml_type3, which item 18 declared -- at which point this gate would have gone
    # green for the wrong reason, testing a member that HAS a generation.
    monkeypatch.setitem(MD.PDE_TYPES, "cpml_type9", "maxwell_equations_CPML_type1")
    obj = MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type9")
    assert obj.pde_type == "cpml_type9"      # the constructor really did accept it
    with pytest.raises(ValueError, match="no declared CPML storage generation"):
        obj._variant
    # The message must name the FIX, not only the fault: whoever trips this is mid-edit and
    # needs to be told which table to add to, in the same change as PDE_TYPES.
    with pytest.raises(ValueError, match="_VARIANT_OF_PDE_TYPE"):
        obj._variant


def test_unknown_fwd_and_adj_types_raise_with_valid_sets():
    g, m = _gm()
    obj = MD.MaxwellDevito(grid=g, materials=m)
    # the fwd_type/adj_type mode switches are GONE (2026-07-31 verb facade): unknown kwargs
    # die as TypeError straight from Python -- the signature IS the schema.
    with pytest.raises(TypeError):
        obj.fwd(fwd_type="nope")
    assert not hasattr(obj, 'adj'), "adj() was replaced by the verb family"


def test_caller_objects_are_never_mutated():
    """The engine pads PRIVATE COPIES: constructing with pml must not grow the caller's grid."""
    g, m = _gm()
    pml = MD.PMLParams(width=4, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
    obj = MD.MaxwellDevito(grid=g, materials=m, pml=pml)
    assert g.shape == (6, 6, 6)                      # caller untouched
    assert obj.grid.shape == (14, 14, 14)            # private copy padded


def test_source_geometry_is_self_describing():
    """The source Acquisition carries its own geometry (2026-07-30): geometry/line_axis/
    gaussian_sigma are container fields, saved with the survey -- the old
    fwd(point_sources=/line_sources=/line_axis=/gaussian_sigma=) quartet is gone. Invalid
    geometry dies in the container; engines that lack a geometry reject it loudly."""
    with pytest.raises(ValueError, match="geometry"):
        MD.AcquisitionPhysicalSpace(
            locations=[[0.1, 0.1, 0.1]], waveforms={"Ey": np.zeros((5, 1))}, dt=1e-11, nt=5,
            geometry="ring")
    acq = MD.AcquisitionPhysicalSpace(
        locations=[[0.1, 0.1, 0.1]], waveforms={"Ey": np.zeros((5, 1))}, dt=1e-11, nt=5,
        geometry="line", line_axis="y", gaussian_sigma=0.05)
    assert (acq.geometry, acq.line_axis, acq.gaussian_sigma) == ("line", "y", 0.05)


def test_sponge_array_clamps_on_thin_slab():
    """maxwell_sponge_array used to IndexError when width > n_axis/2 (thin 2.5D y slab with the
    default width = pml_width). It now clamps PER AXIS; wide axes stay bit-identical."""
    from GeoHawk.simulations.maxwell.forward_utils import maxwell_sponge_array
    sp = maxwell_sponge_array((30, 12, 40), 16, 0.05)   # ny=12 < 2*16: crashed before the fix
    assert sp.shape == (30, 12, 40)
    assert sp[15, 6, 20] == 1.0                          # interior untouched
    assert np.isclose(sp[0, 6, 20], 0.95)                # x edge = 1 - strength
    assert np.isclose(sp[15, 0, 20], 0.95)               # thin-y edge damped, no overflow


def test_a_pml_thinner_than_the_half_stencil_is_refused():
    """RED GATE for the width-vs-order guard (user ruling 2026-09-29: raise, not warn).

    A 22nd-order stencil reaches 11 cells; an 8-cell CPML cannot hold it. Today the constructor
    ACCEPTS this: PMLParams validates only "non-negative integer" and never sees space_order, so
    the run completes, the absorber leaks, and the reflections look like structure. Two arms built
    the same wrong way even compare bitwise-equal -- which is how it was found (the 2026-09-28
    poststack gate ran W_PML=8 at order 22 and passed).

    Both numbers must appear in the message: "pml too thin" alone makes the reader re-derive the
    threshold.
    """
    g, m = _gm()
    with pytest.raises(ValueError, match=r"pml width=8 < stencil reach 11"):
        MD.MaxwellDevito(g, m, pde_type='cpml', space_order=22,
                         pml=MD.PMLParams(width=8, faces=('x-', 'x+')))


def test_a_pml_exactly_at_the_half_stencil_is_accepted():
    """Threshold is >=, not >. Off by one here would refuse 38 existing constructions in this
    suite (width=6 at order 4 needs 2; width=4 at order 8 needs 4) -- measured, not assumed.

    NOTE this check is GREEN before the guard exists, so it is a regression guard, not a red gate.
    """
    g, m = _gm()
    MD.MaxwellDevito(g, m, pde_type='cpml', space_order=8,
                     pml=MD.PMLParams(width=4, faces=('x-', 'x+')))


@pytest.mark.parametrize("sentinel", [dict(width=0, faces=()), dict(width=1, faces=())])
def test_the_no_absorber_sentinels_stay_exempt(sentinel):
    """`width=0, faces=()` is the honest "no absorbing layer"; `width=1, faces=()` is its
    historical twin (acoustic/forward.py still constructs it). The guard checks only when faces is
    non-empty AND width > 0, so neither may be refused -- a guard that broke them would break the
    very call it protects.

    Also GREEN before the guard exists: a regression guard, not a red gate.
    """
    g, m = _gm()
    MD.MaxwellDevito(g, m, pde_type='cpml', space_order=22,
                     pml=MD.PMLParams(**sentinel))


# ---------------------------------------------------------------------------
# Item 18: the floating alias moves to the single-slot generation (user ruling 2026-09-29).
# Semantics ruled in the same breath: THE ALIAS SERVES THE FORWARD MARCH ONLY; callers that need
# a reverse-time verb name cpml_type2 explicitly. No silent fallback -- a fallback would put the
# library back in the one failure mode refuse_single_slot_fields exists to prevent, where the
# caller believes it has one storage generation and is marching another.
# ---------------------------------------------------------------------------

def test_the_alias_floats_to_the_single_slot_generation():
    """RED GATE 1/3 for item 18. 'cpml' floats to one member of its family (naming ruling
    2026-08-19); type3 needs half the field memory of type2 (measured), so the alias follows.

    Red before the change: the alias still resolves to cpml_type2.
    """
    g, m = _gm()
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml").pde_type == "cpml_type3"
    assert MD.MaxwellDevito(grid=g, materials=m).pde_type == "cpml_type3"        # the default too


def test_the_alias_carries_the_single_slot_storage_generation():
    """RED GATE 2/3. pde_type and storage generation are two tables; moving one without the other
    is exactly the half-engaged state _VARIANT_OF_PDE_TYPE's KeyError exists to prevent.

    Red before the change: _variant is 'type1'.
    """
    g, m = _gm()
    assert MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml")._variant == "type3"


def test_an_explicit_type2_is_still_the_name_for_reverse_time_work():
    """NOT a red gate -- GREEN before the change too, so it proves nothing about engagement.
    It is here as a regression guard: the explicit name must keep its old meaning exactly, because
    the ruling's whole cost model is "reverse-time callers rename to cpml_type2".
    """
    g, m = _gm()
    obj = MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml_type2")
    assert obj.pde_type == "cpml_type2" and obj._variant == "type1"


def test_the_alias_refuses_a_reverse_time_channel_by_name():
    """RED GATE 3/3, and the one that pins the RULED SEMANTICS rather than the table contents.

    A single time slot cannot serve a channel that reads a previous level, so asking for one on
    the alias must RAISE. Red before the change: the alias is type2, which accepts it happily.

    The refusal must name the fix (cpml_type2), not only the fault -- whoever trips this is a user
    whose working code just stopped, and the message is the only thing that tells them the rename.
    """
    g, m = _gm()
    obj = MD.MaxwellDevito(grid=g, materials=m, pde_type="cpml")
    with pytest.raises((NotImplementedError, ValueError), match="cpml_type2"):
        obj.fwd(sparse_injections=None, boundary_extractions=[object()])
