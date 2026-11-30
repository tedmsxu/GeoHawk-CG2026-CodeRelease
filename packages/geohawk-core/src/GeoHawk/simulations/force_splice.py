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

"""WHERE A BODY FORCE ENTERS THE TIME STEP -- the one splice point of the velocity-stress engines
(acoustic_vd, elastic, elastic VTI). FORCE-ORDER-B, user ruling 2026-10-15 ("Contract B").

THE PHYSICS. These engines march a first-order system on a staggered grid. One time step is

    (1) velocity update:  v^{n+1} = v^n + dt * b * div(tau^n)        (b = 1/rho, the buoyancy)
    (2) stress update:    tau^{n+1} = tau^n + dt * C : grad(v^{n+1})  (acoustic_vd: the pressure)

A BODY FORCE f (a point force, or anything else that adds to the velocity row: the residual of a
velocity recording run backwards, the scattered source of a density perturbation) changes the
velocity by dt * b * f / dV, dV the cell volume. In the momentum equation it is one more term of
(1), so it must be in v^{n+1} BEFORE (2) reads it: the stresses feel the force in the SAME step.
That is the order every operator of these engines uses since FORCE-ORDER-B -- the simulation,
the band-save forward and the checkpoint re-march of the reconstruction routes, the reverse
reconstruction, the coupled Born operator and the streaming gradient's adjoint march -- and it is
what the Born operator and the time-domain Jacobian linearise, so the three are one operator family.

Before FORCE-ORDER-B the simulation added a force AFTER the whole step (the stresses felt it one
dt later). That LEGACY order moves force-source data by 10-17 % of the trace peak (measured,
evidence_TX_CELL_AUDIT). It stays reachable only through the private ``dFD['born_source_order'] =
False``, for two internal, self-consistent constructions that were derived on it: the explicit
ordering kernel of the acoustic_vd time-domain Jacobian and the ``_legacy_source_order`` marker of
the elastic one. It is not a user option.

Stress sources (pressure 'p', the moment tensor M_ij) are injected after (2) in both orders: a
stress source is one more term of (2), and that is where (2) ends.

THE STRUCTURAL GATE. :func:`order_step` returns the step with the injections in place and
remembers which terms are velocity-row injections; :func:`require_force_splice`, called at every
Operator site of these engines, raises if the term list carries a velocity-row injection that did
not come through a splice point. A docstring cannot keep a future route from appending a force
after the step; a raise at the operator site can (architect ruling, FORCE-ORDER-B Q2).
"""
from devito import Inc

__all__ = ["force_spliced", "SplicedStep", "order_step", "mark_force_rows",
           "require_force_splice", "force_order"]


def force_spliced(dFD):
    """True (the default) when a body force enters between the velocity and the stress update.

    ``dFD['born_source_order'] = False`` selects the legacy order (force after the whole step);
    only the two internal constructions named in this module's docstring set it."""
    return bool(dFD.get('born_source_order', True))


class force_order:
    """Context manager: march with ``dFD['born_source_order'] = spliced`` inside the block, and
    leave ``dFD`` EXACTLY as it was found afterwards -- the key removed again if it was absent.

    (Restoring with ``dFD.get('born_source_order', False)`` writes False into a dict that had no
    key, which since FORCE-ORDER-B silently pins the engine to the legacy order for every later
    run. That happened: the elastic time-domain Jacobian left its engine pinned that way, and a
    later coupled Born on the same engine refused.)"""

    _ABSENT = object()

    def __init__(self, dFD, spliced):
        self.dFD, self.spliced = dFD, bool(spliced)

    def __enter__(self):
        self.prev = self.dFD.get('born_source_order', self._ABSENT)
        self.dFD['born_source_order'] = self.spliced
        return self

    def __exit__(self, *exc):
        if self.prev is self._ABSENT:
            self.dFD.pop('born_source_order', None)
        else:
            self.dFD['born_source_order'] = self.prev
        return False


class SplicedStep(list):
    """A list of equations that came out of a splice point; ``force_ids`` holds the identities of
    the velocity-row injections it placed (identity, not equality: two structurally equal
    equations built for different fields must not stand in for each other)."""

    def __init__(self, terms=(), force_terms=(), update_terms=()):
        super().__init__(terms)
        self.force_ids = {id(t) for t in force_terms}
        # the step's own update equations (a CPML velocity update adds its memory term with an
        # Inc into the velocity row: that is part of the update, not an injection)
        self.update_ids = {id(t) for t in update_terms}


def _flat(terms):
    """Flatten nested lists / tuples of equations (Devito accepts them nested; the gate must not
    be blind to an injection one list deeper)."""
    out = []
    for t in terms:
        if isinstance(t, (list, tuple)):
            out += _flat(t)
        else:
            out.append(t)
    return out


def mark_force_rows(terms):
    """Declare ``terms`` velocity-row injections that a route has placed BY CONSTRUCTION at the
    velocity/stress boundary (the coupled Born operator's force and scattered-velocity source, the
    gradient adjoint's residual). Their place is fixed by the route's own term-order function,
    which is itself the splice; this only lets :func:`require_force_splice` recognise them."""
    terms = list(terms)
    return SplicedStep(terms, _flat(terms))


def order_step(eqs, k, force_terms, other_terms, dFD, where, *, reads=(),
               v_wrap=((), ()), s_wrap=((), ()), legacy_wrap=((), ())):
    """One time step with its source injections in place.

    eqs         : the step's update equations; ``eqs[:k]`` is the velocity block (1),
                  ``eqs[k:]`` the stress block (2); ``k`` = ws['eqs_velocity_end'].
    force_terms : velocity-row injections; other_terms: stress-row injections.
    reads       : read-only terms that sample the state right after the update equations and
                  before the injections that follow the whole step (the band-save route's band).
    v_wrap, s_wrap : image-face equations (free surface / rigid wall, acoustic_vd) that go
                  around the velocity-row and the stress-row injections in the spliced order;
    legacy_wrap : the same equations as one pair, around all injections, in the legacy order.

    Spliced (default):  eqs[:k] + v_pre + force + v_post + eqs[k:] + reads + s_pre + other + s_post
    Legacy, or no force: eqs + reads + l_pre + force + other + l_post
    A step without a force is built the legacy way in BOTH orders, so a pressure / moment shot is
    bit for bit what it was before FORCE-ORDER-B."""
    force_terms, other_terms, reads = list(force_terms), list(other_terms), list(reads)
    if force_terms and force_spliced(dFD):
        if k is None:
            raise RuntimeError(
                f"{where}: a body force must enter between the velocity and the stress update, "
                f"but this equation builder has not declared that boundary "
                f"(ws['eqs_velocity_end']). Raising rather than splicing at a guessed position: a "
                f"wrong splice would order the injection silently and every gate would still look "
                f"plausible.")
        terms = (list(eqs[:k]) + list(v_wrap[0]) + force_terms + list(v_wrap[1]) + list(eqs[k:])
                 + reads + list(s_wrap[0]) + other_terms + list(s_wrap[1]))
    else:
        terms = (list(eqs) + reads + list(legacy_wrap[0]) + force_terms + other_terms
                 + list(legacy_wrap[1]))
    return SplicedStep(terms, _flat(force_terms), _flat(eqs) + _flat(v_wrap) + _flat(s_wrap)
                       + _flat(legacy_wrap))


def require_force_splice(terms, velocity_fields, where, allowed=(), steps=()):
    """Raise unless every velocity-row INJECTION in ``terms`` (an ``Inc`` whose left-hand side is
    one of ``velocity_fields``) came from a splice point: from one of ``steps`` (lists returned by
    :func:`order_step` / :func:`mark_force_rows`; a step's own update and image-face equations
    count as part of it), or is one of ``allowed`` (update equations of a route that assembles
    its step by hand, e.g. the coupled Born operator's reference and Born blocks).

    ``velocity_fields``: the TimeFunctions / Functions that hold the velocity rows of every state
    the operator marches (reference, Born, adjoint). Called right before ``Operator(terms)``."""
    vel = {id(f) for f in velocity_fields}
    ok = {id(t) for t in _flat(allowed)}
    for s in steps:
        ok |= getattr(s, 'force_ids', set()) | getattr(s, 'update_ids', set())
    bad = []
    for t in _flat(terms):
        if not isinstance(t, Inc) or id(t) in ok:
            continue
        lhs = getattr(t, 'lhs', None)
        fn = getattr(lhs, 'function', None)
        if fn is not None and id(fn) in vel:
            bad.append(t)
    if bad:
        raise RuntimeError(
            f"{where}: {len(bad)} velocity-row injection(s) reach this operator without going "
            f"through the force splice point (GeoHawk.simulations.force_splice.order_step). A body "
            f"force must enter between the velocity and the stress update in EVERY route "
            f"(FORCE-ORDER-B); an injection appended after the step marches a different system. "
            f"First offender: {bad[0]}")
