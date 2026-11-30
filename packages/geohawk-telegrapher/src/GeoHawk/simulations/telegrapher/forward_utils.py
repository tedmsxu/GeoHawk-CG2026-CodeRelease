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

"""Physics of the telegrapher engine: the damped (lossy) wave equation for one electric-field
component, the simplest model of a GPR pulse travelling through a conductive ground.

This file is the "physics layer" of the telegrapher engine. It says WHAT is solved: the
equation, the materials, the absorbing sponge at the edges and how a source enters. The time
loops that run it are in telegrapher/forward_propagators.py, and the class you call is
TelegrapherDevito in telegrapher/forward.py. Work through the tutorial
tutorials/telegrapher/forward.py first. This is the simplest engine of the library and the best one to start reading.

Physics
-------
One component of the electric field, E (V/m), obeys the telegrapher equation

    mu * eps * d2E/dt2 + mu * sigma * dE/dt - Laplacian(E) = S

    eps    permittivity, F/m   (eps = eps_r * eps_0, with eps_0 = 8.854e-12 F/m)
    mu     magnetic permeability, H/m   (usually mu_0 = 4 * pi * 1e-7 H/m)
    sigma  electrical conductivity, S/m
    S      the source, in the units of Laplacian(E), V/m^3

Without sigma this is the ordinary wave equation with speed v = 1 / sqrt(mu * eps) (m/s). The
sigma term removes energy at a rate proportional to dE/dt: it is the attenuation of a radar
pulse in wet or clay-rich (conductive) soil. "Telegrapher" is the historical name: the same
equation describes a signal on a long, lossy telegraph cable.

Grid: E and the three materials sit on the same grid nodes (a "collocated" grid, with no
staggering; see glossary: *collocated grid*). An axis of length 1 is dropped, so a (nx, 1, nz)
grid is solved as a 2-D problem in x and z.

Time update (derived in build_telegrapher_workspace). With A = mu * eps, B = mu * sigma and
P = A + B * dt, one time step is

    E[n+1] = ( A * (2 E[n] - E[n-1]) + B * dt * E[n] + dt^2 * Laplacian(E[n]) + dt^2 * S ) / P

The source term dt^2 * S / P is added to E[n+1] by a separate injection step, with the factor
from injection_scaling.

Edges: the model is wrapped in a "sponge", an artificial conductivity that is added to sigma
and grows smoothly towards the outer faces, so that waves are damped before they reach the
edge of the grid (see glossary: *sponge*). A
sponge is simpler than the CPML of the other engines but reflects more. The reflection
coefficient pml_R0 you ask for is only a design target, not a guaranteed result.

How thick must the sponge be? Thicker than a CPML. The sponge reflects because its
conductivity changes within a short distance, like any change of material: a thin sponge
changes it within a wavelength or two and reflects noticeably (more at grazing incidence than
at normal incidence), and no grid refinement removes that reflection. Choose PMLParams.width
(in cells) from the WAVELENGTH at the peak frequency in the material next to the edge. Measured
in tutorials/telegrapher/forward.py (section 6, "The sponge needs room", and the summary in
section 9): a 2 m sponge (the CPML thickness of the Maxwell tutorial) left a reflection of
about 4 %, an 8 m sponge one below the grid error; tutorials/telegrapher/profile_and_hyperbolas.py
uses a sponge 5.3 wavelengths thick.

Contents
--------
MaterialGrid, sponge_damping_profile
    Re-exported from common/forward_utils.py: the same EM materials (eps, mu, sigma) and the same
    sponge as the Maxwell engine, kept in one place for both engines.
VALID_COMPONENTS
    The names of the fields this engine knows: only 'E'.
validate_simulation_inputs
    Refuses any source, receiver or snapshot component other than 'E'.
injection_scaling
    The factor dt^2 / P that turns a source sample into its share of E[n+1].
build_telegrapher_workspace
    Builds the grid, the material arrays, the field E and its update equation.

Why it is done this way
-----------------------
The telegrapher and Maxwell engines belong to the same physics (electromagnetism), so they
share one material class and one sponge builder. Two copies could slowly drift apart and give
the two engines different materials for the same input. Everything numerical beyond that comes
from the shared module devito_utils.

Notes for maintainers
---------------------
Sharing MaterialGrid and the sponge with Maxwell is a user decision of 2026-07-15.
Architecture standard of 2026-07-13 (the same layering as the maxwell, acoustic and elastic
engines). Layering rule: this file imports only containers, devito_utils, mpi_init and
common/forward_utils.py (for the shared EM material and sponge), and NEVER an executor
(a *_propagators.py module) or the user layer.
"""

import numpy as np
from GeoHawk.mpi_init import get_mpi_rank, mpi_print
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, PMLParams, SimulationResult, WavefieldParams,
    WavefieldSliceParams, _as_numpy)
from GeoHawk.simulations.common.forward_utils import MaterialGrid, sponge_damping_profile


# The single scalar field the telegrapher solves for: one Cartesian component of the electric
# field, E (V/m). Every source, receiver and snapshot of this engine must name it.
VALID_COMPONENTS = frozenset({'E'})


def validate_simulation_inputs(sources=None, receivers=None, wavefield_params=()):
    """Check that every source, receiver and snapshot request names the field 'E', the only
    field this engine has.

    Parameters
    ----------
    sources, receivers : AcquisitionPhysicalSpace or None
        The acquisition objects. Only the keys of their `waveforms` dict (the component
        names) are checked here. None skips the check.
    wavefield_params : iterable of (name, WavefieldParams or None) pairs
        Snapshot requests; the `components` of each must be a subset of {'E'}. `name` is used
        only in the error message.

    Raises
    ------
    ValueError
        If any component other than 'E' is requested.

    Why it is done this way
    -----------------------
    The rule "the only field is E" belongs to the physics of this engine, so it lives in the
    physics layer. (The solver used to do these checks inline; they were moved here unchanged.)
    """
    for label, acq in (('sources', sources), ('receivers', receivers)):
        if acq is not None:
            bad = set(acq.waveforms.keys()) - VALID_COMPONENTS
            if bad:
                raise ValueError(f"Invalid {label} component(s) {sorted(bad)}; "
                                 f"the telegrapher solves the scalar field {sorted(VALID_COMPONENTS)}.")
    for name, wp in wavefield_params:
        if wp is not None:
            bad = set(wp.components) - VALID_COMPONENTS
            if bad:
                raise ValueError(f"Invalid component(s) {sorted(bad)} in {name}; "
                                 f"telegrapher fields are {sorted(VALID_COMPONENTS)}.")


def injection_scaling(dt, mu, eps, sigma):
    """The factor that turns one sample of the source S into the change it makes to E^{n+1}.

    Physics
    -------
    The scalar telegrapher equation (a damped wave equation for the electric field E, in V/m) is

        mu*eps * d2E/dt2  +  mu*sigma * dE/dt  -  Laplacian(E)  =  S

    with mu the magnetic permeability (H/m), eps the permittivity (F/m), sigma the conductivity
    (S/m, the absorbing sponge included) and S the source. The engine replaces the two time
    derivatives by differences over one time step dt (s):

        d2E/dt2 ~ (E+ - 2E + E-) / dt^2,      dE/dt ~ (E+ - E) / dt,

    where E+, E and E- are the field at time steps n+1, n and n-1. Multiplying by dt^2 and
    collecting every E+ term on the left gives the update the engine marches, cell by cell:

        P * E+  =  A*(2E - E-)  +  B*dt*E  +  dt^2 * Laplacian(E)  +  dt^2 * S,
        A = mu*eps,   B = mu*sigma,   P = A + B*dt.

    So E+ = (everything on the right) / P, and the source's share of E+ is dt^2 * S / P. That is
    what this function returns: ``dt^2 / P`` (the caller then divides by the cell volume, which
    turns a point source into a source density).

    Why it is done this way
    -----------------------
    An alternative would be to scale the source by ``dt^2 / A``, which is what earlier versions
    of this library did. Where sigma = 0, P = A and the
    two are the same number. In a conductive cell they are not: the old source was too strong by
    the factor P/A = 1 + sigma*dt/eps. That factor is not in the equation; it depends on the time
    step, so the radiated amplitude changed when dt changed (at sigma*dt/eps = 0.1 the old
    amplitude was 10% too large, 5% after halving dt, 2.5% after halving again), and it made
    the forward simulation and its exact adjoint (the "reverse" simulation used for gradients)
    disagree wherever sigma/eps varies between sources and receivers. Dividing by P makes the
    source part of the same update as the rest of the stencil, so no correction is needed
    anywhere else.

    Parameters
    ----------
    dt : float, time step (s).
    mu, eps, sigma : Devito Functions (or numbers) holding mu (H/m), eps (F/m) and the TOTAL
        conductivity (S/m) -- material plus sponge, the same sigma the stencil uses.

    Returns
    -------
    A Devito expression for dt^2 / P. For each point source, P is read at the grid node the
    source is injected into (devito_utils.sample_scale_at_injection_nodes does this, the same
    way on CPU and GPU).

    Pitfalls
    --------
    The REVERSE march that rebuilds a source wavefield backwards in time (loss-free media only)
    keeps ``dt^2 / A``: solving the same update for E- instead of E+ divides by A, not P.

    Notes for maintainers
    ---------------------
    History: changed from dt^2/A to dt^2/P on 2026-10-07 (O141).
    """
    return dt ** 2 / (mu * eps + mu * sigma * dt)


def build_telegrapher_workspace(dFD, grid, materials, sim_dtype, sponge=True):
    """Set up the grid, the material arrays and the time-stepping equation of the telegrapher
    (lossy scalar EM wave) engine.

    Every routine of this engine that marches in time (forward run, boundary-band saving,
    reconstruction, Born) calls this function, so they all solve exactly the same discrete
    equation.

    Physics
    -------
    One electric-field component E (V/m) obeys the damped wave equation

        mu * eps * d2E/dt2 + mu * sigma * dE/dt - Laplacian(E) = S

    with permittivity eps (F/m), permeability mu (H/m) and conductivity sigma (S/m). The
    derivatives are replaced by finite differences:

      * d2E/dt2 ~ (E[n+1] - 2 E[n] + E[n-1]) / dt^2   (centred, second order in time);
      * dE/dt   ~ (E[n+1] - E[n]) / dt                 (one-sided, first order in time);
      * Laplacian(E) by the centred stencil of order FD_space_order in space.

    Writing A = mu * eps and B = mu * sigma, the discrete equation is

        A * (E[n+1] - 2 E[n] + E[n-1]) / dt^2 + B * (E[n+1] - E[n]) / dt - Lap E[n] = 0

    and solving it for E[n+1] gives the update the computer repeats every step:

        E[n+1] * P = A * (2 E[n] - E[n-1]) + B * dt * E[n] + dt^2 * Lap E[n],   P = A + B * dt.

    (Devito's `solve` does this algebra for us.) The source is added afterwards, see
    `scaling_for` below.

    Parameters
    ----------
    dFD : dict
        Numerical settings, built by TelegrapherDevito. Keys read here: 'FD_space_order',
        'FD_time_order' (always 2), 'pml_width' (sponge thickness in cells), 'pml_faces',
        'pml_power', 'pml_R0' (or the older spelling 'pml_R_0'; default 1e-5 if neither is
        given), and optionally 'QC_damp_profile'.
    grid : Grid
        The padded grid: shape (nx, ny, nz) with one axis of length 1 for a 2-D run, spacing
        in m, time step dt in s.
    materials : MaterialGrid
        eps (F/m), mu (H/m) and sigma (S/m) on the padded grid. Not modified.
    sim_dtype : numpy dtype
        float32 or float64, the precision of the simulation.
    sponge : bool
        True (default): add the absorbing sponge (an artificial conductivity that rises
        towards the outer faces) to sigma. False: use the material sigma only. The
        reconstruction routines use False: they run the equation backwards in time, and only
        the loss-free interior equation can be reversed exactly. They never need the sponge
        region itself, because it is overwritten by the saved boundary band.

    Returns
    -------
    dict with keys
        'E'            the field E, a Devito TimeFunction holding three time levels
                       (E[n-1], E[n], E[n+1]);
        'eqs'          a one-element list: the update equation for E[n+1];
        'scaling_for'  a function of the component name that returns the factor
                       dt^2 / P = dt^2 / (mu * eps + mu * sigma * dt), with the TOTAL sigma
                       (see injection_scaling). The source routine multiplies the wavelet by
                       it and by 1/dV (dV = dx * dy * dz, the cell volume) and adds the result
                       to E[n+1], with a plus sign because the wavelet IS the right-hand side S;
        'devito_grid'  the Devito grid over the active (length > 1) axes only;
        'active_dims'  the indices (0, 1, 2 = x, y, z) of those active axes;
        'field_map'    {'E': E}, the component name to field lookup;
        'state_fields' [E], what a checkpoint must store to restart the march;
        'eps_func', 'mu_func', 'sig_func'
                       eps, mu and the TOTAL sigma (material + sponge) as Devito arrays.

    Why it is done this way
    -----------------------
    The one-sided difference for dE/dt keeps the update explicit: E[n+1] appears only once on
    each grid node, so no system of equations has to be solved. The price is that the loss
    term is only first-order accurate in time.

    Pitfalls
    --------
    * Axes of length 1 are dropped: a (nx, 1, nz) grid is solved as a 2-D problem.
    * The source is divided by the same P as the rest of the update, so in a conductive cell
      it is weaker than dt^2 * S / (mu * eps) by the factor 1 / (1 + sigma * dt / eps). That
      is what the discrete equation asks for; it is not an error.
    * With `sponge=True`, the sponge conductivity lies inside the outer `pml_width` cells of
      the padded grid. A source placed there sees that conductivity (previous point), and its
      waves are damped at once.

    * Sources must lie outside the reconstruction band, the strip next to the absorbing
      layer whose values the reverse run replaces by the saved ones; otherwise the source is
      added on top of a value that is already exact and the rebuilt wavefield is wrong. The
      time-domain Jacobian refuses such a source when it rebuilds the source wavefield from
      the band (source_wavefield_route='boundary'): at FD_space_order 4 every source must be
      at least 2 cells inside the model on every axis. This workspace itself does not check.

    Notes for maintainers
    ---------------------
    Extracted verbatim from telegrapher_equation_devito_damp_BC on 2026-07-30, so that the
    forward solver and the boundary-band saver share one copy.
    Boundary-route rule (O138, user ruling): sources must lie outside the reconstruction band;
    the refusal lives with the time-domain Jacobian.
    Source scaling dt^2/(mu*eps) -> dt^2/P on 2026-10-07 (O141). Before it, a source in a
    conductive cell was too strong by the factor 1 + sigma*dt/eps; the excess sigma*dt/eps was
    about 0.2 % at typical GPR parameters, but it depends on them.
    """
    from devito import Grid as DevitoGrid, TimeFunction, Function, Eq, solve

    # --- A. The sponge: an artificial conductivity, zero inside the model and growing as
    #     (depth / width)**pml_power towards each outer face, sized from the local wave impedance
    #     sqrt(mu / eps) and the target reflection pml_R0 (see sponge_damping_profile). It is
    #     ADDED to the material sigma; the caller's materials are never modified.
    #     sponge=False -> material sigma ONLY. This is the reverse-reconstruction operator: the
    #     interior must be the loss-free, exactly time-reversible update, and the absorber region
    #     is overwritten by the saved boundary band anyway. ---
    if sponge:
        pml_R0 = dFD.get('pml_R0', dFD.get('pml_R_0', 1e-5))
        damping = sponge_damping_profile(grid=grid, materials=materials, width=dFD['pml_width'],
                                         faces=dFD['pml_faces'], power=dFD['pml_power'], R0=pml_R0)
        total_sigma = _as_numpy(materials.sigma) + _as_numpy(damping)
    else:
        damping = np.zeros_like(_as_numpy(materials.sigma))
        total_sigma = _as_numpy(materials.sigma).copy()
    if dFD.get('QC_damp_profile', False) and get_mpi_rank() == 0:
        np.save("artificial_conductivity_damping.npy", _as_numpy(damping))
        mpi_print("Saved the artificial conductivity damping profile to "
                  "'artificial_conductivity_damping.npy' for visualization/debugging.")

    # --- B. The Devito grid over the active axes only (length-1 axes are dropped, which is how a
    #     2-D model runs), the three material arrays, and the update equation for E. ---
    active_dims = [i for i, s in enumerate(grid.shape) if s > 1]
    active_shape = tuple(grid.shape[i] for i in active_dims)
    active_spacing = tuple(grid.spacing[i] for i in active_dims)
    active_extent = tuple((s - 1) * d for s, d in zip(active_shape, active_spacing))
    devito_grid = DevitoGrid(shape=active_shape, extent=active_extent, dtype=sim_dtype)

    so = dFD['FD_space_order']
    eps_func = Function(name='epsilon', grid=devito_grid, space_order=so)
    eps_func.data[:] = _as_numpy(materials.epsilon.squeeze(), dtype=sim_dtype)
    mu_func = Function(name='mu', grid=devito_grid, space_order=so)
    mu_func.data[:] = _as_numpy(materials.mu.squeeze(), dtype=sim_dtype)
    sig_func = Function(name='sigma', grid=devito_grid, space_order=so)
    sig_func.data[:] = _as_numpy(np.squeeze(total_sigma), dtype=sim_dtype)

    E = TimeFunction(name='E', grid=devito_grid, time_order=dFD['FD_time_order'], space_order=so)
    pde = mu_func * eps_func * E.dt2 - E.laplace + mu_func * sig_func * E.dt
    stencil = Eq(E.forward, solve(pde, E.forward))

    # The injected waveform IS the right-hand side S of the equation (sign=+1). It must be divided
    # by the SAME number P = mu*eps + mu*sigma*dt that the update divides everything else by --
    # see injection_scaling for why, and for what went wrong when it was divided by mu*eps alone.
    scaling_for = lambda comp: injection_scaling(grid.dt, mu_func, eps_func, sig_func)
    return dict(devito_grid=devito_grid, active_dims=active_dims, E=E, eqs=[stencil],
                field_map={'E': E}, scaling_for=scaling_for,
                eps_func=eps_func, mu_func=mu_func, sig_func=sig_func, state_fields=[E])


__all__ = [
    'MaterialGrid', 'sponge_damping_profile', 'VALID_COMPONENTS', 'validate_simulation_inputs',
    'build_telegrapher_workspace', 'injection_scaling', 'Grid', 'PMLParams', 'SimulationResult',
    'AcquisitionPhysicalSpace', 'WavefieldParams', 'WavefieldSliceParams',
]
