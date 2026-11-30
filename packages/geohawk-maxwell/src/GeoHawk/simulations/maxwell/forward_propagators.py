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

"""The forward time loops of the Maxwell (GPR) engine.

Every function here marches the electric field E (V/m) and the magnetic field H (A/m) through
time, one step dt at a time, on a staggered (Yee) grid. You normally do not call these functions
yourself: you build a ``MaxwellDevito`` engine (``forward.py``) and call its verb
``forward_propagation``, which calls the matching function below. Read
the tutorial ``tutorials/maxwell/forward_tm.py`` and ``forward_utils.py`` (the update
coefficients and the CPML equations) before this file.

Physics
-------
Maxwell's equations with a source current density J (A/m^2) (how J is made from the source
waveform is explained below, under "Source and receivers"):

    mu  dH/dt          = -curl E                       (Faraday)
    eps dE/dt + sig E  =  curl H - J                   (Ampere, with conduction current sig*E)

eps = permittivity (F/m, absolute: eps = eps_r * eps_0), mu = permeability (H/m),
sig = conductivity (S/m). In a 3-D run all six components Ex, Ey, Ez, Hx, Hy, Hz are marched.
In a 2-D "TM" run (grid shape (nx, 1, nz)) only E_w (perpendicular to the plane) and the two
in-plane H components exist, e.g. Ey, Hx, Hz.

Yee grid (glossary: *Yee grid*, *staggered grid*): each component sits half a cell away from the
grid node along its own direction(s): Ex at (i+1/2, j, k), Ey at (i, j+1/2, k), Ez at
(i, j, k+1/2); Hx at (i, j+1/2, k+1/2), and so on. H also lives half a time step away from E.
One time step ("leapfrog") is:

    H[n+1/2] = H[n-1/2] - Ch_b * curl E[n]                     Ch_b = dt / mu
    E[n+1]   = Ce_a * E[n] + Ce_b * curl H[n+1/2]              Ce_a = (2 eps - sig dt) / D
                                                                Ce_b = 2 dt / D,  D = 2 eps + sig dt

Ce_a (dimensionless) is how much of E survives one step (1 when sig = 0); Ce_b (ohm*m) is how
strongly curl H (A/m^2) drives E (V/m); Ch_b (S*m) does the same for curl E (V/m^2) driving H
(A/m). In the CPML solvers the coefficients are stored on the grid NODES; where a staggered
field needs them, Devito uses the average of the neighbouring nodes (the sponge solver instead
computes them directly at each staggered position). The sig*E term is averaged
between levels n and n+1 ("semi-implicit"), which keeps the update stable even in a good
conductor. H is updated first, then E from the NEW H: this order is the algorithm.

Source and receivers. An electric source waveform w is a current MOMENT (A*m) at a point: a
small dipole antenna of length l carrying current I has w = I*l. Dividing by the cell volume
dV = dx*dy*dz (m^3) spreads it over one cell as a current density J = w / dV (A/m^2). At step n
the code adds  -Ce_b * w[n] / dV = -Ce_b * J[n]  to E[n+1] (ohm*m times A/m^2 = V/m; the minus
sign is the -J of Ampere's law). A magnetic source ('Hx' ... 'Hz') has the same form with Ch_b
in place of Ce_b (its waveform is then a magnetic current moment, V*m). Receivers return
*level-indexed* traces: row n of an E trace is E at t = n*dt, row n of an H trace is H at
t = (n - 1/2)*dt (see the TIMING CONVENTION block in maxwell/forward_utils.py).

Boundaries. The grid you pass in is already PADDED with the absorbing layer (glossary: *CPML*,
*padding*); source and receiver coordinates are in metres from the first node of that padded
grid (``MaxwellDevito._padded_acq`` shifts them for you).

Common arguments (used with the same meaning by most functions below)
    dFD        the engine's dictionary of numerical settings (glossary: *dFD*), built by
               ``MaxwellDevito``. Keys read here include 'PDE_type', 'FD_space_order',
               'pml_width', 'pml_faces', 'psi_layout' ('full' or 'slab'), 'time_buffer',
               'source_type', 'devito_opt_options', 'devito_autotune', 'QC_save_compiled_code'.
               'time_buffer' (1 = the single time slot for E and H of pde_type 'cpml_type3') applies to the forward march only.
    grid       ``Grid``: padded shape (nx, ny, nz), spacing (m), nt time steps of dt (s).
    materials  ``MaterialGrid``: epsilon (F/m), mu (H/m), sigma (S/m) on the padded grid.
    sources    ``AcquisitionPhysicalSpace``: source positions (m) and one current-moment
               waveform per component (A*m for 'Ex'/'Ey'/'Ez'), shape (nt, n_sources),
               keyed 'Ex' ... 'Hz'.
    receivers  ``AcquisitionPhysicalSpace``: receiver positions (m) and the components to record.
    sim_dtype  numpy float32 or float64: the precision of the simulation.

Contents
--------
Forward solvers, one per ``pde_type`` (chosen by ``run_forward``):
    maxwell_equations_devito_CPML_type1   3-D, CPML (the standard choice; also type2/type3 storage)
    maxwell_equations_devito_CPML_TM_mode 2-D TM, CPML
    maxwell_equations_devito_CPML_type0   3-D, CPML, older reference version (deprecated)
    maxwell_equations_devito_lossy        3-D, impedance-matched sponge instead of a CPML
    maxwell_equations_devito_without_BC   3-D, no absorbing layer, no conductivity
    run_forward                           picks one of the above from dFD['PDE_type']
Forward runs that also save what a later backward reconstruction needs:
    maxwell_forward_save_band_chunked     forward run that saves the band (effective boundary)
    maxwell_forward_save_checkpoints      forward run that saves a few complete states

Why it is done this way
-----------------------
Born modelling and FWI gradients need the background ("source") wavefield at every time step.
Storing it is impossible at survey size (about 2.3 TB for one 200^3 shot of 4000 steps), so this
file never stores it. Born runs the background and the scattered wavefield side by side in one
time loop. The gradient recomputes the background from *checkpoints* (a few complete saved
states; each segment between two of them is recomputed forward when needed). Imaging and RTM
can instead rebuild it backward in time from a thin *band* of cells saved at every step next to
the absorbing layer. All three routes call the SAME update equations as the forward run, so they
reproduce it exactly (to round-off) rather than approximately.

References
----------
Yee (1966), IEEE Trans. Antennas Propag. 14, 302-307 (the staggered grid).
Roden and Gedney (2000), Microw. Opt. Technol. Lett. 27, 334-339 (CPML).
Taflove and Hagness (2005), Computational Electrodynamics, 3rd ed., Artech House (FDTD for EM).
Baysal, Kosloff and Sherwood (1983), Geophysics 48, 1514-1524 (reverse-time migration).
Plessix (2006), Geophys. J. Int. 167, 495-503 (adjoint-state gradients).
Yang, Gao and Wang (2014), Comput. Geosci. 68, 64-72 (effective-boundary reconstruction).
Griewank and Walther (2000), ACM Trans. Math. Softw. 26, 19-45 (checkpointing).

Notes for maintainers
---------------------
* Architecture 2026-07-13 (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md): this file was the
  FORWARD executor; the reverse-time half (formerly maxwell_devito_adjoint.py) was merged into it
  on 2026-07-31/08-01 (see the banner further down). The telegrapher moved to its own engine
  2026-07-15.
* Layering rule: imports the physics layer (maxwell/forward_utils.py), the engine-independent FDTD
  layer (devito_utils), containers and mpi_init -- never the user layer (maxwell/forward.py).
  What a reverse march needs from a forward run travels as DATA (BoundaryBandParams /
  CheckpointParams stores), not as imports.
* The wavefield-sync Born/gradient block is W1.d/W2.d (2-D TM) and W1.g/W2.g (3-D), 2026-09-04.
"""

import math
import os
import time
import warnings
import numpy as np
from collections.abc import Mapping
from GeoHawk.simulations.injection_coloring import ColoredSparse
from tqdm import tqdm
from devito import (
    Buffer, ConditionalDimension, Constant, Grid as DevitoGrid, Eq, Function, Ge, Inc, Le, NODE,
    Operator, SpaceDimension, SparseTimeFunction, TimeFunction, norm, solve)
from examples.seismic import PointSource, Receiver, TimeAxis
from scipy.constants import epsilon_0 as EPSILON_0
from scipy.constants import mu_0 as MU_0
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, BoundaryBandParams, Grid, PMLParams, WavefieldParams,
    WavefieldSliceParams, _as_numpy)
from GeoHawk.simulations.devito_utils import (
    AsyncChunkReader, AsyncChunkWriter, InteriorSubDomain, PMLFieldRegion, PMLSubDomain,
    build_dft_accumulators, build_pml_field_regions, build_receiver_terms,
    build_slice_chunk_buffers, build_source_terms, check_grid_dispersion, compute_cpml_1d_arrays,
    damping_profile, expand_line_source, gaussian_source_functions, harvest_dft_accumulators,
    material_at_field, mpi_gather_receiver_data, mpi_stitch_wavefield,
    record_rank_local_boxes, run_and_stream, source_payload_dtype, stagger_coordinate_shift)
from GeoHawk.simulations.common.forward_utils import (
    BandSeed, band_receivers, boundary_band_mask, fill_band_manifest, resolve_band_width,
    run_chunked_band_save)
from typing import Optional, Tuple
from devito.finite_differences.finite_difference import transpose as _DV_TRANSPOSE
from GeoHawk.simulations.common.forward_utils import PackedCheckpointStore
from GeoHawk.simulations.devito_utils import local_field_decomposition
from GeoHawk.simulations.maxwell.forward_utils import seed_initial_state, warn_decimated_lossy
from GeoHawk.simulations.maxwell.forward_utils import (
    BW_CI, BW_COMPS, MaterialGrid, STAGGER_AXES_3D, build_maxwell_cpml_setup, build_maxwell_cpml_workspace,
    build_maxwell_cpml_workspace_type1, cpml_type1_field_eqs, cpml_type1_tm_field_eqs,
    cpml_type2_field_eqs, cpml_type2_tm_field_eqs, declare_tm_slab_psi, declare_type1_slab_psi,
    make_update_coeff, maxwell_level_index_traces, maxwell_sponge_array, maxwell_trace_times,
    refuse_single_slot_fields, sponge_damping_profile, sponge_sigma_shifted, uniform_coeff_folding,
    validate_simulation_inputs)
from GeoHawk.simulations.devito_utils import avg2, material_at_stagger
# the source_hilbert option (Hilbert-source direction separation, MAXWELL-HILBERT-SPLIT)
from GeoHawk.simulations.maxwell.direction_separation import (
    _hilbert_source_and_direction_terms, build_hilbert_field_set)


# Which "variant tag" a saved band store gets, per forward solver. A band store (the cells saved
# next to the absorbing layer at every step, for rebuilding the wavefield backward in time) must be
# read back by a backward march that matches the forward that wrote it; the tag is how the reader
# checks that. Solvers not listed here cannot write a band.
# O15.2: ONE mapping from the maxwell PDE name to the band-store variant tag, used by the
# writer (stamp) and the consumer (expect); a third variant added here is automatically an
# identity the reverse checks, instead of a tag the reverse silently adopts.
_MAXWELL_BAND_VARIANT = {'maxwell_equations_CPML_type0': 'type0',
                         'maxwell_equations_CPML_type1': 'type1',
                         'maxwell_equations_CPML_TM_mode': 'tm'}


def maxwell_tm_plane(shape):
    """Find the plane of a 2-D TM model and name its axes.

    A 2-D GPR model is stored as a 3-D grid with exactly one axis of length 1, e.g.
    (nx, 1, nz) for an x-z profile. That singleton axis w is the "invariant" direction: nothing
    changes along it, as for a long line antenna lying along w. The two other axes, j and k, are
    taken in cyclic order after w (x -> y -> z -> x), so that (w, j, k) is a right-handed frame
    and the curl formulas keep their usual signs.

    Parameters
    ----------
    shape : tuple of 3 int
        Grid shape (nx, ny, nz); exactly one entry must be 1.

    Returns
    -------
    active_dims : list of 2 int
        Indices (0, 1, 2 = x, y, z) of the two axes of the plane.
    inv_dim : int
        Index of the singleton (invariant) axis.
    w, j, k : str
        Axis names 'x'/'y'/'z': the invariant axis and its two cyclic successors.

    Raises
    ------
    ValueError
        If the shape does not have exactly one axis of length 1.

    Examples
    --------
    >>> maxwell_tm_plane((50, 1, 40))
    ([0, 2], 1, 'y', 'z', 'x')

    Notes for maintainers
    ---------------------
    ONE place for the plane logic, used by the TM workspace and by the reverse's roster
    expectation (O15.3).
    """
    AX = ('x', 'y', 'z')
    active_dims = [i for i, s in enumerate(shape) if s > 1]
    if len(active_dims) != 2:
        raise ValueError(
            f"2D TM mode needs EXACTLY one singleton axis, got shape {tuple(shape)}. "
            "Build the model as a 3D grid with one axis of length 1, e.g. (NX, 1, NZ).")
    inv_dim = [i for i in range(3) if i not in active_dims][0]
    w = AX[inv_dim]                                   # invariant (out-of-plane) axis
    j, k = {'x': ('y', 'z'), 'y': ('z', 'x'), 'z': ('x', 'y')}[w]   # cyclic successors of w
    return active_dims, inv_dim, w, j, k


def maxwell_tm_components(shape):
    """Names of the three field components of a 2-D TM model, from the grid shape alone.

    In TM mode the electric field points along the invariant axis w (perpendicular to the
    profile) and the magnetic field lies in the plane. The order (E_w, H_j, H_k) is also the
    order in which a saved band store keeps them.

    Parameters
    ----------
    shape : tuple of 3 int
        Grid shape with exactly one axis of length 1.

    Returns
    -------
    tuple of 3 str
        (E_w, H_j, H_k), e.g. ('Ey', 'Hz', 'Hx') for a (nx, 1, nz) grid.

    Examples
    --------
    >>> maxwell_tm_components((50, 1, 40))
    ('Ey', 'Hz', 'Hx')

    Notes for maintainers
    ---------------------
    What the TM consumer EXPECTS a store to hold (O15.3), independent of what the store says.
    """
    _, _, w, j, k = maxwell_tm_plane(shape)
    return (f'E{w}', f'H{j}', f'H{k}')


def tm_type3_refusal(route):
    """The by-name refusal of a 2-D route that pde_type 'tm_cpml_type3' (alias 'tm') cannot serve
    because it needs the previous time level (today: the band save).

    Returns (does not raise) a NotImplementedError whose message says three things: why the route
    cannot run on this generation (a single time slot holds only the current level), what the
    short name 'tm' means now, and the fix (pde_type='tm_cpml_type2'). Wording: the user's
    (2026-10-18, spec TM_CPML_TYPE3 v1.2).

    Parameters
    ----------
    route : str
        The verb or route that refuses, e.g. "boundary_extractions".
    """
    return NotImplementedError(
        f"{route} needs the previous time level; 'tm' now means 'tm_cpml_type3' (single time "
        f"slot); pass pde_type='tm_cpml_type2'.")


def maxwell_band_variant(pde_type_name):
    """Return the band-store variant tag ('type0', 'type1' or 'tm') of an internal solver name.

    Parameters
    ----------
    pde_type_name : str
        The internal name stored in dFD['PDE_type'], e.g. 'maxwell_equations_CPML_type1'.

    Returns
    -------
    str
        'type0', 'type1' or 'tm'; '' for solvers that cannot write a band.
    """
    return _MAXWELL_BAND_VARIANT.get(str(pde_type_name), '')


def build_tm_cpml_workspace(dFD, grid, materials, sim_dtype):
    """Set up the 2-D TM grid, fields, absorbing layer and update equations, in one place.

    Every TM time loop in this file (forward run, checkpoint capture and replay, Born, gradient,
    post-stack RTM) calls this function, so they all march exactly the same discrete equations.

    Physics
    -------
    With w the invariant axis and (j, k) the plane (see ``maxwell_tm_plane``), TM mode keeps
    E_w (V/m), H_j and H_k (A/m). Outside the absorbing layer one leapfrog step is

        H_j[n+1/2] = H_j[n-1/2] - Ch_b * dE_w/dk
        H_k[n+1/2] = H_k[n-1/2] + Ch_b * dE_w/dj
        E_w[n+1]   = Ce_a * E_w[n] + Ce_b * (dH_k/dj - dH_j/dk)

    with Ce_a, Ce_b, Ch_b as in the module docstring. Grid positions: E_w on the nodes, H_j half
    a cell along k, H_k half a cell along j. Inside the CPML each derivative d/dj is replaced by
    (1/kappa_j) d/dj + psi, where psi is a *memory variable* (glossary: *memory variable*): a
    running, exponentially weighted sum of past derivatives that makes outgoing waves decay
    without reflecting. The equations themselves are written by ``cpml_type1_tm_field_eqs`` or
    ``cpml_type2_tm_field_eqs`` in maxwell/forward_utils.py.

    Parameters
    ----------
    dFD : dict
        Engine settings (module docstring, "Common arguments"). Reads 'pml_faces',
        'psi_layout': 'full' (default) keeps the 4 psi arrays on the whole grid;
        'slab' keeps them only in the absorbing slabs (less memory, same physics), and
        'time_buffer': 2 (default) keeps E_w, H_j, H_k on two time slots; 1 keeps them on ONE
        slot (pde_type 'tm_cpml_type3'; forward marches only, see Pitfalls).
    grid : Grid
        Padded grid of shape (nx, 1, nz) or another shape with exactly one singleton axis.
    materials : MaterialGrid
        eps (F/m), mu (H/m), sigma (S/m) on the padded grid.
    sim_dtype : numpy dtype
        float32 or float64.

    Returns
    -------
    dict
        'field_map'       {component name: field}, e.g. {'Ey': ..., 'Hz': ..., 'Hx': ...};
        'state_fields'    every array that must be saved to restart the run (3 fields + psi);
        'eqs'             the update equations, H first, then E;
        'scaling_for'     function: component -> source factor (Ce_b for E, Ch_b for H);
        'devito_grid', 'dim_of', 'active_dims', 'active_shape', 'labels', 'ax_index'
                          the 2-D grid and how its axes map to x, y, z;
        'comps', 'valid_components', 'w', 'space_order', 'variant' (= 'tm');
        'cs', 'psi_layout', 'j', 'k', 'd'  setup pieces that a second field set on the same
                          medium (the Born or adjoint fields) needs.

    Raises
    ------
    ValueError
        If an absorbing face is put on the invariant axis, or 'psi_layout' is not
        'full'/'slab', or 'time_buffer' = 1 is asked for with the full psi layout.

    Pitfalls
    --------
    * With 'time_buffer' = 1 the "now" and "next" levels of a field are the SAME array. The
      leapfrog below reads only the current level, so a forward march is unchanged bit for bit;
      anything that needs the previous level (a backward march, a band save, the Born kernel)
      must not be given this workspace -- those routines refuse single-slot fields
      (``refuse_single_slot_fields``), and the Born, gradient and checkpoint routines build their
      own two-slot workspace instead.

    Notes for maintainers
    ---------------------
    TM analogue of ``build_maxwell_cpml_workspace``. Extracted VERBATIM from the TM forward
    (construction order preserved -- the forward built from this workspace is the same operator)
    so the checkpoint capture/replay/seed path can drive the SAME stencil the forward marches.
    """
    AX = ('x', 'y', 'z')
    active_dims, inv_dim, w, j, k = maxwell_tm_plane(grid.shape)
    Ew_name, Hj_name, Hk_name = maxwell_tm_components(grid.shape)
    valid_components = {Ew_name, Hj_name, Hk_name}

    pml_faces = dFD.get('pml_faces', [])
    bad_faces = [f for f in pml_faces if f[0] == w]
    if bad_faces:
        raise ValueError(
            f"pml_faces {bad_faces} sit on the INVARIANT axis '{w}' (shape {tuple(grid.shape)}). "
            f"2D TM boundaries can only live on the active axes: use faces on "
            f"{sorted({AX[i] for i in active_dims})}.")

    mpi_print(f"Initializing 2D TM Devito Grid (plane = {AX[active_dims[0]]}-{AX[active_dims[1]]}, "
              f"invariant axis = {w}; fields {Ew_name}, {Hj_name}, {Hk_name})...")

    active_shape = tuple(grid.shape[i] for i in active_dims)
    active_spacing = tuple(grid.spacing[i] for i in active_dims)
    labels = tuple(AX[i] for i in active_dims)
    ax_index = {lab: n for n, lab in enumerate(labels)}          # physical label -> Devito axis (0/1)

    # psi storage layout is BASE configuration (D12): 'full' = tm_cpml_type1 (full-grid
    # psi, staircase Inc); 'slab' = tm_cpml_type2 (SubDimension slab psi, per-axis
    # middle-form Inc regions). Same physics, same whole-grid main update; validated against each
    # other at machine precision in workspace test_devito_TM_cpml_type2 (2026-08-19).
    psi_layout = dFD.get('psi_layout', 'full')
    if psi_layout not in ('full', 'slab'):
        raise ValueError(f"psi_layout must be 'full' or 'slab', got {psi_layout!r}.")
    cs = build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype,
                           layout=('slab' if psi_layout == 'slab' else 'staircase'),
                           labels=labels, active_shape=active_shape,
                           active_spacing=active_spacing)
    devito_grid = cs['devito_grid']
    dim_of = cs['dim_of']
    pml_sds, pml_field_regions = cs['pml_sds'], cs['pml_field_regions']
    space_order = cs['space_order']
    Ce_a, Ce_b, Ch_b = cs['Ce_a'], cs['Ce_b'], cs['Ch_b']
    kappa_inv, b_coeffs, c_coeffs = cs['kappa_inv'], cs['b_coeffs'], cs['c_coeffs']

    def d(f, ax):
        """Finite-difference derivative of field `f` along the physical axis `ax` ('x'/'y'/'z').

        The 2-D Devito grid numbers its two axes 0 and 1, so the physical label is first
        translated to the Devito dimension (``dim_of``)."""
        return getattr(f, 'd' + dim_of[ax].name)

    # The 2-D Yee grid: E_w on the nodes of the plane, H_j half a cell along k, H_k half a cell
    # along j (each H sample sits between the two E samples whose difference drives it).
    # time_order=1: two time slots per field, the leapfrog's "now" and "next".
    # SINGLE-SLOT E/H (tm_cpml_type3, dFD['time_buffer'] = 1) is a DECLARATION change and nothing
    # else, exactly as in 3-D cpml_type3: save=Buffer(1) allocates one time slot and the
    # `.forward` spelling of the equations stays as it is. Rewriting the update in place
    # (Eq(H, H + ...)) lets devito fuse loops and read before write (3-D, measured 2026-09-22:
    # ~1000x corruption) -- do not. The leapfrog reads only the current level, so the second
    # slot is storage, not information.
    _single_slot = int(dFD.get('time_buffer', 2)) == 1
    if _single_slot and psi_layout != 'slab':
        raise ValueError(
            f"time_buffer=1 (tm_cpml_type3) is defined on the slab psi layout (type2's); got "
            f"psi_layout={psi_layout!r}.")
    _save = Buffer(1) if _single_slot else None
    Ew = TimeFunction(name=Ew_name, grid=devito_grid, time_order=1, space_order=space_order,
                      staggered=NODE, save=_save)
    Hj = TimeFunction(name=Hj_name, grid=devito_grid, time_order=1, space_order=space_order,
                      staggered=dim_of[k], save=_save)
    Hk = TimeFunction(name=Hk_name, grid=devito_grid, time_order=1, space_order=space_order,
                      staggered=dim_of[j], save=_save)

    if psi_layout == 'slab':
        acc, psi_stores, rec_of_axis, inc_of_axis = declare_tm_slab_psi(cs, w, j, k)
        eqs = cpml_type2_tm_field_eqs(Ew, Hj, Hk, acc, rec_of_axis, inc_of_axis,
                                      Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                                      j, k, d)
    else:
        psi_hj = Function(name=f'psi_h{j}{k}', grid=devito_grid, space_order=space_order,
                          staggered=dim_of[k])
        psi_hk = Function(name=f'psi_h{k}{j}', grid=devito_grid, space_order=space_order,
                          staggered=dim_of[j])
        psi_ej = Function(name=f'psi_e{w}{j}', grid=devito_grid, space_order=space_order, staggered=NODE)
        psi_ek = Function(name=f'psi_e{w}{k}', grid=devito_grid, space_order=space_order, staggered=NODE)
        psi_stores = [psi_hj, psi_hk, psi_ej, psi_ek]

        eqs = cpml_type1_tm_field_eqs(Ew, Hj, Hk, psi_ej, psi_ek, psi_hj, psi_hk,
                                       Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                                       pml_sds, pml_field_regions, ax_index, j, k, d)

    field_map = {Ew_name: Ew, Hj_name: Hj, Hk_name: Hk}
    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b
    state_fields = [Ew, Hj, Hk] + list(psi_stores)

    return {
        'devito_grid': devito_grid, 'dim_of': dim_of, 'field_map': field_map,
        'state_fields': state_fields, 'eqs': eqs, 'scaling_for': scaling_for,
        'active_dims': active_dims, 'active_shape': active_shape,
        'labels': labels, 'ax_index': ax_index,
        'comps': (Ew_name, Hj_name, Hk_name), 'valid_components': valid_components,
        'w': w, 'space_order': space_order, 'variant': 'tm',        # W1.d (2026-09-03): the setup pieces a SECOND field set on the same medium needs
        # (the streaming Born forward's Born fields); additive keys, nothing above reads them.
        'cs': cs, 'psi_layout': psi_layout, 'j': j, 'k': k, 'd': d,
    }


def maxwell_equations_devito_CPML_TM_mode(
    dFD: dict,
    grid: Grid,
    materials: MaterialGrid,
    sources: AcquisitionPhysicalSpace = None,
    receivers: AcquisitionPhysicalSpace = None,
    boundary_wavefield_params=None,
    record_wavefield_params: WavefieldParams = None,
    record_wavefield_slices_params: WavefieldSliceParams = None,
    source_wavefield_params: WavefieldParams = None,
    frequency_wavefield_params=None,
    sim_dtype=np.float32,
) -> None:
    """Run one 2-D GPR simulation (TM mode, conductive ground, CPML absorbing layer) and return
    the receiver traces.

    The plane is whichever two axes of the 3-D ``grid`` are longer than 1; the third, of length 1,
    is the invariant axis w (see ``maxwell_tm_plane``). TM mode keeps the electric field
    perpendicular to the plane, E_w, plus the two in-plane magnetic components. A (nx, 1, nz)
    model therefore propagates **Ey, Hx, Hz** -- the same component names the 3-D solvers use,
    so a 2-D TM run and a 3-D thin-slab run are directly comparable (identical polarity,
    amplitude and receiver/wavefield keys). This is the usual 2-D GPR approximation of a long
    antenna lying perpendicular to the profile.

    Physics
    -------
    The leapfrog update of ``build_tm_cpml_workspace``, with the coefficients (identical to the
    3-D lossy/CPML solvers)

        Ce_a = (2*eps - sig*dt) / (2*eps + sig*dt)      # == 1 when sigma == 0
        Ce_b = 2*dt / (2*eps + sig*dt)
        Ch_b = dt / mu

    The field equations, the staggering, and the split into "one update over the whole grid" plus
    "a small CPML correction added in the absorbing layer only" come from
    ``cpml_type1_tm_field_eqs`` (or the slab variant) in maxwell/forward_utils.py.

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". Sources and receivers may use only the
        three TM components (e.g. 'Ey', 'Hx', 'Hz').
    boundary_wavefield_params : BoundaryBandParams, optional
        If given, run the band-saving forward instead (``maxwell_forward_save_band_chunked``)
        and return None. Cannot be combined with receivers or snapshots in the same run.
    record_wavefield_params : WavefieldParams or list of them, optional
        Full-plane snapshots at chosen time steps.
    record_wavefield_slices_params : must be None
        Slices are a 3-D idea; a 2-D TM field already IS a slice.
    source_wavefield_params : WavefieldParams, optional
        Snapshots of the source wavefield, streamed like ``record_wavefield_params``.
    frequency_wavefield_params : optional
        Settings for an on-the-fly Fourier transform (glossary: *DFT (on-the-fly)*) of the
        wavefield at chosen frequencies; the result is handed back through dFD['_memory_sink'].

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Receiver traces, ``.waveforms[comp]`` of shape (nt, n_receivers), level-indexed (row n of
        an E trace = E at t = n*dt, in V/m; of an H trace = H at t = (n - 1/2)*dt, in A/m).
        None if there are no receivers or on the band-saving path.

    Raises
    ------
    ValueError
        A component that is not one of the three TM fields; an absorbing face on the
        invariant axis (the engine would pad the singleton axis); a band save combined with
        receivers or snapshots.
    NotImplementedError
        If ``record_wavefield_slices_params`` is given; or a band save
        (``boundary_wavefield_params``) on pde_type 'tm_cpml_type3' (alias 'tm'): the band save
        carries the fields across chunks and needs two time levels, so the refusal names the
        fix, pde_type='tm_cpml_type2' (its cause is the shared single-slot refusal).

    Pitfalls
    --------
    * ``pml_faces`` name PHYSICAL faces of the two ACTIVE axes, e.g. ('x-', 'x+', 'z-', 'z+') for a
      (nx, 1, nz) model.
    * The source waveform is a current moment (A*m), divided by dV = dx*dy*dz to give the current
      density and multiplied by Ce_b: the spacing of the singleton axis still enters the source
      strength.
    """
    t_start = time.time()
    rank = get_mpi_rank()

    ###########################################################
    # --- A/B/E. Plane resolution, Devito grid/CPML, fields and equations ---
    #     (shared with the checkpoint capture/replay path -- one workspace)
    ###########################################################
    ws = build_tm_cpml_workspace(dFD, grid, materials, sim_dtype)
    AX = ('x', 'y', 'z')
    active_dims = ws['active_dims']
    w = ws['w']
    Ew_name, Hj_name, Hk_name = ws['comps']
    valid_components = ws['valid_components']
    devito_grid = ws['devito_grid']

    for label, acq in (('sources', sources), ('receivers', receivers)):
        if acq is not None:
            for comp in acq.waveforms.keys():
                if comp not in valid_components:
                    raise ValueError(
                        f"Invalid {label} component '{comp}'. With shape {tuple(grid.shape)} the "
                        f"invariant axis is '{w}', so the 2D TM fields are {sorted(valid_components)}.")
    _rec_entries = (record_wavefield_params if isinstance(record_wavefield_params, (list, tuple))
                    else ([record_wavefield_params] if record_wavefield_params is not None else []))
    for name, wp in ([(f'record_wavefield_params[{i}]', e) for i, e in enumerate(_rec_entries)]
                     + [('source_wavefield_params', source_wavefield_params)]):
        if wp is not None:
            for comp in wp.components:
                if comp not in valid_components:
                    raise ValueError(f"Invalid component '{comp}' in {name}. "
                                     f"The 2D TM fields are {sorted(valid_components)}.")
    if record_wavefield_slices_params is not None:
        raise NotImplementedError(
            "record_wavefield_slices_params is a 3D construct (2D slices of a volume). A 2D TM "
            "field IS a slice -- use record_wavefield_params to stream the full plane.")

    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)
    t_A = t_B = time.time()

    ###########################################################
    # --- F. Sources and Receivers ---
    ###########################################################
    field_map = ws['field_map']
    scaling_for = ws['scaling_for']
    eqs = ws['eqs']

    # ---- effective-boundary band save (2026-07-31): the TM specialization of the shared
    #      chunked saver -- 3 components, in-plane 4-edge band (the singleton axis has no
    #      walls), seeds stored unsqueezed at the padded (nx,1,nz) shape. ----
    if boundary_wavefield_params is not None:
        if any(x is not None for x in (receivers, record_wavefield_params,
                                       record_wavefield_slices_params, source_wavefield_params)):
            raise ValueError("TM band save cannot be combined with receivers/snapshots in this "
                             "first version -- run the observation forward separately.")
        try:
            maxwell_forward_save_band_chunked(
                eqs, field_map, ws['state_fields'], grid, devito_grid, sources, dFD,
                boundary_wavefield_params, sim_dtype, scaling_for,
                comps=ws['comps'], active_dims=active_dims, probe_comp=Ew_name)
        except NotImplementedError as exc:
            # tm_cpml_type3: the shared saver's single-slot gate fired (it is reached on purpose,
            # so the band save keeps ONE refusal for every engine generation). Re-raise it with the
            # 2-D fix named, keeping the shared refusal as the cause.
            if int(dFD.get('time_buffer', 2)) == 1 and 'ONE time slot' in str(exc):
                raise tm_type3_refusal("boundary_extractions") from exc
            raise
        return None

    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, active_dims=active_dims, stagger_compensate=True)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid,
                                                       time_range, active_dims=active_dims, stagger_compensate=True)

    ###########################################################
    # --- G. Compilation and Execution ---
    ###########################################################
    # The label follows BOTH storage axes, as in 3-D: psi layout ('full' = type1, 'slab' = type2)
    # AND the E/H time buffer (1 slot = type3). A single-slot run reported as 'type2' would name
    # a generation that was not the one marched.
    _gen = ('type3' if int(dFD.get('time_buffer', 2)) == 1
            else 'type2' if dFD.get('psi_layout', 'full') == 'slab' else 'type1')
    mpi_print(f"Compiling 2D TM CPML ({_gen}) Operator...")
    opt_options = dFD.get('devito_opt_options', {})
    autotune = dFD.get('devito_autotune', ('aggressive', 'runtime'))
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    # ON-THE-FLY DFT: read-only Inc accumulators on the SAME stencil. The TM fields are
    # staggered (Ew on the node of its plane, Hj/Hk on half-nodes), so each accumulator is
    # declared at ITS field's position -- see build_dft_accumulators.
    # the pad is what anchors a strided saved lattice on the MODEL grid rather than on
    # the padded array; without it a stride > 1 is refused rather than silently shifted
    # by (pml_width mod stride) cells
    _pw, _pf = int(dFD.get('pml_width', 0) or 0), tuple(dFD.get('pml_faces', ()) or ())
    _pad = tuple((_pw if f'{ax}-' in _pf else 0, _pw if f'{ax}+' in _pf else 0)
                 for ax in ('x', 'y', 'z'))
    _dft_eqs, _dft_handles = build_dft_accumulators(frequency_wavefield_params, field_map,
                                                    devito_grid, grid, sim_dtype, pad=_pad)
    dFD['_dft_active'] = bool(_dft_eqs)   # the tail of run_and_stream must finish the march
    op = Operator(eqs + src_term + rec_term + _slc_eqs + _dft_eqs, name=f'CPMLTM{_gen}',
                  opt=('advanced', opt_options))

    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        with open(f"compiled_maxwell_operator_2D_CPML_TM_{_gen}.c", "w") as f:
            f.write(str(op.ccode))

    # Optional plane-wave INITIAL CONDITION (field pre-load; for dispersion validation).
    seed_initial_state(field_map, grid, dFD, sim_dtype, active_dims=active_dims)

    run_and_stream(op, grid, devito_grid, field_map, active_dims,
                    record_wavefield_params, None,
                    source_wavefield_params=source_wavefield_params, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers, autotune=autotune)

    if _dft_handles:
        _sink = dFD.get('_memory_sink')
        _harvested = harvest_dft_accumulators(_dft_handles, frequency_wavefield_params, grid)
        if _sink is not None:
            _sink['frequency_streams'] = None if _harvested is None else [_harvested]

    mpi_print(f"Total 2D TM CPML ({_gen}) Simulation Runtime: {time.time() - t_start:.4f} s")

    if receivers is not None:
        return maxwell_level_index_traces(
            mpi_gather_receiver_data(receivers, receivers_devito, active_dims))
    return None


def _refuse_conductivity_in_the_loss_free_update(materials):
    """Refuse a non-zero conductivity in pde_type='no_bc' (maxwell_equations_without_BC).

    The no_bc update has no conductivity term at all, so before this check a lossy model ran
    silently as a loss-free one. The test is EXACT (any sigma != 0, no tolerance): sigma = 0 is
    how a caller says "no loss", and every other value would be ignored.

    Two limits (reviewer, NOBC-SIGMA r1):
    * sigma must be a number or an array (numpy or torch). A Devito Function given as sigma is not
      converted here and fails with a TypeError, not this ValueError.
    * The test is exact on the values as stored. If an object compiled with fast-math has already
      been loaded in this process, the CPU may be flushing denormals to zero (FTZ/DAZ), and a
      sigma made only of denormals (|sigma| < 2.2e-308) can then read as 0 and pass.
    """
    sig = np.asarray(_as_numpy(materials.sigma))
    if np.any(sig != 0):
        nz = int(np.count_nonzero(sig)) if sig.ndim else 1
        raise ValueError(
            f"pde_type='no_bc' got a non-zero conductivity sigma ({nz} of {max(sig.size, 1)} values, "
            f"max |sigma| = {float(np.max(np.abs(sig))):.3e} S/m). no_bc is the loss-free Yee update "
            f"and does not read sigma, so this model would run as if sigma were 0. For a lossy model "
            f"use pde_type='lossy' or 'cpml'; for a loss-free model pass sigma = 0.")


def maxwell_equations_devito_without_BC(
    dFD: dict, 
    grid: Grid, 
    materials: MaterialGrid,
    sources: AcquisitionPhysicalSpace = None, 
    receivers: AcquisitionPhysicalSpace = None, 
    record_wavefield_params: WavefieldParams = None,
    record_wavefield_slices_params: WavefieldSliceParams = None,
    sim_dtype=np.float32
) -> None:
    """Run one 3-D Maxwell simulation with NO absorbing layer and NO conductivity.

    The plain Yee scheme (staggered FDTD) of the module docstring, with sig = 0. A model with any
    non-zero conductivity is REFUSED (ValueError), not run as if it were loss-free (architect ruling,
    2026-10-12): use pde_type 'lossy' or 'cpml' for a lossy model, or pass sigma = 0.

        H[n+1/2] = H[n-1/2] - (dt/mu) curl E[n]
        E[n+1]   = E[n] + (dt/eps) curl H[n+1/2]

    Each line is written as "dH/dt = -(1/mu) curl E" and turned into an update by Devito's
    ``solve``. Outside the grid the fields are zero, so waves reflect from all six faces (hard
    walls): a magnetic wall on the '-' faces and an electric wall on the '+' faces (see
    ``PECParams`` in maxwell/forward.py; declare PECParams for an electric wall everywhere). Useful for checking the bare scheme (e.g. eigenmodes in a closed box); not for
    survey simulations.

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". The grid must have all three axes
        longer than 1. ``materials.sigma`` must be exactly 0 everywhere (the update has no
        conductivity term; any non-zero value is refused).
    record_wavefield_params : WavefieldParams or list of them, optional
        Full-volume snapshots to save at chosen time steps (to disk, or to memory).
    record_wavefield_slices_params : WavefieldSliceParams, optional
        2-D planes cut from the 3-D volume at chosen time steps.

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Level-indexed receiver traces, shape (nt, n_receivers) per component, or None.

    Raises
    ------
    ValueError
        For a non-zero conductivity anywhere in ``materials.sigma`` (no tolerance), for a 2-D grid
        (use the TM solver), or for an unknown component name.

    Pitfalls
    --------
    * Conductivity is not modelled: a model with sigma != 0 is refused, so use 'lossy' or 'cpml'.
    * The source factor is dt/eps (or dt/mu), the loss-free limit of Ce_b = 2 dt/(2 eps + sig dt).
    """
    t_start = time.time()

    # ---------------------------------------------------------
    # 0. Check inputs, dimensionality, and valid components
    # ---------------------------------------------------------
    _refuse_conductivity_in_the_loss_free_update(materials)
    # Fail fast if the grid is not strictly 3D
    if len(grid.shape) != 3 or any(s <= 1 for s in grid.shape):
        raise ValueError(
            f"Expected a 3D grid (all 3 dimensions > 1), but got shape {grid.shape}. "
            "For 2D simulations, please set 'PDE_type' to 'maxwell_equations_CPML_TM_mode' "
            "in your dFD dictionary."
        )

    valid_components = {'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'}

    if sources is not None:
        for comp in sources.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"For 3D mode, sources can only be injected into {valid_components}. Got '{comp}'.")

    if receivers is not None:
        for comp in receivers.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"Invalid receiver component '{comp}'. Must be one of {valid_components}.")

    ###########################################################
    # --- A. Define Devito Grid ---
    ########################################################### 
    mpi_print("Initializing 3D Devito Grid...")

    # Clean, direct mapping now that we guarantee 3D
    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))

    devito_grid = DevitoGrid(shape=grid.shape, extent=active_extent, dtype=sim_dtype)
    x, y, z = devito_grid.dimensions

    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)

    t_A = time.time()
    mpi_print(f"Step A runtime: {t_A - t_start:.6f} s")

    ###########################################################
    # --- B. Define Inverse Material Functions ---
    ########################################################### 
    space_order = dFD.get('FD_space_order', 2)

    mpi_print("Mapping Inverse Material Tensors...")
    # Use Inverse parameters. The halo MUST be the true inverse of free space!
    eps_inv = Function(name='eps_inv', grid=devito_grid, space_order=space_order)
    eps_inv.data_with_halo[:] = 1.0 / EPSILON_0 
    eps_inv.data[:] = 1.0 / _as_numpy(materials.epsilon.squeeze())

    mu_inv = Function(name='mu_inv', grid=devito_grid, space_order=space_order)
    mu_inv.data_with_halo[:] = 1.0 / MU_0 
    mu_inv.data[:] = 1.0 / _as_numpy(materials.mu.squeeze())

    t_B = time.time()
    mpi_print(f"Step B runtime: {t_B - t_A:.6f} s")

    ###########################################################
    # --- C. Define Staggered TimeFunctions and PDEs ---
    ########################################################### 
    mpi_print("Building 3D Staggered Yee Grid Equations (solve)...")

    # 1. Electric Fields (Staggered on the edges of the Yee cell)
    Ex = TimeFunction(name='Ex', grid=devito_grid, time_order=1, space_order=space_order, staggered=x)
    Ey = TimeFunction(name='Ey', grid=devito_grid, time_order=1, space_order=space_order, staggered=y)
    Ez = TimeFunction(name='Ez', grid=devito_grid, time_order=1, space_order=space_order, staggered=z)

    # 2. Magnetic Fields (Staggered on the faces of the Yee cell)
    Hx = TimeFunction(name='Hx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y, z))
    Hy = TimeFunction(name='Hy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, z))
    Hz = TimeFunction(name='Hz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, y))

    # 3. Faraday's Law: dH/dt = -1/mu * curl(E)
    pde_Hx = Eq(Hx.dt, -mu_inv * (Ez.dy - Ey.dz))
    pde_Hy = Eq(Hy.dt, -mu_inv * (Ex.dz - Ez.dx))
    pde_Hz = Eq(Hz.dt, -mu_inv * (Ey.dx - Ex.dy))

    # 4. Ampere's Law: dE/dt = 1/eps * curl(H)
    # Notice the .forward on the H fields to strictly enforce Leapfrog timing!
    pde_Ex = Eq(Ex.dt, eps_inv * (Hz.forward.dy - Hy.forward.dz))
    pde_Ey = Eq(Ey.dt, eps_inv * (Hx.forward.dz - Hz.forward.dx))
    pde_Ez = Eq(Ez.dt, eps_inv * (Hy.forward.dx - Hx.forward.dy))

    # Compile the final discrete stencils
    eqs = [
        Eq(Hx.forward, solve(pde_Hx, Hx.forward)),
        Eq(Hy.forward, solve(pde_Hy, Hy.forward)),
        Eq(Hz.forward, solve(pde_Hz, Hz.forward)),
        Eq(Ex.forward, solve(pde_Ex, Ex.forward)),
        Eq(Ey.forward, solve(pde_Ey, Ey.forward)),
        Eq(Ez.forward, solve(pde_Ez, Ez.forward))
    ]

    t_C = time.time()
    mpi_print(f"Step C runtime: {t_C - t_B:.6f} s")

    ###########################################################
    # --- D. IO Processes: Sources and Receivers ---
    ########################################################### 
    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}

    # Pure (lossless) update coefficient per component: electric sources scale
    # by dt*eps_inv, magnetic sources by dt*mu_inv.
    scaling_for = lambda comp: grid.dt * (eps_inv if comp.startswith('E') else mu_inv)

    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, stagger_compensate=True)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range, stagger_compensate=True)

    t_D = time.time()
    mpi_print(f"Step D runtime: {t_D - t_C:.6f} s")

    ###########################################################
    # --- E. Compilation ---
    ########################################################### 
    mpi_print("Compiling Devito Operator for 3D Maxwell's Equations...")
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    op = Operator(eqs + src_term + rec_term + _slc_eqs) 

    if dFD.get('QC_save_compiled_code', False):
        with open("compiled_maxwell_operator_3D_pure.c", "w") as f:
            f.write(str(op.ccode))

    t_E = time.time()
    mpi_print(f"Step E runtime (Compilation): {t_E - t_D:.6f} s")

    ###########################################################
    # --- F. Execution & Wavefield Streaming ---
    ########################################################### 
    # Optional plane-wave INITIAL CONDITION (field pre-load). Added 2026-08-12: this call
    # was present only in CPML_type1 and CPML_TM_mode, so `fwd(wavefield_injections=[...])`
    # on this propagator was ACCEPTED, recorded in dFD, and silently dropped -- the caller
    # got a well-formed array of exact zeros with no error. Gated by
    # test_maxwell_eigenmode.py::test_every_pde_type_honours_wavefield_injections.
    seed_initial_state(field_map, grid, dFD, sim_dtype)

    run_and_stream(op, grid, devito_grid, field_map, [0, 1, 2],
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params=None, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers)

    t_F = time.time()
    mpi_print(f"Step F runtime (Execution): {t_F - t_E:.6f} s")

    if receivers is not None:
        return maxwell_level_index_traces(
            mpi_gather_receiver_data(receivers, receivers_devito, [0, 1, 2]))
    return None


def maxwell_equations_devito_lossy(
    dFD: dict,
    grid: Grid,
    materials: MaterialGrid,
    sources: AcquisitionPhysicalSpace = None,
    receivers: AcquisitionPhysicalSpace = None,
    record_wavefield_params: WavefieldParams = None,
    record_wavefield_slices_params: WavefieldSliceParams = None,
    sim_dtype=np.float32
) -> None:
    """Run one 3-D Maxwell simulation with an impedance-matched "sponge" absorbing layer instead
    of a CPML.

    Physics
    -------
    A sponge (glossary: *sponge*) adds an artificial electric conductivity sig_s and a magnetic
    conductivity sig_m that grow towards the outer faces. With the "matching" rule

        sig_m / sig_s = mu / eps

    the sponge has the same impedance sqrt(mu/eps) as the medium, so at normal incidence a wave
    enters it without reflecting and then decays. Each field gets its own semi-implicit update,

        E[n+1]   = Ce_a E[n]       + Ce_b curl H[n+1/2]
        H[n+1/2] = Ch_a H[n-1/2]   - Ch_b curl E[n]

    with Ce_a = (2 eps - sig dt)/(2 eps + sig dt), Ce_b = 2 dt/(2 eps + sig dt), where
    sig = (physical sigma averaged onto the E point) + sig_s, and Ch_a, Ch_b the same formulas
    with mu and sig_m. All 12 coefficient arrays are computed directly AT each component's own
    staggered (Yee) position: the sponge with ``sponge_sigma_shifted``, eps and mu with a
    harmonic average and sigma with an arithmetic average of the neighbouring nodes
    (``material_at_stagger``). The physical conductivity creates no magnetic loss.

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". Reads 'pml_width', 'pml_faces',
        'pml_R0' and 'pml_power' for the sponge profile. (0.01 and 3.0 are only fallbacks if the
        keys are missing; through ``MaxwellDevito`` the PMLParams values, e.g. R_0 = 1e-6 by
        default, are always passed.) eps, mu and sigma may each be a full array or a plain
        number (a uniform material is expanded to the grid's shape first).
    record_wavefield_params : WavefieldParams or list of them, optional
        Full-volume snapshots to save at chosen time steps (to disk, or to memory).
    record_wavefield_slices_params : WavefieldSliceParams, optional
        2-D planes cut from the 3-D volume at chosen time steps.

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Level-indexed receiver traces, shape (nt, n_receivers) per component, or None.

    Raises
    ------
    ValueError
        For a 2-D grid or an unknown SOURCE component (receiver components are not checked
        here).

    Why it is done this way
    -----------------------
    Sampling every coefficient at its own staggered point keeps the discrete impedance match
    on the graded profile. Even so, a CPML absorbs better (by about 10-17 dB), because its
    complex coordinate stretch also handles waves arriving at grazing angles.

    Notes for maintainers
    ---------------------
    * This REPLACES an earlier implementation that built 4 NODE coefficient arrays and relied on
      Devito interpolation; that version had a ~25 dB-higher reflection floor and was removed
      (diagnosis and before/after in the workspace note CPML_claude2_boundary_tests.md, section
      3LS, not in the repository). CPML still leads by ~10-17 dB via its coordinate stretch (the
      matched-sponge residual).
    * The base docstring said "Coefficient denominators use the homogeneous eps/mu; correct for
      uniform-medium tests". The code now uses the staggered (harmonic) eps/mu of each cell
      (material_at_stagger, see the comment block in the body), so that sentence no longer
      describes the code; recorded as a library documentation issue in the docs package.
    """
    t_start = time.time()
    rank = get_mpi_rank()

    if len(grid.shape) != 3 or any(s <= 1 for s in grid.shape):
        raise ValueError(f"Expected a 3D grid, but got shape {grid.shape}.")
    valid_components = {'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'}
    if sources is not None:
        for comp in sources.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"For 3D mode, sources must be {valid_components}.")

    # --- A. Devito grid ---
    mpi_print("Initializing 3D Devito Grid (lossy)...")
    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))
    devito_grid = DevitoGrid(shape=grid.shape, extent=active_extent, dtype=sim_dtype)
    x, y, z = devito_grid.dimensions
    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)

    # --- B. Per-component staggered loss coefficients ---
    mpi_print("Pre-computing Yee-staggered impedance-matched damping coefficients")
    # A uniform (scalar) material is expanded to the grid's shape first: the stagger averages below
    # index along each axis, and a scalar has no axis (IndexError before this, reviewer O165-A).
    def _full(name):
        a = _as_numpy(getattr(materials, name))
        return (a if a.ndim else np.broadcast_to(a, tuple(materials.shape))).squeeze()

    eps_arr, mu_arr, sig_e_physical = _full('epsilon'), _full('mu'), _full('sigma')
    pml_width = dFD.get('pml_width', 0)
    pml_faces = dFD.get('pml_faces', [])
    pml_R0 = dFD.get('pml_R0', 0.01)
    pml_power = dFD.get('pml_power', 3.0)
    dt = grid.dt

    def _ab(sigma_total, base):
        """Semi-implicit coefficients a = (2 base - sig dt)/den, b = 2 dt/den,
        with den = 2 base + sig dt.

        ``base`` is eps (for E) or mu (for H); ``sigma_total`` the electric or magnetic loss."""
        den = 2.0 * base + sigma_total * dt
        return (2.0 * base - sigma_total * dt) / den, (2.0 * dt) / den

    # field-component Yee offsets: E on edges, H on faces
    sh_E = {'x': (0.5, 0.0, 0.0), 'y': (0.0, 0.5, 0.0), 'z': (0.0, 0.0, 0.5)}
    sh_H = {'x': (0.0, 0.5, 0.5), 'y': (0.5, 0.0, 0.5), 'z': (0.5, 0.5, 0.0)}

    def _sig(shift):
        """Sponge conductivity (S/m) sampled at the staggered offset ``shift`` (in cells)."""
        return sponge_sigma_shifted(grid, materials, pml_width, pml_faces, pml_power, pml_R0, shift)

    if dFD.get('QC_damp_profile', False) and rank == 0:
        np.save('sponge_damp_E_profile.npy', _sig(sh_E['z']))

    space_order = dFD.get('FD_space_order', 2)
    stag_E = {'x': x, 'y': y, 'z': z}
    stag_H = {'x': (y, z), 'y': (x, z), 'z': (x, y)}

    def _mkF(name, stag, arr):
        """A Devito coefficient array at grid position ``stag``, filled with ``arr``."""
        F = Function(name=name, grid=devito_grid, space_order=space_order, staggered=stag)
        F.data[:] = arr
        return F

    # The coefficient arrays are STAGGERED (that is what keeps the sponge's discrete impedance match
    # sigma_m/sigma_e = mu/eps -- see sponge_sigma_shifted), so the MATERIAL that goes into them must
    # be sampled at the staggered point too. Handing them the NODE eps/mu of the same index displaces
    # the material by half a cell: invisible in a homogeneous model, but it mis-registers every
    # interface for the components staggered ALONG the direction the material varies (for a horizontal
    # interface that is Ez -- the GPR vertical dipole). Measured before this fix: a dx-INDEPENDENT
    # 0.25-1.0 cell shift of the reflection and 7-107% trace error vs the other solvers, converging
    # only at 1st order. See test_devito_material_interface_QC/.
    Ce_a, Ce_b, Ch_a, Ch_b = {}, {}, {}, {}
    for ax in ('x', 'y', 'z'):
        eps_E = material_at_stagger(eps_arr, sh_E[ax], 'harmonic')
        sig_E = material_at_stagger(sig_e_physical, sh_E[ax], 'arithmetic') + _sig(sh_E[ax])
        a, b = _ab(sig_E, eps_E)
        Ce_a[ax] = _mkF(f'Ce_a_{ax}', stag_E[ax], a)
        Ce_b[ax] = _mkF(f'Ce_b_{ax}', stag_E[ax], b)

        mu_H = material_at_stagger(mu_arr, sh_H[ax], 'harmonic')
        eps_H = material_at_stagger(eps_arr, sh_H[ax], 'harmonic')
        # magnetic loss = sponge only (a physical electric sigma does not create a magnetic one),
        # impedance-matched with mu/eps evaluated AT THE H POINT.
        am, bm = _ab(_sig(sh_H[ax]) * (mu_H / eps_H), mu_H)
        Ch_a[ax] = _mkF(f'Ch_a_{ax}', stag_H[ax], am)
        Ch_b[ax] = _mkF(f'Ch_b_{ax}', stag_H[ax], bm)

    # --- C. Staggered fields + PDEs (per-component coefficients, no NODE interp) ---
    Ex = TimeFunction(name='Ex', grid=devito_grid, time_order=1, space_order=space_order, staggered=x)
    Ey = TimeFunction(name='Ey', grid=devito_grid, time_order=1, space_order=space_order, staggered=y)
    Ez = TimeFunction(name='Ez', grid=devito_grid, time_order=1, space_order=space_order, staggered=z)
    Hx = TimeFunction(name='Hx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y, z))
    Hy = TimeFunction(name='Hy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, z))
    Hz = TimeFunction(name='Hz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, y))

    pde_Hx = Eq(Hx.forward, Ch_a['x'] * Hx + Ch_b['x'] * (Ey.dz - Ez.dy))
    pde_Hy = Eq(Hy.forward, Ch_a['y'] * Hy + Ch_b['y'] * (Ez.dx - Ex.dz))
    pde_Hz = Eq(Hz.forward, Ch_a['z'] * Hz + Ch_b['z'] * (Ex.dy - Ey.dx))
    pde_Ex = Eq(Ex.forward, Ce_a['x'] * Ex + Ce_b['x'] * (Hz.forward.dy - Hy.forward.dz))
    pde_Ey = Eq(Ey.forward, Ce_a['y'] * Ey + Ce_b['y'] * (Hx.forward.dz - Hz.forward.dx))
    pde_Ez = Eq(Ez.forward, Ce_a['z'] * Ez + Ce_b['z'] * (Hy.forward.dx - Hx.forward.dy))
    eqs = [pde_Hx, pde_Hy, pde_Hz, pde_Ex, pde_Ey, pde_Ez]

    # --- D. Sources / receivers ---
    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}
    scaling_for = lambda comp: (Ce_b[comp[1]] if comp.startswith('E') else Ch_b[comp[1]])
    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, stagger_compensate=True)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range, stagger_compensate=True)

    # --- E. Compile ---
    mpi_print("Compiling Devito Operator (lossy)...")
    opt_options = dFD.get('devito_opt_options', {})
    autotune = dFD.get('devito_autotune', ('aggressive', 'runtime'))
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    op = Operator(eqs + src_term + rec_term + _slc_eqs, opt=('advanced', opt_options))
    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        with open("compiled_maxwell_operator_3D_lossy.c", "w") as f:
            f.write(str(op.ccode))

    # --- F. Execute ---
    # Optional plane-wave INITIAL CONDITION (field pre-load). Added 2026-08-12: this call
    # was present only in CPML_type1 and CPML_TM_mode, so `fwd(wavefield_injections=[...])`
    # on this propagator was ACCEPTED, recorded in dFD, and silently dropped -- the caller
    # got a well-formed array of exact zeros with no error. Gated by
    # test_maxwell_eigenmode.py::test_every_pde_type_honours_wavefield_injections.
    seed_initial_state(field_map, grid, dFD, sim_dtype)

    run_and_stream(op, grid, devito_grid, field_map, list(range(3)),
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params=None, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers, autotune=autotune)
    mpi_print(f"lossy total runtime: {time.time() - t_start:.3f} s")

    if receivers is not None:
        return maxwell_level_index_traces(
            mpi_gather_receiver_data(receivers, receivers_devito, list(range(3))))
    return None


def maxwell_equations_devito_CPML_type0(
    dFD: dict,
    grid: Grid,
    materials: MaterialGrid,
    sources: AcquisitionPhysicalSpace = None,
    receivers: AcquisitionPhysicalSpace = None,
    record_wavefield_params: WavefieldParams = None,
    record_wavefield_slices_params: WavefieldSliceParams = None,
    sim_dtype=np.float32,
    boundary_wavefield_params: BoundaryBandParams = None,
) -> None:
    """Run one 3-D Maxwell simulation with a CPML absorbing layer -- the older reference version
    ("cpml_type0", deprecated; use ``maxwell_equations_devito_CPML_type1`` for new work).

    Physics
    -------
    The continuous problem solved here is the lossy 3D Maxwell system
    augmented with convolutional perfectly matched layer (CPML) memory
    variables. In the physical domain,

        epsilon * dEx/dt + sigma * Ex = dHz/dy - dHy/dz
        epsilon * dEy/dt + sigma * Ey = dHx/dz - dHz/dx
        epsilon * dEz/dt + sigma * Ez = dHy/dx - dHx/dy

        mu * dHx/dt = dEy/dz - dEz/dy
        mu * dHy/dt = dEz/dx - dEx/dz
        mu * dHz/dt = dEx/dy - dEy/dx

    Inside the CPML regions, each spatial derivative is replaced by a
    stretched-derivative form, and auxiliary memory variables are added:

        epsilon * dEx/dt + sigma * Ex
            = (1 / kappa_y^E) * dHz/dy - (1 / kappa_z^E) * dHy/dz
              + psi_exy - psi_exz
        epsilon * dEy/dt + sigma * Ey
            = (1 / kappa_z^E) * dHx/dz - (1 / kappa_x^E) * dHz/dx
              + psi_eyz - psi_eyx
        epsilon * dEz/dt + sigma * Ez
            = (1 / kappa_x^E) * dHy/dx - (1 / kappa_y^E) * dHx/dy
              + psi_ezx - psi_ezy

        mu * dHx/dt
            = (1 / kappa_z^H) * dEy/dz - (1 / kappa_y^H) * dEz/dy
              + psi_hxz - psi_hxy
        mu * dHy/dt
            = (1 / kappa_x^H) * dEz/dx - (1 / kappa_z^H) * dEx/dz
              + psi_hyx - psi_hyz
        mu * dHz/dt
            = (1 / kappa_y^H) * dEx/dy - (1 / kappa_x^H) * dEy/dx
              + psi_hzy - psi_hzx

    The CPML memory variables satisfy first-order ODEs of the form

        dpsi/dt + a_w * psi = c_w * d(field)/dw

    for w in {x, y, z}. In this implementation those equations are realized
    by the directional auxiliary fields:

        psi_hyx, psi_hzx, psi_eyx, psi_ezx  along x
        psi_hxy, psi_hzy, psi_exy, psi_ezy  along y
        psi_hxz, psi_hyz, psi_exz, psi_eyz  along z

    Outside the PML, kappa = 1 and all psi terms are zero, so the equations
    reduce to the standard lossy Yee-form Maxwell system above.

    Here kappa (dimensionless, >= 1) is the real coordinate stretch of the CPML, a_w (1/s) the
    damping-plus-frequency-shift rate and c_w the matching coefficient; in the discrete scheme
    each psi update is psi[n+1] = b_w psi[n] + c_w d(field)/dw (b_w, c_w from
    ``compute_cpml_1d_arrays``). psi has the units of the derivative it accompanies.

    How the grid is split (the "subdomains", i.e. named parts of the grid):
    - Memory variables psi are updated ONLY in the absorbing slabs (which overlap at edges and
      corners).
    - The plain, fast Yee update runs on the interior part of the grid.
    - The heavier CPML update (kappa-scaled curl plus psi) runs on the absorbing slabs.
    - Keeping the parts separate stops two loops writing the same cell and lets the CPU run
      them in parallel (OpenMP).

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". 3-D grid only.
    record_wavefield_params, record_wavefield_slices_params : optional
        Snapshots / slices at chosen time steps (not with a band save).
    boundary_wavefield_params : BoundaryBandParams, optional
        If given, run the band-saving forward (for a later backward reconstruction) instead of
        an ordinary run. Needs sigma = 0 unless ``allow_lossy`` is set on it. With
        ``boundary_wavefield_params.variant == 'type1'`` the band save marches the type1 equations
        instead of the ones written here.

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Level-indexed receiver traces, shape (nt, n_receivers) per component, or None. On the
        band-saving path: the Ez trace (numpy array of length nt + 1, level-indexed, V/m) at the
        padded-grid node dFD['boundary_probe_idx'], or None if that key is not set.

    Raises
    ------
    ValueError
        For a 2-D grid, an unknown component, a band save with sigma != 0 (without
        ``allow_lossy``), or a band save combined with snapshots or (without a probe) receivers.

    Pitfalls
    --------
    * The 12 psi arrays here carry two time slots each, so this version needs more memory than
      type1, and its checkpoints would have to store twice as much.
    """
    t_start = time.time()
    rank = get_mpi_rank()

    if len(grid.shape) != 3 or any(s <= 1 for s in grid.shape):
        raise ValueError("Expected a 3D grid.")

    valid_components = {'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'}

    if sources is not None:
        for comp in sources.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"For 3D mode, sources can only be injected into {valid_components}. Got '{comp}'.")

    if receivers is not None:
        for comp in receivers.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"Invalid receiver component '{comp}'. Must be one of {valid_components}.")

    ###########################################################
    # --- A. Define Devito Grid and SubDomains ---
    ########################################################### 
    mpi_print("Initializing 3D Devito Grid and SubDomains...")

    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))
    # Shared CPML setup (interior layout: main update on the InteriorSubDomain, double-buffer psi); the field/psi declarations and equations below are what
    # genuinely differs between the variants.
    cs = build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype, layout='interior')
    devito_grid = cs['devito_grid']
    x, y, z = cs['dims']
    space_order, dt = cs['space_order'], cs['dt']
    Ce_a, Ce_b, Ch_b = cs['Ce_a'], cs['Ce_b'], cs['Ch_b']
    kappa_inv, b_coeffs, c_coeffs = cs['kappa_inv'], cs['b_coeffs'], cs['c_coeffs']
    pml_sds, interior_sd = cs['pml_sds'], cs['interior_sd']
    sig_e_arr = cs['sig_e_arr']

    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)
    t_A = t_B = time.time()

    ###########################################################
    # --- D. Define TimeFunctions and Equations ---
    ########################################################### 
    Ex, Ey, Ez = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s) for n, s in zip(['Ex','Ey','Ez'], [x, y, z])]
    Hx, Hy, Hz = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s) for n, s in zip(['Hx','Hy','Hz'], [(y,z), (x,z), (x,y)])]

    # Auxiliary Memory Variables (12 total for 3D Maxwell)
    psi_hx = {'y': TimeFunction(name='psi_hxy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y,z)),
              'z': TimeFunction(name='psi_hxz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y,z))}
    psi_hy = {'x': TimeFunction(name='psi_hyx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x,z)),
              'z': TimeFunction(name='psi_hyz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x,z))}
    psi_hz = {'x': TimeFunction(name='psi_hzx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x,y)),
              'y': TimeFunction(name='psi_hzy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x,y))}

    psi_ex = {'y': TimeFunction(name='psi_exy', grid=devito_grid, time_order=1, space_order=space_order, staggered=x),
              'z': TimeFunction(name='psi_exz', grid=devito_grid, time_order=1, space_order=space_order, staggered=x)}
    psi_ey = {'x': TimeFunction(name='psi_eyx', grid=devito_grid, time_order=1, space_order=space_order, staggered=y),
              'z': TimeFunction(name='psi_eyz', grid=devito_grid, time_order=1, space_order=space_order, staggered=y)}
    psi_ez = {'x': TimeFunction(name='psi_ezx', grid=devito_grid, time_order=1, space_order=space_order, staggered=z),
              'y': TimeFunction(name='psi_ezy', grid=devito_grid, time_order=1, space_order=space_order, staggered=z)}

    eqs = []
    # --- H-Field Update Loop ---
    for sd in pml_sds:
        if sd.axis == 0: # X-boundary
            eqs += [Eq(psi_hy['x'].forward, b_coeffs['x']['H']*psi_hy['x'] + c_coeffs['x']['H']*Ez.dx, subdomain=sd),
                    Eq(psi_hz['x'].forward, b_coeffs['x']['H']*psi_hz['x'] + c_coeffs['x']['H']*Ey.dx, subdomain=sd)]
        if sd.axis == 1: # Y-boundary
            eqs += [Eq(psi_hx['y'].forward, b_coeffs['y']['H']*psi_hx['y'] + c_coeffs['y']['H']*Ez.dy, subdomain=sd),
                    Eq(psi_hz['y'].forward, b_coeffs['y']['H']*psi_hz['y'] + c_coeffs['y']['H']*Ex.dy, subdomain=sd)]
        if sd.axis == 2: # Z-boundary
            eqs += [Eq(psi_hx['z'].forward, b_coeffs['z']['H']*psi_hx['z'] + c_coeffs['z']['H']*Ey.dz, subdomain=sd),
                    Eq(psi_hy['z'].forward, b_coeffs['z']['H']*psi_hy['z'] + c_coeffs['z']['H']*Ex.dz, subdomain=sd)]

    # H-Interior (Fast) — Ch_a = 1 (sig_m = 0)
    eqs += [Eq(Hx.forward, Hx + Ch_b*(Ey.dz - Ez.dy), subdomain=devito_grid.subdomains['interior']),
            Eq(Hy.forward, Hy + Ch_b*(Ez.dx - Ex.dz), subdomain=devito_grid.subdomains['interior']),
            Eq(Hz.forward, Hz + Ch_b*(Ex.dy - Ey.dx), subdomain=devito_grid.subdomains['interior'])]

    # H-PML (Heavy): the CPML form of -curl E, each derivative scaled by 1/kappa and corrected
    # by its memory variable psi (taken at the NEW level, already updated above).
    cur_hx = (kappa_inv['z']['H']*Ey.dz + psi_hx['z'].forward) - (kappa_inv['y']['H']*Ez.dy + psi_hx['y'].forward)
    cur_hy = (kappa_inv['x']['H']*Ez.dx + psi_hy['x'].forward) - (kappa_inv['z']['H']*Ex.dz + psi_hy['z'].forward)
    cur_hz = (kappa_inv['y']['H']*Ex.dy + psi_hz['y'].forward) - (kappa_inv['x']['H']*Ey.dx + psi_hz['x'].forward)
    # H-PML — Ch_a = 1 (sig_m = 0)
    for sd in pml_sds:
        eqs += [Eq(Hx.forward, Hx + Ch_b*cur_hx, subdomain=sd),
                Eq(Hy.forward, Hy + Ch_b*cur_hy, subdomain=sd),
                Eq(Hz.forward, Hz + Ch_b*cur_hz, subdomain=sd)]

    # --- E-Field Update Loop ---
    for sd in pml_sds:
        if sd.axis == 0:
            eqs += [Eq(psi_ey['x'].forward, b_coeffs['x']['E']*psi_ey['x'] + c_coeffs['x']['E']*Hz.forward.dx, subdomain=sd),
                    Eq(psi_ez['x'].forward, b_coeffs['x']['E']*psi_ez['x'] + c_coeffs['x']['E']*Hy.forward.dx, subdomain=sd)]
        if sd.axis == 1:
            eqs += [Eq(psi_ex['y'].forward, b_coeffs['y']['E']*psi_ex['y'] + c_coeffs['y']['E']*Hz.forward.dy, subdomain=sd),
                    Eq(psi_ez['y'].forward, b_coeffs['y']['E']*psi_ez['y'] + c_coeffs['y']['E']*Hx.forward.dy, subdomain=sd)]
        if sd.axis == 2:
            eqs += [Eq(psi_ex['z'].forward, b_coeffs['z']['E']*psi_ex['z'] + c_coeffs['z']['E']*Hy.forward.dz, subdomain=sd),
                    Eq(psi_ey['z'].forward, b_coeffs['z']['E']*psi_ey['z'] + c_coeffs['z']['E']*Hx.forward.dz, subdomain=sd)]

    # E-Interior (Fast)
    eqs += [Eq(Ex.forward, Ce_a*Ex + Ce_b*(Hz.forward.dy - Hy.forward.dz), subdomain=devito_grid.subdomains['interior']),
            Eq(Ey.forward, Ce_a*Ey + Ce_b*(Hx.forward.dz - Hz.forward.dx), subdomain=devito_grid.subdomains['interior']),
            Eq(Ez.forward, Ce_a*Ez + Ce_b*(Hy.forward.dx - Hx.forward.dy), subdomain=devito_grid.subdomains['interior'])]

    # E-PML (Heavy): the CPML form of curl H, built from the NEW H (leapfrog order).
    cur_ex = (kappa_inv['y']['E']*Hz.forward.dy + psi_ex['y'].forward) - (kappa_inv['z']['E']*Hy.forward.dz + psi_ex['z'].forward)
    cur_ey = (kappa_inv['z']['E']*Hx.forward.dz + psi_ey['z'].forward) - (kappa_inv['x']['E']*Hz.forward.dx + psi_ey['x'].forward)
    cur_ez = (kappa_inv['x']['E']*Hy.forward.dx + psi_ez['x'].forward) - (kappa_inv['y']['E']*Hx.forward.dy + psi_ez['y'].forward)
    for sd in pml_sds:
        eqs += [Eq(Ex.forward, Ce_a*Ex + Ce_b*cur_ex, subdomain=sd),
                Eq(Ey.forward, Ce_a*Ey + Ce_b*cur_ey, subdomain=sd),
                Eq(Ez.forward, Ce_a*Ez + Ce_b*cur_ez, subdomain=sd)]

    ###########################################################
    # --- E. Sources and Receivers ---
    ###########################################################
    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}

    # Lossy update coefficient per component: electric sources scale by Ce_b,
    # magnetic sources by Ch_b.
    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b

    # --- E'. Effective-boundary band save (source-wavefield reconstruction store) ---
    # When requested, APPEND read-only band receivers to the (unchanged) CPML stencil `eqs` and run
    # the chunked save-band loop. Requires sigma==0 (loss-free -> exactly time-reversible). The
    # normal forward (boundary_wavefield_params is None) is byte-for-byte unchanged.
    if boundary_wavefield_params is not None:
        if np.any(sig_e_arr != 0) and not boundary_wavefield_params.allow_lossy:
            raise ValueError("boundary_wavefield_params currently supports sigma==0 only (loss-free "
                             "-> exactly time-reversible -> machine precision). The reverse operator "
                             "ALREADY carries the conductivity term (Ce_a, parameterized by sigma); "
                             "to enable LOSSY reconstruction, set boundary_wavefield_params.allow_lossy=True "
                             "and validate the sigma*T/eps amplification (paper sec.8-9). Got nonzero conductivity.")
        # Consented to lossy? Then the one thing left to say is how much a DECIMATED store
        # spends of that same budget -- computed, not described.
        warn_decimated_lossy(boundary_wavefield_params, sig_e_arr,
                             _as_numpy(materials.epsilon), grid.nt, grid.dt)
        if record_wavefield_params is not None or record_wavefield_slices_params is not None:
            raise ValueError("boundary_wavefield_params cannot be combined with wavefield snapshots "
                             "(the chunked band-save loop drops intermediate frames).")
        if receivers is not None and dFD.get('boundary_probe_idx') is None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with "
                "sparse_extractions in one run: the chunked driver bypasses the ordinary march. "
                "Run them separately. (Silently dropped until 2026-08-13 -- audit S2#8.)")
        if getattr(boundary_wavefield_params, 'variant', '') == 'type1':  # shared-class field (was cpml_variant)
            # type1 forward for the band-save (single-buffer psi; interior bit-reversible so the
            # reconstruction still reaches machine precision). Build the type1 workspace and feed
            # its eqs/fields to the SAME generic chunked band-save. The standard eqs built above are
            # unused on this path.
            wsc2 = build_maxwell_cpml_workspace(dFD, grid, materials, sim_dtype, variant='type1')
            fwd_trace = maxwell_forward_save_band_chunked(
                wsc2['eqs'], wsc2['field_map'], wsc2['state_fields'], grid, wsc2['devito_grid'],
                sources, dFD, boundary_wavefield_params, sim_dtype, wsc2['scaling_for'],
                rec_idx=dFD.get('boundary_probe_idx'))
        else:
            state_fields = [Ex, Ey, Ez, Hx, Hy, Hz,
                            psi_hx['y'], psi_hx['z'], psi_hy['x'], psi_hy['z'], psi_hz['x'], psi_hz['y'],
                            psi_ex['y'], psi_ex['z'], psi_ey['x'], psi_ey['z'], psi_ez['x'], psi_ez['y']]
            fwd_trace = maxwell_forward_save_band_chunked(
                eqs, field_map, state_fields, grid, devito_grid, sources, dFD,
                boundary_wavefield_params, sim_dtype, scaling_for,
                rec_idx=dFD.get('boundary_probe_idx'))
        mpi_print(f"Total CPML save-band Runtime: {time.time() - t_start:.4f} s")
        return fwd_trace   # forward Ez seismogram at boundary_probe_idx (level-indexed), or None

    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, stagger_compensate=True)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range, stagger_compensate=True)

    ###########################################################
    # --- F. Compilation and Execution (+ optional wavefield streaming) ---
    ###########################################################
    mpi_print("Compiling 3D CPML Operator...")
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    op = Operator(eqs + src_term + rec_term + _slc_eqs)

    # ONLY rank 0 saves the compiled C code to prevent collision
    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        with open("compiled_maxwell_operator_3D_CPML.c", "w") as f:
            f.write(str(op.ccode))

    run_and_stream(op, grid, devito_grid, field_map, [0, 1, 2],
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params=None, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers, autotune=('aggressive', 'runtime'))

    t_end = time.time()
    mpi_print(f"Total CPML Simulation Runtime: {t_end - t_start:.4f} s")

    if receivers is not None:
        return maxwell_level_index_traces(   # [0,1,2] = Ex, Ey, Ez
            mpi_gather_receiver_data(receivers, receivers_devito, [0, 1, 2]))
    return None


def maxwell_equations_devito_CPML_type1(
    dFD: dict,
    grid: Grid,
    materials: MaterialGrid,
    sources: AcquisitionPhysicalSpace = None,
    receivers: AcquisitionPhysicalSpace = None,
    record_wavefield_params: WavefieldParams = None,
    record_wavefield_slices_params: WavefieldSliceParams = None,
    sim_dtype=np.float32,
    boundary_wavefield_params: BoundaryBandParams = None,
    source_wavefield_params: WavefieldParams = None,
    frequency_wavefield_params=None,
) -> None:
    """Run one 3-D GPR simulation (conductive ground, CPML absorbing layer) -- the standard 3-D
    solver -- and return the receiver traces.

    This one function serves three ``pde_type`` names, which differ only in how arrays are
    stored, not in physics: 'cpml_type1' (psi on the whole grid), 'cpml_type2' (psi only in the
    absorbing slabs, dFD['psi_layout'] = 'slab') and 'cpml_type3' = alias 'cpml' (slab psi AND a
    single time slot for E and H, dFD['time_buffer'] = 1). With one time slot this function can
    only march forward; the engine's verbs that need the previous time level (streaming Born and
    gradient, checkpoint capture and replay, reconstruction, time Jacobian) build their own
    two-slot fields for a 'cpml_type3' engine, and only the band save and the frequency Jacobian
    refuse it (the comments of PDE_TYPES in maxwell/forward.py). The equations are
    those of the module docstring, with each derivative d/dw inside the layer replaced by
    (1/kappa_w) d/dw + psi_w (see ``maxwell_equations_devito_CPML_type0`` for the full system).

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". 3-D grid only.
    record_wavefield_params, record_wavefield_slices_params : optional
        Volume snapshots / 2-D slices at chosen time steps.
    boundary_wavefield_params : BoundaryBandParams, optional
        Run the band-saving forward instead (needs sigma = 0 unless ``allow_lossy`` is set).
    source_wavefield_params : WavefieldParams, optional
        Snapshots of the source wavefield.
    frequency_wavefield_params : optional
        On-the-fly Fourier transform of the wavefield at chosen frequencies; the result is handed
        back through dFD['_memory_sink'].

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Level-indexed receiver traces (row n of an E trace = E at t = n*dt, V/m), shape
        (nt, n_receivers) per component; None without receivers. On the band-saving path, the
        Ez probe trace of ``maxwell_forward_save_band_chunked`` or None.

    Raises
    ------
    ValueError
        For a 2-D grid, an unknown component, a bad 'psi_layout', or a band save combined with
        sigma != 0 (without ``allow_lossy``), snapshots, frequency output, or (without a probe)
        receivers.

    Optional extra: dFD['source_hilbert'] = True also marches a second field set driven by the
    Hilbert transform of the source wavelet (a 90-degree phase-shifted copy) and uses it to split
    the recorded Ey into up-going and down-going parts (``build_hilbert_field_set``,
    ``build_direction_receivers`` in maxwell/direction_separation.py).

    Comparison with type0 (for readers who know the older solver)
    -------------------------------------------------------------
    Same physics as ``maxwell_equations_devito_CPML_type0`` (the reference solver); what
    differs is (a) HOW the field update is partitioned across the grid and (b) HOW the CPML
    psi memory is stored.

    type0 : the main Yee update is SPLIT in two. A fast, psi-free, kappa-free stencil runs on
            the carved-out ``interior`` subdomain, and a separate HEAVY stencil
            (kappa_inv * curl + psi) runs on the PML slabs. Two different stencils, and the
            12 psi are DOUBLE-BUFFER ``TimeFunction``s (each carries a time slot).
    type1 : ONE uniform main update over the WHOLE grid carrying the 1/kappa stretch
            (kappa_inv == 1 outside the PML, so the interior is bit-identical to the fast
            Yee update), followed by a cheap additive psi correction (``Inc``) restricted to
            the PML staircase. The 12 psi are SINGLE-BUFFER ``Function``s, updated in place.

    Per component, in the PML the two pieces sum to exactly the type0 update:

        E.forward = Ce_a*E + Ce_b*(kinv*curl(H))            # whole grid
                          + Ce_b*(psi_a - psi_b)            # PML shell only (Inc)

    Interior: kappa_inv == 1.0 exactly and no psi increment is applied, so the result is
    bit-identical to type0. PML: same terms, summed in a slightly different order (the curl
    part and the psi part are accumulated separately), so it is mathematically/physically
    identical but not necessarily bit-identical to type0 there.

    Why this can be faster than type0:
    - The dominant sweep becomes a single full-rectangular stencil over the whole grid -- the
      best case for Devito's loop blocking / vectorization / OpenMP / GPU offload -- instead
      of a carved-out interior subdomain plus 6+ heavy PML slab loops, each with its own
      kappa+psi+curl stencil.
    - What is left on the PML shell is a 2-term add (``Inc``), not a full stencil.
    Cost: the main sweep multiplies each derivative by a (cache-resident, 1D) kappa_inv array
    everywhere, and PML cells are touched twice (main write, then Inc). Both are negligible on
    a bandwidth-bound FDTD kernel, so the net is a small win that grows with the relative PML
    volume. MEASURE it -- on a 400x400 2D grid the same construction gave ~1.08x.

    Why the psi are SINGLE-BUFFER here (the real reason type1 exists):
    A ``Function`` has no time slot, so the 12 psi cost HALF the memory of type0's
    ``TimeFunction`` psi, and -- more importantly -- a checkpoint has to capture only ONE slot
    per psi instead of two. That is what makes the reverse-time machinery affordable:
    source-wavefield reconstruction (G^-1), the exact adjoint propagation G^T
    (in the reconstruction capability), revolve checkpointing and RTM/LSRTM all run on type1,
    and a 716^3 glacier grid fits a 24 GB card with type1 while type0 OOMs.

    Where the psi traffic lives (and why it is not the naive whole-grid version): the psi
    RECURSION runs on the overlapping PML slabs (``pml_sds``) and the psi INCREMENT on the
    non-overlapping PML staircase (``pml_field_regions``), so psi read/write traffic stays
    confined to the PML shell. Applying the 12 psi increments over the whole grid instead
    (relying on psi == 0 in the interior) would pay full-grid read/modify/write traffic per
    psi -- that was the discarded 'gemini' variant. No ``interior`` subdomain is built here:
    the main update is whole-grid.

    Tuning knobs match type0 (``devito_opt_options``, ``devito_autotune``); the defaults
    reproduce the production operator.

    Glossary for this section: a ``TimeFunction`` is a field with time slots, a ``Function`` an
    array without; ``Inc`` is an "add to" equation; "revolve checkpointing" = storing a few
    complete states and recomputing between them; OOM = out of memory on the GPU.
    """
    t_start = time.time()
    rank = get_mpi_rank()

    if len(grid.shape) != 3 or any(s <= 1 for s in grid.shape):
        raise ValueError("Expected a 3D grid.")

    valid_components = {'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'}

    if sources is not None:
        for comp in sources.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"For 3D mode, sources can only be injected into {valid_components}. Got '{comp}'.")

    if receivers is not None:
        for comp in receivers.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"Invalid receiver component '{comp}'. Must be one of {valid_components}.")

    ###########################################################
    # --- A. Define Devito Grid and SubDomains ---
    ###########################################################
    # label follows the psi storage layout: 'full' = type1, 'slab' = type2
    # The label follows BOTH storage axes: psi layout AND the E/H time buffer. Reporting a
    # single-slot run as 'type2' is a provenance defect -- the operator name and every log line
    # would name a generation that was not the one marched.
    _gen = ('type3' if int(dFD.get('time_buffer', 2)) == 1
            else 'type2' if dFD.get('psi_layout', 'full') == 'slab' else 'type1')
    mpi_print(f"Initializing 3D Devito Grid and SubDomains ({_gen})...")

    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))
    # Shared CPML setup (staircase layout: whole-grid main update, single-buffer psi); the field/psi declarations and equations below are what
    # genuinely differs between the variants.
    # psi storage layout (D12 base configuration): 'full' = type1, 'slab' = cpml_type2
    # (SubDimension slab psi + middle-form Inc regions; exp5_type1_T4.py validation).
    psi_layout = dFD.get('psi_layout', 'full')
    if psi_layout not in ('full', 'slab'):
        raise ValueError(f"psi_layout must be 'full' or 'slab', got {psi_layout!r}.")
    cs = build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype,
                                  layout=('slab' if psi_layout == 'slab' else 'staircase'))
    devito_grid = cs['devito_grid']
    x, y, z = cs['dims']
    space_order, dt = cs['space_order'], cs['dt']
    Ce_a, Ce_b, Ch_b = cs['Ce_a'], cs['Ce_b'], cs['Ch_b']
    kappa_inv, b_coeffs, c_coeffs = cs['kappa_inv'], cs['b_coeffs'], cs['c_coeffs']
    pml_sds, pml_field_regions = cs['pml_sds'], cs['pml_field_regions']
    sig_e_arr = cs['sig_e_arr']

    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)
    t_A = t_B = time.time()

    ###########################################################
    # --- D. Define TimeFunctions and Equations ---
    ###########################################################
    # SINGLE-SLOT E/H (the type3 storage generation) is a DECLARATION change and nothing else:
    # save=Buffer(1) allocates one time slot and the `.forward` spelling below stays as it is.
    # Rewriting the update in place instead (Eq(H, H + c*E.dx)) lets devito fuse the loops and
    # read before write -- measured 2026-09-22 at ~1000x corruption. The leapfrog reads only the
    # current level, so the second slot is storage, not information.
    _save = Buffer(1) if int(dFD.get('time_buffer', 2)) == 1 else None
    Ex, Ey, Ez = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s, save=_save) for n, s in zip(['Ex','Ey','Ez'], [x, y, z])]
    Hx, Hy, Hz = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s, save=_save) for n, s in zip(['Hx','Hy','Hz'], [(y,z), (x,z), (x,y)])]

    if psi_layout == 'slab':
        # cpml_type2: the 12 psi live on per-(axis, side) slab Functions; the psi Inc
        # iterates the middle-form regions. Machine-precision-equal to the full layout
        # (NOT bitwise: PML-corner sum order changes) -- gated by test_maxwell_cpml_type2.
        acc, psi_stores, rec_of, inc_of, side_of = declare_type1_slab_psi(cs)
        eqs = cpml_type2_field_eqs((Ex, Ey, Ez), (Hx, Hy, Hz), acc, rec_of, inc_of, side_of,
                                   Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs)
    else:
        # Auxiliary Memory Variables (12 total) -- single-buffer Functions, as in claude.
        psi_hx = {'y': Function(name='psi_hxy', grid=devito_grid, space_order=space_order, staggered=(y,z)),
                  'z': Function(name='psi_hxz', grid=devito_grid, space_order=space_order, staggered=(y,z))}
        psi_hy = {'x': Function(name='psi_hyx', grid=devito_grid, space_order=space_order, staggered=(x,z)),
                  'z': Function(name='psi_hyz', grid=devito_grid, space_order=space_order, staggered=(x,z))}
        psi_hz = {'x': Function(name='psi_hzx', grid=devito_grid, space_order=space_order, staggered=(x,y)),
                  'y': Function(name='psi_hzy', grid=devito_grid, space_order=space_order, staggered=(x,y))}

        psi_ex = {'y': Function(name='psi_exy', grid=devito_grid, space_order=space_order, staggered=x),
                  'z': Function(name='psi_exz', grid=devito_grid, space_order=space_order, staggered=x)}
        psi_ey = {'x': Function(name='psi_eyx', grid=devito_grid, space_order=space_order, staggered=y),
                  'z': Function(name='psi_eyz', grid=devito_grid, space_order=space_order, staggered=y)}
        psi_ez = {'x': Function(name='psi_ezx', grid=devito_grid, space_order=space_order, staggered=z),
                  'y': Function(name='psi_ezy', grid=devito_grid, space_order=space_order, staggered=z)}
        psi_stores = [psi_hx['y'], psi_hx['z'], psi_hy['x'], psi_hy['z'], psi_hz['x'], psi_hz['y'],
                      psi_ex['y'], psi_ex['z'], psi_ey['x'], psi_ey['z'], psi_ez['x'], psi_ez['y']]

        # Field-update equations for the primary (E, H, psi) set. Factored into
        # cpml_type1_field_eqs so the identical stencil can also be applied to a second
        # Hilbert-source field set (source_hilbert) without duplicating the equations.
        eqs = cpml_type1_field_eqs((Ex, Ey, Ez), (Hx, Hy, Hz),
                                 (psi_ex, psi_ey, psi_ez), (psi_hx, psi_hy, psi_hz),
                                 Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                                 pml_sds, pml_field_regions)

    # --- Hilbert-source direction decomposition (opt-in: dFD['source_hilbert']) ---
    # A SECOND field set U_H propagated from f_H = Im(hilbert(f)); same type1 stencil and
    # shared coeffs, but LARGE space_order (halo) for the Hz FIR Hilbert, with fd_order forced
    # to `space_order` so U_H propagates identically to U (=> U_H = H_t[U]). Default off ->
    # none of this is built and the solver is bit-identical to before.
    source_hilbert = dFD.get('source_hilbert', False)
    if source_hilbert:
        so_h = int(dFD.get('hilbert_space_order', 20))
        h_eqs, field_map_H, _state_fields_H = build_hilbert_field_set(
            devito_grid, so_h, Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
            pml_sds, pml_field_regions, fd_order=space_order,
            psi_layout=psi_layout, cs=cs)
        eqs += h_eqs
        Ey_H = field_map_H['Ey']            # the Hz-decomposition + source injection use these below

    ###########################################################
    # --- E. Sources and Receivers ---
    ###########################################################
    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}

    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b

    # --- E'. Effective-boundary band save (source-wavefield reconstruction store), type1 forward ---
    # Same mechanism as the standard solver, using type1's inline eqs/field_map + single-buffer-psi
    # state. Interior is bit-reversible (kappa_inv=1, no psi Inc) -> reconstruction hits machine
    # precision. The chunked band-save carries single-buffer psi Functions in place (isinstance branch).
    if boundary_wavefield_params is not None:
        if np.any(sig_e_arr != 0) and not boundary_wavefield_params.allow_lossy:
            raise ValueError("boundary_wavefield_params currently supports sigma==0 only (loss-free -> "
                             "exactly time-reversible -> machine precision). Set allow_lossy=True to relax.")
        warn_decimated_lossy(boundary_wavefield_params, sig_e_arr,
                             _as_numpy(materials.epsilon), grid.nt, grid.dt)
        if record_wavefield_params is not None or record_wavefield_slices_params is not None:
            raise ValueError("boundary_wavefield_params cannot be combined with wavefield snapshots "
                             "(the chunked band-save loop drops intermediate frames).")
        if receivers is not None and dFD.get('boundary_probe_idx') is None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with "
                "sparse_extractions in one run: the chunked driver bypasses the ordinary march. "
                "Run them separately. (Silently dropped until 2026-08-13 -- audit S2#8.)")
        if frequency_wavefield_params is not None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with "
                "frequency_wavefield_extractions in one run: the chunked driver bypasses the "
                "ordinary march. Run them separately. (Silently dropped until 2026-08-13.)")
        state_fields = [Ex, Ey, Ez, Hx, Hy, Hz] + list(psi_stores)
        fwd_trace = maxwell_forward_save_band_chunked(
            eqs, field_map, state_fields, grid, devito_grid, sources, dFD,
            boundary_wavefield_params, sim_dtype, scaling_for,
            rec_idx=dFD.get('boundary_probe_idx'))
        mpi_print(f"Total CPML (performance-{_gen}) save-band Runtime: {time.time() - t_start:.4f} s")
        return fwd_trace   # forward Ez seismogram at boundary_probe_idx (level-indexed), or None

    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, stagger_compensate=True)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range, stagger_compensate=True)

    if source_hilbert:
        # Inject f_H = Im(hilbert(f)) into the U_H field set and add the down-going / up-going
        # receivers (maxwell/direction_separation.py). Appended in the order of the original
        # inline code: H source terms, then the decomposition Eqs and their receivers.
        src_term_H, dec_eqs, rec_term_dec, rec_dec_devito = _hilbert_source_and_direction_terms(
            sources, sim_dtype, grid, field_map_H, devito_grid, time_range,
            dFD, scaling_for, receivers, Ey, Ey_H, z, so_h)
        src_term += src_term_H
        eqs += dec_eqs
        rec_term += rec_term_dec
        receivers_devito.update(rec_dec_devito)

    ###########################################################
    # --- F. Compilation and Execution (+ optional wavefield streaming) ---
    ###########################################################
    mpi_print(f"Compiling 3D CPML (performance-{_gen}) Operator...")
    opt_options = dFD.get('devito_opt_options', {})
    autotune = dFD.get('devito_autotune', ('aggressive', 'runtime'))
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    # ON-THE-FLY DFT (see build_dft_accumulators): E and H are staggered, so each
    # accumulator is declared at its own field's position.
    # the pad is what anchors a strided saved lattice on the MODEL grid rather than on
    # the padded array; without it a stride > 1 is refused rather than silently shifted
    # by (pml_width mod stride) cells
    _pw, _pf = int(dFD.get('pml_width', 0) or 0), tuple(dFD.get('pml_faces', ()) or ())
    _pad = tuple((_pw if f'{ax}-' in _pf else 0, _pw if f'{ax}+' in _pf else 0)
                 for ax in ('x', 'y', 'z'))
    _dft_eqs, _dft_handles = build_dft_accumulators(frequency_wavefield_params, field_map,
                                                    devito_grid, grid, sim_dtype, pad=_pad)
    dFD['_dft_active'] = bool(_dft_eqs)   # the tail of run_and_stream must finish the march
    op = Operator(eqs + src_term + rec_term + _slc_eqs + _dft_eqs, name=f'CPML{_gen}',
                  opt=('advanced', opt_options))

    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        with open("compiled_maxwell_operator_3D_CPML_type1.c", "w") as f:
            f.write(str(op.ccode))

    # Optional plane-wave INITIAL CONDITION (field pre-load; for dispersion validation).
    seed_initial_state(field_map, grid, dFD, sim_dtype)

    run_and_stream(op, grid, devito_grid, field_map, [0, 1, 2],
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params=source_wavefield_params, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers, autotune=autotune)

    if _dft_handles:
        _sink = dFD.get('_memory_sink')
        _harvested = harvest_dft_accumulators(_dft_handles, frequency_wavefield_params, grid)
        if _sink is not None:
            _sink['frequency_streams'] = None if _harvested is None else [_harvested]

    t_end = time.time()
    mpi_print(f"Total CPML (performance-{_gen}) Simulation Runtime: {t_end - t_start:.4f} s")

    if receivers is not None:
        return maxwell_level_index_traces(
            mpi_gather_receiver_data(receivers, receivers_devito, [0, 1, 2]))
    return None


def maxwell_forward_save_band_chunked(eqs, field_map, state_fields, grid, devito_grid,
                                       sources, dFD, bw, sim_dtype, scaling_for, rec_idx=None,
                                       comps=None, active_dims=None, probe_comp='Ez'):
    """Run a forward simulation that also saves the "band" needed to rebuild the source
    wavefield backward in time later (the effective-boundary method).

    Physics
    -------
    The loss-free Yee update can be run backward exactly: from E[n+1] and H[n+1/2] you can solve
    for E[n] and H[n-1/2]. Only two things spoil this: the absorbing layer (which removes energy)
    and the source. So we save, at EVERY time step, the fields in a thin band of cells just
    inside the absorbing layer (glossary: *band (effective boundary)*), plus the final state
    (the *seed*). The backward march (the reconstruction capability) then runs without the
    absorbing layer, overwrites the band with the saved values each step, and subtracts the
    source again. The band is only a few cells thick (set by the stencil width), so it is far
    smaller than storing every snapshot.

    How it runs: the time loop is cut into blocks of ``bw.n_chunk`` steps. During a block the band
    values stay on the device (the GPU, or the CPU memory in a CPU run; one array of shape (n_chunk, n_band) per component); after each block
    they are copied to a file on disk, while the next block computes. The fields (and the CPML
    memory arrays) are carried from one block to the next. The update equations ``eqs`` are not
    changed: the band is only READ (sampled) at each step.

    Parameters
    ----------
    eqs : list
        The solver's own update equations (from the workspace builders).
    field_map : dict
        {component name: field}; the components saved are ``comps``.
    state_fields : list
        Every array that carries the state from step to step (E/H fields and CPML psi arrays).
    grid : Grid
        Padded grid; nt steps of dt seconds.
    devito_grid : devito Grid
        The grid the fields live on (2-D for TM).
    sources : AcquisitionPhysicalSpace or None
        PADDED point sources (dFD['source_type'] must be 'point').
    dFD : dict
        Engine settings; reads 'pml_width', 'FD_space_order', 'PDE_type', 'pml_faces' and the
        fingerprints 'Grid_fid', 'MaterialGrid_fid', 'source_fid' written into the manifest.
    bw : BoundaryBandParams
        Where and how to store the band (n_chunk, band width, paths). Filled in place: the band
        file, the seed file and a manifest describing the run (components, shape, dt, nt,
        variant ...).
    sim_dtype : numpy dtype
        float32 or float64; also the dtype of the stored band.
    scaling_for : callable
        component -> source factor (Ce_b for E, Ch_b for H), as in the forward solver.
    rec_idx : tuple of 3 int, optional
        Padded-grid node (i, j, k) at which to also record a forward trace of ``probe_comp``.
    comps : sequence of str, optional
        Components to save, in band order. Default: the six 3-D components (BW_COMPS).
    active_dims : sequence of int, optional
        For a 2-D TM grid, the two in-plane axes. Default (0, 1, 2).
    probe_comp : str, default 'Ez'
        Component recorded at ``rec_idx``.

    Returns
    -------
    numpy.ndarray or None
        The forward probe trace at ``rec_idx`` (float64, length nt + 1, level-indexed,
        trace[0] = 0), or None when ``rec_idx`` is None.

    Raises
    ------
    NotImplementedError
        If the fields have a single time slot (pde_type 'cpml_type3', alias 'cpml').
    ValueError
        If dFD['source_type'] is not 'point'.

    Pitfalls
    --------
    * Exact backward reconstruction needs sigma = 0 (backward in time, conduction loss becomes
      amplification). The 3-D solvers refuse a lossy model here unless ``bw.allow_lossy`` is set;
      the 2-D TM solver does not check at this stage, and the refusal then comes later, from
      the backward reconstruction.
    * The source is injected exactly as the forward solver does (-J * C / dV); the backward march
      undoes it with the opposite sign, which is why only point sources are allowed.

    Notes for maintainers
    ---------------------
    has_boundary FORWARD: high-performance band save. APPENDS read-only band receivers
    (interpolate) to the EXISTING CPML stencil `eqs` (the field-update Eqs are byte-for-byte
    unchanged); carries the 18 stateful fields (6 E/H + 12 psi; TM 3 + 4) across blocks. The probe
    uses the same SparseTimeFunction.interpolate sampling as the reverse probe, so forward and
    reconstructed seismograms overlay to machine precision; it is pure read (forward
    bit-identical).
    """
    # The band save carries the 18 stateful fields ACROSS chunk boundaries: every block re-seeds
    # from the previous block's final level while writing the level being marched. Those are two
    # distinct time levels, and under save=Buffer(1) they are the same memory -- the seed would be
    # overwritten by the step that is supposed to consume it, silently and without an exception.
    refuse_single_slot_fields(field_map, "the effective-boundary band save")
    nt = grid.nt
    comps = list(comps) if comps is not None else list(BW_COMPS)
    ci = {c: i for i, c in enumerate(comps)}
    ad = tuple(active_dims) if active_dims is not None else (0, 1, 2)
    a_shape = tuple(grid.shape[i] for i in ad)
    a_spacing = tuple(grid.spacing[i] for i in ad)
    pml_width = dFD.get('pml_width', 0)
    band_width = resolve_band_width(bw, int(dFD.get('FD_space_order', 2)), engine='maxwell')
    n_chunk = min(int(bw.n_chunk), nt)
    mask = boundary_band_mask(a_shape, pml_width, band_width)
    band_rec, n_band, _ = band_receivers(devito_grid, mask, a_spacing, n_chunk, 'bwfwd', comps)
    # FULL 3-axis cell volume, matching build_source_terms' convention exactly (bit-identity).
    vol = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])

    chunk_src, src_full = {}, {}
    if sources is not None:
        if dFD.get('source_type', 'point') != 'point':
            raise ValueError("boundary_wavefield_params requires source_type='point' (re-injected "
                             "symmetrically in reverse -> machine precision)." + f" Got source_type={dFD.get('source_type', 'point')!r}: a source footprint (O107) is not undone by this reverse route.")
        payload_dtype = source_payload_dtype(sources, sim_dtype)      # O108
        for comp, wav in sources.waveforms.items():
            cs = PointSource(dtype=np.float64, name=f'bwsrc_{comp}', grid=devito_grid,
                             time_range=TimeAxis(start=0, step=grid.dt, num=n_chunk),
                             npoint=sources.locations.shape[0])
            cs = ColoredSparse(cs)   # O133: coloured injection (deterministic sums)
            # MX-STAGGER: physical-position registration, as build_source_terms(stagger_compensate=True)
            cs.coordinates.data[:] = (_as_numpy(sources.locations)[:, ad].astype(np.float64)
                                      - stagger_coordinate_shift(field_map[comp], devito_grid, tuple(ad)))
            chunk_src[comp] = cs
            src_full[comp] = _as_numpy(wav, dtype=payload_dtype)

    op_terms = list(eqs)
    for comp in comps:
        op_terms += band_rec[comp].interpolate(expr=field_map[comp].forward)
    for comp, cs in chunk_src.items():
        op_terms += cs.inject(field=field_map[comp].forward,
                              expr=-cs * (material_at_field(scaling_for(comp), field_map[comp])
                                         if comp.startswith('E') else scaling_for(comp)) * vol)
    # optional read-only forward seismogram probe (same sampling as the reverse probe)
    fwd_probe = None
    fwd_trace = None
    if rec_idx is not None:
        fwd_probe = SparseTimeFunction(dtype=np.float64, name='bwfwd_probe', grid=devito_grid, npoint=1, nt=n_chunk)
        fwd_probe.coordinates.data[:] = np.array(
            [[rec_idx[i] * grid.spacing[i] for i in ad]], dtype=np.float64)
        op_terms += fwd_probe.interpolate(expr=field_map[probe_comp].forward)
    op = Operator(op_terms, name='MaxwellForwardSaveBand')

    for f in state_fields:
        f.data[:] = 0.0

    # The marching skeleton (memmap + async writes + block loop + probe) is the SHARED
    # driver; only the six closures below are Maxwell-specific (leapfrog conventions:
    # source/pull rows [0:steps], apply 0..steps-1, slot-0 carry with untouched psi).
    def _load_sources(g, steps):
        # Copy waveform rows g .. g+steps-1 (absolute time steps) into the block's source rows
        # 0 .. steps-1; row t is injected into the level t+1 of the block.
        for comp, cs in chunk_src.items():
            cs.data[:] = 0.0
            cs.data[0:steps, :] = src_full[comp][g:g + steps, :]

    def _zero_receivers():
        # Clear the band and probe buffers before each block.
        for comp in comps:
            band_rec[comp].data[:] = 0.0
        if fwd_probe is not None:
            fwd_probe.data[:] = 0.0

    def _apply(steps):
        # March one block: local steps 0 .. steps-1 produce levels 1 .. steps of the block.
        op.apply(time_m=0, time_M=steps - 1, dt=grid.dt)

    def _pull_band(steps):
        # assemble ONE private (steps, n_comp, n_band) buffer: memmap[g+1:g+steps+1] = buf
        buf = np.empty((steps, len(comps), n_band), dtype=np.dtype(sim_dtype))
        for comp in comps:
            buf[:, ci[comp], :] = np.asarray(band_rec[comp].data)[0:steps]
        return buf

    def _carry_state(steps, more):
        newest = steps % 2
        # Carry state into the next chunk. TimeFunctions (E/H, and standard's double-buffer psi):
        # move the final frame to slot 0. Single-buffer psi Functions (type1): their in-place CPML
        # memory is already the current state -- leave it untouched (resetting it corrupts the PML).
        for f in state_fields:
            if isinstance(f, TimeFunction):
                cval = np.asarray(f.data[newest]).copy()
                f.data[:] = 0.0
                f.data[0] = cval

    fwd_trace = run_chunked_band_save(
        grid=grid, bw=bw, sim_dtype=sim_dtype, n_comp=len(comps), n_band=n_band,
        load_sources=_load_sources, zero_receivers=_zero_receivers, apply_chunk=_apply,
        pull_band=_pull_band, carry_state=_carry_state,
        pull_probe=((lambda steps: np.asarray(fwd_probe.data)[0:steps, 0])  # Ez^{g+t+1}[probe]
                    if rec_idx is not None else None),
        desc="Maxwell forward save-band (chunked, async I/O)")

    # seeds stored UNSQUEEZED at the full padded shape (TM: (n_comp, nx_pad, 1, nz_pad)) --
    # active->padded is a pure reshape (C order, singleton axes only).
    bw.seed_trim = int(dFD.get('pml_width', 0))
    BandSeed.capture([[field_map[c].data[0] for c in comps]], comps, sim_dtype, 1,
                     shape=grid.shape, trim=bw.seed_trim).save(bw.seed_path())
    # O15.2: the manifest records the variant that was MARCHED, stamped by the writer from its
    # own PDE -- never left as whatever the caller's object happened to carry (a bw reused
    # across solvers would have recorded the previous solver's variant). The one caller knob
    # that changes the march is `bw.variant == 'type1'` under the type0 PDE (the band-save
    # forward then runs the type1 workspace, see the dispatcher), and that is what gets recorded.
    _marched = maxwell_band_variant(dFD.get('PDE_type', ''))
    if _marched == 'type0' and getattr(bw, 'variant', '') == 'type1':
        _marched = 'type1'
    bw.variant = _marched
    fill_band_manifest(
        bw,
        components=tuple(comps),                # engine pins the components (band order)
        seed_levels=1,                          # 1st-order E/H leapfrog: one frame per component
        engine='maxwell',                       # store identity (O15)
        fd_order=int(dFD.get('FD_space_order', 2)),
        band_width=band_width, band_points=n_band,
        dtype=np.dtype(sim_dtype),
        shape=tuple(int(s) for s in grid.shape),
        spacing=tuple(float(s) for s in grid.spacing),
        origin=tuple(float(o) for o in grid.origin),
        nt=int(nt), dt=float(grid.dt),
        pml_width=int(pml_width), pml_faces=tuple(dFD.get('pml_faces', [])),
        grid_fid=dFD.get('Grid_fid'), materialgrid_fid=dFD.get('MaterialGrid_fid'),
        source_fid=dFD.get('source_fid'))
    mpi_print(f"  Maxwell effective boundary saved: {n_band} band pts x {nt + 1} levels x "
              f"{len(comps)} comps -> {bw.band_path()}")
    return fwd_trace   # forward Ez seismogram at rec_idx (level-indexed), or None


def _checkpoint_state_kinds(state_fields, full_psi):
    """Tell the checkpoint store how to pack each state array:
    'full', ('psi', axis) or ('raw', shape).

    E and H are stored as whole volumes ('full'). A CPML memory array psi is zero outside the
    absorbing layer, so for the whole-grid psi layout only its slabs along its own axis are
    stored (('psi', axis), no information lost), unless ``full_psi`` asks for whole volumes. In
    the slab layout ('cpml_type2', 'cpml_type3', 'tm_cpml_type2', 'tm_cpml_type3') a psi array already IS a slab and is stored
    as it is (('raw', shape)).

    Notes for maintainers: for a slab psi (a Function on a SubDimension) the 'psi'-kind slab
    EXTRACTION would index a full-grid array that does not exist, and ``full_psi`` cannot apply
    either (its 'full' segments are field_shape-sized).
    """
    def _is_slab(f):
        """True if ``f`` is defined on a slab only (a Devito SubDimension), not the whole grid."""
        return any(getattr(dim, 'is_Sub', False) for dim in getattr(f, 'dimensions', ()))

    def _kind(f):
        """The packing kind of one state array (see the enclosing docstring)."""
        if _is_slab(f):
            return ('raw', tuple(int(s) for s in f.data.shape))
        nm = getattr(f, 'name', '')
        if not full_psi and nm.startswith('psi_'):
            base = nm[:-2] if nm.endswith('_H') else nm
            return ('psi', base[-1])
        return 'full'
    return [_kind(f) for f in state_fields]


def _checkpoint_workspace(dFD, grid, materials, sim_dtype):
    """Build the grid, fields and update equations that the checkpoint routines march.

    3-D: the type1 workspace (pde_type 'cpml_type1'/'cpml_type2'/'cpml_type3'); 2-D: the TM
    workspace. Both are the same equations the ordinary forward run uses, so a recomputed frame
    equals the forward frame bit for bit. Both are always built on TWO time slots. For
    'cpml_type3' that is the type1 builder ignoring 'time_buffer' (measured 2026-10-18 on 3-D:
    capture and replay accepted, bitwise equal to cpml_type2); for 'tm_cpml_type3' the same is
    done here by building from a copy of dFD with 'time_buffer' = 2, so the 2-D and 3-D
    mechanisms are the same. (A single-slot build would also be exact -- devito reads
    ``data[level % 2]`` modulo the number of slots, and capture and replay only march forward;
    measured 2026-10-18 as the inert mutation m2 of TM_CPML_TYPE3 -- so this is a choice of
    parity, not a correctness guard.) The TM extras (``comps``, ``active_shape``,
    ``ax_index``, ``active_dims``) are absent in 3-D, and the callers then use the 3-D
    conventions (Ez frames, full grid.shape, axes x, y, z). Any other solver raises ValueError.
    """
    pde = dFD.get('PDE_type', '')
    if pde == 'maxwell_equations_CPML_type1':
        return build_maxwell_cpml_workspace(dFD, grid, materials, sim_dtype, variant='type1')
    if pde == 'maxwell_equations_CPML_TM_mode':
        return build_tm_cpml_workspace(dict(dFD, time_buffer=2), grid, materials, sim_dtype)
    raise ValueError("checkpoint_extractions is implemented for the 3-D CPML types ('cpml', "
                     "'cpml_type1', 'cpml_type2', 'cpml_type3') and the 2-D 'tm' types only "
                     f"(got {pde!r}).")


def maxwell_forward_save_checkpoints(dFD, grid, materials, sources, receivers, cp, sim_dtype):
    """Run a forward simulation that saves a few complete states ("checkpoints") on the way.

    Checkpointing (glossary: *checkpoint*): instead of storing the wavefield at every one of the
    nt steps, we store the COMPLETE state (all E and H components plus the CPML memory arrays)
    at about n_checkpoints evenly spaced levels, levels = round(i * nt / n_checkpoints). Any
    later time level can then be recomputed by restarting from the nearest earlier checkpoint
    and marching forward (the reconstruction capability). Memory: n_checkpoints states instead of
    nt snapshots; cost: at most one extra segment of forward steps per requested frame.

    The march uses the same equations as the normal forward run; stopping between blocks of
    steps does not change any number, so every recomputed frame equals the forward frame bit for
    bit.

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments". 3-D pde_type 'cpml_type1', 'cpml_type2',
        'cpml_type3' (alias 'cpml') or 2-D TM only.
    cp : CheckpointParams
        n_checkpoints (None: ~sqrt(nt)), backend ('ram': keep the store on the ``cp`` object, use
        it in the same Python process; 'disk': write it as a memory-mapped file under
        cp.directory), full_psi. Filled in place with the store and the level table.

    Returns
    -------
    AcquisitionPhysicalSpace or None
        Level-indexed receiver traces over the whole record, or None without receivers.

    Notes for maintainers
    ---------------------
    CHECKPOINT-CAPTURE forward (two-phase checkpointing, 2026-07-31): packs the state (E/H at
    slot level%2 + psi) into a PackedCheckpointStore attached to the ``cp`` manifest.
    The reconstruction capability later restores any level and forward-recomputes inside
    its segment.
    """
    ws = _checkpoint_workspace(dFD, grid, materials, sim_dtype)
    fm, sf, dg = ws['field_map'], ws['state_fields'], ws['devito_grid']
    active_dims = ws.get('active_dims')                # TM: the 2 in-plane axes; type1: None
    nt = int(grid.nt)
    c = int(cp.n_checkpoints) if cp.n_checkpoints else max(1, int(np.ceil(np.sqrt(nt))))
    levels = sorted(set(int(round(i * nt / c)) for i in range(c)))          # in [0, nt)
    _fshape = tuple(ws.get('active_shape') or grid.shape)
    store = PackedCheckpointStore(
        n_slots=len(levels), state_kinds=_checkpoint_state_kinds(sf, cp.full_psi),
        field_shape=_fshape,
        pml_width=int(dFD.get('pml_width', 0)),
        pml_faces=list(dFD.get('pml_faces', [])), dtype=sim_dtype,
        backend=cp.backend, directory=cp.directory,
        axis_index=ws.get('ax_index'),
        decomposition=local_field_decomposition(sf[0], _fshape))
    time_range = TimeAxis(start=0, step=grid.dt, num=nt)
    src_term = build_source_terms(sources, fm, dg, time_range, grid, dFD,
                                   ws['scaling_for'], sim_dtype, active_dims=active_dims, stagger_compensate=True)
    rec_term, receivers_devito = ([], None)
    if receivers is not None:
        rec_term, receivers_devito = build_receiver_terms(receivers, fm, dg, time_range,
                                                          active_dims=active_dims, stagger_compensate=True)
    op = Operator(ws['eqs'] + src_term + rec_term, name='MaxwellCheckpointCapture')
    for f in sf:
        f.data[:] = 0.0
    current = 0
    slot_of = {}
    for L in levels:
        if L > current:
            op.apply(time_m=current, time_M=L - 1, dt=grid.dt)
            current = L
        slot = store.alloc()
        store.write(slot, L, sf)
        slot_of[L] = slot
    if current < nt - 1:
        op.apply(time_m=current, time_M=nt - 1, dt=grid.dt)
    cp._store, cp._levels, cp._slot_of = store, levels, slot_of
    mpi_print(f"  Checkpoint capture: {len(levels)} levels {levels[:4]}... of nt={nt}, "
              f"backend={cp.backend}")
    if receivers is not None:
        return maxwell_level_index_traces(mpi_gather_receiver_data(
            receivers, receivers_devito,
            active_dims if active_dims is not None else [0, 1, 2]))
    return None


def _ensure_checkpoint_store(cp):
    """Reopen a checkpoint store saved on disk, if ``cp`` does not hold one in memory yet.

    A CheckpointParams loaded in a NEW Python process (``CheckpointParams.load``) carries only the
    description of the store (``_store_meta``). This rebuilds the PackedCheckpointStore over the
    existing ``ckpt_store.npy`` (reattach=True: open for reading and writing, never wipe it) and
    restores which slot holds which time level. Does nothing if there is nothing to reopen.
    """
    if getattr(cp, '_store', None) is not None:
        return
    meta = getattr(cp, '_store_meta', None)
    if not meta:
        return                      # nothing to reattach; callers raise their normal error
    def _parse_kind(s):
        """Turn a stored kind string ('full', 'raw:8,200', 'psi:x') back into a state kind."""
        if s == 'full':
            return 'full'
        tag, arg = s.split(':', 1)
        if tag == 'raw':                      # cpml_type2 slab psi: 'raw:8,200'
            return ('raw', tuple(int(x) for x in arg.split(',')))
        return ('psi', arg)
    kinds = [_parse_kind(k) for k in meta['state_kinds']]
    store = PackedCheckpointStore(
        n_slots=meta['n_slots'], state_kinds=kinds, field_shape=meta['field_shape'],
        pml_width=meta['pml_width'], pml_faces=meta['pml_faces'], dtype=meta['dtype'],
        backend='disk', directory=cp.directory, plus_extra=meta['plus_extra'],
        axis_index=meta['axis_index'], reattach=True)
    for l, s in cp._slot_of.items():
        store.levels[s] = int(l)
    cp._store = store


class LazyCheckpointSeeds(Mapping):
    """The checkpoint states, read from the store one at a time when asked for (a dict-like view).

    Used by the hybrid reconstruction (glossary: *hybrid reconstruction*): the backward march
    from the band is restarted from an exact checkpoint state each time it reaches a checkpoint
    level. ``seeds[level]`` returns a numpy array of shape (n_components, *field shape) holding
    E and H at that level (component order as in the band store); ``level in seeds`` and
    iteration list the checkpoint levels (level 0 excluded).

    Parameters
    ----------
    dFD, grid, materials, sim_dtype
        As for the capture run (module docstring, "Common arguments").
    cp : CheckpointParams
        Filled by ``maxwell_forward_save_checkpoints`` or loaded from disk (ValueError if it
        holds no store).

    Details:

    The hybrid reverse march needs the exact captured state only at the moment it
    crosses a checkpoint level.  Loading every seed up front costs
    ``(n_cp-1) x`` one full frame of host memory, which defeats the whole reason to
    prefer the band route in 3D: its device/host footprint is otherwise O(1) and
    independent of n_t.  This Mapping exposes the LEVELS immediately (so the block
    table can still be cut at them, and ``hi in seeds`` is cheap) but reads the
    frame from the checkpoint store only on ``seeds[level]``, holding exactly one
    seed at a time -- peak memory O(1) instead of O(n_cp).

    The one persistent cost is the workspace whose fields the store restores into
    (one field set, itself O(1)); it is built once and reused for every level.
    """

    def __init__(self, dFD, grid, materials, cp, sim_dtype):
        """Open the store in ``cp`` and build the one field set that states are restored into."""
        _ensure_checkpoint_store(cp)
        if getattr(cp, '_store', None) is None:
            raise ValueError("this CheckpointParams carries no captured store -- run "
                             "fwd(checkpoint_extractions=[cp]) first, or "
                             "CheckpointParams.load a saved disk manifest.")
        ws = _checkpoint_workspace(dFD, grid, materials, sim_dtype)
        self._fm, self._sf = ws['field_map'], ws['state_fields']
        self._comps = list(ws.get('comps') or BW_COMPS)
        self._cp = cp
        # level 0 is skipped: it is the all-zero initial state, never a block top
        self._levels = [int(L) for L in cp._levels if int(L) != 0]

    def __iter__(self):
        """Iterate over the checkpoint levels (ints), level 0 excluded."""
        return iter(self._levels)

    def __len__(self):
        """Number of checkpoint levels, level 0 excluded."""
        return len(self._levels)

    def __contains__(self, level):
        """True if ``level`` is a checkpoint level (cheap: no data is read)."""
        try:
            return int(level) in self._levels
        except (TypeError, ValueError):
            return False

    def __getitem__(self, level):
        """Read the state at ``level`` from the store: array (n_components, *field shape)."""
        level = int(level)
        if level not in self._levels:
            raise KeyError(level)
        self._cp._store.read_into(self._cp._slot_of[level], self._sf)
        return np.stack([np.asarray(self._fm[c].data[level % 2])
                         for c in self._comps]).copy()


def run_forward(dFD, grid, materials, sources, receivers,
                record_wavefield_params=None, source_wavefield_params=None,
                record_wavefield_slices_params=None, boundary_wavefield_params=None,
                checkpoint_wavefield_params=None, frequency_wavefield_params=None,
                sim_dtype=np.float32):
    """Run ONE forward simulation with the solver chosen by ``dFD['PDE_type']`` and return what
    the receivers recorded.

    This is what ``MaxwellDevito.forward_propagation`` (alias ``fwd``) calls. Which solver runs is
    fixed when the engine is built (its ``pde_type``: how Maxwell's equations are discretised);
    which outputs are produced is chosen per call (the arguments below). The two choices are
    independent.

    dFD['PDE_type'] (internal name)   pde_type names that map to it
        maxwell_equations_CPML_type1    'cpml_type1', 'cpml_type2', 'cpml_type3' (= 'cpml')
        maxwell_equations_CPML_TM_mode  'tm_cpml_type1', 'tm_cpml_type2', 'tm_cpml_type3' (= 'tm')
        maxwell_equations_CPML_type0    'cpml_type0' (deprecated reference)
        maxwell_equations_lossy         'lossy'
        maxwell_equations_without_BC    'no_bc'

    Parameters
    ----------
    dFD, grid, materials, sources, receivers, sim_dtype
        See the module docstring, "Common arguments".
    record_wavefield_params, source_wavefield_params, record_wavefield_slices_params : optional
        Snapshots and slices at chosen time steps.
    boundary_wavefield_params : BoundaryBandParams, optional
        Save the band for a later backward reconstruction.
    checkpoint_wavefield_params : CheckpointParams, optional
        Save checkpoints instead (``maxwell_forward_save_checkpoints``); cannot be combined with
        snapshots, slices, a band or slice injections.
    frequency_wavefield_params : optional
        On-the-fly Fourier transform of the wavefield.

    Returns
    -------
    AcquisitionPhysicalSpace, numpy.ndarray or None
        Level-indexed receiver traces; on the band-saving path the probe trace (or None); None
        without receivers.

    Raises
    ------
    ValueError
        For an unknown PDE_type, or an output the chosen solver cannot produce (it is refused
        rather than silently ignored: 'no_bc' and 'lossy' have no band, frequency output or
        Hilbert source; 'cpml_type0' no frequency output or Hilbert source; TM no Hilbert source).
        Note: ``source_wavefield_params`` is NOT refused but silently not passed on for 'no_bc',
        'lossy' and 'cpml_type0' (``forward_propagation`` always passes None, so a user cannot
        reach this).

    Notes for maintainers: the PDE variant is BASE configuration (architecture decision D12);
    single entry point of the forward executor.
    """
    if checkpoint_wavefield_params is not None:
        if (record_wavefield_params is not None or record_wavefield_slices_params is not None
                or boundary_wavefield_params is not None
                or dFD.get('slice_inject_params') is not None):
            raise ValueError("checkpoint_extractions cannot be combined with wavefield/slice "
                             "extraction, boundary_extractions or slice_injections in one run "
                             "(the capture march pauses only at checkpoint levels).")
        return maxwell_forward_save_checkpoints(dFD, grid, materials, sources, receivers,
                                                checkpoint_wavefield_params, sim_dtype)

    # HONOUR OR REFUSE, per channel, per pde_type (audit 2026-08-13, S2#7). The propagators'
    # signatures differ, and Python swallows a kwarg a callee does not take without a sound --
    # which is how `no_bc` + boundary_extractions returned normally with zero band files while
    # res.boundary_extractions handed the user's params object back as if it had been filled,
    # and `lossy` ran bitwise identically with and without source_hilbert=True. Refusing costs
    # one line and is detectable; silently dropping is the one behaviour that is not. (Same
    # pattern, same wording as the wavefield_injections fix of 2026-08-12.)
    _channels = {
        'boundary_extractions': boundary_wavefield_params is not None,
        'frequency_wavefield_extractions': frequency_wavefield_params is not None,
        'source_hilbert': bool(dFD.get('source_hilbert')),
    }
    _unsupported = {
        'maxwell_equations_without_BC': ('boundary_extractions',
                                         'frequency_wavefield_extractions', 'source_hilbert'),
        'maxwell_equations_lossy': ('boundary_extractions',
                                    'frequency_wavefield_extractions', 'source_hilbert'),
        'maxwell_equations_CPML_type0': ('frequency_wavefield_extractions', 'source_hilbert'),
        'maxwell_equations_CPML_TM_mode': ('source_hilbert',),
    }
    for _ch in _unsupported.get(dFD["PDE_type"], ()):
        if _channels[_ch] and dFD["PDE_type"] == 'maxwell_equations_CPML_TM_mode':
            # MX-REFUSE-FIRST (5): the generic advice below names a 3-D type, which this 2-D grid refuses.
            raise ValueError(
                f"pde_type={dFD['PDE_type']!r} (2-D TM) does not implement {_ch}. It exists only for "
                f"the 3-D engine (pde_type='cpml_type2' on a grid with no axis of length 1); a 2-D TM run "
                f"cannot use it, so drop {_ch} from this call.")
        if _channels[_ch]:
            # MAXWELL-TYPE3-MESSAGES (2026-10-20): the alias note used to call 'cpml' "forward-only".
            # Measured rule (spec TM_CPML_TYPE3 v1.3): cpml_type3 serves every verb except the
            # boundary band save and jacobian_frequency; the clause uses the user-approved wording
            # of the constructor's message.
            raise ValueError(
                f"pde_type={dFD['PDE_type']!r} does not implement {_ch}. Use "
                f"pde_type='cpml_type2' (which supports every channel; the 'cpml' alias now means "
                f"'cpml_type3' -- single time slot: no boundary band save, no jacobian_frequency); "
                f"deprecated/reference variants refuse rather than silently ignore what they cannot honour.")

    if dFD["PDE_type"] == "maxwell_equations_CPML_TM_mode":
        receiver_output = maxwell_equations_devito_CPML_TM_mode(
            dFD=dFD,
            grid=grid,
            materials=materials,
            sources=sources,
            receivers=receivers,
            boundary_wavefield_params=boundary_wavefield_params,
            record_wavefield_params=record_wavefield_params,
            record_wavefield_slices_params=record_wavefield_slices_params,
            source_wavefield_params=source_wavefield_params,
            frequency_wavefield_params=frequency_wavefield_params,
            sim_dtype=sim_dtype
        )
    elif dFD["PDE_type"] == "maxwell_equations_without_BC":
        receiver_output = maxwell_equations_devito_without_BC(
            dFD=dFD,
            grid=grid,
            materials=materials,
            sources=sources,
            receivers=receivers,
            record_wavefield_params=record_wavefield_params,
            record_wavefield_slices_params=record_wavefield_slices_params,
            sim_dtype=sim_dtype
        )
    elif dFD["PDE_type"] == "maxwell_equations_lossy":
        receiver_output = maxwell_equations_devito_lossy(
            dFD=dFD,
            grid=grid,
            materials=materials,
            sources=sources,
            receivers=receivers,
            record_wavefield_params=record_wavefield_params,
            record_wavefield_slices_params=record_wavefield_slices_params,
            sim_dtype=sim_dtype
        )
    elif dFD["PDE_type"] == "maxwell_equations_CPML_type0":
        receiver_output = maxwell_equations_devito_CPML_type0(
            dFD=dFD,
            grid=grid,
            materials=materials,
            sources=sources,
            receivers=receivers,
            record_wavefield_params=record_wavefield_params,
            record_wavefield_slices_params=record_wavefield_slices_params,
            sim_dtype=sim_dtype,
            boundary_wavefield_params=boundary_wavefield_params
        )
    elif dFD["PDE_type"] == "maxwell_equations_CPML_type1":
        receiver_output = maxwell_equations_devito_CPML_type1(
            dFD=dFD,
            grid=grid,
            materials=materials,
            sources=sources,
            receivers=receivers,
            record_wavefield_params=record_wavefield_params,
            record_wavefield_slices_params=record_wavefield_slices_params,
            sim_dtype=sim_dtype,
            boundary_wavefield_params=boundary_wavefield_params,
            source_wavefield_params=source_wavefield_params,
            frequency_wavefield_params=frequency_wavefield_params
        )
    else:
        raise ValueError(
            f"Unsupported PDE type: {dFD['PDE_type']}. Supported types are:\n"
            f"  'maxwell_equations_CPML_TM_mode'  -- 2D TM (one singleton axis), CPML\n"
            f"  'maxwell_equations_without_BC'    -- 3D Maxwell, NO boundary (hard walls)\n"
            f"  'maxwell_equations_lossy'         -- 3D Maxwell, impedance-matched sponge\n"
            f"  'maxwell_equations_CPML_type0'    -- 3D Maxwell, CPML, double-buffer psi\n"
            f"  'maxwell_equations_CPML_type1'    -- 3D Maxwell, CPML, single-buffer psi "
            f"(required for RTM / reverse-time / checkpointing)")

    return receiver_output


__all__ = [
    'run_forward', 'maxwell_equations_devito_CPML_TM_mode', 'maxwell_equations_devito_without_BC',
    'maxwell_equations_devito_lossy', 'maxwell_equations_devito_CPML_type0',
    'maxwell_equations_devito_CPML_type1', 'maxwell_forward_save_band_chunked',
    'maxwell_forward_save_checkpoints', 'LazyCheckpointSeeds', 'PackedCheckpointStore',
]
