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

"""The physics of the Maxwell (GPR) engine: materials, update coefficients, and the field
equations with their absorbing layer.

Where it sits: below the class you call (``maxwell.forward.MaxwellDevito``, read that module's
docstring first) and the time loops (``maxwell.forward_propagators``); above the parts shared
by all engines (``containers``, ``devito_utils``). Everything in this file means something in
Maxwell's equations.

Physics
-------
Unknowns: the electric field E (V/m) and the magnetic field H (A/m), six components on the
Yee grid (see glossary: *Yee grid*). Material: permittivity eps (F/m), permeability mu (H/m),
conductivity sigma (S/m), stored in ``MaterialGrid``. One time step of length dt (s):

    H[n+1/2] = H[n-1/2] - Ch_b * curl E[n]                          Ch_b = dt / mu
    E[n+1]   = Ce_a * E[n] + Ce_b * (curl H[n+1/2] - J[n+1/2])
    Ce_a = (2 eps - sigma dt) / (2 eps + sigma dt),   Ce_b = 2 dt / (2 eps + sigma dt)

The sigma*E term is averaged between E[n] and E[n+1] (semi-implicit; see glossary:
*Crank-Nicolson / semi-implicit*), which keeps the update stable however large sigma is.
In the CPML types the coefficients are material arrays on the grid nodes; when a node array
multiplies a staggered component, Devito averages it over the 2**k nodes around the sample, k
being the number of axes the component is staggered on (2 nodes for E, 4 for a 3-D H, 2 for
the in-plane H of 2-D TM). ('lossy' builds its coefficients already averaged onto each
component instead.)

Contents
--------
MaterialGrid                 eps, mu, sigma of the model; padding, resampling, save/load
                             (MaterialGrid and sponge_damping_profile are defined in
                             common/forward_utils.py, shared with the telegrapher engine)
maxwell_trace_times          the physical time of each row of a recorded trace
maxwell_level_index_traces   the shift that makes row n of a trace mean time level n
validate_simulation_inputs   checks that grid, materials, sources and receivers agree
uniform_coeff_folding,
make_update_coeff            the update coefficients Ce_a, Ce_b, Ch_b as Devito objects
sponge_* , maxwell_sponge_array,
build_maxwell_cpml_setup,
cpml_type*_field_eqs,
build_maxwell_cpml_workspace*  the absorbing layers and the field-update equations
                             (the Hilbert-source companion fields used for direction
                             splitting are in direction_separation.py)
MU_SIGN                      sign convention shared with the inversion code
BW_COMPS, BW_CI              the fixed order of the six components in saved files

Why it is done this way
-----------------------
The forward run and every reverse-time tool must use bit-for-bit the same coefficients, or
running the simulation backwards would not undo it exactly. So the coefficients and the
equations are built here once, and every time loop imports them from here.

Notes for maintainers
---------------------
* Physics layer of the 2026-07-13 architecture (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).
* Layering rule: imports containers / devito_utils / mpi_init / devito -- NEVER an executor or
  the user layer. Anything the forward and adjoint executors share lives here.
* BW_COMPS pins the six Yee components in the order of the Maxwell update; it is the axis-1
  order of every boundary-band file and checkpoint record.
"""

import math
import os
import time
import pickle
import warnings
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union
from scipy.ndimage import zoom
from scipy.constants import epsilon_0 as EPSILON_0
from scipy.constants import mu_0 as MU_0
from devito import (
    Buffer, ConditionalDimension, Constant, Grid as DevitoGrid, Eq, Function, Ge, Inc, Le, NODE,
    Operator, SpaceDimension, SparseTimeFunction, SubDomain, TimeFunction, norm, solve)
from examples.seismic import PointSource, Receiver, TimeAxis
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.simulations.common.forward_utils import layer_min
# MaterialGrid and sponge_damping_profile are shared with the telegrapher engine, so they live in
# common/forward_utils.py; they are imported here so every Maxwell module keeps using these names.
from GeoHawk.simulations.common.forward_utils import MaterialGrid, sponge_damping_profile
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, PMLParams, WavefieldParams, WavefieldSliceParams, _as_numpy)
from GeoHawk.simulations.devito_utils import (
    AnchoredPMLIncRegion, InteriorSubDomain, PMLFieldRegion, PMLSubDomain, avg2,
    build_pml_field_regions, compute_cpml_1d_arrays, damping_profile,
    material_at_stagger, pin_unpaired_plus_sample)
from GeoHawk.simulations.devito_utils import initial_field as _devito_initial_field


# The 2-D TM pde_type names (one grid axis of length 1). 'tm_cpml_type3' = type2's slab psi with
# E_w, H_j, H_k on a single time slot (it refuses the band save and the frequency Jacobian; see MaxwellDevito.PDE_TYPES).
_TM_TYPES = ('tm_cpml_type1', 'tm_cpml_type2', 'tm_cpml_type3')


# ============================================================================
# TIMING CONVENTION: which physical time each row of a field or a trace belongs to.
#
# In the leapfrog, E and H are half a time step apart, so "row n" means a different time for
# each of them. Everything that pairs fields or compares a trace with something outside the
# engine (an analytic solution, field data, the telegrapher engine) relies on this table.
# In short, for the traces you get back: an E row n is at t = n*dt, an H row n at
# t = (n - 1/2)*dt, and the source acts half a step (dt/2) after its nominal sample time.
# Use maxwell_trace_times() to build the time axis.
#
# Audited 2026-07-13 (workspace QC test_devito_Maxwell_timing_convention), verified by a
# dt-sweep (fixed dx, CFL 0.5 -> 0.175; sub-sample cross-correlation against the analytic
# Hertzian-dipole solution):
#
#   field slots     E[n] <-> t = n*dt          H[n] <-> t = (n - 1/2)*dt   (H updates first)
#   source          wavelet row n is injected into E[n+1], whose second-order-accurate
#                   current sample sits at (n + 1/2)*dt  ->  the source acts dt/2 LATER
#                   than its nominal timestamp.
#   receiver        the terms interpolate field.forward = field[n+1], so the RAW device buffer
#                   row n holds field[n+1]. Since 2026-08-15 every Maxwell forward applies
#                   :func:`maxwell_level_index_traces` to that buffer before returning it, so
#                   the trace a caller receives is LEVEL-INDEXED:
#                     E-trace row n <-> E[n] <-> t = n*dt
#                     H-trace row n <-> H[n] <-> t = (n - 1/2)*dt
#                   (the telegrapher samples `field` directly and is already level-indexed.)
#
# WHY THE CHANGE (2026-08-15). The raw convention made the forward and the reconstruction verbs
# disagree by exactly one sample: a BIT-EXACT boundary reconstruction read 4.8e-2 against its own
# forward while the FRAMES agreed to 1e-16. Both readings were defensible and both were
# documented, which is precisely what made the mismatch invisible. Level indexing is the one the
# frequency-domain work needs (a raw trace carries a spurious exp(+i w dt); see the 2026-08-15
# changelog entry on the DFT channel) and the one the acoustic engine already produced.
#
# Net observable offsets against a nominal row*dt axis (MEASURED, slope of lag vs dt):
#   BEFORE: E arrived dt/2 EARLY  (sampling -dt, source +dt/2; measured slope -0.57)
#   AFTER:  E arrives  dt/2 LATE  (sampling  0,  source +dt/2)
#   H-E mutual lag is UNCHANGED at +dt/2 -- both shift together (measured +0.498*dt).
# The residual dt/2 is the SOURCE's half-step offset, a separate documented effect: the wavelet
# row n is injected into E[n+1], whose second-order-accurate sample sits at (n+1/2)*dt. Removing
# the sampling error does not remove it, it merely stops the two from partly cancelling.
#
# This is also the resolution of the reconstruction QC's long-standing best-lag = -1: the
# reconstructed trace[k] = Ez^k was physically at k*dt while the receiver's row k was at
# (k+1)*dt. Both are now at k*dt and the best lag is 0.
#
# The convention is INTERNALLY consistent -- forward, receiver, reverse and Hilbert fields all
# share it, so solver-internal pairings need no correction. It only matters at the boundary to
# the outside world (analytic references, field data, telegrapher traces): use
# maxwell_trace_times() there instead of building a row*dt axis by hand.
# ============================================================================
def maxwell_level_index_traces(receivers):
    """Shift every recorded trace one sample later, so that row n holds time level n (in place).

    Inside the time loop a receiver reads the field just computed, level n+1, while the loop
    counter is n; so the raw row n holds level n+1. This function moves each trace down by one
    row:

        out[0] = 0            (the field at t = 0: the medium starts at rest)
        out[k] = raw[k-1]     (= the field at level k)

    after which row n of an E trace is the field at t = n*dt (see :func:`maxwell_trace_times`).
    Every forward route applies it (all pde_types, the checkpoint capture and replay), so you
    never need to know which route produced a trace. The last level, nt, has no row left and
    is dropped; a forward trace and a reconstruction trace therefore agree on levels 0 .. nt-1.

    Parameters
    ----------
    receivers : AcquisitionPhysicalSpace or None
        The gathered receiver set (``waveforms`` {component: (nt, n_receivers)}); None on MPI
        ranks other than 0, returned unchanged.

    Returns
    -------
    The same object, its waveforms shifted.

    Notes for maintainers
    ---------------------
    The boundary/hybrid reverse march and the acoustic engine's
    ``correct_receiver_time_registration`` already produced level-indexed traces; this makes the
    Maxwell forward agree (2026-08-15).
    """
    if receivers is None:
        return None
    for comp, data in list(receivers.waveforms.items()):
        arr = np.asarray(data)
        out = np.zeros_like(arr)
        out[1:] = arr[:-1]
        receivers.waveforms[comp] = out
    return receivers


def maxwell_trace_times(nt: int, dt: float, component: str, t0: float = 0.0) -> np.ndarray:
    """The physical time (s) of each row of a recorded Maxwell trace.

    Use this, not ``np.arange(nt) * dt``, when you compare a trace with an analytic solution or
    field data: H traces are half a step earlier than E traces.

    Parameters
    ----------
    nt : int
        Number of rows (time steps).
    dt : float
        Time step in s.
    component : str
        'Ex', 'Ey' or 'Ez' -> t = n*dt + t0; 'Hx', 'Hy' or 'Hz' -> t = (n - 1/2)*dt + t0;
        'E' (the telegrapher engine's single field) -> t = n*dt + t0.
    t0 : float
        Time of row 0 of an E trace, in s. Default 0.

    Returns
    -------
    ndarray, shape (nt,)
        Times in s.

    Examples
    --------
    >>> maxwell_trace_times(3, 1e-11, 'Hz')
    array([-5.0e-12,  5.0e-12,  1.5e-11])

    Pitfalls
    --------
    * The source acts dt/2 after its nominal sample time (see the timing block above), so an
      E arrival lags an analytic solution built on the nominal source times by dt/2.

    Notes for maintainers
    ---------------------
    Level-indexed since 2026-08-15 (maxwell_level_index_traces); the E-H half-sample stagger
    was unchanged by that, only the common offset moved by one sample.
    """
    n = np.arange(int(nt), dtype=np.float64)
    if component.startswith('E') and len(component) > 1:
        return n * dt + t0
    if component.startswith('H'):
        return (n - 0.5) * dt + t0
    if component == 'E':
        return n * dt + t0
    raise ValueError(f"component must be Ex/Ey/Ez, Hx/Hy/Hz or 'E'. Got {component!r}.")


def validate_simulation_inputs(
    grid: "Grid", 
    materials: "MaterialGrid", 
    source: Optional["AcquisitionPhysicalSpace"] = None, 
    receivers: Optional["AcquisitionPhysicalSpace"] = None,
    source_wavefield_params: Optional["WavefieldParams"] = None,
    record_wavefield_params: Optional["WavefieldParams"] = None, # wavefield recording parameters
    record_wavefield_slices_params: Optional["WavefieldSliceParams"] = None,
    tol: float = 1e-6,
    *, model_origin=None
):
    """Check, before a run, that the grid, the materials, the sources, the receivers and the
    snapshot requests describe the same experiment.

    Checks, in order: the same origin (within ``tol`` m) for grid and materials (sources and
    receivers are not compared: their coordinates are absolute, so their ``origin`` field plays no
    part in placing them -- GRID_ORIGIN_ABSOLUTE); the same spacing and shape for grid and materials (a single-number property
    fits any shape); the same dt (relative 1e-5) and nt everywhere; every source and receiver
    inside the grid (node 0 to node n-1 on each axis, within ``tol``); NumPy arrays for the
    materials, locations and waveforms; snapshot time indexes in 0 .. nt-1; slice indexes inside
    the grid.

    Parameters
    ----------
    grid : Grid
    materials : MaterialGrid
    source, receivers : AcquisitionPhysicalSpace or None
    source_wavefield_params, record_wavefield_params : WavefieldParams or None
    record_wavefield_slices_params : WavefieldSliceParams or None
    tol : float
        Tolerance in m for origins and station positions. Default 1e-6.
    model_origin : 3 floats or None, keyword only
        Given by the engine, which passes its PADDED grid and stations already moved into the
        placement frame (first node of the padded grid at 0 m): the origin of the grid the caller
        built. The lower bound is then the edge of the model's first cell, half a cell before its
        first node (``model_origin - grid.origin - h/2`` in that frame), the span of the shared
        refusal ``common.forward_utils.refuse_stations_outside_the_model`` (user ruling B1b); the
        upper bound stays first node + (n - 1) * spacing of the padded grid, beyond the grid, so the
        grid check decides there. None: ``grid`` and the stations are in the same absolute frame,
        bounds [origin, origin + (n-1) h].

    Returns
    -------
    True, when every check passes.

    Raises
    ------
    ValueError
        At the first mismatch, naming the two values that disagree.
    """
    mpi_print("Validating simulation inputs...")

    # Helper function for floating-point tuple comparisons
    def _tuples_close(t1, t2):
        return all(math.isclose(a, b, abs_tol=tol) for a, b in zip(t1, t2))

    def _same_point(t1, t2):
        # Two ORIGINS are positions in metres: they agree when they are within ``tol`` metres,
        # whatever their size. math.isclose also accepts a relative difference of 1e-9 by default,
        # and 1e-9 of a coordinate in UTM metres (5e6 m) is 5 mm -- a fraction of a GPR cell -- so
        # the relative part is switched off here (GRID_ORIGIN_ABSOLUTE r2). At origin 0 the
        # relative part was 0 anyway, so nothing changes there.
        return all(math.isclose(a, b, rel_tol=0.0, abs_tol=tol) for a, b in zip(t1, t2))

    # ---------------------------------------------------------
    # 1. Check Origins
    # ---------------------------------------------------------
    origins = {
        "Grid": grid.origin,
        "MaterialGrid": materials.origin,
    }
    # GRID_ORIGIN_ABSOLUTE ([ORIGIN-B3 pending review], provisional A): Source / Receivers origins are no
    # longer compared -- station coordinates are absolute, so an Acquisition left at the default
    # origin on a grid with origin != 0 is correct input, not a mismatch.
    
    base_origin = grid.origin
    for name, org in origins.items():
        if not _same_point(base_origin, org):
            raise ValueError(
                f"Origin mismatch detected! Grid origin is {base_origin}, "
                f"but {name} origin is {org}."
            )
    mpi_print(f"All origins match successfully: {base_origin}")

    # ---------------------------------------------------------
    # 2. Check Spacing and Shape (Grid vs MaterialGrid)
    # ---------------------------------------------------------
    if not _tuples_close(grid.spacing, materials.spacing):
        raise ValueError(
            f"Spacing mismatch! Grid spacing is {grid.spacing}, "
            f"but MaterialGrid spacing is {materials.spacing}."
        )
    mpi_print(f"Grid and MaterialGrid spacing match successfully: {grid.spacing}")

    material_shapes = {
        "epsilon": materials.epsilon.shape,
        "mu": materials.mu.shape,
        "sigma": materials.sigma.shape
    }
    for name, mat_shape in material_shapes.items():
        # A homogeneous field is stored 0-d and fits any grid by construction.
        if mat_shape == ():
            continue
        if grid.shape != mat_shape:
            raise ValueError(
                f"Shape mismatch! Grid shape is {grid.shape}, "
                f"but MaterialGrid {name} shape is {mat_shape}."
            )
    mpi_print(f"Grid and MaterialGrid shape match successfully: {grid.shape}")

    # ---------------------------------------------------------
    # 3. Check Temporal Parameters (dt and nt)
    # ---------------------------------------------------------
    dts = {"Grid": grid.dt}
    if source is not None:
        dts["Source"] = source.dt
    if receivers is not None:
        dts["Receivers"] = receivers.dt

    for name, dt_val in dts.items():
        if not math.isclose(grid.dt, dt_val, rel_tol=1e-5):
            raise ValueError(
                f"Time step (dt) mismatch! Grid dt is {grid.dt}, "
                f"but {name} dt is {dt_val}."
            )
    mpi_print(f"All time steps (dt) match successfully: {grid.dt}")

    nts = {"Grid": grid.nt}
    if source is not None:
        nts["Source"] = source.nt
    if receivers is not None:
        nts["Receivers"] = receivers.nt

    for name, nt_val in nts.items():
        if grid.nt != nt_val:
            raise ValueError(
                f"Time steps (nt) mismatch! Grid nt is {grid.nt}, "
                f"but {name} nt is {nt_val}."
            )
    mpi_print(f"All time steps (nt) match successfully: {grid.nt}")

    # ---------------------------------------------------------
    # 4. Check Boundary Limits (Are sources/receivers inside the grid?)
    # ---------------------------------------------------------
    # GRID_ORIGIN_ABSOLUTE: the bounds in the stations' frame (see the docstring). The model's first node
    # there is model_origin - grid.origin (= width h on a padded '-' face; the old '+'-sign padded origin
    # gave the same number, so the upper bound is unchanged). B1b (user ruling 2026-10-21): with the engine's call the lower bound is the model's first CELL edge,
    # half a cell before its first node, the same span the shared refusal refuse_stations_outside_the_model
    # uses -- so this check no longer refuses (as it did by accident before) a station in that half cell.
    _node0 = (tuple(float(grid.origin[i]) for i in range(3)) if model_origin is None else
              tuple(float(model_origin[i]) - float(grid.origin[i]) for i in range(3)))
    lo_bounds = (_node0 if model_origin is None else
                 tuple(_node0[i] - 0.5 * float(grid.spacing[i]) for i in range(3)))
    max_bounds = tuple(
        _node0[i] + (grid.shape[i] - 1) * grid.spacing[i] for i in range(3)
    )
    
    def _check_bounds(acq: "AcquisitionPhysicalSpace", name: str):
        locs = np.asarray(acq.locations)
        min_locs = np.min(locs, axis=0).tolist()
        max_locs = np.max(locs, axis=0).tolist()
        
        for i, axis in enumerate(['X', 'Y', 'Z']):
            if min_locs[i] < lo_bounds[i] - tol:
                raise ValueError(
                    f"{name} out of bounds on {axis} axis! Minimum location is {min_locs[i]:.4f}, "
                    f"but Grid origin starts at {lo_bounds[i]:.4f}."
                )
            if max_locs[i] > max_bounds[i] + tol:
                raise ValueError(
                    f"{name} out of bounds on {axis} axis! Maximum location is {max_locs[i]:.4f}, "
                    f"but Grid ends at {max_bounds[i]:.4f}."
                )

    if source is not None:
        _check_bounds(source, "Source")
    if receivers is not None:
        _check_bounds(receivers, "Receivers")

    if source is not None or receivers is not None:
        mpi_print("Provided Source and/or Receivers are within the physical bounds of the Grid.")

    # ---------------------------------------------------------
    # 5. Mandatory Array Checks (Ensure NumPy arrays)
    # ---------------------------------------------------------
    tensors_to_check = {
        "MaterialGrid epsilon": materials.epsilon,
        "MaterialGrid mu": materials.mu,
        "MaterialGrid sigma": materials.sigma,
    }
    
    def _add_waveforms_to_check(acq, prefix):
        tensors_to_check[f"{prefix} locations"] = acq.locations
        if acq.waveforms is not None:
            # We now know this is ALWAYS a dictionary!
            for comp, wave in acq.waveforms.items():
                tensors_to_check[f"{prefix} waveforms {comp}"] = wave

    if source is not None:
        _add_waveforms_to_check(source, "Source")
    if receivers is not None:
        _add_waveforms_to_check(receivers, "Receivers")
    
    from GeoHawk.containers import SharedWaveform as _SharedWaveform
    for name, tensor in tensors_to_check.items():
        if isinstance(tensor, _SharedWaveform) and name.startswith("Source waveforms"):
            continue        # O106: one wavelet for every source point; its parts are NumPy arrays
        if tensor is not None and not isinstance(tensor, np.ndarray):
            raise ValueError(f"Type mismatch! '{name}' must be a NumPy array.")
    mpi_print("All checked fields are NumPy arrays as required.")

    # ---------------------------------------------------------
    # 6. Check Wavefield Snapshot Boundaries
    # ---------------------------------------------------------
    def _check_wavefield_params(wp: Optional["WavefieldParams"], name: str):
        if wp is not None and wp.time_snapshot_indexes is not None:
            time_indexes = np.asarray(wp.time_snapshot_indexes, dtype=np.int64)
            if time_indexes.ndim != 1:
                raise ValueError(f"{name} time_snapshot_indexes must be a 1D NumPy array.")
            if time_indexes.size == 0:
                raise ValueError(f"{name} time_snapshot_indexes is empty. Provide at least one index.")

            max_idx = int(np.max(time_indexes))
            min_idx = int(np.min(time_indexes))
            
            if min_idx < 0:
                raise ValueError(
                    f"Invalid {name} snapshot index! Time indices cannot be negative. "
                    f"Found minimum index: {min_idx}."
                )
                
            if max_idx >= grid.nt:
                raise ValueError(
                    f"{name} snapshot index out of bounds! Maximum requested snapshot step is {max_idx}, "
                    f"but the simulation only runs for nt={grid.nt} steps (0 to {grid.nt - 1})."
                )
            
            mpi_print(
                f"{name} snapshot indices are valid. Minimum index: {min_idx}, "
                f"Maximum index: {max_idx}, within the range of 0 to {grid.nt - 1}."
            )

    _check_wavefield_params(source_wavefield_params, "source_wavefield_params")
    _check_wavefield_params(record_wavefield_params, "record_wavefield_params")
    _check_wavefield_params(record_wavefield_slices_params, "record_wavefield_slices_params")

    # ---------------------------------------------------------
    # 6.1 Check Wavefield Slice Index Boundaries (3D slice recording)
    # ---------------------------------------------------------
    if record_wavefield_slices_params is not None:
        axis_to_dim = {'x': 0, 'y': 1, 'z': 2}
        for axis, indexes in record_wavefield_slices_params.spatial_slice_indexes.items():
            if axis not in axis_to_dim:
                raise ValueError(
                    f"Invalid slice axis '{axis}' in record_wavefield_slices_params. "
                    "Allowed axes are 'x', 'y', and 'z'."
                )

            dim_size = grid.shape[axis_to_dim[axis]]
            for idx in indexes:
                if idx < 0 or idx >= dim_size:
                    raise ValueError(
                        f"record_wavefield_slices_params slice index out of bounds on axis '{axis}': {idx}. "
                        f"Valid range is 0 to {dim_size - 1}."
                    )

        mpi_print("record_wavefield_slices_params slice indexes are within grid bounds.")

    # ---------------------------------------------------------
    # 7. Check Wavefield Snapshot Indexes (Are they within the simulation time steps?)
    # ---------------------------------------------------------
    # Check if the largest requested snapshot index is less than nt-1, otherwise raise an error because the simulation will not run for that many steps.
    requested_indexes = []
    for name, wp in [
        ("source_wavefield_params", source_wavefield_params),
        ("record_wavefield_params", record_wavefield_params),
        ("record_wavefield_slices_params", record_wavefield_slices_params),
    ]:
        if wp is None or getattr(wp, "time_snapshot_indexes", None) is None:
            continue

        if len(wp.time_snapshot_indexes) == 0:
            raise ValueError(
                f"{name} time_snapshot_indexes is empty. Provide at least one index to save."
            )

        requested_indexes.extend(wp.time_snapshot_indexes.tolist())

    if requested_indexes:
        largest_requested = max(requested_indexes)
        if largest_requested >= grid.nt:
            raise ValueError(
                f"Largest requested snapshot index is {largest_requested}, but grid.nt={grid.nt}. "
                f"Valid range is 0 to {grid.nt - 1}."
            )

        mpi_print(
            f"Largest requested snapshot index across all wavefield params: {largest_requested} "
            f"(within 0 to {grid.nt - 1})."
        )

    mpi_print("All inputs validated successfully! Ready for simulation.")
    return True


# ============================================================================
# ABSORBING BOUNDARIES AND THE FIELD EQUATIONS THAT CARRY THEM
#
# What a student needs to choose (the rest of this section is how the engine builds it):
#
#   * pde_type='cpml' / 'cpml_type2' / 'tm' ...  a CPML layer (convolutional perfectly matched
#     layer; see glossary: *CPML*) around the model: the best absorber, use it by default.
#     Set it with PMLParams(width, faces, R_0, power, kappa_max, a_max):
#       width      10-30 cells; thicker absorbs better (and costs more cells);
#       R_0        the reflection the continuous theory promises (default 1e-6); the grid
#                  always reflects more, so measure it if it matters;
#       power      how fast the damping grows into the layer (default 3);
#       kappa_max  > 1 (e.g. 5-15) helps with waves that graze the layer or decay
#                  (evanescent waves); default 1 = off;
#       a_max      the frequency shift alpha in 1/s (CFS; helps at low frequency and in long
#                  runs); default 0 = off.
#   * pde_type='lossy'  a matched conductivity sponge instead of a CPML: simpler, reflects more.
#   * PECParams         a metal wall (see maxwell.forward.PECParams).
#   * a face with nothing declared is not absorbing: in the CPML types it reflects like a
#     magnetic wall, in 'lossy' / 'no_bc' it depends on the side (see PECParams).
#
# How the CPML enters the update: inside the layer every derivative d/dw (w = x, y or z) is
# replaced by
#
#     d/dw  ->  (1/kappa_w) * d/dw  +  psi_w,        psi_w <- b_w * psi_w + c_w * d/dw
#
# where psi_w is a "memory variable" (see glossary: *memory variable*) that carries the running
# history of the derivative, and kappa_w, b_w, c_w are 1-D profiles along w built by
# devito_utils.compute_cpml_1d_arrays. Outside the layer kappa = 1, b = 1, c = 0 and psi stays
# 0, so the interior update is the plain Yee update.
# ============================================================================

def sponge_sigma_shifted(grid, materials, width, faces, power, R0, shift):
    """The sponge conductivity (S/m, float32 array of grid.shape) of the 'lossy' pde_type, sampled
    at the true position of one staggered field component.

    ``shift`` = (sx, sy, sz), each 0.0 or 0.5, is the component's offset in cells from the
    nodes. The profile is continuous: sigma = 0 at the inner edge of the layer and
    sigma_max = (power + 1) * ln(1/R0) / (2 * eta * width * spacing) at the outer wall, graded as
    (depth / width)**power, with eta = sqrt(mu / eps) the local wave impedance (Ohm).

    Notes for maintainers
    ---------------------

    Why per-component sampling matters: the matched sponge's discrete impedance match
    sigma_m/sigma_e = mu/eps must hold where each field lives. Building ONE NODE
    conductivity and letting Devito interpolate it onto every staggered field (the earlier
    implementation, since removed) made sigma_e (E-points) and sigma_m (H-points) come from
    the same NODE samples -> on a graded profile the discrete match degrades, giving a high
    reflection floor (~25 dB worse than CPML; see CPML_claude2_boundary_tests.md §3LS).
    Here each component gets sigma sampled at its own location. The grid/materials passed in
    are ALREADY padded by the dispatcher, so the layer is the outer ``width`` cells.
    """
    shape = grid.shape
    eta = np.sqrt(_as_numpy(materials.as_array('mu')).squeeze()
                  / _as_numpy(materials.as_array('epsilon')).squeeze())
    sigma = np.zeros(shape, dtype=np.float32)
    if not width or not faces:
        return sigma
    for ax, idx in (('x', 0), ('y', 1), ('z', 2)):
        fm, fp = (f'{ax}-' in faces), (f'{ax}+' in faces)
        if not (fm or fp):
            continue
        Np = shape[idx]
        sp = grid.spacing[idx]
        sigma_max = -((power + 1.0) * math.log(R0)) / (2.0 * eta * (width * sp))   # 3D
        coord = np.arange(Np, dtype=np.float64) + shift[idx]
        prof = np.zeros(Np, dtype=np.float64)
        if fm:   # layer near index 0: interface at i=width, wall at i=0; depth = width - i
            prof = np.maximum(prof, np.clip((width - coord) / width, 0.0, 1.0) ** power)
        if fp:   # layer near index Np-1: interface at i=Np-1-width, wall at i=Np-1
            prof = np.maximum(prof, np.clip((coord - (Np - 1 - width)) / width, 0.0, 1.0) ** power)
        bshape = [1, 1, 1]
        bshape[idx] = Np
        sigma = sigma + sigma_max * prof.reshape(bshape)
    return sigma.astype(np.float32)


def uniform_coeff_folding(materials, sig_arr):
    """Decide which update coefficients are the same at every node, from what the user declared
    homogeneous (a single number) in ``materials``.

    Physics
    -------
        Ce_a = (2 eps - sigma dt) / (2 eps + sigma dt)   one number if eps and sigma are both
                                                         single numbers, and exactly 1 whenever
                                                         sigma is the single number 0
        Ce_b = 2 dt / (2 eps + sigma dt)                 one number if eps and sigma are both
                                                         single numbers
        Ch_b = dt / mu                                   one number if mu is a single number

    Parameters
    ----------
    materials : MaterialGrid
    sig_arr : float or ndarray
        The total conductivity actually used (S/m), read only when sigma is a single number.

    Returns
    -------
    dict
        {'Ce_a': bool, 'Ce_a_inv': bool, 'Ce_b': bool, 'Ch_b': bool}; True means "use one
        number instead of a grid array" (see :func:`make_update_coeff`).

    Why it is done this way
    -----------------------
    The forward and the reverse-time operators must BOTH ask this function. The reconstruction
    verbs undo the forward run step by step, and a difference of one unit in the last digit
    between their coefficients breaks exact reversibility -- silently, and only for models
    declared homogeneous.
    """
    uni_eps, uni_mu, uni_sig = (materials.is_uniform(n) for n in ('epsilon', 'mu', 'sigma'))
    lossless = uni_sig and float(np.asarray(sig_arr).reshape(-1)[0]) == 0.0
    a_is_const = lossless or (uni_eps and uni_sig)
    return {'Ce_a': a_is_const, 'Ce_a_inv': a_is_const,
            'Ce_b': uni_eps and uni_sig, 'Ch_b': uni_mu}


def make_update_coeff(name, values, fold, *, devito_grid, space_order, sim_dtype):
    """One update coefficient (Ce_a, Ce_b or Ch_b) as Devito needs it: a single constant when
    ``fold`` is True, otherwise a grid array on the nodes (a Devito ``Function``).

    Parameters
    ----------
    name : str
        Name of the coefficient in the generated code.
    values : ndarray or float
        Its values on the grid nodes (or one value).
    fold : bool
        True: use one number (from :func:`uniform_coeff_folding`).
    devito_grid, space_order, sim_dtype
        The Devito grid, the stencil order and the precision (np.float32 or np.float64).

    Returns
    -------
    A Devito ``Function`` (node-located), a Devito ``Constant``, or the integer 1 when the
    constant is exactly 1 (then the multiplication disappears from the update).

    Why it is done this way
    -----------------------
    One number instead of a grid array removes one full-grid array from memory traffic and one
    load per cell per time step (measured 2026-08-25 on an RTX 3090, 260^3 fp32: 1.12x faster).
    A node array that multiplies a staggered field is averaged by Devito over the 2**k nodes
    around the sample, k = the number of axes the field is staggered on: (C[i] + C[i+1]) / 2 for
    E, a 4-node mean 0.25 * (C[y,z] + C[y+1,z] + C[y,z+1] + C[y+1,z+1]) for 3-D Hx.

    Pitfalls
    --------
    Details, measured:

    It is NOT bit-identical to the Function form, and cannot be: with a Function, Devito
    inserts the staggered interpolation ``(C[i] + C[i+1])`` into the expression tree and
    then factors the resulting 0.5 outward, so the two trees -- algebraically equal --
    evaluate in a different floating-point order.

    The difference is TWO different things, and an earlier version of this docstring
    conflated them into one number ("<= 4 ULP, seven orders of magnitude below Devito's
    ~2e-9 FD-weight floor"). Both halves of that were wrong. Measured, fp64:

    * INTERIOR -- pure rounding. Max over the whole interior volume: 6.3 to 391 ULP of the
      interior peak (1.4e-15 to 8.7e-14 relative), i.e. 4-5 orders below the ~2e-9 floor
      Devito imposes by rounding every FD weight to 9 significant digits
      (Devito_FD_coefficient_precision_finding.md), not seven. The old "4 ULP" came from
      the max over FOUR hand-picked receiver traces, a statistic whose value moved by 28x
      when those four receivers moved a few cells.

    * THE '+' WALL -- not rounding at all, and the Function side is the wrong one. The
      generated C reads a coefficient Function as ``(C[i] + C[i+1])*0.5``, a FORWARD-looking
      two-point average. At the last cell of an axis there is no in-domain ``i+1``, so it
      averages against the halo -- and a coefficient Function's halo is never written, since
      ``F.data[:] = c`` fills the domain only. Measured directly on the array, no simulation
      needed: the halo is exactly 0 and the average at the last domain node is c/2. So the
      Function path silently runs at HALF the coefficient on '+' faces; folding does not.
      Effect: 3.1e-8 of peak at the outer layer, decaying ~150x per cell inward, reaching
      the interior rounding floor by five cells. It is ONE-SIDED (the first cell has its
      ``i+1`` inside the domain): gamma = 2.0000 on '+', 1.0000 on '-'. That is ABOVE the
      2e-9 floor, not below it.

    Both are gated in test_uniform_materials.py -- the interior by a volume-wide bound, the
    wall by a '+'/'-' PROFILE, because the decay length is what distinguishes this mechanism
    from the other '+'-face effects in this library (the CPML psi ring, and ``cpml_plus_extra``
    itself, which is a one-cell ring rather than a decaying one).

    A ``Constant``, never a bare Python float: Devito prints a float into the generated C
    with too few digits to round-trip a float64, which measured 8 ULP low on Ce_b and was
    the single largest term in the drift until it was removed.
    """
    if not fold:
        F = Function(name=name, grid=devito_grid, space_order=space_order, staggered=NODE)
        F.data[:] = np.asarray(values).astype(sim_dtype)
        return F
    v = sim_dtype(np.asarray(values).reshape(-1)[0])
    if v == 1:
        return 1        # SymPy deletes the multiply outright, and 1 survives any printer
    return Constant(name=name, value=v, dtype=sim_dtype)


def build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype, *, layout,
                      labels=('x', 'y', 'z'), active_shape=None, active_spacing=None):
    """Build everything the CPML field equations need, except the fields themselves: the
    regions of the grid, the material update coefficients and the 1-D CPML profiles.

    Physics
    -------
    Material coefficients of the update (see the module docstring):

        Ce_a = (2 eps - sigma dt) / (2 eps + sigma dt),  Ce_b = 2 dt / (2 eps + sigma dt),
        Ch_b = dt / mu

    CPML profiles, per axis w, at the nodes ('E', for E's psi) and half a cell further ('H',
    for H's psi): 1/kappa_w, b_w, c_w from devito_utils.compute_cpml_1d_arrays. The layer's
    damping rate d = sigma_pml / eps_0 (1/s) is sized from the fastest wave speed c_max INSIDE
    THE ABSORBING LAYER, c_max = 1/sqrt(min over the layer cells of mu*eps), and the requested
    R_0 (the layer is a copy of the model's outer ring; a fast target deep inside the model does
    not change it -- CPML_LAYER_VELOCITY, common.forward_utils.layer_min):

        d_max = (power + 1) * c_max * ln(1/R_0) / (2 * width * spacing)

    which is the same rule the acoustic and elastic engines use, so a wave crossing the layer
    and back is reduced to about R_0.

    Parameters
    ----------
    dFD : dict
        The engine's numerical settings (pml_width, pml_faces, pml_params, FD_space_order,
        cpml_plus_extra).
    grid : Grid
        The padded grid (dt in s).
    materials : MaterialGrid
        eps (F/m), mu (H/m), sigma (S/m) on the padded grid.
    sim_dtype : numpy dtype
        np.float32 or np.float64.
    layout : 'interior' | 'staircase' | 'slab'
        How the layer's memory variables are stored and where the corrections run; see below.
        'staircase' is cpml_type1 and the 2-D TM type1, 'slab' is cpml_type2/3 and
        tm_cpml_type2, 'interior' is the deprecated cpml_type0 and also the type0-style reverse
        workspace that the post-stack imaging verb uses for the TM, 'lossy' and 'no_bc' types.
    labels, active_shape, active_spacing
        The physical names, shape and spacing of the Devito axes; 3-D uses the defaults, 2-D TM
        passes its two in-plane axes, e.g. labels=('x', 'z').

    Returns
    -------
    dict
        Keys include devito_grid, dims, pml_sds, pml_field_regions, pml_inc_regions, Ce_a,
        Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs (the last three as {axis: {'E': ..., 'H': ...}}),
        c_max and eps_bg.

    Notes for maintainers
    ---------------------
    The CPML setup shared by every Maxwell CPML code path (the five former copies: the 2D TM
    solver, the type0 and type1 forward solvers, and the two reverse-time workspace builders).
    Builds, in this order: the PML SubDomains, the DevitoGrid, the lossy material update
    coefficients (Ce_a, Ce_b, Ch_b), and the per-axis 1-D CPML coefficient Functions
    (kappa_inv, b_coeffs, c_coeffs at NODE and HALF stagger).

    layout : 'interior'  -- type0-style: the main field update runs on an InteriorSubDomain and
                            the psi slabs overlap in edges/corners (double-buffer psi);
             'staircase' -- type1/TM-style: the main update is whole-grid and the psi field
                            corrections run once per cell on the non-overlapping staircase
                            partition of the PML shell (single-buffer psi);
             'slab'      -- cpml_type2: whole-grid main update like 'staircase', but the psi
                            live on SLAB arrays (Functions on the PMLSubDomains' own
                            SubDimensions, allocated w / w+plus_extra thick instead of
                            full-grid) and each psi's Inc runs on its OWN axis's slabs.
                            The Inc iterates a SECOND region roster, 'pml_inc_regions':
                            the same cells as pml_sds but declared in ('middle', lo, hi)
                            form, so their bounds are SYMBOLICALLY different from the
                            recursion slabs' -- devito's cluster Fusion would otherwise
                            merge an Inc(H, psi_h) with the next psi_e recursion on the
                            subs-indexed '+' faces, an illegal fusion its dependence
                            analysis misses (validated in test_devito_TM_cpml_type2).

    labels / active_shape / active_spacing : the PHYSICAL axis names of the Devito grid axes and
    their shape/spacing. 3D passes the defaults; the 2D TM solver passes its two active axes
    (e.g. labels=('x','z')). The returned coefficient dicts are keyed by these labels.

    On the '+' faces every psi region is grown inward by ``plus_extra`` cells (dFD
    'cpml_plus_extra', default 1): a staggered field's psi on a '+' face lives ONE CELL further
    in than the slab (its samples sit at i+1/2), so the mirror image of the '-' face cells
    0..w-1 is N-w-1..N-2, not N-w..N-1. Growing the '+' regions makes the two faces exact
    mirrors -- measured on the 2D TM QC: face-to-face reflection spread 1.78x -> 1.00x, mirror
    asymmetry 1.7e-4 -> 1.4e-14, overall reflection -70.6 dB -> -86.1 dB. Harmless for the NODE
    (E) psi: its c coefficient in that cell is 0, so psi_e stays 0 and the update adds exactly
    0.0. Set dFD['cpml_plus_extra'] = 0 to reproduce the old (asymmetric) boundary.

    Returns a dict; the field/psi declarations and the update equations stay in the callers --
    they are what genuinely differs between the variants.
    """
    if layout not in ('interior', 'staircase', 'slab'):
        raise ValueError(f"layout must be 'interior', 'staircase' or 'slab', got {layout!r}.")
    active_shape = tuple(active_shape if active_shape is not None else grid.shape)
    active_spacing = tuple(active_spacing if active_spacing is not None else grid.spacing)
    active_extent = tuple((s - 1) * dsp for s, dsp in zip(active_shape, active_spacing))
    ax_index = {lab: n for n, lab in enumerate(labels)}

    pml_width = dFD.get('pml_width', 0)
    pml_faces = dFD.get('pml_faces', [])
    plus_extra = int(dFD.get('cpml_plus_extra', 1))

    # Overlapping PML slabs: these carry the directional psi recursions (psi_*xy depends only on
    # the y-PML, etc.), in both layouts.
    pml_sds = []
    if pml_width > 0:
        for ax, lab in enumerate(labels):
            if f'{lab}-' in pml_faces:
                pml_sds.append(PMLSubDomain(pml_width, ax, 'left'))
            if f'{lab}+' in pml_faces:
                # WHY one cell thicker on the '+' face: on the staggered grid the H
                # components sit half a cell inward, so their psi on a '+' face reaches
                # one cell deeper into the grid than the psi of E. The '+' slab must
                # cover that extra cell or the two faces are not mirror images (details
                # and the measured asymmetry are in this function's docstring).
                pml_sds.append(PMLSubDomain(pml_width + plus_extra, ax, 'right'))

    interior_sd = None
    pml_field_regions = []
    pml_inc_regions = []
    if layout == 'interior':
        interior_sd = InteriorSubDomain(pml_width=pml_width, pml_faces=pml_faces,
                                        plus_extra=plus_extra)
        all_subdomains = pml_sds + [interior_sd]
    elif layout == 'slab':
        # cpml_type2: one middle-form Inc region per face, covering EXACTLY the cells of
        # the matching pml_sds slab ('+' faces w+plus_extra thick). Same order as pml_sds.
        # WHY the same cells are declared a SECOND time as separate subdomain objects:
        # the pml_sds slabs are where each psi is COMPUTED (the recursion), these
        # regions are where psi is ADDED to the field (the Inc correction). If both
        # used one subdomain, devito would fuse the two steps into one loop; at a
        # given cell the next psi recursion would then read neighbouring field values
        # that the correction loop has not reached yet, and the layer is corrupted
        # (trap T4). Two distinct objects give two loop nests: all psi first, then
        # all corrections. See AnchoredPMLIncRegion for why the NAME must differ too.
        if pml_width > 0:
            for ax, lab in enumerate(labels):
                n_ax = active_shape[ax]
                if f'{lab}-' in pml_faces:
                    pml_inc_regions.append(AnchoredPMLIncRegion(
                        f'pml_inc_{lab}_left', ax, 'left', pml_width))
                if f'{lab}+' in pml_faces:
                    t = pml_width + plus_extra
                    pml_inc_regions.append(AnchoredPMLIncRegion(
                        f'pml_inc_{lab}_right', ax, 'right', t))
        all_subdomains = pml_sds + pml_inc_regions
    else:
        pml_field_regions = build_pml_field_regions(pml_width, pml_faces, axis_names=labels,
                                                    plus_extra=plus_extra)
        all_subdomains = pml_sds + pml_field_regions

    devito_grid = DevitoGrid(shape=active_shape, extent=active_extent,
                             subdomains=tuple(all_subdomains), dtype=sim_dtype)
    if layout == 'slab':
        from GeoHawk.simulations.devito_utils import check_slab_psi_mpi_topology
        check_slab_psi_mpi_topology(devito_grid, pml_faces, labels)
    dims = devito_grid.dimensions
    dim_of = {lab: dim for lab, dim in zip(labels, dims)}

    # --- lossy material update coefficients (sigma_m = 0 -> Ch_a = 1, Ch_b = dt/mu) ---
    space_order = dFD.get('FD_space_order', 2)
    eps_arr = _as_numpy(materials.epsilon.squeeze())
    mu_arr = _as_numpy(materials.mu.squeeze())
    sig_e_arr = _as_numpy(materials.sigma.squeeze())
    dt = grid.dt
    den_e = 2 * eps_arr + sig_e_arr * dt

    # --- homogeneity folding (2026-08-25) ---------------------------------------------
    # A coefficient every one of whose inputs was DECLARED homogeneous is a number, not a
    # field. Emitting it as a number drops one full-grid array from the kernel's working set
    # and one load per cell per timestep.
    #   Ce_a = (2eps - sig*dt)/(2eps + sig*dt)  -> constant if eps and sig are both uniform,
    #                                              AND == 1 whenever sig == 0, whatever eps is
    #   Ce_b = 2dt/(2eps + sig*dt)              -> constant if eps and sig are both uniform
    #   Ch_b = dt/mu                            -> constant if mu is uniform
    fold = uniform_coeff_folding(materials, sig_e_arr)

    def _coeff(name, values, _unused_fold):
        return make_update_coeff(name, values, fold[name], devito_grid=devito_grid,
                                 space_order=space_order, sim_dtype=sim_dtype)

    Ce_a = _coeff('Ce_a', (2 * eps_arr - sig_e_arr * dt) / den_e, None)
    Ce_b = _coeff('Ce_b', (2 * dt) / den_e, None)
    Ch_b = _coeff('Ch_b', dt / mu_arr, None)

    # --- 1-D CPML profiles per active axis: 'E' coefficients on the integer nodes (shift=0,
    #     staggered=NODE), 'H' coefficients on the half nodes (shift=0.5, staggered) ---
    pml_params = dFD.get('pml_params')
    # c = 1/sqrt(mu*eps), so the fastest wave in the layer has the SMALLEST mu*eps there.
    # Sized from the fastest wave INSIDE THE ABSORBING LAYER, not in the whole model
    # (CPML_LAYER_VELOCITY, user ruling 2026-10-19; see common.forward_utils.layer_max): the
    # layer is a copy of the model's outer ring and the damping acts only there, so a fast
    # target deep inside the model must leave it -- and every damping coefficient -- unchanged.
    # Computed on the GLOBAL numpy array (the same on every MPI rank). The time-step limit
    # still uses the whole model's maximum.
    min_mu_eps = layer_min(_as_numpy(materials.mu * materials.epsilon), pml_width, pml_faces)
    c_max = 1.0 / math.sqrt(min_mu_eps)
    # How strongly the absorbing layer damps the wave (O140, 2026-10-07).
    # In short: eps_bg = eps0 makes the damping depend on the fastest wave speed only, as in
    # the acoustic and elastic engines. The details:
    # The layer's damping rate is d = sigma / eps0 (the builder below divides by the
    # permittivity of free space, 8.8541878128e-12 F/m), and the builder sizes sigma as
    #     sigma_max = (power + 1) * c_max * eps_bg * ln(1/R_0) / (2 * layer thickness),
    # so the damping rate is proportional to c_max * (eps_bg / eps0). Passing eps_bg = eps0
    # makes it depend on the wave speed alone -- exactly what the acoustic and elastic
    # engines do -- and a wave crossing the layer and back is reduced to about R_0.
    # The value MUST be the same eps0 number the builder divides by (not scipy's
    # CODATA-2022 epsilon_0, 8.8541878188e-12), so that the two cancel exactly.
    #
    # Before O140 this line was eps_bg = min(eps). In a model with an air layer min(eps)
    # IS eps0, so those runs are unchanged bit for bit. In a model with no air (all soil,
    # eps_r = 9, say) it made the damping 9 times stronger than asked for. That sounds
    # harmless, but on a grid a damping profile that rises more steeply is itself seen as
    # a change of material, and part of the wave bounces off it. Measured (2-D TM,
    # eps_r = 9, layer 10 cells, R_0 = 1e-5, against a large-domain truth): reflection
    # 3.87e-4 with min(eps), 2.46e-5 with eps0.
    # Evidence: GPR_FWI_WORKSPACE/evidence_O140/.
    #
    # Why ONE c_max over all the LAYER cells (the fastest speed anywhere in the absorbing
    # layer, every face together) rather than one per face: a face in slower material (soil
    # below air) then gets more damping than it needs, never less, because the attenuation of
    # a wave crossing the layer scales with 1/c_local. (Until 2026-10-19 this was the fastest
    # speed in the whole model; an interior target then changed the layer, see above.)
    # The 2026-07-13 study measured an air/soil model (layer 8 cells,
    # R_0 = 1e-5) at ~1e-5 of peak with this choice, and a per-face "impedance-matched"
    # variant 5-10x worse -- the same lesson as above: too steep a profile reflects.
    # Study: GPR_FWI_WORKSPACE/test_devito_Maxwell_PML_layered_calibration/.
    eps_bg = 8.8541878128e-12


    def make_func(name, lab, stag):
        return Function(name=name, grid=devito_grid, dimensions=(dim_of[lab],), staggered=stag,
                        shape=(active_shape[ax_index[lab]],))

    kappa_inv = {lab: {'E': make_func(f'k_inv_{lab}E', lab, NODE),
                       'H': make_func(f'k_inv_{lab}H', lab, dim_of[lab])} for lab in labels}
    b_coeffs = {lab: {'E': make_func(f'b_{lab}E', lab, NODE),
                      'H': make_func(f'b_{lab}H', lab, dim_of[lab])} for lab in labels}
    c_coeffs = {lab: {'E': make_func(f'c_{lab}E', lab, NODE),
                      'H': make_func(f'c_{lab}H', lab, dim_of[lab])} for lab in labels}

    for lab in labels:
        n_ax = active_shape[ax_index[lab]]
        sp_ax = active_spacing[ax_index[lab]]
        k_NODE, b_NODE, c_NODE = compute_cpml_1d_arrays(
            n_ax, pml_width, sp_ax, f'{lab}-' in pml_faces, f'{lab}+' in pml_faces,
            c_max, eps_bg, dt, pml_params.power, pml_params.R_0, pml_params.a_max, pml_params.n,
            shift=0.0, kappa_max=pml_params.kappa_max, kappa_power=pml_params.kappa_power)
        k_HALF, b_HALF, c_HALF = compute_cpml_1d_arrays(
            n_ax, pml_width, sp_ax, f'{lab}-' in pml_faces, f'{lab}+' in pml_faces,
            c_max, eps_bg, dt, pml_params.power, pml_params.R_0, pml_params.a_max, pml_params.n,
            shift=0.5, kappa_max=pml_params.kappa_max, kappa_power=pml_params.kappa_power)
        # O137: freeze the unpaired '+' H sample (N-1/2) -- no image faces in this engine
        # (a PEC face is a painted conductive shell INSIDE the grid; the grid's outer '+' edge
        # beyond it is bare).
        k_HALF, b_HALF, c_HALF = pin_unpaired_plus_sample(k_HALF, b_HALF, c_HALF)
        kappa_inv[lab]['E'].data[:] = 1.0 / k_NODE
        kappa_inv[lab]['H'].data[:] = 1.0 / k_HALF
        b_coeffs[lab]['E'].data[:] = b_NODE
        c_coeffs[lab]['E'].data[:] = c_NODE
        b_coeffs[lab]['H'].data[:] = b_HALF
        c_coeffs[lab]['H'].data[:] = c_HALF

    return dict(devito_grid=devito_grid, dims=dims, dim_of=dim_of, ax_index=ax_index,
                pml_width=pml_width, pml_faces=pml_faces, plus_extra=plus_extra,
                pml_sds=pml_sds, interior_sd=interior_sd, pml_field_regions=pml_field_regions,
                pml_inc_regions=pml_inc_regions,
                space_order=space_order, dt=dt, active_extent=active_extent,
                eps_arr=eps_arr, mu_arr=mu_arr, sig_e_arr=sig_e_arr, den_e=den_e,
                c_max=c_max, eps_bg=eps_bg,
                Ce_a=Ce_a, Ce_b=Ce_b, Ch_b=Ch_b,
                kappa_inv=kappa_inv, b_coeffs=b_coeffs, c_coeffs=c_coeffs)


def _o129_rank_split_guard(eqs):
    """Refuse a parallel (MPI) split of the grid that puts absorbing-layer cells within the reach of
    the stencil from the boundary between two processes; such a split would give a wrong layer.
    Called by every Maxwell field-equation builder, so every operator built from them (forward,
    checkpoint, adjoint, Born) is covered. (O129)"""
    from GeoHawk.simulations.devito_utils import check_pml_layers_rank_split
    if eqs:
        check_pml_layers_rank_split(eqs[0].lhs.function.grid, eqs)


def cpml_type1_field_eqs(E, H, psi_e, psi_h, Ce_a, Ce_b, Ch_b,
                       kappa_inv, b_coeffs, c_coeffs, pml_sds, pml_field_regions,
                       fd_order=None, extra_rhs=None):
    """The equations of one 3-D time step with the CPML layer (cpml_type1 storage), for one set
    of fields (E, H) and their memory variables psi.

    Physics
    -------
    In this order (H first, then E, as in the leapfrog):

    1. inside the layer slabs, update H's memory variables, e.g. for Hx along z and y:
           psi_hx_z <- b_z * psi_hx_z + c_z * dEy/dz,   psi_hx_y <- b_y * psi_hx_y + c_y * dEz/dy
    2. on the whole grid:  Hx[n+1/2] = Hx + Ch_b * ( (1/kappa_z) dEy/dz - (1/kappa_y) dEz/dy )
    3. inside the layer:   Hx[n+1/2] += Ch_b * (psi_hx_z - psi_hx_y)
    4.-6. the same for E with the new H:
           Ex[n+1] = Ce_a * Ex + Ce_b * ( (1/kappa_y) dHz/dy - (1/kappa_z) dHy/dz )
                     (+ Ce_b * (psi_ex_y - psi_ex_z) inside the layer)

    and cyclically for the other components. Outside the layer 1/kappa = 1 and psi = 0, so the
    interior is exactly the plain Yee update. Steps 3 and 6 run once per cell on a
    non-overlapping partition of the layer ("staircase"), so corner cells are corrected once.

    Parameters
    ----------
    E, H : tuples (Ex, Ey, Ez), (Hx, Hy, Hz) of Devito TimeFunctions.
    psi_e, psi_h : tuples of dicts {axis: Function}, the 12 memory variables.
    Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs : from ``build_maxwell_cpml_setup``.
    pml_sds, pml_field_regions : the layer slabs and the staircase regions.
    fd_order : int or None
        Force the derivative order (used by the Hilbert companion fields); None = the fields' own.
    extra_rhs : dict or None
        Terms added to the main updates, keyed 'Ex' ... 'Hz' (used by the Born modelling).

    Returns
    -------
    list of Devito equations, in execution order.

    Notes for maintainers
    ---------------------
    Factored out of ``maxwell_equations_devito_CPML_type1`` so the SAME
    stencil can be applied to a second (Hilbert-source) field set without duplicating the
    equations. With the primary field set and ``fd_order=None`` the derivatives are the
    plain ``.dx/.dy/.dz`` shortcuts, so the default (source_hilbert off) path is
    bit-identical to the original inline block.

    Parameter details
    -----------------
    E, H          : (Ex, Ey, Ez), (Hx, Hy, Hz) TimeFunctions.
    psi_e, psi_h  : (psi_ex, psi_ey, psi_ez), (psi_hx, psi_hy, psi_hz) dicts of Functions.
    Ce_a/Ce_b/Ch_b, kappa_inv, b_coeffs, c_coeffs : shared material/CPML coefficients.
    pml_sds, pml_field_regions : the overlapping PML slabs and the staircase regions.
    fd_order : int or None. If None -> plain ``.dx`` (default; primary field; bit-identical).
        If given, force the FD derivative order independent of the fields' ``space_order``.
        Used so the Hilbert-source field set can carry a LARGE space_order (= halo, needed
        by the Hz FIR Hilbert convolution) while still propagating at the SAME low FD order
        as the primary field, so that U_H = H_t[U] holds.
    extra_rhs : dict or None.
        WHY THIS EXISTS (W1.g, 2026-09-04): to model the wave SCATTERED by a small change in
        the ground, this same six-component update has to run a second time on a second set of
        fields, driven by a source that the background wavefield supplies at every cell and
        every step. That source is the derivative of the update with respect to the material
        (tex/MAXWELL3D_WAVEFIELD_SYNC.tex, eq. bornH/bornE), and the cheapest exact way to
        apply it is to ADD it to the right-hand side of the three main field updates -- which
        is what this dict does. Keys are the component names ``'Ex','Ey','Ez','Hx','Hy','Hz'``;
        an absent key adds nothing.

        WHY IT IS ADDED TO THE MAIN UPDATE AND NOT TO THE ABSORBER INCREMENT: the perturbation
        of the ground is zero inside the absorbing layer AND on the model's outermost ring (the
        zero-padding rule the user fixed on 2026-09-04, enforced by the Born
        refusals), and those two sets together cover every cell
        on which an absorber memory variable is non-zero -- proved by index arithmetic in
        Lemma "The dropped terms are multiplied by zero" of the derivation. So the scattering
        source has no absorber part to add: omitting it is exact, not an approximation.

        The default None leaves every equation character-identical to what this function built
        before the parameter existed, which is the gate that guards the three existing callers
        (the forward, the Hilbert field set, and the checkpoint replay).
    """
    Ex, Ey, Ez = E
    Hx, Hy, Hz = H
    psi_ex, psi_ey, psi_ez = psi_e
    psi_hx, psi_hy, psi_hz = psi_h

    def _d(f, ax):
        # f.dx / f.dy / f.dz, optionally forced to a fixed FD order (halo-independent).
        return getattr(f, 'd' + ax) if fd_order is None else getattr(f, 'd' + ax)(fd_order=fd_order)

    eqs = []
    extra_rhs = extra_rhs or {}

    def _plus(expr, key):
        # Same spelling as the 2-D TM builder's helper (W1.d), so the two Born couplings are
        # read side by side rather than compared. An absent key returns the expression itself,
        # object-identical, which is what keeps the default path character-identical -- measured
        # as 66/66 equations byte-identical across the base and package trees by
        # jacobian_wavefield_sync/w1g/ab_generated_equations.py.
        #
        # WHY THE SOURCE IS ADDED OUTSIDE THE COEFFICIENT: the scattering source of
        # tex/MAXWELL3D_WAVEFIELD_SYNC.tex eq. twoleg is an additive term in the update, not a
        # perturbation of the curl it multiplies; adding it inside would give its transpose an
        # extra factor of the update coefficient.
        return expr + extra_rhs[key] if key in extra_rhs else expr

    # --- H-Field Update ---
    # (1) psi_h recursions on the overlapping PML slabs (identical to claude).
    for sd in pml_sds:
        if sd.axis == 0:
            eqs += [Eq(psi_hy['x'], b_coeffs['x']['H']*psi_hy['x'] + c_coeffs['x']['H']*_d(Ez,'x'), subdomain=sd),
                    Eq(psi_hz['x'], b_coeffs['x']['H']*psi_hz['x'] + c_coeffs['x']['H']*_d(Ey,'x'), subdomain=sd)]
        if sd.axis == 1:
            eqs += [Eq(psi_hx['y'], b_coeffs['y']['H']*psi_hx['y'] + c_coeffs['y']['H']*_d(Ez,'y'), subdomain=sd),
                    Eq(psi_hz['y'], b_coeffs['y']['H']*psi_hz['y'] + c_coeffs['y']['H']*_d(Ex,'y'), subdomain=sd)]
        if sd.axis == 2:
            eqs += [Eq(psi_hx['z'], b_coeffs['z']['H']*psi_hx['z'] + c_coeffs['z']['H']*_d(Ey,'z'), subdomain=sd),
                    Eq(psi_hy['z'], b_coeffs['z']['H']*psi_hy['z'] + c_coeffs['z']['H']*_d(Ex,'z'), subdomain=sd)]

    # (2) H main update -- WHOLE GRID with 1/kappa stretch (Ch_a = 1, sig_m = 0).
    eqs += [Eq(Hx.forward, _plus(Hx + Ch_b*(kappa_inv['z']['H']*_d(Ey,'z') - kappa_inv['y']['H']*_d(Ez,'y')), 'Hx')),
            Eq(Hy.forward, _plus(Hy + Ch_b*(kappa_inv['x']['H']*_d(Ez,'x') - kappa_inv['z']['H']*_d(Ex,'z')), 'Hy')),
            Eq(Hz.forward, _plus(Hz + Ch_b*(kappa_inv['y']['H']*_d(Ex,'y') - kappa_inv['x']['H']*_d(Ey,'x')), 'Hz'))]

    # (3) H psi increment -- PML shell only (staircase). psi == 0 elsewhere.
    for sd in pml_field_regions:
        eqs += [Inc(Hx.forward, Ch_b*(psi_hx['z'] - psi_hx['y']), subdomain=sd),
                Inc(Hy.forward, Ch_b*(psi_hy['x'] - psi_hy['z']), subdomain=sd),
                Inc(Hz.forward, Ch_b*(psi_hz['y'] - psi_hz['x']), subdomain=sd)]

    # --- E-Field Update ---
    # (1) psi_e recursions on the overlapping PML slabs (use H.forward).
    for sd in pml_sds:
        if sd.axis == 0:
            eqs += [Eq(psi_ey['x'], b_coeffs['x']['E']*psi_ey['x'] + c_coeffs['x']['E']*_d(Hz.forward,'x'), subdomain=sd),
                    Eq(psi_ez['x'], b_coeffs['x']['E']*psi_ez['x'] + c_coeffs['x']['E']*_d(Hy.forward,'x'), subdomain=sd)]
        if sd.axis == 1:
            eqs += [Eq(psi_ex['y'], b_coeffs['y']['E']*psi_ex['y'] + c_coeffs['y']['E']*_d(Hz.forward,'y'), subdomain=sd),
                    Eq(psi_ez['y'], b_coeffs['y']['E']*psi_ez['y'] + c_coeffs['y']['E']*_d(Hx.forward,'y'), subdomain=sd)]
        if sd.axis == 2:
            eqs += [Eq(psi_ex['z'], b_coeffs['z']['E']*psi_ex['z'] + c_coeffs['z']['E']*_d(Hy.forward,'z'), subdomain=sd),
                    Eq(psi_ey['z'], b_coeffs['z']['E']*psi_ey['z'] + c_coeffs['z']['E']*_d(Hx.forward,'z'), subdomain=sd)]

    # (2) E main update -- WHOLE GRID with 1/kappa stretch (uses H.forward).
    eqs += [Eq(Ex.forward, _plus(Ce_a*Ex + Ce_b*(kappa_inv['y']['E']*_d(Hz.forward,'y') - kappa_inv['z']['E']*_d(Hy.forward,'z')), 'Ex')),
            Eq(Ey.forward, _plus(Ce_a*Ey + Ce_b*(kappa_inv['z']['E']*_d(Hx.forward,'z') - kappa_inv['x']['E']*_d(Hz.forward,'x')), 'Ey')),
            Eq(Ez.forward, _plus(Ce_a*Ez + Ce_b*(kappa_inv['x']['E']*_d(Hy.forward,'x') - kappa_inv['y']['E']*_d(Hx.forward,'y')), 'Ez'))]

    # (3) E psi increment -- PML shell only (staircase).
    for sd in pml_field_regions:
        eqs += [Inc(Ex.forward, Ce_b*(psi_ex['y'] - psi_ex['z']), subdomain=sd),
                Inc(Ey.forward, Ce_b*(psi_ey['z'] - psi_ey['x']), subdomain=sd),
                Inc(Ez.forward, Ce_b*(psi_ez['x'] - psi_ez['y']), subdomain=sd)]

    _o129_rank_split_guard(eqs)
    return eqs


# The Hilbert-source DIRECTION DECOMPOSITION (build_hilbert_field_set, build_direction_receivers)
# lives in maxwell/direction_separation.py (MAXWELL-HILBERT-SPLIT, user ruling 2026-10-21).


def cpml_type1_tm_field_eqs(Ew, Hj, Hk, psi_ej, psi_ek, psi_hj, psi_hk,
                             Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                             pml_sds, pml_field_regions, ax_index, j, k, d, extra_rhs=None):
    """The equations of one 2-D TM time step with the CPML layer: the out-of-plane E_w and the
    two in-plane magnetic components H_j, H_k (for a (nx, 1, nz) grid: Ey, Hz, Hx).

    This is the 3D ``cpml_type1_field_eqs`` specialized to a plane: with the invariant
    axis w, every d/dw vanishes and the two in-plane E components are identically zero,
    so the 3D curl triplet collapses to (writing the cyclic successors of w as (j, k),
    i.e. (j,k) = ('z','x') for w = 'y'):

        H_j.fwd = H_j - Ch_b*( kinv[k]['H'] * d_k(E_w) )
        H_k.fwd = H_k + Ch_b*( kinv[j]['H'] * d_j(E_w) )
        E_w.fwd = Ce_a*E_w + Ce_b*( kinv[j]['E']*d_j(H_k.fwd) - kinv[k]['E']*d_k(H_j.fwd) )

    The signs are inherited from the 3D cyclic rule, not re-derived, so a 2D TM run and a
    3D thin-slab run of the same physical problem carry the same polarity.

    Structure (identical to type1, and this is where the speed comes from):
      1. psi recursions on the OVERLAPPING PML slabs (`pml_sds`) -- psi traffic stays
         confined to the PML shell;
      2. ONE uniform main update over the WHOLE grid carrying 1/kappa (kappa_inv == 1
         outside the PML, so the interior is bit-identical to a plain Yee update);
      3. a cheap additive psi correction (Inc) on the NON-overlapping PML staircase
         (`pml_field_regions`), so every PML cell is corrected exactly once.

    `d(field, axis_label)` returns the FD derivative along a physical axis; `ax_index`
    maps a physical axis label to its Devito axis number (0 or 1).

    ``extra_rhs`` (W1.d, 2026-09-03): an optional dict {'E': expr, 'Hj': expr, 'Hk': expr} of
    terms ADDED to the three main updates -- the streaming Born forward's scattering sources,
    formed from the reference fields in the same operator. None (the default) leaves every
    equation exactly as before (character-identical, checked); an absent key adds nothing.
    """
    eqs = []
    extra_rhs = extra_rhs or {}

    def _plus(expr, key):
        return expr + extra_rhs[key] if key in extra_rhs else expr

    # --- H-Field Update ---
    # (1) psi_h recursions on the overlapping PML slabs.
    for sd in pml_sds:
        if sd.axis == ax_index[k]:
            eqs.append(Eq(psi_hj, b_coeffs[k]['H'] * psi_hj + c_coeffs[k]['H'] * d(Ew, k), subdomain=sd))
        if sd.axis == ax_index[j]:
            eqs.append(Eq(psi_hk, b_coeffs[j]['H'] * psi_hk + c_coeffs[j]['H'] * d(Ew, j), subdomain=sd))

    # (2) H main update -- WHOLE GRID with 1/kappa stretch (Ch_a = 1, sig_m = 0).
    eqs += [Eq(Hj.forward, _plus(Hj - Ch_b * (kappa_inv[k]['H'] * d(Ew, k)), 'Hj')),
            Eq(Hk.forward, _plus(Hk + Ch_b * (kappa_inv[j]['H'] * d(Ew, j)), 'Hk'))]

    # (3) H psi increment -- PML shell only (staircase). psi == 0 elsewhere.
    for sd in pml_field_regions:
        eqs += [Inc(Hj.forward, -Ch_b * psi_hj, subdomain=sd),
                Inc(Hk.forward,  Ch_b * psi_hk, subdomain=sd)]

    # --- E-Field Update ---
    # (1) psi_e recursions on the overlapping PML slabs (use H.forward).
    for sd in pml_sds:
        if sd.axis == ax_index[j]:
            eqs.append(Eq(psi_ej, b_coeffs[j]['E'] * psi_ej + c_coeffs[j]['E'] * d(Hk.forward, j), subdomain=sd))
        if sd.axis == ax_index[k]:
            eqs.append(Eq(psi_ek, b_coeffs[k]['E'] * psi_ek + c_coeffs[k]['E'] * d(Hj.forward, k), subdomain=sd))

    # (2) E main update -- WHOLE GRID with 1/kappa stretch (uses H.forward).
    eqs.append(Eq(Ew.forward, _plus(Ce_a * Ew + Ce_b * (kappa_inv[j]['E'] * d(Hk.forward, j)
                                                        - kappa_inv[k]['E'] * d(Hj.forward, k)), 'E')))

    # (3) E psi increment -- PML shell only (staircase).
    for sd in pml_field_regions:
        eqs.append(Inc(Ew.forward, Ce_b * (psi_ej - psi_ek), subdomain=sd))

    _o129_rank_split_guard(eqs)
    return eqs


def declare_tm_slab_psi(cs, w, j, k, name_suffix=''):
    """Create the 2-D TM memory variables psi only inside the absorbing slabs (tm_cpml_type2),
    instead of on the whole grid, to save memory.

    Notes for maintainers
    ---------------------
    SLAB psi for the tm_cpml_type2 stencil: per (axis, side) Functions on the PMLSubDomain's
    own SubDimension, allocated w (left) / w+plus_extra (right) thick along their axis
    instead of full-grid. Validated against the full-psi TM solver at machine precision in
    workspace test_devito_TM_cpml_type2 (2026-08-19), which also measured the five devito
    traps this function exists to honour:

      T1 devito indexes a Function-on-SubDimension by PARENT coordinates (no local remap):
         '-' faces fit by origin coincidence; '+' faces are accessed through
         ``f.subs(own, own - (parent_max - thick + 1))`` or they read out of bounds.
      T2 ``staggered=`` must name the slab array's OWN SubDimension on the slab axis --
         the parent dim is accepted silently but degrades the recursion derivative to
         NODE + 0.5-averaging (~1% boundary error, no warning).
      T5 a NODE psi must say ``staggered=NODE`` EXPLICITLY -- ``staggered=None`` is NOT
         NODE: the RHS derivative then lowers to the centred instead of the
         staggered-to-node stencil (O(1)-relative PML response error).
      (T3 -- per-axis Inc -- and T4 -- middle-form Inc regions -- live in
       :func:`cpml_type2_tm_field_eqs` and ``build_maxwell_cpml_setup(layout='slab')``.)

    Families and their homes (same wiring as :func:`cpml_type1_tm_field_eqs`):
    psi_hj on the axis-k slabs (staggered k), psi_hk on axis j (staggered j),
    psi_ej on axis j (NODE), psi_ek on axis k (NODE).

    Returns ``(acc, stores, rec_of_axis, inc_of_axis)``: ``acc[(family, side)]`` maps
    'rec' / 'inc' to the accessor valid on that face's recursion slab / Inc region;
    ``stores`` are the raw Functions (state fields, checkpoint-packable); the two rosters
    list each axis label's PMLSubDomains (recursion) and middle-form regions (Inc).

    ``name_suffix`` (SYNC_SLAB_PSI stage 1, 2026-10-15) is appended to every array name, so a
    SECOND field set on the same medium -- the scattered field of the streaming Born ('q') or
    the back-propagated field of the gradient ('ad') -- gets its own memory variables psi on the
    SAME absorbing slabs. Each wave needs its own psi: psi is a running sum of that wave's own
    past derivatives, so two waves sharing one psi would each feel the other's absorber memory.
    The default '' gives exactly the names used before the parameter existed (same convention as
    ``declare_type1_slab_psi(cs, name_suffix=...)`` in 3-D).
    """
    dims, labels = cs['dims'], tuple(cs['ax_index'])
    ax_index, so = cs['ax_index'], cs['space_order']
    devito_grid = cs['devito_grid']
    home_axis = {'psi_hj': k, 'psi_hk': j, 'psi_ej': j, 'psi_ek': k}
    stag_axis = {'psi_hj': k, 'psi_hk': j, 'psi_ej': None, 'psi_ek': None}
    name_of = {'psi_hj': f'psi_h{j}{k}', 'psi_hk': f'psi_h{k}{j}',
               'psi_ej': f'psi_e{w}{j}', 'psi_ek': f'psi_e{w}{k}'}

    rec_of_axis = {lab: [] for lab in labels}
    inc_of_axis = {lab: [] for lab in labels}
    acc, stores = {}, []
    if len(cs['pml_inc_regions']) != len(cs['pml_sds']):
        raise ValueError("layout='slab' setup expected: one pml_inc_region per pml_sds slab "
                         f"(got {len(cs['pml_inc_regions'])} vs {len(cs['pml_sds'])}).")
    for sd, inc_sd in zip(cs['pml_sds'], cs['pml_inc_regions']):
        lab = labels[sd.axis]
        rec_of_axis[lab].append(sd)
        inc_of_axis[lab].append(inc_sd)
        thick = sd.pml_width                    # '+' slabs already carry +plus_extra
        parent = dims[sd.axis]
        rec_dim = sd.dimensions[sd.axis]
        inc_dim = inc_sd.dimensions[sd.axis]
        shp = list(devito_grid.shape); shp[sd.axis] = thick
        fdims = list(dims); fdims[sd.axis] = rec_dim
        for fam, home in home_axis.items():
            if home != lab:
                continue
            st = NODE                            # T5: explicit NODE, never None
            if stag_axis[fam] is not None:       # T2: the slab's own dim on the slab axis
                st = (rec_dim if ax_index[stag_axis[fam]] == sd.axis
                      else dims[ax_index[stag_axis[fam]]])
            f = Function(name=f'{name_of[fam]}_{sd.side[0]}{name_suffix}', dimensions=tuple(fdims),
                         shape=tuple(shp), grid=devito_grid, space_order=so, staggered=st)
            f.data[:] = 0.0
            stores.append(f)
            if sd.side == 'left':                # T1
                a_rec = f
                a_inc = f.subs(rec_dim, inc_dim)
            else:
                off = parent.symbolic_max - thick + 1
                a_rec = f.subs(rec_dim, rec_dim - off)
                a_inc = f.subs(rec_dim, inc_dim - off)
            acc[(fam, sd.side)] = {'rec': a_rec, 'inc': a_inc}
    return acc, stores, rec_of_axis, inc_of_axis


def cpml_type2_tm_field_eqs(Ew, Hj, Hk, acc, rec_of_axis, inc_of_axis,
                            Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs, j, k, d,
                            extra_rhs=None):
    """The 2-D TM time step of :func:`cpml_type1_tm_field_eqs` with the memory variables stored
    only inside the slabs (tm_cpml_type2): same physics, less memory, faster.

    Notes for maintainers
    ---------------------
    :func:`cpml_type1_tm_field_eqs` with SLAB psi: identical psi recursions and
    whole-grid main updates; only the psi storage and the Inc geometry change.

      T3: each psi's Inc runs on its OWN axis's slabs (a slab array cannot be read on
          another axis's region -- that is out of bounds, not zero), so the fused
          ``Ce_b*(psi_ej - psi_ek)`` staircase Inc splits into two per-axis Incs. PML
          corner cells therefore sum in a different order: physically identical to
          type1-TM, NOT bit-identical (measured ~1e-13 after 800 fp64 steps).
      T4: the Inc iterates the middle-form ``pml_inc_regions`` -- never the recursion
          slabs themselves -- so devito cannot fuse an Inc(H, psi_h) with the following
          psi_e recursion (an illegal fusion on the subs-indexed '+' faces that the
          dependence analysis misses; O(1) PML error when it happens).

    ``extra_rhs`` (SYNC_SLAB_PSI stage 1, 2026-10-15): the same optional dict
    {'E': expr, 'Hj': expr, 'Hk': expr} as :func:`cpml_type1_tm_field_eqs`, with the same
    meaning -- the scattering sources of the streaming Born forward, ADDED to the three
    whole-grid main updates and nowhere else (not to the psi recursions, not to the psi
    increments). Why that is exact: the ground perturbation is zero in the absorbing layer and
    on the model's outermost ring, which together cover every cell where psi is non-zero (the
    lemma quoted in the type1 docstring does not depend on where psi is STORED). It is spelled
    exactly as in type1 (``_plus``) so the two layouts receive the identical source expression.
    None (the default) returns every equation object-identical to the version without the
    parameter (the forward, the checkpoint replay and every other existing caller).
    """
    extra_rhs = extra_rhs or {}

    def _plus(expr, key):
        # An absent key returns the expression itself, object-identical: default path unchanged.
        return expr + extra_rhs[key] if key in extra_rhs else expr

    R = lambda fam, sd: acc[(fam, sd.side)]['rec']
    eqs = []
    # --- H update: (1) psi_h recursions on the recursion slabs (regions as in type1). ---
    for sd in rec_of_axis[k]:
        p = R('psi_hj', sd)
        eqs.append(Eq(p, b_coeffs[k]['H'] * p + c_coeffs[k]['H'] * d(Ew, k), subdomain=sd))
    for sd in rec_of_axis[j]:
        p = R('psi_hk', sd)
        eqs.append(Eq(p, b_coeffs[j]['H'] * p + c_coeffs[j]['H'] * d(Ew, j), subdomain=sd))
    # (2) H main update -- whole grid, verbatim type1.
    eqs += [Eq(Hj.forward, _plus(Hj - Ch_b * (kappa_inv[k]['H'] * d(Ew, k)), 'Hj')),
            Eq(Hk.forward, _plus(Hk + Ch_b * (kappa_inv[j]['H'] * d(Ew, j)), 'Hk'))]
    # (3) H psi increment -- per-axis middle-form regions (T3 + T4).
    for sd, inc_sd in zip(rec_of_axis[k], inc_of_axis[k]):
        eqs.append(Inc(Hj.forward, -Ch_b * acc[('psi_hj', sd.side)]['inc'], subdomain=inc_sd))
    for sd, inc_sd in zip(rec_of_axis[j], inc_of_axis[j]):
        eqs.append(Inc(Hk.forward, Ch_b * acc[('psi_hk', sd.side)]['inc'], subdomain=inc_sd))
    # --- E update: (1) psi_e recursions (read H.forward). ---
    for sd in rec_of_axis[j]:
        p = R('psi_ej', sd)
        eqs.append(Eq(p, b_coeffs[j]['E'] * p + c_coeffs[j]['E'] * d(Hk.forward, j), subdomain=sd))
    for sd in rec_of_axis[k]:
        p = R('psi_ek', sd)
        eqs.append(Eq(p, b_coeffs[k]['E'] * p + c_coeffs[k]['E'] * d(Hj.forward, k), subdomain=sd))
    # (2) E main update -- whole grid, verbatim type1.
    eqs.append(Eq(Ew.forward, _plus(Ce_a * Ew + Ce_b * (kappa_inv[j]['E'] * d(Hk.forward, j)
                                                        - kappa_inv[k]['E'] * d(Hj.forward, k)), 'E')))
    # (3) E psi increment: type1's fused Ce_b*(psi_ej - psi_ek) split per axis (T3).
    for sd, inc_sd in zip(rec_of_axis[j], inc_of_axis[j]):
        eqs.append(Inc(Ew.forward, Ce_b * acc[('psi_ej', sd.side)]['inc'], subdomain=inc_sd))
    for sd, inc_sd in zip(rec_of_axis[k], inc_of_axis[k]):
        eqs.append(Inc(Ew.forward, -Ce_b * acc[('psi_ek', sd.side)]['inc'], subdomain=inc_sd))
    _o129_rank_split_guard(eqs)
    return eqs


# ---------------------------------------------------------------------------
# cpml_type2 (3D): SLAB psi -- the 12 CPML memory variables on per-(axis, side)
# Functions over the PMLSubDomains' own SubDimensions instead of full-grid arrays.
# Same five traps as the TM version (see declare_tm_slab_psi); validated in the
# workspace experiment exp5_type1_T4.py (machine precision vs cpml_type1_field_eqs,
# CPU + 3090, incl. an asymmetric partial-face/layered config; 320^3 fp32 on the
# 3090: 38-40% faster, psi 1694 MB -> 88 MB).
# ---------------------------------------------------------------------------
# family -> staggering; family -> home axes are fixed by cpml_type1_field_eqs.
# E-psi stagger never contains its home axis in 3D (psi_ex lives on y/z slabs but is
# staggered x) -- so only the H-psi need the T2 subdim mapping, and T5 (NODE) cannot
# arise: all 12 psi are staggered.
_T2_STAG_OF = {'psi_hx': ('y', 'z'), 'psi_hy': ('x', 'z'), 'psi_hz': ('x', 'y'),
               'psi_ex': ('x',), 'psi_ey': ('y',), 'psi_ez': ('z',)}


_T2_FAM_BY_AXIS = {'x': ['psi_hy', 'psi_hz', 'psi_ey', 'psi_ez'],
                   'y': ['psi_hx', 'psi_hz', 'psi_ex', 'psi_ez'],
                   'z': ['psi_hx', 'psi_hy', 'psi_ex', 'psi_ey']}


def declare_type1_slab_psi(cs, name_suffix='', space_order=None):
    """Create the 12 memory variables psi of the 3-D CPML only inside the absorbing slabs
    (cpml_type2/3), instead of on the whole grid: on an RTX 3090 at 320^3 fp32 this cut psi memory
    from 1694 MB to 88 MB.

    Notes for maintainers
    ---------------------
    SLAB psi for the 3D type2 stencil (cs from build_maxwell_cpml_setup(layout='slab')).

    Returns ``(acc, stores, rec_of, inc_of, side_of)``: ``acc[(fam, lab, side)]`` maps
    'rec'/'inc' to the accessor valid on that face's recursion slab / middle-form Inc
    region; ``stores`` are the raw Functions (state fields; the checkpoint store packs
    them as ('raw', shape)); the rosters list each axis label's regions in face order.
    Traps honoured here: T1 (right faces via subs offset), T2 (slab-axis stagger names
    the slab's own SubDimension). T3/T4 live in :func:`cpml_type2_field_eqs` and the
    layout='slab' setup."""
    labels = ('x', 'y', 'z')
    dims = cs['dims']
    dg = cs['devito_grid']
    so = int(space_order) if space_order is not None else cs['space_order']
    ax_index = {lab: i for i, lab in enumerate(labels)}
    if len(cs['pml_inc_regions']) != len(cs['pml_sds']):
        raise ValueError("layout='slab' setup expected: one pml_inc_region per pml_sds slab "
                         f"(got {len(cs['pml_inc_regions'])} vs {len(cs['pml_sds'])}).")
    rec_of = {lab: [] for lab in labels}
    inc_of = {lab: [] for lab in labels}
    side_of, acc, stores = {}, {}, []
    for sd, inc_sd in zip(cs['pml_sds'], cs['pml_inc_regions']):
        lab = labels[sd.axis]
        rec_of[lab].append(sd)
        inc_of[lab].append(inc_sd)
        side_of[sd] = side_of[inc_sd] = sd.side
        thick = sd.pml_width                       # '+' slabs already carry +plus_extra
        parent = dims[sd.axis]
        rec_dim = sd.dimensions[sd.axis]
        inc_dim = inc_sd.dimensions[sd.axis]
        shp = list(dg.shape); shp[sd.axis] = thick
        fdims = list(dims); fdims[sd.axis] = rec_dim
        for fam in _T2_FAM_BY_AXIS[lab]:
            stag = tuple(rec_dim if ax_index[s] == sd.axis else dims[ax_index[s]]
                         for s in _T2_STAG_OF[fam])   # T2
            stag = stag[0] if len(stag) == 1 else stag
            f = Function(name=f'{fam}{lab}_{sd.side[0]}{name_suffix}', dimensions=tuple(fdims),
                         shape=tuple(shp), grid=dg, space_order=so, staggered=stag)
            f.data[:] = 0.0
            stores.append(f)
            if sd.side == 'left':                  # T1
                rec_a, inc_a = f, f.subs(rec_dim, inc_dim)
            else:
                off = parent.symbolic_max - thick + 1
                rec_a = f.subs(rec_dim, rec_dim - off)
                inc_a = f.subs(rec_dim, inc_dim - off)
            acc[(fam, lab, sd.side)] = {'rec': rec_a, 'inc': inc_a}
    return acc, stores, rec_of, inc_of, side_of


def cpml_type2_field_eqs(E, H, acc, rec_of, inc_of, side_of,
                         Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                         fd_order=None, extra_rhs=None):
    """The 3-D time step of :func:`cpml_type1_field_eqs` with the memory variables stored only
    inside the slabs (cpml_type2/3): same physics (equal to round-off), less memory (type2 also measured faster).

    Notes for maintainers
    ---------------------
    :func:`cpml_type1_field_eqs` with SLAB psi: identical psi recursions and
    whole-grid main updates; the psi Inc splits per axis (T3) and iterates the
    middle-form ``pml_inc_regions`` (T4 -- never the recursion slabs, or devito's
    cluster Fusion can illegally merge an Inc(H, psi_h) with the following psi_e
    recursion on the subs-indexed '+' faces). PML corner cells therefore sum in a
    different order: physically identical to type1, NOT bit-identical.

    ``extra_rhs`` (SYNC_SLAB_PSI stage 1, 2026-10-15): the same optional dict as in
    :func:`cpml_type1_field_eqs`, keys 'Ex' ... 'Hz' -- the scattering sources of the streaming
    Born forward (tex/MAXWELL3D_WAVEFIELD_SYNC.tex, eq. bornH/bornE), ADDED to the six whole-grid
    main updates only. The psi recursions and the psi increments get nothing, exactly as in type1:
    the ground perturbation vanishes wherever psi can be non-zero (absorbing layer plus the
    model's outermost ring), and that argument does not depend on where psi is stored. Same
    spelling as type1 (``_plus``), so both layouts receive the identical source expression.
    None (the default) leaves every equation object-identical to the version without the
    parameter (the forward, the Hilbert companion and the checkpoint replay)."""
    Ex, Ey, Ez = E
    Hx, Hy, Hz = H
    extra_rhs = extra_rhs or {}

    def _plus(expr, key):
        # An absent key returns the expression itself, object-identical: default path unchanged.
        return expr + extra_rhs[key] if key in extra_rhs else expr

    def d(f, ax):
        # fd_order (as in cpml_type1_field_eqs): force the derivative order independent of the
        # fields' halo -- the Hilbert companion set carries a LARGE space_order but must
        # propagate at the primary field's order so that U_H = H_t[U].
        return getattr(f, 'd' + ax) if fd_order is None else getattr(f, 'd' + ax)(fd_order=fd_order)

    R = lambda fam, lab, sd: acc[(fam, lab, side_of[sd])]['rec']
    I = lambda fam, lab, sd: acc[(fam, lab, side_of[sd])]['inc']
    # recursion sources and signed Inc targets, straight from cpml_type1_field_eqs
    H_REC = {'x': [('psi_hy', Ez), ('psi_hz', Ey)],
             'y': [('psi_hx', Ez), ('psi_hz', Ex)],
             'z': [('psi_hx', Ey), ('psi_hy', Ex)]}
    E_REC = {'x': [('psi_ey', lambda: Hz.forward), ('psi_ez', lambda: Hy.forward)],
             'y': [('psi_ex', lambda: Hz.forward), ('psi_ez', lambda: Hx.forward)],
             'z': [('psi_ex', lambda: Hy.forward), ('psi_ey', lambda: Hx.forward)]}
    H_INC = {'x': [(Hy, +1, 'psi_hy'), (Hz, -1, 'psi_hz')],
             'y': [(Hx, -1, 'psi_hx'), (Hz, +1, 'psi_hz')],
             'z': [(Hx, +1, 'psi_hx'), (Hy, -1, 'psi_hy')]}
    E_INC = {'x': [(Ey, -1, 'psi_ey'), (Ez, +1, 'psi_ez')],
             'y': [(Ex, +1, 'psi_ex'), (Ez, -1, 'psi_ez')],
             'z': [(Ex, -1, 'psi_ex'), (Ey, +1, 'psi_ey')]}
    eqs = []
    for lab in ('x', 'y', 'z'):                     # (1) psi_h recursions, rec slabs
        for sd in rec_of[lab]:
            for fam, srcf in H_REC[lab]:
                p = R(fam, lab, sd)
                eqs.append(Eq(p, b_coeffs[lab]['H'] * p + c_coeffs[lab]['H'] * d(srcf, lab),
                              subdomain=sd))
    # (2) H main update -- whole grid, verbatim type1.
    eqs += [Eq(Hx.forward, _plus(Hx + Ch_b * (kappa_inv['z']['H'] * d(Ey, 'z') - kappa_inv['y']['H'] * d(Ez, 'y')), 'Hx')),
            Eq(Hy.forward, _plus(Hy + Ch_b * (kappa_inv['x']['H'] * d(Ez, 'x') - kappa_inv['z']['H'] * d(Ex, 'z')), 'Hy')),
            Eq(Hz.forward, _plus(Hz + Ch_b * (kappa_inv['y']['H'] * d(Ex, 'y') - kappa_inv['x']['H'] * d(Ey, 'x')), 'Hz'))]
    for lab in ('x', 'y', 'z'):                     # (3) H psi Inc, middle-form (T3+T4)
        for sd, inc_sd in zip(rec_of[lab], inc_of[lab]):
            for tgt, sign, fam in H_INC[lab]:
                eqs.append(Inc(tgt.forward, sign * Ch_b * I(fam, lab, sd), subdomain=inc_sd))
    for lab in ('x', 'y', 'z'):                     # (4) psi_e recursions (read H.forward)
        for sd in rec_of[lab]:
            for fam, srcf in E_REC[lab]:
                p = R(fam, lab, sd)
                eqs.append(Eq(p, b_coeffs[lab]['E'] * p + c_coeffs[lab]['E'] * d(srcf(), lab),
                              subdomain=sd))
    # (5) E main update -- whole grid, verbatim type1.
    eqs += [Eq(Ex.forward, _plus(Ce_a * Ex + Ce_b * (kappa_inv['y']['E'] * d(Hz.forward, 'y') - kappa_inv['z']['E'] * d(Hy.forward, 'z')), 'Ex')),
            Eq(Ey.forward, _plus(Ce_a * Ey + Ce_b * (kappa_inv['z']['E'] * d(Hx.forward, 'z') - kappa_inv['x']['E'] * d(Hz.forward, 'x')), 'Ey')),
            Eq(Ez.forward, _plus(Ce_a * Ez + Ce_b * (kappa_inv['x']['E'] * d(Hy.forward, 'x') - kappa_inv['y']['E'] * d(Hx.forward, 'y')), 'Ez'))]
    for lab in ('x', 'y', 'z'):                     # (6) E psi Inc, middle-form (T3+T4)
        for sd, inc_sd in zip(rec_of[lab], inc_of[lab]):
            for tgt, sign, fam in E_INC[lab]:
                eqs.append(Inc(tgt.forward, sign * Ce_b * I(fam, lab, sd), subdomain=inc_sd))
    _o129_rank_split_guard(eqs)
    return eqs


def build_maxwell_cpml_workspace_type1(dFD, grid, materials, sim_dtype):
    """Build a complete 3-D CPML simulation set-up (grid, six fields, memory variables,
    coefficients and equations) for cpml_type1 (dFD['psi_layout'] = 'full') or cpml_type2
    ('slab'), for the tools that re-run or reverse the forward (checkpointing, band saving).

    Returns
    -------
    dict
        devito_grid, field_map {'Ex': ..., 'Hz': ...}, eqs, state_fields (the six fields and the
        12 psi), the coefficients Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
        scaling_for (the source coefficient of a component), variant='type1'; plus the Hilbert
        companion set when dFD['source_hilbert'] is set.

    Notes for maintainers
    ---------------------
    type1 variant of build_maxwell_cpml_workspace: builds the SAME forward physics as
    ``maxwell_equations_devito_CPML_type1`` (whole-grid main update + single-buffer
    psi ``Function`` + Inc on the PML staircase), returning the same dict format so the reverse-time
    tools (checkpointing recompute, band-save) can drive type1's forward. Interior update is
    kappa_inv==1 (exact) → bit-identical to the plain loss-free leapfrog, so band-save + reverse
    reconstruction reach machine precision. NOTE: state_fields' 12 psi are single-buffer Functions
    (no time slot) -- callers that snapshot state must branch TimeFunction vs Function."""
    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))
    # psi storage layout is BASE configuration (D12): 'full' = type1 (full-grid psi,
    # staircase Inc); 'slab' = cpml_type2 (SubDimension slab psi, middle-form Inc
    # regions). Same physics, same whole-grid main update; validated at machine
    # precision in the workspace experiment exp5_type1_T4.py (2026-08-19).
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

    Ex, Ey, Ez = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s)
                  for n, s in zip(['Ex', 'Ey', 'Ez'], [x, y, z])]
    Hx, Hy, Hz = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s)
                  for n, s in zip(['Hx', 'Hy', 'Hz'], [(y, z), (x, z), (x, y)])]

    if psi_layout == 'slab':
        acc, psi_stores, rec_of, inc_of, side_of = declare_type1_slab_psi(cs)
        eqs = cpml_type2_field_eqs((Ex, Ey, Ez), (Hx, Hy, Hz), acc, rec_of, inc_of, side_of,
                                   Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs)
    else:
        psi_hx = {'y': Function(name='psi_hxy', grid=devito_grid, space_order=space_order, staggered=(y, z)),
                  'z': Function(name='psi_hxz', grid=devito_grid, space_order=space_order, staggered=(y, z))}
        psi_hy = {'x': Function(name='psi_hyx', grid=devito_grid, space_order=space_order, staggered=(x, z)),
                  'z': Function(name='psi_hyz', grid=devito_grid, space_order=space_order, staggered=(x, z))}
        psi_hz = {'x': Function(name='psi_hzx', grid=devito_grid, space_order=space_order, staggered=(x, y)),
                  'y': Function(name='psi_hzy', grid=devito_grid, space_order=space_order, staggered=(x, y))}
        psi_ex = {'y': Function(name='psi_exy', grid=devito_grid, space_order=space_order, staggered=x),
                  'z': Function(name='psi_exz', grid=devito_grid, space_order=space_order, staggered=x)}
        psi_ey = {'x': Function(name='psi_eyx', grid=devito_grid, space_order=space_order, staggered=y),
                  'z': Function(name='psi_eyz', grid=devito_grid, space_order=space_order, staggered=y)}
        psi_ez = {'x': Function(name='psi_ezx', grid=devito_grid, space_order=space_order, staggered=z),
                  'y': Function(name='psi_ezy', grid=devito_grid, space_order=space_order, staggered=z)}
        psi_stores = [psi_hx['y'], psi_hx['z'], psi_hy['x'], psi_hy['z'], psi_hz['x'], psi_hz['y'],
                      psi_ex['y'], psi_ex['z'], psi_ey['x'], psi_ey['z'], psi_ez['x'], psi_ez['y']]

        eqs = cpml_type1_field_eqs((Ex, Ey, Ez), (Hx, Hy, Hz),
                                 (psi_ex, psi_ey, psi_ez), (psi_hx, psi_hy, psi_hz),
                                 Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
                                 pml_sds, pml_field_regions)

    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}
    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b
    state_fields = [Ex, Ey, Ez, Hx, Hy, Hz] + list(psi_stores)

    ws = dict(devito_grid=devito_grid, dims=(x, y, z), space_order=space_order,
              # `active_dims` under the name the other engines use (2026-08-14, audit S4#21).
              # The Yee cell needs all three axes, so unlike acoustic/elastic there is no
              # size-1 axis collapse and the value is always (0, 1, 2) -- carried anyway so a
              # cross-engine helper can ask every workspace the same question.
              active_dims=(0, 1, 2),
              Ce_a=Ce_a, Ce_b=Ce_b, Ch_b=Ch_b, field_map=field_map, scaling_for=scaling_for,
              eqs=eqs, pml_sds=pml_sds, interior_sd=None, state_fields=state_fields,
              pml_field_regions=pml_field_regions, variant='type1',
              # CPML coefficients exposed (additive; existing callers ignore them) so a separate
              # reverse/adjoint field set (checkpoint_born_adjoint) can reuse the SAME stretch/psi
              # coefficients as the forward S field set.
              kappa_inv=kappa_inv, b_coeffs=b_coeffs, c_coeffs=c_coeffs,
              # SYNC_SLAB_PSI stage 1 (2026-10-15): the set-up dict and the psi layout, additive
              # keys, so a second field set on the same medium (the Born's scattered field, the
              # gradient's back-propagated field) can declare its OWN slab psi on the same
              # absorbing slabs (declare_type1_slab_psi(cs, name_suffix=...)). The 2-D TM
              # workspace has exported both since W1.d.
              cs=cs, psi_layout=psi_layout)

    # --- optional Hilbert-source SECOND field set S_H (dFD['source_hilbert']) ---
    # Propagated from f_H = Im(hilbert(source)) with the SAME type1 stencil/coeffs but a LARGE
    # space_order (so_h = halo for the Hz FIR Hilbert), fd_order forced to `space_order` so S_H
    # propagates identically to S (=> S_H = H_t[S]). Off by default -> ws unchanged, bit-identical.
    if dFD.get('source_hilbert', False):
        # imported here, not at module level: direction_separation imports this module
        from GeoHawk.simulations.maxwell.direction_separation import build_hilbert_field_set
        so_h = int(dFD.get('hilbert_space_order', 20))
        h_eqs, field_map_H, state_fields_H = build_hilbert_field_set(
            devito_grid, so_h, Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
            pml_sds, pml_field_regions, fd_order=space_order,
            psi_layout=psi_layout, cs=cs,
            time_buffer=int(dFD.get('time_buffer', 2)))
        ws['eqs'] = ws['eqs'] + h_eqs
        ws['field_map_H'] = field_map_H
        ws['state_fields_H'] = state_fields_H
        ws['so_h'] = so_h
    return ws


def build_maxwell_cpml_workspace_type3(dFD, grid, materials, sim_dtype):
    """Build the cpml_type3 set-up: cpml_type2's physics with the six fields kept on ONE time slot,
    which saves one whole copy of E and H in memory. The fields built here can only be marched
    forward in time: with one slot, the "previous" and the "current" time level are the same
    array, so nothing can read the previous level. Routines that need it refuse such fields by
    name (:func:`refuse_single_slot_fields`). In the library this builder is reached through
    ``build_maxwell_cpml_workspace(variant='type3')``, which the post-stack RTM uses (it marches
    forward in time on the time-reversed record). An engine with pde_type 'cpml_type3' does not
    lose its other verbs: its forward simulation uses the type1 time loop with
    dFD['time_buffer'] = 1, and its streaming Born and gradient, checkpoint and reconstruction
    verbs and its time Jacobian build their own two-slot fields; only the band save and the
    frequency Jacobian refuse 'cpml_type3' (see ``PDE_TYPES`` in maxwell/forward.py).

    Notes for maintainers
    ---------------------
    type3: type2's SLAB-psi physics with E/H carried on a SINGLE time slot (``save=Buffer(1)``).
    Two statements below are out of date and kept as written (documentation review, 2026-10-12):
    the ``_variant`` property now RAISES for an unlisted pde_type instead of returning 'type0',
    and the refusal of previous-level readers exists (refuse_single_slot_fields).

    WHY: every other variant declares the six E/H fields as ``time_order=1`` TimeFunctions, which
    devito allocates with ``time_size=2`` -- a full extra copy of all six whole-grid fields. The
    leapfrog only ever needs the current level (the H update reads H and E; the E update reads E and
    the JUST-UPDATED H), so the second slot is storage, not information. Dropping it removes one
    whole-grid field set from peak memory; psi are untouched (they are already single-buffer
    Functions on the slab layout), which is why this variant reuses type2's psi machinery verbatim
    instead of growing a psi variant of its own.

    WHY ``save=Buffer(1)`` AND NOT a bare ``Function``: measured 2026-09-22 on a toy leapfrog of the
    same shape -- ``Buffer(1)`` while KEEPING the ``.forward`` spelling is bit-identical to the
    double buffer, whereas rewriting the update as a bare ``Function`` in place
    (``Eq(H, H + c*E.dx)``) lets devito fuse the loops and read-before-write, corrupting the field by
    ~1000x. So the single slot is bought by changing the DECLARATION, never the equation spelling.

    DANGER this variant introduces (the reason :func:`cpml_type2_field_eqs` is reused rather than
    re-derived, and the reason a refusal gate is load-bearing): under ``Buffer(1)`` the three levels
    ``f.backward``, ``f`` and ``f.forward`` are THE SAME MEMORY, and devito raises nothing -- measured
    in this environment, ``.backward`` still constructs. Any consumer that reads a previous time
    level (checkpoint replay, boundary reconstruction, the wavefield-sync Jacobian, ``.backward`` in
    any form) silently reads the CURRENT level instead of failing. Those consumers must be refused by
    name; that refusal is a separate deliverable and is NOT implemented here.

    ACCEPTANCE NOTE: "bit-identical to type2" is necessary but NOT sufficient for this change -- it
    is satisfied just as well by a type3 that never engages (see the ``_variant`` fallback, which
    silently returns 'type0' for an unlisted pde_type). The load-bearing reading is structural:
    ``ws['field_map']['Ex'].time_size == 1``. A no-op cannot satisfy that, because falling back to
    another variant builds the double buffer.
    """
    # psi layout is not a choice here: type3 is defined as "type2's psi with single-slot E/H".
    # Accepting 'full' would silently build a DIFFERENT variant under this name.
    psi_layout = dFD.get('psi_layout', 'slab')
    if psi_layout != 'slab':
        raise ValueError(
            f"cpml type3 is defined on the slab psi layout (type2's); got psi_layout={psi_layout!r}. "
            f"Use variant='type1' with psi_layout='full' for the staircase layout.")
    # The Hilbert second field set used to be refused here (2026-09-23) because it had not been
    # given the single-slot treatment. It has now (build_hilbert_field_set takes time_buffer), so
    # the refusal is retired rather than deleted quietly: the channel is a hard prerequisite of
    # the alias flip -- an alias may only move when the new target supports EVERY channel the
    # previous one did (user ruling 2026-09-29, item 18).

    cs = build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype, layout='slab')
    devito_grid = cs['devito_grid']
    x, y, z = cs['dims']
    space_order, dt = cs['space_order'], cs['dt']
    Ce_a, Ce_b, Ch_b = cs['Ce_a'], cs['Ce_b'], cs['Ch_b']
    kappa_inv, b_coeffs, c_coeffs = cs['kappa_inv'], cs['b_coeffs'], cs['c_coeffs']
    pml_sds, pml_field_regions = cs['pml_sds'], cs['pml_field_regions']

    # The ONLY line that differs from type1's slab branch: save=Buffer(1) => time_size 2 -> 1.
    # The `.forward` spelling below is unchanged on purpose (see WHY above).
    Ex, Ey, Ez = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order,
                               staggered=s, save=Buffer(1))
                  for n, s in zip(['Ex', 'Ey', 'Ez'], [x, y, z])]
    Hx, Hy, Hz = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order,
                               staggered=s, save=Buffer(1))
                  for n, s in zip(['Hx', 'Hy', 'Hz'], [(y, z), (x, z), (x, y)])]

    acc, psi_stores, rec_of, inc_of, side_of = declare_type1_slab_psi(cs)
    eqs = cpml_type2_field_eqs((Ex, Ey, Ez), (Hx, Hy, Hz), acc, rec_of, inc_of, side_of,
                               Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs)

    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}
    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b
    state_fields = [Ex, Ey, Ez, Hx, Hy, Hz] + list(psi_stores)

    # Optional Hilbert-source SECOND field set, on the SAME single time slot as the primary
    # one. It must be the same: the direction decomposition reads S and S_H at one instant,
    # so a single-slot primary beside a double-slot companion would compare two different
    # times and nothing would raise.  This block is what the 2026-09-23 NotImplementedError
    # stood in for -- retiring that refusal without building this is the very failure it
    # named ("accepted but not honoured"), and it is silent: the workspace comes back
    # identical to the channel-off one.
    extra = {}
    if dFD.get('source_hilbert', False):
        # imported here, not at module level: direction_separation imports this module
        from GeoHawk.simulations.maxwell.direction_separation import build_hilbert_field_set
        so_h = int(dFD.get('hilbert_space_order', 20))
        h_eqs, field_map_H, state_fields_H = build_hilbert_field_set(
            devito_grid, so_h, Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
            pml_sds, pml_field_regions, fd_order=space_order,
            psi_layout='slab', cs=cs, time_buffer=1)
        eqs = eqs + h_eqs
        extra = dict(field_map_H=field_map_H, state_fields_H=state_fields_H, so_h=so_h)

    return dict(devito_grid=devito_grid, dims=(x, y, z), space_order=space_order,
                active_dims=(0, 1, 2),
                Ce_a=Ce_a, Ce_b=Ce_b, Ch_b=Ch_b, field_map=field_map, scaling_for=scaling_for,
                eqs=eqs, pml_sds=pml_sds, interior_sd=None, state_fields=state_fields,
                pml_field_regions=pml_field_regions, variant='type3',
                kappa_inv=kappa_inv, b_coeffs=b_coeffs, c_coeffs=c_coeffs, **extra)


def refuse_single_slot_fields(fields, path):
    """Raise NotImplementedError when a field in ``fields`` has only one time slot (cpml_type3)
    and the calling route (``path``, named in the message) needs the previous time level.

    With one slot, "previous", "current" and "next" level are the same memory; a backward step
    would silently read the wrong level, so the library stops instead.

    Notes for maintainers
    ---------------------
    Refuse a SINGLE-SLOT (type3, ``save=Buffer(1)``) field set on a path that needs to read a
    PREVIOUS time level.

    WHY THE LIBRARY HAS TO RAISE, rather than leaving this to the caller: under ``save=Buffer(1)``
    devito allocates ONE time slot, so ``f.backward``, ``f`` and ``f.forward`` all address the
    SAME memory.  An Operator that reads ``.backward`` still builds, still runs, and silently
    reads the CURRENT level instead of the previous one -- no exception, no warning, only a wrong
    answer.  There is nothing downstream that could catch it, which is what makes this gate
    load-bearing rather than defensive.  (Measured 2026-09-22; see specs/TYPE3_INPLACE_TIME_STEPPING.md.)

    WHY THE PREDICATE READS THE FIELDS AND NOT A VARIANT LABEL: the 'type0'/'type1'/'tm' tags
    encode the PSI storage generation only -- the TIME-buffer generation has no place in them, so
    a type3 workspace can travel under a 'type1' label (it does: a type3 band store would be
    stamped 'type1' and accepted by the type1 reverse).  A gate keyed on the label is bypassed by
    exactly the case it exists for.  ``time_size`` is the quantity that actually differs, and it
    belongs to the field itself, so this also catches a Buffer(1) field set assembled by hand
    that never passed through any of our builders.

    `fields` may be an iterable of devito functions or a mapping of them (a ``field_map``);
    entries with no ``time_size`` (the psi memory Functions) are skipped, not rejected.
    """
    seq = fields.values() if hasattr(fields, 'values') else fields
    single = sorted(getattr(f, 'name', repr(f)) for f in seq
                    if getattr(f, 'time_size', None) == 1)
    if single:
        raise NotImplementedError(
            f"{path} reads a previous time level, but these fields carry only ONE time slot "
            f"(save=Buffer(1) -- the type3 storage generation): {single}. Under Buffer(1) "
            f"'.backward' aliases the current level and devito raises nothing, so this would "
            f"run to completion and return a wrong answer. Name the generation that can serve "
            f"this path explicitly (the aliases 'cpml' and 'tm' are type3 -- single time slot: no "
            f"boundary band save, no jacobian_frequency; pass pde_type='cpml_type2' in 3-D or "
            f"'tm_cpml_type2' in 2-D), or a type1/type2 workspace if you are calling a builder "
            f"directly; or extend type3 to carry the extra level this path reads.")


def build_maxwell_cpml_workspace(dFD, grid, materials, sim_dtype, variant='type0'):
    """Build a complete 3-D CPML simulation set-up for the reverse-time tools; ``variant`` ('type0',
    'type1' or 'type3') chooses how the layer's memory variables and the fields are stored. All
    variants solve the same physics (the same forward field to round-off).

    Notes for maintainers
    ---------------------
    The text below predates type2/type3: 'type1' covers cpml_type2 through dFD['psi_layout'], and
    'type3' exists (build_maxwell_cpml_workspace_type3).

    Build the 3D Maxwell CPML setup shared by the reverse-time tools; ``variant`` selects the CPML
    IMPLEMENTATION. Both variants solve the SAME physics (identical forward wavefield to round-off);
    they differ only in how the CPML psi memory variables are stored and updated.

    CPML variants ('type0' / 'type1'; the historical typeN family):

      * ``'type0'`` -- REFERENCE implementation. The 12 CPML psi are DOUBLE-BUFFER TimeFunctions (a
        time slot each), and the
        update mirrors ``maxwell_equations_devito_CPML_type0`` byte-for-byte. Simplest / canonical, but
        the psi carry a time index (heavier state; the reverse-time tools must snapshot 2 slots per
        psi). Built inline below.

      * ``'type1'`` -- SINGLE-BUFFER-PSI performance implementation
        (``build_maxwell_cpml_workspace_type1`` / ``cpml_type1_field_eqs``). Characteristics:
          - 12 psi are SINGLE-BUFFER ``Function``s (no time slot) updated in place;
          - main E/H update is done on the WHOLE grid with the 1/kappa stretch, and the psi shell is
            added by ``Inc`` on the PML staircase subdomains only (psi == 0 in the interior);
          - interior is kappa_inv == 1 -> BIT-IDENTICAL to the plain loss-free leapfrog.
        Why it exists: the single-buffer psi make checkpoint capture/restore cheap, so ``type1`` is the
        variant used by the reverse-time machinery -- source-wavefield RECONSTRUCTION via checkpointing
        (G^{-1}), the exact ADJOINT propagation G^T (the reconstruction capability), and the
        RTM / LSRTM imaging (``checkpoint_source_wavefield`` / ``checkpoint_born_adjoint``). Future
        optimisations of this line will be ``'type2'``, ``'type3'``, ...

    Returns a dict of the DevitoGrid, staggered fields, psi, coefficients and update equations.
    Requires dFD['pml_params'] (a PMLParams), as set by the solver classes' __post_init__.
    """
    if variant not in ('type0', 'type1', 'type3'):
        raise ValueError(f"cpml variant {variant!r} unknown; use 'type0', 'type1' or 'type3'.")
    if variant == 'type1':
        return build_maxwell_cpml_workspace_type1(dFD, grid, materials, sim_dtype)
    # type3 = type2's slab psi with single-slot E/H. Listed explicitly rather than folded into the
    # type1 branch because it is a DIFFERENT storage generation: callers that snapshot state must
    # know the E/H carry one time slot, and anything reading a previous level must be refused.
    if variant == 'type3':
        return build_maxwell_cpml_workspace_type3(dFD, grid, materials, sim_dtype)
    # ---- variant == 'type0' (reference, unchanged) ----
    """Build the 3D Maxwell CPML setup shared by reverse-time tools: padded DevitoGrid +
    subdomains, CPML 1-D coefficient arrays, the 6 staggered fields (Ex,Ey,Ez,Hx,Hy,Hz), the 12
    CPML psi memory variables, and the field-update equations -- IDENTICAL stencil to
    maxwell_equations_devito_CPML_type0 (same forward physics). Returns a dict. Requires dFD['pml_params']
    (a PMLParams), as set by the solver classes' __post_init__."""
    active_extent = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))
    # Shared CPML setup (interior layout, same forward physics as the type0 solver); the field/psi declarations and equations below are what
    # genuinely differs between the variants.
    cs = build_maxwell_cpml_setup(dFD, grid, materials, sim_dtype, layout='interior')
    devito_grid = cs['devito_grid']
    x, y, z = cs['dims']
    space_order, dt = cs['space_order'], cs['dt']
    Ce_a, Ce_b, Ch_b = cs['Ce_a'], cs['Ce_b'], cs['Ch_b']
    kappa_inv, b_coeffs, c_coeffs = cs['kappa_inv'], cs['b_coeffs'], cs['c_coeffs']
    pml_sds, interior_sd = cs['pml_sds'], cs['interior_sd']

    Ex, Ey, Ez = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s)
                  for n, s in zip(['Ex', 'Ey', 'Ez'], [x, y, z])]
    Hx, Hy, Hz = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=space_order, staggered=s)
                  for n, s in zip(['Hx', 'Hy', 'Hz'], [(y, z), (x, z), (x, y)])]
    psi_hx = {'y': TimeFunction(name='psi_hxy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y, z)),
              'z': TimeFunction(name='psi_hxz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(y, z))}
    psi_hy = {'x': TimeFunction(name='psi_hyx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, z)),
              'z': TimeFunction(name='psi_hyz', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, z))}
    psi_hz = {'x': TimeFunction(name='psi_hzx', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, y)),
              'y': TimeFunction(name='psi_hzy', grid=devito_grid, time_order=1, space_order=space_order, staggered=(x, y))}
    psi_ex = {'y': TimeFunction(name='psi_exy', grid=devito_grid, time_order=1, space_order=space_order, staggered=x),
              'z': TimeFunction(name='psi_exz', grid=devito_grid, time_order=1, space_order=space_order, staggered=x)}
    psi_ey = {'x': TimeFunction(name='psi_eyx', grid=devito_grid, time_order=1, space_order=space_order, staggered=y),
              'z': TimeFunction(name='psi_eyz', grid=devito_grid, time_order=1, space_order=space_order, staggered=y)}
    psi_ez = {'x': TimeFunction(name='psi_ezx', grid=devito_grid, time_order=1, space_order=space_order, staggered=z),
              'y': TimeFunction(name='psi_ezy', grid=devito_grid, time_order=1, space_order=space_order, staggered=z)}

    eqs = []
    for sd in pml_sds:
        if sd.axis == 0:
            eqs += [Eq(psi_hy['x'].forward, b_coeffs['x']['H']*psi_hy['x'] + c_coeffs['x']['H']*Ez.dx, subdomain=sd),
                    Eq(psi_hz['x'].forward, b_coeffs['x']['H']*psi_hz['x'] + c_coeffs['x']['H']*Ey.dx, subdomain=sd)]
        if sd.axis == 1:
            eqs += [Eq(psi_hx['y'].forward, b_coeffs['y']['H']*psi_hx['y'] + c_coeffs['y']['H']*Ez.dy, subdomain=sd),
                    Eq(psi_hz['y'].forward, b_coeffs['y']['H']*psi_hz['y'] + c_coeffs['y']['H']*Ex.dy, subdomain=sd)]
        if sd.axis == 2:
            eqs += [Eq(psi_hx['z'].forward, b_coeffs['z']['H']*psi_hx['z'] + c_coeffs['z']['H']*Ey.dz, subdomain=sd),
                    Eq(psi_hy['z'].forward, b_coeffs['z']['H']*psi_hy['z'] + c_coeffs['z']['H']*Ex.dz, subdomain=sd)]
    eqs += [Eq(Hx.forward, Hx + Ch_b*(Ey.dz - Ez.dy), subdomain=devito_grid.subdomains['interior']),
            Eq(Hy.forward, Hy + Ch_b*(Ez.dx - Ex.dz), subdomain=devito_grid.subdomains['interior']),
            Eq(Hz.forward, Hz + Ch_b*(Ex.dy - Ey.dx), subdomain=devito_grid.subdomains['interior'])]
    cur_hx = (kappa_inv['z']['H']*Ey.dz + psi_hx['z'].forward) - (kappa_inv['y']['H']*Ez.dy + psi_hx['y'].forward)
    cur_hy = (kappa_inv['x']['H']*Ez.dx + psi_hy['x'].forward) - (kappa_inv['z']['H']*Ex.dz + psi_hy['z'].forward)
    cur_hz = (kappa_inv['y']['H']*Ex.dy + psi_hz['y'].forward) - (kappa_inv['x']['H']*Ey.dx + psi_hz['x'].forward)
    for sd in pml_sds:
        eqs += [Eq(Hx.forward, Hx + Ch_b*cur_hx, subdomain=sd),
                Eq(Hy.forward, Hy + Ch_b*cur_hy, subdomain=sd),
                Eq(Hz.forward, Hz + Ch_b*cur_hz, subdomain=sd)]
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
    eqs += [Eq(Ex.forward, Ce_a*Ex + Ce_b*(Hz.forward.dy - Hy.forward.dz), subdomain=devito_grid.subdomains['interior']),
            Eq(Ey.forward, Ce_a*Ey + Ce_b*(Hx.forward.dz - Hz.forward.dx), subdomain=devito_grid.subdomains['interior']),
            Eq(Ez.forward, Ce_a*Ez + Ce_b*(Hy.forward.dx - Hx.forward.dy), subdomain=devito_grid.subdomains['interior'])]
    cur_ex = (kappa_inv['y']['E']*Hz.forward.dy + psi_ex['y'].forward) - (kappa_inv['z']['E']*Hy.forward.dz + psi_ex['z'].forward)
    cur_ey = (kappa_inv['z']['E']*Hx.forward.dz + psi_ey['z'].forward) - (kappa_inv['x']['E']*Hz.forward.dx + psi_ey['x'].forward)
    cur_ez = (kappa_inv['x']['E']*Hy.forward.dx + psi_ez['x'].forward) - (kappa_inv['y']['E']*Hx.forward.dy + psi_ez['y'].forward)
    for sd in pml_sds:
        eqs += [Eq(Ex.forward, Ce_a*Ex + Ce_b*cur_ex, subdomain=sd),
                Eq(Ey.forward, Ce_a*Ey + Ce_b*cur_ey, subdomain=sd),
                Eq(Ez.forward, Ce_a*Ez + Ce_b*cur_ez, subdomain=sd)]

    field_map = {'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'Hx': Hx, 'Hy': Hy, 'Hz': Hz}
    scaling_for = lambda comp: Ce_b if comp.startswith('E') else Ch_b
    state_fields = [Ex, Ey, Ez, Hx, Hy, Hz,
                    psi_hx['y'], psi_hx['z'], psi_hy['x'], psi_hy['z'], psi_hz['x'], psi_hz['y'],
                    psi_ex['y'], psi_ex['z'], psi_ey['x'], psi_ey['z'], psi_ez['x'], psi_ez['y']]
    return dict(devito_grid=devito_grid, dims=(x, y, z), space_order=space_order,
                # `active_dims` under the name the other engines use (added 2026-08-14, audit
                # S4#21). This variant is strictly 3-D -- the Yee cell needs all three axes, so
                # unlike acoustic/elastic there is no size-1 axis collapse and the value is
                # always (0, 1, 2). It is carried anyway so a cross-engine helper can ask every
                # workspace the same question instead of special-casing Maxwell.
                active_dims=(0, 1, 2),
                Ce_a=Ce_a, Ce_b=Ce_b, Ch_b=Ch_b, field_map=field_map, scaling_for=scaling_for,
                eqs=eqs, pml_sds=pml_sds, interior_sd=interior_sd, state_fields=state_fields)


# ===========================================================================
# Shared with the inversion layer (O26, 2026-09-03)
# ===========================================================================
# These three live HERE, not in the time-domain Jacobian module, because both the explicit
# instrument and the wavefield-sync gradient propagator need the very same sign and the
# very same averaging transpose, and the layering contract is one-way: a propagator
# imports the physics layer and NEVER the adjoint executor. The time-domain Jacobian module
# re-exports them under their original names, so every caller and its __all__ are
# unchanged, and a gate asserts the two modules expose the SAME OBJECTS -- a relocation
# that silently degraded into a copy would go red.

MU_SIGN = -1.0


"""Sign (-1) of the permeability (mu) part of the Maxwell gradient, used by the Jacobian modules.

The coupling between the electric and the magnetic side of Maxwell's equations is
anti-reciprocal. A sensitivity block that pairs a model column with a recorded datum on
OPPOSITE sides of that divide carries this factor; on the same side it does not:

    sign(column, datum) = MU_SIGN  if (column is mu) XOR (datum is magnetic), else +1

So with an electric datum (the usual GPR case) the mu column carries -1 and eps, sigma do not;
with a magnetic datum it is the other way round (the time-domain Jacobian, ``_sign``).

MEASURED in the time domain (``jacobian_time_maxwell/s00_g0b_channels.py``): in the
channel-swapped arrangement every mixed block reads ratio -1.000000 at 4.1e-18 .. 1.4e-16.
Independently equal to the frequency-domain Jacobian's ``MU_SIGN``, which was measured in the frequency
domain. A sign is invisible to every amplitude and symmetry check, which is why both families
measure it rather than derive it.
"""


BW_COMPS = ['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'] # the 6 Yee components in a fixed order: the order of the components in every saved band file and checkpoint


BW_CI = {c: i for i, c in enumerate(BW_COMPS)}   # component name -> its position in BW_COMPS


#: The axes (0 = x, 1 = y, 2 = z) along which each Yee component is stored half a cell away from the
#: grid nodes. On the Yee grid the electric field E_i sits half a cell along its own axis i, and the
#: magnetic field H_i half a cell along the two OTHER axes (e.g. Hz at (i + 1/2, j + 1/2, k)). A station
#: at position P on component C is therefore placed by shifting P by half a cell along these axes
#: (``devito_utils.stagger_coordinate_shift``, MX-STAGGER). On a 2-D TM grid (one axis of length 1) the
#: invariant axis is dropped, which is why TM's out-of-plane E behaves as if it were on the node.
#: ONE table for the whole Maxwell column (MX-STAGGER r5): the engine's edge rule, the explicit time
#: Jacobian and the streaming Born's transmitter-zone refusal read it, all three BEFORE any Devito
#: field exists; the gate test_maxwell_refuse_first_zone_stagger.py checks it against the ``staggered=``
#: of the fields the injection actually writes into, for every component, in 3-D and 2-D TM.
STAGGER_AXES_3D = {'Ex': (0,), 'Ey': (1,), 'Ez': (2,),
                   'Hx': (1, 2), 'Hy': (0, 2), 'Hz': (0, 1)}


def maxwell_sponge_array(shape, width, strength):
    """A damping factor per cell (array of ``shape``): 1.0 in the interior, falling to
    (1 - strength) at the outermost cell over ``width`` cells on every face, as
    f(i) = 1 - strength * ((w - i) / w)**2 for edge distance i = 0 .. w-1.

    Multiplying the field by it once per step damps waves near the edges. Details follow.

    Multiplicative sponge taper (padded-grid shape): 1.0 in the interior, decaying smoothly to
    (1-strength) at the outermost cell over `width` cells on every face. Applied as a per-step
    multiply, it is purely damping and hence STABLE in BOTH time directions (unlike CPML, whose psi
    recursion is not simply time-reversible) -- a cheap absorbing boundary for the reverse-time RTM
    receiver wavefield co-propagated with the source-wavefield reconstruction.

    The width is clamped PER AXIS to (n_axis-1)//2 so the two faces of an axis never overlap or run
    past the array: on a thin 2.5D slab (e.g. ny=12 with the default width = pml_width = 16) the y
    sponge shrinks to fit instead of raising IndexError. Axes wide enough for the requested width
    are bit-identical to the unclamped behaviour."""
    w_req = max(0, int(width))
    sp = np.ones(shape, dtype=np.float64)
    if w_req > 0 and strength > 0:
        for ax, n in enumerate(shape):
            w = min(w_req, (int(n) - 1) // 2)               # per-axis clamp (thin-slab safe)
            for i in range(w):
                f = 1.0 - float(strength) * ((w - i) / w) ** 2   # edge cell i=0 -> 1-strength; i=w -> 1
                lo = [slice(None)] * 3; lo[ax] = i
                hi = [slice(None)] * 3; hi[ax] = int(n) - 1 - i
                sp[tuple(lo)] = np.minimum(sp[tuple(lo)], f)
                sp[tuple(hi)] = np.minimum(sp[tuple(hi)], f)
    return sp


__all__ = [
    'MaterialGrid', 'maxwell_trace_times', 'maxwell_level_index_traces',
    'validate_simulation_inputs', 'sponge_damping_profile', 'avg2', 'material_at_stagger',
    'sponge_sigma_shifted', 'build_maxwell_cpml_setup', 'uniform_coeff_folding',
    'make_update_coeff', 'cpml_type1_field_eqs', 'cpml_type1_tm_field_eqs',
    'build_maxwell_cpml_workspace_type1',
    'build_maxwell_cpml_workspace', 'refuse_single_slot_fields', 'BW_COMPS', 'BW_CI',
    'maxwell_sponge_array',
    'warn_decimated_lossy',
]


def warn_decimated_lossy(bw, sigma, epsilon, nt, dt):
    """Say what a DECIMATED band costs in a LOSSY reverse march -- in numbers, not adjectives.

    The reverse multiplies whatever error is present by ``C_ea^-1 > 1`` at every step,
    compounding to ``exp(sigma*T/epsilon)``. With an exact band the amplified quantity is
    machine epsilon; with a decimated band it is the INTERPOLATION error, thirteen orders
    larger (measured 3.5e-3 at dr=16/radius=4 on a front-loaded record, 2.1e-2 when the
    record's energy is spread -- CG2026_recon/DECIMATED_BOUNDARY.tex). The two resources trade
    on the same logarithmic scale, so decimation can spend the entire lossy budget by itself.

    ``exp(sigma*T/epsilon)`` IS THE CONSERVATIVE ASYMPTOTE, NOT THE OBSERVED RATE, and that is
    deliberate here: a warning must never under-warn. Measured on 3-D maxwell (curnagl 64339705,
    N=40, nt=900, fp64, dense band), the exponent is not constant -- it climbs from the WAVE rate
    to the COEFFICIENT rate as loss increases:

        d ln(err) / d(sigma*T/eps)  =  0.571  over sigma*T/eps 5 -> 20    (wave: sigma*T/2eps)
                                    =  0.943  over sigma*T/eps 20 -> 40   (coefficient: sigma*T/eps)

    The two rates are the two asymptotes of one curve, which is why a first-order system can be
    argued either way: in a first-order system the energy oscillates between E and H and only E is
    dissipated, so a PROPAGATING error loses amplitude at half the rate the electric update alone
    contracts, while a non-propagating one loses it at the full rate. The formula below therefore
    over-states the growth in the low-loss regime -- by four orders of magnitude at sigma*T/eps=40,
    where it predicts 52 and the dense-band reconstruction actually returns 3.3e-3. Over-stating is
    the safe direction for this guard; do not read the number as a prediction of accuracy.
    Derivation and the full table: GPR_FWI_WORKSPACE/jacobian_time_maxwell/maxwell_time_jacobian_3d.pdf, Sec. 7.

    NOT a refusal, deliberately. ``sigma != 0`` already requires ``allow_lossy=True``, so the
    uninformed case is covered; and the design rule is "decimate only in the lossless or WEAKLY
    lossy regime", i.e. there is a legitimate regime a hard refusal would block. What the
    consenting caller cannot see is the SIZE of what they are stacking -- and that is computable
    from what they already passed, so it is computed here rather than described in a docstring.

    Returns the computed ``sigma*T/epsilon`` (0.0 when the guard does not apply).
    """
    dr = int(getattr(bw, 'nominal_decimate_ratio', 1) or 1)
    sig = np.abs(_as_numpy(sigma))
    if dr <= 1 or not np.any(sig != 0):
        return 0.0
    eps = np.abs(_as_numpy(epsilon))
    x = float(np.max(sig / np.maximum(eps, np.finfo(np.float64).tiny)) * (int(nt) * float(dt)))
    delta = 3.5e-3                        # the measured interpolation error at dr=16, radius=4
    budget = float(np.log(1.0 / delta))   # ~5.7: past this the amplified error exceeds 100%
    warnings.warn(
        f"DECIMATED band (dr={dr}) in a LOSSY medium: the reverse march amplifies the stored "
        f"error by exp(sigma*T/eps) = exp({x:.2f}) = {np.exp(min(x, 700.0)):.3g}, and what a "
        f"decimated store hands it is the interpolation error (~{delta:.1e} at dr=16, "
        f"radius=4), not machine epsilon. The reconstruction stays meaningful only while "
        f"sigma*T/eps << ln(1/delta) ~ {budget:.1f}; this run sits at {x:.2f}"
        + ("." if x < 0.5 * budget else
           " -- at or past the point where the result is interpolation noise, not a wavefield.")
        + " Use a dense band (nominal_decimate_ratio=1) wherever the lossy budget matters.", UserWarning)
    return x


# ------------------------------------------------------------------------------------------
# Initial state of E AND H (MAXWELL_EH_PRELOAD, user ruling 2026-10-20).
#
# The Yee leapfrog keeps the six field components at different places and different times:
# E at whole steps (t = 0, dt, 2 dt, ...), H half a step earlier (t = -dt/2, dt/2, ...), and
# every component on its own staggered node of the cell. ``data[0]`` of each Devito field is
# therefore the component at ITS starting level: E(0) for an E component, H(-dt/2) for an H
# component. Writing an initial state means writing each component's own values there.
# ------------------------------------------------------------------------------------------

def _staggered_dimension_names(field):
    """Names of the grid dimensions along which ``field`` sits half a cell off the node.

    Devito 4.8 reports ``field.staggered`` as a tuple of 0/1 flags aligned with
    ``field.dimensions`` -- the TIME dimension included, e.g. (0, 1, 0, 1) for an H component
    staggered along x and z -- and an empty tuple for a field on the nodes. (Membership of a
    Dimension object in that tuple is never true, which is why a test of the form
    ``x in field.staggered`` silently finds no staggering.)"""
    flags = getattr(field, 'staggered', None)
    dims = field.dimensions
    if flags is None or len(flags) == 0:
        return set()
    if len(flags) == len(dims) and not any(hasattr(s, 'name') for s in flags):
        return {d.name for d, s in zip(dims, flags) if int(s) == 1}
    # an older Devito that hands back the Dimension objects themselves
    return {getattr(s, 'name', str(s)) for s in flags}


def field_node_coordinates(field, grid, active_dims, pad_minus):
    """The coordinates (m) of a field component's OWN grid points, one 1-D array per Devito axis.

    Sample i along an axis sits at i * h on the nodes, or at (i + 1/2) * h for a component
    staggered along that axis (Yee cell). The frame is the user's model: x = 0 at the first
    node of the model grid, so ``pad_minus[ax]`` absorbing-layer or wall cells added in front of
    the model on axis ``ax`` have negative coordinates.

    Parameters
    ----------
    field : Devito TimeFunction (one E or H component)
    grid : GeoHawk Grid of the run (gives the spacing h per physical axis, in m)
    active_dims : tuple of int
        Physical axes (0 = x, 1 = y, 2 = z) carried by the Devito grid, in order.
    pad_minus : tuple of 3 int
        Cells added in front of the model on each physical axis.
    """
    stag = _staggered_dimension_names(field)
    out = []
    for k, ax in enumerate(active_dims):
        h = float(grid.spacing[ax])
        x = (np.arange(field.grid.shape[k]) - int(pad_minus[ax])) * h
        if field.grid.dimensions[k].name in stag:
            x = x + 0.5 * h
        out.append(x)
    return out


def seed_wavefield_state(field_map, grid, state, sim_dtype, active_dims=None):
    """Write an initial state into the E and H fields before the first time step.

    ``state`` is built by ``MaxwellDevito.forward_propagation`` from a ``WavefieldState`` (or
    from ``PlaneWaveInjection(kind='standing_mode')``) and holds

      'fields'      {component: callable f(x, y, z) or array}
      'pad_minus'   cells added in front of the model on each axis (absorbing layer, walls)
      'model_shape' the shape of the user's model grid
      'coord_origin' added to the model-frame coordinates before a callable is called: the
                    model origin for a WavefieldState (absolute coordinates), (0, 0, 0) for the
                    standing mode (defined from the model's first node); absent = (0, 0, 0)

    Time levels (fixed by the scheme, not by this function): what is written into ``data[0]``
    is an E component at t = 0 and an H component at t = -dt/2. A callable is evaluated on the
    component's own staggered points (``field_node_coordinates``); an array is taken to hold
    exactly those values on the model grid and is copied into the interior (layer cells = 0).
    Components not named stay zero.
    """
    active_dims = (0, 1, 2) if active_dims is None else tuple(active_dims)
    fields = state['fields']
    pad_minus = tuple(int(p) for p in state['pad_minus'])
    model_shape = tuple(int(n) for n in state['model_shape'])
    # GRID_ORIGIN_ABSOLUTE: the frame a callable is evaluated in. A WavefieldState callable gets
    # ABSOLUTE coordinates (x = origin + ...), the frame of station coordinates; the engine's own
    # standing-mode profile is defined from the model's first node (the cavity walls) and asks
    # for (0, 0, 0). Adding an origin of 0 changes no bit.
    coord_origin = tuple(float(o) for o in state.get('coord_origin', (0.0, 0.0, 0.0)))
    em = sorted(c for c in field_map if len(c) == 2 and c[0] in 'EH' and c[1] in 'xyz')
    unknown = [c for c in fields if c not in em]
    if unknown:
        raise ValueError(f"WavefieldState names {unknown}, which this run does not carry; its E "
                         f"and H components are {em}.")
    model_active = tuple(model_shape[i] for i in active_dims)
    for name, val in fields.items():
        f = field_map[name]
        fshape = tuple(int(n) for n in f.grid.shape)
        if callable(val):
            axes = field_node_coordinates(f, grid, active_dims, pad_minus)
            axes = [coord_origin[ax] + x for x, ax in zip(axes, active_dims)]
            mesh = np.meshgrid(*axes, indexing='ij', sparse=True)
            # the invariant axis of a 2-D TM run sits at the origin's coordinate on that axis (0 by default)
            xyz = list(coord_origin)
            for k, ax in enumerate(active_dims):
                xyz[ax] = mesh[k]
            raw = np.asarray(val(*xyz))
            if raw.dtype.kind not in 'fiu':
                # a complex (or non-numeric) result would otherwise lose its imaginary part
                # silently in the conversion below; arrays are refused the same way.
                raise ValueError(f"WavefieldState field {name!r}: the callable returned "
                                 f"{raw.dtype} values, but a field is real. Return the real "
                                 f"part yourself, e.g. np.real(a * np.exp(1j * k * x)).")
            values = np.broadcast_to(raw.astype(np.float64), fshape)
        else:
            a = np.asarray(val)
            if a.dtype.kind not in 'fiu':
                raise ValueError(f"WavefieldState field {name!r}: the array holds {a.dtype} "
                                 f"values, but a field is real.")
            a = a.astype(np.float64)
            if a.shape == model_shape:
                a = a.reshape(model_active)
            if a.shape != model_active:
                raise ValueError(f"WavefieldState field {name!r} has shape {np.shape(val)}, but "
                                 f"the model grid is {model_shape}: give an array of the grid's "
                                 f"shape (values on {name}'s own staggered points), or a "
                                 f"callable f(x, y, z).")
            values = np.zeros(fshape)
            inner = tuple(slice(pad_minus[ax], pad_minus[ax] + model_active[k])
                          for k, ax in enumerate(active_dims))
            values[inner] = a
        if not np.all(np.isfinite(values)):
            raise ValueError(f"WavefieldState field {name!r} is not finite everywhere.")
        f.data[0] = values.astype(sim_dtype)
    mpi_print(f"  seeded an initial state: {sorted(fields)} (E at t = 0, H at t = -dt/2)")


def standing_mode_fields(component, partner, k, phase, amplitude, materials, dt):
    """The two fields of an exact standing wave in a uniform conductive medium, as callables.

    Physics. In a uniform medium (eps, mu, sigma) an electric field along axis c that varies
    along another axis a,

        E_c(x, t) = amplitude * cos(k x_a + phase) * A(t),

    solves Maxwell's equations with the damped oscillation

        A(t) = exp(-g t) [cos(w_d t) - (g / w_d) sin(w_d t)],
        g = sigma / (2 eps)  (damping rate, 1/s),    w_d = sqrt(k^2 / (mu eps) - g^2),

    which starts with A(0) = 1 and with the magnetic field equal to zero at t = 0. This is the
    exact solution of the CONTINUOUS equations (continuum-exact w_d), not of the discrete scheme:
    the difference is the scheme's own error, which a convergence test measures. Faraday's law
    mu dH/dt = -curl E then gives the ONE magnetic component it drives, p (the axis
    perpendicular to both a and c):

        H_p(x, t) = s * (k / mu) * amplitude * sin(k x_a + phase) * I(t),
        I(t) = integral_0^t A = Re[ C (exp(L t) - 1) / L ],   C = 1 + i g / w_d,  L = -g + i w_d,

    with s = +1 or -1 from the orientation of (a, c, p) (s = -1 for E_z with k along x, giving
    H_y = -(k/mu) sin(kx + phase) I(t)). The leapfrog scheme stores H half a step behind E, so
    the partner is evaluated at t = -dt/2, where it is small but NOT zero; leaving it at zero
    makes the run converge only to first order.

    Returns {component: f(x, y, z), partner: g(x, y, z)} for ``seed_wavefield_state``.
    Raises ValueError, saying how to fix it, for a non-uniform medium, an over-damped mode, or a
    partner that is not the magnetic component of this wave.
    """
    AX = 'xyz'
    if len(component) != 2 or component[0] != 'E' or component[1] not in AX:
        raise ValueError(f"kind='standing_mode': component must be an electric component "
                         f"('Ex', 'Ey' or 'Ez'), got {component!r}.")
    c = AX.index(component[1])
    axes = [i for i, v in enumerate(k) if float(v) != 0.0]
    if len(axes) != 1:
        raise ValueError(f"kind='standing_mode' needs k along ONE axis, got k={tuple(k)}; use "
                         f"WavefieldState for an oblique mode.")
    a = axes[0]
    if a == c:
        raise ValueError(f"kind='standing_mode': k along {AX[a]} is parallel to {component}; an "
                         f"electromagnetic wave is transverse, so k must be perpendicular to "
                         f"the electric field (e.g. Ez with k along x or y).")
    p = 3 - a - c
    want = 'H' + AX[p]
    if partner != want:
        raise ValueError(f"kind='standing_mode': partner {partner!r} does not belong to this "
                         f"wave. {component} varying along {AX[a]} drives only {want} "
                         f"(Faraday's law); set partner={want!r}.")
    props = {}
    for name in ('epsilon', 'mu', 'sigma'):
        arr = np.asarray(getattr(materials, name), dtype=np.float64)
        if arr.size and not np.all(arr == arr.flat[0]):
            raise ValueError(f"kind='standing_mode' assumes a homogeneous medium, but {name} "
                             f"varies over the grid (a PEC wall or a layered model also makes "
                             f"it vary); use WavefieldState with your own profiles.")
        props[name] = float(arr.flat[0])
    eps, mu, sigma = props['epsilon'], props['mu'], props['sigma']
    kk = float(k[a])
    omega = 1.0 / np.sqrt(eps * mu) * kk
    g = sigma / (2 * eps)
    if omega ** 2 - g ** 2 <= 0.0:
        raise ValueError(f"kind='standing_mode': this mode is over-damped (sigma/(2 eps) = {g:.4g} "
                         f"1/s >= c k = {abs(omega):.4g} rad/s), so it does not oscillate; use a "
                         f"larger k or a smaller sigma, or WavefieldState.")
    wd = np.sqrt(omega ** 2 - g ** 2)
    C = 1 + 1j * g / wd
    L = -g + 1j * wd
    t0 = -0.5 * float(dt)                      # H is stored half a step behind E
    I0 = float(np.real(C * (np.exp(L * t0) - 1) / L))
    # orientation sign of (a, c, p): +1 for a cyclic order (x, y, z), -1 otherwise, so that
    # k x e_c = s * |k| e_p
    s = 1.0 if (a, c, p) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.0
    coef = s * (kk / mu) * float(amplitude)
    amp = float(amplitude)
    ph = float(phase)

    def e_field(x, y, z):
        return amp * np.cos(kk * (x, y, z)[a] + ph)

    def h_field(x, y, z):
        return coef * np.sin(kk * (x, y, z)[a] + ph) * I0

    return {component: e_field, want: h_field}


def seed_initial_state(field_map, grid, dFD, sim_dtype, active_dims=None):
    """The one place where a Maxwell propagator loads its initial condition (if any).

    ``dFD['initial_state']`` (a WavefieldState or a standing_mode) goes to
    ``seed_wavefield_state``; ``dFD['initial_field']`` (PlaneWaveInjection kinds 'cosine' and
    'plane_wave') goes to the shared ``devito_utils.initial_field``, unchanged."""
    if dFD.get('initial_state'):
        seed_wavefield_state(field_map, grid, dFD['initial_state'], sim_dtype,
                             active_dims=active_dims)
    elif dFD.get('initial_field'):
        _devito_initial_field(field_map, grid, dFD, sim_dtype, active_dims=active_dims)


__all__ += ['field_node_coordinates', 'seed_wavefield_state', 'standing_mode_fields',
            'seed_initial_state']
