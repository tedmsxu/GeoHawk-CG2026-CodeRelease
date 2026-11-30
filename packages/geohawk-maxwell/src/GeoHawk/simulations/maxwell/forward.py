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

"""Simulate ground-penetrating-radar (GPR) waves with Maxwell's equations: the class you call.

This is the user layer of the Maxwell engine: you build one ``MaxwellDevito`` object for a
model and call its verbs (one method per kind of simulation). The physics and the time loops
live in the files underneath, which a student reads in this order:

    containers.py                  Grid, PMLParams, AcquisitionPhysicalSpace (shared by all engines)
    maxwell/forward_utils.py       materials, update coefficients, absorbing-layer equations
    maxwell/forward_propagators.py the forward time loops
    maxwell/forward.py             THIS FILE: the class you call, and the command line

Work through the tutorials ``tutorials/maxwell/forward_tm.py`` (2-D TM) and
``tutorials/maxwell/forward_3d.py`` (3-D) first; they introduce the same physics.

How to set up a run
-------------------
You need five things. Lengths are in metres, times in seconds, and every array is indexed
(x, y, z):

1. A grid: ``Grid(shape=(nx, ny, nz), spacing=(dx, dy, dz), origin=(0, 0, 0), nt=..., dt=...)``.
   ``nt`` time steps of ``dt`` seconds; a GPR dt is typically 1e-11 to 1e-10 s. Use
   ``shape=(nx, 1, nz)`` with ``pde_type='tm'`` for a 2-D (TM) profile (the 3-D CPML types
   refuse a grid with a length-1 axis).
2. Materials: ``MaterialGrid(epsilon=..., mu=..., sigma=..., spacing=...)`` in F/m, H/m and
   S/m, each a number (homogeneous) or an array of shape (nx, ny, nz). When all three are
   numbers, also pass ``shape=(nx, ny, nz)`` (nothing else carries the size; without it the
   constructor raises ValueError). Relative permittivity
   eps_r must be multiplied by eps_0 = 8.854e-12 F/m; non-magnetic ground has mu = mu_0 =
   1.2566e-6 H/m.
3. Sources: an ``AcquisitionPhysicalSpace`` with ``locations`` (n_sources, 3) in metres,
   ``waveforms={'Ez': w}`` with w of shape (nt, n_sources), and the same ``dt`` and ``nt`` as the
   grid. The component name ('Ex' ... 'Hz') is the antenna polarisation; the waveform is the antenna's current moment in A*m (the engine divides
   it by the cell volume dx*dy*dz to get a current density in A/m^2).
4. Receivers: an ``AcquisitionPhysicalSpace`` with ``locations`` (n_receivers, 3), the
   components you want recorded, e.g. ``components=('Ez',)``, and the grid's ``dt`` and ``nt``.
5. Boundaries: ``pml=PMLParams(width=20, faces=('x-', 'x+', 'y-', 'y+', 'z-', 'z+'))`` absorbs the
   waves at the chosen faces (see glossary: *CPML*); ``PECParams`` puts a metal wall on a face.

Then::

    obj = MaxwellDevito(grid=grid, materials=materials, pde_type='cpml',
                        space_order=4, pml=PMLParams(width=20, faces=(...)), dtype='float32')
    res = obj.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
    traces = res.sparse_extractions[0].waveforms['Ez']     # (nt, n_receivers), in V/m

What comes out: ``res.sparse_extractions[i]`` is a copy of your i-th receiver object with its
``waveforms`` filled in (E in V/m, H in A/m), one row per time step; ``res.wall_time`` is the
run time in seconds. Snapshots of the whole field come back on ``res.wavefield_extractions``
when you ask for them (``WavefieldParams``). A snapshot covers the engine's PADDED grid, not
only your model: the engine adds ``pml.width`` cells of absorbing layer outside the model on
every face listed in ``pml.faces`` (and on no other face), and the frame includes those layer
cells. With ``spatial_step_interval=(1, 1, 1)`` a 2-D TM frame has shape
(nx + layer cells along x, nz + layer cells along z) and a 3-D frame
(nx + ..., ny + ..., nz + ...), and model node (i, j, k) is frame index (i + w_x, j + w_y, k + w_z),
where w_x = ``pml.width`` if 'x-' is in ``pml.faces`` and 0 otherwise (the same for y and z). Cut
those cells away before you plot the model region. Row n of an E trace is the field at t = n*dt and
row n of an H trace the field at t = (n - 1/2)*dt; use ``maxwell_trace_times`` for the time axis.

Physics
-------
The engine solves Maxwell's curl equations in a medium with permittivity eps (F/m),
permeability mu (H/m) and conductivity sigma (S/m):

    mu  * dH/dt            = - curl E                 (Faraday)
    eps * dE/dt + sigma*E  =   curl H - J             (Ampere, with conduction current)

E is the electric field (V/m), H the magnetic field (A/m) and J the source current density
(A/m^2). The fields live on the Yee grid (see glossary: *Yee grid*): each of the six components
Ex, Ey, Ez, Hx, Hy, Hz sits at its own half-cell position, and H lives half a time step before
E. One time step updates H first and then E from the new H (a leapfrog). The conductivity term
is averaged between the old and the new time level (semi-implicit), so the E update reads

    E[n+1] = Ce_a * E[n] + Ce_b * (curl H[n+1/2] - J)
    Ce_a = (2 eps - sigma dt) / (2 eps + sigma dt)     (dimensionless)
    Ce_b = 2 dt / (2 eps + sigma dt)                   (Ohm*m; times A/m^2 it gives V/m)
    H[n+1/2] = H[n-1/2] - Ch_b * curl E[n],   Ch_b = dt / mu   (m/Ohm)

(``pde_type='no_bc'`` is the exception: it is the loss-free Yee update with no sigma term, so a
model with any sigma != 0 is refused (ValueError); pass sigma = 0, or use 'lossy' or 'cpml'.)

Which ``pde_type`` to use. For your own simulations use the CPML (see glossary: *CPML*):

* ``'cpml_type2'`` in 3-D and ``'tm_cpml_type2'`` in 2-D are the standard for everything: forward
  runs, rebuilding the source wavefield backwards (migration) and both Jacobians. ``'cpml'``
  (today ``'cpml_type3'``) and ``'tm'`` (today ``'tm_cpml_type3'``) need half the field memory:
  they keep E and H on ONE time slot instead of two (measured; no speed-up is claimed). They serve forward runs, post-stack RTM, the
  streaming Born and gradient, checkpoint capture, the three reconstruction verbs and the time
  Jacobian (every one of these builds its own two-slot fields where it needs the previous level,
  so the result is bitwise equal to type2). They refuse two things: the band save
  (``boundary_extractions``; write the band with type2 -- a type2 band can then be reconstructed on
  either engine) and the frequency Jacobian. Measured 2026-10-18 (TM_CPML_TYPE3).
* ``'cpml_type1'`` (and ``'tm_cpml_type1'`` in 2-D) will be retired to forward tests, but some
  imaging tools of this engine still REQUIRE it; their own modules say which.
* ``'cpml_type0'`` is deprecated and kept for forward reference tests only.

``'lossy'`` and ``'no_bc'`` are for special tests only:

* ``'lossy'`` absorbs the outgoing waves with a conductivity sponge instead of a CPML. A sponge
  is a gradual change of the medium, so part of the wave reflects from it; the CPML absorbs
  better by about 10-17 dB (docstring of maxwell.forward_propagators.maxwell_equations_devito_lossy).
* ``'no_bc'`` has no absorbing layer and no conductivity. Every wave reflects at the edges of the
  grid, from a magnetic wall on the '-' faces and an electric wall on the '+' faces (see
  ``PECParams``). It is meant for checks of the bare scheme in a closed box, such as the
  eigenmode test (tests/GeoHawk/simulations/test_maxwell_eigenmode.py).
* Both are for forward runs only; the other capabilities of this engine refuse them.

A 3-D grid has all six components. A grid with one axis of length 1, e.g. shape (nx, 1, nz),
is solved in 2-D "TM mode" (see glossary: *TM mode*): only the electric component normal to
the plane (Ey here) and the two magnetic components in the plane (Hx, Hz) are kept. This is the
usual 2-D GPR approximation of a long antenna perpendicular to the profile.

Contents
--------
PECParams          a perfect-electric-conductor wall (a metal plate) on chosen faces of the grid
MaxwellDevito      the engine; its forward verb:
    forward_propagation (alias fwd)          an ordinary simulation forward in time
                   (its other verbs come from the capability files of this folder, which
                   ``engine_capabilities`` in common/capabilities.py adds to the class)
PDE_TYPES          the allowed ``pde_type`` names (how the absorbing layer is stored)
main               the command line ``GH_maxwell_devito config.json`` (forward only)

Every public name of the layers underneath (MaterialGrid, Grid, PMLParams, ...) is re-exported
here, so ``from GeoHawk.simulations.maxwell.forward import MaterialGrid, Grid, PMLParams`` is the
one import a user needs.

Why it is done this way
-----------------------
One method per kind of simulation ("verb"), each with its own argument list, so that Python
itself refuses an argument that makes no sense for that simulation. The constructor takes real
named parameters for the same reason: a mistyped name raises a TypeError instead of being
ignored. Everything the verbs share (model, grid, absorbing layer, precision) is fixed once in
the constructor; everything that changes from shot to shot (sources, receivers, what to save)
is given to the verb.

Pitfalls
--------
* The adjoint verb is NOT an exact adjoint when mu varies in space (known, kept on
  purpose). A magnetic source is scaled by Ch_b = dt/mu read at the grid NODE, while the update
  uses the mean of Ch_b over the 2**k nodes around the staggered H sample, k being the number
  of axes that H component is staggered on (k = 1 for the in-plane H of 2-D TM, k = 2 in 3-D:
  a 4-node mean). The mismatch is a per-point factor gamma = Ch_b(node) / (that mean); on the
  2-D TM line it is gamma(x) = Ch_b(x) / mean(Ch_b(x), Ch_b(x + e)), e being the component's
  stagger direction. At +-15 % variation in mu it changes a dot-product test by 1e-3 to 5e-3 on
  every channel that touches H. Variations of eps and sigma do not cause it, and in GPR mu is
  almost always mu_0, so the usual case is exact (the adjoint module says more).
* ``pde_type='cpml'`` currently means ``'cpml_type3'`` and, in 2-D, ``pde_type='tm'`` means
  ``'tm_cpml_type3'`` (since 2026-10-18; before that 'tm' meant ``'tm_cpml_type2'``). Both refuse
  ``boundary_extractions`` (the band save) and the frequency Jacobian; pass ``'cpml_type2'`` /
  ``'tm_cpml_type2'`` for those (the 2-D refusal says so by name). Everything else runs, and the
  verbs that need the previous time level compute on two slots, bitwise equal to type2. (An
  earlier version of this note said the reconstruction verbs refuse 'cpml'; measured 2026-10-18,
  they do not.)
* A face with no boundary declared is not an open boundary and, in the CPML types, not a metal
  wall either: it reflects like a magnetic wall (see ``PECParams``). Declare a PML or a PEC on
  every face; ``boundary_condition=[...]`` warns about the ones you forgot, ``pml=`` does not.
* The time step must satisfy the stability (CFL) limit; the constructor checks it and raises
  a ValueError that prints the largest stable dt. The grid spacing should give about 10 cells
  per shortest wavelength (in the slowest material, at the highest frequency of the source) for
  space_order=2, or about 5 for space_order 4 and higher; ``forward_propagation`` warns when it
  is coarser (``check_grid_dispersion``) but still runs.
* Station positions: a source or receiver is sampled exactly at the coordinate you give, in
  metres, on every component. A component on a staggered grid (in 3-D all six; in 2-D TM the
  two in-plane H components; see glossary: *staggered grid*) has its samples half a cell off
  the nodes, so a station written on a node is interpolated from the neighbouring samples; you
  never add or subtract half cells yourself. A station closer than half a cell to the low edge
  of the grid along a staggered axis has no sample below it and is refused (only possible
  without an absorbing layer or wall on that face).
* Frequency-domain and explicit time Jacobians: an electric receiver may sit anywhere; a
  MAGNETIC datum of the explicit time Jacobian must sit on one of its component's samples
  (node + half a cell along its staggered axes), and the error message names that position.

Notes for maintainers
---------------------
* Station stagger (MX-STAGGER, user ruling 2026-10-12, spec MAXWELL_STATION_STAGGER.md): until
  base 25ea97f a station on a staggered component was read or fed at the sample Devito labels x,
  physically half a cell further along each staggered axis. Every Maxwell station site now
  subtracts devito_utils.stagger_coordinate_shift (stagger_compensate=True). Measured on the
  mirror pairs before / after: 3-D Hx peak ratio 1.595 -> 1, 2-D TM Hz 1.259 -> 1
  (test_maxwell_station_stagger.py).
* mu-defect: not fixed because changing the injection scaling would move every calibrated
  amplitude; compensated in the time-domain Jacobian (ruling R-D); registered as a strict
  xfail in tests/GeoHawk/simulations/test_adjoint_gate.py; evidence in the jacobian_time_maxwell
  workspace study (MU_DEFECT_CITABLE).
* One verb per method (architecture D18): ``fwd(fwd_type=...)`` / ``adj(adj_type=...)`` and both
  dispatch dictionaries were deleted; a new propagation is a new verb, never a new mode.
* The dFD dict interface, the KNOWN_DFD_KEYS schema and the old lower-case Maxwell class were
  removed in the 2026-07-13 hard switch (D6/D16); the constructor signature is the schema.
* Layering: mpi_init -> containers -> devito_utils -> maxwell/forward_utils.py ->
  maxwell/forward_propagators.py -> this file (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).
"""

import copy
import math
import os
import time
import pickle
import warnings
import json
import argparse
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union
from tqdm import tqdm
from scipy.ndimage import gaussian_filter, zoom
from scipy.interpolate import griddata, interp1d
from scipy.constants import epsilon_0 as EPSILON_0
from scipy.constants import mu_0 as MU_0
from devito import (
    Grid as DevitoGrid, Eq, Function, Inc, NODE, Operator, SparseTimeFunction, SubDimension,
    SubDomain, TimeFunction, configuration, solve)
from examples.seismic import PointSource, Receiver, TimeAxis
from GeoHawk.data_processing.models import vins2tz
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.simulations.cli_utils import require_control_file
from GeoHawk.containers import _as_numpy
from GeoHawk.containers import (
    AcquisitionGridSpace, AcquisitionPhysicalSpace, Grid, ModelGrid, PMLParams, WavefieldParams,
    WavefieldSliceParams)
from GeoHawk.containers import (
    BoundaryBandParams, CheckpointParams, PlaneWaveInjection, SimulationResult, WavefieldState)
from GeoHawk.containers import (
    Acquisition_MultiComponent_GridSpace, Acquisition_MultiComponent_physical_space,
    ModelGrid_MultiComponent, Wavefield_MultiComponent_Params,
    Wavefield_MultiComponent_frequency_Params, Wavefield_MultiComponent_slices_Params)
from GeoHawk.simulations.maxwell.direction_separation import (   # MAXWELL-HILBERT-SPLIT
    _refuse_source_hilbert_with_injections)
from GeoHawk.simulations.common.forward_utils import (   # GRID_ORIGIN_ABSOLUTE
    to_placement_frame as _to_placement_frame,
    refuse_stations_outside_the_model as _refuse_stations_outside_the_model)
from GeoHawk.simulations.devito_utils import (
    InteriorSubDomain, PMLFieldRegion, PMLSubDomain,
    apply_source_geometry as _apply_source_geometry, build_receiver_terms as _build_receiver_terms,
    build_source_terms as _build_source_terms, expand_line_source as _expand_line_source,
    initial_field as _initial_field,
    merge_sparse_entries as _merge_sparse_entries,
    mpi_gather_receiver_data as _mpi_gather_receiver_data, normalize_channel as _normalize_channel,
    refuse_stations_outside_the_grid as _refuse_stations_outside_the_grid,
    resolve_slice_injections as _resolve_slice_injections,
    resolve_wavefield_injections as _resolve_wavefield_injections,
    run_and_stream as _run_and_stream, split_sparse_outputs as _split_sparse_outputs,
    build_pml_field_regions, check_grid_dispersion, check_pml_width_against_order,
    compute_cpml_1d_arrays, damping_profile, refuse_global_snapshot_under_mpi,
    storage_request_dtype)
from GeoHawk.simulations.maxwell.forward_utils import (
    MaterialGrid, BW_CI as _BW_CI, BW_COMPS as _BW_COMPS, STAGGER_AXES_3D as _STAGGER_AXES_3D,
    _TM_TYPES, build_maxwell_cpml_setup as _build_maxwell_cpml_setup,
    build_maxwell_cpml_workspace as _build_maxwell_cpml_workspace,
    build_maxwell_cpml_workspace_type1 as _build_maxwell_cpml_workspace_type1,
    cpml_type1_field_eqs as _cpml_type1_field_eqs,
    cpml_type1_tm_field_eqs as _cpml_type1_tm_field_eqs,
    maxwell_sponge_array as _maxwell_sponge_array,
    sponge_damping_profile as _sponge_damping_profile,
    sponge_sigma_shifted as _sponge_sigma_shifted, maxwell_trace_times, validate_simulation_inputs,
    standing_mode_fields as _standing_mode_fields)
from GeoHawk.simulations.maxwell.forward_propagators import (
    LazyCheckpointSeeds as _LazyCheckpointSeeds,
    maxwell_forward_save_band_chunked as _maxwell_forward_save_band_chunked,
    maxwell_equations_devito_CPML_TM_mode, maxwell_equations_devito_CPML_type0,
    maxwell_equations_devito_CPML_type1, maxwell_equations_devito_lossy,
    maxwell_equations_devito_without_BC, maxwell_tm_components, run_forward)
from GeoHawk.simulations.common.forward_utils import PackedCheckpointStore as _PackedCheckpointStore
from GeoHawk.simulations.devito_utils import (
    avg2 as _avg2, material_at_stagger as _material_at_stagger)
from GeoHawk.simulations.common.capabilities import engine_capabilities


@dataclass
class PECParams:
    """A metal wall (perfect electric conductor, PEC) on chosen faces of the model.

    A PEC is a wall where the electric field parallel to the wall is zero, like a metal plate
    or a metal tank wall (see glossary: *PEC*). A wave hitting it is reflected completely with
    its electric field flipped: reflection coefficient R = -1 for E. Pass it to the engine in
    the boundary list, together with at most one ``PMLParams`` for the absorbing faces::

        MaxwellDevito(..., boundary_condition=[PMLParams(width=20, faces=('x-', 'x+', 'z+')),
                                               PECParams(faces=('z-',))])

    Each face may be claimed by at most one of them.

    How the wall is made: the engine grows its own copy of the grid outward by ``width`` cells
    on every listed face (exactly as it does for the absorbing layer) and fills those new cells
    with a very high conductivity ``sigma``. Your model keeps all its cells; the wall sits just
    outside its edge. A good conductor is a near-perfect reflector: at sigma = 1e6 S/m and
    100 MHz the skin depth (see glossary: *skin depth*) is about 5e-5 m, far below any grid
    spacing, and |R| = 1 - O(1e-4).

    Parameters
    ----------
    faces : tuple of str
        The faces that get a wall, from 'x-', 'x+', 'y-', 'y+', 'z-', 'z+'. '-' is the low-index
        end of the axis (for example x = 0), '+' the high-index end.
    width : int or None
        Thickness of the conductor shell, in cells. None (default) means space_order // 2
        (at least 1), the reach of the finite-difference stencil.
    mode : str
        'conductor' (default, the only one implemented): the conducting shell described above.
        'pin' (setting tangential E to exactly zero) is reserved and raises NotImplementedError.
    sigma : float
        Conductivity of the shell in S/m. Default 1e6 (a metal). Must be > 0.

    Raises
    ------
    ValueError
        An unknown face name, a width that is not a positive integer, an unknown mode, or
        sigma <= 0.

    Pitfalls
    --------
    * A face that you leave out of the boundary list is NOT a metal wall, and not an open
      boundary either. It is the bare edge of the staggered grid, and what it does depends on
      ``pde_type``:

      - cpml_type1/2/3 and the 2-D TM types: a MAGNETIC wall (tangential H = 0, a "perfect
        magnetic conductor", PMC) half a cell beyond the last node, on every face. It reflects
        E with R = +1, the opposite sign to a metal wall.
      - lossy and no_bc: a magnetic wall on the '-' faces but an electric wall (R = -1) on the
        '+' faces, so a box with no declared boundaries is not symmetric.
      - cpml_type0 (deprecated): magnetic on both ends when every face is a PML face; a bare
        '+' face is a mixture (electric where it meets the interior, magnetic-type where it
        crosses another axis's absorbing layer); with no PML at all, magnetic '-' and electric
        '+'.

      Declare every face. With ``boundary_condition=[...]`` the engine warns about undeclared
      faces; with the ``pml=`` shorthand it does not.
    * In a 2-D TM run, a wall on one of the two faces normal to the flat (length-1) axis is
      refused: nothing travels across those faces.

    Notes for maintainers
    ---------------------
    * Part of the ``boundary_condition=[...]`` list API (2026-07-18); defined here with the
      engine that implements it, not in the shared containers (user ruling 2026-10-03, O103).
    * Bare-face behaviour: magnetic wall on every face in cpml_type1/2/3 and TM since O137; the
      unpaired '+' H sample at N-1/2 is frozen (devito_utils.pin_unpaired_plus_sample) so the
      '+' end matches the '-' end, where the zero halo holds H = 0 half a cell beyond node 0.
    * cpml_type0: it shares the CPML setup that applies the freeze, but only inside the
      absorbing slabs; derived in tex/O137_termination_type.tex, section 10 ('Library issues
      found'), item 1 (O157a). The deb2320 commit message says cpml_type0 is "not covered",
      which is wrong for its absorbing slabs. With no PML at all (pml_width 0) cpml_type0 is
      magnetic on '-' faces and electric on '+' faces (the pre-O137 asymmetric box).
    * Outward growth since user ruling 2026-10-02; before that the shell was painted over the
      outermost model cells and shrank the model. Source and receiver coordinates are shifted
      by ``width`` on the '-' faces, as for a PML.
    * mode='pin' (exact tangential-E zeroing via subdomain equations, pde_type='cpml' only)
      is reserved, not implemented.
    """
    faces: Tuple[str, ...] = field(default_factory=tuple)  # e.g. ('x-', 'z+'): which faces get a wall
    width: int = None      # shell thickness in cells; None -> space_order // 2 when the engine is built
    mode: str = "conductor"  # 'conductor' (implemented) | 'pin' (reserved)
    sigma: float = 1.0e6   # conductivity of the shell, S/m (1e6: a metal)

    def __post_init__(self) -> None:
        valid = {'x-', 'x+', 'y-', 'y+', 'z-', 'z+'}
        invalid = [f for f in self.faces if f not in valid]
        if invalid:
            raise ValueError(f"Invalid PEC face values: {invalid}. Must be within {valid}.")
        object.__setattr__(self, "faces", tuple(self.faces))
        if self.width is not None and (not isinstance(self.width, int) or self.width < 1):
            raise ValueError(f"PEC width must be a positive integer or None "
                             f"(None -> space_order//2), got {self.width!r}.")
        if self.mode not in ("conductor", "pin"):
            raise ValueError(f"PEC mode must be 'conductor' or 'pin', got {self.mode!r}.")
        if not (self.sigma > 0.0):
            raise ValueError(f"PEC sigma must be > 0 (S/m), got {self.sigma!r}.")
        mpi_print(f"PECParams initialized with faces={self.faces}, width={self.width}, "
                  f"mode={self.mode!r}, sigma={self.sigma:g}")


PDE_TYPES = {
    # The allowed values of MaxwellDevito(pde_type=...): how the engine discretises Maxwell's
    # equations and its absorbing layer, mapped to the forward time loop that runs it. All
    # CPML types solve the SAME equations; the suffix only says where the layer's extra
    # "memory variables" psi (see glossary: *memory variable*) are stored, which changes
    # speed and memory, not the result:
    #   type0  psi kept with two time levels on the whole grid (old reference, deprecated,
    #          only by its explicit name; kept for forward reference tests only);
    #   type1  psi with one time level on the whole grid (to be retired to forward tests);
    #   type2  psi stored only inside the absorbing slabs ("slab" layout); measured on an
    #          RTX 3090: 3-D 38-40 % faster, psi memory 1694 MB -> 88 MB at 320^3 fp32;
    #          2-D TM 24-26 % faster; THE STANDARD ('cpml_type2', and 'tm_cpml_type2' in 2-D)
    #          for everything except type3;
    #   type3  slab psi AND the fields E, H kept on a single time slot. 3-D 'cpml_type3' and 2-D
    #          'tm_cpml_type3'. Every verb that needs a previous time level (streaming Born /
    #          gradient, checkpoint capture and replay, reconstruction, time Jacobian) builds its
    #          own two-slot fields, so it equals type2 bitwise; the band save and the frequency
    #          Jacobian refuse type3 (measured 2026-10-18, TM_CPML_TYPE3).
    # 'lossy' replaces the CPML by a matched conductivity sponge (it reflects more than a CPML);
    # 'no_bc' has no absorbing layer and no conductivity at all (the grid edges reflect: a
    # magnetic wall on '-' faces, an electric wall on '+' faces). Both are for special tests
    # only (e.g. the closed-box eigenmode check) and run forward only (every reverse-time
    # route refuses them); students use 'cpml' /
    # 'cpml_type2' / 'cpml_type1' / 'tm' / 'tm_cpml_type2'.
    # The reverse-time verbs: reconstruction, the time Jacobian and the streaming Born and
    # gradient run on type1, type2 and type3 (type3 computed on two slots); the band save and
    # the frequency Jacobian need type2 (or type1).
    #
    # Notes for maintainers: "how this engine discretises Maxwell" is base configuration
    # (architecture D12): it belongs to the constructor and is the same for every verb.
    # Naming ruling 2026-08-19: explicit names pin a fixed implementation forever; the two
    # aliases (PDE_TYPE_ALIASES below) float to the member of their family the library recommends.
    'cpml_type0':    'maxwell_equations_CPML_type0',    # 3D double-buffer psi (reference)
    'cpml_type1':    'maxwell_equations_CPML_type1',    # 3D full-grid single-buffer psi
    'cpml_type2':    'maxwell_equations_CPML_type1',    # 3D SLAB psi (psi_layout='slab')
    'cpml_type3':    'maxwell_equations_CPML_type1',    # 3D SLAB psi + SINGLE-SLOT E/H
    'tm_cpml_type1': 'maxwell_equations_CPML_TM_mode',  # 2D TM, full-grid psi
    'tm_cpml_type2': 'maxwell_equations_CPML_TM_mode',  # 2D TM, SLAB psi
    'tm_cpml_type3': 'maxwell_equations_CPML_TM_mode',  # 2D TM, SLAB psi + SINGLE-SLOT E/H
    'lossy':         'maxwell_equations_lossy',         # impedance-matched sponge
    'no_bc':         'maxwell_equations_without_BC',    # hard walls
}


# Short names: 'cpml' (3-D) and 'tm' (2-D) float to one member of their family (naming ruling
# 2026-08-19) -- today 'cpml_type3' and 'tm_cpml_type3', whose measured advantage is
# half the E/H field memory (TM_CPML_TYPE3, 2026-10-18; no speed-up is claimed for them). Use an explicit name when you need a fixed
# implementation, for example 'cpml_type2' / 'tm_cpml_type2' to write a band store or build a
# frequency Jacobian (the two things type3 refuses).
# Notes for maintainers: user ruling 2026-08-19, superseding the 2026-08-04 "'cpml' is the
# canonical name of type1" decision ('cpml_type1' is a real explicit name again). An alias may
# only be re-pointed when the new target supports EVERY channel the previous one did:
# cpml_type2 does, including source_hilbert (its Hilbert companion field set keeps
# full-grid psi -- a mixed layout, numerically identical to type1's). The 'cpml' alias now
# points at cpml_type3 (single-slot E/H; it refuses the band save and the frequency Jacobian), see the constructor's error message. The 'tm' alias
# followed the same rule on 2026-10-18 (user ruling, spec TM_CPML_TYPE3 v1.1): 'tm' ->
# 'tm_cpml_type3', with the 3-D capability table measured cell by cell (the band save and the
# frequency Jacobian refuse it by name and point to 'tm_cpml_type2').
# The pre-2026-07-15 'claude2'/'standard' names are dead.
PDE_TYPE_ALIASES = {'cpml': 'cpml_type3', 'tm': 'tm_cpml_type3'}


# The slab-psi members (the constructor sets dFD['psi_layout'] = 'slab' for them) and
# the 2-D TM family (grids with one axis of length 1: the two faces normal to that axis need no
# boundary, and the recorded electric component is the one normal to the plane).
_SLAB_PSI_TYPES = ('cpml_type2', 'cpml_type3', 'tm_cpml_type2', 'tm_cpml_type3')


ALL_FACES = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')


_FACE_AXIS = {'x-': 0, 'x+': 0, 'y-': 1, 'y+': 1, 'z-': 2, 'z+': 2}


class _OutwardPad:
    """How far to grow the grid for one PEC wall: ``width`` cells on each face in ``faces``.

    It carries only the two attributes that ``Grid.pad_pml``, ``MaterialGrid.pad_pml`` and
    ``AcquisitionPhysicalSpace.pad_pml`` read, so the wall is added outside the model exactly
    like an absorbing layer and the model keeps every cell. A PMLParams is not used because its
    checks and its damping settings have nothing to do with a conductor shell.
    (User ruling 2026-10-02: a boundary must never take cells away from the model.)"""
    __slots__ = ('width', 'faces')

    def __init__(self, width, faces):
        self.width = int(width)
        self.faces = tuple(faces)


def _paint_pec_shell(sigma, faces, width, value):
    """Set the conductivity ``sigma`` (S/m array, changed in place) to ``value`` on the outermost
    ``width`` cells of each face in ``faces``.

    The array is the engine's own padded copy; the grid was grown outward by ``width`` on these
    faces just before, so the painted cells are exactly the added ones, never a cell of your
    model. The size check is a safety net that cannot fire for a model with at least one cell
    per axis. (Outward padding since 2026-10-02.)
    """
    for f in faces:
        ax = _FACE_AXIS[f]
        if sigma.shape[ax] <= 2 * width:
            raise ValueError(
                f"PEC face {f!r}: axis {ax} has only {sigma.shape[ax]} cells, too few "
                f"for a {width}-cell shell on each side plus an interior.")
        sl = [slice(None)] * sigma.ndim
        sl[ax] = slice(0, width) if f.endswith('-') else slice(-width, None)
        sigma[tuple(sl)] = value


def _refuse_stations_below_their_first_sample(acq, grid):
    """MX-STAGGER: a station is registered at its physical position, so on a component staggered along
    an axis its first usable position is that component's first sample, half a cell in from the padded grid's first node.
    A station between that node and that sample would be shifted below the grid, where Devito silently
    injects / records nothing; refuse it by name instead (only reachable on a grid with no absorbing
    layer or wall on that '-' face)."""
    if acq is None:
        return
    locs = np.asarray(acq.locations, dtype=np.float64)
    for comp in (getattr(acq, 'waveforms', None) or {}):
        for ax in _STAGGER_AXES_3D.get(comp, ()):
            if int(grid.shape[ax]) <= 1:
                continue
            half = 0.5 * float(grid.spacing[ax])
            bad = np.nonzero(locs[:, ax] < half - 1e-9 * float(grid.spacing[ax]))[0]
            if bad.size:
                i = int(bad[0])
                raise ValueError(
                    f"station {i} on component {comp!r} sits at {locs[i, ax]:.6g} m on axis {'xyz'[ax]} in the "
                    f"engine's padded frame, less than half a cell ({half:.6g} m) from the padded grid's first node. {comp} is "
                    f"staggered along {'xyz'[ax]}: its first sample is half a cell in, and a station is sampled "
                    f"at its physical position, so there is no sample below it to interpolate from. Move the "
                    f"station inward or add an absorbing layer / wall on the '{'xyz'[ax]}-' face.")


class MaxwellDevito(*engine_capabilities('maxwell')):
    """The Maxwell (GPR) wave simulator: one object per model, one method per kind of simulation.

    Build it once with the grid, the materials and the boundaries, then call a verb. The
    constructor checks the time step against the stability limit, adds the absorbing layer and
    any metal walls around a private copy of your model (your objects are never changed), and
    fixes the numerical settings that every verb shares.

    Parameters
    ----------
    grid : Grid
        Shape (nx, ny, nz) in cells, spacing (dx, dy, dz) in m, origin in m, ``nt`` time steps of
        ``dt`` s. One axis of length 1 makes the run 2-D (use pde_type='tm'; 'tm_cpml_type2'
        to write a band or build a frequency Jacobian).
    materials : MaterialGrid
        Permittivity eps (F/m), permeability mu (H/m) and conductivity sigma (S/m) on the same
        shape, spacing and origin as ``grid``.
    pde_type : str
        How the equations and the absorbing layer are discretised; see ``PDE_TYPES`` in this
        module. 'cpml_type2' (3-D) and 'tm_cpml_type2' (2-D) are the standard for every verb;
        'cpml' (default) = the floating 3-D alias, today 'cpml_type3', and 'tm' = the floating 2-D
        alias, today 'tm_cpml_type3' (half the E/H field memory of type2): every verb except the band save (``boundary_extractions``)
        and the frequency Jacobian. 'cpml_type1' / 'tm_cpml_type1' are to be retired to
        forward tests; 'cpml_type0' is
        deprecated (forward reference tests only). 'lossy' (a conductivity sponge, which reflects more than a
        CPML) and 'no_bc' (no absorbing layer and no conductivity: the grid edges reflect) are
        for special tests only (forward runs); see the module
        docstring, "Which pde_type to use".
    space_order : int
        Order of accuracy of the spatial derivatives (even number). Default 4. Higher orders
        need fewer cells per wavelength but a smaller time step.
    pml : PMLParams or None
        The absorbing layer (width in cells, which faces). Shorthand for
        ``boundary_condition=[pml]``; do not give both.
    boundary_condition : list or None
        At most one PMLParams plus any number of PECParams; each face claimed at most once.
        Undeclared faces draw a warning here (see ``PECParams`` for what they do); with the
        ``pml=`` shorthand they do not.
    dtype : str
        'float32' (default, fast, about 7 significant digits) or 'float64'.
    cpml_plus_extra : int
        Extra cells added on the inner side of every '+' absorbing slab, so the '+' and '-'
        faces of the CPML are exact mirrors on the staggered grid. Default 1; 0 reproduces the
        older, slightly asymmetric layer.
    autotune : bool
        Let Devito try several loop blockings at run time and keep the fastest. Default False.
    opt_options : dict or None
        Extra Devito optimisation options, passed to the compiled operator unchanged.
    qc_damp_profile, qc_save_compiled_code : bool
        Quality-control switches: save the damping profile, or the generated C code.

    Raises
    ------
    ValueError
        Unknown pde_type; a 3-D CPML pde_type on a grid with a length-1 axis; dt above the stability
        limit; a PML thinner than the stencil reaches; conflicting boundary specs.

    Examples
    --------
    A 2-D TM shot: Ey antenna at 0.5 m depth, receivers along the surface (a sketch; build
    ``src`` and ``rec`` as in the module docstring)::

        grid = Grid(shape=(201, 1, 101), spacing=(0.01, 0.01, 0.01), origin=(0, 0, 0),
                    nt=2000, dt=1.5e-11)
        mats = MaterialGrid(epsilon=9 * 8.854e-12, mu=1.2566e-6, sigma=1e-3,
                            spacing=(0.01, 0.01, 0.01), shape=(201, 1, 101))
        obj = MaxwellDevito(grid=grid, materials=mats, pde_type='tm',
                            pml=PMLParams(width=20, faces=('x-', 'x+', 'z-', 'z+')))
        res = obj.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])

    Why it is done this way
    -----------------------
    Real named parameters (no settings dictionary) make a mistyped argument a TypeError
    instead of a silently ignored setting. What every verb needs (model, discretisation,
    boundaries, precision) is fixed here once; what changes per shot goes to the verbs.

    Notes for maintainers
    ---------------------
    * Architecture D6 ("signature is the schema"); docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md.
    * The other verbs come from the capability files of this folder, added to the class by
      ``engine_capabilities`` (common/capabilities.py).
    """

    def __init__(self, grid, materials, *, pde_type='cpml', space_order=4,
                 pml=None, boundary_condition=None, dtype='float32', cpml_plus_extra=1,
                 autotune=False, opt_options=None,
                 qc_damp_profile=False, qc_save_compiled_code=False):
        pde_type = PDE_TYPE_ALIASES.get(pde_type, pde_type)   # short name -> explicit name: 'cpml' -> 'cpml_type3', 'tm' -> 'tm_cpml_type3'
        if pde_type not in PDE_TYPES:
            raise ValueError(f"pde_type={pde_type!r} unknown. Valid: {sorted(PDE_TYPES)}; "
                             f"aliases: 'cpml' -> 3D CPML (now 'cpml_type3'), 'tm' -> 2D TM (now "
                             f"'tm_cpml_type3'); single time slot: no boundary band save, no "
                             f"jacobian_frequency; pass pde_type='cpml_type2' / 'tm_cpml_type2' for those.")
        self.pde_type = pde_type
        self.sim_dtype = np.dtype(dtype).type
        mpi_print(f"Requested simulation precision: {self.sim_dtype}")
        # --- boundary_condition list API (2026-07-18) -------------------------------
        # A list of per-face boundary specs: at most one PMLParams plus any number of
        # PECParams. Each face may be claimed by at most ONE spec; with the list API,
        # unclaimed faces draw a warning because the raw staggered truncation is a wall the
        # caller did not declare: a magnetic wall on every face in cpml_type1/2/3 and the TM
        # types since O137; in cpml_type0 magnetic on both ends when every face is a PML face,
        # a hybrid on a bare '+' face (electric where the face meets the interior part,
        # magnetic-type inside other axes' absorbing slabs) and magnetic '-' / electric '+'
        # with no PML; magnetic '-' / electric '+' in lossy / no_bc (see the PECParams
        # docstring and tex/O137_termination_type.tex, section 10 ('Library issues found'), item 1).
        # ``pml=`` stays as the single-PML shorthand; giving both is an error.
        # 2-D TM is invariant along its singleton axis -- no derivative is ever taken
        # across those two faces, so "unclaimed" says nothing about them and warning
        # would be noise on every single TM run.
        if pde_type in ('cpml_type0', 'cpml_type1', 'cpml_type2', 'cpml_type3') and any(
                sz == 1 for sz in grid.shape):
            raise ValueError(
                f"pde_type={pde_type!r} is the 3D family, but grid.shape {tuple(grid.shape)} "
                f"has a singleton axis. 2D TM problems use pde_type='tm' (the 2-D alias) or the "
                f"explicit 'tm_cpml_type1' / 'tm_cpml_type2' / 'tm_cpml_type3'.")
        exempt = ()
        if pde_type in _TM_TYPES:
            singleton = [i for i, s in enumerate(grid.shape) if s == 1]
            if singleton:
                ax = 'xyz'[singleton[0]]
                exempt = (ax + '-', ax + '+')
        pml, pec_list = self._parse_boundary_condition(pml, boundary_condition, exempt=exempt)
        # Private padded copies: the engine NEVER mutates caller objects.
        self.grid = copy.deepcopy(grid)
        # GRID_ORIGIN_ABSOLUTE (user ruling 2026-10-20): station coordinates are ABSOLUTE, in the
        # frame of the grid the caller built; keep that grid's origin (before any padding) so
        # every verb can take it off the stations (common.forward_utils.to_placement_frame).
        self._model_origin = tuple(float(o) for o in self.grid.origin)
        self._model_shape = tuple(int(n) for n in self.grid.shape)   # B1: the physical model's node counts
        self.materials = copy.deepcopy(materials)
        self.pml = pml if pml is not None else PMLParams(width=0, faces=())
        self.pec = [copy.deepcopy(p) for p in pec_list]
        # Order-aware CFL bound, checked on the physical interior (before padding).
        self.grid.check_FDTD_stability_condition(self.materials, FD_space_order=int(space_order))
        # An absorbing layer thinner than the stencil that reaches through it leaks
        # silently -- the run completes and two arms built that way even compare
        # bitwise-equal, so no gate sees it (user ruling 2026-09-29: raise, not warn).
        check_pml_width_against_order(self.pml, int(space_order), engine='MaxwellDevito')
        if self.pml.width > 0 and len(self.pml.faces) > 0:
            self.grid.pad_pml(self.pml)
            self.materials.pad_pml(self.pml)
        # PEC conductor shells: the grid is GROWN OUTWARD by ``width`` cells on every
        # declared (non-PML) face, exactly as the absorbing layer is, and the new cells
        # are painted with conductivity. WHY outward (user ruling 2026-10-02): until then
        # the shell was painted onto the outermost cells of the caller's own model, so a
        # 2-cell wall on a 41-cell box silently turned it into a 37-cell cavity -- every
        # reflection arrived early, and the model the user built was not the model that
        # ran. A boundary condition must never take cells from the model; the model keeps
        # every cell and the wall sits just outside its edge. Both CPML organizations and
        # the reverse-time verbs inherit the wall through the ordinary semi-implicit
        # conduction coefficients, as before. The pads are kept so that the verbs shift
        # source/receiver coordinates by them (``_padded_acq``), as they do for the PML.
        self._pec_pads = []
        for p in self.pec:
            if p.mode != 'conductor':
                raise NotImplementedError(
                    "PECParams mode='pin' is reserved (pde_type='cpml'-only operator "
                    "equations, not yet implemented); use mode='conductor'.")
            # A wall normal to the invariant axis of a 2-D TM problem would have to grow
            # that singleton axis -- the problem would silently stop being 2-D. Before
            # outward padding this was caught by the shell painter's size guard; it is
            # refused here now, by the same criterion ``_parse_boundary_condition`` uses.
            on_invariant = [f for f in p.faces if f in exempt]
            if on_invariant:
                raise ValueError(
                    f"PEC faces {on_invariant} are normal to the invariant (singleton) axis "
                    f"of this 2-D problem; nothing propagates across them, so a wall there "
                    f"is meaningless and would break the 2-D invariance by padding the axis.")
            w = p.width if p.width is not None else max(1, int(space_order) // 2)
            pad = _OutwardPad(w, p.faces)
            mpi_print(f"PEC conductor shell: growing the grid OUTWARD by {w} cells on "
                      f"faces={p.faces} (the model keeps every cell; the next two 'PML' "
                      f"padding lines are this wall, not an absorber)")
            self.grid.pad_pml(pad)
            self.materials.pad_pml(pad)
            self._pec_pads.append(pad)
            # A PEC shell WRITES conductivity into the grid, so a sigma declared
            # homogeneous must become a real array first -- and by doing so it stops
            # being homogeneous, which is exactly right: the shell is the heterogeneity.
            self.materials.materialize('sigma')
            _paint_pec_shell(self.materials.sigma, p.faces, w, p.sigma)
            mpi_print(f"PEC conductor shell painted on the added cells: faces={p.faces}, "
                      f"width={w} cells, sigma={p.sigma:g} S/m")
        # The executors' internal configuration record. It is built HERE, by our own
        # code, from validated real parameters -- users never touch it, so the old
        # KNOWN_DFD_KEYS schema machinery is gone (the constructor signature is the schema).
        self._dFD = {
            'PDE_type': PDE_TYPES[pde_type],
            'FD_space_order': int(space_order),
            'FD_time_order': 2,   # leapfrog: structural, not a user knob
            'dtype': self.sim_dtype,
            'pml_width': int(self.pml.width), 'pml_faces': list(self.pml.faces),
            'pml_R0': self.pml.R_0, 'pml_power': self.pml.power,
            'pml_a_max': self.pml.a_max, 'pml_n': self.pml.n,
            'pml_kappa_max': self.pml.kappa_max, 'pml_kappa_power': self.pml.kappa_power,
            'cpml_plus_extra': int(cpml_plus_extra), 'pml_params': self.pml,
            'devito_autotune': autotune,
            'QC_damp_profile': qc_damp_profile, 'QC_save_compiled_code': qc_save_compiled_code,
            'source_type': 'point',
        }

        # O107: the wall cells a footprint must not touch (architect review section 4, class 3),
        # per ACTIVE axis as (cells at the low end, cells at the high end); walls are the
        # outermost padding on their faces.
        _walls = list(self._pec_pads)
        _act = [k for k, n in enumerate(self.grid.shape) if int(n) > 1]
        self._dFD['footprint_forbidden_cells'] = {
            m: (sum(int(w.width) for w in _walls if f"{'xyz'[k]}-" in w.faces),
                sum(int(w.width) for w in _walls if f"{'xyz'[k]}+" in w.faces))
            for m, k in enumerate(_act)}
        if pde_type in _SLAB_PSI_TYPES:
            # psi storage layout is BASE configuration (D12): the slab layout is what
            # distinguishes the type2 members from their type1 siblings. Everything
            # downstream (forward, poststack, band save, checkpoint capture/replay)
            # reads it through the workspace builders.
            self._dFD['psi_layout'] = 'slab'
        if pde_type in ('cpml_type3', 'tm_cpml_type3'):
            # The E/H TIME buffer is the second storage axis, and it needs its own key:
            # type2 and type3 share psi_layout='slab', so psi_layout cannot tell them apart.
            # Without this the alias would point at type3 while the forward march still built
            # two slots -- the feature not engaged, and every bitwise gate green anyway.
            self._dFD['time_buffer'] = 1
        if opt_options is not None:
            self._dFD['devito_opt_options'] = opt_options

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _parse_boundary_condition(pml, boundary_condition, exempt=()):
        """Turn the two ways of declaring boundaries (pml=, boundary_condition=) into
        (one PMLParams or None, list of PECParams).

        Rules: give one keyword or the other, not both; the list holds at most one PMLParams
        and any number of PECParams; no face may be claimed twice; faces left unclaimed in the
        list (other than the two ``exempt`` faces of a 2-D run) draw a UserWarning that says
        how the bare grid edge behaves there.
        """
        if boundary_condition is None:
            return pml, []
        if pml is not None:
            raise ValueError("give pml= OR boundary_condition=, not both "
                             "(pml=X is shorthand for boundary_condition=[X]).")
        pmls = [b for b in boundary_condition if isinstance(b, PMLParams)]
        pecs = [b for b in boundary_condition if isinstance(b, PECParams)]
        others = [b for b in boundary_condition if not isinstance(b, (PMLParams, PECParams))]
        if others:
            raise TypeError(f"boundary_condition accepts PMLParams and PECParams entries; "
                            f"got {[type(b).__name__ for b in others]}.")
        if len(pmls) > 1:
            raise ValueError("boundary_condition may contain at most one PMLParams "
                             "(one PML spec covers any subset of faces).")
        claimed = {}
        for spec in pmls + pecs:
            for f in spec.faces:
                if f in claimed:
                    raise ValueError(f"face {f!r} is claimed by both {claimed[f]} and "
                                     f"{type(spec).__name__}: each face may have at most "
                                     f"one boundary condition.")
                claimed[f] = type(spec).__name__
        # ``exempt`` faces are normal to an INVARIANT axis (2-D TM): nothing propagates
        # across them, so leaving them unclaimed is correct, not an omission.
        uncovered = [f for f in ALL_FACES if f not in claimed and f not in set(exempt)]
        if uncovered:
            warnings.warn(
                f"boundary_condition leaves faces {uncovered} unclaimed. They keep the raw "
                f"staggered truncation, which is NOT a PEC: in cpml_type1/2/3 and the TM types "
                f"it is a magnetic wall (tangential H = 0, R=+1) half a cell beyond the last "
                f"node on every face (O137); in lossy / no_bc the '+' faces are electric walls "
                f"(R=-1) instead; in cpml_type0 a bare '+' face is a hybrid (electric where it "
                f"meets the interior part, magnetic-type inside other axes' absorbing slabs). "
                f"Declare PECParams for an electric wall.",
                UserWarning)
        return (pmls[0] if pmls else None), pecs

    def _padded_acq(self, acq):
        """A copy of the source or receiver set ``acq`` with its coordinates moved onto the padded grid.

        The engine's grid is your model plus the absorbing layer and any metal-wall cells. On
        every '-' face that was grown, each coordinate moves by (added cells) * spacing so that
        it still points at the same place in your model. The caller's object is copied first,
        so calling a verb twice never shifts twice. Stations outside the grid are refused.
        (PEC walls grow outward since 2026-10-02; without this shift a point would land
        ``width`` cells too close to the '-' wall. O122: no silent off-grid station.)
        """
        if acq is None:
            return None
        # GRID_ORIGIN_ABSOLUTE: absolute coordinates -> placement frame (take off the model
        # origin, then shift by the absorbing layer and the metal-wall cells, in the order the
        # grid was grown); the one conversion every engine shares.
        a = _to_placement_frame(acq, self._model_origin,
                                (self.pml,) + tuple(getattr(self, '_pec_pads', ())), self.grid.spacing)
        _refuse_stations_outside_the_grid(a, self.grid, 'sparse entry')   # O122: no silent off-grid station
        # B1 (user ruling 2026-10-21; hub 06:1x: metal-wall cells count as outside the model too): a station
        # must lie inside the PHYSICAL model -- refused by name in the absorbing layer or the PEC-wall cells.
        # Checked after the grid check, so a station off the grid altogether keeps that refusal and wording.
        _layer_faces = tuple(self.pml.faces) if (self.pml.width > 0 and len(self.pml.faces) > 0) else ()
        for _pad in getattr(self, '_pec_pads', ()):
            _layer_faces += tuple(_pad.faces)
        _refuse_stations_outside_the_model(acq, self._model_origin, self._model_shape, self.grid.spacing,
                                           _layer_faces, 'sparse entry')
        _refuse_stations_below_their_first_sample(a, self.grid)          # MX-STAGGER
        return a

    @property
    def _emit_comp(self):
        """The component the reconstruction verbs emit frames of: the out-of-plane E for
        2-D TM (orientation-dependent -- 'Ey' for a (N,1,N) grid), 'Ez' for 3-D.  Derived,
        never hardcoded: the singleton axis of the (padded) grid names the TM component."""
        if self.pde_type in _TM_TYPES:
            singleton = [i for i, s in enumerate(self.grid.shape) if s == 1]
            if singleton:
                return 'E' + 'xyz'[singleton[0]]
        return 'Ez'

    def _padding_cells(self):
        """Cells the engine added in front of ('-') and behind ('+') the model on each axis:
        the absorbing layer plus any PEC wall shells."""
        minus, plus = [0, 0, 0], [0, 0, 0]
        pads = []
        if self.pml.width > 0 and len(self.pml.faces) > 0:
            pads.append(self.pml)
        pads.extend(getattr(self, '_pec_pads', ()))
        for pad in pads:
            for ax, lab in enumerate('xyz'):
                if f'{lab}-' in pad.faces:
                    minus[ax] += int(pad.width)
                if f'{lab}+' in pad.faces:
                    plus[ax] += int(pad.width)
        return tuple(minus), tuple(plus)

    def _wavefield_state(self, fields, coord_origin=None):
        """The executor-side record of an initial state (see ``seed_wavefield_state``), with the
        component names checked against the ones this engine carries."""
        if self.pde_type in _TM_TYPES:
            valid = tuple(maxwell_tm_components(self.grid.shape))
        else:
            valid = ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')
        bad = [c for c in fields if c not in valid]
        if bad:
            raise ValueError(f"wavefield_injections: components {bad} are not fields of this "
                             f"run; it carries {list(valid)} (E at t = 0, H at t = -dt/2).")
        minus, plus = self._padding_cells()
        model_shape = tuple(int(n) - m - q for n, m, q in zip(self.grid.shape, minus, plus))
        # GRID_ORIGIN_ABSOLUTE: a WavefieldState callable is evaluated at ABSOLUTE coordinates (the
        # frame of station coordinates), so the model origin is handed to the seeder.
        return {'fields': dict(fields), 'pad_minus': minus, 'model_shape': model_shape,
                'coord_origin': tuple(self._model_origin) if coord_origin is None else tuple(coord_origin)}

    def _standing_mode_state(self, pw):
        """PlaneWaveInjection(kind='standing_mode') -> the same record as a WavefieldState: the
        exact E(t = 0) and partner H(t = -dt/2) profiles of a uniform medium."""
        fields = _standing_mode_fields(pw.component, pw.partner, tuple(pw.k), pw.phase,
                                       pw.amplitude, self.materials, self.grid.dt)
        # The mode's cos(k.x + phase) is defined from the model's first node (phase = -pi/2 vanishes
        # on the cavity walls), not from absolute 0, so it is evaluated in the model frame.
        return self._wavefield_state(fields, coord_origin=(0.0, 0.0, 0.0))

    # ------------------------------------------------------------------ forward
    def forward_propagation(self, *, sparse_injections=None, wavefield_injections=None, slice_injections=None,
            source_hilbert=False, hilbert_space_order=None, hilbert_fir_halflen=None,
            sparse_extractions=None, wavefield_extractions=None, slice_extractions=None,
            boundary_extractions=None, checkpoint_extractions=None,
            frequency_wavefield_extractions=None):
        """Run an ordinary simulation forward in time and return what was recorded.

        Data goes in and comes out through "channels" (see glossary: *channel*). Each channel
        argument is a LIST of request objects; the result carries one answer per entry, in the
        same order (``res.sparse_extractions[i]`` answers ``sparse_extractions[i]``). Leave out
        what you do not need. All coordinates are in metres in YOUR model's frame; the engine
        shifts them onto its padded grid itself.

        Parameters
        ----------
        sparse_injections : list of AcquisitionPhysicalSpace
            The sources. ``locations`` (n_sources, 3) in m; ``waveforms`` {component:
            array (nt, n_sources)}, the current moment in A*m, component 'Ex' ... 'Hz' (2-D TM:
            the out-of-plane E and the two in-plane H). Each entry's ``geometry`` ('point' or
            'line', with ``line_axis``) and ``footprint`` / ``gaussian_sigma`` say how a source is
            spread over the grid (see glossary: *footprint*). Several entries fire at the same
            time.
        wavefield_injections : list of PlaneWaveInjection or WavefieldState, at most one
            A field to start from instead of (or as well as) a source. ``PlaneWaveInjection``
            kinds 'cosine' / 'plane_wave' seed an analytic plane wave (used to test dispersion);
            kind 'standing_mode' seeds the exact standing wave of a uniform, possibly conductive
            box -- the E component at t = 0 AND its magnetic partner at t = -dt/2 (formulas in
            ``maxwell.forward_utils.standing_mode_fields``); a ``WavefieldState`` loads any E and
            H components you build yourself. In both of the latter, E is the field at t = 0 and
            H the field at t = -dt/2, each on its own staggered (Yee) points: this is how the
            leapfrog scheme stores them, and a state with H at the wrong time level converges
            only to first order. A standing wave needs closed walls (pml=None), as in a cavity.
            Travel direction of kind 'plane_wave': the wave moves along +k. To send it the other
            way, reverse k (and give the partner the sign the Poynting vector E x H needs), not
            just the sign of ``direction``. The partner is always written with the time lag of a
            wave moving along +k, phase +omega*dt/2. ``direction`` only flips the partner's sign, so
            flipping it with the same k gives a state that is off a one-way wave by an error of
            order omega*dt. Measured: the trace overshoots to about 1.07 instead of 1.00 at omega*dt
            of about 0.15 (evidence_MAXWELL_SEED_HILBERT/refuse/probe_direction.py).
        slice_injections : list of WavefieldSliceParams, at most one
            Saved 2-D slices written back into the field at their recorded time steps, the mirror
            of ``slice_extractions``. Cannot be combined with ``boundary_extractions``.
        source_hilbert, hilbert_space_order, hilbert_fir_halflen
            Also march the Hilbert-transformed source (used to split the wavefield by direction
            of travel); the two numbers set the accuracy of that transform.
        sparse_extractions : list of AcquisitionPhysicalSpace
            The receivers: ``locations`` (n_receivers, 3) in m and the components to record.
        wavefield_extractions : list of WavefieldParams
            Snapshots of whole fields at chosen time steps, kept in memory or written to disk.
        slice_extractions : list of WavefieldSliceParams
            Snapshots of 2-D slices (fixed x, y or z index) at chosen time steps.
        boundary_extractions : list of BoundaryBandParams, at most one
            Save a thin band of the field near the edge of the model at every step, for
            a later backward reconstruction of the source wavefield.
        checkpoint_extractions : list of CheckpointParams, at most one
            Save the complete field state at a few time steps, for
            a later reconstruction from checkpoints. backend='ram' keeps it in this process,
            'disk' writes memory-mapped files under its directory.
        frequency_wavefield_extractions : list, at most one
            Accumulate the Fourier transform of the field at chosen frequencies during the run.

        Returns
        -------
        SimulationResult
            ``sparse_extractions[i]``: a copy of receiver entry i with ``waveforms`` filled in,
            each (nt, n_receivers) -- E in V/m, H in A/m, row n of E at t = n*dt, row n of H at
            t = (n - 1/2)*dt. ``wavefield_extractions`` / ``slice_extractions`` /
            ``frequency_wavefield_extractions``: the 'memory' entries you asked for.
            ``wall_time``: seconds.

        Raises
        ------
        ValueError
            Mismatched dt/nt/origin between grid and acquisitions, stations outside the model,
            snapshot steps outside 0 .. nt-1, or a channel this pde_type does not support.

        Pitfalls
        --------
        * A store meant for a reconstruction verb (``boundary_extractions``,
          ``checkpoint_extractions``) should be written with the pde_type you will reconstruct
          with: 'cpml_type2' in 3-D or 'tm_cpml_type2' in 2-D, as the engine's own error
          messages advise. The 'cpml' and 'tm' short names currently mean 'cpml_type3' and
          'tm_cpml_type3', which refuse ``boundary_extractions``; a checkpoint store written
          with them is accepted (captured on two slots).
          Not every pde_type has every channel: 'lossy' and 'no_bc' refuse
          ``boundary_extractions``, ``frequency_wavefield_extractions`` and ``source_hilbert``;
          'cpml_type0' refuses the last two; the 2-D TM types refuse ``source_hilbert`` (the
          table in maxwell.forward_propagators.run_forward). ``checkpoint_extractions`` is
          implemented for the 3-D CPML types 1-3 and the 2-D TM types, and cannot be combined
          with snapshots, slices or a band in the same run.
        * A seeded run (``wavefield_injections``) cannot be captured: combined with
          ``boundary_extractions`` or ``checkpoint_extractions`` it raises ValueError. Those two
          marches do not load the initial field, so the store would hold the wavefield of the
          sources alone (SEED-ON-CAPTURE-REFUSE, user ruling 2026-10-20).
        * ``source_hilbert=True`` raises ValueError when it is combined with ``wavefield_injections``
          (any seed) or ``slice_injections``, or when there is no ``sparse_injections`` source. The
          Hilbert companion fields are driven by the source alone; a seed or an injected plane would
          reach only the ordinary fields, and Udown/Uup would be wrong
          (MAXWELL-SEED-HILBERT-REFUSE, user ruling 2026-10-21).
        * A warning about points per wavelength means the grid is too coarse for the source
          spectrum: the run completes, but late, ringing arrivals can look like geology.

        Notes for maintainers
        ---------------------
        * List-valued channels: 2026-07-30 symmetric API. Several sparse injection entries share
          one geometry; since O107 each point entry may carry its own footprint.
        * Recorded-frame wavefield injections and mode='add' (Born virtual source) have no
          consuming verb today and raise.
        * slice_injections: one per run; the chunked band loop bypasses the segmented march that
          performs the injection, hence the refusal with boundary_extractions.
        * There is no boundary injection in fwd: the band's seed rule is directional (end
          frames); the shell re-write lives in the reconstruction verbs.
        * The previous wording said checkpoint_extractions is "pde_type='cpml_type2' only";
          _checkpoint_workspace accepts every pde_type mapped to the type1 executor (cpml_type1/2/3)
          and the TM types (open question to the architect, docs package of 2026-10-12).
        """
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        wf_in = _normalize_channel(wavefield_injections, 'wavefield_injections', max_entries=1)
        # A WavefieldState is taken out here; the shared resolver below knows only PlaneWaveInjection.
        state_in = [e for e in wf_in if isinstance(e, WavefieldState)]
        wf_in = [e for e in wf_in if not isinstance(e, WavefieldState)]
        sl_in = _normalize_channel(slice_injections, 'slice_injections', max_entries=1)
        sp_out = _normalize_channel(sparse_extractions, 'sparse_extractions')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions')
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions')
        bd_out = _normalize_channel(boundary_extractions, 'boundary_extractions', max_entries=1)
        fq_out = _normalize_channel(frequency_wavefield_extractions,
                                    'frequency_wavefield_extractions', max_entries=1)
        cp_out = _normalize_channel(checkpoint_extractions, 'checkpoint_extractions', max_entries=1)
        # O113: a capture run's checkpoint / band store requests are checked at entry by the one rule (devito_utils.
        # storage_request_dtype): a snapshot request means what it means on the forward run
        # (None follows the engine, narrower is honoured on the way out, wider is refused);
        # a checkpoint or band store is kept at the engine's precision and any other request
        # is refused. Before O113 these routes ignored the dtype in both directions.
        for _cp in cp_out:
            storage_request_dtype(_cp, self.sim_dtype, 'checkpoint_extractions[0]', 'checkpoint')
        for _bw in bd_out:
            storage_request_dtype(_bw, self.sim_dtype, 'boundary_extractions[0]', 'band')
        sources, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
        receivers, rec_plan = _merge_sparse_entries(sp_out, 'sparse_extractions')
        plane_wave = _resolve_wavefield_injections(wf_in, engine='maxwell')
        initial_state = None
        if plane_wave is not None and plane_wave.kind == 'eigenmode':
            # 'eigenmode' is the ELASTIC convention (one t = 0 phasor per field, the velocities
            # shifted by exp(+i omega dt/2)); until 2026-10-20 it reached the Maxwell seeder and
            # died with a bare KeyError. Refused by name instead.
            raise ValueError("PlaneWaveInjection(kind='eigenmode') is implemented for the elastic "
                             "engine only. For Maxwell use kind='standing_mode' (an exact standing "
                             "wave, E and its H partner) or WavefieldState (any E and H fields; "
                             "E at t = 0, H at t = -dt/2).")
        if plane_wave is not None and plane_wave.kind == 'standing_mode':
            initial_state = self._standing_mode_state(plane_wave)
            plane_wave = None
        elif state_in:
            initial_state = self._wavefield_state(state_in[0].fields)
        if initial_state is not None and (bd_out or cp_out):
            # The band-save and checkpoint marches do not load an initial field; refusing beats
            # a run that silently starts from zero.
            raise ValueError("A WavefieldState / standing_mode initial state cannot be combined "
                             "with boundary_extractions or checkpoint_extractions (those marches "
                             "do not load an initial state). Run the seeded forward on its own.")
        inject_slices = _resolve_slice_injections(sl_in, engine='maxwell', allowed=True)
        boundary_band = bd_out[0] if bd_out else None
        dFD = dict(self._dFD)
        _apply_source_geometry(dFD, sources, engine='maxwell')   # self-describing Acquisition -> dFD
        if plane_wave is not None:
            # cpml_type0 is DEPRECATED (no new features), so it does not get a seeder -- but it may
            # not silently drop the channel either. Until 2026-08-12 three propagators accepted a
            # wavefield injection and returned a field of exact zeros: no error, no warning, and an
            # array well-formed enough that the caller could not tell. Refusing costs one line and
            # is detectable; dropping is the one behaviour that is not.
            # MAXWELL-TYPE3-MESSAGES (2026-10-20): the 2026-09-29 alias move spliced a clause into
            # this sentence and left it garbled; it also called 'cpml' "forward-only", which the
            # measured rule (spec TM_CPML_TYPE3 v1.3) contradicts. 'cpml' (today cpml_type3) does
            # seed the plane wave (test_maxwell_eigenmode), so the advice itself stays.
            if self._dFD.get('PDE_type') == 'maxwell_equations_CPML_type0':
                raise ValueError(
                    "pde_type='cpml_type0' does not implement wavefield_injections. It is "
                    "deprecated and will not gain the channel; use pde_type='cpml' (which seeds "
                    "the field) or 'no_bc' if you want no absorbing layer at all.")
            if bd_out or cp_out:
                # SEED-ON-CAPTURE-REFUSE (user ruling 2026-10-20, "refuse by name"). The band-save
                # branches of the propagators (TM and 3-D) and the checkpoint capture march return
                # before the seeder runs, so a seeded capture used to return normally with the
                # seed silently dropped. Measured on 017c6d0 (probe of evidence_SEED_ON_CAPTURE_REFUSE,
                # 3-D cpml_type1/2/3 and TM tm_cpml_type1/2/3, 'cosine' and 'plane_wave'): with no source
                # the capture's receiver trace read exactly 0.0 where the plain seeded run reads 0.78,
                # and the checkpoint store and the band files were bitwise identical with and without
                # the seed. Honouring the seed there is a separate future item.
                _capture = ' and '.join(n for n, v in (('boundary_extractions', bd_out),
                                                       ('checkpoint_extractions', cp_out)) if v)
                raise ValueError(
                    f"wavefield_injections=[PlaneWaveInjection(kind={plane_wave.kind!r})] cannot be "
                    f"combined with {_capture}: the capture march does not load an initial field, "
                    f"so the store would silently hold the wavefield of the sources alone. Run the "
                    f"seeded forward without {_capture}; capturing a seeded run is not supported.")
            dFD['initial_field'] = plane_wave.to_dfd_spec()
        if initial_state is not None:
            if self._dFD.get('PDE_type') == 'maxwell_equations_CPML_type0':
                raise ValueError("pde_type='cpml_type0' does not implement wavefield_injections "
                                 "(deprecated); use pde_type='cpml' or 'no_bc'.")
            dFD['initial_state'] = initial_state
        if inject_slices is not None:
            if boundary_band is not None:
                raise ValueError("slice_injections cannot be combined with boundary_extractions: "
                                 "the chunked band-save loop bypasses the segmented march that "
                                 "performs the injection. Run them separately.")
            dFD['slice_inject_params'] = inject_slices
        if source_hilbert:
            dFD['source_hilbert'] = True
            if hilbert_space_order is not None:
                dFD['hilbert_space_order'] = int(hilbert_space_order)
            if hilbert_fir_halflen is not None:
                dFD['hilbert_fir_halflen'] = int(hilbert_fir_halflen)
        if source_hilbert and self._dFD.get('PDE_type') == 'maxwell_equations_CPML_type1':
            # MAXWELL-SEED-HILBERT-REFUSE (user ruling 2026-10-21, option A: refuse by name): the
            # Hilbert companion fields follow the source only, so a seed, a slice injection or a
            # missing source is refused (maxwell/direction_separation.py says why).
            _refuse_source_hilbert_with_injections(plane_wave, initial_state, inject_slices, sources)
        src = self._padded_acq(sources)
        rec = self._padded_acq(receivers)
        # dispersion guardrail lives here (not the constructor): it needs the source spectrum
        check_grid_dispersion(self.grid, self.materials.velocity, src,
                              FD_space_order=dFD['FD_space_order'])
        validate_simulation_inputs(grid=self.grid, materials=self.materials,
                                   source=src, receivers=rec,
                                   model_origin=self._model_origin)   # GRID_ORIGIN_ABSOLUTE: frame of src/rec
        sink = {}
        dFD['_memory_sink'] = sink                 # per-entry 'memory' results come back here
        t0 = time.time()
        out = run_forward(
            dFD=dFD, grid=self.grid, materials=self.materials,
            sources=src, receivers=rec,
            record_wavefield_params=(wf_out or None), source_wavefield_params=None,
            record_wavefield_slices_params=(sl_out or None),
            boundary_wavefield_params=boundary_band,
            checkpoint_wavefield_params=(cp_out[0] if cp_out else None),
            frequency_wavefield_params=(fq_out[0] if fq_out else None),
            sim_dtype=self.sim_dtype)
        res = SimulationResult(wall_time=time.time() - t0,
                               boundary_extractions=(bd_out or None),
                               checkpoints=(cp_out[0] if cp_out else None))
        if wf_out:
            res.wavefield_extractions = sink.get('wavefield_streams')
        if sl_out:
            res.slice_extractions = sink.get('slice_streams')
        if fq_out:
            res.frequency_wavefield_extractions = sink.get('frequency_streams')
        if out is not None:
            if hasattr(out, 'waveforms'):
                res.sparse_extractions = _split_sparse_outputs(out, sp_out, rec_plan)
            else:                                  # band-save path returns a bare seismogram
                res.meta['raw_seismogram'] = out
        return res

    # ``fwd`` is a permanent second name for forward_propagation (see glossary: *alias*), so
    # older scripts keep working. Notes for maintainers: 2026-08-23 rename,
    # docs/NAMING_CONVENTIONS.md rule 8; forward propagation (G) is the partner of the exact
    # adjoint propagation (G^T) verb.
    fwd = forward_propagation










# %% Command Line Interface (CLI) Entry Point
#############################################################################
# Command Line Interface (CLI) Entry Point
#############################################################################
#########################################################################
# Command Line Interface: GH_maxwell_devito <config.json> [--fwd TYPE | --adj TYPE]
#########################################################################

def _hydrate_solver(cfg):
    """Build a MaxwellDevito from the 'model' and 'solver' sections of a JSON control file.

    'model' names the saved Grid and MaterialGrid files; 'solver' holds the constructor's
    keyword arguments (a 'pml' entry becomes a PMLParams). A misspelled key raises a TypeError
    from the constructor itself (architecture D6: no list of keys to maintain here)."""
    model = cfg.get('model', {})
    solver = dict(cfg.get('solver', {}))
    grid = Grid.load(str(model['grid']))
    materials = MaterialGrid.load(str(model['materials']))
    if 'pml' in solver:
        solver['pml'] = PMLParams(**solver['pml'])
    return MaxwellDevito(grid=grid, materials=materials, **solver)


def _hydrate_acq(path):
    """Load a saved AcquisitionPhysicalSpace from ``path`` (None if no path is given)."""
    return AcquisitionPhysicalSpace.load(str(path)) if path else None


def parse_args():
    """Read the command line: the path of the JSON control file (and an optional --fwd flag)."""
    p = argparse.ArgumentParser(
        description="GeoHawk Maxwell Devito engine (fwd only; the other "
                    "verbs are used from Python). "
                    "JSON sections: model / solver / fwd.")
    p.add_argument("config", help="path to the JSON control file")
    p.add_argument("--fwd", action='store_true', help="run the forward (default action)")
    return p.parse_args()


def main():
    """Command-line entry point ``GH_maxwell_devito config.json``: run one forward simulation.

    The control file has three sections. 'model' and 'solver' build the engine (see
    ``_hydrate_solver``). 'fwd' holds the arguments of ``forward_propagation``; channel values
    are LISTS of file paths, mirroring the Python API, and an optional 'receiver_output' path
    saves the first receiver set (on MPI rank 0 only). Only the forward verb is available from
    the command line; the others are used from Python.
    """
    args = parse_args()
    require_control_file(args.config, 'maxwell')          # O2b: a deliberate refusal, not a traceback
    with open(args.config) as f:
        cfg = json.load(f)
    obj = _hydrate_solver(cfg)
    sec = dict(cfg.get('fwd', {}))
    out_path = sec.pop('receiver_output', None)
    # channel values in a JSON config are LISTS of paths, mirroring the API
    for key in ('sparse_injections', 'sparse_extractions'):
        if key in sec:
            sec[key] = [_hydrate_acq(p_) for p_ in sec[key]]
    for key, cls in (('wavefield_extractions', WavefieldParams),
                     ('slice_extractions', WavefieldSliceParams),
                     ('slice_injections', WavefieldSliceParams)):
        if key in sec:
            sec[key] = [cls.load(str(p_)) for p_ in sec[key]]
    if 'boundary_extractions' in sec:
        sec['boundary_extractions'] = [BoundaryBandParams.load(str(p_))
                                       for p_ in sec['boundary_extractions']]
    res = obj.forward_propagation(**sec)
    if res.sparse_extractions is not None and out_path and get_mpi_rank() == 0:
        res.sparse_extractions[0].save(filename=str(out_path), overwrite=True)
        mpi_print(f"Receiver data saved to {out_path}")
    return res


if __name__ == "__main__":
    main()


__all__ = [
    'Grid', 'ModelGrid', 'MaterialGrid', 'AcquisitionPhysicalSpace', 'AcquisitionGridSpace',
    'WavefieldParams', 'WavefieldSliceParams', 'PMLParams', 'PECParams', 'SimulationResult',
    'BoundaryBandParams', 'CheckpointParams', 'PlaneWaveInjection', 'WavefieldState', 'MaxwellDevito',
    'validate_simulation_inputs', 'check_grid_dispersion', 'check_pml_width_against_order',
    'maxwell_trace_times', 'maxwell_equations_devito_CPML_type0',
    'maxwell_equations_devito_CPML_type1', 'maxwell_equations_devito_CPML_TM_mode',
    'maxwell_equations_devito_without_BC', 'maxwell_equations_devito_lossy',
    'compute_cpml_1d_arrays', 'damping_profile', '_sponge_damping_profile',
    'build_pml_field_regions', 'PMLSubDomain', 'InteriorSubDomain', 'PMLFieldRegion', 'mpi_print',
    'get_mpi_rank', 'main',
]
