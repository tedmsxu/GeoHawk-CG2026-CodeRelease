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

"""GeoHawk physics-agnostic data containers.

The basic data structures shared by EVERY GeoHawk engine and (deliberately) usable
OUTSIDE simulation -- signal processing, survey QC, plotting, inversion:

    Grid                                       spatial+temporal sampling geometry
    ModelGrid                   gridded depth-domain multi-component data
    AcquisitionPhysicalSpace  point sources/receivers + traces (physical coords)
    AcquisitionGridSpace       gridded (nx, ny, nt) surface data
    WavefieldParams            full-volume snapshot recording config
    WavefieldSliceParams     2D-slice snapshot recording config

Layering contract (DO NOT break):
  * this module imports numpy/scipy/stdlib ONLY -- never devito, firedrake, torch,
    or any GeoHawk engine module (engines import US, not the reverse);
  * component names are NOT validated -- waveforms/components accept any string keys
    (an unknown component fails loudly in the consuming solver, e.g. field_map[comp]
    -> KeyError); shapes/dtypes/geometry ARE validated here;
  * the .npz key layout written by save()/load() is the ON-DISK CONTRACT shared by all
    engines (Maxwell FDTD in simulations/maxwell/, maxwell_firedrake DG-SEM, the acoustic engine
    in simulations/acoustic/) -- change it only with a cross-engine wire-compat regression
    (tests/.../test_maxwell_firedrake_wire_compat.py).

History: extracted verbatim from the Maxwell engine's user-layer file (2026-07-13); the acoustic
engine's user-layer file (now simulations/acoustic/forward.py) had carried trimmed copies of the
same classes -- now both engines import from here.
"""

import math
import os
import pickle
import warnings
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Optional, Union
from scipy.ndimage import zoom, gaussian_filter
from scipy.interpolate import griddata, interp1d

from GeoHawk.mpi_init import mpi_print, get_mpi_rank  # single MPI touchpoint for the package


# ---------------------------------------------------------------------------
# WIRE-FORMAT CONTRACT: which material model an engine's `.npz` holds
# ---------------------------------------------------------------------------
# An engine may offer more than one material model (the elastic engine carries an isotropic
# vp/vs/rho grid and a VTI stiffness grid, on ONE constitutive code path). A loader must not have
# to guess which one a file contains by sniffing for the presence of `vp` or `c11`: the file says
# so, in this key.
#
#   MATERIAL_MODEL_KEY absent  ->  the engine's ORIGINAL model, by definition. Every file written
#                                  before 2026-08-11 predates the multi-model era and loads
#                                  unchanged; that backward compatibility is the reason the key is
#                                  optional rather than required.
#   present                    ->  an engine-defined string, e.g. 'elastic_isotropic' /
#                                  'elastic_vti' / 'elastic_tti'.
#
# The KEY and this rule are the cross-engine wire-format contract and therefore live here, with
# the rest of the `.npz` layout. The VALUES and the read/write code belong to the engines --
# containers.py is physics-agnostic and cannot name a stiffness tensor. See
# `simulations/elastic_iso/forward_utils.py` (MATERIAL_MODEL_ISOTROPIC / MATERIAL_MODEL_VTI /
# load_elastic_isotropic_material) and `simulations/elastic_vti/forward_utils.py`
# (load_elastic_vti_material) for the elastic engine's registration (each reads only its own
# label), and
# `simulations/elastic_tti/forward_utils.py` (MATERIAL_MODEL_TTI) for the tilted (TTI) one.
MATERIAL_MODEL_KEY = 'material_model'


def read_material_model(npz_or_path, default):
    """Return the material model a saved `.npz` declares, or ``default`` if it predates the key.

    Engines use this in their loader dispatch so the "absent means the original model" rule is
    stated once, here, instead of being re-implemented (and eventually mis-implemented) per
    engine."""
    if hasattr(npz_or_path, 'files'):
        d, close = npz_or_path, False
    else:
        d, close = np.load(str(npz_or_path), allow_pickle=False), True
    try:
        if MATERIAL_MODEL_KEY not in d.files:
            return default
        return str(np.asarray(d[MATERIAL_MODEL_KEY]).item())
    finally:
        if close:
            d.close()


def _as_numpy(arr, dtype=None):
    # Support torch-like tensors without importing torch.
    if hasattr(arr, 'detach'):
        arr = arr.detach()
    if hasattr(arr, 'cpu'):
        arr = arr.cpu()
    if hasattr(arr, 'numpy'):
        arr = arr.numpy()
    out = np.asarray(arr)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def _load_storage_dtype(raw, default='float32'):
    """Round-trip of WavefieldParams.dtype through .npz. 'follow_engine' is the sentinel for
    None ('follow the engine'); a saved manifest predating 2026-08-25 carries a concrete name
    and keeps meaning exactly what it did."""
    import numpy as _np
    name = str(_np.asarray(raw).item()) if raw is not None else default
    return None if name == 'follow_engine' else _np.dtype(name)


@dataclass
class SpatialGrid:
    """A purely SPATIAL node-based grid: ``coord = origin + index * spacing``.

    This is the schema of everything that occupies space but does not march in
    time -- a migration image volume above all.  It exists so such objects do not
    have to borrow :class:`Grid` and invent an ``nt``/``dt`` they do not possess:
    a fabricated time axis is a lying object, and the next function that reads
    ``dt`` off it (a CFL check, say) will answer confidently and wrongly.

    ``Grid`` derives from it, so ``isinstance(x, SpatialGrid)`` accepts both, and
    consumers that only need geometry (e.g. ``migrations.kirchhoff``) can state
    exactly that.  Grids are always 3-D; a 2-D problem sets ``ny = 1``.

    Example
    -------
        image_grid = SpatialGrid(shape=(201, 1, 121), spacing=(0.1, 0.1, 0.05))
        img = kirchhoff_migration(data, velocity, image_grid, 'profile')   # data_mode: what kind of data
    """
    shape: Tuple[int, int, int]           # (nx, ny, nz); ny = 1 for 2-D
    spacing: Tuple[float, float, float]   # (dx, dy, dz) in meters
    # kw_only so a subclass can append REQUIRED positional fields after it
    # (Grid appends nt/dt) without disturbing the inherited signature.
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0), kw_only=True)

    def _validate_spatial(self):
        """Normalize + check the spatial fields. Subclasses that define their own
        ``__post_init__`` must call this (Grid does)."""
        self.shape = tuple(int(n) for n in self.shape)
        self.spacing = tuple(float(s) for s in self.spacing)
        self.origin = tuple(float(o) for o in self.origin)
        if len(self.shape) != 3 or len(self.spacing) != 3 or len(self.origin) != 3:
            raise ValueError("a grid is 3-D: shape/spacing/origin must each have 3 "
                             f"entries (use ny=1 for 2-D). Got shape={self.shape}, "
                             f"spacing={self.spacing}, origin={self.origin}.")
        if any(n < 1 for n in self.shape):
            raise ValueError(f"shape entries must be >= 1, got {self.shape}.")
        if any(s <= 0 for s in self.spacing):
            raise ValueError(f"spacing entries must be > 0, got {self.spacing}.")

    def __post_init__(self):
        self._validate_spatial()

    @property
    def extent(self) -> Tuple[float, float, float]:
        """Physical size (n-1)*spacing per axis -- node-based, so a 1-node axis is 0."""
        return tuple((n - 1) * s for n, s in zip(self.shape, self.spacing))

    def axes(self):
        """The three 1-D node-coordinate axes (float64)."""
        return tuple(o + np.arange(n, dtype=np.float64) * s
                     for n, s, o in zip(self.shape, self.spacing, self.origin))


@dataclass
class Grid(SpatialGrid):
    """A spatial grid PLUS the time axis of a simulation (:class:`SpatialGrid` is
    the spatial half). ``nt``/``dt`` are REQUIRED: an object of this type promises
    a real time axis, so anything purely spatial (a migration image volume) should
    be a ``SpatialGrid`` instead of inventing them.

    Coordinates are ABSOLUTE. The position of node (i, j, k) is ``coord = origin + index *
    spacing`` (in m, per axis), and source and receiver coordinates are positions in that same
    frame: a station at ``origin + 3 * spacing`` sits on node 3 of your model, whatever the
    origin is (for example a survey whose first node is at x = -32 m, or at a depth z = 500 m).
    The engines take the origin off themselves before placing a station
    (``simulations.common.forward_utils.to_placement_frame``), so moving the origin and every
    station by the same amount gives the same traces. The formula holds before AND after
    padding: ``pad_pml`` adds the absorbing layer in front of the model on each padded '-' face
    and moves ``origin`` back by width * spacing, which is the absolute position of the new
    first node. (User ruling 2026-10-20, spec GRID_ORIGIN_ABSOLUTE. Until then the origin was
    ignored when placing stations -- coordinates counted from the first node -- and ``pad_pml``
    moved the origin forward; with origin = (0, 0, 0), the default, nothing has changed.)"""
    nt: int   # number of time steps
    dt: float # time step in seconds

    @staticmethod
    def _staggered_fd_abs_coeff_sum(order: int) -> float:
        """Sum of the absolute values of the (2M)-th order **staggered** first-derivative
        FD weights, where ``order = 2M``. The staggered first derivative is
        ``df/dx ≈ (1/Δ) Σ_{m=1..M} c_m [f(x+(m-1/2)Δ) - f(x-(m-1/2)Δ)]``; its Fourier
        symbol peaks (at the Nyquist wavenumber) at ``(2/Δ)·Σ_m|c_m|``, so this sum is
        exactly the factor by which a higher-order spatial stencil tightens the CFL
        limit. Closed form (Fornberg / Liu):
            ``c_m = (-1)^(m+1)/(2m-1) · Π_{n≠m} (2n-1)^2 / |(2n-1)^2 - (2m-1)^2|``
        Σ_m|c_m| = 1 (order 2), 7/6 ≈ 1.1667 (order 4), 1.2863 (order 8), 1.4294 (order 32),
        → **π/2 ≈ 1.5708** as order → ∞ (because at the Nyquist wavenumber the spectral
        derivative magnitude is π/Δ, and (2/Δ)·Σ|c_m| → π/Δ ⟹ Σ|c_m| → π/2).
        """
        if order is None or order <= 2:
            return 1.0
        M = int(order) // 2
        total = 0.0
        for m in range(1, M + 1):
            prod = 1.0
            for n in range(1, M + 1):
                if n == m:
                    continue
                prod *= (2*n - 1)**2 / abs((2*n - 1)**2 - (2*m - 1)**2)
            total += prod / (2*m - 1)        # |c_m| (prod > 0 and 2m-1 > 0)
        return total

    def check_FDTD_stability_condition(self, materials,
                                       FD_space_order: int = 2
                                       ) -> Tuple[bool, float]:
        # `materials` is duck-typed: any engine's MaterialGrid (each engine defines its
        # own; containers is physics-agnostic and cannot import them without a cycle).
        """
        Evaluate the Courant–Friedrichs–Lewy (CFL) stability condition for a
        leapfrog (2nd-order in time) staggered-grid FDTD scheme, accounting for the
        **spatial FD order**.

        Formula
        -------
        Let ``c_max = 1/sqrt(min(mu*eps))`` be the fastest wave speed and Δ_i the
        active grid spacings.

        * 2nd-order space (the classic Yee CFL):
              ``dt_max = 1 / ( c_max * sqrt( Σ_i (1/Δ_i)^2 ) )``
          (isotropic 3D: ``dt_max = Δ / (c_max * sqrt(3))``).

        * General (2M)-th order space — higher order is LESS stable:
              ``dt_max = 1 / ( c_max * (Σ_m |c_m|) * sqrt( Σ_i (1/Δ_i)^2 ) )``
                       ``= dt_max(2nd) / Σ_m |c_m|``
          where ``Σ_m |c_m|`` is the absolute sum of the staggered first-derivative FD
          weights for that order (see ``_staggered_fd_abs_coeff_sum``):
          1 (order 2) → 7/6 (order 4) → ... → π/2 ≈ 1.5708 (order → ∞). So a very high
          order shrinks the stable dt to ~64% (= 2/π) of the 2nd-order bound.

        Rationale: the (2M)-order staggered derivative raises the spatial-derivative
        Fourier symbol's maximum by ``Σ_m|c_m|``; von Neumann analysis of the leapfrog
        update then divides the stable dt by exactly that factor.

        Parameters
        ----------
        materials : MaterialGrid
            Material properties on the simulation grid. ``materials.mu`` and
            ``materials.epsilon`` must be strictly positive (H/m) and (F/m).
        FD_space_order : int, optional (default 2)
            Spatial finite-difference order (= 2M). Default 2 reproduces the classic
            Yee CFL. Pass the solver's actual order so the bound is correct at high order.

        Returns
        -------
        Tuple[bool, float]
            ``(True, dt_max)`` when the current ``dt`` satisfies the order-aware CFL
            condition. When it does NOT, this method RAISES ``ValueError`` rather than
            returning ``(False, ...)`` -- an unstable configuration is an error to stop
            on, not a status to inspect. (The docstring previously promised the
            never-taken ``(False, ...)`` branch and showed an example whose parameters
            were themselves CFL-unstable, with a return value belonging to a different
            grid entirely -- audit 2026-08-13, S4#20.)

        Examples
        --------
        Numbers below are real (verified 2026-08-13). ``MaterialGrid`` here is the
        Maxwell engine's (``GeoHawk.simulations.maxwell.forward``); this container
        module holds no material class.

        >>> import numpy as np
        >>> from GeoHawk.containers import Grid
        >>> from GeoHawk.simulations.maxwell.forward import MaterialGrid
        >>> EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
        >>> shape, sp = (101, 101, 51), (0.01, 0.01, 0.02)
        >>> grid = Grid(shape=shape, spacing=sp, nt=1000, dt=3e-11)
        >>> materials = MaterialGrid(epsilon=np.full(shape, EPS0 * 4.0),
        ...                          mu=np.full(shape, MU0),
        ...                          sigma=np.zeros(shape), spacing=sp)
        >>> ok, dt_max = grid.check_FDTD_stability_condition(materials, FD_space_order=2)
        >>> ok, round(dt_max * 1e11, 3)          # dt_max = 4.448e-11 s at order 2
        (True, 4.448)
        >>> ok4, dt4 = grid.check_FDTD_stability_condition(materials, FD_space_order=4)
        >>> round(dt4 * 1e11, 3)                 # higher order -> smaller dt_max (/1.1667)
        3.812
        >>> # with dt = 5e-11 the same setup RAISES:
        >>> #   ValueError: FDTD stability condition NOT satisfied. dt = 5.0000e-11 > dt_max = 4.4475e-11 s
        """
        # --- 1. Extract active dimensions and their spacings ---
        # Identify active dimensions (length > 1)
        # active_axes is a list of tuples (length, spacing) for each active dimension
        active_axes = [
            (length, spacing)
            for length, spacing in zip(self.shape, self.spacing)
            if length > 1
        ]
        if not active_axes:
            # No active dimensions to evaluate stability. active_axes is empty.
            raise ValueError(
                "Grid must have at least one active dimension (size > 1) to evaluate stability."
            )

        # --- 2. Compute maximum wave speed in the model (physics-agnostic) ---
        # SINGLE CONTRACT: every MaterialGrid exposes ``velocity``, the local fastest wave
        # speed field (m/s). The physics lives in the material class (EM: 1/sqrt(mu*eps);
        # elastic: vp; VTI/TTI: the ANGULAR maximum of the qP phase velocity), not here.
        #
        # HISTORY -- this used to branch on ``hasattr(materials,'mu') and hasattr(...,
        # 'epsilon')`` to detect "electromagnetic". Attribute names collide across physics
        # vocabularies (Thomsen's epsilon, the elastic shear modulus mu), so that test
        # routed any anisotropic-elastic material that dared use its natural names into
        # the EM formula and produced a meaningless bound SILENTLY. Three material classes
        # in a row had to hide their own vocabulary to dodge it (MaterialGridVTI's D-15
        # note documents the first dodge). Do not reintroduce a physics-detection branch
        # here: ask the material for its speed, loudly refuse anything else.
        if not hasattr(materials, 'velocity'):
            raise TypeError(
                "materials must expose `velocity` -- the local fastest wave speed field "
                "(m/s). Every engine's MaterialGrid provides it (EM computes "
                "1/sqrt(mu*epsilon); elastic exposes vp; VTI/TTI expose the angular "
                f"maximum of the qP phase velocity). Got {type(materials).__name__}.")
        vel = _as_numpy(materials.velocity)
        if np.any(~np.isfinite(vel)) or np.any(vel <= 0):
            raise ValueError(
                "materials.velocity must be finite and strictly positive everywhere. "
                "For EM materials a NaN here means epsilon <= 0 or mu <= 0 at that cell "
                "(the velocity property masks invalid cells explicitly); for velocity-"
                "carrying materials it is the stored field itself that is invalid.")
        # max(velocity) == max(1/sqrt(mu*eps)) == 1/sqrt(min(mu*eps)) TO THE LAST BIT for
        # float64 materials: sqrt and divide are correctly rounded and monotone, so the
        # reductions commute with them. Do not "optimise" this back to a min-then-sqrt on
        # some physics-specific product -- that is the detection branch this contract
        # replaced (see the HISTORY note above); the identity is gated in
        # test_cfl_velocity_contract.py::test_the_em_bound_is_bitwise_the_historical_min_formula.
        c_max = float(np.max(vel))

        # --- 3. Compute maximum stable time step (dt_max) ---
        cfl_denominator = sum((1.0 / spacing) ** 2 for _, spacing in active_axes)
        if cfl_denominator <= 0.0:
            raise ValueError("Grid spacings must be positive to evaluate stability.\\" \
                " You may have inactive dimensions only. Or, check for zero spacings." \
                " Or, negative spacings.")
        # 2nd-order Yee CFL bound, then TIGHTEN for the spatial FD order: a (2M)-order
        # staggered derivative raises the spatial symbol's max by Σ_m|c_m|, so the stable
        # dt shrinks by that factor (von Neumann). order=2 -> factor 1 (classic Yee).
        coeff_sum = self._staggered_fd_abs_coeff_sum(FD_space_order)
        dt_max = 1.0 / (c_max * math.sqrt(cfl_denominator) * coeff_sum)

        # --- 4. Check if current dt satisfies the CFL condition ---
        is_stable = self.dt <= dt_max + 1e-18  # small tolerance against floating-point noise

        # Print spacing and velocity info for debugging
        mpi_print(f"Grid spacings (m): {self.spacing}")
        mpi_print(f"Maximum wave speed in model (m/s): {c_max:.2e}")
        mpi_print(f"FD space order: {FD_space_order}  (CFL order factor Σ|c_m| = {coeff_sum:.4f}; "
              f"dt_max already divided by it)")

        if is_stable:
            mpi_print("FDTD stability condition satisfied. dt = {:.4e} <= dt_max = {:.4e} s".format(self.dt, dt_max))    
        else:
            raise ValueError("FDTD stability condition NOT satisfied. dt = {:.4e} > dt_max = {:.4e} s".format(self.dt, dt_max))

        return is_stable, dt_max

    def pad_pml(self, pml_params: "PMLParams"):
        """
        Pads the grid shape and spacing according to the
        Perfectly Matched Layer (PML) specifications.

        *** This GROWS the grid OUTWARD ***: the shape increases by ``width`` cells on
        each listed face (interior N -> N + 2*width if both faces of an axis are
        padded). The original interior keeps its values; the newly added outer cells
        are the absorbing region, filled later according to PDE_type -- CPML
        SubDomains for the ..._CPML_* solvers, or a conductivity sponge
        (sponge_damping_profile / damping_profile) for maxwell_equations_lossy /
        telegrapher_equation_damp_BC. It is called centrally from
        the Maxwell engine (``maxwell/forward.py``) for ALL PDE types when pml_width > 0; callers must pass the
        PHYSICAL INTERIOR grid and must NOT pre-pad it (doing so double-pads). With
        faces == [] nothing is padded.

        Parameters
        ----------
        pml_params : PMLParams
            Contains the width of the padding and the specific faces 
            ('x-', 'x+', 'y-', etc.) to which padding should be applied.
        """
        width = pml_params.width
        faces = pml_params.faces

        mpi_print(f"Padding Grid with PML width={width} on faces={faces}...")
        mpi_print(f"Original shape: {self.shape}, spacing: {self.spacing}" )

        # Unpack current shape and spacing
        nx, ny, nz = self.shape

        # Determine new shape after padding
        if 'x-' in faces:
            nx += width
        if 'x+' in faces:
            nx += width
        if 'y-' in faces:
            ny += width
        if 'y+' in faces:
            ny += width
        if 'z-' in faces:
            nz += width
        if 'z+' in faces:
            nz += width

        # Update the grid shape (spacing remains unchanged)
        self.shape = (nx, ny, nz)
        mpi_print(f"Padded shape: {self.shape}, spacing: {self.spacing}" )

        # Update the origin. The new first node lies `width` cells BEFORE the old one on every
        # padded '-' face, so its absolute position is origin - width * spacing (GRID_ORIGIN_ABSOLUTE,
        # user ruling 2026-10-20: coordinates are absolute, and coord = origin + index * spacing must
        # hold on the padded grid too). Until 2026-10-21 this ADDED width * spacing, which made the
        # formula wrong after padding; no engine placed stations from it, so the sign was bookkeeping.
        dx, dy, dz = self.spacing
        if 'x-' in faces:
            self.origin = (self.origin[0] - width * dx, self.origin[1], self.origin[2])
        if 'y-' in faces:
            self.origin = (self.origin[0], self.origin[1] - width * dy, self.origin[2])
        if 'z-' in faces:
            self.origin = (self.origin[0], self.origin[1], self.origin[2] - width * dz)
        mpi_print(f"Padded origin: {self.origin}")
        
    def unpad_pml(self, pml_params: "PMLParams"):
        """
        Removes the Perfectly Matched Layer (PML) padding from the grid shape
        and restores the original physical origin.

        Parameters
        ----------
        pml_params : PMLParams
            Contains the width of the padding and the specific faces 
            ('x-', 'x+', 'y-', etc.) that were padded.
        """
        width = pml_params.width
        faces = pml_params.faces

        mpi_print(f"Removing PML padding from Grid with width={width} on faces={faces}...")
        mpi_print(f"Current shape: {self.shape}, spacing: {self.spacing}, origin: {self.origin}")

        # Unpack current shape
        nx, ny, nz = self.shape

        # Determine new shape after unpadding
        if 'x-' in faces:
            nx -= width
        if 'x+' in faces:
            nx -= width
        if 'y-' in faces:
            ny -= width
        if 'y+' in faces:
            ny -= width
        if 'z-' in faces:
            nz -= width
        if 'z+' in faces:
            nz -= width

        # Update the grid shape (spacing remains unchanged)
        self.shape = (nx, ny, nz)
        mpi_print(f"Unpadded shape: {self.shape}, spacing: {self.spacing}")

        # Revert the origin shift: pad_pml moved the origin back by width * spacing on each '-'
        # face (the new first node lies outside the model), so it is moved forward again here
        # (GRID_ORIGIN_ABSOLUTE; the sign was the opposite before 2026-10-21).
        dx, dy, dz = self.spacing
        
        new_x = self.origin[0] + (width * dx) if 'x-' in faces else self.origin[0]
        new_y = self.origin[1] + (width * dy) if 'y-' in faces else self.origin[1]
        new_z = self.origin[2] + (width * dz) if 'z-' in faces else self.origin[2]
        
        self.origin = (new_x, new_y, new_z)
        mpi_print(f"Restored origin: {self.origin}")

    def save(self, filename: str, overwrite: bool = False):
        """
        Save the Grid to a NumPy archive file.
        """
        # Check for existing file to avoid overwrite
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(f"File '{filename}' already exists. Save aborted to prevent overwriting.")
        elif os.path.exists(filename) and overwrite:
            warnings.warn(f"Overwriting existing file '{filename}'.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        with open(filename, 'wb') as f:
            np.savez(
                f,
                shape=np.asarray(self.shape, dtype=np.int64),
                spacing=np.asarray(self.spacing, dtype=np.float64),
                nt=np.int64(self.nt),
                dt=np.float64(self.dt),
                origin=np.asarray(self.origin, dtype=np.float64)
            )
        mpi_print(f"Grid saved to {filename}") 
    
    def save_JSON(self, filename: str, overwrite: bool = False):
        """
        Save the Grid parameters to a JSON file for easy human-readable reference.
        """
        # Check for existing file to avoid overwrite
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(f"File '{filename}' already exists. Save aborted to prevent overwriting.")
        elif os.path.exists(filename) and overwrite:
            warnings.warn(f"Overwriting existing file '{filename}'.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        data = {
            'shape': self.shape,
            'spacing': self.spacing,
            'nt': self.nt,
            'dt': self.dt,
            'origin': self.origin
        }

        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        
        mpi_print(f"Grid parameters saved to JSON file {filename}")

    @classmethod
    def load(cls, filename: str):
        """
        Load the Grid from a NumPy archive file.
        """
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        with np.load(filename, allow_pickle=False) as data:
            shape = tuple(int(v) for v in data['shape'].tolist())
            spacing = tuple(float(v) for v in data['spacing'].tolist())
            nt = int(np.asarray(data['nt']).item())
            dt = float(np.asarray(data['dt']).item())
            if 'origin' in data.files:
                origin = tuple(float(v) for v in data['origin'].tolist())
            else:
                origin = (0.0, 0.0, 0.0)

        return cls(
            shape=shape,
            spacing=spacing,
            nt=nt,
            dt=dt,
            origin=origin
        )


@dataclass
class ModelGrid:
    """Depth-domain multi-component data on a regular 3D (optionally 3D+time) model grid.

    By default the grid is purely spatial and 3D. Optionally a fourth (time) axis
    can be carried, making the grid 4D as (nx, ny, nz, nt); in that case ``spacing``
    and ``origin`` are extended symmetrically to include the time step ``dt`` and the
    time origin ``t0``. The 3D case is the default and its behaviour is unchanged.

    Attributes
    ----------
    shape : Tuple[int, ...]
        Grid dimensions as (nx, ny, nz) [3D, default] or (nx, ny, nz, nt) [4D].
    spacing : Tuple[float, ...]
        Grid spacing as (dx, dy, dz) [3D] or (dx, dy, dz, dt) [4D], in meters/seconds.
    data : Union[np.ndarray, dict]
        Either a single array of shape ``self.shape`` or a dictionary of such arrays.
        3D -> [nx, ny, nz]; 4D -> [nx, ny, nz, nt].
    origin : Tuple[float, ...]
        Grid origin (x0, y0, z0) [3D] or (x0, y0, z0, t0) [4D], in meters/seconds.
        For a 4D grid, if only a 3-tuple origin is supplied (e.g. the default), the
        time origin t0 is filled in as 0.0.
    """

    shape: Tuple[int, ...]
    spacing: Tuple[float, ...]
    data: Union[np.ndarray, dict] = field(default_factory=dict)
    origin: Tuple[float, ...] = field(default=(0.0, 0.0, 0.0))

    def __post_init__(self):
        ndim = len(self.shape)
        if ndim not in (3, 4):
            raise ValueError(
                f"shape must be length 3 as (nx, ny, nz) or length 4 as (nx, ny, nz, nt). Got {self.shape}"
            )
        if len(self.spacing) != ndim:
            raise ValueError(
                f"spacing must have the same length as shape (={ndim}). Got {self.spacing}"
            )

        dims = tuple(int(v) for v in self.shape)
        steps = tuple(float(v) for v in self.spacing)
        self.shape = dims
        self.spacing = steps

        # Normalize origin to match ndim; fill in t0=0.0 if a 3-tuple origin was
        # supplied for a 4D grid (e.g. the default origin).
        origin = tuple(float(v) for v in self.origin)
        if len(origin) == ndim:
            self.origin = origin
        elif ndim == 4 and len(origin) == 3:
            self.origin = origin + (0.0,)
        else:
            raise ValueError(
                f"origin must have length {ndim} (or length 3 for a 4D grid to auto-fill t0). Got {self.origin}"
            )

        if any(d <= 0 for d in dims):
            raise ValueError(f"Grid dimensions must be positive integers. Got shape={self.shape}")
        if any(s <= 0.0 for s in steps):
            raise ValueError(f"Grid spacing must be positive. Got spacing={self.spacing}")

        if hasattr(self.data, 'items'):
            normalized_data = {}
            for key, wave in self.data.items():
                wave_arr = np.asarray(wave, dtype=np.float32)
                if wave_arr.shape != dims:
                    raise ValueError(
                        f"Data entry '{key}' must have shape {dims}, got {wave_arr.shape}."
                    )
                normalized_data[key] = wave_arr
            self.data = normalized_data
        else:
            wave_arr = np.asarray(self.data, dtype=np.float32)
            if wave_arr.shape != dims:
                raise ValueError(
                    f"data must have shape {dims}, got {wave_arr.shape}."
                )
            self.data = wave_arr

    @property
    def z_axis(self) -> np.ndarray:
        """Depth axis computed from origin, shape, and spacing."""
        return self.origin[2] + np.arange(self.shape[2], dtype=np.float64) * self.spacing[2]

    @property
    def t_axis(self) -> Optional[np.ndarray]:
        """Time axis computed from origin, shape, and spacing (4D grids only).

        Returns None for a purely spatial 3D grid.
        """
        if len(self.shape) < 4:
            return None
        return self.origin[3] + np.arange(self.shape[3], dtype=np.float64) * self.spacing[3]

    def purge_waveforms(self):
        """Sets all stored depth-domain data arrays to zeros."""
        if hasattr(self.data, 'items'):
            for key in self.data.keys():
                self.data[key] = np.zeros_like(self.data[key])
        else:
            self.data = np.zeros_like(self.data)
        mpi_print("All ModelGrid data have been purged (set to zeros).")

    def Grid(self) -> Grid:
        """Create a lightweight Grid view of this model grid.

        For a 4D grid the time axis (nt, dt) is passed through to the Grid, while
        the spatial shape/spacing/origin are the first three components. For a 3D
        grid the behaviour is unchanged (nt=1, dt=0.0).
        """
        if len(self.shape) >= 4:
            return Grid(
                shape=self.shape[:3],
                spacing=self.spacing[:3],
                nt=self.shape[3],
                dt=self.spacing[3],
                origin=self.origin[:3],
            )
        return Grid(
            shape=self.shape,
            spacing=self.spacing,
            nt=1,
            dt=0.0,
            origin=self.origin,
        )

    def pad_pml(self, pml_params: "PMLParams"):
        """Pad model data according to PML faces and update origin/shape."""
        width = pml_params.width
        faces = pml_params.faces

        mpi_print(f"Padding ModelGrid with PML width={width} on faces={faces}...")
        mpi_print(f"Original shape: {self.shape}, spacing: {self.spacing}, origin: {self.origin}")

        pad_d1_before = width if 'x-' in faces else 0
        pad_d1_after = width if 'x+' in faces else 0
        pad_d2_before = width if 'y-' in faces else 0
        pad_d2_after = width if 'y+' in faces else 0
        pad_d3_before = width if 'z-' in faces else 0
        pad_d3_after = width if 'z+' in faces else 0

        pad_width = [
            (pad_d1_before, pad_d1_after),
            (pad_d2_before, pad_d2_after),
            (pad_d3_before, pad_d3_after),
        ]
        # 4D (time) grids: never pad the time axis.
        shape_tail = tuple(self.shape[3:])
        pad_width += [(0, 0)] * len(shape_tail)
        pad_width = tuple(pad_width)

        if hasattr(self.data, 'items'):
            for key in self.data.keys():
                self.data[key] = np.pad(self.data[key], pad_width=pad_width, mode='edge')
        else:
            self.data = np.pad(self.data, pad_width=pad_width, mode='edge')

        nx, ny, nz = self.shape[:3]
        if 'x-' in faces:
            nx += width
        if 'x+' in faces:
            nx += width
        if 'y-' in faces:
            ny += width
        if 'y+' in faces:
            ny += width
        if 'z-' in faces:
            nz += width
        if 'z+' in faces:
            nz += width
        self.shape = (nx, ny, nz) + shape_tail

        # GRID_ORIGIN_ABSOLUTE: the new first node lies width cells BEFORE the old one on each
        # padded '-' face, so the origin (its absolute position) moves back by width * spacing,
        # as in Grid.pad_pml (the sign was + before 2026-10-21).
        dx, dy, dz = self.spacing[:3]
        new_x = self.origin[0] - (width * dx) if 'x-' in faces else self.origin[0]
        new_y = self.origin[1] - (width * dy) if 'y-' in faces else self.origin[1]
        new_z = self.origin[2] - (width * dz) if 'z-' in faces else self.origin[2]
        self.origin = (new_x, new_y, new_z) + tuple(self.origin[3:])

        mpi_print(f"Padded shape: {self.shape}, origin: {self.origin}")

    def unpad_pml(self, pml_params: "PMLParams"):
        """Remove PML padding from model data and restore origin/shape."""
        width = pml_params.width # The width of the PML layer in grid points (must be >= 1).
        faces = pml_params.faces # Tuple of faces to unpad, e.g., ('x-', 'y+', 'z-')

        mpi_print(f"Removing PML padding from ModelGrid with width={width} on faces={faces}...")
        mpi_print(f"Current shape: {self.shape}, spacing: {self.spacing}, origin: {self.origin}")

        nx, ny, nz = self.shape[:3]
        shape_tail = tuple(self.shape[3:])
        if ('x-' in faces or 'x+' in faces) and nx <= width:
            raise ValueError(f"Cannot unpad x dimension with width={width} for current nx={nx}.")
        if ('y-' in faces or 'y+' in faces) and ny <= width:
            raise ValueError(f"Cannot unpad y dimension with width={width} for current ny={ny}.")
        if ('z-' in faces or 'z+' in faces) and nz <= width:
            raise ValueError(f"Cannot unpad z dimension with width={width} for current nz={nz}.")

        pad_d1_before = width if 'x-' in faces else 0
        pad_d1_after = width if 'x+' in faces else 0
        pad_d2_before = width if 'y-' in faces else 0
        pad_d2_after = width if 'y+' in faces else 0
        pad_d3_before = width if 'z-' in faces else 0
        pad_d3_after = width if 'z+' in faces else 0

        end_d1 = nx - pad_d1_after if pad_d1_after > 0 else nx
        end_d2 = ny - pad_d2_after if pad_d2_after > 0 else ny
        end_d3 = nz - pad_d3_after if pad_d3_after > 0 else nz

        # Spatial slices, plus full slices for any trailing (time) axes.
        spatial_slice = (slice(pad_d1_before, end_d1), slice(pad_d2_before, end_d2), slice(pad_d3_before, end_d3))
        full_slice = spatial_slice + (slice(None),) * len(shape_tail)

        if hasattr(self.data, 'items'):
            for key in self.data.keys():
                self.data[key] = self.data[key][full_slice]
        else:
            self.data = self.data[full_slice]

        if 'x-' in faces:
            nx -= width
        if 'x+' in faces:
            nx -= width
        if 'y-' in faces:
            ny -= width
        if 'y+' in faces:
            ny -= width
        if 'z-' in faces:
            nz -= width
        if 'z+' in faces:
            nz -= width
        self.shape = (nx, ny, nz) + shape_tail

        # GRID_ORIGIN_ABSOLUTE: undo pad_pml's backward move of the origin (sign was - before 2026-10-21).
        dx, dy, dz = self.spacing[:3]
        new_x = self.origin[0] + (width * dx) if 'x-' in faces else self.origin[0]
        new_y = self.origin[1] + (width * dy) if 'y-' in faces else self.origin[1]
        new_z = self.origin[2] + (width * dz) if 'z-' in faces else self.origin[2]
        self.origin = (new_x, new_y, new_z) + tuple(self.origin[3:])

        mpi_print(f"Unpadded shape: {self.shape}, restored origin: {self.origin}")

    @staticmethod
    def _antialias_sigma(zoom_factors: Tuple[float, ...], anti_alias) -> list:
        """Per-axis Gaussian sigma (in old-grid cells) for anti-aliasing.

        Aliasing only occurs when an axis is *downsampled* (zoom_factor < 1); for
        such axes sigma = (1/zoom_factor - 1)/2 (the standard skimage rule), which
        low-passes the content above the new Nyquist before resampling. Axes that are
        kept or upsampled get sigma = 0 (no filtering). ``anti_alias=False`` disables
        it entirely; 'auto' and True both enable it (they coincide, because a
        pre-filter is only ever meaningful for downsampling).
        """
        if anti_alias not in ('auto', True, False):
            raise ValueError(f"anti_alias must be 'auto', True or False. Got {anti_alias!r}")
        if anti_alias is False:
            return [0.0] * len(zoom_factors)
        return [max(0.0, (1.0 / zf - 1.0) / 2.0) if zf < 1.0 else 0.0 for zf in zoom_factors]

    def resample(self, target_shape: Tuple[int, ...], method: str = 'trilinear',
                 anti_alias: Union[str, bool] = 'auto') -> None:
        """Resample data to a target shape and update spacing accordingly.

        For a 4D (time) grid, ``target_shape`` may be length 4 (resample every axis)
        or length 3 (resample the spatial axes only, keeping nt unchanged). For a 3D
        grid ``target_shape`` must be length 3 (unchanged behaviour).

        Parameters
        ----------
        method : str
            Interpolation kernel:
              * 'nearest'   -- order-0 spline (``scipy.ndimage.zoom``).
              * 'trilinear' -- order-1 spline (default, ``zoom``).
              * 'area'      -- currently linear in SciPy.
              * 'fourier'   -- band-limited spectral (sinc) interpolation via
                ``scipy.signal.resample`` (FFT zero-pad on upsampling, spectral
                truncation on downsampling). Exact for band-limited *periodic*
                signals; downsampling is intrinsically anti-aliased. Because it
                assumes periodicity it can ring (Gibbs) at non-periodic edges.
        anti_alias : {'auto', True, False}
            Anti-aliasing pre-filter for *downsampling* with the spline methods.
            With 'auto' (default) or True, any axis being coarsened (zoom_factor < 1)
            is Gaussian low-passed before ``zoom`` so content above the new Nyquist
            does not fold back as aliasing. Axes that are kept or densified are never
            filtered, so **upsampling / equal resampling is bit-identical regardless
            of this flag**. Use ``False`` to reproduce the legacy plain-``zoom``
            behaviour exactly (aliasing included). Ignored for method='fourier',
            whose spectral truncation already band-limits on downsampling.
        """
        ndim = len(self.shape)
        if len(target_shape) not in {3, ndim} or any(dim <= 0 for dim in target_shape):
            raise ValueError(
                f"target_shape must be a tuple of positive integers of length {ndim} "
                f"(or 3 for a 4D grid to keep nt). Got: {target_shape}"
            )
        target_shape = tuple(int(v) for v in target_shape)
        # A 3-tuple target for a 4D grid keeps the time axis unchanged.
        if len(target_shape) == 3 and ndim == 4:
            target_shape = target_shape + (int(self.shape[3]),)

        valid_methods = ['nearest', 'trilinear', 'area', 'fourier']
        if method not in valid_methods:
            raise ValueError(f"Unsupported interpolation method '{method}'. Must be one of {valid_methods}.")

        mpi_print(f"Resampling ModelGrid from {self.shape} to {target_shape} using '{method}'"
              f" (anti_alias={anti_alias})...")

        old_shape = tuple(int(v) for v in self.shape)

        if method == 'fourier':
            # -----------------------------------------------------------------
            # Band-limited spectral (sinc) interpolation, done axis-by-axis with
            # scipy.signal.resample: FFT along the axis, zero-pad the spectrum at
            # the Nyquist end (upsampling) or truncate it (downsampling), then
            # inverse FFT. This is the ideal band-limited interpolator.
            #
            # Strengths
            #   * EXACT for band-limited, periodic signals (reconstruction error
            #     down to floating-point precision).
            #   * Downsampling is intrinsically anti-aliased: spectral truncation
            #     is an ideal (brick-wall) low-pass, so no extra pre-filter is
            #     needed -> the `anti_alias` flag is ignored for method='fourier'.
            #
            # Caveat -- PERIODICITY ASSUMPTION (Gibbs ringing)
            #   The FFT treats each axis as periodic. Real models are usually NOT
            #   periodic (e.g. a permittivity volume with an air layer on top and
            #   bedrock at the bottom: top != bottom in z). The implied wrap-around
            #   discontinuity injects Gibbs ringing -- spurious oscillations near
            #   the non-periodic edges (and around any sharp material step).
            #   Mitigations (not applied here; add on demand): pass a frequency
            #   window (scipy.signal.resample `window=`) to damp ringing at the
            #   cost of resolution, or detrend / mirror-extend the non-periodic
            #   axis before resampling.
            #
            # When to use which method
            #   * 'fourier'   -> band-limited / near-periodic data such as
            #                    wavefields (e.g. the spectral-domain transform of
            #                    the follow-on project): most accurate, no aliasing.
            #   * 'trilinear' -> dielectric models with hard interfaces (epsilon_r
            #                    jumps): use spline + anti_alias to avoid the edge
            #                    ringing that 'fourier' would produce.
            # -----------------------------------------------------------------
            # Validate the flag for consistency, but spectral truncation makes an
            # explicit pre-filter unnecessary (anti_alias is a no-op here).
            self._antialias_sigma((1.0,) * ndim, anti_alias)
            from scipy.signal import resample as _fft_resample
            changed_axes = [i for i, (o, n) in enumerate(zip(old_shape, target_shape)) if n != o]

            def _resample_one(arr: np.ndarray) -> np.ndarray:
                out = arr
                for i in changed_axes:
                    # Resample this axis to its target length via the FFT method.
                    out = _fft_resample(out, target_shape[i], axis=i)
                return np.ascontiguousarray(out, dtype=np.float32)
        else:
            if method == 'nearest':
                order = 0
            elif method == 'trilinear':
                order = 1
            else:
                order = 1
                warnings.warn(
                    "method='area' is approximated with linear interpolation in SciPy.",
                    stacklevel=2
                )

            zoom_factors = tuple(float(new_dim) / float(old_dim) for old_dim, new_dim in zip(old_shape, target_shape))

            # Anti-aliasing low-pass on the axes that are being coarsened.
            sigma = self._antialias_sigma(zoom_factors, anti_alias)
            apply_aa = any(s > 0.0 for s in sigma)
            if apply_aa:
                mpi_print(f"  anti-alias Gaussian pre-filter, sigma(cells)={tuple(round(s, 3) for s in sigma)}")

            def _resample_one(arr: np.ndarray) -> np.ndarray:
                if apply_aa:
                    arr = gaussian_filter(arr, sigma=sigma, mode='nearest')
                return zoom(arr, zoom=zoom_factors, order=order, mode='nearest').astype(np.float32)

        self.spacing = tuple(
            float(space * (old_dim / new_dim))
            for space, old_dim, new_dim in zip(self.spacing, old_shape, target_shape)
        )

        if hasattr(self.data, 'items'):
            for key in self.data.keys():
                self.data[key] = _resample_one(self.data[key])
        else:
            self.data = _resample_one(self.data)

        self.shape = tuple(int(v) for v in target_shape)
        mpi_print(f"Resampling complete. New spacing: {self.spacing}")

    def resample_by_factor(self, factor: Union[float, Tuple[float, ...]], method: str = 'trilinear',
                           anti_alias: Union[str, bool] = 'auto') -> None:
        """Resample the grid by a multiplicative density factor, in place.

        ``factor > 1`` densifies the grid, ``factor < 1`` coarsens it; the name is
        direction-neutral because both are supported.

        This is a thin convenience wrapper around :meth:`resample`: it converts a
        density multiplier into a target shape and then resamples, updating the
        spacing inversely so the physical extent is preserved.

        Parameters
        ----------
        factor : float or sequence of float
            Grid-density multiplier.
              * ``factor > 1`` densifies (finer grid, e.g. 2.0 -> twice as many cells,
                half the spacing); non-integers are allowed (e.g. 1.2).
              * ``factor < 1`` coarsens (e.g. 0.5 -> half as many cells).
              * ``factor == 1`` is a no-op resample.
            A single scalar is applied to **all** dimensions (x, y, z and, for a 4D
            grid, the time axis t as well). Alternatively pass a per-axis sequence:
            length 3 for (x, y, z) — the time axis of a 4D grid is then left unchanged —
            or length 4 for (x, y, z, t) on a 4D grid.
        method : str
            Interpolation method forwarded to :meth:`resample`
            ('nearest' | 'trilinear' | 'area' | 'fourier'). Use 'fourier' for
            band-limited spectral (sinc) interpolation.
        anti_alias : {'auto', True, False}
            Anti-aliasing pre-filter, forwarded to :meth:`resample`. Default 'auto'
            low-passes any axis being coarsened (factor < 1) before resampling;
            densified axes are untouched. See :meth:`resample` for details.

        Notes
        -----
        New size along an axis is ``max(1, round(old_size * factor))``.
        """
        ndim = len(self.shape)
        if np.isscalar(factor):
            factors = [float(factor)] * ndim   # a single scalar applies to every axis
        else:
            factors = [float(f) for f in factor]
            if len(factors) not in (3, ndim):
                raise ValueError(
                    f"factor sequence must have length 3 (x, y, z) or {ndim} (per-axis). Got {factor}"
                )
        if any(f <= 0.0 for f in factors):
            raise ValueError(f"factor must be positive. Got {factor}")

        # Build target shape: spatial axes always, plus the time axis only when a
        # 4th factor is present (otherwise resample keeps nt unchanged).
        target = [max(1, int(round(self.shape[i] * factors[i]))) for i in range(3)]
        if ndim == 4 and len(factors) == 4:
            target.append(max(1, int(round(self.shape[3] * factors[3]))))

        mpi_print(f"Resampling ModelGrid by factor={factor} -> target shape {tuple(target)}")
        self.resample(tuple(target), method=method, anti_alias=anti_alias)

    def fk_directional_decompose(self, directional_component: str = 'z+',
                                 taper: Optional[float] = None,
                                 spread_filter: Optional[str] = None,
                                 chunk: int = 16) -> "ModelGrid":
        """Frequency-wavenumber (f-k) directional wavefield decomposition.

        Splits the space-time wavefield stored on a 4D grid ``[nx, ny, nz, nt]`` into
        directional components and returns the ONE component requested. Works on the
        back-propagated (or forward) wavefield "movie": for the chosen spatial axis it
        FFTs the (axis, time) plane to (k_axis, omega) per remaining spatial location,
        keeps only the quadrants travelling in the requested direction, and inverse
        FFTs back. This generalises the 2D up/down f-k separation of post-stack RTM
        (Liu et al., 2011) to a 3D+time volume and to any of the three axes.

        Parameters
        ----------
        directional_component : {'x+','x-','y+','y-','z+','z-'}
            Axis and propagation sign to KEEP (axis + face notation, matching
            ``PMLParams.faces``). E.g. 'z+' keeps waves travelling toward +z (down-going
            into depth, the signal preserved in post-stack RTM), 'z-' the up-going.
            The two opposite faces on an axis partition the field exactly, so the
            other direction is simply ``total - this`` (hence only one is returned).
            Default 'z+'.
        taper : float or None
            Anti-Gibbs option 2: Tukey window alpha in [0, 1] applied on the (axis, time)
            boundaries in the space-time domain BEFORE the FFT, to damp the wrap-around
            discontinuity (spectral leakage / ringing). None or 0 disables it (default).
        spread_filter : {None, 'derivative', 'laplacian'}
            Anti-Gibbs option 1: a filter that vanishes at k_axis = 0, applied in the
            f-k domain to push energy off the k_axis = 0 seam where up/down meet, so the
            hard quadrant mute cuts cleanly. 'derivative' multiplies by i*k_axis
            (|.| ~ |k_axis|), 'laplacian' by -k_axis**2 (~ k_axis**2). NOTE: this changes
            the amplitude spectrum (the output is a directional derivative of the
            separated field) -- a deliberate trade of amplitude fidelity for a cleaner
            cut. None disables it (default).
        chunk : int
            Batch-chunk size along the first non-separation spatial axis, to bound peak
            memory of the complex FFT on large volumes. Lower it for very large grids.

        Returns
        -------
        ModelGrid
            A NEW grid (same shape/spacing/origin) holding only the requested
            directional component; ``self`` is left unchanged. Each stored E/H field
            component array is decomposed independently.
        """
        if len(self.shape) != 4:
            raise ValueError(
                "fk_directional_decompose requires a 4D grid [nx, ny, nz, nt] "
                f"(space + time). Got shape {self.shape}."
            )
        valid_dc = ('x+', 'x-', 'y+', 'y-', 'z+', 'z-')
        if directional_component not in valid_dc:
            raise ValueError(f"directional_component must be one of {valid_dc}. Got {directional_component!r}.")
        if spread_filter not in (None, 'derivative', 'laplacian'):
            raise ValueError(f"spread_filter must be None, 'derivative' or 'laplacian'. Got {spread_filter!r}.")
        if taper is not None and not (0.0 <= float(taper) <= 1.0):
            raise ValueError(f"taper (Tukey alpha) must be in [0, 1] or None. Got {taper}.")

        axis = {'x': 0, 'y': 1, 'z': 2}[directional_component[0]]
        sign = directional_component[1]
        taxis = 3
        na, nt = int(self.shape[axis]), int(self.shape[taxis])

        def _bshape(length, ax):
            s = [1, 1, 1, 1]
            s[ax] = length
            return tuple(s)

        # (opt 2) space-time boundary taper window, broadcast over (axis, time).
        win = None
        if taper is not None and float(taper) > 0.0:
            from scipy.signal.windows import tukey
            wa = tukey(na, alpha=float(taper)).astype(np.float32).reshape(_bshape(na, axis))
            wt = tukey(nt, alpha=float(taper)).astype(np.float32).reshape(_bshape(nt, taxis))
            win = wa * wt

        # Frequency axes for the two transformed axes (broadcast to 4D).
        ka_b = np.fft.fftfreq(na).reshape(_bshape(na, axis))
        w_b = np.fft.fftfreq(nt).reshape(_bshape(nt, taxis))
        prod = ka_b * w_b   # sign(k_axis * omega): opposite signs (<0) => +axis travel

        # Direction mask. Convention (verified by the direction test): a wave travelling
        # toward +axis has k_axis and omega of OPPOSITE sign -> prod < 0. The two faces
        # partition the spectrum exactly (< 0 vs >= 0), so '+' and '-' sum to the total.
        if sign == '+':
            keep = (prod < 0.0)
        else:
            keep = (prod >= 0.0)
        keep = keep.astype(np.complex64)

        # (opt 1) spread filter weight along the separation axis (zero at k_axis = 0).
        weight = None
        if spread_filter == 'derivative':
            weight = (1j * ka_b).astype(np.complex64)
        elif spread_filter == 'laplacian':
            weight = (-(ka_b ** 2)).astype(np.complex64)

        batch_axes = [ax for ax in (0, 1, 2) if ax != axis]
        cax = batch_axes[0]   # chunk over this spatial axis to bound memory

        mpi_print(f"f-k directional decomposition: keep '{directional_component}' "
              f"(axis={axis}, na={na}, nt={nt}, taper={taper}, spread_filter={spread_filter})")

        def _decompose_one(arr: np.ndarray) -> np.ndarray:
            out = np.empty(arr.shape, dtype=np.float32)
            ncax = arr.shape[cax]
            for start in range(0, ncax, chunk):
                sl = [slice(None)] * 4
                sl[cax] = slice(start, min(start + chunk, ncax))
                sl = tuple(sl)
                block = np.asarray(arr[sl], dtype=np.float32)
                if win is not None:
                    block = block * win
                spec = np.fft.fft2(block, axes=(axis, taxis)).astype(np.complex64)
                if weight is not None:
                    spec = spec * weight
                spec = spec * keep
                out[sl] = np.fft.ifft2(spec, axes=(axis, taxis)).real.astype(np.float32)
            return out

        if hasattr(self.data, 'items'):
            new_data = {key: _decompose_one(arr) for key, arr in self.data.items()}
        else:
            new_data = _decompose_one(self.data)

        return ModelGrid(
            shape=self.shape, spacing=self.spacing, data=new_data, origin=self.origin
        )


@dataclass
class SharedWaveform:
    """One time series shared by every point of an injection entry, with a scalar amplitude per
    point (O106, user order 2026-10-04).

    Mathematically it IS the (nt, num_points) array ``W[t, i] = amplitudes[i] * wavelet[t]`` --
    ``expand()`` builds that array explicitly -- but it is stored as nt + num_points numbers and
    injected as ``amp[i] * wav[t]`` without ever forming W. Why it exists: a dense simultaneous-
    source survey (11000 sources x 112000 steps) made the (nt, num_points) waveform array 4.9 GB
    on the host and again on the device, for a waveform that was the same column 11000 times.
    ``__array__`` (and indexing, ``len``) RAISE TypeError pointing to ``expand()``: ``np.asarray``
    on this object must fail loudly rather than silently allocate gigabytes -- and merely
    leaving ``__array__`` out is not enough, because numpy then silently returns a 0-d object
    array (architect review O106 (2)). So any consumer of ``.waveforms`` that has not been taught
    about SharedWaveform refuses it with a TypeError instead of computing something else.

    Only sparse INJECTIONS accept it: point and 2.5-D line geometry, and (since O107 stage B1) every
    projection footprint, axis-aligned, oblique or disc (one wavelet x per-station amplitude on the
    footprint's node weights). Several injection entries merge only when each gives the component as
    a SharedWaveform with the same wavelet (amplitudes concatenated). Extractions, the dense Gaussian
    and any other merge refuse it by name.
    ``num_points`` is bound by the owning Acquisition's ``__post_init__``."""
    wavelet: np.ndarray
    amplitudes: Optional[np.ndarray] = None
    num_points: Optional[int] = None     # bound by AcquisitionPhysicalSpace; needed for .shape

    def __post_init__(self):
        w = np.asarray(self.wavelet)
        if w.ndim != 1:
            raise ValueError(f"SharedWaveform.wavelet must be one-dimensional (nt,), got shape "
                             f"{w.shape}; a per-point (nt, num_points) waveform is a plain array.")
        if w.dtype.kind != 'f' or w.dtype.itemsize < 4:
            w = w.astype(np.float64)
        self.wavelet = w
        if self.amplitudes is not None:
            a = np.asarray(self.amplitudes)
            if a.ndim != 1:
                raise ValueError(f"SharedWaveform.amplitudes must be one-dimensional (num_points,), got {a.shape}.")
            if not np.all(np.isfinite(a)):
                raise ValueError("SharedWaveform.amplitudes must be finite.")
            if a.dtype.kind != 'f' or a.dtype.itemsize < 4:
                a = a.astype(np.float64)
            self.amplitudes = a
            if self.num_points is None:
                self.num_points = int(a.shape[0])
            elif int(self.num_points) != int(a.shape[0]):
                raise ValueError(f"SharedWaveform: amplitudes has {a.shape[0]} entries but num_points={self.num_points}.")

    # -- array-like surface; implicit conversion REFUSED (see class docstring)
    _REFUSAL = ("SharedWaveform is not converted to an (nt, num_points) array implicitly -- that is "
                "exactly the memory it exists to avoid -- and this code path does not support it "
                "yet. Pass SharedWaveform.expand() (the equivalent array) if the memory is acceptable.")

    def __array__(self, dtype=None, copy=None):
        raise TypeError(self._REFUSAL)

    def __getitem__(self, index):
        raise TypeError(self._REFUSAL)

    def __len__(self):
        raise TypeError(self._REFUSAL)

    def __bool__(self):          # truthiness must not route through __len__
        return True

    def _refuse(self, *args, **kwargs):
        raise TypeError(self._REFUSAL)

    # arithmetic and the ndarray methods a consumer might reach for before converting: each refuses
    # by name instead of failing as a generic "unsupported operand" / AttributeError (the O106
    # through-gate admits exactly two outcomes per consumer -- consistent, or this TypeError)
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __matmul__ = __rmatmul__ = __neg__ = __pow__ = _refuse
    reshape = transpose = ravel = flatten = sum = max = min = mean = tolist = copy = _refuse

    @property
    def T(self):
        raise TypeError(self._REFUSAL)

    def __iter__(self):
        raise TypeError(self._REFUSAL)

    @property
    def nt(self) -> int:
        return int(self.wavelet.shape[0])

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self) -> Tuple[int, int]:
        if self.num_points is None:
            raise ValueError("SharedWaveform.shape needs num_points; it is bound when the object sits in an "
                             "AcquisitionPhysicalSpace, or pass amplitudes / num_points explicitly.")
        return (self.nt, int(self.num_points))

    @property
    def dtype(self):
        return self.wavelet.dtype

    def amplitude_array(self) -> np.ndarray:
        """``amplitudes`` as an explicit (num_points,) array in the wavelet's dtype (ones if None)."""
        if self.amplitudes is None:
            return np.ones(int(self.num_points), dtype=self.wavelet.dtype)
        return self.amplitudes.astype(self.wavelet.dtype, copy=False)

    def astype(self, dtype, copy=True):
        return SharedWaveform(self.wavelet.astype(dtype, copy=copy),
                              None if self.amplitudes is None else self.amplitudes.astype(dtype, copy=copy),
                              self.num_points)

    def expand(self) -> np.ndarray:
        """The equivalent (nt, num_points) array -- the caller takes the memory on purpose."""
        return np.outer(self.wavelet, self.amplitude_array()).astype(self.wavelet.dtype, copy=False)

    def reversed_in_time(self) -> "SharedWaveform":
        return SharedWaveform(np.ascontiguousarray(self.wavelet[::-1]), self.amplitudes, self.num_points)

    def with_points(self, index) -> "SharedWaveform":
        """The same wavelet on a subset / re-ordering of the points (used by the 2.5-D line expansion)."""
        a = self.amplitude_array()[index]
        return SharedWaveform(self.wavelet, a, int(a.shape[0]))


def _load_footprint(data):
    """Rebuild an AcquisitionPhysicalSpace.footprint from its .npz keys (O107); None if absent."""
    if 'footprint_kind' not in data.files:
        return None
    def vec(k):
        if k not in data.files or np.asarray(data[k]).ndim == 0:
            return None
        a = np.asarray(data[k], dtype=np.float64)
        return (tuple(float(v) for v in a) if a.ndim == 1 else tuple(tuple(float(v) for v in r) for r in a))

    def ang(k):                         # O107 B1: angle entry -- scalar, per-element array, or absent (nan)
        if k not in data.files:
            return None
        a = np.asarray(data[k], dtype=np.float64)
        if a.ndim == 0:
            return None if np.isnan(a) else float(a)
        return tuple(float(v) for v in a)
    size = np.asarray(data['footprint_size'], dtype=np.float64)
    rad = int(np.asarray(data['footprint_radius']).item())
    return Footprint(kind=str(np.asarray(data['footprint_kind']).item()),
                     size=(None if str(np.asarray(data['footprint_kind']).item()) == 'point'
                           else (float(size) if size.ndim == 0 else tuple(size.tolist()))),
                     normal=vec('footprint_normal'), tangent=vec('footprint_tangent'),
                     interpolation=str(np.asarray(data['footprint_interpolation']).item()),
                     method=str(np.asarray(data['footprint_method']).item()),
                     radius=None if rad < 0 else rad,
                     kaiser_half_width=int(np.asarray(data['footprint_kaiser_half_width']).item()),
                     tilt_deg=ang('footprint_tilt_deg'), azimuth_deg=ang('footprint_azimuth_deg'),
                     roll_deg=ang('footprint_roll_deg'),
                     _legacy_scalar=(size.ndim == 0 and str(np.asarray(data['footprint_kind']).item()) != 'disc'
                                     and vec('footprint_normal') is None and ang('footprint_tilt_deg') is None))


class _ArchiveRefused(ValueError):
    """A readable .npz whose CONTENT is refused (O116). load() re-raises it as it is instead of falling
    back to the legacy-pickle reader, whose failure would bury the reason in an OSError."""


def _gaussian_sigma_string_refusal(value):
    """The one message for a string gaussian_sigma (O116; architect: name the function, do not
    restate its rule as a constant)."""
    return (f"gaussian_sigma={value!r}: there is no string form of the footprint width. The library's "
            f"lattice rule is the public function GeoHawk.simulations.devito_utils.auto_gaussian_sigma"
            f"(locations, spacing) -- on each axis along which the stations form a lattice, sigma = "
            f"max(h/2, dx) (h = the lattice spacing, dx = the grid step), and 0 on the others. Pass its "
            f"result: gaussian_sigma=auto_gaussian_sigma(locations, (dx, dy, dz)), or "
            f"footprint=Footprint('gaussian', size=tuple(auto_gaussian_sigma(locations, (dx, dy, dz)))).")


@dataclass
class Footprint:
    """The spatial footprint of a sparse injection (or, for extraction entries, of a finite
    receiver aperture): an aperture kernel K, projected onto the grid (O107, user rulings
    2026-10-04). ONE definition for every kernel, every engine, sources and receivers:

        w_j = (K * phi)(x_j - x_0),     normalised to sum 1,

    the convolution of the unit-integral aperture kernel K (centred on the station x_0) with
    the interpolation kernel phi, sampled at the nodes x_j of the field the station injects
    into / reads from (a staggered field uses its own staggered nodes).

    ``interpolation``  phi.  'kaiser' (default): Kaiser-windowed sinc of half-width
        ``kaiser_half_width`` nodes (default 6, i.e. 12 nodes per axis; user ruling 2026-10-05,
        architect review section 13), beta from Hicks (2002) Table 2 for that half-width (9.42 at
        6, 6.31 at 4). Why 6 and not 4: a zero-thickness element read half a cell off a node row,
        source and receiver both interpolated, differs from the on-row element by 1.3e-3 with
        r = 4 and by 7.7e-5 with r = 6 at 10 points per wavelength -- the window, not the
        aperture, sets that floor. r = 4 stays settable (8 nodes, closer to walls).
        'hat': the linear hat (the library's ordinary point-source interpolation), support one
        cell each side. Its cost, measured: a zero-thickness element off a node row loses ~5-7%
        of its main lobe and up to 1.7 dB of directivity (the hat's sinc^2 response). 'hat'
        exists for stations closer than ``kaiser_half_width`` nodes to a grid edge, a rigid
        wall or a PEC wall, which 'kaiser' cannot serve.
    ``kind``   'point' (K = delta: a point source with the chosen phi -- 'kaiser' gives the
        Kaiser point source, 'hat' the library's ordinary linear point source, bitwise),
        'box' (uniform aperture of full width ``size`` per axis: a piston element),
        'gaussian' (sigma = ``size`` per axis, truncated at ``radius`` cells, default
        ceil(3 sigma / dx)), 'disc' (a circular element of diameter ``size`` in a grid plane of a
        3-D model, the plane set by ``normal`` -- or by a per-axis size with two equal non-zero
        entries; non-separable, sub-point weights, O107 stage B1).
    ``size``   per-axis (x, y, z) in metres; 0 on an axis = no aperture along it (the
        element has zero thickness there -- the "normal" axis of a surface element; along it
        the weights are phi itself). A scalar is accepted only through the legacy
        ``gaussian_sigma`` alias (see AcquisitionPhysicalSpace) and with method='dense', where it
        keeps its old meanings (devito_utils.footprint_sizes).
    ORIENTATION (O107 stage B1; user ruling and architect review section 14) -- angles first:
    ``tilt_deg`` (2-D and 3-D), ``azimuth_deg`` and ``roll_deg`` (3-D). Each is a scalar (shared by
    every element of the entry) or a 1-D array with one value per element. With an orientation,
    ``size`` is the IN-PLANE size: a scalar width (box) or sigma (gaussian) of a 2-D element, a
    scalar diameter for a disc. Thickness along the normal is zero and is not a parameter.
      2-D: the model's two active axes (a, b) in increasing index order, e.g. (x, z):
           element direction  t = cos(alpha) e_a + sin(alpha) e_b,
           element normal     n = -sin(alpha) e_a + cos(alpha) e_b      (alpha = tilt_deg),
           and a POSITIVE force pushes along n. alpha and alpha + 180 are the same segment with
           the normal reversed (no difference for a pressure element). Diagram drawn with +z down:

                 +x -->            alpha = 0 :  t = +x, n = +z
              +z |   --------      alpha = 90:  t = +z, n = -x
                 v     | n

           If your model has +z up, left/right walls are unchanged and up/down swap. Examples:
                                      +z down    +z up
             tank floor, facing up      180        0
             left wall (water on +x)    270      270
             right wall (water on -x)    90       90
             45-degree chamfer, water up-right
                                        225      315
      3-D: reference element normal e_z, first edge e_x; R = R_z(phi) R_y(theta) R_z(psi) with
           phi = azimuth_deg, theta = tilt_deg, psi = roll_deg (roll turns the element about its
           own normal; a disc ignores it): n = (sin t cos p, sin t sin p, cos t), first edge R e_x.
           At theta = 0 or 180 only phi +- psi matters; the inputs are used as given. This first edge
           R e_x is the angle input's rule; a normal= given WITHOUT tangent= takes instead +x projected
           onto the element plane (+y when the normal is along x) -- devito_utils._element_tangent.
           The two differ in general and are not one rule.
      3-D BOX SIZE (O107 B2, architect): an (a, b) PAIR is the edge lengths in the element's own frame
           (a along the first edge, b along normal x first edge) and is how an oriented or tilted box is
           sized; a per-grid-axis (x, y, z) TRIPLE is legal only for a normal along a grid axis, without
           tangent= / roll_deg= (it would not turn with them). A tilted footprint (stage one) needs an
           isotropic grid.
      Multiples of 90 degrees are exact (the element is then axis-aligned and takes the separable
      path, bitwise the per-axis footprint). If any element of an entry is not axis-aligned, or the
      orientations differ, the whole entry takes the sub-point path (no regrouping). A 2-D element
      at any angle, a disc in a grid plane, and (stage B2) a tilted 3-D box or disc are implemented;
      a tilted 3-D Gaussian element is not.
    ``normal`` / ``tangent``  the ADVANCED, canonical form of the same orientation: an (x, y, z)
        vector, or an (n, 3) array with one per element (normalised here; components only on the
        model's active axes). Angles convert to it; give one form or the other, not both.
        For a force (velocity-channel) source the normal is the push direction: the station's
        waveform under the component 'f_normal' is applied as n_c x waveform to every force component
        c, each on its own staggered nodes through the engine's ordinary force path; a receiver
        'v_normal' reads n . v.
    ``method`` 'projection' (default, the definition above) | 'dense' (the pre-O107 grid
        Gaussian: one whole-grid function, node-sampled exp renormalised over the grid,
        injected once per step at O(grid) cost; kept only as an explicit choice for a
        SINGLE wavelet -- a multi-column waveform raises).

    Sum rule: 'hat' is a partition of unity, so the raw sum is 1 up to the kernel's own
    truncation (Gaussian tail); 'kaiser' is not, and the raw sum is recorded and normalised --
    a raw sum outside the window's theoretical deviation (x2) raises, because that means the
    window cut the kernel."""
    kind: str = 'point'
    size: object = None
    normal: object = None
    tangent: object = None
    interpolation: str = 'kaiser'
    method: str = 'projection'
    radius: Optional[int] = None
    kaiser_half_width: int = 6
    tilt_deg: object = None
    azimuth_deg: object = None
    roll_deg: object = None
    _legacy_scalar: bool = False          # set by the gaussian_sigma alias only

    def __post_init__(self):
        if self.kind not in ('point', 'box', 'gaussian', 'disc'):
            raise ValueError(f"Footprint kind must be 'point', 'box', 'gaussian' or 'disc', got {self.kind!r}.")
        if self.interpolation not in ('kaiser', 'hat'):
            raise ValueError(f"Footprint interpolation must be 'kaiser' or 'hat', got {self.interpolation!r}.")
        if self.method not in ('projection', 'dense'):
            raise ValueError(f"Footprint method must be 'projection' or 'dense', got {self.method!r}.")
        if self.method == 'dense' and self.kind != 'gaussian':
            raise ValueError("Footprint method='dense' exists for kind='gaussian' only (the pre-O107 "
                             "whole-grid Gaussian).")
        if not (1 <= int(self.kaiser_half_width) <= 10):
            raise ValueError("kaiser_half_width must be 1..10 (Hicks 2002 Table 2 range).")
        if self.kind == 'point':
            if self.size is not None and np.any(np.asarray(self.size, dtype=np.float64) != 0):
                raise ValueError("Footprint kind='point' takes no size.")
            self.size = (0.0, 0.0, 0.0)
        else:
            if self.size is None:
                raise ValueError(f"Footprint kind={self.kind!r} needs a size.")
            sz = np.asarray(self.size, dtype=np.float64)
            if sz.ndim == 0:
                if (not self._legacy_scalar and self.kind != 'disc' and self.method != 'dense'
                        and self.normal is None and self.tilt_deg is None):
                    raise ValueError(f"Footprint size must be a per-axis (x, y, z) triple in metres "
                                     f"(0 = no aperture along that axis); got the scalar {self.size!r}. "
                                     f"(A scalar is the in-plane size of an oriented element -- give "
                                     f"tilt_deg= or normal= -- or keeps its old meaning through gaussian_sigma=.)")
                if not (np.isfinite(sz) and sz >= 0):
                    raise ValueError("Footprint size must be finite and >= 0.")
                self.size = float(sz)
            else:
                # O107-B2 (architect, 2026-10-05): a PAIR (a, b) is the edge lengths of a 3-D box in the
                # ELEMENT's own frame -- a along the tangent, b along normal x tangent -- for an oriented box
                # only; a TRIPLE keeps its per-grid-axis meaning. Length tells them apart, no new name.
                pair = sz.shape == (2,) and self.kind == 'box' and (self.normal is not None or self.tilt_deg is not None)
                if sz.shape == (2,) and not pair:
                    raise ValueError(f"Footprint size (a, b) is the in-plane edge pair of an ORIENTED 3-D box (give "
                                     f"tilt_deg= or normal=); got {self.size!r} for kind={self.kind!r}.")
                if (sz.shape != (3,) and not pair) or not np.all(np.isfinite(sz)) or np.any(sz < 0):
                    raise ValueError(f"Footprint size must be a finite non-negative (x, y, z) triple, or the (a, b) "
                                     f"edge pair of an oriented 3-D box, got {self.size!r}.")
                self.size = tuple(float(v) for v in sz)
        angles = [self.tilt_deg, self.azimuth_deg, self.roll_deg]
        if any(a is not None for a in angles):
            if self.normal is not None or self.tangent is not None:
                raise ValueError("Footprint: give the orientation as angles (tilt_deg / azimuth_deg / roll_deg) "
                                 "or as normal= / tangent=, not both (architect 14.5).")
            if self.tilt_deg is None:
                raise ValueError("Footprint: azimuth_deg / roll_deg orient a 3-D element and need tilt_deg.")
            for nm in ('tilt_deg', 'azimuth_deg', 'roll_deg'):
                v = getattr(self, nm)
                if v is None:
                    continue
                a = np.asarray(v, dtype=np.float64)
                if a.ndim > 1 or not np.all(np.isfinite(a)):
                    raise ValueError(f"Footprint {nm} must be a finite scalar (shared) or 1-D array (one per "
                                     f"element), got {v!r}.")
                setattr(self, nm, float(a) if a.ndim == 0 else tuple(float(c) for c in a))
        if self.tangent is not None and self.normal is None:
            raise ValueError("Footprint tangent= orients a tilted 3-D box within its plane and needs normal=.")
        if self.oriented and self.method == 'dense':
            raise ValueError("Footprint method='dense' has no oriented form.")
        for nm in ('normal', 'tangent'):
            v = getattr(self, nm)
            if v is not None:
                a = np.asarray(v, dtype=np.float64)
                rows = a.reshape(-1, 3) if a.ndim == 2 and a.shape[1] == 3 else None
                if a.shape != (3,) and rows is None:
                    raise ValueError(f"Footprint {nm} must be an (x, y, z) vector (shared) or an (n, 3) array (one "
                                     f"per element), got shape {a.shape}.")
                rows = a.reshape(-1, 3)
                if not np.all(np.isfinite(rows)) or np.any(np.all(rows == 0, axis=1)):
                    raise ValueError(f"Footprint {nm} must be finite and non-zero, got {v!r}.")
                unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
                setattr(self, nm, tuple(float(c) for c in unit[0]) if a.ndim == 1
                        else tuple(tuple(float(c) for c in r) for r in unit))

    @property
    def oriented(self):
        """True when the element carries an orientation (angles or normal)."""
        return self.normal is not None or self.tilt_deg is not None

    def per_element_length(self):
        """The number of elements an orientation ARRAY is given for (None if every orientation input is
        a scalar / single vector, i.e. shared by the whole entry)."""
        n = set()
        for nm in ('tilt_deg', 'azimuth_deg', 'roll_deg'):
            v = getattr(self, nm)
            if isinstance(v, tuple):
                n.add(len(v))
        for nm in ('normal', 'tangent'):
            v = getattr(self, nm)
            if v is not None and isinstance(v[0], tuple):
                n.add(len(v))
        if len(n) > 1:
            raise ValueError(f"Footprint: per-element orientation arrays of different lengths {sorted(n)}.")
        return n.pop() if n else None


class FootprintGroups:
    """Per-station footprints of a MERGED sparse channel (O107, spec v2 "several entries, each
    with its own footprint": bottom elements along x and side-wall elements along z fire in
    one shot). groups = [(lo, hi, Footprint or None)] over the merged station columns; None =
    a plain point station, which inside a mixed table is the hat point (the library's linear
    point-source weights). Built only by merge_sparse_entries."""
    def __init__(self, groups):
        self.groups = [(int(lo), int(hi), fp) for lo, hi, fp in groups]
        self.method = 'projection'
        self.normal = self.tangent = None
        self.kind = 'mixed'
        self.interpolation = ('kaiser' if any(fp is not None and fp.interpolation == 'kaiser'
                                               for _, _, fp in self.groups) else 'hat')

    def __eq__(self, other):
        return isinstance(other, FootprintGroups) and self.groups == other.groups

    def __repr__(self):
        return f"FootprintGroups({self.groups!r})"


@dataclass
class AcquisitionPhysicalSpace:
    """
    Unified class for multi-component point-sources and point-receivers defined in physical space.
    This class handles arbitrary combinations of electromagnetic components 
    (Ex, Ey, Ez, Hx, Hy, Hz) at the specified locations.
    
    locations.shape is [num_points, 3] (x, y, z in meters)
    waveforms is a dictionary mapping components to their [nt, num_points] tensors.
    """
    # Physical coordinates (x, y, z) in meters. Shape: [num_points, 3]
    locations: Union[np.ndarray, list]
    
    # Time-series data dictionary. 
    # Keys: 'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'
    # Values: np.ndarray of shape [nt, num_points]
    waveforms: dict = field(default_factory=dict)
    
    # Origin
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
    # Time step in seconds
    dt: float = field(default=False)
    # Number of time steps
    nt: int = field(default=False)
    # Origin of the time series (e.g., t=0 at the first sample)
    t0: float = field(default=0.0)
    # Storage precision of the WAVEFORMS. None (default) = "follow the engine": the array keeps
    # the precision the caller supplied (float64 stays float64) and the engine narrows it, if at
    # all, at injection. An explicit dtype forces narrower storage -- a memory trade for a large
    # survey. It may never be WIDER than the engine that consumes it; that is checked at
    # injection time (devito_utils.resolve_storage_dtype), because an Acquisition is built
    # before any engine exists and cannot know what it will be fed to.
    #
    # WHY THIS IS NO LONGER float32 (2026-08-25). Every waveform used to be truncated to
    # float32 here, on the argument that "amplitudes do not need the extra precision, positions
    # do". Positions did need it and still get it -- but amplitudes need it too, for a reason
    # unrelated to how well a wavelet is known: TRUNCATION IS NOT LINEAR. R(2x) = 2R(x) exactly,
    # while R(x+y) != R(x) + R(y). A solver whose input path truncates is therefore not an
    # additive operator, and everything that combines several of its runs -- Born modelling, a
    # Jacobian, an optimiser step -- inherits a ~1e-8 floor with no visible cause. Measured on
    # the time-domain acoustic Jacobian: additivity 5.4e-8 and L/L^T 1.5e-10 with fp32
    # waveforms; 2.9e-15 and 3.3e-17 with fp64. No dot-product gate could have caught it: it
    # runs the operator once per side, so a shared truncation cancels out of the ratio (see
    # verification.assert_additive, added the same day).
    dtype: Optional[np.dtype] = field(default=None)

    # ---- SELF-DESCRIBING GEOMETRY (2026-07-30) ----
    # The acquisition carries its own type, so a survey saved to disk is COMPLETE -- no
    # side-channel flags at the solver call (the old fwd(line_sources=..., line_axis=...,
    # gaussian_sigma=...) trio collapsed into these fields). Shared by sources AND receivers
    # (a 2.5D line RECEIVER row is as real as a line source).
    geometry: str = 'point'        # 'point' | 'line' ('line' = invariant along line_axis; 2.5D)
    line_axis: str = 'y'           # the invariant axis when geometry='line'
    # Gaussian FOOTPRINT, ORTHOGONAL to geometry: None = off (point stations); a per-axis
    # (sx, sy, sz) triple, or a scalar sigma in metres -- on the lattice axes of a survey-like
    # station set, on every active axis for a single/scattered station set, on the transverse
    # axes of a line source (devito_utils.footprint_sizes). Since
    # O107 this is the alias footprint=Footprint('gaussian', sigma): the PROJECTION footprint,
    # default interpolation 'kaiser' (it used to select the whole-grid dense Gaussian, which is
    # now Footprint(method='dense') -- an explicit, single-wavelet choice).
    # There is NO string form (O116): 'auto' used to be accepted here and failed only at save() or
    # at the first propagation; it is refused at construction, pointing to auto_gaussian_sigma.
    gaussian_sigma: object = None
    # Generalised footprint (O107): a Footprint (kernel x interpolation, see that class).
    # gaussian_sigma=sigma is kept as the alias Footprint('gaussian', sigma) -- give one or the
    # other, not both. Honoured on sources AND, since O107, on extraction entries (a finite
    # receiver aperture: the same operator read transposed).
    footprint: object = None
    # ---- INJECTION MODE (2026-07-30, injection channels only) ----
    # How the entry's samples enter the marching field when used as a sparse_injections entry:
    #   None   (default) -> the sparse family default, 'add'.
    #   'add'  soft source: the waveform ADDS into the field each step (a wave-equation source
    #          term) -- the standard and only implemented mode today.
    #   'set'  hard source: the waveform OVERWRITES the field value at the points each step
    #          (FDTD "hard source"; a point Dirichlet constraint). NOT implemented yet --
    #          engines reject it loudly.
    # An EXTRACTION entry (sparse_extractions) never modifies the field, so mode must stay
    # None there -- a set value dies loudly at the channel guard.
    mode: Optional[str] = None

    # ---- RECEIVER SUGAR (2026-08-15, R2-M9a) ----
    # Extraction entries used to require the zero-array ceremony
    # ``waveforms={"Ey": np.zeros((nt, n))}``. Passing ``components=("Ey",)``
    # instead builds those zeros internally (``nt`` and ``dt`` must be given,
    # e.g. ``nt=grid.nt, dt=grid.dt``). Purely additive: the resulting object
    # is byte-identical to the explicit-zeros construction, so every engine
    # path is untouched. Components already present in ``waveforms`` win.
    components: Optional[tuple] = None
    #: INTERNAL -- set only by devito_utils.merge_sparse_entries, never by users: for a merged
    #: table, {component: merged column indices of the entries that carry it} (O133); carried
    #: through the engines' per-family rebuilds by devito_utils._rebuild_acquisition.
    _component_columns: Optional[dict] = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        # -1. Expand the receiver sugar BEFORE waveform validation: each listed
        # component becomes a ``None`` waveform entry, which the existing
        # None-handling below turns into zeros (and which demands nt/dt with a
        # clear error).
        if self.components is not None:
            for comp in self.components:
                self.waveforms.setdefault(comp, None)
        # 0. Validate the self-describing geometry fields.
        if self.geometry not in ('point', 'line'):
            raise ValueError(f"geometry must be 'point' or 'line', got {self.geometry!r}.")
        if self.line_axis not in ('x', 'y', 'z'):
            raise ValueError(f"line_axis must be 'x'|'y'|'z', got {self.line_axis!r}.")
        if self.mode not in (None, 'add', 'set'):
            raise ValueError(f"mode must be None, 'add' or 'set', got {self.mode!r}.")
        if isinstance(self.gaussian_sigma, (str, bytes, np.str_)):
            raise ValueError(_gaussian_sigma_string_refusal(self.gaussian_sigma))
        if self.footprint is not None:
            if not isinstance(self.footprint, (Footprint, FootprintGroups)):
                raise TypeError(f"footprint must be a Footprint, got {type(self.footprint).__name__}.")
            if self.gaussian_sigma is not None:
                raise ValueError("give gaussian_sigma= or footprint=, not both (gaussian_sigma is the "
                                 "alias Footprint('gaussian', sigma)).")
        # 1. Validate locations.
        # float64, NOT float32: these are GEOMETRY, and a source that should sit exactly on a grid
        # node must land there. In float32 a padded coordinate like 2.1 m is stored as 2.0999999,
        # i.e. 1.9e-6 of a cell off the node, which leaks ~2e-6 of the peak into a spurious
        # mirror-asymmetry of the wavefield (measured 2026-07-12 by the telegrapher symmetry QC;
        # the axis-swap symmetry stayed at round-off, which is the signature of an off-centre
        # source rather than an anisotropic scheme). Waveforms stay float32 -- amplitudes do not
        # need the extra precision, positions do.
        # coordinate_dtype records the format the coordinates ARRIVED in (float32 coordinates are known
        # only to ~1e-7 of their size, which the station-tolerance rule must know; GRID_ORIGIN_ABSOLUTE r2).
        _arrived = np.asarray(self.locations).dtype
        self.coordinate_dtype = _arrived if np.issubdtype(_arrived, np.floating) else np.dtype(np.float64)
        self.locations = np.asarray(self.locations, dtype=np.float64)
        if self.locations.ndim != 2 or self.locations.shape[1] != 3:
            raise ValueError(f"locations must have shape [num_points, 3], but got {self.locations.shape}.")
        
        num_points = self.locations.shape[0]
        if isinstance(self.footprint, Footprint):
            k = self.footprint.per_element_length()
            if k is not None and k != num_points:
                raise ValueError(f"footprint orientation array has {k} entries but the entry has {num_points} "
                                 f"stations (one orientation per element, or a scalar for all).")

        # 2. Validate waveforms dictionary
        if not isinstance(self.waveforms, dict):
            raise TypeError("waveforms must be a dictionary mapping component strings to arrays.")

        for comp, wave in self.waveforms.items():
            if wave is None:
                # Initialize zeros if None is passed (useful for receivers)
                if self.nt is False or self.dt is False:
                    raise ValueError(f"nt and dt must be specified to initialize zero waveforms for '{comp}'.")
                self.waveforms[comp] = np.zeros((int(self.nt), num_points),
                                                dtype=(self.dtype or np.float64))
                mpi_print(f"Waveform '{comp}' initialized to zeros with shape {self.waveforms[comp].shape}.")
            elif isinstance(wave, SharedWaveform):
                # O106: one wavelet shared by every point. Same dtype rule as an array (below);
                # the point count is bound here so .shape answers (nt, num_points).
                _w = wave.astype(np.dtype(self.dtype), copy=False) if self.dtype is not None else wave
                if _w.num_points is None:
                    _w.num_points = num_points
                elif int(_w.num_points) != num_points:
                    raise ValueError(f"Waveform '{comp}': SharedWaveform has {_w.num_points} amplitudes but "
                                     f"there are num_points={num_points} locations.")
                self.waveforms[comp] = _w
                if self.nt is False:
                    self.nt = _w.nt
                elif int(self.nt) != _w.nt:
                    raise ValueError(f"Waveform '{comp}' nt={_w.nt} does not match class nt={self.nt}.")
            else:
                # Convert and validate existing data. dtype=None keeps the caller's precision
                # (integers and anything narrower than float32 are promoted to float64, so the
                # arithmetic downstream is well defined); an explicit dtype casts.
                _w = np.asarray(wave)
                if self.dtype is not None:
                    _w = _w.astype(np.dtype(self.dtype), copy=False)
                elif _w.dtype.kind != 'f' or _w.dtype.itemsize < 4:
                    _w = _w.astype(np.float64)
                self.waveforms[comp] = _w
                
                wave_shape = self.waveforms[comp].shape
                if self.waveforms[comp].ndim != 2 or wave_shape[1] != num_points:
                    raise ValueError(f"Waveform '{comp}' must have shape [nt, num_points={num_points}]. Got {wave_shape}.")
                
                # Auto-set nt if not provided
                if self.nt is False:
                    self.nt = int(wave_shape[0])
                elif self.nt != wave_shape[0]:
                    raise ValueError(f"Waveform '{comp}' nt={wave_shape[0]} does not match class nt={self.nt}.")

    def station_coordinates(self) -> np.ndarray:
        """The physical (x, y, z) of every station, ``[n_station, 3]`` float64.

        Here the stations ARE ``locations`` -- the method exists so that both
        acquisition containers answer the same question through the same name, and a
        consumer (``migrations.kirchhoff``, a ``TraveltimeTables`` caller) never has
        to branch on the container type to get coordinates."""
        return np.asarray(self.locations, dtype=np.float64)

    def save(self, filename: str, overwrite: bool = False):
        """Save the MultiComponent Acquisition as a NumPy archive."""
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename):
            warnings.warn(f"Overwriting existing file '{filename}'.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        components = sorted(self.waveforms.keys())
        save_dict = {
            'locations': self.locations,
            'origin': np.asarray(self.origin, dtype=np.float64),
            'dt': np.float64(np.nan if self.dt is False else float(self.dt)),
            'nt': np.int64(-1 if self.nt is False else int(self.nt)),
            't0': np.float64(self.t0),
            'components': np.asarray(components, dtype='U8'),
            'geometry': np.asarray(self.geometry),
            'line_axis': np.asarray(self.line_axis),
            'gaussian_sigma': (np.asarray(np.nan) if self.gaussian_sigma is None
                               else np.asarray(self.gaussian_sigma, dtype=np.float64)),
            'mode': np.asarray(self.mode if self.mode is not None else ''),
        }
        if self.footprint is not None:                            # O107
            fp = self.footprint
            save_dict.update({
                'footprint_kind': np.asarray(fp.kind),
                'footprint_size': np.asarray(fp.size, dtype=np.float64),
                'footprint_interpolation': np.asarray(fp.interpolation),
                'footprint_method': np.asarray(fp.method),
                'footprint_radius': np.int64(-1 if fp.radius is None else int(fp.radius)),
                'footprint_kaiser_half_width': np.int64(fp.kaiser_half_width),
                'footprint_normal': np.asarray(np.nan if fp.normal is None else fp.normal, dtype=np.float64),
                'footprint_tangent': np.asarray(np.nan if fp.tangent is None else fp.tangent, dtype=np.float64),
                **{f'footprint_{nm}': np.asarray(np.nan if getattr(fp, nm) is None else getattr(fp, nm),
                                                 dtype=np.float64)
                   for nm in ('tilt_deg', 'azimuth_deg', 'roll_deg')},
            })
        for comp in components:
            # No dtype= here: the array keeps whatever precision the container holds.
            # Forcing float32 on the way to disk would re-introduce, at save/load, exactly the
            # non-additive truncation that __post_init__ stopped doing at construction -- and
            # it would do it silently, to a survey the caller believes is fp64. .npz records
            # the dtype, so load() restores it; a file written before 2026-08-25 genuinely
            # holds float32 and correctly comes back as float32.
            if isinstance(self.waveforms[comp], SharedWaveform):
                # O106: two keys instead of the (nt, num_points) array; load() recognises the pair.
                sw = self.waveforms[comp]
                save_dict[f'waveform_{comp}__shared_wavelet'] = np.asarray(sw.wavelet)
                save_dict[f'waveform_{comp}__shared_amplitudes'] = sw.amplitude_array()
            else:
                save_dict[f'waveform_{comp}'] = np.asarray(self.waveforms[comp])

        with open(filename, 'wb') as f:
            np.savez(f, **save_dict)

        mpi_print(f"MultiComponent Acquisition saved to {filename}")

    def save_JSON(self, filename: str, overwrite: bool = False) -> dict:
        """Save metadata (locations and dict of waveform shapes) to JSON."""
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename):
            warnings.warn(f"Overwriting existing file '{filename}'.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        waveforms_shapes = {comp: list(wave.shape) for comp, wave in self.waveforms.items()}

        data_dict = {
            'locations': self.locations.tolist(),
            'waveforms_shapes': waveforms_shapes,
            'origin': self.origin,
            'dt': self.dt,
            'nt': self.nt,
            't0': self.t0,
            'geometry': self.geometry,
            'line_axis': self.line_axis,
            'gaussian_sigma': self.gaussian_sigma,
            'mode': self.mode,
        }

        with open(filename, 'w') as f:
            json.dump(data_dict, f, indent=4)
        
        mpi_print(f"MultiComponent Acquisition metadata saved to JSON file {filename}")
        return data_dict

    @classmethod
    def load(cls, filename: str, device: Optional[Union[str, object]] = None):
        """Load the MultiComponent Acquisition from disk."""
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        if device not in (None, 'cpu'):
            warnings.warn(
                "AcquisitionPhysicalSpace.load ignores 'device' because data are NumPy arrays.",
                stacklevel=2
            )

        try:
            with np.load(filename, allow_pickle=False) as data:
                if 'locations' not in data.files or 'components' not in data.files:
                    raise ValueError("Missing required keys for AcquisitionPhysicalSpace in NumPy archive.")

                components = [str(c) for c in data['components'].tolist()]
                waveforms = {}
                for comp in components:
                    key = f'waveform_{comp}'
                    if key in data.files:
                        waveforms[comp] = np.asarray(data[key])   # dtype as stored; see save()
                    elif f'{key}__shared_wavelet' in data.files:   # O106 pair, see save()
                        waveforms[comp] = SharedWaveform(np.asarray(data[f'{key}__shared_wavelet']),
                                                         np.asarray(data[f'{key}__shared_amplitudes']))
                    else:
                        raise ValueError(f"Missing waveform array '{key}' in file.")

                dt_raw = float(np.asarray(data['dt']).item()) if 'dt' in data.files else np.nan
                nt_raw = int(np.asarray(data['nt']).item()) if 'nt' in data.files else -1

                gs = None
                if 'gaussian_sigma' in data.files:
                    _raw = np.asarray(data['gaussian_sigma'])
                    if _raw.dtype.kind in 'USO':             # an archive written with a string (O116)
                        raise _ArchiveRefused(f"{filename}: " + _gaussian_sigma_string_refusal(_raw.item()))
                    _gs = np.asarray(_raw, dtype=np.float64)
                    if _gs.ndim == 0:
                        gs = None if np.isnan(float(_gs)) else float(_gs)
                    else:
                        gs = [float(v) for v in _gs.tolist()]
                return cls(
                    locations=np.asarray(data['locations'], dtype=np.float64),   # fp64: see __post_init__
                    waveforms=waveforms,
                    origin=tuple(float(v) for v in data.get('origin', np.asarray((0.0, 0.0, 0.0))).tolist()),
                    dt=(False if np.isnan(dt_raw) else dt_raw),
                    nt=(False if nt_raw < 0 else nt_raw),
                    t0=float(np.asarray(data.get('t0', np.float64(0.0))).item()),
                    geometry=(str(np.asarray(data['geometry']).item()) if 'geometry' in data.files else 'point'),
                    line_axis=(str(np.asarray(data['line_axis']).item()) if 'line_axis' in data.files else 'y'),
                    mode=((str(np.asarray(data['mode']).item()) or None) if 'mode' in data.files else None),
                    gaussian_sigma=gs,
                    footprint=_load_footprint(data),
                )
        except _ArchiveRefused:
            raise
        except Exception as npz_exc:
            # Backward-compatible fallback for legacy pickled .pt files. If the file is not a
            # legacy pickle either, report the ORIGINAL npz failure -- the pickle error that
            # would otherwise surface says nothing about what is actually wrong with the file.
            try:
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
            except Exception as pickle_exc:
                raise OSError(
                    f"Cannot read '{filename}' as .npz ({npz_exc!r}) nor as a legacy pickle "
                    f"({pickle_exc!r})."
                ) from npz_exc

            def _to_numpy(x, dtype=None):
                if hasattr(x, 'detach'):
                    arr = x.detach().cpu().numpy()
                else:
                    arr = np.asarray(x)
                if dtype is not None:
                    arr = arr.astype(dtype, copy=False)
                return arr

            waveforms_raw = data.get('waveforms', {})
            waveforms = {comp: _to_numpy(wave, dtype=np.float32) for comp, wave in waveforms_raw.items()}

            warnings.warn(
                (
                    "Loaded a legacy serialized Acquisition_MultiComponent file and converted to NumPy arrays. "
                    "Consider re-saving with AcquisitionPhysicalSpace.save to migrate format."
                ),
                stacklevel=2
            )

            return cls(
                locations=_to_numpy(data['locations'], dtype=np.float64),   # geometry: see __post_init__
                waveforms=waveforms,
                origin=tuple(float(v) for v in data.get('origin', (0.0, 0.0, 0.0))),
                dt=data.get('dt', False),
                nt=data.get('nt', False),
                t0=float(data.get('t0', 0.0)),
            )
    
    def pad_pml(self, pml_params: "PMLParams", spacing: Tuple[float, float, float]):
        """Adjusts physical locations to account for PML padding."""
        width = pml_params.width
        faces = pml_params.faces
        dx, dy, dz = spacing

        if not isinstance(width, int) or width < 0:
            raise ValueError(f"PML width must be a non-negative integer. Got: {width}")

        mpi_print(f"Adjusting MultiComponent locations for PML width={width} on faces={faces}...")
        
        adjusted_locations = self.locations.copy()

        if 'x-' in faces: adjusted_locations[:, 0] += width * dx
        if 'y-' in faces: adjusted_locations[:, 1] += width * dy
        if 'z-' in faces: adjusted_locations[:, 2] += width * dz

        self.locations = adjusted_locations
        
        # GRID_ORIGIN_ABSOLUTE: ``origin`` names the origin of the grid these stations belong to,
        # so it follows Grid.pad_pml (moves back by width * spacing on a padded '-' face; the sign
        # was + before 2026-10-21). The LOCATIONS above move forward: they are now measured from
        # the padded grid's first node (the placement frame), not absolute positions.
        new_origin_x = self.origin[0] - (width * dx) if 'x-' in faces else self.origin[0]
        new_origin_y = self.origin[1] - (width * dy) if 'y-' in faces else self.origin[1]
        new_origin_z = self.origin[2] - (width * dz) if 'z-' in faces else self.origin[2]
        self.origin = (new_origin_x, new_origin_y, new_origin_z)
        
        mpi_print(f"MultiComponent origin adjusted for PML padding. New origin: {self.origin}")

    def unpad_pml(self, pml_params: "PMLParams", spacing: Tuple[float, float, float]):
        """Adjusts physical locations to account for the removal of PML padding."""
        width = pml_params.width
        faces = pml_params.faces
        dx, dy, dz = spacing

        if not isinstance(width, int) or width < 0:
            raise ValueError(f"PML width must be a non-negative integer. Got: {width}")

        mpi_print(f"Adjusting MultiComponent locations for removal of PML width={width} on faces={faces}...")
        
        adjusted_locations = self.locations.copy()

        if 'x-' in faces: adjusted_locations[:, 0] -= width * dx
        if 'y-' in faces: adjusted_locations[:, 1] -= width * dy
        if 'z-' in faces: adjusted_locations[:, 2] -= width * dz

        self.locations = adjusted_locations
        
        # GRID_ORIGIN_ABSOLUTE: undo pad_pml's backward move of ``origin`` (sign was - before 2026-10-21).
        new_origin_x = self.origin[0] + (width * dx) if 'x-' in faces else self.origin[0]
        new_origin_y = self.origin[1] + (width * dy) if 'y-' in faces else self.origin[1]
        new_origin_z = self.origin[2] + (width * dz) if 'z-' in faces else self.origin[2]
        self.origin = (new_origin_x, new_origin_y, new_origin_z)
        
        mpi_print(f"MultiComponent origin adjusted for PML unpadding. New origin: {self.origin}")

    def purge_waveforms(self):
        """Sets all waveform arrays in the dictionary to zeros."""
        for comp in self.waveforms.keys():
            self.waveforms[comp] = np.zeros_like(self.waveforms[comp])
        mpi_print("All MultiComponent waveforms have been purged (set to zeros).")

    def to_GridSpace(
        self,
        grid: Grid,
        elevation_interpolate_method: str = 'linear',
        waveform_inpterpolate_method: str = 'linear',
    ) -> "AcquisitionGridSpace":
        """
        Converts this AcquisitionPhysicalSpace to an AcquisitionGridSpace
        by interpolating the waveforms onto the specified regular grid. Eventually, data will be [nx, ny, nt] for each component.

        Parameters
        ----------
        grid : Grid
            The target regular grid onto which the physical space data will be interpolated.
        elevation_interpolate_method : str, optional
            Interpolation method used for elevation interpolation. Supported values are
            'linear', 'nearest', and 'cubic'. Default is 'linear'.
        waveform_inpterpolate_method : str, optional
            Interpolation method used for waveform interpolation. Supported values are
            'linear', 'nearest', and 'cubic'. Default is 'linear'.

        Returns
        -------
        AcquisitionGridSpace
            A new instance of AcquisitionGridSpace with waveforms resampled onto the grid.
        
        Raises
        ------
        ValueError
            If the interpolation fails due to incompatible shapes or missing data.
        """
        if not isinstance(grid, Grid):
            raise TypeError("grid must be an instance of Grid.")

        if self.locations.shape[0] == 0:
            raise ValueError("Cannot convert to grid space: no physical locations are available.")

        if not self.waveforms:
            raise ValueError("Cannot convert to grid space: waveforms dictionary is empty.")

        nx, ny = int(grid.shape[0]), int(grid.shape[1])
        dx, dy = float(grid.spacing[0]), float(grid.spacing[1])
        if nx <= 0 or ny <= 0:
            raise ValueError(f"Target grid dimensions must be positive. Got nx={nx}, ny={ny}.")
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"Target grid spacing must be positive. Got dx={dx}, dy={dy}.")

        valid_methods = {'linear', 'nearest', 'cubic'}
        if elevation_interpolate_method not in valid_methods:
            raise ValueError(
                f"Unsupported elevation_interpolate_method '{elevation_interpolate_method}'. "
                f"Must be one of {sorted(valid_methods)}."
            )
        if waveform_inpterpolate_method not in valid_methods:
            raise ValueError(
                f"Unsupported waveform_inpterpolate_method '{waveform_inpterpolate_method}'. "
                f"Must be one of {sorted(valid_methods)}."
            )

        num_points = self.locations.shape[0]
        points_xy = self.locations[:, :2].astype(np.float64)

        x_coords = grid.origin[0] + np.arange(nx, dtype=np.float64) * dx
        y_coords = grid.origin[1] + np.arange(ny, dtype=np.float64) * dy
        xg, yg = np.meshgrid(x_coords, y_coords, indexing='ij')

        # Build elevation map from z coordinates in physical points.
        z_values = self.locations[:, 2].astype(np.float64)
        try:
            elevation = griddata(
                points_xy,
                z_values,
                (xg, yg),
                method=elevation_interpolate_method,
            )
        except Exception:
            # A qhull failure (collinear/duplicate points) is expected for degenerate 2D
            # geometries; the 'nearest' fallback below handles it.
            elevation = None

        if elevation_interpolate_method != 'nearest' and (elevation is None or np.isnan(elevation).any()):
            nearest_elevation = griddata(points_xy, z_values, (xg, yg), method='nearest')
            if elevation is None:
                elevation = nearest_elevation
            else:
                nan_mask = np.isnan(elevation)
                elevation[nan_mask] = nearest_elevation[nan_mask]

        new_waveforms = {}
        for comp, wave in self.waveforms.items():
            wave_arr = np.asarray(wave, dtype=np.float32)
            if wave_arr.ndim != 2 or wave_arr.shape[1] != num_points:
                raise ValueError(
                    f"Waveform '{comp}' must have shape [nt, num_points={num_points}]. Got {wave_arr.shape}."
                )

            nt_comp = int(wave_arr.shape[0])
            grid_wave = np.empty((nx, ny, nt_comp), dtype=np.float32)

            for it in range(nt_comp):
                values_t = wave_arr[it].astype(np.float64)
                try:
                    interp_t = griddata(
                        points_xy,
                        values_t,
                        (xg, yg),
                        method=waveform_inpterpolate_method,
                    )
                except Exception:
                    # Same qhull-degeneracy fallback as for the elevations above.
                    interp_t = None

                if waveform_inpterpolate_method != 'nearest' and (interp_t is None or np.isnan(interp_t).any()):
                    nearest_t = griddata(points_xy, values_t, (xg, yg), method='nearest')
                    if interp_t is None:
                        interp_t = nearest_t
                    else:
                        nan_mask = np.isnan(interp_t)
                        interp_t[nan_mask] = nearest_t[nan_mask]

                grid_wave[:, :, it] = interp_t.astype(np.float32)

            new_waveforms[comp] = grid_wave

        return AcquisitionGridSpace(
            shape=(nx, ny),
            spacing=(dx, dy),
            elevation=elevation.astype(np.float64),      # geometry (a z coordinate): fp64
            waveforms=new_waveforms,
            origin=tuple(float(v) for v in grid.origin),
            dt=self.dt,
            nt=self.nt,
            t0=self.t0,
        )


@dataclass
class AcquisitionGridSpace:
    """
    Unified class for multi-component data structured on a regular 2D spatial grid over time.
    This class handles arbitrary combinations of electromagnetic components 
    (Ex, Ey, Ez, Hx, Hy, Hz) organized in a [nx, ny, nt] shape.
    """
    # Grid dimensions (nx, ny)
    shape: Tuple[int, int]

    # Spatial step size (dx, dy) in meters
    spacing: Tuple[float, float]
    
    # Elevation map of the receivers (z-coordinates in meters).
    # Shape: [nx, ny]. If None, assumes a flat surface at origin's z-coordinate.
    elevation: Optional[np.ndarray] = None
    
    # Spatio-temporal data dictionary. 
    # Keys: 'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'
    # Values: np.ndarray of shape [nx, ny, nt]
    waveforms: dict = field(default_factory=dict)
    
    # Origin of the grid (x, y, z) in meters. 
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
    
    # Time step in seconds
    dt: float = field(default=False)
    # Number of time steps
    nt: int = field(default=False)
    # Origin of the time series (e.g., t=0 at the first sample)
    t0: float = field(default=0.0)
    # Storage precision of the WAVEFORMS -- identical contract to
    # AcquisitionPhysicalSpace.dtype; see the long note there for WHY this is no longer
    # float32 (truncation is not additive, so a truncating input path makes the solver a
    # non-additive operator). The two containers are near-twins and MUST carry the same
    # field: this one was missed on 2026-08-25 and every construction of it raised
    # AttributeError, which `tests/GeoHawk/simulations` cannot see because nothing in
    # it builds a gridded acquisition -- only Kirchhoff, static correction and the station
    # coordinates tests do.
    dtype: Optional[np.dtype] = field(default=None)

    def __post_init__(self):
        if len(self.shape) != 2:
            raise ValueError(f"shape must be a tuple of length 2 as (nx, ny). Got {self.shape}")
        if len(self.spacing) != 2:
            raise ValueError(f"spacing must be a tuple of length 2 as (dx, dy). Got {self.spacing}")

        nx, ny = int(self.shape[0]), int(self.shape[1])
        dx, dy = float(self.spacing[0]), float(self.spacing[1])

        self.shape = (nx, ny)
        self.spacing = (dx, dy)

        # 1. Validate Grid Parameters
        if nx <= 0 or ny <= 0:
            raise ValueError(f"Grid dimensions must be positive integers. Got nx={nx}, ny={ny}")
        if dx <= 0.0 or dy <= 0.0:
            raise ValueError(f"Grid spacing must be positive. Got dx={dx}, dy={dy}")
            
        # 2. Validate Elevation
        if self.elevation is not None:
            self.elevation = np.asarray(self.elevation, dtype=np.float64)   # geometry: fp64
            if self.elevation.shape != (nx, ny):
                raise ValueError(f"Elevation must have shape [{nx}, {ny}], but got {self.elevation.shape}.")

        # 3. Validate Waveforms
        if not isinstance(self.waveforms, dict):
            raise TypeError("waveforms must be a dictionary mapping component strings to arrays.")

        for comp, wave in self.waveforms.items():
            if wave is None:
                # Initialize zeros if None is passed (useful for receivers)
                if self.nt is False or self.dt is False:
                    raise ValueError(f"nt and dt must be specified to initialize zero waveforms for '{comp}'.")
                self.waveforms[comp] = np.zeros((nx, ny, int(self.nt)),
                                                dtype=(self.dtype or np.float64))
                mpi_print(f"Waveform '{comp}' initialized to zeros with shape {self.waveforms[comp].shape}.")
            else:
                # Convert and validate existing data. dtype=None keeps the caller's precision
                # (integers and anything narrower than float32 are promoted to float64, so the
                # arithmetic downstream is well defined); an explicit dtype casts.
                _w = np.asarray(wave)
                if self.dtype is not None:
                    _w = _w.astype(np.dtype(self.dtype), copy=False)
                elif _w.dtype.kind != 'f' or _w.dtype.itemsize < 4:
                    _w = _w.astype(np.float64)
                self.waveforms[comp] = _w
                
                wave_shape = self.waveforms[comp].shape
                if self.waveforms[comp].ndim != 3 or wave_shape[0] != nx or wave_shape[1] != ny:
                    raise ValueError(
                        f"Waveform '{comp}' must have shape [nx={nx}, ny={ny}, nt]. "
                        f"Got {wave_shape}."
                    )
                
                # Auto-set nt if not provided
                if self.nt is False:
                    self.nt = int(wave_shape[2])
                elif self.nt != wave_shape[2]:
                    raise ValueError(f"Waveform '{comp}' nt={wave_shape[2]} does not match class nt={self.nt}.")

    def station_coordinates(self) -> np.ndarray:
        """The physical (x, y, z) of every station, ``[nx*ny, 3]`` float64, in the
        C-order the gridded ``waveforms[comp].reshape(nx*ny, nt)`` follows.

        THE definition of this container's station geometry: ``x/y = origin + index *
        spacing`` and ``z = elevation`` (or ``origin[2]`` on a flat survey). Consumers
        that need explicit coordinates -- ``migrations.kirchhoff`` internally, or a
        caller building a ``TraveltimeTables`` -- must call this rather than rebuild
        the convention, so a change here can never leave a caller silently misaligned.
        Geometry is float64 by contract (see the acquisition fp32 bug of 2026-07-12).
        """
        nx, ny = self.shape
        x = self.origin[0] + np.arange(nx, dtype=np.float64) * float(self.spacing[0])
        y = self.origin[1] + np.arange(ny, dtype=np.float64) * float(self.spacing[1])
        X, Y = np.meshgrid(x, y, indexing="ij")
        if self.elevation is not None:
            Z = np.asarray(self.elevation, dtype=np.float64)
        else:
            Z = np.full((nx, ny), float(self.origin[2]), dtype=np.float64)
        return np.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], axis=1)

    def save(self, filename: str, overwrite: bool = False):
        """Save the Gridded Acquisition as a NumPy archive."""
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename):
            warnings.warn(f"Overwriting existing file '{filename}'.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        components = sorted(self.waveforms.keys())
        save_dict = {
            'shape': np.asarray(self.shape, dtype=np.int64),
            'spacing': np.asarray(self.spacing, dtype=np.float64),
            'origin': np.asarray(self.origin, dtype=np.float64),
            'dt': np.float64(np.nan if self.dt is False else float(self.dt)),
            'nt': np.int64(-1 if self.nt is False else int(self.nt)),
            't0': np.float64(self.t0),
            'components': np.asarray(components, dtype='U8'),
            # NOTE (audit 2026-08-13, S2#11): geometry/line_axis/gaussian_sigma/mode belong to
            # the PHYSICAL-space acquisition only; this class has no such fields, and writing
            # them here made save() raise AttributeError on every call -- unnoticed because
            # there was no roundtrip test. load() never read them either.
        }
        
        if self.elevation is not None:
            save_dict['elevation'] = self.elevation

        for comp in components:
            # No dtype= here: the array keeps whatever precision the container holds.
            # Forcing float32 on the way to disk would re-introduce, at save/load, exactly the
            # non-additive truncation that __post_init__ stopped doing at construction -- and
            # it would do it silently, to a survey the caller believes is fp64. .npz records
            # the dtype, so load() restores it; a file written before 2026-08-25 genuinely
            # holds float32 and correctly comes back as float32.
            save_dict[f'waveform_{comp}'] = np.asarray(self.waveforms[comp])

        with open(filename, 'wb') as f:
            np.savez(f, **save_dict)

        mpi_print(f"Gridded Acquisition saved to {filename}")

    def save_JSON(self, filename: str, overwrite: bool = False) -> dict:
        """Save metadata (grid params and dict of waveform shapes) to JSON."""
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename):
            warnings.warn(f"Overwriting existing file '{filename}'.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        waveforms_shapes = {comp: list(wave.shape) for comp, wave in self.waveforms.items()}

        data_dict = {
            'grid': {'shape': list(self.shape), 'spacing': list(self.spacing)},
            'has_elevation': self.elevation is not None,
            'waveforms_shapes': waveforms_shapes,
            'origin': self.origin,
            'dt': self.dt,
            'nt': self.nt,
            't0': self.t0,
        }

        with open(filename, 'w') as f:
            json.dump(data_dict, f, indent=4)
        
        mpi_print(f"Gridded Acquisition metadata saved to JSON file {filename}")
        return data_dict

    @classmethod
    def load(cls, filename: str):
        """Load the Gridded Acquisition from disk."""
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        with np.load(filename, allow_pickle=False) as data:
            if 'components' not in data.files:
                raise ValueError("Missing required components key in NumPy archive.")

            components = [str(c) for c in data['components'].tolist()]
            waveforms = {}
            for comp in components:
                key = f'waveform_{comp}'
                if key in data.files:
                    waveforms[comp] = np.asarray(data[key])   # dtype as stored; see save()
                else:
                    raise ValueError(f"Missing waveform array '{key}' in file.")

            elevation = np.asarray(data['elevation'], dtype=np.float64) if 'elevation' in data.files else None   # geometry: fp64
            dt_raw = float(np.asarray(data['dt']).item()) if 'dt' in data.files else np.nan
            nt_raw = int(np.asarray(data['nt']).item()) if 'nt' in data.files else -1

            if 'shape' not in data.files:
                raise ValueError("Missing required key 'shape' in NumPy archive.")
            if 'spacing' not in data.files:
                raise ValueError("Missing required key 'spacing' in NumPy archive.")

            shape = tuple(int(v) for v in np.asarray(data['shape']).tolist())
            spacing = tuple(float(v) for v in np.asarray(data['spacing']).tolist())

            return cls(
                shape=shape,
                spacing=spacing,
                elevation=elevation,
                waveforms=waveforms,
                origin=tuple(float(v) for v in data.get('origin', np.asarray((0.0, 0.0, 0.0))).tolist()),
                dt=(False if np.isnan(dt_raw) else dt_raw),
                nt=(False if nt_raw < 0 else nt_raw),
                t0=float(np.asarray(data.get('t0', np.float64(0.0))).item()),
            )
            
    def pad_pml(self, pml_params: "PMLParams"):
        """Adjusts the grid origin to account for PML padding on the domain edges."""
        width = pml_params.width
        faces = pml_params.faces
        dx, dy = self.spacing

        if not isinstance(width, int) or width < 0:
            raise ValueError(f"PML width must be a non-negative integer. Got: {width}")

        # For a grid, padding shifts the absolute position of the origin.
        new_origin_x = self.origin[0] + (width * dx) if 'x-' in faces else self.origin[0]
        new_origin_y = self.origin[1] + (width * dy) if 'y-' in faces else self.origin[1]
        
        # Z-padding usually affects the datum, but depends on your specific physics solver.
        # Assuming standard Cartesian shifting:
        dz = dx # fallback or define dz if your 3D solver has uniform spacing
        new_origin_z = self.origin[2] + (width * dz) if 'z-' in faces else self.origin[2]
        
        self.origin = (new_origin_x, new_origin_y, new_origin_z)
        mpi_print(f"Grid origin adjusted for PML padding. New origin: {self.origin}")

    def unpad_pml(self, pml_params: "PMLParams"):
        """Adjusts the grid origin to account for the removal of PML padding."""
        width = pml_params.width
        faces = pml_params.faces
        dx, dy = self.spacing

        if not isinstance(width, int) or width < 0:
            raise ValueError(f"PML width must be a non-negative integer. Got: {width}")

        new_origin_x = self.origin[0] - (width * dx) if 'x-' in faces else self.origin[0]
        new_origin_y = self.origin[1] - (width * dy) if 'y-' in faces else self.origin[1]
        dz = dx 
        new_origin_z = self.origin[2] - (width * dz) if 'z-' in faces else self.origin[2]
        
        self.origin = (new_origin_x, new_origin_y, new_origin_z)
        mpi_print(f"Grid origin adjusted for PML unpadding. New origin: {self.origin}")

    def purge_waveforms(self):
        """Sets all waveform arrays in the dictionary to zeros."""
        for comp in self.waveforms.keys():
            self.waveforms[comp] = np.zeros_like(self.waveforms[comp])
        mpi_print("All Gridded waveforms have been purged (set to zeros).")

    def time2depth(self, materials) -> "ModelGrid":
        # `materials` is duck-typed: any engine's MaterialGrid (see
        # check_FDTD_stability_condition for why containers cannot import them).
        """Convert gridded data from (nx, ny, nt) to depth grid (nx, ny, nz).

        The conversion is performed trace-by-trace using the local material velocity
        field ``materials.velocity`` (m/s) -- the same single contract the CFL check
        consumes; each material class supplies its own physics (EM computes
        1/sqrt(epsilon*mu), elastic exposes vp, VTI/TTI the angular qP maximum). For
        each (x, y), a local TWTT(z) curve is computed with ``vins2tz`` and used to
        interpolate time traces to depth.

        Elevation handling:
        - If elevation(ix, iy) > z_top, all depth samples above elevation are zero.
        - If elevation(ix, iy) >= z_bottom, the entire output trace is zero.
        """
        from GeoHawk.data_processing.models import vins2tz  # lazy: containers stays numpy/scipy-only
        if not hasattr(materials, 'velocity'):
            raise TypeError(
                "materials must expose `velocity` -- the local wave speed field (m/s); "
                "every engine's MaterialGrid provides it (see "
                "Grid.check_FDTD_stability_condition for the contract and its history).")

        nx_data, ny_data = tuple(int(v) for v in self.shape)
        nx_mat, ny_mat, nz_mat = tuple(int(v) for v in materials.shape)

        if (nx_data, ny_data) != (nx_mat, ny_mat):
            raise ValueError(
                "Incompatible lateral shape between data and materials: "
                f"data.shape={self.shape}, materials.shape[:2]={materials.shape[:2]}"
            )

        dx_data, dy_data = tuple(float(v) for v in self.spacing)
        dx_mat, dy_mat, dz_mat = tuple(float(v) for v in materials.spacing)
        if not np.isclose(dx_data, dx_mat, rtol=1e-6, atol=1e-12) or not np.isclose(
            dy_data, dy_mat, rtol=1e-6, atol=1e-12
        ):
            raise ValueError(
                "Incompatible lateral spacing between data and materials: "
                f"data.spacing={self.spacing}, materials.spacing[:2]={materials.spacing[:2]}"
            )

        x0_data, y0_data, _ = tuple(float(v) for v in self.origin)
        x0_mat, y0_mat, z0_mat = tuple(float(v) for v in materials.origin)
        # Trace (ix, iy) is converted with the velocity column (ix, iy), so the two grids must start
        # at the same place. "The same place" is measured in CELLS: within a millionth of the cell
        # size on each axis. (A relative tolerance on the origin itself -- 1e-6 of the coordinate --
        # would let two grids in UTM metres, x ~ 5e5 m, start half a metre apart and still pass;
        # GRID_ORIGIN_ABSOLUTE r2.)
        if abs(x0_data - x0_mat) > 1e-6 * dx_mat or abs(y0_data - y0_mat) > 1e-6 * dy_mat:
            raise ValueError(
                "Incompatible lateral origins between data and materials: "
                f"data.origin={self.origin}, materials.origin={materials.origin}"
            )

        if self.nt is False or self.dt is False:
            raise ValueError("self.nt and self.dt must be defined for time-to-depth conversion.")

        if float(self.dt) <= 0.0:
            raise ValueError(f"self.dt must be positive for conversion, got dt={self.dt}.")

        # Single contract path (see check_FDTD_stability_condition for the history of the
        # physics-detection branch this replaces). The EM velocity property masks
        # epsilon<=0 / mu<=0 cells to NaN itself, so the finite-and-positive mask below
        # reproduces the old EM branch's invalid_mask semantics bit-for-bit.
        vel_xyz = np.asarray(materials.velocity, dtype=np.float64).copy()
        vel_xyz[~(np.isfinite(vel_xyz) & (vel_xyz > 0.0))] = np.nan

        z_axis = z0_mat + np.arange(nz_mat, dtype=np.float64) * dz_mat
        t_axis = float(self.t0) + np.arange(int(self.nt), dtype=np.float64) * float(self.dt)

        if self.elevation is None:
            elevation = np.full((nx_mat, ny_mat), float(self.origin[2]), dtype=np.float64)
        else:
            elevation = np.asarray(self.elevation, dtype=np.float64)
            if elevation.shape != (nx_mat, ny_mat):
                raise ValueError(
                    "Elevation shape mismatch: "
                    f"expected {(nx_mat, ny_mat)}, got {elevation.shape}"
                )

        depth_waveforms = {}
        for comp, data_comp in self.waveforms.items():
            data_comp = np.asarray(data_comp)
            if data_comp.shape != (nx_mat, ny_mat, int(self.nt)):
                raise ValueError(
                    f"Waveform '{comp}' shape mismatch: expected {(nx_mat, ny_mat, int(self.nt))}, "
                    f"got {data_comp.shape}"
                )

            out_comp = np.zeros((nx_mat, ny_mat, nz_mat), dtype=np.float32)

            for ix in range(nx_mat):
                for iy in range(ny_mat):
                    elev_xy = float(elevation[ix, iy])
                    if elev_xy >= z_axis[-1]:
                        continue

                    v_col = vel_xyz[ix, iy, :]
                    finite_v = np.isfinite(v_col) & (v_col > 0.0)
                    if np.count_nonzero(finite_v) < 2:
                        continue

                    z_valid = z_axis[finite_v]
                    v_valid = v_col[finite_v]
                    twtt_valid, z_valid_out = vins2tz(vins=v_valid, z=z_valid, nlegs=z_valid.size, tnot=0.0)
                    twtt_valid = np.asarray(twtt_valid, dtype=np.float64)
                    z_valid_out = np.asarray(z_valid_out, dtype=np.float64)
                    if twtt_valid.size < 2:
                        continue

                    twtt_of_z = interp1d(
                        z_valid_out,
                        twtt_valid,
                        kind='linear',
                        bounds_error=False,
                        fill_value=np.nan,
                        assume_sorted=True,
                    )

                    twtt_global = twtt_of_z(z_axis)

                    # Use top-of-model as time reference when elevation lies above model top.
                    elev_ref = max(elev_xy, float(z_axis[0]))
                    twtt_elev = float(twtt_of_z(np.asarray([elev_ref]))[0])
                    if not np.isfinite(twtt_elev):
                        continue

                    twtt_relative = twtt_global - twtt_elev
                    valid_depth_mask = (z_axis >= elev_xy) & np.isfinite(twtt_relative) & (twtt_relative >= 0.0)
                    if not np.any(valid_depth_mask):
                        continue

                    trace_interp = interp1d(
                        t_axis,
                        np.asarray(data_comp[ix, iy, :], dtype=np.float64),
                        kind='linear',
                        bounds_error=False,
                        fill_value=0.0,
                        assume_sorted=True,
                    )

                    out_trace = trace_interp(twtt_relative[valid_depth_mask])
                    out_comp[ix, iy, valid_depth_mask] = out_trace.astype(np.float32, copy=False)

            depth_waveforms[comp] = out_comp

        return ModelGrid(
            shape=(nx_mat, ny_mat, nz_mat),
            spacing=(dx_mat, dy_mat, dz_mat),
            data=depth_waveforms,
            origin=(x0_mat, y0_mat, z0_mat),
        )

    def to_physical_space(self) -> "AcquisitionPhysicalSpace":
        """Convert to AcquisitionPhysicalSpace by generating locations from
        the grid and keeping waveforms the same.

        Grid waveforms have shape [nx, ny, nt]; the resulting physical-space waveforms
        will have shape [nt, num_points] where num_points = nx * ny.
        Locations are ordered in C-order (x varies slowest, y varies fastest).
        """
        nx, ny = self.shape
        dx, dy = self.spacing
        # Coordinates are GEOMETRY -> float64 throughout: these become Acquisition.locations, and a
        # receiver that should sit on a node must land on it (see Acquisition.__post_init__).
        x_coords = self.origin[0] + np.arange(nx, dtype=np.float64) * dx
        y_coords = self.origin[1] + np.arange(ny, dtype=np.float64) * dy

        xg, yg = np.meshgrid(x_coords, y_coords, indexing='ij')  # [nx, ny]

        if self.elevation is not None:
            zg = self.elevation.astype(np.float64)               # [nx, ny]
        else:
            # Assume flat surface at origin's z-coordinate and WARNING
            mpi_print("WARNING: Elevation not provided. Assuming flat surface at origin's z-coordinate.")
            zg = np.full((nx, ny), self.origin[2], dtype=np.float64)

        # Stack to [nx*ny, 3]
        locations = np.stack(
            [xg.ravel(), yg.ravel(), zg.ravel()], axis=-1
        ).astype(np.float64)

        # Reshape waveforms from [nx, ny, nt] -> [nt, nx*ny]
        new_waveforms = {}
        for comp, wave in self.waveforms.items():
            new_waveforms[comp] = wave.reshape(-1, wave.shape[2]).T  # [nt, nx*ny]

        return AcquisitionPhysicalSpace(
            locations=locations,
            waveforms=new_waveforms,
            origin=self.origin,
            dt=self.dt,
            nt=self.nt,
            t0=self.t0,
        )


@dataclass
class WavefieldParams:
    """
    Configuration parameters for saving multi-component wavefield snapshots.
    Supports HDF5 (single file, multiple datasets) and Memmap (multiple files).
    """
    # --- Multi-Component Feature ---
    # List of components to record: e.g., ['E','Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz']
    components: list
    
    # --- Standard Parameters ---
    time_snapshot_indexes: np.ndarray # Explicit list of time step indexes to save
    spatial_step_interval: Tuple[int, int, int]
    directory: str = None             # required for storage='disk_stream'; ignored for 'memory'
    base_filename: str = "wavefield"
    save_format: str = 'h5'
    # 'disk_stream' -> stream snapshots to a per-rank memmap on disk (the default; memory-bounded, the
    # only choice under MPI). 'memory' -> accumulate the requested frames in RAM and hand them back on
    # the SimulationResult (small requests only -- one full 716^3 fp32 volume is ~1.5 GB per frame).
    storage: str = 'disk_stream'
    # Storage precision of the SNAPSHOTS. None (default) = follow the engine. It may be
    # NARROWER than the engine (a deliberate memory trade -- snapshots are output, not state,
    # so the march is unaffected) but never WIDER: an fp32 march does not become more accurate
    # by being copied into fp64, and the request would manufacture digits that were never
    # computed. Enforced in devito_utils.resolve_storage_dtype. (Until 2026-08-25 this field
    # was read by nothing and every buffer was allocated at the engine's dtype -- a parameter
    # that exists and does nothing is worse than one that does not exist.)
    dtype: Optional[np.dtype] = None
    # ---- INJECTION MODE (2026-07-30, injection channels only) ----
    # How the entry's frames enter the marching field when used on an INJECTION channel
    # (wavefield_injections now; slice_injections when it lands):
    #   None   (default) -> the family default, 'set'.
    #   'set'  state injection: each saved frame OVERWRITES the field at its recorded step
    #          (exactly the inverse of extraction) -- exploding reflector, initial conditions,
    #          mid-march re-seeding. The only implemented mode today.
    #   'add'  source injection: the frame ADDS into the field (a distributed / Born virtual
    #          source). NOT implemented yet -- engines reject it loudly.
    # An EXTRACTION entry never modifies the field, so mode must stay None there -- a set
    # value dies loudly at the channel guard.
    mode: Optional[str] = None

    def __post_init__(self):
        if self.mode not in (None, 'set', 'add'):
            raise ValueError(f"mode must be None, 'set' or 'add', got {self.mode!r}.")
        # 0. Convert time_snapshot_indexes to a NumPy integer array
        self.time_snapshot_indexes = np.asarray(self.time_snapshot_indexes, dtype=np.int64)
        if self.time_snapshot_indexes.ndim != 1:
            raise ValueError("time_snapshot_indexes must be a 1D array of integers.")
        
        # 1. Validate requested components
        if not isinstance(self.components, list) or len(self.components) == 0:
            raise ValueError("components must be a non-empty list of strings.")
            
        # Remove duplicates just in case
        self.components = list(dict.fromkeys(self.components))

        # 2. Normalize format string
        clean_format = self.save_format.lower().strip().replace('.', '')
        valid_formats = ['h5', 'gh32', 'gh64']
        
        if clean_format not in valid_formats:
            raise ValueError(f"Invalid save_format: '{self.save_format}'. Must be one of: {valid_formats}")

        self.save_format = clean_format

        # 2b. Storage backend
        if self.storage not in ('disk_stream', 'memory'):
            raise ValueError(f"storage must be 'disk_stream' or 'memory', got {self.storage!r}.")
        if self.storage == 'disk_stream' and not self.directory:
            raise ValueError("storage='disk_stream' requires a directory (where the memmaps are "
                             "written); pass storage='memory' to keep the frames in RAM instead.")

        # 3. Enforce precision consistency.
        # dtype=None means "follow the engine" and MUST survive normalisation: np.dtype(None)
        # is float64 in numpy, so normalising unconditionally would silently turn the default
        # into an explicit fp64 request -- which, on an fp32 engine, is exactly the widening
        # that resolve_storage_dtype refuses. The save_format pins still override, because a
        # gh32/gh64 container has a fixed on-disk width and "follow the engine" cannot apply.
        if self.dtype is not None:
            self.dtype = np.dtype(self.dtype)
        if self.save_format == 'gh32' and self.dtype != np.dtype(np.float32):
            if self.dtype is not None:
                mpi_print("Warning: save_format is 'gh32'. Forcing dtype to np.float32.")
            self.dtype = np.dtype(np.float32)
        elif self.save_format == 'gh64' and self.dtype != np.dtype(np.float64):
            if self.dtype is not None:
                mpi_print("Warning: save_format is 'gh64'. Forcing dtype to np.float64.")
            self.dtype = np.dtype(np.float64)

        # 4. Check if the time_snapshot_indexes is sorted (can be either ascending or descending) and unique. If not, raise Error
        # if it is sorted from smallest to largest, print ascending order, otherwise print a descending order warning.
        if self.time_snapshot_indexes.size > 1 and not (
            np.all(self.time_snapshot_indexes[:-1] <= self.time_snapshot_indexes[1:])
            or np.all(self.time_snapshot_indexes[:-1] >= self.time_snapshot_indexes[1:])
        ):
            raise ValueError("time_snapshot_indexes must be sorted in either ascending or descending order.")
        unique_vals, counts = np.unique(self.time_snapshot_indexes, return_counts=True)
        if unique_vals.size != self.time_snapshot_indexes.size:
            duplicates = unique_vals[counts > 1]
            raise ValueError(f"time_snapshot_indexes contains duplicate entries: {duplicates.tolist()}. Each time step index must be unique.")

    @staticmethod
    def auto_stride(grid_shape: Tuple[int, int, int], stride: Union[int, Tuple[int, int, int]] = 2) -> Tuple[int, int, int]:
        """
        Helper to calculate spatial stride, ensuring inactive dimensions (size=1) are not downsampled.
        Accepts either a single integer (applied to all active dimensions) or a tuple specifying 
        the stride for each dimension independently.
        """
        # 1. Normalize stride input to a tuple
        if isinstance(stride, int):
            stride_tuple = (stride, stride, stride)
        else:
            # Validate tuple length
            if len(stride) != len(grid_shape):
                raise ValueError(
                    f"Length of stride tuple ({len(stride)}) must match "
                    f"length of grid_shape ({len(grid_shape)})."
                )
            stride_tuple = stride

        # 2. Apply stride logic: force stride=1 if the dimension size is 1
        return tuple(
            1 if dim_size == 1 else s 
            for dim_size, s in zip(grid_shape, stride_tuple)
        )

    def get_full_paths(self) -> dict:
        """
        Generates the final file paths mapping components to their destination on disk.
        - For HDF5: All components map to the SAME .h5 file.
        - For Memmap: Each component gets a UNIQUE file (e.g., wavefield_Ex.GH32).
        """
        paths = {}
        os.makedirs(self.directory, exist_ok=True)
        
        if self.save_format == 'h5':
            # All components point to the same HDF5 file
            filepath = os.path.join(self.directory, f"{self.base_filename}.h5")
            for comp in self.components:
                paths[comp] = filepath
                
        else:
            # Memmap requires split files for streaming performance
            ext = '.GH32' if self.save_format == 'gh32' else '.GH64'
            for comp in self.components:
                filepath = os.path.join(self.directory, f"{self.base_filename}_{comp}{ext}")
                paths[comp] = filepath
                
        return paths

    def save(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            np.savez(
                f,
                components=np.asarray(self.components, dtype='U8'),
                spatial_step_interval=np.asarray(self.spatial_step_interval, dtype=np.int64),
                directory=np.asarray(self.directory if self.directory is not None else ''),
                base_filename=np.asarray(self.base_filename),
                save_format=np.asarray(self.save_format),
                storage=np.asarray(self.storage),
                dtype=np.asarray('follow_engine' if self.dtype is None else self.dtype.name),
                mode=np.asarray(self.mode if self.mode is not None else ''),
                time_snapshot_indexes=self.time_snapshot_indexes.astype(np.int64, copy=False)
            )
        mpi_print(f"WavefieldParams saved to {filename}")

    def save_JSON(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        data = {
            'components': self.components,
            'spatial_step_interval': self.spatial_step_interval,
            'directory': self.directory,
            'base_filename': self.base_filename,
            'save_format': self.save_format,
            'storage': self.storage,
            'time_snapshot_indexes': self.time_snapshot_indexes.tolist(),
            'dtype': str(self.dtype),
            'mode': self.mode,
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        mpi_print(f"WavefieldParams saved to JSON file {filename}")

    @classmethod
    def load(cls, filename: str):
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        try:
            with np.load(filename, allow_pickle=False) as data:
                if 'components' not in data.files or 'time_snapshot_indexes' not in data.files:
                    raise ValueError("Missing required keys for WavefieldParams in NumPy archive.")

                return cls(
                    components=[str(v) for v in data['components'].tolist()],
                    spatial_step_interval=tuple(int(v) for v in data.get('spatial_step_interval', np.asarray((1, 1, 1))).tolist()),
                    directory=str(np.asarray(data.get('directory', np.asarray(''))).item()),
                    base_filename=str(np.asarray(data.get('base_filename', np.asarray('wavefield'))).item()),
                    save_format=str(np.asarray(data.get('save_format', np.asarray('h5'))).item()),
                    storage=str(np.asarray(data.get('storage', np.asarray('disk_stream'))).item()),
                    dtype=_load_storage_dtype(data.get('dtype')),
                    mode=((str(np.asarray(data['mode']).item()) or None) if 'mode' in data.files else None),
                    time_snapshot_indexes=np.asarray(data['time_snapshot_indexes'], dtype=np.int64),
                )
        except Exception as npz_exc:
            # Backward-compatible fallback for legacy pickled .pt files. If the file is not a
            # legacy pickle either, report the ORIGINAL npz failure -- the pickle error that
            # would otherwise surface says nothing about what is actually wrong with the file.
            try:
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
            except Exception as pickle_exc:
                raise OSError(
                    f"Cannot read '{filename}' as .npz ({npz_exc!r}) nor as a legacy pickle "
                    f"({pickle_exc!r})."
                ) from npz_exc

            def _to_numpy(x, dtype=None):
                if hasattr(x, 'detach'):
                    arr = x.detach().cpu().numpy()
                else:
                    arr = np.asarray(x)
                if dtype is not None:
                    arr = arr.astype(dtype, copy=False)
                return arr

            warnings.warn(
                (
                    "Loaded a legacy serialized WavefieldParams file and converted to NumPy. "
                    "Consider re-saving with WavefieldParams.save to migrate format."
                ),
                stacklevel=2
            )

            dtype_raw = data.get('dtype', np.float32)
            if isinstance(dtype_raw, np.dtype):
                dtype_np = dtype_raw
            elif isinstance(dtype_raw, str):
                dtype_np = np.dtype(dtype_raw)
            else:
                dtype_name = str(dtype_raw).replace('numpy.', '')
                if dtype_name in ('float32', 'float64'):
                    dtype_np = np.dtype(dtype_name)
                else:
                    dtype_np = np.dtype(np.float32)

            return cls(
                components=list(data['components']),
                spatial_step_interval=tuple(int(v) for v in data['spatial_step_interval']),
                directory=str(data['directory']),
                base_filename=data.get('base_filename', 'wavefield'),
                save_format=data.get('save_format', 'h5'),
                dtype=dtype_np,
                time_snapshot_indexes=_to_numpy(data.get('time_snapshot_indexes', np.asarray([], dtype=np.int64)), dtype=np.int64)
            )


@dataclass
class WavefieldSliceParams:
    """
    Configuration parameters for saving 2D multi-component wavefield slices from a 3D simulation.
    """
    # --- Multi-Component Feature ---
    components: list
    
    # --- Slice Parameters ---
    time_snapshot_indexes: np.ndarray
    spatial_slice_indexes: dict # e.g., {'x': [100], 'y': [50], 'z': [20, 40]}
    
    # --- Standard Parameters ---
    spatial_step_interval: Tuple[int, int, int]
    directory: str = None             # required for storage='disk_stream'; ignored for 'memory'
    base_filename: str = "wavefield_slice"
    save_format: str = 'h5'
    # 'disk_stream' (default; per-rank memmap, only choice under MPI) or 'memory' (frames kept in RAM
    # and returned on the SimulationResult -- fine for slices, which are small).
    storage: str = 'disk_stream'
    # Storage precision of the SNAPSHOTS. None (default) = follow the engine. It may be
    # NARROWER than the engine (a deliberate memory trade -- snapshots are output, not state,
    # so the march is unaffected) but never WIDER: an fp32 march does not become more accurate
    # by being copied into fp64, and the request would manufacture digits that were never
    # computed. Enforced in devito_utils.resolve_storage_dtype. (Until 2026-08-25 this field
    # was read by nothing and every buffer was allocated at the engine's dtype -- a parameter
    # that exists and does nothing is worse than one that does not exist.)
    dtype: Optional[np.dtype] = None
    # ---- INJECTION MODE (2026-07-30, injection channels only) ----
    # How the entry's frames enter the marching field when used on an INJECTION channel
    # (wavefield_injections now; slice_injections when it lands):
    #   None   (default) -> the family default, 'set'.
    #   'set'  state injection: each saved frame OVERWRITES the field at its recorded step
    #          (exactly the inverse of extraction) -- exploding reflector, initial conditions,
    #          mid-march re-seeding. The only implemented mode today.
    #   'add'  source injection: the frame ADDS into the field (a distributed / Born virtual
    #          source). NOT implemented yet -- engines reject it loudly.
    # An EXTRACTION entry never modifies the field, so mode must stay None there -- a set
    # value dies loudly at the channel guard.
    mode: Optional[str] = None
    # ---- CHUNKED + ASYNC extraction (2026-08-02, extraction only) ----
    # None (default) -> the per-step path: the time loop stops at each requested step and the
    #   plane is copied host-side. Byte-for-byte the historical behaviour.
    # int  -> a DEVICE-RESIDENT (n_chunk, plane) buffer is filled by a Devito Eq every step (the
    #   time loop never stops), pulled once per n_chunk steps and written by a background thread
    #   (the boundary-band recipe). Bit-identical output; single-rank only; requested steps need
    #   not align with block boundaries (rows are picked inside the block).
    n_chunk: Optional[int] = None

    def __post_init__(self):
        if self.mode not in (None, 'set', 'add'):
            raise ValueError(f"mode must be None, 'set' or 'add', got {self.mode!r}.")
        # 0. Convert time_snapshot_indexes to a NumPy integer array
        self.time_snapshot_indexes = np.asarray(self.time_snapshot_indexes, dtype=np.int64)
        if self.time_snapshot_indexes.ndim != 1:
            raise ValueError("time_snapshot_indexes must be a 1D array of integers.")
        
        # 1. Validate requested components
        if not isinstance(self.components, list) or len(self.components) == 0:
            raise ValueError("components must be a non-empty list of strings.")
            
        self.components = list(dict.fromkeys(self.components))

        # 2. Validate and Normalize spatial_slice_indexes
        if not isinstance(self.spatial_slice_indexes, dict):
            raise TypeError("spatial_slice_indexes must be a dictionary, e.g., {'x': [100], 'y': [50]}")

        valid_axes = {'x', 'y', 'z'}
        formatted_slices = {'x': [], 'y': [], 'z': []}
        
        for axis, indices in self.spatial_slice_indexes.items():
            axis_lower = axis.lower()
            if axis_lower not in valid_axes:
                raise ValueError(f"Invalid axis '{axis}'. Keys must be 'x', 'y', or 'z'.")
            
            # Allow users to pass a single int instead of a list for convenience
            if isinstance(indices, int):
                indices = [indices]
            elif not isinstance(indices, (list, tuple)):
                raise TypeError(f"Indices for axis '{axis}' must be an integer or a list of integers.")
                
            # Ensure all values are strictly integers and remove duplicates
            formatted_slices[axis_lower] = sorted(list(set(int(i) for i in indices)))

        self.spatial_slice_indexes = formatted_slices

        # Check if at least one slice was requested
        if all(len(v) == 0 for v in self.spatial_slice_indexes.values()):
            raise ValueError("spatial_slice_indexes is empty. You must specify at least one slice (e.g., {'x': [100]}).")

        # 3. Normalize format string
        clean_format = self.save_format.lower().strip().replace('.', '')
        valid_formats = ['h5', 'gh32', 'gh64']
        
        if clean_format not in valid_formats:
            raise ValueError(f"Invalid save_format: '{self.save_format}'. Must be one of: {valid_formats}")
        self.save_format = clean_format

        # 3b. Storage backend
        if self.storage not in ('disk_stream', 'memory'):
            raise ValueError(f"storage must be 'disk_stream' or 'memory', got {self.storage!r}.")
        if self.storage == 'disk_stream' and not self.directory:
            raise ValueError("storage='disk_stream' requires a directory; pass storage='memory' to "
                             "keep the slices in RAM instead.")

        # 4. Enforce precision consistency
        # dtype=None ('follow the engine') must survive normalisation: np.dtype(None)
        # is float64 in numpy, so normalising unconditionally would turn the default
        # into an explicit fp64 REQUEST -- which resolve_storage_dtype then refuses on
        # an fp32 engine. Same fix as WavefieldParams.
        if self.dtype is not None:
            self.dtype = np.dtype(self.dtype)
        if self.save_format == 'gh32' and self.dtype != np.dtype(np.float32):
            mpi_print("Warning: save_format is 'gh32'. Forcing dtype to np.float32.")
            self.dtype = np.dtype(np.float32)
        elif self.save_format == 'gh64' and self.dtype != np.dtype(np.float64):
            mpi_print("Warning: save_format is 'gh64'. Forcing dtype to np.float64.")
            self.dtype = np.dtype(np.float64)

        # 5. Check time sorting
        if self.time_snapshot_indexes.size > 1 and not (
            np.all(self.time_snapshot_indexes[:-1] <= self.time_snapshot_indexes[1:])
            or np.all(self.time_snapshot_indexes[:-1] >= self.time_snapshot_indexes[1:])
        ):
            raise ValueError("time_snapshot_indexes must be sorted in either ascending or descending order.")
        unique_vals, counts = np.unique(self.time_snapshot_indexes, return_counts=True)
        if unique_vals.size != self.time_snapshot_indexes.size:
            duplicates = unique_vals[counts > 1]
            raise ValueError(f"time_snapshot_indexes contains duplicate entries: {duplicates.tolist()}. Each index must be unique.")

    def save(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            np.savez(
                f,
                components=np.asarray(self.components, dtype='U8'),
                spatial_step_interval=np.asarray(self.spatial_step_interval, dtype=np.int64),
                directory=np.asarray(self.directory if self.directory is not None else ''),
                base_filename=np.asarray(self.base_filename),
                save_format=np.asarray(self.save_format),
                storage=np.asarray(self.storage),
                dtype=np.asarray('follow_engine' if self.dtype is None else self.dtype.name),
                mode=np.asarray(self.mode if self.mode is not None else ''),
                n_chunk=np.asarray(-1 if self.n_chunk is None else int(self.n_chunk)),
                time_snapshot_indexes=self.time_snapshot_indexes.astype(np.int64, copy=False),
                spatial_slice_indexes=np.asarray(json.dumps(self.spatial_slice_indexes))
            )
        mpi_print(f"WavefieldSliceParams saved to {filename}")

    def save_JSON(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")

        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        data = {
            'components': self.components,
            'spatial_step_interval': self.spatial_step_interval,
            'spatial_slice_indexes': self.spatial_slice_indexes,
            'directory': self.directory,
            'base_filename': self.base_filename,
            'save_format': self.save_format,
            'storage': self.storage,
            'time_snapshot_indexes': self.time_snapshot_indexes.tolist(),
            'dtype': str(self.dtype),
            'mode': self.mode,
        }
        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)
        mpi_print(f"WavefieldSliceParams saved to JSON file {filename}")

    @classmethod
    def load(cls, filename: str):
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        try:
            with np.load(filename, allow_pickle=False) as data:
                if 'components' not in data.files or 'time_snapshot_indexes' not in data.files:
                    raise ValueError("Missing required keys for WavefieldSliceParams in NumPy archive.")

                if 'spatial_slice_indexes' in data.files:
                    slice_dict = json.loads(str(np.asarray(data['spatial_slice_indexes']).item()))
                else:
                    slice_dict = {'x': [], 'y': [], 'z': []}

                return cls(
                    components=[str(v) for v in data['components'].tolist()],
                    spatial_step_interval=tuple(int(v) for v in data.get('spatial_step_interval', np.asarray((1, 1, 1))).tolist()),
                    spatial_slice_indexes=slice_dict,
                    directory=str(np.asarray(data.get('directory', np.asarray(''))).item()),
                    base_filename=str(np.asarray(data.get('base_filename', np.asarray('wavefield_slice'))).item()),
                    save_format=str(np.asarray(data.get('save_format', np.asarray('h5'))).item()),
                    storage=str(np.asarray(data.get('storage', np.asarray('disk_stream'))).item()),
                    dtype=_load_storage_dtype(data.get('dtype')),
                    mode=((str(np.asarray(data['mode']).item()) or None) if 'mode' in data.files else None),
                    n_chunk=((int(np.asarray(data['n_chunk']).item()) or None)
                             if 'n_chunk' in data.files and
                             int(np.asarray(data['n_chunk']).item()) > 0 else None),
                    time_snapshot_indexes=np.asarray(data['time_snapshot_indexes'], dtype=np.int64)
                )
        except Exception as npz_exc:
            # Backward-compatible fallback for legacy pickled .pt files. If the file is not a
            # legacy pickle either, report the ORIGINAL npz failure -- the pickle error that
            # would otherwise surface says nothing about what is actually wrong with the file.
            try:
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
            except Exception as pickle_exc:
                raise OSError(
                    f"Cannot read '{filename}' as .npz ({npz_exc!r}) nor as a legacy pickle "
                    f"({pickle_exc!r})."
                ) from npz_exc

            def _to_numpy(x, dtype=None):
                if hasattr(x, 'detach'):
                    arr = x.detach().cpu().numpy()
                else:
                    arr = np.asarray(x)
                if dtype is not None:
                    arr = arr.astype(dtype, copy=False)
                return arr

            warnings.warn(
                (
                    "Loaded a legacy serialized WavefieldSliceParams file and converted to NumPy. "
                    "Consider re-saving with WavefieldSliceParams.save to migrate format."
                ),
                stacklevel=2
            )

            dtype_raw = data.get('dtype', np.float32)
            if isinstance(dtype_raw, np.dtype):
                dtype_np = dtype_raw
            elif isinstance(dtype_raw, str):
                dtype_np = np.dtype(dtype_raw)
            else:
                dtype_name = str(dtype_raw).replace('numpy.', '')
                if dtype_name in ('float32', 'float64'):
                    dtype_np = np.dtype(dtype_name)
                else:
                    dtype_np = np.dtype(np.float32)

            return cls(
                components=list(data['components']),
                spatial_step_interval=tuple(int(v) for v in data['spatial_step_interval']),
                spatial_slice_indexes=data['spatial_slice_indexes'],
                directory=str(data['directory']),
                base_filename=data.get('base_filename', 'wavefield_slice'),
                save_format=data.get('save_format', 'h5'),
                dtype=dtype_np,
                time_snapshot_indexes=_to_numpy(data.get('time_snapshot_indexes', np.asarray([], dtype=np.int64)), dtype=np.int64)
            )
    


@dataclass
class WavefieldFrequencyParams:
    """Request MONOCHROMATIC wavefields, accumulated ON THE FLY during the time march.

    The engine adds a running discrete Fourier transform to the time loop, so a run
    yields ``U(x, f)`` at the requested frequencies without ever storing the time
    history.  Convention (the one thing to get right when comparing against an offline
    transform)::

        U(x, f) = sum_n  u(x, t_n) * exp(-2i*pi*f*t_n) * dt

    i.e. the forward transform with an ``exp(-i w t)`` kernel and a ``dt`` quadrature
    weight, summed over the levels the march actually computes (1 .. nt).

    MEMORY IS THE BINDING CONSTRAINT, and it is resident for the WHOLE run: the
    accumulator is read-modify-written every step, so unlike the snapshot channels there
    is nothing to stream.  Cost = ``2 * n_freq * n_comp * grid * itemsize`` -- a 500^3
    fp32 run with one component and five frequencies holds 5 GB from the first step to
    the last.  ``storage`` therefore only decides where the FINISHED transform goes:

      'memory' (default) -- returned on the result's ``frequency_wavefield_extractions``
      'disk'             -- written once at the end as ``<base_filename>_<comp>.npy``
                            (complex) and NOT returned.  Deliberately not called
                            'disk_stream': nothing streams here.

    RUNTIME COST: two extra whole-grid increments per frequency per step.  The stencil
    itself only touches a handful of arrays, so five frequencies can double or triple
    the cost of a step -- that is the trade against writing nt frames to disk.

    HOW LONG MUST THE RECORD BE?  The honest test is NOT that the time-domain envelope
    has decayed, which over-estimates the requirement badly: a slowly decaying tail
    carries almost no energy at a mid-band frequency and cancels oscillatorily.  Judge
    it instead by whether truncating the record moves the answer,
    ``|U_T(f) - U_full(f)| / |U_full(f)|`` at the frequency actually in use -- halving
    the record keeps the same physical frequency exactly on the DFT grid, so the sweep
    is cheap and measures truncation rather than off-grid leakage.  Measured on the
    acoustic engine at T = 4 s with matched dt/nt/offset: 1.5e-13 in 1D, 1.1e-11 in 3D,
    9.7e-7 in 2D.  Two dimensions are the odd one out for a reason of physics, not of
    the solver: Huygens' principle fails in an even number of space dimensions, so a
    point source leaves a WAKE (G_2D ~ 1/t, hence a t^-3 tail for a Ricker) that no
    thickening of the absorbing layer removes.  Do round-off-level frequency-domain work
    in 1D or 3D; in 2D judge a residual by how it scales with the record length instead.
    (GPR_FWI_WORKSPACE/jacobian_onthefly_dft_acoustic, 2026-08-14.)

    STRIDE -- the answer to the memory paragraph above.  ``stride`` is one integer for
    all four axes, or ``(s_x, s_y, s_z, s_t)``.  It decimates the TRANSFORM, never the
    march: the field is still stepped on the full fine grid at the full dt, with the
    same absorbing layer and the same CFL, and only the accumulator is thinned.  That
    thinning happens DURING the march (a ``ConditionalDimension`` per axis), so it buys
    resident memory and accumulator bandwidth, not merely a smaller array at the end --
    4 frequencies on 121^3 fall from 113 MB to 14 MB at ``stride=2``.

    THE RETAINED LATTICE IS ANCHORED ON THE MODEL, not on the padded array: the cells
    kept are model cells ``0, s, 2s, ...`` along each axis, so at ``stride=1`` the saved
    volume is the model's own grid, cell for cell, and the absorbing layer is never in it.
    Any ``pml_width`` works -- the accumulator's read index carries an offset
    ``pml_width % s`` for exactly this.  (Devito's own ``ConditionalDimension`` route
    cannot do that: it anchors at index 0 of the array and there is no way to shift it,
    so it would have forced ``pml_width % s == 0``.  See ``_dft_stride_dims`` for why
    that route was abandoned anyway -- on the GPU it crashes outright past one axis.)

    ``s_t`` keeps time levels ``1, 1+s_t, 1+2s_t, ...`` and changes the quadrature weight
    to ``s_t*dt``; the phase still uses each retained level's own ``t_n``, so the error is
    quadrature, not registration, and the usable band drops to ``f < 1/(2 s_t dt)``.
    ``s_t = 1`` retains every level, so it is EXACT rather than approximate: the strided
    run's accumulator is bit-for-bit the unstrided one's subsample, term for term, in the
    same order.  That identity is the acceptance test
    (``tests/GeoHawk/simulations/test_jacobian_dft_acoustic.py::test_stride_matches_subsampled_full_run``).

    Attributes
    ----------
    components : which fields to transform (engine-validated, e.g. ['p']).
    frequencies : ordinary frequencies in Hz (not angular).  Any value is accepted;
        the engine warns when one does not land on the record's DFT grid
        ``k/(nt*dt)``, because an off-grid frequency leaks unless the field has decayed
        to zero by the end of the record.
    stride : decimation of the transform, applied WHILE the march runs -- one integer
        for all four axes, or ``(s_x, s_y, s_z, s_t)``.  See below.
    """
    components: list
    frequencies: Tuple[float, ...]
    stride: object = 1
    storage: str = 'memory'                  # 'memory' | 'disk'
    directory: str = None                    # required for storage='disk'
    base_filename: str = "wavefield_frequency"

    def __post_init__(self):
        self.components = list(self.components)
        if not self.components:
            raise ValueError("frequency extraction needs at least one component.")
        self.frequencies = tuple(float(f) for f in np.atleast_1d(self.frequencies))
        if not self.frequencies:
            raise ValueError("frequency extraction needs at least one frequency (Hz).")
        if any(f <= 0 for f in self.frequencies):
            raise ValueError(f"frequencies must be positive [Hz], got {self.frequencies}. "
                             "The transform is one-sided: U(-f) = conj(U(f)) for a real field.")
        s = self.stride
        s = (int(s),) * 4 if np.isscalar(s) else tuple(int(v) for v in s)
        if len(s) != 4 or any(v < 1 for v in s):
            raise ValueError(
                f"stride must be one integer or four integers >= 1 (s_x, s_y, s_z, s_t), "
                f"got {self.stride!r}. A scalar applies to all four axes.")
        self.stride = s
        if self.storage not in ('memory', 'disk'):
            raise ValueError(f"storage must be 'memory' or 'disk', got {self.storage!r}. "
                             "('disk_stream' does not exist on this channel: the DFT "
                             "accumulator is resident by construction, nothing streams.)")
        if self.storage == 'disk' and not self.directory:
            raise ValueError("storage='disk' needs directory= (where to write the .npy files).")

    def bin_report(self, nt: int, dt: float):
        """Where the requested frequencies sit on this record's DFT grid.

        Returns ``(df, [(f, k_float, nearest_bin_hz), ...])`` with ``df = 1/(nt*dt)``.
        A frequency with a non-integer ``k_float`` does not complete a whole number of
        periods inside the record; unless the field has decayed to zero by then, its
        transform carries truncation leakage. Engines use this to warn.
        """
        df = 1.0 / (float(nt) * float(dt))
        out = []
        for f in self.frequencies:
            k = f / df
            out.append((f, k, round(k) * df))
        return df, out

    def saved_shape(self, shape, axes=None) -> tuple:
        """``shape`` thinned by the spatial stride.

        ``axes`` maps each entry of ``shape`` to a MODEL axis (0=x, 1=y, 2=z); pass it
        when ``shape`` is the engine's active grid, whose size-1 axes have been dropped,
        so that ``s_y`` is not silently applied to z.  ``None`` means ``shape`` is
        already in model order.
        """
        axes = range(len(shape)) if axes is None else axes
        return tuple((int(n) + self.stride[a] - 1) // self.stride[a]
                     for n, a in zip(shape, axes))

    def memory_bytes(self, shape, itemsize: int, axes=None) -> int:
        """Resident accumulator size: real + imaginary, per component, per frequency.

        Reports what is ALLOCATED, i.e. after the stride -- the accumulator is thinned
        during the march, not at the end, so the strided figure is the resident one.
        """
        return int(2 * len(self.frequencies) * len(self.components)
                   * int(np.prod(self.saved_shape(shape, axes))) * int(itemsize))


# CPML/absorbing-boundary configuration. Pure config (numpy/stdlib only) and part of the
# cross-engine wire contract (firedrake shares simu_params/*.npz through it). Engines that
# want different DEFAULTS subclass it. Today only the constant-density acoustic engine does
# (simulations/acoustic/forward_utils.py: power=2.0, a_max=0.0); every other engine, the
# variable-density acoustic one (acoustic_vd) included, uses this class and its power=3.0.
# So the default damping profile depends on WHICH PMLParams you import: an AcousticDevito
# given this class (instead of acoustic.forward.PMLParams) runs with power=3.0.
@dataclass
class PMLParams():
    # Width of the absorbing layer in grid points. 0 = NO absorbing layer: nothing is padded, the
    # CPML/sponge profiles are all zero, and the domain edges are hard (reflecting) walls. That is
    # the honest way to ask for "no boundary" -- it used to be rejected, which forced callers to
    # pass a dummy width together with an empty `faces`.
    width: int
    faces: Tuple[str, ...] = field(default_factory=tuple) # e.g., ('x-', 'y+', 'z-')
    R_0: float = 1e-6
    power: float = 3.0 # The polynomial power for the damping profile, typically between 2 and 4 for good absorption.
    a_max: float = 0.0   # CFS alpha peak; 0.0 disables it -- the historical effective default
    n: float = 1.0 #
    kappa_max: float = 1.0 # Peak CPML real coordinate stretch (1.0 = disabled; >1 suppresses evanescent/grazing waves).
    kappa_power: float = None # Polynomial grading power for kappa; None -> reuse `power` (the sigma grading power).
    QC_damp_profile: bool = False

    # Validation upon initialization
    def __post_init__(self) -> None:
        self._validate("width", self.width)
        self._validate("faces", self.faces)
        self._validate("a_max", self.a_max)
        self._validate("R_0", self.R_0)
        self._validate("kappa_max", self.kappa_max)
        object.__setattr__(self, "faces", tuple(self.faces))
        mpi_print(
            f"PMLParams initialized with width={self.width}, faces={self.faces}, "
            f"R_0={self.R_0}, power={self.power}, a_max={self.a_max}, n={self.n}, "
            f"kappa_max={self.kappa_max}, kappa_power={self.kappa_power}"
        )

    # Validation upon attribute setting
    def __setattr__(self, name: str, value) -> None:
        if name in {"width", "faces", "a_max", "R_0", "kappa_max"}:
            self._validate(name, value)
            if name == "faces":
                value = tuple(value)
        object.__setattr__(self, name, value)
        mpi_print(f"PMLParams attribute '{name}' set to {value!r}.")

    @staticmethod
    def _validate(name: str, value) -> None:
        if name == "width":
            # 0 is legal and means "no absorbing layer" (every profile builder and every solver
            # already short-circuits on width == 0); negative is not.
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"pml width must be a non-negative integer (0 = no absorbing "
                                 f"layer), got {value!r}.")
        elif name == "faces":
            valid = {'x-', 'x+', 'y-', 'y+', 'z-', 'z+'}
            invalid = [face for face in value if face not in valid]
            if invalid:
                raise ValueError(f"Invalid pml_face values: {invalid}. Must be within {valid}.")
        elif name == "a_max":
            if value < 0.0:
                raise ValueError(f"a_max must be >= 0.0 (0.0 disables the CFS alpha term), got {value!r}.")
        elif name == "kappa_max":
            if value < 1.0:
                raise ValueError(f"kappa_max must be >= 1.0, got {value!r}.")
        elif name == "R_0":
            if value is None:
                warnings.warn("PML disabled because R_0 is set to None.", RuntimeWarning)
            else:
                if not isinstance(value, (float)): # Allow only float type
                    raise TypeError(f"R_0 must be a float value or None meaning PML is disabled, got {type(value).__name__}.")
                if value <= 0.0 or value > 1.0:
                    raise ValueError(f"R_0 must be > 0.0 and <= 1.0, got {value!r}.")
    
    def save(self, filename: str):
        """
        Save the PMLParams as a NumPy archive payload.
        """
        # Check for existing file to avoid overwrite
        if os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted to prevent overwriting.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        
        with open(filename, 'wb') as f:
            np.savez(
                f,
                width=np.int64(self.width),
                faces=np.asarray(self.faces, dtype='U4'),
                R_0=np.float64(self.R_0),
                power=np.float64(self.power),
                a_max=np.float64(self.a_max),
                n=np.float64(self.n),
                kappa_max=np.float64(self.kappa_max),
                kappa_power=np.float64(self.kappa_power if self.kappa_power is not None else np.nan),
            )
        mpi_print(f"PMLParams saved to {filename}")

    @classmethod
    def load(cls, filename: str):
        with np.load(filename, allow_pickle=False) as data:
            # kappa_* guarded so archives written before kappa support still load.
            kappa_max = float(np.asarray(data['kappa_max']).item()) if 'kappa_max' in data else 1.0
            kp = float(np.asarray(data['kappa_power']).item()) if 'kappa_power' in data else float('nan')
            kappa_power = None if np.isnan(kp) else kp  # NaN sentinel restores the "use power" default
            return cls(
                width=int(np.asarray(data['width']).item()),
                faces=tuple(str(v) for v in data['faces'].tolist()),
                R_0=float(np.asarray(data['R_0']).item()),
                power=float(np.asarray(data['power']).item()),
                a_max=float(np.asarray(data['a_max']).item()),
                n=float(np.asarray(data['n']).item()),
                kappa_max=kappa_max,
                kappa_power=kappa_power,
            )


@dataclass
class PlaneWaveInjection:
    """A FORMULA-defined wavefield_injections entry: pre-load a single-wavenumber plane-wave
    initial condition at t=0 (the old fwd(initial_field=...) dict, now a self-describing
    container in the wavefield family -- same family as a disk-frame entry, the data just
    comes from an analytic expression instead of a file).

    It is a STATE injection (mode='set' by definition -- the t=0 field buffers are written
    before the operator runs; there is nothing additive about an initial condition), used for
    numerical-dispersion validation: a single spatial Fourier mode oscillates at the scheme's
    numerical omega(k), so any receiver's temporal frequency yields v_num/c directly.

    kind='cosine'      seed ONE component = amplitude*cos(k.x + phase), everything else 0
                       (standing mode; phase=-pi/2 gives the cavity sine mode that vanishes
                       at a domain wall -- consistent with the zero-halo boundary).
    kind='plane_wave'  travelling eigenmode: additionally seed ``partner`` with the
                       half-time-step leapfrog phase -- requires partner, omega and eta
                       (the medium impedance pairing the two components; EM: sqrt(mu/eps)).
    kind='standing_mode'  (Maxwell engine only) the EXACT standing wave of a closed box filled
                       with a uniform, possibly conductive medium. ``component`` (an E component)
                       gets amplitude*cos(k.x + phase) at t = 0, and ``partner`` (the one H
                       component the standing wave drives) gets the exact magnetic field of the
                       same wave HALF A TIME STEP EARLIER, at t = -dt/2, because the leapfrog
                       scheme keeps H half a step behind E. Each is written on its own staggered
                       (Yee) nodes. The engine computes the partner from the medium's eps, mu and
                       sigma, so the medium must be uniform; ``k`` must have exactly ONE non-zero
                       entry (a wave standing along one axis); ``partner`` is required (it is
                       never guessed). See ``MaxwellDevito.forward_propagation`` for the formulas.
                       For anything else (other profiles, a layered medium) build the two fields
                       yourself and pass a ``WavefieldState``.

    Where x is measured from (the frame of ``k . x``). These profiles are NOT written in the
    absolute coordinates the rest of the library uses (``Grid.origin`` + index * spacing):
    the grid's origin is never added. For 'cosine', 'plane_wave' and 'eigenmode', x = 0 is the
    first node of the grid the engine computes on, which includes any absorbing layer in front
    of the model; for 'standing_mode', x = 0 is the first node of the model itself (any layer or
    wall cells in front of it have negative x). With no absorbing layer -- the closed box these
    kinds are made for -- both are the model's first node, i.e. a wall of the box. A
    ``WavefieldState`` callable, by contrast, receives absolute coordinates.
    """
    component: str                     # field component to seed (engine name, e.g. 'Ey'/'E');
                                       # '' for kind='eigenmode', which seeds a whole field set
    k: tuple                           # (kx, ky, kz) wavevector [rad/m]
    kind: str = 'cosine'               # 'cosine' | 'plane_wave' | 'eigenmode' | 'standing_mode'
    amplitude: float = 1.0
    phase: float = 0.0                 # spatial phase offset [rad]
    partner: Optional[str] = None      # kind='plane_wave' / 'standing_mode': the leapfrog partner (H) component
    omega: Optional[float] = None      # kind='plane_wave' only: numerical angular frequency
    eta: Optional[float] = None        # kind='plane_wave' only: wave impedance
    direction: float = 1.0
    #: kind='eigenmode' only: {component -> COMPLEX amplitude at its own time level}. The caller
    #: computes these (from a Christoffel solve, for an elastic engine); this container only
    #: carries them, so containers.py stays physics-agnostic and a verification gate keeps
    #: ownership of its own expected values.
    amplitudes: Optional[dict] = None
    mode: str = 'set'                  # fixed: an initial condition IS a state write

    def __post_init__(self):
        if self.kind not in ('cosine', 'plane_wave', 'eigenmode', 'standing_mode'):
            raise ValueError(f"kind must be 'cosine', 'plane_wave', 'eigenmode' or "
                             f"'standing_mode', got {self.kind!r}.")
        if self.mode != 'set':
            raise ValueError("PlaneWaveInjection is a state pre-load; mode is fixed to 'set'.")
        if self.kind == 'plane_wave' and (self.partner is None or self.omega is None
                                          or self.eta is None):
            raise ValueError("kind='plane_wave' requires partner, omega AND eta.")
        if self.kind == 'eigenmode':
            # A multi-field eigenmode: every field of the system is seeded at its own staggered
            # position and its own time level, from one complex amplitude each. Two components
            # and an impedance (the 'plane_wave' form) cannot express it -- a velocity-stress
            # system has nine fields and a polarization VECTOR.
            if not self.amplitudes:
                raise ValueError("kind='eigenmode' requires amplitudes={component: complex}.")
            if self.omega is None:
                raise ValueError("kind='eigenmode' requires omega (the numerical frequency the "
                                 "mode is seeded to oscillate at).")
        if self.kind == 'standing_mode':
            # The partner is the magnetic component of the same standing wave. It is required,
            # not inferred, so that the caller states which field the second half of the state
            # goes into (user ruling 2026-10-20). Frequency and impedance are NOT inputs here:
            # the engine derives them from the medium, so passing them would be ignored.
            if not self.component or self.partner is None:
                raise ValueError("kind='standing_mode' requires component (the E component, e.g. "
                                 "'Ez') AND partner (the H component of the same wave, e.g. 'Hy' "
                                 "for Ez with k along x); the partner is never guessed.")
            if self.omega is not None or self.eta is not None or self.amplitudes is not None:
                raise ValueError("kind='standing_mode' takes no omega, eta or amplitudes: the "
                                 "engine computes the wave's frequency, damping and magnetic "
                                 "field from the medium. Remove them, or use WavefieldState to "
                                 "give both fields yourself.")
            if sum(1 for v in self.k if float(v) != 0.0) != 1:
                raise ValueError(f"kind='standing_mode' needs a wave standing along ONE axis: k "
                                 f"must have exactly one non-zero entry, got k={tuple(self.k)}. "
                                 f"For an oblique mode build the fields yourself and pass a "
                                 f"WavefieldState.")

    def to_dfd_spec(self):
        """The executor-side dict consumed by devito_utils.initial_field (dFD['initial_field'])."""
        spec = {'kind': self.kind, 'component': self.component, 'k': tuple(self.k),
                'amplitude': float(self.amplitude), 'phase': float(self.phase),
                'direction': float(self.direction)}
        if self.kind == 'plane_wave':
            spec.update({'partner': self.partner, 'omega': float(self.omega),
                         'eta': float(self.eta)})
        elif self.kind == 'eigenmode':
            spec.update({'omega': float(self.omega),
                         'amplitudes': {k: complex(v) for k, v in self.amplitudes.items()}})
        elif self.kind == 'standing_mode':
            spec.update({'partner': self.partner})
        return spec


@dataclass
class WavefieldState:
    """A user-built INITIAL STATE of the Maxwell fields: any E and H components, each given on
    its own staggered grid, loaded before the first time step (a state pre-load, not a source).

    Physics: the leapfrog (Yee) scheme does not store E and H at the same instant. It keeps the
    electric field at whole time steps and the magnetic field half a step earlier, and every
    component sits at its own place in the grid cell (Ex half a cell along x from the node, Hy
    half a cell along x and z, and so on). A correct initial state therefore needs each
    component at its own place AND its own time. The time levels are fixed by the scheme and
    are not a choice:

        every E component (Ex, Ey, Ez)  is the field at  t = 0
        every H component (Hx, Hy, Hz)  is the field at  t = -dt/2

    (also in a 2-D TM run: its one E component at 0, its two H components at -dt/2). Seeding H
    at t = 0 instead -- or leaving H at zero when the true H(-dt/2) is not zero -- starts the run
    from a state that is wrong by O(dt), and the second-order scheme then converges only to
    first order.

    ``fields`` maps a component name to EITHER
      * a callable ``f(x, y, z)`` (coordinates in m), evaluated by the engine on that
        component's own staggered nodes. x, y and z are ABSOLUTE coordinates, the same frame as
        station coordinates: node i of YOUR model grid sits at ``origin + i * spacing``
        (GRID_ORIGIN_ABSOLUTE, 2026-10-21; with the default origin (0, 0, 0) this is the distance
        from the model's first node, as before). Absorbing-layer cells, if any, lie before the
        origin or beyond the model's far edge. In a 2-D TM run the coordinate of the invariant
        axis is the origin's coordinate on that axis (0 by default). The result may be any array
        that broadcasts to the field's shape.
      * an array of the model grid's shape (``grid.shape``, e.g. (nx, ny, nz), or (nx, 1, nz)
        for 2-D TM), holding the values at that component's own staggered nodes. Absorbing-layer
        cells, if any, are set to zero.
    Components that are not named start at zero. Values must be real and finite.
    """
    fields: dict
    mode: str = 'set'                  # fixed: an initial condition IS a state write

    def __post_init__(self):
        if self.mode != 'set':
            raise ValueError("WavefieldState is a state pre-load; mode is fixed to 'set'.")
        if not isinstance(self.fields, dict) or not self.fields:
            raise ValueError("WavefieldState needs fields={component: array or callable}, e.g. "
                             "{'Ez': ez_array, 'Hy': hy_function}.")
        for name, val in self.fields.items():
            if not isinstance(name, str):
                raise TypeError(f"WavefieldState: component names must be strings, got {name!r}.")
            if callable(val):
                continue
            a = np.asarray(val)
            if a.dtype.kind not in 'fiu' or not np.all(np.isfinite(a)):
                raise ValueError(f"WavefieldState: field {name!r} must be a real, finite array or "
                                 f"a callable f(x, y, z).")


# ---------------------------------------------------------------------------
# Cross-propagation data contracts (architecture 2026-07-13, D7/D11).
# These three structures are the FORMAL INTERFACE between the forward and the
# adjoint propagation chains: fwd produces them, adj consumes them, and the two
# executors never import each other -- they meet only here, in the data layer.
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """The unified return value of every propagation call -- fwd and adj alike.

    Why this exists: historically each entry point returned something different
    (an Acquisition, a bare ndarray, a dict, or None-with-files-on-disk), so every
    caller had to memorise a per-method contract. This class is the single contract:
    a field is populated iff the corresponding output was requested; everything else
    stays None. ``wall_time`` is always set by the executor.

    Channel outputs (the 2026-07-30 symmetric injection/extraction API) MIRROR the
    request lists: ``res.<channel>[i]`` is the result of request entry ``i``, in the
    order the caller passed them.
    """
    sparse_extractions: Optional[list] = None    # [Acquisition, waveforms filled, per entry] | None
    wavefield_extractions: Optional[list] = None  # [{comp: ndarray} for storage='memory'; None for a disk entry] | None
    slice_extractions: Optional[list] = None      # [{(comp,axis,idx): ndarray} for 'memory'; None for a disk entry] | None
    boundary_extractions: Optional[list] = None   # [BoundaryBandParams manifest per entry] | None
    # [{comp: complex ndarray [n_freq, ...]} for storage='memory'; None for a 'disk' entry] | None
    frequency_wavefield_extractions: Optional[list] = None
    image: Optional[dict] = None           # {component: ndarray} imaging product | None
    checkpoints: Optional["CheckpointParams"] = None  # checkpoint store handle | None
    frames: Optional[dict] = None          # {time_level: ndarray} requested wavefield frames | None
    trace: Optional[np.ndarray] = None     # probe trace | None
    wall_time: Optional[float] = None      # seconds, set by the executor
    meta: dict = field(default_factory=dict)   # free-form extras (timings breakdown, provenance)


def _temp_sibling_path(final_path, suffix=''):
    """Name of the temporary file an atomic write goes through, beside ``final_path``.

    A store file (a band manifest, a band identity) is written under this temporary name and
    then renamed over the final name in one step, so a reader sees either the old complete file
    or the new complete one, never half a file. The rename is atomic only inside one filesystem,
    which is why the temporary file sits in the same directory.

    THE NAMING RULE (PID-TEMP-NAME, 2026-10-14): process id + 12 random hex digits, so no two
    writers can ever share a temporary file. The process id alone is not enough: under MPI on
    several machines that share one disk (NFS), ranks on different nodes can have the same pid,
    and all of them write the same shared manifest. The pid stays in the name so a leftover file
    still says which process left it. ``suffix`` is kept at the end (``.npz``), because
    ``np.savez`` appends one to any name that lacks it and the rename would then miss the file.
    The other atomic writes of a band store (the manifest, the band identity, the seed file)
    take their temporary names from here. One atomic write does not: the band itself, in the
    forward band save (``run_chunked_band_save`` in ``simulations/common/forward_utils.py``),
    is still built under ``.<band file>.tmp<pid>``, with no random part. That is safe under MPI
    because the band file name already carries the rank (``_rank{r}of{n}``), so two ranks never
    build the same band file even when their pids are equal (PID-TEMP-DOCSTRING, review
    2026-10-14)."""
    import secrets
    final_path = str(final_path)
    return os.path.join(os.path.dirname(os.path.abspath(final_path)),
                        f".{os.path.basename(final_path)}.tmp{os.getpid()}.{secrets.token_hex(6)}"
                        f"{suffix}")


@dataclass
class BoundaryBandParams:
    """Config + self-describing manifest of an effective-boundary band store.

    Method: "effective boundary saving" -- Yang, Gao & Wang (2014), *RTM using effective
    boundary saving: A staggered grid GPU implementation*, Computers & Geosciences 68,
    64-72 (S3 "effective boundary saving", S5.1 "exact reconstruction"). Validated in this
    codebase to round-off (fp64 ~1e-15) in test_devito_Maxwell_effective_boundary/.

    Why this exists: the effective-boundary reconstruction method needs the FORWARD
    run to save a thin shell ("band") of the wavefield at every time level, plus the
    final full frame of every component ("seeds"); the ADJOINT run reads them back and
    marches the field backward to machine precision. This structure is the data
    contract between those two runs -- the forward writes the three files below and
    fills the provenance fields; the adjoint validates against them before trusting
    the store. Engines pin ``components`` (Maxwell: the 6 Yee components in PDE-update
    order; acoustic: its own set) -- the band file's second axis follows that order.

    Files in ``directory``:
      <base>_band.npy      memmap, shape (nt+1, len(components), band_points)
      <base>_seeds.npy     reverse seeds; layout depends on ``seed_levels`` (see below):
                             seed_levels == 1 -> (len(components), *padded_shape)
                             seed_levels >= 2 -> (seed_levels, len(components), *padded_shape)
      <base>_manifest.npz  this dataclass (self-describing provenance)
    """
    components: Tuple[str, ...] = ()
    directory: str = '.'
    base_filename: str = 'boundary_band'
    fd_order: int = 4
    band_width: Optional[int] = None      # shell thickness (cells); default = fd_order
    # None = FOLLOW THE ENGINE (2026-09-02, O18). Before the forward's band save this field is a
    # REQUEST and reaches only the content-addressing identity hash; the save writes the band
    # file and the manifest at the ENGINE's dtype and overwrites this field with that actual
    # value (measured: all five columns, handover/O18_band_dtype/FIVE_COLUMN_DTYPE_TABLE.md).
    # The old float32 default therefore never reached a file, but it did reach the identity
    # hash of every fp64 store that left it in place -- a lie about the bytes.
    dtype: Optional[object] = None
    n_chunk: int = 100                    # receiver-buffer depth (levels/chunk) -> GPU mem bound
    max_pending: int = 2                  # async-IO in-flight chunks
    # Number of TIME LEVELS per component in the seeds file -- pinned by the ENGINE, not the user:
    #   1 -> FIRST-order-in-time systems (Maxwell E/H leapfrog, elastic velocity-stress):
    #        one full frame per component is a complete reverse-march state.
    #        seeds layout: (len(components), *padded_shape)          [legacy layout, unchanged]
    #   2 -> SECOND-order-in-time systems (acoustic pressure p, telegrapher E), whose update
    #        stencil couples THREE consecutive levels, so the reverse march needs the field at
    #        TWO consecutive levels (u^nt and u^{nt-1}).
    #        seeds layout: (seed_levels, len(components), *padded_shape); index [0] = newest
    #        level u^nt, [1] = previous level u^{nt-1}.
    seed_levels: int = 1
    # Cells trimmed off EACH END of every spatial axis of the seed before it is stored. The
    # reverse march never reads outside the band shell, which sits `pml_width` from every
    # edge, so that rim is dead weight -- MEASURED on all four engines 2026-08-18 (filling it
    # with full-amplitude noise leaves the reconstruction bit-identical on three and inside
    # the GPU jitter floor on Maxwell). `BandSeed` slices it out at CAPTURE time, so the
    # padded stack is never built, and `restore()` pads it back with zeros. 0 = a legacy
    # store that holds the full padded volume; such stores keep loading unchanged.
    seed_trim: int = 0
    # --- TIME DECIMATION of the store (2026-08-15). dr=1 is the validated dense band and the
    # default; dr>1 stores only `band_stored_levels(nt, dr, radius)` -- the uniform grid plus dense
    # end margins of radius*dr levels -- and the reverse interpolates the rest back.
    # THIS IS A SECOND MODE, NOT A SETTING TO TUNE UP. A dense band reconstructs to round-off; a
    # decimated one CANNOT, by construction. Measured on lossless 3-D Maxwell at 160 solver
    # samples per period: dr=16/radius=4 buys ~10x effective compression at 3.5e-3 relative
    # error. Use it where an imaging-grade wavefield is enough, never where the machine-precision
    # property is the point (and never in a lossy reverse, where exp(sigma*T/eps) amplifies the
    # interpolation error the same way it amplifies round-off).
    # Quote `band_compression_ratio(nt, dr, radius)`, never dr: the margins cost 2*radius*dr levels
    # and at small nt they can swallow the whole record.
    nominal_decimate_ratio: int = 1       # 1 = dense (the validated, machine-precision route)
    fir_radius: int = 4                   # FIR half-length, in STORED nodes (taps = 2*R)
    fir_kind: str = 'sinc'                # 'sinc' (Kaiser-windowed) | 'lagrange'
    # --- ONE-POINT STRIP (Mulder 2018) of the store (2026-09-02). band_kind='shell' is the
    # validated Yang (2014) default. 'strip' stores the OUTERMOST model-zone layer only; the
    # reverse recovers the missing even normal derivatives from the stored time series via the
    # PDE itself (Geophysics 83(1) T31-T38, eq. 2) and completes its one-sided stencils with a
    # stabilized polynomial extrapolation. A THIRD MODE next to the exact shell and the
    # decimated band, never a replacement: exact only at space_order=2; an h^q approximation
    # above it (his Table 2; measured end-to-end 8.6e-6 at order 8 in 2D -- Phase A of
    # STRIP_BOUNDARY_PLAN.md, gates in test_devito_strip_boundary/RESULTS.md). Storage: band
    # columns shrink by the shell reach (acoustic order 8: 7x). Engines: acoustic +
    # telegrapher (second-order scalar); first-order staggered engines refuse. The knobs
    # default at CAPTURE time via `strip_defaults(space_order)`, and the MEASURED instability
    # region (n_i >= 6+3*M_t, or n_i+M_t > order) is refused before anything is stored.
    band_kind: str = 'shell'                  # 'shell' (Yang 2014) | 'strip' (Mulder 2018)
    strip_time_derivs: Optional[int] = None   # M_t; None -> max(0, ceil((order-5)/4))
    strip_interior: Optional[int] = None      # n_i; None -> order - M_t
    strip_extension: int = 0                  # O19: samples the strip line is stored BEYOND each end (into the PML zone); 0 = ring only (pre-O19, refused at reverse)
    strip_inset: int = 0                      # O21: the ring sits this many cells INSIDE the model-zone edge, so its exterior `reach` cells are true model-zone solution, not CPML (F1 mechanism); 0 = pre-O21, refused at reverse
    # --- STORE IDENTITY (O15, 2026-09-02). Who WROTE this store, so a reverse cannot consume
    # another engine's band: an acoustic_vd store (('vx','vz','p'), seed_levels 1) fed to the
    # scalar acoustic reverse returned finite, plausible, 4.19e4x-wrong fields with no error,
    # because the manifest carried no identity and the shape gate compared the store with ITSELF.
    # `engine` is the writing engine's tag; `material_folding` records the coefficient-folding
    # declaration the forward ran under (acoustic_vd: uniform-velocity / uniform-density flags),
    # because a store written under one folding is not the inverse of a march under another.
    # Legacy stores carry '' for both and are checked on components/seed_levels instead --
    # an absent identity is never a pass.
    engine: str = ''
    material_folding: str = ''
    # --- provenance (filled by the forward run on write) ---
    shape: Optional[Tuple[int, int, int]] = None       # PADDED grid shape (incl. PML)
    spacing: Optional[Tuple[float, float, float]] = None
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    nt: Optional[int] = None
    dt: Optional[float] = None
    band_points: Optional[int] = None
    # MPI column layout (2026-08-15). `band_points` is the GLOBAL count; each rank's file holds
    # the contiguous global range [band_lo[r], band_hi[r]). n_ranks=1 means one whole file.
    # Recorded so a store cannot present itself as complete when it is one rank's share, and so
    # a reader at a DIFFERENT rank count can assemble its own range from the pieces.
    n_ranks: Optional[int] = None
    band_lo: Optional[object] = None
    band_hi: Optional[object] = None
    pml_width: int = 0
    pml_faces: Tuple = ()
    grid_fid: Optional[str] = None
    materialgrid_fid: Optional[str] = None
    source_fid: Optional[str] = None
    allow_lossy: bool = False             # relax the sigma==0 guard (validated lossy path only)
    variant: str = ''                     # engine solver variant used for the band save

    def __post_init__(self):
        # Whether the thickness was CHOSEN or inherited from the default. The engines need the
        # difference: an inherited width belongs to `fd_order`'s default of 4 and must be
        # re-targeted at the order the run actually uses (`resolve_band_width`), while a chosen
        # one is the user's decision and is only checked. A loaded manifest always passes an
        # int, so a store read back from disk counts as chosen -- which it is.
        self.band_width_is_default = self.band_width is None
        if str(self.band_kind) not in ('shell', 'strip'):
            raise ValueError(f"band_kind must be 'shell' (Yang 2014) or 'strip' (Mulder 2018), "
                             f"got {self.band_kind!r}.")
        if str(self.band_kind) == 'strip':
            # A strip is ONE point wide by definition (the reach is recovered by the normal-
            # derivative machinery, not stored); the shell-thickness contract below does not
            # apply, and a caller asking for another width has mixed the two modes up. Pinned
            # here so `band_width` reads 1 from construction on, not only after resolve.
            # (Second-read follow-up of the strip landing, 2026-09-02: the shell message used
            # to fire on a strip and talk about stencil reach.)
            if self.band_width is not None and int(self.band_width) != 1:
                raise ValueError(
                    f"band_kind='strip' stores exactly one layer, so band_width must be 1 or "
                    f"left None (got {self.band_width}). A thicker store is the 'shell' mode: set "
                    f"band_kind='shell' (the default) if that is what you want.")
            self.band_width = 1
        if self.band_width is None:
            self.band_width = int(self.fd_order)
        # np.dtype(None) is float64 -- silently, which is exactly the wrong thing for 'follow
        # the engine'; None must survive until a save or an identity resolves it.
        self.dtype = None if self.dtype is None else np.dtype(self.dtype)
        self.components = tuple(str(c) for c in self.components)
        if int(self.band_width) <= 0:
            raise ValueError(f"band_width must be positive, got {self.band_width}.")
        # The shell must cover the reverse stencil's reach, or interior points read cells the
        # store never supplied and the reconstruction is silently wrong. MEASURED 2026-08-18
        # (sigma=0, fp64, deep-interior relative L2 vs an independent forward; thresholds are
        # identical at space_order 4 and 8):
        #     maxwell / telegrapher / elastic   so//2      acoustic   so-1
        # This check enforces only the LOOSEST of those, `fd_order//2`, because a container does
        # not know which engine will run it -- the per-engine bound is enforced at USE time by
        # `resolve_band_width` (write) and `validate_band_manifest` (read), which do know. What
        # is caught here is the flatly impossible case, and it is caught early:
        #     order 4:  width 1 -> 2.400e-01 | width 2 -> 1.764e-14
        #     order 8:  width 3 -> 4.226e-03 | width 4 -> 1.414e-14
        # ...but READING a store back is observation, not construction: a store already on disk
        # with too thin a shell is exactly the thing someone needs to open and inspect, so
        # `load` sets `_loading` and gets a warning instead of an exception. The refusal that
        # matters still happens at USE time (`resolve_band_width` on write,
        # `validate_band_manifest` on read), which no path can skip.
        _need = 1 if str(self.band_kind) == 'strip' else max(1, int(self.fd_order) // 2)
        if int(self.band_width) < _need and getattr(type(self), '_loading', False):
            warnings.warn(
                f"band store on disk has band_width={self.band_width} < {_need} "
                f"(= fd_order//2 at fd_order={self.fd_order}): its reconstruction is not "
                f"trustworthy. Loaded anyway so it can be inspected; using it will be refused.",
                RuntimeWarning, stacklevel=2)
        elif int(self.band_width) < _need:
            raise ValueError(
                f"band_width={self.band_width} is thinner than the reverse stencil's reach for "
                f"fd_order={self.fd_order} (needs >= {_need} = fd_order//2, and MORE on the "
                f"acoustic engine, whose split Laplacian reaches fd_order-1). A shell this thin "
                f"does not fail loudly -- it returns a reconstruction that is quietly wrong "
                f"(measured: order 8 at width 3 gives 4.226e-3 relative error where width 4 gives "
                f"1.414e-14). Either raise band_width to {_need} or above, or set fd_order to the "
                f"order this store will actually be reconstructed with.")
        if int(self.n_chunk) <= 0:
            raise ValueError(f"n_chunk must be positive, got {self.n_chunk}.")
        if int(self.seed_levels) < 1:
            raise ValueError(f"seed_levels must be >= 1, got {self.seed_levels}.")
        if int(self.nominal_decimate_ratio) < 1:
            raise ValueError("nominal_decimate_ratio must be >= 1 (1 = dense), got "
                             f"{self.nominal_decimate_ratio}.")
        if int(self.fir_radius) < 1:
            raise ValueError(f"fir_radius must be >= 1, got {self.fir_radius}.")
        if str(self.fir_kind).lower() not in ('sinc', 'kaiser', 'kaiser_sinc', 'lagrange'):
            raise ValueError(
                f"fir_kind must be 'sinc' or 'lagrange', got {self.fir_kind!r}. "
                f"('dft' is a GLOBAL operator: it needs the whole time axis and cannot be "
                f"evaluated inside the chunked reverse loop.)")

    # PER-RANK BAND FILES (2026-08-15). devito splits the band's SparseTimeFunction points into
    # contiguous global-index blocks, one per rank, and both the forward save and the reverse
    # injection see the SAME split -- so each rank can store and re-inject exactly its own
    # columns and nothing has to cross ranks. The single-rank names are unchanged, so stores
    # already on disk keep loading; a distributed run gets one file per rank, which is also why
    # a store captured at N ranks can only be replayed at N ranks (the manifest records it).
    @staticmethod
    def _rank_suffix():
        from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE
        return "" if GLOBAL_SIZE == 1 else f"_rank{GLOBAL_RANK}of{GLOBAL_SIZE}"

    def band_path(self):
        return os.path.join(self.directory,
                            f"{self.base_filename}_band{self._rank_suffix()}.npy")

    def seed_path(self):
        return os.path.join(self.directory,
                            f"{self.base_filename}_seeds{self._rank_suffix()}.npy")

    def manifest_path(self):
        return os.path.join(self.directory, f"{self.base_filename}_manifest.npz")

    def save(self, filename: str = None, overwrite: bool = False):
        filename = filename or self.manifest_path()
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"{filename} exists (use overwrite=True).")
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        # ATOMIC. The manifest is this store's COMMIT MARKER -- run_chunked_band_save deletes it
        # before truncating the band so that a killed run leaves a store validate_band_manifest
        # refuses. That ordering only protects a reader if the marker itself appears whole, so it
        # is written to a temp name and renamed into place.
        _final = filename
        # the temp name KEEPS the .npz suffix: np.savez appends one to any path that lacks it,
        # which would leave the real bytes at `<tmp>.npz` and make the rename miss. Unique per
        # write (pid + random digits), see _temp_sibling_path.
        filename = _temp_sibling_path(_final, suffix='.npz')

        def _opt(x):
            return np.asarray("__NONE__" if x is None else x)
        try:
            np.savez(filename,
                     components=np.asarray(list(self.components), dtype='U8'),
                     directory=np.asarray(self.directory), base_filename=np.asarray(self.base_filename),
                     fd_order=np.asarray(int(self.fd_order)), band_width=np.asarray(int(self.band_width)),
                     dtype=np.asarray('follow_engine' if self.dtype is None else np.dtype(self.dtype).name), n_chunk=np.asarray(int(self.n_chunk)),
                     max_pending=np.asarray(int(self.max_pending)),
                     shape=_opt(list(self.shape) if self.shape is not None else None),
                     spacing=_opt(list(self.spacing) if self.spacing is not None else None),
                     origin=np.asarray(list(self.origin), dtype=np.float64),
                     nt=_opt(self.nt), dt=_opt(self.dt), band_points=_opt(self.band_points),
                     n_ranks=_opt(self.n_ranks),
                     band_lo=(np.asarray(self.band_lo, np.int64) if self.band_lo is not None
                              else np.array([], np.int64)),
                     band_hi=(np.asarray(self.band_hi, np.int64) if self.band_hi is not None
                              else np.array([], np.int64)),
                     pml_width=np.asarray(int(self.pml_width)), pml_faces=np.asarray(list(self.pml_faces)),
                     grid_fid=_opt(self.grid_fid), materialgrid_fid=_opt(self.materialgrid_fid),
                     source_fid=_opt(self.source_fid), allow_lossy=np.asarray(bool(self.allow_lossy)),
                     variant=np.asarray(str(self.variant)),
                     seed_levels=np.asarray(int(self.seed_levels)),
                     seed_trim=np.asarray(int(self.seed_trim)),
                     nominal_decimate_ratio=np.asarray(int(self.nominal_decimate_ratio)),
                     fir_radius=np.asarray(int(self.fir_radius)),
                     fir_kind=np.asarray(str(self.fir_kind)),
                     band_kind=np.asarray(str(self.band_kind)),
                     strip_time_derivs=_opt(self.strip_time_derivs),
                     strip_interior=_opt(self.strip_interior),
                     strip_extension=np.asarray(int(self.strip_extension)),
                     strip_inset=np.asarray(int(self.strip_inset)),
                     engine=np.asarray(str(self.engine)),
                     material_folding=np.asarray(str(self.material_folding)))
            os.replace(filename, _final)
        except BaseException:
            # A failed write (full disk, quota, a kill) removes ITS OWN temporary file and nothing
            # else: the name is unique to this write, so another writer's temporary file and the
            # published manifest are never touched (PID-TEMP-NAME).
            try:
                os.remove(filename)
            except OSError:
                pass
            raise
        filename = _final

    @classmethod
    def load(cls, filename: str):
        d = np.load(filename, allow_pickle=False)

        def _g(k, cast=None):
            v = d[k]
            s = v.item() if v.ndim == 0 else v.tolist()
            if isinstance(s, str) and s == "__NONE__":
                return None
            return cast(s) if (cast and s is not None) else s
        cls._loading = True                     # see __post_init__: reading is not constructing
        try:
            return cls._load_body(_g, d)
        finally:
            cls._loading = False

    @classmethod
    def _load_body(cls, _g, d):
        obj = cls(components=tuple(str(x) for x in _g('components')),
                  directory=str(_g('directory')), base_filename=str(_g('base_filename')),
                  fd_order=int(_g('fd_order')), band_width=int(_g('band_width')),
                  dtype=_load_storage_dtype(_g('dtype'), default='follow_engine'),
                  n_chunk=int(_g('n_chunk')), max_pending=int(_g('max_pending')))
        sh = _g('shape'); obj.shape = tuple(int(x) for x in sh) if sh is not None else None
        sp = _g('spacing'); obj.spacing = tuple(float(x) for x in sp) if sp is not None else None
        obj.origin = tuple(float(x) for x in _g('origin'))
        obj.nt = _g('nt', int); obj.dt = _g('dt', float); obj.band_points = _g('band_points', int)
        # The MPI layout fields postdate every store written before 2026-08-15, so each one is
        # read only if the manifest actually carries it -- same guard the older late additions
        # (allow_lossy, variant, seed_levels) use. Without it a legacy manifest raises KeyError
        # and every band store on disk becomes unloadable.
        obj.n_ranks = _g('n_ranks', int) if 'n_ranks' in d.files else None
        for _k in ('band_lo', 'band_hi'):
            _v = d[_k] if _k in d.files else None
            setattr(obj, _k, np.asarray(_v, np.int64) if _v is not None and np.size(_v) else None)
        obj.pml_width = int(_g('pml_width')); obj.pml_faces = tuple(_g('pml_faces'))
        obj.grid_fid = _g('grid_fid'); obj.materialgrid_fid = _g('materialgrid_fid')
        obj.source_fid = _g('source_fid')
        obj.allow_lossy = bool(_g('allow_lossy')) if 'allow_lossy' in d.files else False
        obj.variant = str(_g('variant')) if 'variant' in d.files else ''
        obj.seed_levels = int(_g('seed_levels')) if 'seed_levels' in d.files else 1   # legacy -> 1st-order
        obj.seed_trim = int(_g('seed_trim')) if 'seed_trim' in d.files else 0   # legacy -> full padded
        # legacy stores predate decimation and are dense by definition
        obj.nominal_decimate_ratio = (int(_g('nominal_decimate_ratio'))
                                     if 'nominal_decimate_ratio' in d.files else 1)
        obj.fir_radius = int(_g('fir_radius')) if 'fir_radius' in d.files else 4
        obj.fir_kind = str(_g('fir_kind')) if 'fir_kind' in d.files else 'sinc'
        obj.band_kind = str(_g('band_kind')) if 'band_kind' in d.files else 'shell'  # legacy -> shell
        obj.strip_time_derivs = (int(_g('strip_time_derivs'))
                                 if 'strip_time_derivs' in d.files
                                 and _g('strip_time_derivs') is not None else None)
        obj.strip_interior = (int(_g('strip_interior'))
                              if 'strip_interior' in d.files
                              and _g('strip_interior') is not None else None)
        obj.strip_extension = int(_g('strip_extension')) if 'strip_extension' in d.files else 0   # legacy -> 0
        obj.strip_inset = int(_g('strip_inset')) if 'strip_inset' in d.files else 0             # legacy -> 0
        obj.engine = str(_g('engine')) if 'engine' in d.files else ''            # legacy -> ''
        obj.material_folding = (str(_g('material_folding'))
                                if 'material_folding' in d.files else '')
        return obj


@dataclass
class CheckpointParams:
    """Config for revolve-style checkpointed source-wavefield reconstruction.

    Method: binomial REVOLVE checkpointing -- Griewank & Walther (2000), *Algorithm 799:
    revolve: an implementation of checkpointing for the reverse or adjoint mode of
    computational differentiation*, ACM TOMS 26(1), 19-45; applied to seismic RTM by
    Symes (2007), *Reverse time migration with optimal checkpointing*, Geophysics 72(5),
    SM213-SM221. c ~ log2(nt) checkpoints trade a modest recompute factor for a memory
    footprint that no longer scales with nt.

    Why this exists: checkpointing is the RAM/disk-bounded alternative to the boundary
    band -- instead of saving a shell at every step, the forward run captures a small
    number of full states ("checkpoints") and the adjoint recomputes between them.
    This structure is the fwd->adj contract for that route: what to capture, where,
    and in which precision. The capture/restore BEHAVIOUR lives in the engine
    executors, not here.
    """
    n_checkpoints: Optional[int] = None   # None -> executor picks a heuristic (sqrt(nt)-ish)
    backend: str = 'ram'                  # 'ram' | 'disk'
    directory: Optional[str] = None       # required when backend='disk'
    base_filename: str = 'checkpoints'
    # O113: None = follow the engine. The old default (np.float32) was read by NOTHING -- every
    # executor built its store at the engine's precision -- so a double-precision run's default
    # request declared a precision it never got (measured 2026-10-05, evidence_O113_recon_dtype/).
    # An explicit value is now checked at every entry by devito_utils.storage_request_dtype:
    # equal to the engine is accepted, anything else is refused (narrow checkpoint storage would
    # enter the replay's arithmetic and is not implemented; architect ruling O113).
    dtype: object = None
    full_psi: bool = False                # store full psi fields instead of PML-only slabs

    def __post_init__(self):
        if self.backend not in ('ram', 'disk'):
            raise ValueError(f"backend must be 'ram' or 'disk', got {self.backend!r}.")
        if self.backend == 'disk' and not self.directory:
            raise ValueError("backend='disk' requires a directory.")
        if self.n_checkpoints is not None and int(self.n_checkpoints) < 1:
            raise ValueError(f"n_checkpoints must be >= 1 (or None), got {self.n_checkpoints}.")
        # O113: keep None as None -- np.dtype(None) is float64, which would turn "follow the
        # engine" into an explicit double-precision request.
        self.dtype = None if self.dtype is None else np.dtype(self.dtype)

    def save(self, filename: str = None, overwrite: bool = False):
        """Persist the captured-checkpoint MANIFEST so ANOTHER process can reconstruct
        from the disk store.  backend='disk' only: the big buffer already lives in
        ``<directory>/ckpt_store.npy``; this writes the small ``.npz`` manifest
        (levels, slot map, store geometry) next to it.  Reload with
        ``CheckpointParams.load``; the engine reattaches the memmap on first use."""
        if self.backend != 'disk':
            raise ValueError("save() needs backend='disk' -- a 'ram' store dies with "
                             "its process.")
        st = getattr(self, '_store', None)
        if st is None:
            raise ValueError("nothing captured yet -- run fwd(checkpoint_extractions=[cp]) "
                             "first, then save().")
        import os
        fn = filename or os.path.join(self.directory, self.base_filename + '.npz')
        if os.path.exists(fn) and not overwrite:
            raise FileExistsError(f"{fn} exists; pass overwrite=True to replace it.")
        # kind -> manifest string: 'full', 'psi:<axis>', or 'raw:<d0,d1,...>' (cpml_type2
        # slab psi -- the shape travels in the manifest so the reattached store's layout
        # is a pure function of it).
        kinds = ['full' if k == 'full'
                 else (f'raw:{",".join(str(int(s)) for s in k[1])}' if k[0] == 'raw'
                       else f'psi:{k[1]}')
                 for k in st.state_kinds]
        ax_labels = sorted(st._AX)
        lv = sorted(self._slot_of)
        np.savez(
            fn,
            n_checkpoints=int(self.n_checkpoints or 0), base_filename=self.base_filename,
            directory=str(self.directory),
            # O113: no 'dtype' key any more. It recorded the REQUEST, which no executor read,
            # next to 'store_dtype' (the store's actual precision) -- two keys that disagreed by
            # default. 'store_dtype' is the one value of record (architect ruling O113).
            full_psi=bool(self.full_psi),
            levels=np.asarray(self._levels, np.int64),
            slot_levels=np.asarray(lv, np.int64),
            slots=np.asarray([self._slot_of[l] for l in lv], np.int64),
            n_slots=int(st.n_slots), state_kinds=np.asarray(kinds),
            field_shape=np.asarray(st.field_shape, np.int64),
            pml_width=int(st.pml_width), pml_faces=np.asarray(st.pml_faces),
            store_dtype=str(st.dtype), plus_extra=int(st.plus_extra),
            ax_labels=np.asarray(ax_labels),
            ax_pos=np.asarray([st._AX[l] for l in ax_labels], np.int64))
        return fn

    @classmethod
    def load(cls, filename: str):
        """Rebuild a CheckpointParams from a ``save()`` manifest.  The disk buffer is NOT
        opened here (containers stay numpy-only); the engine reattaches it lazily from
        ``_store_meta`` on the first replay/seed call."""
        z = np.load(filename, allow_pickle=False)
        # O113: the precision is the STORE's ('store_dtype'), never a manifest's legacy 'dtype'
        # key, which recorded an unread request and is ignored when present (older manifests).
        # The engine entry then checks it against its own precision like any explicit request.
        if 'dtype' in z.files and str(z['dtype']) != str(z['store_dtype']):
            import logging
            logging.getLogger(__name__).debug(
                "CheckpointParams.load: ignoring legacy manifest key dtype=%s (store_dtype=%s is "
                "the store's precision)", str(z['dtype']), str(z['store_dtype']))
        cp = cls(n_checkpoints=int(z['n_checkpoints']) or None, backend='disk',
                 directory=str(z['directory']), base_filename=str(z['base_filename']),
                 dtype=str(z['store_dtype']), full_psi=bool(z['full_psi']))
        cp._levels = [int(x) for x in z['levels']]
        cp._slot_of = {int(l): int(s) for l, s in zip(z['slot_levels'], z['slots'])}
        cp._store = None
        cp._store_meta = {
            'n_slots': int(z['n_slots']),
            'state_kinds': [str(k) for k in z['state_kinds']],
            'field_shape': tuple(int(s) for s in z['field_shape']),
            'pml_width': int(z['pml_width']),
            'pml_faces': [str(f) for f in z['pml_faces']],
            'dtype': str(z['store_dtype']), 'plus_extra': int(z['plus_extra']),
            'axis_index': {str(l): int(p) for l, p in zip(z['ax_labels'], z['ax_pos'])},
        }
        return cp


__all__ = [
    "PMLParams", "SharedWaveform", "Footprint", "FootprintGroups",
    "SimulationResult", "BoundaryBandParams", "CheckpointParams",
    "SpatialGrid", "Grid", "ModelGrid",
    "AcquisitionPhysicalSpace", "AcquisitionGridSpace",
    "WavefieldParams", "WavefieldSliceParams",
    "WavefieldFrequencyParams",
    "mpi_print", "get_mpi_rank",
]

# ---------------------------------------------------------------------------
# Legacy aliases (2026-08-15 rename, docs/NAMING_CONVENTIONS.md rule 8).
# PERMANENT: they keep every pre-rename script and every old pickle working.
# New code uses the canonical CamelCase names above.
Acquisition_MultiComponent_physical_space = AcquisitionPhysicalSpace
Acquisition_MultiComponent_GridSpace = AcquisitionGridSpace
Wavefield_MultiComponent_Params = WavefieldParams
Wavefield_MultiComponent_slices_Params = WavefieldSliceParams
Wavefield_MultiComponent_frequency_Params = WavefieldFrequencyParams
ModelGrid_MultiComponent = ModelGrid
__all__ += [
    "Acquisition_MultiComponent_physical_space", "Acquisition_MultiComponent_GridSpace",
    "Wavefield_MultiComponent_Params", "Wavefield_MultiComponent_slices_Params",
    "Wavefield_MultiComponent_frequency_Params", "ModelGrid_MultiComponent",
]
