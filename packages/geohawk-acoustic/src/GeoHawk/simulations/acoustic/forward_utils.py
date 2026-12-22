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

"""Acoustic PHYSICS for the Devito engine (architecture 2026-07-13, same standard as Maxwell).

Everything here means something in the constant-density acoustic wave equation:
the velocity/density MaterialGrid, the acoustic CPML profile builder and forward
update equations, the workspace, the initial-pressure seeding and the band geometry.
(The homogeneous analytic oracle now lives in ``acoustic/benchmark.py``.)
Engine-flavoured container subclasses
(PMLParams defaults, the periodic_flush_interval wavefield params) live here too.

Layering contract: imports containers / devito_utils / mpi_init / devito -- NEVER
an executor or the user layer.

DEDUP status (2026-07-15): PMLSubDomain / InteriorSubDomain and the point/gaussian
source + receiver builders are now the SHARED devito_utils versions (imported, not
re-implemented). `run_and_stream` stays acoustic's own on purpose: it folds the
effective-boundary band save INTO the streaming loop (band = "just another output"),
a different architecture from Maxwell/elastic's separate chunked band functions --
merging it would be a real refactor, not a de-duplication.
"""

import json
import math
import os
import time
import warnings
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union
from scipy.ndimage import zoom
from tqdm import tqdm
from devito import (
    Buffer, ConditionalDimension, Constant, Grid as DevitoGrid, Eq, Function, Ge, Inc, Le, NODE,
    Operator, SpaceDimension, SparseTimeFunction, SubDomain, TimeFunction, norm, solve)
from examples.seismic import PointSource, Receiver, TimeAxis
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, PMLParams as _PMLParams_base,
    WavefieldParams as _Wavefield_params_base, WavefieldSliceParams as _Wavefield_slices_base,
    _as_numpy)
from GeoHawk.simulations.devito_utils import (
    AnchoredPMLIncRegion, AsyncChunkReader, AsyncChunkWriter, InteriorSubDomain, PMLFieldRegion,
    PMLSubDomain, compute_cpml_1d_arrays, pin_unpaired_plus_sample)
from GeoHawk.simulations.common.forward_utils import band_receivers, boundary_band_mask, layer_max


def _load_storage_dtype(raw, default='float32'):
    """Round-trip of WavefieldParams.dtype through .npz. 'follow_engine' is the sentinel for
    None ('follow the engine'); a saved manifest predating 2026-08-25 carries a concrete name
    and keeps meaning exactly what it did."""
    import numpy as _np
    name = str(_np.asarray(raw).item()) if raw is not None else default
    return None if name == 'follow_engine' else _np.dtype(name)


@dataclass
class MaterialGrid:
    """Constant-density acoustic material model.

    velocity : np.ndarray (m/s), shape (nx, ny, nz) -- the only field the acoustic
               solver actually uses.
    density  : float OR np.ndarray (kg/m^3). Stored generally for future
               variable-density extension. A scalar (or perfectly uniform tensor) is
               kept as a Python float; a non-uniform tensor is kept as an array. The
               current acoustic CPML solver supports CONSTANT density only and will
               raise if a non-uniform density tensor is supplied.
    """
    velocity: np.ndarray
    density: Union[float, np.ndarray] = 1000.0
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))

    def __post_init__(self):
        self.velocity = np.asarray(self.velocity)
        self.shape = tuple(int(v) for v in self.velocity.shape)
        self.spacing = tuple(float(v) for v in self.spacing)
        self.origin = tuple(float(v) for v in self.origin)
        self.density = self._normalize_density(self.density)
        print(f"MaterialGrid initialized with shape: {self.shape}")
        print(f"MaterialGrid spacing: {self.spacing}, origin: {self.origin}")
        print(f"MaterialGrid density: {'constant ' + repr(self.density) if self.is_constant_density else 'variable tensor'}")

    def _normalize_density(self, density):
        """Collapse a scalar / uniform tensor to a float; keep a varying tensor as array."""
        arr = np.asarray(density)
        if arr.ndim == 0 or arr.size == 1:
            return float(arr.reshape(-1)[0])
        if arr.shape != self.shape:
            raise ValueError(f"density tensor shape {arr.shape} must match velocity shape {self.shape}.")
        if np.ptp(arr) == 0:               # perfectly uniform -> store as scalar
            return float(arr.reshape(-1)[0])
        return arr.astype(np.float64)

    @property
    def is_constant_density(self) -> bool:
        return not isinstance(self.density, np.ndarray)

    def save(self, filename: str, overwrite: bool = False):
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename) and overwrite:
            warnings.warn(f"Overwriting existing file '{filename}'.")
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            np.savez(f,
                     velocity=self.velocity,
                     density=np.asarray(self.density),
                     origin=np.asarray(self.origin, dtype=np.float64),
                     spacing=np.asarray(self.spacing, dtype=np.float64))
        print(f"MaterialGrid saved to {filename}")

    @classmethod
    def load(cls, filename: str, device=None):
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")
        with np.load(filename, allow_pickle=False) as data:
            if 'velocity' not in data.files:
                raise ValueError("Missing required key 'velocity' for MaterialGrid.")
            velocity = np.asarray(data['velocity'])
            density = np.asarray(data['density']) if 'density' in data.files else np.asarray(1000.0)
            spacing = (tuple(float(v) for v in data['spacing'].tolist())
                       if 'spacing' in data.files else (1.0, 1.0, 1.0))
            origin = (tuple(float(v) for v in data['origin'].tolist())
                      if 'origin' in data.files else (0.0, 0.0, 0.0))
        return cls(velocity=velocity, density=density, spacing=spacing, origin=origin)

    def Grid(self) -> Grid:
        """Lightweight Grid view of this material grid (nt=1, dt=0)."""
        return Grid(shape=self.shape, spacing=self.spacing, nt=1, dt=0.0, origin=self.origin)

    def pad_pml(self, pml_params: "PMLParams"):
        """Pad velocity (and a tensor density) outward with edge replication."""
        width = pml_params.width
        faces = pml_params.faces
        print(f"Padding MaterialGrid with PML width={width} on faces={faces}...")
        pad_width = (
            (width if 'x-' in faces else 0, width if 'x+' in faces else 0),
            (width if 'y-' in faces else 0, width if 'y+' in faces else 0),
            (width if 'z-' in faces else 0, width if 'z+' in faces else 0),
        )
        self.velocity = np.pad(self.velocity, pad_width=pad_width, mode='edge')
        if isinstance(self.density, np.ndarray):
            self.density = np.pad(self.density, pad_width=pad_width, mode='edge')
        self.shape = tuple(int(v) for v in self.velocity.shape)
        dx, dy, dz = self.spacing
        # GRID_ORIGIN_ABSOLUTE: the origin is the absolute position of the first node, which now
        # lies `width` cells before the model on each padded '-' face (as Grid.pad_pml; was + until 2026-10-21).
        if 'x-' in faces: self.origin = (self.origin[0] - width * dx, self.origin[1], self.origin[2])
        if 'y-' in faces: self.origin = (self.origin[0], self.origin[1] - width * dy, self.origin[2])
        if 'z-' in faces: self.origin = (self.origin[0], self.origin[1], self.origin[2] - width * dz)
        print(f"Padded shape: {self.shape}, origin: {self.origin}")

    def resample(self, target_shape: Tuple[int, int, int], method: str = 'trilinear') -> None:
        """Resample velocity (and tensor density) to a new shape; scale spacing."""
        if len(target_shape) != 3 or any(d <= 0 for d in target_shape):
            raise ValueError(f"target_shape must be 3 positive integers. Got: {target_shape}")
        order = 0 if method == 'nearest' else 1
        old_shape = tuple(int(v) for v in self.shape)
        zoom_factors = tuple(float(n) / float(o) for o, n in zip(old_shape, target_shape))
        self.spacing = tuple(float(s * (o / n)) for s, o, n in zip(self.spacing, old_shape, target_shape))
        self.velocity = zoom(self.velocity, zoom=zoom_factors, order=order, mode='nearest')
        if isinstance(self.density, np.ndarray):
            self.density = zoom(self.density, zoom=zoom_factors, order=order, mode='nearest')
        self.shape = tuple(int(v) for v in target_shape)
        print(f"Resampling complete. New spacing: {self.spacing}")


@dataclass
class PMLParams(_PMLParams_base):
    """The absorbing layer (CPML) of the constant-density acoustic engine: the shared
    ``containers.PMLParams`` with two acoustic defaults and one stricter rule.

    ``power`` is the exponent of the damping profile across the layer,
    sigma(d) = sigma_max * d**power, with d = 0 at the inner edge of the layer and d = 1 at the
    outer wall (dimensionless; ``devito_utils.compute_cpml_1d_arrays`` has the full formulas).
    A larger power keeps the damping weak for longer near the model and makes it rise steeply
    near the wall.

    Defaults that differ from the shared class: power=2.0 (the shared class has 3.0) and
    a_max=0.0 (the same value as the shared class, restated here). They are the values every
    validated acoustic run used. Width must be at least 1 (the shared class also allows 0 =
    no layer; this engine's width-0 path has not been checked).

    Pitfalls
    --------
    The default power depends on which class you build. ``AcousticDevito`` also accepts the
    shared ``GeoHawk.containers.PMLParams`` and then runs with power=3.0; the variable-density
    engine (``acoustic_vd``) and every other engine use the shared class, so their default is
    3.0 too. To compare two engines with the same absorbing layer, pass ``power`` explicitly.
    """
    power: float = 2.0
    a_max: float = 0.0

    @staticmethod
    def _validate(name: str, value) -> None:
        if name == "width" and (not isinstance(value, int) or value < 1):
            raise ValueError(f"pml width must be an int >= 1, got {value!r}.")
        _PMLParams_base._validate(name, value)


DEFAULT_PERIODIC_FLUSH_INTERVAL = 200


@dataclass
class WavefieldParams(_Wavefield_params_base):
    """Acoustic wavefield recording config: containers class + the acoustic-only
    periodic_flush_interval field (kept in the .npz wire format)."""
    periodic_flush_interval: int = DEFAULT_PERIODIC_FLUSH_INTERVAL

    def save(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            np.savez(f,
                     components=np.asarray(self.components, dtype='U8'),
                     spatial_step_interval=np.asarray(self.spatial_step_interval, dtype=np.int64),
                     directory=np.asarray(self.directory),
                     base_filename=np.asarray(self.base_filename),
                     save_format=np.asarray(self.save_format),
                     dtype=np.asarray('follow_engine' if self.dtype is None else self.dtype.name),
                     periodic_flush_interval=np.asarray(int(self.periodic_flush_interval)),
                     time_snapshot_indexes=self.time_snapshot_indexes.astype(np.int64, copy=False))
        print(f"WavefieldParams saved to {filename}")

    @classmethod
    def load(cls, filename: str):
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")
        with np.load(filename, allow_pickle=False) as data:
            return cls(
                components=[str(v) for v in data['components'].tolist()],
                spatial_step_interval=tuple(int(v) for v in data.get('spatial_step_interval', np.asarray((1, 1, 1))).tolist()),
                directory=str(np.asarray(data.get('directory', np.asarray(''))).item()),
                base_filename=str(np.asarray(data.get('base_filename', np.asarray('wavefield'))).item()),
                save_format=str(np.asarray(data.get('save_format', np.asarray('h5'))).item()),
                dtype=_load_storage_dtype(data.get('dtype')),
                periodic_flush_interval=int(np.asarray(data.get('periodic_flush_interval',
                                            np.asarray(DEFAULT_PERIODIC_FLUSH_INTERVAL))).item()),
                time_snapshot_indexes=np.asarray(data['time_snapshot_indexes'], dtype=np.int64),
            )


@dataclass
class WavefieldSliceParams(_Wavefield_slices_base):
    """Acoustic wavefield-slice recording config (see WavefieldParams)."""
    periodic_flush_interval: int = DEFAULT_PERIODIC_FLUSH_INTERVAL

    def save(self, filename: str, overwrite: bool = False):
        if not overwrite and os.path.exists(filename):
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        with open(filename, 'wb') as f:
            np.savez(f,
                     components=np.asarray(self.components, dtype='U8'),
                     spatial_step_interval=np.asarray(self.spatial_step_interval, dtype=np.int64),
                     directory=np.asarray(self.directory),
                     base_filename=np.asarray(self.base_filename),
                     save_format=np.asarray(self.save_format),
                     dtype=np.asarray('follow_engine' if self.dtype is None else self.dtype.name),
                     periodic_flush_interval=np.asarray(int(self.periodic_flush_interval)),
                     time_snapshot_indexes=self.time_snapshot_indexes.astype(np.int64, copy=False),
                     spatial_slice_indexes=np.asarray(json.dumps(self.spatial_slice_indexes)))
        print(f"WavefieldSliceParams saved to {filename}")

    @classmethod
    def load(cls, filename: str):
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")
        with np.load(filename, allow_pickle=False) as data:
            slice_dict = (json.loads(str(np.asarray(data['spatial_slice_indexes']).item()))
                          if 'spatial_slice_indexes' in data.files else {'x': [], 'y': [], 'z': []})
            return cls(
                components=[str(v) for v in data['components'].tolist()],
                spatial_step_interval=tuple(int(v) for v in data.get('spatial_step_interval', np.asarray((1, 1, 1))).tolist()),
                spatial_slice_indexes=slice_dict,
                directory=str(np.asarray(data.get('directory', np.asarray(''))).item()),
                base_filename=str(np.asarray(data.get('base_filename', np.asarray('wavefield_slice'))).item()),
                save_format=str(np.asarray(data.get('save_format', np.asarray('h5'))).item()),
                dtype=_load_storage_dtype(data.get('dtype')),
                periodic_flush_interval=int(np.asarray(data.get('periodic_flush_interval',
                                            np.asarray(DEFAULT_PERIODIC_FLUSH_INTERVAL))).item()),
                time_snapshot_indexes=np.asarray(data['time_snapshot_indexes'], dtype=np.int64),
            )


def validate_simulation_inputs(grid: Grid, materials: MaterialGrid,
                               source: Optional[AcquisitionPhysicalSpace] = None,
                               receivers: Optional[AcquisitionPhysicalSpace] = None,
                               source_wavefield_params=None,
                               record_wavefield_params=None,
                               record_wavefield_slices_params=None,
                               boundary_wavefield_params=None,
                               tol: float = 1e-6, *, model_origin=None):
    """Validate that Grid, MaterialGrid, sources/receivers and wavefield params agree.

    ``model_origin`` (keyword only) is given by the engine, which passes its PADDED grid and
    stations already in the placement frame (first node of the padded grid at 0 m): it is the
    origin of the grid the caller built. The lower bound is then the edge of the model's first
    cell, half a cell before its first node (``model_origin - grid.origin - h/2`` in that frame),
    the span of the shared refusal common.forward_utils.refuse_stations_outside_the_model (user
    ruling B1b); the upper bound stays first node + (n - 1) * spacing of the padded grid, beyond the
    grid, so the grid check decides there. None: grid and stations share one absolute
    frame, bounds [origin, origin + (n - 1) * spacing]. Sources and receivers are not part of
    the origin comparison: their coordinates are absolute (GRID_ORIGIN_ABSOLUTE)."""
    print("Validating simulation inputs...")

    def _close(t1, t2):
        return all(math.isclose(a, b, abs_tol=tol) for a, b in zip(t1, t2))

    def _same_point(t1, t2):
        # Two ORIGINS are positions in metres: they agree when they are within ``tol`` metres,
        # whatever their size. math.isclose also accepts a relative difference of 1e-9 by default,
        # and 1e-9 of a coordinate in UTM metres (5e6 m) is 5 mm -- a fraction of a GPR cell -- so
        # the relative part is switched off here (GRID_ORIGIN_ABSOLUTE r2). At origin 0 the
        # relative part was 0 anyway, so nothing changes there.
        return all(math.isclose(a, b, rel_tol=0.0, abs_tol=tol) for a, b in zip(t1, t2))

    origins = {"Grid": grid.origin, "MaterialGrid": materials.origin}
    # GRID_ORIGIN_ABSOLUTE ([ORIGIN-B3 pending review], provisional A): Source / Receivers origins are no longer
    # compared -- station coordinates are absolute, so an Acquisition left at the default origin
    # on a grid with origin != 0 is correct input, not a mismatch.
    for name, org in origins.items():
        if not _same_point(grid.origin, org):
            raise ValueError(f"Origin mismatch! Grid {grid.origin} vs {name} {org}.")

    if not _close(grid.spacing, materials.spacing):
        raise ValueError(f"Spacing mismatch! Grid {grid.spacing} vs MaterialGrid {materials.spacing}.")
    if grid.shape != materials.velocity.shape:
        raise ValueError(f"Shape mismatch! Grid {grid.shape} vs MaterialGrid velocity {materials.velocity.shape}.")

    for name, acq in [("Source", source), ("Receivers", receivers)]:
        if acq is None:
            continue
        if acq.dt is not False and not math.isclose(grid.dt, acq.dt, rel_tol=1e-5):
            raise ValueError(f"dt mismatch! Grid {grid.dt} vs {name} {acq.dt}.")
        if acq.nt is not False and grid.nt != acq.nt:
            raise ValueError(f"nt mismatch! Grid {grid.nt} vs {name} {acq.nt}.")

    # GRID_ORIGIN_ABSOLUTE: the bounds in the stations' frame (see the docstring). The model's first node
    # there is model_origin - grid.origin (= width h on a padded '-' face; the old '+'-sign padded origin
    # gave the same number, so the upper bound is unchanged). B1b (user ruling 2026-10-21): with the engine's call the lower bound is the model's first CELL edge,
    # half a cell before its first node, the same span the shared refusal refuse_stations_outside_the_model
    # uses -- so this check no longer refuses (as it did by accident before) a station in that half cell.
    _node0 = (tuple(float(grid.origin[i]) for i in range(3)) if model_origin is None else
              tuple(float(model_origin[i]) - float(grid.origin[i]) for i in range(3)))
    lo_bounds = (_node0 if model_origin is None else
                 tuple(_node0[i] - 0.5 * float(grid.spacing[i]) for i in range(3)))
    max_bounds = tuple(_node0[i] + (grid.shape[i] - 1) * grid.spacing[i] for i in range(3))
    for name, acq in [("Source", source), ("Receivers", receivers)]:
        if acq is None:
            continue
        locs = np.asarray(acq.locations)
        mn = np.min(locs, axis=0)
        mx = np.max(locs, axis=0)
        for i, ax in enumerate(['X', 'Y', 'Z']):
            if mn[i] < lo_bounds[i] - tol or mx[i] > max_bounds[i] + tol:
                raise ValueError(f"{name} out of bounds on {ax} axis "
                                 f"([{mn[i]:.4f},{mx[i]:.4f}] vs [{lo_bounds[i]:.4f},{max_bounds[i]:.4f}]).")

    for name, wp in [("source_wavefield_params", source_wavefield_params),
                     ("record_wavefield_params", record_wavefield_params),
                     ("record_wavefield_slices_params", record_wavefield_slices_params)]:
        if wp is None or getattr(wp, "time_snapshot_indexes", None) is None:
            continue
        ti = np.asarray(wp.time_snapshot_indexes, dtype=np.int64)
        if ti.size == 0:
            raise ValueError(f"{name} time_snapshot_indexes is empty.")
        # [0, nt]: index nt is the state AFTER the last step (the end state the time loop
        # produces anyway); the other five engines accept it, and the Jacobian columns need it
        # for the last sample of their increment kernels (I1, 2026-09-03). nt + 1 is refused.
        if int(np.min(ti)) < 0 or int(np.max(ti)) > grid.nt:
            raise ValueError(f"{name} snapshot index out of range [0, {grid.nt}].")

    if record_wavefield_slices_params is not None:
        axis_to_dim = {'x': 0, 'y': 1, 'z': 2}
        for axis, idxs in record_wavefield_slices_params.spatial_slice_indexes.items():
            dim_size = grid.shape[axis_to_dim[axis]]
            for idx in idxs:
                if idx < 0 or idx >= dim_size:
                    raise ValueError(f"slice index {idx} on axis '{axis}' out of range [0, {dim_size - 1}].")

    if boundary_wavefield_params is not None:
        bw = boundary_wavefield_params
        if not getattr(bw, 'directory', None):
            raise ValueError("boundary_wavefield_params.directory must be set (where to stream the band).")
        active = [s for s in grid.shape if s > 1]     # ignore invariant (size-1) axes: 1D/2D/3D
        if int(bw.band_width) >= min(active):
            raise ValueError(f"boundary band_width {bw.band_width} >= smallest active grid dim {min(active)}.")
        # (periodic_flush_interval was a field of the removed acoustic-private manifest class;
        #  the shared BoundaryBandParams bounds IO via n_chunk/max_pending instead.)

    print("All inputs validated successfully! Ready for simulation.")
    return True


# PMLSubDomain / InteriorSubDomain DEDUP (2026-07-15): the acoustic engine used its own copies,
# functionally identical to the shared devito_utils versions (the shared InteriorSubDomain with
# plus_extra=0 -- acoustic's default -- trims pml_width on both faces, exactly as before). Now
# imported from devito_utils above and re-exported (so
# `from GeoHawk.simulations.acoustic.forward_utils import PMLSubDomain, InteriorSubDomain`
# keeps working).


def compute_cpml_1d_arrays_acoustic(N: int, width: int, spacing: float,
                                    face_minus: bool, face_plus: bool,
                                    v_max: float, dt: float, power: float, R_0: float,
                                    shift: float = 0.0,
                                    kappa_max: float = 1.0, kappa_power: float = None,
                                    a_max: float = 0.0, n: float = 1.0,
                                    QC_plot: bool = False, axis_label: str = 'X'
                                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the 1-D CPML coefficient arrays (kappa, b, c) for ONE axis of the acoustic solver.

    Since 2026-08-13 this is a thin wrapper over the SHARED builder
    (`devito_utils.compute_cpml_1d_arrays`): under c_max = v_max, eps_bg = EPSILON_0 the two
    formulations are algebraically identical term by term (d0 = sigma_max/eps0, the Roden &
    Gedney recursion divides eps0 back out), so delegation changes nothing about the math and
    everything about the maintenance.

    WHY THE LOCAL COPY HAD TO GO (audit 2026-08-13, S1#1). It predated two fixes the shared
    builder received on 2026-07-12/13 and had drifted:

    * its '+' face loop was `for i in range(width)`, so the STAGGERED (shift=0.5) sample at
      j = N-width-1 -- which sits half a cell inside the sigma support -- was left at sigma = 0.
      Measured: that sample's b was EXACTLY 1.0 (a one-cell hole in the absorber at every '+'
      face) while its '-' mirror read 0.999986. On Maxwell the same bug made the '+' faces
      reflect 1.77x more than the '-' faces;
    * its arrays were float32, silently capping the boundary of an fp64 run at fp32 precision.

    Gated by test_acoustic_cpml_profile.py: bit-exact '-'/'+' mirrors (node AND half, basic AND
    CFS variants), float64 dtype, bitwise equality with the shared builder, and the specific
    innermost-'+'-sample cell the bug lived in.

    `shift` is the half-cell stagger offset: 0.0 for node-sampled fields, 0.5 for the
    half-shifted (staggered) ones. Returns three length-N float64 arrays.
    """
    EPSILON_0 = 8.8541878128e-12
    return compute_cpml_1d_arrays(N, width, spacing, face_minus, face_plus,
                                  v_max, EPSILON_0, dt, power, R_0, a_max, n,
                                  shift=shift, kappa_max=kappa_max, kappa_power=kappa_power,
                                  QC_plot=QC_plot, axis_label=axis_label)


    # The old inline body used to follow the return above; it was DEAD CODE from the
    # day this function became a delegate to the shared builder, and its references
    # to since-removed locals (kappa/b/c/apply_*) were what kept CI's F821 lint red.
    # test_acoustic_cpml_profile.py asserts bitwise equality with the shared builder,
    # so nothing behavioural lived there.


def correct_receiver_time_registration(data):
    """Undo Devito's ``p.forward`` receiver-recording convention (a +1-sample offset).

    The receiver terms interpolate ``p.forward`` (= the field one step AHEAD, p^{n+1}),
    so the raw recorded sample at index k actually holds the field at physical time
    (k+1)*dt -- a clean, deterministic +1-sample shift (measured = +0.95 dt for this
    leapfrog scheme; the source injection adds ~0). We shift each trace by +1 sample so
    sample k corresponds to physical time k*dt, with sample 0 = field at t=0 (zero for a
    source/field starting from rest). This makes absolute travel times correct (important
    for imaging/FWI) and removes the O(dt) registration error from the receiver gather.

    ``data`` has shape (nt, npoint); the shift is along the time axis (axis 0).

    FOR FREQUENCY-DOMAIN USE: the trace this returns IS the level-indexed one,
    ``out[k] = p^k``, and it is what should be transformed. The temptation is to think
    the correction is a cosmetic fix for plotting and that a frequency-domain method
    wants the raw devito trace instead; that is backwards -- the raw trace holds
    ``raw[i] = p^(i+1)`` and transforming it introduces a spurious ``exp(+i w dt)`` in
    the data while leaving any Jacobian untouched. Measured 2026-08-14: the
    level-indexed reading beats the offset one by a factor 4e4 when checked against the
    on-the-fly DFT channel at the same cell (GPR_FWI_WORKSPACE/
    jacobian_onthefly_dft_acoustic, gate G0).

    The one thing this does lose is the LAST level, ``p^nt``: ``out[0]`` is zeroed and
    everything shifts up. That is why the channel and the transformed trace agree only
    to the size of the record's tail, not to round-off -- another reason the record has
    to be long enough (see :func:`~GeoHawk.simulations.devito_utils.build_dft_accumulators`).
    """
    out = np.zeros_like(data)
    out[1:] = data[:-1]
    return out


def seed_initial_pressure(p, grid, dFD, sim_dtype):
    """Seed a standing-wave INITIAL CONDITION into the pressure field (NOT a source).

    Mirrors the role of ``devito_utils.initial_field`` in the Maxwell engine for the 2nd-order-in-time
    acoustic scheme: it pre-loads the leapfrog history so the field evolves as a known
    closed-form standing mode, which is the boundary-free reference for convergence /
    numerical-dispersion validation (see test_devito_ACM_yang2016/convergence_dispersion_3d.py).

    Activated by ``dFD['initial_field']`` (dict):
        kind      : 'plane' (default) -> travelling plane wave cos(k.x - omega t);
                    'standing'         -> product-of-sines cavity mode * cos(omega t).
        k         : (kx, ky, kz) wavevector [rad/m].
        omega     : analytic angular frequency (= v*|k|).
        amplitude : peak amplitude (default 1.0).
        phase     : spatial phase offset [rad] (default 0.0; 'plane' only).

    Seeds the two leapfrog levels (time_order=2 -> Devito default time_m=1, so the
    first computed level is p[2], read from p[1] and p[0]; both must be set):
        'plane'   : p.data[0] = A cos(k.x + phase),  p.data[1] = A cos(k.x + phase - omega dt)
        'standing': s = A prod_w sin(k_w (x_w + dx_w));  p.data[0] = s, p.data[1] = s cos(omega dt)

    NOTE: 'standing' assumes a clean Dirichlet box; the staggered two-pass operator's
    zero-halo on the auxiliary gradient field does NOT give that exactly, so the sine
    mode leaks from the walls. For boundary-free convergence/dispersion prefer 'plane'
    measured at the domain centre and windowed to before any wall reflection arrives.
    """
    spec = dFD.get('initial_field')
    if not spec:
        return
    kvec = np.asarray(spec['k'], dtype=np.float64)
    amp = float(spec.get('amplitude', 1.0))
    omega = float(spec['omega'])
    phase = float(spec.get('phase', 0.0))
    kind = spec.get('kind', 'plane')
    dt = grid.dt
    spacing = tuple(float(s) for s in grid.spacing)
    axes = [np.arange(n, dtype=np.float64) * s for n, s in zip(grid.shape, spacing)]
    mesh = np.meshgrid(*axes, indexing='ij')

    if kind == 'standing':
        s = np.full(grid.shape, amp, dtype=np.float64)
        for w in range(3):
            s *= np.sin(kvec[w] * (mesh[w] + spacing[w]))
        p.data[0] = s.astype(sim_dtype)
        p.data[1] = (s * np.cos(omega * dt)).astype(sim_dtype)
    else:  # 'plane' travelling wave cos(k.x + phase - omega t)
        kx = sum(kvec[w] * mesh[w] for w in range(3)) + phase
        p.data[0] = (amp * np.cos(kx)).astype(sim_dtype)
        p.data[1] = (amp * np.cos(kx - omega * dt)).astype(sim_dtype)


def acoustic_cpml_axis_arrays(active_shape, active_spacing, labels, pml_width, pml_faces,
                              v_max: float, dt: float, pml_params) -> dict:
    """The CPML coefficient arrays (kappa, b, c) of every ACTIVE axis, at the node and at the
    half-shifted positions: ``{axis_label: {'node': (kappa, b, c), 'half': (kappa, b, c)}}``.

    WHY THIS IS A FUNCTION OF ITS OWN (O67, 2026-09-06). The absorbing layer's recursion
    coefficient ``b`` is what the frequency-domain Jacobian needs to weight the layer cells that
    copy the model's outermost ring (the discrete coordinate stretch is ``(z - b)/(b (z - 1))``,
    derivation in ``GPR_FWI_WORKSPACE/o67_ring/O67_RING_DERIVATIVE.tex``). The engine's
    workspace used to compute these arrays inline; the Jacobian builder must use the SAME
    arrays -- a second copy of the call would silently drift from the absorber actually
    marched -- so the computation lives here and both call it. Behaviour of the workspace is
    unchanged: same calls, same order, same defaults when ``pml_params`` is None.
    """
    kp = pml_params.kappa_power if pml_params is not None else None
    kmax = pml_params.kappa_max if pml_params is not None else 1.0
    amax = pml_params.a_max if pml_params is not None else 0.0
    a_n = pml_params.n if pml_params is not None else 1.0
    power = pml_params.power if pml_params is not None else 2.0
    R0 = pml_params.R_0 if pml_params is not None else 1e-6
    out = {ax: {} for ax in labels}
    for k, ax in enumerate(labels):
        for tag, shift in [('node', 0.0), ('half', 0.5)]:
            out[ax][tag] = compute_cpml_1d_arrays_acoustic(
                active_shape[k], pml_width, active_spacing[k],
                f'{ax}-' in pml_faces, f'{ax}+' in pml_faces,
                v_max, dt, power, R0, shift=shift,
                kappa_max=kmax, kappa_power=kp, a_max=amax, n=a_n)
        # O137: freeze the unpaired '+' staggered sample (A_w at N-1/2) on every axis -- this
        # engine has no image faces, so every '+' face is a PML or a bare face.
        out[ax]['half'] = pin_unpaired_plus_sample(*out[ax]['half'])
    return out


def build_acoustic_cpml_workspace(dFD: dict, grid: Grid, materials: MaterialGrid,
                                   sources=None, sim_dtype=np.float32, stored_pw=False):
    """Build the SHARED Devito workspace (grid + subdomains + vel2 + CPML 1-D arrays + the
    pressure/gradient/CPML-memory fields) for BOTH the forward CPML operator and the reverse
    reconstruction. Pure setup, no equations.

    Generic over 1D/2D/3D (mirrors the elastic engine): every grid axis of length 1 is an INVARIANT
    axis, collapsed out of the Devito grid (a 1-point axis cannot carry an FD derivative); only the
    ACTIVE axes carry the split-Laplacian passes. With all three axes active it is bit-for-bit the
    previous 3D solver."""
    ALL = ('x', 'y', 'z')
    shape3 = tuple(int(s) for s in grid.shape)
    spacing3 = tuple(float(s) for s in grid.spacing)
    active_dims = [i for i, s in enumerate(shape3) if s > 1]
    if not active_dims:
        raise ValueError(f"grid shape {shape3} has no axis of length > 1 (a single point).")
    labels = [ALL[i] for i in active_dims]
    active_shape = tuple(shape3[i] for i in active_dims)
    active_spacing = tuple(spacing3[i] for i in active_dims)
    active_extent = tuple((s - 1) * d for s, d in zip(active_shape, active_spacing))
    dev_axis = {lab: k for k, lab in enumerate(labels)}

    pml_width = dFD.get('pml_width', 0)
    pml_faces = dFD.get('pml_faces', [])
    bad = [f for f in pml_faces if f[0] not in labels]
    if bad:
        raise ValueError(f"pml_faces {bad} sit on an INVARIANT axis (shape {shape3}); boundaries "
                         f"can only live on the active axes {sorted(labels)}.")

    mpi_print(f"Initializing {len(labels)}D acoustic Devito Grid (active axes {labels})...")
    # '+' faces are `plus_extra` cells wider than the nominal width, exactly as in maxwell and
    # elastic (2026-07-12 fix, ported to acoustic 2026-08-13): the STAGGERED A/phi sample at
    # N-width-1+1/2 sits half a cell inside the sigma support, and a strip of exactly `width`
    # leaves it outside the memory update -- measured here as an 18.5 dB '+'-vs-'-' reflection
    # asymmetry in an exactly symmetric problem. On the widened cell the NODE coefficients are
    # b=1, c=0, so the node updates there are no-ops; only the staggered fields gain the missing
    # absorption. Gated by test_acoustic_cpml_profile.py::test_acoustic_boundary_reflection_is_
    # face_symmetric.
    plus_extra = int(dFD.get('cpml_plus_extra', 1))
    # psi storage layout (D12 base configuration): 'full' = cpml_type1 (double-buffer
    # full-grid phi/psi TimeFunctions, interior carve-out + per-slab replacement eqs);
    # 'slab' = cpml_type2 (single-buffer SLAB phi/psi + whole-grid sweeps + per-axis
    # Inc corrections on middle-form regions; prototype exp6_acoustic_T2.py). A stays
    # a double-buffered TimeFunction in BOTH layouts -- it is stencil-read by the
    # divergence pass; single-buffering it is the measured split-Laplacian hazard.
    psi_layout = dFD.get('psi_layout', 'full')
    if psi_layout not in ('full', 'slab'):
        raise ValueError(f"psi_layout must be 'full' or 'slab', got {psi_layout!r}.")
    pml_sds, pml_inc_regions = [], []
    if pml_width > 0:
        for lab in labels:
            ax = dev_axis[lab]
            n_ax = active_shape[ax]
            if f'{lab}-' in pml_faces:
                pml_sds.append(PMLSubDomain(pml_width, ax, 'left'))
                pml_inc_regions.append(AnchoredPMLIncRegion(
                    f'pml_inc_{lab}_left', ax, 'left', pml_width))
            if f'{lab}+' in pml_faces:
                pml_sds.append(PMLSubDomain(pml_width + plus_extra, ax, 'right'))
                t = pml_width + plus_extra
                pml_inc_regions.append(AnchoredPMLIncRegion(
                    f'pml_inc_{lab}_right', ax, 'right', t))
    interior_sd = InteriorSubDomain(pml_width=pml_width, pml_faces=pml_faces,
                                    plus_extra=plus_extra, labels=labels)
    if psi_layout != 'slab':
        pml_inc_regions = []

    devito_grid = DevitoGrid(shape=active_shape, extent=active_extent,
                             subdomains=tuple(pml_sds + [interior_sd] + pml_inc_regions),
                             dtype=sim_dtype)
    dims = {lab: d for lab, d in zip(labels, devito_grid.dimensions)}

    t0 = sources.t0 if sources is not None else 0.0
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)
    space_order = dFD.get('FD_space_order', 2)

    # --- B. Material coefficient vel2 = v^2 (constant density => density cancels) ---
    vel2 = Function(name='vel2', grid=devito_grid, space_order=space_order, staggered=NODE)
    vel_arr = _as_numpy(materials.velocity, dtype=sim_dtype).reshape(active_shape)
    vel2.data[:] = (vel_arr ** 2)
    dt = grid.dt
    dt2 = dt * dt

    # --- C. CPML 1-D coefficient arrays, one set per ACTIVE axis (NODE + half-shift) ---
    mpi_print("Computing 1D acoustic CPML arrays...")
    pml_params = dFD.get('pml_params')
    # The damping is sized from the fastest wave INSIDE THE ABSORBING LAYER, not in the whole
    # model (CPML_LAYER_VELOCITY, user ruling 2026-10-19). The layer is a copy of the model's
    # outer ring, and only there does the damping act; a fast target deep inside the model must
    # not change it, or a run with the target and one without would have different absorbers
    # and their difference would carry a boundary-reflection residue. The time-step limit
    # still uses the whole model's maximum (Grid.check_FDTD_stability_condition).
    v_max = layer_max(vel_arr, pml_width, pml_faces, axis_labels=labels)

    def make_func(name, dim, stag, n):
        return Function(name=name, grid=devito_grid, dimensions=(dim,), staggered=stag, shape=(n,))

    kinv = {ax: {} for ax in labels}
    bco = {ax: {} for ax in labels}
    cco = {ax: {} for ax in labels}
    # The coefficient arrays come from ONE function shared with the frequency-domain
    # Jacobian builder (O67, 2026-09-06): the Jacobian's absorbing-layer weight is formed from
    # these same b arrays, and two hand-copied call sites would drift apart silently -- the
    # weight would then belong to an absorber the engine no longer marches.
    arrays = acoustic_cpml_axis_arrays(active_shape, active_spacing, labels, pml_width,
                                       pml_faces, v_max, dt, pml_params)
    for k, ax in enumerate(labels):
        d = dims[ax]
        n = active_shape[k]
        kinv[ax]['half'] = make_func(f'kinv_{ax}_half', d, d, n)
        kinv[ax]['node'] = make_func(f'kinv_{ax}_node', d, NODE, n)
        bco[ax]['half'] = make_func(f'b_{ax}_half', d, d, n)
        bco[ax]['node'] = make_func(f'b_{ax}_node', d, NODE, n)
        cco[ax]['half'] = make_func(f'c_{ax}_half', d, d, n)
        cco[ax]['node'] = make_func(f'c_{ax}_node', d, NODE, n)
        for tag in ('node', 'half'):
            k_arr, b_arr, c_arr = arrays[ax][tag]
            kinv[ax][tag].data[:] = 1.0 / k_arr
            bco[ax][tag].data[:] = b_arr
            cco[ax][tag].data[:] = c_arr

    # --- D. Fields (pressure p, gradient A, CPML memory phi/psi) -- ACTIVE axes only ---
    p = TimeFunction(name='p', grid=devito_grid, time_order=2, space_order=space_order, staggered=NODE)
    A = {ax: TimeFunction(name=f'A{ax}', grid=devito_grid, time_order=1,
                          space_order=space_order, staggered=dims[ax]) for ax in labels}
    phi = psi = None
    psi_acc = rec_of = inc_of = side_of = None
    cpml_memory_fields = []
    if psi_layout == 'slab':
        # cpml_type2: phi/psi as SINGLE-buffer slab Functions on the recursion slabs'
        # SubDimensions (T1 right-face offset; T2 phi staggered on its own slab axis
        # -> the subdim; T5 psi explicitly NODE). Their in-place recursion state
        # persists across operator applies, so the chunked drivers carry them by
        # NOT touching them.
        if len(pml_inc_regions) != len(pml_sds):
            raise ValueError("slab layout expected one pml_inc_region per pml_sds slab.")
        rec_of = {lab: [] for lab in labels}
        inc_of = {lab: [] for lab in labels}
        side_of, psi_acc = {}, {}
        dims_t = devito_grid.dimensions
        for sd, inc_sd in zip(pml_sds, pml_inc_regions):
            lab = labels[sd.axis]
            rec_of[lab].append(sd)
            inc_of[lab].append(inc_sd)
            side_of[sd] = side_of[inc_sd] = sd.side
            thick = sd.pml_width               # '+' slabs already carry +plus_extra
            parent = dims_t[sd.axis]
            rec_dim = sd.dimensions[sd.axis]
            inc_dim = inc_sd.dimensions[sd.axis]
            shp = list(active_shape); shp[sd.axis] = thick
            fdims = list(dims_t); fdims[sd.axis] = rec_dim
            fphi = Function(name=f'phi_{lab}_{sd.side[0]}', dimensions=tuple(fdims),
                            shape=tuple(shp), grid=devito_grid, space_order=space_order,
                            staggered=rec_dim)
            fpsi = Function(name=f'psi_{lab}_{sd.side[0]}', dimensions=tuple(fdims),
                            shape=tuple(shp), grid=devito_grid, space_order=space_order,
                            staggered=NODE)
            for f in (fphi, fpsi):
                f.data[:] = 0.0
            cpml_memory_fields += [fphi, fpsi]
            if sd.side == 'left':
                accs = {'phi_rec': fphi, 'phi_inc': fphi.subs(rec_dim, inc_dim),
                        'psi_rec': fpsi, 'psi_inc': fpsi.subs(rec_dim, inc_dim)}
            else:
                off = parent.symbolic_max - thick + 1
                accs = {'phi_rec': fphi.subs(rec_dim, rec_dim - off),
                        'phi_inc': fphi.subs(rec_dim, inc_dim - off),
                        'psi_rec': fpsi.subs(rec_dim, rec_dim - off),
                        'psi_inc': fpsi.subs(rec_dim, inc_dim - off)}
            psi_acc[(lab, sd.side)] = accs
    else:
        phi = {ax: TimeFunction(name=f'phi_{ax}', grid=devito_grid, time_order=1,
                                space_order=space_order, staggered=dims[ax]) for ax in labels}
        psi = {ax: TimeFunction(name=f'psi_{ax}', grid=devito_grid, time_order=1,
                                space_order=space_order, staggered=NODE) for ax in labels}
        cpml_memory_fields = [phi[a] for a in labels] + [psi[a] for a in labels]

    ws = dict(devito_grid=devito_grid, dims=dims, labels=labels, active_dims=active_dims,
                pml_sds=pml_sds, interior_sd=interior_sd,
                interior=devito_grid.subdomains['interior'], vel2=vel2, dt=dt, dt2=dt2,
                kinv=kinv, bco=bco, cco=cco, p=p, A=A, phi=phi, psi=psi,
                psi_layout=psi_layout, psi_acc=psi_acc,
                rec_of=rec_of, inc_of=inc_of, side_of=side_of,
                pml_inc_regions=pml_inc_regions,
                cpml_memory_fields=cpml_memory_fields,
                space_order=space_order, time_range=time_range, t0=t0,
                pml_width=pml_width, pml_faces=pml_faces, sim_dtype=sim_dtype,
                grid=grid, v_max=v_max, pml_params=pml_params)
    # --- the six-key workspace contract (architecture doc S7.1), levelled 2026-08-14 (S4#21).
    # These were assembled in the executor before; they are properties of the workspace, so they
    # belong here, exactly as maxwell/telegrapher have always done. `field_map` carries the
    # PRIMARY field only -- the CPML memory variables are state, not components, the same split
    # Maxwell makes between its six Yee fields and its eighteen psi. `stored_pw` is the builder
    # argument for the second equation set (the band path needs the divergence stored in its own
    # field so the reverse march's in-op band overwrite stays bit-exact time-reversible), which
    # is how Maxwell has always carried `variant='type0'|'type1'`.
    ws['field_map'] = {'p': ws['p']}
    ws['eqs'] = (acoustic_forward_eqs_type2(ws, stored_pw=stored_pw)
                 if psi_layout == 'slab' else
                 acoustic_forward_eqs(ws, stored_pw=stored_pw))
    ws['state_fields'] = [ws['p']] + list(cpml_memory_fields)
    # ('raw', shape) for the slab memory variables; 'full' otherwise. p is always 'full'
    # (a second-order ring: the checkpoint store keeps its two live frames).
    ws['state_kinds'] = ['full'] + [
        (('raw', tuple(int(x) for x in f.data.shape))
         if any(getattr(d_, 'is_Sub', False) for d_ in f.dimensions) else 'full')
        for f in cpml_memory_fields]
    # Source factor of the shared workspace contract: a pressure source f (per unit volume) enters
    # the leapfrog update as p[n+1] += dt^2 * v^2 * f. The shared injector
    # devito_utils.build_source_terms multiplies by 1/dV (dV = dx*dy*dz, the cell volume) ITSELF,
    # so this factor must NOT contain it -- the same convention as the other engines and as the
    # acoustic propagators' own `scaling_for = lambda comp: dt2 * vel2`. (Until 2026-10-07 this
    # key also divided by dV; no code read it, but passing it to build_source_terms would have
    # divided by the cell volume twice -- O151.)
    _src_scale = ws['dt2'] * ws['vel2']
    ws['scaling_for'] = lambda comp: _src_scale
    from GeoHawk.simulations.devito_utils import check_pml_layers_rank_split
    check_pml_layers_rank_split(devito_grid, ws['eqs'])        # O129
    return ws


def acoustic_forward_eqs_type2(ws, stored_pw=False):
    """:func:`acoustic_forward_eqs` restructured for SLAB phi/psi (cpml_type2; prototype
    exp6_acoustic_T2.py, machine-precision equal to the full layout).

    The full layout's per-slab REPLACEMENT equations read every axis' memory variable
    at the corners, which a slab array cannot serve. Both passes therefore become
    maxwell-style whole-grid sweeps with the 1/kappa stretch (kappa == 1 in the
    interior, so the interior arithmetic is bitwise the plain scheme) plus one signed
    Inc per memory variable on ITS OWN axis' middle-form Inc regions (T3+T4). The
    gradient intermediate A -- and P under ``stored_pw`` -- stay double-buffered
    TimeFunctions: they are stencil-read by the next pass (the measured
    split-Laplacian hazard, the acoustic analogue of Maxwell's E/H ruling)."""
    p, A = ws['p'], ws['A']
    vel2, dt2 = ws['vel2'], ws['dt2']
    kinv, bco, cco = ws['kinv'], ws['bco'], ws['cco']
    acc, side_of = ws['psi_acc'], ws['side_of']
    rec_of, inc_of = ws['rec_of'], ws['inc_of']
    dims = ws['dims']
    labels = ws['labels']

    def _d(f, ax):
        return getattr(f, 'd' + dims[ax].name)

    dp = {ax: _d(p, ax) for ax in labels}
    eqs = []
    # (1) phi recursions on the recursion slabs.
    for ax in labels:
        for sd in rec_of[ax]:
            a = acc[(ax, side_of[sd])]
            eqs.append(Eq(a['phi_rec'], bco[ax]['half'] * a['phi_rec']
                          + cco[ax]['half'] * dp[ax], subdomain=sd))
    # (2) gradient pass: WHOLE-grid stretched gradient (kappa==1 interior -> bitwise plain).
    for ax in labels:
        eqs.append(Eq(A[ax].forward, kinv[ax]['half'] * dp[ax]))
    # (3) phi corrections on the Inc regions.
    for ax in labels:
        for sd, inc_sd in zip(rec_of[ax], inc_of[ax]):
            eqs.append(Inc(A[ax].forward, acc[(ax, side_of[sd])]['phi_inc'], subdomain=inc_sd))

    dA = {ax: _d(A[ax].forward, ax) for ax in labels}
    # (4) psi recursions (read the completed A.forward: a TimeFunction, level-safe).
    for ax in labels:
        for sd in rec_of[ax]:
            a = acc[(ax, side_of[sd])]
            eqs.append(Eq(a['psi_rec'], bco[ax]['node'] * a['psi_rec']
                          + cco[ax]['node'] * dA[ax], subdomain=sd))

    if not stored_pw:
        # (5) p pass: WHOLE-grid stretched divergence leapfrog + (6) per-axis psi Inc.
        term = kinv[labels[0]]['node'] * dA[labels[0]]
        for ax in labels[1:]:
            term = term + kinv[ax]['node'] * dA[ax]
        eqs.append(Eq(p.forward, 2.0 * p - p.backward + dt2 * vel2 * term))
        for ax in labels:
            for sd, inc_sd in zip(rec_of[ax], inc_of[ax]):
                eqs.append(Inc(p.forward, dt2 * vel2 * acc[(ax, side_of[sd])]['psi_inc'],
                               subdomain=inc_sd))
    else:
        # (5') STORE Pw: whole-grid stretched divergence + per-axis psi Inc into P,
        #      then (6') the p-update is the PLAIN SUM of P (band-save / reverse-symmetric,
        #      exactly as in the full layout).
        if 'P' not in ws:
            ws['P'] = {ax: TimeFunction(name=f'P{ax}', grid=ws['devito_grid'], time_order=1,
                                        space_order=ws['space_order'], staggered=NODE)
                       for ax in labels}
        P = ws['P']
        for ax in labels:
            eqs.append(Eq(P[ax].forward, kinv[ax]['node'] * dA[ax]))
        for ax in labels:
            for sd, inc_sd in zip(rec_of[ax], inc_of[ax]):
                eqs.append(Inc(P[ax].forward, acc[(ax, side_of[sd])]['psi_inc'],
                               subdomain=inc_sd))
        eqs.append(Eq(p.forward, 2.0 * p - p.backward
                      + dt2 * vel2 * sum(P[ax].forward for ax in labels)))
    return eqs


def acoustic_forward_eqs(ws, stored_pw=False, extra_rhs=None):
    """Forward CPML equations (staggered split-Laplacian), generic over 1D/2D/3D (sums over the
    ACTIVE axes only). Default = PINLINE (divergence folded into the p-update). ``stored_pw=True``
    stores the divergence `Pw=d_w Aw` in its own Eq and the p-update is a PLAIN SUM of `Pw` -- used
    ONLY on the effective-boundary save path (the reverse's in-op band overwrite needs a plain sum
    to stay bit-exact time-reversible). Creates `ws['P']` when stored_pw.

    ``extra_rhs`` adds a term to the p-update on EVERY subdomain. It exists for the streaming
    Born field, whose update is this same scheme plus the scattering source; passing None (the
    default) reproduces the previous equations symbol for symbol, so every existing caller is
    unaffected."""
    p, A, phi, psi = ws['p'], ws['A'], ws['phi'], ws['psi']
    vel2, dt2 = ws['vel2'], ws['dt2']
    kinv, bco, cco = ws['kinv'], ws['bco'], ws['cco']
    pml_sds, interior = ws['pml_sds'], ws['interior']
    dims, devito_grid, so = ws['dims'], ws['devito_grid'], ws['space_order']
    labels = ws['labels']

    def _d(f, ax):
        return getattr(f, 'd' + dims[ax].name)

    dp = {ax: _d(p, ax) for ax in labels}
    eqs = []
    # --- (1) Phi memory + (2) Aw first-derivative (gradient) pass ---
    for sd in pml_sds:                           # Phi memory, PML subdomains only
        ax = labels[sd.axis]
        eqs.append(Eq(phi[ax].forward, bco[ax]['half'] * phi[ax] + cco[ax]['half'] * dp[ax], subdomain=sd))
    for ax in labels:                            # interior: gradient x 1/kappa_half (O137)
        # kinv_half == 1.0 everywhere in the interior EXCEPT at the pinned unpaired '+' sample
        # (N-1/2, see devito_utils.pin_unpaired_plus_sample), which lies in this subdomain when
        # the '+' face is BARE; x*1.0 is exact, so the product is bitwise the plain gradient
        # everywhere else.
        eqs.append(Eq(A[ax].forward, kinv[ax]['half'] * dp[ax], subdomain=interior))
    for sd in pml_sds:                           # PML: stretched gradient + memory
        for ax in labels:
            eqs.append(Eq(A[ax].forward, kinv[ax]['half'] * dp[ax] + phi[ax].forward, subdomain=sd))

    # Derivative of Aw back onto the node grid (reads the freshly-staged A.forward).
    dA = {ax: _d(A[ax].forward, ax) for ax in labels}

    # --- (3) Psi memory (divergence-pass CPML) ---
    for sd in pml_sds:
        ax = labels[sd.axis]
        eqs.append(Eq(psi[ax].forward, bco[ax]['node'] * psi[ax] + cco[ax]['node'] * dA[ax], subdomain=sd))

    xtra = 0 if extra_rhs is None else extra_rhs
    if not stored_pw:
        # --- (4)+(5) PINLINE: divergence folded into the leapfrog p-update ---
        eqs.append(Eq(p.forward, 2.0 * p - p.backward + dt2 * vel2 * sum(dA[ax] for ax in labels)
                      + xtra, subdomain=interior))
        for sd in pml_sds:
            term = sum(kinv[ax]['node'] * dA[ax] + psi[ax].forward for ax in labels)
            eqs.append(Eq(p.forward, 2.0 * p - p.backward + dt2 * vel2 * term + xtra,
                          subdomain=sd))
    else:
        # --- (4) STORE Pw, then (5) p-update is a PLAIN SUM of Pw (band-save / reverse-symmetric) ---
        if 'P' not in ws:
            ws['P'] = {ax: TimeFunction(name=f'P{ax}', grid=devito_grid, time_order=1,
                                        space_order=so, staggered=NODE) for ax in labels}
        P = ws['P']
        for ax in labels:                        # interior: plain divergence
            eqs.append(Eq(P[ax].forward, dA[ax], subdomain=interior))
        for sd in pml_sds:                       # PML: stretched divergence + memory
            for ax in labels:
                eqs.append(Eq(P[ax].forward, kinv[ax]['node'] * dA[ax] + psi[ax].forward, subdomain=sd))
        eqs.append(Eq(p.forward, 2.0 * p - p.backward
                      + dt2 * vel2 * sum(P[ax].forward for ax in labels) + xtra))
    return eqs


def boundary_wavefield_mask(shape, pml_width, band_width):
    """The effective-boundary band mask. DEDUP (2026-07-15): delegates to the shared, ndim-generic
    ``devito_utils.boundary_band_mask`` (was a verbatim 3D copy). Kept as a thin alias so the
    existing acoustic call sites read unchanged; ``shape`` may now be the collapsed 1D/2D shape."""
    return boundary_band_mask(shape, pml_width, band_width)


# Legacy aliases for the acoustic-local subclasses (2026-08-15 rename,
# docs/NAMING_CONVENTIONS.md rule 8). PERMANENT.
Wavefield_MultiComponent_Params = WavefieldParams


Wavefield_MultiComponent_slices_Params = WavefieldSliceParams


__all__ = [
    'MaterialGrid', 'PMLParams', 'DEFAULT_PERIODIC_FLUSH_INTERVAL', 'WavefieldParams',
    'WavefieldSliceParams', 'validate_simulation_inputs', 'PMLSubDomain', 'InteriorSubDomain',
    'compute_cpml_1d_arrays_acoustic', 'acoustic_cpml_axis_arrays',
    'correct_receiver_time_registration', 'seed_initial_pressure', 'build_acoustic_cpml_workspace',
    'acoustic_forward_eqs', 'boundary_wavefield_mask',
]
