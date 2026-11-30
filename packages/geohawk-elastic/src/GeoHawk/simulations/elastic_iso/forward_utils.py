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

"""Physics of the elastic engine: P and S waves in a solid, solved as the first-order
velocity-stress system on a staggered grid, with a CPML absorbing layer.

This file is the "physics layer" of the elastic engine. It says WHAT is solved: the material
models (isotropic and VTI), how the materials are averaged onto the staggered grid, the update
equations, the absorbing layer (CPML) and how sources enter. The time loops that run it are in
forward_propagators.py of this folder, and the class you call is ElasticDevito in forward.py.
The words are explained in docs/GLOSSARY.md (for example *staggered grid*, *Lamé parameters*,
*CPML*).

Physics
-------
Unknowns: the particle velocity v = (vx, vy, vz) in m/s and the symmetric stress tensor tau
(txx, tyy, tzz, txy, txz, tyz) in Pa: nine fields. Newton's law and Hooke's law, written as
rates (Virieux 1986):

    rho * dv_i/dt   = sum_j d(tau_ij)/dx_j + f_i            (momentum: force per volume)
    d(tau_ij)/dt    = sum_kl C_ijkl * d(v_k)/dx_l            (Hooke's law, as stress rate)

    rho   density, kg/m^3 (the code uses the buoyancy b = 1/rho, m^3/kg)
    C     stiffness, Pa. Isotropic: lambda + 2 mu on the diagonal, lambda off it, mu for
          shear, with mu = rho * vs^2 and lambda = rho * (vp^2 - 2 vs^2).
          VTI: five stiffnesses c11, c13, c33, c44, c66 (Voigt notation; c12 = c11 - 2 c66).

For example (isotropic):

    dvx/dt  = b * ( dtxx/dx + dtxy/dy + dtxz/dz )
    dtxx/dt = (lambda + 2 mu) * dvx/dx + lambda * (dvy/dy + dvz/dz)
    dtxy/dt = mu * ( dvx/dy + dvy/dx )

Staggered grid (see glossary: *staggered grid*). The normal stresses sit on the grid nodes;
each velocity component is shifted half a cell along its own axis (vx at x + dx/2); each shear
stress is shifted half a cell along both of its axes (txy at x + dx/2, y + dy/2). Then every
derivative in the equations is a centred difference landing exactly where it is needed
(FIELD_STAGGER below lists the shifts).

Time stepping (leapfrog): within one step, first all velocities are updated from the current
stresses, then all stresses from the NEW velocities:

    v[n+1/2]  = v[n-1/2] + dt * b * (div tau)[n]
    tau[n+1]  = tau[n]   + dt * C : (grad v)[n+1/2]

Materials between nodes. A velocity point lies between two nodes, a shear-stress point between
four. The density there is the ARITHMETIC mean of the neighbouring nodes (then inverted to get b),
the shear modulus the HARMONIC mean (see build_staggered_material_functions for why).

CPML absorbing layer (see glossary: *CPML*, *memory variable*). Inside the layer each spatial
derivative d/dw is replaced by the stretched derivative (1/kappa) * d/dw + psi, where psi is a
memory variable: a running, exponentially fading sum of the past values of that derivative,
updated each step as psi <- b * psi + c * d/dw. This is a damped convolution in time; it makes
the outgoing wave decay with depth into the layer, without a reflection at the layer's inner
edge. In 3-D there are 18 memory variables: one for each derivative in the velocity updates
(3 velocities x 3 axes = 9), one per axis for dv_w/dw, shared by the three normal stresses
(3), and one for each derivative in the shear-stress updates (3 shear stresses x 2 = 6).

Sources: 'fx', 'fy', 'fz' are point forces (added to a velocity, with factor dt * b / dV);
'p' is an explosion (subtracted from the three normal stresses, factor dt / dV: compression
is negative stress); 'Mxx' ... 'Myz' are moment-tensor components (subtracted from one
stress each, factor dt / dV). dV = dx * dy * dz is the cell volume.

Dimensions: one code path for 1-D, 2-D and 3-D. An axis of length 1 is dropped and every
derivative along it vanishes; in 2-D (x-z) the nine equations then split by themselves into
P-SV waves and SH waves. There is no free surface in this engine. A face with a CPML layer
absorbs; a face without one is not a clean boundary.

Contents
--------
MaterialGrid, load_elastic_isotropic_material   the isotropic material model and its file reader
build_staggered_material_functions      the material coefficients at each field's position
seed_elastic_plane_wave                 start a run from an exact plane-wave mode
compute_cpml_1d_arrays_elastic          CPML coefficients kappa, b, c along one axis
FIELD_STAGGER, BW_COMPS, MOMENT_COMPONENTS, SOURCE_COMPONENTS, RECEIVER_COMPONENTS
                                        the field names and their grid positions
lattice_offset, check_on_component_lattice, refuse_off_lattice_for_differentiation
                                        where a source or receiver of each component must sit
build_elastic_cpml_workspace            builds the grid, fields, coefficients and equations
elastic_forward_eqs, elastic_forward_eqs_type2   the update equations (two storage layouts)
validate_simulation_inputs              checks positions and component names
(the Born, reconstruction and gradient helpers live in those capability files of this folder)

Why it is done this way
-----------------------
The velocity-stress form needs only first derivatives, which a staggered grid evaluates
compactly and accurately, and it accepts fluid cells (vs = 0) in the same code.
The CPML also acts naturally on first derivatives. Isotropy is the special case of VTI
(c11 = c33, c12 = c13, c44 = c66), so one set of equations serves both material models.

References
----------
Virieux (1986), Geophysics 51(4), 889 -- velocity-stress staggered scheme.
Graves (1996), BSSA 86(4), 1091 -- 3-D staggered grid and material averaging (arithmetic rho,
    harmonic mu).
Komatitsch & Martin (2007), Geophysics 72(5), SM155 -- unsplit convolutional PML.
Roden & Gedney (2000), Microwave Opt. Technol. Lett. 27(5), 334 -- the b/c recursion.

Notes for maintainers
---------------------
Architecture standard of 2026-07-13 (same as Maxwell and acoustic). The authoritative
mathematics lives in the engine's design documents, kept outside this repository (the VTI one
is "Part I"; its equation numbers are the "eq. (N)" quoted below); the implementation follows
them line by line -- change the document first, then the code. (An older version of this docstring described the engine as "3D isotropic"; the code is
1-D/2-D/3-D, isotropic and VTI.)

Layering rule: imports containers / devito_utils / mpi_init / devito -- NEVER an executor or
the user layer. The CPML geometry (PML subdomains + the non-overlapping staircase with the
plus_extra '+'-face fix) comes from the SHARED devito_utils layer: this engine carries the
2026-07-12 '+'-face correction from day one.
"""

import math
import os
import warnings
import numpy as np
from typing import Optional, Tuple, Union
from collections import namedtuple
from dataclasses import dataclass, field
from pathlib import Path
from devito import Grid as DevitoGrid, Eq, Function, Inc, NODE, TimeFunction
from GeoHawk.mpi_init import get_mpi_rank, mpi_print
from GeoHawk.containers import Grid, MATERIAL_MODEL_KEY, PMLParams, _as_numpy, read_material_model
from GeoHawk.simulations.common.forward_utils import layer_max
from GeoHawk.simulations.devito_utils import (
    AnchoredPMLIncRegion, InteriorSubDomain, PMLFieldRegion, PMLSubDomain, avg2,
    build_pml_field_regions, material_at_stagger, pin_unpaired_plus_sample)


@dataclass
class MaterialGrid:
    """An isotropic elastic rock model, given the way geophysicists measure it: vp, vs and density.

    Velocity models and well logs come as vp / vs / rho, so that is what is stored. The Lame parameters that the equations use are DERIVED from them on access:

        mu       = rho * vs**2                    shear modulus, Pa
        lambda   = rho * (vp**2 - 2 vs**2)        Pa  (needs vp >= sqrt(2) vs, enforced)
        buoyancy = 1 / rho                        m^3/kg

    and the stiffness view c11 = c33 = lambda + 2 mu, c12 = c13 = lambda, c44 = c66 = mu, which
    lets the same equations serve this class and MaterialGridVTI.

    Parameters
    ----------
    vp, vs : numpy.ndarray, m/s, shape (nx, ny, nz)
        P and S velocities. vp > 0; vs >= 0, and vs = 0 means a fluid cell.
    rho : numpy.ndarray, kg/m^3, same shape
        Density, > 0.
    spacing, origin : tuples of 3 floats, m
        Grid spacing and the position of node (0, 0, 0). Defaults (1, 1, 1) and (0, 0, 0).

    Raises
    ------
    ValueError
        If the shapes differ, vp or rho is not positive, vs is negative, or vp**2 < 2 vs**2
        somewhere (lambda would be negative).

    Pitfalls
    --------
    ``velocity`` (= vp) is what the stability (CFL) check reads; the numerical-dispersion check
    must instead get the SLOWEST speed (``velocity_min``: vs, or vp in a fluid cell), because
    the slowest wave has the shortest wavelength.

    Notes for maintainers
    ---------------------
    vp / vs / rho as the stored parameterisation is a user decision.
    """
    vp: np.ndarray                      # P velocity (m/s), shape (nx, ny, nz)
    vs: np.ndarray                      # S velocity (m/s), same shape
    rho: np.ndarray                     # density (kg/m^3), same shape
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0))
    #: The engine folder that marches this material (ENGINE-SPLIT elastic, user ruling 2026-10-16): the engine
    #: class checks it, so an isotropic rock cannot reach the VTI engine class by mistake, nor the reverse.
    #: A class constant, not a dataclass field (no type annotation): it is not stored in the .npz file.
    ENGINE_PACKAGE = 'elastic_iso'

    def __post_init__(self):
        self.vp = np.asarray(self.vp)
        self.vs = np.asarray(self.vs)
        self.rho = np.asarray(self.rho)
        if not (self.vp.shape == self.vs.shape == self.rho.shape):
            raise ValueError("vp, vs and rho must share one shape.")
        if np.any(self.vp <= 0) or np.any(self.rho <= 0):
            raise ValueError("vp and rho must be strictly positive.")
        if np.any(self.vs < 0):
            raise ValueError("vs must be non-negative (vs=0 = fluid).")
        # lambda >= 0  <=>  vp >= sqrt(2) vs : anything else is an unphysical isotropic solid.
        if np.any(self.vp ** 2 < 2.0 * self.vs ** 2):
            raise ValueError("vp**2 < 2*vs**2 somewhere: lambda would be negative "
                             "(unphysical isotropic material). Check the model.")
        self.shape = tuple(int(v) for v in self.vp.shape)
        self.spacing = tuple(float(v) for v in self.spacing)
        self.origin = tuple(float(v) for v in self.origin)
        mpi_print(f"Elastic MaterialGrid: shape={self.shape} spacing={self.spacing} "
                  f"vp=[{self.vp.min():.4g},{self.vp.max():.4g}] "
                  f"vs=[{self.vs.min():.4g},{self.vs.max():.4g}] "
                  f"rho=[{self.rho.min():.4g},{self.rho.max():.4g}]")

    # ---- derived Lame fields (computed on access; never stored on disk) ----
    @property
    def velocity(self) -> np.ndarray:
        """Fastest wave speed field (= vp): what the shared CFL bound duck-types."""
        return self.vp

    @property
    def mu(self) -> np.ndarray:
        """Shear modulus mu = rho * vs**2, Pa."""
        return self.rho * self.vs ** 2

    @property
    def lam(self) -> np.ndarray:
        """Lame's first parameter lambda = rho * (vp**2 - 2 vs**2), Pa."""
        return self.rho * (self.vp ** 2 - 2.0 * self.vs ** 2)

    @property
    def buoyancy(self) -> np.ndarray:
        """Buoyancy b = 1 / rho, m^3/kg (the coefficient of the velocity update)."""
        return 1.0 / self.rho

    # ---- persistence (same .npz style as the other engines) ----
    def save(self, filename: str, overwrite: bool = False):
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(f"File '{filename}' already exists. Save aborted.")
        elif os.path.exists(filename):
            warnings.warn(f"Overwriting existing file '{filename}'.")
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        np.savez(filename, **{MATERIAL_MODEL_KEY: np.asarray(MATERIAL_MODEL_ISOTROPIC)},
                 vp=self.vp, vs=self.vs, rho=self.rho,
                 spacing=np.asarray(self.spacing, dtype=np.float64),
                 origin=np.asarray(self.origin, dtype=np.float64))
        mpi_print(f"Elastic MaterialGrid saved to {filename}")

    @classmethod
    def load(cls, filename: str):
        """Read an ISOTROPIC elastic material (vp, vs, rho) saved by ``save``.

        The file's ``material_model`` label says what it holds. A file without the label was written before
        2026-08-11 and is isotropic; a labelled isotropic file is read the same way. A VTI or a TTI file
        (labels 'elastic_vti', 'elastic_tti': five or 21 stiffnesses, not vp / vs) is refused with a
        ValueError that says which kind the file is and which function reads it -- the same text as
        load_elastic_isotropic_material (user ruling 2026-10-24; before, this failed with a bare
        KeyError('vp')). Every file this method read before is still read: a file with another label
        that does hold vp, vs and rho loads as before (load_elastic_isotropic_material refuses it)."""
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")
        with np.load(filename, allow_pickle=False) as d:
            label = read_material_model(d, None)          # None: the file has no material_model key
            if label in _READER_OF_LABEL and label != MATERIAL_MODEL_ISOTROPIC:   # a VTI or TTI file
                raise _wrong_material_label(filename, label, 'MaterialGrid.load', MATERIAL_MODEL_ISOTROPIC)
            return cls(vp=np.asarray(d['vp']), vs=np.asarray(d['vs']), rho=np.asarray(d['rho']),
                       spacing=tuple(float(v) for v in d['spacing']),
                       origin=tuple(float(v) for v in d['origin']))

    def pad_pml(self, pml_params: "PMLParams"):
        """Grow the model OUTWARD by the PML width (edge-replicate), same contract as the
        other engines: pass the PHYSICAL INTERIOR, never pre-pad."""
        width = pml_params.width
        faces = pml_params.faces
        if width <= 0 or not faces:
            return
        pads = []
        for ax, lab in enumerate(('x', 'y', 'z')):
            pads.append((width if f'{lab}-' in faces else 0,
                         width if f'{lab}+' in faces else 0))
        self.vp = np.pad(self.vp, pads, mode='edge')
        self.vs = np.pad(self.vs, pads, mode='edge')
        self.rho = np.pad(self.rho, pads, mode='edge')
        self.shape = tuple(int(v) for v in self.vp.shape)
        mpi_print(f"Elastic MaterialGrid padded to {self.shape} (width={width}, faces={faces})")

    def scale_velocity(self, factor: float):
        """Multiply EVERY wave speed by ``factor`` in place (post-stack RTM's half velocity).

        Isotropic: scale vp and vs; lambda and mu are properties of them, so both fall by
        factor^2 and both speeds scale by exactly ``factor``. Scaling only vp would misplace
        every S-related event. The VTI class implements the same rule by scaling the
        stiffnesses by factor^2, which leaves epsilon/delta/gamma unchanged.

        Notes for maintainers
        ---------------------
        Divergence D-14 (VTI scale_velocity scales the stiffnesses).
        """
        f = float(factor)
        self.vp = np.asarray(self.vp) * f
        self.vs = np.asarray(self.vs) * f

    # ---- the stiffness view (added 2026-08-11 with VTI) --------------------------------------
    # ONE constitutive code path serves both material models (VTI decision 1): the workspace
    # builder consumes stiffnesses and never asks which class it was handed. Isotropy is the
    # degenerate case c11 = c33 = lambda + 2 mu, c13 = c12 = lambda, c44 = c66 = mu (VTI
    # derivation, eq. 9). These are DERIVED properties; nothing about vp/vs/rho storage changes.
    @property
    def c11(self):
        return self.lam + 2.0 * self.mu

    c33 = c11

    @property
    def c13(self):
        return self.lam

    c12 = c13

    @property
    def c44(self):
        return self.mu

    c66 = c44

    @property
    def velocity_min(self):
        """Slowest wave speed, for the numerical-dispersion guardrail: vs, except where vs = 0
        (a fluid cell), where the shortest wavelength is set by vp instead."""
        vs = np.asarray(self.vs)
        vp = np.asarray(self.vp)
        return np.where(vs > 0, vs, vp)


#: This engine's two material models, as they appear in ``containers.MATERIAL_MODEL_KEY``. The
#: KEY and the "absent means the original model" rule are the cross-engine wire-format contract
#: and live in containers.py; these VALUES and the read/write code are elastic physics and live
#: here, because containers.py is physics-agnostic and cannot name a stiffness tensor.
MATERIAL_MODEL_ISOTROPIC = 'elastic_isotropic'


MATERIAL_MODEL_VTI = 'elastic_vti'


#: Who reads each elastic material label of the .npz vocabulary (MATERIAL_MODEL_KEY), as TEXT for the
#: refusal messages of the two loaders below and in elastic_vti/forward_utils.py. Nothing is imported
#: from this table: the isotropic package must never import the VTI or TTI package (they build on it).
_READER_OF_LABEL = {
    MATERIAL_MODEL_ISOTROPIC: "load_elastic_isotropic_material() in GeoHawk.simulations.elastic_iso.forward_utils",
    MATERIAL_MODEL_VTI: ("load_elastic_vti_material() in GeoHawk.simulations.elastic_vti.forward_utils "
                         "(distribution geohawk-elastic-vti)"),
    'elastic_tti': ("MaterialGridTTI.load() in GeoHawk.simulations.elastic_tti.forward_utils "
                    "(distribution geohawk-elastic-tti)"),
}


def _wrong_material_label(filename, kind, loader, accepted, labelled=True):
    """The ValueError a loader raises for a file whose label it does not read: it says what the file
    declares, what this loader reads, and which reader to use -- or, for a label no elastic engine
    knows, lists the labels that exist and who reads each.

    `labelled` says whether the file itself carries the ``material_model`` key. Only a file WITHOUT the key
    is told the rule that made it isotropic (no key = written before 2026-08-11 = isotropic); a file that
    names its material is quoted as it is, without that rule (a reviewer found the rule printed for labelled
    files too, which reads as if the label had been ignored)."""
    if labelled:
        head = f"{filename} holds material_model={kind!r}, but {loader}() reads only {accepted!r} files."
    else:
        head = (f"{filename} has no material_model key, so it counts as material_model={kind!r} (the format "
                f"before 2026-08-11), but {loader}() reads only {accepted!r} files.")
    if kind in _READER_OF_LABEL:
        return ValueError(f"{head} Read this file with {_READER_OF_LABEL[kind]}.")
    known = '; '.join(f"{k!r}: {v}" for k, v in _READER_OF_LABEL.items())
    return ValueError(f"{head} {kind!r} is not a label of GeoHawk's elastic engines; the known labels "
                      f"and their readers are {known}.")


def load_elastic_isotropic_material(filename: str):
    """Load an ISOTROPIC elastic material model (MaterialGrid: vp, vs, rho) from a .npz file.

    The file says which material it holds in its ``material_model`` key; a file without the key
    was written before the VTI work (2026-08-11) and is isotropic by definition. Any other label
    is refused (ValueError) with a message that names the reader for that label: a VTI file
    ('elastic_vti': five stiffnesses and rho) is read by ``load_elastic_vti_material`` in
    simulations/elastic_vti/forward_utils.py, a tilted 'elastic_tti' file by MaterialGridTTI.load.

    Why each package reads only its own kind (ELASTIC-LOADER-SPLIT, user ruling 2026-10-24): the
    VTI package is built ON TOP of this one (it reuses these update equations), so this package
    must never import it -- otherwise an isotropic-only release would carry a reference to a
    package it does not ship. And nothing in this package could use a VTI material anyway:
    ElasticDevito marches only a MaterialGrid."""
    if not Path(filename).exists():
        raise FileNotFoundError(f"File not found: {filename}")
    label = read_material_model(filename, None)          # None: the file has no material_model key
    kind = MATERIAL_MODEL_ISOTROPIC if label is None else label
    if kind == MATERIAL_MODEL_ISOTROPIC:
        return MaterialGrid.load(filename)
    raise _wrong_material_label(filename, kind, 'load_elastic_isotropic_material', MATERIAL_MODEL_ISOTROPIC,
                                labelled=label is not None)


#: The stiffness coefficient each normal-stress update multiplies onto each velocity gradient,
#: Part I eq. (19)-(21). Row = the stress being updated, column = the axis differentiated.
#: Isotropy is the degenerate case c11 = c33 and c12 = c13, which is why one code path serves
#: both material models.
_DIAG_STIFFNESS = {
    'txx': {'x': 'c11', 'y': 'c12', 'z': 'c13'},
    'tyy': {'x': 'c12', 'y': 'c11', 'z': 'c13'},
    'tzz': {'x': 'c13', 'y': 'c13', 'z': 'c33'},
}


#: Which stiffness governs each shear stress, Part I eq. (22)-(24). The three staggered slots
#: already exist in the isotropic engine (mu harmonically averaged onto three different
#: half-node positions); VTI only fills them differently. Getting c44 and c66 the wrong way
#: round here produces a perfectly plausible wavefield -- gate G1.5 and G2.3/G2.4 exist for it.
_SHEAR_STIFFNESS = {'txy': 'c66', 'txz': 'c44', 'tyz': 'c44'}


def build_staggered_material_functions(materials, devito_grid, labels, active_shape,
                                       stagger_of, so, sim_dtype, name_prefix=''):
    """Compute the material coefficients at the exact position of each field on the staggered grid.

    Physics
    -------
    The materials are given on the grid nodes, but a velocity sits half a cell between two
    nodes and a shear stress between four. Each update needs the material at ITS OWN position,
    and the right kind of average depends on the physics:

    * Density, ARITHMETIC mean (Graves 1996): a velocity point is the centre of a small volume
      that straddles the two neighbouring nodes; the mass of that volume is the sum of the two
      halves, so its density is the plain average (rho1 + rho2) / 2. The buoyancy used in the
      update is b = 1 / (that mean).
    * Shear modulus (c44 or c66; mu when isotropic), HARMONIC mean over the neighbours
      (1 / mean(1/c)): across an interface the traction is continuous and the strain is shared
      between the two sides, like two springs in series, so it is the compliance 1/c that
      averages. Fluid cells (c = 0) are handled specially, see Pitfalls.
    * Normal-stress stiffnesses (c11, c12, c13, c33): the normal stresses sit on the nodes, so
      no averaging is needed.

    Parameters
    ----------
    materials : MaterialGrid or MaterialGridVTI
        Read only through rho, c11, c12, c13, c33, c44, c66 (Pa, kg/m^3).
    devito_grid : devito.Grid
        The grid of the active axes.
    labels : tuple of str
        Active axis names, e.g. ('x', 'z').
    active_shape : tuple of int
        Shape of the active grid.
    stagger_of : function
        Maps a tuple of axis names to the Devito staggering of a field shifted along them.
    so : int
        Space order of the finite differences.
    sim_dtype : numpy dtype
        Simulation precision.
    name_prefix : str
        Prefix for the Devito array names (default '').

    Returns
    -------
    dict with keys
        'buoy'   {'x'|'y'|'z': buoyancy at the vx / vy / vz points}, m^3/kg;
        'shear'  {'txy'|'txz'|'tyz': c66 / c44 / c44 at that shear-stress point}, Pa;
        'stiff'  {'txx'|'tyy'|'tzz': {axis: stiffness}}, Pa, the coefficient of d(v_axis)/d(axis)
                 in that normal-stress update (see _DIAG_STIFFNESS).

    Pitfalls
    --------
    * Fluid cells (shear stiffness 0). A shear point gets stiffness 0 as soon as ONE of its
      neighbouring nodes is fluid, because a fluid cannot carry shear traction (see the inner
      helper ``harmonic`` below for the formula and an example: [c, 0, 0, c] along one axis
      gives [0, 0, 0, c]).
    * The last node along an axis has no right-hand neighbour and keeps its node value
      (see devito_utils.avg2). It lies on the outer wall of the grid.

    Notes for maintainers
    ---------------------
    The ONE place staggered material coefficients are built (divergence D-16).

    Before 2026-08-11 this code existed twice -- once in the workspace, once in the reverse
    operator -- as near-identical copies. Converting only one to VTI would have left the reverse
    march isotropic while the forward was anisotropic, and the symptom would have been a
    band-reconstruction error that looks like a tolerance problem rather than a missing
    conversion. Both call sites now go through here.

    Consumes only the DERIVED stiffness interface (c11, c12, c13, c33, c44, c66, rho), which both
    MaterialGrid and MaterialGridVTI expose, so there is no branch on the material class.

    Returns ``dict(buoy, shear, stiff)``:
      ``buoy[lab]``       1/rho, arithmetically averaged onto that velocity point (Graves 1996)
      ``shear[tau]``      c66 / c44 / c44, HARMONICALLY averaged onto that shear-stress point
      ``stiff[tau][ax]``  the node-collocated normal-stress coefficient of _DIAG_STIFFNESS

    BIT-IDENTITY (the reason this returns shared objects): coefficients whose arrays are equal
    are represented by the SAME Function. Under isotropy c11 == c33 and c12 == c13, so the
    generated expression is symbol-for-symbol what the pre-VTI code emitted, and devito has the
    same common-subexpression opportunities. Building four distinct Functions holding two
    distinct values would leave the arithmetic mathematically identical but could let the
    optimiser factor differently, and the fp64 A/B against the pre-change baseline would then
    fail for a reason that has nothing to do with physics.
    """
    def shift_vec(stag_labels):
        return tuple(0.5 if l in stag_labels else 0.0 for l in labels)

    def mat_func(name, stag_labels, arr):
        f = Function(name=name, grid=devito_grid, space_order=so,
                     staggered=stagger_of(stag_labels))
        f.data[:] = arr.astype(sim_dtype)
        return f

    def get(name):
        return _as_numpy(getattr(materials, name)).astype(np.float64).reshape(active_shape)

    rho = get('rho')
    buoy = {lab: mat_func(f'{name_prefix}b_{lab}v', (lab,),
                          1.0 / material_at_stagger(rho, shift_vec((lab,)), 'arithmetic'))
            for lab in ('x', 'y', 'z')}

    def harmonic(arr, stag_labels):
        """Harmonic average onto a shear-stress point: traction and tangential
        displacement are continuous across an interface, so it is the COMPLIANCE that averages,
        not the stiffness. Arithmetic averaging here degrades the interface convergence order
        from 2 to 1 while leaving every smooth-model test untouched.

        Fluid cells (shear stiffness c = 0). A shear-stress point sits between two (2-D) or
        four (3-D) grid nodes and its stiffness is the harmonic mean over them,

            c_point = 1 / mean(1/c_node).

        A fluid node has compliance 1/c = infinity (it offers no resistance to shear), so the
        mean compliance is infinite and c_point = 0 as soon as ONE neighbour is fluid. This is
        the physical fluid-solid contact: a fluid cannot carry shear traction, so the shear
        stress on the contact must vanish (Graves 1996; Moczo et al. 2002). Example along one
        axis: nodes [c, 0, 0, c] give shear points [0, 0, 0, c] (the last node has no right-hand
        neighbour and keeps its own value, see devito_utils.avg2).

        How it is computed: the fluid nodes are set to 1.0 only so that 1/c can be evaluated,
        the harmonic mean is taken as usual, and every point whose stencil touched a fluid node
        is then set to 0. Where all stiffnesses are positive the input array and the arithmetic
        are exactly those of the plain harmonic mean, so a model without fluid cells gives
        bit-for-bit the same coefficients as before.

        Notes for maintainers
        ---------------------
        Part I §8.4; gate G4.3 is the only thing in the suite that sees an arithmetic average
        here.
        Up to O149 (2026-10-07) a fluid node was replaced by c = infinity instead, i.e. by ZERO
        compliance, which made the fluid infinitely stiff in shear: the same nodes gave
        [2c, 0, 2c, c], a contact point STIFFER than the solid itself.
        """
        shift = shift_vec(stag_labels)
        fluid = arr <= 0.0                      # c = 0: fluid (c < 0 is unphysical; treated alike)
        out = material_at_stagger(np.where(fluid, 1.0, arr), shift, 'harmonic')
        # 'arithmetic' averaging of the 0/1 fluid indicator is > 0 exactly where any node of the
        # stencil is fluid (it averages over the same nodes as the harmonic mean above).
        touches_fluid = material_at_stagger(fluid.astype(np.float64), shift, 'arithmetic') > 0.0
        return np.where(touches_fluid, 0.0, out)

    stag_of_shear = {'txy': ('x', 'y'), 'txz': ('x', 'z'), 'tyz': ('y', 'z')}
    shear = {tau: mat_func(f"{name_prefix}{_SHEAR_STIFFNESS[tau]}_{''.join(stag_of_shear[tau])}",
                           stag_of_shear[tau], harmonic(get(_SHEAR_STIFFNESS[tau]),
                                                        stag_of_shear[tau]))
             for tau in ('txy', 'txz', 'tyz')}

    # Node-collocated normal-stress coefficients, sharing one Function per distinct array.
    built = []          # [(array, Function)] -- at most four entries, so the scan is free
    by_name = {}
    for cname in ('c11', 'c12', 'c13', 'c33'):
        arr = get(cname)
        reuse = next((f for a, f in built if a.shape == arr.shape and np.array_equal(a, arr)),
                     None)
        if reuse is None:
            reuse = mat_func(f'{name_prefix}{cname}_n', (), arr)
            built.append((arr, reuse))
        by_name[cname] = reuse
    stiff = {tau: {ax: by_name[cname] for ax, cname in row.items()}
             for tau, row in _DIAG_STIFFNESS.items()}
    return dict(buoy=buoy, shear=shear, stiff=stiff)


def seed_elastic_plane_wave(ws, grid, spec, sim_dtype):
    """Pre-load a plane-wave initial state into the velocity-stress fields.

    Two kinds of ``PlaneWaveInjection`` are understood (``spec`` is its ``to_dfd_spec()``):

    * ``kind='cosine'``: ONE field (``spec['component']``, e.g. 'vz' or 'txz') starts as
      amplitude * cos(k . x + phase), sampled on that field's own staggered nodes; the other
      fields start at rest. This is a standing single mode, the same meaning the kind has on
      the Maxwell and telegrapher engines.
    * ``kind='eigenmode'``: an exact discrete plane-wave EIGENMODE of all nine fields, described
      below.

    (An eigenmode is a plane wave that the discrete scheme propagates without changing its
    shape; starting from one lets a test check the scheme's own phase velocity.)

    This is a STATE write, not a source: it exists so a gate can start the solver on a mode the
    scheme supports exactly and then assert that it stays that mode (the discrete-dispersion
    identity). ``spec`` is ``PlaneWaveInjection(kind='eigenmode').to_dfd_spec()`` and carries
    ``k``, ``omega`` and one COMPLEX amplitude per component. The amplitudes come from the
    CALLER, which is how a verification gate keeps ownership of its own expected values.

    THE TWO THINGS THAT ARE EASY TO GET WRONG, both of which look like a small dispersion
    discrepancy rather than a seeding bug:

    * **Position.** Each field is sampled on ITS OWN staggered grid, x = (i + 1/2 * staggered) h
      per axis, from FIELD_STAGGER. A mode sampled at the wrong half-node is a different mode.
    * **Time level.** With ``time_order=1`` the engine's ``data[0]`` holds the STRESSES at level
      n and the VELOCITIES at level n - 1/2, because the forward step reads sigma at data[0] and
      writes v.forward. So the velocities carry an extra half-step of phase, exp(+i omega dt/2).

    The consistency check that the amplitudes really are an eigenmode
    (rho omegatilde^2 V = G V, S = -C D V/omegatilde) belongs to the caller and is asserted in
    the test, not here: this function only writes the given amplitudes at the right place and
    the right time level.

    Notes for maintainers
    ---------------------
    Mathematics: the G4.1 handoff derivation of the VTI work (outside this repository).
    """
    F = ws['fields']
    labels = ws['labels']
    ALL = ('x', 'y', 'z')
    active = [i for i, lab in enumerate(ALL) if lab in labels]
    shape = tuple(int(grid.shape[i]) for i in active)
    spacing = tuple(float(grid.spacing[i]) for i in active)
    kvec = np.asarray(spec['k'], dtype=np.float64)
    dt = float(ws['dt'])

    if spec.get('kind') == 'cosine':
        # kind='cosine' (ELASTIC-COSINE-OMEGA, 2026-10-21): ONE field gets
        #     amplitude * cos(k . x + phase)
        # on its own staggered nodes and the other eight fields start at zero -- the same
        # meaning the kind has on the Maxwell and telegrapher engines (PlaneWaveInjection). A
        # cosine has no frequency, so there is no half-step phase for a velocity component:
        # the value written is simply the starting value of that field's buffer. Written as the
        # real part of one complex amplitude, amplitude * exp(i phase), so that it goes through
        # the same placement loop as the eigenmode below. (Before this branch the cosine
        # spec reached the eigenmode code and stopped with KeyError: 'omega'.)
        amps = {spec['component']: float(spec.get('amplitude', 1.0))
                * np.exp(1j * float(spec.get('phase', 0.0)))}
        omega = None
        what = "PlaneWaveInjection(kind='cosine') names an unknown field"
    else:
        omega = float(spec['omega'])
        amps = spec['amplitudes']
        what = 'eigenmode amplitudes name unknown fields'

    unknown = set(amps) - set(F)
    if unknown:
        raise ValueError(f"{what} {sorted(unknown)}; this engine carries {sorted(F)}.")

    for name, amp in amps.items():
        stag = FIELD_STAGGER[name]
        axes = [(np.arange(n) + (0.5 if ALL[a] in stag else 0.0)) * d
                for n, d, a in zip(shape, spacing, active)]
        mesh = np.meshgrid(*axes, indexing='ij')
        phase = sum(kvec[a] * mesh[j] for j, a in enumerate(active))
        # velocities live half a step behind the stresses in data[0] (eigenmode only: a mode
        # with a frequency omega has moved by omega*dt/2 in that half step)
        if omega is not None and name in ('vx', 'vy', 'vz'):
            phase = phase + omega * dt / 2.0
        field = F[name]
        field.data[:] = 0.0
        field.data[0] = np.real(complex(amp) * np.exp(1j * phase)).astype(sim_dtype)
    if omega is None:
        mpi_print(f"  seeded a cosine in {sorted(amps)[0]}: |k|="
                  f"{float(np.linalg.norm(kvec)):.4e} rad/m")
    else:
        mpi_print(f"  seeded an eigenmode: |k|={float(np.linalg.norm(kvec)):.4e} rad/m, "
                  f"omega={omega:.6e} rad/s, {len(amps)} components")


def compute_cpml_1d_arrays_elastic(N: int, width: int, spacing: float,
                                   face_minus: bool, face_plus: bool,
                                   v_max: float, dt: float, power: float, R_0: float,
                                   shift: float = 0.0,
                                   kappa_max: float = 1.0, kappa_power: float = None,
                                   a_max: float = 0.0, n: float = 1.0
                                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the CPML coefficients kappa, b and c at every grid point along ONE axis.

    Physics: kappa, b and c are the coefficients of the memory-variable update
    psi <- b * psi + c * (derivative) and of the stretched derivative (1/kappa) * d/dw + psi
    (module docstring). b < 1 says how much of the memory survives one step; c feeds in the new
    derivative. Outside the layer kappa = 1, b = 1, c = 0, and nothing changes.

    Velocity-based damping profile (Komatitsch & Martin 2007; identical mathematics to
    the acoustic engine's builder -- an intentional twin, convergence tracked):
        d(u) = d0 * depth**power ,  d0 = -(power+1) * v_max * ln(R_0) / (2 L)
        b = exp(-(d/kappa + alpha) dt) ,  c = d (b-1) / (kappa (d + kappa alpha))
    ``v_max`` must be the FASTEST speed (vp_max) of the material INSIDE THE ABSORBING LAYER --
    the profile must absorb the fastest wave that crosses the layer; slower S waves then see an
    even thicker effective layer. The layer's material, not the whole model's, because the
    damping acts only in the layer: a fast target far inside the model must not change it
    (CPML_LAYER_VELOCITY, see common.forward_utils.layer_max). ``shift`` is the
    half-cell stagger offset of the sampled position (0.0 node / 0.5 half); the '+'-face
    depth uses (i+1+shift)/width (a half-cell-shifted sample sits half a cell DEEPER into a '+'
    layer).

    Parameters
    ----------
    N : int
        Number of grid points along the axis, layer included.
    width : int
        Layer thickness in cells; 0 returns kappa = 1, b = 1, c = 0 everywhere.
    spacing : float, m
        Grid spacing along the axis (L = width * spacing).
    face_minus, face_plus : bool
        Layer on the low-index / high-index end of the axis.
    v_max : float, m/s
        Fastest wave speed inside the absorbing layer (vp_max, or the VTI qP maximum, over
        the layer cells).
    dt : float, s
        Time step.
    power, R_0 : float
        Grading power of d and design reflection coefficient (dimensionless).
    shift : float
        0.0 for fields on the nodes along this axis, 0.5 for fields half a cell off.
    kappa_max, kappa_power, a_max, n
        Stretch and complex-frequency-shift profiles: kappa = 1 + (kappa_max - 1) u**kappa_power,
        alpha = a_max (1 - u)**n (1/s), with u the normalised depth. Defaults 1.0, None
        (= power), 0.0, 1.0 switch both off. These come from containers.PMLParams, whose a_max
        default is 0.0.

    Returns
    -------
    kappa, b, c : three numpy.ndarray, float64, shape (N,), dimensionless.

    Raises
    ------
    ValueError
        If kappa_max < 1.

    Notes for maintainers
    ---------------------
    The '+'-face depth (i+1+shift)/width is the 2026-07-12 staggered '+'-face convention.
    """
    if kappa_max < 1.0:
        raise ValueError(f"kappa_max must be >= 1.0, got {kappa_max!r}.")
    if kappa_power is None:
        kappa_power = power
    kappa = np.ones(N, dtype=np.float64)
    b = np.ones(N, dtype=np.float64)
    c = np.zeros(N, dtype=np.float64)
    if width == 0:
        return kappa, b, c
    L = width * spacing
    d0 = -(power + 1.0) * v_max * math.log(R_0) / (2.0 * L)
    d_prof = np.zeros(N, dtype=np.float64)
    alpha = np.zeros(N, dtype=np.float64)
    for i in range(width):
        if face_minus:
            dn = min(1.0, max(0.0, (width - i - shift) / width))
            d_prof[i] = d0 * dn ** power
            if kappa_max != 1.0:
                kappa[i] = 1.0 + (kappa_max - 1.0) * dn ** kappa_power
            if a_max > 0.0:
                alpha[i] = a_max * (1.0 - dn) ** n
    # '+' face: start at i = -1 (the 2026-07-12 Maxwell '+'-face fix, part 1). A STAGGERED
    # (shift=0.5) sample at j = N-width-1 sits at depth shift/width INSIDE the sigma support;
    # leaving it sigma=0 makes the '+' face reflect measurably more than the '-' face
    # (Maxwell measured 1.78x / -70.5 vs -86.1 dB; the elastic symmetry QC reproduced the
    # same signature at 6e-4 before this fix). For shift=0 (node) the i=-1 cell gets d=0,
    # i.e. exactly its initialisation -- node profiles are unchanged bit-for-bit.
    for i in range(-1, width):
        if face_plus:
            dp = min(1.0, max(0.0, (i + 1 + shift) / width))
            j = N - width + i
            if j < 0:
                continue
            # d == 0 must be SKIPPED (the shared builder's 2026-07-13 guard, ported here
            # 2026-08-13, audit S1#5): sigma and kappa take their initial values there anyway,
            # but alpha grades the OPPOSITE way (max at the inner edge), so writing it would put
            # alpha = a_max on one cell OUTSIDE the slab -- a support the '-' face does not have.
            # Measured: the node b mirror broke by 4.9e-2 whenever a_max > 0.
            if dp == 0.0:
                continue
            d_prof[j] = d0 * dp ** power
            if kappa_max != 1.0:
                kappa[j] = 1.0 + (kappa_max - 1.0) * dp ** kappa_power
            if a_max > 0.0:
                alpha[j] = a_max * (1.0 - dp) ** n
    a_w = alpha + d_prof / kappa
    idx = a_w > 1e-15
    b[idx] = np.exp(-a_w[idx] * dt)
    c[idx] = (d_prof[idx] / (kappa[idx] ** 2 * a_w[idx])) * (b[idx] - 1.0)
    return kappa, b, c


# The 9 fields' staggering: the axes along which each field
# is shifted by half a cell from the nodes. Velocities: along their own axis; normal stresses:
# none (on the nodes); shear stresses: along both of their axes. Keys are the component names
# used by sources and receivers.
FIELD_STAGGER = {
    'vx':  ('x',),  'vy':  ('y',),  'vz':  ('z',),
    'txx': (),      'tyy': (),      'tzz': (),
    'txy': ('x', 'y'), 'txz': ('x', 'z'), 'tyz': ('y', 'z'),
}


# The band file's component order (axis 1 of <base>_band.npy) and the checkpoint state order.
# PDE-UPDATE ORDER: the 3 velocities first (they are updated first in the leapfrog), then the 6
# stresses. Both the forward (write) and the reverse (read) index through BW_CI, so this tuple is
# the ONLY thing tying the two runs together besides the file itself -- never reorder it.
BW_COMPS = ('vx', 'vy', 'vz', 'txx', 'tyy', 'tzz', 'txy', 'txz', 'tyz')


BW_CI = {c: i for i, c in enumerate(BW_COMPS)}


#: The six independent components of a symmetric MOMENT-RATE tensor source, and the stress
#: field each one drives. Injected as a STRESS GLUT, exactly as ``'p'`` is:
#:
#:     tau_ij^{n+1} -= dt * Mdot_ij[n] / dV          (scaling_for = dt, sign = -1)
#:
#: so ``'p'`` is the ISOTROPIC SPECIAL CASE of this convention, not an analogy:
#: M = s*I reproduces ``tau_kk -= dt*s/dV`` on each diagonal, which is what ``'p'`` does.
#: The sign is the glut sign -- a positive moment rate is an explosion, hence a compression,
#: hence a NEGATIVE stress increment (the analytic-Green gate caught the
#: opposite convention as num = -ana).
#:
#: THE OFF-DIAGONAL COMPONENTS CARRY NO FACTOR OF 2, and that is the one thing here easy to get
#: wrong. A symmetric moment tensor has M_xy = M_yx, two entries; but the engine stores ONE
#: field tau_xy, and the velocity updates read it TWICE -- vx reads d_y tau_xy (the -d_j M_xj
#: half) and vy reads d_x tau_xy (the -d_j M_yj half). So the single injection above already
#: accounts for both, and doubling it would double the seismic moment while leaving the
#: waveform and the radiation pattern SHAPE correct -- the hardest kind of error to see.
#:
#: DIMENSIONAL REDUCTION: all nine fields exist in 1-D/2-D/3-D, so every component is legal in
#: every dimension, but one whose stress drives no active velocity is a physically correct
#: no-op (Myy in an x-z plane: vy reads d_y tau_yy = 0). That is not an error and is not
#: refused -- it is what invariance along an axis means.
MOMENT_COMPONENTS = ('Mxx', 'Myy', 'Mzz', 'Mxy', 'Mxz', 'Myz')


MOMENT_TARGET = {'Mxx': 'txx', 'Myy': 'tyy', 'Mzz': 'tzz',
                 'Mxy': 'txy', 'Mxz': 'txz', 'Myz': 'tyz'}


SOURCE_COMPONENTS = frozenset({'p', 'fx', 'fy', 'fz'}) | frozenset(MOMENT_COMPONENTS)


RECEIVER_COMPONENTS = frozenset(FIELD_STAGGER)


# --- term tables: which derivatives appear in which update.
#   _VEL_TERMS:   dv_i/dt = b * sum over (stress, axis) of d(stress)/d(axis), e.g. vx reads
#                 dtxx/dx + dtxy/dy + dtxz/dz.
#   _SHEAR_TERMS: d(tau_ij)/dt = c * (dv_i/dx_j + dv_j/dx_i), e.g. txy reads dvx/dy + dvy/dx.
# They are the SINGLE source of truth shared by the
# workspace (which psi to create) and the equations (how to update). A term whose derivative axis
# is inactive simply never appears -> the 9-field system reduces to 2D (P-SV + SH) or 1D by itself.
_VEL_AXIS = {'vx': 'x', 'vy': 'y', 'vz': 'z'}


# updated velocity -> [(stress it reads, axis it differentiates along)]; role='half' iff axis == its own
_VEL_TERMS = {'vx': [('txx', 'x'), ('txy', 'y'), ('txz', 'z')],
              'vy': [('txy', 'x'), ('tyy', 'y'), ('tyz', 'z')],
              'vz': [('txz', 'x'), ('tyz', 'y'), ('tzz', 'z')]}


# shear stress (axes i,j) -> [(velocity, axis)]: at axis i diff v_j, at axis j diff v_i; role 'half'
# order matches the original 3D code so fp re-association can't break the 1e-12 transposition gate
_SHEAR_TERMS = {'txy': [('vx', 'y'), ('vy', 'x')],
                'txz': [('vx', 'z'), ('vz', 'x')],
                'tyz': [('vy', 'z'), ('vz', 'y')]}


#: axis name -> index. Lives here because the lattice rules below are functions OF
#: FIELD_STAGGER, which lives here too; the inversion layer re-imports both.
AXIS = {"x": 0, "y": 1, "z": 2}


def lattice_offset(component, spacing, active):
    """The offset from a NODE to ``component``'s own lattice: h/2 on each ACTIVE stagger axis.

    One source of truth for a rule this module needs in two places -- where the cell legs are
    placed and where the receivers are checked. It was applied to the legs from the start and
    NOT to the receivers, which is the whole of the defect below."""
    off = np.zeros(3)
    for a in FIELD_STAGGER[component]:
        ax = AXIS[a]
        if ax in active:
            off[ax] = 0.5 * spacing[ax]
    return off


def check_on_component_lattice(locations, component, spacing, active, *, what):
    """Refuse points that are not exactly on ``component``'s own staggered lattice.

    WHY THIS IS A CORRECTNESS CHECK AND NOT A CONVENIENCE. A point off the lattice is
    interpolated over 2^k neighbours. For an EXTRACTION that is harmless on its own. But the
    matching INJECTION channel carries a per-point material factor -- a body force enters as
    ``dt * b_i / dV`` -- and the energy metric's own factor is ``rho_i = 1/b_i`` AT THE SAME
    POINT. The two cancel exactly only when there is one point. Spread over a stencil whose
    ends have different ``b``, the cancellation fails and L^T stops being the transpose of L.

    MEASURED, on the isotropic engine (workspace ledger):

        receiver at a NODE, buoyancy varying ALONG the component's stagger axis   1.2e-4 .. 8.5e-4
        the same case with the receiver on the component's own lattice            3.9e-17 .. 6.1e-17

    and the defect is invisible whenever the buoyancy happens to be flat along that particular
    axis -- which is why `vz` looked correct for as long as the fixtures varied rho along x.
    That is a property of the fixtures, not of `vz`.
    """
    locs = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
    off = lattice_offset(component, spacing, active)
    bad = []
    for n, xyz in enumerate(locs):
        q = (xyz - off) / np.asarray(spacing, dtype=np.float64)
        if np.any(np.abs(q - np.rint(q)) > 1e-9):
            bad.append((n, tuple(xyz)))
    if not bad:
        return
    n0, xyz0 = bad[0]
    want = off + np.rint((np.asarray(xyz0) - off) / np.asarray(spacing)) * np.asarray(spacing)
    raise ValueError(
        f"REFUSED: {len(bad)} of {len(locs)} {what} are not on the lattice of component "
        f"{component!r}; the first is #{n0} at {xyz0}.\n"
        f"WHY THIS MATTERS: an off-lattice point is interpolated over its neighbours, and the "
        f"injection channel that pairs with this component carries a per-point material factor "
        f"(dt*b_i/dV) which the energy metric cancels only AT THE SAME POINT. Across a stencil "
        f"whose ends have different b, the cancellation fails and L^T is no longer the "
        f"transpose of L -- measured at 1.2e-4 to 8.5e-4, against 4e-17 once the point is on "
        f"the lattice. The defect hides whenever the buoyancy is flat along this component's "
        f"stagger axis, so a passing configuration is not evidence.\n"
        f"WHAT TO DO: place the point on {component!r}'s lattice, i.e. a node plus {tuple(off)} "
        f"(h/2 on each ACTIVE stagger axis). For #{n0} the nearest such point is {tuple(want)}. "
        f"A node is the right place only for a component with no active stagger axis.")


def _ACTIVE_FOR_LATTICE(grid):
    """The ACTIVE axis indices of ``grid`` -- every axis whose length is > 1.

    The lattice rule needs the same notion of "active" the workspace collapses on (an axis of
    length 1 carries no derivative and therefore no staggering), and the Jacobian layer derives
    it from the engine the same way. ONE definition, living here next to ``FIELD_STAGGER``.
    The propagator module re-exports the name unchanged.

    Notes for maintainers
    ---------------------
    Here since O71 (it used to sit in the propagator module; the helper below needs it, a
    propagator may not be imported by this module, and two copies of a definition drift -- hub
    ruling 2026-09-15).
    """
    return tuple(i for i, n in enumerate(grid.shape) if int(n) > 1)


def refuse_off_lattice_for_differentiation(grid, sources, receivers):
    """Refuse, on a path that DIFFERENTIATES the forward with respect to the material, any force
    source or receiver that is not on its component's own lattice.

    Each field of the staggered grid has its own set of positions (its "lattice", see
    FIELD_STAGGER). A force source 'fx' / 'fy' / 'fz' must sit exactly on a point of the
    velocity it drives (vx / vy / vz), and a receiver of a component on that component's own
    points. Moment sources ('p', 'Mxx' ... 'Myz') are not checked.

    Parameters
    ----------
    grid : Grid
        Spacing (m) and shape; active axes are those longer than 1.
    sources, receivers : AcquisitionPhysicalSpace or None
        Positions (m) and component names (the keys of `waveforms`). None skips the check.

    Raises
    ------
    ValueError
        Naming the first off-lattice point and the nearest allowed position.

    Why it is done this way
    -----------------------
    Off the lattice a point is spread over its neighbours. That is a valid forward simulation,
    but a force source carries a factor dt * b / dV with the buoyancy b of its own point, and
    the derivative and transpose used in inversion are exact only when that factor belongs to
    one point. So only the paths that differentiate refuse; the plain forward accepts both.

    Notes for maintainers
    ---------------------
    (O71, architect ruling (b), 2026-09-14). Physics-layer helper. WHO CALLS IT, and who refuses by other means: the streaming Born
    forward calls this function; the elastic / VTI frequency-domain Jacobian builders (O70) and the explicit
    time-domain instruments (the isotropic and the VTI time-domain Jacobians, receiver side) call
    :func:`check_on_component_lattice` directly with the same text (on 41d00f5: both builders go
    through the rho endpoint sampler in the frequency Jacobian of this folder, whose ``_locate`` calls
    the guard, O70; the time-domain Jacobians of the isotropic and
    the VTI folders).
    The streaming gradient (since O77) calls this function with
    ``receivers=None`` and checks its receivers with :func:`check_on_component_lattice` against
    ``data_component`` -- the component it injects on -- because it never reads the keys of
    ``receivers.waveforms``, which need not name that component (architect ruling C, spec v1.94).
    "The differentiating paths refuse" is still a list, not a blanket.

    WHAT IS CHECKED (``FIELD_STAGGER``): force sources 'fx'/'fy'/'fz' against the velocity they
    drive, and every receiver component against its own lattice. NOT checked: moment-rate
    sources ('p', 'Mij') -- a stress glut carries a bare ``dt`` and no material factor, so its
    placement does not enter the derivative (see the equation-order note of the streaming Born forward).

    SCOPE OF "MOMENT SOURCES ARE NOT CHECKED" (architect, 2026-09-15). It says ONE thing: the
    stress-glut injection ``tau += dt*M/dV`` carries no material factor, so lattice placement
    does not enter the derivative through the injection scaling. It does NOT say the moment
    source is a solved problem: the moment source's SOURCE-CELL term -- the stiffness columns'
    derivative must subtract ``dt*M/dV`` on the source footprint (the O42 family) -- is a
    separate matter; the elastic frequency-domain builder carries no such term for its stiffness
    columns (its ``_extra_terms`` hook serves the rho column only), and the S4 Taylor gates of the
    elastic / VTI columns all use FORCE sources, so the stiffness columns under a moment source
    have never been covered by a Taylor gate. That is not O71's. (Later: the time-domain streaming
    gradient has carried this term since ELASTIC_TXCELL, 2026-10-16; its own module explains how,
    and tests/GeoHawk/simulations/test_elastic_gradient_txcell.py gates it.)

    WHY NOT IN THE PLAIN FORWARD. Off the lattice a point is interpolated over its footprint,
    which is a legitimate discretisation of the forward and nothing is wrong with the record it
    produces. What breaks is the pairing every derived operator relies on: the injection carries
    a per-point material factor (``dt*b_i/dV``) and the energy metric cancels it only AT THE SAME
    POINT, so across a footprint whose ends have different ``b`` the increment identity and the
    transpose fail at O(dx*grad b) -- measured 1.2e-4..8.5e-4 against 4e-17 on the lattice
    (:func:`check_on_component_lattice`). So the forward accepts both placements and says so in
    its docstring, and the paths that differentiate refuse the one they cannot honour, naming
    the nearest lattice point so the fix is one edit of the acquisition. A first draft refused in
    ``run_forward``; a counting pass on ONE small file found 3 of 5 tests off the lattice, which
    is the cost of refusing where nothing is wrong, and the architect ruled it out.
    """
    spacing = tuple(float(v) for v in grid.spacing)
    active = _ACTIVE_FOR_LATTICE(grid)          # the one shared definition of 'active axes'
    if sources is not None:
        wf = getattr(sources, 'waveforms', {}) or {}
        for ch, target in (('fx', 'vx'), ('fy', 'vy'), ('fz', 'vz')):
            if ch in wf:
                check_on_component_lattice(sources.locations, target, spacing, active,
                                           what=f"{ch!r} source points")
    if receivers is not None:
        for comp in (getattr(receivers, 'waveforms', {}) or {}):
            if comp in FIELD_STAGGER:
                check_on_component_lattice(receivers.locations, comp, spacing, active,
                                           what=f"{comp!r} receivers")


_DIAG = {'txx': 'x', 'tyy': 'y', 'tzz': 'z'}       # diagonal stress -> its own axis (the lam+2mu one)


def build_elastic_cpml_workspace(dFD, grid, materials, sim_dtype):
    """Set up everything the elastic engine needs to march in time: the grid, the CPML
    coefficients, the nine fields, the memory variables, the material coefficients and the
    update equations.

    Every routine of this engine that marches forward (forward run, band saving, checkpoint
    recompute, Born) builds its fields from here, so they all solve the same discrete equations
    (see the module docstring).

    The dimensionality is read from the grid shape: every axis of length 1 is dropped (a
    one-point axis cannot carry a finite-difference derivative), and only the active axes carry
    derivatives. All 9 velocity-stress fields are kept in every dimension -- with the
    inactive-axis derivatives dropped, the system reduces on its own to 2D (P-SV + SH) or 1D
    (P + two S polarisations). With all three axes active this is bit-for-bit the 3D solver.

    Parameters
    ----------
    dFD : dict
        Numerical settings, built by ElasticDevito. Keys read here: 'pml_params' (a
        containers.PMLParams, REQUIRED: power, R_0, kappa_max, kappa_power, a_max and n are read
        from it; its defaults are power 3.0 and a_max 0.0), 'pml_width' (cells, default 0),
        'pml_faces' (default none), 'cpml_plus_extra' (default 1), 'FD_space_order'
        (default 4), 'psi_layout' ('full' = cpml_type1, default; 'slab' = cpml_type2).
    grid : Grid
        The padded grid: shape (nx, ny, nz), spacing (m), dt (s).
    materials : MaterialGrid or MaterialGridVTI
        On the padded grid. `velocity` (its maximum sizes the CPML damping) and the stiffness
        interface are read.
    sim_dtype : numpy dtype
        float32 or float64.

    Returns
    -------
    dict
        The "workspace". The keys a student meets most often:
        'fields'      {name: TimeFunction} for the nine fields of FIELD_STAGGER (m/s and Pa);
        'psi_v', 'psi_vd', 'psi_s'  the CPML memory variables (layout 'full'; None for 'slab');
        'buoy', 'mu_st', 'stiff'    the staggered material coefficients
                                    (see build_staggered_material_functions);
        'kappa_inv', 'b_coeffs', 'c_coeffs'  {axis: {'node' | 'half': 1/kappa, b, c}}; in
                      every 'half' array the last sample (half a cell beyond the last node, on
                      the '+' outer wall) has 1/kappa = 0 and c = 0, so the fields stored there
                      stay zero and both ends of the axis act as the same rigid wall (see
                      devito_utils.pin_unpaired_plus_sample);
        'eqs'         the update equations of one time step;
        'state_fields'  the nine fields (order BW_COMPS) then the memory variables: what a
                        checkpoint must store;
        'scaling_for'   source factor per component: dt * b_x / dt * b_y / dt * b_z for the
                        forces 'fx' / 'fy' / 'fz' (b at that velocity point, read at the
                        grid sample the force is injected into, see
                        devito_utils.sample_scale_at_injection_nodes), and dt for 'p' and
                        the moment components. The source routine multiplies the wavelet by it
                        and by 1/dV; the sign (+ for forces, - for 'p' and moments) is chosen by
                        the propagator;
        plus the grid, subdomains, labels and dt.

    Raises
    ------
    KeyError
        If dFD has no 'pml_params'.
    ValueError
        If the grid has no axis longer than 1, a face is on a dropped axis, or psi_layout is
        not 'full' or 'slab'.
    """
    pml_params = dFD['pml_params']
    pml_width = int(dFD.get('pml_width', 0))
    pml_faces = list(dFD.get('pml_faces', []))
    plus_extra = int(dFD.get('cpml_plus_extra', 1))
    so = int(dFD.get('FD_space_order', 4))
    # psi storage layout (D12 base configuration): 'full' = cpml_type1 (full-grid
    # single-buffer psi, staircase Incs); 'slab' = cpml_type2 (SubDimension slab psi,
    # per-axis Incs on middle-form regions). Same physics; machine-precision equal.
    psi_layout = dFD.get('psi_layout', 'full')
    if psi_layout not in ('full', 'slab'):
        raise ValueError(f"psi_layout must be 'full' or 'slab', got {psi_layout!r}.")
    shape3 = tuple(int(s) for s in grid.shape)
    spacing3 = tuple(float(s) for s in grid.spacing)

    # --- dimensionality: active (non-singleton) axes, collapse the rest ---
    ALL = ('x', 'y', 'z')
    active_dims = [i for i, s in enumerate(shape3) if s > 1]
    if not active_dims:
        raise ValueError(f"grid shape {shape3} has no axis of length > 1 (a single point).")
    labels = tuple(ALL[i] for i in active_dims)                 # active physical labels, grid order
    active_shape = tuple(shape3[i] for i in active_dims)
    active_spacing = tuple(spacing3[i] for i in active_dims)
    extent = tuple((s - 1) * d for s, d in zip(active_shape, active_spacing))
    dev_axis = {lab: n for n, lab in enumerate(labels)}         # active label -> devito axis (0..)

    bad = [f for f in pml_faces if f[0] not in labels]
    if bad:
        raise ValueError(f"pml_faces {bad} sit on an INVARIANT axis (shape {shape3}); boundaries "
                         f"can only live on the active axes {sorted(labels)}.")

    # --- shared PML geometry on the active axes only ---
    pml_sds, pml_inc_regions, subdomains = [], [], []
    if pml_width > 0 and pml_faces:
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
        pml_field_regions = build_pml_field_regions(pml_width, pml_faces,
                                                    axis_names=labels, plus_extra=plus_extra)
        # The middle-form Inc roster is registered ONLY for the slab layout (T4: the
        # Incs must iterate spaces symbolically distinct from the recursion slabs);
        # the full layout keeps its exact historical roster, bit-for-bit.
        subdomains = pml_sds + [interior_sd] + pml_field_regions             + (pml_inc_regions if psi_layout == 'slab' else [])
        if psi_layout != 'slab':
            pml_inc_regions = []
    else:
        interior_sd, pml_field_regions = None, []

    devito_grid = DevitoGrid(shape=active_shape, extent=extent, subdomains=tuple(subdomains),
                             dtype=sim_dtype)
    if psi_layout == 'slab':
        from GeoHawk.simulations.devito_utils import check_slab_psi_mpi_topology
        check_slab_psi_mpi_topology(devito_grid, pml_faces, labels)
    dims = devito_grid.dimensions
    dim_of = dict(zip(labels, dims))
    dt = grid.dt

    # --- per-active-axis CPML profiles, at NODE (shift 0) and HALF (shift 0.5) ---
    # The damping profile must absorb the FASTEST wave that CROSSES THE ABSORBING LAYER.
    # `velocity` is the derived interface: vp for the isotropic model, the angular maximum of
    # the qP phase velocity per cell for VTI. For a VTI rock with epsilon = delta = 0 that
    # maximum differs from vp0 by a few ulp for an isotropic material (angular-scan rounding:
    # 0 to +2 ulp for integer-valued inputs, -1 to +2 ulp for decimal inputs; exactly +1 ulp
    # on the P3 fixture), so the CPML profile differs by the same few ulp (sin^2 + cos^2 is
    # not exactly 1 in floating point). The isotropic rock itself still uses vp, so its
    # profile and results are unchanged.
    # Sized from the fastest wave INSIDE THE ABSORBING LAYER, not in the whole model
    # (CPML_LAYER_VELOCITY, user ruling 2026-10-19; see common.forward_utils.layer_max): the
    # layer is a copy of the model's outer ring and the damping acts only there, so a fast
    # target deep inside the model must leave it -- and every damping coefficient -- unchanged.
    # Computed on the GLOBAL numpy array (the same on every MPI rank). The time-step limit
    # still uses the whole model's maximum.
    vp_max = layer_max(_as_numpy(materials.velocity), pml_width, pml_faces)

    def make_func(name, lab, stag):
        return Function(name=name, grid=devito_grid, dimensions=(dim_of[lab],),
                        staggered=stag, shape=(active_shape[dev_axis[lab]],))

    kappa_inv, b_coeffs, c_coeffs = {}, {}, {}
    for lab in labels:
        kappa_inv[lab] = {'node': make_func(f'k_inv_{lab}n', lab, NODE),
                          'half': make_func(f'k_inv_{lab}h', lab, dim_of[lab])}
        b_coeffs[lab] = {'node': make_func(f'b_{lab}n', lab, NODE),
                         'half': make_func(f'b_{lab}h', lab, dim_of[lab])}
        c_coeffs[lab] = {'node': make_func(f'c_{lab}n', lab, NODE),
                         'half': make_func(f'c_{lab}h', lab, dim_of[lab])}
        fm, fp = (f'{lab}-' in pml_faces), (f'{lab}+' in pml_faces)
        for role, shift in (('node', 0.0), ('half', 0.5)):
            k, b, c = compute_cpml_1d_arrays_elastic(
                active_shape[dev_axis[lab]], pml_width, active_spacing[dev_axis[lab]], fm, fp,
                vp_max, dt, pml_params.power, pml_params.R_0, shift=shift,
                kappa_max=pml_params.kappa_max, kappa_power=pml_params.kappa_power,
                a_max=pml_params.a_max, n=pml_params.n)
            # A field staggered along this axis has one sample half a cell BEYOND the last node
            # (on the '+' outer wall) with no partner before the first node. Setting 1/kappa = 0
            # and c = 0 there keeps that sample at zero for all time, so the '+' end of the axis
            # is the same rigid wall as the '-' end. This engine has no free-surface or
            # rigid-wall image faces, so it is done on every axis.
            if role == 'half':       # O137: freeze the unpaired '+' sample (no image faces here)
                k, b, c = pin_unpaired_plus_sample(k, b, c)
            kappa_inv[lab][role].data[:] = 1.0 / k
            b_coeffs[lab][role].data[:] = b
            c_coeffs[lab][role].data[:] = c

    # --- the 9 fields; staggering = each field's stagger axes INTERSECTED with the active axes ---
    def stagger_of(stag_labels):
        act = [dim_of[l] for l in stag_labels if l in labels]
        return NODE if not act else (act[0] if len(act) == 1 else tuple(act))

    fields = {name: TimeFunction(name=name, grid=devito_grid, time_order=1, space_order=so,
                                 staggered=stagger_of(stag))
              for name, stag in FIELD_STAGGER.items()}

    # --- psi memory variables: one per (updated field, ACTIVE derivative axis) term ---
    def make_psi(name, host_stag):
        return Function(name=name, grid=devito_grid, space_order=so, staggered=stagger_of(host_stag))

    psi_v = psi_vd = psi_s = None
    psi_acc = rec_of = inc_of = side_of = None
    slab_psi_stores = []
    if psi_layout == 'slab':
        # cpml_type2: each psi lives on the slabs of ITS OWN derivative axis, as a
        # Function over the recursion PMLSubDomain's SubDimension (traps T1/T2/T5;
        # see maxwell.forward_utils.declare_type1_slab_psi for the trap ledger).
        rec_of = {lab: [] for lab in labels}
        inc_of = {lab: [] for lab in labels}
        side_of, psi_acc = {}, {}
        if len(pml_inc_regions) != len(pml_sds):
            raise ValueError("slab layout expected one pml_inc_region per pml_sds slab.")

        def _slab_keys_for(lab):
            keys = []
            for f in ('vx', 'vy', 'vz'):
                for (_tau, ax) in _VEL_TERMS[f]:
                    if ax == lab:
                        keys.append((('v', f, lab), FIELD_STAGGER[f]))
            keys.append((('vd', lab), ()))
            for t in ('txy', 'txz', 'tyz'):
                for (_v, ax) in _SHEAR_TERMS[t]:
                    if ax == lab:
                        keys.append((('s', t, lab), FIELD_STAGGER[t]))
            return keys

        for sd, inc_sd in zip(pml_sds, pml_inc_regions):
            lab = labels[sd.axis]
            rec_of[lab].append(sd)
            inc_of[lab].append(inc_sd)
            side_of[sd] = side_of[inc_sd] = sd.side
            thick = sd.pml_width               # '+' slabs already carry +plus_extra
            parent = dims[sd.axis]
            rec_dim = sd.dimensions[sd.axis]
            inc_dim = inc_sd.dimensions[sd.axis]
            shp = list(devito_grid.shape); shp[sd.axis] = thick
            fdims = list(dims); fdims[sd.axis] = rec_dim

            def stagger_of_slab(stag_labels):
                # T2: on the slab axis the stagger must name the slab's OWN dim;
                # T5: empty stagger is an EXPLICIT NODE, never None.
                act = [rec_dim if l == lab else dim_of[l] for l in stag_labels if l in labels]
                return NODE if not act else (act[0] if len(act) == 1 else tuple(act))

            for key, host_stag in _slab_keys_for(lab):
                nm = f"psi_{'_'.join(map(str, key))}_{sd.side[0]}"
                f = Function(name=nm, dimensions=tuple(fdims), shape=tuple(shp),
                             grid=devito_grid, space_order=so,
                             staggered=stagger_of_slab(host_stag))
                f.data[:] = 0.0
                slab_psi_stores.append(f)
                if sd.side == 'left':               # T1
                    rec_a, inc_a = f, f.subs(rec_dim, inc_dim)
                else:
                    off = parent.symbolic_max - thick + 1
                    rec_a = f.subs(rec_dim, rec_dim - off)
                    inc_a = f.subs(rec_dim, inc_dim - off)
                psi_acc[(key, sd.side)] = {'rec': rec_a, 'inc': inc_a}
    else:
        psi_v = {f: {ax: make_psi(f'psi_{f}_{ax}', FIELD_STAGGER[f])
                     for (_tau, ax) in _VEL_TERMS[f] if ax in labels}
                 for f in ('vx', 'vy', 'vz')}
        psi_vd = {ax: make_psi(f'psi_vd_{ax}', ()) for ax in labels}      # NODE-hosted, diagonal
        psi_s = {t: {ax: make_psi(f'psi_{t}_{ax}', FIELD_STAGGER[t])
                     for (_v, ax) in _SHEAR_TERMS[t] if ax in labels}
                 for t in ('txy', 'txz', 'tyz')}

    # --- staggered material coefficients: ONE shared builder, used by the reverse operator too
    #     (D-16). Consumes only the derived stiffness interface, so isotropic and VTI materials
    #     take the same path.
    _mats = build_staggered_material_functions(materials, devito_grid, labels, active_shape,
                                               stagger_of, so, sim_dtype)
    buoy, mu_st, stiff = _mats['buoy'], _mats['shear'], _mats['stiff']

    # --- checkpointing contract: 9 fields FIRST (indices 0..8), then the psi in a fixed order ---
    state_fields = [fields[c] for c in BW_COMPS]
    state_kinds = ['full'] * len(BW_COMPS)
    if psi_layout == 'slab':
        # Slab psi are packed verbatim at their own (local) shapes -- the ('raw', shape)
        # store kind. Order is the declaration order above (per slab, per family), and
        # capture and replay both come through THIS builder, so the roster is identical.
        for f in slab_psi_stores:
            state_fields.append(f)
            state_kinds.append(('raw', tuple(int(x) for x in f.data.shape)))
    else:
        for f in ('vx', 'vy', 'vz'):
            for ax in labels:
                if ax in psi_v[f]:
                    state_fields.append(psi_v[f][ax]); state_kinds.append(('psi', ax))
        for ax in labels:
            state_fields.append(psi_vd[ax]); state_kinds.append(('psi', ax))
        for t in ('txy', 'txz', 'tyz'):
            for ax in labels:
                if ax in psi_s[t]:
                    state_fields.append(psi_s[t][ax]); state_kinds.append(('psi', ax))

    # One source of truth for every injection site of THIS operator's workspace (the forward,
    # the band-save chunked forward and the checkpoint recompute all read it through
    # `scaling_for`). The moment-rate components carry the same `dt` as 'p' -- they ARE 'p'
    # generalised, so a separate constant would be a second thing to keep in step.
    fscale = {'fx': dt * buoy['x'], 'fy': dt * buoy['y'], 'fz': dt * buoy['z'], 'p': dt}
    fscale.update({c: dt for c in MOMENT_COMPONENTS})

    def scaling_for(comp):
        return fscale[comp]

    ws = dict(devito_grid=devito_grid, dims=dims, dim_of=dim_of, labels=labels,
                active_dims=active_dims,
                pml_sds=pml_sds, interior_sd=interior_sd,
                pml_field_regions=pml_field_regions,
                pml_width=pml_width, pml_faces=pml_faces, plus_extra=plus_extra,
                kappa_inv=kappa_inv, b_coeffs=b_coeffs, c_coeffs=c_coeffs,
                fields=fields, psi_v=psi_v, psi_vd=psi_vd, psi_s=psi_s,
                psi_layout=psi_layout, psi_acc=psi_acc,
                rec_of=rec_of, inc_of=inc_of, side_of=side_of,
                pml_inc_regions=pml_inc_regions,
                buoy=buoy, mu_st=mu_st, stiff=stiff,
                state_fields=state_fields, state_kinds=state_kinds,
                field_map=fields, scaling_for=scaling_for,
                dt=dt, space_order=so)
    # `eqs` completes the six-key workspace contract (architecture doc S7.1, levelled
    # 2026-08-14, audit S4#21). Every call site built the workspace and then called
    # elastic_forward_eqs(ws) on the very next line -- there is no second variant here (the
    # reverse march has its own operator and its own reverse equations, which take raw
    # pieces, not this workspace), so nothing is lost by carrying them and the engine now
    # matches maxwell and telegrapher.
    ws['eqs'] = (elastic_forward_eqs_type2(ws) if psi_layout == 'slab'
                 else elastic_forward_eqs(ws))
    from GeoHawk.simulations.devito_utils import check_pml_layers_rank_split
    check_pml_layers_rank_split(devito_grid, ws['eqs'])        # O129
    return ws


def elastic_forward_eqs(ws):
    """Return the update equations of one time step of the elastic velocity-stress scheme with CPML
    (full storage layout, cpml_type1).

    Physics
    -------
    For each velocity component (example vx; sums run over the active axes only):

        vx[n+1/2] = vx[n-1/2] + dt * b_x * [ (1/kappa) dtxx/dx + (1/kappa) dtxy/dy + ... ]
                    + dt * b_x * (sum of the memory variables psi of those derivatives)

    then for each stress, from the NEW velocities (examples):

        txx[n+1] = txx[n] + dt * [ c11 (1/kappa) dvx/dx + c12 (1/kappa) dvy/dy + c13 (1/kappa) dvz/dz ]
                   + dt * (c11 psi_x + c12 psi_y + c13 psi_z)
        txy[n+1] = txy[n] + dt * c66 * [ (1/kappa) dvx/dy + (1/kappa) dvy/dx + psi + psi ]

    Each memory variable is updated as psi <- b * psi + c * (its derivative) inside the layer of
    its axis, before it is used (module docstring). Outside the layers kappa = 1 and psi = 0.

    Parameters
    ----------
    ws : dict
        The workspace of :func:`build_elastic_cpml_workspace`.

    Returns
    -------
    list of Devito Eq
        The equations in the order they must run within one step. Also sets
        ws['eqs_velocity_end'] (see the comment in the code).

    Notes
    -----
    Built from the SAME _VEL_TERMS / _SHEAR_TERMS / _DIAG tables the workspace
    used to create the psi, so the two can never disagree. A term whose derivative axis is inactive
    is simply absent -> the reduction to 2D (P-SV + SH) / 1D happens by construction.

    Leapfrog: v.forward from tau (current level), then tau.forward from v.forward. Each update is
    the three-part type1 pattern: (1) psi recursion on the OVERLAPPING PML slabs, (2) main update on
    the WHOLE grid with 1/kappa, (3) psi contribution via Inc on the NON-overlapping staircase.
    Role rule: for d/dw of field G, 'half' if G is staggered along w else 'node'."""
    F = ws['fields']
    labels = ws['labels']
    dim_of = ws['dim_of']
    psi_v, psi_vd, psi_s = ws['psi_v'], ws['psi_vd'], ws['psi_s']
    ki, bc, cc = ws['kappa_inv'], ws['b_coeffs'], ws['c_coeffs']
    buoy, mu_st = ws['buoy'], ws['mu_st']
    stiff = ws['stiff']          # stiff[tau][axis]: the coefficient of eq. (19)-(21)
    dt = ws['dt']
    pml_sds, stair = ws['pml_sds'], ws['pml_field_regions']

    def d(field, ax, fwd=False):
        f = field.forward if fwd else field
        return getattr(f, 'd' + dim_of[ax].name)

    def total(terms):                                    # sum a list of Devito exprs (>= 1)
        acc = terms[0]
        for t in terms[1:]:
            acc = acc + t
        return acc

    eqs = []
    # ---------------- (1) psi_v recursions: derivatives of tau at the CURRENT level ----------------
    for sd in pml_sds:
        w = labels[sd.axis]
        for f in ('vx', 'vy', 'vz'):
            if w in psi_v[f]:
                tau = dict((ax, t) for (t, ax) in _VEL_TERMS[f])[w]
                role = 'half' if w == _VEL_AXIS[f] else 'node'
                eqs.append(Eq(psi_v[f][w], bc[w][role] * psi_v[f][w] + cc[w][role] * d(F[tau], w),
                              subdomain=sd))

    # ---------------- (2) velocity main updates: WHOLE grid with 1/kappa ----------------
    for f in ('vx', 'vy', 'vz'):
        terms = [ki[w][('half' if w == _VEL_AXIS[f] else 'node')] * d(F[tau], w)
                 for (tau, w) in _VEL_TERMS[f] if w in labels]
        eqs.append(Eq(F[f].forward, F[f] + dt * buoy[f[1]] * total(terms)))

    # ---------------- (3) velocity psi increments on the staircase ----------------
    for sd in stair:
        for f in ('vx', 'vy', 'vz'):
            ps = [psi_v[f][w] for (_t, w) in _VEL_TERMS[f] if w in psi_v[f]]
            if ps:
                eqs.append(Inc(F[f].forward, dt * buoy[f[1]] * total(ps), subdomain=sd))

    # THE VELOCITY/STRESS BOUNDARY: the point after the LAST statement that writes v.forward and
    # before the first that READS it. A consumer needing a source visible to the SAME step's
    # stresses must splice it exactly here. Earlier is wrong -- the velocity update is an Eq
    # (assignment) and would overwrite an Inc placed before it; later is the forward convention,
    # in which the injection lands after the stresses have read the velocity (measured: an fz
    # impulse at step 4 reaches velocities at level 5 and stresses only at 6, while a 'p' glut
    # reaches stresses at 5 and velocities at 6).
    # ONLY A MARKER IS RECORDED -- the returned list is untouched, so every existing caller is
    # byte-identical BY CONSTRUCTION. EVERY builder that fills ws['eqs'] must declare this, or the
    # Born splice raises rather than silently mis-ordering: the first version of this patch marked
    # type1 only and the type2 path (which 'cpml' currently aliases to) failed with a bare
    # KeyError the moment the flag was turned on.
    ws['eqs_velocity_end'] = len(eqs)

    # ---------------- (4) psi recursions for stress: derivatives of v.FORWARD ----------------
    for sd in pml_sds:
        w = labels[sd.axis]
        eqs.append(Eq(psi_vd[w], bc[w]['node'] * psi_vd[w] + cc[w]['node'] * d(F['v' + w], w, fwd=True),
                      subdomain=sd))
        for t in ('txy', 'txz', 'tyz'):
            if w in psi_s[t]:
                vel = dict((ax, v) for (v, ax) in _SHEAR_TERMS[t])[w]
                eqs.append(Eq(psi_s[t][w], bc[w]['half'] * psi_s[t][w]
                              + cc[w]['half'] * d(F[vel], w, fwd=True), subdomain=sd))

    # ---------------- (5) stress main updates: WHOLE grid with 1/kappa ----------------
    dv = {w: ki[w]['node'] * d(F['v' + w], w, fwd=True) for w in labels}
    for t, i in _DIAG.items():
        # Own axis FIRST, then the others in `labels` order -- the summation order is part
        # of the bitwise contract with the pre-VTI baseline, not a stylistic choice.
        terms = ([stiff[t][i] * dv[i]] if i in labels else []) \
            + [stiff[t][w] * dv[w] for w in labels if w != i]
        eqs.append(Eq(F[t].forward, F[t] + dt * total(terms)))
    for t in ('txy', 'txz', 'tyz'):
        terms = [ki[w]['half'] * d(F[vel], w, fwd=True) for (vel, w) in _SHEAR_TERMS[t] if w in labels]
        if terms:
            eqs.append(Eq(F[t].forward, F[t] + dt * mu_st[t] * total(terms)))

    # ---------------- (6) stress psi increments on the staircase ----------------
    for sd in stair:
        for t, i in _DIAG.items():
            ps = ([stiff[t][i] * psi_vd[i]] if i in labels else []) \
                + [stiff[t][w] * psi_vd[w] for w in labels if w != i]
            eqs.append(Inc(F[t].forward, dt * total(ps), subdomain=sd))
        for t in ('txy', 'txz', 'tyz'):
            ps = [psi_s[t][w] for (_v, w) in _SHEAR_TERMS[t] if w in psi_s[t]]
            if ps:
                eqs.append(Inc(F[t].forward, dt * mu_st[t] * total(ps), subdomain=sd))
    return eqs


def elastic_forward_eqs_type2(ws):
    """The same update equations as :func:`elastic_forward_eqs`, for the 'slab' storage layout
    (cpml_type2), in which the memory variables exist only inside the absorbing layers
    ("slabs"). It saves memory and gives the same waves to machine precision. ("Inc" below is an
    equation that ADDS its right-hand side to a field instead of overwriting it.)

    Notes for maintainers
    ---------------------
    :func:`elastic_forward_eqs` with SLAB psi (cpml_type2): identical psi recursions
    and whole-grid main updates; the psi corrections split per axis (T3) and iterate the
    middle-form ``pml_inc_regions`` (T4 -- never the recursion slabs, or devito's cluster
    Fusion can illegally merge an Inc with the following recursion on the subs-indexed
    '+' faces). The main updates are verbatim copies, including the diagonal-stress
    summation order that is part of the bitwise contract with the pre-VTI baseline; only
    the PML-corner correction order changes, which is why cpml_type2 is machine-precision
    equal to cpml_type1, not bit-identical."""
    F = ws['fields']
    labels = ws['labels']
    dim_of = ws['dim_of']
    acc, side_of = ws['psi_acc'], ws['side_of']
    rec_of, inc_of = ws['rec_of'], ws['inc_of']
    ki, bc, cc = ws['kappa_inv'], ws['b_coeffs'], ws['c_coeffs']
    buoy, mu_st = ws['buoy'], ws['mu_st']
    stiff = ws['stiff']
    dt = ws['dt']
    pml_sds = ws['pml_sds']

    def d(field, ax, fwd=False):
        f = field.forward if fwd else field
        return getattr(f, 'd' + dim_of[ax].name)

    def total(terms):
        a = terms[0]
        for t in terms[1:]:
            a = a + t
        return a

    R = lambda key, sd: acc[(key, side_of[sd])]['rec']
    I = lambda key, sd: acc[(key, side_of[sd])]['inc']

    eqs = []
    # (1) psi_v recursions: derivatives of tau at the CURRENT level, on the recursion slabs.
    for sd in pml_sds:
        w = labels[sd.axis]
        for f in ('vx', 'vy', 'vz'):
            if any(ax == w for (_t, ax) in _VEL_TERMS[f]):
                tau = dict((ax, t) for (t, ax) in _VEL_TERMS[f])[w]
                role = 'half' if w == _VEL_AXIS[f] else 'node'
                p = R(('v', f, w), sd)
                eqs.append(Eq(p, bc[w][role] * p + cc[w][role] * d(F[tau], w), subdomain=sd))

    # (2) velocity main updates: WHOLE grid with 1/kappa -- verbatim copy.
    for f in ('vx', 'vy', 'vz'):
        terms = [ki[w][('half' if w == _VEL_AXIS[f] else 'node')] * d(F[tau], w)
                 for (tau, w) in _VEL_TERMS[f] if w in labels]
        eqs.append(Eq(F[f].forward, F[f] + dt * buoy[f[1]] * total(terms)))

    # (3) velocity psi corrections: one signed Inc per psi, on its own axis' Inc slabs.
    for w in labels:
        for sd, inc_sd in zip(rec_of[w], inc_of[w]):
            for f in ('vx', 'vy', 'vz'):
                if any(ax == w for (_t, ax) in _VEL_TERMS[f]):
                    eqs.append(Inc(F[f].forward, dt * buoy[f[1]] * I(('v', f, w), sd),
                                   subdomain=inc_sd))

    # THE VELOCITY/STRESS BOUNDARY: the point after the LAST statement that writes v.forward and
    # before the first that READS it. A consumer needing a source visible to the SAME step's
    # stresses must splice it exactly here. Earlier is wrong -- the velocity update is an Eq
    # (assignment) and would overwrite an Inc placed before it; later is the forward convention,
    # in which the injection lands after the stresses have read the velocity (measured: an fz
    # impulse at step 4 reaches velocities at level 5 and stresses only at 6, while a 'p' glut
    # reaches stresses at 5 and velocities at 6).
    # ONLY A MARKER IS RECORDED -- the returned list is untouched, so every existing caller is
    # byte-identical BY CONSTRUCTION. EVERY builder that fills ws['eqs'] must declare this, or the
    # Born splice raises rather than silently mis-ordering: the first version of this patch marked
    # type1 only and the type2 path (which 'cpml' currently aliases to) failed with a bare
    # KeyError the moment the flag was turned on.
    ws['eqs_velocity_end'] = len(eqs)

    # (4) psi recursions for stress: derivatives of v.FORWARD, on the recursion slabs.
    for sd in pml_sds:
        w = labels[sd.axis]
        p = R(('vd', w), sd)
        eqs.append(Eq(p, bc[w]['node'] * p + cc[w]['node'] * d(F['v' + w], w, fwd=True),
                      subdomain=sd))
        for t in ('txy', 'txz', 'tyz'):
            if any(ax == w for (_v, ax) in _SHEAR_TERMS[t]):
                vel = dict((ax, v) for (v, ax) in _SHEAR_TERMS[t])[w]
                p = R(('s', t, w), sd)
                eqs.append(Eq(p, bc[w]['half'] * p + cc[w]['half'] * d(F[vel], w, fwd=True),
                              subdomain=sd))

    # (5) stress main updates: WHOLE grid with 1/kappa -- verbatim copy. Own axis FIRST,
    #     then the others in `labels` order (the bitwise contract with the pre-VTI baseline).
    dv = {w: ki[w]['node'] * d(F['v' + w], w, fwd=True) for w in labels}
    for t, i in _DIAG.items():
        terms = ([stiff[t][i] * dv[i]] if i in labels else []) \
            + [stiff[t][w] * dv[w] for w in labels if w != i]
        eqs.append(Eq(F[t].forward, F[t] + dt * total(terms)))
    for t in ('txy', 'txz', 'tyz'):
        terms = [ki[w]['half'] * d(F[vel], w, fwd=True) for (vel, w) in _SHEAR_TERMS[t] if w in labels]
        if terms:
            eqs.append(Eq(F[t].forward, F[t] + dt * mu_st[t] * total(terms)))

    # (6) stress psi corrections, per axis on the Inc slabs (coefficients ride each term).
    for w in labels:
        for sd, inc_sd in zip(rec_of[w], inc_of[w]):
            for t, i in _DIAG.items():
                eqs.append(Inc(F[t].forward, dt * stiff[t][w] * I(('vd', w), sd),
                               subdomain=inc_sd))
            for t in ('txy', 'txz', 'tyz'):
                if any(ax == w for (_v, ax) in _SHEAR_TERMS[t]):
                    eqs.append(Inc(F[t].forward, dt * mu_st[t] * I(('s', t, w), sd),
                                   subdomain=inc_sd))
    return eqs


def validate_simulation_inputs(grid, materials, source=None, receivers=None):
    """Check that one elastic run is physically consistent: positions inside the grid and only
    component names this engine knows.

    The container classes accept any component names by design; THIS is where the elastic
    engine pins its rule: sources may be SOURCE_COMPONENTS ('p', 'fx', 'fy', 'fz' and the six
    moment components 'Mxx' ... 'Myz'); receivers may be the 9 raw fields (RECEIVER_COMPONENTS).

    Parameters
    ----------
    grid : Grid
        Shape and spacing (m). Positions are checked against [0, (n - 1) * spacing] on each
        axis, i.e. measured from the first node (tolerance 1e-9 m); the grid origin is not used.
    materials : MaterialGrid or MaterialGridVTI
        Its shape must equal grid.shape.
    source, receivers : AcquisitionPhysicalSpace or None
        Positions in m, shape (n_points, 3), and their component names.

    Raises
    ------
    ValueError
        On a shape mismatch, a position outside the grid, or an unknown component.
    """
    if tuple(materials.shape) != tuple(grid.shape):
        raise ValueError(f"materials.shape {materials.shape} != grid.shape {grid.shape}.")
    max_bounds = tuple((s - 1) * d for s, d in zip(grid.shape, grid.spacing))

    def _check(acq, name, valid):
        if acq is None:
            return
        locs = np.asarray(acq.locations, dtype=np.float64)
        if np.any(locs < -1e-9) or np.any(locs > np.asarray(max_bounds) + 1e-9):
            raise ValueError(f"{name} locations exceed the physical grid {max_bounds}.")
        for comp in acq.waveforms:
            if comp not in valid:
                raise ValueError(f"Invalid {name} component '{comp}'. "
                                 f"Elastic engine accepts {sorted(valid)}.")
    _check(source, 'source', SOURCE_COMPONENTS)
    _check(receivers, 'receiver', RECEIVER_COMPONENTS)


__all__ = [
    'MaterialGrid', 'load_elastic_isotropic_material', 'MATERIAL_MODEL_ISOTROPIC', 'MATERIAL_MODEL_VTI',
    'seed_elastic_plane_wave', 'compute_cpml_1d_arrays_elastic', 'FIELD_STAGGER',
    'SOURCE_COMPONENTS', 'RECEIVER_COMPONENTS', 'MOMENT_COMPONENTS', 'MOMENT_TARGET', 'BW_COMPS',
    'BW_CI', 'build_elastic_cpml_workspace', 'elastic_forward_eqs', 'AXIS', 'lattice_offset',
    'check_on_component_lattice', 'validate_simulation_inputs',
]
