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

# GeoHawk/simulations/benchmarking.py
# (The line above is the file's historical name; the file is now simulations/maxwell/benchmark.py.)

"""Exact (analytic) electromagnetic fields used to check the Maxwell (GPR) engines.

This is the "answer key" for the Maxwell engines (`maxwell/forward.py`, and the paused Firedrake
engine `maxwell_firedrake.py`). The engines solve Maxwell's equations approximately, with
finite differences on a staggered grid (E and H stored half a cell and half a time step apart;
see glossary: *staggered grid*). Here we write down the exact answers for the few cases where
they are known in closed form, so that a simulated GPR trace can be compared with the truth.
Read `maxwell/forward_utils.py` (the equations and how a current source is injected) before
this file. Background: the tutorial tutorials/maxwell/forward_3d.py (a 3-D run checked against
an analytic reference) and the glossary entry *analytic benchmark* (docs/GLOSSARY.md).

Physics
-------
The engines solve Maxwell's equations with a source current density J (A/m^2):

    eps * dE/dt = curl(H) - sigma*E - J          mu * dH/dt = -curl(E)                  (1)

E electric field (V/m), H magnetic field (A/m), eps permittivity (F/m), mu permeability
(H/m), sigma conductivity (S/m). A point source in the engine adds -dt/eps * I(t) / dV to one
E component at one node (dV = dx*dy*dz the cell volume; where sigma > 0 the factor dt/eps is
replaced by the engine's lossy update coefficient; see `build_source_terms` in devito_utils.py,
sign = -1). In the fine-grid limit this is a tiny current element
J = I(t) * dl * delta(x - x_s) along that axis, with dl = 1 m: a "Hertzian dipole". I(t)
(A) is the wavelet you put in `sources.waveforms`, and I*dl (A*m) is the dipole moment.

1. Hertzian dipole in a uniform, loss-free, unbounded medium (`HertzianDipole3D`).
   Spherical coordinates around the source: r distance (m), theta angle from the dipole
   axis (z), v = 1/sqrt(mu*eps) wave speed (m/s), tau = t - r/v the retarded time, and
   q(t) = integral of I from 0 to t (the charge, C, piled up at the dipole's two ends):

       E_r     = dl*cos(theta)/(2*pi*eps) * [ I(tau)/(v*r^2) + q(tau)/r^3 ]
       E_theta = dl*sin(theta)/(4*pi*eps) * [ dI/dt(tau)/(v^2*r) + I(tau)/(v*r^2) + q(tau)/r^3 ]
       E_z     = E_r*cos(theta) - E_theta*sin(theta)

   The three terms are the three classical zones:
     1/r    radiation (far) field, proportional to dI/dt. Since 1/(eps*v^2) = mu, it is
            E_theta = mu*dl*sin(theta)*dI/dt(tau)/(4*pi*r). This is what a GPR antenna
            sends far into the ground. It vanishes along the dipole axis (sin(theta) = 0).
     1/r^2  induction field, proportional to I.
     1/r^3  electrostatic field of the two end charges, proportional to q.
   Every term is a delayed copy of I, dI/dt or q, because the 3-D Green's function of the
   wave equation, delta(t - r/v)/(4*pi*r), is a delayed spike: the time convolution with
   the wavelet only shifts it. In the frequency domain (exp(+j*w*t), numpy's FFT
   convention) dI/dt becomes j*w*I, q becomes I/(j*w), and every term carries
   exp(-j*k*r) with k = w/v.

2. The same dipole in a conducting (lossy) medium (`LossyHertzianDipole3D`). In the
   frequency domain the conductivity enters only through the complex permittivity

       eps_c(w) = eps - j*sigma/w

   so the loss-free formulas hold with eps -> eps_c, v -> 1/sqrt(mu*eps_c), k -> w*sqrt(mu*eps_c).
   k is now complex, and exp(-j*k*r) both delays and attenuates the wave.

3. Reflection and transmission of a plane wave at a flat interface (`FresnelPlanarInterface`):
   the Fresnel coefficients, with Snell's law, for TE and TM polarisation; and an approximate
   reflected trace for a point source above the interface (image-source ray theory).

Not implemented here: any 2-D solution. A 2-D run of the engine models a line current
(infinitely long along the missing axis), whose field involves the 2-D Green's function
G_2D(r, w) = -(j/4) * H0_2(k*r) (H0_2 the Hankel function of the second kind, order 0;
time domain H(t - r/v) / (2*pi*sqrt(t^2 - r^2/v^2))), for example E_z(w) = -(w*mu*I/4) *
H0_2(k*r) for a z-directed line current I. It decays as 1/sqrt(r) and has a tail behind the
front, so the 3-D formulas above must never be used for a 2-D run.

Contents
--------
HertzianDipole3D           exact E_r, E_theta, E_z traces and snapshots of a z-dipole
                           (loss-free); also the field of a Gaussian-spread source.
LossyHertzianDipole3D      E_z of the same dipole in a conducting medium (frequency domain).
FresnelPlanarInterface     Fresnel reflection/transmission coefficients, Brewster and critical
                           angles, and an approximate (ray-theory) reflected trace.
hertzian_dipole_trace      E along the dipole axis for an x-, y- or z-directed dipole.
calculate_l2_error, ...    error measures, re-exported from benchmark_utils.py.

Why it is done this way
-----------------------
A dipole in a homogeneous medium checks at once the wave speed (arrival time), the amplitude
and sign of the source injection, the near-field terms (which a far-field-only check would
miss), and numerical dispersion. The interface class checks what a homogeneous model cannot
see: where the solver puts a material boundary on the staggered grid. The loss-free formulas
are evaluated directly in time; the lossy one in frequency, because its time-domain form
contains a Bessel-function wake that is awkward to evaluate.

This module is only used for checking; the engines never import it. The receiver and snapshot
formulas need only numpy and scipy. `evaluate_Ez_gaussian` is the exception: it builds its
point sources with the acquisition container of maxwell/forward.py, which imports Devito. The
other engines have the same kind of answer-key module: acoustic/benchmark.py,
acoustic_vd/benchmark.py, elastic_iso/benchmark.py, elastic_tti/benchmark.py and
telegrapher/benchmark.py.

References
----------
Jackson (1999), Classical Electrodynamics, 3rd ed., sections 9.2 and 7.3 (dipole fields;
Fresnel equations).
Balanis (2012), Advanced Engineering Electromagnetics, 2nd ed., chapter 5 (reflection and
transmission at an interface).
"""

import scipy
import numpy as np
from typing import TYPE_CHECKING
import copy

if TYPE_CHECKING:
    from GeoHawk.simulations.maxwell.forward import Grid
    from GeoHawk.simulations.maxwell.forward import AcquisitionPhysicalSpace

# Error measures that do not depend on the physics, re-exported here so that older scripts that
# import them from this module keep working. They live in benchmark_utils.py.
from GeoHawk.simulations.benchmark_utils import (  # noqa: F401
    calculate_l2_error, calculate_boundary_reflection_dB,
    plot_boundary_reflection, plot_spatial_convergence,
)

##############################################################################
# 1. ANALYTIC SOLUTIONS (the exact answers the engines are checked against)
##############################################################################
class HertzianDipole3D:
    """Exact electric field of a tiny z-directed current element (Hertzian dipole) in a
    uniform, loss-free, unbounded medium.

    The source current I(t) (A) flows along z through a length dl (m). The class returns
    E_r, E_theta (spherical components, theta measured from the z axis) and the Cartesian
    E_z (V/m) at receivers, or on a whole grid, using the formulas of section 1 of the module
    docstring: radiation (1/r), induction (1/r^2) and electrostatic (1/r^3) terms, each a
    delayed copy of dI/dt, I or q = integral of I dt.

    Parameters
    ----------
    epsilon : float
        Permittivity eps of the medium (F/m), absolute (eps_r * eps0).
    mu : float
        Permeability mu (H/m), absolute.
    dl : float
        Length of the current element (m). Default 1.0, which is what the engines' point
        source corresponds to (their injection divides by the cell volume only).

    Attributes
    ----------
    v : float
        Wave speed 1/sqrt(mu*eps) (m/s).

    Examples
    --------
    >>> import numpy as np
    >>> from GeoHawk.containers import Grid, AcquisitionPhysicalSpace as Acq
    >>> eps0, mu0 = 8.854e-12, 4e-7 * np.pi
    >>> nt, dt = 400, 1e-11
    >>> t = np.arange(nt) * dt
    >>> I = np.exp(-((t - 1e-9) / 2e-10) ** 2)[:, None]       # smooth current pulse, peak at 1 ns
    >>> grid = Grid(shape=(2, 2, 2), spacing=(0.01,) * 3, nt=nt, dt=dt)
    >>> src = Acq(locations=[[0.0, 0.0, 0.0]], waveforms={'Ez': I}, dt=dt, nt=nt)
    >>> rec = Acq(locations=[[0.6, 0.0, 0.0]], waveforms={'Ez': np.zeros((nt, 1))}, dt=dt, nt=nt)
    >>> dip = HertzianDipole3D(epsilon=eps0, mu=mu0)
    >>> Ez = dip.evaluate_Ez(grid, src, rec, update_receivers=False)['waveforms'][:, 0]
    >>> float(np.abs(Ez[:200]).max())       # nothing arrives before r/c = 0.6 m / 3e8 m/s = 2 ns
    0.0
    >>> bool(np.abs(Ez).max() > 0.0)
    True

    Pitfalls
    --------
    * Loss-free only (sigma is not a parameter); see LossyHertzianDipole3D.
    * 3-D only; never compare with a 2-D run (see the module docstring).
    * Source and receiver locations are not stored on the object: pass them to each
      `evaluate_*` call.
    """
    def __init__(self, epsilon: float, mu: float, dl: float = 1.0):
        """Store the material constants; see the class docstring for the parameters.

        The `dl` you pass must match the engine's current injection (dl = 1 for its point
        source). The source location is not stored here: pass the source and receiver
        acquisitions to each evaluation method instead.
        """
        self.eps = epsilon
        self.mu = mu
        self.v = 1.0 / np.sqrt(mu * epsilon)  # wave propagation speed in the medium
        self.dl = dl

    def _retarded_terms(self, r, t_array: np.ndarray, i_arr: np.ndarray, di_arr: np.ndarray, int_i_arr: np.ndarray):
        """Return I, dI/dt and q = integral of I, each read at the retarded time t - r/v.

        Linear interpolation on `t_array`. `r` (m) may be a number or an array. Before the
        wavelet starts the values are 0. For q, times after the end of the record keep the last
        value (the charge left on the dipole stays there).
        """
        t_ret = t_array - (r / self.v)

        i_ret = np.interp(t_ret, t_array, i_arr, left=0.0, right=0.0)
        di_ret = np.interp(t_ret, t_array, di_arr, left=0.0, right=0.0)
        int_i_ret = np.interp(t_ret, t_array, int_i_arr, left=0.0, right=float(int_i_arr[-1]))

        return i_ret, di_ret, int_i_ret

    # -----------------------------------------------------------------------
    # Private single-pair helpers (called internally by public methods below)
    # -----------------------------------------------------------------------

    def _validate_and_extract(self, grid, sources, receivers, component):
        """Check the source/receiver inputs and return them as plain arrays.

        Returns src_locs (n_src, 3) in m, rec_locs (n_rec, 3) in m, the source currents
        (nt, n_src) in A, and the time axis t0 + k*dt (nt,) in s.
        """
        if sources is None or receivers is None:
            raise ValueError("Both sources and receivers must be provided.")
        if sources.waveforms is None or component not in sources.waveforms:
            raise ValueError(f"sources.waveforms must contain component '{component}'.")

        src_locs = np.asarray(sources.locations, dtype=float)   # shape: [n_sources, 3]
        rec_locs = np.asarray(receivers.locations, dtype=float)  # shape: [n_receivers, 3]

        if src_locs.ndim != 2 or src_locs.shape[1] != 3:
            raise ValueError(f"sources.locations must have shape [n_sources, 3], got {src_locs.shape}.")
        if rec_locs.ndim != 2 or rec_locs.shape[1] != 3:
            raise ValueError(f"receivers.locations must have shape [n_receivers, 3], got {rec_locs.shape}.")

        src_wave = sources.waveforms[component]
        src_wave_np = np.asarray(src_wave)

        if src_wave_np.ndim == 1:
            src_wave_np = src_wave_np[:, None]  # promote 1-D to [nt, 1]

        if src_wave_np.shape[0] != grid.nt:
            raise ValueError(
                f"Source waveform length ({src_wave_np.shape[0]}) must match grid.nt ({grid.nt})."
            )
        if src_wave_np.shape[1] != src_locs.shape[0]:
            raise ValueError(
                f"Source waveform columns ({src_wave_np.shape[1]}) must match "
                f"number of source locations ({src_locs.shape[0]})."
            )

        # Absolute time vector; t0 supports a non-zero simulation start time.
        t0 = float(getattr(sources, "t0", 0.0))
        t_array = t0 + np.arange(grid.nt, dtype=float) * float(grid.dt)

        return src_locs, rec_locs, src_wave_np, t_array

    def _er_single(self, source_loc: tuple, receiver_loc: tuple,
                   t_array: np.ndarray, i_arr: np.ndarray,
                   di_arr: np.ndarray, int_i_arr: np.ndarray) -> np.ndarray:
        """Radial field E_r(t) (V/m) for one source-receiver pair, shape (nt,).

            E_r = dl*cos(theta)/(2*pi*eps) * [ I(t_ret)/(v*r^2) + q(t_ret)/r^3 ]

        with q the integral of I. Returns zeros if the receiver is on the source (r = 0).
        """
        xs, ys, zs = source_loc
        xr, yr, zr = receiver_loc
        dx, dy, dz = xr - xs, yr - ys, zr - zs
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        if r == 0:
            return np.zeros_like(t_array)
        theta = np.arccos(np.clip(dz / r, -1.0, 1.0))
        i_ret, _, int_i_ret = self._retarded_terms(r, t_array, i_arr, di_arr, int_i_arr)
        # Induction (1/r²) and electrostatic (1/r³) terms. E_r has no radiation (1/r) term:
        # far from a dipole the field is transverse to the direction of travel.
        term1 = (1.0 / (self.v * r**2)) * i_ret
        term2 = (1.0 / r**3) * int_i_ret
        return (self.dl * np.cos(theta) / (2 * np.pi * self.eps)) * (term1 + term2)

    def _etheta_single(self, source_loc: tuple, receiver_loc: tuple,
                       t_array: np.ndarray, i_arr: np.ndarray,
                       di_arr: np.ndarray, int_i_arr: np.ndarray) -> np.ndarray:
        """Polar field E_theta(t) (V/m) for one source-receiver pair, shape (nt,).

            E_theta = dl*sin(theta)/(4*pi*eps) * [ dI/dt(t_ret)/(v^2*r) + I(t_ret)/(v*r^2)
                                                   + q(t_ret)/r^3 ]

        Returns zeros if the receiver is on the source (r = 0).
        """
        xs, ys, zs = source_loc
        xr, yr, zr = receiver_loc
        dx, dy, dz = xr - xs, yr - ys, zr - zs
        r = np.sqrt(dx**2 + dy**2 + dz**2)
        if r == 0:
            return np.zeros_like(t_array)
        theta = np.arccos(np.clip(dz / r, -1.0, 1.0))
        i_ret, di_ret, int_i_ret = self._retarded_terms(r, t_array, i_arr, di_arr, int_i_arr)
        # Radiation (1/r), induction (1/r²) and electrostatic (1/r³) terms.
        term1 = (1.0 / ((self.v**2) * r)) * di_ret
        term2 = (1.0 / (self.v * r**2)) * i_ret
        term3 = (1.0 / r**3) * int_i_ret
        return (self.dl * np.sin(theta) / (4 * np.pi * self.eps)) * (term1 + term2 + term3)

    # -----------------------------------------------------------------------
    # Public evaluation methods -- all take (grid, sources, receivers, ...)
    # -----------------------------------------------------------------------

    def evaluate_Er(self, grid: "Grid",
                    sources: "AcquisitionPhysicalSpace",
                    receivers: "AcquisitionPhysicalSpace",
                    component: str = "Ez",
                    update_receivers: bool = True) -> dict:
        """Return the exact radial field E_r (V/m) at every receiver, summed over sources.

        Physics
        -------
            E_r = dl*cos(theta)/(2*pi*eps) * [ I(tau)/(v*r^2) + q(tau)/r^3 ],   tau = t - r/v

        (module docstring, section 1). Several sources add up (superposition).

        Parameters
        ----------
        grid : Grid
            Supplies nt and dt (s). Only the time axis is used.
        sources : AcquisitionPhysicalSpace
            Positions `locations` (n_src, 3) in m; source currents I(t) (A) in
            `waveforms[component]`, shape (nt, n_src) (1-D accepted for one source). Optional
            `t0` (s): time of sample 0, default 0.
        receivers : AcquisitionPhysicalSpace
            Positions `locations` (n_rec, 3) in m.
        component : str
            Name of the source current in `sources.waveforms`. Default 'Ez'.
        update_receivers : bool
            If True (default), write the result into `receivers.waveforms['Er']`.

        Returns
        -------
        dict
            't_array' (nt,) s; 'waveforms' E_r, shape (nt, n_rec), float32, V/m;
            'component' = 'Er'.

        Raises
        ------
        ValueError
            Bad inputs (see `_validate_and_extract`).
        """
        src_locs, rec_locs, src_wave_np, t_array = self._validate_and_extract(
            grid, sources, receivers, component
        )
        result_np = np.zeros((grid.nt, rec_locs.shape[0]), dtype=np.float64)

        # Loop over sources and receivers; contributions superpose linearly.
        for isrc in range(src_locs.shape[0]): # Loop over sources
            i_arr = src_wave_np[:, isrc]
            # dI/dt by centred differences; q(t) = integral of I from 0 to t by the trapezoid rule.
            di_arr = np.gradient(i_arr, float(grid.dt))
            int_i_arr = np.concatenate(
                ([0.0], scipy.integrate.cumulative_trapezoid(i_arr, dx=float(grid.dt)))
            )
            for irec in range(rec_locs.shape[0]): # Loop over receivers
                result_np[:, irec] += self._er_single(
                    tuple(src_locs[isrc].tolist()), tuple(rec_locs[irec].tolist()),
                    t_array, i_arr, di_arr, int_i_arr,
                )

        result_arr = result_np.astype(np.float32)
        if update_receivers:
            if receivers.waveforms is None:
                receivers.waveforms = {}
            receivers.waveforms['Er'] = result_arr.copy()
        return {'t_array': t_array, 'waveforms': result_arr, 'component': 'Er'}

    def evaluate_Etheta(self, grid: "Grid",
                        sources: "AcquisitionPhysicalSpace",
                        receivers: "AcquisitionPhysicalSpace",
                        component: str = "Ez",
                        update_receivers: bool = True) -> dict:
        """Return the exact polar field E_theta (V/m) at every receiver, summed over sources.

        Physics
        -------
            E_theta = dl*sin(theta)/(4*pi*eps) * [ dI/dt(tau)/(v^2*r) + I(tau)/(v*r^2) + q(tau)/r^3 ]

        (module docstring, section 1). theta is measured from the +z axis, and E_theta points
        in the direction of increasing theta.

        Parameters
        ----------
        grid : Grid
            Supplies nt and dt (s). Only the time axis is used.
        sources : AcquisitionPhysicalSpace
            Positions `locations` (n_src, 3) in m; source currents I(t) (A) in
            `waveforms[component]`, shape (nt, n_src) (1-D accepted for one source). Optional
            `t0` (s): time of sample 0, default 0.
        receivers : AcquisitionPhysicalSpace
            Positions `locations` (n_rec, 3) in m.
        component : str
            Name of the source current in `sources.waveforms`. Default 'Ez'.
        update_receivers : bool
            If True (default), write the result into `receivers.waveforms['Etheta']`.

        Returns
        -------
        dict
            't_array' (nt,) s; 'waveforms' E_theta, shape (nt, n_rec), float32, V/m;
            'component' = 'Etheta'.
        """
        src_locs, rec_locs, src_wave_np, t_array = self._validate_and_extract(
            grid, sources, receivers, component
        )
        result_np = np.zeros((grid.nt, rec_locs.shape[0]), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            i_arr = src_wave_np[:, isrc]
            di_arr = np.gradient(i_arr, float(grid.dt))
            int_i_arr = np.concatenate(
                ([0.0], scipy.integrate.cumulative_trapezoid(i_arr, dx=float(grid.dt)))
            )
            for irec in range(rec_locs.shape[0]):
                result_np[:, irec] += self._etheta_single(
                    tuple(src_locs[isrc].tolist()), tuple(rec_locs[irec].tolist()),
                    t_array, i_arr, di_arr, int_i_arr,
                )

        result_arr = result_np.astype(np.float32)
        if update_receivers:
            if receivers.waveforms is None:
                receivers.waveforms = {}
            receivers.waveforms['Etheta'] = result_arr.copy()
        return {'t_array': t_array, 'waveforms': result_arr, 'component': 'Etheta'}

    def evaluate_Ez(self, grid: "Grid", sources: "AcquisitionPhysicalSpace", receivers: "AcquisitionPhysicalSpace",
                    component: str = "Ez",
                    update_receivers: bool = True) -> dict:
        """Return the exact Cartesian E_z (V/m) at every receiver, summed over sources.

        This is the quantity a z-directed receiver in the engine records, so it is the usual
        trace to compare with a simulation.

        Physics
        -------
            E_z = E_r*cos(theta) - E_theta*sin(theta)

        (unit vectors: z = r*cos(theta) - theta*sin(theta)). At broadside (theta = 90 degrees)
        E_z = -E_theta, whose far-field part is -mu*dl*dI/dt(t - r/v)/(4*pi*r): the far-field
        trace has the shape of the time derivative of the source current, with opposite sign.

        Parameters
        ----------
        grid : Grid
            Supplies nt and dt (s). Only the time axis is used.
        sources : AcquisitionPhysicalSpace
            Positions `locations` (n_src, 3) in m; source currents I(t) (A) in
            `waveforms[component]`, shape (nt, n_src) (1-D accepted for one source). Optional
            `t0` (s): time of sample 0, default 0.
        receivers : AcquisitionPhysicalSpace
            Positions `locations` (n_rec, 3) in m.
        component : str
            Name of the source current in `sources.waveforms`. Default 'Ez'.
            The output is stored under the same name.
        update_receivers : bool
            If True (default), write the result into `receivers.waveforms[component]`.

        Returns
        -------
        dict
            't_array' (nt,) s; 'waveforms' E_z, shape (nt, n_rec), V/m; 'component'.
            The precision is that of an existing numpy array `receivers.waveforms[component]`
            if there is one, otherwise float32.

        Pitfalls
        --------
        * A receiver exactly on the source is skipped (zero trace, no warning).
        * The engine's point source is a single node; near the source (within a few cells)
          the simulation cannot match this point-dipole formula. For a source spread over a
          Gaussian, use `evaluate_Ez_gaussian`.
        * The engine's source acts half a time step late (dt/2) by construction; see the
          "Timing" paragraph of `build_source_terms` in devito_utils.py.
        """
        src_locs, rec_locs, src_wave_np, t_array = self._validate_and_extract(
            grid, sources, receivers, component
        )
        result_np = np.zeros((grid.nt, rec_locs.shape[0]), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            i_arr = src_wave_np[:, isrc]
            # dI/dt drives the radiation (1/r) term; q = ∫I dt drives the electrostatic (1/r³)
            # near-field term. Centred differences and the trapezoid rule, respectively.
            di_arr = np.gradient(i_arr, float(grid.dt))
            int_i_arr = np.concatenate(
                ([0.0], scipy.integrate.cumulative_trapezoid(i_arr, dx=float(grid.dt)))
            )
            src_loc = tuple(src_locs[isrc].tolist())
            for irec in range(rec_locs.shape[0]):
                rec_loc = tuple(rec_locs[irec].tolist())
                dz = rec_loc[2] - src_loc[2]
                r = np.sqrt(sum((rec_loc[i] - src_loc[i])**2 for i in range(3)))
                if r == 0:
                    continue  # source and receiver coincide; contribution is zero
                theta = np.arccos(np.clip(dz / r, -1.0, 1.0))
                # Rotate to Cartesian: Ez = Er·cos θ − Eθ·sin θ (unit vector ẑ = r̂ cos θ − θ̂ sin θ)
                er     = self._er_single(src_loc, rec_loc, t_array, i_arr, di_arr, int_i_arr)
                etheta = self._etheta_single(src_loc, rec_loc, t_array, i_arr, di_arr, int_i_arr)
                result_np[:, irec] += er * np.cos(theta) - etheta * np.sin(theta)

        # Preserve the dtype of any existing receiver waveform (default float32).
        out_dtype = np.float32
        if receivers.waveforms is not None and component in receivers.waveforms:
            existing = receivers.waveforms[component]
            if isinstance(existing, np.ndarray):
                out_dtype = existing.dtype
        result_arr = result_np.astype(out_dtype)
        if update_receivers:
            if receivers.waveforms is None:
                receivers.waveforms = {}
            receivers.waveforms[component] = result_arr.copy()
        return {'t_array': t_array, 'waveforms': result_arr, 'component': component}

    # ------------------------------------------------------------------
    # Reference for a source spread over a Gaussian (a finite-size source)
    # ------------------------------------------------------------------
    def _gaussian_footprint_sources(self, grid, center, sigma, wavelet,
                                    component: str = "Ez", thresh: float = 1e-4):
        """Build the engine's Gaussian-spread source as a set of weighted point sources.

        An engine run with a Gaussian footprint (source_type='dense_gaussian', i.e.
        Footprint(method='dense'); see glossary: *footprint*) does not inject a point dipole:
        it spreads the current over the grid nodes with weights
        G_n = exp(-|x_n - center|^2 / (2*sigma^2)), normalised so that they sum to 1. Compared
        with a point-dipole formula, that leaves an error of order sigma^2 caused by the source
        shape alone, not by the solver. Maxwell's equations are linear, so the exact field of
        the spread source is the weighted sum of point-dipole fields, one per node. This
        helper builds exactly those weighted point sources; `evaluate_Ez`, which sums over
        sources, then gives the matching exact answer, and the source-shape error cancels.

        Parameters
        ----------
        grid : Grid
            Shape (nx, ny, nz), spacing (m), nt, dt (s). Node n sits at index * spacing
            (the grid origin is not used).
        center : (x, y, z), m
            Centre of the Gaussian (where a point source would be).
        sigma : float, m
            Width of the Gaussian; must equal the engine's `source_gaussian_sigma`.
        wavelet : array, shape (nt,)
            Source current I(t) (A).
        component : str
            Name under which the current is stored. Default 'Ez'.
        thresh : float
            Nodes with weight below thresh * (largest weight) are left out. The weight left out
            is a few times `thresh` (for a finely sampled 3-D Gaussian about 3.6 * thresh, the
            fraction of a 3-D Gaussian beyond the radius where it falls to thresh of its peak),
            so the reference matches the engine's footprint to about that level. Default 1e-4.

        Returns
        -------
        AcquisitionPhysicalSpace
            One point per kept node, waveforms[component] of shape (nt, n_kept) = wavelet
            times that node's weight.
        """
        # Canonical import (maxwell_devito_util_retired is deprecated and slated for
        # deletion). Stays function-level so importing THIS module never needs devito.
        from GeoHawk.simulations.maxwell.forward import AcquisitionPhysicalSpace as _Acq
        shape = tuple(grid.shape); spacing = tuple(grid.spacing)
        axes = [np.arange(n, dtype=np.float64) * float(s) for n, s in zip(shape, spacing)]
        mesh = np.meshgrid(*axes, indexing="ij")
        r2 = sum((mesh[d] - float(center[d])) ** 2 for d in range(3))
        G = np.exp(-r2 / (2.0 * float(sigma) ** 2))
        G = G / np.sum(G)                              # weights sum to 1, as in the engine's footprint
        mask = G >= (G.max() * float(thresh))          # drop the far tail
        locs = np.stack([mesh[0][mask], mesh[1][mask], mesh[2][mask]], axis=1)
        # NOT renormalised after dropping the tail: each kept node keeps exactly the weight the
        # engine gives it, so the total dipole moment matches the engine to ~thresh.
        weights = G[mask]
        w = np.asarray(wavelet, dtype=np.float64).ravel()
        waves = np.outer(w, weights)                   # [nt, nsrc]: weight * shared wavelet
        return _Acq(locations=locs.tolist(), waveforms={component: waves},
                    dt=grid.dt, nt=grid.nt)

    def evaluate_Ez_gaussian(self, grid, center, sigma, wavelet, receivers,
                             component: str = "Ez", update_receivers: bool = True,
                             thresh: float = 1e-4) -> dict:
        """Return the exact E_z (V/m) at the receivers for a current spread over a Gaussian.

        Same output as `evaluate_Ez`, but the source is the unit-sum Gaussian of width `sigma`
        around `center` (built by `_gaussian_footprint_sources`) rather than a single point.
        Use it to compare with an engine run with source_type='dense_gaussian': the source-shape
        error then cancels, and only the numerical error of the solver (dispersion, time
        stepping) remains.

        Parameters
        ----------
        grid, center, sigma, wavelet, component, thresh
            As in `_gaussian_footprint_sources` (grid with nt, dt; center in m; sigma in m;
            wavelet = current I(t) in A, shape (nt,)).
        receivers : AcquisitionPhysicalSpace
            Receiver positions (n_rec, 3) in m.
        update_receivers : bool
            If True (default), write the result into `receivers.waveforms[component]`.

        Returns
        -------
        dict
            As `evaluate_Ez`: 't_array', 'waveforms' (nt, n_rec), 'component'.

        Pitfalls
        --------
        * One point source per kept node: on a large grid with a wide Gaussian this is slow.
        """
        src = self._gaussian_footprint_sources(grid, center, sigma, wavelet,
                                                component=component, thresh=thresh)
        return self.evaluate_Ez(grid, src, receivers, component=component,
                                update_receivers=update_receivers)

    def evaluate_snapshot(self, grid: "Grid",
                          sources: "AcquisitionPhysicalSpace",
                          time_s: float,
                          component: str = "Ez") -> dict:
        """Return the exact E_r, E_theta and E_z (V/m) at every grid node at one moment
        (a "snapshot" of the wave, for plotting next to the engine's wavefield).

        Same formulas as `evaluate_Er` / `evaluate_Etheta` / `evaluate_Ez`, evaluated at node
        positions x = origin + index * spacing instead of at receivers. Several sources add up.

        Parameters
        ----------
        grid : Grid
            Shape (nx, ny, nz), spacing (m), origin (m), nt and dt (s).
        sources : AcquisitionPhysicalSpace
            Positions (n_src, 3) in m; source currents (A) in `waveforms[component]`,
            shape (nt, n_src).
        time_s : float
            The moment of the snapshot (s), on the same clock as t0 + k*dt.
        component : str
            Name of the source current in `sources.waveforms`. Default 'Ez'.

        Returns
        -------
        dict
            'Er', 'Etheta', 'Ez': arrays of shape (nx, ny, nz), float64, V/m; 'time_s'. At a
            node that coincides with a source, that source's own (infinite) contribution is
            left out; the other sources' fields there are kept.

        Pitfalls
        --------
        * With several sources, 'Er' and 'Etheta' are sums of components that each refer to
          their own source (r points away from that source), so they are hard to interpret.
          'Ez' is exact: each source's field is turned into Cartesian E_z with its own angle
          theta before the sum.
        * Unlike the receiver methods, the wavelet length is not checked against grid.nt.
        """
        if sources is None or sources.waveforms is None or component not in sources.waveforms:
            raise ValueError(f"sources.waveforms must contain component '{component}'.")

        # Source locations come from the acquisition object — no separate source_loc needed.
        src_locs = np.asarray(sources.locations, dtype=float)  # shape: [n_sources, 3]
        if src_locs.ndim != 2 or src_locs.shape[1] != 3:
            raise ValueError(f"sources.locations must have shape [n_sources, 3], got {src_locs.shape}.")

        src_wave = sources.waveforms[component]
        src_wave_np = np.asarray(src_wave)
        if src_wave_np.ndim == 1:
            src_wave_np = src_wave_np[:, None]

        t0 = float(getattr(sources, "t0", 0.0))
        t_array = t0 + np.arange(grid.nt, dtype=float) * float(grid.dt)

        # Build the grid coordinate arrays for the full-domain snapshot.
        nx, ny, nz = grid.shape
        gx, gy, gz = grid.spacing
        x0, y0, z0 = grid.origin
        X, Y, Z = np.meshgrid(
            x0 + np.arange(nx) * gx,
            y0 + np.arange(ny) * gy,
            z0 + np.arange(nz) * gz,
            indexing='ij',
        )

        # Accumulate contributions from all sources by superposition.
        Er_total     = np.zeros((nx, ny, nz), dtype=np.float64)
        Etheta_total = np.zeros((nx, ny, nz), dtype=np.float64)
        Ez_total     = np.zeros((nx, ny, nz), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            xs, ys, zs = src_locs[isrc]

            i_arr = src_wave_np[:, isrc]
            # dI/dt — radiation term; ∫I dt — static/inductive near-field term.
            di_arr    = np.gradient(i_arr, float(grid.dt))
            int_i_arr = np.concatenate(
                ([0.0], scipy.integrate.cumulative_trapezoid(i_arr, dx=float(grid.dt)))
            )

            dX = X - xs
            dY = Y - ys
            dZ = Z - zs
            r = np.sqrt(dX**2 + dY**2 + dZ**2)

            # Replace r=0 with inf so all field terms evaluate to 0 at the source point
            # (the true field is infinite there).
            singular_mask = r == 0.0
            r_safe = np.where(singular_mask, np.inf, r)
            theta = np.arccos(np.clip(dZ / r_safe, -1.0, 1.0))

            # Evaluate at retarded time t_ret = time_s - r/v for every grid point.
            t_ret     = time_s - r_safe / self.v
            i_ret     = np.interp(t_ret.ravel(), t_array, i_arr,     left=0.0, right=0.0).reshape(r_safe.shape)
            di_ret    = np.interp(t_ret.ravel(), t_array, di_arr,    left=0.0, right=0.0).reshape(r_safe.shape)
            int_i_ret = np.interp(t_ret.ravel(), t_array, int_i_arr, left=0.0, right=float(int_i_arr[-1])).reshape(r_safe.shape)

            # Er: induction (1/r²) + electrostatic (1/r³); no radiation term.
            Er_k = (self.dl * np.cos(theta) / (2 * np.pi * self.eps)) * (
                (1.0 / (self.v * r_safe**2)) * i_ret +
                (1.0 / r_safe**3) * int_i_ret
            )
            # Eθ: radiation (1/r) + induction (1/r²) + electrostatic (1/r³).
            Etheta_k = (self.dl * np.sin(theta) / (4 * np.pi * self.eps)) * (
                (1.0 / ((self.v**2) * r_safe)) * di_ret +
                (1.0 / (self.v * r_safe**2)) * i_ret +
                (1.0 / r_safe**3) * int_i_ret
            )

            # Zero THIS source's field at its own position (the point-dipole field is infinite
            # there). Only this source's contribution is zeroed: the other sources' field at that
            # grid node is finite and must be kept (O144).
            Er_k[singular_mask]     = 0.0
            Etheta_k[singular_mask] = 0.0

            # Rotate to Cartesian Ez = Er·cosθ − Eθ·sinθ with THIS source's polar angle θ, then
            # superpose. Er and Eθ are spherical components measured in each source's own frame
            # (r points away from that source), so only the Cartesian Ez of different sources may
            # be added point by point; rotating the summed Er/Eθ with a single θ (the base code
            # used the last source's) is wrong as soon as there are two sources (O144).
            Er_total     += Er_k
            Etheta_total += Etheta_k
            Ez_total     += Er_k * np.cos(theta) - Etheta_k * np.sin(theta)

        return {
            'Er': Er_total,
            'Etheta': Etheta_total,
            'Ez': Ez_total,
            'time_s': time_s,
        }


class LossyHertzianDipole3D(HertzianDipole3D):
    """Exact E_z of a tiny z-directed current element (Hertzian dipole) in a uniform,
    unbounded medium that conducts electricity (conductivity sigma > 0), as in a wet or clayey
    soil.

    Physics
    -------
    In a conductor part of the energy is lost to heat, so the wave is attenuated as well as
    delayed. In the time domain the exact solution then carries a "wake" behind the front,
    described by modified Bessel functions, which is awkward to evaluate. In the frequency
    domain it is easy: write Maxwell's equations at one angular frequency w (rad/s), with time
    dependence exp(+j*w*t) (the convention of numpy's FFT). The conduction current sigma*E
    then joins the displacement current j*w*eps*E as j*w*(eps - j*sigma/w)*E, so the loss-free
    formulas hold with eps replaced by the complex permittivity

        eps_c(w) = eps - j*sigma/w          (F/m)

    and with the complex slowness sc = sqrt(mu*eps_c) = 1/v_c (s/m) and complex wavenumber
    kc = w*sc (1/m). With I(w) the spectrum of the source current:

        E_r(w)     = (dl*cos(theta) / (2*pi*eps_c)) * [ I*sc/r^2 + I/(j*w*r^3) ] * exp(-j*kc*r)
        E_theta(w) = (dl*sin(theta) / (4*pi*eps_c)) * [ j*w*I*sc^2/r + I*sc/r^2 + I/(j*w*r^3) ]
                                                    * exp(-j*kc*r)
        E_z(w)     = E_r*cos(theta) - E_theta*sin(theta),     E_z(t) = inverse FFT of E_z(w)

    These are the loss-free time-domain terms of HertzianDipole3D term by term: j*w*I is
    dI/dt, I/(j*w) is q = integral of I. The factor exp(-j*kc*r) = exp(-j*w*Re(sc)*r) *
    exp(w*Im(sc)*r) carries the delay and, since Im(sc) < 0, an attenuation exp(-alpha*r).

    For sigma -> 0 the formulas reduce exactly to the loss-free time-domain result of the
    parent class (used as a regression check). The source current is read from
    `sources.waveforms[component]` exactly as in HertzianDipole3D, so for `evaluate_Ez` (and
    `evaluate_Ez_gaussian`, which calls it) the two classes can be swapped. Only E_z has a
    lossy formula here: `evaluate_Er`, `evaluate_Etheta` and `evaluate_snapshot` raise
    NotImplementedError, at every sigma, rather than quietly return the loss-free field of the
    parent class.

    Parameters
    ----------
    epsilon : float
        Permittivity eps (F/m), absolute.
    mu : float
        Permeability mu (H/m), absolute.
    sigma : float
        Conductivity (S/m), >= 0.
    dl : float
        Length of the current element (m). Default 1.0, as for the engine's point source.

    Pitfalls
    --------
    * Only `evaluate_Ez` and `evaluate_Ez_gaussian` work. `evaluate_Er`, `evaluate_Etheta` and
      `evaluate_snapshot` always raise NotImplementedError, even for sigma = 0; for a loss-free
      reference use HertzianDipole3D.
    * The FFT treats the record as periodic: if the attenuated wave has not died out by the
      end of the record, its tail wraps around to the beginning. Use a long enough nt.
    * The zero-frequency (DC) part is set to zero (eps_c is infinite there). A source whose
      current does not integrate to zero (it leaves a net charge) is therefore not represented
      exactly; a Ricker wavelet is fine.

    Notes
    -----
    Numerically, with sigma = 0, this class and HertzianDipole3D.evaluate_Ez agree to about
    4e-4 relative L2 (3.6e-4 broadside, 3.5e-4 oblique, for a 200 MHz Ricker, dt = 20 ps,
    nt = 2048). The residual comes from the numerical dI/dt and integral used by the
    time-domain class.

    Notes for maintainers
    ---------------------
    * The 3.6e-4 / 3.5e-4 agreement was measured by the docstring package DOCS_BENCH,
      2026-10-07.
    * The three refusing methods replace a silent loss-free fallback (O142).
    """

    def __init__(self, epsilon: float, mu: float, sigma: float, dl: float = 1.0):
        super().__init__(epsilon, mu, dl)
        self.sigma = float(sigma)

    def _ez_single(self, source_loc, receiver_loc, t_array, i_arr,
                   di_arr=None, int_i_arr=None) -> np.ndarray:
        """E_z(t) (V/m) for one source-receiver pair in the conducting medium, shape (nt,).

        Evaluated in the frequency domain (class docstring) and transformed back with an
        inverse FFT. Only the current I(t) = `i_arr` is needed; `di_arr` and `int_i_arr`
        exist only so that the call matches the parent's helpers, and are not used. The time
        step is taken from `t_array`. Returns zeros if r = 0.
        """
        xs, ys, zs = source_loc
        xr, yr, zr = receiver_loc
        dx, dy, dz = xr - xs, yr - ys, zr - zs
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        if r == 0:
            return np.zeros_like(t_array)
        cos_t = float(np.clip(dz / r, -1.0, 1.0))
        sin_t = float(np.sqrt(max(0.0, 1.0 - cos_t * cos_t)))

        N = i_arr.shape[0]
        dt = float(t_array[1] - t_array[0]) if N > 1 else 1.0
        # Spectrum of the source current; w are the angular frequencies (rad/s) of the FFT bins.
        Iw = np.fft.rfft(i_arr)
        w = 2.0 * np.pi * np.fft.rfftfreq(N, dt)
        w_safe = np.where(w == 0.0, 1.0, w)              # guard DC (zeroed below)

        eps_c = self.eps - 1j * self.sigma / w_safe       # complex permittivity
        sc = np.sqrt(self.mu * eps_c)                     # complex slowness = 1/v_c
        kc = w * sc                                       # complex wavenumber
        prop = np.exp(-1j * kc * r)                       # propagation + attenuation
        inv_jw = 1.0 / (1j * w_safe)

        # The loss-free E_r and E_theta of the parent class with d/dt -> j*w, integral -> 1/(j*w),
        # 1/v -> sc and eps -> eps_c (class docstring).
        Er = (self.dl * cos_t / (2.0 * np.pi * eps_c)) * (
            Iw * sc / r**2 + Iw * inv_jw / r**3
        ) * prop
        Eth = (self.dl * sin_t / (4.0 * np.pi * eps_c)) * (
            1j * w * Iw * sc**2 / r + Iw * sc / r**2 + Iw * inv_jw / r**3
        ) * prop

        Ezw = Er * cos_t - Eth * sin_t
        Ezw[w == 0.0] = 0.0                              # drop DC bin (eps_c singular)
        return np.fft.irfft(Ezw, n=N)

    def evaluate_Ez(self, grid: "Grid",
                    sources: "AcquisitionPhysicalSpace",
                    receivers: "AcquisitionPhysicalSpace",
                    component: str = "Ez",
                    update_receivers: bool = True) -> dict:
        """Return the exact E_z (V/m) at every receiver, summed over sources, in the
        conducting medium.

        Same parameters, return value and output precision rule as
        `HertzianDipole3D.evaluate_Ez`; the only difference is the conductivity (class
        docstring). Returns a dict with 't_array' (nt,) s, 'waveforms' (nt, n_rec) V/m and
        'component'.
        """
        src_locs, rec_locs, src_wave_np, t_array = self._validate_and_extract(
            grid, sources, receivers, component
        )
        result_np = np.zeros((grid.nt, rec_locs.shape[0]), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            i_arr = src_wave_np[:, isrc]
            src_loc = tuple(src_locs[isrc].tolist())
            for irec in range(rec_locs.shape[0]):
                rec_loc = tuple(rec_locs[irec].tolist())
                result_np[:, irec] += self._ez_single(
                    src_loc, rec_loc, t_array, i_arr
                )

        out_dtype = np.float32
        if receivers.waveforms is not None and component in receivers.waveforms:
            existing = receivers.waveforms[component]
            if isinstance(existing, np.ndarray):
                out_dtype = existing.dtype
        result_arr = result_np.astype(out_dtype)
        if update_receivers:
            if receivers.waveforms is None:
                receivers.waveforms = {}
            receivers.waveforms[component] = result_arr.copy()
        return {'t_array': t_array, 'waveforms': result_arr, 'component': component}

    # O142: only the Cartesian Ez trace has a lossy (frequency-domain) formula in this class.
    # The three methods below exist to REFUSE, not to compute. Without them Python would quietly
    # use the parent's loss-free versions, which know nothing about sigma: a user asking for the
    # radial field Er in a medium with sigma = 0.05 S/m would get the field of a perfect insulator,
    # with no attenuation and no warning. A reference that is silently wrong is worse than none.
    def _refuse_lossless_fallback(self, method: str):
        """Raise NotImplementedError naming `method` and the conductivity it would have ignored."""
        raise NotImplementedError(
            f"LossyHertzianDipole3D implements only evaluate_Ez (and evaluate_Ez_gaussian, which "
            f"calls it); {method} has no conductive-medium formula here. The inherited loss-free "
            f"{method} would ignore sigma = {self.sigma} S/m, so it is refused. For a loss-free "
            f"reference use HertzianDipole3D."
        )

    def evaluate_Er(self, *args, **kwargs):
        """Refused: always raises NotImplementedError, at every sigma (including 0).

        This class has a lossy formula for E_z only. For a loss-free reference use
        HertzianDipole3D.
        """
        self._refuse_lossless_fallback("evaluate_Er")

    def evaluate_Etheta(self, *args, **kwargs):
        """Refused: always raises NotImplementedError, at every sigma (including 0).

        This class has a lossy formula for E_z only. For a loss-free reference use
        HertzianDipole3D.
        """
        self._refuse_lossless_fallback("evaluate_Etheta")

    def evaluate_snapshot(self, *args, **kwargs):
        """Refused: always raises NotImplementedError, at every sigma (including 0).

        This class has a lossy formula for E_z only. For a loss-free reference use
        HertzianDipole3D.
        """
        self._refuse_lossless_fallback("evaluate_snapshot")


class FresnelPlanarInterface:
    """Exact reflection and transmission of a plane EM wave at a flat boundary between two
    uniform half-spaces (for example air over soil, or dry sand over wet sand).

    Medium 1 is the side the wave comes from, medium 2 the side it goes into. Both may conduct:
    the conductivity enters through the complex permittivity, with the same convention as
    LossyHertzianDipole3D (time dependence exp(+j*w*t)):

        eps_c(w) = eps - j * sigma / w                                          (B.1)

    from which the intrinsic impedance eta (Ohm; the ratio |E|/|H| of a plane wave) and the
    wavenumber k (1/m) follow:

        eta   = sqrt(mu / eps_c)          k = w * sqrt(mu * eps_c)              (B.2)

    For a plane wave arriving at angle theta_i from the interface NORMAL, Snell's law fixes the
    transmission angle through k1*sin(theta_i) = k2*sin(theta_t), and the E-field reflection
    and transmission coefficients are the Fresnel expressions

        TE (s-pol, E perpendicular to the plane of incidence, i.e. E TANGENTIAL to the interface):
            R = (eta2*cos(theta_i) - eta1*cos(theta_t)) / (eta2*cos(theta_i) + eta1*cos(theta_t))
            T = 2*eta2*cos(theta_i) / (eta2*cos(theta_i) + eta1*cos(theta_t))
        TM (p-pol, H perpendicular to the plane of incidence, so E has a component NORMAL to it):
            R = (eta2*cos(theta_t) - eta1*cos(theta_i)) / (eta2*cos(theta_t) + eta1*cos(theta_i))
            T = 2*eta2*cos(theta_i) / (eta2*cos(theta_t) + eta1*cos(theta_i))

    At normal incidence both reduce to R = (eta2 - eta1) / (eta2 + eta1) and the distinction
    disappears. For non-magnetic media eta is proportional to 1/sqrt(eps_r), so going from air
    (eps_r = 1) into soil with eps_r = 9 gives R = (1/3 - 1)/(1/3 + 1) = -0.5.

    Sign convention (matters when you compare POLARITY against an FDTD trace): R is the ratio of
    the reflected to the incident E-field amplitude, with both measured along the SAME direction
    in the plane of the interface (the usual convention for TE). So a wave going from a low-eps
    medium into a high-eps medium (eta2 < eta1) gives R < 0, i.e. the reflection is INVERTED --
    the classic "hard reflector flips the wavelet" of GPR. T is the ratio of the full transmitted
    to the full incident E amplitude. Hence 1 + R = T for TE, but for TM
    1 + R = T * cos(theta_t) / cos(theta_i) (only the tangential parts of E are continuous).

    Why this class exists: it is the reference for how a solver places a material interface on a
    staggered grid. A half-cell mis-registration of eps/mu shows up as a shifted reflection
    arrival, and the choice of material averaging at the interface shows up as an O(dx) or O(dx^2)
    error in R -- neither is visible in a homogeneous model.

    Parameters
    ----------
    eps1, mu1, sigma1 : float
        Permittivity (F/m), permeability (H/m) and conductivity (S/m) of the incidence
        medium 1. Absolute values (eps_r * eps0), not relative. sigma1 defaults to 0.
    eps2, mu2, sigma2 : float
        The same for the transmission medium 2.

    Examples
    --------
    >>> eps0, mu0 = 8.854e-12, 1.2566e-6
    >>> f = FresnelPlanarInterface(eps1=eps0, mu1=mu0, eps2=9 * eps0, mu2=mu0)
    >>> round(float(f.reflection(0.0).real), 6)       # air -> eps_r 9 soil, normal incidence
    -0.5

    Pitfalls
    --------
    * Angles are in radians and measured from the interface normal, not from the interface.
    * With a conductor, pass the angular frequency `omega` (rad/s); without it the coefficients
      are those of the loss-free media (sigma is then ignored).
    * Beyond the critical angle R is complex (|R| = 1, with a phase shift).

    Notes for maintainers
    ---------------------
    * The equation labels (B.1), (B.2) refer to an appendix of a project document that the
      original docstring did not name.
    """

    def __init__(self, eps1: float, mu1: float, eps2: float, mu2: float,
                 sigma1: float = 0.0, sigma2: float = 0.0):
        """Store both media; see the class docstring for the parameters (SI units, absolute)."""
        self.eps = (float(eps1), float(eps2))
        self.mu = (float(mu1), float(mu2))
        self.sigma = (float(sigma1), float(sigma2))
        self.v = (1.0 / np.sqrt(mu1 * eps1), 1.0 / np.sqrt(mu2 * eps2))   # lossless phase speeds

    # -----------------------------------------------------------------------
    # Material quantities
    # -----------------------------------------------------------------------
    def eps_c(self, medium: int, omega: float = None) -> complex:
        """Complex permittivity eps_c = eps - j*sigma/omega (F/m) of medium 1 or 2.

        `medium` is 1 or 2. `omega` is the angular frequency (rad/s). omega=None, or a medium
        with sigma = 0, gives the real, loss-free permittivity. Raises ValueError for omega = 0
        in a conducting medium (eps_c is infinite at zero frequency).
        """
        i = int(medium) - 1
        if omega is None or self.sigma[i] == 0.0:
            return complex(self.eps[i], 0.0)
        if omega == 0.0:
            raise ValueError("omega must be non-zero for a lossy medium (eps_c diverges at DC).")
        return complex(self.eps[i], 0.0) - 1j * self.sigma[i] / float(omega)

    def impedance(self, medium: int, omega: float = None) -> complex:
        """Intrinsic impedance eta = sqrt(mu / eps_c) (Ohm) of medium 1 or 2 (complex if lossy).

        About 377 Ohm in air; smaller in a medium with larger permittivity.
        """
        i = int(medium) - 1
        return np.sqrt(self.mu[i] / self.eps_c(medium, omega))

    def wavenumber(self, medium: int, omega: float) -> complex:
        """Wavenumber k = omega * sqrt(mu * eps_c) (rad/m) of medium 1 or 2.

        Real part 2*pi/wavelength; a negative imaginary part means attenuation with distance.
        """
        i = int(medium) - 1
        return float(omega) * np.sqrt(self.mu[i] * self.eps_c(medium, omega))

    # -----------------------------------------------------------------------
    # Fresnel coefficients
    # -----------------------------------------------------------------------
    def _angles(self, theta_i: float, omega: float):
        """Return (cos theta_i, cos theta_t), with theta_t from Snell's law n1 sin(theta_i) = n2 sin(theta_t).

        n = sqrt(mu * eps_c) here (proportional to the refractive index). Complex arithmetic is
        used so that beyond the critical angle cos(theta_t) becomes imaginary (an evanescent
        wave in medium 2, i.e. total reflection) instead of failing.
        """
        n1 = np.sqrt(self.mu[0] * self.eps_c(1, omega))
        n2 = np.sqrt(self.mu[1] * self.eps_c(2, omega))
        sin_t = (n1 / n2) * np.sin(theta_i)
        cos_t = np.sqrt(1.0 + 0j - sin_t ** 2)      # complex sqrt -> evanescent beyond the critical angle
        return np.cos(theta_i) + 0j, cos_t

    def reflection(self, theta_i: float = 0.0, polarization: str = "TE",
                   omega: float = None) -> complex:
        """Return the E-field reflection coefficient R (dimensionless, complex).

        Fresnel formula of the class docstring for the chosen polarisation.

        Parameters
        ----------
        theta_i : float
            Angle of incidence (radians) from the interface NORMAL. Default 0 (normal incidence).
        polarization : str
            'TE' (s; E tangential to the interface -- this is what a y-directed source above a
            z-normal interface produces) or 'TM' (p). They coincide at theta_i = 0.
        omega : float or None
            Angular frequency (rad/s), needed only for conducting media. None: loss-free.

        Returns
        -------
        complex
            R. Real for loss-free media below the critical angle.

        Raises
        ------
        ValueError
            If `polarization` is not 'TE' or 'TM'.
        """
        e1, e2 = self.impedance(1, omega), self.impedance(2, omega)
        ci, ct = self._angles(theta_i, omega)
        pol = polarization.upper()
        if pol == "TE":
            return (e2 * ci - e1 * ct) / (e2 * ci + e1 * ct)
        if pol == "TM":
            return (e2 * ct - e1 * ci) / (e2 * ct + e1 * ci)
        raise ValueError(f"polarization must be 'TE' or 'TM'. Got {polarization!r}.")

    def transmission(self, theta_i: float = 0.0, polarization: str = "TE",
                     omega: float = None) -> complex:
        """Return the E-field transmission coefficient T (dimensionless, complex).

        Same parameters as `reflection`. T is the ratio of the full transmitted to the full
        incident E amplitude (class docstring): 1 + R = T for TE, and
        1 + R = T * cos(theta_t) / cos(theta_i) for TM.
        """
        e1, e2 = self.impedance(1, omega), self.impedance(2, omega)
        ci, ct = self._angles(theta_i, omega)
        pol = polarization.upper()
        if pol == "TE":
            return (2.0 * e2 * ci) / (e2 * ci + e1 * ct)
        if pol == "TM":
            return (2.0 * e2 * ci) / (e2 * ct + e1 * ci)
        raise ValueError(f"polarization must be 'TE' or 'TM'. Got {polarization!r}.")

    def brewster_angle(self) -> float:
        """Return the Brewster angle (radians): the TM angle of incidence with zero reflection.

        theta_B = arctan(sqrt(eps2 / eps1)). Valid for loss-free, non-magnetic media (mu1 = mu2;
        this is assumed, not checked). Returns NaN if either medium conducts.
        """
        if self.sigma[0] or self.sigma[1]:
            return float('nan')
        return float(np.arctan(np.sqrt(self.eps[1] / self.eps[0])))

    def critical_angle(self) -> float:
        """Return the critical angle (radians) for total reflection: arcsin(n2 / n1).

        n = sqrt(mu * eps) for each medium (loss-free values). Total reflection exists only
        when the wave goes into a FASTER medium (n2 < n1, for non-magnetic media eps2 < eps1);
        otherwise NaN is returned. Beyond this angle |R| = 1.
        """
        n1 = np.sqrt(self.mu[0] * self.eps[0])
        n2 = np.sqrt(self.mu[1] * self.eps[1])
        if n2 >= n1:
            return float('nan')
        return float(np.arcsin(n2 / n1))

    # -----------------------------------------------------------------------
    # Ray-theory reflected trace (image source) -- APPROXIMATE, far field only
    # -----------------------------------------------------------------------
    def reflected_trace_ray(self, grid: "Grid",
                            sources: "AcquisitionPhysicalSpace",
                            receivers: "AcquisitionPhysicalSpace",
                            z_interface: float,
                            component: str = "Ez",
                            polarization: str = "TE",
                            dl: float = 1.0) -> dict:
        """Approximate REFLECTED field at the receivers from ray theory: the field of an IMAGE
        source mirrored through the interface, scaled by the Fresnel coefficient of that ray.

        Physics
        -------
        The image source sits at the mirror position (x_s, y_s, 2*z_interface - z_s). Its full
        dipole field (medium 1 everywhere) is computed with `hertzian_dipole_trace`, and each
        receiver's trace is multiplied by the Fresnel coefficient R(theta_i) (a real number here,
        because the method only accepts insulating media and rays below the critical angle),
        where theta_i is the angle of the specular ray (the ray that obeys "angle in = angle out"):

            tan(theta_i) = horizontal offset / (|z_interface - z_s| + |z_interface - z_r|)

        *** This is an O(1/(k*r)) high-frequency approximation, NOT an exact solution. ***
        The exact point-source-over-a-half-space problem is Sommerfeld's (solved by A. Sommerfeld
        in 1909 as an integral over plane waves), and it carries a head wave and a lateral wave
        that ray theory does not. A head wave is the "refraction" arrival of seismic refraction
        surveys: energy that travels along the interface at the faster medium's speed and leaks
        back up at the critical angle. A lateral wave is its GPR counterpart, the wave that
        travels along the air-ground surface. Use it in the far field (r >> lambda) and away
        from the critical angle; the residual is a property of the APPROXIMATION, not of the solver
        under test. The dx-INDEPENDENT part of that residual floors any absolute comparison of R, so
        the interface QC (quality-control check: an engine run on a two-layer model compared with
        this method) draws its verdicts from the reflection ARRIVAL TIME (exact) and from the
        CONVERGENCE ORDER of the R error (immune to a constant floor), not from |R - R_Fresnel| alone.

        Amplitudes come from `hertzian_dipole_trace` -- i.e. the same Hertzian-dipole
        convention (current I(t), dl, full 1/r + 1/r^2 + 1/r^3 field) that the FDTD Maxwell solvers
        are validated against -- evaluated at the MIRRORED source position. Sanity-check it by
        predicting the DIRECT wave with the same helper and comparing against a homogeneous run;
        if the direct wave matches, the reflected prediction inherits the same calibration.

        Parameters
        ----------
        grid : Grid
            Supplies nt and dt (s).
        sources : AcquisitionPhysicalSpace
            Exactly ONE source position (1, 3) in m, with its current I(t) (A) in
            `waveforms[component]`.
        receivers : AcquisitionPhysicalSpace
            Receiver positions (n_rec, 3) in m, on the same side as the source (medium 1).
        z_interface : float
            z of the planar interface (m), in the SAME frame as sources/receivers.
        component : str
            The E component to predict, e.g. 'Ey'. The source dipole is taken to lie along that
            component's axis (a y-directed dipole for 'Ey').
        polarization : str
            'TE' when the source dipole is TANGENTIAL to the interface (a y-dipole above a
            z-normal interface -- the usual QC choice), 'TM' otherwise.
        dl : float
            Dipole length (m). Default 1.0.

        Returns
        -------
        dict
            't_array' (nt,) s, the absolute times t0 + k*dt (t0 = sources.t0, default 0);
            'waveforms' (nt, n_rec) float64, V/m, the
            reflected field only (no direct wave); 'theta_deg' (n_rec,) the incidence angle of
            each specular ray in degrees.

        Raises
        ------
        ValueError
            If the number of source points is not exactly one.
        ValueError
            If either medium conducts (sigma1 or sigma2 not 0). R then depends on frequency
            and is complex, so one real factor per trace cannot be right; use
            `reflection(theta_i, polarization, omega)` frequency by frequency instead.
        ValueError
            If any receiver's specular ray meets the interface at or beyond the critical angle.
            There the reflection is total, R is complex (a phase shift), and a head wave
            appears that no image source produces.

        Pitfalls
        --------
        * Valid only for two insulating media and rays below the critical angle; in that case R
          is real and the same at every frequency, which is what this method assumes.

        Notes for maintainers
        ---------------------
        * The two refusals and the t0 time axis replace a silent fallback that ignored sigma,
          kept only Re(R) beyond the critical angle and returned k*dt (O143).
        """
        src = np.asarray(sources.locations, dtype=np.float64)
        rec = np.asarray(receivers.locations, dtype=np.float64)
        if src.shape[0] != 1:
            raise ValueError("reflected_trace_ray supports a single source point.")
        s = src[0]

        # O143: this ray prediction multiplies the image-source trace by ONE real number per
        # receiver, R(theta_i) taken at no particular frequency. That is exact only when R is
        # real and frequency independent, i.e. both media are perfect insulators (sigma = 0) and
        # the ray arrives below the critical angle. With conduction R depends on frequency (and
        # is complex); beyond the critical angle |R| = 1 but R is complex, i.e. every frequency
        # gets a phase shift, and a head wave appears that no image source produces. In both
        # cases this method would return a wrong reference without saying so, so it refuses.
        if self.sigma[0] != 0.0 or self.sigma[1] != 0.0:
            raise ValueError(
                "reflected_trace_ray is valid for non-conductive media only (sigma1 = sigma2 = 0); "
                f"got sigma = {self.sigma} S/m. With conduction the Fresnel coefficient depends on "
                "frequency; use reflection(theta_i, polarization, omega) per frequency instead.")
        theta_c = self.critical_angle()          # NaN when eps2 >= eps1: no critical angle exists

        # Image source: mirror through the interface plane z = z_interface (like a reflection in
        # a mirror: same x, y; z reflected).
        s_img = np.array([s[0], s[1], 2.0 * z_interface - s[2]], dtype=np.float64)
        src_img = copy.copy(sources)
        src_img.locations = s_img.reshape(1, 3)

        # Full dipole field of the image source (medium 1 -- the wave never enters medium 2).
        img_res = hertzian_dipole_trace(self.eps[0], self.mu[0], grid, src_img, receivers,
                                        component=component, dl=dl)
        img = img_res["waveforms"]

        # Fresnel coefficient of each receiver's specular ray: horizontal offset over the total
        # vertical path (source down to the interface plus back up to the receiver).
        nt = int(grid.nt)
        out = np.zeros((nt, rec.shape[0]), dtype=np.float64)
        theta_deg = np.zeros(rec.shape[0])
        for j, r in enumerate(rec):
            horiz = float(np.hypot(r[0] - s[0], r[1] - s[1]))
            vert = abs(z_interface - s[2]) + abs(z_interface - r[2])
            theta_i = float(np.arctan2(horiz, vert)) if vert > 0 else 0.0
            theta_deg[j] = np.degrees(theta_i)
            if np.isfinite(theta_c) and theta_i >= theta_c:
                raise ValueError(
                    f"reflected_trace_ray: receiver {j} sees the interface at theta_i = "
                    f"{np.degrees(theta_i):.3f} deg, at or beyond the critical angle "
                    f"{np.degrees(theta_c):.3f} deg. There the reflection is total, R is complex "
                    "(a phase shift) and a head wave arrives that ray theory does not model.")
            R = self.reflection(theta_i, polarization=polarization)
            out[:, j] = float(np.real(R)) * img[:, j]   # R is real here (lossless, sub-critical)

        # Time axis of the trace: absolute times t0 + k*dt, the same axis as the source waveform
        # (sources.t0 is the time of sample 0). The base code returned k*dt, i.e. it dropped t0,
        # so for t0 != 0 every arrival was read at the wrong time (O143).
        return {'t_array': img_res['t_array'], 'waveforms': out, 'theta_deg': theta_deg}


def hertzian_dipole_trace(epsilon: float, mu: float, grid: "Grid",
                          sources: "AcquisitionPhysicalSpace",
                          receivers: "AcquisitionPhysicalSpace",
                          component: str = "Ez", dl: float = 1.0) -> dict:
    """Return the exact E component along the dipole axis, for a dipole along x, y or z,
    in a uniform, loss-free, unbounded medium.

    `HertzianDipole3D` models a **z-directed** dipole and its ``evaluate_Ez`` returns the
    Cartesian component along that axis. A y-directed dipole (the natural choice when the E field
    must stay TANGENTIAL to a z-normal interface) is the same problem in permuted coordinates, so
    this helper simply relabels the axes -- dipole axis -> z -- calls the validated class, and hands
    the trace back. Nothing about the physics or the amplitude convention changes.

    Parameters
    ----------
    epsilon : float
        Permittivity (F/m), absolute.
    mu : float
        Permeability (H/m), absolute.
    grid : Grid
        Supplies nt and dt (s).
    sources : AcquisitionPhysicalSpace
        Source positions (n_src, 3) in m; current I(t) (A) in `waveforms[component]`.
    receivers : AcquisitionPhysicalSpace
        Receiver positions (n_rec, 3) in m. Not modified.
    component : str
        'Ex' | 'Ey' | 'Ez': the dipole axis, the component returned, and the waveform key
        (sources.waveforms[component] is I(t)). Default 'Ez'.
    dl : float
        Dipole length (m). Default 1.0, as for the engine's point source.

    Returns
    -------
    dict
        't_array' (nt,) s; 'waveforms' (nt, n_rec) float64, V/m; 'component'.

    Raises
    ------
    ValueError
        If `component` is not 'Ex', 'Ey' or 'Ez'.
    """
    axis = component[-1].lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"component must be one of 'Ex', 'Ey', 'Ez'. Got {component!r}.")
    # Permutation that maps the dipole axis onto z (identity for a z-dipole). The field of a
    # dipole depends only on the distance r and the angle to the dipole axis, so relabelling the
    # coordinate axes does not change the answer.
    perm = {"x": [1, 2, 0], "y": [0, 2, 1], "z": [0, 1, 2]}[axis]

    src_rot = copy.copy(sources)
    rec_rot = copy.copy(receivers)
    src_rot.locations = np.asarray(sources.locations, dtype=np.float64)[:, perm]
    rec_rot.locations = np.asarray(receivers.locations, dtype=np.float64)[:, perm]
    src_rot.waveforms = {"Ez": np.asarray(sources.waveforms[component], dtype=np.float64)}
    rec_rot.waveforms = {"Ez": np.zeros((int(grid.nt), rec_rot.locations.shape[0]))}

    dip = HertzianDipole3D(epsilon=epsilon, mu=mu, dl=dl)
    res = dip.evaluate_Ez(grid, src_rot, rec_rot, component="Ez", update_receivers=False)
    return {'t_array': res['t_array'], 'waveforms': np.asarray(res['waveforms'], dtype=np.float64),
            'component': component}
