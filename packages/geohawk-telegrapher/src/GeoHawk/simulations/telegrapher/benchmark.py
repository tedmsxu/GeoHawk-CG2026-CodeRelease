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

"""Exact (analytic) electric field of a point source for the telegrapher (scalar GPR) engine.

This is the "answer key" for the telegrapher engine (`telegrapher/forward.py`), which models
one electric-field component E as a scalar wave, the simplest model of a GPR pulse. Here we
write down the exact solution of the engine's equation for a point source in an infinite,
uniform, LOSS-FREE medium, so that the finite-difference result can be compared with it
trace by trace. Read `telegrapher/forward_utils.py` (`build_telegrapher_workspace`: the
equation and its time update) before this file. Background: the tutorial
tutorials/telegrapher/forward.py and the glossary entry *analytic benchmark* (docs/GLOSSARY.md).

Physics
-------
The engine solves the telegrapher (damped wave) equation for E (V/m):

    mu*eps * d2E/dt2  +  mu*sigma * dE/dt  -  Laplacian(E)  =  S(x, t)                 (1)

eps permittivity (F/m), mu permeability (H/m), sigma conductivity (S/m). The source wavelet
g(t) is added at the source node with the factor dt^2/P * dl/dV, where P = mu*eps +
mu*sigma*dt is the same factor the engine divides its whole update by (dV = dx*dy*dz the
cell volume, dl = 1; the materials are read at the node the source is injected into). For
sigma = 0, the only case this file handles, P = mu*eps and the factor is dt^2/(mu*eps) * dl/dV.
In the fine-grid limit this is the right-hand side

    S(x, t) = dl * g(t) * delta(x - x_s)

with delta the 3-D Dirac delta (1/m^3). Units: with dl in m, g is in V/m.

This file handles sigma = 0 only. Equation (1) is then the ordinary 3-D wave equation with
speed v = 1/sqrt(mu*eps) (m/s), whose Green's function (the response to g(t) = delta(t)) in
an unbounded medium is a delayed spike that spreads over a sphere:

    G(r, t) = delta(t - r/v) / (4*pi*r),      r = |x - x_s|  (m)

Convolving G with the wavelet in time therefore only delays and scales it:

    E(x, t) = dl * g(t - r/v) / (4*pi*r)                                               (2)

t - r/v is the retarded time (what the receiver hears now left the source r/v earlier).
The pulse keeps its shape and its amplitude falls as 1/r. (Frequency domain, exp(+j*w*t)
convention: G(r, w) = exp(-j*k*r)/(4*pi*r), k = w/v.)

Not implemented here:
  * sigma > 0. The lossy Green's function adds an attenuation exp(-sigma*t/(2*eps)) and a
    "wake" behind the front described by a modified Bessel function. A lossy reference is
    easiest in the frequency domain: replace eps by the complex permittivity
    eps - j*sigma/w, so that G(r, w) = exp(-j*k_c*r)/(4*pi*r) with k_c = w*sqrt(mu*(eps -
    j*sigma/w)). `LossyHertzianDipole3D` in maxwell/benchmark.py does exactly this for the
    Maxwell dipole.
  * 2-D. A 2-D run of the engine is a line source; its Green's function is
    G_2D(r, t) = H(t - r/v) / (2*pi*sqrt(t^2 - r^2/v^2)) (frequency domain
    -(j/4) * H0_2(k*r), H0_2 the Hankel function of the second kind, order 0), with a tail
    behind the front and a 1/sqrt(r) decay. Equation (2) does not apply.

Contents
--------
TelegrapherGreenFunction3D     the exact solution (2): traces at receivers (`evaluate_E`) and
                               a full-grid snapshot (`evaluate_snapshot`).

Why it is done this way
-----------------------
Because the class applies the factor dl/(4*pi) itself, you give it exactly the wavelet you
gave the engine. Agreement in amplitude then checks the whole source-scaling chain of the
engine at once: the dt^2/P factor (= dt^2/(mu*eps) at sigma = 0), the 1/dV volume factor
and the sign (+1) of the injection. The engine test test_telegrapher.py (test_telegrapher_matches_analytic_green_function)
requires a peak-amplitude ratio between 0.9 and 1.1 and a correlation > 0.9 against this class.

This module is only used for checking. It uses numpy only, and the engine never imports it.
The user layer `telegrapher/forward.py` re-exports the public name. The other engines have the
same kind of module: maxwell/benchmark.py, acoustic/benchmark.py, acoustic_vd/benchmark.py,
elastic_iso/benchmark.py and elastic_tti/benchmark.py.

Notes for maintainers
---------------------
* The earlier docstrings cited "Appendix B.1" for formula (2) and "Section 2.1, Listing 2" for
  the injection convention, of a document they did not name.
* History: this class used to live in the Maxwell benchmark module while the telegrapher was a
  MaxwellDevito ``pde_type``; it moved here when the telegrapher became its own engine,
  2026-07-15.
"""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from GeoHawk.containers import (
        Grid, AcquisitionPhysicalSpace,
    )

__all__ = ["TelegrapherGreenFunction3D"]


class TelegrapherGreenFunction3D:
    """Exact field E of a point source in an infinite, uniform, loss-free medium
    (sigma = 0), for the telegrapher engine.

        E(x, t) = dl / (4*pi*r) * g(t - r/v),   r = |x - x_s|,   v = 1/sqrt(mu*eps)

    (equation (2) of the module docstring). g(t) is the raw source wavelet, the very same array
    you give the engine; the class multiplies by dl/(4*pi*r) itself.

    Parameters
    ----------
    epsilon : float
        Permittivity eps of the medium (F/m), absolute (eps_r * eps0), not relative.
    mu : float
        Permeability mu (H/m), absolute.
    dl : float
        Source amplitude factor, the length of the equivalent dipole (m). Default 1.0, which
        is what the engine's point-source injection uses. Do not scale the wavelet yourself.

    Attributes
    ----------
    v : float
        Wave speed 1/sqrt(mu*eps) (m/s).

    Examples
    --------
    >>> import numpy as np
    >>> from GeoHawk.containers import Grid, AcquisitionPhysicalSpace as Acq
    >>> eps0, mu0 = 8.854e-12, 4e-7 * np.pi
    >>> nt, dt = 200, 1e-10
    >>> g = np.zeros((nt, 1)); g[10, 0] = 1.0                # a one-sample spike at t = 1 ns
    >>> grid = Grid(shape=(2, 2, 2), spacing=(0.01,) * 3, nt=nt, dt=dt)
    >>> src = Acq(locations=[[0.0, 0.0, 0.0]], waveforms={'E': g}, dt=dt, nt=nt)
    >>> rec = Acq(locations=[[0.9, 0.0, 0.0]], waveforms={'E': np.zeros((nt, 1))}, dt=dt, nt=nt)
    >>> green = TelegrapherGreenFunction3D(epsilon=9 * eps0, mu=mu0)
    >>> E = green.evaluate_E(grid, src, rec, update_receivers=False)['waveforms']
    >>> int(np.argmax(E[:, 0]))                              # 1 ns + 0.9 m / (c/3) = 10 ns
    100

    Pitfalls
    --------
    * Loss-free only: this class has no conductivity. Compare it with a run in which sigma = 0
      everywhere.
    * 3-D only; a 2-D run follows a different law (see the module docstring).
    * A receiver exactly at the source position gets a zero trace (the true field is
      infinite there); there is no warning.
    """

    def __init__(self, epsilon: float, mu: float, dl: float = 1.0):
        """Store the material constants; see the class docstring for the parameters."""
        self.eps = epsilon
        self.mu = mu
        self.v = 1.0 / np.sqrt(mu * epsilon)
        self.dl = dl  # amplitude factor (m), applied by the class, not by the caller

    # -----------------------------------------------------------------------
    # Private helpers (a student may skip these on a first reading)
    # -----------------------------------------------------------------------

    def _validate_and_extract(self, grid, sources, receivers, component):
        """Check the source/receiver inputs and return them as plain arrays.

        Returns src_locs (n_src, 3) in m, rec_locs (n_rec, 3) in m, the wavelets (nt, n_src)
        and the time axis t0 + k*dt (nt,) in s. Same checks as in HertzianDipole3D.
        """
        if sources is None or receivers is None:
            raise ValueError("Both sources and receivers must be provided.")
        if sources.waveforms is None or component not in sources.waveforms:
            raise ValueError(f"sources.waveforms must contain component '{component}'.")

        src_locs = np.asarray(sources.locations, dtype=float)
        rec_locs = np.asarray(receivers.locations, dtype=float)

        if src_locs.ndim != 2 or src_locs.shape[1] != 3:
            raise ValueError(f"sources.locations must have shape [n_sources, 3], got {src_locs.shape}.")
        if rec_locs.ndim != 2 or rec_locs.shape[1] != 3:
            raise ValueError(f"receivers.locations must have shape [n_receivers, 3], got {rec_locs.shape}.")

        src_wave = sources.waveforms[component]
        src_wave_np = np.asarray(src_wave)

        if src_wave_np.ndim == 1:
            src_wave_np = src_wave_np[:, None]

        if src_wave_np.shape[0] != grid.nt:
            raise ValueError(
                f"Source waveform length ({src_wave_np.shape[0]}) must match grid.nt ({grid.nt})."
            )
        if src_wave_np.shape[1] != src_locs.shape[0]:
            raise ValueError(
                f"Source waveform columns ({src_wave_np.shape[1]}) must match "
                f"number of source locations ({src_locs.shape[0]})."
            )

        t0 = float(getattr(sources, "t0", 0.0))
        t_array = t0 + np.arange(grid.nt, dtype=float) * float(grid.dt)
        return src_locs, rec_locs, src_wave_np, t_array

    def _e_single(self, source_loc: tuple, receiver_loc: tuple,
                  t_array: np.ndarray, g_arr: np.ndarray) -> np.ndarray:
        """E(t) = dl/(4*pi*r) * g(t - r/v) for one source-receiver pair (shape (nt,), V/m).

        `g_arr` is the raw wavelet: do not multiply it by dl or by any volume factor first.
        Returns zeros if the receiver sits exactly on the source (r = 0).
        """
        xs, ys, zs = source_loc
        xr, yr, zr = receiver_loc
        r = np.sqrt((xr - xs)**2 + (yr - ys)**2 + (zr - zs)**2)
        if r == 0:
            return np.zeros_like(t_array)
        t_ret = t_array - r / self.v                     # retarded time (s)
        # Wavelet at the retarded time, by linear interpolation; zero before the wavelet starts.
        g_ret = np.interp(t_ret, t_array, g_arr, left=0.0, right=0.0)
        # dl/(4π) amplitude normalization applied by the class (see class docstring);
        # 1/r is the spherical spreading.
        return (self.dl / (4.0 * np.pi * r)) * g_ret

    # -----------------------------------------------------------------------
    # Public evaluation methods -- same call pattern as HertzianDipole3D
    # -----------------------------------------------------------------------

    def evaluate_E(self, grid: "Grid",
                   sources: "AcquisitionPhysicalSpace",
                   receivers: "AcquisitionPhysicalSpace",
                   component: str = "E",
                   update_receivers: bool = True) -> dict:
        """Return the exact field E (V/m) at every receiver, summed over all sources.

        Physics
        -------
            E_j(t) = sum over sources i of  dl * g_i(t - r_ij/v) / (4*pi*r_ij)

        The wave equation is linear, so the fields of several sources simply add
        (superposition). Pass the raw wavelets g(t); the dl/(4*pi) factor is applied here.

        Parameters
        ----------
        grid : Grid
            Supplies nt and dt (s). Only the time axis is used.
        sources : AcquisitionPhysicalSpace
            Positions `locations` (n_src, 3) in m; wavelets `waveforms[component]` of shape
            (nt, n_src) (a 1-D array is accepted for one source). Optional `t0` (s): time of
            sample 0, default 0.
        receivers : AcquisitionPhysicalSpace
            Positions `locations` (n_rec, 3) in m.
        component : str
            Name of the wavelet in `sources.waveforms` and of the output in
            `receivers.waveforms`. Default 'E'.
        update_receivers : bool
            If True (default), write the result into `receivers.waveforms[component]`.

        Returns
        -------
        dict
            't_array'   time axis t0 + k*dt, shape (nt,), s;
            'waveforms' E at the receivers, shape (nt, n_rec), float32, V/m;
            'component' the name used.

        Raises
        ------
        ValueError
            Missing sources/receivers or wavelet, positions not of shape (n, 3), wavelet length
            not equal to grid.nt, or number of wavelet columns not equal to the number of sources.

        Pitfalls
        --------
        * The output is always float32, although the sum is done in float64.
        """
        src_locs, rec_locs, src_wave_np, t_array = self._validate_and_extract(
            grid, sources, receivers, component
        )
        result_np = np.zeros((grid.nt, rec_locs.shape[0]), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            g_arr = src_wave_np[:, isrc]
            for irec in range(rec_locs.shape[0]):
                result_np[:, irec] += self._e_single(
                    tuple(src_locs[isrc].tolist()),
                    tuple(rec_locs[irec].tolist()),
                    t_array, g_arr,
                )

        result_arr = result_np.astype(np.float32)
        if update_receivers:
            if receivers.waveforms is None:
                receivers.waveforms = {}
            receivers.waveforms[component] = result_arr.copy()
        return {'t_array': t_array, 'waveforms': result_arr, 'component': component}

    def evaluate_snapshot(self, grid: "Grid",
                          sources: "AcquisitionPhysicalSpace",
                          time_s: float,
                          component: str = "E") -> dict:
        """Return the exact field E (V/m) at every grid node at one moment `time_s`
        (a "snapshot" of the wave, for plotting next to the engine's wavefield).

        Same formula as `evaluate_E`, evaluated at node positions
        x = origin + index * spacing instead of at receivers.

        Parameters
        ----------
        grid : Grid
            Supplies shape (nx, ny, nz), spacing (m), origin (m), nt and dt (s).
        sources : AcquisitionPhysicalSpace
            Positions (n_src, 3) in m and wavelets `waveforms[component]`, shape (nt, n_src).
        time_s : float
            The moment of the snapshot (s), on the same clock as t0 + k*dt.
        component : str
            Name of the wavelet in `sources.waveforms`. Default 'E'.

        Returns
        -------
        dict
            'E' the field, shape (nx, ny, nz), float64, V/m (set to 0 at a node that coincides
            with a source); 'time_s' the time asked for.

        Pitfalls
        --------
        * Unlike `evaluate_E`, the wavelet length is not checked against grid.nt.
        """
        if sources is None or sources.waveforms is None or component not in sources.waveforms:
            raise ValueError(f"sources.waveforms must contain component '{component}'.")

        src_locs = np.asarray(sources.locations, dtype=float)
        if src_locs.ndim != 2 or src_locs.shape[1] != 3:
            raise ValueError(f"sources.locations must have shape [n_sources, 3], got {src_locs.shape}.")

        src_wave = sources.waveforms[component]
        src_wave_np = np.asarray(src_wave)
        if src_wave_np.ndim == 1:
            src_wave_np = src_wave_np[:, None]

        t0 = float(getattr(sources, "t0", 0.0))
        t_array = t0 + np.arange(grid.nt, dtype=float) * float(grid.dt)

        nx, ny, nz = grid.shape
        gx, gy, gz = grid.spacing
        x0, y0, z0 = grid.origin
        X, Y, Z = np.meshgrid(
            x0 + np.arange(nx) * gx,
            y0 + np.arange(ny) * gy,
            z0 + np.arange(nz) * gz,
            indexing='ij',
        )

        E_total = np.zeros((nx, ny, nz), dtype=np.float64)

        for isrc in range(src_locs.shape[0]):
            xs, ys, zs = src_locs[isrc]
            g_arr = src_wave_np[:, isrc]

            r = np.sqrt((X - xs)**2 + (Y - ys)**2 + (Z - zs)**2)
            # The 1/r field is infinite at the source node. Put r = inf there so the formula
            # gives 0 instead of a division by zero; the node is also set to 0 below.
            singular_mask = r == 0.0
            r_safe = np.where(singular_mask, np.inf, r)

            t_ret = time_s - r_safe / self.v
            g_ret = np.interp(t_ret.ravel(), t_array, g_arr,
                              left=0.0, right=0.0).reshape(r_safe.shape)

            # dl/(4π) amplitude normalization applied by the class (see class docstring).
            E_total += (self.dl / (4.0 * np.pi * r_safe)) * g_ret
            E_total[singular_mask] = 0.0

        return {'E': E_total, 'time_s': time_s}
