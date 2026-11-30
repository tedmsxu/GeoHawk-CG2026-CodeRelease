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

"""Exact (analytic) pressure of a point source in an infinite, uniform acoustic medium.

This is the "answer key" for the constant-density acoustic engine (`acoustic/forward.py`). The
engine solves the wave equation approximately, with finite differences on a grid; here we
write down the exact solution of the same equation for the one case where it is known in closed
form, so that the two can be compared trace by trace. Read `acoustic/forward_utils.py` (the
equation the engine solves) before this file. Background: glossary entry *analytic benchmark*
(docs/GLOSSARY.md).

Physics
-------
The engine solves, for the pressure p(x, t) (Pa),

    (1/v^2) d2p/dt2 - Laplacian(p) = f(t) * delta(x - x_s)                          (1)

v      sound speed (m/s), the same everywhere (homogeneous medium);
x_s    source position (m);
f(t)   the source wavelet you put in `sources.waveforms['p']`;
delta  the 3-D Dirac delta (unit 1/m^3): all of the source sits at one point.

Units: Laplacian(p) is in Pa/m^2 and delta in 1/m^3, so f must be in Pa*m for p to come out in Pa.
In practice wavelets are often given without units; the formulas below then hold with
"amplitude units" instead of Pa.

Green's function. The Green's function G is the response to an impulse f(t) = delta(t) (a
spike at t = 0). In 3-D, for an unbounded uniform medium,

    G(r, t) = delta(t - r/v) / (4*pi*r),      r = |x - x_s|  (m)                     (2)

that is, a sharp spherical shell that leaves the source at speed v and whose amplitude falls
as 1/r (geometrical spreading: the energy, proportional to p^2, is spread over a sphere of area
4*pi*r^2). For any other wavelet the answer is the time convolution G * f, and because G is a
delayed spike the convolution is just a delay and a scaling:

    p(x, t) = f(t - r/v) / (4*pi*r)                                                   (3)

t - r/v is called the "retarded time": the receiver hears at time t what the source emitted
r/v seconds earlier. The wavelet keeps its shape. In the frequency domain (time dependence
exp(+j*w*t), as used by numpy's inverse FFT) the same result reads
G(r, w) = exp(-j*k*r) / (4*pi*r) with wavenumber k = w / v.

Equation (3) holds at all distances (there is no separate near field for a scalar point
source) but is infinite at r = 0, so receivers must stay away from the source.

The 2-D case is NOT implemented in this file, and differs in an important way. For a 2-D
grid the engine solves the same equation with a line source (infinitely long in the missing
direction). Its Green's function is

    G_2D(r, t) = H(t - r/v) / (2*pi*sqrt(t^2 - r^2/v^2))
               (frequency domain: G_2D(r, w) = -(j/4) * H0_2(k*r))

with H the unit step and H0_2 the Hankel function of the second kind, order 0. It does not
end after the first arrival: it has a long tail, so in 2-D the recorded pulse is the wavelet
convolved with that tail and changes shape. Far from the source (k*r >> 1) the effect is a
"half integration": each frequency is scaled by 1/sqrt(w) and delayed in phase by 45 degrees,
and the amplitude falls as 1/sqrt(r), not 1/r. Comparing a 2-D run with equation (3) is
therefore always wrong.

Contents
--------
acoustic_analytic_homogeneous_3D   the exact pressure traces at the receivers, equation (3).

Why it is done this way
-----------------------
A homogeneous, unbounded medium is the only geometry with a simple exact answer, and it
already tests the most important parts of an engine: the wave speed (arrival time r/v), the
source scaling (the 4*pi*r amplitude), the sign of the source, and the numerical dispersion
(how much the shape of the pulse drifts). The engine's absorbing boundary (CPML; see glossary)
imitates the "unbounded" part; any wave reflected from it shows up as a difference.

This module is only used for checking. It reads the material container (`MaterialGrid`) and
the grid and acquisition containers, nothing else; the engine never imports it. The user layer,
`acoustic/forward.py`, re-exports its public name so that you can reach it from there. The other
engines have the same kind of answer-key module: maxwell/benchmark.py, elastic_iso/benchmark.py,
elastic_tti/benchmark.py, telegrapher/benchmark.py, and acoustic_vd/benchmark.py for the variable-density acoustic engine.

References
----------
Aki and Richards (2002), Quantitative Seismology, 2nd ed., chapter 4 (Green's functions).
Morse and Feshbach (1953), Methods of Theoretical Physics, chapter 7 (Green's functions in 2-D
and 3-D).
"""

import numpy as np

from GeoHawk.containers import (
    Grid, _as_numpy, AcquisitionPhysicalSpace,
)
from GeoHawk.simulations.acoustic.forward_utils import MaterialGrid

__all__ = ["acoustic_analytic_homogeneous_3D"]


def acoustic_analytic_homogeneous_3D(grid: Grid, materials: MaterialGrid,
                                     sources: AcquisitionPhysicalSpace,
                                     receivers: AcquisitionPhysicalSpace,
                                     update_receivers: bool = True,
                                     min_radius: float = None,
                                     sim_dtype=np.float32):
    """Return the exact pressure at every receiver for point source(s) in an infinite,
    homogeneous, constant-density acoustic medium.

    This is the reference solution against which the acoustic finite-difference (CPML) engine
    is checked. See the module docstring for the equations.

    Physics
    -------
    For each source i and receiver j, at distance r_ij (m):

        p_j(t) = sum over i of  f_i(t - r_ij / v) / (4*pi*r_ij)

    i.e. equation (3) of the module docstring, summed over sources because the wave equation is
    linear (superposition). The engine injects the wavelet with the factor dt^2 * v^2 / dV
    (dV = dx*dy*dz, the cell volume; v is read at the grid node the source is injected into).
    The forward propagator in acoustic/forward_propagators.py passes dt^2 * v^2 (its local
    `scaling_for`) and `build_source_terms` in devito_utils.py divides by dV. In the limit of a
    fine grid that is exactly the source term f(t) * delta(x - x_s) of equation (1); the v^2
    cancels, which is why it does not appear in the answer.

    Parameters
    ----------
    grid : Grid
        Supplies the time axis: nt (number of samples) and dt (s). Pass the physical (model)
        grid, not the padded one.
    materials : MaterialGrid
        Must have one constant velocity (m/s) everywhere and constant density; otherwise a
        ValueError is raised.
    sources : AcquisitionPhysicalSpace
        Source positions `locations`, shape (n_shots, 3), in m. Wavelets in
        `waveforms['p']`, shape (nt, n_shots), sample k at time t0 + k*dt. The optional
        attribute `t0` (s, default 0) is the time of sample 0.
    receivers : AcquisitionPhysicalSpace
        Receiver positions `locations`, shape (n_rec, 3), in m.
    update_receivers : bool
        If True (default), also write the result into `receivers.waveforms['p']`.
    min_radius : float or None
        Smallest allowed source-receiver distance (m). The 1/r solution is infinite at r = 0.
        None (default) means one grid cell: min(grid.spacing).
    sim_dtype : numpy dtype
        Precision of the returned traces. The sum itself is always done in float64.
        Default float32.

    Returns
    -------
    numpy.ndarray, shape (nt, n_rec)
        Pressure traces (Pa, or the wavelet's amplitude unit times 1/m), on the same time axis
        as the source wavelets.

    Raises
    ------
    ValueError
        If the velocity is not uniform, the density is not constant, or a receiver is closer
        than `min_radius` to any source.

    Pitfalls
    --------
    * 3-D only. A 2-D run follows a different law (1/sqrt(r) decay and a tail); see the
      module docstring.
    * The retarded wavelet f(t - r/v) is found by linear interpolation between samples, and
      anything outside the wavelet's time range (before its first or after its last sample)
      counts as zero. If the wavelet is not yet zero at sample 0, the analytic trace starts
      with a jump.
    * The engine's own time registration (which time level a receiver records, and the
      half-step at which the source acts) shifts its traces by a fraction of dt (glossary:
      *registration*); account for it before comparing phases at the sub-sample level.
    * Near the source the finite-difference solution is least accurate (the point source is
      a single grid node); compare at several wavelengths' distance.
    """
    vel = _as_numpy(materials.velocity)
    if float(np.ptp(vel)) != 0.0:
        raise ValueError("acoustic_analytic_homogeneous_3D requires a HOMOGENEOUS velocity model.")
    if not materials.is_constant_density:
        raise ValueError("acoustic_analytic_homogeneous_3D requires constant density.")
    v = float(vel.reshape(-1)[0])

    nt, dt = int(grid.nt), float(grid.dt)
    t0 = float(getattr(sources, 't0', 0.0) or 0.0)
    t = t0 + np.arange(nt, dtype=np.float64) * dt          # common time axis of wavelet and traces (s)

    src_locs = _as_numpy(sources.locations, dtype=np.float64)          # (n_shots, 3)
    rec_locs = _as_numpy(receivers.locations, dtype=np.float64)        # (n_rec, 3)
    wavelets = _as_numpy(sources.waveforms['p'], dtype=np.float64)     # (nt, n_shots)
    n_rec = rec_locs.shape[0]
    if min_radius is None:
        min_radius = float(min(grid.spacing))

    out = np.zeros((nt, n_rec), dtype=np.float64)
    for i in range(src_locs.shape[0]):
        f_i = wavelets[:, i]
        r = np.linalg.norm(rec_locs - src_locs[i][None, :], axis=1)    # (n_rec,)
        if np.any(r < min_radius):
            raise ValueError(
                f"Receiver within {min_radius:.3g} m of source {i} (min r = {r.min():.3g} m); "
                "the 1/r analytic solution is singular there. Move receivers off the source.")
        for j in range(n_rec):
            # Equation (3): the wavelet delayed by the travel time r/v (retarded time), divided by
            # 4*pi*r for spherical spreading. Samples before the wavelet starts are taken as 0.
            out[:, j] += np.interp(t - r[j] / v, t, f_i, left=0.0, right=0.0) / (4.0 * np.pi * r[j])

    out = out.astype(sim_dtype, copy=False)
    if update_receivers:
        receivers.waveforms['p'] = out.copy()
    return out
