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

"""Exact (analytic) particle velocity of an explosion in an infinite, uniform elastic solid.

This is the "answer key" for the isotropic elastic engine (`forward.py`): a closed-form
solution of the same equations the engine solves approximately with finite differences, for
the one simple case where it is known exactly. Read `forward_utils.py` (the velocity-
stress equations and how a moment-tensor source is injected) before this file. Background:
glossary entry *analytic benchmark* (docs/GLOSSARY.md).

Physics
-------
The engine solves the elastic wave equations in velocity-stress form. An explosion is an
isotropic moment-tensor source: the same moment M0(t) (N*m) on the three diagonal entries
M_xx = M_yy = M_zz, no shear entries. The engine adds the moment RATE s(t) = dM0/dt (N*m/s)
to the three normal-stress updates (a "stress glut", i.e. a stress jump equivalent to the
explosion):

    tau_ii[n+1] -= dt * s[n] / dV,   i = x, y, z,    dV = cell volume (m^3)

(the minus sign: an explosion pushes the medium outward, which is a compression, i.e. a
negative stress increment). So the wavelet you give the engine IS s(t), the moment rate.

An explosion in a homogeneous, unbounded solid radiates only a P wave, with no S wave. Its
displacement is the gradient of a scalar potential phi:

    phi(r, t) = -M0(t - r/vp) / (4*pi*rho*vp^2*r)

rho density (kg/m^3), vp P-wave speed (m/s), r distance from the source (m), t - r/vp the
retarded time. Taking the radial derivative (displacement u_r = d phi/dr) and then the time
derivative (particle velocity v_r = d u_r/dt) gives

    v_r(r, t) = 1/(4*pi*rho*vp^2) * [ s(tau)/r^2  +  ds/dt(tau)/(vp*r) ],   tau = t - r/vp

v_r is the particle velocity (m/s) along the line from the source, positive outward. Because
the Green's function of each term is a delayed spike, the convolution with the wavelet is
again just a delay (plus one time derivative in the second term).

* The 1/r^2 term is the near field. It dominates within a fraction of a wavelength of the
  source and has the shape of the wavelet s itself.
* The 1/r term is the far field: v_r = d2M0/dt2 (tau) / (4*pi*rho*vp^3*r). It has the shape
  of the time derivative of s and dominates at many wavelengths. This is the classic
  isotropic-moment P radiation of Aki and Richards.

No 2-D version is implemented here. (In 2-D the same derivation starts from the 2-D Green's
function, a Hankel function H0_2(k*r) in the frequency domain, and the far field falls as
1/sqrt(r).)

Contents
--------
elastic_analytic_explosion_3D   the exact radial particle velocity v_r(t) at one distance r.

Why it is done this way
-----------------------
The explosion is the simplest elastic source with an exact answer, and it checks at once the
P-wave speed (arrival time), the amplitude convention of the moment source, the sign of the
injection, and the balance between near field and far field. The comparison with this
formula is what caught the sign error of the stress-glut injection in the engine
(tests/GeoHawk/simulations/test_elastic_cpml.py, test_p_wave_analytic_green_function).

This module is only used for checking. It uses numpy only (no GeoHawk physics module), and the
engine never imports it. The user layer `elastic_iso.forward` re-exports the public name. The other
engines have the same kind of answer-key module: maxwell/benchmark.py, acoustic/benchmark.py,
acoustic_vd/benchmark.py and telegrapher/benchmark.py.

References
----------
Aki and Richards (2002), Quantitative Seismology, 2nd ed., chapter 4 (elastic waves from a
point source).
"""

import numpy as np

__all__ = ["elastic_analytic_explosion_3D"]


def elastic_analytic_explosion_3D(r, t_axis, wavelet, dt, rho, vp):
    """Return the exact radial particle velocity v_r(t) at distance r from an explosion
    in a homogeneous, unbounded elastic solid.

    Physics
    -------
        v_r(r, t) = 1/(4*pi*rho*vp^2) * [ s(tau)/r^2  +  ds/dt(tau)/(vp*r) ],   tau = t - r/vp

    with s(t) the moment rate (the wavelet the engine injects). Near-field term 1/r^2,
    far-field term 1/r. See the module docstring for the derivation.

    Parameters
    ----------
    r : float
        Source-receiver distance (m). Must be > 0. At r = 0 the formula is infinite: the
        function returns inf/nan, and numpy only prints a RuntimeWarning (division by zero);
        no error is raised.
    t_axis : array, shape (nt_out,)
        Times (s) at which v_r is wanted, for example np.arange(nt) * dt.
    wavelet : array, shape (nt,)
        The moment rate s(t) (N*m/s), the same array that was injected into the engine.
        Sample k is taken to be at time k * dt, starting at t = 0.
    dt : float
        Sampling interval of `wavelet` (s).
    rho : float
        Density (kg/m^3).
    vp : float
        P-wave speed (m/s). The S-wave speed does not enter: no S wave radiates.

    Returns
    -------
    numpy.ndarray, float64, shape (nt_out,)
        Radial particle velocity v_r (m/s), positive = outward from the source.

    Examples
    --------
    >>> import numpy as np
    >>> dt = 1e-4; t = np.arange(400) * dt
    >>> s = np.exp(-((t - 0.01) / 0.002) ** 2)           # a smooth moment-rate pulse
    >>> v = elastic_analytic_explosion_3D(30.0, t, s, dt, rho=2000.0, vp=3000.0)
    >>> int(np.argmax(np.abs(v))) > 100                    # nothing arrives before r/vp = 10 ms
    True

    Pitfalls
    --------
    * The wavelet's time axis always starts at 0 (k * dt). If your engine run starts at a
      non-zero time, shift `t_axis` accordingly.
    * ds/dt is computed with numpy.gradient (centred difference, one-sided at the two ends).
      Use a wavelet sampled finely enough that this derivative is accurate.
    * The retarded wavelet is found by linear interpolation; values outside the wavelet's
      time range are taken as 0.
    * Compare this with the engine's radial velocity at a receiver on a coordinate axis
      through the source (for example vx at (x_s + r, y_s, z_s)), where v_r is one Cartesian
      component.
    """
    s = np.asarray(wavelet, dtype=np.float64).reshape(-1)
    t = np.asarray(t_axis, dtype=np.float64).reshape(-1)
    sdot = np.gradient(s, dt)                     # ds/dt, drives the far-field (1/r) term
    tau = t - float(r) / float(vp)                # retarded time (s)
    t0 = np.arange(s.size) * dt                   # the wavelet's own time axis, starting at 0
    s_tau = np.interp(tau, t0, s, left=0.0, right=0.0)
    sdot_tau = np.interp(tau, t0, sdot, left=0.0, right=0.0)
    # near field (1/r^2)  +  far field (1/r), both divided by 4*pi*rho*vp^2
    return (s_tau / r**2 + sdot_tau / (vp * r)) / (4.0 * np.pi * rho * vp**2)
