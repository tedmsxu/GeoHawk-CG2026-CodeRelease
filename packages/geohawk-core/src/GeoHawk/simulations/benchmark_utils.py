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

"""Error measures and plots for comparing a simulated trace with a reference trace.

Every engine is checked by comparing what it computes with a reference: an exact (analytic)
solution from one of the benchmark files (`<engine>/benchmark.py`, for example `elastic_iso/benchmark.py`), or
a second simulation on a much larger grid. The functions here turn such a comparison into one
number or one plot. They work on plain arrays and do not care which wave equation produced them
(pressure, particle velocity or electric field). Background: glossary entries *analytic
benchmark*, *dB*, *convergence order* (docs/GLOSSARY.md).

Physics
-------
Relative L2 error of a simulated trace u against a reference trace u_ref (both sampled at
the same times, any unit):

    err = sqrt( sum (u - u_ref)^2 / sum u_ref^2 )                  (dimensionless)

It is a ratio of RMS (root-mean-square) amplitudes: 0.01 means the difference has 1 % of the
RMS size of the reference (that is 0.01 % of its energy, since energy goes as amplitude^2).

Error in decibels, for the reflection from an absorbing boundary: run the same model twice,
once with the absorbing layer under test and once on a grid so large that no reflection can
come back in the recorded time ("pseudo-infinite"). Their difference is the reflected wave.
Expressed relative to the peak of the reference:

    error_dB(t) = 20 * log10( |u(t) - u_ref(t)| / max|u_ref| )

-60 dB means the reflection is 1/1000 of the peak amplitude.

Convergence order: the error of a finite-difference solution of order p falls like dx^p
when the grid spacing dx is refined. On a log-log plot of error against dx this is a straight
line of slope p.

Contents
--------
calculate_l2_error                 relative L2 error of one trace (or array) against a reference.
calculate_boundary_reflection_dB   error in dB relative to the reference peak, sample by sample.
plot_boundary_reflection           plot of that dB error against time.
plot_spatial_convergence           log-log plot of L2 error against dx, with the fitted slope.

Why it is done this way
-----------------------
These functions live here, not in devito_utils.py, because they import matplotlib and are
only used for checking; devito_utils.py is part of every simulation and is kept free of
plotting. Nothing that runs a simulation imports this file. maxwell/benchmark.py re-exports
these names so that older scripts that import them from there keep working.
"""

import numpy as np
import matplotlib.pyplot as plt

__all__ = [
    "calculate_l2_error", "calculate_boundary_reflection_dB",
    "plot_boundary_reflection", "plot_spatial_convergence",
]


def calculate_boundary_reflection_dB(E_test: np.ndarray, E_ref: np.ndarray) -> np.ndarray:
    """Return the difference between a test and a reference field, in dB relative to the
    reference peak, sample by sample.

    Physics
    -------
        error_dB = 20 * log10( |E_test - E_ref| / max|E_ref| )

    Used for the reflection from an absorbing boundary: `E_test` from a run with the boundary
    under test, `E_ref` from a run on a grid so large that nothing comes back from its edges
    (a "pseudo-infinite" grid). Their difference is the spurious reflection.

    Parameters
    ----------
    E_test : array
        Test field or trace, any unit and shape, for example (nt,) or (nt, n_rec).
    E_ref : array
        Reference, same unit and shape as `E_test`.

    Returns
    -------
    numpy.ndarray, same shape as the inputs
        Error in dB (0 dB = as large as the reference peak; -60 dB = 1/1000 of it).

    Raises
    ------
    ValueError
        If `E_ref` is zero everywhere.

    Pitfalls
    --------
    * The normalisation is by the GLOBAL peak of the reference, not sample by sample.
    * Where the two inputs are equal, the difference is replaced by 1e-20 (absolute, in the
      unit of the inputs) to avoid log10(0). The resulting floor is 20*log10(1e-20/max|E_ref|)
      dB, for example -400 dB when max|E_ref| = 1; it depends on the amplitude scale.

    Notes for maintainers
    ---------------------
    * The original docstring carried the marker "[cite: 78]", whose source document is not
      named in the library.
    """
    # Ensure inputs are numpy arrays
    E_test = np.asarray(E_test)
    E_ref = np.asarray(E_ref)

    max_ref = np.max(np.abs(E_ref))
    if max_ref == 0:
        raise ValueError("Reference field is entirely zero. Cannot calculate dB error.")

    diff = np.abs(E_test - E_ref)

    # Avoid log10(0) by enforcing a strict numerical floor (e.g., -120 dB limit).
    # Note: the floor is the absolute value 1e-20, so the dB floor is 20*log10(1e-20/max_ref),
    # e.g. -400 dB when max_ref = 1, not a fixed -120 dB (see the docstring, Pitfalls).
    diff = np.maximum(diff, 1e-20)

    error_dB = 20.0 * np.log10(diff / max_ref)
    return error_dB


def calculate_l2_error(E_fdtd: np.ndarray, E_ana: np.ndarray) -> float:
    """Return the relative L2 error of a simulated field against a reference (dimensionless).

    Physics
    -------
        err = sqrt( sum (E_fdtd - E_ana)^2 / sum E_ana^2 )

    the sums running over every sample (all times, and all receivers if 2-D arrays are given).
    0 is a perfect match. A trace that is zero everywhere gives 1; a trace with the right
    shape and amplitude but the wrong sign gives 2.

    Parameters
    ----------
    E_fdtd : array
        The simulated trace(s), any unit, for example shape (nt,) or (nt, n_rec).
    E_ana : array
        The reference trace(s) (analytic or a fine-grid run), same unit and shape.

    Returns
    -------
    float
        The relative L2 error.

    Raises
    ------
    ValueError
        If the reference is zero everywhere.

    Examples
    --------
    >>> import numpy as np
    >>> ref = np.array([0.0, 1.0, -0.5])
    >>> round(float(calculate_l2_error(1.1 * ref, ref)), 6)     # 10 % too large everywhere
    0.1

    Pitfalls
    --------
    * Very sensitive to a small time shift: a trace delayed by a fraction of a period can have
      a large error although its amplitude is right. Check arrival times separately.
    * The two arrays must be on the same time axis; nothing is interpolated here.

    Notes for maintainers
    ---------------------
    * The original docstring carried the marker "[cite: 86]", whose source document is not
      named in the library.
    """
    E_fdtd = np.asarray(E_fdtd)
    E_ana = np.asarray(E_ana)

    numerator = np.sum((E_fdtd - E_ana)**2)
    denominator = np.sum(E_ana**2)

    if denominator == 0:
        raise ValueError("Analytical field is entirely zero. Cannot calculate normalized L2 error.")

    return np.sqrt(numerator / denominator)


def plot_boundary_reflection(t_array: np.ndarray, error_dB: np.ndarray, title: str = "Boundary Reflection Error"):
    """Plot the dB error from `calculate_boundary_reflection_dB` against time, and show it.

    Parameters
    ----------
    t_array : array, shape (nt,)
        Times in s. The x axis is labelled in ns (GPR time scale): t_array * 1e9.
    error_dB : array, shape (nt,)
        The error in dB.
    title : str
        Plot title.

    A dashed line marks -60 dB (a reflection of 1/1000 of the peak), a common target for a
    good absorbing boundary. The figure is shown with plt.show(), which waits for the window
    to close in an interactive session.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(t_array * 1e9, error_dB, label="Reflection Error", color="red")
    plt.axhline(-60, color='gray', linestyle='--', label="-60 dB Threshold")
    plt.title(title)
    plt.xlabel("Time (ns)")
    plt.ylabel("Error (dB)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_spatial_convergence(dx_array: list, l2_errors: list):
    """Plot the L2 error against grid spacing on log-log axes, to measure the convergence order.

    Physics
    -------
    If the error behaves like err = C * dx^p, then log10(err) = log10(C) + p * log10(dx): a
    straight line of slope p on log-log axes. The slope p is fitted by least squares through
    all points and shown in the legend. A dashed reference line of slope 2 is drawn through
    the first point. Slope 2 is what the standard Yee scheme gives (the classic finite-
    difference method for Maxwell's equations, with E and H stored half a cell and half a
    time step apart; second order in space and time). A higher-order spatial stencil can give a steeper slope until the second-order
    time-stepping error takes over.

    Parameters
    ----------
    dx_array : list of float
        Grid spacings (m), one per run.
    l2_errors : list of float
        The relative L2 error of each run (see `calculate_l2_error`), same length.

    Pitfalls
    --------
    * The fit uses every point. Points so coarse that the wave is badly under-sampled, or so
      fine that rounding error or time-step error dominates, bend the line and bias the slope.
    * The figure is shown with plt.show(), which waits for the window to close.

    Notes for maintainers
    ---------------------
    * The original docstring carried the marker "[cite: 90]", whose source document is not
      named in the library.
    """
    dx_array = np.array(dx_array)
    l2_errors = np.array(l2_errors)

    # Fitted slope of log10(error) against log10(dx) = the measured convergence order
    # (should be ~2 for standard Yee algorithm)
    coeffs = np.polyfit(np.log10(dx_array), np.log10(l2_errors), 1)
    slope = coeffs[0]

    plt.figure(figsize=(8, 8))
    plt.loglog(dx_array, l2_errors, marker='o', linestyle='-', label=f"FDTD Error (Slope: {slope:.2f})")

    # Plot a perfect reference slope of 2, through the first (dx, error) point
    ref_y = l2_errors[0] * (dx_array / dx_array[0])**2
    plt.loglog(dx_array, ref_y, linestyle='--', color='gray', label="Theoretical 2nd Order")

    plt.title("Spatial Convergence Benchmark")
    plt.xlabel("Grid Spacing (m)")
    plt.ylabel("L2 Error Norm")
    plt.grid(True, which="both", ls="--")
    plt.legend()
    plt.tight_layout()
    plt.show()
