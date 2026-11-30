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

# Source: GeoHawk/models.py
import warnings

import matplotlib.pyplot as plt
import numpy as np

    
def create_linear_gradient_model(shape, value_range, axis=0, dtype=None):
    """
    Creates a 3D model with a linear gradient along a specified axis.

    This function is useful for generating simple synthetic velocity models
    for testing seismic simulation and inversion algorithms.

    Args:
        shape (tuple or list): The dimensions of the model (nx, ny, nz).
        value_range (tuple or list): The start and end values of the gradient, e.g., [1.0, 6.0].
        axis (int, optional): The axis along which to apply the gradient.
                               0 for x-axis, 1 for y-axis, 2 for z-axis.
                               Defaults to 0.
        dtype (np.dtype, optional): The desired data type of the output array.
                                    If None, np.float64 is used.
                                    Defaults to None.

    Returns:
        np.ndarray: A 3D NumPy array representing the model with the
                    specified linear gradient.

    Raises:
        ValueError: If the specified axis is not 0, 1, or 2.

    Example:
        >>> model_shape = (100, 1, 50) # nx, ny, nz
        >>> velocity_range_km_s = [1.5, 4.0]
        >>> z_gradient_model = create_linear_gradient_model(
        ...     shape=model_shape,
        ...     value_range=velocity_range_km_s,
        ...     axis=2
        ... )
        >>> print(z_gradient_model.dtype)
        float64
    """
    if dtype is None:
        dtype = np.float64

    if axis not in [0, 1, 2]:
        raise ValueError(f"Axis must be 0, 1, or 2, but got {axis}")

    # 1. Get the dimensions
    nx, ny, nz = shape
    start_val, end_val = value_range

    # 2. Create the 1D linear gradient
    gradient_size = shape[axis]
    gradient_1d = np.linspace(start_val, end_val, num=gradient_size, dtype=dtype)

    # 3. Reshape the gradient to allow for broadcasting across the model
    if axis == 0:
        # Reshape to (nx, 1, 1)
        reshaped_gradient = gradient_1d.reshape(nx, 1, 1)
    elif axis == 1:
        # Reshape to (1, ny, 1)
        reshaped_gradient = gradient_1d.reshape(1, ny, 1)
    else: # axis == 2
        # Reshape to (1, 1, nz)
        reshaped_gradient = gradient_1d.reshape(1, 1, nz)

    # 4. Create the full 3D model by broadcasting the gradient
    model = np.zeros(shape, dtype=dtype) + reshaped_gradient

    return model


_M2R_MODEL_TYPES = ("permittivity", "velocity", "impedance", "raw")


def medium2reflectivity(model, *, peak_frequency, wave_speed, dz, axis=-1,
                        model_type="permittivity", two_way=True, pad=True,
                        normalize=True):
    """
    Band-limited normal-incidence reflectivity image of a layered medium.

    This is the "ideal migrated image" of a model: the reflection coefficient
    of every interface, blurred in depth by the same Ricker pulse that a
    radar (or seismic) survey would use. It is the reference that a migrated
    image (RTM, Kirchhoff) is compared against.

    Physics
    -------
    A wave travelling down the depth axis meets the interface between sample
    k (impedance Z1 = Z[k]) and sample k+1 (impedance Z2 = Z[k+1]). The
    normal-incidence reflection coefficient of the electric field (or of the
    seismic pressure) is

        R[k] = (Z2 - Z1) / (Z2 + Z1)                  (dimensionless, -1..1)

    Impedance is the ratio of "push" to "flow" (see the glossary):

    * GPR in a non-magnetic medium: Z = sqrt(mu0 / eps) ~ 1 / sqrt(eps_r),
      so R = (n1 - n2) / (n1 + n2) with refractive index n = sqrt(eps_r).
      Going from air (eps_r = 1) into ground (eps_r = 4) gives R = -1/3.
    * EM wave speed v = c / sqrt(eps_r) is proportional to Z, so a velocity
      model gives the same R as the permittivity model it came from.
    * Seismic with constant density: Z = rho v ~ v.

    R[k] is stored at sample k (the interface really sits half a sample
    lower, at depth (k + 1/2) dz). The last sample has no interface below it
    and is set to 0.

    The spike series R is then convolved along depth with a zero-phase Ricker
    wavelet whose amplitude spectrum, as a function of spatial wavenumber k
    (cycles per metre), is

        A(k) ~ (k / kp)**2 * exp(-(k / kp)**2)

    with peak wavenumber kp. A pulse of peak frequency f travelling at speed v
    has wavelength v / f; in a depth image built from two-way travel times
    (down to the reflector and back up) the depth scale is v / 2, so

        kp = 2 f / v          (two_way=True,  the usual migrated image)
        kp =   f / v          (two_way=False, one-way propagation)

    Parameters
    ----------
    model : array_like, shape (..., nz, ...)
        The medium, 1-D, 2-D or 3-D. Its meaning is set by `model_type`:
        relative permittivity eps_r (dimensionless, >= 1 in practice),
        wave speed (m/s) or impedance (any consistent unit). All values must
        be finite; for the physical model types they must be > 0.
    peak_frequency : float
        Peak (centre) frequency f of the Ricker wavelet, in Hz.
        Example: 100e6 for a 100 MHz GPR antenna.
    wave_speed : float
        Mean propagation speed v used to turn frequency into wavenumber, in
        m/s. For GPR, v = c / sqrt(mean eps_r), with c = 3e8 m/s.
    dz : float
        Sample interval along `axis`, in metres.
    axis : int, optional
        The depth axis of `model`. Default -1 (last axis, the GeoHawk
        (nx, nz) and (nx, ny, nz) layouts). Negative values count from the end.
    model_type : {'permittivity', 'velocity', 'impedance', 'raw'}, optional
        How to turn `model` into impedance Z (default 'permittivity'):
        'permittivity': Z = 1 / sqrt(model); 'velocity': Z = model;
        'impedance': Z = model; 'raw': Z = model with no positivity check,
        that is R = (m2 - m1) / (m2 + m1) on whatever numbers are given (the
        formula used by this function before 2026-10; for a permittivity
        model it has the opposite sign of the true R and about twice its size).
    two_way : bool, optional
        True (default): kp = 2 f / v, the depth scale of a migrated image.
        False: kp = f / v.
    pad : bool, optional
        True (default): pad the depth axis with zeros before the FFT so that
        the wavelet does not wrap around from the bottom of the model to the
        top (the FFT treats the depth axis as periodic). False: no padding,
        as before 2026-10.
    normalize : bool, optional
        True (default): scale the wavelet so its peak in depth is exactly 1;
        an isolated interface then shows up with amplitude R, so the output
        is in units of reflection coefficient. False: unscaled spectrum
        (k/kp)**2 exp(-(k/kp)**2), as before 2026-10.

    Returns
    -------
    numpy.ndarray of float64, same shape as `model`
        The band-limited reflectivity image (dimensionless).

    Raises
    ------
    TypeError
        If a scalar parameter is not a real number or a flag is not a bool.
    ValueError
        If `model` is empty or not finite, a physical model has values <= 0,
        a scalar parameter is not positive, or `axis` / `model_type` is invalid.

    Why it is done this way
    -----------------------
    * Filtering in the wavenumber domain is an exact convolution with the
      sampled Ricker spectrum and costs one FFT per depth trace.
    * The Ricker spectrum is real and positive, so the wavelet is zero-phase:
      the peak of each event sits on its interface, as in a well-migrated
      image.
    * Padding: without it, a strong contrast near the bottom leaks into the
      top few metres of the image (the circular-convolution wrap-around).
      We append ceil(1.5 / (kp dz)) zero samples; the Ricker wavelet has
      decayed below 1e-7 of its peak at that distance.
    * Normalisation: the depth wavelet at zero lag equals the mean of the
      discrete filter, so dividing the filter by its mean puts the peak at 1.

    Pitfalls
    --------
    * `wave_speed` is the true propagation speed. Old code passed v / 2 to
      reproduce the two-way depth scale; with two_way=True do not halve it.
    * If kp dz > 0.25 the wavelet is sampled with fewer than four points per
      wavelength and its spectrum is cut at the Nyquist wavenumber 1/(2 dz);
      a warning is issued.
    * The reflectivity of the air above a topographic surface is not removed
      here; mask it afterwards if needed.

    Examples
    --------
    Air (eps_r = 1) over dry sand (eps_r = 4), interface between samples 199
    and 200, 100 MHz antenna, dz = 0.025 m. The image peaks on the interface
    with the reflection coefficient R = (1 - 2) / (1 + 2) = -1/3:

    >>> import numpy as np
    >>> from GeoHawk.data_processing.models import medium2reflectivity
    >>> eps = np.ones(400)
    >>> eps[200:] = 4.0
    >>> refl = medium2reflectivity(eps, peak_frequency=100e6,
    ...                            wave_speed=3e8 / np.sqrt(eps.mean()), dz=0.025)
    >>> print(f"{refl[199]:.4f}")
    -0.3333

    The pre-2026-10 output, bit for bit for a float64 model (old call
    medium2reflectivity(eps, cf, vel_mean, axis, dz)[0]) is

        medium2reflectivity(eps, peak_frequency=cf, wave_speed=vel_mean, dz=dz,
                            axis=axis, model_type='raw', two_way=False,
                            pad=False, normalize=False)
    """
    # --- check the inputs ------------------------------------------------
    for name, value in (("peak_frequency", peak_frequency),
                        ("wave_speed", wave_speed), ("dz", dz)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"'{name}' must be a real number, got {type(value).__name__}.")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"'{name}' must be finite and > 0, got {value}.")
    for name, value in (("two_way", two_way), ("pad", pad), ("normalize", normalize)):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"'{name}' must be True or False, got {value!r}.")
    if model_type not in _M2R_MODEL_TYPES:
        raise ValueError(f"'model_type' must be one of {_M2R_MODEL_TYPES}, got {model_type!r}.")
    m = np.asarray(model, dtype=np.float64)
    if m.ndim == 0 or m.size == 0:
        raise ValueError("'model' must be a non-empty array with at least one axis.")
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)) or not -m.ndim <= axis < m.ndim:
        raise ValueError(f"'axis' must be an integer in [-{m.ndim}, {m.ndim - 1}], got {axis!r}.")
    axis = int(axis) % m.ndim
    if not np.all(np.isfinite(m)):
        raise ValueError("'model' contains NaN or Inf.")
    if model_type != "raw" and np.any(m <= 0):
        raise ValueError(f"'model' must be > 0 everywhere for model_type={model_type!r}.")

    # --- impedance and spike reflectivity R[k] = (Z[k+1]-Z[k])/(Z[k+1]+Z[k]) ---
    z_imp = 1.0 / np.sqrt(m) if model_type == "permittivity" else m
    nz = z_imp.shape[axis]
    upper = z_imp.take(indices=range(nz - 1), axis=axis)     # Z1, above each interface
    lower = z_imp.take(indices=range(1, nz), axis=axis)      # Z2, below each interface
    spikes = np.diff(z_imp, axis=axis) / np.add(upper, lower)
    pad_width = [(0, 0)] * m.ndim
    pad_width[axis] = (0, 1)                                  # no interface below the last sample
    spikes = np.pad(spikes, pad_width, mode="constant", constant_values=0)

    # --- Ricker filter in wavenumber (cycles per metre) ------------------------
    kp = peak_frequency / wave_speed
    if two_way:
        kp = 2.0 * kp
    if kp * dz > 0.25:
        warnings.warn(f"medium2reflectivity: kp*dz = {kp * dz:.3f} > 0.25; fewer than four "
                      "samples per wavelength, the Ricker spectrum is cut at Nyquist.", stacklevel=2)
    n_pad = int(np.ceil(1.5 / (kp * dz))) if pad else 0
    if n_pad:
        pad_width[axis] = (0, n_pad)                          # zeros: homogeneous medium below
        spikes = np.pad(spikes, pad_width, mode="constant", constant_values=0)
    n_fft = spikes.shape[axis]
    k = np.fft.fftfreq(n_fft, d=dz)
    k_over_kp_sq = (k / kp) ** 2
    filter_k = k_over_kp_sq * np.exp(-k_over_kp_sq)
    if normalize:
        filter_k = filter_k / filter_k.mean()                 # depth wavelet peak (zero lag) = 1
    shape = [1] * m.ndim
    shape[axis] = n_fft

    # --- convolve along depth and drop the padding ----------------------------
    image = np.real(np.fft.ifft(np.fft.fft(spikes, axis=axis) * filter_k.reshape(shape), axis=axis))
    if n_pad:
        image = image.take(indices=range(nz), axis=axis)
    return image


def vins2tz(vins=None, z=None, nlegs=None, tnot=0.0, example=None):
    """
    This function is originally from CREWES MATLAB toolbox.
    Converts instantaneous velocity versus depth to a two-way time-depth curve.

    Parameters:
        vins (ndarray): Column vector of instantaneous velocities.
        z (ndarray): Vector of depths corresponding to `vins`.
        nlegs (int, optional): Number of points desired on the time-depth curve.
                               Default is `len(z)`.
        tnot (float, optional): Two-way travel time to depth `z[0]`.
                                Default is 0. 
        example (int, optional): If set to 1, runs a demonstration example.

    Returns:
        2*t (1darray): Two-way travel times (seconds) corresponding to `zout`.
        zout (1darray): Depths (meters) corresponding to `t`.
    """
    if example == 1:
        # Example inputs
        num_layers = 40  # Number of layers
        vins = np.random.uniform(1500, 3000, num_layers)  # Random velocities in m/s
        z = np.linspace(0, 5000, num_layers)  # Depths in meters
        nlegs = 10 # Desired number of points on the time-depth curve
        tnot = 0.0 # Starting two-way travel time

        # Generate the time-depth curve. vins2tz returns TWO arrays (two-way times, depths),
        # not one table, so unpack them.
        t_twoway, z_out = vins2tz(vins, z, nlegs=nlegs, tnot=tnot)

        # Plot the result: depth on the horizontal axis, two-way time on the vertical axis
        plt.plot(z_out, t_twoway, 'b-', marker='o', label="Two-Way Time-Depth Curve")
        plt.title('Two-Way Time-Depth Curve')
        plt.xlabel('Depth (m)')
        plt.ylabel('Two-Way Time (s)')
        plt.grid(True)
        plt.legend()
        plt.show()

        return

    if nlegs is None:
        nlegs = len(z)

    # Resample depths
    if nlegs < len(z):
        zout = np.linspace(np.min(z), np.max(z), nlegs)
    else:
        zout = z

    # Calculate two-way travel times
    t, _ = vint2t(vins, z, zout, tnot / 2)  # Only use t1 from vint2t

    # # Combine time and depth into a single array
    # tzcurve = np.column_stack((2 * t, zout))
    return 2*t, zout


def vint2t(vint=None, z=None, zout=None, tnot=None, example=None):
    """
    This function is originally from CREWES MATLAB toolbox.
    Computes one-way vertical travel time given interval velocity versus depth.

    Parameters:
        vint (ndarray): Vector of interval velocities [m/s].
        z (ndarray): Vector of depths for each interval velocity [meter].
                     `vint[k]` is the velocity between `z[k]` and `z[k+1]`.
        zout (ndarray, optional): Vector of depths [meter] for which vertical travel times
                                  are desired. Default is `z`.
        tnot (float, optional): Constant time shift [seconds].
                                Default is `z[0] / vint[0]`.
        example (int, optional): If set to 1, runs a demonstration example.

    Returns:
        t1 (ndarray): One-way vertical travel times (seconds) corresponding to `zout`.
        t2 (ndarray): One-way vertical travel times (seconds) corresponding to `z`.

    The velocity is piecewise constant (vint[k] from z[k] to z[k+1]), so `t2` does not depend on
    which extra depths `zout` asks for, and a depth zq inside layer k gets
    t(zq) = t(z[k]) + (zq - z[k]) / vint[k].
    """
    if example == 1:
        # Demo: Vint2t function
        num_layers = 40  # Number of layers
        vint = np.random.uniform(1500, 3000, num_layers)  # Random velocities in m/s
        z = np.linspace(0, 5000, num_layers)  # Depths in meters
        zout = z  # Desired depths for travel times
        tnot = 0.0  # Starting one-way travel time

        # Compute travel times
        t1, t2 = vint2t(vint, z, zout=zout, tnot=tnot)

        # Plot the results
        plt.figure(figsize=(8, 6))

        # Plot t1 (zout) and t2 (z)
        plt.plot(zout, t1, 'r-', label="Travel Time (zout)")
        plt.plot(z, t2, 'b--', marker='o', label="Travel Time (z)")
        plt.title('One-Way Vertical Travel Times')
        plt.xlabel('Depth (m)')
        plt.ylabel('Time (s)')
        plt.legend()
        plt.grid(True)
        plt.show()

        return

    if tnot is None:
        tnot = z[0] / vint[0]

    if len(vint) != len(z):
        raise ValueError("vint and z must be vectors of the same length")

    # Default case: calculate times at original depths
    if zout is None:
        vint = np.array(vint).flatten()
        z = np.array(z).flatten()

        # Compute dz
        dz = np.diff(z)

        # Integrate
        t = np.zeros(len(z))
        t[1:] = np.cumsum(dz / vint[:-1])
        t += tnot

        return t, t

    # Case when zout is provided.
    #
    # Physics: vint[k] is the INTERVAL velocity, i.e. the velocity is constant from z[k] down to
    # z[k+1] (and the last velocity continues below z[-1]). The one-way time down to a depth zq
    # in layer k is therefore
    #
    #     t(zq) = t(z[k]) + (zq - z[k]) / vint[k],    z[k] <= zq < z[k+1].
    #
    # The velocity is NOT interpolated between knots: interval velocity is piecewise constant
    # by definition. (Until 2026-10-07 the code interpolated vint linearly to the extra depths and
    # integrated across the merged list, so asking for extra output depths changed the times at
    # the ORIGINAL depths, e.g. v=[1000,2000,4000] m/s, z=[0,100,200] m gave t(100 m) = 0.1 s
    # without zout but 0.0833 s with zout=[50,150] -- O151.)
    vint = np.array(vint).flatten()
    z = np.array(z).flatten()
    zout = np.array(zout).flatten()

    # Times at the original depths: exactly the same arithmetic as the zout=None branch above,
    # so they are bit-for-bit independent of which extra depths were asked for.
    t2 = np.zeros(len(z))
    t2[1:] = np.cumsum(np.diff(z) / vint[:-1])
    t2 += tnot

    # Layer that holds each requested depth: the last knot at or above it. Depths above z[0]
    # use the first layer (time extrapolated upward with vint[0]); depths below z[-1] use the
    # last velocity, which continues downward.
    k = np.clip(np.searchsorted(z, zout, side='right') - 1, 0, len(z) - 1)
    t1 = t2[k] + (zout - z[k]) / vint[k]

    return t1, t2


def vint2vave(vint, t, tout=None):
    """
    This function is originally from CREWES MATLAB toolbox.
    Computes average velocity as a function of time given interval velocity as a function of time.

    Parameters:
        vint (ndarray): Vector of interval velocities.
        t (ndarray): Vector of times corresponding to `vint`.
        tout (ndarray, optional): Vector of output times at which average velocity estimates are
                                  desired. Requirement: `tout >= t[0]`. Default is `t`.

    Returns:
        vave (ndarray): Average velocity vector corresponding to times in `tout` (or `t` if `tout` is None).
            vave(tau) is the time-average of vint from t[0] to tau (vint[i] holds on [t[i], t[i+1])),
            so vave(t[0]) = vint[0]; the same node convention as `vint2vrms`. Beyond t[-1] it is
            held constant. Example: vint = [1, 2, 3] at t = [0, 1, 2] gives [1, 1, 1.5].
    """
    # Ensure inputs are 1D numpy arrays
    vint = np.asarray(vint).flatten()
    t = np.asarray(t).flatten()

    if len(vint) != len(t):
        raise ValueError('vint and t must have the same length')

    # Physics: vint[i] is the interval velocity on [t[i], t[i+1]). The AVERAGE velocity at a
    # time tau is the time-average of the interval velocity from the first knot down to tau,
    #
    #     vave(tau) = (1 / (tau - t[0])) * integral_{t[0]}^{tau} vint(t) dt,
    #
    # the same node convention as vint2vrms (which averages vint^2 instead and takes the square
    # root). At the first knot the interval is empty and the limit is vave(t[0]) = vint[0].
    # (Until 2026-10-07 vave[i] held the average down to t[i+1], one interval late:
    # [1, 2, 3] at t = [0, 1, 2] gave [1, 1.5, 1.5]; by the definition it is [1, 1, 1.5] -- O151.)
    if np.any(np.diff(t) <= 0):
        raise ValueError('t must be strictly increasing')
    # Running integral of vint dt at the knots: cum[i] = integral from t[0] to t[i].
    cum = np.concatenate(([0.0], np.cumsum(vint[:-1] * np.diff(t))))

    if tout is None:
        vave = np.empty(len(t), dtype=float)
        vave[0] = vint[0]
        vave[1:] = cum[1:] / (t[1:] - t[0])
        return vave

    tout = np.asarray(tout, dtype=float).flatten()
    if np.any(tout < t[0]):
        raise ValueError('tout must be greater than or equal to t[0]')
    # Beyond the last knot the average velocity is held constant (CREWES convention; this is
    # what vzmod2vavemod's flag=1, "constant extrapolation of the average velocity", relies on).
    tq = np.minimum(tout, t[-1])
    k = np.clip(np.searchsorted(t, tq, side='right') - 1, 0, len(t) - 1)
    integral = cum[k] + vint[k] * (tq - t[k])     # exact: vint is constant inside each interval
    span = tq - t[0]
    vave = np.full(len(tq), float(vint[0]))       # tau = t[0]: the limit vint[0]
    pos = span > 0
    vave[pos] = integral[pos] / span[pos]
    return vave


def vrms2vint(vrms, t, flag=0):
    """
    This function is originally from CREWES MATLAB toolbox.
    Convert RMS velocity to interval velocity.

    Parameters:
        vrms (ndarray): Vector of RMS velocities.
        t (ndarray): Vector of times corresponding to `vrms`.
        flag (int, optional): 0 to return nonphysical interval velocities as NaN.
                              1 to interpolate interval velocities from neighbors to
                              replace non-physical results. Default is 0.

    Returns:
        vint (ndarray): Interval velocity vector corresponding to times in `t`.
    """
    # Ensure inputs are 1D numpy arrays
    vrms = np.asarray(vrms).flatten()
    t = np.asarray(t).flatten()

    if len(vrms) != len(t):
        raise ValueError('vrms and t must have the same length')

    nt = len(t)
    vint_sq = np.zeros_like(vrms, dtype=float)
    vrms2 = vrms ** 2

    # Compute interval velocity squared (Dix equation)
    dt = np.diff(t)
    vint_sq[:-1] = (vrms2[1:] * (t[1:] - t[0]) - vrms2[:-1] * (t[:-1] - t[0])) / dt

    # Find and process non-physical (negative squared velocity) values
    ind = np.where(vint_sq < 0)[0]
    
    if len(ind) > 0:
        if flag == 1:
            ilive = np.where(vint_sq > 0)[0]
            # Interpolate missing values (Note: np.interp uses constant extrapolation at boundaries)
            vint_sq[ind] = np.interp(t[ind], t[ilive], vint_sq[ilive])
        else:
            vint_sq[ind] = np.nan

    # Compute interval velocity (suppress RuntimeWarning for any remaining NaNs)
    with np.errstate(invalid='ignore'):
        vint = np.sqrt(vint_sq)

    # Set the last element equal to the second-to-last
    if nt > 1:
        vint[-1] = vint[-2]

    return vint


def vzmod2vavemod(vel, z, dt, tmax, flag=1):
    """
    This function is originally from CREWES MATLAB toolbox.
    Compute Vave(x,t) from Vint(x,z). Converts an interval velocity model in depth
    (such as models required for finite difference modelling) into an average velocity
    model in time (such as is required for time-depth conversion).

    Parameters:
        vel (ndarray): The input velocity model in depth. Each row is a constant depth.
                       Can be 1D (single location) or 2D.
        z (ndarray): Depth coordinate for vel. Requirement: `len(z) == vel.shape[0]`.
        dt (float): Desired time sample rate.
        tmax (float): Maximum two-way time desired.
        flag (int, optional): 1 to extend the average velocity to tmax by constant extrapolation.
                              2 to extend the interval velocity model to tmax by constant
                              extrapolation. Default is 1.

    Returns:
        vave (tuple of ndarrays): Length 2 tuple. 
                                  vave[0] is the average velocity in time (vavet), suitable for time->depth conversion. 
                                  vave[1] is the average velocity in depth (vavez), suitable for depth->time conversion.
        t (ndarray): Output two-way time coordinate.
    """
    # Ensure inputs are numpy arrays
    vel = np.asarray(vel)
    if vel.ndim == 1:
        vel = vel.reshape(-1, 1) # Force to 2D column if it's a 1D array
        
    z = np.asarray(z).flatten()

    if len(z) != vel.shape[0]:
        raise ValueError('vel and z sizes are not compatible')

    nx = vel.shape[1]
    
    # Equivalent to MATLAB's (0:dt:tmax)'
    # Added dt/10 to safely include the tmax endpoint avoiding floating point truncation
    t = np.arange(0, tmax + (dt / 10), dt) 
    
    vavet = np.zeros((len(t), nx), dtype=float)
    vavez = np.zeros((len(z), nx), dtype=float)

    for k in range(nx):
        # Note: vint2t is assumed to be defined in your namespace
        tv = 2 * vint2t(vel[:, k], z)[0] 
        
        if tv[-1] < tmax and flag == 2:
            tv[-1] = tmax
            
        # Note: vint2vave is assumed to be defined in your namespace
        vavetmp = vint2vave(vel[:, k], tv, t)
        
        # Find and replace NaNs with the value right before the first NaN
        ind = np.where(np.isnan(vavetmp))[0]
        if len(ind) > 0:
            if ind[0] > 0:
                vavetmp[ind] = vavetmp[ind[0] - 1]
            else:
                vavetmp[ind] = 0.0 # Fallback if the first element is NaN
                
        vavet[:, k] = vavetmp
        
        # Compute corresponding depths
        zt = t * vavetmp / 2.0
        
        # Average velocity in depth (MATLAB's interp1 defaults to linear interpolation with NaN for out-of-bounds)
        # Using np.interp with left and right bounds as NaN to match MATLAB's default behavior
        vavez[:, k] = np.interp(z, zt, vavetmp, left=np.nan, right=np.nan)
        
        # Print progress
        if (k + 1) % 100 == 0:
            print(f'Finished location {k + 1} of {nx}')

    vave = (vavet, vavez)
    
    return vave, t


def vint2vrms(vint, t, tout=None):
    """RMS velocity from interval velocity (CREWES ``vint2vrms`` convention).

    ``vint[i]`` is the interval velocity on ``[t[i], t[i+1])``; the last interval
    velocity extends beyond ``t[-1]``.  The RMS velocity at time ``tau`` is

        vrms(tau) = sqrt( (1 / (tau - t[0])) * integral_{t[0]}^{tau} vint(t)^2 dt )

    with the degenerate point ``vrms(t[0]) = vint[0]``.

    Args:
        vint (ndarray): Interval velocities, one per knot time. ``len(vint) == len(t)``.
        t (ndarray): Knot times (monotonically increasing; typically two-way times).
        tout (ndarray, optional): Times at which to evaluate vrms. Defaults to ``t``.

    Returns:
        ndarray: RMS velocities at ``tout`` (same length).
    """
    vint = np.asarray(vint, dtype=float).flatten()
    t = np.asarray(t, dtype=float).flatten()
    if len(vint) != len(t):
        raise ValueError(f"vint and t must have the same length, got {len(vint)} vs {len(t)}")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")
    tout = t if tout is None else np.asarray(tout, dtype=float).flatten()
    # Cumulative integral of vint^2 dt at the knots: cum[i] = integral_{t[0]}^{t[i]}.
    cum = np.concatenate(([0.0], np.cumsum(vint[:-1] ** 2 * np.diff(t))))
    idx = np.clip(np.searchsorted(t, tout, side='right') - 1, 0, len(t) - 1)
    integral = cum[idx] + vint[idx] ** 2 * (tout - t[idx])
    span = tout - t[0]
    vrms = np.full_like(span, vint[0])          # tau <= t[0] -> degenerate limit vint[0]
    pos = span > 0
    vrms[pos] = np.sqrt(integral[pos] / span[pos])
    return vrms


def vzmod2vrmsmod(vel, z, dt, tmax, flag=1):
    """
    This function is originally from CREWES MATLAB toolbox.
    Compute Vrms(x,t) from Vint(x,z). Converts an interval velocity model in depth
    (such as models required for finite difference modelling) into an rms velocity
    model in time (such as is required for Kirchhoff time migration).

    Parameters:
        vel (ndarray): The input velocity model in depth. Each row is a constant depth.
                       Can be 1D (single location) or 2D.
        z (ndarray): Depth coordinate for vel. Requirement: `len(z) == vel.shape[0]`.
        dt (float): Desired time sample rate.
        tmax (float): Maximum two-way time desired.
        flag (int, optional): 1 to extend the rms velocity to tmax by constant extrapolation.
                              2 to extend the interval velocity model to tmax by constant
                              extrapolation. Default is 1.

    Returns:
        vrms (ndarray): The output RMS velocity matrix in time.
        t (ndarray): Output two-way time coordinate.
    """
    # Ensure inputs are numpy arrays
    vel = np.asarray(vel)
    if vel.ndim == 1:
        vel = vel.reshape(-1, 1)  # Force to 2D column if it's a 1D array
        
    z = np.asarray(z).flatten()

    if len(z) != vel.shape[0]:
        raise ValueError('vel and z sizes are not compatible')

    nx = vel.shape[1]
    
    # Equivalent to MATLAB's (0:dt:tmax)
    # Added dt/10 to safely include the tmax endpoint avoiding floating point truncation
    t = np.arange(0, tmax + (dt / 10), dt)
    
    vrms = np.zeros((len(t), nx), dtype=float)

    for k in range(nx):
        # Extract the 't' array from the returned tuple using [0]
        tv = 2 * vint2t(vel[:, k], z)[0]
        
        # Extend the last interval velocity if needed
        if tv[-1] < tmax and flag == 2:
            tv[-1] = tmax
            
        vrms[:, k] = vint2vrms(vel[:, k], tv, t)
        
        # Print progress
        if (k + 1) % 100 == 0:
            print(f'Finished location {k + 1} of {nx}')

    return vrms, t



