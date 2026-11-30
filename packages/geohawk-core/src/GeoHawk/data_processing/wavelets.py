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

# Source: software_GeoHawk_pkg_v1/src/GeoHawk/data/wavelets.py
"""Source wavelets: the time signal that a source injects into a wave simulation.

A wave simulation needs to know not only where a source is, but also how it moves in time:
this "source time function" or wavelet (see glossary: *wavelet*) is a short pulse, sampled
at the simulation time step dt. Every function here returns such a pulse as a NumPy array.
The functions use only NumPy (and SciPy for the Hermite polynomials); there is no wave
equation in this file (glossary: *wavelet*, docs/GLOSSARY.md).

Physics
-------
A wavelet is described by its shape in time and by its amplitude spectrum (how much of each
frequency it contains). Three properties matter for modelling:

* the peak frequency f_c (Hz), which sets the dominant wavelength v / f_c that the grid
  must resolve (see glossary: *dispersion (numerical)*);
* the highest frequency with significant energy (about 2.5 f_c for a Ricker), which sets
  the grid spacing;
* the lowest frequencies: a wavelet whose samples do not add up to zero has a static
  (zero-frequency) part, i.e. it pushes the medium permanently. A real transducer or GPR
  antenna cannot do that.

Two kinds of wavelet are built here:

* pulses that start near zero at t = 0 and are ready to inject (Ricker, Gaussian
  derivatives, Blackman-Harris pulse, tone bursts);
* zero-phase or phase-rotated band-pass wavelets centred on t = 0 (trapezoid, box),
  returned together with their time axis; they must be delayed before use as a source.

Contents
--------
create_ricker_wavelet               The Ricker pulse (2nd derivative of a Gaussian), or
                                    its scaled time integral.
create_gaussian_derivative_wavelet  Even derivatives of a Gaussian (order 2 = Ricker shape),
                                    peak placed at f_c; for small late-time tails.
create_blackman_harris_pulse        Time derivative of a smooth 4-term cosine bell.
create_trapezoidal_wavelet          Band-pass wavelet with a trapezoidal spectrum.
create_rotated_wavelet              Band-pass wavelet with a box spectrum and phase rotation.
create_blackman_harris_tone_burst   Sine carrier under a Blackman-Harris bell (ultrasound).
create_gaussian_modulated_sine      Sine carrier under a Gaussian bell (ultrasound).

Why it is done this way
-----------------------
Each function returns plain samples, with sample k at time k * time_step (or at
(k - nh) * time_step for the centred wavelets). An engine receives only these samples, so
you can also pass a wavelet you built yourself. The default precision differs between
functions: the older ones give float32, the Gaussian-derivative and burst functions give
float64 (the reason for float64 is given in create_gaussian_derivative_wavelet).

References
----------
Ricker (1953), Geophysics 18, 10-40.
Harris (1978), Proceedings of the IEEE 66, 51-83 (Blackman-Harris windows).
"""
import numpy as np
import math
from typing import Optional, Tuple

from GeoHawk.data_processing.utils import get_next_power_of_two


def create_ricker_wavelet(
    center_frequency: float = 25.0,
    time_step: float = 0.001,
    num_samples: int = 500,
    integral: bool = False,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """Return a Ricker wavelet (or its scaled time integral), sampled every `time_step` seconds.

    Physics
    -------
    The Ricker wavelet is the negative, normalised second derivative of a Gaussian. It is the
    usual zero-phase test pulse in seismic and GPR modelling ("zero-phase": every frequency
    has phase 0 at the peak, so the pulse is symmetric about its peak):

        w(t) = (1 - 2 tau^2) * exp(-tau^2),    tau = pi * f_c * (t - 1.5 / f_c)

    f_c (Hz) is the peak frequency of its amplitude spectrum, and tau is a dimensionless time.
    The pulse is delayed by 1.5 periods (1.5 / f_c seconds), so that it starts close to zero at
    t = 0 instead of being cut in half. With `integral=True` the function returns

        W(t) = tau * exp(-tau^2),

    which satisfies dW/dt = pi * f_c * w(t). It is therefore the time integral of w(t)
    multiplied by pi * f_c (a constant factor, in Hz), not the integral itself.

    Parameters
    ----------
    center_frequency : float
        Peak frequency f_c in Hz. Default 25.0 (a typical seismic value; GPR uses about 1e8
        to 1e9).
    time_step : float
        Sampling interval in seconds. Use the simulation time step dt. Default 0.001.
    num_samples : int
        Number of samples, normally the number of time steps nt. Default 500.
    integral : bool
        False (default): return w(t). True: return W(t), as defined above.
    dtype : numpy dtype or None
        Precision of the time axis and of the output. None (default) means float32.

    Returns
    -------
    numpy.ndarray, shape (num_samples,)
        The wavelet, dimensionless. Sample k belongs to time t = k * time_step. w(t) has its
        peak value 1 at t = 1.5 / f_c; W(t) peaks at 1 / sqrt(2 e) = 0.429, a little later.

    Examples
    --------
    >>> w = create_ricker_wavelet(center_frequency=25.0, time_step=1e-3, num_samples=200)
    >>> int(w.argmax())          # peak at t = 1.5 / 25 Hz = 0.06 s = sample 60
    60
    >>> w.dtype
    dtype('float32')

    Pitfalls
    --------
    * The record must be long enough: num_samples * time_step should exceed 3 / f_c, or the
      wavelet is cut off.
    * The highest useful frequency is about 2.5 * f_c, where the amplitude spectrum has fallen
      to about 3 % of its peak. Use it when checking the grid spacing against the shortest
      wavelength (see `check_grid_dispersion` in the simulation utilities).
    * The default output is float32, even if you pass float64 values elsewhere.
    * `integral=True` is NOT scaled like a true integral: divide by pi * f_c to get the time
      integral of w(t) in seconds.
    """
    if dtype is None:
        dtype = np.float32

    period = 1.0 / center_frequency                         # T = 1 / f_c, seconds
    time_axis = np.arange(num_samples, dtype=dtype) * time_step

    # Delay by 1.5 periods so the pulse rises smoothly from ~0 at t = 0 (an undelayed Ricker
    # would start at its peak and be truncated in half).
    time_shifted = time_axis - 1.5 * period
    tau = (np.pi * time_shifted) / period                   # dimensionless, = pi f_c (t - 1.5 T)

    if integral:
        # W(t): dW/dt = pi f_c w(t), so this is pi f_c times the time integral of w.
        wavelet = tau * np.exp(-tau ** 2)
    else:
        wavelet = (1.0 - 2.0 * tau ** 2) * np.exp(-tau ** 2)

    return wavelet


def create_blackman_harris_pulse(
    center_frequency: float = 25.0,
    time_step: float = 0.001,
    num_samples: int = 500,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """Return a short, smooth, zero-mean pulse: the time derivative of a 4-term cosine bell.

    The bell is a 4-term Blackman-Harris VARIANT with exact zero endpoints, and the pulse is
    its derivative. It is not the Harris (1978) minimum-sidelobe set of coefficients; that set
    is used by create_blackman_harris_tone_burst. The peak of the pulse's amplitude spectrum
    sits at 1.002 f_c (measured at 25 Hz, dt = 1 ms).

    Physics
    -------
    A smooth bell W(t) of length T is built from four cosines,

        W(t) = a0 + a1 cos(2 pi t / T) + a2 cos(4 pi t / T) + a3 cos(6 pi t / T),  0 <= t < T,
        W(t) = 0 for t >= T,

    with T = 1.14 / f_c and (a0, a1, a2, a3) = (0.35322222, -0.488, 0.145, -0.010222222).
    The coefficients are chosen so that they add up to zero (the printed values do so to
    2e-9), which makes the bell exactly zero at both ends, W(0) = W(T) = 0; it rises to 0.996
    at t = T / 2. The pulse is the sample-to-sample
    difference of the bell,

        p[k] = W[k+1] - W[k]      (W[num_samples] is taken as 0),

    scaled so that its largest absolute value is 1. Up to that scale this is dW/dt, so the
    pulse has no static (zero-frequency) part: its samples add up to zero.

    Parameters
    ----------
    center_frequency : float
        Nominal centre frequency f_c in Hz. Default 25.0. The factor 1.14 in T puts the peak of
        the amplitude spectrum at f_c (measured: 1.002 f_c at 25 Hz with dt = 1 ms, and
        1.003 f_c at 100 MHz with dt = 0.1 ns).
    time_step : float
        Sampling interval in seconds; use the simulation time step dt. Default 0.001.
    num_samples : int
        Number of samples, normally nt. Default 500.
    dtype : numpy dtype or None
        Precision of the output. None (default) means float32.

    Returns
    -------
    numpy.ndarray, shape (num_samples,)
        The pulse, dimensionless, with peak absolute value 1. Sample k is non-zero only
        for k * time_step < T = 1.14 / f_c.

    Examples
    --------
    >>> p = create_blackman_harris_pulse(center_frequency=25.0, time_step=1e-3, num_samples=500)
    >>> float(abs(p).max()), p.dtype
    (1.0, dtype('float32'))

    Pitfalls
    --------
    * Band: measured -6 dB band (where the amplitude spectrum is above half its peak)
      0.32 f_c to 1.86 f_c. The band width
      is tied to f_c; for a pulse whose band you can choose, see
      create_blackman_harris_tone_burst.
    * The difference W[k+1] - W[k] belongs to the time halfway between the two samples,
      (k + 1/2) * time_step: the pulse is half a sample early compared with dW/dt sampled at
      k * time_step.
    * If the record is shorter than T, the bell is cut off and the last sample becomes a large
      step (with num_samples = 30 at 25 Hz and 1 ms, the last sample is -1, the peak value).
    * The default output is float32.

    Notes
    -----
    The bell is a 4-term variant with exact zero endpoints, differentiated; it is not the
    Harris (1978) minimum-sidelobe set (0.35875, 0.48829, 0.14128, 0.01168), which
    create_blackman_harris_tone_burst uses.
    """
    if dtype is None:
        dtype = np.float32

    time_axis = np.arange(num_samples, dtype=dtype) * time_step

    # Bell coefficients a0..a3 (they sum to ~0, so the bell starts at W(0) = 0) and bell
    # length T = 1.14 / f_c, which puts the spectral peak of the derivative at ~f_c.
    a = np.array([0.35322222, -0.488, 0.145, -0.010222222], dtype=dtype)
    period = 1.14 / center_frequency

    # W(t) = sum over n = 0..3 of a_n cos(2 pi n t / T); row n of cos_term is the n-th cosine.
    n_vals = np.arange(4, dtype=dtype).reshape(4, 1)
    cos_term = np.cos(2 * n_vals * math.pi * time_axis.reshape(1, num_samples) / period)
    window = np.sum(a.reshape(4, 1) * cos_term, axis=0)

    # The cosine sum repeats every T; keep only the first bell.
    window[time_axis >= period] = 0.0

    # Sample-to-sample difference W[k+1] - W[k] ~ dW/dt * dt (at time (k + 1/2) dt). The
    # appended 0 closes the pulse, so the samples sum to -W[0] = 0: no static part.
    pulse = np.diff(window, append=np.array([0.0], dtype=dtype))

    # Unit peak; the difference above was not divided by dt, so only the shape matters.
    max_abs_val = np.max(np.abs(pulse))
    if max_abs_val > 0:
        return pulse / max_abs_val
    else:
        return pulse


def create_trapezoidal_wavelet(
    f1: float,
    f2: float,
    f3: float,
    f4: float,
    time_step: float = 0.001,
    phase_rotation_deg: float = 0.0,
    dtype: Optional[np.dtype] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a band-pass wavelet whose amplitude spectrum is a trapezoid, with a chosen
    constant phase rotation.

    Use it when you want to control exactly which frequencies the source contains, as in a
    band-pass filter of seismic processing.

    Physics
    -------
    The amplitude spectrum A(f) is designed directly:

        A = 0 below f1,  rises linearly from 0 at f1 to 1 at f2,  A = 1 from f2 to f3,
        falls linearly from 1 at f3 to 0 at f4,  A = 0 above f4.

    Every positive frequency is then advanced by the same phase phi (the negative frequencies
    get -phi, so that the wavelet is real). In the time domain each frequency contributes a
    cosine A(f) cos(2 pi f t + phi): phi = 0 gives a symmetric (zero-phase) wavelet with its
    peak at t = 0, phi = 90 degrees gives an antisymmetric one. The wavelet is the inverse
    discrete Fourier transform of this spectrum, cut to a finite length around t = 0 and
    multiplied by a Hamming taper (a smooth bell that falls to 0.08 at both ends) so that it
    does not end with a jump.

    Amplitude: the samples are scaled like a digital filter, so that the discrete Fourier
    transform of the returned wavelet is about 1 in the flat part of the band (measured 1.001
    for f = (5, 10, 40, 50) Hz and dt = 1 ms). The peak value is then about
    time_step * (f3 + f4 - f1 - f2) (0.074 in that example).

    Parameters
    ----------
    f1, f2, f3, f4 : float
        Corner frequencies in Hz, with f1 <= f2 < f3 <= f4 and f4 below the Nyquist frequency
        1 / (2 * time_step).
    time_step : float
        Sampling interval in seconds. Default 0.001.
    phase_rotation_deg : float
        Phase rotation phi in DEGREES. Default 0.0 (zero phase).
    dtype : numpy dtype or None
        Precision of the outputs. None (default) means float32.

    Returns
    -------
    wavelet : numpy.ndarray, shape (2 * nh + 1,)
        The wavelet, dimensionless. Its centre sample (index nh) is t = 0.
    time_axis : numpy.ndarray, shape (2 * nh + 1,)
        Time of each sample in seconds, from -nh * time_step to +nh * time_step.

    Here nh = floor(1.5 / (fh * time_step)) with fh = (f3 - f2) / 2, half the width of the
    flat part of the band. For (5, 10, 40, 50) Hz and dt = 1 ms, nh = 100 and the wavelet
    has 201 samples.

    Examples
    --------
    >>> w, t = create_trapezoidal_wavelet(5.0, 10.0, 40.0, 50.0, time_step=1e-3)
    >>> w.shape, round(float(t[0]), 6), int(abs(w).argmax())     # centre sample = t = 0
    ((201,), -0.1, 100)

    Why it is done this way
    -----------------------
    Designing in the frequency domain gives full control of the band. The spectrum is put on a
    frequency grid four times longer than the next power of two above the wavelet length, so
    the wavelet is cut from a long, finely sampled response. Each corner frequency is rounded
    DOWN to that grid (bin spacing 1 / (n_freq * time_step)).

    Pitfalls
    --------
    * The wavelet is centred on t = 0 and starts at negative time. To use it as a source you
      must delay it by nh * time_step yourself.
    * The realised ramps differ from the ideal trapezoid. The corners are rounded down to the
      frequency grid (4.88 and 9.77 Hz instead of 5 and 10 Hz in the example), which alone
      gives about 0.67 at 7.5 Hz instead of 0.5, and the Hamming taper then smooths the
      spectrum (measured 0.57 at 7.5 Hz).
    * f2 = f3 (no flat part) divides by zero (ZeroDivisionError). f4 above Nyquist fails with
      "negative dimensions are not allowed" (ValueError).

    Notes
    -----
    In the code the quantity fh = (f3 - f2) / 2 is called `center_freq`. It is half the width
    of the flat top (a half bandwidth), not its centre (f2 + f3) / 2.
    Phase convention, as the code does it: a positive phi advances every positive frequency by
    +phi, i.e. multiplies it by exp(+i phi) in NumPy's Fourier convention (measured: +90.0
    degrees at 25 Hz for phi = 90).
    """
    if dtype is None:
        dtype = np.float32

    # Wavelet length: 1.5 / center_freq seconds on each side of t = 0. NOTE: center_freq is
    # (f3 - f2) / 2, the HALF BANDWIDTH of the flat top, not its centre (see Notes above).
    center_freq = (f3 - f2) / 2.0
    num_samples_half = math.floor(1.5 / (center_freq * time_step))
    num_samples_time = 2 * num_samples_half + 1

    # Frequency grid: 4x the next power of two above the wavelet length (powers of two make
    # the FFT fast; the extra factor 4 gives a fine frequency spacing 1 / (n_freq * dt)).
    padded_time_samples = get_next_power_of_two(num_samples_time)
    num_freq_samples = 4 * padded_time_samples 
    
    # Corner frequencies -> frequency-bin indices (f * n_freq * dt, rounded down).
    i1 = int(num_freq_samples * f1 * time_step)
    i2 = int(num_freq_samples * f2 * time_step)
    i3 = int(num_freq_samples * f3 * time_step)
    i4 = int(num_freq_samples * f4 * time_step)

    ramp_up = np.linspace(0.0, 1.0, i2 - i1, dtype=dtype)
    flat_top = np.ones(i3 - i2, dtype=dtype)
    ramp_down = np.linspace(1.0, 0.0, i4 - i3, dtype=dtype)

    num_positive_freqs = num_freq_samples // 2 + 1
    positive_spectrum = np.concatenate([
        np.zeros(i1, dtype=dtype), ramp_up, flat_top, ramp_down,
        np.zeros(num_positive_freqs - i4, dtype=dtype)
    ])
    
    # Mirror onto the negative frequencies (FFT order: 0, +f..., Nyquist, -f...) so that the
    # spectrum is symmetric and the wavelet comes out real.
    full_amplitude_spectrum = np.concatenate([
        positive_spectrum, np.flip(positive_spectrum[1:-1], axis=0)
    ])

    # Constant phase rotation: -phi stored on positive bins, +phi on negative bins; the
    # exp(-1j * ...) below turns that into exp(+i phi) on positive frequencies. Zero
    # frequency and Nyquist keep phase 0.
    phase_rad = np.deg2rad(np.array(phase_rotation_deg, dtype=dtype))
    
    phase_spectrum = np.zeros(num_freq_samples, dtype=dtype)
    phase_spectrum[1:num_freq_samples // 2] = -phase_rad
    phase_spectrum[num_freq_samples // 2 + 1:] = phase_rad

    # Back to time. ifft puts t = 0 at index 0; fftshift moves it to the middle (index
    # n_freq // 2), so the wavelet can be cut out symmetrically.
    complex_spectrum = full_amplitude_spectrum * np.exp(-1j * phase_spectrum)
    time_domain_signal = np.fft.ifft(complex_spectrum).real
    
    centered_signal = np.fft.fftshift(time_domain_signal)
    
    # Keep 2 * nh + 1 samples around t = 0, then taper with a Hamming bell so the cut ends
    # do not make jumps.
    start_idx = num_freq_samples // 2 - num_samples_half
    end_idx = num_freq_samples // 2 + num_samples_half + 1
    wavelet = centered_signal[start_idx:end_idx]
    
    wavelet = wavelet * np.hamming(num_samples_time).astype(dtype)
    
    time_axis = np.arange(-num_samples_half, num_samples_half + 1, dtype=dtype) * time_step
    
    return wavelet, time_axis


def create_rotated_wavelet(
    low_freq: float,
    high_freq: float,
    time_step: float,
    phase_rotation_deg: float,
    dtype: Optional[np.dtype] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a band-limited wavelet with a box-shaped (flat) amplitude spectrum between two
    frequencies, and a chosen constant phase rotation.

    Physics
    -------
    The ideal wavelet whose spectrum is 1 between f_L and f_H (and 0 elsewhere), with every
    frequency rotated by phase phi, is

        w(t) = (1 / pi) * integral from w_L to w_H of cos(w t + phi) dw
             = [ sin(w_H t + phi) - sin(w_L t + phi) ] / (pi t),

    with angular frequencies w_L = 2 pi f_L and w_H = 2 pi f_H (rad/s). At t = 0 the formula
    reads 0 / 0; its limit (L'Hopital's rule) is

        w(0) = (w_H - w_L) cos(phi) / pi.

    The function multiplies this by time_step (so that, like a digital filter, the discrete
    Fourier transform of the samples is about 1 inside the band) and by a Hamming taper (a
    smooth bell that falls to 0.08 at both ends), because the ideal wavelet decays only like
    1 / t and must be cut off somewhere.

    Parameters
    ----------
    low_freq : float
        Lower edge f_L of the band, Hz.
    high_freq : float
        Upper edge f_H of the band, Hz.
    time_step : float
        Sampling interval, seconds.
    phase_rotation_deg : float
        Phase rotation phi in DEGREES. 0 gives a symmetric wavelet peaking at t = 0.
    dtype : numpy dtype or None
        Precision of the outputs. None (default) means float32.

    Returns
    -------
    wavelet : numpy.ndarray, shape (2 * nh + 1,)
        The wavelet, dimensionless; the centre sample (index nh) is t = 0. For phi = 0 its
        peak is time_step * 2 * (f_H - f_L).
    time_axis : numpy.ndarray, shape (2 * nh + 1,)
        Time of each sample in seconds, from -nh * time_step to +nh * time_step.

    Here nh = 4 * floor(2.5 / (fh * time_step)) with fh = (f_H - f_L) / 2, half the band
    width. For a 10-40 Hz band at 1 ms that is nh = 664 (1329 samples, 1.33 s).

    Examples
    --------
    >>> w, t = create_rotated_wavelet(10.0, 40.0, 1e-3, 0.0)
    >>> w.shape, round(float(w.max()), 6)       # peak = 1e-3 * 2 * (40 - 10)
    ((1329,), 0.06)

    Pitfalls
    --------
    * The wavelet is centred on t = 0 and starts at negative time; delay it before using it
      as a source.
    * The spectrum is measured at about 1 inside the band (0.999 at 25 Hz for 10-40 Hz) and
      about 0.5 at the two edges, where the box is smoothed by the taper.
    * Same phase convention as create_trapezoidal_wavelet: a positive phi advances every
      positive frequency by +phi; each frequency contributes cos(2 pi f t + phi) (measured
      +90.0 degrees at 25 Hz for phi = 90).

    Notes
    -----
    In the code fh = (f_H - f_L) / 2 is called `center_freq`; it is half the band width (a
    half bandwidth), not the band centre.
    """
    if dtype is None:
        dtype = np.float32

    # Half-length nh = 4 * floor(2.5 / center_freq / dt) samples. NOTE: center_freq is
    # (f_H - f_L) / 2, the HALF BANDWIDTH, not the band centre (see Notes above).
    center_freq = (high_freq - low_freq) / 2.0
    num_samples_half = 4 * math.floor(2.5 / center_freq / time_step)
    
    time_axis = np.arange(-num_samples_half, num_samples_half + 1, dtype=dtype) * time_step
    
    # Band edges as angular frequencies (rad/s) and the phase in radians.
    B = 2 * math.pi * high_freq 
    b = 2 * math.pi * low_freq  
    c_rad = math.pi * phase_rotation_deg / 180.0
    
    # The formula divides by t. Put a harmless placeholder at t = 0 (overwritten below with
    # the exact limit) so that no 0 / 0 occurs.
    t_nonzero = time_axis.copy()
    zero_mask = t_nonzero == 0
    t_nonzero[zero_mask] = 1e-9
    
    # w(t) = [sin(w_H t + phi) - sin(w_L t + phi)] / (pi t): the box spectrum in time.
    wavelet = (np.sin(c_rad + B * t_nonzero) - np.sin(c_rad + b * t_nonzero)) / (t_nonzero * math.pi)
    
    # Limit at t = 0 (L'Hopital): (w_H - w_L) cos(phi) / pi.
    wavelet[zero_mask] = (B / math.pi) * math.cos(c_rad) - (b / math.pi) * math.cos(c_rad)
    
    # Times dt: the discrete Fourier transform of the samples is then ~1 in the band.
    # Times a Hamming bell: the ideal wavelet decays only like 1 / t and must be cut off.
    wavelet *= time_step * np.hamming(len(time_axis)).astype(dtype)

    return wavelet, time_axis



def create_gaussian_derivative_wavelet(
    center_frequency: float = 25.0,
    time_step: float = 0.001,
    num_samples: int = 500,
    order: int = 2,
    onset_widths: float = 6.5,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """Return the n-th time derivative of a Gaussian, with the peak of its spectrum at
    `center_frequency`. order = 2 is the Ricker shape; this is the Ricker's family.

    Physics
    -------
    Shape. With x = sqrt(a) * tau and tau = t - t0 the time from the centre of the pulse (s),

        w(t) proportional to (-1)^(n/2) * H_n(x) * exp(-x^2),

    where H_n is the n-th (physicists') Hermite polynomial: the n-th derivative of
    exp(-a t^2) is a^(n/2) (-1)^n H_n(x) exp(-x^2). The factor (-1)^(n/2) makes the central
    lobe positive, as for the Ricker. The result is scaled to unit peak.

    Peak matching. The amplitude spectrum of the n-th derivative is
    w^n * exp(-w^2 / (4 a)) (w = angular frequency, rad/s). It peaks at w = sqrt(2 a n), so
    placing the peak at 2 pi f_c requires

        a = 2 (pi f_c)^2 / n     (unit 1/s^2;  1 / sqrt(a) is the "Gaussian width", s).

    Without this, raising the order would silently move the wavelet up in frequency and mix up
    "more vanishing moments" with "higher frequency" -- two effects that push the tail in
    opposite directions.

    Onset. The centre sits at t0 = onset_widths / sqrt(a) seconds.

    Why this family exists (it is not a matter of style)
    -------------------------------------------------------
    After the direct wave has passed, a point source leaves a slowly decaying "tail" in the
    record. Its size is governed by the wavelet's VANISHING MOMENTS, not by the medium or by
    the absorbing layer. Expanding the response at large t,

        p(t) ~ M0 / t + M1 / t^2 + M2 / t^3 + ...,    Mk = integral of tau^k * w(tau) dtau,

    the n-th derivative of a Gaussian has Mk = 0 for k = 0 ... n-1, so its tail falls as
    t^-(n+1). A Ricker is n = 2 and leaves t^-3.

    That matters for any FREQUENCY-DOMAIN method built on
    WavefieldFrequencyParams (in GeoHawk.containers), because such a method needs the result
    U(f) not to change when the record is cut off. In TWO space dimensions a pulse does not
    pass by cleanly: behind the wave front the field keeps ringing and decays only slowly
    (in 3-D, Huygens' principle says the field is zero again right after the front has
    passed; in 2-D it is not). So in 2-D the Ricker's t^-3 is what is left to cut off. Measured on the acoustic engine, same grid and same 4 s record, changing
    only `order`:

        order 2 (Ricker)  truncation error 1.0e-6   envelope t^-3.25
        order 4           truncation error 7.4e-10  envelope t^-5.13
        order 6           truncation error 1.4e-11

    Three orders of accuracy for free. Free, because matching the spectral PEAK NARROWS the
    band as the order rises: the -20 dB f_max fell from 22 Hz at order 2 to 16.5 Hz at order 6
    in that test, so the grid-dispersion requirement LOOSENS rather than tightens.

    Parameters
    ----------
    center_frequency : float
        Where the spectral PEAK is placed, Hz. Default 25.0.
    time_step : float
        Sampling interval, seconds. Default 0.001.
    num_samples : int
        Number of samples. Default 500.
    order : int
        Derivative order n; EVEN and >= 2. Default 2 (the Ricker shape). An odd derivative is
        antisymmetric about its centre, i.e. a different wavelet shape rather than a
        longer-tailed version of the same one, so it is refused rather than silently allowed.
    onset_widths : float
        Delay of the centre, in Gaussian widths 1 / sqrt(a). Default 6.5 (see Pitfalls).
    dtype : numpy dtype or None
        Precision of the output. None (default) means float64; the wavelet is computed in
        float64 in every case.

    Returns
    -------
    numpy.ndarray, shape (num_samples,)
        The wavelet, dimensionless, with unit peak amplitude; sample k is t = k * time_step.

    Raises
    ------
    ValueError
        If `order` is odd or below 2; if the onset t0 does not fit in the record; or if the
        first sample is larger than 1e-10 of the peak (a truncated onset, which would make
        the wavelet's own cut-off the dominant tail).

    Examples
    --------
    >>> w = create_gaussian_derivative_wavelet(center_frequency=25.0, time_step=1e-3)
    >>> int(w.argmax())          # t0 = 6.5 / (pi * 25 Hz) = 0.083 s
    83

    Pitfalls
    --------
    * Two differences from create_ricker_wavelet, both deliberate:
      (1) the default precision is float64, not float32. A frequency-domain method uses the
      phase, and float32 samples put a floor under its accuracy; the on-the-fly Fourier
      accumulators are always float64 for the same reason.
      (2) the onset sits at `onset_widths` Gaussian widths, not at 1.5 periods, so order = 2
      peaks later than the Ricker (sample 83 instead of 60 at 25 Hz and 1 ms). At 4 widths
      the wavelet is still 3.5e-6 of its peak at t = 0, and a truncated onset is itself a
      tail -- precisely what this wavelet exists to suppress. 6.5 widths puts it below
      1e-10, which the check at the end of the function enforces.
    * Only the START of the record is checked. If the record ends before the pulse has died
      out, no error is raised (measured: 120 samples at 25 Hz and 1 ms end at -4.6e-3 of the
      peak). Make the record at least about 2 * t0 long.

    See Also
    --------
    create_ricker_wavelet : the order = 2 shape with the library's original 1.5-period onset
        and float32 default.
    GeoHawk.simulations.devito_utils.omega_eff : the companion constant for frequency-domain
        work on a leapfrog time loop (the time update in which the fields are advanced in
        alternation, half a time step apart).
    """
    from scipy.special import hermite

    if dtype is None:
        dtype = np.float64
    n = int(order)
    if n < 2 or n % 2:
        raise ValueError(
            f"order must be an EVEN integer >= 2, got {order!r}. An odd derivative is "
            "antisymmetric about its centre -- a different wavelet, not a "
            "longer-tailed version of this one.")

    # 1. Width from the peak-matching condition a = (pi f_c)^2 * 2/n.
    a = (np.pi * float(center_frequency)) ** 2 * (2.0 / n)
    t0 = float(onset_widths) / np.sqrt(a)
    if t0 >= (num_samples - 1) * time_step:
        raise ValueError(
            f"the onset alone ({t0:.4g} s) does not fit in the record "
            f"({(num_samples-1)*time_step:.4g} s). Lengthen it, raise "
            "center_frequency, or lower onset_widths -- but see the docstring "
            "before lowering it.")

    # 2. d^n/dt^n exp(-a t^2) = a^(n/2) (-1)^n H_n(sqrt(a) t) exp(-a t^2); the
    #    (-1)^(n/2) makes the central lobe positive, matching the Ricker convention.
    #    The constant a^(n/2) is dropped: step 3 rescales to unit peak anyway.
    #    (Here tau is time from the pulse centre t0, in s.)
    tau = np.arange(int(num_samples), dtype=np.float64) * float(time_step) - t0
    x = np.sqrt(a) * tau
    wavelet = ((-1) ** (n // 2)) * hermite(n)(x) * np.exp(-x ** 2)

    # 3. Unit peak amplitude, so the caller's source strength means the same thing
    #    at every order.
    wavelet = wavelet / np.abs(wavelet).max()

    # 4. Guard: a wavelet that is not negligible at t = 0 has a step in it, and that
    #    step's own spectrum is a tail. This has caught a real mistake.
    if abs(wavelet[0]) > 1e-10:
        raise ValueError(
            f"the wavelet is {abs(wavelet[0]):.2e} of its peak at t = 0, which is a "
            "truncated onset and therefore its own tail. Raise onset_widths or "
            "num_samples.")
    return wavelet.astype(dtype)


# --------------------------------------------------------------------------------------
# Band-pass, zero-mean bursts for transducer-like sources (ultrasound, user order 2026-10-02)
# --------------------------------------------------------------------------------------
# In short, for a first reading: a "tone burst" is a few cycles of a sine wave under a smooth
# bell. It has a chosen band of frequencies and no static push. The measurements below
# explain why these two pulses are built the way they are, and what they do not improve.
#
# Why these two exist next to the Ricker family: a piezoelectric transducer radiates a
# band-pass pulse. It cannot emit a static push, and it emits very little below roughly
# half its centre frequency. A Ricker centred on 15 MHz still carries energy down to
# about 4 MHz, i.e. wavefield the real probe never puts into the face. A carrier
# multiplied by a smooth envelope places the band where the transducer is, and the band
# width is set by the envelope length alone.
#
# Why SINE phase in both (and not the cosine of scipy.signal.gausspulse): with the
# carrier antisymmetric about the envelope centre, the burst is an odd function, so its
# time integral -- the net force the source exerts, i.e. its zero-frequency content --
# is exactly zero. With a cosine carrier and only two or three cycles under the
# envelope, the envelope's own spectrum still reaches zero frequency and the burst
# carries a static component the transducer cannot produce.
#
# Both bursts are centred on a SAMPLE, so the sampled trace is antisymmetric sample by
# sample about that sample. For the Blackman-Harris burst, whose envelope is exactly zero
# outside its length, the sum therefore vanishes to rounding (measured |sum w| / sum |w| =
# 8e-18 at 200 samples per period, 2e-18 at 1 ns). For the Gaussian burst the mirrored window
# [0, 2 k0] also cancels to rounding (8e-17), but the envelope's tail BEYOND that window has no
# partner, so the net sum is set by that tail: measured 1.2e-12 .. 1.5e-12 of sum |w|
# at onset_sigmas = 7. The 1e-10 edge guard below checks only the first and last sample, so
# it does not bound this sum; what does is onset_sigmas. Measured (reviewer, 2026-10-02): at
# onset_sigmas = 7 at most 1.6e-12 of sum |w| over B = 0.3-1.5 and 4-200 samples per period;
# an onset_sigmas the guard still accepts can reach ~7e-12 (6.8); the DEFAULT 8 (user
# decision 2026-10-02) gives 8e-16, i.e. rounding. Cutting the tail off instead would trade
# it for a 2e-11 step, which is worse (hub ruling, 2026-10-02).
#
# What these bursts do NOT do better than a Ricker (measured 2026-10-02 at 15 MHz,
# amplitude spectrum relative to its peak): an odd burst has one vanishing moment, so its
# spectrum rises like f from zero frequency, whereas the Ricker has two and rises like
# f^2 (log-log slopes measured over 0.1-0.3 MHz: 1.00 / 1.00 / 2.00). The two curves cross
# the Ricker's at 2.2 MHz (3-cycle Blackman-Harris) and 1.35 MHz (Gaussian B = 0.8): above
# the crossing the bursts carry LESS than the Ricker all the way up to the pass band (4 MHz:
# Ricker 0.180, Blackman-Harris 0.135, Gaussian 0.0964; 8 MHz: 0.582 / 0.465 / 0.389), below
# it they carry MORE (0.5 MHz: Ricker 3.02e-3, Blackman-Harris 1.14e-2, Gaussian 7.66e-3).
# Their advantage is a band whose width is set freely and sits where the probe is; it is
# not a deeper cut at the lowest frequencies. Where the very-low-frequency wake matters (a
# long 2-D record, a frequency-domain method) see create_gaussian_derivative_wavelet.
#
# Record (moved here from the two docstrings, facts unchanged): default n_cycles = 3 and
# default fractional_bandwidth = 0.8 are user decisions of 2026-10-02, as is
# onset_sigmas = 8 (above). The 9.0001 - 21.0000 MHz band reading quoted in
# create_gaussian_modulated_sine is the reviewer's (2026-10-02), and its onset_sigmas numbers
# (8e-16 at 8; 2.3e-11 and ~1.5e-12 at 7) come from the reviewer's sweep.


def _check_burst_inputs(center_frequency, time_step, num_samples, width_name, width_value):
    """Refuse inputs for which a burst would not be the band-pass pulse its name promises.

    Shared by the two bursts below, so that both refuse the same things with the same words:
    non-positive frequency, time step or width; fewer than 2 samples; and a carrier at or
    above the Nyquist frequency 1 / (2 * time_step), which the samples could not represent.
    """
    if not center_frequency > 0:
        raise ValueError(f"center_frequency must be > 0, got {center_frequency!r}.")
    if not time_step > 0:
        raise ValueError(f"time_step must be > 0, got {time_step!r}.")
    if not width_value > 0:
        raise ValueError(f"{width_name} must be > 0, got {width_value!r}.")
    if int(num_samples) < 2:
        raise ValueError(f"num_samples must be >= 2, got {num_samples!r}.")
    # A carrier at or above the Nyquist frequency of the source trace is not sampled at
    # all: the trace would show an alias at a lower frequency, i.e. a different source.
    if float(center_frequency) * float(time_step) >= 0.5:
        raise ValueError(
            f"center_frequency {center_frequency!r} Hz is at or above the Nyquist frequency "
            f"of time_step {time_step!r} s ({0.5 / float(time_step):.4g} Hz); the carrier "
            "would alias. Reduce time_step.")


def create_blackman_harris_tone_burst(
    center_frequency: float = 15.0e6,
    time_step: float = 1.0e-9,
    num_samples: int = 1000,
    n_cycles: float = 3,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """Return a tone burst: a few cycles of a sine wave at `center_frequency` under a
    Blackman-Harris bell, like the pulse of an ultrasonic transducer.

    Physics
    -------
    With T = n_cycles / f_c the burst length (s) and u = t - t_c the time from the burst
    centre t_c (s),

        w(t) = W(u) * sin(2 pi f_c u)   for |u| <= T / 2,     w = 0 otherwise,
        W(u) = a0 + a1 cos(2 pi u / T) + a2 cos(4 pi u / T) + a3 cos(6 pi u / T),

    with the standard minimum 4-term coefficients of Harris (1978),
    (a0, a1, a2, a3) = (0.35875, 0.48829, 0.14128, 0.01168). This is the usual window written
    about its centre instead of its start, which is why every sign is +. The spectrum is the
    window's spectrum shifted to +f_c and -f_c; its side lobes sit near -92 dB, so the energy
    stays in the band. The sine (not cosine) carrier makes the burst an odd function of u, so
    it has no static (zero-frequency) part; see the note above these two functions.

    The band width is set by `n_cycles` alone. Measured on this envelope at 15 MHz (-6 dB band
    of the amplitude spectrum, and its width as a fraction of the centre frequency):

        2 cycles  5.5 - 25.0 MHz   130 %   (the -20 dB edge reaches 1.1 MHz)
        3 cycles  8.33 - 21.67 MHz 88.9 %  <- default
        4 cycles 10.0 - 20.0 MHz   66.7 %

    so a broadband probe of about 8 - 22 MHz needs three cycles under THIS envelope, not two:
    the Blackman-Harris envelope is short for its length, and two cycles of it are wider in
    frequency than a Hann or Gaussian burst of the same nominal length.

    Parameters
    ----------
    center_frequency : float
        Carrier frequency f_c in Hz. Default 15 MHz.
    time_step : float
        Sampling interval in seconds. Default 1 ns.
    num_samples : int
        Number of samples in the returned trace. Default 1000.
    n_cycles : float
        Burst length in carrier periods. Default 3. A non-integer value is accepted; the burst
        then starts and ends on a non-zero carrier, a step of about 6e-5 of the peak (the
        envelope's end value), which is reported here rather than hidden.
    dtype : numpy dtype or None
        Precision of the output. None (default) means float64; the burst is computed in
        float64 in every case.

    Returns
    -------
    numpy.ndarray, shape (num_samples,)
        The burst, dimensionless, unit peak amplitude. It starts at the first sample (to
        within one sample) and is exactly zero after it ends.

    Raises
    ------
    ValueError
        For a non-positive frequency, time step or `n_cycles`; a carrier at or above Nyquist;
        or a record too short to hold the whole burst (a burst cut short has a step in it, and
        a step radiates low frequencies the transducer does not emit).

    Examples
    --------
    >>> w = create_blackman_harris_tone_burst()       # 3 cycles at 15 MHz, dt = 1 ns
    >>> w.shape, w.dtype
    ((1000,), dtype('float64'))

    Pitfalls
    --------
    Not to be confused with create_blackman_harris_pulse, which is the time DERIVATIVE of a
    cosine bell (no carrier; its band width is tied to its centre frequency) with a different
    coefficient set.
    """
    _check_burst_inputs(center_frequency, time_step, num_samples, "n_cycles", n_cycles)
    if dtype is None:
        dtype = np.float64
    fc, dt, n = float(center_frequency), float(time_step), int(num_samples)
    duration = float(n_cycles) / fc

    # 1. Put the burst centre ON a sample, as early as the whole burst still fits after
    #    t = 0. Centring on a sample makes the sampled trace odd about that sample, so the
    #    trace's sum (its zero-frequency content) cancels pair by pair.
    k_c = int(math.ceil(0.5 * duration / dt))
    k_end = k_c + int(math.floor(0.5 * duration / dt))
    if k_end > n - 1:
        raise ValueError(
            f"the burst ({duration:.4g} s, {n_cycles!r} cycles at {fc:.4g} Hz) needs "
            f"{k_end + 1} samples but num_samples is {n}. A burst cut short has a step in "
            "it, and the step radiates low frequencies. Raise num_samples.")

    # 2. Time from the centre as an integer multiple of dt, so +u and -u are the same
    #    float up to sign and the window values at +u and -u are bitwise equal.
    u = (np.arange(n, dtype=np.float64) - k_c) * dt
    a = (0.35875, 0.48829, 0.14128, 0.01168)
    phase = 2.0 * np.pi * u / duration
    window = a[0] + a[1] * np.cos(phase) + a[2] * np.cos(2.0 * phase) + a[3] * np.cos(3.0 * phase)
    wavelet = window * np.sin(2.0 * np.pi * fc * u)

    # 3. Outside the burst the source is silent, exactly.
    wavelet[np.abs(u) > 0.5 * duration] = 0.0

    # 4. Unit peak, so a source strength set by the caller means the same thing for every
    #    n_cycles and centre frequency.
    wavelet = wavelet / np.abs(wavelet).max()
    return wavelet.astype(dtype)


def create_gaussian_modulated_sine(
    center_frequency: float = 15.0e6,
    time_step: float = 1.0e-9,
    num_samples: int = 1000,
    fractional_bandwidth: float = 0.8,
    onset_sigmas: float = 8.0,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """Return a Gaussian-modulated sine: a sine carrier at `center_frequency` under a Gaussian
    bell whose width gives the requested -6 dB fractional band width.

    Physics
    -------
    With tau = t - t0 the time from the envelope peak (s) and sigma the envelope width (s),

        w(t) = exp( -tau^2 / (2 sigma^2) ) * sin(2 pi f_c tau).

    The envelope's amplitude spectrum is exp(-2 pi^2 sigma^2 f^2); it falls to one half
    (-6 dB) at f = sqrt(ln 2 / 2) / (pi sigma). Asking that half-width to be B f_c / 2, with B
    the `fractional_bandwidth`, gives

        sigma = sqrt(2 ln 2) / (pi B f_c).

    This is the same band-width convention as scipy.signal.gausspulse (bw, bwr = -6), which is
    the way transducer band widths are quoted. The burst's -6 dB band is then f_c (1 +- B/2),
    up to the overlap of the image at -f_c, which is negligible here: for B = 0.8 at 15 MHz the
    closed-form spectrum and an interpolated FFT (dt = 1 ns and T/200 alike) both read
    9.0001 - 21.0000 MHz against 9.0 - 21.0 (measured); the test's plain grid
    reading is 9.007 - 21.000 MHz, one FFT bin inward.

    Two deliberate differences from scipy.signal.gausspulse: SINE phase, so the pulse has no
    static (zero-frequency) part (see the note above these two functions); and a causal onset,
    not a pulse centred on t = 0.

    Parameters
    ----------
    center_frequency : float
        Carrier frequency f_c in Hz. Default 15 MHz.
    time_step : float
        Sampling interval in seconds. Default 1 ns.
    num_samples : int
        Number of samples. Default 1000.
    fractional_bandwidth : float
        -6 dB band width B as a fraction of `center_frequency`. Default 0.8 (about 9 - 21 MHz
        at 15 MHz).
    onset_sigmas : float
        Where the envelope peak sits, in envelope widths sigma from t = 0; the record must
        also extend this far past the peak. Default 8, where the envelope is 1.3e-14 of its
        peak and the unpaired tail past the mirrored window leaves a net sum of 8e-16 of
        sum |w| (measured); 7 would give 2.3e-11 and about 1.5e-12. The check at the end
        of the function demands 1e-10 at both ends.
    dtype : numpy dtype or None
        Precision of the output. None (default) means float64.

    Returns
    -------
    numpy.ndarray, shape (num_samples,)
        The pulse, dimensionless, unit peak amplitude.

    Raises
    ------
    ValueError
        For a non-positive frequency, time step, band width or onset_sigmas; a carrier at or
        above Nyquist; a record too short to hold the pulse; or a trace that is not
        negligible (1e-10 of its peak) at its first or last sample.

    Examples
    --------
    >>> w = create_gaussian_modulated_sine()          # 15 MHz, B = 0.8, dt = 1 ns
    >>> w.shape, w.dtype
    ((1000,), dtype('float64'))

    See Also
    --------
    create_blackman_harris_tone_burst : the same idea with an envelope of finite length.
    create_gaussian_derivative_wavelet : Gaussian DERIVATIVES (the Ricker family), whose band
        width is tied to the derivative order instead of being free.
    """
    _check_burst_inputs(center_frequency, time_step, num_samples,
                        "fractional_bandwidth", fractional_bandwidth)
    if not onset_sigmas > 0:
        raise ValueError(f"onset_sigmas must be > 0, got {onset_sigmas!r}.")
    if dtype is None:
        dtype = np.float64
    fc, dt, n = float(center_frequency), float(time_step), int(num_samples)

    # 1. Envelope width from the -6 dB band-width condition derived in the docstring.
    sigma = np.sqrt(2.0 * np.log(2.0)) / (np.pi * float(fractional_bandwidth) * fc)

    # 2. Peak ON a sample (so the sampled trace is odd about it over the mirrored window
    #    [0, 2 k0]; what is left of the sum is the unpaired envelope tail past 2 k0, ~1e-15 at
    #    the default onset_sigmas = 8 -- see the note above these two functions), at least
    #    onset_sigmas widths after t = 0,
    #    with as many widths left before the end.
    k_0 = int(math.ceil(float(onset_sigmas) * sigma / dt))
    if k_0 + int(math.ceil(float(onset_sigmas) * sigma / dt)) > n - 1:
        raise ValueError(
            f"the pulse needs {2 * k_0 + 1} samples ({onset_sigmas!r} envelope widths "
            f"either side of its peak, sigma = {sigma:.4g} s) but num_samples is {n}. "
            "A pulse cut short has a step in it, and the step radiates low frequencies. "
            "Raise num_samples.")

    tau = (np.arange(n, dtype=np.float64) - k_0) * dt
    wavelet = np.exp(-0.5 * (tau / sigma) ** 2) * np.sin(2.0 * np.pi * fc * tau)

    # 3. Unit peak amplitude.
    wavelet = wavelet / np.abs(wavelet).max()

    # 4. Guard: a source that is not negligible at the start or end of the record switches
    #    on or off with a step, and a step is broadband down to zero frequency -- exactly
    #    what this pulse exists to avoid.
    edge = max(abs(wavelet[0]), abs(wavelet[-1]))
    if edge > 1e-10:
        raise ValueError(
            f"the pulse is {edge:.2e} of its peak at the edge of the record, i.e. it is "
            "switched on or off with a step. Raise onset_sigmas or num_samples.")
    return wavelet.astype(dtype)
