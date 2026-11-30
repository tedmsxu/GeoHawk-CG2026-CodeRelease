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

import pytest
import numpy as np
import math
from GeoHawk.data_processing.wavelets import (
    create_ricker_wavelet,
    create_blackman_harris_pulse,
    create_trapezoidal_wavelet,
    create_rotated_wavelet
)

# --- Ricker Wavelet Tests ---

def test_ricker_shape_and_type():
    """Test basic shape and type of Ricker wavelet."""
    num_samples = 200
    wavelet = create_ricker_wavelet(num_samples=num_samples)
    
    assert isinstance(wavelet, np.ndarray)
    assert wavelet.ndim == 1
    assert wavelet.shape[0] == num_samples

def test_ricker_peak_location():
    """Test if the Ricker wavelet peaks at the expected time (1.5 * period)."""
    f0 = 25.0
    dt = 0.001
    wavelet = create_ricker_wavelet(center_frequency=f0, time_step=dt, num_samples=500)
    
    # Theoretical peak time is 1.5 * period
    period = 1.0 / f0
    expected_peak_time = 1.5 * period
    expected_peak_idx = int(round(expected_peak_time / dt))
    
    # Find actual peak
    actual_peak_idx = int(np.argmax(np.abs(wavelet)))
    
    # Allow small margin of error due to discrete sampling
    assert abs(actual_peak_idx - expected_peak_idx) <= 1

def test_ricker_integral():
    """Test the integral flag for Ricker wavelet."""
    wavelet = create_ricker_wavelet(integral=True)
    # The integral of Ricker is odd-symmetric-like (first derivative of Gaussian)
    # Standard Ricker is even-symmetric-like (second derivative of Gaussian)
    assert isinstance(wavelet, np.ndarray)

# --- Blackman-Harris Pulse Tests ---

def test_blackman_harris_normalization():
    """Test if the Blackman-Harris pulse is normalized to max amplitude 1.0."""
    pulse = create_blackman_harris_pulse()
    max_val = np.max(np.abs(pulse))
    assert np.isclose(max_val, 1.0, atol=1e-6)

def test_blackman_harris_shape():
    """Test shape of Blackman-Harris pulse."""
    n = 300
    pulse = create_blackman_harris_pulse(num_samples=n)
    assert pulse.shape[0] == n

# --- Trapezoidal Wavelet Tests ---

def test_trapezoidal_wavelet_output():
    """Test output structure of trapezoidal wavelet."""
    f1, f2, f3, f4 = 5, 10, 40, 50
    wavelet, time_axis = create_trapezoidal_wavelet(f1, f2, f3, f4)
    
    assert isinstance(wavelet, np.ndarray)
    assert isinstance(time_axis, np.ndarray)
    assert wavelet.shape == time_axis.shape
    assert wavelet.ndim == 1

def test_trapezoidal_symmetry_zero_phase():
    """Test if zero-phase trapezoidal wavelet is symmetric around t=0."""
    f1, f2, f3, f4 = 5, 10, 40, 50
    wavelet, time_axis = create_trapezoidal_wavelet(f1, f2, f3, f4, phase_rotation_deg=0.0)
    
    # Find index where time is closest to 0
    zero_idx = int(np.argmin(np.abs(time_axis)))
    
    # Check symmetry: w[0-k] approx w[0+k]
    # We check a few points around the center
    k = 5
    left = wavelet[zero_idx - k]
    right = wavelet[zero_idx + k]
    
    assert np.isclose(left, right, atol=1e-2)

# --- Rotated Wavelet Tests ---

def test_rotated_wavelet_output():
    """Test output structure of rotated wavelet."""
    low, high = 10, 60
    dt = 0.001
    wavelet, time_axis = create_rotated_wavelet(low, high, dt, phase_rotation_deg=0.0)
    
    assert isinstance(wavelet, np.ndarray)
    assert isinstance(time_axis, np.ndarray)
    assert wavelet.shape == time_axis.shape

def test_rotated_wavelet_center_value():
    """Test the analytical value at t=0 for zero phase."""
    # At t=0, phase=0, value should be (B-b)/pi * dt (due to scaling in code)
    low, high = 10.0, 50.0
    dt = 0.001
    phase = 0.0
    
    wavelet, time_axis = create_rotated_wavelet(low, high, dt, phase)
    
    # Find t=0 index
    zero_idx = int(np.argmin(np.abs(time_axis)))
    center_val = wavelet[zero_idx]
    
    # Analytical expectation from code comments:
    # val = (B - b) * cos(0) / pi * dt
    B = 2 * math.pi * high
    b = 2 * math.pi * low
    expected = (B - b) / math.pi * dt
    
    # The code applies a Hamming window, which is ~1.0 at the center
    # So we expect close match
    assert np.isclose(center_val, expected, rtol=1e-2)

def test_dtype_support():
    """Test if functions support double precision."""
    dtype = np.float64
    w = create_ricker_wavelet(dtype=dtype)
    assert w.dtype == dtype
    
    w_bh = create_blackman_harris_pulse(dtype=dtype)
    assert w_bh.dtype == dtype
    
    w_trap, t_trap = create_trapezoidal_wavelet(5, 10, 40, 50, dtype=dtype)
    assert w_trap.dtype == dtype
    
    w_rot, t_rot = create_rotated_wavelet(10, 50, 0.001, 0, dtype=dtype)
    assert w_rot.dtype == dtype

# --- Band-pass zero-mean bursts (O97, user order 2026-10-02) -----------------------------
# The two bursts model a transducer pulse: band-pass, no static push. Each gate below is
# paired with a strike that turned it red (evidence package O97, STRIKES table); the
# thresholds sit orders of magnitude away from those red readings.

from GeoHawk.data_processing.wavelets import (  # noqa: E402
    create_blackman_harris_tone_burst,
    create_gaussian_modulated_sine,
)

_FC = 15.0e6               # the face-ultrasound centre frequency the bursts were asked for
_DT = 1.0 / (200.0 * _FC)  # 200 samples per carrier period: the spectrum is not sampling-limited
_NS = 4000                 # long enough for every burst below, with silence after it
_NFFT = 1 << 18            # zero-padded transform: frequency spacing 0.08 % of _FC


def _spectrum(w, dt=_DT):
    """Amplitude spectrum normalised to its peak, and its frequency axis."""
    amp = np.abs(np.fft.rfft(w, _NFFT))
    return amp / amp.max(), np.fft.rfftfreq(_NFFT, dt)


def _minus6db_band(w, dt=_DT):
    """(peak frequency, lower, upper) edge of the band where the spectrum is >= one half."""
    amp, f = _spectrum(w, dt)
    inside = np.flatnonzero(amp >= 0.5)
    # One contiguous band, or the edges below would bracket a gap and mean nothing.
    assert np.all(np.diff(inside) == 1), "the -6 dB band is not one contiguous interval"
    return f[np.argmax(amp)], f[inside[0]], f[inside[-1]]


def _dc_fraction(w):
    """Net source push relative to total source activity; zero for a band-pass source."""
    return abs(np.sum(w)) / np.sum(np.abs(w))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tone_burst_shape_dtype_and_unit_peak(dtype):
    w = create_blackman_harris_tone_burst(_FC, _DT, _NS, dtype=dtype)
    assert w.shape == (_NS,) and w.dtype == dtype
    assert abs(np.max(np.abs(w)) - 1.0) < 1e-6


def test_tone_burst_default_is_float64_three_cycles():
    # Defaults are user decisions (2026-10-02): three cycles, float64.
    w = create_blackman_harris_tone_burst(_FC, _DT, _NS)
    assert w.dtype == np.float64
    # Compare with the explicit setting rather than counting non-zero samples: the burst's
    # end samples are sin(+-3 pi) times the envelope's end value, i.e. rounding, so a count
    # of exact zeros there measures floating point, not the default.
    assert np.array_equal(w, create_blackman_harris_tone_burst(_FC, _DT, _NS, n_cycles=3.0))
    assert not np.array_equal(w, create_blackman_harris_tone_burst(_FC, _DT, _NS, n_cycles=2.0))


@pytest.mark.parametrize("n_cycles", [2.0, 3.0, 4.0])
def test_tone_burst_has_no_static_component(n_cycles):
    w = create_blackman_harris_tone_burst(_FC, _DT, _NS, n_cycles=n_cycles)
    frac = _dc_fraction(w)
    print(f"BH n_cycles={n_cycles}: |sum w| / sum|w| = {frac:.3e}")
    assert frac <= 1e-14


def test_tone_burst_matches_an_independent_blackman_harris_window():
    # Two implementations compared (class 1): scipy's window and ours. It certifies the
    # envelope's coefficients and alignment, not anything about wave propagation.
    from scipy.signal.windows import blackmanharris
    n_cycles = 3.0
    m = 601                                   # samples spanning the burst exactly
    dt = (n_cycles / _FC) / (m - 1)
    w = create_blackman_harris_tone_burst(_FC, dt, 1000, n_cycles=n_cycles)
    k_c = (m - 1) // 2
    u = (np.arange(m) - k_c) * dt
    ref = blackmanharris(m, sym=True) * np.sin(2 * np.pi * _FC * u)
    ref = ref / np.abs(ref).max()
    err = np.max(np.abs(w[:m] - ref))
    print(f"BH vs scipy blackmanharris: max|diff| = {err:.3e}")
    assert err <= 1e-12
    assert np.all(w[m:] == 0.0)


def test_tone_burst_band_at_default_settings():
    # Pinned readings measured 2026-10-02 (O97) on this envelope; the peak sits on the
    # carrier, and three cycles span about 8.3 - 21.7 MHz at -6 dB.
    peak, lo, hi = _minus6db_band(create_blackman_harris_tone_burst(_FC, _DT, _NS))
    print(f"BH 3 cycles: peak {peak/1e6:.3f} MHz, -6 dB {lo/1e6:.3f} - {hi/1e6:.3f} MHz")
    assert abs(peak / _FC - 1.0) < 0.01
    assert abs(lo / 8.343e6 - 1.0) < 0.01
    assert abs(hi / 21.664e6 - 1.0) < 0.01


def test_tone_burst_is_silent_outside_its_length():
    n_cycles = 3.0
    w = create_blackman_harris_tone_burst(_FC, _DT, _NS, n_cycles=n_cycles)
    support = np.flatnonzero(w)
    length = (support[-1] - support[0]) * _DT
    assert length <= n_cycles / _FC
    assert length >= n_cycles / _FC - 3 * _DT
    assert support[0] <= 2                    # starts at the beginning of the record


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gaussian_sine_shape_dtype_and_unit_peak(dtype):
    w = create_gaussian_modulated_sine(_FC, _DT, _NS, dtype=dtype)
    assert w.shape == (_NS,) and w.dtype == dtype
    assert abs(np.max(np.abs(w)) - 1.0) < 1e-6


def test_gaussian_sine_has_no_static_component():
    # The bound is the edge guard (1e-10 of peak): the envelope's own tail past the
    # mirrored window is what is left; the cosine-carrier strike reads ~1e-3.
    frac = _dc_fraction(create_gaussian_modulated_sine(_FC, _DT, _NS))
    print(f"Gaussian B=0.8: |sum w| / sum|w| = {frac:.3e}")
    assert frac <= 1e-10


@pytest.mark.parametrize("bw", [0.6, 0.8, 1.0])
def test_gaussian_sine_band_matches_the_analytic_band(bw):
    # Reference from outside the implementation: the -6 dB band of a Gaussian envelope is
    # fc (1 +- B/2) in closed form (class 3 for this property).
    peak, lo, hi = _minus6db_band(create_gaussian_modulated_sine(_FC, _DT, _NS,
                                                                  fractional_bandwidth=bw))
    print(f"Gaussian B={bw}: peak {peak/1e6:.3f} MHz, -6 dB {lo/1e6:.3f} - {hi/1e6:.3f} MHz "
          f"(predicted {_FC*(1-bw/2)/1e6:.3f} - {_FC*(1+bw/2)/1e6:.3f})")
    assert abs(peak / _FC - 1.0) < 0.01
    assert abs(lo / (_FC * (1 - bw / 2)) - 1.0) < 0.01
    assert abs(hi / (_FC * (1 + bw / 2)) - 1.0) < 0.01


def test_gaussian_sine_switches_on_and_off_smoothly():
    w = create_gaussian_modulated_sine(_FC, _DT, _NS)
    assert abs(w[0]) <= 1e-10 and abs(w[-1]) <= 1e-10
    # The guard must refuse a pulse that starts with a step (3 widths: 1.1e-2 of the
    # envelope peak at t = 0) rather than return it.
    with pytest.raises(ValueError, match="step"):
        create_gaussian_modulated_sine(_FC, _DT, _NS, onset_sigmas=3.0)


_BURSTS = [
    (create_blackman_harris_tone_burst, "n_cycles"),
    (create_gaussian_modulated_sine, "fractional_bandwidth"),
]


@pytest.mark.parametrize("fn,width", _BURSTS, ids=["tone_burst", "gaussian_sine"])
@pytest.mark.parametrize("kwargs,named", [
    (dict(center_frequency=0.0), "center_frequency"),
    (dict(center_frequency=-1.0e6), "center_frequency"),
    (dict(time_step=0.0), "time_step"),
    (dict(center_frequency=0.5 / _DT), "Nyquist"),
    (dict(num_samples=50), "num_samples"),
    ("WIDTH_ZERO", None),
])
def test_bursts_refuse_inputs_that_are_not_band_pass_pulses(fn, width, kwargs, named):
    base = dict(center_frequency=_FC, time_step=_DT, num_samples=_NS)
    if kwargs == "WIDTH_ZERO":
        kwargs, named = {width: 0.0}, width
    base.update(kwargs)
    with pytest.raises(ValueError, match=named):
        fn(**base)


@pytest.mark.parametrize("fn,width", _BURSTS, ids=["tone_burst", "gaussian_sine"])
def test_bursts_accept_a_legal_coarse_sampling(fn, width):
    # The other side of the refusals: 4 samples per period is coarse but below Nyquist,
    # and must be accepted.
    w = fn(center_frequency=_FC, time_step=0.25 / _FC, num_samples=200)
    assert np.isfinite(w).all() and abs(np.max(np.abs(w)) - 1.0) < 1e-12
