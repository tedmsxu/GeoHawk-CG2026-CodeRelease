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

"""Gates for data_processing.models velocity conversions (torch-free module)."""

import numpy as np
import pytest

from GeoHawk.data_processing.models import vint2vrms, vint2t, vint2vave, vins2tz


def test_vint2vrms_constant_velocity_is_identity():
    """RMS of a constant interval velocity is that velocity, at every tout."""
    t = np.array([0.0, 0.5, 1.0, 2.0])
    v = np.full(4, 1500.0)
    tout = np.array([0.0, 0.25, 1.0, 3.0])  # includes t0 and beyond the last knot
    np.testing.assert_allclose(vint2vrms(v, t, tout), 1500.0, rtol=1e-14)


def test_vint2vrms_two_layer_closed_form():
    """Two layers: vrms(tau)^2 = (v1^2*t1 + v2^2*(tau-t1)) / tau."""
    v1, v2, t1, tau = 2000.0, 3000.0, 1.0, 2.0
    got = vint2vrms(np.array([v1, v2]), np.array([0.0, t1]), np.array([tau]))
    expected = np.sqrt((v1 ** 2 * t1 + v2 ** 2 * (tau - t1)) / tau)
    np.testing.assert_allclose(got, [expected], rtol=1e-14)


def test_vint2vrms_at_t0_and_defaults():
    """vrms(t0) is the degenerate limit vint[0]; tout defaults to the knots."""
    t = np.array([0.0, 1.0, 2.0])
    v = np.array([1000.0, 2000.0, 4000.0])
    got = vint2vrms(v, t)  # tout=None -> evaluated at the knots
    assert got.shape == t.shape
    assert got[0] == v[0]
    # at t=2: sqrt((1000^2*1 + 2000^2*1)/2)
    np.testing.assert_allclose(got[2], np.sqrt((1000.0 ** 2 + 2000.0 ** 2) / 2.0), rtol=1e-14)


def test_vint2vrms_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        vint2vrms(np.array([1.0, 2.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        vint2vrms(np.array([1.0, 2.0]), np.array([1.0, 1.0]))


# ---------------------------------------------------------------------------------------------
# O151: interval velocity is piecewise constant -- vint[k] holds from z[k] down to z[k+1].
# ---------------------------------------------------------------------------------------------

def _random_model(seed, n=12):
    rng = np.random.default_rng(seed)
    z = np.cumsum(rng.uniform(5.0, 50.0, n)) + rng.uniform(0.0, 20.0)
    v = rng.uniform(1500.0, 4500.0, n)
    return v, z


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vint2t_extra_depths_do_not_move_original_times(seed):
    """Asking for travel times at extra depths must not change the times at the original depth
    nodes -- bit for bit. Extra depths: random inside, exactly on knots, above z[0], below z[-1]."""
    v, z = _random_model(seed)
    t_ref, _ = vint2t(v, z, tnot=0.01)
    rng = np.random.default_rng(100 + seed)
    zout = np.concatenate([rng.uniform(z[0], z[-1], 25), z[[2, 5]],
                           [z[0] - 3.0, z[-1] + 40.0]])
    t1, t2 = vint2t(v, z, zout=zout, tnot=0.01)
    assert np.array_equal(t2, t_ref), np.max(np.abs(t2 - t_ref))
    # a requested depth on a knot gets exactly the knot time
    assert t1[25] == t_ref[2] and t1[26] == t_ref[5]


def test_vint2t_inserted_depth_uses_the_layer_velocity():
    """The worked example of the O151 report: v = [1000, 2000, 4000] m/s, z = [0, 100, 200] m.
    Layer 0 (0-100 m) at 1000 m/s, layer 1 (100-200 m) at 2000 m/s, last velocity continues."""
    v, z = [1000.0, 2000.0, 4000.0], [0.0, 100.0, 200.0]
    t1, t2 = vint2t(v, z, zout=[50.0, 150.0, 300.0], tnot=0.0)
    np.testing.assert_allclose(t2, [0.0, 0.1, 0.15], rtol=0, atol=1e-15)
    np.testing.assert_allclose(t1, [0.05, 0.125, 0.175], rtol=0, atol=1e-15)


def test_vins2tz_resampled_depths_follow_the_layers():
    """vins2tz with nlegs < len(z) resamples the depths; the two-way times there must be twice
    the piecewise-constant one-way times, and the end points must equal the knot times."""
    v, z = _random_model(7, n=20)
    t2way, zq = vins2tz(v, z, nlegs=7, tnot=0.0)
    t_knots, _ = vint2t(v, z, tnot=0.0)
    k = np.clip(np.searchsorted(z, zq, side='right') - 1, 0, len(z) - 1)
    expected = 2.0 * (t_knots[k] + (zq - z[k]) / v[k])
    np.testing.assert_allclose(t2way, expected, rtol=1e-15, atol=0)
    assert t2way[0] == 2.0 * t_knots[0] and t2way[-1] == 2.0 * t_knots[-1]


def test_vins2tz_example_runs(monkeypatch):
    """The built-in demonstration used to index the returned tuple as an array (TypeError)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    assert vins2tz(example=1) is None
    plt.close("all")


def test_vint2vave_definition_at_the_knots():
    """vave(t[i]) = average of vint from t[0] to t[i]; vave(t[0]) = vint[0] -- the same node
    convention as vint2vrms. By hand: [1, 2, 3] at t = [0, 1, 2] -> [1, 1, 1.5]."""
    np.testing.assert_array_equal(vint2vave([1.0, 2.0, 3.0], [0.0, 1.0, 2.0]), [1.0, 1.0, 1.5])
    # a constant velocity is its own average
    np.testing.assert_allclose(vint2vave([2.5] * 4, [0.1, 0.4, 0.5, 1.0]), [2.5] * 4,
                               rtol=1e-15)


def test_vint2vave_between_knots_is_the_exact_time_average():
    """Between knots the average is the integral of a piecewise-constant function, not a linear
    interpolation of the knot values; at the knots tout=t reproduces tout=None bit for bit;
    beyond t[-1] the average is held constant."""
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.01, 0.1, 15))
    v = rng.uniform(1500.0, 4500.0, 15)
    assert np.array_equal(vint2vave(v, t, tout=t), vint2vave(v, t))
    tq = np.sort(rng.uniform(t[0], t[-1], 40))
    got = vint2vave(v, t, tout=tq)
    # independent reference: a plain loop over the layers, each contributing velocity x the part
    # of its time interval that lies above tau
    for tau, g in zip(tq, got):
        area = 0.0
        for i in range(len(t) - 1):
            if t[i] < tau:
                area += v[i] * (min(t[i + 1], tau) - t[i])
        ref = area / (tau - t[0])
        assert abs(g - ref) / ref < 1e-12, (tau, g, ref)
    beyond = vint2vave(v, t, tout=[t[-1], t[-1] + 1.0])
    assert beyond[0] == beyond[1]


# Reviewer round 1 (F1, F2): two new behaviours that no test pinned.

def test_vint2vave_refuses_times_that_do_not_increase():
    """Equal (or decreasing) knot times would divide by a zero time interval; vint2vave now
    refuses them with the same message as vint2vrms."""
    with pytest.raises(ValueError, match="strictly increasing"):
        vint2vave([1.0, 2.0, 3.0], [0.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        vint2vave([1.0, 2.0, 3.0], [0.0, 2.0, 1.0])


def test_vint2t_depth_above_the_first_node():
    """A requested depth above z[0] lies in the first layer, read upward from the time tnot at
    z[0]: by hand, v = [1000, 2000] m/s, z = [100, 200] m, tnot = 0.1 s, zq = 50 m gives
    t = 0.1 - (100 - 50) / 1000 = 0.05 s, and the times at the nodes stay
    [0.1, 0.1 + 100 / 1000] = [0.1, 0.2] s (vint[0] holds from z[0] down to z[1])."""
    t1, t2 = vint2t([1000.0, 2000.0], [100.0, 200.0], zout=[50.0], tnot=0.1)
    np.testing.assert_allclose(t1, [0.05], rtol=0, atol=1e-15)
    np.testing.assert_allclose(t2, [0.1, 0.2], rtol=0, atol=1e-15)


# --- medium2reflectivity ---------------------------------------------------

from GeoHawk.data_processing.models import medium2reflectivity  # noqa: E402

_C0 = 3e8  # speed of light, m/s


def _old_medium2reflectivity(vel, cf, vel_mean, axis=0, dz=1.0):
    """Frozen copy of the pre-2026-10 algorithm (GeoHawk 105da96), the reference for model_type='raw'."""
    vel_diff = np.diff(vel, axis=axis)
    vel_sum = np.add(vel.take(indices=range(vel.shape[axis] - 1), axis=axis),
                     vel.take(indices=range(1, vel.shape[axis]), axis=axis))
    pad_width = [(0, 0) for _ in range(vel.ndim)]
    pad_width[axis] = (0, 1)
    vel_diff = np.pad(vel_diff, pad_width, mode='constant', constant_values=0)
    vel_sum = np.pad(vel_sum, pad_width, mode='constant', constant_values=1)
    field = vel_diff / vel_sum
    n = field.shape[axis]
    kp = cf / vel_mean
    k = np.fft.fftfreq(n, d=dz)
    q = (k / kp) ** 2
    filt = q * np.exp(-q)
    shape = [1] * field.ndim
    shape[axis] = n
    return np.real(np.fft.ifft(np.fft.fft(field, axis=axis) * filt.reshape(shape), axis=axis))


def _layered_eps(seed=0, shape=(40, 300)):
    """Random layered permittivity model (..., nz), depth on the last axis, air layer on top."""
    rng = np.random.default_rng(seed)
    eps = np.broadcast_to(np.round(rng.uniform(3.0, 6.0, shape[-1]), 1), shape).copy()
    eps += rng.uniform(0, 0.3, shape)
    eps[..., :20] = 1.0
    return eps


def test_m2r_isolated_interface_amplitude_is_R():
    """Air (eps 1) over ground (eps 4): with normalize=True the image at the interface is exactly R = -1/3."""
    eps = np.ones(400)
    eps[200:] = 4.0
    img = medium2reflectivity(eps, peak_frequency=100e6, wave_speed=_C0 / 2, dz=0.025)
    assert img.shape == eps.shape
    np.testing.assert_allclose(img[199], -1.0 / 3.0, rtol=1e-12)
    assert np.argmax(np.abs(img)) == 199  # zero-phase: peak on the interface
    # mutation: unnormalised filter gives a different amplitude, so the check above can fail
    raw = medium2reflectivity(eps, peak_frequency=100e6, wave_speed=_C0 / 2, dz=0.025, normalize=False)
    assert abs(raw[199] + 1.0 / 3.0) > 0.1


def test_m2r_sign_follows_impedance():
    """Into higher permittivity (lower impedance) R < 0; into lower permittivity R > 0."""
    eps = np.full(300, 4.0)
    eps[100:200] = 9.0
    img = medium2reflectivity(eps, peak_frequency=100e6, wave_speed=1e8, dz=0.025)
    np.testing.assert_allclose(img[99], (2 - 3) / (2 + 3), rtol=1e-6)
    np.testing.assert_allclose(img[199], (3 - 2) / (3 + 2), rtol=1e-6)


def test_m2r_velocity_and_impedance_match_permittivity():
    """v = c/sqrt(eps) and Z = 1/sqrt(eps) describe the same medium, so the images agree."""
    eps = _layered_eps(1)
    kw = dict(peak_frequency=200e6, wave_speed=1e8, dz=0.02)
    a = medium2reflectivity(eps, **kw)
    b = medium2reflectivity(_C0 / np.sqrt(eps), model_type="velocity", **kw)
    c = medium2reflectivity(1 / np.sqrt(eps), model_type="impedance", **kw)
    assert np.max(np.abs(a)) > 1e-2
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-13)
    np.testing.assert_allclose(c, a, rtol=0, atol=1e-13)


def test_m2r_raw_legacy_options_reproduce_old_output_bitwise():
    """model_type='raw', two_way=False, pad=False, normalize=False == the old function, bit for bit."""
    eps = _layered_eps(2, shape=(6, 7, 120))
    old = _old_medium2reflectivity(eps, 100e6, 5e7, axis=2, dz=0.025)
    new = medium2reflectivity(eps, peak_frequency=100e6, wave_speed=5e7, dz=0.025, axis=2,
                              model_type="raw", two_way=False, pad=False, normalize=False)
    assert np.array_equal(new, old)
    # positive control: the physical default really differs from the old output
    assert not np.allclose(medium2reflectivity(eps, peak_frequency=100e6, wave_speed=1e8, dz=0.025), old)


def test_m2r_padding_removes_wraparound():
    """A strong contrast at the bottom must not leak into the top of the image."""
    eps = np.full(200, 4.0)
    eps[195:] = 25.0  # strong contrast 5 samples above the bottom
    kw = dict(peak_frequency=100e6, wave_speed=1e8, dz=0.025)
    padded = medium2reflectivity(eps, **kw)
    unpadded = medium2reflectivity(eps, pad=False, **kw)
    r = abs(padded[194])
    assert r > 0.3
    assert np.max(np.abs(padded[:10])) < 1e-6 * r
    assert np.max(np.abs(unpadded[:10])) > 1e-3 * r  # without padding the leak is visible


def test_m2r_peak_wavenumber_two_way():
    """The wavelet spectrum peaks at kp = 2 f / v (two_way) or f / v (one way)."""
    n, dz, f, v = 4096, 0.01, 100e6, 1e8
    eps = np.full(n, 4.0)
    eps[n // 2:] = 9.0
    for two_way, kp in ((True, 2 * f / v), (False, f / v)):
        img = medium2reflectivity(eps, peak_frequency=f, wave_speed=v, dz=dz, two_way=two_way, pad=False)
        spec = np.abs(np.fft.rfft(img))
        k = np.fft.rfftfreq(n, d=dz)
        assert abs(k[np.argmax(spec)] - kp) <= 1.0 / (n * dz) + 1e-12


def test_m2r_axis_handling():
    """axis=-1 and axis=ndim-1 agree, and a transposed model gives the transposed image."""
    eps = _layered_eps(3)
    kw = dict(peak_frequency=100e6, wave_speed=1e8, dz=0.025)
    a = medium2reflectivity(eps, **kw)
    np.testing.assert_array_equal(medium2reflectivity(eps, axis=1, **kw), a)
    np.testing.assert_allclose(medium2reflectivity(eps.T, axis=0, **kw), a.T, rtol=0, atol=1e-15)


@pytest.mark.parametrize("bad, err", [
    (dict(model=np.array([1.0, np.nan])), ValueError),
    (dict(model=np.array([1.0, -2.0])), ValueError),
    (dict(model=np.array([])), ValueError),
    (dict(model=np.float64(2.0)), ValueError),
    (dict(peak_frequency=0.0), ValueError),
    (dict(wave_speed=-1.0), ValueError),
    (dict(dz=np.inf), ValueError),
    (dict(dz="0.1"), TypeError),
    (dict(axis=2), ValueError),
    (dict(axis=True), ValueError),
    (dict(model_type="eps"), ValueError),
    (dict(pad=1), TypeError),
])
def test_m2r_rejects_bad_input(bad, err):
    kw = dict(model=np.array([1.0, 4.0, 4.0]), peak_frequency=100e6, wave_speed=1e8, dz=0.025)
    kw.update(bad)
    with pytest.raises(err):
        medium2reflectivity(**kw)


def test_m2r_old_call_fails_loudly():
    """The old positional / vel_mean call must raise instead of silently changing meaning."""
    eps = np.array([1.0, 4.0, 4.0])
    with pytest.raises(TypeError):
        medium2reflectivity(eps, 100e6, 5e7)
    with pytest.raises(TypeError):
        medium2reflectivity(eps, cf=100e6, vel_mean=5e7, axis=0, dz=0.025)


def test_m2r_raw_allows_nonpositive_values():
    """'raw' keeps the old behaviour: no positivity check (any consistent numbers)."""
    m = np.array([-1.0, 2.0, 3.0, 3.0])
    out = medium2reflectivity(m, peak_frequency=1.0, wave_speed=10.0, dz=1.0, model_type="raw")
    assert np.all(np.isfinite(out))


def test_m2r_coarse_sampling_warns():
    with pytest.warns(UserWarning, match="kp\\*dz"):
        medium2reflectivity(np.array([1.0, 4.0, 4.0, 4.0]), peak_frequency=1e9, wave_speed=1e8, dz=0.05)
