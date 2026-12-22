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

"""Synthetic GPR survey of CG2026 Section 6 (air-filled cavity in the SEG/EAGE salt model) and Appendix A: data loading, preprocessing, migration, display.

Shared by the notebooks 6_synthetic_rtm and A_rtm_choices (import it with
``importlib.import_module("6_synthetic_common")``: a module name may not start with a digit in an
``import`` statement). Ported from the paper's scripts glacier_preprocess.py, run_migration.py and
plot_migration.py (GeoHawk f388da6, H100 job 65554960), with the solver called through the public
API of the pinned library.

The data folder (CG2026_DATA_DIR, default ``cavity_gpr_data`` next to the notebooks) is the Zenodo
dataset of the paper (DOI 10.5281/zenodo.24534734) unpacked; it holds

    data/shot_*.npz       13,225 traces at a fixed 0.5 m offset (keys trace, src, rec, idx, dx, dt, nt, f0)
    model/eps_r.npz       the true model (keys eps_r, dx, n_air), 676 x 676 x 260 cells of 0.1 m
    direct_wave_air.npy   the direct wave modelled in an air-only grid with the survey's settings

The survey is the 2026-10 acquisition (CFS-on CPML, row n of a trace = time step n).
"""
import glob
import hashlib
import os
import pathlib
import time

import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.ndimage import gaussian_filter
from scipy.signal.windows import tukey

DX = 0.1                        # grid step, m
ZR = 30                         # acquisition plane, z cell (3 m)
NSX = 115                       # 115 x 115 shots on the 0.5 m lattice
W_PML = 20                      # CPML cells on every face
SMOOTH = 10                     # 1 m Gaussian smoothing of the subsurface (cells)
F0 = 100e6                      # Blackman-Harris centre frequency, Hz
ROW_OFFSET = 0                  # data row n = simulated row n (2026-10 survey)
TAPER_START, TAPER_END, TAPER_WIDTH = 50e-9, 60e-9, 10e-9      # direct-wave taper, s
RESIDUAL_WINDOW, RESIDUAL_LIMIT = 10e-9, 1e-5                  # direct-wave subtraction acceptance
Z_TAPER_TOP, Z_TAPER_BOTTOM = 4.7, 4.85                         # display: image muted above 4.7 m
MD5 = {"model/eps_r.npz": "651ef2329c341efa5cc9bca1aecb7256",
       "direct_wave_air.npy": "e3c65a6a744bddc92d6985d93da0747d"}

CONFIGS = {   # spatial order, Gaussian footprint per axis (m; None = point injection), Tukey taper alpha
    "best":            dict(order=22, gaussian=[0.25, 0.25, 0.0], taper=0.3),
    "o4_point_taper":  dict(order=4,  gaussian=None,              taper=0.3),
    "o22_point_taper": dict(order=22, gaussian=None,              taper=0.3),
    "o4_gauss_taper":  dict(order=4,  gaussian=[0.25, 0.25, 0.0], taper=0.3),
}


def data_dir():
    return pathlib.Path(os.environ.get("CG2026_DATA_DIR", "cavity_gpr_data"))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_inputs(d=None):
    """Raise unless the data folder holds the survey, the model and the direct wave of the paper."""
    d = pathlib.Path(d or data_dir())
    for name, want in MD5.items():
        got = md5(d / name)
        assert got == want, f"{d / name}: md5 {got}, expected {want}"
    n = len(glob.glob(str(d / "data" / "shot_*.npz")))
    assert n == NSX * NSX, f"{d / 'data'}: {n} shot files, expected {NSX * NSX}"
    return n


def load_model(d=None):
    m = np.load(pathlib.Path(d or data_dir()) / "model" / "eps_r.npz")
    return m["eps_r"].astype(np.float32), int(m["n_air"])


def migration_background(eps_r, n_air, smooth=SMOOTH):
    """Air layer exact (eps_r = 1), sharp air/ground interface, subsurface smoothed by a Gaussian."""
    eps_sm = np.empty_like(eps_r)
    eps_sm[:, :, :n_air] = 1.0
    eps_sm[:, :, n_air:] = gaussian_filter(eps_r[:, :, n_air:], sigma=smooth, mode="nearest").astype(np.float32)
    return eps_sm


def load_zero_offset_cube(d=None):
    """(wf (nt, 13225), rec (13225, 3), dt): every trace placed by the idx stored in its file."""
    d = pathlib.Path(d or data_dir()) / "data"
    files = glob.glob(str(d / "shot_*.npz"))
    with np.load(files[0]) as z:
        dt, nt = float(z["dt"]), int(z["nt"])
    n = NSX * NSX
    wf = np.zeros((nt, n), np.float32)
    rec = np.zeros((n, 3))
    seen = np.zeros(n, bool)
    for f in files:            # never by file-name order: shot_10000 sorts before shot_1001
        with np.load(f) as z:
            k = int(z["idx"])
            assert 0 <= k < n and not seen[k], f"bad or duplicate idx {k} in {f}"
            wf[:, k] = z["trace"]
            rec[k] = z["rec"]
            seen[k] = True
    assert seen.all()
    return wf, rec, dt


def time_zero(dt, nt, f0=F0):
    """Centre of the injected wavelet (s): the centroid of the running sum of the derivative pulse,
    i.e. the centroid of the sampled Blackman-Harris bell."""
    from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse
    w = np.asarray(create_blackman_harris_pulse(f0, dt, nt), float).ravel()
    W = np.cumsum(w)
    t = np.arange(nt) * dt
    return float((W * t).sum() / W.sum())


def remove_direct_wave_and_shift(wf, dt, d=None):
    """Subtract the modelled direct wave (tapered to zero over 50-60 ns) from every trace, then
    advance every trace by T0 with one Fourier-domain shift. Returns (cube, T0, residual)."""
    nt = wf.shape[0]
    dw = np.load(pathlib.Path(d or data_dir()) / "direct_wave_air.npy").astype(np.float64)
    dd = np.zeros(nt)
    m = min(nt, dw.size) - ROW_OFFSET
    dd[:m] = dw[ROW_OFFSET:m + ROW_OFFSET]
    t = np.arange(nt) * dt
    ramp = np.clip((TAPER_END - t) / TAPER_WIDTH, 0.0, 1.0)
    taper = np.where(t < TAPER_START, 1.0, 0.5 * (1 - np.cos(np.pi * ramp)))
    w64 = wf.astype(np.float64)
    win = t < RESIDUAL_WINDOW
    peak = np.abs(w64[win]).max(axis=0)
    w64 -= (dd * taper)[:, None]
    residual = float((np.abs(w64[win]).max(axis=0) / peak).max())
    assert residual < RESIDUAL_LIMIT, f"direct-wave residual {residual:.2e} >= {RESIDUAL_LIMIT}: wrong direct wave"
    T0 = time_zero(dt, nt)
    f = np.fft.rfftfreq(nt, dt)
    w64 = np.fft.irfft(np.fft.rfft(w64, axis=0) * np.exp(2j * np.pi * f * T0)[:, None], nt, axis=0)
    return w64.astype(np.float32), T0, residual


def aperture_taper(wf, alpha):
    """Separable 2D Tukey window over the 115 x 115 lattice (alpha = 0.3: outer 15 % at each end)."""
    nt, n = wf.shape
    d3 = np.ascontiguousarray(wf.T.reshape(NSX, NSX, nt))
    d3 *= np.outer(tukey(NSX, alpha), tukey(NSX, alpha)).astype(np.float32)[:, :, None]
    return np.ascontiguousarray(d3.reshape(n, nt).T)


#: operator time (s) of the last migrate() call: the sum of Devito's "Operator `...` ran in X s" reports,
#: i.e. the time march without code generation, compilation and data set-up (None if Devito printed none)
LAST_OPERATOR_S = None


class _operator_timer:
    """Collect the "Operator `...` ran in X s" reports of Devito's logger while the block runs."""

    def __enter__(self):
        import logging
        import re
        self.times, rx = [], re.compile(r"Operator `\w+` ran in ([0-9.]+) s")
        times = self.times

        class _H(logging.Handler):
            def emit(self, record):
                m = rx.search(record.getMessage())
                if m:
                    times.append(float(m.group(1)))
        self.log = logging.getLogger("Devito")
        self.handler, self.level = _H(level=logging.DEBUG), self.log.level
        self.log.addHandler(self.handler)
        if self.log.getEffectiveLevel() > logging.INFO:
            self.log.setLevel(logging.INFO)
        return self.times

    def __exit__(self, *exc):
        self.log.removeHandler(self.handler)
        self.log.setLevel(self.level)
        return False


def migrate(wf, rec, dt, eps_mig, cfg):
    """Post-stack RTM of the prepared section on the background eps_mig. Returns (image, wall s).

    Exploding-reflector convention inside poststack_rtm: eps x 4 (half velocity), full-record
    reverse-time propagation, image = the Ey frame at propagation step nt, cropped to the interior.
    """
    from GeoHawk.containers import (Grid, PMLParams, Acquisition_MultiComponent_physical_space,
                                    Wavefield_MultiComponent_Params)
    from GeoHawk.simulations.maxwell.forward import MaxwellDevito
    from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid
    nt, n = wf.shape
    if cfg["taper"] > 0:
        wf = aperture_taper(wf, cfg["taper"])
    shape = eps_mig.shape
    grid = Grid(shape=shape, spacing=(DX,) * 3, nt=nt, dt=dt)
    materials = MaterialGrid((eps_mig * epsilon_0).astype(np.float32), np.full(shape, mu_0, np.float32),
                             np.zeros(shape, np.float32), spacing=(DX,) * 3)
    section = Acquisition_MultiComponent_physical_space(
        locations=np.stack([rec[:, 0], rec[:, 1], np.full(n, ZR * DX)], axis=1),
        waveforms={"Ey": wf}, dt=dt, gaussian_sigma=cfg["gaussian"])
    # CFS-CPML of Section 4.3 (kappa_max 7, alpha_max/eps0 = 1e9 1/s), the same as the acquisition
    pml = PMLParams(width=W_PML, R_0=1e-5, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9, n=1.0,
                    faces=("x-", "x+", "y-", "y+", "z-", "z+"))
    solver = MaxwellDevito(grid, materials, pde_type="cpml", space_order=cfg["order"],
                           boundary_condition=[pml], dtype="float32")
    global LAST_OPERATOR_S
    t0 = time.time()
    with _operator_timer() as op_times:
        res = solver.poststack_rtm(
            sparse_injections=[section],
            wavefield_extractions=[Wavefield_MultiComponent_Params(
                components=["Ey"], time_snapshot_indexes=[nt], spatial_step_interval=(1, 1, 1), storage="memory")])
    image = res.wavefield_extractions[0]["Ey"][-1]
    wall = time.time() - t0
    LAST_OPERATOR_S = sum(op_times) if op_times else None
    img = np.asarray(image, np.float32)[W_PML:-W_PML, W_PML:-W_PML, W_PML:-W_PML]
    assert np.isfinite(img).all() and np.abs(img).max() > 0, "image is not finite or is all zero"
    return img, wall


def depth_taper(nz):
    """Display taper: zero above 4.7 m, cosine rise to one at 4.85 m."""
    z = np.arange(nz) * DX
    ramp = np.clip((z - Z_TAPER_TOP) / (Z_TAPER_BOTTOM - Z_TAPER_TOP), 0.0, 1.0)
    return 0.5 * (1 - np.cos(np.pi * ramp))


def display_clip(img):
    """96th percentile of |image| below 4.7 m (the clip of Figures 16 and A.1)."""
    return float(np.percentile(np.abs(img[:, :, int(round(Z_TAPER_TOP / DX)):]), 96))


def event_depth(column, lo_m, hi_m):
    """Depth (m) of the largest envelope peak of one image column inside [lo_m, hi_m]."""
    from scipy.signal import hilbert
    env = np.abs(hilbert(column.astype(np.float64)))
    lo, hi = int(round(lo_m / DX)), int(round(hi_m / DX))
    return (lo + int(np.argmax(env[lo:hi]))) * DX


def streak_fraction(img):
    """High-wavenumber energy in the +-45 deg sectors of the x-z image spectrum (central y), the
    acquisition-lattice streak measure of the paper's footprint study (x 24-44 m, z 9-24 m)."""
    yc = img.shape[1] // 2
    q = img[240:440, yc, 90:240].astype(np.float64)
    F = np.abs(np.fft.fftshift(np.fft.fft2(q))) ** 2
    ny, nz = F.shape
    KX, KZ = np.meshgrid(np.arange(ny) - ny // 2, np.arange(nz) - nz // 2, indexing="ij")
    R = np.hypot(KX, KZ) + 1e-9
    ang = np.abs(np.degrees(np.arctan2(KZ, KX)))
    hi = R > 0.30 * ny / 2
    sector = ((np.abs(ang - 45) < 15) | (np.abs(ang - 135) < 15)) & hi
    return float(F[sector].sum() / F[hi].sum())


def correlation(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
