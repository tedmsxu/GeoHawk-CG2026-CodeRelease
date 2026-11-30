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

"""The gprMax half of 4_3_crossval_gprmax: the Section 4 dipole scene in gprMax 4.0.0, both media.

Run with the Python of an environment where gprMax 4.0.0 is installed (and h5py), with no PYTHONPATH
pointing at another gprMax:

    python 4_3_crossval_gprmax_gprmax.py <output folder>

Scene: 15 m cube, dx = 0.05 m, z-directed Hertzian dipole at the centre driven by the 100 MHz
Blackman-Harris pulse (through an #excitation_file sampled every 20 ps, which gprMax interpolates
onto its own time step), receivers on the +x axis at 0.05..6 m, lossless and sigma = 3.34 mS/m.
gprMax's time step is forced down to about 40 ps, GeoHawk's step. CPU, single precision.
Writes <output folder>/gprmax_traces.npz (dt, radii, Ez[nt, nrec] per medium).
"""
import importlib.metadata
import pathlib
import sys

import numpy as np
import gprMax

VERSION = importlib.metadata.version("gprMax")
assert VERSION == "4.0.0", (VERSION, gprMax.__file__)
print("gprMax", VERSION, gprMax.__file__, flush=True)

DX, NCELL, F0 = 0.05, 300, 100e6
EXTENT = NCELL * DX
CENTRE = EXTENT / 2.0
TIME_WINDOW = 30e-9
DT_FACTOR = 40e-12 / 9.62917e-11              # gprMax's CFL step here is about 96.3 ps
SIGMA = 3.34e-3
R_FDTD = np.round(np.concatenate([np.arange(0.05, 0.51, 0.05), np.arange(0.75, 6.01, 0.25)]), 2)
OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def blackman_harris(center_frequency, time_step, num_samples):
    """Same pulse as GeoHawk's create_blackman_harris_pulse (peak-normalised derivative of the window)."""
    t = np.arange(num_samples) * time_step
    a = np.array([0.35322222, -0.488, 0.145, -0.010222222])
    period = 1.14 / center_frequency
    n = np.arange(4).reshape(4, 1)
    window = np.sum(a.reshape(4, 1) * np.cos(2 * n * np.pi * t.reshape(1, -1) / period), axis=0)
    window[t >= period] = 0.0
    pulse = np.diff(window, append=0.0)
    return pulse / np.max(np.abs(pulse))


exc = OUT / "bh_excitation.txt"
dt_fine = 20e-12
n = int(np.ceil((TIME_WINDOW + 1e-9) / dt_fine)) + 2
t = np.arange(n) * dt_fine
np.savetxt(exc, np.column_stack([t, blackman_harris(F0, dt_fine, n)]), header="time w_bh", comments="", fmt="%.9e")

import h5py

data = {"r_fdtd": R_FDTD, "gprmax_version": VERSION}
for name, sigma in (("lossless", 0.0), ("conductive", SIGMA)):
    rx = "\n".join(f"#rx: {CENTRE + r:.4f} {CENTRE:.4f} {CENTRE:.4f}" for r in R_FDTD)
    material = "" if sigma == 0.0 else (f"#material: 1 {sigma} 1 0 medium\n"
                                        f"#box: 0 0 0 {EXTENT} {EXTENT} {EXTENT} medium\n")
    inp = OUT / f"model_{name}.in"
    inp.write_text(f"#title: GeoHawk-vs-gprMax dipole ({name})\n#domain: {EXTENT} {EXTENT} {EXTENT}\n"
                   f"#dx_dy_dz: {DX} {DX} {DX}\n#time_window: {TIME_WINDOW}\n"
                   f"#time_step_stability_factor: {DT_FACTOR:.8f}\n#excitation_file: {exc}\n{material}"
                   f"#hertzian_dipole: z {CENTRE} {CENTRE} {CENTRE} w_bh\n{rx}\n")
    gprMax.run(inputfile=str(inp), n=1, gpu=None, cpu_precision="single")
    with h5py.File(OUT / f"model_{name}.h5", "r") as f:
        dt = float(f.attrs["dt"])
        nrx = int(f.attrs["nrx"])
        ez = np.stack([f[f"rxs/rx{i + 1}/Ez"][()] for i in range(nrx)], axis=1)
    data["dt"] = dt
    data[f"ez_{name}"] = np.asarray(ez, np.float64)
    print(f"[{name}] dt = {dt:.6e} s, Ez {ez.shape}", flush=True)
np.savez(OUT / "gprmax_traces.npz", **data)
print("wrote", OUT / "gprmax_traces.npz")
