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

"""Shared material model for the material-cost benches (CG2026, 2026-10-21).

Both arms build the SAME cell-wise relative-permittivity model of the full (N+20)^3 domain
(gprMax keeps its 10-cell PML inside the domain; GeoHawk takes the interior N^3 and pads it):

  vacuum : eps_r = 1 everywhere (the Fig. 12 scene)
  smooth : a Gaussian random field (correlation length ~8 cells) quantised to M levels in 3..12,
           i.e. a continuously varying subsurface sampled with M distinct values
  random : each cell an independent uniform pick of the M levels (worst case for neighbouring
           threads reading different table entries)

Returned as an integer level index per cell plus the M level values, so gprMax gets one material
per level and GeoHawk gets eps = levels[index].
"""
import numpy as np


def levels(m):
    return np.array([1.0]) if m == 1 else np.linspace(3.0, 12.0, m)


def index_field(ntot, m, kind, seed=20261021):
    if kind == "vacuum" or m == 1:
        return np.zeros((ntot,) * 3, np.int32)
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.integers(0, m, size=(ntot,) * 3, dtype=np.int32)
    if kind == "smooth":
        k = np.fft.fftfreq(ntot).astype(np.float32)
        kr = np.fft.rfftfreq(ntot).astype(np.float32)
        ell = 8.0                                   # correlation length in cells
        g = (np.exp(-0.5 * (2 * np.pi * ell * k[:, None, None]) ** 2)
             * np.exp(-0.5 * (2 * np.pi * ell * k[None, :, None]) ** 2)
             * np.exp(-0.5 * (2 * np.pi * ell * kr[None, None, :]) ** 2)).astype(np.float32)
        w = np.fft.rfftn(rng.standard_normal((ntot,) * 3, dtype=np.float32))
        f = np.fft.irfftn(w * g, s=(ntot,) * 3).astype(np.float32)
        del w, g
        # equal-probability bins, so every level is used
        sub = f[::4, ::4, ::4].ravel()
        if m <= 4096:
            q = np.quantile(sub, np.linspace(0, 1, m + 1)[1:-1])
        else:   # np.quantile with ~1e6 cut points partitions once per cut (~50 min); rank cuts are O(n log n)
            sub = np.sort(sub)
            q = sub[(np.arange(1, m, dtype=np.int64) * sub.size) // m]
        return np.searchsorted(q, f).astype(np.int32)
    raise ValueError(kind)
