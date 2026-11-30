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

# Gather all kinds of data processing functions here (filtering, normalization, etc.)
# Also include functions for acquisition and segy file read/write

import numpy as np
from typing import Optional

def get_next_power_of_two(n: int) -> int:
    """
    Calculates the next power of two greater than or equal to n.

    This is a public helper function used for determining efficient array
    sizes for FFT operations across the package.

    Parameters
    ----------
    n : int
        An integer value.

    Returns
    -------
    int
        The smallest power of two that is greater than or equal to n.
    """
    if n == 0:
        return 1
    return 2**(n - 1).bit_length()


def hamming_window(M: int, dtype=np.float32) -> np.ndarray:
    """
    Compute a Hamming window of length M.
    
    Parameters
    ----------
    M : int
        Length of the window.
    dtype : numpy.dtype, optional
        The desired data type of the output array. Defaults to np.float32.
        
    Returns
    -------
    np.ndarray
        The Hamming window as a 1D array.
    """
    if M == 1:
        return np.array([1.0], dtype=dtype)
    
    n = np.arange(M, dtype=dtype)
    window = 0.54 - 0.46 * np.cos(2 * np.pi * n / (M - 1))
    return window



