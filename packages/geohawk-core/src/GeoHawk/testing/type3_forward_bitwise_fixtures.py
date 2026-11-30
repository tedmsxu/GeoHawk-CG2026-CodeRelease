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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_type3_forward_bitwise.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: _FAST_MATH_FLAGS, _assert_ieee_compiler, _ieee_arithmetic.
"""
import contextlib
from devito import Operator, configuration


#: compiler flags that license the compiler to reorder floating-point arithmetic (one per compiler
#: family devito drives: gcc/clang, nvc, nvcc, hip, icx). Under any of them the two arms may round
#: differently -- see _ieee_arithmetic.
_FAST_MATH_FLAGS = ('-ffast-math', '-fast', '--use_fast_math', '-DHIP_FAST_MATH', '-fp-model=fast')

@contextlib.contextmanager
def _ieee_arithmetic():
    """Compile both arms under IEEE-conforming arithmetic (O111).

    WHY. devito's default CPU flags include gcc's ``-ffast-math``, which lets the compiler reorder
    floating-point sums. The two arms' generated C is identical except for how the time slot is
    indexed (``[t0]/[t1]`` against ``[0]``), and gcc reorders those two loop bodies differently: on a
    CPU session the six traces then differ by 6e-18..1.5e-16 relative at 1 AND 4 threads, while the
    same comparison is bitwise with ``safe-math`` on, at -O3 with fused multiply-add allowed and at -O0
    (GPR_FWI_WORKSPACE/evidence_type3_cpu_red/DIAG.md). A bitwise claim about the SCHEDULE is only
    decidable under arithmetic the compiler may not reorder, so the gate fixes it here.

    The switch is devito's ``safe-math`` key, not CFLAGS: an in-process edit of the compiler's cflags
    never reaches gcc (devito rebuilds the compiler for every Operator; measured with an illegal flag),
    while ``safe-math`` is read by that rebuild. It must enclose construction AND apply, because the
    compiled library's name is a digest of the configuration taken at compile time. Restored after.
    On a device session it makes nvc drop ``-fast`` for both arms alike."""
    prev = configuration['safe-math']
    configuration['safe-math'] = True
    try:
        yield
    finally:
        configuration['safe-math'] = prev

def _assert_ieee_compiler(op, variant):
    """The switch above is a reading, not a belief: the compiler this operator was built with must
    carry no fast-math flag. (Proof that gcc itself received the safe flags, from the compiled
    library's own record of its command line, is in evidence_O111_type3cpu/.)"""
    flags = list(op._compiler.cflags)
    fast = [f for f in flags if f in _FAST_MATH_FLAGS]
    assert not fast, (f"{variant}: the operator was compiled with {fast}, so the compiler may reorder "
                      f"the arithmetic and the two arms are not bitwise-comparable: {flags}")
