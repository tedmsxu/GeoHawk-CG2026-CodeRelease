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

"""Adjoint propagation shared by all engines: the transpose of the forward modelling
operator, G^T = J G J, where J reverses time.
"""

import copy
import numpy as np
from GeoHawk.containers import SharedWaveform, _as_numpy
from GeoHawk.simulations.devito_utils import normalize_channel


def time_reverse_acquisition(acq):
    """The time-reversal operator J applied to an Acquisition: reverse every waveform
    along the time axis, leave the geometry (locations, dt, nt, t0, source geometry)
    untouched. Returns a COPY -- the caller's object is never mutated.

    This is the ONLY moving part of exact adjoint propagation (G^T). For a scheme that
    is causal, time-invariant and reciprocal, the source-to-receiver matrix M is lower-
    triangular Toeplitz, hence J M J = M^T: reversing time turns the forward convolution
    into the adjoint correlation. So G^T is the FORWARD operator with J on both sides,

        G^T b  =  J [ forward( J b ) ]

    and no transposed stencil exists anywhere in this library. J is an involution
    (J = J^T = J^-1), which is why the same helper serves the way in and the way out.

    Derivation, hypotheses and the numerical certificates:
    ``GPR_FWI_WORKSPACE/jacobian_time_acoustic/acoustic_adjoint_tutorial.pdf``.
    """
    out = copy.deepcopy(acq)
    for comp, wav in out.waveforms.items():
        if isinstance(wav, SharedWaveform):                      # O106: flip the one wavelet
            out.waveforms[comp] = wav.reversed_in_time()
            continue
        w = _as_numpy(wav)
        out.waveforms[comp] = np.ascontiguousarray(w[::-1])
    return out


class AdjointPropagationMixin:
    """Gives an engine the EXACT ADJOINT verb ``adjoint_propagation`` (G^T) for free.

    THE IDENTITY, AND WHY IT NEEDS NO PHYSICS. A forward run is one big real matrix; its
    adjoint is the transpose, and ``<G a, b> == <a, G^T b>`` is the DEFINITION of the
    transpose. For a scheme that is causal, time-invariant and reciprocal -- which every FDTD
    engine here is -- the source-to-receiver matrix M is lower-triangular Toeplitz, so
    ``J M J = M^T`` with J the time reversal: reversing time turns the forward convolution
    into the adjoint correlation. Hence

        G^T b  =  J [ forward_propagation( J b ) ]

    and this mixin IS that line. **No transposed stencil exists anywhere in this library**, and
    none is wanted: a backward-marching (``.backward``) twin would have to mirror every future
    edit of the forward stencil by hand, and it buys nothing, because this verb's PHYSICAL time
    already runs backward (so a G^-1 reconstruction and this march are synchronous and pair
    chunk by chunk for a gradient).

    Because the identity is algebraic, ONE implementation serves every engine -- scalar or
    staggered, first- or second-order in time, isotropic or anisotropic, CPML or sponge. The
    engine-specific part is only which components its Acquisitions carry, and that lives in the
    caller's containers, not here. Measured through the universal gate (verb level, fp64,
    homogeneous): acoustic 2.2e-16, elastic_tti 5.6e-16, elastic 1.1e-15, maxwell 1.3e-15,
    telegrapher 2.3e-15.

    Terminology (``TERMINOLOGY_propagation_adjoint_RTM.md``): this is **#4, exact adjoint
    propagation (G^T)**, the receiver-side operator of an FWI/LSRTM gradient. It is NOT #3,
    ``G^-1`` (reversed-time RECONSTRUCTION of the source wavefield -- what the
    ``*_wavefield_reconstruction`` verbs do, a SOURCE-side inverse). The two are not comparable.

    Derivation, hypotheses and certificates:
    ``GPR_FWI_WORKSPACE/jacobian_time_acoustic/acoustic_adjoint_tutorial.pdf``.
    Gate: ``tests/GeoHawk/simulations/test_adjoint_gate.py`` (every engine, fp32 and fp64).
    """

    def adjoint_propagation(self, *, sparse_injections, sparse_extractions=None,
                            wavefield_extractions=None, slice_extractions=None):
        """Propagate the exact discrete adjoint G^T of :meth:`forward_propagation`.

        ``sparse_injections`` carries the data to back-propagate (e.g. the residual, at the
        RECEIVER positions); ``sparse_extractions`` reads the adjoint output (e.g. at the SOURCE
        positions). Both are in ORDINARY physical time order -- the two time reversals are
        internal, so a caller never reverses anything by hand.

        Only the channels common to every engine are exposed. The forward's remaining channels
        (boundary / checkpoint / frequency, and the injection channels) are untested on this
        route, and a channel that does not exist is a native ``TypeError`` rather than a silent
        surprise (the signature-as-schema rule).

        .. warning::
           ``wavefield_extractions`` / ``slice_extractions`` frames come out in **operator
           order, which is REVERSED physical time**: the frame at propagation step ``k`` holds
           the adjoint field at physical level ``nt-1-k``. That is the point, not a defect --
           it is what lets a gradient pair them with a backward source-wavefield
           reconstruction. ``res.meta['adjoint_frame_time_convention']`` records it.

           AND THE TWO CHANNELS ARE NOT INTERCHANGEABLE SAMPLE FOR SAMPLE. Both orders are as
           stated above, but the sample at which an injected residual first appears differs by
           one: the sparse trace carries it at ITS OWN level, the wavefield frame only one level
           later, because the frame is taken before that step's injection is applied. Measured
           (D3, 2026-09-04, acoustic_vd, spike at physical sample 60 of nt=220): the sparse
           extraction is non-zero on rows 0..60 while the frames are non-zero on levels 0..59.

           So a quantity rebuilt from frames sits one sample from the same quantity taken
           through a sparse extraction. Two columns met this as an apparent index bug before it
           was named: acoustic_vd's W2.b measured ``p_dag[L] == adj[NT-L]`` against the
           instrument, and the maxwell reconstruction line measured ``adj[k] == a^{k+1}``
           against a hand-built operator -- the same offset twice, from opposite directions.
           To compare against something that uses sparse extractions (``apply_adj`` does), go
           through the sparse path rather than substituting frames; when the two must be mixed,
           fix each channel's live range first by injecting one spike and reading the first
           non-zero entry, which needs no convention at all.
        """
        entries = normalize_channel(sparse_injections, 'sparse_injections')
        if not entries:
            raise ValueError(
                f"{type(self).__name__}.adjoint_propagation requires sparse_injections=[...]: "
                "G^T is driven by the data being back-propagated (typically the residual at "
                "the receiver positions).")
        res = self.forward_propagation(
            sparse_injections=[time_reverse_acquisition(a) for a in entries],   # J in
            sparse_extractions=sparse_extractions,
            wavefield_extractions=wavefield_extractions,
            slice_extractions=slice_extractions)
        # J out -- sparse traces only. Snapshot frames stay in operator order ON PURPOSE
        # (see the warning above): that is the order a gradient accumulation consumes them in.
        if res.sparse_extractions:
            res.sparse_extractions = [time_reverse_acquisition(a)
                                      for a in res.sparse_extractions]
        res.meta['operator'] = 'G^T (exact adjoint propagation)'
        res.meta['adjoint_frame_time_convention'] = (
            'sparse_extractions are in PHYSICAL time order; wavefield/slice frames are in '
            'OPERATOR order = reversed physical time (frame at step k holds level nt-1-k).')
        return res


__all__ = [
    'time_reverse_acquisition', 'AdjointPropagationMixin',
]
