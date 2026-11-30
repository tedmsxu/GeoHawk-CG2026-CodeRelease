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

"""Post-stack RTM helpers shared by several engines.
"""

import numpy as np
from GeoHawk.simulations.devito_utils import run_and_stream


#############################################################################
# Post-stack RTM wavefield output (shared by every engine's poststack_rtm)
#############################################################################

def poststack_wavefield_plan(nt, image_components, snapshots, slices, field_map):
    """Validate a post-stack RTM wavefield-output request and return
    ``(image_components_tuple, img_wanted, n_run)``.

    Time is the PROPAGATION-STEP clock: the migrated image is the frame at step nt, so the image is
    "snapshot @ nt". ``n_run`` (the furthest step the march must reach) = max over the requested
    snapshot/slice ``time_snapshot_indexes`` and nt (if the image is wanted). It may be < nt (early
    stop -- a migration-movie frame, bit-identical to that step of a full run), == nt, or > nt (free
    propagation after the reversed record is exhausted). Components are validated against ``field_map``.
    """
    image_components = tuple(image_components) if image_components else ()

    def _check(comps, label):
        bad = [c for c in comps if c not in field_map]
        if bad:
            raise ValueError(f"{label}: unknown component(s) {bad}; valid: {sorted(field_map)}.")

    _check(image_components, "image_components")
    idx = []
    for wp, label in ((snapshots, "snapshots"), (slices, "slices")):
        if wp is not None:
            _check(wp.components, f"{label}.components")
            idx += [int(i) for i in wp.time_snapshot_indexes]
    if idx and min(idx) < 0:
        raise ValueError("snapshots/slices time_snapshot_indexes must be >= 0.")
    img_wanted = bool(image_components)
    n_run = max(idx + ([nt] if img_wanted else [0]))
    if n_run <= 0:
        raise ValueError("nothing to compute: pass image_components, snapshots, or slices.")
    return image_components, img_wanted, n_run


def collect_poststack_recording(op, grid, devito_grid, field_map, active_dims, nt,
                                image_components, img_wanted, snapshots, slices, sim_dtype, dFD):
    """RECORDING path of post-stack RTM (snapshots and/or slices requested). Marches the already-built,
    zeroed reverse-time ``op`` through :func:`run_and_stream`, and captures the image (if wanted) as a
    full-volume MEMORY frame at step nt via the source-wavefield slot -- so ``image == snapshot @ nt``
    by construction, regardless of how far n_run runs. Returns ``{'image','snapshots','slices'}``
    (``snapshots``/``slices`` are populated only for the params whose ``storage='memory'``)."""
    from GeoHawk.containers import WavefieldParams
    image_wp = None
    if img_wanted:
        image_wp = WavefieldParams(
            components=list(image_components), time_snapshot_indexes=[nt],
            spatial_step_interval=(1, 1, 1), storage='memory')
    sink = {}
    run_and_stream(op, grid, devito_grid, field_map, list(active_dims),
                   record_wavefield_params=snapshots, record_wavefield_slices_params=slices,
                   source_wavefield_params=image_wp, dFD={**dFD, 'is_forward': True},
                   sim_dtype=sim_dtype, receivers=None, memory_sink=sink)
    _wfs = sink.get('wavefield_streams') or [None]
    _sls = sink.get('slice_streams') or [None]
    result = {'image': None, 'snapshots': _wfs[0], 'slices': _sls[0]}
    if img_wanted:
        result['image'] = {c: np.asarray(sink['source'][c][0]).copy() for c in image_components}
    return result
