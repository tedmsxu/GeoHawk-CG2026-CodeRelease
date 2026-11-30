# `GeoHawk.simulations.maxwell`

The Maxwell engine (3-D Maxwell equations and the 2-D TM mode, for ground-penetrating radar).

One module per capability. `forward.py` holds the engine class `MaxwellDevito` and
forward modelling; every other module adds one capability (post-stack RTM, adjoint
propagation, Born modelling, gradient, source-wavefield reconstruction, and the time- and
frequency-domain Jacobians). A release of GeoHawk may leave some of them out; see
`GeoHawk.simulations.common.capabilities`. `direction_separation.py` is not one of those
optional files: it holds the forward option `source_hilbert` (splitting the recorded field
into its down-going and up-going parts), forward modelling imports it, and it ships with
`forward.py`.

---
This text was the docstring of this folder's `__init__.py` until 2026-10-23. That file is now
empty (licence header only): GeoHawk is being split into several installable parts, and two of
them (for example an engine and its inversion add-on) will put files into this same folder. A
folder shared that way must not carry code or text in its `__init__.py` (plan: toolbox P1-c).
