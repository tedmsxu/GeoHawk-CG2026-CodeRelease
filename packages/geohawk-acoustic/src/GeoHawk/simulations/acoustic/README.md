# `GeoHawk.simulations.acoustic`

The constant-density acoustic engine (one pressure field, second order in time).

One module per capability. `forward.py` holds the engine class `AcousticDevito` and
forward modelling; every other module adds one capability (post-stack RTM, adjoint
propagation, Born modelling, gradient, source-wavefield reconstruction, and the time- and
frequency-domain Jacobians). A release of GeoHawk may leave some of them out; see
`GeoHawk.simulations.common.capabilities`.

The algorithm (Yang, Gao & Wang 2016, Computers & Geosciences 68:64-72, Section 4.1: the
split staggered-grid form, the CPML memory recursion and the Collino-Tsogka damping profile)
is written out in the comment block at the top of `forward.py`.

---
This text was the docstring of this folder's `__init__.py` until 2026-10-23. That file is now
empty (licence header only): GeoHawk is being split into several installable parts, and two of
them (for example an engine and its inversion add-on) will put files into this same folder. A
folder shared that way must not carry code or text in its `__init__.py` (plan: toolbox P1-c).
