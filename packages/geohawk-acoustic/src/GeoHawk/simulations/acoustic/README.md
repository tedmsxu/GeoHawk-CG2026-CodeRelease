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
