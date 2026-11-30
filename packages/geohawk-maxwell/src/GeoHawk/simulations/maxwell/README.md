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
