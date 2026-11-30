# `GeoHawk.simulations.elastic_iso`

The isotropic elastic engine: P and S waves in a solid (particle velocity and stress on a
staggered grid, first order in time).

One module per capability. `forward.py` holds the engine class `ElasticDevito` and
forward modelling; every other module adds one capability (post-stack RTM, adjoint
propagation, Born modelling, gradient, source-wavefield reconstruction, and the time- and
frequency-domain Jacobians). A release of GeoHawk may leave some of them out; see
`GeoHawk.simulations.common.capabilities`. The VTI (vertically transversely isotropic)
medium has its own folder, `simulations/elastic_vti/`, which reuses this engine's update
equations.
