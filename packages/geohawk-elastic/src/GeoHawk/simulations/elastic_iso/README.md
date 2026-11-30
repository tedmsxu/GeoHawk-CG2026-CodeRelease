# `GeoHawk.simulations.elastic_iso`

The isotropic elastic engine: P and S waves in a solid (particle velocity and stress on a
staggered grid, first order in time).

This release provides forward modelling and post-stack reverse-time migration (RTM):

| File | Contents |
|---|---|
| `forward.py` | the engine class `ElasticDevito` and forward modelling (`forward_propagation`) |
| `poststack_rtm.py` | post-stack RTM (`poststack_rtm`) |
| `forward_propagators.py` | the forward time loops |
| `forward_utils.py` | materials, update coefficients and the velocity-stress equations with their absorbing layer |
| `benchmark.py` | exact (analytic) solutions used by the tests to check the engine |

Other methods of the engine class are not part of this release; calling one raises an error that
names it.
