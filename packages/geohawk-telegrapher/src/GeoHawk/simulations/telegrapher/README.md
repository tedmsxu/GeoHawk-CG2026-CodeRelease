# `GeoHawk.simulations.telegrapher`

The telegrapher engine: one scalar electric field with conduction loss.

This release provides forward modelling and post-stack reverse-time migration (RTM):

| File | Contents |
|---|---|
| `forward.py` | the engine class `TelegrapherDevito` and forward modelling (`forward_propagation`) |
| `poststack_rtm.py` | post-stack RTM (`poststack_rtm`) |
| `forward_propagators.py` | the forward time loops |
| `forward_utils.py` | materials, update coefficients and the field equation with its absorbing layer |
| `benchmark.py` | exact (analytic) solutions used by the tests to check the engine |

Other methods of the engine class are not part of this release; calling one raises an error that
names it.
