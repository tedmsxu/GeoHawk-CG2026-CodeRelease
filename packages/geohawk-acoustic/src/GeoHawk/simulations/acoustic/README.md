# `GeoHawk.simulations.acoustic`

The constant-density acoustic engine (one pressure field, second order in time).

This release provides forward modelling and post-stack reverse-time migration (RTM):

| File | Contents |
|---|---|
| `forward.py` | the engine class `AcousticDevito` and forward modelling (`forward_propagation`) |
| `poststack_rtm.py` | post-stack RTM (`poststack_rtm`) |
| `forward_propagators.py` | the forward time loops |
| `forward_utils.py` | materials, update coefficients and the wave equation with its absorbing layer |
| `benchmark.py` | exact (analytic) solutions used by the tests to check the engine |

Other methods of the engine class are not part of this release; calling one raises an error that
names it.

The algorithm (Yang, Gao & Wang 2016, Computers & Geosciences 68:64-72, Section 4.1: the
split staggered-grid form, the CPML memory recursion and the Collino-Tsogka damping profile)
is written out in the comment block at the top of `forward.py`.
