# `GeoHawk.simulations.maxwell`

The Maxwell engine: the 3-D Maxwell equations and the 2-D transverse magnetic (TM) mode, for
ground-penetrating radar. This is the solver documented in the CG2026 paper.

This release provides forward modelling and post-stack reverse-time migration (RTM):

| File | Contents |
|---|---|
| `forward.py` | the engine class `MaxwellDevito` and forward modelling (`forward_propagation`) |
| `poststack_rtm.py` | post-stack RTM (`poststack_rtm`) |
| `forward_propagators.py` | the time loops that march E and H on the staggered (Yee) grid |
| `forward_utils.py` | materials, update coefficients, and the field equations with their absorbing layer |
| `direction_separation.py` | the forward option `source_hilbert`, which splits the recorded field into its down-going and up-going parts |
| `benchmark.py` | exact (analytic) fields used by the tests to check the engine |

Other methods of the engine class are not part of this release; calling one raises an error that
names it.
