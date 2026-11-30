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

"""O149: the shear stiffness at a fluid-solid contact (water over rock) must be ZERO.

Physics in one paragraph. On the staggered grid the shear stress txz lives half a cell away
from the grid nodes, between four of them (two in a 2-D x-z model), and its shear modulus mu is
the HARMONIC mean of the node values, 1 / mean(1/mu): across an interface the shear traction is
continuous and the strain is shared, like springs in series, so it is the compliance 1/mu that
averages. A fluid node (vs = 0, mu = 0) has infinite compliance -- it cannot resist shear -- so
any shear point that touches a fluid node gets mu = 0. That is exactly the fluid-solid boundary
condition: a fluid carries no shear traction, so the shear stress on the contact vanishes
(Graves 1996; Moczo et al. 2002).

Up to O149 the engine replaced mu = 0 by mu = infinity before averaging (zero compliance), which
made the contact point STIFFER than the rock: between one rock node (mu) and one water node it
gave 2 mu instead of 0.

G1 (fast) reads the coefficients the engine actually uses, at the contact.
G1b (fast) shows that a model WITHOUT fluid cells gets exactly the plain harmonic mean (the fix
    does not touch the arithmetic of a pure-solid model).
G2 (slow) measures the P-wave reflection coefficient of a water/rock interface and compares it
    with the analytic fluid-solid formula, at normal and oblique incidence.
"""
import numpy as np
import pytest

MD = pytest.importorskip("GeoHawk.simulations.elastic_iso.forward",
                         reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
import GeoHawk.simulations.elastic_iso.forward as EL                      # noqa: E402
from GeoHawk.simulations.elastic_iso.forward_utils import build_elastic_cpml_workspace  # noqa: E402
from GeoHawk.simulations.devito_utils import material_at_stagger  # noqa: E402


def _shear_coefficients(vp, vs, rho, dx=1.0):
    """The txz shear modulus (Pa) the engine builds for a node model, on an x-z grid (ny = 1),
    with no absorbing layer so that the array index equals the model index."""
    shape = vp.shape
    mats = EL.MaterialGrid(vp=vp, vs=vs, rho=rho, spacing=(dx,) * 3)
    grid = EL.Grid(shape=shape, spacing=(dx,) * 3, nt=4, dt=1e-5 * dx)
    eng = EL.ElasticDevito(grid=grid, materials=mats, space_order=4, dtype='float64')
    ws = build_elastic_cpml_workspace(dict(eng._dFD), eng.grid, eng.materials, np.float64)
    return np.asarray(ws['mu_st']['txz'].data, dtype=np.float64).reshape(shape[0], shape[2])


# Water over rock, SI units. The rock satisfies vp^2 >= 2 vs^2 (lambda >= 0).
WATER = dict(vp=1500.0, vs=0.0, rho=1000.0)
ROCK = dict(vp=3000.0, vs=1500.0, rho=2000.0)
MU_ROCK = ROCK['rho'] * ROCK['vs'] ** 2                     # 4.5e9 Pa


def _water_over_rock(nx=8, nz=10, k_top_rock=5):
    """Node model: rows k < k_top_rock are water, rows k >= k_top_rock are rock."""
    rock = (np.arange(nz) >= k_top_rock)[None, None, :] * np.ones((nx, 1, nz), dtype=bool)
    pick = lambda key: np.where(rock, ROCK[key], WATER[key]).astype(np.float64)
    return pick('vp'), pick('vs'), pick('rho'), rock[:, 0, :]


def test_g1_every_shear_point_touching_water_has_zero_shear_modulus():
    """G1. txz at (i+1/2, k+1/2) averages the nodes (i, i+1) x (k, k+1). With water in rows
    k <= 4 and rock in rows k >= 5:
      row k = 4 (the contact, two water + two rock nodes)  -> 0      (before O149: 2 mu)
      rows k <= 3 (water only)                             -> 0
      rows k >= 5 (rock only)                              -> mu exactly
    The last row and column keep their node value (they have no outer neighbour; that is the
    grid's outer wall, inside the absorbing layer in a real run)."""
    vp, vs, rho, rock = _water_over_rock()
    got = _shear_coefficients(vp, vs, rho)
    mu_node = np.where(rock, MU_ROCK, 0.0)
    contact = 4
    assert np.all(got[:, contact] == 0.0), (
        f"the shear modulus on the water/rock contact row is {np.unique(got[:, contact])} Pa, "
        f"not 0. A fluid cannot carry shear traction; a value of 2*mu = {2 * MU_ROCK:.3e} Pa "
        f"means a fluid node was counted as infinitely STIFF (zero compliance) instead of "
        f"infinitely compliant -- the pre-O149 averaging.")
    assert np.all(got[:, :contact] == 0.0), "a shear point inside the water is not zero"
    assert np.all(got[:-1, contact + 1:] == MU_ROCK), "a shear point inside the rock is not mu"
    # the outer wall (last index along x) keeps the node value of its own row
    assert np.array_equal(got[-1, :], mu_node[-1, :] * (np.arange(got.shape[1]) > contact))
    # nothing else anywhere: only the two physical values occur
    assert set(np.unique(got)) <= {0.0, MU_ROCK}, f"unexpected values {np.unique(got)}"


def test_g1_one_axis_rock_water_water_rock():
    """G1, the four-node line of the DOCS_UTILS finding: node mu [c, 0, 0, c] along z gives
    shear points [0, 0, 0, c] (before O149: [2c, 0, 2c, c]). A 1-D z column (nx = 1)."""
    vs = np.array([ROCK['vs'], 0.0, 0.0, ROCK['vs']])[None, None, :]
    pick = lambda key: np.where(vs > 0, ROCK[key], WATER[key]).astype(np.float64)
    shape = (1, 1, 4)
    mats = EL.MaterialGrid(vp=pick('vp'), vs=vs.astype(np.float64), rho=pick('rho'),
                           spacing=(1.0,) * 3)
    grid = EL.Grid(shape=shape, spacing=(1.0,) * 3, nt=4, dt=1e-5)
    eng = EL.ElasticDevito(grid=grid, materials=mats, space_order=4, dtype='float64')
    ws = build_elastic_cpml_workspace(dict(eng._dFD), eng.grid, eng.materials, np.float64)
    got = np.asarray(ws['mu_st']['txz'].data, dtype=np.float64).reshape(-1)
    assert np.array_equal(got, [0.0, 0.0, 0.0, MU_ROCK]), (
        f"[c, 0, 0, c] averaged to {got / MU_ROCK} * c; expected [0, 0, 0, 1] * c")


def test_g1b_a_model_without_fluid_gets_exactly_the_plain_harmonic_mean():
    """G1b. For a model with no fluid cell the fix must not change a single bit: the engine's
    shear coefficient equals 1 / mean(1/mu) computed by the shared averaging helper, compared
    with np.array_equal (no tolerance). A random, strongly heterogeneous rock model so every
    shear point averages four different values."""
    rng = np.random.default_rng(149)
    shape = (9, 1, 7)
    vs = rng.uniform(800.0, 2000.0, shape)
    vp = vs * rng.uniform(1.6, 2.2, shape)
    rho = rng.uniform(1800.0, 2900.0, shape)
    got = _shear_coefficients(vp, vs, rho)
    mu = (rho * vs ** 2).reshape(shape[0], shape[2])
    expected = material_at_stagger(mu, (0.5, 0.5), 'harmonic')
    assert np.array_equal(got, expected), (
        f"pure-rock shear coefficients changed: max |diff| = {np.max(np.abs(got - expected)):.3e}"
        f" Pa. With no fluid cell the averaging must be the plain harmonic mean, bit for bit.")


# ---------------------------------------------------------------------------------------------
# G2 -- the P-wave reflection coefficient of a water/rock interface, against the exact formula
# ---------------------------------------------------------------------------------------------
def _analytic_fluid_solid_R(theta, fluid=WATER, solid=ROCK):
    """Exact plane-wave PRESSURE reflection coefficient for a P wave in a fluid hitting a solid
    half-space (Brekhovskikh 1980, sec. 4; Ewing, Jardetzky & Press 1957), below the critical
    angle. Snell's law fixes the horizontal slowness s = sin(theta)/vp_fluid shared by every wave;
    the transmitted P and S angles follow from it. The solid acts on the fluid like an
    'effective impedance' that mixes its P and S impedances:

        Z1   = rho1 vp1 / cos(theta)                  (fluid, incident P)
        Zp   = rho2 vp2 / cos(theta_p),  Zs = rho2 vs2 / cos(theta_s)
        Zeff = Zp cos^2(2 theta_s) + Zs sin^2(2 theta_s)
        R    = (Zeff - Z1) / (Zeff + Z1)

    At normal incidence this is the familiar (rho2 vp2 - rho1 vp1)/(rho2 vp2 + rho1 vp1)."""
    s = np.sin(theta) / fluid['vp']
    th_p, th_s = np.arcsin(s * solid['vp']), np.arcsin(s * solid['vs'])
    z1 = fluid['rho'] * fluid['vp'] / np.cos(theta)
    zp = solid['rho'] * solid['vp'] / np.cos(th_p)
    zs = solid['rho'] * solid['vs'] / np.cos(th_s)
    zeff = zp * np.cos(2 * th_s) ** 2 + zs * np.sin(2 * th_s) ** 2
    return (zeff - z1) / (zeff + z1)


#: G2 experiment (SI units). A 2-D x-z section, water above z_i, rock below.
G2_DX, G2_F0 = 2.0, 25.0                  # 30 grid points per wavelength in water at 25 Hz
G2_LX, G2_LZ = 1800.0, 440.0
G2_ZS, G2_ZR = 60.0, 160.0                # depth of the source line and of the receiver
G2_Z_LAST_WATER = 260.0                   # depth of the last water node; interface half a cell below
G2_TOL = 1e-3


def _g2_reflection(theta_deg):
    """Measure R for a plane P wave hitting the water/rock interface at theta_deg.

    HOW A PLANE WAVE IS MADE. A horizontal line of explosive sources in the water, each fired
    with the delay (x - x_a) sin(theta)/vp_water, sends a plane wave down at angle theta (Huygens).
    Its two ends are tapered so the line edges radiate little. The line must be LONG: a beam
    of width W carries a spread of angles ~ wavelength / W, and R depends on the angle, so a short
    line measures an angle-averaged R. MEASURED (O149, dx 2 m, 15 deg): an 800 m line read an
    error of -1.1e-3 that did not shrink at dx 1 m (-1.3e-3); the 1600 m line used here reads
    +3.2e-4.

    HOW R IS READ WITHOUT ANY GEOMETRY CORRECTION. Two runs: the water/rock model, and the same
    model filled with water. Their difference at the receiver is the reflected wave alone (every
    wave that never touched the interface cancels exactly). A plane wave reflected at depth z_i
    and recorded at depth z_r is R times the incident wave recorded, in the all-water run, at the
    mirror point 2 z_i - z_r: same path length, same direction mirrored, so spreading, numerical
    dispersion and the source pulse all cancel in the ratio. R is the least-squares factor that
    maps the mirror trace onto the reflected trace in a window around the arrival. The receiver
    records txx; in water txx = -pressure, so this is the pressure reflection coefficient.

    THE INTERFACE SITS HALF A CELL BELOW THE LAST WATER NODE, which is where the staggered grid
    puts it (the density for the vertical velocity and the shear stress txz there average one
    water and one rock node)."""
    theta = np.deg2rad(theta_deg)
    dx = G2_DX
    nx, nz = int(round(G2_LX / dx)) + 1, int(round(G2_LZ / dx)) + 1
    z_i = (int(round(G2_Z_LAST_WATER / dx)) + 0.5) * dx
    z = np.arange(nz) * dx
    rock = (z[None, None, :] > z_i) * np.ones((nx, 1, nz), dtype=bool)

    def model(two_layer):
        r = rock if two_layer else np.zeros_like(rock)
        pick = lambda key: np.where(r, ROCK[key], WATER[key]).astype(np.float64)
        return EL.MaterialGrid(vp=pick('vp'), vs=pick('vs'), rho=pick('rho'),
                               spacing=(dx,) * 3, origin=(0.0,) * 3)

    dt = 0.30 * dx / (ROCK['vp'] * np.sqrt(2.0))
    nt = int(round(0.42 / dt))
    t = np.arange(nt) * dt
    t0 = 1.5 / G2_F0
    # the source line, from x_a to x_b, one source per node, cosine tapers on its outer quarters
    x_a, x_b = 100.0, 1700.0
    xs = np.arange(int(round(x_a / dx)), int(round(x_b / dx)) + 1) * dx
    u = (xs - x_a) / (x_b - x_a)
    taper = np.ones_like(u)
    edge = 0.25
    taper[u < edge] = 0.5 * (1 - np.cos(np.pi * u[u < edge] / edge))
    taper[u > 1 - edge] = 0.5 * (1 - np.cos(np.pi * (1 - u[u > 1 - edge]) / edge))
    delay = (xs - x_a) * np.sin(theta) / WATER['vp']
    arg = (np.pi * G2_F0 * (t[:, None] - t0 - delay[None, :])) ** 2
    wav = 1e6 * (1 - 2 * arg) * np.exp(-arg) * taper[None, :]          # Ricker pulses
    src_locs = np.stack([xs, 0 * xs, 0 * xs + G2_ZS], axis=1)
    # the receiver sits where the ray from the centre of the line comes back up
    x_rec = round((0.5 * (x_a + x_b) + (2 * z_i - G2_ZR - G2_ZS) * np.tan(theta)) / dx) * dx
    z_mirror = 2 * z_i - G2_ZR
    recs = [[x_rec, 0.0, G2_ZR], [x_rec, 0.0, z_mirror]]
    Acq = EL.AcquisitionPhysicalSpace

    def run(two_layer):
        grid = EL.Grid(shape=(nx, 1, nz), spacing=(dx,) * 3, origin=(0.0,) * 3, nt=nt, dt=dt)
        eng = EL.ElasticDevito(grid=grid, materials=model(two_layer), space_order=4,
                               dtype='float64',
                               pml=EL.PMLParams(width=int(round(60.0 / dx)),
                                                faces=('x-', 'x+', 'z-', 'z+'),
                                                R_0=1e-5, power=3.0))
        src = Acq(locations=src_locs, waveforms={'p': wav}, dt=dt, nt=nt)
        rec = Acq(locations=recs, waveforms={'txx': np.zeros((nt, 2))}, dt=dt, nt=nt)
        out = eng.fwd(sparse_injections=[src], sparse_extractions=[rec])
        return np.asarray(out.sparse_extractions[0].waveforms['txx'], dtype=np.float64)

    two, water = run(True), run(False)
    reflected, mirror = two[:, 0] - water[:, 0], water[:, 1]
    i_peak = int(np.argmax(np.abs(mirror)))
    half = int(round(1.5 / G2_F0 / dt))
    w = slice(max(i_peak - half, 0), i_peak + half)
    assert np.linalg.norm(mirror[w]) > 0, "the mirror window is empty: geometry or timing wrong"
    return float(np.dot(reflected[w], mirror[w]) / np.dot(mirror[w], mirror[w]))


@pytest.mark.slow  # four 2-D runs of 0.27 M cells x 3000 steps: minutes, not seconds
@pytest.mark.parametrize("theta_deg", [0.0, 15.0])
def test_g2_water_rock_reflection_matches_the_exact_fluid_solid_formula(theta_deg):
    """G2. |R_measured - R_exact| <= 1e-3 at normal incidence and at 15 degrees (the critical
    angle for this pair is 30 degrees).

    What this gate can and cannot see. At normal incidence there is no motion along the
    interface, so the shear stress there is never excited and the old and new averaging give the
    same reflection: the 0-degree case checks the experiment and the formula. At 15 degrees the
    old averaging (a contact point 2 mu instead of 0) acts like a sliver of rock half a cell thick
    glued to the water; MEASURED (O149, 800 m line), it moves R by only ~5e-4 at dx = 2 m and
    ~1.3e-4 at dx = 1 m. So this gate certifies that the engine gets the physics right; the gate that tells
    the old averaging from the new one is G1."""
    R_meas = _g2_reflection(theta_deg)
    R_exact = _analytic_fluid_solid_R(np.deg2rad(theta_deg))
    print(f"\nG2 theta={theta_deg:4.1f} deg: R exact {R_exact:.6f}, measured {R_meas:.6f}, "
          f"error {R_meas - R_exact:+.3e}")
    assert abs(R_meas - R_exact) <= G2_TOL, (
        f"water/rock P reflection at {theta_deg} deg: measured {R_meas:.6f}, exact "
        f"{R_exact:.6f}, error {R_meas - R_exact:+.3e} > {G2_TOL:.0e}")


def test_g2_analytic_formula_limits():
    """The analytic arbiter itself: normal incidence gives the impedance formula, and a fluid
    'solid' (vs = 0) gives the fluid-fluid (Rayleigh) formula at an oblique angle."""
    z1, z2 = WATER['rho'] * WATER['vp'], ROCK['rho'] * ROCK['vp']
    assert abs(_analytic_fluid_solid_R(0.0) - (z2 - z1) / (z2 + z1)) < 1e-15
    th = np.deg2rad(20.0)
    fluid2 = dict(vp=2000.0, vs=0.0, rho=1500.0)
    th2 = np.arcsin(np.sin(th) * fluid2['vp'] / WATER['vp'])
    a, b = fluid2['rho'] * fluid2['vp'] / np.cos(th2), WATER['rho'] * WATER['vp'] / np.cos(th)
    assert abs(_analytic_fluid_solid_R(th, solid=fluid2) - (a - b) / (a + b)) < 1e-14
