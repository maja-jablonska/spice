"""Irradiation speed-ups and the band-edge fix.

* Only faces that can see the other body enter the coupling (``_can_see``):
  never misses a contributing face; same result and gradients as the full
  problem (which is what the solver does under ``jit``, where it cannot count).
* Circular RocheModel pairs are heated once per light curve.
* Horizontal redistribution no longer depends on rounding at band edges.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.models import IcosphereModel, RocheModel
from spice.models.binary import (Binary, _heating_is_epoch_invariant, add_orbit, evaluate_orbit,
                                 evaluate_orbit_at_times, evaluate_orbit_at_times_stacked)
from spice.models.irradiation import (IrradiationSettings, _can_see, _mesh_surface, coupling_matrix,
                                      mesh_radiosities, redistribute_absorbed, run_heating,
                                      solve_mutual_radiosity, visible_face_counts)
from spice.models.mesh_generation import icosphere
from spice.models.spots import add_spot

DAY = 1.0 / 365.25
LD = ("logarithmic", (0.45, 0.2))


def _orbit(b1, b2, P, ecc=0.0, incl=80.0):
    return add_orbit(Binary.from_bodies(b1, b2), P=P, ecc=ecc, T=0.0, i=np.deg2rad(incl), omega=np.deg2rad(50.0),
                     Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0, orbit_resolution_points=2000)


def _roche(n=320, r2=0.9, P=0.55, ecc=0.0):
    p = P * DAY
    b1 = RocheModel.construct(n, 1.6, 2.0, 1.0, [10000.0], ["teff"], period=p, gravity_darkening=1.0)
    b2 = RocheModel.construct(n, r2, 1.0, 2.0, [5000.0], ["teff"], period=p)
    return _orbit(b1, b2, p, ecc)


def _spheres(n=320, r1=1.6, r2=0.9, P=1.0):
    b1 = IcosphereModel.construct(n, r1, 2.0, [10000.0], ["teff"])
    b2 = IcosphereModel.construct(n, r2, 1.0, [5000.0], ["teff"])
    return _orbit(b1, b2, P * DAY)


@pytest.fixture(scope="module")
def roche():
    return _roche()


@pytest.fixture(scope="module")
def roche_epoch(roche):
    return evaluate_orbit(roche, 0.3 * roche.P)


# ---------------------------------------------------------------------------
# Band edges
# ---------------------------------------------------------------------------

def test_band_assignment_does_not_depend_on_rounding():
    """Faces exactly on the equator (an edge for even n_bands) stay in one band
    whatever the orientation, so the result does not change when the whole
    configuration is rotated."""
    _, _, _, centers = icosphere(320)
    pts = np.asarray(centers)
    assert np.sum(np.abs(pts[:, 2]) < 1e-12) > 0                     # faces on the equator
    rng = np.random.default_rng(3)
    absorbed = jnp.asarray(rng.uniform(0.0, 1.0, len(pts)))
    areas = jnp.ones(len(pts))
    ref = redistribute_absorbed(absorbed, areas, jnp.asarray(pts), jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]),
                                0.0, 1.0, 32)
    for seed in range(6):
        q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        out = redistribute_absorbed(absorbed, areas, jnp.asarray(pts @ q.T), jnp.zeros(3),
                                    jnp.asarray(q @ np.array([0.0, 0.0, 1.0])), 0.0, 1.0, 32)
        np.testing.assert_allclose(out, ref, rtol=1e-12)


def test_horizontal_redistribution_is_the_same_at_every_phase(roche):
    kw = dict(teff_index1=0, teff_index2=0, albedo2=0.4, redistribution1=(0.0, 0.5), redistribution2=(0.0, 0.5))
    temps = [np.asarray(run_heating(*evaluate_orbit(roche, ph * roche.P), **kw)[1].parameters[:, 0])
             for ph in (0.0, 0.11, 0.25, 0.37, 0.5)]
    assert float(np.max(np.ptp(temps, axis=0))) < 1e-2                # was up to 266 K


# ---------------------------------------------------------------------------
# Restricting the coupling to faces that can see each other
# ---------------------------------------------------------------------------

def _pairs(name):
    if name == "spheres":
        b = _spheres()
    elif name == "small companion":
        b = _spheres(r1=3.0, r2=0.3, P=1.5)
    elif name == "lobe-filling":
        from spice.models.roche import critical_requiv, semi_major_axis
        a = float(semi_major_axis(0.55 * DAY, 2.0, 1.0))
        b = _roche(r2=0.999 * float(critical_requiv(2.0, 1.0, a, 320)))
    else:
        b = _roche(P=0.9, ecc=0.25)
    return evaluate_orbit(b, 0.0)


@pytest.mark.parametrize("name", ["spheres", "small companion", "lobe-filling", "eccentric periastron"])
def test_no_contributing_face_is_left_out(name):
    b1, b2 = _pairs(name)
    s1, s2 = _mesh_surface(b1), _mesh_surface(b2)
    k12 = np.asarray(coupling_matrix(s1.points, s1.normals, s2.points, s2.normals, s2.areas, *LD))
    needed1, needed2 = (k12 > 0).any(1), (k12 > 0).any(0)
    see1, see2 = np.asarray(_can_see(s1, s2)), np.asarray(_can_see(s2, s1))
    assert not np.any(needed1 & ~see1) and not np.any(needed2 & ~see2)
    # and the selection is tight: about half of each body, a quarter of the pairs
    assert see1.mean() * see2.mean() < 0.35
    assert see1.sum() - needed1.sum() <= 0.06 * len(see1)


def _solve(s1, s2, f1, f2, **kw):
    return solve_mutual_radiosity(s1, s2, f1, f2, 0.0, kw.pop("albedo2", 0.4), LD, LD, **kw)


@pytest.mark.parametrize("options", [
    dict(),
    dict(precompute=False),
    dict(reflection="horvat", redistribution1=(0.2, 0.3), redistribution2=(0.5, 0.2)),
    dict(occluder=True),
], ids=["dense", "matrix-free", "horvat+redistribution", "occluder"])
def test_restricted_solve_equals_the_full_one(roche_epoch, options):
    b1, b2 = roche_epoch
    s1, s2 = _mesh_surface(b1), _mesh_surface(b2)
    f1, f2 = mesh_radiosities(b1, 0), mesh_radiosities(b2, 0)
    kw = dict(options)
    if kw.pop("occluder", False):
        mid = 0.5 * (jnp.asarray(b1.center) + jnp.asarray(b2.center))
        kw.update(occluder_centers=mid[None, :] + jnp.array([[0.0, 0.0, 0.4]]), occluder_radii=jnp.array([0.5]))
    restricted = _solve(s1, s2, f1, f2, **kw)                         # counts the faces
    full = jax.jit(lambda s1, s2, f1, f2: _solve(s1, s2, f1, f2, **kw))(tuple(s1), tuple(s2), f1, f2)  # traced: all
    for r, f in zip(restricted, full):
        np.testing.assert_allclose(r, f, rtol=1e-13)
    assert float(jnp.max(restricted[1] / f2)) > 1.5                    # strongly heated


def test_restricted_gradients_equal_the_full_ones(roche_epoch):
    b1, b2 = roche_epoch
    s1, s2 = _mesh_surface(b1), _mesh_surface(b2)
    f1, f2 = mesh_radiosities(b1, 0), mesh_radiosities(b2, 0)
    counts = visible_face_counts(s1, s2)

    def heat(albedo2, c0, points1, n_visible):
        s = s1._replace(points=points1)
        ld = ("logarithmic", (c0, 0.2))
        j = solve_mutual_radiosity(s, s2, f1, f2, 0.0, albedo2, ld, ld, n_visible=n_visible)[1]
        return jnp.sum(j ** 0.25)

    g_restricted = jax.grad(heat, argnums=(0, 1, 2))(0.4, 0.45, s1.points, counts)
    g_full = jax.grad(heat, argnums=(0, 1, 2))(0.4, 0.45, s1.points, (len(f1), len(f2)))
    for a, b in zip(g_restricted, g_full):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12 * float(jnp.max(jnp.abs(b))))


def test_too_small_n_visible_raises_or_gives_nan(roche_epoch):
    b1, b2 = roche_epoch
    s1, s2 = _mesh_surface(b1), _mesh_surface(b2)
    f1, f2 = mesh_radiosities(b1, 0), mesh_radiosities(b2, 0)
    c1, c2 = visible_face_counts(s1, s2)
    with pytest.raises(ValueError, match="n_visible"):
        _solve(s1, s2, f1, f2, n_visible=(c1 - 1, c2))
    traced = jax.jit(lambda f1: _solve(s1, s2, f1, f2, n_visible=(c1, c2 - 1)))(f1)
    assert bool(jnp.all(jnp.isnan(traced[0])))
    exact = _solve(s1, s2, f1, f2, n_visible=(c1, c2))                 # exact counts are enough
    assert bool(jnp.all(jnp.isfinite(exact[0])))


def test_eccentric_light_curve_uses_one_bound_for_all_epochs():
    """The stacked path bounds n_visible by the largest count over the epochs."""
    binary = _roche(P=0.9, ecc=0.25)
    settings = IrradiationSettings(teff_index1=0, teff_index2=0, albedo2=0.4)
    times = np.array([0.0, 0.25, 0.5, 0.75]) * binary.P
    stacked1, stacked2 = evaluate_orbit_at_times_stacked(binary, times, irradiation=settings)
    for k, t in enumerate(times):
        h1, h2 = run_heating(*evaluate_orbit(binary, t), settings)
        np.testing.assert_allclose(stacked1.parameters[k], h1.parameters, rtol=1e-12)
        np.testing.assert_allclose(stacked2.parameters[k], h2.parameters, rtol=1e-12)


# ---------------------------------------------------------------------------
# Heating once per light curve
# ---------------------------------------------------------------------------

def test_which_binaries_are_heated_once(roche):
    assert _heating_is_epoch_invariant(roche)
    assert not _heating_is_epoch_invariant(_roche(P=0.9, ecc=0.25))
    assert not _heating_is_epoch_invariant(_spheres())
    mixed = roche._replace(body2=IcosphereModel.construct(320, 0.9, 1.0, [5000.0], ["teff"]))
    assert not _heating_is_epoch_invariant(mixed)


@pytest.mark.parametrize("settings", [
    IrradiationSettings(teff_index1=0, teff_index2=0, albedo2=0.4, ld_law1=LD[0], ld_coeffs1=LD[1]),
    IrradiationSettings(teff_index1=0, teff_index2=0, albedo2=0.4, reflection="horvat",
                        redistribution1=(0.2, 0.3), redistribution2=(0.1, 0.5)),
], ids=["wilson", "horvat+redistribution"])
def test_circular_roche_heated_once_equals_every_epoch(settings):
    binary = _roche()
    binary = binary._replace(body1=add_spot(binary.body1, np.deg2rad(60.0), 0.3, 25.0, -2000.0, 0))
    times = np.array([0.0, 0.13, 0.4, 0.77]) * binary.P
    many1, many2 = evaluate_orbit_at_times(binary, times, irradiation=settings)
    stacked1, stacked2 = evaluate_orbit_at_times_stacked(binary, times, irradiation=settings)
    for k, t in enumerate(times):
        b1, b2 = evaluate_orbit(binary, t)
        h1, h2 = run_heating(b1, b2, settings)
        for got1, got2 in ((many1[k], many2[k]),
                           jax.tree_util.tree_map(lambda x: x[k], (stacked1, stacked2))):
            # equal up to the orbit-interpolation rounding between phases (~1 mK on
            # ~1000 K of heating; the per-epoch heating itself varies that much)
            np.testing.assert_allclose(got1.parameters, h1.parameters, rtol=0, atol=5e-3)
            np.testing.assert_allclose(got2.parameters, h2.parameters, rtol=0, atol=5e-3)
            # everything else is the epoch's own
            np.testing.assert_array_equal(got1.centers, b1.centers)
            np.testing.assert_array_equal(got2.occluded_areas, b2.occluded_areas)
        assert float(jnp.max(h2.parameters[:, 0] - b2.parameters[:, 0])) > 300.0


def test_heated_once_light_curve_is_differentiable():
    binary = _roche()
    times = np.array([0.1, 0.35]) * binary.P

    def mean_teff(albedo2):
        s = IrradiationSettings(teff_index1=0, teff_index2=0, albedo2=albedo2)
        _, b2 = evaluate_orbit_at_times_stacked(binary, times, irradiation=s)
        return jnp.mean(b2.parameters[..., 0])

    h = 1e-4
    fd = (mean_teff(0.4 + h) - mean_teff(0.4 - h)) / (2 * h)
    assert float(jax.grad(mean_teff)(0.4)) == pytest.approx(float(fd), rel=1e-6)
