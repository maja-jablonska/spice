"""Roche (tidally and rotationally distorted) meshes: RocheModel."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.models import IcosphereModel, RocheModel
from spice.models.binary import Binary, add_orbit, evaluate_orbit
from spice.models.irradiation import mesh_normals, mutual_irradiation
from spice.models.mesh_transform import add_rotation, evaluate_rotation
from spice.models.roche import (
    critical_requiv, eggleton_roche_lobe_radius, lagrange_l1, reshape_roche, roche_eccentric_shape,
    roche_gradient, roche_potential, semi_major_axis,
)
from spice.spectrum import Blackbody, simulate_observed_flux

DAY = 1.0 / 365.25
SEP = 5.0


def _star(requiv=1.6, mass=2.0, companion=1.0, n=1280, **kw):
    kw.setdefault("separation", SEP)
    return RocheModel.construct(n, requiv, mass, companion, [8000.0, 4.0], ["teff", "logg"], **kw)


def _volume(m):
    t = np.asarray(m.mesh_elements) - np.asarray(m.center)
    return abs(np.sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])))) / 6.0


@pytest.fixture(scope="module")
def star():
    return _star()


def test_gradient_matches_finite_differences_of_potential():
    p = jnp.array([[0.3, -0.2, 0.1], [-0.4, 0.05, -0.3]])
    g = jax.vmap(jax.grad(lambda x: roche_potential(x, 0.4, 1.3)))(p)
    np.testing.assert_allclose(roche_gradient(p, 0.4, 1.3), g, rtol=1e-10)


@pytest.mark.parametrize("q", [0.1, 0.5, 1.0, 3.0])
def test_critical_radius_matches_eggleton(q):
    assert float(critical_requiv(q, n_vertices=5120)) == pytest.approx(
        float(eggleton_roche_lobe_radius(q)), rel=0.012)


def test_l1_equal_masses_is_midway():
    assert float(lagrange_l1(1.0)) == pytest.approx(0.5, abs=1e-12)


def test_meshed_volume_is_requiv(star):
    assert _volume(star) == pytest.approx(4.0 / 3.0 * np.pi * 1.6 ** 3, rel=1e-9)


def test_surface_is_an_equipotential(star):
    d = np.asarray(star.d_vertices)
    d = d[np.linalg.norm(d, axis=1) > 0] / SEP
    pot = np.asarray(roche_potential(d, star.mass_ratio, star.syncpar))
    np.testing.assert_allclose(pot, float(star.potential), rtol=1e-10)


def test_tidal_bulge_points_at_companion(star):
    r = np.linalg.norm(np.asarray(star.d_vertices), axis=1)
    tip = np.asarray(star.d_vertices)[np.argmax(r)]
    assert tip[0] / np.linalg.norm(tip) > 0.999          # longest toward +x (the companion)
    # Rotational flattening: polar radius is the smallest.
    pole = np.asarray(star.d_vertices)[np.argmax(np.asarray(star.d_vertices)[:, 2])]
    assert np.linalg.norm(pole) == pytest.approx(r[r > 0].min(), rel=2e-3)


def test_small_star_is_a_sphere():
    m = _star(requiv=0.05, mass=1.0, companion=1.0, n=5120, separation=200.0)
    ic = IcosphereModel.construct(5120, 0.05, 1.0, [8000.0, 4.0], ["teff", "logg"])
    assert float(jnp.mean(m.log_gs)) == pytest.approx(float(jnp.mean(ic.log_gs)), abs=2e-3)
    assert float(jnp.ptp(m.parameters[:, 0])) < 1e-3
    assert float(jnp.sum(m.visible_cast_areas)) == pytest.approx(float(jnp.sum(ic.visible_cast_areas)), rel=2e-3)


def test_gravity_darkening_conserves_luminosity_and_cools_the_neck(star):
    teff = np.asarray(star.parameters[:, 0])
    area = np.asarray(star.areas)
    assert np.sum(area * teff ** 4) == pytest.approx(8000.0 ** 4 * np.sum(area), rel=1e-10)
    c = np.asarray(star.d_centers)
    assert teff[np.argmax(c[:, 2])] > 8000.0 > teff[np.argmax(c[:, 0])]   # hot pole, cool L1 side
    np.testing.assert_allclose(star.parameters[:, 1], star.log_gs)        # log g column filled


def test_no_gravity_darkening_keeps_teff_uniform():
    m = _star(gravity_darkening=None)
    assert float(jnp.ptp(m.parameters[:, 0])) == 0.0


def test_overflow_raises_and_lobe_filling_is_accepted():
    with pytest.raises(ValueError, match="overflows the Roche lobe"):
        _star(requiv=2.6, mass=1.0, companion=1.0)
    rc = float(critical_requiv(0.3, separation=SEP, n_vertices=1280))
    m = _star(requiv=rc, mass=1.0, companion=0.3)
    assert np.all(np.isfinite(np.asarray(m.d_vertices)))
    assert float(jnp.max(m.d_vertices[:, 0])) == pytest.approx(float(lagrange_l1(0.3)) * SEP, rel=1e-6)


def test_requiv_gradient_matches_finite_differences():
    def area(r):
        return jnp.sum(RocheModel.construct(320, r, 2.0, 1.0, [8000.0], ["teff"], separation=SEP).visible_cast_areas)
    fd = (area(1.6 + 1e-5) - area(1.6 - 1e-5)) / 2e-5
    assert float(jax.grad(area)(1.6)) == pytest.approx(float(fd), rel=1e-6)


@pytest.mark.parametrize("which", ["companion_mass", "syncpar"])
def test_mass_ratio_and_syncpar_gradients_match_finite_differences(which):
    def f(x):
        kw = {"companion_mass": 1.0, "syncpar": 1.0, which: x}
        m = RocheModel.construct(320, 1.6, 2.0, kw["companion_mass"], [8000.0, 4.0], ["teff", "logg"],
                                 separation=SEP, syncpar=kw["syncpar"])
        # shape, gravity darkening and log g all enter
        return jnp.sum(m.visible_cast_areas * m.parameters[:, 0] ** 4) / 1e16 + jnp.mean(m.log_gs)
    fd = (f(1.0 + 1e-5) - f(1.0 - 1e-5)) / 2e-5
    assert float(jax.grad(f)(1.0)) == pytest.approx(float(fd), rel=1e-6)


def test_period_and_separation_agree():
    p = 0.8 * DAY
    a = float(semi_major_axis(p, 2.0, 1.0))
    m1 = _star(separation=None, period=p)
    assert float(m1.separation) == pytest.approx(a, rel=1e-12)
    with pytest.raises(ValueError, match="exactly one"):
        RocheModel.construct(320, 1.0, 1.0, 1.0, [8000.0], ["teff"])


def test_rotation_is_fixed_by_syncpar(star):
    with pytest.raises(ValueError, match="syncpar"):
        add_rotation(star, 10.0)
    with pytest.raises(ValueError, match="syncpar"):
        evaluate_rotation(star, 100.0)


@pytest.fixture(scope="module")
def roche_binary():
    p = 1.0 * DAY
    b1 = RocheModel.construct(1280, 2.2, 2.0, 1.0, [8000.0], ["teff"], period=p)
    b2 = RocheModel.construct(1280, 1.4, 1.0, 2.0, [5500.0], ["teff"], period=p)
    binary = Binary.from_bodies(b1, b2)
    return add_orbit(binary, P=p, ecc=0.0, T=0.0, i=np.deg2rad(75.0), omega=0.0, Omega=0.0,
                     mean_anomaly=0.0, reference_time=0.0, vgamma=0.0, orbit_resolution_points=2000)


@pytest.mark.parametrize("phase", [0.0, 0.13, 0.4, 0.77])
def test_bodies_turn_with_the_orbit(roche_binary, phase):
    b1, b2 = evaluate_orbit(roche_binary, phase * DAY)
    sep = np.array(b2.center - b1.center)
    sep /= np.linalg.norm(sep)
    for body, toward in ((b1, sep), (b2, -sep)):
        d = np.asarray(body.d_vertices)
        tip = d[np.argmax(np.linalg.norm(d, axis=1))]
        assert np.dot(tip / np.linalg.norm(tip), toward) > 0.999
        # Synchronous rotation: v = Omega_orb L_hat x r, L_hat the orbit normal.
        l_hat = np.asarray(body.body_frame)[:, 2]
        omega = float(body.roche_parameters[3])
        v = omega * 695700.0 * np.cross(l_hat, np.asarray(body.d_centers))
        np.testing.assert_allclose(np.asarray(body.rotation_velocities), v, atol=1e-9)
    # Synchronous: the orbital angular velocity equals the spin.
    v_rel = np.asarray(b2.orbital_velocity - b1.orbital_velocity)
    r_rel = np.asarray(b2.center - b1.center) * 695700.0
    assert np.linalg.norm(np.cross(r_rel, v_rel)) / np.dot(r_rel, r_rel) == pytest.approx(
        float(b1.roche_parameters[3]), rel=1e-3)


def test_ellipsoidal_variation(roche_binary):
    bb = Blackbody()
    wl = jnp.log10(jnp.array([5500.0]))

    def flux(phase):
        return sum(float(simulate_observed_flux(bb.intensity, m, wl, disable_doppler_shift=True)[0, 0])
                   for m in evaluate_orbit(roche_binary, phase * DAY))
    def sky_separation(phase):
        b1, b2 = evaluate_orbit(roche_binary, phase * DAY)
        d = np.asarray(b2.center - b1.center)
        return np.linalg.norm(d[:2])                     # LOS is -z
    # omega = 0: conjunctions (eclipses) at phases 0.25 / 0.75, quadratures at 0 / 0.5.
    assert sky_separation(0.0) == pytest.approx(sky_separation(0.5), rel=1e-5)
    assert sky_separation(0.0) > sky_separation(0.125) > sky_separation(0.25)
    # Quadratures show the long sides: equal and brighter than the out-of-eclipse phases between.
    assert flux(0.0) == pytest.approx(flux(0.5), rel=2e-3)
    assert flux(0.0) > 1.01 * flux(0.125)


def test_normals_mus_and_irradiation_use_the_true_surface(star):
    n = np.asarray(mesh_normals(star))
    assert np.allclose(n, np.asarray(star.normals))
    radial = np.asarray(star.d_centers) / np.linalg.norm(np.asarray(star.d_centers), axis=1, keepdims=True)
    assert np.max(np.arccos(np.clip(np.sum(n * radial, 1), -1, 1))) > np.deg2rad(3)   # really non-radial
    # the facet normal is the equipotential normal, -grad(Omega)
    g = -np.asarray(roche_gradient(np.asarray(star.d_centers) / SEP, star.mass_ratio, star.syncpar))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    assert np.median(np.sum(g * n, axis=1)) > 0.9999


def test_mutual_irradiation_on_roche_pair(roche_binary):
    b1, b2 = evaluate_orbit(roche_binary, 0.25 * DAY)
    h1, h2 = mutual_irradiation(b1, b2, 0, albedo1=0.5, albedo2=0.5)
    assert np.all(np.isfinite(np.asarray(h2.parameters[:, 0])))
    assert float(jnp.max(h2.parameters[:, 0] - b2.parameters[:, 0])) > 50.0


def test_add_orbit_checks_the_shape_was_built_for_this_orbit():
    p = 1.0 * DAY
    b1 = RocheModel.construct(320, 2.0, 2.0, 1.0, [8000.0], ["teff"], period=p)
    b2 = IcosphereModel.construct(320, 1.0, 1.0, [5500.0], ["teff"])
    kw = dict(T=0.0, i=1.0, omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
              orbit_resolution_points=100)
    binary = Binary.from_bodies(b1, b2)
    with pytest.raises(ValueError, match="separation"):
        add_orbit(binary, P=2 * p, ecc=0.0, **kw)
    with pytest.raises(ValueError, match="periastron"):
        add_orbit(binary, P=p, ecc=0.4, **kw)
    wrong_q = Binary.from_bodies(b1, IcosphereModel.construct(320, 1.0, 1.5, [5500.0], ["teff"]))
    with pytest.raises(ValueError, match="q ="):
        add_orbit(wrong_q, P=p, ecc=0.0, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        add_orbit(binary, P=p, ecc=0.0, **kw)


# ---------------------------------------------------------------------------
# Eccentric orbits
# ---------------------------------------------------------------------------

ECC = 0.3


@pytest.fixture(scope="module")
def eccentric_binary():
    p = 1.0 * DAY
    b1 = RocheModel.construct(1280, 1.5, 2.0, 1.0, [8000.0, 4.0], ["teff", "logg"], period=p)
    b2 = RocheModel.construct(1280, 1.0, 1.0, 2.0, [5500.0], ["teff"], period=p)
    return add_orbit(Binary.from_bodies(b1, b2), P=p, ecc=ECC, T=0.0, i=np.deg2rad(75.0), omega=0.0,
                     Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
                     orbit_resolution_points=4000)


def test_potential_scales_to_the_circular_one_at_any_separation():
    # Wilson's potential at separation d (units of a) is the circular potential in
    # units of d, divided by d, with F -> F d**1.5.
    p = jnp.array([[0.2, -0.1, 0.15], [-0.25, 0.05, -0.1]])
    q, F, d = 0.4, 1.3, 0.7
    np.testing.assert_allclose(roche_potential(p, q, F, d), roche_potential(p / d, q, F * d ** 1.5) / d, rtol=1e-12)
    g = jax.vmap(jax.grad(lambda x: roche_potential(x, q, F, d)))(p)
    np.testing.assert_allclose(roche_gradient(p, q, F, d), g, rtol=1e-10)
    assert float(lagrange_l1(q, F, d)) == pytest.approx(d * float(lagrange_l1(q, F * d ** 1.5)), rel=1e-10)


def test_eccentric_bodies_carry_no_table_and_track_the_separation(eccentric_binary):
    assert eccentric_binary.body1.roche_shape is not None
    for phase in (0.0, 0.5):                       # periastron at T = 0, apastron half a period later
        b1, b2 = evaluate_orbit(eccentric_binary, phase * DAY)
        dist = float(np.linalg.norm(np.asarray(b2.center - b1.center)))
        a = float(b1.separation)
        assert dist == pytest.approx(a * (1 - ECC if phase == 0.0 else 1 + ECC), rel=1e-3)
        for body in (b1, b2):
            assert body.roche_shape is None
            assert float(body.instantaneous_separation) == pytest.approx(dist, rel=1e-12)


@pytest.mark.parametrize("phase", [0.0, 0.21, 0.5, 0.83])
def test_eccentric_shape_matches_a_direct_solve(eccentric_binary, phase):
    """The interpolated shape is the circular-orbit RocheModel at the current separation with F d**1.5."""
    b1, _ = evaluate_orbit(eccentric_binary, phase * DAY)
    a, d = float(b1.separation), float(b1.roche_parameters[5])
    direct = RocheModel.construct(1280, 1.5, 2.0, 1.0, [8000.0, 4.0], ["teff", "logg"],
                                  separation=a * d, syncpar=d ** 1.5)
    body = np.asarray(b1.d_vertices) @ np.asarray(b1.body_frame)
    np.testing.assert_allclose(np.linalg.norm(body, axis=1), np.linalg.norm(np.asarray(direct.d_vertices), axis=1),
                               rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(np.asarray(b1.parameters), np.asarray(direct.parameters), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(b1.base_areas), np.asarray(direct.base_areas), rtol=1e-6)
    assert _volume(b1) == pytest.approx(4.0 / 3.0 * np.pi * 1.5 ** 3, rel=1e-7)


def test_eccentric_tides_are_strongest_at_periastron(eccentric_binary):
    def elongation(phase):
        b1, b2 = evaluate_orbit(eccentric_binary, phase * DAY)
        r = np.linalg.norm(np.asarray(b1.d_vertices), axis=1)
        r = r[r > 0]
        sep = np.asarray(b2.center - b1.center)
        tip = np.asarray(b1.d_vertices)[np.argmax(np.linalg.norm(np.asarray(b1.d_vertices), axis=1))]
        assert np.dot(tip, sep) / np.linalg.norm(tip) / np.linalg.norm(sep) > 0.999
        teff = np.asarray(b1.parameters[:, 0])
        area = np.asarray(b1.base_areas)
        assert np.sum(area * teff ** 4) / np.sum(area) == pytest.approx(8000.0 ** 4, rel=1e-10)
        return r.max() / r.min(), teff.max() - teff.min()
    (e_peri, dt_peri), (e_apo, dt_apo) = elongation(0.0), elongation(0.5)
    assert e_peri > e_apo > 1.0
    assert dt_peri > dt_apo


def test_eccentric_gradient_with_respect_to_eccentricity():
    star = _star(requiv=1.0, n=320)
    a = float(star.separation)

    def area_at_periastron(e):
        m = reshape_roche(roche_eccentric_shape(star, e, n_nodes=8), (1.0 - e) * a)
        return jnp.sum(m.base_areas)
    g = float(jax.grad(area_at_periastron)(0.2))
    h = 1e-5
    fd = (float(area_at_periastron(0.2 + h)) - float(area_at_periastron(0.2 - h))) / (2 * h)
    assert np.isfinite(g) and g == pytest.approx(fd, rel=1e-5)


def test_add_orbit_keeps_a_user_built_table_and_drops_it_on_a_circular_orbit():
    p = 1.0 * DAY
    b1 = RocheModel.construct(320, 1.2, 2.0, 1.0, [8000.0], ["teff"], period=p)
    b2 = IcosphereModel.construct(320, 1.0, 1.0, [5500.0], ["teff"])
    kw = dict(T=0.0, i=1.0, omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
              orbit_resolution_points=100)
    fine = roche_eccentric_shape(b1, 0.2, n_nodes=20)
    out = add_orbit(Binary.from_bodies(fine, b2), P=p, ecc=0.2, **kw)
    assert out.body1.roche_shape["coeffs_potential"].shape[0] == 20
    assert add_orbit(Binary.from_bodies(fine, b2), P=p, ecc=0.0, **kw).body1.roche_shape is None


def test_eccentric_binary_evaluates_at_many_times(eccentric_binary):
    from spice.models.binary import evaluate_orbit_at_times
    b1s, b2s = evaluate_orbit_at_times(eccentric_binary, np.array([0.0, 0.5]) * DAY)
    assert len(b1s) == 2 and b1s[0].roche_shape is None
    r_peri = np.linalg.norm(np.asarray(b1s[0].d_vertices), axis=1).max()
    r_apo = np.linalg.norm(np.asarray(b1s[1].d_vertices), axis=1).max()
    assert r_peri > r_apo


# ---------------------------------------------------------------------------
# Intrinsic Teff (base_teff), override_teff, run_darkening
# ---------------------------------------------------------------------------

def _scale(m):
    from spice.models.roche import _darkening_scale
    return np.asarray(_darkening_scale(m.log_gs, m.base_areas, m.roche_parameters[6]))


def test_teff_column_is_the_darkened_base_teff(star):
    np.testing.assert_array_equal(star.base_teff, 8000.0)
    np.testing.assert_allclose(star.parameters[:, 0], 8000.0 * _scale(star), rtol=1e-14)


def test_update_parameter_sets_the_intrinsic_teff(star):
    from spice.models.mesh_transform import update_parameter
    m = update_parameter(star, "teff", 7000.0, ["teff", "logg"])
    np.testing.assert_array_equal(m.base_teff, 7000.0)
    np.testing.assert_allclose(m.parameters[:, 0], star.parameters[:, 0] * 7.0 / 8.0, rtol=1e-14)
    np.testing.assert_array_equal(m.parameters[:, 1], star.parameters[:, 1])   # log g untouched
    # differentiable: d sum(A T^4) / d Teff = 4 Teff^3 sum(A)
    lum = jax.grad(lambda t: jnp.sum(star.base_areas * update_parameter(star, 0, t).parameters[:, 0] ** 4))
    assert float(lum(7000.0)) == pytest.approx(4 * 7000.0 ** 3 * float(jnp.sum(star.base_areas)), rel=1e-10)


def test_spots_on_an_eccentric_binary_survive_every_epoch(eccentric_binary):
    from spice.models.spots import add_spot
    spotted = eccentric_binary._replace(body1=add_spot(eccentric_binary.body1, np.deg2rad(60.0), 0.0, 20.0,
                                                       -1500.0, 0))
    ratio = np.asarray(spotted.body1.base_teff) / 8000.0
    assert ratio.min() < 0.9
    for phase in (0.0, 0.3, 0.5):
        plain, _ = evaluate_orbit(eccentric_binary, phase * DAY)
        spot, _ = evaluate_orbit(spotted, phase * DAY)
        np.testing.assert_allclose(spot.parameters[:, 0], plain.parameters[:, 0] * ratio, rtol=1e-12)


def test_override_teff_keeps_the_column_as_passed():
    from spice.models.mesh_transform import update_parameter
    n = 1280
    base = _star(n=n)
    teff_map = 7000.0 + 500.0 * np.asarray(base.d_centers)[:, 0]
    params = np.stack([teff_map, np.full(n, 4.0)], axis=1)
    p = DAY
    b1 = RocheModel.construct(n, 1.5, 2.0, 1.0, params, ["teff", "logg"], period=p, override_teff=True)
    b2 = RocheModel.construct(320, 1.0, 1.0, 2.0, [5500.0], ["teff"], period=p)
    assert b1.base_teff is None
    np.testing.assert_array_equal(b1.parameters[:, 0], teff_map)
    binary = add_orbit(Binary.from_bodies(b1, b2), P=p, ecc=ECC, T=0.0, i=np.deg2rad(75.0), omega=0.0,
                       Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0, orbit_resolution_points=400)
    e1, _ = evaluate_orbit(binary, 0.0)
    np.testing.assert_array_equal(e1.parameters[:, 0], teff_map)
    assert float(jnp.ptp(e1.parameters[:, 1])) > 0                       # log g still follows the shape
    np.testing.assert_array_equal(update_parameter(b1, 0, 6000.0).parameters[:, 0], 6000.0)


def test_gravity_darkening_exponent_can_be_set_and_fitted(star):
    from spice.models import run_darkening
    np.testing.assert_allclose(run_darkening(star, 0.0).parameters[:, 0], 8000.0, rtol=1e-14)
    np.testing.assert_allclose(run_darkening(star, 0.32).parameters, star.parameters, rtol=1e-14)
    hot = jnp.argmax(star.parameters[:, 0])
    f = lambda b: run_darkening(star, b).parameters[hot, 0]
    h = 1e-5
    assert float(jax.grad(f)(1.0)) == pytest.approx(float((f(1.0 + h) - f(1.0 - h)) / (2 * h)), rel=1e-6)
    assert float(jax.grad(f)(1.0)) > 0


def test_run_darkening_needs_a_base_for_override_meshes():
    from spice.models import run_darkening
    m = _star(n=320, override_teff=True)
    with pytest.raises(ValueError, match="override_teff"):
        run_darkening(m)
    d = run_darkening(m, base_teff=8000.0)
    np.testing.assert_allclose(d.parameters[:, 0], _star(n=320).parameters[:, 0], rtol=1e-14)
    with pytest.raises(ValueError, match="RocheModel"):
        run_darkening(IcosphereModel.construct(320, 1.0, 1.0, [6000.0], ["teff"]))


def test_run_heating_starts_from_the_intrinsic_teff(roche_binary):
    from spice.models import run_heating
    b1, b2 = evaluate_orbit(roche_binary, 0.25 * DAY)
    h1, h2 = run_heating(b1, b2, albedo1=1.0, albedo2=0.6, n_iterations=2)
    ref1, ref2 = mutual_irradiation(b1, b2, 0, albedo1=1.0, albedo2=0.6, n_iterations=2)
    # equal up to rounding: run_heating re-darkens from base_teff first
    np.testing.assert_allclose(h1.parameters, ref1.parameters, rtol=1e-12)
    np.testing.assert_allclose(h2.parameters, ref2.parameters, rtol=1e-12)
    assert float(jnp.max(h2.parameters[:, 0] - b2.parameters[:, 0])) > 10.0   # heated
    again1, again2 = run_heating(h1, h2, albedo1=1.0, albedo2=0.6, n_iterations=2)
    np.testing.assert_allclose(again2.parameters, h2.parameters, rtol=1e-12)  # not heated twice
