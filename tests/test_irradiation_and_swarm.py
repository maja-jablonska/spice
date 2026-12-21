"""Irradiation (spice.models.irradiation) and collector swarms (spice.models.swarm)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.constants import AU_RSUN, SIGMA_SB_CGS, SOLAR_RAD_CM
from spice.models import (IcosphereModel, MeshModel, dyson_swarm, evaluate_swarm,
                          irradiate_by_point_source, irradiate_by_swarm, occlude_by_swarm,
                          swarm_observed_flux, swarm_temperatures)
from spice.models.irradiation import incident_flux_from_emitters
from spice.models.swarm import Swarm, swarm_visible_fractions
from spice.spectrum import Blackbody, simulate_observed_flux

TEFF = 5772.0
L_STAR = 4 * np.pi * SOLAR_RAD_CM ** 2 * SIGMA_SB_CGS * TEFF ** 4


@pytest.fixture(scope="module")
def star():
    return IcosphereModel.construct(1000, 1.0, 1.0, [TEFF], ["Teff"])


def _single_panel(position, radius):
    pos = jnp.array([position], dtype=float)
    return Swarm(pos, pos, jnp.array([radius]), jnp.array([[0., 1., 0.]]),
                 jnp.array([0.]), 0.0, 0.5, 0.0)


def test_mesh_flux_on_distant_panel_is_inverse_square(star):
    sw = dyson_swarm(32, AU_RSUN, 1.0, max_inclination=180.0)
    t = swarm_temperatures(sw, star, 0)
    expected = L_STAR / (4 * np.pi * (AU_RSUN * SOLAR_RAD_CM) ** 2)
    np.testing.assert_allclose(np.asarray(t.incident_flux), expected, rtol=2e-3)


def test_panel_equilibrium_temperatures(star):
    s = L_STAR / (4 * np.pi * (AU_RSUN * SOLAR_RAD_CM) ** 2)
    closed = swarm_temperatures(dyson_swarm(8, AU_RSUN, 1.0, inner_fraction=0.0), star, 0)
    plate = swarm_temperatures(dyson_swarm(8, AU_RSUN, 1.0, inner_fraction=0.5), star, 0)
    np.testing.assert_allclose(closed.outer, (s / SIGMA_SB_CGS) ** 0.25, rtol=1e-3)  # ~394 K
    np.testing.assert_allclose(plate.outer, (s / (2 * SIGMA_SB_CGS)) ** 0.25, rtol=1e-3)
    np.testing.assert_allclose(plate.inner, plate.outer)


def test_view_factor_of_closed_shell_is_one():
    # A dense shell of uniform radiosity J around a point: F = J.
    sw = dyson_swarm(4000, 10.0, 1.0, max_inclination=180.0)
    area = jnp.full((4000,), 4 * np.pi * 100.0 / 4000)
    f = incident_flux_from_emitters(jnp.array([[0., 0., 0.]]), jnp.array([[0., 0., 1.]]),
                                    sw.positions, -sw.normals, area, jnp.ones(4000))
    np.testing.assert_allclose(f, 1.0, rtol=0.05)


def test_central_transit_depth_is_area_ratio(star):
    bb = Blackbody()
    wl = jnp.log10(jnp.array([5000.0]))
    # Plain floats: pytest.approx inspects ``.flat``, which JAX arrays lack (JAX >= 0.12).
    f0 = float(simulate_observed_flux(bb.intensity, star, wl)[0, 0])
    f1 = float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, _single_panel([0., 0., 10.], 0.2)), wl)[0, 0])
    assert 1 - f1 / f0 == pytest.approx(0.04, rel=0.05)
    # A panel behind the star does not dim it.
    f2 = float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, _single_panel([0., 0., -10.], 0.2)), wl)[0, 0])
    assert f2 == pytest.approx(f0, rel=1e-12)


def test_small_panel_occults_a_coarse_mesh():
    star = IcosphereModel.construct(320, 1.0, 1.0, [TEFF], ["Teff"])
    bb = Blackbody()
    wl = jnp.log10(jnp.array([5000.0]))
    f0 = float(simulate_observed_flux(bb.intensity, star, wl)[0, 0])
    occulted = occlude_by_swarm(star, _single_panel([0., 0., 10.], 0.05))
    f1 = float(simulate_observed_flux(bb.intensity, occulted, wl)[0, 0])
    depth = 1.0 - f1 / f0
    assert depth > 0.0
    assert float(jnp.sum(occulted.occluded_areas)) > 0.0
    fine = IcosphereModel.construct(2000, 1.0, 1.0, [TEFF], ["Teff"])
    f0_fine = float(simulate_observed_flux(bb.intensity, fine, wl)[0, 0])
    f1_fine = float(simulate_observed_flux(
        bb.intensity, occlude_by_swarm(fine, _single_panel([0., 0., 10.], 0.05)), wl)[0, 0])
    assert 1.0 - f1_fine / f0_fine == pytest.approx(0.0025, rel=0.35)


def test_coincident_panels_match_one_panel(star):
    bb = Blackbody()
    wl = jnp.log10(jnp.array([5000.0]))
    f0 = float(simulate_observed_flux(bb.intensity, star, wl)[0, 0])
    one = _single_panel([0., 0., 10.], 0.2)
    two_pos = jnp.array([[0., 0., 10.], [0., 0., 10.]], dtype=float)
    two = Swarm(two_pos, two_pos, jnp.array([0.2, 0.2]),
                jnp.array([[0., 1., 0.], [0., 1., 0.]]),
                jnp.array([0., 0.]), 0.0, 0.5, 0.0)
    f_one = float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, one), wl)[0, 0])
    f_two = float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, two), wl)[0, 0])
    assert 1.0 - f_two / f0 == pytest.approx(1.0 - f_one / f0, rel=1e-6)
    left = _single_panel([-0.4, 0., 10.], 0.15)
    right_pos = jnp.array([[0.4, 0., 10.]])
    right = Swarm(right_pos, right_pos, jnp.array([0.15]), jnp.array([[0., 1., 0.]]),
                  jnp.array([0.]), 0.0, 0.5, 0.0)
    both_pos = jnp.array([[-0.4, 0., 10.], [0.4, 0., 10.]])
    both = Swarm(both_pos, both_pos, jnp.array([0.15, 0.15]),
                 jnp.array([[0., 1., 0.], [0., 1., 0.]]),
                 jnp.array([0., 0.]), 0.0, 0.5, 0.0)
    d_left = 1.0 - float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, left), wl)[0, 0]) / f0
    d_right = 1.0 - float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, right), wl)[0, 0]) / f0
    d_both = 1.0 - float(simulate_observed_flux(bb.intensity, occlude_by_swarm(star, both), wl)[0, 0]) / f0
    assert d_both == pytest.approx(d_left + d_right, rel=0.08, abs=5e-4)


def test_nearest_cap_refuses_to_drop_overlapping_panels():
    from spice.models import swarm_transmission
    star = IcosphereModel.construct(80, 1.0, 1.0, [TEFF], ["Teff"])
    sw = dyson_swarm(200, 3.0, 0.05, max_inclination=180.0)
    with pytest.raises(ValueError, match="n_nearest"):
        swarm_transmission(star, sw, n_nearest=2)


def test_occlusion_composes_with_existing_occlusion(star):
    pre = star._replace(occluded_areas=0.5 * star.cast_areas * (star.mus > 0))
    out = occlude_by_swarm(pre, _single_panel([0., 0., 10.], 100.0))  # covers everything
    np.testing.assert_allclose(np.asarray(out.visible_cast_areas), 0.0, atol=1e-12)
    clear = occlude_by_swarm(pre, _single_panel([0., 0., -10.], 0.2))
    np.testing.assert_allclose(clear.visible_cast_areas, pre.visible_cast_areas)


def test_ring_orbit_returns_after_one_period():
    ring = dyson_swarm(6, 10.0, 0.1)
    period = 2 * np.pi / float(ring.angular_velocities[0])
    np.testing.assert_allclose(evaluate_swarm(ring, period).positions, ring.positions, atol=1e-8)
    np.testing.assert_allclose(jnp.linalg.norm(evaluate_swarm(ring, 0.3 * period).positions, axis=1), 10.0)
    # 10 R_sun around 1 M_sun: P = 365.25 d * (10 / 215.03)**1.5 = 3.66 d
    assert period == pytest.approx(3.663, rel=1e-3)


def test_point_source_heating_matches_teff_bump(star):
    d = 5.0
    hot = irradiate_by_point_source(star, jnp.array([0., 0., d]), L_STAR, 0)
    sub = int(jnp.argmax(star.d_centers[:, 2]))
    r = d - float(star.d_centers[sub, 2])
    expected = (TEFF ** 4 + L_STAR / (4 * np.pi * (r * SOLAR_RAD_CM) ** 2) / SIGMA_SB_CGS) ** 0.25
    assert float(hot.parameters[sub, 0]) == pytest.approx(expected, rel=2e-3)
    # The far side is untouched.
    assert float(hot.parameters[int(jnp.argmin(star.d_centers[:, 2])), 0]) == pytest.approx(TEFF)


def test_back_warming_is_small_and_on_the_facing_side(star):
    ring = dyson_swarm(100, 3.0, 0.3)  # ring in the x-z plane
    hot = irradiate_by_swarm(star, ring, 0)
    dt = hot.parameters[:, 0] - TEFF
    assert float(dt.min()) >= 0
    equator = jnp.abs(star.d_centers[:, 1]) < 0.2
    pole = star.d_centers[:, 1] > 0.95
    assert float(dt[equator].mean()) > 0
    # The ring is below the pole's horizon: no line of sight, no heating.
    assert float(dt[pole].max()) == 0.0


def test_swarm_emission_peaks_in_the_infrared(star):
    sw = dyson_swarm(500, AU_RSUN, 2.0, max_inclination=180.0, albedo=0.1)
    wl = jnp.log10(jnp.geomspace(3000.0, 3e6, 200))
    host = simulate_observed_flux(Blackbody().intensity, star, wl)
    flux = swarm_observed_flux(wl, sw, star, 0, host_flux=host)
    lam = 10 ** np.asarray(wl)
    thermal = swarm_observed_flux(wl, sw, star, 0)
    peak = lam[np.argmax(np.asarray(thermal[:, 0]) * lam)]  # peak of lambda F_lambda
    assert 50_000 < peak < 200_000  # ~10 micron for ~330 K
    # Energy: thermal + reflected power out ~ absorbed + reflected (isotropic swarm).
    assert np.all(np.asarray(flux[:, 0]) >= np.asarray(thermal[:, 0]))


def test_panel_hidden_behind_star():
    star = IcosphereModel.construct(100, 1.0, 1.0, [TEFF], ["Teff"])
    behind = _single_panel([0., 0., -10.], 0.1)
    front = _single_panel([0., 0., 10.], 0.1)
    assert float(swarm_visible_fractions(behind, star)[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(swarm_visible_fractions(front, star)[0]) == pytest.approx(1.0)


def test_nearest_panel_shortcut_matches_full_occlusion(star):
    from spice.models import swarm_transmission
    sw = dyson_swarm(3000, 20.0, 0.4, max_inclination=10.0)
    for t in (0.0, 0.37, 1.1):
        s = evaluate_swarm(sw, t)
        full = swarm_transmission(star, s, n_nearest=None)
        near = swarm_transmission(star, s, n_nearest=64)
        np.testing.assert_allclose(near, full, atol=1e-12)


# --- limb-darkened emitters, shadowing, mutual radiosity ---------------------

from spice.models import irradiate_binary, mutual_irradiation  # noqa: E402
from spice.models.irradiation import (  # noqa: E402
    incident_flux_from_point_source, irradiate_by_mesh, limb_darkening_flux_integral,
    limb_darkening_profile, mesh_normals, mesh_physical_areas, solve_mutual_radiosity)
from spice.models.mesh_transform import transform  # noqa: E402

LD_CASES = [("uniform", ()), ("linear", (0.6,)), ("logarithmic", (0.45, 0.2)),
            ("quadratic", (0.4, 0.25)), ("square_root", (0.3, 0.4))]


@pytest.mark.parametrize("law,coeffs", LD_CASES)
def test_ld_flux_integral_matches_quadrature(law, coeffs):
    mu = np.linspace(1e-9, 1.0, 200001)
    numeric = 2 * np.trapezoid(np.asarray(limb_darkening_profile(jnp.asarray(mu), law, coeffs)) * mu, mu)
    assert float(limb_darkening_flux_integral(law, coeffs)) == pytest.approx(numeric, rel=1e-6)


@pytest.mark.parametrize("law,coeffs", LD_CASES)
def test_limb_darkened_emitter_conserves_power(law, coeffs):
    # A single small emitter at the origin facing +z, surrounded by a large
    # inward-facing sphere of targets: everything it emits lands on the sphere.
    shell = IcosphereModel.construct(5000, 50.0, 1.0, [TEFF], ["Teff"])
    pts = shell.centers
    normals = -mesh_normals(shell)
    radiosity = 1e10
    flux = incident_flux_from_emitters(pts, normals, jnp.zeros((1, 3)), jnp.array([[0., 0., 1.]]),
                                       jnp.array([1e-4]), jnp.array([radiosity]),
                                       ld_law=law, ld_coeffs=coeffs)
    received = float(jnp.sum(flux * mesh_physical_areas(shell)))
    assert received == pytest.approx(radiosity * 1e-4, rel=5e-3)


def test_sphere_occluder_casts_a_shadow(star):
    src = jnp.array([0., 0., 10.])
    lit = incident_flux_from_point_source(star.centers, mesh_normals(star), src, L_STAR)
    # A sphere between source and star hides the whole star...
    shadowed = incident_flux_from_point_source(star.centers, mesh_normals(star), src, L_STAR,
                                               jnp.array([[0., 0., 5.]]), jnp.array([2.0]))
    assert float(lit.max()) > 0 and float(shadowed.max()) == 0.0
    # ...one off to the side hides nothing, and the star listed as its own
    # occluder does not shadow itself.
    aside = incident_flux_from_point_source(star.centers, mesh_normals(star), src, L_STAR,
                                            jnp.array([[0., 6., 5.], [0., 0., 0.]]),
                                            jnp.array([1.0, 1.0]))
    np.testing.assert_allclose(np.asarray(aside), np.asarray(lit))


def test_partial_shadow_from_small_occluder(star):
    src = jnp.array([0., 0., 10.])
    lit = incident_flux_from_point_source(star.centers, mesh_normals(star), src, L_STAR)
    part = incident_flux_from_point_source(star.centers, mesh_normals(star), src, L_STAR,
                                           jnp.array([[0., 0., 5.]]), jnp.array([0.3]))
    n_lit, n_part = int((lit > 0).sum()), int((part > 0).sum())
    assert 0 < n_part < n_lit
    # Shadow cone half-angle atan(0.3/5) projected onto the star at ~9 R_sun from the source.
    blocked = (lit > 0) & (part == 0)
    assert float(jnp.max(jnp.linalg.norm(star.d_centers[blocked][:, :2], axis=1))) < 0.3 * 9.5 / 5


def _pair(sep=5.0, n=1280):
    a = IcosphereModel.construct(n, 1.5, 2.0, [9000.], ["Teff"])
    b = transform(IcosphereModel.construct(n, 1.0, 0.8, [4500.], ["Teff"]), jnp.array([0., 0., sep]))
    return a, b


def test_single_iteration_equals_one_pass_each_way():
    a, b = _pair()
    ld = dict(ld_law1="linear", ld_coeffs1=(0.5,))
    h1, h2 = mutual_irradiation(a, b, 0, albedo1=0.2, albedo2=0.5, n_iterations=1, **ld)
    ref1 = irradiate_by_mesh(a, b, 0, albedo=0.2, ld_law="linear", ld_coeffs=(0.5,))
    ref2 = irradiate_by_mesh(b, a, 0, albedo=0.5, ld_law="linear", ld_coeffs=(0.5,))
    np.testing.assert_allclose(np.asarray(h1.parameters), np.asarray(ref1.parameters), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(h2.parameters), np.asarray(ref2.parameters), rtol=1e-12)


def test_radiosity_iteration_converges_and_only_adds_heat():
    a, b = _pair(sep=3.0)
    # A near-contact pair (0.5 R_sun gap), the slowest case for the iteration.
    temps = [mutual_irradiation(a, b, 0, n_iterations=n)[1].parameters[:, 0] for n in (1, 2, 8, 16)]
    for lo, hi in zip(temps, temps[1:]):
        assert float(jnp.min(hi - lo)) >= -1e-9
    assert float(jnp.max(temps[3] - temps[2])) < 1e-3 * float(jnp.max(temps[1] - temps[0]))


def test_wilson_equals_horvat_for_uniform_discs():
    a, b = _pair(sep=3.0)
    w = mutual_irradiation(a, b, 0, reflection="wilson")
    h = mutual_irradiation(a, b, 0, reflection="horvat")
    for x, y in zip(w, h):
        np.testing.assert_allclose(np.asarray(x.parameters), np.asarray(y.parameters), rtol=1e-12)
    with pytest.raises(ValueError):
        mutual_irradiation(a, b, 0, reflection="lambert")


def test_distant_companion_absorbs_its_geometric_share():
    # Far apart, the cool star intercepts pi R2^2 / (4 pi d^2) of the hot star's
    # luminosity (uniform disc emitter), and with albedo a re-radiates (1 - a) of it.
    d, albedo = 40.0, 0.3
    a, b = _pair(sep=d, n=5120)
    _, h2 = irradiate_binary(a, b, 0, albedo2=albedo, n_iterations=2)
    t0, t1 = b.parameters[:, 0], h2.parameters[:, 0]
    absorbed = float(jnp.sum(mesh_physical_areas(b) * SIGMA_SB_CGS * (t1 ** 4 - t0 ** 4)))
    l1 = float(jnp.sum(mesh_physical_areas(a) * SIGMA_SB_CGS * a.parameters[:, 0] ** 4))
    assert absorbed == pytest.approx((1 - albedo) * l1 * 1.0 ** 2 / (4 * d ** 2), rel=2e-2)


def test_irradiate_binary_on_evaluated_orbit():
    from spice.models.binary import Binary, add_orbit, evaluate_orbit
    a = IcosphereModel.construct(320, 1.5, 2.0, [9000.], ["Teff"])
    b = IcosphereModel.construct(320, 1.0, 0.8, [4500.], ["Teff"])
    binary = add_orbit(Binary.from_bodies(a, b), P=1.0 / 365.25, ecc=0.0, T=0.0, i=jnp.pi / 2,
                       omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0,
                       vgamma=0.0, orbit_resolution_points=200)
    b1, b2 = evaluate_orbit(binary, 0.3 / 365.25)
    h1, h2 = irradiate_binary(b1, b2, 0)
    assert float(h2.parameters[:, 0].max()) > 4600.0
    # Irradiation touches only Teff: geometry and occlusion are unchanged.
    np.testing.assert_array_equal(np.asarray(h2.occluded_areas), np.asarray(b2.occluded_areas))
    np.testing.assert_array_equal(np.asarray(h1.centers), np.asarray(b1.centers))


# --- differentiability ---------------------------------------------------------

def _fd(f, x, h):
    return np.array([(float(f(x + e)) - float(f(x - e))) / (2 * hi)
                     for e, hi in zip(np.eye(len(x)) * np.asarray(h), h)])


@pytest.mark.parametrize("law,coeffs", [("linear", (0.5,)), ("square_root", (0.3, 0.2))])
def test_mutual_irradiation_gradients_match_finite_differences(law, coeffs):
    a = IcosphereModel.construct(320, 1.5, 2.0, [9000.], ["Teff"])
    b = IcosphereModel.construct(320, 1.0, 0.8, [4500.], ["Teff"])

    def heated_power(theta):
        sep, t1, alb2 = theta
        h1, h2 = irradiate_binary(a._replace(parameters=a.parameters.at[:, 0].set(t1)),
                                  transform(b, jnp.array([0., 0., sep])), 0,
                                  albedo2=alb2, ld_law1=law, ld_coeffs1=coeffs, n_iterations=3)
        return jnp.log(jnp.sum(mesh_physical_areas(h2) * h2.parameters[:, 0] ** 4))

    theta = jnp.array([4.0, 9000.0, 0.4])
    g = np.asarray(jax.grad(heated_power)(theta))
    assert np.all(np.isfinite(g))
    np.testing.assert_allclose(g, _fd(heated_power, theta, [1e-4, 1e-2, 1e-5]), rtol=1e-5)


def test_swarm_flux_gradient_wrt_panel_size_is_finite(star):
    sw0 = dyson_swarm(60, 3.0, 0.3)

    def ir(rp):
        sw = sw0._replace(radii=jnp.full_like(sw0.radii, rp))
        return jnp.log(jnp.sum(swarm_observed_flux(jnp.log10(jnp.linspace(5e4, 2e5, 20)), sw, star, 0)[:, 0]))

    g = float(jax.grad(ir)(0.3))
    assert np.isfinite(g)
    assert g == pytest.approx((float(ir(0.3 + 1e-5)) - float(ir(0.3 - 1e-5))) / 2e-5, rel=1e-5)


# --- coupling matrix, redistribution, pipeline, scattering, LD fits -----------

from spice.models import (EDDINGTON_LD, IrradiationSettings, fit_limb_darkening,  # noqa: E402
                          planck_sed, redistribute_absorbed, scattered_light)


def test_precomputed_coupling_matches_matrix_free():
    a, b = _pair(sep=3.5)
    for refl in ("wilson", "horvat"):
        kw = dict(ld_law1="logarithmic", ld_coeffs1=(0.45, 0.2), reflection=refl, albedo2=0.3)
        x = mutual_irradiation(a, b, 0, precompute=False, **kw)
        y = mutual_irradiation(a, b, 0, precompute=True, **kw)
        for p, q in zip(x, y):
            np.testing.assert_allclose(np.asarray(p.parameters), np.asarray(q.parameters), rtol=1e-12)


@pytest.mark.parametrize("fractions", [(1.0, 0.0), (0.0, 1.0), (0.3, 0.5)])
def test_redistribution_conserves_power(fractions):
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(500, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    areas = jnp.asarray(rng.uniform(0.5, 1.5, 500))
    absorbed = jnp.asarray(np.clip(pts[:, 0], 0, None) * 1e9)
    out = redistribute_absorbed(absorbed, areas, jnp.asarray(pts), jnp.zeros(3), jnp.array([0., 0., 1.]),
                                *fractions, n_bands=16)
    assert float(jnp.sum(areas * out)) == pytest.approx(float(jnp.sum(areas * absorbed)), rel=1e-12)
    if fractions == (1.0, 0.0):
        np.testing.assert_allclose(np.asarray(out), float(out[0]), rtol=1e-12)


def test_horizontal_redistribution_keeps_latitude_structure():
    a, b = _pair(sep=3.5)
    # Heat arriving along +z, latitude measured about z: horizontal spreading
    # keeps the substellar pole hot but makes each latitude band isothermal.
    b = b._replace(rotation_axis=jnp.array([0., 0., 1.]))
    _, h2 = mutual_irradiation(a, b, 0, redistribution2=(0.0, 1.0), n_bands=8)
    t = np.asarray(h2.parameters[:, 0])
    z = np.asarray(b.d_centers[:, 2]) / 1.0
    band = np.clip(np.floor(0.5 * (z + 1) * 8), 0, 7).astype(int)
    for k in range(8):
        assert np.ptp(t[band == k]) < 1e-6
    assert t[band == 0].mean() > t[band == 7].mean()  # facing (-z) side of b is band 0


def test_irradiation_settings_in_orbit_functions():
    from spice.models.binary import (Binary, add_orbit, evaluate_orbit, evaluate_orbit_at_times,
                                     evaluate_orbit_at_times_stacked)
    a = IcosphereModel.construct(320, 1.5, 2.0, [9000.], ["Teff"])
    b = IcosphereModel.construct(320, 1.0, 0.8, [4500.], ["Teff"])
    binary = add_orbit(Binary.from_bodies(a, b), P=1.0 / 365.25, ecc=0.0, T=0.0, i=jnp.pi / 2,
                       omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0,
                       vgamma=0.0, orbit_resolution_points=200)
    settings = IrradiationSettings(teff_index1=0, albedo2=0.4)
    times = jnp.array([0.3, 0.55]) / 365.25
    ref = [irradiate_binary(*evaluate_orbit(binary, t), 0, albedo2=0.4) for t in times]
    one = evaluate_orbit(binary, times[0], irradiation=settings)
    lists = evaluate_orbit_at_times(binary, times, irradiation=settings)
    stacked = evaluate_orbit_at_times_stacked(binary, times, irradiation=settings)
    for k in range(2):
        expected = np.asarray(ref[k][1].parameters)
        np.testing.assert_allclose(np.asarray(lists[1][k].parameters), expected, rtol=1e-10)
        np.testing.assert_allclose(np.asarray(stacked[1].parameters[k]), expected, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(one[1].parameters), np.asarray(ref[0][1].parameters), rtol=1e-10)


def test_planck_sed_integrates_to_one():
    wl = np.logspace(2.0, 6.5, 400001)
    for t in (3000.0, 6000.0, 20000.0):
        assert np.trapezoid(np.asarray(planck_sed(jnp.log10(wl), t)), wl) == pytest.approx(1.0, rel=1e-4)


def test_scattered_light_of_a_face_on_lambert_disc():
    # A flat-on companion lit head-on: observed scattered flux is
    # albedo * F_inc * (projected area) / pi, diluted like simulate_observed_flux.
    from spice.models.mesh_view import get_mesh_view
    b = get_mesh_view(IcosphereModel.construct(1280, 1.0, 0.8, [4500.], ["Teff"]), jnp.array([0., 0., 1.]))
    f_inc = jnp.full(b.parameters.shape[0], 1e9)
    lw = jnp.log10(jnp.array([5000.0]))
    sed = jnp.array([1.0])
    out = scattered_light(lw, b, f_inc, sed, 0.5, distance=10.0)
    expected = 0.5 * 1e9 * float(jnp.sum(b.visible_cast_areas)) / np.pi * 5.08326693599739e-16 / 100.0
    assert float(out[0, 0]) == pytest.approx(expected, rel=1e-12)
    assert float(jnp.sum(b.visible_cast_areas)) == pytest.approx(np.pi, rel=5e-3)


def test_fit_limb_darkening_recovers_coefficients():
    mu = jnp.linspace(0.01, 1.0, 200)
    for law, coeffs in LD_CASES[1:]:
        fitted = fit_limb_darkening(mu, limb_darkening_profile(mu, law, coeffs), law)
        np.testing.assert_allclose(fitted[1], coeffs, atol=1e-8)
    law, coeffs = fit_limb_darkening(mu, (2 + 3 * mu) / 5, "linear")
    assert law == EDDINGTON_LD[0] and coeffs[0] == pytest.approx(EDDINGTON_LD[1][0], abs=1e-10)


def test_global_redistribution_matches_hand_calculation():
    # Far apart, a uniform-disc source delivers L1 R2^2 / (4 d^2) to the cool
    # star; spread evenly, every element gets (1 - a) of that over 4 pi R2^2.
    d, albedo = 40.0, 0.3
    a, b = _pair(sep=d, n=5120)
    _, h2 = mutual_irradiation(a, b, 0, albedo2=albedo, redistribution2=(1.0, 0.0), n_iterations=2)
    l1 = float(jnp.sum(mesh_physical_areas(a) * SIGMA_SB_CGS * a.parameters[:, 0] ** 4))
    f_spread = (1 - albedo) * l1 * 1.0 ** 2 / (4 * d ** 2) / float(jnp.sum(mesh_physical_areas(b)))
    expected = (4500.0 ** 4 + f_spread / SIGMA_SB_CGS) ** 0.25
    t = np.asarray(h2.parameters[:, 0])
    assert np.ptp(t) < 1e-9 * t.mean()
    assert t.mean() == pytest.approx(expected, rel=2e-4)


@pytest.mark.parametrize("law,coeffs", LD_CASES)
def test_second_derivatives_are_finite_for_every_ld_law(law, coeffs):
    # mu ln(mu) and sqrt(mu) are singular at the horizon (mu = 0), where every
    # back-facing element sits; their Hessians used to be NaN (inf * 0).
    a = IcosphereModel.construct(320, 1.5, 2.0, [9000.], ["Teff"])
    b = IcosphereModel.construct(320, 1.0, 0.8, [4500.], ["Teff"])

    def heated_power(theta):
        sep, alb2 = theta
        _, h2 = irradiate_binary(a, transform(b, jnp.array([0., 0.3, sep])), 0, albedo2=alb2,
                                 ld_law1=law, ld_coeffs1=coeffs, n_iterations=2)
        return jnp.log(jnp.sum(mesh_physical_areas(h2) * h2.parameters[:, 0] ** 4))

    theta = jnp.array([4.0, 0.4])
    hess = np.asarray(jax.hessian(heated_power)(theta))
    assert np.all(np.isfinite(hess))
    grad = jax.grad(heated_power)
    fd = np.stack([(np.asarray(grad(theta + e)) - np.asarray(grad(theta - e))) / (2 * float(jnp.sum(e)))
                   for e in (jnp.array([1e-4, 0.0]), jnp.array([0.0, 1e-5]))], axis=1)
    np.testing.assert_allclose(hess, fd, rtol=1e-4, atol=1e-9)


def test_redistribution_rejects_fractions_that_sum_above_one():
    pts = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    absorbed = jnp.array([1.0e9, 0.0])
    areas = jnp.array([1.0, 1.0])
    with pytest.raises(ValueError, match="fraction_global"):
        redistribute_absorbed(absorbed, areas, pts, jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]),
                              0.7, 0.7)


def test_non_unit_latitude_axis_matches_unit_axis():
    pts = jnp.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    absorbed = jnp.array([4.0, 2.0, 1.0])
    areas = jnp.ones(3)
    unit = redistribute_absorbed(absorbed, areas, pts, jnp.zeros(3), jnp.array([0.0, 0.0, 1.0]),
                                 0.0, 1.0, n_bands=8)
    scaled = redistribute_absorbed(absorbed, areas, pts, jnp.zeros(3), jnp.array([0.0, 0.0, 2.0]),
                                   0.0, 1.0, n_bands=8)
    np.testing.assert_allclose(np.asarray(unit), np.asarray(scaled), rtol=1e-12)


def test_scattered_light_rejects_albedo_above_one():
    star = IcosphereModel.construct(40, 1.0, 1.0, [TEFF], ["Teff"])
    wl = jnp.log10(jnp.array([5000.0]))
    with pytest.raises(ValueError, match="scattering_albedo"):
        scattered_light(wl, star, jnp.ones(star.d_centers.shape[0]), jnp.ones(1), 1.5)


def test_direct_mesh_constructor_stores_scalar_arrays():
    built = IcosphereModel.construct(40, 1.0, 1.0, [TEFF], ["Teff"])
    raw = MeshModel.__new__(
        MeshModel,
        built.center, 1.0, 1.0, built.d_vertices, built.faces, built.d_centers,
        built.base_areas, built.parameters, built.log_g_index, built.rotation_velocities,
        built.vertices_pulsation_offsets, built.center_pulsation_offsets,
        built.area_pulsation_offsets, built.pulsation_velocities, built.rotation_axis,
        built.rotation_matrix, built.rotation_matrix_prim, built.axis_radii,
        built.rotation_velocity, built.orbital_velocity, built.occluded_areas,
        built.los_vector, built.max_pulsation_mode, built.max_fourier_order,
        built.spherical_harmonics_parameters, built.pulsation_periods,
        built.fourier_series_parameters, built.pulsation_axes, built.pulsation_angles,
        built.override_log_g, built.pulsation_travelling,
    )
    assert getattr(raw.radius, "shape", None) == ()
    assert float(raw.radius) == 1.0
    assert raw.radius == 1.0
    replaced = built._replace(radius=1.0)
    assert float(replaced.radius) == 1.0
