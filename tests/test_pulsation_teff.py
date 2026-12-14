"""Pulsation-induced Teff changes: assumed laws, fitted laws, user overrides."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.constants import G_SI, SOLAR_MASS_KG, SOLAR_RAD_M
from spice.models import IcosphereModel, RocheModel, PulsationTeff, adiabatic_teff, run_darkening, run_heating
from spice.models.mesh_transform import (add_pulsation, add_pulsations, evaluate_pulsations,
                                         reset_pulsations)

T0 = 6000.0
P = 1.0
A = 0.05
AMP = jnp.array([[A, 0.0]])          # radial series: a_r(t) = A cos(2 pi t / P)


def a_r(t):
    return A * np.cos(2 * np.pi * t / P)


@pytest.fixture(scope="module")
def star():
    return IcosphereModel.construct(320, 1.0, 1.0, [T0, 4.4], ["teff", "logg"])


def teff(mesh):
    return np.asarray(mesh.parameters[:, 0])


# -- assumed laws -------------------------------------------------------------

def test_adiabatic_coupling_value():
    period, mass, radius = 5.366, 4.7, 41.0          # a delta Cep-like star
    omega = 2 * np.pi / (period * 86400)
    sigma2 = omega ** 2 * (radius * SOLAR_RAD_M) ** 3 / (G_SI * mass * SOLAR_MASS_KG)
    law = adiabatic_teff(period, mass, radius)
    # Lagrangian dP/P = -(4 + sigma^2 - l(l+1)/sigma^2) xi_r/R (Buta & Smith 1979; Dupret+ 2003)
    assert float(law.f_T) == pytest.approx(-0.4 * (4 + sigma2), rel=1e-12)
    assert law.psi_T == 0.0
    assert float(adiabatic_teff(period, mass, radius, nabla_ad=0.2).f_T) == pytest.approx(-0.2 * (4 + sigma2))
    assert float(adiabatic_teff(period, mass, radius, degree=2).f_T) == pytest.approx(
        -0.4 * (4 + sigma2 - 6 / sigma2), rel=1e-12)


def test_adiabatic_g_mode_has_opposite_sign():
    # SPB-like g mode: sigma^2 << l(l+1), the l(l+1)/sigma^2 term dominates
    law = adiabatic_teff(1.5, 4.0, 3.0, degree=1)
    assert float(law.f_T) > 0


def test_adiabatic_string_uses_mode_degree(star):
    m = add_pulsation(star, 0, 2, P, AMP, teff="adiabatic", teff_index=0)
    assert float(m.pulsation_teff_coupling[0 + m.max_pulsation_mode * 2, 0]) == pytest.approx(
        float(adiabatic_teff(P, 1.0, 1.0, degree=2).f_T))


@pytest.mark.parametrize("t", [0.0, 0.13, 0.5, 0.81])
def test_radial_f_T_law_is_exact(star, t):
    f_T, psi_T = -3.0, 0.7
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=f_T, psi_T=psi_T), teff_index=0)
    expected = T0 * (1 + f_T * a_r(t + psi_T * P / (2 * np.pi)))
    np.testing.assert_allclose(teff(evaluate_pulsations(m, t)), expected, rtol=1e-7)


def test_adiabatic_string_uses_star_mass_radius(star):
    m = add_pulsation(star, 0, 0, P, AMP, teff="adiabatic", teff_index=0)
    f_T = float(adiabatic_teff(P, 1.0, 1.0).f_T)
    np.testing.assert_allclose(teff(evaluate_pulsations(m, 0.0)), T0 * (1 + f_T * A), rtol=1e-7)


def test_free_series_and_coupling_add(star):
    series = [[0.02, 0.3], [0.005, 1.0]]
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=-1.5, series=series), teff_index=0)
    t = 0.37
    s = sum(a * np.cos(2 * np.pi * (k + 1) * t / P - ph) for k, (a, ph) in enumerate(series))
    np.testing.assert_allclose(teff(evaluate_pulsations(m, t)), T0 * (1 - 1.5 * a_r(t) + s), rtol=1e-7)


def test_nonradial_pattern_follows_harmonic(star):
    """l = 2, m = 0 about the rotation axis: Y20 normalised to a peak of 1 (pole 1, equator -1/2)."""
    m = add_pulsation(star, 0, 2, P, AMP, teff=PulsationTeff(f_T=-2.0), teff_index=0)
    T = teff(evaluate_pulsations(m, 0.0))
    axis = np.asarray(star.rotation_axis)
    mu = np.asarray(star.d_centers) @ axis / np.linalg.norm(np.asarray(star.d_centers), axis=1)
    y20 = 0.5 * (3 * mu ** 2 - 1)
    np.testing.assert_allclose(T, T0 * (1 - 2.0 * A * y20 / np.max(np.abs(y20))), rtol=2e-3)


# -- bookkeeping ----------------------------------------------------------------

def test_geometry_only_by_default(star):
    m = add_pulsation(star, 0, 0, P, AMP)
    e = evaluate_pulsations(m, 0.0)
    np.testing.assert_array_equal(teff(e), T0)
    assert e.pulsation_teff_coupling is None and e.teff_pulsation_factor is None


def test_evaluations_replace_each_other_and_reset_restores(star):
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=-4.0, psi_T=0.2), teff_index=0)
    chained = evaluate_pulsations(evaluate_pulsations(evaluate_pulsations(m, 0.1), 0.6), 0.3)
    np.testing.assert_allclose(teff(chained), teff(evaluate_pulsations(m, 0.3)), rtol=1e-12)
    back = reset_pulsations(chained)
    np.testing.assert_allclose(teff(back), T0, rtol=1e-12)
    assert back.teff_pulsation_factor is None and back.pulsation_teff_coupling is None


def test_teff_index_required_on_icosphere(star):
    with pytest.raises(ValueError, match="teff_index"):
        add_pulsation(star, 0, 0, P, AMP, teff="adiabatic")


def test_unknown_law_rejected(star):
    with pytest.raises(ValueError, match="unknown Teff law"):
        add_pulsation(star, 0, 0, P, AMP, teff="isothermal", teff_index=0)
    with pytest.raises(TypeError):
        add_pulsation(star, 0, 0, P, AMP, teff=(-3.0, 0.0), teff_index=0)


def test_add_pulsations_per_mode_laws(star):
    m = add_pulsations(star, jnp.array([0, 0]), jnp.array([0, 2]), jnp.array([P, 0.7 * P]),
                       jnp.array([[[A, 0.0]], [[0.0, 0.0]]]),
                       teff=[PulsationTeff(f_T=-2.0), None], teff_index=0)
    # only the radial mode changes Teff (the l = 2 one has zero amplitude and no law)
    np.testing.assert_allclose(teff(evaluate_pulsations(m, 0.2)), T0 * (1 - 2.0 * a_r(0.2)), rtol=1e-7)


def test_replacing_a_mode_without_law_clears_its_law(star):
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=-2.0), teff_index=0)
    m = add_pulsation(m, 0, 0, P, AMP)                    # same slot, no Teff law
    np.testing.assert_allclose(teff(evaluate_pulsations(m, 0.0)), T0, rtol=1e-12)


# -- user override ----------------------------------------------------------------

def test_custom_law_gets_default_and_displacement(star):
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=-3.0), teff_index=0)
    seen = {}

    def law(mesh, t, state):
        seen["xi_r"], seen["default"] = state.xi_r, state.default
        return 2.0 * state.default                        # modify the built-in law

    e = evaluate_pulsations(m, 0.15, teff_law=law)
    np.testing.assert_allclose(np.asarray(seen["xi_r"]).sum(0), a_r(0.15), rtol=1e-7)
    np.testing.assert_allclose(np.asarray(seen["default"]), -3.0 * a_r(0.15), rtol=1e-7)
    np.testing.assert_allclose(teff(e), T0 * (1 - 6.0 * a_r(0.15)), rtol=1e-7)


def test_custom_law_without_mode_laws(star):
    """A law of the area change (no PulsationTeff on any mode)."""
    m = add_pulsation(star, 0, 0, P, AMP, teff_index=0)
    law = lambda mesh, t, state: -0.25 * (mesh.areas / mesh.base_areas - 1.0)
    e = evaluate_pulsations(m, 0.0, teff_law=law)
    expected = T0 * (1 - 0.25 * (np.asarray(e.areas) / np.asarray(e.base_areas) - 1))
    np.testing.assert_allclose(teff(e), expected, rtol=1e-12)
    assert teff(e).mean() < T0                            # expanded -> cooler


def test_travelling_mode_teff_moves_with_displacement(star):
    """With psi_T = 0, dT/T = f_T xi_r element by element, also for a travelling mode."""
    m = add_pulsation(star, 2, 2, P, AMP, teff=PulsationTeff(f_T=-2.5), teff_index=0,
                      travelling="prograde")
    for t in (0.0, 0.3):
        got = {}
        e = evaluate_pulsations(m, t, teff_law=lambda mesh, tt, st: got.setdefault("s", st).default)
        xi = np.asarray(got["s"].xi_r).sum(0)
        np.testing.assert_allclose(teff(e), T0 * (1 - 2.5 * xi), rtol=1e-7)
        assert np.ptp(xi) > 0.05                           # a real pattern


# -- Roche and irradiation ----------------------------------------------------------

@pytest.fixture(scope="module")
def roche():
    return RocheModel.construct(320, 1.2, 1.5, 1.0, [T0], ["teff"], separation=5.0, teff_index=0)


def test_roche_infers_index_and_survives_redarkening(roche):
    m = add_pulsation(roche, 0, 0, P, AMP, teff=PulsationTeff(f_T=-3.0))
    e = evaluate_pulsations(m, 0.0)
    factor = 1 - 3.0 * a_r(0.0)
    np.testing.assert_allclose(np.asarray(e.teff_pulsation_factor), factor, rtol=1e-7)
    # the factor acts on the darkened Teff and is kept by run_darkening
    darkened = np.asarray(run_darkening(e).parameters[:, 0])
    np.testing.assert_allclose(darkened, teff(e), rtol=1e-12)
    np.testing.assert_allclose(darkened / np.asarray(e.teff_pulsation_factor), teff(run_darkening(e._replace(teff_pulsation_factor=None))),
                               rtol=1e-12)


def test_heating_starts_from_pulsating_teff(roche):
    """run_heating re-darkens Roche inputs; the pulsation factor must survive it."""
    from spice.models.mesh_transform import transform
    from spice.models.mesh_view import get_mesh_view
    los = jnp.array([0.0, 0.0, -1.0])
    m = add_pulsation(roche, 0, 0, P, AMP, teff=PulsationTeff(f_T=-3.0))
    hot = evaluate_pulsations(m, 0.5)                                  # +15%
    comp = IcosphereModel.construct(320, 0.8, 1.0, [9000.0], ["teff"])
    comp = get_mesh_view(transform(comp, jnp.array([5.0, 0.0, 0.0])), los)
    hot = get_mesh_view(hot, los)
    h1, _ = run_heating(hot, comp, teff_index2=0, albedo1=0.5, albedo2=0.5)
    far = np.asarray(hot.d_centers)[:, 0] < -0.5                         # faces away from the companion
    np.testing.assert_allclose(teff(h1)[far], teff(hot)[far], rtol=1e-9)
    assert teff(hot).mean() > 1.1 * teff(roche).mean()
    # heating twice does not compound (re-darkened from base * factor)
    h1b, _ = run_heating(h1, comp, teff_index2=0, albedo1=0.5, albedo2=0.5)
    np.testing.assert_allclose(teff(h1b), teff(h1), rtol=1e-12)


# -- fitting --------------------------------------------------------------------------

def test_gradients_wrt_law_parameters(star):
    t = 0.21

    def mean_teff(f_T, psi_T, amp):
        spec = PulsationTeff(f_T=f_T, psi_T=psi_T, series=jnp.array([[amp, 0.4]]))
        m = add_pulsation(star, 0, 2, P, AMP, teff=spec, teff_index=0)
        e = evaluate_pulsations(m, t)
        return jnp.sum(e.parameters[:, 0] * e.areas) / jnp.sum(e.areas)

    x = (-2.0, 0.3, 0.01)
    grads = jax.grad(mean_teff, argnums=(0, 1, 2))(*x)
    for k in range(3):
        h = 1e-6
        xp, xm = list(x), list(x)
        xp[k] += h
        xm[k] -= h
        fd = (mean_teff(*xp) - mean_teff(*xm)) / (2 * h)
        assert float(grads[k]) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)
        assert np.isfinite(float(grads[k]))


# -- JAX transformations ----------------------------------------------------------------

def test_jit_and_vmap_of_evaluation(star):
    m = add_pulsation(star, 0, 2, P, AMP, teff=PulsationTeff(f_T=-3.0, psi_T=0.3, series=[[0.01, 0.2]]),
                      teff_index=0)
    eager = np.stack([teff(evaluate_pulsations(m, t)) for t in (0.0, 0.3)])
    jitted = jax.jit(lambda t: evaluate_pulsations(m, t).parameters[:, 0])
    np.testing.assert_allclose(np.asarray(jitted(0.3)), eager[1], rtol=1e-12)
    batched = jax.vmap(lambda t: evaluate_pulsations(m, t).parameters[:, 0])(jnp.array([0.0, 0.3]))
    np.testing.assert_allclose(np.asarray(batched), eager, rtol=1e-12)
    mapped = jax.lax.map(lambda t: evaluate_pulsations(m, t).parameters[:, 0], jnp.array([0.0, 0.3]))
    np.testing.assert_allclose(np.asarray(mapped), eager, rtol=1e-12)


@pytest.mark.parametrize("law", ["adiabatic", "coupling", "custom"])
def test_jit_of_whole_setup_matches_eager(star, law):
    """add_pulsation inside jit too (the fitting pattern), for each kind of law."""
    custom = lambda mesh, t, st: -0.25 * (mesh.areas / mesh.base_areas - 1.0) + st.default

    def run(f_T, t):
        spec = {"adiabatic": "adiabatic", "coupling": PulsationTeff(f_T=f_T, psi_T=0.4),
                "custom": PulsationTeff(f_T=f_T)}[law]
        m = add_pulsation(star, 0, 2, P, AMP, teff=spec, teff_index=0)
        e = evaluate_pulsations(m, t, teff_law=custom if law == "custom" else None)
        return e.parameters[:, 0]

    np.testing.assert_allclose(np.asarray(jax.jit(run)(-3.0, 0.2)), np.asarray(run(-3.0, 0.2)), rtol=1e-12)
    g = jax.jit(jax.grad(lambda f, t: jnp.sum(run(f, t) ** 2)))(-3.0, 0.2)
    assert np.isfinite(float(g))


def test_roche_under_jit(roche):
    def run(f_T, t):
        m = add_pulsation(roche, 0, 0, P, AMP, teff=PulsationTeff(f_T=f_T))
        return evaluate_pulsations(m, t).parameters[:, 0]

    np.testing.assert_allclose(np.asarray(jax.jit(run)(-3.0, 0.2)), np.asarray(run(-3.0, 0.2)), rtol=1e-12)
    grad = jax.jit(jax.grad(lambda f: jnp.mean(run(f, 0.2))))(-3.0)
    fd = (jnp.mean(run(-3.0 + 1e-6, 0.2)) - jnp.mean(run(-3.0 - 1e-6, 0.2))) / 2e-6
    assert float(grad) == pytest.approx(float(fd), rel=1e-5)


def test_grad_wrt_time(star):
    m = add_pulsation(star, 0, 0, P, AMP, teff=PulsationTeff(f_T=-3.0), teff_index=0)
    g = jax.grad(lambda t: evaluate_pulsations(m, t).parameters[0, 0])(0.3)
    expected = T0 * -3.0 * -A * 2 * np.pi / P * np.sin(2 * np.pi * 0.3 / P)
    assert float(g) == pytest.approx(expected, rel=1e-6)


# -- effective gravity --------------------------------------------------------

@pytest.fixture(scope="module")
def gstar():
    return IcosphereModel.construct(1280, 2.5, 2.0, [7000.0, 4.0], ["teff", "logg"])


@pytest.mark.parametrize("l_degree", [0, 2])
@pytest.mark.parametrize("t", [0.0, 0.03])
def test_effective_gravity_includes_pulsational_acceleration(gstar, l_degree, t):
    """dg/g = -(2 + sigma^2) xi_r / R, not the geometric -2 xi_r / R."""
    period, mass, radius, eps = 0.1, 2.0, 2.5, 1e-4
    star = gstar
    sigma2 = (2 * np.pi / (period * 86400)) ** 2 * (radius * SOLAR_RAD_M) ** 3 / (G_SI * mass * SOLAR_MASS_KG)
    m = evaluate_pulsations(add_pulsation(star, 0, l_degree, period, jnp.array([[eps, 0.0]])), t)
    c0 = np.asarray(star.centers)
    xi = np.sum((np.asarray(m.centers) - c0) * c0, axis=1) / np.linalg.norm(c0, axis=1) / radius
    dg = 10 ** (np.asarray(m.log_gs) - np.asarray(star.log_gs)) - 1
    k = np.abs(xi) > 0.3 * np.abs(xi).max()
    # facet centroids sit inside the sphere: ~1% discretisation at 1280 faces
    np.testing.assert_allclose(dg[k] / xi[k], -(2 + sigma2), rtol=2e-2)
    np.testing.assert_allclose(m.parameters[:, 1], m.log_gs)     # the atmosphere column follows
    reset = reset_pulsations(m)
    assert reset.pulsation_accelerations is None
    np.testing.assert_allclose(reset.log_gs, star.log_gs)


def test_roche_darkening_ignores_pulsational_acceleration():
    """Gravity darkening follows the static Roche gravity; log g gets the acceleration."""
    star = RocheModel.construct(320, 1.2, 1.5, 1.0, [T0, 4.4], ["teff", "logg"], separation=5.0,
                                teff_index=0)
    m = evaluate_pulsations(add_pulsation(star, 0, 0, 0.2, jnp.array([[1e-3, 0.0]])), 0.0)
    np.testing.assert_allclose(m.static_log_gs, np.log10(m._roche_g() * 100.0))
    assert not np.allclose(m.log_gs, m.static_log_gs)
    still = m._replace(pulsation_accelerations=None)
    np.testing.assert_allclose(run_darkening(m).parameters[:, 0], run_darkening(still).parameters[:, 0])
