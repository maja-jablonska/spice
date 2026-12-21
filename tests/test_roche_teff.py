"""Intrinsic Teff of RocheModel: base_teff, override_teff, run_darkening, run_heating.

The Teff column of a gravity-darkened Roche mesh is always
``base_teff * (g**beta sum(A) / sum(A g**beta))**0.25`` for the current shape;
edits act on ``base_teff``; heating is applied last and on top of it.
"""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.models import IcosphereModel, RocheModel, correct_area_excess, run_darkening, run_heating
from spice.models.binary import Binary, add_orbit, evaluate_orbit, evaluate_orbit_at_times
from spice.models.irradiation import IrradiationSettings, mutual_irradiation
from spice.models.mesh_transform import update_parameter, update_parameters
from spice.models.roche import _darkening_scale
from spice.models.spots import add_spherical_harmonic_spot, add_spot, add_spots

DAY = 1.0 / 365.25
P = DAY
ECC = 0.3
ORBIT = dict(P=P, T=0.0, i=np.deg2rad(75.0), omega=0.0, Omega=0.0, mean_anomaly=0.0,
             reference_time=0.0, vgamma=0.0, orbit_resolution_points=2000)


def _scale(m):
    return np.asarray(_darkening_scale(m.log_gs, m.base_areas, m.roche_parameters[6]))


def _star(n=320, requiv=1.5, mass=2.0, companion=1.0, params=(8000.0, 4.0), names=("teff", "logg"), **kw):
    kw.setdefault("period", P)
    return RocheModel.construct(n, requiv, mass, companion, list(params), list(names), **kw)


def _companion(n=320, **kw):
    return _star(n, 1.0, 1.0, 2.0, (5500.0,), ("teff",), **kw)


def _assert_darkened(m, base=None, rtol=1e-12):
    """The Teff column is base_teff times the darkening factor of the mesh's own shape."""
    base = m.base_teff if base is None else base
    teff_index = int(m.roche_parameters[7])
    np.testing.assert_allclose(m.parameters[:, teff_index], np.asarray(base) * _scale(m), rtol=rtol)


def _binary(b1, b2, ecc):
    return add_orbit(Binary.from_bodies(b1, b2), ecc=ecc, **ORBIT)


@pytest.fixture(scope="module")
def star():
    return _star()


@pytest.fixture(scope="module")
def eccentric():
    return _binary(_star(), _companion(), ECC)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_uniform_base_conserves_luminosity(star):
    t = np.asarray(star.parameters[:, 0])
    a = np.asarray(star.base_areas)
    assert np.sum(a * t ** 4) / np.sum(a) == pytest.approx(8000.0 ** 4, rel=1e-12)
    assert t.max() - t.min() > 50.0                                   # really darkened


def test_per_element_teff_is_darkened_element_by_element():
    plain = _star()
    teff_map = 7000.0 + 300.0 * np.asarray(plain.d_centers)[:, 2]
    m = _star(params=np.stack([teff_map, np.full(320, 4.0)], axis=1))
    np.testing.assert_allclose(m.base_teff, teff_map, rtol=1e-14)
    _assert_darkened(m)


def test_teff_column_can_sit_anywhere():
    ref = _star()
    by_name = _star(params=(4.0, 8000.0), names=("logg", "teff"))
    by_index = _star(params=(4.0, 8000.0), names=("logg", "temperature"), teff_index=1)
    for m in (by_name, by_index):
        assert int(m.roche_parameters[7]) == 1
        np.testing.assert_allclose(m.parameters[:, 1], ref.parameters[:, 0], rtol=1e-14)
        np.testing.assert_allclose(m.parameters[:, 0], ref.parameters[:, 1], rtol=1e-14)
        e = update_parameter(m, 1, 7000.0)
        np.testing.assert_allclose(e.parameters[:, 1], ref.parameters[:, 0] * 7 / 8, rtol=1e-14)
        np.testing.assert_array_equal(e.parameters[:, 0], m.parameters[:, 0])


@pytest.mark.parametrize("beta", [None, 0.0])
def test_no_darkening_keeps_teff_uniform_but_editable(beta):
    m = _star(gravity_darkening=beta)
    np.testing.assert_allclose(m.parameters[:, 0], 8000.0, rtol=1e-14)
    np.testing.assert_allclose(m.base_teff, 8000.0, rtol=1e-14)
    np.testing.assert_allclose(update_parameter(m, "teff", 6000.0, ["teff", "logg"]).parameters[:, 0],
                               6000.0, rtol=1e-14)
    # darkening can be switched on afterwards
    _assert_darkened(run_darkening(m, beta=1.0))
    assert float(jnp.ptp(run_darkening(m, beta=1.0).parameters[:, 0])) > 50.0


def test_mesh_without_teff_column():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = _star(params=(4.0,), names=("logg",), gravity_darkening=0.0)
    assert m.base_teff is None
    np.testing.assert_array_equal(update_parameter(m, 0, 3.5).parameters[:, 0], 3.5)
    with pytest.raises(ValueError, match="Teff column"):
        run_darkening(m, beta=1.0)
    with pytest.warns(UserWarning, match="no Teff column"):
        _star(params=(4.0,), names=("logg",))


def test_base_teff_is_part_of_the_pytree(star):
    leaves, treedef = jax.tree_util.tree_flatten(star)
    assert any(leaf is star.base_teff for leaf in leaves)
    again = jax.tree_util.tree_unflatten(treedef, leaves)
    np.testing.assert_array_equal(again.base_teff, star.base_teff)
    through_jit = jax.jit(lambda m: m)(star)
    np.testing.assert_array_equal(through_jit.base_teff, star.base_teff)
    np.testing.assert_array_equal(through_jit.parameters, star.parameters)


def test_area_correction_does_not_change_the_darkening(star):
    corrected = correct_area_excess(star)
    np.testing.assert_array_equal(corrected.parameters, star.parameters)
    np.testing.assert_allclose(run_darkening(corrected).parameters, star.parameters, rtol=1e-14)


# ---------------------------------------------------------------------------
# Edits act on the intrinsic Teff
# ---------------------------------------------------------------------------

def test_non_teff_edits_leave_teff_alone(star):
    m = update_parameter(star, "logg", 3.0, ["teff", "logg"])
    np.testing.assert_array_equal(m.parameters[:, 0], star.parameters[:, 0])
    np.testing.assert_array_equal(m.base_teff, star.base_teff)
    np.testing.assert_array_equal(m.parameters[:, 1], 3.0)


def test_update_parameters_edits_teff_and_logg_together(star):
    m = update_parameters(star, ["teff", "logg"], jnp.array([7000.0, 3.5]), ["teff", "logg"])
    np.testing.assert_allclose(m.base_teff, 7000.0, rtol=1e-14)
    _assert_darkened(m)
    np.testing.assert_array_equal(m.parameters[:, 1], 3.5)


def test_per_element_update(star):
    teff_map = 7500.0 + 200.0 * np.asarray(star.d_centers)[:, 1]
    m = update_parameter(star, 0, teff_map)
    np.testing.assert_allclose(m.base_teff, teff_map, rtol=1e-14)
    _assert_darkened(m)


def test_edits_are_idempotent_and_do_not_compound(star):
    once = update_parameter(star, 0, 7000.0)
    twice = update_parameter(once, 0, 7000.0)
    np.testing.assert_allclose(twice.parameters, once.parameters, rtol=1e-14)
    # reading the column back and writing it again changes nothing but the base
    copy = update_parameter(star, 0, star.base_teff)
    np.testing.assert_allclose(copy.parameters, star.parameters, rtol=1e-14)


def _spotted(mesh, spot):
    if spot == "add_spot":
        return add_spot(mesh, np.deg2rad(60.0), 0.5, 20.0, -1500.0, 0)
    if spot == "add_spots":
        return add_spots(mesh, jnp.array([np.deg2rad(60.0), np.deg2rad(120.0)]), jnp.array([0.5, 2.0]),
                         jnp.array([20.0, 15.0]), jnp.array([-1500.0, 800.0]), jnp.array([0, 0]))
    return add_spherical_harmonic_spot(mesh, 2, 3, 400.0, 0)


@pytest.mark.parametrize("spot", ["add_spot", "add_spots", "harmonic"])
def test_every_spot_function_edits_the_base(star, spot):
    m = _spotted(star, spot)
    assert float(jnp.ptp(m.base_teff)) > 300.0
    _assert_darkened(m)
    # the spot is added to the intrinsic Teff, not the darkened column: same map as on an
    # undarkened copy of the star
    flat = _spotted(_star(gravity_darkening=0.0), spot)
    np.testing.assert_allclose(m.base_teff, flat.parameters[:, 0], rtol=1e-12)


def test_edits_on_plain_meshes_are_unchanged():
    sphere = IcosphereModel.construct(320, 1.0, 1.0, [6000.0, 4.0], ["teff", "logg"])
    assert sphere.base_teff is None
    m = update_parameter(sphere, 0, 5000.0)
    assert m.base_teff is None
    np.testing.assert_array_equal(m.parameters[:, 0], 5000.0)


def test_edits_under_jit_and_grad(star):
    f = jax.jit(lambda m, t: update_parameter(m, 0, t))
    np.testing.assert_allclose(f(star, 7000.0).parameters, update_parameter(star, 0, 7000.0).parameters,
                               rtol=1e-14)

    def column_sum(delta):
        return jnp.sum(add_spot(star, np.deg2rad(60.0), 0.5, 20.0, delta, 0).parameters[:, 0])
    h = 1.0
    fd = (column_sum(-1000.0 + h) - column_sum(-1000.0 - h)) / (2 * h)
    assert float(jax.grad(column_sum)(-1000.0)) == pytest.approx(float(fd), rel=1e-8)


def test_edits_vmap_over_temperatures(star):
    teffs = jnp.array([6000.0, 7000.0, 9000.0])
    batch = jax.vmap(lambda t: update_parameter(star, 0, t).parameters[:, 0])(teffs)
    for t, row in zip(teffs, batch):
        np.testing.assert_allclose(row, star.parameters[:, 0] * float(t) / 8000.0, rtol=1e-14)


# ---------------------------------------------------------------------------
# Orbits
# ---------------------------------------------------------------------------

PHASES = (0.0, 0.2, 0.5, 0.8)


@pytest.mark.parametrize("phase", PHASES)
def test_eccentric_epochs_conserve_luminosity(eccentric, phase):
    b1, b2 = evaluate_orbit(eccentric, phase * P)
    for body, teff in ((b1, 8000.0), (b2, 5500.0)):
        _assert_darkened(body)
        a = np.asarray(body.base_areas)
        t = np.asarray(body.parameters[:, 0])
        assert np.sum(a * t ** 4) / np.sum(a) == pytest.approx(teff ** 4, rel=1e-12)


def test_darkening_contrast_follows_the_tides(eccentric):
    """At periastron the star is more distorted, so its Teff spread is larger."""
    peri, _ = evaluate_orbit(eccentric, 0.0)
    apo, _ = evaluate_orbit(eccentric, 0.5 * P)
    assert float(jnp.ptp(peri.parameters[:, 0])) > 1.2 * float(jnp.ptp(apo.parameters[:, 0]))


@pytest.mark.parametrize("ecc", [0.0, ECC])
def test_edits_before_and_after_add_orbit_agree(ecc):
    def spot(m):
        return update_parameter(add_spot(m, np.deg2rad(70.0), 1.0, 25.0, -1200.0, 0), "logg", 3.9,
                                ["teff", "logg"])
    before = _binary(spot(_star()), _companion(), ecc)
    plain = _binary(_star(), _companion(), ecc)
    after = plain._replace(body1=spot(plain.body1))
    for phase in (0.1, 0.6):
        e_before, _ = evaluate_orbit(before, phase * P)
        e_after, _ = evaluate_orbit(after, phase * P)
        np.testing.assert_allclose(e_after.parameters[:, 0], e_before.parameters[:, 0], rtol=1e-12)
        np.testing.assert_allclose(e_after.base_teff, e_before.base_teff, rtol=1e-12)


def test_circular_epochs_keep_the_column(eccentric):
    binary = _binary(add_spot(_star(), np.deg2rad(70.0), 1.0, 25.0, -1200.0, 0), _companion(), 0.0)
    for phase in PHASES:
        b1, _ = evaluate_orbit(binary, phase * P)
        np.testing.assert_allclose(b1.parameters[:, 0], binary.body1.parameters[:, 0], rtol=1e-12)


def test_run_darkening_beta_persists_through_eccentric_epochs():
    binary = _binary(run_darkening(_star(), beta=1.0), run_darkening(_companion(), beta=0.0), ECC)
    ref = _binary(_star(gravity_darkening=1.0), _companion(gravity_darkening=0.0), ECC)
    for phase in (0.0, 0.5):
        b1, b2 = evaluate_orbit(binary, phase * P)
        r1, r2 = evaluate_orbit(ref, phase * P)
        assert float(b1.roche_parameters[6]) == 1.0
        np.testing.assert_allclose(b1.parameters, r1.parameters, rtol=1e-12)
        np.testing.assert_allclose(b2.parameters[:, 0], 5500.0, rtol=1e-12)


def test_override_teff_is_never_touched_along_the_orbit():
    base = _star()
    teff_map = 7000.0 + 500.0 * np.asarray(base.d_centers)[:, 0]
    b1 = _star(params=np.stack([teff_map, np.full(320, 4.0)], axis=1), override_teff=True)
    binary = _binary(b1, _companion(), ECC)
    loggs = []
    for phase in PHASES:
        e1, _ = evaluate_orbit(binary, phase * P)
        np.testing.assert_array_equal(e1.parameters[:, 0], teff_map)
        assert e1.base_teff is None
        loggs.append(np.asarray(e1.parameters[:, 1]))
    assert np.ptp([lg.min() for lg in loggs]) > 1e-3                 # log g still changes


def test_many_epochs_match_single_epochs(eccentric):
    spotted = eccentric._replace(body1=add_spot(eccentric.body1, np.deg2rad(70.0), 1.0, 25.0, -1200.0, 0))
    times = np.array(PHASES) * P
    many1, many2 = evaluate_orbit_at_times(spotted, times)
    for t, m1, m2 in zip(times, many1, many2):
        s1, s2 = evaluate_orbit(spotted, t)
        np.testing.assert_allclose(m1.parameters, s1.parameters, rtol=1e-12)
        np.testing.assert_allclose(m2.parameters, s2.parameters, rtol=1e-12)
        np.testing.assert_allclose(m1.base_teff, spotted.body1.base_teff, rtol=1e-14)


def test_epoch_teff_gradients_match_finite_differences(eccentric):
    """d(epoch Teff)/d(intrinsic Teff, spot depth, beta) through the eccentric re-shaping."""
    def epoch_column(teff, delta, beta):
        b1 = run_darkening(add_spot(update_parameter(eccentric.body1, 0, teff), np.deg2rad(70.0), 1.0,
                                    25.0, delta, 0), beta=beta)
        e1, _ = evaluate_orbit(eccentric._replace(body1=b1), 0.3 * P)
        return jnp.sum(e1.base_areas * e1.parameters[:, 0] ** 4) / 1e15 + e1.parameters[0, 0]
    x0 = (8000.0, -1200.0, 0.5)
    grads = jax.grad(epoch_column, argnums=(0, 1, 2))(*x0)
    for k, h in enumerate((0.5, 0.5, 1e-4)):
        lo, hi = list(x0), list(x0)
        lo[k] -= h
        hi[k] += h
        fd = (epoch_column(*hi) - epoch_column(*lo)) / (2 * h)
        assert float(grads[k]) == pytest.approx(float(fd), rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------------------
# run_darkening
# ---------------------------------------------------------------------------

def test_run_darkening_defaults_are_a_no_op(star):
    np.testing.assert_allclose(run_darkening(star).parameters, star.parameters, rtol=1e-14)


def test_run_darkening_per_element_base(star):
    teff_map = 7000.0 + 400.0 * np.asarray(star.d_centers)[:, 2]
    m = run_darkening(star, base_teff=teff_map)
    np.testing.assert_allclose(m.base_teff, teff_map, rtol=1e-14)
    _assert_darkened(m)


def test_run_darkening_under_jit_and_vmap(star):
    f = jax.jit(run_darkening)
    np.testing.assert_allclose(f(star, 1.0, 7000.0).parameters, run_darkening(star, 1.0, 7000.0).parameters,
                               rtol=1e-14)
    spreads = jax.vmap(lambda b: jnp.ptp(run_darkening(star, b).parameters[:, 0]))(jnp.array([0.0, 0.3, 1.0]))
    assert float(spreads[0]) < 1e-9 and 0 < float(spreads[1]) < float(spreads[2])


def test_run_darkening_rejects_non_roche_meshes():
    with pytest.raises(ValueError, match="RocheModel"):
        run_darkening(IcosphereModel.construct(320, 1.0, 1.0, [6000.0], ["teff"]), beta=1.0)


# ---------------------------------------------------------------------------
# run_heating
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def close_pair():
    b1 = _star(requiv=1.8, params=(9000.0,), names=("teff",))
    b2 = _companion()
    binary = _binary(b1, b2, 0.0)
    return evaluate_orbit(binary, 0.25 * P)


HEAT = dict(albedo1=1.0, albedo2=0.6, n_iterations=2)


def test_run_heating_settings_equal_keywords(close_pair):
    by_kw = run_heating(*close_pair, **HEAT)
    by_settings = run_heating(*close_pair, IrradiationSettings(teff_index1=0, teff_index2=0, **HEAT))
    for a, b in zip(by_kw, by_settings):
        np.testing.assert_allclose(a.parameters, b.parameters, rtol=1e-12)
    with pytest.raises(ValueError, match="not both"):
        run_heating(*close_pair, IrradiationSettings(teff_index1=0), albedo1=1.0)


def test_heating_keeps_the_base_and_run_darkening_undoes_it(close_pair):
    h1, h2 = run_heating(*close_pair, **HEAT)
    np.testing.assert_array_equal(h2.base_teff, close_pair[1].base_teff)
    assert float(jnp.max(h2.parameters[:, 0] - close_pair[1].parameters[:, 0])) > 10.0
    # the heated side is the one facing the companion
    toward = np.asarray(close_pair[0].center - close_pair[1].center)
    hottest = int(jnp.argmax(h2.parameters[:, 0] - close_pair[1].parameters[:, 0]))
    assert np.dot(np.asarray(h2.d_centers)[hottest], toward) > 0
    np.testing.assert_allclose(run_darkening(h2).parameters, close_pair[1].parameters, rtol=1e-12)


def test_edits_after_heating_drop_the_heat(close_pair):
    """Documented order: edit first, heat last."""
    _, h2 = run_heating(*close_pair, **HEAT)
    edited = update_parameter(h2, 0, 5000.0)
    np.testing.assert_allclose(edited.parameters[:, 0], close_pair[1].parameters[:, 0] * 5000.0 / 5500.0,
                               rtol=1e-12)


def test_run_heating_mixed_roche_and_sphere(close_pair):
    sphere = IcosphereModel.construct(320, 1.0, 1.0, [4.0, 5500.0], ["logg", "teff"])
    sphere = sphere._replace(center=close_pair[1].center)
    h1, h2 = run_heating(close_pair[0], sphere, teff_index2=1, **HEAT)
    r1, r2 = mutual_irradiation(close_pair[0], sphere, 0, 1, **HEAT)
    np.testing.assert_allclose(h1.parameters, r1.parameters, rtol=1e-12)
    np.testing.assert_allclose(h2.parameters, r2.parameters, rtol=1e-12)
    with pytest.raises(ValueError, match="teff_index1"):
        run_heating(sphere, close_pair[0], **HEAT)


def test_run_heating_override_mesh_heats_the_column_as_is(close_pair):
    b1 = close_pair[0]
    fixed = b1._replace(base_teff=None)              # what an override_teff mesh looks like
    fixed = fixed._replace(parameters=fixed.parameters.at[:, 0].set(9000.0))
    h1, _ = run_heating(fixed, close_pair[1], **HEAT)
    r1, _ = mutual_irradiation(fixed, close_pair[1], 0, 0, **HEAT)
    np.testing.assert_allclose(h1.parameters, r1.parameters, rtol=1e-12)


def test_run_heating_under_jit(close_pair):
    f = jax.jit(lambda a, b: run_heating(a, b, teff_index1=0, teff_index2=0, **HEAT))
    for a, b in zip(f(*close_pair), run_heating(*close_pair, **HEAT)):
        np.testing.assert_allclose(a.parameters, b.parameters, rtol=1e-10)


def test_evaluate_orbit_irradiation_equals_run_heating():
    binary = _binary(add_spot(_star(requiv=1.8), np.deg2rad(80.0), 0.0, 25.0, -1000.0, 0), _companion(), ECC)
    settings = IrradiationSettings(teff_index1=0, teff_index2=0, **HEAT)
    times = np.array([0.0, 0.4]) * P
    many1, many2 = evaluate_orbit_at_times(binary, times, irradiation=settings)
    for t, m1, m2 in zip(times, many1, many2):
        h1, h2 = run_heating(*evaluate_orbit(binary, t), settings)
        o1, o2 = evaluate_orbit(binary, t, irradiation=settings)
        for got in ((m1, m2), (o1, o2)):
            np.testing.assert_allclose(got[0].parameters, h1.parameters, rtol=1e-10)
            np.testing.assert_allclose(got[1].parameters, h2.parameters, rtol=1e-10)


def test_run_heating_albedo_gradient(close_pair):
    def heat(albedo):
        _, h2 = run_heating(*close_pair, albedo1=1.0, albedo2=albedo, n_iterations=2)
        return jnp.sum(h2.parameters[:, 0])
    h = 1e-4
    fd = (heat(0.6 + h) - heat(0.6 - h)) / (2 * h)
    assert float(jax.grad(heat)(0.6)) == pytest.approx(float(fd), rel=1e-6)
    assert float(fd) < 0                                              # more albedo, less heating
