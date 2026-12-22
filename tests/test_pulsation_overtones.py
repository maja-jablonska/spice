"""Several pulsation modes sharing (l, m) with different periods (overtones)."""
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.models import IcosphereModel
from spice.models.mesh_transform import (add_pulsation, add_pulsations, add_rotation,
                                         evaluate_pulsations, reset_pulsations)

P0, P1 = 5.0, 3.5                                     # fundamental, first overtone (P1/P0 0.70)


def _star(**kw):
    return IcosphereModel.construct(500, 40.0, 5.0, jnp.array([6000.0, 2.0]),
                                    ["teff", "logg"], **kw)


def _amp(a, n_terms=1):
    return jnp.zeros((3, n_terms, 2)).at[0, 0, 0].set(a)


def _fields(m):
    return (np.asarray(m.vertices_pulsation_offsets), np.asarray(m.pulsation_velocities),
            np.asarray(m.area_pulsation_offsets))


def test_double_mode_radial_equals_sum_of_single_modes():
    star = _star()
    both = add_pulsation(add_pulsation(star, 0, 0, P0, _amp(0.04)), 0, 0, P1, _amp(0.02))
    assert int(np.sum(np.isfinite(np.asarray(both.pulsation_periods)))) == 2
    f0 = add_pulsation(star, 0, 0, P0, _amp(0.04))
    f1 = add_pulsation(star, 0, 0, P1, _amp(0.02))
    for t in (0.0, 1.3, 7.9):
        vb, wb, _ = _fields(evaluate_pulsations(both, t))
        v0, w0, _ = _fields(evaluate_pulsations(f0, t))
        v1, w1, _ = _fields(evaluate_pulsations(f1, t))
        np.testing.assert_allclose(vb, v0 + v1, atol=1e-12)
        np.testing.assert_allclose(wb, w0 + w1, atol=1e-10)


def test_add_pulsations_takes_overtones_in_one_call():
    star = _star()
    one_by_one = add_pulsation(add_pulsation(star, 0, 0, P0, _amp(0.04)), 0, 0, P1, _amp(0.02))
    batch = add_pulsations(star, jnp.array([0, 0]), jnp.array([0, 0]), jnp.array([P0, P1]),
                           jnp.stack([_amp(0.04), _amp(0.02)]))
    np.testing.assert_allclose(_fields(evaluate_pulsations(batch, 2.2))[0],
                               _fields(evaluate_pulsations(one_by_one, 2.2))[0], atol=1e-12)


def test_non_radial_overtones_with_travelling_and_tilt():
    star = add_rotation(_star(), 20.0)
    kw = dict(pulsation_axes=jnp.array([1.0, 0.0, 0.0]), pulsation_angles=25.0,
              travelling="prograde")
    amp = jnp.zeros((3, 1, 2)).at[0, 0, 0].set(0.01).at[1, 0, 0].set(0.005)
    both = add_pulsation(add_pulsation(star, 2, 3, 0.4, amp, **kw), 2, 3, 0.31, 0.5 * amp, **kw)
    a = add_pulsation(star, 2, 3, 0.4, amp, **kw)
    b = add_pulsation(star, 2, 3, 0.31, 0.5 * amp, **kw)
    t = 0.17
    vb, wb, _ = _fields(evaluate_pulsations(both, t))
    va, wa, _ = _fields(evaluate_pulsations(a, t))
    v2, w2, _ = _fields(evaluate_pulsations(b, t))
    np.testing.assert_allclose(vb, va + v2, atol=1e-12)
    np.testing.assert_allclose(wb, wa + w2, atol=1e-10)


def test_same_period_still_replaces_without_warning():
    star = _star()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = add_pulsation(add_pulsation(star, 0, 0, P0, _amp(0.04)), 0, 0, P0, _amp(0.01))
    assert int(np.sum(np.isfinite(np.asarray(m.pulsation_periods)))) == 1
    np.testing.assert_allclose(_fields(evaluate_pulsations(m, 1.0))[0],
                               _fields(evaluate_pulsations(add_pulsation(star, 0, 0, P0, _amp(0.01)), 1.0))[0],
                               atol=1e-14)


def test_adding_beside_an_existing_mode_warns_once_and_reset_clears():
    m = add_pulsation(_star(), 0, 0, P0, _amp(0.04))
    with pytest.warns(UserWarning, match="added alongside"):
        add_pulsation(m, 0, 0, P1, _amp(0.02))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        add_pulsation(reset_pulsations(m), 0, 0, P1, _amp(0.02))


def test_full_mesh_raises_and_max_modes_adds_room():
    small = _star(max_pulsation_mode=1)                # one slot: l = 0 only
    m = add_pulsation(small, 0, 0, P0, _amp(0.04))
    with pytest.raises(ValueError, match="max_modes"):
        add_pulsation(m, 0, 0, P1, _amp(0.02))
    roomy = _star(max_pulsation_mode=1, max_modes=3)
    assert roomy.pulsation_periods.shape == (3,)
    m = add_pulsations(roomy, jnp.zeros(3, int), jnp.zeros(3, int), jnp.array([P0, P1, 2.8]),
                       jnp.stack([_amp(0.04), _amp(0.02), _amp(0.01)]))
    assert int(np.sum(np.isfinite(np.asarray(m.pulsation_periods)))) == 3


def test_gradient_through_both_periods_matches_finite_differences():
    star = _star()

    def mean_radius(periods, t=1.7):
        m = add_pulsations(star, jnp.array([0, 0]), jnp.array([0, 0]), periods,
                           jnp.stack([_amp(0.04), _amp(0.02)]))
        return jnp.mean(evaluate_pulsations(m, t).area_pulsation_offsets)

    p = jnp.array([P0, P1])
    g = jax.grad(mean_radius)(p)
    eps = 1e-6
    fd = np.array([(mean_radius(p.at[i].add(eps)) - mean_radius(p.at[i].add(-eps))) / (2 * eps)
                   for i in range(2)])
    assert np.all(np.abs(np.asarray(g)) > 0)
    np.testing.assert_allclose(np.asarray(g), fd, rtol=1e-5)


def test_jit_add_and_evaluate_overtones():
    star = _star()

    @jax.jit
    def run(periods, t):                               # (l, m) are discrete: kept concrete
        m = add_pulsations(star, np.array([0, 0]), np.array([0, 0]), periods,
                           jnp.stack([_amp(0.04), _amp(0.02)]))
        return evaluate_pulsations(m, t).vertices_pulsation_offsets

    eager = add_pulsation(add_pulsation(star, 0, 0, P0, _amp(0.04)), 0, 0, P1, _amp(0.02))
    np.testing.assert_allclose(np.asarray(run(jnp.array([P0, P1]), 2.0)),
                               _fields(evaluate_pulsations(eager, 2.0))[0], atol=1e-12)


def test_jitted_full_mesh_add_warns_and_replace_keeps_the_other_mode():
    star = _star(max_pulsation_mode=1, max_modes=2)
    full = add_pulsations(star, jnp.zeros(2, int), jnp.zeros(2, int), jnp.array([P0, P1]),
                          jnp.stack([_amp(0.04), _amp(0.02)]))

    @jax.jit
    def add_new(mesh, periods):
        return add_pulsations(mesh, np.array([0]), np.array([0]), periods, _amp(0.01)[None])

    with pytest.warns(UserWarning, match="overwrites the last slot"):
        overwritten = add_new(full, jnp.array([2.8]))
        jax.block_until_ready(overwritten.pulsation_periods)
        jax.effects_barrier()
    periods = np.asarray(overwritten.pulsation_periods)
    assert np.any(np.isclose(periods, P0))
    assert np.any(np.isclose(periods, 2.8))
    assert not np.any(np.isclose(periods, P1))

    @jax.jit
    def replace(mesh, periods, amp):
        return add_pulsations(mesh, np.array([0]), np.array([0]), periods, amp[None])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        replaced = replace(full, jnp.array([P0]), _amp(0.03))
        jax.block_until_ready(replaced.pulsation_periods)
        jax.effects_barrier()
    periods = np.asarray(replaced.pulsation_periods)
    assert np.any(np.isclose(periods, P0))
    assert np.any(np.isclose(periods, P1))
    assert int(np.sum(np.isfinite(periods))) == 2

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        replaced_last = replace(full, jnp.array([P1]), _amp(0.015))
        jax.block_until_ready(replaced_last.pulsation_periods)
        jax.effects_barrier()
    periods = np.asarray(replaced_last.pulsation_periods)
    assert np.any(np.isclose(periods, P0))
    assert np.any(np.isclose(periods, P1))
    assert int(np.sum(np.isfinite(periods))) == 2
