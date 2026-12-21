"""The fused Pallas forward must reproduce the plain-JAX reference (interpret mode here), and
its custom gradient must be the true gradient of the fused forward, including the part that
flows through the wavelengths (every Doppler shift). The weights are random with reduced
shapes; the bundle-vs-reference check needs the real bundle and is not run here."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from spice.spectrum.tpayne_fast import make_fused_forward, random_weights, reference_forward

C_KMS = 299792.458
N_WL = 300                       # 2 blocks + a partial one at block 128


@pytest.fixture(scope="module")
def setup():
    W = random_weights(jax.random.PRNGKey(0), dim=64, n_layers=2, n_heads=2, dim_head=32)
    # Shortest encoding period 1e-3 (of the scaled wavelength) instead of 1e-6, so the
    # output is smooth on the scale of a few-km/s finite-difference step.
    W["periods"] = jnp.logspace(-3, 0, num=64, dtype=jnp.float64)
    log_wl = jnp.linspace(3.6, 3.8, N_WL, dtype=jnp.float64)
    params = jnp.linspace(0.2, 0.8, 10)
    return W, log_wl, params


def test_fused_forward_matches_reference_in_interpret_mode(setup):
    W, log_wl, params = setup
    ref = reference_forward(W, log_wl, 0.6, params)
    fused = make_fused_forward(W, block=128, interpret=True)(log_wl, 0.6, params)
    assert ref.shape == fused.shape == (N_WL, 2)
    np.testing.assert_allclose(np.asarray(fused), np.asarray(ref), rtol=2e-5, atol=0.0)


def _shifted(f, log_wl, v_kms, mu, params):
    # A radial velocity v moves every sampled wavelength by log10(1 + v/c).
    weights = jnp.arange(N_WL, dtype=jnp.float64)
    return jnp.sum(f(log_wl - jnp.log10(1.0 + v_kms / C_KMS), mu, params)[:, 0] * weights)


def test_fused_gradients_match_finite_differences_of_the_fused_forward(setup):
    # Not a self-comparison: the finite differences use only the fused (Pallas) forward,
    # the gradient comes from the custom VJP.
    W, log_wl, params = setup
    f = make_fused_forward(W, block=128, interpret=True)
    g_v, g_mu, g_p = jax.grad(lambda v, m, p: _shifted(f, log_wl, v, m, p), argnums=(0, 1, 2))(0.0, 0.6, params)

    def fd(fun, x, h):
        return (fun(x + h) - fun(x - h)) / (2 * h)

    fd_v = fd(lambda v: _shifted(f, log_wl, v, 0.6, params), 0.0, 5.0)
    fd_mu = fd(lambda m: _shifted(f, log_wl, 0.0, m, params), 0.6, 1e-2)
    fd_p3 = fd(lambda x: _shifted(f, log_wl, 0.0, 0.6, params.at[3].set(x)), params[3], 1e-2)
    assert abs(float(g_v)) > 0.0                      # the wavelength cotangent used to be dropped (always 0)
    np.testing.assert_allclose(float(g_v), float(fd_v), rtol=2e-2)
    np.testing.assert_allclose(float(g_mu), float(fd_mu), rtol=2e-2)
    np.testing.assert_allclose(float(g_p[3]), float(fd_p3), rtol=2e-2)


def test_fused_gradient_equals_reference_gradient_for_every_input(setup):
    W, log_wl, params = setup
    f = make_fused_forward(W, block=128, interpret=True)
    loss = lambda fun: (lambda v, m, p: _shifted(fun, log_wl, v, m, p))
    reference = lambda w, m, p: reference_forward(W, w, m, p)
    g_fus = jax.grad(loss(f), argnums=(0, 1, 2))(0.0, 0.6, params)
    g_ref = jax.grad(loss(reference), argnums=(0, 1, 2))(0.0, 0.6, params)
    for a, b in zip(g_fus, g_ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6)


def test_fused_forward_is_jittable_and_vmappable_over_mu(setup):
    W, log_wl, params = setup
    f = jax.jit(make_fused_forward(W, block=64, interpret=True))
    out = jax.vmap(lambda mu: f(log_wl, mu, params))(jnp.array([0.2, 0.9]))
    ref = jnp.stack([reference_forward(W, log_wl, mu, params) for mu in (0.2, 0.9)])
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), rtol=2e-5)
