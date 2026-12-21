"""Hybrid precision keeps wavelength-conditioned aemu math in float64.

Meshes and the network stay float32. Doppler shifts are evaluated in the
wavelength dtype, so a float32 velocity does not round the log-wavelength
shift before a float64 emulator sees it.
"""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

from spice.models import IcosphereModel
from spice.models.mesh_transform import add_rotation, transform
from spice.models.mesh_view import resolve_occlusion
from spice.models.spots import add_spherical_harmonic_spot, add_spot
from spice.models.utils import spherical_harmonic, spherical_harmonic_complex
from spice.spectrum.spectrum import apply_vrad_log, simulate_observed_flux
from spice.spectrum.tpayne_fast import hybrid_reference_forward, random_weights, reference_forward
from spice.utils import dtypes
from spice.utils.dtypes import (
    disable_hybrid_precision,
    enable_hybrid_precision,
    float_dtype,
    hybrid_precision_enabled,
    wavelength_dtype,
    wavelength_offload_enabled,
)


@pytest.fixture(autouse=True)
def _restore_hybrid_precision():
    disable_hybrid_precision()
    dtypes._hybrid_warning_issued = False
    dtypes._mac_gpu_cache = None
    yield
    disable_hybrid_precision()
    dtypes._hybrid_warning_issued = False
    dtypes._mac_gpu_cache = None


def test_hybrid_precision_stays_off_without_a_mac_gpu():
    if dtypes._mac_gpu_present() and dtypes._default_device_cannot_run_float64():
        pytest.skip("default device cannot run float64")
    assert not hybrid_precision_enabled()
    assert float_dtype() == jnp.float64


def test_hybrid_precision_requires_x64():
    was_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(ValueError, match="jax_enable_x64"):
            enable_hybrid_precision()
    finally:
        jax.config.update("jax_enable_x64", was_x64)
        disable_hybrid_precision()


def test_hybrid_precision_mesh_is_float32_and_wavelengths_stay_float64():
    enable_hybrid_precision()
    assert hybrid_precision_enabled()
    assert float_dtype() == jnp.float32
    assert wavelength_dtype() == jnp.float64

    mesh = IcosphereModel.construct(100, 1.0, 1.0, [5700.0, 4.4], ["teff", "logg"])
    assert mesh.d_centers.dtype == jnp.float32
    assert mesh.parameters.dtype == jnp.float32
    rotated = add_rotation(mesh, 20.0)
    assert rotated.d_centers.dtype == jnp.float32
    assert rotated.rotation_velocities.dtype == jnp.float32
    assert rotated.parameters.dtype == jnp.float32
    assert rotated.log_gs.dtype == jnp.float32
    from spice.models.mesh_transform import evaluate_pulsations
    pulsed = evaluate_pulsations(rotated, 0.1)
    assert pulsed.pulsation_velocities.dtype == jnp.float32
    assert pulsed.center_pulsation_offsets.dtype == jnp.float32
    spotted = add_spot(rotated, 0.8, 0.3, 15.0, -400.0, 0)
    assert spotted.parameters.dtype == jnp.float32
    assert spotted.cast_areas.dtype == jnp.float32
    harmonic = add_spherical_harmonic_spot(rotated, 1, 2, 50.0, 0)
    assert harmonic.parameters.dtype == jnp.float32
    assert spherical_harmonic(1, 2, rotated.d_centers).dtype == jnp.float32
    assert spherical_harmonic_complex(1, 2, rotated.d_centers).dtype == jnp.complex64
    companion = transform(
        IcosphereModel.construct(80, 0.3, 0.3, [4000.0, 4.6], ["teff", "logg"]),
        jnp.array([0.0, 0.0, 2.5], dtype=jnp.float32),
    )
    occluded = resolve_occlusion(mesh, companion, 20)
    assert occluded.occluded_areas.dtype == jnp.float32
    assert occluded.visible_cast_areas.dtype == jnp.float32


def test_doppler_shift_uses_wavelength_precision():
    log_wl = jnp.linspace(3.7, 3.71, 16, dtype=jnp.float64)
    v64 = jnp.asarray(19.49038407223729, dtype=jnp.float64)
    v32 = v64.astype(jnp.float32)

    shifted64 = apply_vrad_log(log_wl, v64)
    shifted32 = apply_vrad_log(log_wl, v32)
    assert shifted64.dtype == jnp.float64
    assert shifted32.dtype == jnp.float64
    # Promoting the float32 velocity keeps the log shift itself in float64.
    # The remaining difference is only the float32 velocity value.
    np.testing.assert_allclose(
        np.asarray(shifted32), np.asarray(shifted64), rtol=0.0, atol=2e-12
    )

    # The previous mixed rule computed log10(1 + v/c) in float32 first.
    old = log_wl - jnp.log10(v32 / 299792.458 + 1).astype(log_wl.dtype)
    assert float(jnp.max(jnp.abs(old - shifted64))) > 1e-9


def test_hybrid_synthesis_matches_float64_mesh_for_smooth_intensity():
    wavelengths = jnp.linspace(5000.0, 5100.0, 32, dtype=jnp.float64)
    log_wl = jnp.log10(wavelengths)

    def intensity(log_wavelengths, mu, params):
        wave = jnp.power(10.0, log_wavelengths)
        continuum = 1.0e6 * (wave / 5000.0) ** -2
        line = continuum * (1.0 - 0.4 * jnp.exp(-0.5 * ((wave - 5050.0) / 0.4) ** 2))
        scale = 0.5 + 0.5 * mu
        return jnp.stack([line * scale, continuum * scale], axis=-1)

    params = [5700.0, 4.4]
    mesh64 = IcosphereModel.construct(100, 1.0, 1.0, params, ["teff", "logg"])
    flux64 = simulate_observed_flux(intensity, mesh64, log_wl, chunk_size=64)

    enable_hybrid_precision()
    mesh32 = IcosphereModel.construct(100, 1.0, 1.0, params, ["teff", "logg"])
    assert mesh32.d_centers.dtype == jnp.float32
    flux_hybrid = simulate_observed_flux(intensity, mesh32, log_wl, chunk_size=64)
    np.testing.assert_allclose(
        np.asarray(flux_hybrid), np.asarray(flux64), rtol=2e-5, atol=0.0
    )


def test_mac_gpu_enables_hybrid_precision_and_warns(monkeypatch):
    monkeypatch.setattr(dtypes, "_mac_gpu_present", lambda: True)
    monkeypatch.setattr(dtypes, "_default_device_cannot_run_float64", lambda: False)
    with pytest.warns(UserWarning, match="Mac GPU"):
        assert not hybrid_precision_enabled()
    assert float_dtype() == jnp.float64
    enable_hybrid_precision()
    assert hybrid_precision_enabled()
    assert float_dtype() == jnp.float32
    assert wavelength_dtype() == jnp.float64


def test_default_device_without_float64_enables_hybrid(monkeypatch):
    monkeypatch.setattr(dtypes, "_mac_gpu_present", lambda: True)
    monkeypatch.setattr(dtypes, "_default_device_cannot_run_float64", lambda: True)
    monkeypatch.setattr(dtypes, "cpu_device", lambda: object())
    with pytest.warns(UserWarning, match="float64"):
        assert hybrid_precision_enabled()
    assert float_dtype() == jnp.float32


def test_mac_gpu_without_x64_warns_and_stays_off(monkeypatch):
    monkeypatch.setattr(dtypes, "_mac_gpu_present", lambda: True)
    was_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.warns(UserWarning, match="jax_enable_x64"):
            assert not hybrid_precision_enabled()
        assert float_dtype() == jnp.float32
    finally:
        jax.config.update("jax_enable_x64", was_x64)
        disable_hybrid_precision()


def test_offload_helpers_see_tracers_and_keep_float64_on_cpu():
    from spice.utils.dtypes import (
        call_with_cpu_float64,
        put_tree,
        tree_has_tracer,
    )

    assert not tree_has_tracer(jnp.ones(3))
    traced = jax.make_jaxpr(lambda x: tree_has_tracer(x))(jnp.ones(3))
    assert traced is not None

    def add_one(x):
        return x + 1

    out = call_with_cpu_float64(add_one, jnp.asarray(1.0))
    assert float(out) == 2.0
    jitted = jax.jit(lambda x: call_with_cpu_float64(add_one, x))
    assert float(jitted(jnp.asarray(1.0))) == 2.0

    cpu = jax.devices("cpu")[0]
    placed = put_tree({"w": jnp.ones(2, dtype=jnp.float64)}, cpu)
    assert placed["w"].dtype == jnp.float64


def test_hybrid_reference_forward_matches_reference_on_cpu():
    weights = random_weights(jax.random.PRNGKey(1), dim=32, n_layers=2, n_heads=2, dim_head=16)
    weights["periods"] = jnp.logspace(-3, 0, num=32, dtype=jnp.float64)
    log_wl = jnp.linspace(3.6, 3.8, 24, dtype=jnp.float64)
    params = jnp.linspace(0.2, 0.8, 10, dtype=jnp.float32)

    enable_hybrid_precision()
    # CPU-only processes keep the ordinary reference path.
    assert not wavelength_offload_enabled()
    ref = reference_forward(weights, log_wl, 0.7, params)
    hybrid = hybrid_reference_forward(weights, log_wl, 0.7, params)
    np.testing.assert_allclose(np.asarray(hybrid), np.asarray(ref), rtol=0.0, atol=0.0)
