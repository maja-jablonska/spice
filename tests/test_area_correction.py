"""correct_area_excess removes the faceted mesh's constant flux bias."""
import jax.numpy as jnp
import numpy as np
import pytest

from spice.models import IcosphereModel, correct_area_excess
from spice.models.binary import Binary, add_orbit, evaluate_orbit_at_times
from spice.models.mesh_view import get_mesh_view

DAY = 1.0 / 365.25
_DIRS = np.random.default_rng(1).normal(size=(48, 3))
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def _mean_projected_area(mesh):
    return np.mean([float(jnp.sum(get_mesh_view(mesh, jnp.asarray(d)).visible_cast_areas))
                    for d in _DIRS])


def test_default_mesh_is_uncorrected():
    m = IcosphereModel.construct(320, 1.0, 1.0, [6000.0], ["teff"])
    assert m.area_correction == 1.0
    assert float(jnp.sum(m.areas)) / (4 * np.pi) - 1 == pytest.approx(3.96e-3, rel=0.01)


@pytest.mark.parametrize("n", [320, 1280])
def test_corrected_sphere_has_the_true_area_and_flux(n):
    raw = IcosphereModel.construct(n, 1.3, 1.0, [6000.0], ["teff"])
    m = correct_area_excess(raw)
    assert float(jnp.sum(m.areas)) == pytest.approx(4 * np.pi, rel=1e-7)
    # The mean projected area of a convex body is a quarter of its surface area.
    assert abs(_mean_projected_area(raw) / (np.pi * 1.3 ** 2) - 1) > 9e-4
    assert abs(_mean_projected_area(m) / (np.pi * 1.3 ** 2) - 1) < 1e-4
    # Geometry is untouched: only the flux-carrying areas are scaled.
    np.testing.assert_array_equal(m.cast_areas, raw.cast_areas)


def test_non_icosphere_mesh_is_refused():
    m = IcosphereModel.construct(320, 1.0, 1.0, [6000.0], ["teff"])
    with pytest.raises(ValueError, match="icosphere"):
        correct_area_excess(m._replace(faces=m.faces[:300]))


def test_correction_survives_the_orbit_and_scales_eclipses_consistently():
    los = jnp.array([0.0, 0.0, -1.0])
    b1 = get_mesh_view(IcosphereModel.construct(320, 1.8, 2.0, [8000.0], ["teff"]), los)
    b2 = get_mesh_view(IcosphereModel.construct(320, 1.1, 1.0, [5500.0], ["teff"]), los)
    kw = dict(P=DAY, ecc=0.0, T=0.0, i=np.deg2rad(88.0), omega=0.0, Omega=0.0, mean_anomaly=0.0,
              reference_time=0.0, vgamma=0.0, orbit_resolution_points=500)
    times = np.linspace(0.0, 1.0, 12, endpoint=False) * DAY
    raw = evaluate_orbit_at_times(add_orbit(Binary.from_bodies(b1, b2), **kw), times)
    cor = evaluate_orbit_at_times(add_orbit(Binary.from_bodies(correct_area_excess(b1),
                                                               correct_area_excess(b2)), **kw), times)
    c = correct_area_excess(b1).area_correction
    for raw_body, cor_body in zip(raw, cor):
        raw_vis = np.array([float(jnp.sum(m.visible_cast_areas)) for m in raw_body])
        cor_vis = np.array([float(jnp.sum(m.visible_cast_areas)) for m in cor_body])
        # same eclipses, every epoch scaled by the same factor
        np.testing.assert_allclose(cor_vis, c * raw_vis, rtol=1e-12)
    assert any(float(jnp.sum(m.occluded_areas)) > 0 for m in [*raw[0], *raw[1]])
