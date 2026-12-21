"""Orbit evaluation runs epochs sequentially so out-of-eclipse epochs skip the polygon clipping."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from spice.models import IcosphereModel
from spice.models.binary import Binary, _evaluate_orbit, add_orbit, evaluate_orbit_at_times
from spice.models.mesh_view import get_mesh_view

DAY = 1.0 / 365.25


@partial(jax.jit, static_argnames=("k1", "k2", "f1", "f2"))
def _batched(binary, times, k1, k2, f1, f2):
    # The pre-1.10 path: vmap turns the occlusion cond into a select (both branches run).
    return jax.vmap(lambda t: _evaluate_orbit(binary, t, k1, k2, f1, f2))(times)


def test_sequential_epochs_match_batched_evaluation():
    los = jnp.array([0.0, 0.0, -1.0])
    b1 = get_mesh_view(IcosphereModel.construct(320, 1.8, 2.0, [8000.0], ["teff"]), los)
    b2 = get_mesh_view(IcosphereModel.construct(320, 1.1, 1.0, [5500.0], ["teff"]), los)
    binary = add_orbit(Binary.from_bodies(b1, b2), P=DAY, ecc=0.2, T=0.0, i=np.deg2rad(80.0), omega=1.0,
                       Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
                       orbit_resolution_points=2000)
    times = np.linspace(0.0, 1.0, 24, endpoint=False) * DAY
    seq1, seq2 = evaluate_orbit_at_times(binary, times)
    ref1, ref2 = _batched(binary, jnp.asarray(times), int(binary.n_neighbours1), int(binary.n_neighbours2),
                          bool(binary.occlusion_from_occluder1), bool(binary.occlusion_from_occluder2))
    seq_occ = np.array([[float(jnp.sum(m.occluded_areas)) for m in s] for s in (seq1, seq2)])
    ref_occ = np.array([np.asarray(jnp.sum(r.occluded_areas, axis=1)) for r in (ref1, ref2)])
    np.testing.assert_allclose(seq_occ, ref_occ, rtol=1e-12, atol=1e-14)
    assert np.sum(seq_occ > 0) >= 2            # eclipses are present
    assert np.sum(seq_occ == 0) >= 20          # and most epochs are out of eclipse


def test_measured_neighbour_count_gives_exact_central_eclipse():
    """A 0.7 R sphere centred on a 1 R one hides exactly 0.49 of its projected area.

    The old density estimate (k = 24 floor) left this 2.7e-4 short at 5120
    faces and 1.1e-3 short at 20480: it ignored the occluder faces' own size
    and the dense limb slivers, whose count grows with resolution.
    """
    from spice.models.binary import _choose_occlusion_search
    from spice.models.mesh_transform import transform
    from spice.models.mesh_view import resolve_occlusion

    los = jnp.array([0.0, 0.0, -1.0])
    star = get_mesh_view(IcosphereModel.construct(5120, 1.0, 1.0, [6000.0], ["teff"]), los)
    front = IcosphereModel.construct(5120, 0.7, 0.7, [4500.0], ["teff"])
    k, from_occluder = _choose_occlusion_search(star, get_mesh_view(front, los))
    front = get_mesh_view(transform(front, jnp.array([0.0, 0.0, 10.0])), los)
    hidden = resolve_occlusion(star, front, n_neighbors=k, from_occluder=from_occluder)
    fraction = float(jnp.sum(hidden.occluded_areas) / jnp.sum(star.visible_cast_areas))
    assert abs(fraction - 0.49) < 1e-6
