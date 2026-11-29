"""SPICE irradiation on PHOEBE-imported (Roche) meshes against PHOEBE's own heating."""
import numpy as np
import pytest

from tests.phoebe_helpers import import_phoebe_or_skip

phoebe = import_phoebe_or_skip()

import jax.numpy as jnp  # noqa: E402

from spice.models import PhoebeModel, mutual_irradiation  # noqa: E402
from spice.models.irradiation import mesh_normals, mesh_physical_areas  # noqa: E402
from spice.models.phoebe_utils import Component, PhoebeConfig  # noqa: E402

LD = ("logarithmic", [0.45, 0.2])


@pytest.fixture(scope="module")
def roche_pair():
    """A close, tidally distorted A+K pair, with and without PHOEBE's irradiation."""
    phoebe.logger(clevel="ERROR")
    b = phoebe.default_binary()
    b.set_value("period@binary", 0.8)
    b.set_value("q", 0.5)
    b.set_value("sma@binary", 5.0)
    b.set_value("requiv@primary", 1.6)
    b.set_value("requiv@secondary", 0.9)
    b.set_value("teff@primary", 9000.0)
    b.set_value("teff@secondary", 4500.0)
    b.set_value_all("distortion_method", "roche")
    b.set_value_all("ntriangles", 1500)
    b.set_value_all("gravb_bol", 0.0)
    b.set_value_all("ld_mode_bol", "manual")
    b.set_value_all("ld_func_bol", LD[0])
    b.set_value_all("ld_coeffs_bol", LD[1])
    b.set_value("irrad_frac_refl_bol@primary", 1.0)
    b.set_value("irrad_frac_refl_bol@secondary", 0.6)
    t = 0.2
    b.add_dataset("mesh", compute_times=[t], dataset="mesh01",
                  columns=["us", "vs", "ws", "vus", "vvs", "vws", "mus", "visibilities",
                           "areas", "teffs", "loggs", "nus", "nvs", "nws"])
    b.run_compute(irrad_method="none", ltte=False, model="noirr")
    models = [PhoebeModel.construct(PhoebeConfig(b, mesh_dataset_name="mesh01"), t, component=c)
              for c in (Component.PRIMARY, Component.SECONDARY)]
    b.run_compute(irrad_method="wilson", ltte=False, model="wilson")
    heated = [np.asarray(b.get_value("teffs", dataset="mesh01", component=c, model="wilson",
                                     context="model")) for c in ("primary", "secondary")]
    normals = [np.stack([np.asarray(b.get_value(q, dataset="mesh01", component=c, model="noirr",
                                                context="model")) for q in ("nus", "nvs", "nws")], 1)
               for c in ("primary", "secondary")]
    areas = [np.asarray(b.get_value("areas", dataset="mesh01", component=c, model="noirr",
                                    context="model")) for c in ("primary", "secondary")]
    return models, heated, normals, areas


def test_geometric_normals_and_areas_match_phoebe(roche_pair):
    models, _, normals, areas = roche_pair
    for m, n, a in zip(models, normals, areas):
        ours = np.asarray(mesh_normals(m))
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        assert np.median(np.sum(ours * n, axis=1)) > 0.9999
        np.testing.assert_allclose(np.asarray(mesh_physical_areas(m)), a, rtol=1e-6)


def test_roche_heating_matches_phoebe(roche_pair):
    models, heated, _, areas = roche_pair
    h1, h2 = mutual_irradiation(models[0], models[1], 0, albedo1=0.0, albedo2=0.4,
                                ld_law1=LD[0], ld_coeffs1=LD[1], reflection="wilson")
    t0 = np.asarray(models[1].parameters[:, 0])
    ours, theirs = np.asarray(h2.parameters[:, 0]), heated[1]
    assert theirs.max() - t0.max() > 300.0          # a strong reflection effect
    power = lambda t: np.sum(areas[1] * (t ** 4 - t0 ** 4))
    assert power(ours) == pytest.approx(power(theirs), rel=5e-3)
    assert np.sqrt(np.average((ours - theirs) ** 2, weights=areas[1])) < 10.0
