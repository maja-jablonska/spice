"""Energy budget of an irradiated pair, measured from outside.

The radiosity solver says how much light each star intercepts (E) and
re-emits (J). Independently of that solver, this script views the heated pair
from N directions spread evenly over the sphere, resolves the mutual
occlusion with SPICE's synthesis geometry, and integrates the escaping
bolometric power:

    L_escape = (4 pi / N) sum_directions sum_elements (sigma T^4 / pi) * visible_cast_area

Light that one star sends into the other is blocked from every observer, so
energy conservation requires

    L_escape = L1_int + L2_int - sum_k albedo_k * P_k,     P_k = sum_i A_i E_i (power intercepted by k)

(the absorbed share of P_k is re-emitted and escapes; the albedo share is
lost). Without irradiation, L_escape = L1_int + L2_int - P1 - P2 instead.
Mean projected area of a closed convex polyhedron is exactly a quarter of its
surface area (Cauchy), so the sphere average is limited only by the number
of directions and the occlusion clipping.

    python energy_budget.py --n-mesh 1280 --n-directions 2000
"""
import argparse
import json
import os

import numpy as np


def fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    z = 1.0 - 2.0 * k / n
    phi = np.pi * (1.0 + 5 ** 0.5) * k
    r = np.sqrt(1.0 - z ** 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from spice.constants import SIGMA_SB_CGS
    from spice.models import IcosphereModel, mutual_irradiation
    from spice.models.irradiation import mesh_physical_areas
    from spice.models.mesh_transform import transform
    from spice.models.mesh_view import get_mesh_view, resolve_occlusion

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-mesh", type=int, default=1280)
    p.add_argument("--n-directions", type=int, default=2000)
    p.add_argument("--separation", type=float, default=3.0)
    p.add_argument("--n-neighbours", type=int, default=64)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    hot = IcosphereModel.construct(args.n_mesh, 1.2, 1.5, [8000.0], ["Teff"])
    cool = transform(IcosphereModel.construct(args.n_mesh, 1.0, 1.0, [5000.0], ["Teff"]),
                     jnp.array([0.0, 0.0, args.separation]))
    albedo = (0.2, 0.5)
    cases = {
        "no irradiation": None,
        "local heating": dict(redistribution1=(0.0, 0.0), redistribution2=(0.0, 0.0)),
        "mixed redistribution": dict(redistribution1=(0.2, 0.3), redistribution2=(0.3, 0.5)),
    }
    dirs = jnp.asarray(fibonacci_sphere(args.n_directions))

    def escaping_power(m1, m2):
        def one(los):
            a = get_mesh_view(m1, los)
            b = get_mesh_view(m2, los)
            a2 = resolve_occlusion(a, b, args.n_neighbours)
            b2 = resolve_occlusion(b, a, args.n_neighbours)
            return sum(jnp.sum(SIGMA_SB_CGS * m.parameters[:, 0] ** 4 / jnp.pi * m.visible_cast_areas)
                       for m in (a2, b2))
        per_dir = jax.lax.map(jax.jit(one), dirs, batch_size=50)
        return float(4 * jnp.pi * jnp.mean(per_dir))      # [erg/s per R_sun^2]

    lum = lambda m: float(jnp.sum(mesh_physical_areas(m) * SIGMA_SB_CGS * m.parameters[:, 0] ** 4))
    l_int = lum(hot) + lum(cool)
    rows = {}
    for name, kw in cases.items():
        if kw is None:
            # Intrinsic light only: the intercepted power is lost from view entirely.
            _, _, e1, e2 = mutual_irradiation(hot, cool, 0, albedo1=1.0, albedo2=1.0, n_iterations=1,
                                              return_incident=True)
            m1, m2 = hot, cool
            p1 = float(jnp.sum(mesh_physical_areas(hot) * e1))
            p2 = float(jnp.sum(mesh_physical_areas(cool) * e2))
            expected = l_int - p1 - p2
        else:
            m1, m2, e1, e2 = mutual_irradiation(hot, cool, 0, albedo1=albedo[0], albedo2=albedo[1],
                                                n_iterations=16, return_incident=True, **kw)
            p1 = float(jnp.sum(mesh_physical_areas(hot) * e1))
            p2 = float(jnp.sum(mesh_physical_areas(cool) * e2))
            expected = l_int - albedo[0] * p1 - albedo[1] * p2
        measured = escaping_power(m1, m2)
        rows[name] = {"measured_over_intrinsic": measured / l_int,
                      "expected_over_intrinsic": expected / l_int,
                      "intercepted_over_intrinsic": (p1 + p2) / l_int,
                      "error_over_intercepted": (measured - expected) / (p1 + p2)}
        print(f"{name:22s} L_esc/L_int measured {measured / l_int:.6f} expected {expected / l_int:.6f}"
              f"  (intercepted {(p1 + p2) / l_int:.4%}; error {100 * (measured - expected) / (p1 + p2):+.2f}% of it)",
              flush=True)
    # Sphere-average floor: one star alone (no occlusion) must give its luminosity.
    alone = escaping_power(hot, transform(cool, jnp.array([0.0, 0.0, 1e4])))
    rows["floor (no occlusion)"] = {"measured_over_intrinsic": alone / l_int}
    print(f"floor: well-separated pair L_esc/L_int = {alone / l_int:.6f}", flush=True)
    with open(os.path.join(args.out, f"energy_budget_n{args.n_mesh}.json"), "w") as f:
        json.dump({"settings": vars(args), "albedo": albedo, "results": rows}, f, indent=1)


if __name__ == "__main__":
    main()
