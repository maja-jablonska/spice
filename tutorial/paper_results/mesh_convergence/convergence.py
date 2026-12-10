"""Where does mesh resolution limit SPICE's accuracy? A convergence study.

Five cases, each a light curve at one wavelength (5500 A, Planck intensity,
linear limb darkening u = 0.6 unless stated), at icosphere resolutions
320 / 1280 / 5120 / 20480 faces:

* ``sphere``   -- a single sphere seen from 48 random directions. Analytic
  reference for the limb-darkened flux ratio and for the projected area.
* ``roche``    -- a Roche star (q = 0.5) at 70% and 100% (lobe-filling) of its
  critical radius, ellipsoidal light curve at i = 75 deg (no companion drawn):
  isolates the L1 tip.
* ``spot``     -- a rotating sphere with a cool spot (r = 15 deg, -1000 K),
  sharp (smoothness 0) and smooth (0.8) edge.
* ``eclipse``  -- two spheres (R 1.0 and 0.7), central and grazing chords.
* ``transit``  -- a dark planet (Rp/R = 0.1, 1280 faces) across the star,
  central chord; uniform star has an analytic (circle overlap) reference.

Errors are split into a *bias* (mean flux offset; a scale factor in any fit
absorbs it) and a *shape* error (rms after dividing by the mean flux; this
is what distorts a light curve). The finest mesh is the reference unless an
analytic one exists.

Usage::

    python convergence.py [--levels 320 1280 5120 20480] [--cases sphere roche spot eclipse transit]
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WL = 5500.0
U_LD = 0.6
N_PHASE = 48


def setup():
    import jax
    jax.config.update("jax_enable_x64", True)


def flux_fn(u=U_LD):
    import jax.numpy as jnp
    from spice.spectrum import Blackbody, simulate_observed_flux
    bb = Blackbody(ld_law="linear", ld_coeffs=[u]) if u > 0 else Blackbody()
    lw = jnp.log10(jnp.array([WL]))

    def f(mesh):
        return float(simulate_observed_flux(bb.intensity, mesh, lw, chunk_size=1024,
                                            disable_doppler_shift=True)[0, 0])
    return f


def view(mesh, los):
    import jax.numpy as jnp
    from spice.models.mesh_view import get_mesh_view
    los = np.asarray(los, float)
    return get_mesh_view(mesh, jnp.asarray(los / np.linalg.norm(los)))


def basis(axis):
    a = np.array(axis, dtype=float)
    a /= np.linalg.norm(a)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return a, e1, np.cross(a, e1)


def los_at(axis, incl, phase):
    """Observer direction (LOS points observer -> star) for inclination ``incl`` from ``axis``."""
    a, e1, e2 = basis(axis)
    to_obs = np.cos(incl) * a + np.sin(incl) * (np.cos(phase) * e1 + np.sin(phase) * e2)
    return -to_obs


def split(curve, ref):
    curve, ref = np.asarray(curve), np.asarray(ref)
    bias = curve.mean() / ref.mean() - 1.0
    shape = curve / curve.mean() - ref / ref.mean()
    return dict(bias=float(bias), shape_rms=float(np.sqrt(np.mean(shape ** 2))),
                shape_max=float(np.max(np.abs(shape))))


# ---------------------------------------------------------------------------

def case_sphere(levels):
    from spice.models import IcosphereModel
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(N_PHASE, 3))
    out = {}
    f_ld, f_un = flux_fn(U_LD), flux_fn(0.0)
    for n in levels:
        m = IcosphereModel.construct(n, 1.0, 1.0, [6000.0], ["teff"])
        ld = np.array([f_ld(view(m, d)) for d in dirs])
        un = np.array([f_un(view(m, d)) for d in dirs])
        proj = np.array([float(np.sum(np.asarray(view(m, d).visible_cast_areas))) for d in dirs])
        out[n] = dict(
            n_faces=int(m.faces.shape[0]),
            projected_area_bias=float(proj.mean() / np.pi - 1.0),        # analytic: pi R^2
            projected_area_jitter=float(proj.std() / proj.mean()),
            limb_ratio_bias=float((ld / un).mean() / (1.0 - U_LD / 3.0) - 1.0),   # analytic 1 - u/3
            ld_flux_jitter=float(ld.std() / ld.mean()),
            ld=ld.tolist(), uniform=un.tolist())
    return out


def case_roche(levels):
    from spice.models import RocheModel, critical_requiv
    out = {}
    f = flux_fn()
    phases = np.linspace(0, 2 * np.pi, N_PHASE, endpoint=False)
    incl = np.deg2rad(75.0)
    for fill in (0.7, 1.0):
        res = {}
        for n in levels:
            # the critical (meshed-volume) radius depends on the resolution
            r_crit = float(critical_requiv(0.5, 1.0, 5.0, n))
            m = RocheModel.construct(n, fill * r_crit, 2.0, 1.0, [8000.0], ["teff"], separation=5.0)
            # orbit normal is +z in the Roche frame; phase 0 sees the L1 side.
            curve = np.array([f(view(m, -np.array([np.sin(incl) * np.cos(p), np.sin(incl) * np.sin(p),
                                                    np.cos(incl)]))) for p in phases])
            res[n] = dict(n_faces=int(m.faces.shape[0]), curve=curve.tolist())
        out[f"fill{fill:g}"] = res
    return out


def case_spot(levels):
    import jax.numpy as jnp
    from spice.models import IcosphereModel
    from spice.models.spots import add_spot
    out = {}
    f = flux_fn()
    phases = np.linspace(0, 2 * np.pi, N_PHASE, endpoint=False)
    for label, smooth in (("sharp", 0.0), ("smooth", 0.8)):
        res = {}
        for n in levels:
            m = IcosphereModel.construct(n, 1.0, 1.0, [6000.0], ["teff"])
            m = add_spot(m, np.deg2rad(60.0), 0.0, 15.0, -1000.0, 0, smoothness=smooth)
            axis = np.asarray(m.rotation_axis)
            curve = np.array([f(view(m, los_at(axis, np.deg2rad(70.0), p))) for p in phases])
            res[n] = dict(n_faces=int(m.faces.shape[0]), curve=curve.tolist())
        out[label] = res
    return out


def _occulted_curve(star, occluder, chord_b, xs, f, occluder_flux=True):
    import jax.numpy as jnp
    from spice.models.binary import _choose_occlusion_search
    from spice.models.mesh_transform import transform
    from spice.models.mesh_view import resolve_occlusion
    los = np.array([0.0, 0.0, -1.0])           # observer at +z: larger z is in front
    s = view(star, los)
    # chosen once, as Binary.from_bodies does
    k, from_occ = _choose_occlusion_search(s, view(occluder, los))
    curve = []
    for x in xs:
        o = view(transform(occluder, jnp.array([x, chord_b, 10.0])), los)
        hidden = resolve_occlusion(s, o, n_neighbors=k, from_occluder=from_occ)
        curve.append(f(hidden) + (f(o) if occluder_flux else 0.0))
    return np.array(curve)


def case_eclipse(levels):
    from spice.models import IcosphereModel
    out = {}
    f = flux_fn()
    for label, b in (("central", 0.0), ("grazing", 1.45)):
        xs = np.linspace(-1.75, 0.0, N_PHASE)                       # first contact to mid-eclipse
        res = {}
        for n in levels:
            star = IcosphereModel.construct(n, 1.0, 1.0, [6000.0], ["teff"])
            front = IcosphereModel.construct(n, 0.7, 0.7, [4500.0], ["teff"])
            curve = _occulted_curve(star, front, b, xs, f)
            res[n] = dict(n_faces=int(star.faces.shape[0]), x=xs.tolist(), curve=curve.tolist())
        out[label] = res
    return out


def _circle_overlap(d, r1, r2):
    d = np.asarray(d, float)
    out = np.zeros_like(d)
    full = d <= abs(r1 - r2)
    out[full] = np.pi * min(r1, r2) ** 2
    part = (d > abs(r1 - r2)) & (d < r1 + r2)
    dd = d[part]
    a1 = r1 ** 2 * np.arccos((dd ** 2 + r1 ** 2 - r2 ** 2) / (2 * dd * r1))
    a2 = r2 ** 2 * np.arccos((dd ** 2 + r2 ** 2 - r1 ** 2) / (2 * dd * r2))
    a3 = 0.5 * np.sqrt((-dd + r1 + r2) * (dd + r1 - r2) * (dd - r1 + r2) * (dd + r1 + r2))
    out[part] = a1 + a2 - a3
    return out


def case_transit(levels):
    from spice.models import IcosphereModel
    out = {}
    xs = np.linspace(-1.12, 0.0, N_PHASE)
    planet = IcosphereModel.construct(1280, 0.1, 0.001, [10.0], ["teff"])
    for label, u in (("uniform", 0.0), ("limb_darkened", U_LD)):
        f = flux_fn(u)
        res = {}
        for n in levels:
            star = IcosphereModel.construct(n, 1.0, 1.0, [6000.0], ["teff"])
            curve = _occulted_curve(star, planet, 0.0, xs, f, occluder_flux=False)
            res[n] = dict(n_faces=int(star.faces.shape[0]), x=xs.tolist(), curve=curve.tolist())
        if u == 0.0:
            res["analytic_depth"] = (_circle_overlap(np.abs(xs), 1.0, 0.1) / np.pi).tolist()
        out[label] = res
    return out


CASES = dict(sphere=case_sphere, roche=case_roche, spot=case_spot, eclipse=case_eclipse, transit=case_transit)


def summarise(name, data, levels):
    ref_n = max(levels)
    rows = []
    if name == "sphere":
        for n in levels:
            d = data[n]
            rows.append((name, "", d["n_faces"], d["projected_area_bias"], d["projected_area_jitter"],
                         d["limb_ratio_bias"], d["ld_flux_jitter"]))
        return rows
    for sub, res in data.items():
        ref = np.asarray(res[ref_n]["curve"])
        for n in levels:
            cur = np.asarray(res[n]["curve"])
            s = split(cur, ref)
            extra = ""
            if name == "transit" and sub == "uniform":
                depth = 1.0 - cur / cur[0]                    # x[0] is out of transit
                extra = float(np.max(np.abs(depth - np.asarray(res["analytic_depth"]))))
            if name in ("eclipse", "transit"):
                c0, r0 = cur / cur[0], ref / ref[0]           # normalised to out-of-eclipse
                s = dict(bias=float(cur[0] / ref[0] - 1.0),
                         shape_rms=float(np.sqrt(np.mean((c0 - r0) ** 2))),
                         shape_max=float(np.max(np.abs(c0 - r0))))
            rows.append((name, sub, res[n]["n_faces"], s["bias"], s["shape_rms"], s["shape_max"], extra))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--levels", type=int, nargs="+", default=[320, 1280, 5120, 20480])
    p.add_argument("--cases", nargs="+", default=list(CASES))
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    args = p.parse_args()
    setup()
    os.makedirs(args.out, exist_ok=True)
    for name in args.cases:
        t0 = time.time()
        data = CASES[name](args.levels)
        with open(os.path.join(args.out, f"{name}.json"), "w") as fh:
            json.dump({str(k): v for k, v in data.items()}, fh)
        print(f"\n== {name} ({time.time() - t0:.0f} s)")
        if name == "sphere":
            print(f"{'faces':>7s} {'proj.area bias':>15s} {'proj.area jitter':>17s} {'LD ratio bias':>14s} {'LD flux jitter':>15s}")
        else:
            print(f"{'case':>14s} {'faces':>7s} {'bias':>11s} {'shape rms':>11s} {'shape max':>11s} {'vs analytic':>12s}")
        for row in summarise(name, data, args.levels):
            if name == "sphere":
                print(f"{row[2]:7d} {row[3]:15.2e} {row[4]:17.2e} {row[5]:14.2e} {row[6]:15.2e}")
            else:
                ex = f"{row[6]:12.2e}" if row[6] != "" else ""
                print(f"{row[1]:>14s} {row[2]:7d} {row[3]:11.2e} {row[4]:11.2e} {row[5]:11.2e} {ex}")


if __name__ == "__main__":
    main()
