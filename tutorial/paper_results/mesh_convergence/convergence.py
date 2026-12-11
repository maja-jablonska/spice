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
* ``irradiation`` -- reflection effect of an A + K pair (10000 K + 5000 K,
  P = 0.55 d, i = 80 deg, with eclipses) as Roche stars (wilson, horvat, horvat
  with horizontal redistribution on the K star) and as spheres (wilson). The
  reflection signal heated / unheated isolates the error of the heating.

Errors are split into a *bias* (mean flux offset; a scale factor in any fit
absorbs it) and a *shape* error (rms after dividing by the mean flux; this
is what distorts a light curve). The finest mesh is the reference unless an
analytic one exists.

Usage::

    python convergence.py [--levels 320 1280 5120 20480] [--cases sphere roche spot eclipse transit irradiation]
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


# Irradiated pair: the roche-hot-cool system of the PHOEBE comparison
# (tutorial/paper_results/phoebe_spice_comparison/irradiation_comparison.py).
IRR = dict(m1=2.0, m2=1.0, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
           period_days=0.55, incl=80.0, albedo1=0.0, albedo2=0.4,
           ld_law="logarithmic", ld_coeffs=(0.45, 0.20))
DAYS_TO_YR = 1.0 / 365.25


def _irradiated_pair(n, shape):
    import jax.numpy as jnp
    from spice.models import IcosphereModel, RocheModel
    from spice.models.binary import Binary, add_orbit
    from spice.models.mesh_view import get_mesh_view
    p = IRR
    period = p["period_days"] * DAYS_TO_YR
    if shape == "roche":
        # no gravity darkening: the heating alone is studied
        b1 = RocheModel.construct(n, p["r1"], p["m1"], p["m2"], [p["teff1"]], ["teff"],
                                  period=period, gravity_darkening=0.0, teff_index=0)
        b2 = RocheModel.construct(n, p["r2"], p["m2"], p["m1"], [p["teff2"]], ["teff"],
                                  period=period, gravity_darkening=0.0, teff_index=0)
    else:
        b1 = IcosphereModel.construct(n, p["r1"], p["m1"], [p["teff1"]], ["teff"])
        b2 = IcosphereModel.construct(n, p["r2"], p["m2"], [p["teff2"]], ["teff"])
    los = jnp.array([0.0, 0.0, -1.0])
    binary = Binary.from_bodies(get_mesh_view(b1, los), get_mesh_view(b2, los))
    return add_orbit(binary, P=period, ecc=0.0, T=0.0, i=jnp.deg2rad(p["incl"]),
                     omega=0.0, Omega=0.0, vgamma=0.0, reference_time=0.0,
                     mean_anomaly=0.0, orbit_resolution_points=4000)


def case_irradiation(levels):
    """Reflection effect of an A + K pair (Roche and spheres) at i = 80 (with eclipses).

    For each scheme the light curve is evaluated with and without heating; the
    *reflection signal* is the ratio heated / unheated, so mesh errors common to
    both (limb, eclipse edges) cancel and what is left is the error of the heating.
    Circular Roche pairs are heated once; spheres are heated at every epoch.
    """
    from spice.models.binary import evaluate_orbit_at_times
    from spice.models.irradiation import IrradiationSettings
    p = IRR
    f = flux_fn()
    times = np.linspace(0.0, p["period_days"], N_PHASE, endpoint=False) * DAYS_TO_YR
    schemes = {
        "wilson": dict(reflection="wilson"),
        "horvat": dict(reflection="horvat"),
        "horvat_horizontal": dict(reflection="horvat", redistribution2=(0.0, 0.5)),
    }
    out = {}
    for shape, names in (("roche", list(schemes)), ("sphere", ["wilson"])):
        res = {name: {} for name in names}
        for n in levels:
            binary = _irradiated_pair(n, shape)
            t0 = time.time()
            b1s, b2s = evaluate_orbit_at_times(binary, times)
            base = np.array([f(a) + f(b) for a, b in zip(b1s, b2s)])
            t_orbit = time.time() - t0
            for name in names:
                settings = IrradiationSettings(
                    teff_index1=0, teff_index2=0, albedo1=p["albedo1"], albedo2=p["albedo2"],
                    ld_law1=p["ld_law"], ld_coeffs1=p["ld_coeffs"], **schemes[name])
                t0 = time.time()
                h1s, h2s = evaluate_orbit_at_times(binary, times, irradiation=settings)
                heated = np.array([f(a) + f(b) for a, b in zip(h1s, h2s)])
                t_heat = time.time() - t0
                res[name][n] = dict(
                    n_faces=int(binary.body1.faces.shape[0]), curve=heated.tolist(),
                    unheated=base.tolist(), reflection=(heated / base).tolist(),
                    teff2_max=float(max(np.max(np.asarray(b.parameters[:, 0])) for b in h2s)),
                    seconds_orbit=t_orbit, seconds_heated=t_heat)
                print(f"  {shape} {name} n={n}: orbit {t_orbit:.1f} s, heated {t_heat:.1f} s, "
                      f"reflection peak-to-peak {np.ptp(heated / base) * 1e3:.2f} ppt", flush=True)
        for name in names:
            out[f"{shape}_{name}"] = res[name]
    return out


CASES = dict(sphere=case_sphere, roche=case_roche, spot=case_spot, eclipse=case_eclipse,
             transit=case_transit, irradiation=case_irradiation)


def summarise(name, data, levels):
    ref_n = max(levels)
    rows = []
    if name == "sphere":
        for n in levels:
            d = data[n]
            rows.append((name, "", d["n_faces"], d["projected_area_bias"], d["projected_area_jitter"],
                         d["limb_ratio_bias"], d["ld_flux_jitter"]))
        return rows
    if name == "irradiation":
        for sub, res in data.items():
            ref = np.asarray(res[ref_n]["curve"])
            refl_ref = np.asarray(res[ref_n]["reflection"])
            for n in levels:
                s = split(res[n]["curve"], ref)
                d = np.asarray(res[n]["reflection"]) - refl_ref
                rows.append((name, sub, res[n]["n_faces"], s["bias"], s["shape_rms"],
                             float(np.sqrt(np.mean(d ** 2))), float(np.max(np.abs(d))),
                             float(np.ptp(res[n]["reflection"]))))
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
        if name == "irradiation":
            print(f"{'case':>24s} {'faces':>7s} {'bias':>11s} {'shape rms':>11s} "
                  f"{'refl. rms':>11s} {'refl. max':>11s} {'refl. p2p':>11s}")
            for row in summarise(name, data, args.levels):
                print(f"{row[1]:>24s} {row[2]:7d} " + " ".join(f"{v:11.2e}" for v in row[3:]))
            continue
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
