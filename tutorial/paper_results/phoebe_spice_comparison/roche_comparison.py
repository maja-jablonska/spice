"""SPICE Roche meshes (``RocheModel``) against PHOEBE's Roche geometry.

A close, strongly distorted pair (primary at ~80% and secondary at ~70% of
their critical radii), Planck atmospheres with a uniform disc in both codes,
von Zeipel gravity darkening (``gravb_bol``), synchronous rotation, no
irradiation. Compared:

* per-component critical radius (PHOEBE ``requiv_max``), the area-weighted
  mean, min and max of log g and Teff, and the total surface area;
* the Johnson V light curve (ellipsoidal variation + eclipses), as relative
  flux; the SPICE icosphere (spherical) pair is run too to show the size of
  the signal the Roche shape adds.

Usage::

    python roche_comparison.py [--mesh 5000] [--n-phase 80] [--incl 75]
    python roche_comparison.py --ecc 0.2 --per0 60 --r1 1.8 --r2 1.1   # eccentric

On an eccentric orbit both codes re-shape the stars at constant volume
(Wilson 1979); the mesh statistics are then taken at periastron.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from binary_atmosphere_comparison import DAYS_TO_YR, configure_atmosphere  # noqa: E402
from irradiation_comparison import load_filters  # noqa: E402

DEG = np.pi / 180.0
SYSTEM = dict(period=1.0, m1=2.0, q=0.5, r1=2.2, r2=1.4, teff1=8000.0, teff2=5500.0)


def phoebe_bundle(args, times, t_mesh):
    import phoebe
    phoebe.logger(clevel="ERROR")
    b = phoebe.default_binary()
    b.flip_constraint("mass@primary", solve_for="sma")
    b.set_value("period@binary@component", SYSTEM["period"])
    b.set_value("q@binary@component", SYSTEM["q"])
    b.set_value("mass@primary@component", SYSTEM["m1"])
    b.set_value_all("incl@binary", args.incl)
    b.set_value("ecc@binary@component", args.ecc)
    b.set_value("per0@binary@component", args.per0)
    b.set_value("requiv@primary@component", SYSTEM["r1"])
    b.set_value("requiv@secondary@component", SYSTEM["r2"])
    b.set_value("teff@primary@component", SYSTEM["teff1"])
    b.set_value("teff@secondary@component", SYSTEM["teff2"])
    b.set_value_all("distortion_method", "roche")
    b.set_value_all("ntriangles", args.mesh)
    # LD parameters exist only once a dataset is attached.
    b.add_dataset("lc", compute_times=times, passband="Johnson:V", dataset="lcv")
    b.set_value_all("pblum_mode", dataset="lcv", value="absolute")
    b.add_dataset("mesh", compute_times=[t_mesh], dataset="roche_mesh",
                  columns=["teffs", "loggs", "areas"])
    configure_atmosphere(b, "blackbody")
    b.set_value_all("gravb_bol", args.gravb)
    return b


def phoebe_run(b):
    b.run_compute(ltte=False, irrad_method="none", model="roche")
    flux = np.asarray(b.get_value("fluxes", dataset="lcv", model="roche", context="model"))
    stats = {}
    for c in ("primary", "secondary"):
        get = lambda q: np.asarray(b.get_value(q, dataset="roche_mesh", component=c, model="roche", context="model"))
        stats[c] = summary(get("loggs"), get("teffs"), get("areas"))
        stats[c]["requiv_max"] = float(b.get_value(f"requiv_max@{c}@component"))
    return flux, stats


def summary(logg, teff, area):
    w = area / area.sum()
    return dict(logg_mean=float(np.sum(w * logg)), logg_min=float(logg.min()), logg_max=float(logg.max()),
                teff_mean=float(np.sum(w * teff)), teff_min=float(teff.min()), teff_max=float(teff.max()),
                area=float(area.sum()))


def spice_bodies(b, args, roche=True):
    import jax.numpy as jnp
    from spice.models import IcosphereModel, RocheModel
    from spice.models.binary import Binary, add_orbit
    from spice.models.mesh_view import get_mesh_view

    m1 = b.get_value("mass@primary@component")
    m2 = b.get_value("mass@secondary@component")
    P = SYSTEM["period"] * DAYS_TO_YR

    def body(mass, other, r, teff):
        if roche:
            m = RocheModel.construct(args.mesh, r, mass, other, [teff], ["teff"], period=P,
                                     gravity_darkening=args.gravb)
        else:
            m = IcosphereModel.construct(args.mesh, r, mass, [teff], ["teff"])
        return get_mesh_view(m, jnp.array([0.0, 0.0, -1.0]))

    binary = Binary.from_bodies(body(m1, m2, SYSTEM["r1"], SYSTEM["teff1"]),
                                body(m2, m1, SYSTEM["r2"], SYSTEM["teff2"]))
    return add_orbit(binary, P=P, ecc=args.ecc, T=0.0, i=args.incl * DEG,
                     omega=b.get_value("per0@binary@component") * DEG,
                     Omega=b.get_value("long_an@binary@component") * DEG,
                     vgamma=0.0, reference_time=b.get_value("t0_ref@binary@component") * DAYS_TO_YR,
                     mean_anomaly=b.get_value("mean_anom@binary@component") * DEG,
                     orbit_resolution_points=20000)


def spice_light_curve(binary, times, filt, wavelengths, chunk_size=1024):
    """AB magnitudes in ``filt`` (``AB_passband_luminosity`` returns magnitudes, not fluxes)."""
    import jax.numpy as jnp
    from spice.models.binary import evaluate_orbit_at_times
    from spice.spectrum import Blackbody, simulate_observed_flux
    from spice.spectrum.spectrum import AB_passband_luminosity

    bb = Blackbody()
    wl = jnp.asarray(wavelengths)
    out = []
    for s in range(0, len(times), 16):
        b1s, b2s = evaluate_orbit_at_times(binary, times[s:s + 16] * DAYS_TO_YR)
        for b1, b2 in zip(b1s, b2s):
            f = sum(simulate_observed_flux(bb.intensity, m, jnp.log10(wl), chunk_size=chunk_size,
                                           disable_doppler_shift=True)[:, 0] for m in (b1, b2))
            out.append(float(AB_passband_luminosity(filt, wl, f)))
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh", type=int, default=5000)
    p.add_argument("--n-phase", type=int, default=80)
    p.add_argument("--incl", type=float, default=75.0)
    p.add_argument("--gravb", type=float, default=0.32)
    p.add_argument("--ecc", type=float, default=0.0)
    p.add_argument("--per0", type=float, default=90.0, help="argument of periastron [deg]")
    p.add_argument("--r1", type=float, default=SYSTEM["r1"])
    p.add_argument("--r2", type=float, default=SYSTEM["r2"])
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "roche_out"))
    args = p.parse_args()

    import jax
    jax.config.update("jax_enable_x64", True)
    from spice.models import critical_requiv

    SYSTEM.update(r1=args.r1, r2=args.r2)
    os.makedirs(args.out, exist_ok=True)
    times = np.linspace(0.0, SYSTEM["period"], args.n_phase, endpoint=False)
    t_mesh = 0.25 * SYSTEM["period"]
    if args.ecc > 0:
        # Mesh statistics at periastron, where the tides are strongest.
        import phoebe
        probe = phoebe.default_binary()
        probe.set_value("period@binary@component", SYSTEM["period"])
        probe.set_value("ecc@binary@component", args.ecc)
        probe.set_value("per0@binary@component", args.per0)
        t_mesh = float(probe.get_value("t0_perpass@binary@component"))

    b = phoebe_bundle(args, times, t_mesh)
    t0 = time.time()
    ph_flux, ph_stats = phoebe_run(b)
    print(f"PHOEBE {time.time() - t0:.1f} s")

    binary = spice_bodies(b, args)
    from spice.models.binary import evaluate_orbit
    at_mesh = evaluate_orbit(binary, t_mesh * DAYS_TO_YR)
    sp_stats = {}
    for c, body, other in (("primary", at_mesh[0], at_mesh[1]), ("secondary", at_mesh[1], at_mesh[0])):
        st = summary(np.asarray(body.log_gs), np.asarray(body.parameters[:, 0]),
                     np.asarray(body.areas) * float(body.radius) ** 2)
        st["requiv_max"] = float(critical_requiv(float(other.mass / body.mass), 1.0,
                                                 float(body.separation), args.mesh, d=1.0 - args.ecc))
        sp_stats[c] = st

    print(f"\n{'':10s}{'quantity':12s}{'PHOEBE':>12s}{'SPICE':>12s}{'diff':>10s}")
    for c in ("primary", "secondary"):
        for k in ph_stats[c]:
            a, s = ph_stats[c][k], sp_stats[c][k]
            print(f"{c:10s}{k:12s}{a:12.5f}{s:12.5f}{s - a:10.5f}")

    filters, (lo, hi) = load_filters(["Johnson:V"])
    wavelengths = np.linspace(lo, hi, 400)
    t0 = time.time()
    sp_mag = spice_light_curve(binary, times, filters["Johnson:V"], wavelengths)
    print(f"\nSPICE Roche {time.time() - t0:.1f} s")
    sph_mag = spice_light_curve(spice_bodies(b, args, roche=False), times, filters["Johnson:V"], wavelengths)

    ph_mag = -2.5 * np.log10(ph_flux / np.median(ph_flux))
    rel = lambda m: m - np.median(m)
    d_roche = 1000 * (rel(sp_mag) - ph_mag)
    d_sphere = 1000 * (rel(sph_mag) - ph_mag)
    print(f"PHOEBE: eclipse depth {1000 * ph_mag.max():.1f} mmag")
    print(f"V residual SPICE Roche  - PHOEBE: rms {np.sqrt(np.mean(d_roche ** 2)):.2f} mmag, "
          f"max {np.max(np.abs(d_roche)):.2f} mmag")
    print(f"V residual SPICE sphere - PHOEBE: rms {np.sqrt(np.mean(d_sphere ** 2)):.2f} mmag, "
          f"max {np.max(np.abs(d_sphere)):.2f} mmag")

    with open(os.path.join(args.out, f"roche_comparison_n{args.mesh}_i{args.incl:g}"
                           + (f"_e{args.ecc:g}" if args.ecc > 0 else "") + ".json"), "w") as fh:
        json.dump(dict(args=vars(args), system=SYSTEM, times=times.tolist(), phoebe_flux=ph_flux.tolist(),
                       spice_mag=sp_mag.tolist(), spice_sphere_mag=sph_mag.tolist(),
                       phoebe_stats=ph_stats, spice_stats=sp_stats), fh, indent=1)


if __name__ == "__main__":
    main()
