"""SPICE irradiation (reflection effect) vs PHOEBE ``irrad_method='wilson'/'horvat'``.

Two layers, each isolating one thing:

``--part mesh``
    The **physics** alone. PHOEBE builds the meshes and its own irradiated Teffs.
    SPICE's radiosity solver (:func:`spice.models.irradiation.solve_mutual_radiosity`)
    is then run on *PHOEBE's own* triangles (centres, normals, areas) and
    intrinsic Teffs, with the same albedos, bolometric limb darkening and
    reflection scheme. Any difference is the irradiation algorithm, not meshing.
    Swept over mesh resolution.

    Eccentric systems are checked at periastron and apastron, where the
    heating differs most.

``--part lc``
    The **whole pipeline**. SPICE's own icosphere binary, evaluated with
    ``evaluate_orbit`` and heated by ``irradiate_binary`` every epoch, against
    PHOEBE light curves. Compared quantity: the reflection signal
    ``m_irr - m_noirr`` per epoch, so the meshing floor of the no-irradiation
    light curves cancels; the no-irradiation curves themselves are compared too
    (after removing the constant zero-point), which checks the orbit.

    ``--atm blackbody`` (default): Planck on both sides, uniform passband limb
    darkening (the control setup of ``binary_atmosphere_comparison``), Johnson
    B/V over their full passbands.

    ``--atm ck2004 phoenix``: SPICE's MARCS emulator (``--bundle``) against
    PHOEBE model atmospheres with tabulated I(mu) (``ld_mode='interp'``), in the
    bands fully inside the emulator's 3781-6910 A (Johnson V, Stromgren b/y).
    The heated Teff must stay inside the emulator grid, which rules out the
    hot-cool and sdB+dM systems.

For the ``roche-*`` systems SPICE's light curves use its own
:class:`~spice.models.roche.RocheModel` (tides, synchronous rotation, von
Zeipel darkening with the system's ``gravb``), heated each epoch by
:func:`~spice.models.irradiation.run_heating`, against PHOEBE with
``distortion_method='roche'`` (blackbody only).

Settings shared by both codes: spherical stars (``distortion_method='sphere'``)
unless ``roche-*``, ``gravb_bol = 0`` unless the system sets ``gravb``, no LTTE, bolometric limb darkening ``logarithmic`` with
manual coefficients, ``irrad_frac_refl_bol`` per star (SPICE albedo =
1 - frac_refl). PHOEBE computes the heating from blackbody bolometric fluxes in
every case, and so does SPICE (sigma Teff^4), so the two atmosphere suites
differ only in how the heated surface is then rendered.

Run with the ``astro`` env (PHOEBE 2.4.22) and this checkout on the path::

    PYTHONPATH=../../../src python irradiation_comparison.py --part all
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from binary_atmosphere_comparison import (  # noqa: E402
    DAYS_TO_YR, DEG_TO_RAD, build_bundle, configure_atmosphere, spice_binary,
)
from spice_vs_phoebe_atmospheres import EMULATOR_RANGE_A  # noqa: E402

SIGMA_SB = 5.670374419e-5

# Close detached systems where the reflection effect is large. Both stars well
# inside their Roche lobes so spheres are a fair approximation in both codes.
SYSTEMS = {
    # A-star + K-star, a strongly lopsided pair: the cool star is heated by
    # ~1000 K on its facing hemisphere, the hot star barely notices.
    "hot-cool": dict(m1=2.0, q=0.5, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
                     feh=0.0, period=1.0, incl=80.0),
    # sdB + dM (HW Vir-like): the textbook reflection-effect binary. The dM
    # facing side goes from 3000 K to >10000 K, so the radiosity problem is far
    # from linear.
    "sdb-dm": dict(m1=0.48, q=0.30, r1=0.18, r2=0.18, teff1=28000.0, teff2=3000.0,
                   feh=0.0, period=0.1167, incl=80.9),
    # Equal twins: symmetric mutual heating, where back-reflection (the second
    # radiosity iteration) matters most relative to the first.
    "twins": dict(m1=1.2, q=1.0, r1=1.3, r2=1.3, teff1=6500.0, teff2=6500.0,
                  feh=0.0, period=1.2, incl=75.0),
    # F + K pair inside the MARCS emulator grid (2500-8000 K) even after
    # heating (K star facing side ~5400 K): the real-atmosphere test case.
    "fgk": dict(m1=1.4, q=0.6, r1=1.5, r2=0.8, teff1=7200.0, teff2=4600.0,
                feh=0.0, period=1.0, incl=80.0),
    # Eccentric versions: the heating now changes around the orbit, by
    # ((1+e)/(1-e))^2 = 3.4x (e=0.3) and 9x (e=0.5) between apastron and periastron.
    "ecc-hot-cool": dict(m1=2.0, q=0.5, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
                         feh=0.0, period=2.0, incl=80.0, ecc=0.3, per0=50.0),
    "ecc-twins": dict(m1=1.2, q=1.0, r1=1.3, r2=1.3, teff1=6500.0, teff2=6500.0,
                      feh=0.0, period=3.0, incl=82.0, ecc=0.5, per0=120.0),
    "ecc-fgk": dict(m1=1.4, q=0.6, r1=1.5, r2=0.8, teff1=7200.0, teff2=4600.0,
                    feh=0.0, period=2.0, incl=80.0, ecc=0.3, per0=50.0),
    # Tidally distorted (Roche) versions. At mesh level SPICE works on PHOEBE's
    # own Roche triangles; for light curves SPICE builds its own RocheModel.
    # P is shortened so the primaries fill ~85-90% of their Roche lobes.
    "roche-hot-cool": dict(m1=2.0, q=0.5, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
                           feh=0.0, period=0.55, incl=80.0, distortion="roche"),
    "roche-twins": dict(m1=1.2, q=1.0, r1=1.3, r2=1.3, teff1=6500.0, teff2=6500.0,
                        feh=0.0, period=0.6, incl=75.0, distortion="roche"),
    # Gravity darkening and heating together: the Teff that is heated is the
    # von Zeipel-darkened one (radiative primary 1.0, convective secondary 0.32).
    "roche-gd-hot-cool": dict(m1=2.0, q=0.5, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
                              feh=0.0, period=0.55, incl=80.0, distortion="roche",
                              gravb=(1.0, 0.32)),
    # Eccentric Roche: shape, darkening and heating all change around the orbit
    # (primary fills 82% of its lobe at periastron).
    "roche-ecc-hot-cool": dict(m1=2.0, q=0.5, r1=1.6, r2=0.9, teff1=10000.0, teff2=5000.0,
                               feh=0.0, period=0.9, incl=80.0, ecc=0.25, per0=50.0,
                               distortion="roche", gravb=(1.0, 0.32)),
}
ATM_SYSTEMS = ("fgk", "twins", "ecc-fgk")

# frac_refl (PHOEBE) = 1 - albedo (SPICE): radiative primary, convective
# secondary, exercising the mapping in both directions.
FRAC_REFL = {"primary": 1.0, "secondary": 0.6}
LD_BOL = ("logarithmic", [0.45, 0.20])
METHODS = ("wilson", "horvat")
BANDS_BB = ["Johnson:V", "Johnson:B"]
BANDS_ATM = ["Johnson:V", "Stromgren:b", "Stromgren:y"]


def _phoebe():
    import phoebe
    phoebe.logger(clevel="ERROR")
    return phoebe


def build_system(system, n_mesh):
    """``build_bundle`` plus the eccentricity and argument of periastron."""
    b = build_bundle(system, n_mesh, system.get("distortion", "sphere"))
    b.set_value("ecc@binary@component", system.get("ecc", 0.0))
    b.set_value("per0@binary@component", system.get("per0", 90.0))
    return b


def mesh_times(b, system):
    """Quadrature for circular orbits; periastron and apastron for eccentric ones."""
    period = system["period"]
    if system.get("ecc", 0.0) == 0.0:
        return {"quadrature": 0.25 * period}
    t_peri = float(b.get_value("t0_perpass@binary@component"))
    return {"periastron": t_peri, "apastron": t_peri + 0.5 * period}


def gravb(system):
    """Bolometric gravity-darkening exponents (primary, secondary); 0 = none."""
    g = system.get("gravb", 0.0)
    return tuple(g) if isinstance(g, (tuple, list)) else (g, g)


def configure_irradiation(b, system=None):
    """Bolometric settings that feed the irradiation, applied after configure_atmosphere."""
    law, coeffs = LD_BOL
    b.set_value_all("ld_mode_bol", "manual")
    b.set_value_all("ld_func_bol", law)
    b.set_value_all("ld_coeffs_bol", list(coeffs))
    for comp, g in zip(("primary", "secondary"), gravb(system or {})):
        b.set_value("gravb_bol", component=comp, value=g)
    for comp, f in FRAC_REFL.items():
        b.set_value("irrad_frac_refl_bol", component=comp, value=f)


# --------------------------------------------------------------------------
# Part 1: same triangles, two radiosity solvers
# --------------------------------------------------------------------------

# The xyz columns are body-centred and in units of sma; uvw are the absolute
# plane-of-sky positions in R_sun, which is what a two-body view factor needs.
MESH_COLUMNS = ["us", "vs", "ws", "nus", "nvs", "nws", "areas", "teffs"]


def phoebe_meshes(system, n_mesh, t):
    """PHOEBE meshes at time ``t`` with irradiation none / wilson / horvat."""
    _phoebe()
    b = build_system(system, n_mesh)
    b.add_dataset("lc", compute_times=[t], passband="Johnson:V", dataset="lcprobe")
    b.add_dataset("mesh", compute_times=[t], columns=MESH_COLUMNS, dataset="irrmesh")
    configure_atmosphere(b, "blackbody")
    configure_irradiation(b, system)
    out = {}
    for method in ("none",) + METHODS:
        label = f"irr{method}"
        t0 = time.time()
        b.run_compute(irrad_method=method, ltte=False, model=label)
        out[method] = {
            comp: {c: np.asarray(b.get_value(c, dataset="irrmesh", component=comp,
                                             model=label, context="model"))
                   for c in MESH_COLUMNS}
            for comp in ("primary", "secondary")}
        out[method]["seconds"] = time.time() - t0
    sma = b.get_value("sma@binary@component")
    return out, sma


def surface(mesh):
    pts = np.stack([mesh["us"], mesh["vs"], mesh["ws"]], axis=1)
    nrm = np.stack([mesh["nus"], mesh["nvs"], mesh["nws"]], axis=1)
    nrm = nrm / np.linalg.norm(nrm, axis=1, keepdims=True)
    # PHOEBE's normals are outward; check rather than trust it.
    outward = np.sum((pts - pts.mean(axis=0)) * nrm, axis=1)
    if np.mean(outward > 0) < 0.99:
        raise RuntimeError("PHOEBE normals are not outward-pointing")
    return pts, nrm, np.asarray(mesh["areas"], dtype=float)


def spice_on_phoebe_mesh(meshes, method, n_iterations):
    import jax.numpy as jnp
    from spice.models.irradiation import solve_mutual_radiosity

    m1, m2 = meshes["none"]["primary"], meshes["none"]["secondary"]
    s1, s2 = surface(m1), surface(m2)
    j1, j2 = solve_mutual_radiosity(
        tuple(jnp.asarray(a) for a in s1), tuple(jnp.asarray(a) for a in s2),
        jnp.asarray(SIGMA_SB * m1["teffs"] ** 4), jnp.asarray(SIGMA_SB * m2["teffs"] ** 4),
        albedo1=1 - FRAC_REFL["primary"], albedo2=1 - FRAC_REFL["secondary"],
        ld1=(LD_BOL[0], tuple(LD_BOL[1])), ld2=(LD_BOL[0], tuple(LD_BOL[1])),
        reflection=method, n_iterations=n_iterations)
    return (np.asarray(j1 / SIGMA_SB) ** 0.25, np.asarray(j2 / SIGMA_SB) ** 0.25)


def mesh_stats(t_none, t_phoebe, t_spice, areas):
    """Per-element agreement of the heated Teff, plus the absorbed power."""
    dT_p = t_phoebe - t_none
    dT_s = t_spice - t_none
    # "Clearly heated": at least 10% of the hottest bump, away from the terminator
    # where both codes resolve a sliver of the companion differently.
    heated = dT_p > 0.1 * dT_p.max()
    w = areas
    power = lambda t: float(np.sum(w * SIGMA_SB * (t ** 4 - t_none ** 4)))
    resid = t_spice - t_phoebe
    return {
        "dT_phoebe_max": float(dT_p.max()),
        "dT_spice_max": float(dT_s.max()),
        "resid_rms_K": float(np.sqrt(np.average(resid ** 2, weights=w))),
        "resid_max_K": float(np.abs(resid).max()),
        # Relative bump error on the clearly-heated elements, where it means something.
        "bump_rel_rms": float(np.sqrt(np.average((dT_s[heated] / dT_p[heated] - 1) ** 2,
                                                 weights=w[heated]))) if heated.any() else 0.0,
        "power_ratio": power(t_spice) / power(t_phoebe) if power(t_phoebe) > 0 else np.nan,
        "n_heated": int(heated.sum()),
        "n": int(t_none.size),
    }


def run_mesh(args):
    results = {}
    for name in args.systems:
        system = SYSTEMS[name]
        results[name] = {}
        when = mesh_times(build_system(system, 100), system)
        for (where, t_mesh), n_mesh in [(w, n) for w in when.items() for n in args.mesh_sizes]:
            print(f"\n=== mesh {name} {where} n={n_mesh} ===", flush=True)
            meshes, sma = phoebe_meshes(system, n_mesh, t_mesh)
            sep = np.linalg.norm(surface(meshes["none"]["primary"])[0].mean(axis=0) -
                                 surface(meshes["none"]["secondary"])[0].mean(axis=0))
            print(f"  PHOEBE sma {sma:.3f} R_sun, mesh separation {sep:.3f}; "
                  f"{meshes['none']['primary']['teffs'].size}/"
                  f"{meshes['none']['secondary']['teffs'].size} triangles; "
                  + ", ".join(f"{m} {meshes[m]['seconds']:.1f} s" for m in ("none",) + METHODS),
                  flush=True)
            entry = {"sma": sma, "phoebe": meshes, "time": t_mesh, "where": where,
                     "separation": float(sep)}
            for method in METHODS:
                t0 = time.time()
                t1, t2 = spice_on_phoebe_mesh(meshes, method, args.n_iterations)
                elapsed = time.time() - t0
                stats = {}
                for comp, t_s in (("primary", t1), ("secondary", t2)):
                    stats[comp] = mesh_stats(meshes["none"][comp]["teffs"],
                                             meshes[method][comp]["teffs"], t_s,
                                             meshes["none"][comp]["areas"])
                    s = stats[comp]
                    print(f"  {method:<7}{comp:<10} dTmax PHOEBE {s['dT_phoebe_max']:8.1f} "
                          f"SPICE {s['dT_spice_max']:8.1f} K | resid rms {s['resid_rms_K']:6.2f} "
                          f"max {s['resid_max_K']:7.2f} K | bump {100 * s['bump_rel_rms']:5.2f}% | "
                          f"power {s['power_ratio']:.4f}", flush=True)
                entry[method] = {"spice_teffs": (t1, t2), "stats": stats, "seconds": elapsed}
                # PHOEBE wilson vs horvat on the same mesh: the scheme difference
                # SPICE has to reproduce.
                entry[method]["phoebe_scheme_gap_K"] = {
                    comp: float(np.abs(meshes["wilson"][comp]["teffs"] -
                                       meshes["horvat"][comp]["teffs"]).max())
                    for comp in ("primary", "secondary")}
            results[name][(where, n_mesh)] = entry
    return results


# --------------------------------------------------------------------------
# Part 2: full light curves, each code with its own meshes
# --------------------------------------------------------------------------

def load_filters(bands):
    import jax.numpy as jnp
    from phoebe.atmospheres import passbands as pbs
    from spice.spectrum.filter import Filter

    _phoebe()
    filters, lo, hi = {}, np.inf, -np.inf
    for name in bands:
        pb = pbs.get_passband(name)
        wl = np.asarray(pb.ptf_table["wl"]).astype(np.float64) * 1e10
        fl = np.asarray(pb.ptf_table["fl"]).astype(np.float64)
        filters[name] = Filter(jnp.array([wl, fl]), name=f"PHOEBE {name}", non_photonic=True)
        lo, hi = min(lo, wl.min()), max(hi, wl.max())
    return filters, (lo, hi)


def _ds(band):
    return band.replace(":", "_").lower()


def phoebe_light_curves(system, n_mesh, times, bands, atm):
    _phoebe()
    b = build_system(system, n_mesh)
    for band in bands:
        b.add_dataset("lc", compute_times=times, passband=band, dataset=_ds(band))
        b.set_value_all("pblum_mode", dataset=_ds(band), value="absolute")
    configure_atmosphere(b, atm)
    configure_irradiation(b, system)
    out = {}
    for method in ("none",) + METHODS:
        label = f"lc{method}"
        t0 = time.time()
        b.run_compute(irrad_method=method, ltte=False, model=label)
        for band in bands:
            echoed = np.asarray(b.get_value(f"times@{_ds(band)}@{label}@model"))
            if not np.allclose(echoed, times, rtol=0, atol=1e-9):
                raise RuntimeError("PHOEBE reordered the times")
            flux = np.asarray(b.get_value(f"fluxes@{_ds(band)}@{label}@model"))
            out[(method, band)] = -2.5 * np.log10(flux)
        print(f"  PHOEBE {atm:<9} {method:<7} {time.time() - t0:6.1f} s", flush=True)
    return out


def spice_light_curves(b0, system, n_mesh, times, filters, wavelengths, emu, vmicro,
                       n_iterations, chunk_size):
    """SPICE magnitudes with no irradiation and with each reflection scheme.

    ``emu=None`` is the Planck control; otherwise the aemu bundle, whose Teff
    column (``teff`` or ``marcs_teff``) is the one irradiation heats.
    """
    import jax.numpy as jnp
    from spice.models.binary import evaluate_orbit_at_times
    from spice.models.irradiation import run_heating
    from spice.spectrum.spectrum import AB_passband_luminosity, simulate_observed_flux

    if system.get("distortion", "sphere") == "roche":
        binary, emulator = spice_roche_binary(b0, n_mesh, system)
    else:
        binary, emulator = spice_binary(b0, n_mesh, emu, system["feh"], vmicro,
                                        blackbody=emu is None)
    if emu is None:
        teff_index = 0
    else:
        names = list(emulator.stellar_parameter_names)
        teff_index = names.index("marcs_teff" if "marcs_teff" in names else "teff")
    wavelengths = jnp.asarray(wavelengths)
    log_wl = jnp.log10(wavelengths)
    law, coeffs = LD_BOL
    irr_kwargs = dict(albedo1=1 - FRAC_REFL["primary"], albedo2=1 - FRAC_REFL["secondary"],
                      ld_law1=law, ld_coeffs1=coeffs, n_iterations=n_iterations)

    def flux(b1, b2):
        f = (simulate_observed_flux(emulator.intensity, b1, log_wl, chunk_size=chunk_size,
                                    disable_doppler_shift=True)[:, 0]
             + simulate_observed_flux(emulator.intensity, b2, log_wl, chunk_size=chunk_size,
                                      disable_doppler_shift=True)[:, 0])
        return {band: float(AB_passband_luminosity(filt, wavelengths, f))
                for band, filt in filters.items()}

    mags = {(m, band): [] for m in ("none",) + METHODS for band in filters}
    t_max = {m: [] for m in METHODS}
    t0 = time.time()
    for s in range(0, len(times), 13):
        bodies1, bodies2 = evaluate_orbit_at_times(binary, times[s:s + 13] * DAYS_TO_YR)
        for b1, b2 in zip(bodies1, bodies2):
            for band, v in flux(b1, b2).items():
                mags[("none", band)].append(v)
            for method in METHODS:
                h1, h2 = run_heating(b1, b2, teff_index1=teff_index, teff_index2=teff_index,
                                     reflection=method, **irr_kwargs)
                t_max[method].append(float(max(h1.parameters[:, teff_index].max(),
                                               h2.parameters[:, teff_index].max())))
                for band, v in flux(h1, h2).items():
                    mags[(method, band)].append(v)
        print(f"  SPICE  epochs {min(s + 13, len(times))}/{len(times)} "
              f"{time.time() - t0:7.1f} s", flush=True)
    return {k: np.array(v) for k, v in mags.items()}, {k: float(max(v)) for k, v in t_max.items()}


def spice_roche_binary(b, n_mesh, system):
    """SPICE RocheModel pair (Planck), read out of the PHOEBE bundle like ``spice_binary``."""
    import jax.numpy as jnp
    from spice.models import RocheModel
    from spice.models.binary import Binary, add_orbit
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum.blackbody import Blackbody

    emulator = Blackbody()
    names = list(emulator.parameter_names)
    value = lambda q: b.get_parameter(q).value
    period = value("period@binary@component") * DAYS_TO_YR
    m1, m2 = value("mass@primary@component"), value("mass@secondary@component")
    g1, g2 = gravb(system)

    def body(mass, other, comp, g):
        m = RocheModel.construct(n_mesh, value(f"requiv@{comp}@component"), mass, other,
                                 [value(f"teff@{comp}@component")], names, period=period,
                                 syncpar=value(f"syncpar@{comp}@component"),
                                 gravity_darkening=g, teff_index=0)
        return get_mesh_view(m, jnp.array([0.0, 0.0, -1.0]))

    binary = Binary.from_bodies(body(m1, m2, "primary", g1), body(m2, m1, "secondary", g2))
    binary = add_orbit(
        binary, P=period, ecc=value("ecc@binary@component"), T=0.0,
        i=jnp.deg2rad(value("incl@binary@component")),
        omega=value("per0@binary@component") * DEG_TO_RAD,
        Omega=value("long_an@binary@component") * DEG_TO_RAD,
        vgamma=value("vgamma"),
        reference_time=value("t0_ref@binary@component") * DAYS_TO_YR,
        mean_anomaly=value("mean_anom@binary@component") * DEG_TO_RAD,
        orbit_resolution_points=20000)
    return binary, emulator


def run_lc(args):
    from spice_vs_phoebe_atmospheres import load_emulator

    blackbody = args.atm == ["blackbody"]
    if not blackbody and "blackbody" in args.atm:
        raise SystemExit("--atm blackbody cannot be mixed with model atmospheres")
    bands = BANDS_BB if blackbody else BANDS_ATM
    filters, (lo, hi) = load_filters(bands)
    if blackbody:
        emu, provenance = None, None
    else:
        # Only bands entirely inside the emulator's support; the grid spans it.
        lo, hi = EMULATOR_RANGE_A
        emu, provenance = load_emulator(args.bundle, args.revision)
    wavelengths = np.linspace(lo, hi, args.n_wavelengths)

    results = {}
    for name in args.systems:
        system = SYSTEMS[name]
        if system.get("distortion", "sphere") == "roche" and not blackbody:
            raise SystemExit(f"{name}: Roche light curves are blackbody-only")
        if not blackbody and name not in ATM_SYSTEMS:
            raise SystemExit(f"{name} leaves the emulator grid when heated; use {ATM_SYSTEMS}")
        print(f"\n=== lc {name} n={args.lc_mesh} atm={args.atm} ===", flush=True)
        times = np.linspace(0.0, system["period"], args.n_phase, endpoint=False)
        b0 = build_system(system, args.lc_mesh)
        ph = {atm: phoebe_light_curves(system, args.lc_mesh, times, bands, atm)
              for atm in args.atm}
        sp, t_max = spice_light_curves(b0, system, args.lc_mesh, times, filters, wavelengths,
                                       emu, args.vmicro, args.n_iterations, args.chunk_size)
        print(f"  hottest heated element (SPICE): {t_max}", flush=True)
        entry = {"system": system, "times": times, "phoebe": ph, "spice": sp, "summary": {},
                 "atms": list(args.atm), "bands": bands, "lc_mesh": args.lc_mesh,
                 "spice_t_max": t_max, "emulator_provenance": provenance}
        for atm in args.atm:
            for band in bands:
                # The no-irradiation curves, up to a constant zero-point: checks the
                # orbit, eclipses and (for real atmospheres) the atmosphere floor.
                d0 = 1e3 * (sp[("none", band)] - ph[atm][("none", band)])
                d0 = d0 - np.median(d0)
                entry["summary"][(atm, "none", band)] = {
                    "noirr_resid_rms_mmag": float(np.sqrt(np.mean(d0 ** 2))),
                    "noirr_resid_max_mmag": float(np.abs(d0).max())}
                for method in METHODS:
                    r_p = ph[atm][(method, band)] - ph[atm][("none", band)]
                    r_s = sp[(method, band)] - sp[("none", band)]
                    d = 1e3 * (r_s - r_p)
                    s = {"refl_amp_phoebe_mmag": float(1e3 * (r_p.max() - r_p.min())),
                         "refl_amp_spice_mmag": float(1e3 * (r_s.max() - r_s.min())),
                         "resid_rms_mmag": float(np.sqrt(np.mean(d ** 2))),
                         "resid_max_mmag": float(np.abs(d).max())}
                    entry["summary"][(atm, method, band)] = s
                    print(f"  {atm:<9} {method:<7}{band:<12} reflection amp PHOEBE "
                          f"{s['refl_amp_phoebe_mmag']:8.2f} SPICE {s['refl_amp_spice_mmag']:8.2f} mmag"
                          f" | resid rms {s['resid_rms_mmag']:.3f} max {s['resid_max_mmag']:.3f}"
                          f" | no-irr rms {entry['summary'][(atm, 'none', band)]['noirr_resid_rms_mmag']:.3f}",
                          flush=True)
        results[name] = entry
    return results


# --------------------------------------------------------------------------

def plot(mesh_results, lc_results, out_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, by_key in (mesh_results or {}).items():
        for where in sorted({w for w, _ in by_key}):
            n_max = max(n for w, n in by_key if w == where)
            e = by_key[(where, n_max)]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
            for ax, comp, k in zip(axes, ("primary", "secondary"), (0, 1)):
                t_none = e["phoebe"]["none"][comp]["teffs"]
                for method, c in zip(METHODS, ("C0", "C3")):
                    ax.scatter(e["phoebe"][method][comp]["teffs"] - t_none,
                               e[method]["spice_teffs"][k] - t_none, s=3, c=c, label=method,
                               alpha=0.6)
                lim = ax.get_xlim()
                ax.plot(lim, lim, "k-", lw=0.7)
                ax.set_xlabel(r"PHOEBE $\Delta T_{\rm eff}$ [K]")
                ax.set_ylabel(r"SPICE $\Delta T_{\rm eff}$ [K]")
                ax.set_title(f"{name} {where} {comp} ({t_none.size} triangles)")
                ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"mesh_{name}_{where}.png"), dpi=150)
            plt.close(fig)

    for name, e in (lc_results or {}).items():
        phase = e["times"] / e["system"]["period"]
        bands = e["bands"]
        for atm in e["atms"]:
            fig, axes = plt.subplots(3, len(bands), figsize=(5 * len(bands), 8), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.3, 1.3]}, squeeze=False)
            for j, band in enumerate(bands):
                for method, c in zip(METHODS, ("C0", "C3")):
                    r_p = 1e3 * (e["phoebe"][atm][(method, band)] - e["phoebe"][atm][("none", band)])
                    r_s = 1e3 * (e["spice"][(method, band)] - e["spice"][("none", band)])
                    axes[0, j].plot(phase, r_p, "o", ms=3, c=c, mfc="none", label=f"PHOEBE {method}")
                    axes[0, j].plot(phase, r_s, "-", c=c, label=f"SPICE {method}")
                    axes[1, j].plot(phase, r_s - r_p, ".-", c=c)
                d0 = 1e3 * (e["spice"][("none", band)] - e["phoebe"][atm][("none", band)])
                axes[2, j].plot(phase, d0 - np.median(d0), ".-", c="k")
                axes[0, j].invert_yaxis()
                axes[0, j].set_ylabel(r"$m_{\rm irr} - m_{\rm none}$ [mmag]")
                axes[0, j].set_title(f"{name} {band} (PHOEBE {atm}, n={e['lc_mesh']})")
                axes[1, j].set_ylabel("reflection\nSPICE - PHOEBE [mmag]")
                axes[2, j].set_ylabel("no irradiation\nSPICE - PHOEBE [mmag]")
                axes[2, j].set_xlabel("phase")
                for r in (1, 2):
                    axes[r, j].axhline(0, c="k", lw=0.6)
            axes[0, 0].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"lc_{name}_{atm}_{tag}.png"), dpi=150)
            plt.close(fig)


def _jsonable(x):
    if isinstance(x, dict):
        return {(" ".join(map(str, k)) if isinstance(k, tuple) else str(k)): _jsonable(v)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return None
    return x


def main():
    import jax
    jax.config.update("jax_enable_x64", True)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["mesh", "lc", "all"], default="all")
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    p.add_argument("--mesh-sizes", nargs="+", type=int, default=[1500, 6000])
    p.add_argument("--lc-mesh", type=int, default=1280)
    p.add_argument("--n-phase", type=int, default=40)
    p.add_argument("--n-iterations", type=int, default=8)
    p.add_argument("--n-wavelengths", type=int, default=1500)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--atm", nargs="+", default=["blackbody"],
                   choices=["blackbody", "ck2004", "phoenix"])
    p.add_argument("--bundle", default="mjablonska/TPayne-spice-harps-interp",
                   help="aemu bundle (HF id or local dir) for model-atmosphere runs")
    p.add_argument("--revision", default="v1.2.0")
    p.add_argument("--vmicro", type=float, default=2.0)
    p.add_argument("--tag", default=None,
                   help="output file suffix (default: part, atm and lc mesh)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "irradiation_out"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.tag or f"{args.part}_{'-'.join(args.atm)}_n{args.lc_mesh}"

    mesh_results = run_mesh(args) if args.part in ("mesh", "all") else None
    lc_results = run_lc(args) if args.part in ("lc", "all") else None

    with open(os.path.join(args.out, f"results_{tag}.pkl"), "wb") as f:
        pickle.dump({"mesh": mesh_results, "lc": lc_results, "args": vars(args),
                     "frac_refl": FRAC_REFL, "ld_bol": LD_BOL}, f)
    summary = {
        "mesh": {name: {k: {m: e[m]["stats"] for m in METHODS} | {
            "phoebe_scheme_gap_K": e[METHODS[0]]["phoebe_scheme_gap_K"],
            "time": e["time"], "separation": e["separation"]}
            for k, e in by_key.items()} for name, by_key in (mesh_results or {}).items()},
        "lc": {name: e["summary"] | {"spice_t_max": e["spice_t_max"]}
               for name, e in (lc_results or {}).items()},
        "settings": {"frac_refl": FRAC_REFL, "ld_bol": LD_BOL, "args": vars(args)},
    }
    with open(os.path.join(args.out, f"summary_{tag}.json"), "w") as f:
        json.dump(_jsonable(summary), f, indent=1)
    plot(mesh_results, lc_results, args.out, tag)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
