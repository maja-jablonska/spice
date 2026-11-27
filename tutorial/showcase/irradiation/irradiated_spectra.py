"""Spectra of an irradiated binary: line profiles and the RV distortion of the lit star.

An F + K close binary (7200 K + 4600 K, P = 1 d, synchronous rotation) is
synthesised with the MARCS emulator, with and without the reflection effect.
The K star's facing hemisphere is heated by up to ~800 K. Because that
hemisphere rotates towards or away from us depending on phase, heating moves
the star's light-weighted centroid in velocity: the measured RV of the lit star
differs from its centre-of-mass RV (the "irradiation K-correction" known from
sdB + dM and CV spectroscopy). Line depths change too, since the lit side is
hotter. Only a spectral code can show this; light-curve codes cannot.

Outputs (in --out): spectra.npz, summary.json, and figures of the RV
distortion against phase, the K star's line profiles at phase 0.5, and
equivalent widths against phase.

    python irradiated_spectra.py --bundle <aemu bundle dir or HF id> --n-mesh 5120
"""
import argparse
import json
import os
import time

import numpy as np

DAYS_TO_YR = 1.0 / 365.25
C_KMS = 299792.458
RSUN_KM = 6.957e5

SYSTEM = dict(m1=1.4, m2=0.84, r1=1.5, r2=0.8, teff1=7200.0, teff2=4600.0,
              feh=0.0, vmicro1=2.0, vmicro2=1.0, period_days=1.0, incl_deg=80.0,
              albedo1=0.0, albedo2=0.4)
# Windows on a uniform log-lambda grid (CCF-ready): Mg b / Fe region and H-alpha.
WINDOWS = {"mgb": (5150.0, 5300.0), "halpha": (6520.0, 6610.0)}


def load_emulator(bundle, revision):
    from spice.spectrum.aemu_spectrum_emulator import IntensityPretrainedAemuSpectrumEmulator
    path = bundle
    if not os.path.isdir(bundle):
        from astro_emulators_toolkit.bundle.hub import get_cache_dir, snapshot_download
        path = snapshot_download(bundle, revision=revision, cache_dir=str(get_cache_dir() / "hub"))
    return IntensityPretrainedAemuSpectrumEmulator(path), str(path)


def make_star(emu, n_mesh, radius, mass, teff, feh, vmicro, los, rotation=None):
    import jax.numpy as jnp
    from spice.models import IcosphereModel
    from spice.models.mesh_transform import add_rotation
    from spice.models.mesh_view import get_mesh_view

    names = list(emu.stellar_parameter_names)
    values = {"teff": teff, "logg": 4.0, "feh": feh, "vmicro": vmicro}
    params = emu.to_parameters(values)
    mesh = IcosphereModel.construct(n_mesh, radius, mass, params, names,
                                    log_g_index=names.index("logg"))
    if rotation is not None:
        v_eq, axis = rotation
        mesh = add_rotation(mesh, v_eq, jnp.asarray(axis))
    return get_mesh_view(mesh, los)


def orbit_binary(body1, body2, s):
    import jax.numpy as jnp
    from spice.models import Binary
    from spice.models.binary import add_orbit
    return add_orbit(Binary.from_bodies(body1, body2), P=s["period_days"] * DAYS_TO_YR, ecc=0.0,
                     T=0.0, i=jnp.deg2rad(s["incl_deg"]), omega=0.0, Omega=0.0, mean_anomaly=0.0,
                     reference_time=0.0, vgamma=0.0, orbit_resolution_points=4000)


def orbital_angular_momentum_axis(binary, period_yr):
    """Unit vector of the orbit's angular momentum, from the evaluated orbit itself."""
    from spice.models.binary import evaluate_orbit
    t, dt = 0.1 * period_yr, 1e-4 * period_yr
    a1, a2 = evaluate_orbit(binary, t)
    b1, b2 = evaluate_orbit(binary, t + dt)
    r = np.asarray(a2.center) - np.asarray(a1.center)
    v = (np.asarray(b2.center) - np.asarray(b1.center) - r) / dt
    ell = np.cross(r, v)
    return ell / np.linalg.norm(ell)


def ccf_shift(spec, template, dlnlam):
    """Velocity shift of ``spec`` relative to ``template`` [km/s] (parabolic CCF peak)."""
    a = 1.0 - spec / np.median(spec)
    b = 1.0 - template / np.median(template)
    a, b = a - a.mean(), b - b.mean()
    n = a.size
    lags = np.arange(-40, 41)
    cc = np.array([np.dot(a[max(0, k):n + min(0, k)], b[max(0, -k):n - max(0, k)]) for k in lags])
    k = int(np.argmax(cc))
    k = min(max(k, 1), lags.size - 2)
    y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
    frac = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return (lags[k] + frac) * dlnlam * C_KMS


def equivalent_width(wl, norm_flux):
    return float(np.trapezoid(1.0 - norm_flux, wl))


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from spice.models import IrradiationSettings, EDDINGTON_LD
    from spice.models.binary import evaluate_orbit
    from spice.spectrum import simulate_observed_flux

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", default="mjablonska/TPayne-spice-harps-interp")
    p.add_argument("--revision", default="v1.2.0")
    p.add_argument("--n-mesh", type=int, default=5120)
    p.add_argument("--n-phases", type=int, default=24)
    p.add_argument("--dlnlam", type=float, default=1e-5, help="log-lambda step (1e-5 = 3 km/s)")
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--out", default="out/irradiated_spectra")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = SYSTEM
    emu, bundle_path = load_emulator(args.bundle, args.revision)
    los = jnp.array([0.0, 0.0, -1.0])
    period_yr = s["period_days"] * DAYS_TO_YR

    # 1. Orbit without rotation, to read off the angular-momentum axis; then
    # synchronous rotation about it. SPICE spins a star clockwise about its
    # rotation_axis (angular momentum along -axis), so axis = -L_hat.
    plain1 = make_star(emu, args.n_mesh, s["r1"], s["m1"], s["teff1"], s["feh"], s["vmicro1"], los)
    plain2 = make_star(emu, args.n_mesh, s["r2"], s["m2"], s["teff2"], s["feh"], s["vmicro2"], los)
    ell = orbital_angular_momentum_axis(orbit_binary(plain1, plain2, s), period_yr)
    v_eq = [2 * np.pi * r * RSUN_KM / (s["period_days"] * 86400.0) for r in (s["r1"], s["r2"])]
    print(f"orbit angular momentum {ell}; synchronous v_eq {v_eq[0]:.1f} / {v_eq[1]:.1f} km/s", flush=True)
    star1 = make_star(emu, args.n_mesh, s["r1"], s["m1"], s["teff1"], s["feh"], s["vmicro1"], los,
                      rotation=(v_eq[0], -ell))
    star2 = make_star(emu, args.n_mesh, s["r2"], s["m2"], s["teff2"], s["feh"], s["vmicro2"], los,
                      rotation=(v_eq[1], -ell))
    binary = orbit_binary(star1, star2, s)
    settings = IrradiationSettings(teff_index1=list(emu.stellar_parameter_names).index("teff"),
                                   albedo1=s["albedo1"], albedo2=s["albedo2"],
                                   ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1])

    grids = {k: np.exp(np.arange(np.log(lo), np.log(hi), args.dlnlam)) for k, (lo, hi) in WINDOWS.items()}
    times = np.linspace(0.0, period_yr, args.n_phases, endpoint=False)
    out = {f"{k}_wl": v for k, v in grids.items()}
    store = {}
    t_start = time.time()
    for i, t in enumerate(times):
        pair = evaluate_orbit(binary, t)
        heated = evaluate_orbit(binary, t, irradiation=settings)
        for tag, models in (("plain", pair), ("heated", heated)):
            for c, m in zip(("1", "2"), models):
                for k, wl in grids.items():
                    spec = np.asarray(simulate_observed_flux(emu.intensity, m, jnp.log10(jnp.asarray(wl)),
                                                             chunk_size=args.chunk_size))
                    store.setdefault(f"{k}_{tag}_{c}", []).append(spec)
        # Centre-of-mass RV of each star (the orbit's own velocity).
        for c, m in zip(("1", "2"), pair):
            # Same sign convention as los_velocities / the spectra's Doppler shifts
            # (positive = receding).
            store.setdefault(f"vcm_{c}", []).append(float(jnp.dot(m.orbital_velocity, m.los_vector)))
        print(f"  phase {i + 1}/{len(times)}  {time.time() - t_start:7.1f} s", flush=True)
    for k, v in store.items():
        out[k] = np.asarray(v)
    out["times"] = times
    out["phase"] = times / period_yr

    # 2. Measurements: RV of the heated star relative to the same star unheated
    # (same phase, same rotation and orbit), so only the heating can shift it.
    phase = times / period_yr
    summary = {"system": s, "n_mesh": args.n_mesh, "bundle": bundle_path, "rv_shift_kms": {},
               "ew_change_mA": {}}
    for c in ("1", "2"):
        for k in grids:
            shifts = [ccf_shift(out[f"{k}_heated_{c}"][j][:, 0], out[f"{k}_plain_{c}"][j][:, 0], args.dlnlam)
                      for j in range(len(times))]
            ew_h = [equivalent_width(grids[k], out[f"{k}_heated_{c}"][j][:, 0] / out[f"{k}_heated_{c}"][j][:, 1])
                    for j in range(len(times))]
            ew_p = [equivalent_width(grids[k], out[f"{k}_plain_{c}"][j][:, 0] / out[f"{k}_plain_{c}"][j][:, 1])
                    for j in range(len(times))]
            out[f"drv_{k}_{c}"] = np.asarray(shifts)
            out[f"ew_{k}_heated_{c}"], out[f"ew_{k}_plain_{c}"] = np.asarray(ew_h), np.asarray(ew_p)
            summary["rv_shift_kms"][f"star{c}_{k}"] = {"min": float(np.min(shifts)), "max": float(np.max(shifts))}
            dew = 1e3 * np.subtract(ew_h, ew_p)
            summary["ew_change_mA"][f"star{c}_{k}"] = {"min": float(dew.min()), "max": float(dew.max())}
    np.savez_compressed(os.path.join(args.out, "spectra.npz"), **out)
    print(json.dumps(summary, indent=1), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # 3. Figures.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vcm2 = np.asarray(out["vcm_2"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(phase, vcm2, "k-", label="K star, centre of mass")
    axes[0].plot(phase, vcm2 + out["drv_mgb_2"], "o", ms=4, label="K star, heated (Mg b CCF)")
    axes[0].set_ylabel("RV [km/s]")
    axes[0].legend()
    for c, name in (("2", "K star"), ("1", "F star")):
        for k, mk in (("mgb", "o-"), ("halpha", "s--")):
            axes[1].plot(phase, out[f"drv_{k}_{c}"], mk, ms=3, label=f"{name}, {k}")
    axes[1].axhline(0, c="k", lw=0.6)
    axes[1].set_xlabel("orbital phase (SPICE time origin)")
    axes[1].set_ylabel(r"RV(heated) $-$ RV(unheated) [km/s]")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "rv_distortion.png"), dpi=150)

    j = int(np.argmax(np.abs(out["drv_mgb_2"])))
    jmax = int(np.argmax(out["ew_mgb_plain_2"] - out["ew_mgb_heated_2"]))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    for ax, k in zip(axes, grids):
        wl = grids[k]
        for tag, ls in (("plain", "-"), ("heated", "-")):
            spec = out[f"{k}_{tag}_2"][jmax]
            ax.plot(wl, spec[:, 0] / spec[:, 1], ls, lw=0.8, label=f"K star, {tag}")
        ax.set_ylabel("normalised flux")
        ax.set_title(f"{k} at phase {phase[jmax]:.2f} (K star's lit side towards us)")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("wavelength [A]")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "k_star_profiles.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k in grids:
        ax.plot(phase, 1e3 * (out[f"ew_{k}_heated_2"] - out[f"ew_{k}_plain_2"]), "o-", ms=3, label=k)
    ax.axhline(0, c="k", lw=0.6)
    ax.set_xlabel("orbital phase (SPICE time origin)")
    ax.set_ylabel(r"$\Delta$EW (heated $-$ unheated) [m$\AA$]")
    ax.set_title("K star equivalent widths")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "k_star_ew.png"), dpi=150)
    print(f"written to {args.out} in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
