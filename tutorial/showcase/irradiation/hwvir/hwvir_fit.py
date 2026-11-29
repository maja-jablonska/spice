"""Fit SPICE's reflection-effect model to the TESS light curve of HW Vir.

HW Vir is the prototype sdB + dM eclipsing binary (P = 2.8 h): a 28,000 K
subdwarf heats the facing side of an M dwarf, producing a 5% reflection hump
between deep primary eclipses. This fits the TESS Sector 46 2-minute
light curve (PDCSAP, TIC 156618553) with:

* two blackbody spheres (TESS-band linear limb darkening fixed: sdB 0.25,
  dM 0.6) on a circular orbit, with mass ratio and separation fixed at the
  literature values (q = 0.297, a = 0.860 R_sun; Lee et al. 2009);
* SPICE irradiation (mutual radiosity, Eddington bolometric limb darkening);
* free: inclination, both radii, the dM's Teff, its bolometric albedo, a
  phase offset and (unless --no-scatter) a scattering albedo: the fraction
  of the incident sdB light the dM returns unabsorbed, Lambertian, in the
  sdB's colours (spice.models.irradiation.scattered_light). The flux scale is
  solved analytically. Energy conservation would require
  (1 - albedo2) + scatter2 <= 1; that is reported, not enforced, so the fit
  shows whether the data want more reprocessed light than the incident flux
  allows (the classic "bolometric albedo > 1" of HW Vir analyses).

Data are phase-binned; each bin is modelled as the mean of three
sub-exposures spanning the 2-minute integration. Gradients come from JAX
through orbit, occlusion, radiosity and synthesis; errors from the
Gauss-Newton curvature scaled by the reduced chi^2 (blackbody atmospheres
leave systematic residuals, so chi^2_red > 1 is expected).

Literature (Lee et al. 2009, AJ 137, 3181): i = 80.6 deg, R1 = 0.183,
R2 = 0.175 R_sun, T1 = 28488 K, T2 = 3084 K.

    python hwvir_fit.py --n-mesh 1280 --n-bins 150 --out out

Data (not in git; public), into ./data:

    curl -L -o data/tess_s46_hwvir_lc.fits "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/tess2021336043614-s0046-0000000156618553-0217-s_lc.fits"
    curl -L -o data/TESS_TESS.Red.dat "http://svo2.cab.inta-csic.es/theory/fps/getdata.php?format=ascii&id=TESS/TESS.Red"

Results: out/ (heating only) and out_scatter/ (with scattered light).
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P_DAYS = 0.11671967
DAYS_TO_YR = 1.0 / 365.25
A_RSUN, Q, T1 = 0.860, 0.297, 28488.0
AU_RSUN = 215.032
LIT = {"incl": 80.6, "r1": 0.183, "r2": 0.175, "t2": 3084.0}
PARAMS = ["incl_deg", "r1", "r2", "t2", "albedo2", "dphase", "scatter2"]


def load_tess(path, n_bins):
    from astropy.io import fits
    with fits.open(path) as h:
        d = h[1].data
        t, f, e, q = (np.asarray(d[k], dtype=float) for k in ("TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY"))
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (q == 0)
    t, f, e = t[ok], f[ok], e[ok]
    med = np.median(f)
    f, e = f / med, e / med
    # Reference epoch: deepest point, refined later by the fitted phase offset.
    t0 = t[np.argmin(f)]
    phase = ((t - t0) / P_DAYS) % 1.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    centers, flux, err, count = [], [], [], []
    for k in range(n_bins):
        m = idx == k
        if m.sum() < 5:
            continue
        centers.append(phase[m].mean())
        flux.append(f[m].mean())
        err.append(max(f[m].std(ddof=1) / np.sqrt(m.sum()), np.sqrt(np.sum(e[m] ** 2)) / m.sum()))
        count.append(int(m.sum()))
    return (np.asarray(centers), np.asarray(flux), np.asarray(err), np.asarray(count),
            {"t0_btjd": float(t0), "n_points": int(t.size), "median_err": float(np.median(e))})


def build_model(args, phases):
    import jax
    import jax.numpy as jnp
    from spice.models import Binary, IcosphereModel, IrradiationSettings, EDDINGTON_LD
    from spice.models.binary import add_orbit, _evaluate_orbit
    from spice.models.irradiation import mutual_irradiation, planck_sed, scattered_light
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum import Blackbody, simulate_observed_flux
    from spice.spectrum.filter import Filter

    tess = np.loadtxt(os.path.join(HERE, "data", "TESS_TESS.Red.dat"))
    flt = Filter(jnp.asarray(tess.T), name="TESS", non_photonic=True)
    wavelengths = jnp.linspace(tess[0, 0], tess[-1, 0], args.n_wl)
    log_wl = jnp.log10(wavelengths)
    resp = flt.filter_responses_for_wavelengths(wavelengths)
    bb1 = Blackbody(ld_law="linear", ld_coeffs=[args.ld_sdb])
    bb2 = Blackbody(ld_law="linear", ld_coeffs=[args.ld_dm])
    los = jnp.array([0.0, 0.0, -1.0])
    m_tot = (A_RSUN / AU_RSUN) ** 3 / (P_DAYS * DAYS_TO_YR) ** 2
    m1, m2 = m_tot / (1 + Q), m_tot * Q / (1 + Q)
    # Occlusion search sizes are static: read them from a reference pair.
    ref = Binary.from_bodies(
        get_mesh_view(IcosphereModel.construct(args.n_mesh, LIT["r1"], m1, jnp.array([T1]), ["Teff"]), los),
        get_mesh_view(IcosphereModel.construct(args.n_mesh, LIT["r2"], m2, jnp.array([LIT["t2"]]), ["Teff"]), los))
    static = dict(n_neighbors1=int(ref.n_neighbours1), n_neighbors2=int(ref.n_neighbours2),
                  from_occluder1=bool(ref.occlusion_from_occluder1),
                  from_occluder2=bool(ref.occlusion_from_occluder2))
    sub = (np.arange(args.n_sub) - (args.n_sub - 1) / 2) / args.n_sub * (2.0 / 1440.0) / P_DAYS
    phases = jnp.asarray(phases)

    def band_flux(model, bb):
        spec = simulate_observed_flux(bb.intensity, model, log_wl, disable_doppler_shift=True)[:, 0]
        return jnp.trapezoid(spec * resp, wavelengths)

    sed1 = planck_sed(log_wl, T1)            # sdB spectrum per unit bolometric flux

    def light_curve(theta, phase0):
        incl, r1, r2, t2, albedo2, dphase, scatter2 = (theta[k] for k in range(7))
        s1 = get_mesh_view(IcosphereModel.construct(args.n_mesh, r1, m1, jnp.array([T1]), ["Teff"]), los)
        s2 = get_mesh_view(IcosphereModel.construct(args.n_mesh, r2, m2, jnp.stack([t2]), ["Teff"]), los)
        # Reuse the reference pair's occlusion settings with the new bodies.
        binary = add_orbit(ref._replace(body1=s1, body2=s2), P=P_DAYS * DAYS_TO_YR, ecc=0.0, T=0.0, i=jnp.deg2rad(incl), omega=0.0,
                           Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
                           orbit_resolution_points=args.n_orbit)
        @jax.checkpoint
        def at_phase(ph):
            b1, b2 = _evaluate_orbit(binary, (ph * P_DAYS) * DAYS_TO_YR, **static)
            h1, h2, _, incident2 = mutual_irradiation(
                b1, b2, 0, albedo1=0.0, albedo2=albedo2, ld_law1=EDDINGTON_LD[0],
                ld_coeffs1=EDDINGTON_LD[1], n_iterations=4, return_incident=True)
            scattered = scattered_light(log_wl, h2, incident2, sed1, scatter2)[:, 0]
            return band_flux(h1, bb1) + band_flux(h2, bb2) + jnp.trapezoid(scattered * resp, wavelengths)

        grid = phase0 + dphase + phases[:, None] + jnp.asarray(sub)[None, :]
        return jax.lax.map(at_phase, grid.reshape(-1)).reshape(grid.shape).mean(axis=1)

    return light_curve


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import minimize

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(HERE, "data", "tess_s46_hwvir_lc.fits"))
    p.add_argument("--n-mesh", type=int, default=1280)
    p.add_argument("--n-bins", type=int, default=150)
    p.add_argument("--n-sub", type=int, default=3)
    p.add_argument("--n-wl", type=int, default=200)
    p.add_argument("--n-orbit", type=int, default=2000)
    p.add_argument("--ld-sdb", type=float, default=0.25)
    p.add_argument("--ld-dm", type=float, default=0.6)
    p.add_argument("--maxiter", type=int, default=150)
    p.add_argument("--no-scatter", action="store_true", help="fix scatter2 = 0 (heating only)")
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    phases, flux, err, count, meta = load_tess(args.data, args.n_bins)
    print(f"{meta['n_points']} TESS points -> {phases.size} phase bins; median point error "
          f"{1e3 * meta['median_err']:.2f} ppt", flush=True)
    light_curve = build_model(args, phases)
    lc = jax.jit(light_curve)

    # SPICE's orbit has its own time origin: find the phase of primary eclipse
    # (sdB behind the dM) on a fine grid once, at the literature parameters.
    start = jnp.array([LIT["incl"], LIT["r1"], LIT["r2"], LIT["t2"], 0.4, 0.0, 0.0 if args.no_scatter else 0.3])
    probe = build_model(argparse.Namespace(**{**vars(args), "n_sub": 1}), np.linspace(0, 1, 200, endpoint=False))
    t0 = time.time()
    probe_flux = np.asarray(jax.jit(probe)(start, 0.0))
    phase0 = float(np.linspace(0, 1, 200, endpoint=False)[np.argmin(probe_flux)])
    print(f"SPICE primary eclipse at orbit phase {phase0:.3f} ({time.time() - t0:.0f} s)", flush=True)

    y, w = jnp.asarray(flux), jnp.asarray(1.0 / err ** 2)

    def chi2(theta):
        m = lc(theta, phase0)
        scale = jnp.sum(w * y * m) / jnp.sum(w * m * m)      # analytic flux scale
        return jnp.sum(w * (y - scale * m) ** 2)

    vg = jax.jit(jax.value_and_grad(chi2))
    # Parameter scaling so L-BFGS sees O(1) steps.
    unit = np.array([1.0, 0.01, 0.01, 100.0, 0.1, 0.002, 0.1])
    lower = np.array([75.0, 0.1, 0.1, 2000.0, 0.0, -0.05, 0.0])
    upper = np.array([90.0, 0.3, 0.3, 5000.0, 1.0, 0.05, 0.0 if args.no_scatter else 2.0])
    history = []

    def fun(z):
        theta = jnp.asarray(z * unit)
        v, g = vg(theta)
        history.append(np.concatenate([np.asarray(theta), [float(v)]]).tolist())
        print("  " + " ".join(f"{n}={x:.5g}" for n, x in zip(PARAMS, np.asarray(theta))) + f"  chi2={float(v):.1f}",
              flush=True)
        return float(v), np.asarray(g, dtype=float) * unit

    t0 = time.time()
    res = minimize(fun, np.asarray(start) / unit, jac=True, method="L-BFGS-B",
                   bounds=list(zip(lower / unit, upper / unit)), options={"maxiter": args.maxiter})
    best = jnp.asarray(res.x * unit)
    seconds = time.time() - t0

    # Errors: Gauss-Newton J^T W J on the scaled model, inflated by chi2_red.
    m_best = np.asarray(lc(best, phase0))
    scale = float(np.sum(np.asarray(w) * flux * m_best) / np.sum(np.asarray(w) * m_best ** 2))
    jac = np.asarray(jax.jacfwd(lambda th: lc(th, phase0))(best)) * scale
    jac = np.concatenate([jac, m_best[:, None]], axis=1)           # include the scale as a parameter
    fisher = jac.T @ (np.asarray(w)[:, None] * jac)
    free = [k for k in range(7) if not (args.no_scatter and k == 6)] + [7]   # 7 = flux scale
    fisher = fisher[np.ix_(free, free)]
    dof = flux.size - fisher.shape[0]
    chi2_red = float(res.fun) / dof
    cov_free = np.linalg.inv(fisher)[:-1, :-1] * max(chi2_red, 1.0)
    cov = np.zeros((7, 7))
    idx = free[:-1]
    cov[np.ix_(idx, idx)] = cov_free
    errs = np.sqrt(np.diag(cov))
    corr = np.where(np.outer(errs, errs) > 0, cov / np.maximum(np.outer(errs, errs), 1e-300), 0.0)
    resid = flux - scale * m_best
    summary = {
        "best": dict(zip(PARAMS, map(float, best))), "sigma": dict(zip(PARAMS, map(float, errs))),
        "literature": LIT, "chi2": float(res.fun), "dof": int(dof), "chi2_red": chi2_red,
        "resid_rms_ppt": float(1e3 * np.sqrt(np.mean(resid ** 2))),
        "median_bin_err_ppt": float(1e3 * np.median(err)),
        "n_evals": len(history), "fit_seconds": seconds, "message": str(res.message),
        "correlation": corr.tolist(), "phase0_spice": phase0,
        "reprocessed_fraction": float((1 - best[4]) + best[6]),
        "energy_conserving": bool((1 - best[4]) + best[6] <= 1.0 + 1e-9),
        "data": meta, "settings": vars(args),
    }
    print(json.dumps(summary, indent=1), flush=True)
    with open(os.path.join(args.out, "hwvir_fit.json"), "w") as f:
        json.dump(summary, f, indent=1)
    np.savez(os.path.join(args.out, "hwvir_fit.npz"), phases=phases, flux=flux, err=err, count=count,
             model=scale * m_best, history=np.asarray(history))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ph = (phases + 0.25) % 1.0 - 0.25
    order = np.argsort(ph)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    axes[0].errorbar(ph[order], flux[order], err[order], fmt=".", ms=3, label="TESS S46 (binned)")
    axes[0].plot(ph[order], (scale * m_best)[order], "-", label="SPICE fit")
    axes[0].set_ylabel("normalised flux")
    axes[0].set_title(f"HW Vir: i={float(best[0]):.2f}, R1={float(best[1]):.4f}, R2={float(best[2]):.4f}, "
                      f"T2={float(best[3]):.0f} K, A2={float(best[4]):.2f}, S2={float(best[6]):.2f}", fontsize=10)
    axes[0].legend()
    axes[1].plot(ph[order], 1e3 * resid[order], ".", ms=3)
    axes[1].axhline(0, c="k", lw=0.6)
    axes[1].set_xlabel("phase (0 = primary eclipse)")
    axes[1].set_ylabel("O - C [ppt]")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "hwvir_fit.png"), dpi=150)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
