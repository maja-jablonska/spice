"""Recover the albedo and inclination of a reflection-effect binary with gradients.

An HW Vir-like sdB + dM pair (blackbody atmospheres) is simulated with SPICE's
irradiation at known albedo and inclination; Gaussian noise is added to V and
B light curves; then both parameters are fitted back with L-BFGS using exact
gradients through the whole chain (orbit -> occlusion -> radiosity solver ->
synthesis -> passband magnitudes), and their uncertainties are read off the
Hessian of chi^2 (also by autodiff).

    python fit_reflection.py --n-mesh 1280 --n-epochs 40 --out out/fit_reflection
"""
import argparse
import json
import os
import time

import numpy as np

DAYS_TO_YR = 1.0 / 365.25


def build(args):
    import jax
    import jax.numpy as jnp
    from spice.models import IcosphereModel, Binary, IrradiationSettings, EDDINGTON_LD
    from spice.models.binary import add_orbit, _evaluate_orbit
    from spice.models.irradiation import apply_irradiation
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum import Blackbody, simulate_observed_flux
    from spice.spectrum.filter import JohnsonCousinsB, JohnsonCousinsV
    from spice.spectrum.spectrum import AB_passband_luminosity

    bb = Blackbody()
    los = jnp.array([0.0, 0.0, -1.0])
    sdb = get_mesh_view(IcosphereModel.construct(args.n_mesh, 0.18, 0.48, [28000.0], ["Teff"]), los)
    dm = get_mesh_view(IcosphereModel.construct(args.n_mesh, 0.18, 0.14, [3000.0], ["Teff"]), los)
    bodies = Binary.from_bodies(sdb, dm)
    # Occlusion search sizes are static (Python ints), read once outside the
    # differentiated function; evaluate_orbit_at_times_stacked would read them
    # from the traced binary.
    static = dict(n_neighbors1=int(bodies.n_neighbours1), n_neighbors2=int(bodies.n_neighbours2),
                  from_occluder1=bool(bodies.occlusion_from_occluder1),
                  from_occluder2=bool(bodies.occlusion_from_occluder2))
    period = 0.1167 * DAYS_TO_YR
    times = jnp.asarray(np.linspace(0.0, period, args.n_epochs, endpoint=False))
    wavelengths = jnp.linspace(3500.0, 7500.0, args.n_wavelengths)
    log_wl = jnp.log10(wavelengths)
    bands = {"V": JohnsonCousinsV(), "B": JohnsonCousinsB()}

    def mags(pair):
        p1, p2 = pair
        f = (simulate_observed_flux(bb.intensity, p1, log_wl, disable_doppler_shift=True)[:, 0]
             + simulate_observed_flux(bb.intensity, p2, log_wl, disable_doppler_shift=True)[:, 0])
        return jnp.stack([AB_passband_luminosity(flt, wavelengths, f) for flt in bands.values()])

    # One epoch end to end (orbit, occlusion, radiosity, synthesis), checkpointed:
    # the backward pass recomputes each epoch instead of storing every epoch's
    # intermediates (coupling matrices, occlusion buffers), which for 40
    # epochs at 1280 faces would need ~70 GB.
    @jax.checkpoint
    def epoch(binary, settings_albedo2, t):
        settings = IrradiationSettings(teff_index1=0, albedo1=0.0, albedo2=settings_albedo2,
                                       ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1],
                                       n_iterations=4)
        b1, b2 = _evaluate_orbit(binary, t, **static)
        return mags(apply_irradiation(b1, b2, settings))

    def light_curves(theta):
        albedo2, incl_deg = theta[0], theta[1]
        binary = add_orbit(bodies, P=period, ecc=0.0, T=0.0, i=jnp.deg2rad(incl_deg),
                           omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0,
                           vgamma=0.0, orbit_resolution_points=args.n_orbit)
        return jax.lax.map(lambda t: epoch(binary, albedo2, t), times)   # (n_epochs, n_bands)

    return light_curves, times, period, list(bands)


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import minimize

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-mesh", type=int, default=1280)
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--n-wavelengths", type=int, default=300)
    p.add_argument("--n-orbit", type=int, default=2000)
    p.add_argument("--noise-mmag", type=float, default=2.0)
    p.add_argument("--truth", type=float, nargs=2, default=[0.4, 80.9], metavar=("ALBEDO2", "INCL"))
    p.add_argument("--start", type=float, nargs=2, default=[0.15, 76.0], metavar=("ALBEDO2", "INCL"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="out/fit_reflection")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    light_curves, times, period, band_names = build(args)
    lc = jax.jit(light_curves)
    truth = jnp.asarray(args.truth)
    t0 = time.time()
    model_true = np.asarray(lc(truth))
    print(f"forward model: {time.time() - t0:.1f} s (incl. compile)", flush=True)
    rng = np.random.default_rng(args.seed)
    sigma = 1e-3 * args.noise_mmag
    data = model_true + rng.normal(0.0, sigma, model_true.shape)

    def chi2(theta):
        r = (lc(theta) - data) / sigma
        # Free zero-point per band (absolute magnitudes are not what is fitted).
        r = r - jnp.mean(r, axis=0)
        return jnp.sum(r ** 2)

    value_and_grad = jax.jit(jax.value_and_grad(chi2))
    t0 = time.time()
    v, g = value_and_grad(jnp.asarray(args.start))
    print(f"chi2 + gradient: {time.time() - t0:.1f} s (incl. compile); chi2 {float(v):.1f}, grad {np.asarray(g)}", flush=True)
    eps = 1e-6
    fd = [(float(chi2(jnp.asarray(args.start) + e)) - float(chi2(jnp.asarray(args.start) - e))) / (2 * eps)
          for e in np.eye(2) * eps]
    print(f"finite-difference gradient: {fd}", flush=True)

    history = []

    def fun(x):
        v, g = value_and_grad(jnp.asarray(x))
        history.append([float(x[0]), float(x[1]), float(v)])
        print(f"  albedo2 {x[0]:.4f}  incl {x[1]:.4f}  chi2 {float(v):12.2f}", flush=True)
        return float(v), np.asarray(g, dtype=float)

    t0 = time.time()
    res = minimize(fun, np.asarray(args.start), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, 1.0), (70.0, 90.0)], options={"maxiter": 60})
    fit_seconds = time.time() - t0
    best = jnp.asarray(res.x)
    hess = np.asarray(jax.hessian(chi2)(best))
    cov = np.linalg.inv(0.5 * hess)
    err = np.sqrt(np.diag(cov))
    corr = cov[0, 1] / (err[0] * err[1])
    n_data = data.size
    summary = {
        "truth": list(map(float, truth)), "start": args.start,
        "best": list(map(float, res.x)), "sigma": list(map(float, err)), "corr": float(corr),
        "chi2_min": float(res.fun), "n_data": int(n_data), "n_evals": len(history),
        "fit_seconds": fit_seconds, "pulls": list(map(float, (res.x - np.asarray(truth)) / err)),
        "settings": vars(args), "message": str(res.message),
    }
    print(json.dumps(summary, indent=1), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    model_best = np.asarray(lc(best))
    np.savez(os.path.join(args.out, "fit.npz"), times=np.asarray(times), data=data,
             model_true=model_true, model_best=model_best, history=np.asarray(history),
             hessian=hess, covariance=cov, bands=np.asarray(band_names))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phase = np.asarray(times) / period
    ref = np.argmax(model_true[:, 0])
    phase = (phase - phase[ref]) % 1.0
    order = np.argsort(phase)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1]})
    for j, name in enumerate(band_names):
        zp = np.mean(data[:, j] - model_best[:, j])
        axes[0, j].plot(phase[order], data[order, j], ".", label="synthetic data")
        axes[0, j].plot(phase[order], model_best[order, j] + zp, "-", label="best fit")
        axes[0, j].invert_yaxis()
        axes[0, j].set_title(f"{name}: albedo2 {res.x[0]:.3f} +- {err[0]:.3f}, "
                             f"i {res.x[1]:.2f} +- {err[1]:.2f} deg")
        axes[1, j].plot(phase[order], 1e3 * (data - model_best - zp)[order, j], ".")
        axes[1, j].axhline(0, c="k", lw=0.6)
        axes[1, j].set_xlabel("phase (0 = primary eclipse)")
        axes[0, j].set_ylabel("mag")
        axes[1, j].set_ylabel("O - C [mmag]")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fit_reflection.png"), dpi=150)
    h = np.asarray(history)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(h[:, 0], h[:, 1], "o-", ms=3)
    ax.errorbar(res.x[0], res.x[1], xerr=err[0], yerr=err[1], fmt="s", c="C3", label="best fit")
    ax.plot(*truth, "k*", ms=12, label="truth")
    ax.set_xlabel("albedo of the M dwarf")
    ax.set_ylabel("inclination [deg]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fit_path.png"), dpi=150)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
