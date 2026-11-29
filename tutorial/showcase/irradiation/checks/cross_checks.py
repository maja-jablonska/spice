"""Cross-code checks of SPICE's irradiation against PHOEBE (run on a GPU).

``--check rv``
    RV distortion by irradiation. PHOEBE flux-weighted radial velocities
    (Johnson V, blackbody, synchronous rotation) with ``irrad_method='none'``
    and ``'wilson'`` against SPICE's flux-weighted RVs (sum of visible
    projected area x V-band intensity x LOS velocity) for the same system.
    Compared: the baseline RVs and the irradiation shift dRV = RV_irr - RV_none.

``--check fit``
    Parameter bias. Synthetic sdB + dM light curves (V, B) are generated either
    by PHOEBE (Wilson irradiation, ``--data-mesh`` triangles) or by SPICE at
    ``--data-mesh`` elements, then albedo2 and inclination are recovered with
    SPICE's gradient fit at each ``--fit-meshes`` resolution, noise-free (bias)
    and with noise draws (scatter). PHOEBE data measure the code-to-code bias,
    SPICE high-resolution data the resolution bias alone.

Systems, LD and albedos follow irradiation_comparison.py.

    python cross_checks.py --check rv --n-mesh 5120
    python cross_checks.py --check fit --data phoebe --data-mesh 20000 --fit-meshes 1280 5120
    python cross_checks.py --check fit --data spice --data-mesh 20480 --fit-meshes 1280 5120
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COMPARISON = os.path.join(HERE, "..", "..", "..", "paper_results", "phoebe_spice_comparison")
sys.path.insert(0, os.environ.get("IRRAD_COMPARISON_DIR", COMPARISON))

from binary_atmosphere_comparison import DAYS_TO_YR, DEG_TO_RAD, configure_atmosphere  # noqa: E402
from irradiation_comparison import (FRAC_REFL, LD_BOL, SYSTEMS, build_system,  # noqa: E402
                                    configure_irradiation, load_filters, _ds)

RSUN_KM = 6.957e5


def orbit_kwargs(b, incl_deg=None):
    """add_orbit arguments that put SPICE on PHOEBE's clock (as spice_binary does)."""
    import jax.numpy as jnp
    incl = b.get_parameter("incl@binary@component").value if incl_deg is None else incl_deg
    return dict(
        P=b.get_parameter("period@binary@component").value * DAYS_TO_YR,
        ecc=b.get_parameter("ecc@binary@component").value, T=0.0,
        i=jnp.deg2rad(incl),
        omega=b.get_parameter("per0@binary@component").value * DEG_TO_RAD,
        Omega=b.get_parameter("long_an@binary@component").value * DEG_TO_RAD,
        vgamma=b.get_parameter("vgamma").value,
        reference_time=b.get_parameter("t0_ref@binary@component").value * DAYS_TO_YR,
        mean_anomaly=b.get_parameter("mean_anom@binary@component").value * DEG_TO_RAD,
        orbit_resolution_points=20000)


def spice_bodies(b, n_mesh, rotation_axis=None):
    """Blackbody icospheres with PHOEBE's masses, radii and Teffs; synchronous
    rotation about ``rotation_axis`` if given."""
    import jax.numpy as jnp
    from spice.models import IcosphereModel
    from spice.models.mesh_transform import add_rotation
    from spice.models.mesh_view import get_mesh_view
    period_s = b.get_parameter("period@binary@component").value * 86400.0
    out = []
    for comp in ("primary", "secondary"):
        r = b.get_parameter(f"requiv@{comp}@component").value
        m = IcosphereModel.construct(n_mesh, r, b.get_parameter(f"mass@{comp}@component").value,
                                     jnp.array([b.get_parameter(f"teff@{comp}@component").value]), ["Teff"])
        if rotation_axis is not None:
            m = add_rotation(m, 2 * np.pi * r * RSUN_KM / period_s, jnp.asarray(rotation_axis))
        out.append(get_mesh_view(m, jnp.array([0.0, 0.0, -1.0])))
    return out


def irradiation_settings(albedo2=None, precompute=None):
    from spice.models import IrradiationSettings
    return IrradiationSettings(teff_index1=0, albedo1=1 - FRAC_REFL["primary"],
                               albedo2=(1 - FRAC_REFL["secondary"]) if albedo2 is None else albedo2,
                               ld_law1=LD_BOL[0], ld_coeffs1=tuple(LD_BOL[1]), reflection="wilson",
                               precompute=precompute)


# --------------------------------------------------------------------------

def check_rv(args):
    import jax
    import jax.numpy as jnp
    from spice.models import Binary
    from spice.models.binary import add_orbit, evaluate_orbit
    from spice.spectrum import Blackbody

    system = SYSTEMS[args.system]
    period = system["period"]
    times = np.linspace(0.0, period, args.n_epochs, endpoint=False)
    b = build_system(system, args.phoebe_mesh)
    b.add_dataset("rv", compute_times=times, passband="Johnson:V", dataset="rvv")
    b.add_dataset("lc", compute_times=times[:1], passband="Johnson:V", dataset="lcprobe")
    configure_atmosphere(b, "blackbody")
    configure_irradiation(b)
    b.set_value_all("rv_method", "flux-weighted")
    b.set_value_all("rv_grav", False)
    phoebe_rv = {}
    for method in ("none", "wilson"):
        b.run_compute(irrad_method=method, ltte=False, model=f"rv{method}")
        phoebe_rv[method] = {c: np.asarray(b.get_value(f"rvs@{c}@rvv@rv{method}@model"))
                             for c in ("primary", "secondary")}
    print("PHOEBE syncpar", b.get_value("syncpar@primary@component"), b.get_value("syncpar@secondary@component"),
          flush=True)

    # Orbit angular momentum from the SPICE orbit itself; SPICE spins clockwise
    # about rotation_axis, so synchronous rotation needs axis = -L_hat.
    p0, s0 = spice_bodies(b, 320)
    probe = add_orbit(Binary.from_bodies(p0, s0), **orbit_kwargs(b))
    t, dt = 0.1 * period * DAYS_TO_YR, 1e-4 * period * DAYS_TO_YR
    a1, a2 = evaluate_orbit(probe, t)
    c1, c2 = evaluate_orbit(probe, t + dt)
    r = np.asarray(a2.center - a1.center)
    ell = np.cross(r, (np.asarray(c2.center - c1.center) - r) / dt)
    ell /= np.linalg.norm(ell)
    p1, p2 = spice_bodies(b, args.n_mesh, rotation_axis=-ell)
    binary = add_orbit(Binary.from_bodies(p1, p2), **orbit_kwargs(b))

    filters, _ = load_filters(["Johnson:V"])
    flt = filters["Johnson:V"]
    wl = jnp.linspace(3000.0, 8000.0, 800)
    resp = flt.filter_responses_for_wavelengths(wl)
    bb = Blackbody()

    def v_weight(teff):
        # Energy-weighted V-band intensity per element (uniform LD, as PHOEBE here).
        inten = jax.vmap(lambda t: bb.intensity(jnp.log10(wl), 1.0, jnp.array([t]))[:, 0])(teff)
        return jnp.trapezoid(inten * resp, wl, axis=1)

    def flux_weighted_rv(m):
        w = m.visible_cast_areas * v_weight(m.parameters[:, 0])
        return float(jnp.sum(w * m.los_velocities) / jnp.sum(w))

    spice_rv = {"none": {"primary": [], "secondary": []}, "wilson": {"primary": [], "secondary": []}}
    for t in times:
        pair = evaluate_orbit(binary, t * DAYS_TO_YR)
        heated = evaluate_orbit(binary, t * DAYS_TO_YR, irradiation=irradiation_settings())
        for method, models in (("none", pair), ("wilson", heated)):
            for comp, m in zip(("primary", "secondary"), models):
                spice_rv[method][comp].append(flux_weighted_rv(m))
    spice_rv = {k: {c: np.asarray(v) for c, v in d.items()} for k, d in spice_rv.items()}

    out = {"system": args.system, "n_mesh": args.n_mesh, "phoebe_mesh": args.phoebe_mesh, "results": {}}
    for comp in ("primary", "secondary"):
        base = spice_rv["none"][comp] - phoebe_rv["none"][comp]
        d_p = phoebe_rv["wilson"][comp] - phoebe_rv["none"][comp]
        d_s = spice_rv["wilson"][comp] - spice_rv["none"][comp]
        res = {"baseline_rms_kms": float(np.sqrt(np.mean(base ** 2))),
               "rv_amplitude_kms": float(np.ptp(phoebe_rv["none"][comp]) / 2),
               "irr_shift_phoebe_range": [float(d_p.min()), float(d_p.max())],
               "irr_shift_spice_range": [float(d_s.min()), float(d_s.max())],
               "irr_shift_resid_rms_kms": float(np.sqrt(np.mean((d_s - d_p) ** 2))),
               "irr_shift_rms_phoebe_kms": float(np.sqrt(np.mean(d_p ** 2)))}
        out["results"][comp] = res
        print(comp, json.dumps(res), flush=True)
    np.savez(os.path.join(args.out, "rv_check.npz"), times=times,
             **{f"phoebe_{m}_{c}": v for m, d in phoebe_rv.items() for c, v in d.items()},
             **{f"spice_{m}_{c}": v for m, d in spice_rv.items() for c, v in d.items()})
    with open(os.path.join(args.out, "rv_check.json"), "w") as f:
        json.dump(out, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phase = times / period
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for comp, c in (("secondary", "C3"), ("primary", "C0")):
        axes[0].plot(phase, phoebe_rv["none"][comp], "o", c=c, mfc="none", ms=4, label=f"PHOEBE {comp}")
        axes[0].plot(phase, spice_rv["none"][comp], "-", c=c, label=f"SPICE {comp}")
        axes[1].plot(phase, phoebe_rv["wilson"][comp] - phoebe_rv["none"][comp], "o", c=c, mfc="none", ms=4,
                     label=f"PHOEBE {comp}")
        axes[1].plot(phase, spice_rv["wilson"][comp] - spice_rv["none"][comp], "-", c=c, label=f"SPICE {comp}")
    axes[0].set_ylabel("RV, no irradiation [km/s]")
    axes[1].set_ylabel(r"RV$_{\rm irr}$ $-$ RV$_{\rm none}$ [km/s]")
    axes[1].set_xlabel("phase")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "rv_check.png"), dpi=150)


# --------------------------------------------------------------------------

def phoebe_data(b, times, bands):
    for band in bands:
        b.add_dataset("lc", compute_times=times, passband=band, dataset=_ds(band))
        b.set_value_all("pblum_mode", dataset=_ds(band), value="absolute")
    configure_atmosphere(b, "blackbody")
    configure_irradiation(b)
    b.run_compute(irrad_method="wilson", ltte=False, model="data")
    return np.stack([-2.5 * np.log10(np.asarray(b.get_value(f"fluxes@{_ds(band)}@data@model")))
                     for band in bands], axis=1)


def make_light_curve_fn(b, n_mesh, times, filters, n_wl):
    """theta = (albedo2, incl_deg) -> (n_epochs, n_bands) magnitudes; per-epoch checkpointed."""
    import jax
    import jax.numpy as jnp
    from spice.models import Binary
    from spice.models.binary import add_orbit, _evaluate_orbit
    from spice.models.irradiation import apply_irradiation
    from spice.spectrum import Blackbody, simulate_observed_flux
    from spice.spectrum.spectrum import AB_passband_luminosity

    bb = Blackbody()
    p1, p2 = spice_bodies(b, n_mesh)
    bodies = Binary.from_bodies(p1, p2)
    static = dict(n_neighbors1=int(bodies.n_neighbours1), n_neighbors2=int(bodies.n_neighbours2),
                  from_occluder1=bool(bodies.occlusion_from_occluder1),
                  from_occluder2=bool(bodies.occlusion_from_occluder2))
    lo = min(float(np.asarray(f.transmission_curve_wavelengths)[0].min()) for f in filters.values())
    hi = max(float(np.asarray(f.transmission_curve_wavelengths)[0].max()) for f in filters.values())
    wavelengths = jnp.linspace(lo, hi, n_wl)
    log_wl = jnp.log10(wavelengths)
    t_yr = jnp.asarray(times * DAYS_TO_YR)

    # Dense coupling matrices (2 x n^2 floats per epoch) end up kept for every
    # epoch in the reverse pass despite the checkpoint (35 GB at 5120 faces, 40
    # epochs), so large meshes use the matrix-free solver here.
    precompute = n_mesh < 4000

    @jax.checkpoint
    def epoch(binary, albedo2, t):
        b1, b2 = _evaluate_orbit(binary, t, **static)
        h1, h2 = apply_irradiation(b1, b2, irradiation_settings(albedo2, precompute))
        f = (simulate_observed_flux(bb.intensity, h1, log_wl, disable_doppler_shift=True)[:, 0]
             + simulate_observed_flux(bb.intensity, h2, log_wl, disable_doppler_shift=True)[:, 0])
        return jnp.stack([AB_passband_luminosity(flt, wavelengths, f) for flt in filters.values()])

    def light_curves(theta):
        binary = add_orbit(bodies, **orbit_kwargs(b, incl_deg=theta[1]))
        return jax.lax.map(lambda t: epoch(binary, theta[0], t), t_yr)

    return light_curves


def check_fit(args):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    system = SYSTEMS["sdb-dm"]
    bands = ["Johnson:V", "Johnson:B"]
    filters, _ = load_filters(bands)
    times = np.linspace(0.0, system["period"], args.n_epochs, endpoint=False)
    truth = np.array([1 - FRAC_REFL["secondary"], system["incl"]])
    t0 = time.time()
    if args.data == "phoebe":
        data_clean = phoebe_data(build_system(system, args.data_mesh), times, bands)
    else:
        lc_hi = jax.jit(make_light_curve_fn(build_system(system, 100), args.data_mesh, times, filters, args.n_wl))
        data_clean = np.asarray(lc_hi(jnp.asarray(truth)))
        # Release the high-resolution model's device memory before the fits
        # (otherwise the 5120-face gradient fit runs out of GPU memory).
        import gc
        del lc_hi
        jax.clear_caches()
        gc.collect()
    print(f"data ({args.data}, {args.data_mesh}): {time.time() - t0:.0f} s", flush=True)
    sigma = 1e-3 * args.noise_mmag
    report = {"data": args.data, "data_mesh": args.data_mesh, "truth": truth.tolist(),
              "noise_mmag": args.noise_mmag, "fits": {}}

    for n_fit in args.fit_meshes:
        lc = jax.jit(make_light_curve_fn(build_system(system, 100), n_fit, times, filters, args.n_wl))

        def chi2(theta, data):
            r = (lc(theta) - data) / sigma
            r = r - jnp.mean(r, axis=0)
            return jnp.sum(r ** 2)

        vg = jax.jit(jax.value_and_grad(chi2))
        hess = jax.jit(jax.hessian(chi2))
        jac_fn = jax.jit(jax.jacfwd(lc))

        def gauss_newton_cov(x):
            # Errors from J^T J (zero-points profiled): positive definite by
            # construction, and equal to the full Hessian when the model fits
            # (checked in fit_reflection_study). The full Hessian adds residual x
            # second-derivative terms, which the occlusion kinks make unreliable.
            j = np.asarray(jac_fn(jnp.asarray(x))) / sigma
            j = (j - j.mean(axis=0, keepdims=True)).reshape(-1, 2)
            return np.linalg.inv(j.T @ j)

        def fit(data):
            def fun(x):
                v, g = vg(jnp.asarray(x), data)
                return float(v), np.asarray(g, dtype=float)
            res = minimize(fun, np.array([0.15, 76.0]), jac=True, method="L-BFGS-B",
                           bounds=[(0.0, 1.0), (70.0, 90.0)],
                           options={"maxiter": 200, "ftol": 1e-14, "gtol": 1e-9})
            cov = gauss_newton_cov(res.x)
            return res, np.sqrt(np.diag(cov))

        t0 = time.time()
        res0, err0 = fit(jnp.asarray(data_clean))
        # Model-mismatch residual of the noise-free fit (zero-points removed), in mmag.
        resid0 = np.asarray(lc(jnp.asarray(res0.x))) - data_clean
        resid0 = resid0 - resid0.mean(axis=0)
        entry = {"noise_free": {"best": res0.x.tolist(), "bias": (res0.x - truth).tolist(),
                                "bias_in_sigma": ((res0.x - truth) / err0).tolist(), "sigma": err0.tolist(),
                                "resid_rms_mmag": float(1e3 * np.sqrt(np.mean(resid0 ** 2))),
                                "full_hessian_eigenvalues": np.linalg.eigvalsh(
                                    np.asarray(hess(jnp.asarray(res0.x), jnp.asarray(data_clean)))).tolist(),
                                "seconds": time.time() - t0}}
        print(f"fit mesh {n_fit} noise-free: {json.dumps(entry['noise_free'])}", flush=True)
        pulls = []
        for seed in range(args.n_seeds):
            rng = np.random.default_rng(1000 + seed)
            res, err = fit(jnp.asarray(data_clean + rng.normal(0.0, sigma, data_clean.shape)))
            pulls.append(((res.x - truth) / err).tolist())
            print(f"  seed {seed}: best {res.x} pulls {pulls[-1]}", flush=True)
        if pulls:
            pa = np.asarray(pulls)
            entry["noisy"] = {"pull_mean": pa.mean(axis=0).tolist(), "pull_std": pa.std(axis=0, ddof=1).tolist(),
                              "pulls": pulls}
        report["fits"][str(n_fit)] = entry
        # Written after every mesh, so a later failure keeps the earlier ones.
        tag = "" if args.fit_meshes == [1280, 5120] else "_n" + "-".join(map(str, args.fit_meshes))
        with open(os.path.join(args.out, f"fit_check_{args.data}{args.data_mesh}{tag}.json"), "w") as f:
            json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1), flush=True)
    with open(os.path.join(args.out, f"fit_check_{args.data}{args.data_mesh}.json"), "w") as f:
        json.dump(report, f, indent=1)


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", choices=["rv", "fit"], required=True)
    p.add_argument("--system", default="fgk", help="rv check: system from irradiation_comparison.SYSTEMS")
    p.add_argument("--n-mesh", type=int, default=5120, help="rv check: SPICE mesh")
    p.add_argument("--phoebe-mesh", type=int, default=20000, help="rv check: PHOEBE triangles")
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--data", choices=["phoebe", "spice"], default="phoebe")
    p.add_argument("--data-mesh", type=int, default=20000)
    p.add_argument("--fit-meshes", type=int, nargs="+", default=[1280, 5120])
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--noise-mmag", type=float, default=2.0)
    p.add_argument("--n-wl", type=int, default=1000)
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    (check_rv if args.check == "rv" else check_fit)(args)


if __name__ == "__main__":
    main()
