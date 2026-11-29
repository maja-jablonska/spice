"""Is the reflection-binary gradient fit unbiased and are its errors right?

Re-uses the model of fit_reflection.py (compiled once) and runs:

1. a noise-free fit, which must return the truth (tests optimiser and model);
2. fits to ``--n-seeds`` independent noise draws, whose pulls
   (best - truth) / sigma should be unit normal and whose chi2_min should
   scatter around n_data - n_free;
3. at the truth, the autodiff Hessian against a finite-difference Hessian
   (central differences of the autodiff gradient), to test the error bars;
4. per seed, chi2(truth) - chi2_min, which for a quadratic surface equals the
   joint (Mahalanobis) distance d^T C^-1 d.

    python fit_reflection_study.py --n-seeds 30 --out out/fit_study
"""
import argparse
import json
import os
import time

import numpy as np


def main():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from fit_reflection import build

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-mesh", type=int, default=1280)
    p.add_argument("--n-epochs", type=int, default=40)
    p.add_argument("--n-wavelengths", type=int, default=300)
    p.add_argument("--n-orbit", type=int, default=2000)
    p.add_argument("--noise-mmag", type=float, default=2.0)
    p.add_argument("--truth", type=float, nargs=2, default=[0.4, 80.9])
    p.add_argument("--start", type=float, nargs=2, default=[0.15, 76.0])
    p.add_argument("--n-seeds", type=int, default=30)
    p.add_argument("--out", default="out/fit_study")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    light_curves, _, _, _ = build(args)
    lc = jax.jit(light_curves)
    truth = jnp.asarray(args.truth)
    model_true = np.asarray(lc(truth))
    sigma = 1e-3 * args.noise_mmag
    n_data, n_free = model_true.size, 2 + model_true.shape[1]   # 2 parameters + one zero-point per band

    # One compiled value_and_grad / hessian for all data sets: data is an argument.
    def chi2_d(theta, data):
        r = (lc(theta) - data) / sigma
        r = r - jnp.mean(r, axis=0)
        return jnp.sum(r ** 2)

    vg = jax.jit(jax.value_and_grad(chi2_d))
    hess = jax.jit(jax.hessian(chi2_d))
    grad = jax.jit(jax.grad(chi2_d))

    def fit(data):
        def fun(x):
            v, g = vg(jnp.asarray(x), data)
            return float(v), np.asarray(g, dtype=float)

        res = minimize(fun, np.asarray(args.start), jac=True, method="L-BFGS-B",
                       bounds=[(0.0, 1.0), (70.0, 90.0)],
                       options={"maxiter": 200, "ftol": 1e-15, "gtol": 1e-10})
        return res

    report = {"settings": vars(args), "n_data": int(n_data), "n_free": int(n_free)}

    # 1. Noise-free fit.
    t0 = time.time()
    res0 = fit(jnp.asarray(model_true))
    report["noise_free"] = {"best": list(map(float, res0.x)),
                            "offset": list(map(float, res0.x - np.asarray(truth))),
                            "chi2_min": float(res0.fun), "n_evals": int(res0.nfev),
                            "message": str(res0.message), "seconds": time.time() - t0}
    print("noise-free:", json.dumps(report["noise_free"]), flush=True)

    # 3. Hessian check at the truth (data = truth model + one noise draw is
    # irrelevant for the Hessian of a sum of squares to first order; use the
    # noise-free data so the point is exactly the minimum).
    d0 = jnp.asarray(model_true)
    h_ad = np.asarray(hess(truth, d0))
    steps = np.array([1e-4, 1e-3])
    h_fd = np.stack([(np.asarray(grad(truth + jnp.eye(2)[k] * steps[k], d0))
                      - np.asarray(grad(truth - jnp.eye(2)[k] * steps[k], d0))) / (2 * steps[k])
                     for k in range(2)], axis=1)
    h_fd = 0.5 * (h_fd + h_fd.T)
    # Gauss-Newton Hessian 2 J^T J (with zero-points profiled), what the
    # errors of a least-squares fit should use at a perfect-fit minimum.
    jac = np.asarray(jax.jacfwd(lambda th: lc(th))(truth)) / sigma       # (n_epochs, n_bands, 2)
    jac = jac - jac.mean(axis=0, keepdims=True)
    jac = jac.reshape(-1, 2)
    h_gn = 2 * jac.T @ jac
    report["hessian_at_truth"] = {"autodiff": h_ad.tolist(), "finite_difference": h_fd.tolist(),
                                  "gauss_newton": h_gn.tolist(),
                                  "sigma_autodiff": np.sqrt(np.diag(np.linalg.inv(0.5 * h_ad))).tolist(),
                                  "sigma_gauss_newton": np.sqrt(np.diag(np.linalg.inv(0.5 * h_gn))).tolist()}
    print("hessians:", json.dumps(report["hessian_at_truth"]), flush=True)

    # 2./4. Noise draws.
    rows = []
    for seed in range(args.n_seeds):
        rng = np.random.default_rng(seed)
        data = jnp.asarray(model_true + rng.normal(0.0, sigma, model_true.shape))
        t0 = time.time()
        res = fit(data)
        best = jnp.asarray(res.x)
        h = np.asarray(hess(best, data))
        cov = np.linalg.inv(0.5 * h)
        err = np.sqrt(np.diag(cov))
        d = res.x - np.asarray(truth)
        maha = float(d @ np.linalg.solve(cov, d))
        dchi2 = float(chi2_d(truth, data)) - float(res.fun)
        at_bound = bool(np.any(np.isclose(res.x, [0.0, 70.0])) or np.any(np.isclose(res.x, [1.0, 90.0])))
        row = {"seed": seed, "best": list(map(float, res.x)), "sigma": list(map(float, err)),
               "corr": float(cov[0, 1] / (err[0] * err[1])), "pulls": list(map(float, d / err)),
               "chi2_min": float(res.fun), "mahalanobis": maha, "dchi2_truth": dchi2,
               "n_evals": int(res.nfev), "converged": bool(res.success), "at_bound": at_bound,
               "seconds": time.time() - t0}
        rows.append(row)
        print(json.dumps(row), flush=True)

    pulls = np.array([r["pulls"] for r in rows])
    chi2s = np.array([r["chi2_min"] for r in rows])
    mahas = np.array([r["mahalanobis"] for r in rows])
    dchi = np.array([r["dchi2_truth"] for r in rows])
    report["seeds"] = rows
    report["summary"] = {
        "pull_mean": pulls.mean(axis=0).tolist(), "pull_std": pulls.std(axis=0, ddof=1).tolist(),
        "pull_corr": float(np.corrcoef(pulls.T)[0, 1]),
        "chi2_min_mean": float(chi2s.mean()), "chi2_min_std": float(chi2s.std(ddof=1)),
        "chi2_expected": [int(n_data - n_free), float(np.sqrt(2 * (n_data - n_free)))],
        "mahalanobis_mean": float(mahas.mean()), "mahalanobis_expected": 2.0,
        "dchi2_truth_mean": float(dchi.mean()),
        "dchi2_vs_mahalanobis_max_rel": float(np.max(np.abs(dchi - mahas) / np.maximum(mahas, 1e-12))),
        "n_converged": int(sum(r["converged"] for r in rows)),
        "n_at_bound": int(sum(r["at_bound"] for r in rows)),
    }
    print("SUMMARY", json.dumps(report["summary"], indent=1), flush=True)
    with open(os.path.join(args.out, "study.json"), "w") as f:
        json.dump(report, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for k, name in enumerate(["albedo2", "inclination"]):
        axes[k].hist(pulls[:, k], bins=12, density=True, alpha=0.7)
        x = np.linspace(-4, 4, 200)
        axes[k].plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), "k-")
        axes[k].set_title(f"{name} pull: mean {pulls[:, k].mean():+.2f}, std {pulls[:, k].std(ddof=1):.2f}")
    axes[2].hist(chi2s, bins=12, alpha=0.7)
    axes[2].axvline(n_data - n_free, c="k")
    axes[2].set_title(f"chi2_min: mean {chi2s.mean():.1f} (expected {n_data - n_free})")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "pulls.png"), dpi=150)


if __name__ == "__main__":
    main()
