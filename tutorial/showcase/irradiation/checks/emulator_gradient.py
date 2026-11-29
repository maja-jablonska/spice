"""Gradients of irradiated spectra through the MARCS emulator, against finite differences.

An F + K pair (fixed geometry, K star viewed lit side on) is heated with
mutual_irradiation and the K star's spectrum synthesised with the aemu
bundle. Scalar summaries of the spectrum (Mg b and H-alpha windows, and a
line-depth-weighted sum) are differentiated with respect to the K star's
albedo, the F star's Teff and the separation; jax.grad is compared with
central finite differences.

    python emulator_gradient.py --bundle mjablonska/TPayne-spice-harps-interp --revision v1.2.0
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
    from spice.models import IcosphereModel, mutual_irradiation, EDDINGTON_LD
    from spice.models.mesh_transform import transform
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum import simulate_observed_flux
    from spice.spectrum.aemu_spectrum_emulator import IntensityPretrainedAemuSpectrumEmulator

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", default="mjablonska/TPayne-spice-harps-interp")
    p.add_argument("--revision", default="v1.2.0")
    p.add_argument("--n-mesh", type=int, default=320)
    p.add_argument("--n-wavelengths", type=int, default=200)
    p.add_argument("--fd-scale", type=float, nargs="+", default=[1.0, 10.0, 100.0],
                   help="finite-difference step multipliers (the emulator network runs in float32, "
                        "so the smallest steps are dominated by its rounding noise)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    path = args.bundle
    if not os.path.isdir(path):
        from astro_emulators_toolkit.bundle.hub import get_cache_dir, snapshot_download
        path = snapshot_download(args.bundle, revision=args.revision, cache_dir=str(get_cache_dir() / "hub"))
    emu = IntensityPretrainedAemuSpectrumEmulator(path)
    names = list(emu.stellar_parameter_names)
    ti = names.index("teff")

    def star(radius, mass, teff, vmicro):
        params = emu.to_parameters({"teff": teff, "logg": 4.0, "feh": 0.0, "vmicro": vmicro})
        return IcosphereModel.construct(args.n_mesh, radius, mass, params, names,
                                        log_g_index=names.index("logg"))

    f_star = star(1.5, 1.4, 7200.0, 2.0)
    k_star = star(0.8, 0.84, 4600.0, 1.0)
    # LOS points observer -> star (+z). The K star sits 60 deg from the line of
    # sight on the far side of the F star, so its lit face is turned partly
    # towards us and the two discs do not overlap (no eclipse to resolve).
    los = jnp.array([0.0, 0.0, 1.0])
    direction = jnp.array([np.sin(np.deg2rad(60.0)), 0.0, np.cos(np.deg2rad(60.0))])
    windows = {"mgb": jnp.linspace(5160.0, 5190.0, args.n_wavelengths),
               "halpha": jnp.linspace(6555.0, 6570.0, args.n_wavelengths)}

    def summaries(theta):
        albedo2, teff1, sep = theta
        f = f_star._replace(parameters=f_star.parameters.at[:, ti].set(teff1))
        k = transform(k_star, sep * direction)
        _, hk = mutual_irradiation(get_mesh_view(f, los), get_mesh_view(k, los), ti, albedo2=albedo2,
                                   ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1], n_iterations=4)
        out = []
        for wl in windows.values():
            spec = simulate_observed_flux(emu.intensity, hk, jnp.log10(wl), disable_doppler_shift=True)
            norm = spec[:, 0] / spec[:, 1]
            out += [jnp.mean(norm), jnp.log(jnp.mean(spec[:, 0]))]
        return jnp.stack(out)

    labels = ["mgb mean normalised flux", "mgb log flux", "halpha mean normalised flux", "halpha log flux"]
    theta = jnp.array([0.4, 7200.0, 4.0])
    base_steps = np.array([1e-4, 1e-1, 1e-4])
    t0 = time.time()
    jac = np.asarray(jax.jacfwd(summaries)(theta))                         # forward mode
    jac_rev = np.asarray(jax.jacrev(summaries)(theta))                     # reverse mode
    t_ad = time.time() - t0
    print(f"output dtype: {summaries(theta).dtype}", flush=True)
    fds = {}
    for scale in args.fd_scale:
        steps = base_steps * scale
        fds[scale] = np.stack([(np.asarray(summaries(theta + jnp.eye(3)[k] * steps[k]))
                                - np.asarray(summaries(theta - jnp.eye(3)[k] * steps[k]))) / (2 * steps[k])
                               for k in range(3)], axis=1)
        r = np.abs(jac - fds[scale]) / np.maximum(np.abs(fds[scale]), 1e-300)
        print(f"FD step x{scale:g}: max rel diff vs autodiff {r.max():.1e}", flush=True)
    best_scale = min(fds, key=lambda sc: np.max(np.abs(jac - fds[sc]) / np.abs(fds[sc])))
    fd = fds[best_scale]
    rel = np.abs(jac - fd) / np.maximum(np.abs(fd), 1e-300)
    params = ["albedo2", "teff1", "separation"]
    for i, lab in enumerate(labels):
        for k, par in enumerate(params):
            print(f"d[{lab}]/d{par}: fwd {jac[i, k]:+.6e} rev {jac_rev[i, k]:+.6e} fd {fd[i, k]:+.6e} "
                  f"rel.diff {rel[i, k]:.1e}", flush=True)
    result = {"labels": labels, "params": params, "theta": list(map(float, theta)),
              "jacfwd": jac.tolist(), "jacrev": jac_rev.tolist(), "finite_difference": fd.tolist(),
              "max_rel_diff": float(rel.max()), "best_fd_scale": float(best_scale),
              "max_rel_diff_per_scale": {str(k): float(np.max(np.abs(jac - v) / np.abs(v))) for k, v in fds.items()}, "fwd_vs_rev_max_rel": float(
                  np.max(np.abs(jac - jac_rev) / np.maximum(np.abs(jac), 1e-300))),
              "seconds_autodiff": t_ad, "settings": vars(args)}
    print(json.dumps({k: result[k] for k in ("max_rel_diff", "fwd_vs_rev_max_rel")}), flush=True)
    with open(os.path.join(args.out, "emulator_gradient.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
