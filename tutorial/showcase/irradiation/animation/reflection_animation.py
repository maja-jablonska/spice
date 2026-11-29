"""Animate the reflection effect in an HW Vir-like sdB + dM binary.

Left: the pair on the sky as the observer sees it, each surface element
coloured by its effective temperature after irradiation (the M dwarf's facing
hemisphere is heated from 3,000 K to ~13,000 K). Faces are drawn back to
front, so eclipses come out of the drawing order. Right: the V-band light
curve with and without irradiation, with the current phase marked.

    python reflection_animation.py --n-mesh 1280 --n-frames 72

Writes reflection_effect.gif and reflection_effect_dark.gif (copied to
docs/img/irradiation_animation{,_dark}.gif for the docs). The simulation
(~15-25 min on a laptop CPU) is cached in reflection_frames_*.npz, so
restyling only re-renders.
"""
import argparse
import os
import time

import numpy as np

P_DAYS = 0.1167
DAYS_TO_YR = 1.0 / 365.25


def simulate(n_mesh, n_frames):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from spice.models import IcosphereModel, Binary, IrradiationSettings, EDDINGTON_LD
    from spice.models.binary import add_orbit, evaluate_orbit_at_times
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum import Blackbody, simulate_observed_flux
    from spice.spectrum.filter import JohnsonCousinsV
    from spice.spectrum.spectrum import AB_passband_luminosity

    los = jnp.array([0.0, 0.0, -1.0])
    sdb = get_mesh_view(IcosphereModel.construct(n_mesh, 0.18, 0.48, [28000.0], ["Teff"]), los)
    dm = get_mesh_view(IcosphereModel.construct(n_mesh, 0.18, 0.14, [3000.0], ["Teff"]), los)
    period = P_DAYS * DAYS_TO_YR
    binary = add_orbit(Binary.from_bodies(sdb, dm), P=period, ecc=0.0, T=0.0, i=np.deg2rad(80.9),
                       omega=0.0, Omega=0.0, mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
                       orbit_resolution_points=4000)
    settings = IrradiationSettings(teff_index1=0, albedo1=0.0, albedo2=0.4,
                                   ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1])
    times = np.linspace(0.0, period, n_frames, endpoint=False)
    t0 = time.time()
    heated = evaluate_orbit_at_times(binary, times, irradiation=settings)
    plain = evaluate_orbit_at_times(binary, times)
    print(f"orbit + irradiation: {time.time() - t0:.0f} s", flush=True)

    bb = Blackbody()
    wl = jnp.linspace(4000.0, 7500.0, 300)
    v_band = JohnsonCousinsV()

    def v_mag(b1, b2):
        f = (simulate_observed_flux(bb.intensity, b1, jnp.log10(wl), disable_doppler_shift=True)[:, 0]
             + simulate_observed_flux(bb.intensity, b2, jnp.log10(wl), disable_doppler_shift=True)[:, 0])
        return float(AB_passband_luminosity(v_band, wl, f))

    m_heated = np.array([v_mag(a, b) for a, b in zip(*heated)])
    m_plain = np.array([v_mag(a, b) for a, b in zip(*plain)])

    frames = []
    for b1, b2 in zip(*heated):
        faces = []
        for m in (b1, b2):
            tri = np.asarray(m.mesh_elements)                 # (n, 3, 3) absolute positions [R_sun]
            mus = np.asarray(m.mus)
            teff = np.asarray(m.parameters[:, 0])
            depth = np.asarray(m.centers)[:, 2]               # observer at +z (LOS points to -z)
            keep = mus > 0
            faces.append((tri[keep][:, :, :2], teff[keep], depth[keep]))
        xy = np.concatenate([f[0] for f in faces])
        teff = np.concatenate([f[1] for f in faces])
        depth = np.concatenate([f[2] for f in faces])
        order = np.argsort(depth)                             # far first, near last
        frames.append((xy[order], teff[order]))

    # Phase 0 at primary eclipse (sdB behind the dM): the faintest epoch.
    phase = (times / period - (times / period)[np.argmax(m_plain)]) % 1.0
    ref = np.median(m_plain)
    return frames, phase, m_heated - ref, m_plain - ref


def render(frames, phase, dm_heated, dm_plain, path, dark, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import PowerNorm

    style = "dark_background" if dark else "default"
    with plt.style.context(style):
        # Nearly edge-on orbit: the stars move along a wide, flat strip, so the
        # sky view is a wide panel on top and the light curve sits below.
        fig = plt.figure(figsize=(9, 6.4))
        ax_sky = fig.add_axes([0.03, 0.45, 0.86, 0.5])
        ax_cb = fig.add_axes([0.905, 0.5, 0.015, 0.4])
        ax_lc = fig.add_axes([0.1, 0.08, 0.86, 0.3])
        bg = fig.get_facecolor()
        norm = PowerNorm(0.5, vmin=2800.0, vmax=14000.0)
        cmap = plt.get_cmap("inferno")
        allxy = np.concatenate([f[0].reshape(-1, 2) for f in frames])
        cx, cy = 0.5 * (allxy[:, 0].min() + allxy[:, 0].max()), 0.5 * (allxy[:, 1].min() + allxy[:, 1].max())
        half_x = 0.5 * np.ptp(allxy[:, 0]) * 1.03
        half_y = half_x * 0.5 / 0.86 * 6.4 / 9.0             # equal aspect in the 0.86 x 0.5 panel
        ax_sky.set_xlim(cx - half_x, cx + half_x)
        ax_sky.set_ylim(cy - half_y, cy + half_y)
        ax_sky.set_aspect("equal")
        ax_sky.axis("off")
        coll = PolyCollection([], cmap=cmap, norm=norm, edgecolors="face", linewidths=0.2)
        ax_sky.add_collection(coll)
        title = ax_sky.set_title("", fontsize=10)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, cax=ax_cb)
        cb.set_label(r"$T_{\rm eff}$ [K]", fontsize=9)
        cb.ax.tick_params(labelsize=7)

        order = np.argsort(phase)
        ph = phase[order]
        ax_lc.plot(ph, dm_plain[order], "--", c="0.6", lw=1.2, label="no irradiation")
        ax_lc.plot(ph, dm_heated[order], "-", c="C1", lw=1.8, label="with irradiation")
        ax_lc.invert_yaxis()
        ax_lc.set_xlim(0, 1)
        ax_lc.set_xlabel("orbital phase (0 = primary eclipse)")
        ax_lc.set_ylabel(r"$\Delta V$ [mag]")
        ax_lc.legend(loc="lower center", fontsize=8, frameon=False)
        marker, = ax_lc.plot([], [], "o", c="C1", ms=8, mec="w" if dark else "k")
        fig.patch.set_facecolor(bg)

        sequence = np.argsort(phase)

        def update(k):
            i = sequence[k]
            xy, teff = frames[i]
            coll.set_verts(list(xy))
            coll.set_array(teff)
            marker.set_data([phase[i]], [dm_heated[i]])
            title.set_text(f"HW Vir-like sdB (28,000 K) + dM (3,000 K), heated by irradiation  |  phase {phase[i]:.2f}")
            return coll, marker, title

        anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
        anim.save(path, writer=PillowWriter(fps=fps), savefig_kwargs={"facecolor": bg})
        plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-mesh", type=int, default=1280)
    p.add_argument("--n-frames", type=int, default=72)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, f"reflection_frames_n{args.n_mesh}_f{args.n_frames}.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        frames = [(x, t) for x, t in zip(d["xy"], d["teff"])]
        phase, dm_heated, dm_plain = d["phase"], d["dm_heated"], d["dm_plain"]
        print(f"using cached simulation {cache}", flush=True)
    else:
        frames, phase, dm_heated, dm_plain = simulate(args.n_mesh, args.n_frames)
        xy = np.empty(len(frames), dtype=object)
        teff = np.empty(len(frames), dtype=object)
        for k, (x, t) in enumerate(frames):
            xy[k], teff[k] = x, t
        np.savez(cache, xy=xy, teff=teff, phase=phase, dm_heated=dm_heated, dm_plain=dm_plain)
    for dark, suffix in ((False, ""), (True, "_dark")):
        render(frames, phase, dm_heated, dm_plain, os.path.join(args.out, f"reflection_effect{suffix}.gif"),
               dark, args.fps)


if __name__ == "__main__":
    main()
