"""Showcase 12 - a Dyson swarm around Boyajian's star (KIC 8462852).

An F3V star (Teff 6750 K, R 1.58 R_sun, M 1.43 M_sun, v_eq = v sin i = 84 km/s,
Boyajian et al. 2016) seen equator-on, surrounded by a band of 40 000 circular
collector panels (radius 0.3 R_sun) on circular orbits at 1 AU, inclined up to
+-10 deg to the stellar equator and prograde with the stellar spin. The panels
cover ~2 % of the star's sky, which along our edge-on line of sight makes a
patchy ~10 % screen.

What is computed (spectra: TPayne-spice-harps-interp v1.2.0, 3780-6910 A;
infrared: Planck functions, since the emulator stops at 6910 A):

* white-light (3800-6900 A) light curve over 60 d: dips as panels transit (~20 h each);
* 12 and 22 um light curves: the panels' 460 K thermal glow dominates there;
* Mg b dynamic spectrum over the busiest 6 d: every panel crossing the rotating
  disc hides first approaching, then receding surface, so a "Doppler shadow"
  runs through the 84 km/s-broadened line profile (the RM effect of a swarm);
* full-range spectra at the clearest and the deepest epoch;
* SED from 0.38 to 300 um, star + swarm;
* back-warming of the star by the panels (Teff bump; ~mK at 1 AU).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

STAR = dict(teff=6750.0, logg=4.0, feh=0.0, vmicro=1.8, radius=1.58, mass=1.43, veq=84.0)
SWARM = dict(n_panels=40_000, panel_radius=0.3, max_inclination=10.0, albedo=0.2, inner_fraction=0.5, seed=8462852)
LC_DAYS, LC_STEP = 60.0, 0.05
DYN_DAYS = 6.0
WL_LC = (3800.0, 6900.0, 2000)
WL_MGB = (5160.0, 5192.0, 2400)
LINES = [5167.322, 5172.684, 5183.604]     # Mg I b
WL_FULL = (3790.0, 6900.0, 62_200)          # 0.05 A
IR_UM = [12.0, 22.0]                        # WISE W3/W4 (monochromatic)
UP = (0.0, 1.0, 0.0)                        # swarm orbit normal = stellar spin axis = sky "up"
LOS = (0.0, 0.0, -1.0)


def lsd_profile(wl, resid, vel):
    return np.mean([np.interp(lam * (1 + vel / C.C_KMS), wl, resid) for lam in LINES], axis=0)


def template_rv(wl, f, tmpl, vgrid):
    chi = np.array([np.sum((f - np.interp(wl / (1 + v / C.C_KMS), wl, tmpl)) ** 2) for v in vgrid])
    j = int(np.clip(np.argmin(chi), 1, len(vgrid) - 2))
    a, b, c = chi[j - 1], chi[j], chi[j + 1]
    return vgrid[j] + 0.5 * (a - c) / (a - 2 * b + c) * (vgrid[1] - vgrid[0])


def panel_sky(sw, los, up, k=64):
    """Sky-plane (x, y, projected radius) of the k panels nearest the disc, in front of the star."""
    n, r, u = C._sky_basis(los, up)
    pos = np.asarray(sw.positions)
    towards = -n
    along = pos @ towards
    x, y = pos @ r, pos @ u
    nrm = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    rp = np.asarray(sw.radii) * np.sqrt(np.abs(nrm @ towards))
    gap = np.where(along > 0, np.hypot(x, y) - rp, np.inf)
    idx = np.argsort(gap)[:k]
    out = np.stack([x[idx], y[idx], np.where(np.isfinite(gap[idx]), rp[idx], 0.0)], axis=1)
    return out.astype(np.float32)


def compute(args, out):
    jax = C.setup_jax()
    import json
    import time
    import jax.numpy as jnp
    from spice.constants import AU_RSUN
    from spice.models import (IcosphereModel, dyson_swarm, evaluate_swarm, irradiate_by_swarm,
                              occlude_by_swarm, swarm_observed_flux, swarm_temperatures)
    from spice.models.mesh_view import get_mesh_view
    from spice.models.swarm import reflected_fraction
    from spice.spectrum import Blackbody, simulate_observed_flux

    emu = C.load_emulator()
    names = list(emu.stellar_parameter_names)
    it = names.index("teff")
    p = C.stellar_params(emu, STAR["teff"], STAR["logg"], STAR["feh"], STAR["vmicro"])
    assert abs(float(np.asarray(p)[it]) - STAR["teff"]) < 1e-6, "teff is not in natural units"
    q = args.quick
    los = np.asarray(LOS)
    star = IcosphereModel.construct(600 if q else 5000, STAR["radius"], STAR["mass"], p, names)
    star = get_mesh_view(star, jnp.asarray(los))
    star = C.add_aligned_rotation(star, STAR["veq"], np.asarray(UP))
    print(f"star: {len(np.asarray(star.mus))} faces, logg from M,R = {float(np.mean(star.log_gs)):.3f}", flush=True)

    sw = dyson_swarm(4000 if q else SWARM["n_panels"], AU_RSUN, SWARM["panel_radius"], host_mass=STAR["mass"],
                     max_inclination=SWARM["max_inclination"], reference_axis=UP, albedo=SWARM["albedo"],
                     inner_fraction=SWARM["inner_fraction"], key=jax.random.PRNGKey(SWARM["seed"]))
    if q:  # keep the screen opacity of the full run with fewer panels
        sw = sw._replace(radii=sw.radii * np.sqrt(SWARM["n_panels"] / 4000))
    temps = swarm_temperatures(sw, star, it)
    warm = irradiate_by_swarm(star, sw, it, temperatures=temps)
    period = 2 * np.pi / float(sw.angular_velocities[0])
    info = dict(covering_fraction=float(sw.covering_fraction), panel_T_outer=float(np.mean(temps.outer)),
                panel_T_inner=float(np.mean(temps.inner)), period_days=period,
                backwarming_dT_max_K=float(np.max(np.asarray(warm.parameters[:, it]) - STAR["teff"])),
                reflected_fraction=float(reflected_fraction(sw, star)),
                logg_mesh=float(np.mean(star.log_gs)))
    print(json.dumps(info, indent=1), flush=True)

    bb = Blackbody()
    host_rad = simulate_observed_flux  # alias for readability

    # ---------------------------------------------------------------- light curves
    _, lw_lc = C.wl_grid(*WL_LC[:2], 200 if q else WL_LC[2])
    lw_ir = jnp.log10(jnp.array(IR_UM) * 1e4)
    lw_lc = jnp.asarray(lw_lc)
    clear_opt = np.asarray(host_rad(emu.intensity, star, lw_lc, chunk_size=1024))
    clear_ir = host_rad(bb.intensity, star, lw_ir)

    @jax.jit
    def lc_step(t):
        s = evaluate_swarm(sw, t)
        m = occlude_by_swarm(star, s)
        opt = simulate_observed_flux(emu.intensity, m, lw_lc, chunk_size=1024)
        ir_star = simulate_observed_flux(bb.intensity, m, lw_ir)
        ir_sw = swarm_observed_flux(lw_ir, s, star, it, host_flux=clear_ir, temperatures=temps)
        return opt[:, 0], ir_star[:, 0], ir_sw[:, 0]

    times = np.arange(0.0, 6.0 if q else LC_DAYS, 0.25 if q else LC_STEP)
    w_lc = 10 ** np.asarray(lw_lc)
    dw = np.gradient(w_lc)
    white_clear = np.sum(clear_opt[:, 0] * dw)
    white, ir_star, ir_sw = [], [], []
    t0 = time.time()
    for k, t in enumerate(times):
        o, a, b = lc_step(t)
        white.append(float(np.sum(np.asarray(o) * dw)) / white_clear)
        ir_star.append(np.asarray(a)); ir_sw.append(np.asarray(b))
        if k % 200 == 0:
            print(f"light curve {k}/{len(times)}  {time.time() - t0:.0f} s", flush=True)
    white = np.array(white); ir_star = np.array(ir_star); ir_sw = np.array(ir_sw)
    print(f"light curve done in {time.time() - t0:.0f} s; min white {white.min():.3f}", flush=True)

    # ---------------------------------------------------------------- dynamic spectrum
    # busiest stretch of DYN_DAYS: largest light-curve variance
    nwin = max(2, int(round((2.0 if q else DYN_DAYS) / (times[1] - times[0]))))
    var = np.array([np.var(white[i:i + nwin]) for i in range(len(times) - nwin)])
    i0 = int(np.argmax(var))
    t_dyn = times[i0:i0 + nwin]
    wl_m, lw_m = C.wl_grid(*WL_MGB[:2], 400 if q else WL_MGB[2])
    fc, cc = C.synth(emu, star, lw_m)
    tmpl = fc / cc
    vel = np.linspace(-130, 130, 261)
    vgrid = np.linspace(-15.0, 15.0, 601)
    lw_m_j = jnp.asarray(lw_m)

    @jax.jit
    def mgb_step(t):
        s = evaluate_swarm(sw, t)
        m = occlude_by_swarm(star, s)
        return simulate_observed_flux(emu.intensity, m, lw_m_j, chunk_size=1024), m

    dyn, rv, shadow, snaps, panels = [], [], [], [], []
    for k, t in enumerate(t_dyn):
        f, m = mgb_step(t)
        f = np.asarray(f)
        nf = f[:, 0] / f[:, 1]
        dyn.append(nf.astype(np.float32))
        rv.append(template_rv(wl_m, nf, tmpl, vgrid))
        shadow.append(lsd_profile(wl_m, nf - tmpl, vel))
        snaps.append(C.snapshot(m, {"vlos": m.los_velocities}, up=UP))
        panels.append(panel_sky(evaluate_swarm(sw, t), los, UP))
    print("dynamic spectrum done", flush=True)

    # ---------------------------------------------------------------- full spectra + SED
    i_clear, i_deep = int(np.argmax(white)), int(np.argmin(white))
    wl_f, lw_f = C.wl_grid(*WL_FULL[:2], 6000 if q else WL_FULL[2])
    full = {}
    for tag, i in (("clear", i_clear), ("deep", i_deep)):
        m = occlude_by_swarm(star, evaluate_swarm(sw, times[i]))
        full[tag] = np.stack(C.synth(emu, m, lw_f), axis=1).astype(np.float32)
    full["intrinsic"] = np.stack(C.synth(emu, star, lw_f), axis=1).astype(np.float32)

    lw_ir_sed = jnp.log10(jnp.geomspace(6950.0, 3e6, 300))
    s_clear = evaluate_swarm(sw, times[i_clear])
    m_clear = occlude_by_swarm(star, s_clear)
    sed_star_ir = np.asarray(simulate_observed_flux(bb.intensity, m_clear, lw_ir_sed))[:, 0]
    sed_host_ir = simulate_observed_flux(bb.intensity, star, lw_ir_sed)
    sed_sw_ir = np.asarray(swarm_observed_flux(lw_ir_sed, s_clear, star, it, host_flux=sed_host_ir,
                                               temperatures=temps))[:, 0]
    sed_sw_opt = np.asarray(swarm_observed_flux(jnp.asarray(lw_f), s_clear, star, it,
                                                host_flux=full["intrinsic"], temperatures=temps))[:, 0]

    info.update(i_clear_day=float(times[i_clear]), i_deep_day=float(times[i_deep]),
                white_min=float(white.min()), white_median=float(np.median(white)),
                ir_excess_12um=float(np.median(ir_sw[:, 0] / ir_star[:, 0])),
                ir_excess_22um=float(np.median(ir_sw[:, 1] / ir_star[:, 1])),
                rv_range_ms=float(1e3 * (np.max(rv) - np.min(rv))))
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)
    np.savez_compressed(out / "data.npz", times=times, white=white, ir_star=ir_star, ir_sw=ir_sw,
                        ir_um=np.array(IR_UM), t_dyn=t_dyn, wl_mgb=wl_m, dyn=np.array(dyn), tmpl=tmpl,
                        rv=np.array(rv), shadow=np.array(shadow), vel=vel, panels=np.array(panels),
                        wl_full=wl_f, full_clear=full["clear"], full_deep=full["deep"],
                        full_intrinsic=full["intrinsic"], sed_sw_opt=sed_sw_opt,
                        wl_ir_sed=10 ** np.asarray(lw_ir_sed), sed_star_ir=sed_star_ir, sed_sw_ir=sed_sw_ir,
                        **C.pack_snapshots(snaps))


def render(out, theme):
    import json
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle
    t = C.apply_theme(theme)
    d = np.load(out / "data.npz")
    info = json.loads((out / "summary.json").read_text())
    snaps = C.unpack_snapshots(d)
    R = STAR["radius"]
    norm = Normalize(-STAR["veq"], STAR["veq"])
    times, white = d["times"], d["white"]
    t_dyn, shadow, vel = d["t_dyn"], d["shadow"], d["vel"]
    ir = d["ir_star"] + d["ir_sw"]
    ir = ir / np.median(ir, axis=0)
    sh_lim = np.percentile(np.abs(shadow), 99.5)
    tag = "_" + theme

    # ---- still 1: light curves
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    axs[0].plot(times, white, color=t["accent2"], lw=0.9)
    axs[0].axhline(1, color=t["muted"], lw=0.6, ls=":")
    axs[0].set_ylabel("3800-6900 Å\n/ unobscured")
    for j, (um, col) in enumerate(zip(d["ir_um"], [t["accent"], t["accent3"]])):
        axs[1 + j].plot(times, ir[:, j], color=col, lw=0.9)
        axs[1 + j].set_ylabel(f"{um:.0f} µm\n/ median")
    axs[0].axvspan(t_dyn[0], t_dyn[-1], color=t["grid"], zorder=0)
    axs[-1].set_xlabel("time [d]")
    fig.suptitle(f"Boyajian's star + Dyson swarm at 1 AU: {info['covering_fraction']:.1%} covering, "
                 f"panels {info['panel_T_outer']:.0f} K, IR excess ×{info['ir_excess_12um']:.0f} at 12 µm")
    fig.tight_layout()
    C.save_still(fig, out / f"lightcurves{tag}")
    plt.close(fig)

    # ---- still 2: SED
    fig, ax = plt.subplots(figsize=(10, 5.5))
    wf = d["wl_full"]
    star_opt = d["full_clear"][:, 0]
    k = max(1, len(wf) // 3000)
    um_o, um_i = wf[::k] / 1e4, d["wl_ir_sed"] / 1e4
    ax.loglog(um_o, wf[::k] * (star_opt + d["sed_sw_opt"])[::k], color=t["accent2"], lw=0.6,
              label="star + swarm (emulator lines)")
    ax.loglog(um_i, d["wl_ir_sed"] * (d["sed_star_ir"] + d["sed_sw_ir"]), color=t["accent2"], lw=2)
    ax.loglog(um_i, d["wl_ir_sed"] * d["sed_star_ir"], color=t["muted"], lw=1, ls="--", label="star alone (Planck)")
    ax.loglog(um_i, d["wl_ir_sed"] * d["sed_sw_ir"], color=t["accent"], lw=1.5, label="swarm thermal + reflected")
    top = np.max(wf * star_opt)
    ax.set_ylim(top * 1e-6, top * 3)
    ax.set_xlabel("wavelength [µm]"); ax.set_ylabel(r"$\lambda F_\lambda$ at 10 pc [erg s$^{-1}$ cm$^{-2}$]")
    ax.legend(); fig.tight_layout()
    C.save_still(fig, out / f"sed{tag}")
    plt.close(fig)

    # ---- still 3: full spectra, clear vs deepest
    fig, axs = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    fi, fd, fcl = d["full_intrinsic"], d["full_deep"], d["full_clear"]
    axs[0].plot(wf, fcl[:, 0] / fi[:, 1], color=t["line"], lw=0.3, label=f"clear (day {info['i_clear_day']:.1f})")
    axs[0].plot(wf, fd[:, 0] / fi[:, 1], color=t["accent"], lw=0.3, label=f"deepest (day {info['i_deep_day']:.1f})")
    axs[0].set_ylabel("flux / unobscured continuum"); axs[0].legend(loc="lower right")
    axs[1].plot(wf, fd[:, 0] / fd[:, 1] - fi[:, 0] / fi[:, 1], color=t["accent"], lw=0.3)
    axs[1].set_ylabel("Δ normalised flux\n(deep − unobscured)"); axs[1].set_xlabel("wavelength [Å]")
    fig.tight_layout()
    C.save_still(fig, out / f"spectra{tag}")
    plt.close(fig)

    # ---- animation: disc + panels | light curve | Doppler shadow
    n_fr = len(t_dyn)
    panels = d["panels"]
    jlc = (times >= t_dyn[0] - 1.0) & (times <= t_dyn[-1] + 1.0)

    def frame(k):
        fig = plt.figure(figsize=(13, 7.5))
        axd = fig.add_axes([0.02, 0.22, 0.38, 0.66])
        C.draw_disk(axd, snaps[k], "vlos", "RdBu_r", norm)
        for x, y, rp in panels[k]:
            if rp > 0 and np.hypot(x, y) < R + rp:
                axd.add_patch(Circle((x, y), rp, facecolor="#111111", edgecolor=t["muted"], lw=0.4, alpha=0.92))
        C.disk_axes(axd, lim=R * 1.25)
        axd.set_title(f"day {t_dyn[k]:.2f}", color=t["fg"])
        axl = fig.add_axes([0.47, 0.62, 0.5, 0.3])
        axl.plot(times[jlc], white[jlc], color=t["muted"], lw=0.8)
        sel = (times >= t_dyn[0]) & (times <= t_dyn[k])
        axl.plot(times[sel], white[sel], color=t["accent2"], lw=1.6)
        axl.axvline(t_dyn[k], color=t["accent"], lw=0.8)
        axl.set_ylabel("white light"); axl.set_xlabel("time [d]")
        axs = fig.add_axes([0.47, 0.1, 0.5, 0.38])
        img = np.full_like(shadow, np.nan); img[:k + 1] = shadow[:k + 1]
        axs.imshow(img, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-sh_lim, vmax=sh_lim,
                   extent=[vel[0], vel[-1], t_dyn[0], t_dyn[-1]])
        axs.set_xlabel("velocity [km/s]  (Mg b mean residual)"); axs.set_ylabel("time [d]")
        for v in (-STAR["veq"], STAR["veq"]):
            axs.axvline(v, color=t["muted"], lw=0.6, ls=":")
        fig.text(0.02, 0.05, "Boyajian's star (F3V, v sin i = 84 km/s)\nbehind a Dyson swarm at 1 AU. Each panel\n"
                 "hides approaching, then receding surface:\na Doppler shadow per transit.",
                 color=t["muted"], fontsize=11)
        return fig

    C.save_animation(frame, n_fr, out / f"dyson{tag}", fps=12, dpi=90)


def main():
    args = C.parser(__doc__.splitlines()[0]).parse_args()
    out = C.outdir(args)
    if not args.render_only:
        compute(args, out)
    for th in (["dark", "light"] if args.theme == "both" else [args.theme]):
        render(out, th)


if __name__ == "__main__":
    main()
