"""Dyson swarm demo: SED, optical + IR light curves, back-warming map.

Star: Sun-like blackbody with quadratic limb darkening (swap in an aemu emulator
for a line spectrum; the swarm code is emulator-agnostic).
"""
import os, sys, time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spice.models import (IcosphereModel, dyson_swarm, evaluate_swarm, occlude_by_swarm,
                          swarm_temperatures, irradiate_by_swarm, swarm_observed_flux)
from spice.models.swarm import reflected_fraction
from spice.spectrum import Blackbody, simulate_observed_flux
from spice.constants import AU_RSUN

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
TEFF = 5772.0
bb = Blackbody(ld_law="quadratic", ld_coeffs=[0.4, 0.25])
star = IcosphereModel.construct(5000, 1.0, 1.0, [TEFF], ["Teff"])

# ---------------------------------------------------------------- 1 AU swarm
# 100k panels of 0.3 R_sun (~2e5 km) in a +-10 deg band, edge-on: ~5% covering.
swarm = dyson_swarm(100_000, AU_RSUN, 0.3, max_inclination=10.0, albedo=0.2,
                    inner_fraction=0.5, key=jax.random.PRNGKey(1))
print(f"covering fraction {float(swarm.covering_fraction):.3f}")
temps = swarm_temperatures(swarm, star, 0)
print(f"panel T: inner {float(temps.inner.mean()):.0f} K, outer {float(temps.outer.mean()):.0f} K")
warm = irradiate_by_swarm(star, swarm, 0, temperatures=temps)
print(f"1 AU back-warming: max dT = {float((warm.parameters[:, 0] - TEFF).max())*1e3:.2f} mK")

# SED
wl = jnp.log10(jnp.geomspace(2000.0, 3e6, 400))
host = simulate_observed_flux(bb.intensity, star, wl)
occ = occlude_by_swarm(star, swarm)
host_occ = simulate_observed_flux(bb.intensity, occ, wl)
sw_flux = swarm_observed_flux(wl, swarm, star, 0, host_flux=host, temperatures=temps)
lam = 10 ** np.asarray(wl)
lam_um = lam / 1e4
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.loglog(lam_um, lam * np.asarray(host[:, 0]), color="0.6", lw=1, label="star alone")
ax.loglog(lam_um, lam * np.asarray(host_occ[:, 0] + sw_flux[:, 0]), color="C0", lw=2, label="star + swarm")
ax.loglog(lam_um, lam * np.asarray(sw_flux[:, 0]), color="C3", ls="--", label="swarm (thermal + reflected)")
ax.set_xlabel("wavelength [µm]"); ax.set_ylabel(r"$\lambda F_\lambda$ at 10 pc [erg s$^{-1}$ cm$^{-2}$]")
ax.set_ylim(np.max(lam * np.asarray(host[:, 0])) * 1e-6, np.max(lam * np.asarray(host[:, 0])) * 3)
ax.set_title(f"Sun + Dyson swarm at 1 AU (covering {float(swarm.covering_fraction):.1%}, T≈{float(temps.outer.mean()):.0f} K)")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/sed.png", dpi=150)

# Light curves (optical 5500 A and 12 um), jit one time step
wl_lc = jnp.log10(jnp.array([5500.0, 120000.0]))
host_lc = simulate_observed_flux(bb.intensity, star, wl_lc)

@jax.jit
def step(t):
    s = evaluate_swarm(swarm, t)
    m = occlude_by_swarm(star, s)
    f_star = simulate_observed_flux(bb.intensity, m, wl_lc)
    f_sw = swarm_observed_flux(wl_lc, s, star, 0, host_flux=host_lc, temperatures=temps)
    return (f_star + f_sw)[:, 0]

times = np.arange(0.0, 120.0, 0.1)
t0 = time.time()
lc = np.array([np.asarray(step(t)) for t in times])
print(f"light curve: {len(times)} steps in {time.time() - t0:.0f} s")
lc = lc / np.array([float(host_lc[0, 0]), np.median(lc[:, 1])])
fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axs[0].plot(times, lc[:, 0], color="C0", lw=0.8); axs[0].set_ylabel("V (5500 Å)\n/ unobscured star")
axs[0].axhline(1, color="0.6", lw=0.6, ls=":")
axs[1].plot(times, lc[:, 1], color="C3", lw=0.8); axs[1].set_ylabel("12 µm\n/ median")
axs[1].set_xlabel("time [d]")
fig.suptitle("Edge-on swarm band at 1 AU: 1e5 collectors of 0.3 R☉, each transit ~13 h")
fig.tight_layout(); fig.savefig(f"{OUT}/lightcurve_1au.png", dpi=150)
np.savez(f"{OUT}/lightcurve_1au.npz", times=times, lc=lc)

# ------------------------------------------------------- close, hot ring
# Ring of 60 panels at 4 R_sun: back-warming and a reflection phase curve.
ring = dyson_swarm(60, 4.0, 0.25, max_inclination=0.0, albedo=0.3, inner_fraction=0.5)
rtemps = swarm_temperatures(ring, star, 0)
hot = irradiate_by_swarm(star, ring, 0, temperatures=rtemps)
dT = np.asarray(hot.parameters[:, 0] - TEFF)
print(f"4 R_sun ring: panel T {float(rtemps.outer.mean()):.0f} K, star dT max {dT.max():.1f} K, "
      f"reflected fraction {float(reflected_fraction(ring, star)):.2e}")
c = np.asarray(star.d_centers)
lat = np.degrees(np.arcsin(c[:, 1])); lon = np.degrees(np.arctan2(c[:, 0], c[:, 2]))
fig, ax = plt.subplots(figsize=(7, 3.5))
sc = ax.scatter(lon, lat, c=dT, s=6, cmap="inferno")
fig.colorbar(sc, label="ΔTeff [K]"); ax.set_xlabel("longitude [deg]"); ax.set_ylabel("latitude [deg]")
ax.set_title(f"Back-warming by a ring at 4 R☉ (panels {float(rtemps.outer.mean()):.0f} K)")
fig.tight_layout(); fig.savefig(f"{OUT}/heating_map.png", dpi=150)

# Spectrum change from heating: ratio of heated / intrinsic star (no occultation)
wl2 = jnp.log10(jnp.geomspace(3000.0, 25000.0, 200))
ratio = simulate_observed_flux(bb.intensity, hot, wl2)[:, 0] / simulate_observed_flux(bb.intensity, star, wl2)[:, 0]
print(f"heated/intrinsic flux at 3000 A {float(ratio[0]):.4f}, at 2.5 um {float(ratio[-1]):.4f}")
print("done")
