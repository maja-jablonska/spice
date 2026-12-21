"""Are the two irradiation optimisations safe? (run: PYTHONPATH=../../../src python verify_safety.py)

(2) compaction: faces i of body 1 with n_i . (c2 - p_i) <= -R2 (R2 = max |p_j - c2|
    over body 2's face centres) cannot see any face of body 2, and vice versa.
    Check: every nonzero row/column of the full coupling matrices is selected, and a
    compacted solver (operators on selected faces, iteration on full vectors) equals
    the full solver, values and gradients.
(1) epoch invariance: circular RocheModel pairs heat identically at every phase.
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from spice.models import IcosphereModel, RocheModel
from spice.models.binary import Binary, add_orbit, evaluate_orbit
from spice.models.irradiation import (_Surface, _mesh_surface, coupling_matrix, mesh_radiosities,
                                      redistribute_absorbed, run_heating, solve_mutual_radiosity)
from spice.models.roche import critical_requiv, semi_major_axis
from spice.models.spots import add_spot

DAY = 1.0 / 365.25
LD = ("logarithmic", (0.45, 0.2))


def binary_of(b1, b2, P, ecc=0.0, incl=80.0, omega=0.0, Omega=0.0, mean_anomaly=0.0):
    return add_orbit(Binary.from_bodies(b1, b2), P=P, ecc=ecc, T=0.0, i=np.deg2rad(incl),
                     omega=np.deg2rad(omega), Omega=np.deg2rad(Omega), mean_anomaly=np.deg2rad(mean_anomaly),
                     reference_time=0.0, vgamma=0.0, orbit_resolution_points=4000)


def roche_pair(n=1280, m1=2.0, m2=1.0, r1=1.6, r2=0.9, P=0.55, t1=10000.0, t2=5000.0, sync=(1.0, 1.0),
               gd=(1.0, 0.32), **orbit):
    p = P * DAY
    b1 = RocheModel.construct(n, r1, m1, m2, [t1], ["teff"], period=p, syncpar=sync[0], gravity_darkening=gd[0])
    b2 = RocheModel.construct(n, r2, m2, m1, [t2], ["teff"], period=p, syncpar=sync[1], gravity_darkening=gd[1])
    return binary_of(b1, b2, p, **orbit)


def sphere_pair(n=1280, m1=2.0, m2=1.0, r1=1.6, r2=0.9, P=1.0, t1=10000.0, t2=5000.0, **orbit):
    b1 = IcosphereModel.construct(n, r1, m1, [t1], ["teff"])
    b2 = IcosphereModel.construct(n, r2, m2, [t2], ["teff"])
    return binary_of(b1, b2, P * DAY, **orbit)


# ---------------------------------------------------------------------------
# (2) compaction
# ---------------------------------------------------------------------------

def can_see(target, source):
    """Conservative: False only where the target face cannot see any source face."""
    c = jnp.mean(source.points, axis=0)
    radius = jnp.max(jnp.linalg.norm(source.points - c, axis=1))
    return jnp.sum((c - target.points) * target.normals, axis=1) > -radius


def compact_solve(s1, s2, f1, f2, albedo1, albedo2, ld1, ld2, n_iterations=8, redistribution1=(0.0, 0.0),
                  redistribution2=(0.0, 0.0), occluder_centers=None, occluder_radii=None, reflection="wilson"):
    """Same algorithm as solve_mutual_radiosity, operators restricted to selected faces."""
    sel1, sel2 = np.asarray(can_see(s1, s2)), np.asarray(can_see(s2, s1))
    i1, i2 = np.nonzero(sel1)[0], np.nonzero(sel2)[0]
    occl = dict(occluder_centers=occluder_centers, occluder_radii=occluder_radii)
    refl1 = ld1 if reflection == "wilson" else ("uniform", ())
    refl2 = ld2 if reflection == "wilson" else ("uniform", ())

    def op(target, ti, source, si, ld):
        k = coupling_matrix(target.points[ti], target.normals[ti], source.points[si], source.normals[si],
                            source.areas[si], ld[0], ld[1], **occl)
        n = target.points.shape[0]
        return lambda x: jnp.zeros(n, x.dtype).at[ti].set(k @ x[si])

    on1, on2 = op(s1, i1, s2, i2, refl2), op(s2, i2, s1, i1, refl1)
    base1 = (on1 if reflection == "wilson" or ld2[0] == "uniform" else op(s1, i1, s2, i2, ld2))(f2)
    base2 = (on2 if reflection == "wilson" or ld1[0] == "uniform" else op(s2, i2, s1, i1, ld1))(f1)

    def reprocess(inc, albedo, s, red):
        a = (1.0 - albedo) * inc
        if red == (0.0, 0.0):
            return a
        return redistribute_absorbed(a, s.areas, s.points, s.center, s.axis, red[0], red[1], 32)

    r1, r2 = reprocess(base1, albedo1, s1, redistribution1), reprocess(base2, albedo2, s2, redistribution2)
    for _ in range(n_iterations - 1):
        r1 = reprocess(base1 + on1(r2), albedo1, s1, redistribution1)
        r2 = reprocess(base2 + on2(r1), albedo2, s2, redistribution2)
    return f1 + r1, f2 + r2, sel1.mean(), sel2.mean()


def check_compaction(label, b1, b2, normals="auto", occluder=None, reflection="wilson",
                     redistribution=((0.0, 0.0), (0.0, 0.0)), grad=False):
    s1, s2 = _mesh_surface(b1, normals), _mesh_surface(b2, normals)
    f1, f2 = mesh_radiosities(b1, 0), mesh_radiosities(b2, 0)
    occl = {} if occluder is None else dict(occluder_centers=occluder[0], occluder_radii=occluder[1])
    # containment
    k12 = np.asarray(coupling_matrix(s1.points, s1.normals, s2.points, s2.normals, s2.areas, *LD, **occl))
    k21 = np.asarray(coupling_matrix(s2.points, s2.normals, s1.points, s1.normals, s1.areas, *LD, **occl))
    sel1, sel2 = np.asarray(can_see(s1, s2)), np.asarray(can_see(s2, s1))
    needed1 = (k12 > 0).any(1) | (k21 > 0).any(0)
    needed2 = (k21 > 0).any(1) | (k12 > 0).any(0)
    missed = int(np.sum(needed1 & ~sel1) + np.sum(needed2 & ~sel2))
    # solver equality
    kw = dict(albedo1=0.0, albedo2=0.4, ld1=LD, ld2=LD, reflection=reflection,
              redistribution1=redistribution[0], redistribution2=redistribution[1], **occl)
    j1, j2 = solve_mutual_radiosity(s1, s2, f1, f2, precompute=True, **kw)
    c1, c2, frac1, frac2 = compact_solve(s1, s2, f1, f2, **kw)
    rel = max(float(jnp.max(jnp.abs(c1 - j1) / j1)), float(jnp.max(jnp.abs(c2 - j2) / j2)))
    heat = max(float(jnp.max(j1 / f1 - 1)), float(jnp.max(j2 / f2 - 1)))
    out = (f"{label:<38} missed {missed}  selected {frac1:.2f}/{frac2:.2f}  needed {needed1.mean():.2f}/"
           f"{needed2.mean():.2f}  pairs {frac1 * frac2:.2f}  max rel dJ {rel:.1e}  (heating up to {100 * heat:.0f}%)")
    if grad:
        def full(a2, c0):
            ld = ("logarithmic", (c0, 0.2))
            return jnp.sum(solve_mutual_radiosity(s1, s2, f1, f2, 0.0, a2, ld, ld, precompute=True)[1] ** 0.25)

        def comp(a2, c0):
            ld = ("logarithmic", (c0, 0.2))
            return jnp.sum(compact_solve(s1, s2, f1, f2, 0.0, a2, ld, ld)[1] ** 0.25)
        gf = jax.grad(full, argnums=(0, 1))(0.4, 0.45)
        gc = jax.grad(comp, argnums=(0, 1))(0.4, 0.45)
        out += "  grad rel " + " ".join(f"{abs(float(a) / float(b) - 1):.1e}" for a, b in zip(gc, gf))
    print(out, flush=True)
    return missed, rel


def part_compaction():
    print("\n== (2) compaction ==")
    worst = []
    q = lambda binary, ph: evaluate_orbit(binary, ph * binary.P)
    cases = [
        ("sphere hot-cool quadrature", q(sphere_pair(), 0.25), {}),
        ("sphere hot-cool conjunction", q(sphere_pair(), 0.0), {}),
        ("sphere twins", q(sphere_pair(r1=1.3, r2=1.3, m1=1.2, m2=1.2, P=1.2), 0.3), {}),
        ("sphere sdB+dM (tiny, hot)", q(sphere_pair(r1=0.18, r2=0.18, m1=0.48, m2=0.14, P=0.1167,
                                                   t1=28000.0, t2=3000.0), 0.3), {}),
        ("sphere gap 0.05 R (nearly touching)", q(sphere_pair(r1=2.0, r2=2.0, m1=2.0, m2=2.0,
                                                             P=_period_for_sep(4.05, 4.0)), 0.3), {}),
        ("sphere wide (a = 40 R)", q(sphere_pair(P=_period_for_sep(40.0, 3.0)), 0.3), {}),
        ("sphere big/small ratio 10", q(sphere_pair(r1=3.0, r2=0.3, P=1.5), 0.3), {}),
        ("sphere radial vs geometric normals", q(sphere_pair(), 0.25), dict(normals="geometric")),
        ("roche hot-cool", q(roche_pair(), 0.25), {}),
        ("roche hot-cool, radial normals", q(roche_pair(), 0.25), dict(normals="radial")),
        ("roche twins", q(roche_pair(m1=1.2, m2=1.2, r1=1.3, r2=1.3, P=0.6, t1=6500.0, t2=6500.0), 0.3), {}),
        ("roche lobe-filling secondary", q(_lobe_filling(), 0.3), {}),
        ("roche q = 0.1", q(roche_pair(m1=2.0, m2=0.2, r1=1.6, r2=0.35, P=0.7), 0.3), {}),
        ("roche eccentric periastron", q(roche_pair(P=0.9, ecc=0.25, omega=50.0), 0.0), {}),
        ("roche eccentric apastron", q(roche_pair(P=0.9, ecc=0.25, omega=50.0), 0.5), {}),
        ("roche horvat + redistribution", q(roche_pair(), 0.25),
         dict(reflection="horvat", redistribution=((0.2, 0.3), (0.5, 0.2)))),
        ("roche + third-body occluder", q(roche_pair(), 0.25), "occluder"),
        ("roche, gradients", q(roche_pair(n=320), 0.25), dict(grad=True)),
    ]
    for label, (b1, b2), kw in cases:
        if kw == "occluder":
            mid = 0.5 * (jnp.asarray(b1.center) + jnp.asarray(b2.center))
            kw = dict(occluder=(mid[None, :] + jnp.array([[0.0, 0.0, 0.4]]), jnp.array([0.5])))
        worst.append(check_compaction(label, b1, b2, **kw))
    print(f"-> missed faces in total: {sum(m for m, _ in worst)}; worst rel dJ {max(r for _, r in worst):.1e}")


def _period_for_sep(a, mtot):
    # Kepler in years with a [R_sun] -> AU
    return (a / 215.032) ** 1.5 / mtot ** 0.5 * 365.25


def _lobe_filling():
    p = 0.55 * DAY
    a = float(semi_major_axis(p, 2.0, 1.0))
    r2 = float(critical_requiv(2.0, 1.0, a, 1280))
    return roche_pair(r2=r2 * 0.999)


# ---------------------------------------------------------------------------
# (1) epoch invariance
# ---------------------------------------------------------------------------

def spread(binary, phases, settings, edit=None, occluder=None):
    temps = []
    for ph in phases:
        b1, b2 = evaluate_orbit(binary, ph * binary.P)
        kw = dict(settings)
        if occluder is not None:
            kw.update(occluder_centers=occluder[None, :], occluder_radii=jnp.array([0.5]))
        h1, h2 = run_heating(b1, b2, teff_index1=0, teff_index2=0, **kw)
        temps.append(np.concatenate([np.asarray(h1.parameters[:, 0]), np.asarray(h2.parameters[:, 0])]))
        heat = np.concatenate([np.asarray(h1.parameters[:, 0] - b1.parameters[:, 0]),
                               np.asarray(h2.parameters[:, 0] - b2.parameters[:, 0])])
    temps = np.array(temps)
    return float(np.max(np.ptp(temps, axis=0))), float(heat.max())


def part_invariance():
    print("\n== (1) epoch invariance of circular Roche heating ==")
    phases = (0.0, 0.11, 0.25, 0.37, 0.5, 0.68, 0.93)
    wil = dict(albedo1=0.0, albedo2=0.4, ld_law1=LD[0], ld_coeffs1=LD[1])
    spotted = roche_pair()
    spotted = spotted._replace(body1=add_spot(spotted.body1, np.deg2rad(60.0), 0.3, 25.0, -2000.0, 0),
                               body2=add_spot(spotted.body2, np.deg2rad(100.0), 2.0, 30.0, 800.0, 0))
    cases = [
        ("default (i 80)", roche_pair(), wil, None),
        ("i 30, omega 40, Omega 70, mean anomaly 33", roche_pair(incl=30.0, omega=40.0, Omega=70.0,
                                                                  mean_anomaly=33.0), wil, None),
        ("syncpar 1.5 / 0.7", roche_pair(sync=(1.5, 0.7)), wil, None),
        ("no gravity darkening", roche_pair(gd=(0.0, 0.0)), wil, None),
        ("spots on both stars", spotted, wil, None),
        ("horvat + redistribution", roche_pair(), dict(wil, reflection="horvat",
                                                       redistribution1=(0.2, 0.3), redistribution2=(0.5, 0.2)), None),
        ("twins, strong mutual heating", roche_pair(m1=1.2, m2=1.2, r1=1.3, r2=1.3, P=0.6, t1=6500.0, t2=6500.0),
         dict(wil, albedo1=0.0), None),
        ("lobe-filling secondary", _lobe_filling(), wil, None),
        ("CONTROL eccentric e = 0.25", roche_pair(P=0.9, ecc=0.25, omega=50.0), wil, None),
        ("CONTROL spheres (circular)", sphere_pair(), wil, None),
        ("CONTROL third body fixed in space", roche_pair(), wil, "between"),
    ]
    for label, binary, settings, occluder in cases:
        if isinstance(occluder, str):   # between the stars at phase 0 only
            b1, b2 = evaluate_orbit(binary, 0.0)
            c1, c2 = jnp.asarray(b1.center), jnp.asarray(b2.center)
            occluder = 0.5 * (c1 + c2) + 0.15 * (c2 - c1)
        s, heat = spread(binary, phases, settings, occluder=occluder)
        print(f"{label:<45} max Teff spread over phases {s:9.2e} K   (heating up to {heat:7.1f} K)", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    if "compaction" in sys.argv[1:] or len(sys.argv) == 1:
        part_compaction()
    if "invariance" in sys.argv[1:] or len(sys.argv) == 1:
        part_invariance()
    print(f"\n{time.time() - t0:.0f} s")
