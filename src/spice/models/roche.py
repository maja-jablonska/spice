"""Tidally and rotationally distorted (Roche) stellar surfaces.

A star in a close binary fills an equipotential of the Roche potential. In units
of the orbital separation ``a``, with the star at the origin, the companion at
``(1, 0, 0)`` and ``z`` along the orbital angular momentum, the (dimensionless,
Wilson 1979) potential of a star rotating ``F`` times the orbital rate is::

    Omega(x, y, z) = 1/r + q * (1/r2 - x) + F**2 * (1 + q) * (x**2 + y**2) / 2

where ``r = |(x, y, z)|``, ``r2 = |(x - 1, y, z)|`` and ``q = M_companion / M_star``.
The surface gravity is ``g = G M_star / a**2 * |grad Omega|``.

:class:`RocheModel` meshes that surface: every icosphere vertex and face centre
is moved along its ray from the stellar centre onto the equipotential whose
enclosed volume equals ``4/3 pi requiv**3`` (the PHOEBE ``requiv`` convention).
The model then

- takes ``mus`` from the true facet normals, not the radial direction;
- takes ``log_gs`` from the Roche potential gradient (tides + rotation);
- applies von Zeipel gravity darkening, ``T**4 ~ g**beta``, to its intrinsic
  Teff (``base_teff``) to fill the Teff column, unless ``override_teff``;
- carries the rigid rotation velocity field ``F * Omega_orb x r``;
- is turned by :func:`~spice.models.binary.evaluate_orbit` at every time so its
  tidal bulge points at the companion.

On an eccentric orbit the star is re-shaped at every time for the current
separation at constant volume (Wilson 1979, as PHOEBE), from a table built once
by :func:`roche_eccentric_shape` (called by ``add_orbit``). The surface
is star-shaped by construction, so detached and semi-detached stars are
supported; contact (overflowing) envelopes are not.
"""
from __future__ import annotations

import functools
import math
import warnings
from typing import List, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np

from spice.constants import G_SI, SOLAR_MASS_KG, SOLAR_RAD_M, SOLAR_RAD_KM
from spice.utils.dtypes import float_dtype as _float_dtype

from .mesh_generation import icosphere
from .mesh_model import (
    DEFAULT_FOURIER_ORDER,
    DEFAULT_MAX_PULSATION_MODE_PARAMETER,
    LOG_G_NAMES,
    MeshModel,
    _default_los_vector,
    _mesh_volume,
    _with_pulsation_acceleration,
    create_harmonics_params,
)
from .utils import calculate_axis_radii, cast_normalized_to_los, rotation_matrix, rotation_matrix_prim

# Same year as the orbit utilities (Julian year), so periods agree with add_orbit.
YEAR_TO_S = 365.25 * 24 * 3600.0
# G M_sun / R_sun^2 [m/s^2], as used for spherical meshes in mesh_model.
_GM_SUN_OVER_RSUN2 = 274.20011165737316

TEFF_NAMES = ('teff', 't_eff', 't eff', 'teffs', 't_effs', 't effs',
              'effective_temperature', 'effective temperature')
_GRID_PREFIXES = ('marcs', 'atlas', 'atlas9', 'atlas12', 'phoenix', 'kurucz', 'tlusty')

# Ray search: first crossing of the equipotential on a coarse grid out to
# _RHO_MAX separations, then bracketed Newton.
_RHO_MAX = 1.5
_N_SCAN = 384
_N_NEWTON = 40
_N_BISECT_POTENTIAL = 64
# requiv up to this far above the meshed critical volume counts as lobe-filling.
_LOBE_FILLING_RTOL = 1e-3


def _canonical(name: str) -> str:
    lowered = name.lower()
    prefix, sep, rest = lowered.partition('_')
    return rest if sep and prefix in _GRID_PREFIXES else lowered


# ---------------------------------------------------------------------------
# Potential
# ---------------------------------------------------------------------------

def roche_potential(xyz, q, F=1.0, d=1.0):
    """Dimensionless Roche potential at ``xyz`` (units of the semi-major axis ``a``).

    Args:
        xyz: Positions, shape ``(..., 3)``, relative to the star's centre, with
            the companion at ``(d, 0, 0)`` and ``z`` along the orbital angular momentum.
        q: Mass ratio ``M_companion / M_star``.
        F: Synchronicity, the star's rotation rate over the mean orbital rate.
        d: Instantaneous separation over ``a`` (1 on a circular orbit; Wilson 1979).
    """
    xyz = jnp.asarray(xyz)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r = jnp.sqrt(x * x + y * y + z * z)
    r2 = jnp.sqrt((x - d) ** 2 + y * y + z * z)
    return 1.0 / r + q * (1.0 / r2 - x / (d * d)) + 0.5 * F * F * (1.0 + q) * (x * x + y * y)


def roche_gradient(xyz, q, F=1.0, d=1.0):
    """Gradient of :func:`roche_potential`, shape ``(..., 3)``. Points inward at the surface."""
    xyz = jnp.asarray(xyz)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r3 = (x * x + y * y + z * z) ** 1.5
    r23 = ((x - d) ** 2 + y * y + z * z) ** 1.5
    c = F * F * (1.0 + q)
    gx = -x / r3 - q * (x - d) / r23 - q / (d * d) + c * x
    gy = -y / r3 - q * y / r23 + c * y
    gz = -z / r3 - q * z / r23
    return jnp.stack([gx, gy, gz], axis=-1)


@jax.jit
def lagrange_l1(q, F=1.0, d=1.0):
    """Inner Lagrangian point ``x_L1`` on the line of centres (units of ``a``; companion at ``d``)."""
    q = jnp.asarray(q, dtype=_float_dtype())
    F = jnp.asarray(F, dtype=_float_dtype())
    d = jnp.asarray(d, dtype=_float_dtype())

    def dphi(x):
        return -1.0 / x ** 2 + q / (d - x) ** 2 - q / (d * d) + F * F * (1.0 + q) * x

    def body(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        neg = dphi(mid) < 0
        return jnp.where(neg, mid, lo), jnp.where(neg, hi, mid)

    lo, hi = jax.lax.fori_loop(0, 200, body, (1e-9 * d, (1.0 - 1e-9) * d))
    return 0.5 * (lo + hi)


@jax.jit
def critical_potential(q, F=1.0, d=1.0):
    """Roche potential at L1: surfaces with a larger potential are detached."""
    x = lagrange_l1(q, F, d)
    return roche_potential(jnp.stack([x, 0.0 * x, 0.0 * x]), q, F, d)


def semi_major_axis(period: float, mass: float, companion_mass: float) -> float:
    """Kepler's third law: separation [R_sun] for ``period`` in **years** (as in ``add_orbit``) and masses in M_sun."""
    p = period * YEAR_TO_S
    a = (G_SI * (mass + companion_mass) * SOLAR_MASS_KG * p * p / (4.0 * jnp.pi ** 2)) ** (1.0 / 3.0)
    return a / SOLAR_RAD_M


def eggleton_roche_lobe_radius(q):
    """Eggleton (1983) volume-equivalent Roche-lobe radius over the separation.

    ``q = M_companion / M_star`` (the convention of this module; Eggleton's own
    ratio is the inverse). Accurate to ~1% for synchronous rotation.
    """
    qe = 1.0 / jnp.asarray(q)
    q23 = qe ** (2.0 / 3.0)
    return 0.49 * q23 / (0.6 * q23 + jnp.log1p(qe ** (1.0 / 3.0)))


# ---------------------------------------------------------------------------
# Surface
# ---------------------------------------------------------------------------

def _ray_radii(dirs, potential, q, F, d=1.0):
    """Distance along each unit ray to the first crossing of ``Omega = potential``.

    NaN where a ray never reaches the potential within ``_RHO_MAX``. A coarse
    scan brackets the first crossing; where the scan steps over a narrow dip
    below the potential (the neck at L1 of a near-critical surface) the
    first minimum along the ray is refined by golden section instead, and a ray
    that just touches the potential there (a lobe-filling star) ends at that
    minimum, the L1 cusp. The root is found without gradients and then refined
    by one Newton step with them, so derivatives with respect to ``potential``,
    ``q`` and ``F`` are the exact implicit-function ones (except at the cusp,
    where they are singular and left out).
    """
    sg = jax.lax.stop_gradient
    p0, q0, F0, d0 = sg(potential), sg(q), sg(F), sg(d)
    rhos = jnp.linspace(_RHO_MAX / _N_SCAN, _RHO_MAX, _N_SCAN, dtype=dirs.dtype) * d0

    def f_ray(rho, p, qq, FF):
        return roche_potential(rho[..., None] * dirs, qq, FF, d0) - p

    vals = roche_potential(rhos[None, :, None] * dirs[:, None, :], q0, F0, d0) - p0
    # The star's own surface is crossed before the first minimum of the
    # potential along the ray; anything later (behind the companion, past L2/L3)
    # belongs to another surface.
    rising = vals[:, 1:] > vals[:, :-1]
    k = jnp.where(jnp.any(rising, axis=1), jnp.argmax(rising, axis=1), _N_SCAN - 1)
    below = vals < 0
    idx = jnp.argmax(below, axis=1)
    found_scan = jnp.any(below, axis=1) & (idx <= k)
    scan_lo = jnp.where(idx > 0, rhos[jnp.maximum(idx - 1, 0)], 1e-9 * d0)
    scan_hi = rhos[idx]

    # Golden-section refinement of that first minimum.
    a0 = rhos[jnp.maximum(k - 1, 0)]
    b0 = rhos[jnp.minimum(k + 1, _N_SCAN - 1)]
    invphi = (math.sqrt(5.0) - 1.0) / 2.0

    def golden(_, ab):
        a, b = ab
        c = b - invphi * (b - a)
        d = a + invphi * (b - a)
        left = f_ray(c, p0, q0, F0) < f_ray(d, p0, q0, F0)
        return jnp.where(left, a, c), jnp.where(left, d, b)

    a, b = jax.lax.fori_loop(0, 60, golden, (a0, b0))
    rho_min = 0.5 * (a + b)
    f_min = f_ray(rho_min, p0, q0, F0)
    touches = ~found_scan & (f_min <= 1e-9 * jnp.abs(p0))
    found = found_scan | touches
    lo = jnp.where(found_scan, scan_lo, jnp.where(k > 0, a0, 1e-9 * d0))
    hi = jnp.where(found_scan, scan_hi, rho_min)

    def f_df(rho, p, qq, FF, dd):
        pts = rho[:, None] * dirs
        f = roche_potential(pts, qq, FF, dd) - p
        df = jnp.sum(roche_gradient(pts, qq, FF, dd) * dirs, axis=1)
        return f, df

    def newton(_, state):
        x, lo, hi = state
        f, df = f_df(x, p0, q0, F0, d0)
        lo = jnp.where(f > 0, x, lo)
        hi = jnp.where(f > 0, hi, x)
        step = x - f / jnp.where(df != 0, df, -1.0)
        inside = (step > lo) & (step < hi)
        return jnp.where(inside, step, 0.5 * (lo + hi)), lo, hi

    x, _, _ = jax.lax.fori_loop(0, _N_NEWTON, newton, (0.5 * (lo + hi), lo, hi))
    # A touching ray never gets f < 0, so the bracket keeps hi = rho_min.
    x = sg(jnp.where(touches, rho_min, x))
    f, df = f_df(x, potential, q, F, d)
    regular = df < -1e-6
    x = x - jnp.where(regular, f / jnp.where(regular, df, -1.0), 0.0)
    return jnp.where(found, x, jnp.nan)


def _directions(points):
    norms = jnp.linalg.norm(points, axis=1, keepdims=True)
    valid = norms[:, 0] > 0
    dirs = jnp.where(valid[:, None], points / jnp.where(norms > 0, norms, 1.0),
                     jnp.array([1.0, 0.0, 0.0], dtype=points.dtype))
    return dirs, valid


def _surface_vertices(dirs, valid, potential, q, F, d=1.0):
    rho = _ray_radii(dirs, potential, q, F, d)
    return jnp.where(valid[:, None], rho[:, None] * dirs, 0.0)


@jax.jit
def _potential_for_volume(unit_vertices, faces, q, F, requiv, d=1.0):
    """Potential whose meshed surface encloses ``4/3 pi requiv**3`` (units of a), companion at ``d``."""
    dirs, valid = _directions(unit_vertices)
    target = 4.0 / 3.0 * jnp.pi * requiv ** 3

    def volume(p, qq, FF, dd):
        return _mesh_volume(_surface_vertices(dirs, valid, p, qq, FF, dd), faces)

    sg = jax.lax.stop_gradient
    q0, F0, r0, d0 = sg(q), sg(F), sg(requiv), sg(d)
    p_crit = critical_potential(q0, F0, d0)
    # Volume decreases with the potential. hi bounds Omega on a sphere of requiv/2.
    lo = p_crit * (1.0 + 1e-10)
    hi = 2.0 / r0 + 3.0 * q0 / d0 + F0 * F0 * (1.0 + q0) * d0 * d0 + 1.0

    def bisect(_, bracket):
        lo, hi = bracket
        mid = 0.5 * (lo + hi)
        v = volume(mid, q0, F0, d0)
        too_big = ~(v < target)          # NaN (ray escaped) counts as too big
        return jnp.where(too_big, mid, lo), jnp.where(too_big, hi, mid)

    lo, hi = jax.lax.fori_loop(0, _N_BISECT_POTENTIAL, bisect, (lo, hi))
    p = sg(0.5 * (lo + hi))
    v, dv = jax.jvp(lambda pp: volume(pp, q, F, d), (p,), (jnp.ones_like(p),))
    p = p - (v - 4.0 / 3.0 * jnp.pi * requiv ** 3) / dv
    return p, critical_potential(q, F, d)


def _concrete(x) -> Optional[float]:
    try:
        return float(x)
    except Exception:  # traced under jit/grad: skip Python-side checks
        return None


def critical_requiv(q: float, F: float = 1.0, separation: float = 1.0, n_vertices: int = 5120,
                    d: float = 1.0) -> float:
    """Volume-equivalent radius of the critical (L1) surface, PHOEBE's ``requiv_max``.

    Args:
        q: ``M_companion / M_star``.
        F: Synchronicity.
        separation: Semi-major axis; the result has its units (1 = units of a).
        n_vertices: Mesh resolution used for the volume.
        d: Instantaneous separation over the semi-major axis (``1 - e`` at
            periastron, where an eccentric orbit's lobe is smallest).
    """
    verts, faces, _, _ = icosphere(n_vertices)
    verts = jnp.asarray(verts, dtype=_float_dtype())
    dirs, valid = _directions(verts)
    q, F, d = (jnp.asarray(x, verts.dtype) for x in (q, F, d))
    p = critical_potential(q, F, d)
    v = _mesh_volume(_surface_vertices(dirs, valid, p, q, F, d), faces)
    return separation * (3.0 * v / (4.0 * jnp.pi)) ** (1.0 / 3.0)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _darkening_scale(log_gs, areas, beta):
    """Von Zeipel factor on Teff, ``T**4 ~ g**beta``, normalised so ``sum(A T**4)`` is unchanged."""
    g_beta = jnp.power(10.0, beta * (log_gs - jnp.max(log_gs)))
    return (g_beta * jnp.sum(areas) / jnp.sum(areas * g_beta)) ** 0.25

def _teff_mask(mesh):
    teff_index = mesh.roche_parameters[7]
    return (jnp.arange(mesh.parameters.shape[1]) == teff_index) & (teff_index >= 0)


def _darken(mesh):
    """Write ``base_teff`` times the gravity-darkening factor (and any pulsation factor) into the Teff column."""
    if getattr(mesh, "base_teff", None) is None:
        return mesh
    teff = mesh.base_teff * _darkening_scale(mesh.static_log_gs, mesh.base_areas, mesh.roche_parameters[6])
    factor = getattr(mesh, "teff_pulsation_factor", None)
    if factor is not None:                       # pulsation acts on the darkened Teff
        teff = teff * factor
    return mesh._replace(parameters=jnp.where(_teff_mask(mesh)[None, :], teff[:, None], mesh.parameters))


def edits_base_teff(edit):
    """Make a parameter-editing function act on ``base_teff`` of gravity-darkened meshes.

    The edit sees a mesh whose Teff column holds the intrinsic (pre-darkening)
    Teff; whatever it leaves there becomes the new ``base_teff``, and the column
    is darkened again. Other meshes are passed through unchanged.
    """
    @functools.wraps(edit)
    def wrapper(mesh, *args, **kwargs):
        if getattr(mesh, "base_teff", None) is None:
            return edit(mesh, *args, **kwargs)
        mask = _teff_mask(mesh)[None, :]
        exposed = mesh._replace(parameters=jnp.where(mask, mesh.base_teff[:, None], mesh.parameters))
        edited = edit(exposed, *args, **kwargs)
        base = jnp.sum(jnp.where(mask, edited.parameters, 0.0), axis=1)
        return _darken(edited._replace(base_teff=base))
    return wrapper


def run_darkening(mesh, beta=None, base_teff=None):
    """Recompute the gravity-darkened Teff column of a Roche mesh.

    The column becomes ``base_teff * (g**beta sum(A) / sum(A g**beta))**0.25`` for
    the mesh's current shape. Construction and every eccentric-orbit epoch already
    do this; call it yourself to change ``beta`` or the intrinsic Teff, or to get
    the un-heated Teff of an irradiated mesh back. Both may be JAX values, so they
    can be fitted.

    Args:
        mesh: a :class:`RocheModel` (or one of its epochs).
        beta: new bolometric exponent in ``T**4 ~ g**beta`` (PHOEBE ``gravb_bol``);
            ``None`` keeps the current one.
        base_teff: new intrinsic Teff, a scalar or one value per element; ``None``
            keeps ``mesh.base_teff``. Required for a mesh built with
            ``override_teff=True``, which then becomes darkened like any other.

    Returns:
        The mesh with its Teff column (and ``base_teff``, ``beta``) updated.
    """
    if not is_roche(mesh):
        raise ValueError("run_darkening needs a RocheModel.")
    if _concrete(mesh.roche_parameters[7]) is not None and _concrete(mesh.roche_parameters[7]) < 0:
        raise ValueError("this RocheModel has no Teff column (pass teff_index to construct).")
    rp = mesh.roche_parameters
    if beta is not None:
        mesh = mesh._replace(roche_parameters=rp.at[6].set(jnp.asarray(beta, dtype=rp.dtype)))
    if base_teff is not None:
        base = jnp.broadcast_to(jnp.asarray(base_teff, dtype=mesh.parameters.dtype), (mesh.parameters.shape[0],))
        mesh = mesh._replace(base_teff=base)
    if mesh.base_teff is None:
        raise ValueError("this mesh was built with override_teff=True and has no base_teff; "
                         "pass base_teff to darken it.")
    return _darken(mesh)


def _facet_normals(triangles, centers, body_center):
    cross = jnp.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = cross / (jnp.linalg.norm(cross, axis=1, keepdims=True) + 1e-30)
    sign = jnp.where(jnp.sum((centers - body_center) * normals, axis=1) < 0, -1.0, 1.0)
    return normals * sign[:, None]


def is_roche(mesh) -> bool:
    """True for a tidally distorted mesh (static under jit: it is pytree structure)."""
    return getattr(mesh, "roche_parameters", None) is not None


class RocheModel(MeshModel):
    """Roche-lobe-shaped stellar model — build with :meth:`RocheModel.construct`.

    Behaves like :class:`~spice.models.mesh_model.IcosphereModel` (same fields,
    pytree, synthesis, occlusion, irradiation), except:

    - :attr:`mus` uses the facet normals of the distorted surface;
    - :attr:`log_gs` is the Roche effective gravity (tides + rotation);
    - its rotation is the synchronous (``F`` times orbital) rigid rotation set at
      construction, so :func:`~spice.models.mesh_transform.add_rotation` and
      :func:`~spice.models.mesh_transform.evaluate_rotation` refuse it;
    - in a :class:`~spice.models.binary.Binary` it is turned at every time so
      its long axis points at the companion.

    ``radius`` is the volume-equivalent radius ``requiv``; ``areas`` keep the
    package convention (physical area / ``radius**2``).
    """

    @property
    def normals(self):
        """Outward unit facet normals in the world frame."""
        return _facet_normals(self.mesh_elements, self.centers, self.center)

    @property
    def mus(self):
        return cast_normalized_to_los(self.normals, self.los_vector)

    def _roche_g(self):
        q, F, a, d = (self.roche_parameters[i] for i in (0, 1, 2, 5))
        d_body = (self.centers - self.center) @ self.body_frame
        return _GM_SUN_OVER_RSUN2 * self.mass / a ** 2 * jnp.linalg.norm(roche_gradient(d_body / a, q, F, d), axis=-1)

    @property
    def static_log_gs(self):
        """log10 Roche effective gravity (tides + rotation) in cgs, without the pulsational acceleration.

        Gravity darkening follows this one: pulsational Teff changes come from the
        modes' Teff laws, not from von Zeipel's law.
        """
        return jnp.log10(self._roche_g() * 100.0)

    @property
    def log_gs(self):
        """log10 effective gravity in cgs: Roche gravity plus the pulsational acceleration."""
        g = _with_pulsation_acceleration(self, self.centers - self.center, self._roche_g())
        return jnp.log10(g * 100.0)

    @property
    def mass_ratio(self):
        """``q = M_companion / M_star``."""
        return self.roche_parameters[0]

    @property
    def syncpar(self):
        return self.roche_parameters[1]

    @property
    def separation(self):
        """Semi-major axis the shape was built for [R_sun]."""
        return self.roche_parameters[2]

    @property
    def instantaneous_separation(self):
        """Current separation [R_sun] (``a`` on a circular orbit; follows an eccentric one)."""
        return self.roche_parameters[2] * self.roche_parameters[5]

    @property
    def potential(self):
        """Dimensionless Roche potential of the surface."""
        return self.roche_parameters[4]

    @classmethod
    def construct(cls, n_vertices: int,
                  requiv: float,
                  mass: float,
                  companion_mass: float,
                  parameters,
                  parameter_names: List[str],
                  period: Optional[float] = None,
                  separation: Optional[float] = None,
                  syncpar: float = 1.0,
                  gravity_darkening: Optional[float] = 0.32,
                  teff_index: Optional[int] = None,
                  override_teff: bool = False,
                  max_pulsation_mode: int = DEFAULT_MAX_PULSATION_MODE_PARAMETER,
                  max_fourier_order: int = DEFAULT_FOURIER_ORDER,
                  override_log_g: bool = False,
                  log_g_index: Optional[int] = None) -> "RocheModel":
        """Mesh a star on its Roche equipotential.

        Args:
            n_vertices: Mesh resolution request, as in :meth:`IcosphereModel.construct`
                (a target number of faces, rounded up to an icosphere level).
            requiv: Volume-equivalent radius [R_sun] (PHOEBE's ``requiv``).
            mass: This star's mass [M_sun].
            companion_mass: The companion's mass [M_sun]; ``q = companion_mass / mass``.
            parameters: As in :meth:`IcosphereModel.construct`. The Teff column is
                the *intrinsic* Teff, stored as :attr:`base_teff`: a scalar is the
                star's effective temperature, and gravity darkening redistributes it
                so that ``sum(A T**4) = Teff**4 sum(A)`` (luminosity kept). A
                per-element Teff (e.g. spots) is darkened element by element.
            parameter_names: Parameter names; log g and Teff columns are found by name.
            period: Orbital period in **years** (as in :func:`~spice.models.binary.add_orbit`).
            separation: Orbital separation [R_sun]. Give exactly one of ``period`` / ``separation``.
            syncpar: Rotation rate over the orbital rate (PHOEBE ``syncpar``).
            gravity_darkening: Bolometric gravity-darkening exponent ``beta`` with
                ``T**4 ~ g**beta`` (PHOEBE ``gravb_bol``): 0.32 for convective,
                1.0 for radiative envelopes; ``None`` or 0 to keep Teff uniform.
            teff_index: Index of the Teff column if no name in ``parameter_names`` matches.
            override_teff: Use the Teff column exactly as passed and never change it
                (no gravity darkening, no re-darkening along eccentric orbits), like
                ``override_log_g``. Use it to fit a Teff map directly or to impose
                your own temperature distribution.
            max_pulsation_mode, max_fourier_order: As in :meth:`IcosphereModel.construct`.
            override_log_g: Keep the log g values passed in ``parameters``.
            log_g_index: Index of the log g column if no name matches.

        Raises:
            ValueError: if the star overflows its Roche lobe, or on inconsistent arguments.
        """
        if (period is None) == (separation is None):
            raise ValueError("Give exactly one of period (years) or separation (R_sun).")
        dtype = _float_dtype()
        mass = jnp.asarray(mass, dtype=dtype)
        companion_mass = jnp.asarray(companion_mass, dtype=dtype)
        if separation is None:
            separation = semi_major_axis(jnp.asarray(period, dtype=dtype), mass, companion_mass)
        a = jnp.asarray(separation, dtype=dtype)
        q = companion_mass / mass
        F = jnp.asarray(syncpar, dtype=dtype)
        requiv = jnp.asarray(requiv, dtype=dtype)

        from spice.utils import log
        with log.timed(
            f"Constructing RocheModel (resolution request {n_vertices} faces)",
            "RocheModel constructed in {elapsed:.1f} s",
        ):
            unit_vertices, faces, _, unit_centers = icosphere(n_vertices)
            unit_vertices = jnp.asarray(unit_vertices, dtype=dtype)
            unit_centers = jnp.asarray(unit_centers, dtype=dtype)

            potential, p_crit = _potential_for_volume(unit_vertices, faces, q, F, requiv / a)
            pc, pcrit_c = _concrete(potential), _concrete(p_crit)
            if pc is not None and pcrit_c is not None and not pc > pcrit_c * (1.0 + 1e-8):
                r_max = float(critical_requiv(float(q), float(F), float(a), n_vertices))
                if float(requiv) <= r_max * (1.0 + _LOBE_FILLING_RTOL):
                    # Lobe-filling (semi-detached): the critical surface itself.
                    potential = p_crit
                else:
                    raise ValueError(
                        f"requiv = {float(requiv):.4g} R_sun overflows the Roche lobe "
                        f"(critical requiv = {r_max:.4g} R_sun for q = {float(q):.4g}, F = {float(F):.4g}, "
                        f"a = {float(a):.4g} R_sun). Contact envelopes are not supported.")

            vdirs, vvalid = _directions(unit_vertices)
            cdirs, cvalid = _directions(unit_centers)
            vertices = _surface_vertices(vdirs, vvalid, potential, q, F) * a
            centers = _surface_vertices(cdirs, cvalid, potential, q, F) * a
            if _concrete(jnp.sum(vertices)) is not None and not (
                    bool(jnp.all(jnp.isfinite(vertices))) and bool(jnp.all(jnp.isfinite(centers)))):
                raise ValueError("Could not mesh the Roche surface (a ray never reached the equipotential); "
                                 "the star is too close to critical rotation or to its lobe.")

            triangles = vertices[faces.astype(jnp.int32)]
            areas = 0.5 * jnp.linalg.norm(jnp.cross(triangles[:, 1] - triangles[:, 0],
                                                    triangles[:, 2] - triangles[:, 0]), axis=1) / requiv ** 2

            # Rigid rotation F * Omega_orb about +z (the orbital angular momentum).
            omega_orb = jnp.sqrt(G_SI * (mass + companion_mass) * SOLAR_MASS_KG / (a * SOLAR_RAD_M) ** 3)
            omega_rot = F * omega_orb
            rotation_velocities = omega_rot * SOLAR_RAD_KM * jnp.stack(
                [-centers[:, 1], centers[:, 0], jnp.zeros_like(centers[:, 0])], axis=1)
            # Package convention: surface velocity = (v/R) * (r x axis), so the axis is -L.
            rotation_axis = jnp.array([0.0, 0.0, -1.0], dtype=dtype)

            parameters = jnp.atleast_1d(jnp.asarray(parameters, dtype=dtype))
            if parameters.ndim == 1:
                parameters = jnp.repeat(parameters[jnp.newaxis, :], repeats=areas.shape[0], axis=0)
            if len(parameter_names) != parameters.shape[1]:
                raise ValueError("parameter_names must have the same length as the number of parameters.")

            beta_value = 0.0 if gravity_darkening is None else gravity_darkening
            log_g_name_indices = [i for i, pn in enumerate(parameter_names) if pn in LOG_G_NAMES]
            if log_g_index is None and log_g_name_indices:
                log_g_index = log_g_name_indices[0]
            if teff_index is None:
                teff_matches = [i for i, pn in enumerate(parameter_names) if _canonical(pn) in TEFF_NAMES]
                teff_index = teff_matches[0] if teff_matches else None

            roche_parameters = jnp.stack([
                q, F, a, omega_rot, potential, jnp.ones_like(q),
                jnp.asarray(beta_value, dtype=dtype) * jnp.ones_like(q),
                jnp.asarray(-1.0 if teff_index is None else float(teff_index), dtype=dtype),
            ]).astype(dtype)
            body_frame = jnp.eye(3, dtype=dtype)
            harmonics_params = create_harmonics_params(max_pulsation_mode)

            model = MeshModel.__new__(
                cls, 0., requiv, mass,
                d_vertices=vertices,
                faces=faces,
                d_centers=centers,
                base_areas=areas,
                parameters=parameters,
                log_g_index=log_g_index,
                override_log_g=override_log_g,
                rotation_velocities=rotation_velocities,
                vertices_pulsation_offsets=jnp.zeros_like(vertices),
                center_pulsation_offsets=jnp.zeros_like(centers),
                area_pulsation_offsets=jnp.zeros_like(areas),
                pulsation_velocities=jnp.zeros_like(centers),
                rotation_axis=rotation_axis,
                rotation_matrix=rotation_matrix(rotation_axis),
                rotation_matrix_prim=rotation_matrix_prim(rotation_axis),
                axis_radii=calculate_axis_radii(centers, rotation_axis),
                rotation_velocity=omega_rot * requiv * SOLAR_RAD_KM,
                orbital_velocity=0.,
                occluded_areas=jnp.zeros_like(areas),
                los_vector=_default_los_vector(),
                max_pulsation_mode=max_pulsation_mode,
                max_fourier_order=max_fourier_order,
                spherical_harmonics_parameters=harmonics_params,
                pulsation_periods=jnp.nan * jnp.ones(harmonics_params.shape[0], dtype=dtype),
                fourier_series_parameters=jnp.nan * jnp.ones(
                    (harmonics_params.shape[0], 3, max_fourier_order, 2), dtype=dtype),
                pulsation_axes=rotation_axis.reshape((1, 3)).repeat(harmonics_params.shape[0], axis=0),
                pulsation_angles=jnp.zeros((harmonics_params.shape[0], 1), dtype=dtype),
                pulsation_travelling=jnp.zeros(harmonics_params.shape[0], dtype=dtype),
                roche_parameters=roche_parameters,
                body_frame=body_frame)

            log_gs = model.log_gs
            if override_log_g:
                warnings.warn("override_log_g is True: using the log g values passed in parameters as-is "
                              "instead of the Roche effective gravity.")
            elif log_g_index is not None:
                parameters = parameters.at[:, log_g_index].set(log_gs)

            beta = gravity_darkening
            if teff_index is None:
                if beta is not None and not (_concrete(beta) == 0.0):
                    warnings.warn(f"gravity_darkening = {beta} but no Teff column was found in "
                                  f"{parameter_names}; pass teff_index. Teff is left uniform.")
                return model._replace(parameters=parameters)
            if override_teff:
                return model._replace(parameters=parameters)
            return _darken(model._replace(parameters=parameters, base_teff=parameters[:, teff_index]))


# ---------------------------------------------------------------------------
# Orientation along the orbit
# ---------------------------------------------------------------------------

def orient_roche(mesh: MeshModel, companion_direction, orbital_angular_momentum) -> MeshModel:
    """Turn a Roche model so its ``x`` axis points at the companion and ``z`` along ``L``.

    All body-attached vectors (vertices, centres, rotation and pulsation
    velocities and offsets, rotation and pulsation axes) are rotated rigidly from
    the current :attr:`body_frame` to the new one. A degenerate ``L`` (no orbit
    yet) keeps the current ``z``.
    """
    old = mesh.body_frame
    x = companion_direction / jnp.linalg.norm(companion_direction)
    l_norm = jnp.linalg.norm(orbital_angular_momentum)
    z = jnp.where(l_norm > 0, orbital_angular_momentum / jnp.where(l_norm > 0, l_norm, 1.0), old[:, 2])
    z = z - jnp.dot(z, x) * x
    z = z / jnp.linalg.norm(z)
    y = jnp.cross(z, x)
    new = jnp.stack([x, y, z], axis=1).astype(old.dtype)
    m = old @ new.T

    def rot(v):
        return v @ m

    axis = rot(mesh.rotation_axis)
    return mesh._replace(
        d_vertices=rot(mesh.d_vertices),
        d_centers=rot(mesh.d_centers),
        rotation_velocities=rot(mesh.rotation_velocities),
        vertices_pulsation_offsets=rot(mesh.vertices_pulsation_offsets),
        center_pulsation_offsets=rot(mesh.center_pulsation_offsets),
        pulsation_velocities=rot(mesh.pulsation_velocities),
        pulsation_accelerations=(None if mesh.pulsation_accelerations is None
                                 else rot(mesh.pulsation_accelerations)),
        pulsation_axes=rot(mesh.pulsation_axes),
        rotation_axis=axis,
        rotation_matrix=rotation_matrix(axis),
        rotation_matrix_prim=rotation_matrix_prim(axis),
        body_frame=new)


# ---------------------------------------------------------------------------
# Eccentric orbits: the shape as a function of the instantaneous separation
# ---------------------------------------------------------------------------

_N_SHAPE_NODES = 12


def _chebyshev_nodes(n: int) -> np.ndarray:
    """Chebyshev points of the second kind on [-1, 1] (endpoints included), descending."""
    return np.cos(np.pi * np.arange(n) / (n - 1))


def _chebyshev_fit_matrix(n: int) -> np.ndarray:
    """``coeffs = M @ values`` for values at :func:`_chebyshev_nodes` (discrete cosine transform I)."""
    k = np.arange(n)
    T = np.cos(np.pi * np.outer(k, k) / (n - 1))       # T_j(t_k), symmetric
    w = np.ones(n)
    w[0] = w[-1] = 0.5
    M = 2.0 / (n - 1) * T * w[None, :]
    M[0] *= 0.5
    M[-1] *= 0.5
    return M


def _chebyshev_basis(t, n: int):
    """``[T_0(t), ..., T_{n-1}(t)]`` by recurrence (smooth derivatives at ``t = +-1``)."""
    terms = [jnp.ones_like(t), t]
    for _ in range(n - 2):
        terms.append(2.0 * t * terms[-1] - terms[-2])
    return jnp.stack(terms[:n])


def _shape_at_separation(dirs_v, valid_v, dirs_c, valid_c, faces, q, F, requiv, d):
    """Vertex and centre radii and the potential (units of a) of the volume-``requiv`` surface at separation ``d``."""
    potential, p_crit = _potential_for_volume(dirs_v, faces, q, F, requiv, d)
    # Lobe-filling at this separation: the critical surface (overflow is checked by the caller).
    potential = jnp.where(potential > p_crit * (1.0 + 1e-8), potential, p_crit)
    r_v = jnp.where(valid_v, _ray_radii(dirs_v, potential, q, F, d), 0.0)
    r_c = jnp.where(valid_c, _ray_radii(dirs_c, potential, q, F, d), 0.0)
    return r_v, r_c, potential


def roche_eccentric_shape(mesh: MeshModel, eccentricity, n_nodes: int = _N_SHAPE_NODES) -> MeshModel:
    """Let a Roche model follow an eccentric orbit.

    On an eccentric orbit the separation ``d * a`` changes, and with it the
    Roche potential (Wilson 1979)::

        Omega = 1/r + q * (1/|r - d x| - x / d**2) + F**2 * (1 + q) * (x**2 + y**2) / 2

    (units of the semi-major axis ``a``; ``F`` relative to the mean orbital
    rate). The star's volume is conserved (PHOEBE's convention: ``requiv`` is the
    same at every phase), so every ``d`` has its own equipotential.

    Solving for that surface at every time would cost a full mesh solve per
    epoch. The shape depends on time only through ``d in [1 - e, 1 + e]``, and
    smoothly, so it is solved once at ``n_nodes`` Chebyshev points (in ``1/d``,
    which is linear in the cosine of the true anomaly) and stored as Chebyshev
    coefficients of every vertex radius, face-centre radius and the potential.
    :func:`reshape_roche` then evaluates the series at the current ``d``:
    ``n_nodes`` multiply-adds per vertex. The build costs ``n_nodes`` circular
    solves once; the series converges geometrically (12 nodes: ~1e-9 in radius
    at ``e <= 0.6``, ~1e-6 at ``e = 0.8``). Everything stays differentiable,
    including with respect to ``eccentricity``.

    :func:`~spice.models.binary.add_orbit` calls this for Roche bodies on an
    eccentric orbit; call it yourself only to change ``n_nodes``.

    Raises:
        ValueError: if the star overflows its Roche lobe at periastron.
    """
    if not is_roche(mesh):
        raise ValueError("roche_eccentric_shape needs a RocheModel.")
    dtype = mesh.d_vertices.dtype
    q, F, a = (mesh.roche_parameters[i] for i in (0, 1, 2))
    e = jnp.asarray(eccentricity, dtype=dtype)
    requiv = mesh.radius / a
    e_c, q_c, F_c, a_c, r_c = (_concrete(x) for x in (e, q, F, a, mesh.radius))
    if e_c is not None and not 0.0 <= e_c < 1.0:
        raise ValueError(f"eccentricity must be in [0, 1), got {e_c}.")
    if None not in (e_c, q_c, F_c, a_c, r_c):
        n_faces = int(mesh.faces.shape[0])
        r_max = float(critical_requiv(q_c, F_c, a_c, n_faces, d=1.0 - e_c))
        if r_c > r_max * (1.0 + _LOBE_FILLING_RTOL):
            raise ValueError(
                f"requiv = {r_c:.4g} R_sun overflows the Roche lobe at periastron (critical requiv = "
                f"{r_max:.4g} R_sun at separation (1 - e) a = {(1.0 - e_c) * a_c:.4g} R_sun, e = {e_c:.4g}).")

    # Body-frame ray directions of the vertices and face centres.
    body_v = (mesh.d_vertices - mesh.vertices_pulsation_offsets) @ mesh.body_frame
    body_c = (mesh.d_centers - mesh.center_pulsation_offsets) @ mesh.body_frame
    dirs_v, valid_v = _directions(body_v)
    dirs_c, valid_c = _directions(body_c)

    # Chebyshev in 1/d, i.e. in t = -cos(true anomaly): the tides scale with
    # 1/d**3, which is far smoother in 1/d than in d (1e-6 instead of 1e-3 at e = 0.8).
    t_nodes = jnp.asarray(_chebyshev_nodes(n_nodes), dtype=dtype)
    d_nodes = (1.0 - e * e) / (1.0 + e * t_nodes)
    solve = jax.jit(_shape_at_separation)
    r_v, r_c, pots = jax.lax.map(
        lambda d: solve(dirs_v, valid_v, dirs_c, valid_c, mesh.faces, q, F, requiv, d), d_nodes)
    M = jnp.asarray(_chebyshev_fit_matrix(n_nodes), dtype=dtype)

    table = dict(ecc=e, coeffs_vertices=M @ r_v, coeffs_centers=M @ r_c, coeffs_potential=M @ pots,
                 dirs_vertices=dirs_v, dirs_centers=dirs_c)
    return mesh._replace(roche_shape=table)


def reshape_roche(mesh: MeshModel, separation) -> MeshModel:
    """Re-shape a Roche model (with a :func:`roche_eccentric_shape` table) for the current separation [R_sun].

    Rebuilds vertices, centres, areas, the rotation velocity field, log g and
    the gravity-darkened Teff column; the volume (``requiv``) is unchanged.
    """
    tab = mesh.roche_shape
    rp = mesh.roche_parameters
    a, omega_rot = rp[2], rp[3]
    e = tab["ecc"]
    n_nodes = tab["coeffs_potential"].shape[0]
    d = separation / a
    # t = (1/d - mean(1/d)) / half-range(1/d) on [1/(1+e), 1/(1-e)]
    t = jnp.clip(jnp.where(e > 0, (1.0 - e * e - d) / (jnp.where(e > 0, e, 1.0) * d), 0.0), -1.0, 1.0)
    T = _chebyshev_basis(t, n_nodes)
    r_v = T @ tab["coeffs_vertices"]
    r_c = T @ tab["coeffs_centers"]
    potential = T @ tab["coeffs_potential"]

    B = mesh.body_frame
    vertices = (a * r_v[:, None] * tab["dirs_vertices"]) @ B.T
    centers = (a * r_c[:, None] * tab["dirs_centers"]) @ B.T
    triangles = vertices[mesh.faces.astype(jnp.int32)]
    areas = 0.5 * jnp.linalg.norm(jnp.cross(triangles[:, 1] - triangles[:, 0],
                                            triangles[:, 2] - triangles[:, 0]), axis=1) / mesh.radius ** 2
    rotation_velocities = omega_rot * SOLAR_RAD_KM * jnp.cross(B[:, 2][None, :], centers)
    reshaped = mesh._replace(
        d_vertices=vertices + mesh.vertices_pulsation_offsets,
        d_centers=centers + mesh.center_pulsation_offsets,
        base_areas=areas,
        rotation_velocities=rotation_velocities,
        axis_radii=calculate_axis_radii(centers, mesh.rotation_axis),
        roche_parameters=rp.at[4].set(potential).at[5].set(d))

    log_gs = reshaped.log_gs
    n_par = mesh.parameters.shape[1]
    parameters = mesh.parameters
    if mesh.log_g_index is not None:
        logg_mask = (jnp.arange(n_par) == mesh.log_g_index) & ~jnp.asarray(mesh.override_log_g, dtype=bool)
        parameters = jnp.where(logg_mask[None, :], log_gs[:, None], parameters)
    # Teff follows the new gravity from the intrinsic base_teff (if any).
    return _darken(reshaped._replace(parameters=parameters))


def check_roche_orbit(body, companion, P: float, ecc: float) -> None:
    """Raise if a Roche body's shape was built for a different orbit than ``add_orbit`` sets."""
    if not is_roche(body):
        return
    q, a = _concrete(body.roche_parameters[0]), _concrete(body.roche_parameters[2])
    m1, m2, P_ = _concrete(body.mass), _concrete(companion.mass), _concrete(P)
    if None in (q, a, m1, m2, P_):
        return
    if not math.isclose(q, m2 / m1, rel_tol=1e-6):
        raise ValueError(f"RocheModel was built for q = {q:.6g} but the binary has "
                         f"M_companion / M_star = {m2 / m1:.6g}.")
    a_orbit = float(semi_major_axis(P_, m1, m2))
    if not math.isclose(a, a_orbit, rel_tol=1e-4):
        raise ValueError(f"RocheModel was built for a separation of {a:.6g} R_sun but the orbit "
                         f"(P = {P_:.6g} yr) has a = {a_orbit:.6g} R_sun. Build it with period=P.")
