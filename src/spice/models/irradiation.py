"""Irradiation (heating) of stellar surfaces by external sources.

The surface responds to incident bolometric flux with the standard
"Teff bump" approximation used by eclipsing-binary codes (Wilson 1990;
PHOEBE ``irrad_method='wilson'/'horvat'``, both without redistribution)::

    sigma * T_new**4 = sigma * T**4 + (1 - albedo) * F_inc

i.e. the absorbed flux is re-radiated locally and the intrinsic flux from the
interior is unchanged. The atmosphere is then synthesised as a normal
radiative-equilibrium atmosphere at ``T_new``. This gets the energy budget and
the continuum right, but a strongly irradiated real atmosphere develops a
different temperature structure (it can even invert), so line depths on the
heated part of the surface are approximate. That is a limit of the
approximation itself, shared with PHOEBE, and is not removed here.

Sources are flat surface elements of known area and bolometric radiosity, with
a limb-darkening law (Lambertian by default), or isotropic point sources.
Each emitter contributes to a target only when both see each other above their
own horizons. Bodies *other than* the emitting and receiving surface can block
the line of sight: pass them as spherical occluders (``occluder_centers`` /
``occluder_radii``). Without occluders the result is exact for two convex
bodies (the only case PHOEBE's convex solver handles too) and an upper bound
when a third body could sit in between.

For two bodies, :func:`mutual_irradiation` (and its binary-facing wrapper
:func:`irradiate_binary`) solves the radiosity problem by iteration, so light
reflected by one star heats the other again, as PHOEBE does. It always starts
from the Teff it is given, so it must be given the *intrinsic* models; the
single-pass helpers (:func:`irradiate_by_mesh` etc.) likewise compound if
applied twice. Applying it to models straight out of
:func:`~spice.models.binary.evaluate_orbit` is safe, because those are rebuilt
from the intrinsic bodies at every epoch.

All positions are in solar radii, fluxes in erg/s/cm^2, temperatures in K.
"""
from typing import NamedTuple, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from spice.constants import SIGMA_SB_CGS, SOLAR_RAD_CM
from .mesh_model import MeshModel

try:
    from spice.models.phoebe_model import PhoebeModel
except Exception:
    class PhoebeModel:
        """Placeholder when PHOEBE is not installed or broken."""
        pass


_EPS = 1e-30
# Band coordinates within this many float epsilons (times n_bands) of an
# integer count as lying on the band edge.
_BAND_EDGE_EPS = 1000.0


def _concrete_scalar(value):
    """Return a Python float when ``value`` is concrete, else ``None``."""
    array = jnp.asarray(value)
    if isinstance(array, jax.core.Tracer):
        return None
    return float(array)


def _require_unit_interval(name, value):
    scalar = _concrete_scalar(value)
    if scalar is None:
        return
    if scalar < 0.0 or scalar > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {scalar}")


def _require_albedo(albedo):
    _require_unit_interval("albedo", albedo)


def _cpu_offload(fn):
    """Run a public heating kernel on the CPU when the mesh cannot hold float64."""
    def wrapped(*args, **kwargs):
        from spice.utils.dtypes import call_with_cpu_float64
        return call_with_cpu_float64(fn, *args, **kwargs)
    wrapped.__name__ = getattr(fn, "__name__", "wrapped")
    wrapped.__doc__ = fn.__doc__
    return wrapped


NORMALS = ("auto", "radial", "geometric")


def _is_phoebe(mesh) -> bool:
    return isinstance(mesh, PhoebeModel)


def _face_geometry(triangles: Float[Array, "n 3 3"], centers: Float[Array, "n 3"]):
    """Unit outward normals and areas of flat triangles.

    Oriented outward with respect to the area-weighted centroid of the body, so
    vertex winding does not matter (PHOEBE and SPICE wind differently).
    """
    dtype = triangles.dtype
    eps = jnp.asarray(1e-30, dtype=dtype)
    cross = jnp.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norm = jnp.linalg.norm(cross, axis=1)
    normals = cross / (norm[:, None] + eps)
    areas = jnp.asarray(0.5, dtype=dtype) * norm
    body_center = jnp.sum(centers * areas[:, None], axis=0) / (jnp.sum(areas) + eps)
    sign = jnp.where(jnp.sum((centers - body_center) * normals, axis=1) < 0,
                     jnp.asarray(-1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype))
    return normals * sign[:, None], areas


def _mesh_normals(mesh, normals: str = "auto") -> Float[Array, "n_mesh_elements 3"]:
    """Outward unit normal of each element.

    Args:
        mesh: A :class:`MeshModel` or a PHOEBE model.
        normals: ``"radial"`` (direction from the body centre, the convention
            :attr:`MeshModel.mus` uses; exact for spheres), ``"geometric"``
            (the true facet normal from the triangle's vertices; needed for
            tidally or rotationally distorted and non-radially pulsating
            surfaces), or ``"auto"``: geometric for PHOEBE models and
            :class:`~spice.models.roche.RocheModel` (Roche meshes), radial for
            other SPICE meshes.
    """
    if normals not in NORMALS:
        raise ValueError(f"normals must be one of {NORMALS}, got {normals!r}")
    if _is_phoebe(mesh) or normals == "geometric" or (
            normals == "auto" and getattr(mesh, "roche_parameters", None) is not None):
        return _face_geometry(mesh.mesh_elements, mesh.centers)[0]
    d = mesh.d_centers + mesh.center_pulsation_offsets
    eps = jnp.asarray(1e-12, dtype=d.dtype)
    return d / (jnp.linalg.norm(d, axis=1, keepdims=True) + eps)


def mesh_normals(mesh, normals: str = "auto") -> Float[Array, "n_mesh_elements 3"]:
    """Outward unit normal of each element.

    See :func:`_mesh_normals`. Host wrapper: float64 work runs on the CPU when
    the mesh sits on a device that cannot run float64.
    """
    from spice.utils.dtypes import call_with_cpu_float64
    return call_with_cpu_float64(_mesh_normals, mesh, normals)


def mesh_physical_areas(mesh) -> Float[Array, "n_mesh_elements"]:
    """Physical surface area of each element [R_sun^2].

    ``areas * radius**2`` for SPICE meshes (``areas`` is unit-sphere
    normalised); the triangle areas for PHOEBE models.
    """
    if _is_phoebe(mesh):
        return _face_geometry(mesh.mesh_elements, mesh.centers)[1]
    return mesh.areas * jnp.square(mesh.radius)


def _body_center(mesh):
    if _is_phoebe(mesh):
        areas = mesh_physical_areas(mesh)
        return jnp.sum(mesh.centers * areas[:, None], axis=0) / jnp.sum(areas)
    return mesh.center


LD_LAWS = ("uniform", "linear", "logarithmic", "quadratic", "square_root")


def limb_darkening_profile(mu: Float[Array, "..."], law: str = "uniform",
                           coeffs: Sequence[float] = ()) -> Float[Array, "..."]:
    """Normalised limb-darkening profile ``D(mu) = I(mu) / I(1)``.

    Laws follow PHOEBE's ``ld_func`` definitions:

    * ``uniform``: ``1``
    * ``linear``: ``1 - x (1 - mu)``
    * ``logarithmic``: ``1 - x (1 - mu) - y mu ln(mu)``
    * ``quadratic``: ``1 - a (1 - mu) - b (1 - mu)**2``
    * ``square_root``: ``1 - c (1 - mu) - d (1 - sqrt(mu))``
    """
    mu = jnp.clip(mu, 0.0, 1.0)
    c = [jnp.asarray(v) for v in coeffs]
    if law == "uniform":
        return jnp.ones_like(mu)
    if law == "linear":
        return 1.0 - c[0] * (1.0 - mu)
    # mu ln(mu) and sqrt(mu) have infinite derivatives at mu = 0 (first for
    # sqrt, second for mu ln mu), and mu = 0 is exactly where the horizon clip
    # puts every back-facing element. inf * 0 there turns gradients or Hessians
    # into NaN, so both terms are evaluated on a stand-in (mu = 1) below 1e-12
    # and replaced by their limits (0 and 0) there.
    small = mu < 1e-12
    mu_safe = jnp.where(small, 1.0, mu)
    if law == "logarithmic":
        mu_log_mu = jnp.where(small, 0.0, mu_safe * jnp.log(mu_safe))
        return 1.0 - c[0] * (1.0 - mu) - c[1] * mu_log_mu
    if law == "quadratic":
        return 1.0 - c[0] * (1.0 - mu) - c[1] * jnp.square(1.0 - mu)
    if law == "square_root":
        sqrt_mu = jnp.where(small, 0.0, jnp.sqrt(mu_safe))
        return 1.0 - c[0] * (1.0 - mu) - c[1] * (1.0 - sqrt_mu)
    raise ValueError(f"unknown limb-darkening law {law!r}; choose one of {LD_LAWS}")


def limb_darkening_flux_integral(law: str = "uniform", coeffs: Sequence[float] = ()) -> Float[Array, ""]:
    """``2 * int_0^1 D(mu) mu dmu``: emergent flux in units of ``pi I(1)`` (1 for a uniform disc)."""
    c = [jnp.asarray(v) for v in coeffs]
    if law == "uniform":
        return jnp.asarray(1.0)
    if law == "linear":
        return 1.0 - c[0] / 3.0
    if law == "logarithmic":
        # int mu^2 ln(mu) dmu over [0, 1] = -1/9
        return 1.0 - c[0] / 3.0 + 2.0 * c[1] / 9.0
    if law == "quadratic":
        return 1.0 - c[0] / 3.0 - c[1] / 6.0
    if law == "square_root":
        # int (1 - sqrt(mu)) mu dmu = 1/2 - 2/5 = 1/10
        return 1.0 - c[0] / 3.0 - c[1] / 5.0
    raise ValueError(f"unknown limb-darkening law {law!r}; choose one of {LD_LAWS}")


def _segment_blocked(p: Float[Array, "3"], q: Float[Array, "n 3"],
                     centers: Float[Array, "k 3"], radii: Float[Array, "k"]) -> Float[Array, "n"]:
    """1 where the open segment ``p -> q_j`` passes through any sphere, else 0.

    Endpoints lying on or inside a sphere do not count as blocked by it, so a
    body's own surface elements can be listed among the occluders of a third
    body without shadowing themselves.
    """
    seg = q - p                                                     # (n, 3)
    seg2 = jnp.sum(seg * seg, axis=1) + _EPS                        # (n,)
    pc = centers - p                                                # (k, 3)
    t = jnp.clip((seg @ pc.T) / seg2[:, None], 0.0, 1.0)            # (n, k)
    closest = p + t[..., None] * seg[:, None, :]                    # (n, k, 3)
    miss2 = jnp.sum(jnp.square(closest - centers), axis=-1)         # (n, k)
    r2 = jnp.square(radii)
    p_out = jnp.sum(pc * pc, axis=1) > r2 * (1.0 + 1e-9)            # (k,)
    q_out = jnp.sum(jnp.square(q[:, None, :] - centers), axis=-1) > r2 * (1.0 + 1e-9)
    hit = (miss2 < r2) & (t > 0.0) & (t < 1.0) & p_out[None, :] & q_out
    return jnp.any(hit, axis=1).astype(q.dtype)


def incident_flux_from_emitters(target_points: Float[Array, "n_targets 3"],
                                target_normals: Float[Array, "n_targets 3"],
                                emitter_points: Float[Array, "n_emitters 3"],
                                emitter_normals: Float[Array, "n_emitters 3"],
                                emitter_areas: Float[Array, "n_emitters"],
                                emitter_radiosities: Float[Array, "n_emitters"],
                                batch_size: int = 256,
                                ld_law: str = "uniform",
                                ld_coeffs: Sequence[float] = (),
                                occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                                occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                                ) -> Float[Array, "n_targets"]:
    """Bolometric flux falling on each target from a set of flat emitters.

    For emitter ``j`` (area ``A_j``, radiosity ``J_j`` = power leaving per unit
    area, limb-darkening profile ``D``) and target ``i`` separated by ``d_ij``::

        F_i = sum_j J_j A_j D(cos e_j) cos(e_j) cos(t_i) / (pi f_D d_ij**2)

    where ``f_D = 2 int D mu dmu`` keeps the emitter's total output equal to
    ``J_j A_j`` (``D = 1``, ``f_D = 1`` is a Lambertian emitter). Both cosines
    are clipped at zero (each must see the other above its horizon). This is
    the point-emitter limit of the radiative view factor, valid when the
    emitter is small compared with ``d_ij``.

    Args:
        target_points: Target positions [R_sun].
        target_normals: Unit normals of the receiving faces.
        emitter_points: Emitter positions [R_sun].
        emitter_normals: Unit normals of the emitting faces.
        emitter_areas: Emitter areas [R_sun^2].
        emitter_radiosities: Power leaving each emitter per unit area [erg/s/cm^2].
        batch_size: Targets processed per vectorised batch (bounds memory at
            ``batch_size * n_emitters``, times ``n_occluders`` with shadowing).
        ld_law: Bolometric limb-darkening law of the emitters (see
            :func:`limb_darkening_profile`).
        ld_coeffs: Its coefficients.
        occluder_centers: Optional centres of spheres that can block the line of
            sight between a target and an emitter [R_sun] (a third star, a
            planet). Emitter and target surfaces need not be listed: their
            horizons already handle them.
        occluder_radii: Radii of those spheres [R_sun].

    Returns:
        Incident flux per target [erg/s/cm^2]. Units of length cancel, so any
        consistent length unit may be used for points and areas.
    """
    row = _coupling_row_fn(emitter_points, emitter_normals, emitter_areas, ld_law, ld_coeffs,
                           occluder_centers, occluder_radii)
    # Checkpointed per target: reverse mode then keeps only each target's
    # inputs and recomputes its row, instead of storing n_targets x n_emitters
    # intermediates per pass (tens of GB at 5120 x 5120 over a radiosity solve).
    flux_on_target = jax.checkpoint(lambda p, n: jnp.dot(row(p, n), emitter_radiosities))
    return jax.lax.map(lambda args: flux_on_target(*args),
                       (target_points, target_normals), batch_size=batch_size)


def _coupling_row_fn(emitter_points, emitter_normals, emitter_areas, ld_law, ld_coeffs,
                     occluder_centers=None, occluder_radii=None):
    """``row(p, n)``: flux on a target at ``p`` (normal ``n``) per unit radiosity of each emitter."""
    weights = emitter_areas / (jnp.pi * limb_darkening_flux_integral(ld_law, ld_coeffs))
    shadowing = occluder_centers is not None
    if shadowing:
        occluder_centers = jnp.atleast_2d(jnp.asarray(occluder_centers))
        occluder_radii = jnp.atleast_1d(jnp.asarray(occluder_radii))

    def row(p, n):
        r = emitter_points - p
        d2 = jnp.sum(r * r, axis=1)
        d = jnp.sqrt(d2 + _EPS)
        cos_t = jnp.clip(jnp.dot(r, n) / d, 0.0, None)
        cos_e = jnp.clip(-jnp.sum(r * emitter_normals, axis=1) / d, 0.0, None)
        out = weights * limb_darkening_profile(cos_e, ld_law, ld_coeffs) * cos_t * cos_e / (d2 + _EPS)
        if shadowing:
            out = out * (1.0 - _segment_blocked(p, emitter_points, occluder_centers, occluder_radii))
        return out

    return row


def coupling_matrix(target_points: Float[Array, "n_targets 3"],
                    target_normals: Float[Array, "n_targets 3"],
                    emitter_points: Float[Array, "n_emitters 3"],
                    emitter_normals: Float[Array, "n_emitters 3"],
                    emitter_areas: Float[Array, "n_emitters"],
                    ld_law: str = "uniform",
                    ld_coeffs: Sequence[float] = (),
                    occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                    occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                    batch_size: int = 256) -> Float[Array, "n_targets n_emitters"]:
    """Dense ``K`` with ``incident_flux = K @ emitter_radiosities``.

    The same physics as :func:`incident_flux_from_emitters`, kept in memory
    (``8 n_targets n_emitters`` bytes at float64) so repeated passes, as in the
    radiosity iteration, cost a matrix-vector product instead of recomputing
    the geometry.
    """
    row = jax.checkpoint(_coupling_row_fn(emitter_points, emitter_normals, emitter_areas, ld_law,
                                          ld_coeffs, occluder_centers, occluder_radii))
    # Checkpointed: reverse mode keeps K and recomputes each row's intermediates,
    # instead of holding several n_targets x n_emitters arrays.
    return jax.lax.map(lambda args: row(*args), (target_points, target_normals),
                       batch_size=batch_size)


def incident_flux_from_point_source(target_points: Float[Array, "n_targets 3"],
                                    target_normals: Float[Array, "n_targets 3"],
                                    source_position: Float[Array, "3"],
                                    source_luminosity: float,
                                    occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                                    occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                                    ) -> Float[Array, "n_targets"]:
    """Bolometric flux from an isotropic point source of luminosity ``source_luminosity`` [erg/s].

    ``F_i = L cos(theta_i) / (4 pi d_i**2)`` with ``d_i`` converted from R_sun to cm.
    Optional spherical occluders block the line of sight as in
    :func:`incident_flux_from_emitters`.

    Returns:
        Incident flux per target [erg/s/cm^2].
    """
    source_position = jnp.asarray(source_position)
    dtype = target_points.dtype
    eps = jnp.asarray(_EPS, dtype=dtype)
    r = source_position - target_points
    d2 = jnp.sum(r * r, axis=1)
    cos_t = jnp.clip(jnp.sum(r * target_normals, axis=1) / jnp.sqrt(d2 + eps), 0.0, None)
    flux = source_luminosity * cos_t / (
        jnp.asarray(4.0 * jnp.pi, dtype=dtype) * (d2 + eps) * jnp.asarray(SOLAR_RAD_CM ** 2, dtype=dtype)
    )
    if occluder_centers is not None:
        # Same test as for emitters, with the roles of the single point and the
        # many targets swapped (the segment is symmetric).
        blocked = _segment_blocked(source_position, target_points,
                                   jnp.atleast_2d(jnp.asarray(occluder_centers)),
                                   jnp.atleast_1d(jnp.asarray(occluder_radii)))
        flux = flux * (1.0 - blocked)
    return flux


def mesh_radiosities(mesh, teff_index: int) -> Float[Array, "n_mesh_elements"]:
    """Bolometric surface flux ``sigma * Teff**4`` of each element [erg/s/cm^2]."""
    teff = mesh.parameters[:, teff_index]
    return jnp.asarray(SIGMA_SB_CGS, dtype=teff.dtype) * jnp.power(teff, 4)


def heated_temperatures(temperatures: Float[Array, "n"],
                        incident_flux: Float[Array, "n"],
                        albedo: float = 0.0) -> Float[Array, "n"]:
    """``(T**4 + (1 - albedo) F_inc / sigma) ** (1/4)`` [K]."""
    _require_albedo(albedo)
    sigma = jnp.asarray(SIGMA_SB_CGS, dtype=temperatures.dtype)
    return jnp.power(jnp.power(temperatures, 4) + (1.0 - albedo) * incident_flux / sigma, 0.25)


def _set_teff(mesh, teff_index, teff):
    # MeshModel and PhoebeModel are both (named)tuples, so _replace works on
    # either; for a PHOEBE model this replaces the per-element teffs SPICE read
    # out of PHOEBE (which must then come from a run with irrad_method='none').
    return mesh._replace(parameters=jnp.asarray(mesh.parameters).at[:, teff_index].set(teff))


def apply_incident_flux(mesh,
                        incident_flux: Float[Array, "n_mesh_elements"],
                        teff_index: int,
                        albedo: float = 0.0):
    """Raise each element's Teff to re-radiate the absorbed part of ``incident_flux``.

    Args:
        mesh: Model to heat (a SPICE mesh, or a PHOEBE model computed with
            ``irrad_method='none'`` so its Teff is intrinsic).
        incident_flux: Bolometric flux falling on each element [erg/s/cm^2].
        teff_index: Column of ``mesh.parameters`` holding Teff [K].
        albedo: Fraction of the incident flux that does *not* heat the surface;
            ``1 - albedo`` is absorbed and re-radiated. 0 (default) heats with
            everything. Note the opposite sense to PHOEBE's ``irrad_frac_refl_bol``
            (1.0 for radiative, 0.6 for convective envelopes), which is the
            fraction that *is* re-radiated: ``albedo = 1 - irrad_frac_refl_bol``.

    Returns:
        A new model with the heated Teff column.
    """
    t = jnp.asarray(mesh.parameters)[:, teff_index]
    return _set_teff(mesh, teff_index, heated_temperatures(t, incident_flux, albedo))


@_cpu_offload
def irradiate_by_point_source(mesh,
                              source_position: Float[Array, "3"],
                              source_luminosity: float,
                              teff_index: int,
                              albedo: float = 0.0,
                              occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                              occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                              normals: str = "auto"):
    """Heat ``mesh`` with an isotropic point source (e.g. a distant companion).

    Args:
        source_position: Absolute position of the source [R_sun] (same frame as ``mesh.centers``).
        source_luminosity: Bolometric luminosity [erg/s].
        teff_index: Column of ``mesh.parameters`` holding Teff.
        albedo: Bolometric albedo of the irradiated surface.
        occluder_centers, occluder_radii: Optional spheres that cast shadows.
        normals: See :func:`mesh_normals`.
    """
    flux = incident_flux_from_point_source(mesh.centers, _mesh_normals(mesh, normals),
                                           jnp.asarray(source_position), source_luminosity,
                                           occluder_centers, occluder_radii)
    return apply_incident_flux(mesh, flux, teff_index, albedo)


@_cpu_offload
def irradiate_by_emitters(mesh,
                          emitter_points: Float[Array, "n_emitters 3"],
                          emitter_normals: Float[Array, "n_emitters 3"],
                          emitter_areas: Float[Array, "n_emitters"],
                          emitter_radiosities: Float[Array, "n_emitters"],
                          teff_index: int,
                          albedo: float = 0.0,
                          batch_size: int = 256,
                          ld_law: str = "uniform",
                          ld_coeffs: Sequence[float] = (),
                          occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                          occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                          normals: str = "auto"):
    """Heat ``mesh`` with flat emitters; see :func:`incident_flux_from_emitters`."""
    flux = incident_flux_from_emitters(mesh.centers, _mesh_normals(mesh, normals), emitter_points,
                                       emitter_normals, emitter_areas, emitter_radiosities,
                                       batch_size=batch_size, ld_law=ld_law, ld_coeffs=ld_coeffs,
                                       occluder_centers=occluder_centers, occluder_radii=occluder_radii)
    return apply_incident_flux(mesh, flux, teff_index, albedo)


@_cpu_offload
def irradiate_by_mesh(mesh,
                      source,
                      teff_index: int,
                      source_teff_index: Optional[int] = None,
                      albedo: float = 0.0,
                      batch_size: int = 256,
                      ld_law: str = "uniform",
                      ld_coeffs: Sequence[float] = (),
                      occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                      occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                      normals: str = "auto"):
    """Heat ``mesh`` with the thermal emission of another mesh, in a single pass.

    Each element of ``source`` emits ``sigma * Teff**4`` with the bolometric
    limb-darkening law ``ld_law``. No back-reflection: for a binary use
    :func:`irradiate_binary`, which iterates the exchange both ways from the
    intrinsic temperatures.

    Args:
        mesh: The irradiated model.
        source: The irradiating model, placed in the same frame.
        teff_index: Teff column of ``mesh``.
        source_teff_index: Teff column of ``source`` (defaults to ``teff_index``).
        albedo: Bolometric albedo of ``mesh``.
        ld_law, ld_coeffs: Bolometric limb darkening of ``source``.
        occluder_centers, occluder_radii: Optional third bodies that cast shadows.
        normals: See :func:`mesh_normals` (applies to both meshes).
    """
    source_teff_index = teff_index if source_teff_index is None else source_teff_index
    return irradiate_by_emitters(mesh, source.centers, _mesh_normals(source, normals),
                                 mesh_physical_areas(source),
                                 mesh_radiosities(source, source_teff_index),
                                 teff_index, albedo, batch_size, ld_law, ld_coeffs,
                                 occluder_centers, occluder_radii, normals)


# -- Heat redistribution -----------------------------------------------------

def redistribute_absorbed(absorbed: Float[Array, "n"],
                          areas: Float[Array, "n"],
                          points: Float[Array, "n 3"],
                          center: Float[Array, "3"],
                          axis: Float[Array, "3"],
                          fraction_global: float = 0.0,
                          fraction_horizontal: float = 0.0,
                          n_bands: int = 32) -> Float[Array, "n"]:
    """Spread absorbed flux over the surface, conserving power.

    The three schemes of Horvat et al. (2019, ApJS 240, 36), mixed by fraction:

    * global, ``fraction_global``: spread evenly over the whole surface (an
      efficient deep circulation);
    * horizontal, ``fraction_horizontal``: averaged within latitude bands about
      ``axis`` (zonal winds on a rotating star); ``n_bands`` bands of equal
      area (equal steps in sin(latitude));
    * local, the rest: re-emitted where it was absorbed (the Wilson default).

    ``sum(areas * result) == sum(areas * absorbed)`` exactly. The band index is
    a step function of position, so gradients do not flow through band
    membership (they do through everything else).

    Args:
        absorbed: Absorbed flux per element [erg/s/cm^2].
        areas: Element areas (any unit).
        points: Element positions [R_sun].
        center: Body centre [R_sun].
        axis: Unit axis defining latitude (usually the rotation axis).
    """
    _require_unit_interval("fraction_global", fraction_global)
    _require_unit_interval("fraction_horizontal", fraction_horizontal)
    g = _concrete_scalar(fraction_global)
    h = _concrete_scalar(fraction_horizontal)
    if g is not None and h is not None and g + h > 1.0:
        raise ValueError(
            f"fraction_global + fraction_horizontal must be <= 1, got {g} + {h}"
        )
    absorbed = jnp.asarray(absorbed)
    total_area = jnp.sum(areas)
    global_part = jnp.sum(areas * absorbed) / total_area
    d = points - center
    axis = jnp.asarray(axis, dtype=d.dtype)
    axis = axis / (jnp.linalg.norm(axis) + jnp.asarray(1e-30, dtype=d.dtype))
    sin_lat = jnp.sum(d * axis, axis=1) / (jnp.linalg.norm(d, axis=1) + jnp.asarray(1e-30, dtype=d.dtype))
    # Faces lying on a band edge (symmetric meshes put faces exactly on the
    # equator, an edge for even n_bands) go to the upper band; without the snap,
    # rounding sends them either way and the result changes from epoch to epoch.
    x = 0.5 * (sin_lat + 1.0) * n_bands
    tol = _BAND_EDGE_EPS * jnp.finfo(x.dtype).eps * n_bands
    x = jnp.where(jnp.abs(x - jnp.round(x)) < tol, jnp.round(x), x)
    band = jnp.clip(jnp.floor(x), 0, n_bands - 1).astype(jnp.int32)
    band = jax.lax.stop_gradient(band)
    band_power = jax.ops.segment_sum(areas * absorbed, band, num_segments=n_bands)
    band_area = jax.ops.segment_sum(areas, band, num_segments=n_bands)
    band_mean = band_power / jnp.maximum(band_area, jnp.asarray(1e-300, dtype=areas.dtype))
    local = 1.0 - fraction_global - fraction_horizontal
    return local * absorbed + fraction_horizontal * band_mean[band] + fraction_global * global_part


# -- Two-body radiosity ------------------------------------------------------

REFLECTION_MODELS = ("wilson", "horvat")
# Above this many target-emitter pairs per direction (after restricting to the
# faces that can see the other body) the solver recomputes the geometry every
# pass instead of holding two dense matrices (8 bytes per pair at float64:
# ~1 GB each at the limit; enough for two 20480-face stars).
PRECOMPUTE_MAX_PAIRS = 128_000_000


class _Surface(NamedTuple):
    points: Float[Array, "n 3"]
    normals: Float[Array, "n 3"]
    areas: Float[Array, "n"]
    center: Optional[Float[Array, "3"]] = None
    axis: Optional[Float[Array, "3"]] = None


def _can_see(target: _Surface, source: _Surface) -> Float[Array, "n_target"]:
    """Faces of ``target`` that may see some face of ``source`` (never misses one).

    A face at ``p`` with normal ``n`` sees a point ``q`` only if ``n . (q - p) > 0``.
    Every face centre of ``source`` lies within ``R`` of the mean centre ``c``, so
    ``n . (q - p) <= n . (c - p) + R``: faces with ``n . (c - p) <= -R`` see none.
    """
    c = jnp.mean(source.points, axis=0)
    radius = jnp.max(jnp.linalg.norm(source.points - c, axis=1))
    reach = jnp.sum((c - target.points) * target.normals, axis=1)
    return reach > -radius * (1.0 + 1e-9)


def _concrete_int(x) -> Optional[int]:
    try:
        return int(x)
    except Exception:  # traced
        return None


def visible_face_counts(surface1, surface2) -> Optional[Tuple[int, int]]:
    """How many faces of each body may see the other (``None`` under tracing).

    These bound the restricted coupling problem solved by
    :func:`solve_mutual_radiosity`; pass the largest values over a batch of
    epochs as ``n_visible`` when solving under ``jit`` / ``lax.map``.
    """
    s1, s2 = _Surface(*surface1), _Surface(*surface2)
    c1 = _concrete_int(jnp.sum(_can_see(s1, s2)))
    c2 = _concrete_int(jnp.sum(_can_see(s2, s1)))
    return None if c1 is None or c2 is None else (c1, c2)


def _round_up(count: int, n: int) -> int:
    """Round a face count up (to 1/64 of the mesh) so nearby epochs share one compiled shape."""
    step = max(1, n // 64)
    return min(n, -(-max(count, 1) // step) * step)


def solve_mutual_radiosity(surface1: Tuple,
                           surface2: Tuple,
                           intrinsic_flux1: Float[Array, "n1"],
                           intrinsic_flux2: Float[Array, "n2"],
                           albedo1: float = 0.0,
                           albedo2: float = 0.0,
                           ld1: Tuple[str, Sequence[float]] = ("uniform", ()),
                           ld2: Tuple[str, Sequence[float]] = ("uniform", ()),
                           reflection: str = "wilson",
                           n_iterations: int = 8,
                           batch_size: int = 256,
                           occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                           occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                           redistribution1: Tuple[float, float] = (0.0, 0.0),
                           redistribution2: Tuple[float, float] = (0.0, 0.0),
                           n_bands: int = 32,
                           precompute: Optional[bool] = None,
                           return_incident: bool = False,
                           n_visible: Optional[Tuple[int, int]] = None):
    """Total outgoing bolometric flux of two convex bodies irradiating each other.

    Each surface is ``(points [R_sun], unit normals, areas [R_sun^2])``, plus
    ``center`` and ``axis`` when heat is redistributed horizontally. The
    outgoing flux ``J = F_intrinsic + F_reprocessed``, where the reprocessed
    part is ``(1 - albedo)`` times the flux falling on the element from the
    other body's total ``J``, optionally redistributed over the surface
    (:func:`redistribute_absorbed`). Light bounces back and forth, so the
    system is solved by fixed-point (Gauss-Seidel) iteration: iteration 1 is
    the single-pass answer, and each further one adds a round trip, roughly
    ``(R1 R2 / a**2)**2`` smaller. Well-detached pairs converge to <1e-6 in 3-4
    iterations; the default 8 is enough down to gaps of ~0.3 R between the
    surfaces.

    ``reflection`` sets how the reprocessed part leaves the surface, following
    PHOEBE's two irradiation schemes (Horvat et al. 2019):

    * ``"wilson"``: with the body's limb-darkening law, like the intrinsic flux.
    * ``"horvat"``: isotropically (Lambertian); only the intrinsic part is limb darkened.

    Self-irradiation is ignored, which is exact for convex bodies (PHOEBE makes
    the same assumption in its convex solver).

    Args:
        redistribution1, redistribution2: ``(fraction_global, fraction_horizontal)``
            of each body's absorbed flux (default ``(0, 0)``: all local, as PHOEBE).
        n_bands: Latitude bands for horizontal redistribution.
        precompute: Hold the two coupling matrices in memory and iterate with
            matrix-vector products (``None``: when ``n1 * n2`` is at most
            :data:`PRECOMPUTE_MAX_PAIRS`). Same result either way; precomputing
            is several times faster for the meshes that fit.
        return_incident: Also return the flux *falling on* each element from
            the other body (input to :func:`scattered_light`).
        n_visible: Upper bounds on how many faces of each body can see the other
            (:func:`visible_face_counts`). Only those faces enter the coupling
            (about a quarter of all pairs for a close binary): faces turned away
            from the other body exchange no light, so the result is unchanged.
            ``None``: counted from the surfaces, or, when they are traced (inside
            ``jit``), no restriction. A bound that is too small gives NaN.

    Returns:
        ``(J1, J2)`` [erg/s/cm^2], or ``(J1, J2, E1, E2)`` with the incident
        fluxes; ``Teff_heated = (J / sigma) ** 0.25``.
    """
    if reflection not in REFLECTION_MODELS:
        raise ValueError(f"reflection must be one of {REFLECTION_MODELS}, got {reflection!r}")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    s1, s2 = _Surface(*surface1), _Surface(*surface2)
    n1, n2 = s1.points.shape[0], s2.points.shape[0]
    occl = dict(occluder_centers=occluder_centers, occluder_radii=occluder_radii,
                batch_size=batch_size)
    refl_ld1 = ld1 if reflection == "wilson" else ("uniform", ())
    refl_ld2 = ld2 if reflection == "wilson" else ("uniform", ())

    # Restrict the coupling to faces that can see the other body: fixed-size
    # index lists (padding repeats face 0 with zero weight), operators that still
    # map full-length vectors, so iteration and redistribution are unchanged.
    see1, see2 = _can_see(s1, s2), _can_see(s2, s1)
    if n_visible is None:
        counts = visible_face_counts(s1, s2)
        n_visible = None if counts is None else (_round_up(counts[0], n1), _round_up(counts[1], n2))
    if n_visible is not None:
        m1, m2 = min(int(n_visible[0]), n1), min(int(n_visible[1]), n2)
        idx1 = jnp.nonzero(see1, size=m1, fill_value=0)[0]
        idx2 = jnp.nonzero(see2, size=m2, fill_value=0)[0]
        live1, live2 = jnp.arange(m1) < jnp.sum(see1), jnp.arange(m2) < jnp.sum(see2)
        overflow = (jnp.sum(see1) > m1) | (jnp.sum(see2) > m2)
        if _concrete_int(overflow) == 1:
            raise ValueError(f"n_visible = {tuple(n_visible)} is smaller than the faces that can see "
                             f"the other body ({int(jnp.sum(see1))}, {int(jnp.sum(see2))}).")
    else:
        m1, m2 = n1, n2
        idx1, idx2 = jnp.arange(n1), jnp.arange(n2)
        live1, live2 = jnp.ones(n1, dtype=bool), jnp.ones(n2, dtype=bool)
        overflow = jnp.asarray(False)
    if precompute is None:
        precompute = m1 * m2 <= PRECOMPUTE_MAX_PAIRS

    def restrict(surface, idx, live):
        return _Surface(surface.points[idx], surface.normals[idx], surface.areas[idx] * live)

    c1, c2 = restrict(s1, idx1, live1), restrict(s2, idx2, live2)

    def lifted(op, target_idx, target_live, source_idx, n_target):
        def apply(radiosity):
            out = jnp.where(target_live, op(radiosity[source_idx]), 0.0)
            return jnp.zeros(n_target, dtype=out.dtype).at[target_idx].add(out)
        return apply

    def matrix_free(target, source, ld):
        law, coeffs = ld
        return lambda radiosity: incident_flux_from_emitters(
            target.points, target.normals, source.points, source.normals, source.areas,
            radiosity, ld_law=law, ld_coeffs=coeffs, **occl)

    def dense(target, source, ld):
        law, coeffs = ld
        k = coupling_matrix(target.points, target.normals, source.points, source.normals,
                            source.areas, law, coeffs, **occl)
        return lambda radiosity: k @ radiosity

    def on1(build, ld):
        return lifted(build(c1, c2, ld), idx1, live1, idx2, n1)

    def on2(build, ld):
        return lifted(build(c2, c1, ld), idx2, live2, idx1, n2)

    build = dense if precompute else matrix_free
    # Operators for the reflected (iterated) light, built once.
    refl_on1 = on1(build, refl_ld2)
    refl_on2 = on2(build, refl_ld1)
    # The intrinsic part never changes, so its contribution is computed once,
    # reusing the reflected-light operator when the laws coincide (wilson).
    # (Compared by law name only: coefficients may be traced JAX values.)
    same1 = reflection == "wilson" or ld1[0] == "uniform"
    same2 = reflection == "wilson" or ld2[0] == "uniform"
    base_on1 = (refl_on1 if same2 else on1(matrix_free, ld2))(intrinsic_flux2)
    base_on2 = (refl_on2 if same1 else on2(matrix_free, ld1))(intrinsic_flux1)

    def reprocess(incident, albedo, surface, redistribution):
        absorbed = (1.0 - albedo) * incident
        f_glob, f_hor = redistribution
        if isinstance(f_glob, (int, float)) and isinstance(f_hor, (int, float)) and f_glob == 0 and f_hor == 0:
            return absorbed
        center = surface.center if surface.center is not None else jnp.mean(surface.points, axis=0)
        axis = surface.axis if surface.axis is not None else jnp.array([0.0, 0.0, 1.0])
        return redistribute_absorbed(absorbed, surface.areas, surface.points, center, axis,
                                     f_glob, f_hor, n_bands)

    # Iteration 1 is the single pass; each further one is a Gauss-Seidel round
    # trip (body 1 updated from body 2, then body 2 from the *new* body 1), so
    # the error shrinks by the square of the per-bounce gain every iteration.
    # A fixed count (not a while loop) keeps the solver reverse-differentiable.
    inc1, inc2 = base_on1, base_on2
    reproc1 = reprocess(inc1, albedo1, s1, redistribution1)
    reproc2 = reprocess(inc2, albedo2, s2, redistribution2)
    for _ in range(n_iterations - 1):
        inc1 = base_on1 + refl_on1(reproc2)
        reproc1 = reprocess(inc1, albedo1, s1, redistribution1)
        inc2 = base_on2 + refl_on2(reproc1)
        reproc2 = reprocess(inc2, albedo2, s2, redistribution2)
    j1, j2 = intrinsic_flux1 + reproc1, intrinsic_flux2 + reproc2
    # Under tracing a too-small n_visible cannot raise; make it impossible to miss.
    j1, j2 = jnp.where(overflow, jnp.nan, j1), jnp.where(overflow, jnp.nan, j2)
    if return_incident:
        return j1, j2, inc1, inc2
    return j1, j2


def _mesh_surface(mesh, normals="auto"):
    return _Surface(mesh.centers, _mesh_normals(mesh, normals), mesh_physical_areas(mesh),
                    _body_center(mesh), jnp.asarray(mesh.rotation_axis))


def _ld_spec(law, coeffs):
    return (law, tuple(coeffs) if coeffs is not None else ())


@_cpu_offload
def mutual_irradiation(body1,
                       body2,
                       teff_index1: int,
                       teff_index2: Optional[int] = None,
                       albedo1: float = 0.0,
                       albedo2: float = 0.0,
                       ld_law1: str = "uniform",
                       ld_coeffs1: Sequence[float] = (),
                       ld_law2: Optional[str] = None,
                       ld_coeffs2: Optional[Sequence[float]] = None,
                       reflection: str = "wilson",
                       n_iterations: int = 8,
                       batch_size: int = 256,
                       occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                       occluder_radii: Optional[Float[Array, "n_occluders"]] = None,
                       redistribution1: Tuple[float, float] = (0.0, 0.0),
                       redistribution2: Tuple[float, float] = (0.0, 0.0),
                       n_bands: int = 32,
                       normals: str = "auto",
                       precompute: Optional[bool] = None,
                       return_incident: bool = False,
                       n_visible: Optional[Tuple[int, int]] = None):
    """Heat two bodies by each other's light (the reflection effect), from their intrinsic Teff.

    Solves :func:`solve_mutual_radiosity` on the two meshes as placed in the
    same frame (e.g. straight from :func:`~spice.models.binary.evaluate_orbit`)
    and sets ``Teff = (J / sigma) ** 0.25`` on every element. Equivalent to
    PHOEBE's ``irrad_method='wilson'`` / ``'horvat'`` with
    ``irrad_frac_refl_bol = 1 - albedo`` and the same bolometric LD law.

    The inputs must carry the *intrinsic* Teff: this function reads it as the
    interior flux, so feeding it already-heated models heats them twice.

    Works on SPICE meshes and on PHOEBE models (Roche geometry, with true
    facet normals); a PHOEBE model's Teff must come from a PHOEBE run with
    ``irrad_method='none'``.

    Args:
        body1, body2: The two models.
        teff_index1, teff_index2: Teff column of each (``teff_index2`` defaults to ``teff_index1``).
        albedo1, albedo2: Bolometric albedo, ``1 - irrad_frac_refl_bol`` in PHOEBE terms.
        ld_law1, ld_coeffs1, ld_law2, ld_coeffs2: Bolometric limb darkening
            (body 2 defaults to body 1's law and coefficients); see also
            :data:`EDDINGTON_LD` and :func:`bolometric_limb_darkening`.
        reflection: ``"wilson"`` or ``"horvat"``; see :func:`solve_mutual_radiosity`.
        n_iterations: Radiosity iterations (1 = single pass, no back-reflection).
        occluder_centers, occluder_radii: Optional third bodies that cast shadows.
        redistribution1, redistribution2: ``(fraction_global, fraction_horizontal)``
            heat redistribution of each body (latitude about its ``rotation_axis``).
        n_bands: Latitude bands for horizontal redistribution.
        normals: See :func:`mesh_normals`.
        precompute, n_visible: See :func:`solve_mutual_radiosity`.
        return_incident: Also return each body's incident bolometric flux
            (for :func:`scattered_light`).

    Returns:
        ``(heated_body1, heated_body2)``, plus ``(incident1, incident2)`` if
        ``return_incident``.
    """
    teff_index2 = teff_index1 if teff_index2 is None else teff_index2
    if ld_law2 is None:
        ld_law2, ld_coeffs2 = ld_law1, ld_coeffs1
    _require_albedo(albedo1)
    _require_albedo(albedo2)
    out = solve_mutual_radiosity(
        _mesh_surface(body1, normals), _mesh_surface(body2, normals),
        mesh_radiosities(body1, teff_index1), mesh_radiosities(body2, teff_index2),
        albedo1, albedo2, _ld_spec(ld_law1, ld_coeffs1), _ld_spec(ld_law2, ld_coeffs2),
        reflection=reflection, n_iterations=n_iterations, batch_size=batch_size,
        occluder_centers=occluder_centers, occluder_radii=occluder_radii,
        redistribution1=tuple(redistribution1), redistribution2=tuple(redistribution2),
        n_bands=n_bands, precompute=precompute, return_incident=return_incident,
        n_visible=n_visible)
    j1, j2 = out[0], out[1]
    heated = (_set_teff(body1, teff_index1, jnp.power(j1 / jnp.asarray(SIGMA_SB_CGS, dtype=j1.dtype), 0.25)),
              _set_teff(body2, teff_index2, jnp.power(j2 / jnp.asarray(SIGMA_SB_CGS, dtype=j2.dtype), 0.25)))
    if return_incident:
        return heated + (out[2], out[3])
    return heated


def irradiate_binary(body1, body2, teff_index: int, **kwargs):
    """Apply the reflection effect to one epoch of a binary.

    Thin wrapper around :func:`mutual_irradiation` for the output of
    :func:`~spice.models.binary.evaluate_orbit` (or one element of
    :func:`~spice.models.binary.evaluate_orbit_at_times`). Those models are
    rebuilt from the intrinsic bodies at every epoch, so calling this once per
    epoch never compounds the heating. Occlusion is geometric and unaffected,
    so the order (evaluate the orbit, then irradiate) does not matter. The
    orbit functions can also do this for you: pass ``irradiation=``
    :class:`IrradiationSettings` to them.

    Example::

        b1, b2 = evaluate_orbit(binary, t)
        b1, b2 = irradiate_binary(b1, b2, teff_index=0, albedo1=0.4, albedo2=0.0)
        flux = simulate_observed_flux(bb.intensity, b1, log_wl) + \\
               simulate_observed_flux(bb.intensity, b2, log_wl)

    ``kwargs`` are those of :func:`mutual_irradiation` (``teff_index2``,
    ``albedo1``/``albedo2``, limb darkening, ``reflection``, ``n_iterations``...).
    """
    return mutual_irradiation(body1, body2, teff_index, **kwargs)


class IrradiationSettings(NamedTuple):
    """Reflection-effect settings for the binary orbit functions.

    Pass as ``irradiation=`` to :func:`~spice.models.binary.evaluate_orbit`,
    :func:`~spice.models.binary.evaluate_orbit_at_times` or
    :func:`~spice.models.binary.evaluate_orbit_at_times_stacked`; every epoch
    is then heated with :func:`mutual_irradiation` from the intrinsic bodies.
    Fields are the keyword arguments of :func:`mutual_irradiation`. Albedos,
    limb-darkening coefficients and redistribution fractions may be JAX
    values (and differentiated); the rest are static.
    """
    teff_index1: int
    teff_index2: Optional[int] = None
    albedo1: float = 0.0
    albedo2: float = 0.0
    ld_law1: str = "uniform"
    ld_coeffs1: Sequence[float] = ()
    ld_law2: Optional[str] = None
    ld_coeffs2: Optional[Sequence[float]] = None
    reflection: str = "wilson"
    n_iterations: int = 8
    redistribution1: Tuple[float, float] = (0.0, 0.0)
    redistribution2: Tuple[float, float] = (0.0, 0.0)
    n_bands: int = 32
    normals: str = "auto"
    precompute: Optional[bool] = None
    batch_size: int = 256


def run_heating(body1, body2, settings: Optional[IrradiationSettings] = None, **kwargs):
    """Heat two bodies by each other's light; returns ``(heated_body1, heated_body2)``.

    The reflection-effect counterpart of :func:`~spice.models.roche.run_darkening`:
    :func:`mutual_irradiation` with the settings given either as
    :class:`IrradiationSettings` or as its keyword arguments (not both).

    Heating must start from the intrinsic (un-heated) Teff. For a gravity-darkened
    :class:`~spice.models.roche.RocheModel` that Teff is rebuilt from ``base_teff``
    first, so calling this on an already-heated Roche pair gives the same result
    instead of heating twice, and ``teff_index1``/``teff_index2`` may be left out.
    Other meshes (spheres, PHOEBE models, ``override_teff=True``) are heated from
    the Teff column as it is.

    Args:
        body1, body2: The two models, placed in the same frame (one epoch).
        settings: Reflection settings; or pass the keyword arguments of
            :func:`mutual_irradiation` instead.

    Returns:
        ``(heated_body1, heated_body2)``.
    """
    from .roche import _darken, is_roche
    if settings is not None:
        if kwargs:
            raise ValueError("pass either settings or keyword arguments, not both.")
        kwargs = settings._asdict()
    body1, body2 = _darken(body1) if is_roche(body1) else body1, _darken(body2) if is_roche(body2) else body2
    for key, body in (("teff_index1", body1), ("teff_index2", body2)):
        if kwargs.get(key) is None:
            index = _roche_teff_index(body)
            if index is not None:
                kwargs[key] = index
    if kwargs.get("teff_index1") is None:
        raise ValueError("pass teff_index1 (the Teff column of body1).")
    return mutual_irradiation(body1, body2, **kwargs)


def _roche_teff_index(body) -> Optional[int]:
    rp = getattr(body, "roche_parameters", None)
    if rp is None:
        return None
    try:
        index = int(rp[7])
    except Exception:  # traced
        return None
    return index if index >= 0 else None


def apply_irradiation(body1, body2, settings: IrradiationSettings, n_visible=None):
    """Heat one epoch with ``settings`` (see :class:`IrradiationSettings`)."""
    return mutual_irradiation(body1, body2, **settings._asdict(), n_visible=n_visible)


def _stacked_visible_counts(bodies1, bodies2, normals):
    """Largest :func:`visible_face_counts` over the epochs (``None`` if traced)."""
    def counts(b1, b2):
        s1, s2 = _mesh_surface(b1, normals), _mesh_surface(b2, normals)
        return jnp.sum(_can_see(s1, s2)), jnp.sum(_can_see(s2, s1))
    c1, c2 = jax.vmap(counts)(bodies1, bodies2)
    c1, c2 = _concrete_int(jnp.max(c1)), _concrete_int(jnp.max(c2))
    if c1 is None or c2 is None:
        return None
    n1, n2 = bodies1.centers.shape[-2], bodies2.centers.shape[-2]
    return _round_up(c1, n1), _round_up(c2, n2)


def apply_irradiation_stacked(bodies1, bodies2, settings: IrradiationSettings,
                              epoch_invariant: bool = False):
    """Heat stacked-time models (leading time axis) epoch by epoch.

    Uses ``lax.map`` rather than ``vmap`` so memory stays that of one epoch
    (the coupling matrices are per epoch).

    ``epoch_invariant=True`` heats the first epoch only and copies its heated
    Teff to the others. Only valid when the two meshes are the same rigid
    configuration at every epoch, up to a common rotation (a circular orbit of
    two :class:`~spice.models.roche.RocheModel` stars, with no third-body
    occluders); :func:`~spice.models.binary.evaluate_orbit_at_times` decides this.
    """
    if epoch_invariant:
        first = jax.tree_util.tree_map(lambda x: x[0], (bodies1, bodies2))
        h1, h2 = apply_irradiation(first[0], first[1], settings)
        i1 = settings.teff_index1
        i2 = i1 if settings.teff_index2 is None else settings.teff_index2

        def copy(stacked, heated, index):
            return stacked._replace(parameters=stacked.parameters.at[:, :, index].set(
                heated.parameters[None, :, index]))
        return copy(bodies1, h1, i1), copy(bodies2, h2, i2)
    n_visible = _stacked_visible_counts(bodies1, bodies2, settings.normals)
    return jax.lax.map(lambda pair: apply_irradiation(pair[0], pair[1], settings, n_visible),
                       (bodies1, bodies2))


# -- Scattered (reflected) light ----------------------------------------------

# (R_sun / pc)^2, the dilution simulate_observed_flux applies (with 1/d_pc^2).
_RSUN_PC_SQ = 5.08326693599739e-16


def planck_sed(log_wavelengths: Float[Array, "n_wavelengths"], teff: float) -> Float[Array, "n_wavelengths"]:
    """Spectral shape of a blackbody per unit bolometric flux, ``pi B_lambda(T) / (sigma T^4)`` [1/Angstrom].

    Multiply by a bolometric flux to get the spectral flux; integrates to 1
    over all wavelengths. Use as the source spectrum in :func:`scattered_light`.
    """
    h, c, k = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    wave_cm = 10.0 ** (jnp.asarray(log_wavelengths) - 8.0)
    x = jnp.clip(h * c / (wave_cm * k * teff), None, 700.0)
    b_lambda = 2.0 * h * c ** 2 / wave_cm ** 5 / jnp.expm1(x)          # per cm
    return jnp.pi * b_lambda * 1e-8 / (SIGMA_SB_CGS * teff ** 4)


def scattered_light(log_wavelengths: Float[Array, "n_wavelengths"],
                    mesh,
                    incident_flux: Float[Array, "n_mesh_elements"],
                    source_sed: Float[Array, "n_wavelengths"],
                    scattering_albedo: float,
                    distance: float = 10.0) -> Float[Array, "n_wavelengths 2"]:
    """Observed flux of light scattered off ``mesh``, in the source's colours.

    The heating in :func:`mutual_irradiation` turns absorbed light into the
    surface's own (hotter) thermal spectrum. Scattering is the other channel:
    a fraction ``scattering_albedo`` of the incident bolometric flux leaves the
    surface unabsorbed, Lambertian, with the *source's* spectrum. Energy is
    shared as heating ``1 - albedo``, scattering ``scattering_albedo``, lost
    ``albedo - scattering_albedo``, so ``scattering_albedo <= albedo``.

    This is the dominant optical signal of cold irradiated companions (planets,
    brown dwarfs) and adds to the thermal reflection effect of stars.

    Args:
        log_wavelengths: log10 wavelengths [Angstrom].
        mesh: The irradiated body at this epoch (its visible projected areas
            and occlusion are used).
        incident_flux: Bolometric flux falling on each element
            (``return_incident=True`` in :func:`mutual_irradiation`).
        source_sed: Source spectrum per unit bolometric flux [1/Angstrom] on the
            same grid, e.g. :func:`planck_sed`, or the source's own synthetic
            spectrum divided by its bolometric flux.
        scattering_albedo: Bolometric scattering albedo (may be a JAX value).
        distance: Distance to the observer [pc], as in ``simulate_observed_flux``.

    Returns:
        ``(n_wavelengths, 2)`` flux [erg/s/cm^2/Angstrom], columns as
        ``simulate_observed_flux`` (flux, continuum); add it to the body's own flux.
    """
    _require_unit_interval("scattering_albedo", scattering_albedo)
    dtype = incident_flux.dtype
    radiance = scattering_albedo * jnp.sum(incident_flux * mesh.visible_cast_areas) / jnp.asarray(jnp.pi, dtype=dtype)
    flux = radiance * jnp.asarray(source_sed) * _RSUN_PC_SQ / distance ** 2
    return jnp.stack([flux, flux], axis=-1)


# -- Bolometric limb darkening -----------------------------------------------

EDDINGTON_LD = ("linear", (0.6,))
"""Bolometric LD of a grey atmosphere in the Eddington approximation,
``I(mu)/I(1) = (2 + 3 mu) / 5``. A reasonable default for any star without
tabulated coefficients (bolometric LD varies far less than LD in a band)."""


def _ld_basis(mu, law):
    one_minus = 1.0 - mu
    if law == "linear":
        return jnp.stack([-one_minus], axis=-1)
    if law == "logarithmic":
        return jnp.stack([-one_minus, -mu * jnp.log(jnp.maximum(mu, 1e-300))], axis=-1)  # fit only, not differentiated
    if law == "quadratic":
        return jnp.stack([-one_minus, -one_minus ** 2], axis=-1)
    if law == "square_root":
        return jnp.stack([-one_minus, -(1.0 - jnp.sqrt(jnp.maximum(mu, 1e-30)))], axis=-1)
    raise ValueError(f"cannot fit law {law!r}; choose one of {LD_LAWS[1:]}")


def fit_limb_darkening(mus: Float[Array, "n"], intensities: Float[Array, "n"],
                       law: str = "logarithmic") -> Tuple[str, Tuple[float, ...]]:
    """Least-squares coefficients of ``law`` for a tabulated ``I(mu)``.

    Fits ``I(mu)/I(1) - 1`` (the laws are linear in their coefficients), with
    the flux-weighting ``mu`` so the disc-integrated flux is what is matched.

    Returns:
        ``(law, coeffs)``, ready for ``ld_law``/``ld_coeffs`` arguments.
    """
    mus = jnp.asarray(mus)
    profile = jnp.asarray(intensities) / jnp.asarray(intensities)[jnp.argmax(mus)]
    a = _ld_basis(mus, law) * mus[:, None]
    b = (profile - 1.0) * mus
    coeffs = jnp.linalg.lstsq(a, b)[0]
    return law, tuple(float(c) for c in coeffs)


def bolometric_limb_darkening(intensity_fn, parameters: Float[Array, "n_parameters"],
                              log_wavelengths: Float[Array, "n_wavelengths"],
                              law: str = "logarithmic",
                              mus: Optional[Float[Array, "n_mu"]] = None) -> Tuple[str, Tuple[float, ...]]:
    """Fit a limb-darkening law to an emulator's wavelength-integrated ``I(mu)``.

    Integrates ``intensity_fn(log_wavelengths, mu, parameters)`` over the grid
    and fits ``law`` with :func:`fit_limb_darkening`. Bolometric only if the
    grid covers most of the star's flux: for an emulator with a limited range
    (e.g. 3780-6910 A) it is that band's LD, which is stronger than the
    bolometric one; :data:`EDDINGTON_LD` may then be the better choice.
    """
    mus = jnp.linspace(0.02, 1.0, 50) if mus is None else jnp.asarray(mus)
    wl = 10.0 ** jnp.asarray(log_wavelengths)
    per_mu = jax.vmap(lambda m: intensity_fn(jnp.asarray(log_wavelengths), m, parameters)[:, 0])(mus)
    return fit_limb_darkening(mus, jnp.trapezoid(per_mu, wl, axis=1), law)
