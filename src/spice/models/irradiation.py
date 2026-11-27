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


def mesh_normals(mesh: MeshModel) -> Float[Array, "n_mesh_elements 3"]:
    """Outward unit normal of each element, taken radially (the convention :attr:`MeshModel.mus` uses)."""
    d = mesh.d_centers + mesh.center_pulsation_offsets
    return d / (jnp.linalg.norm(d, axis=1, keepdims=True) + 1e-12)


def mesh_physical_areas(mesh: MeshModel) -> Float[Array, "n_mesh_elements"]:
    """Physical surface area of each element [R_sun^2] (``areas * radius**2``)."""
    return mesh.areas * jnp.square(mesh.radius)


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
    if law == "logarithmic":
        return 1.0 - c[0] * (1.0 - mu) - c[1] * mu * jnp.log(jnp.maximum(mu, 1e-300))
    if law == "quadratic":
        return 1.0 - c[0] * (1.0 - mu) - c[1] * jnp.square(1.0 - mu)
    if law == "square_root":
        # sqrt'(0) is infinite, and inf * 0 (the clip's gradient) is NaN, so
        # keep the argument off zero; the value changes by < 1e-15.
        return 1.0 - c[0] * (1.0 - mu) - c[1] * (1.0 - jnp.sqrt(jnp.maximum(mu, 1e-30)))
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
    weights = emitter_areas * emitter_radiosities / (jnp.pi * limb_darkening_flux_integral(ld_law, ld_coeffs))
    shadowing = occluder_centers is not None
    if shadowing:
        occluder_centers = jnp.atleast_2d(jnp.asarray(occluder_centers))
        occluder_radii = jnp.atleast_1d(jnp.asarray(occluder_radii))

    def one_target(args):
        p, n = args
        r = emitter_points - p
        d2 = jnp.sum(r * r, axis=1)
        d = jnp.sqrt(d2 + _EPS)
        cos_t = jnp.clip(jnp.dot(r, n) / d, 0.0, None)
        cos_e = jnp.clip(-jnp.sum(r * emitter_normals, axis=1) / d, 0.0, None)
        contrib = weights * limb_darkening_profile(cos_e, ld_law, ld_coeffs) * cos_t * cos_e / (d2 + _EPS)
        if shadowing:
            contrib = contrib * (1.0 - _segment_blocked(p, emitter_points, occluder_centers, occluder_radii))
        return jnp.sum(contrib)

    return jax.lax.map(one_target, (target_points, target_normals), batch_size=batch_size)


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
    r = source_position - target_points
    d2 = jnp.sum(r * r, axis=1)
    cos_t = jnp.clip(jnp.sum(r * target_normals, axis=1) / jnp.sqrt(d2 + _EPS), 0.0, None)
    flux = source_luminosity * cos_t / (4.0 * jnp.pi * (d2 + _EPS) * SOLAR_RAD_CM ** 2)
    if occluder_centers is not None:
        # Same test as for emitters, with the roles of the single point and the
        # many targets swapped (the segment is symmetric).
        blocked = _segment_blocked(source_position, target_points,
                                   jnp.atleast_2d(jnp.asarray(occluder_centers)),
                                   jnp.atleast_1d(jnp.asarray(occluder_radii)))
        flux = flux * (1.0 - blocked)
    return flux


def mesh_radiosities(mesh: MeshModel, teff_index: int) -> Float[Array, "n_mesh_elements"]:
    """Bolometric surface flux ``sigma * Teff**4`` of each element [erg/s/cm^2]."""
    return SIGMA_SB_CGS * jnp.power(mesh.parameters[:, teff_index], 4)


def heated_temperatures(temperatures: Float[Array, "n"],
                        incident_flux: Float[Array, "n"],
                        albedo: float = 0.0) -> Float[Array, "n"]:
    """``(T**4 + (1 - albedo) F_inc / sigma) ** (1/4)`` [K]."""
    return jnp.power(jnp.power(temperatures, 4) + (1.0 - albedo) * incident_flux / SIGMA_SB_CGS, 0.25)


def _check_writable(mesh):
    if isinstance(mesh, PhoebeModel):
        raise ValueError("PHOEBE models are read-only.")


def apply_incident_flux(mesh: MeshModel,
                        incident_flux: Float[Array, "n_mesh_elements"],
                        teff_index: int,
                        albedo: float = 0.0) -> MeshModel:
    """Raise each element's Teff to re-radiate the absorbed part of ``incident_flux``.

    Args:
        mesh: Model to heat (not a PHOEBE model).
        incident_flux: Bolometric flux falling on each element [erg/s/cm^2].
        teff_index: Column of ``mesh.parameters`` holding Teff [K].
        albedo: Fraction of the incident flux that does *not* heat the surface;
            ``1 - albedo`` is absorbed and re-radiated. 0 (default) heats with
            everything. Note the opposite sense to PHOEBE's ``irrad_frac_refl_bol``
            (1.0 for radiative, 0.6 for convective envelopes), which is the
            fraction that *is* re-radiated: ``albedo = 1 - irrad_frac_refl_bol``.

    Returns:
        A new MeshModel with the heated Teff column.
    """
    _check_writable(mesh)
    t = mesh.parameters[:, teff_index]
    return mesh._replace(parameters=mesh.parameters.at[:, teff_index].set(
        heated_temperatures(t, incident_flux, albedo)))


def irradiate_by_point_source(mesh: MeshModel,
                              source_position: Float[Array, "3"],
                              source_luminosity: float,
                              teff_index: int,
                              albedo: float = 0.0,
                              occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                              occluder_radii: Optional[Float[Array, "n_occluders"]] = None) -> MeshModel:
    """Heat ``mesh`` with an isotropic point source (e.g. a distant companion).

    Args:
        source_position: Absolute position of the source [R_sun] (same frame as ``mesh.centers``).
        source_luminosity: Bolometric luminosity [erg/s].
        teff_index: Column of ``mesh.parameters`` holding Teff.
        albedo: Bolometric albedo of the irradiated surface.
        occluder_centers, occluder_radii: Optional spheres that cast shadows.
    """
    flux = incident_flux_from_point_source(mesh.centers, mesh_normals(mesh),
                                           jnp.asarray(source_position), source_luminosity,
                                           occluder_centers, occluder_radii)
    return apply_incident_flux(mesh, flux, teff_index, albedo)


def irradiate_by_emitters(mesh: MeshModel,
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
                          occluder_radii: Optional[Float[Array, "n_occluders"]] = None) -> MeshModel:
    """Heat ``mesh`` with flat emitters; see :func:`incident_flux_from_emitters`."""
    flux = incident_flux_from_emitters(mesh.centers, mesh_normals(mesh), emitter_points,
                                       emitter_normals, emitter_areas, emitter_radiosities,
                                       batch_size=batch_size, ld_law=ld_law, ld_coeffs=ld_coeffs,
                                       occluder_centers=occluder_centers, occluder_radii=occluder_radii)
    return apply_incident_flux(mesh, flux, teff_index, albedo)


def irradiate_by_mesh(mesh: MeshModel,
                      source: MeshModel,
                      teff_index: int,
                      source_teff_index: Optional[int] = None,
                      albedo: float = 0.0,
                      batch_size: int = 256,
                      ld_law: str = "uniform",
                      ld_coeffs: Sequence[float] = (),
                      occluder_centers: Optional[Float[Array, "n_occluders 3"]] = None,
                      occluder_radii: Optional[Float[Array, "n_occluders"]] = None) -> MeshModel:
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
    """
    source_teff_index = teff_index if source_teff_index is None else source_teff_index
    return irradiate_by_emitters(mesh, source.centers, mesh_normals(source),
                                 mesh_physical_areas(source),
                                 mesh_radiosities(source, source_teff_index),
                                 teff_index, albedo, batch_size, ld_law, ld_coeffs,
                                 occluder_centers, occluder_radii)


REFLECTION_MODELS = ("wilson", "horvat")


class _Surface(NamedTuple):
    points: Float[Array, "n 3"]
    normals: Float[Array, "n 3"]
    areas: Float[Array, "n"]


def solve_mutual_radiosity(surface1: Tuple[Array, Array, Array],
                           surface2: Tuple[Array, Array, Array],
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
                           ) -> Tuple[Float[Array, "n1"], Float[Array, "n2"]]:
    """Total outgoing bolometric flux of two convex bodies irradiating each other.

    Each surface is ``(points [R_sun], unit normals, areas [R_sun^2])``. The
    outgoing flux ``J = F_intrinsic + F_reprocessed``, where the reprocessed
    part is ``(1 - albedo)`` times the flux falling on the element from the
    other body's total ``J``. Light bounces back and forth, so the system is
    solved by fixed-point (Gauss-Seidel) iteration: iteration 1 is the
    single-pass answer, and each further one adds a round trip, roughly
    ``(R1 R2 / a**2)**2`` smaller. Well-detached pairs converge to <1e-6 in 3-4
    iterations; the default 8 is enough down to gaps of ~0.3 R between the
    surfaces. Costs ``2 n_iterations`` mesh-to-mesh passes of ``n1 * n2`` each.

    ``reflection`` sets how the reprocessed part leaves the surface, following
    PHOEBE's two irradiation schemes (Horvat et al. 2019):

    * ``"wilson"``: with the body's limb-darkening law, like the intrinsic flux.
    * ``"horvat"``: isotropically (Lambertian); only the intrinsic part is limb darkened.

    Self-irradiation is ignored, which is exact for convex bodies (PHOEBE makes
    the same assumption in its convex solver).

    Returns:
        ``(J1, J2)`` [erg/s/cm^2]; ``Teff_heated = (J / sigma) ** 0.25``.
    """
    if reflection not in REFLECTION_MODELS:
        raise ValueError(f"reflection must be one of {REFLECTION_MODELS}, got {reflection!r}")
    if n_iterations < 1:
        raise ValueError("n_iterations must be >= 1")
    s1, s2 = _Surface(*surface1), _Surface(*surface2)
    occl = dict(occluder_centers=occluder_centers, occluder_radii=occluder_radii,
                batch_size=batch_size)

    def flux_on(target, source, radiosity, ld):
        law, coeffs = ld
        return incident_flux_from_emitters(target.points, target.normals, source.points,
                                           source.normals, source.areas, radiosity,
                                           ld_law=law, ld_coeffs=coeffs, **occl)

    # The intrinsic part never changes, so its contribution is computed once.
    base_on1 = flux_on(s1, s2, intrinsic_flux2, ld2)
    base_on2 = flux_on(s2, s1, intrinsic_flux1, ld1)
    refl_ld1 = ld1 if reflection == "wilson" else ("uniform", ())
    refl_ld2 = ld2 if reflection == "wilson" else ("uniform", ())

    # Iteration 1 is the single pass; each further one is a Gauss-Seidel round
    # trip (body 1 updated from body 2, then body 2 from the *new* body 1), so
    # the error shrinks by the square of the per-bounce gain every iteration.
    # A fixed count (not a while loop) keeps the solver reverse-differentiable.
    reproc1 = (1.0 - albedo1) * base_on1
    reproc2 = (1.0 - albedo2) * base_on2
    for _ in range(n_iterations - 1):
        reproc1 = (1.0 - albedo1) * (base_on1 + flux_on(s1, s2, reproc2, refl_ld2))
        reproc2 = (1.0 - albedo2) * (base_on2 + flux_on(s2, s1, reproc1, refl_ld1))
    return intrinsic_flux1 + reproc1, intrinsic_flux2 + reproc2


def _mesh_surface(mesh: MeshModel):
    return mesh.centers, mesh_normals(mesh), mesh_physical_areas(mesh)


def _ld_spec(law, coeffs):
    return (law, tuple(coeffs) if coeffs is not None else ())


def mutual_irradiation(body1: MeshModel,
                       body2: MeshModel,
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
                       ) -> Tuple[MeshModel, MeshModel]:
    """Heat two bodies by each other's light (the reflection effect), from their intrinsic Teff.

    Solves :func:`solve_mutual_radiosity` on the two meshes as placed in the
    same frame (e.g. straight from :func:`~spice.models.binary.evaluate_orbit`)
    and sets ``Teff = (J / sigma) ** 0.25`` on every element. Equivalent to
    PHOEBE's ``irrad_method='wilson'`` / ``'horvat'`` with
    ``irrad_frac_refl_bol = 1 - albedo`` and the same bolometric LD law.

    The inputs must carry the *intrinsic* Teff: this function reads it as the
    interior flux, so feeding it already-heated models heats them twice.

    Args:
        body1, body2: The two models (not PHOEBE models: their Teff is read-only).
        teff_index1, teff_index2: Teff column of each (``teff_index2`` defaults to ``teff_index1``).
        albedo1, albedo2: Bolometric albedo, ``1 - irrad_frac_refl_bol`` in PHOEBE terms.
        ld_law1, ld_coeffs1, ld_law2, ld_coeffs2: Bolometric limb darkening
            (body 2 defaults to body 1's law and coefficients).
        reflection: ``"wilson"`` or ``"horvat"``; see :func:`solve_mutual_radiosity`.
        n_iterations: Radiosity iterations (1 = single pass, no back-reflection).
        occluder_centers, occluder_radii: Optional third bodies that cast shadows.

    Returns:
        ``(heated_body1, heated_body2)``.
    """
    _check_writable(body1)
    _check_writable(body2)
    teff_index2 = teff_index1 if teff_index2 is None else teff_index2
    if ld_law2 is None:
        ld_law2, ld_coeffs2 = ld_law1, ld_coeffs1
    j1, j2 = solve_mutual_radiosity(
        _mesh_surface(body1), _mesh_surface(body2),
        mesh_radiosities(body1, teff_index1), mesh_radiosities(body2, teff_index2),
        albedo1, albedo2, _ld_spec(ld_law1, ld_coeffs1), _ld_spec(ld_law2, ld_coeffs2),
        reflection=reflection, n_iterations=n_iterations, batch_size=batch_size,
        occluder_centers=occluder_centers, occluder_radii=occluder_radii)

    def set_teff(mesh, index, j):
        return mesh._replace(parameters=mesh.parameters.at[:, index].set(
            jnp.power(j / SIGMA_SB_CGS, 0.25)))

    return set_teff(body1, teff_index1, j1), set_teff(body2, teff_index2, j2)


def irradiate_binary(body1: MeshModel, body2: MeshModel, teff_index: int, **kwargs) -> Tuple[MeshModel, MeshModel]:
    """Apply the reflection effect to one epoch of a binary.

    Thin wrapper around :func:`mutual_irradiation` for the output of
    :func:`~spice.models.binary.evaluate_orbit` (or one element of
    :func:`~spice.models.binary.evaluate_orbit_at_times`). Those models are
    rebuilt from the intrinsic bodies at every epoch, so calling this once per
    epoch never compounds the heating. Occlusion is geometric and unaffected,
    so the order (evaluate the orbit, then irradiate) does not matter.

    Example::

        b1, b2 = evaluate_orbit(binary, t)
        b1, b2 = irradiate_binary(b1, b2, teff_index=0, albedo1=0.4, albedo2=0.0)
        flux = simulate_observed_flux(bb.intensity, b1, log_wl) + \\
               simulate_observed_flux(bb.intensity, b2, log_wl)

    ``kwargs`` are those of :func:`mutual_irradiation` (``teff_index2``,
    ``albedo1``/``albedo2``, limb darkening, ``reflection``, ``n_iterations``...).
    """
    return mutual_irradiation(body1, body2, teff_index, **kwargs)
