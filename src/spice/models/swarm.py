"""Swarms of flat collector panels orbiting a star (Dyson swarms, rings and shells).

A :class:`Swarm` is a set of small circular panels on circular Keplerian orbits
around a host :class:`~spice.models.MeshModel`. Every panel keeps its
absorbing face turned to the host (its outer normal is radial). The panels

* **occult** the host: :func:`occlude_by_swarm` adds the covered part of every
  stellar element to ``occluded_areas``, so :func:`spice.spectrum.simulate_observed_flux`
  sees the dimmed star (composes with binary occlusion);
* **heat up**: :func:`swarm_temperatures` balances the host flux each panel
  absorbs against thermal emission from its two faces;
* **heat the host back**: :func:`irradiate_by_swarm` (inner-face thermal
  emission plus reflected starlight, via :mod:`spice.models.irradiation`);
* **shine**: :func:`swarm_observed_flux` gives the panels' own thermal (IR) and
  reflected flux at the observer, to add to the stellar spectrum.

Panels are treated individually as point-like Lambertian plates (their size
only enters occultation and the emitting area). Panel-panel shadowing and
panel-panel radiative exchange are neglected, which is accurate for covering
fractions well below one. For a closed shell (covering ~1) the inward emission
is re-absorbed by the shell itself and all heat leaves outward: model it with
``inner_fraction=0``, which gives the closed-shell equilibrium
``sigma T**4 = L / (4 pi R**2)``.

Units: positions and radii in R_sun, time in days, temperatures in K, fluxes
in erg/s/cm^2 (bolometric) or erg/s/cm^2/Angstrom (spectral).
"""
from typing import NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from spice.constants import (C_CM_S, DAY_TO_S, G_SI, H_ERG_S, K_B_ERG_K, PC_CM,
                             SIGMA_SB_CGS, SOLAR_MASS_KG, SOLAR_RAD_CM, SOLAR_RAD_M)
from spice.utils.dtypes import float_dtype as _float_dtype
from .irradiation import (incident_flux_from_emitters, irradiate_by_emitters,
                          mesh_normals, mesh_physical_areas, mesh_radiosities)
from .mesh_model import MeshModel

# (R_sun / pc)^2: solid-angle dilution for an area in R_sun^2 seen from 1 pc.
_RSUN_PC_SQ = (SOLAR_RAD_CM / PC_CM) ** 2
_MIN_T = 1.0  # K; floor keeps the Planck function and its gradient finite


class Swarm(NamedTuple):
    """Collector panels on circular orbits about a host star (a JAX pytree).

    Build with :func:`dyson_swarm`; advance with :func:`evaluate_swarm`.

    Attributes:
        reference_positions: Panel positions at t = 0 relative to the host centre [R_sun].
        positions: Panel positions at :attr:`time` relative to the host centre [R_sun].
        radii: Panel radii [R_sun] (each panel is a disc of area ``pi * radius**2``).
        orbit_axes: Unit orbital angular-momentum vector of each panel.
        angular_velocities: Orbital angular velocity [rad/day].
        albedo: Bolometric albedo of the star-facing face (reflected, not absorbed).
        inner_fraction: Share of the absorbed power re-emitted from the star-facing
            face (0.5 = thin isothermal plate, 0 = all waste heat radiated outward).
        time: Time the current positions correspond to [days].
    """
    reference_positions: Float[Array, "n_panels 3"]
    positions: Float[Array, "n_panels 3"]
    radii: Float[Array, "n_panels"]
    orbit_axes: Float[Array, "n_panels 3"]
    angular_velocities: Float[Array, "n_panels"]
    albedo: float
    inner_fraction: float
    time: float

    @property
    def normals(self) -> Float[Array, "n_panels 3"]:
        """Outer (away-from-host) unit normal of each panel."""
        return self.positions / jnp.linalg.norm(self.positions, axis=1, keepdims=True)

    @property
    def distances(self) -> Float[Array, "n_panels"]:
        """Panel distance from the host centre [R_sun]."""
        return jnp.linalg.norm(self.positions, axis=1)

    @property
    def areas(self) -> Float[Array, "n_panels"]:
        """Panel areas [R_sun^2]."""
        return jnp.pi * jnp.square(self.radii)

    @property
    def covering_fraction(self) -> Float[Array, ""]:
        """Fraction of the host's sky the panels cover (sum of panel solid angles / 4 pi)."""
        return jnp.sum(self.areas / (4.0 * jnp.pi * jnp.square(self.distances)))


def orbital_angular_velocity(orbit_radius: float, host_mass: float) -> float:
    """Keplerian angular velocity [rad/day] of a circular orbit (radius in R_sun, mass in M_sun)."""
    r_m = orbit_radius * SOLAR_RAD_M
    return jnp.sqrt(G_SI * host_mass * SOLAR_MASS_KG / r_m ** 3) * DAY_TO_S


def _perpendicular_basis(axes):
    # Two unit vectors spanning the plane normal to each axis.
    helper = jnp.where(jnp.abs(axes[:, 0:1]) < 0.9,
                       jnp.array([1., 0., 0.], dtype=axes.dtype),
                       jnp.array([0., 1., 0.], dtype=axes.dtype))
    e1 = jnp.cross(axes, helper)
    e1 = e1 / jnp.linalg.norm(e1, axis=1, keepdims=True)
    e2 = jnp.cross(axes, e1)
    return e1, e2


def dyson_swarm(n_panels: int,
                orbit_radius: float,
                panel_radius: float,
                host_mass: float = 1.0,
                max_inclination: float = 0.0,
                reference_axis: Float[Array, "3"] = (0., 1., 0.),
                albedo: float = 0.0,
                inner_fraction: float = 0.5,
                key: Optional[jax.Array] = None) -> Swarm:
    """Create a swarm of identical panels on circular orbits of one radius.

    ``max_inclination = 0`` gives a ring in the plane normal to ``reference_axis``.
    The default axis (+y) lies in the sky plane of the default line of sight, so
    the ring is seen edge-on and transits the star. Larger values tilt each
    orbit by a random inclination, uniform on the spherical cap of that half-angle
    with a random node. 180 gives an isotropic shell.

    Args:
        n_panels: Number of panels.
        orbit_radius: Orbit radius [R_sun] (``spice.constants.AU_RSUN`` is 1 AU).
        panel_radius: Radius of each circular panel [R_sun].
        host_mass: Host mass [M_sun], sets the orbital period.
        max_inclination: Half-angle of the band of orbital axes about ``reference_axis`` [deg].
        reference_axis: Mean orbital angular-momentum direction.
        albedo: Bolometric albedo of the panels' star-facing face.
        inner_fraction: Share of absorbed power radiated from the star-facing face.
        key: PRNG key for orbit orientations and phases. With ``None`` and
            ``max_inclination == 0`` the panels are evenly spaced along the ring;
            otherwise ``None`` means ``jax.random.PRNGKey(0)``.
    """
    dtype = _float_dtype()
    ref = jnp.asarray(reference_axis, dtype=dtype)
    ref = ref / jnp.linalg.norm(ref)
    if key is None and max_inclination == 0.0:
        axes = jnp.repeat(ref[None, :], n_panels, axis=0)
        phases = jnp.arange(n_panels, dtype=dtype) * (2.0 * jnp.pi / n_panels)
    else:
        key = jax.random.PRNGKey(0) if key is None else key
        k_cos, k_node, k_phase = jax.random.split(key, 3)
        cos_w = jnp.cos(jnp.deg2rad(jnp.asarray(max_inclination, dtype=dtype)))
        cos_i = jax.random.uniform(k_cos, (n_panels,), dtype=dtype, minval=cos_w, maxval=1.0)
        sin_i = jnp.sqrt(jnp.clip(1.0 - cos_i ** 2, 0.0, None))
        node = jax.random.uniform(k_node, (n_panels,), dtype=dtype, maxval=2.0 * jnp.pi)
        b1, b2 = _perpendicular_basis(ref[None, :])
        axes = (cos_i[:, None] * ref[None, :]
                + sin_i[:, None] * (jnp.cos(node)[:, None] * b1 + jnp.sin(node)[:, None] * b2))
        phases = jax.random.uniform(k_phase, (n_panels,), dtype=dtype, maxval=2.0 * jnp.pi)
    e1, e2 = _perpendicular_basis(axes)
    positions = orbit_radius * (jnp.cos(phases)[:, None] * e1 + jnp.sin(phases)[:, None] * e2)
    omega = orbital_angular_velocity(orbit_radius, host_mass)
    return Swarm(reference_positions=positions,
                 positions=positions,
                 radii=jnp.full((n_panels,), panel_radius, dtype=dtype),
                 orbit_axes=axes,
                 angular_velocities=jnp.full((n_panels,), omega, dtype=dtype),
                 albedo=albedo,
                 inner_fraction=inner_fraction,
                 time=0.0)


def evaluate_swarm(swarm: Swarm, t: float) -> Swarm:
    """Move every panel along its orbit to time ``t`` [days] (prograde about its axis)."""
    angle = swarm.angular_velocities * t
    k = swarm.orbit_axes
    v = swarm.reference_positions
    c, s = jnp.cos(angle)[:, None], jnp.sin(angle)[:, None]
    # Rodrigues; v is perpendicular to k, so the k(k.v) term vanishes.
    rotated = v * c + jnp.cross(k, v) * s + k * jnp.sum(k * v, axis=1, keepdims=True) * (1 - c)
    return swarm._replace(positions=rotated, time=t)


# -- Occultation of the host ------------------------------------------------

def _towards_observer(mesh: MeshModel):
    los = mesh.los_vector / jnp.linalg.norm(mesh.los_vector)
    return -los  # los_vector points observer -> star


def _nearest_panels(mesh: MeshModel, swarm: Swarm, n_nearest: int) -> Swarm:
    # The n_nearest panels in front of the host whose sky-plane discs come
    # closest to the host disc. Static size, so it jits; panels further down the
    # list are either behind the host or too far off the disc to matter.
    d = _towards_observer(mesh)
    along = swarm.positions @ d
    sky = swarm.positions - along[:, None] * d
    gap = jnp.linalg.norm(sky, axis=1) - swarm.radii
    score = jnp.where(along > 0, gap, jnp.inf)
    _, idx = jax.lax.top_k(-score, n_nearest)
    return swarm._replace(reference_positions=swarm.reference_positions[idx],
                          positions=swarm.positions[idx], radii=swarm.radii[idx],
                          orbit_axes=swarm.orbit_axes[idx],
                          angular_velocities=swarm.angular_velocities[idx])


def swarm_transmission(mesh: MeshModel, swarm: Swarm,
                       batch_size: int = 128,
                       n_nearest: Optional[int] = 64) -> Float[Array, "n_mesh_elements"]:
    """Fraction of each host element's projected area left uncovered by the panels.

    The sight line from each element centre towards the observer is intersected
    with every panel's plane; a panel covers the element when the hit lies
    within its radius. Edges are anti-aliased over the element's own projected
    size, so the light curve is smooth and differentiable in the panel geometry
    even when panels are smaller than an element. Overlapping panels combine as
    ``prod(1 - coverage)``.

    Args:
        n_nearest: Only the panels whose sky-plane discs lie nearest the host
            disc (and in front of it) are tested, which makes the cost
            independent of the swarm size. It must exceed the number of panels
            that can overlap the disc at once; ``None`` tests every panel.
    """
    if n_nearest is not None and n_nearest < swarm.radii.shape[0]:
        swarm = _nearest_panels(mesh, swarm, n_nearest)
    d = _towards_observer(mesh)
    centres = mesh.center + swarm.positions
    normals = swarm.normals
    radii = swarm.radii
    denom = normals @ d
    safe_denom = jnp.where(jnp.abs(denom) < 1e-9, 1e-9, denom)
    # Equal-area radius of each element's sky footprint.
    footprint = jnp.sqrt(jnp.clip(mesh.cast_areas, 0.0, None) / jnp.pi) + 1e-12
    width_scale = 1.0 / jnp.sqrt(jnp.abs(safe_denom))

    def one_element(args):
        p, s = args
        t = jnp.sum(normals * (centres - p), axis=1) / safe_denom
        hit = p + t[:, None] * d
        rho = jnp.linalg.norm(hit - centres, axis=1)
        width = s * width_scale
        cov = jnp.clip(0.5 + (radii - rho) / (2.0 * width), 0.0, 1.0)
        cov = jnp.where((t > 0) & (jnp.abs(denom) > 1e-9), cov, 0.0)
        return jnp.prod(1.0 - cov)

    return jax.lax.map(one_element, (mesh.centers, footprint), batch_size=batch_size)


def occlude_by_swarm(mesh: MeshModel, swarm: Swarm, batch_size: int = 128,
                     n_nearest: Optional[int] = 64) -> MeshModel:
    """Return ``mesh`` with the panels' shadow added to :attr:`MeshModel.occluded_areas`.

    Already-occluded area (e.g. by a binary companion) is kept, and only the
    remaining visible part is scaled by the transmission, so call it after
    binary occlusion has been resolved for this time step. ``n_nearest`` as in
    :func:`swarm_transmission`.
    """
    trans = swarm_transmission(mesh, swarm, batch_size=batch_size, n_nearest=n_nearest)
    cast = mesh.cast_areas
    occluded = jnp.nan_to_num(mesh.occluded_areas, nan=0.0)
    new_occluded = jnp.where(mesh.mus > 0, cast - (cast - occluded) * trans, occluded)
    return mesh._replace(occluded_areas=new_occluded)


# -- Thermal balance and back-warming ----------------------------------------

class SwarmTemperatures(NamedTuple):
    """Result of :func:`swarm_temperatures` (per panel)."""
    inner: Float[Array, "n_panels"]
    """Temperature of the star-facing face [K]."""
    outer: Float[Array, "n_panels"]
    """Temperature of the outward face [K]."""
    incident_flux: Float[Array, "n_panels"]
    """Bolometric flux from the host falling on the panel [erg/s/cm^2]."""


def swarm_incident_flux(swarm: Swarm, mesh: MeshModel, teff_index: int,
                        batch_size: int = 256) -> Float[Array, "n_panels"]:
    """Bolometric host flux on each panel's star-facing face [erg/s/cm^2], integrated over the host mesh."""
    return incident_flux_from_emitters(mesh.center + swarm.positions, -swarm.normals,
                                       mesh.centers, mesh_normals(mesh),
                                       mesh_physical_areas(mesh),
                                       mesh_radiosities(mesh, teff_index),
                                       batch_size=batch_size)


def swarm_temperatures(swarm: Swarm, mesh: MeshModel, teff_index: int,
                       batch_size: int = 256) -> SwarmTemperatures:
    """Radiative-equilibrium temperatures of both faces of every panel.

    Absorbed power per unit area ``(1 - albedo) F_inc`` is re-emitted as
    ``sigma T_in**4 = f (1 - albedo) F_inc`` and
    ``sigma T_out**4 = (1 - f) (1 - albedo) F_inc`` with ``f = inner_fraction``.
    Pass the *intrinsic* (unheated, unocculted) host.
    """
    f_inc = swarm_incident_flux(swarm, mesh, teff_index, batch_size)
    absorbed = (1.0 - swarm.albedo) * f_inc
    # Floored before the 1/4 power: x**0.25 has an infinite slope at 0 (an unlit
    # panel), which would otherwise give NaN gradients; _MIN_T clamps it anyway.
    floor = SIGMA_SB_CGS * _MIN_T ** 4 * 1e-4
    t_in = jnp.power(jnp.maximum(swarm.inner_fraction * absorbed, floor) / SIGMA_SB_CGS, 0.25)
    t_out = jnp.power(jnp.maximum((1.0 - swarm.inner_fraction) * absorbed, floor) / SIGMA_SB_CGS, 0.25)
    return SwarmTemperatures(inner=jnp.maximum(t_in, _MIN_T),
                             outer=jnp.maximum(t_out, _MIN_T),
                             incident_flux=f_inc)


def swarm_inner_radiosities(swarm: Swarm, temperatures: SwarmTemperatures) -> Float[Array, "n_panels"]:
    """Power leaving each panel's star-facing face per unit area: thermal + reflected [erg/s/cm^2]."""
    thermal = jnp.where(temperatures.inner > _MIN_T,
                        SIGMA_SB_CGS * jnp.power(temperatures.inner, 4), 0.0)
    return thermal + swarm.albedo * temperatures.incident_flux


def irradiate_by_swarm(mesh: MeshModel, swarm: Swarm, teff_index: int,
                       albedo: float = 0.0,
                       temperatures: Optional[SwarmTemperatures] = None,
                       batch_size: int = 256) -> MeshModel:
    """Heat the host with the panels' inward thermal emission and reflected light.

    One pass from the intrinsic host (the second-order loop host -> panels ->
    host -> panels is not iterated). Note the size of the effect: the flux
    returned is at most ~``covering_fraction`` times the host's own flux diluted
    to the panel distance, so for panels at 1 AU around the Sun the star warms
    by millikelvin. It becomes visible for panels within a few stellar radii.

    Args:
        mesh: Intrinsic host model.
        swarm: The panels at this time step.
        teff_index: Teff column of ``mesh.parameters``.
        albedo: Albedo of the host surface (see :func:`~spice.models.irradiation.apply_incident_flux`).
        temperatures: Precomputed :func:`swarm_temperatures` (computed if omitted).
    """
    if temperatures is None:
        temperatures = swarm_temperatures(swarm, mesh, teff_index, batch_size)
    return irradiate_by_emitters(mesh, mesh.center + swarm.positions, -swarm.normals,
                                 swarm.areas, swarm_inner_radiosities(swarm, temperatures),
                                 teff_index, albedo, batch_size)


# -- Light from the panels ---------------------------------------------------

def _planck(log_wavelength, temperatures):
    # B_lambda [erg/s/cm^2/Angstrom/sr] for one wavelength and many temperatures.
    wave_cm = 10.0 ** (log_wavelength - 8.0)
    x = jnp.clip(H_ERG_S * C_CM_S / (wave_cm * K_B_ERG_K * temperatures), None, 80.0)
    return 2.0 * H_ERG_S * C_CM_S ** 2 / wave_cm ** 5 / jnp.expm1(x) * 1e-8


def _circle_overlap(r1, r2, b):
    # Area of the intersection of two circles of radii r1, r2 with centres b apart.
    # Differentiable everywhere: jnp.where evaluates both branches, and the lens
    # formula has infinite derivatives (arccos at +-1, sqrt at 0) exactly where
    # the other branches take over, so it is fed safe stand-in inputs there.
    # Otherwise inf * 0 turns every gradient that passes through here into NaN.
    r1 = jnp.maximum(r1, 1e-12)
    b = jnp.maximum(b, 1e-12)
    small, big = jnp.minimum(r1, r2), jnp.maximum(r1, r2)
    disjoint = b >= r1 + r2
    inside = b <= big - small
    lens_case = ~(disjoint | inside)
    # Stand-in geometry for the non-lens cases: two unit circles 1 apart.
    r1s = jnp.where(lens_case, r1, 1.0)
    r2s = jnp.where(lens_case, r2, 1.0)
    bs = jnp.where(lens_case, b, 1.0)
    c1 = jnp.clip((bs ** 2 + r1s ** 2 - r2s ** 2) / (2 * bs * r1s), -1.0 + 1e-15, 1.0 - 1e-15)
    c2 = jnp.clip((bs ** 2 + r2s ** 2 - r1s ** 2) / (2 * bs * r2s), -1.0 + 1e-15, 1.0 - 1e-15)
    k = jnp.maximum((-bs + r1s + r2s) * (bs + r1s - r2s) * (bs - r1s + r2s) * (bs + r1s + r2s), 1e-300)
    lens = r1s ** 2 * jnp.arccos(c1) + r2s ** 2 * jnp.arccos(c2) - 0.5 * jnp.sqrt(k)
    return jnp.where(disjoint, 0.0, jnp.where(inside, jnp.pi * small ** 2, lens))


def swarm_visible_fractions(swarm: Swarm, mesh: MeshModel) -> Float[Array, "n_panels"]:
    """Fraction of each panel not hidden behind the host disc (the host is treated as a sphere of ``mesh.radius``)."""
    d = _towards_observer(mesh)
    along = swarm.positions @ d  # > 0: panel in front of the host centre
    sky = swarm.positions - along[:, None] * d
    b = jnp.linalg.norm(sky, axis=1)
    # Off zero so sqrt's infinite slope at an exactly edge-on panel cannot make NaN gradients.
    projected_r = swarm.radii * jnp.sqrt(jnp.maximum(jnp.abs(swarm.normals @ d), 1e-30))
    hidden = _circle_overlap(projected_r, mesh.radius, b) / (jnp.pi * jnp.maximum(projected_r, 1e-12) ** 2)
    return jnp.where(along < 0, 1.0 - jnp.clip(hidden, 0.0, 1.0), 1.0)


def swarm_observed_flux(log_wavelengths: Float[Array, "n_wavelengths"],
                        swarm: Swarm,
                        mesh: MeshModel,
                        teff_index: int,
                        host_flux: Optional[Float[Array, "n_wavelengths 2"]] = None,
                        distance: float = 10.0,
                        temperatures: Optional[SwarmTemperatures] = None,
                        batch_size: int = 256) -> Float[Array, "n_wavelengths 2"]:
    """Flux of the panels at the observer: thermal emission plus reflected host light.

    Thermal: each face radiates ``B_lambda(T)`` over its projected area
    ``A |cos|`` when it faces the observer (outer faces of near-side panels,
    inner faces of far-side ones). Reflected: the star-facing face of a panel at
    distance ``r`` returns ``albedo * F_host * A cos / (pi r**2)`` relative to the
    host's observed flux ``F_host`` (Lambertian, no Doppler shift, host assumed
    to look the same from the panel as from Earth). Panels behind the host disc
    are dimmed by :func:`swarm_visible_fractions`.

    Args:
        log_wavelengths: log10 wavelengths [Angstrom].
        swarm: The panels at this time step.
        mesh: Intrinsic host model (sets the panel temperatures and the LOS).
        teff_index: Teff column of ``mesh.parameters``.
        host_flux: Unocculted host flux on the same grid (e.g. from
            ``simulate_observed_flux`` at the same ``distance``), shape
            ``(n, 2)`` or ``(n,)``. Omit to leave out reflected light.
        distance: Distance to the observer [pc].
        temperatures: Precomputed :func:`swarm_temperatures` (computed if omitted).

    Returns:
        ``(n_wavelengths, 2)`` flux [erg/s/cm^2/Angstrom]; the columns follow
        ``simulate_observed_flux`` (flux, continuum).
    """
    if temperatures is None:
        temperatures = swarm_temperatures(swarm, mesh, teff_index, batch_size)
    d = _towards_observer(mesh)
    cos_out = swarm.normals @ d
    vis = swarm_visible_fractions(swarm, mesh)
    w_out = swarm.areas * jnp.clip(cos_out, 0.0, None) * vis
    w_in = swarm.areas * jnp.clip(-cos_out, 0.0, None) * vis

    def one_wavelength(lw):
        return (jnp.sum(w_out * _planck(lw, temperatures.outer))
                + jnp.sum(w_in * _planck(lw, temperatures.inner)))

    thermal = jax.lax.map(one_wavelength, jnp.asarray(log_wavelengths), batch_size=batch_size)
    thermal = thermal * _RSUN_PC_SQ / distance ** 2
    total = jnp.stack([thermal, thermal], axis=-1)
    if host_flux is not None:
        host_flux = jnp.asarray(host_flux)
        if host_flux.ndim == 1:
            host_flux = jnp.stack([host_flux, host_flux], axis=-1)
        reflect = swarm.albedo * jnp.sum(w_in / (jnp.pi * jnp.square(swarm.distances)))
        total = total + reflect * host_flux
    return total


def reflected_fraction(swarm: Swarm, mesh: MeshModel) -> Float[Array, ""]:
    """Reflected panel light as a fraction of the host's observed flux (wavelength independent)."""
    d = _towards_observer(mesh)
    w_in = swarm.areas * jnp.clip(-(swarm.normals @ d), 0.0, None) * swarm_visible_fractions(swarm, mesh)
    return swarm.albedo * jnp.sum(w_in / (jnp.pi * jnp.square(swarm.distances)))
