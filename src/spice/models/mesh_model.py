from __future__ import annotations

from jax.typing import ArrayLike
import jax.numpy as jnp
import jax

from typing import List, Optional, Union, TYPE_CHECKING
from collections import namedtuple
import warnings
import functools
import math
import numpy as np

from .mesh_generation import icosphere
from .model import Model
from .utils import calculate_axis_radii, cast_to_los, cast_to_normal_plane, cast_normalized_to_los
from spice.geometry.utils import get_cast_areas

if TYPE_CHECKING:
    from jaxtyping import Array, Float

LOG_G_NAMES: List[str] = ['logg', 'loggs', 'log_g', 'log_gs', 'log g', 'log gs',
                          'surface gravity', 'surface gravities', 'surface_gravity', 'surface_gravities']

import logging

logger = logging.getLogger(__name__)


from spice.utils.dtypes import float_dtype as _float_dtype


def _default_los_vector():
    # Points observer -> star; [0, 0, -1] is the standard astronomical
    # convention used by the native binary-orbit utilities.
    return jnp.array([0., 0., -1.], dtype=_float_dtype())


def _default_rotation_axis():
    # Kept in the sky plane of the default LOS so that a rotating star is
    # viewed equator-on by default (maximal Doppler signal, not pole-on).
    return jnp.array([0., 1., 0.], dtype=_float_dtype())


def _no_rotation_matrix():
    return jnp.zeros((3, 3), dtype=_float_dtype())

DEFAULT_MAX_PULSATION_MODE_PARAMETER = 5
DEFAULT_FOURIER_ORDER = 5


def create_harmonics_params(n: int):
    x, y = jnp.meshgrid(jnp.arange(0, n, dtype=_float_dtype()), jnp.arange(0, n, dtype=_float_dtype()))
    return jnp.vstack([x.ravel(), y.ravel()]).T


def calculate_log_gs(mass: float, d_centers: ArrayLike, rot_velocities: ArrayLike = 0.0):
    """Per-element log10 surface gravity in cgs (cm/s^2).

    Args:
        mass: Stellar mass in solar masses.
        d_centers: Element centers relative to the stellar center, in solar radii.
        rot_velocities: Element rotation speeds in km/s; the centrifugal term
            reduces the effective gravity.

    Returns:
        log10(g) per mesh element, with g in cm/s^2.
    """
    return _log_g_from_squared_speeds(mass, d_centers, jnp.square(jnp.asarray(rot_velocities)))


def _g_from_squared_speeds(mass, d_centers, squared_speeds):
    # Use squared speeds directly so gradients remain finite at zero rotation.
    # g in m/s^2 (d_centers in solar radii, mass in solar masses; 274.20011... = GM_sun/R_sun^2)
    r = jnp.linalg.norm(d_centers, axis=1)
    return (274.20011165737316 * mass / jnp.power(r, 2)) - squared_speeds * 1e6 / (695700000.0 * r)


def _log_g_from_squared_speeds(mass, d_centers, squared_speeds):
    # Return log10(g) in cgs (cm/s^2), the standard astronomical convention.
    return jnp.log10(_g_from_squared_speeds(mass, d_centers, squared_speeds) * 100.0)


def _with_pulsation_acceleration(mesh, d_centers, g_mks):
    """Effective gravity [m/s^2] including the pulsational acceleration.

    In the frame moving with a surface element, hydrostatic balance holds
    against ``g - a`` (``a`` the element's acceleration), so the effective
    gravity along the radius is ``g + r_hat . a``. For a mode
    ``xi_r = eps R cos(omega t)`` this gives the standard
    ``dg/g = -(2 + sigma^2) xi_r / R`` (``sigma^2 = omega^2 R^3 / GM``) instead of
    the purely geometric ``-2 xi_r / R``.
    """
    acc = getattr(mesh, "pulsation_accelerations", None)
    if acc is None:
        return g_mks
    r_hat = d_centers / jnp.linalg.norm(d_centers, axis=1, keepdims=True)
    return g_mks + jnp.sum(acc * r_hat, axis=1)


def _mesh_volume(vertices: Float[Array, "n_vertices 3"],
                 faces: Float[Array, "n_faces 3"]) -> Float[Array, ""]:
    triangles = vertices[faces.astype(jnp.int32)]
    signed_tetrahedra_volumes = jnp.einsum(
        "ij,ij->i",
        triangles[:, 0, :],
        jnp.cross(triangles[:, 1, :], triangles[:, 2, :])
    ) / 6.0
    return jnp.abs(jnp.sum(signed_tetrahedra_volumes))


MeshModelNamedTuple = namedtuple("MeshModel",
                                 ["center", "radius", "mass",
                                  "d_vertices", "faces", "d_centers",
                                  "base_areas", "parameters", "log_g_index", "rotation_velocities",
                                  "vertices_pulsation_offsets", "center_pulsation_offsets", "area_pulsation_offsets",
                                  "pulsation_velocities",
                                  "rotation_axis", "rotation_matrix", "rotation_matrix_prim",
                                  "axis_radii", "rotation_velocity", "orbital_velocity",
                                  "occluded_areas", "los_vector",
                                  "max_pulsation_mode", "max_fourier_order", "spherical_harmonics_parameters",
                                  "pulsation_periods", "fourier_series_parameters",
                                  "pulsation_axes", "pulsation_angles", "override_log_g",
                                  "pulsation_travelling",
                                  "roche_parameters", "body_frame", "roche_shape",
                                  "area_correction", "base_teff",
                                  "pulsation_teff_coupling", "pulsation_teff_series",
                                  "pulsation_teff_index", "teff_pulsation_factor",
                                  "pulsation_accelerations"],
                                 defaults=(False, None, None, None, None, 1.0, None,
                                           None, None, None, None, None))


class MeshModel(Model, MeshModelNamedTuple):
    """A triangulated stellar surface registered as a JAX pytree.

    ``MeshModel`` is a :func:`~collections.namedtuple` holding the mesh
    geometry (vertices, faces, face centroids), per-element physical parameters,
    and the rotation/pulsation/orbit state. Because it is an immutable pytree,
    state is updated functionally via ``_replace`` and the helpers in
    :mod:`spice.models.mesh_transform` — never mutate it in place.

    The stored fields are *reference-frame* quantities (prefixed ``d_`` for
    "delta", i.e. relative to :attr:`center`); the absolute, observer-facing
    quantities are exposed through the computed properties below. Positions are
    expressed in solar radii and velocities in km/s.

    Note the two area arrays follow **different** unit conventions:
    :attr:`areas` / :attr:`base_areas` are unit-sphere normalised (sum ~4*pi for
    any radius), while :attr:`cast_areas` / :attr:`visible_cast_areas` are
    physical R_sun^2. See the "Mesh area conventions" section of the README.
    """

    # Stellar properties
    center: Float[Array, "3"]

    # Solar radii
    radius: float
    # Solar masses
    mass: float

    # Mesh properties
    # vertices and centers in the reference frame of centered on the center vector
    # Radius
    d_vertices: Float[Array, "n_vertices 3"]
    faces: Float[Array, "n_faces 3"]
    d_centers: Float[Array, "n_mesh_elements 3"]
    # Sphere area
    base_areas: Float[Array, "n_mesh_elements"]

    parameters: Float[Array, "n_mesh_elements n_parameters"]
    log_g_index: Optional[int]
    override_log_g: bool

    # Motion properties per-triangle
    # km/s
    rotation_velocities: Float[Array, "n_mesh_elements 3"]

    # Pulsations
    # km/s
    vertices_pulsation_offsets: Float[Array, "n_vertices 3"]
    # km/s
    center_pulsation_offsets: Float[Array, "n_mesh_elements 3"]
    # Sphere area
    area_pulsation_offsets: Float[Array, "n_mesh_elements"]

    # Per center
    # km/s
    pulsation_velocities: Float[Array, "n_mesh_elements 3"]

    # Rotation
    rotation_axis: Float[Array, "3"]
    rotation_matrix: Float[Array, "3 3"]
    rotation_matrix_prim: Float[Array, "3 3"]
    axis_radii: Float[Array, "n_mesh_elements"]
    # km/s
    rotation_velocity: float

    # km/s
    orbital_velocity: float

    # Occlusions
    occluded_areas: Float[Array, "n_mesh_elements"]

    # Mesh LOS properties
    los_vector: Float[Array, "3"]
    # Pulsation properties
    max_pulsation_mode: int
    max_fourier_order: int

    spherical_harmonics_parameters: Float[Array, "n_puls_orders 2"]
    pulsation_periods: Float[Array, "n_puls_orders"]
    # Shape: (n_puls_orders, 3, n_fourier_orders, 2)
    # The 3 components are [radial, spheroidal, toroidal] vector spherical harmonic amplitudes
    fourier_series_parameters: Float[Array, "n_puls_orders 3 n_fourier_orders 2"]

    pulsation_axes: Float[Array, "n_puls_orders 3"]
    pulsation_angles: Float[Array, "n_puls_orders 1"]
    # Per mode: 0 standing, -1 prograde, +1 retrograde (sense of azimuthal motion
    # about rotation_axis; SPICE stars spin clockwise about it). None = all standing.
    pulsation_travelling: Optional[Float[Array, "n_puls_orders"]]

    # Tidally distorted (Roche) bodies only; None for spherical meshes.
    # roche_parameters = [q, F, a, omega_rot, potential, d, beta, teff_index]
    # (d = current separation / a); body_frame maps the Roche frame (x to the
    # companion, z along the orbital angular momentum) to the world frame;
    # roche_shape is the eccentric-orbit shape table (a dict), or None.
    # See spice.models.roche.
    roche_parameters: Optional[Float[Array, "8"]]
    body_frame: Optional[Float[Array, "3 3"]]
    roche_shape: Optional[dict]

    # Ratio of the true surface area to the faceted mesh's (1.0 = no correction);
    # set by correct_area_excess and applied to areas and visible_cast_areas.
    area_correction: float

    # Gravity-darkened (Roche) bodies only: Teff of each element before gravity
    # darkening. The Teff column is derived from it whenever the geometry
    # changes; None when there is no darkening to apply (override_teff, or no
    # Teff column). See spice.models.roche.
    base_teff: Optional[Float[Array, "n_mesh_elements"]]

    # Pulsation-induced Teff changes (None until a mode is given a Teff law; see
    # add_pulsation(teff=...) and evaluate_pulsations(teff_law=...)).
    # pulsation_teff_coupling[k] = [f_T, psi_T]: dT/T = f_T * xi_r / R, lagged by psi_T;
    # pulsation_teff_series[k] = free Fourier series of dT/T, [amplitude, phase] pairs;
    # pulsation_teff_index is the Teff column; teff_pulsation_factor = 1 + dT/T per
    # element, as currently applied to that column (divided out before the next one).
    pulsation_teff_coupling: Optional[Float[Array, "n_puls_orders 2"]]
    pulsation_teff_series: Optional[Float[Array, "n_puls_orders n_fourier_orders 2"]]
    pulsation_teff_index: Optional[int]
    teff_pulsation_factor: Optional[Float[Array, "n_mesh_elements"]]
    # Pulsational acceleration of each element [m/s^2] at the last evaluate_pulsations
    # (None when not pulsating); its radial part enters the effective gravity.
    pulsation_accelerations: Optional[Float[Array, "n_mesh_elements 3"]]

    @property
    def areas(self) -> Float[Array, "n_mesh_elements"]:
        """Surface areas divided by the reference stellar radius squared.

        An undeformed sphere sums to approximately 4*pi; pulsations change this
        sum. Unlike :attr:`cast_areas`, these need the reference radius squared
        when converting to physical area (see "Mesh area conventions" in README).
        Includes :attr:`area_correction` (see :func:`correct_area_excess`).
        """
        return (self.base_areas + self.area_pulsation_offsets) * jnp.expand_dims(self.area_correction, -1)

    @property
    def log_gs(self) -> Float[Array, "n_mesh_elements"]:
        """log10 effective surface gravity per element in cgs.

        Newtonian gravity at the (displaced) element, reduced by the centrifugal
        term of rotation and corrected by the pulsational acceleration (see
        :func:`_with_pulsation_acceleration`).
        """
        d_centers = self.centers - self.center
        g = _g_from_squared_speeds(self.mass, d_centers, jnp.sum(jnp.square(self.rotation_velocities), axis=1))
        return jnp.log10(_with_pulsation_acceleration(self, d_centers, g) * 100.0)

    @property
    def vertices(self) -> Float[Array, "n_vertices 3"]:
        """Absolute vertex positions (reference vertices + center + pulsation offsets) [R_sun]."""
        if len(self.d_vertices.shape) == 2:
            return self.d_vertices + self.center + self.vertices_pulsation_offsets
        else:
            return self.d_vertices + self.center.reshape(
                (self.d_vertices.shape[0], *([1] * (len(self.d_vertices.shape) - 2)), self.d_vertices.shape[-1]))

    @property
    def mesh_elements(self) -> Float[Array, "n_faces 3 3"]:
        """Per-face vertex coordinates, shape ``(n_faces, 3 vertices, 3 coords)`` [R_sun]."""
        return self.vertices[self.faces.astype(int)]

    @property
    def centers(self) -> Float[Array, "n_mesh_elements 3"]:
        """Absolute face sample positions (reference centers + center + pulsation offsets) [R_sun]."""
        if len(self.d_centers.shape) == 2:
            return self.d_centers + self.center + self.center_pulsation_offsets
        else:
            return self.d_centers + self.center.reshape((self.d_centers.shape[0],
                                                         *([1] * (len(self.d_centers.shape) - 2)),
                                                         self.d_centers.shape[-1])) + self.center_pulsation_offsets

    @property
    def velocities(self) -> Float[Array, "n_mesh_elements 3"]:
        """Total per-element velocity (rotation + orbital + pulsation), in km/s."""
        return self.rotation_velocities + self.orbital_velocity + self.pulsation_velocities

    @property
    def mus(self) -> Float[Array, "n_mesh_elements"]:
        """Cosine of the angle between each element's outward normal and the line of sight."""
        return cast_normalized_to_los(self.d_centers, self.los_vector)

    @property
    def los_velocities(self) -> Float[Array, "n_mesh_elements"]:
        """Line-of-sight velocity per element [km/s]; approaching (blueshifted) is negative."""
        # Sign convention: approaching (blueshifted) LOS velocity is negative.
        return -cast_to_los(self.velocities, self.los_vector)

    @property
    def los_z(self) -> Float[Array, "n_mesh_elements"]:
        """Line-of-sight coordinate of each centroid [R_sun], ``-dot(center, los_vector)``.

        ``los_vector`` points from the observer to the star, so a larger value is
        *closer to the observer* (this is how occlusion decides which body is in front).
        """
        return cast_to_los(self.centers, self.los_vector)

    @property
    def radii(self) -> Float[Array, "n_mesh_elements"]:
        """Distance of each centroid from the model center, including pulsation [R_sun]."""
        return jnp.linalg.norm(self.d_centers+self.center_pulsation_offsets, axis=1)

    @property
    def cast_vertices(self) -> Float[Array, "n_vertices 2"]:
        """Vertices projected onto the 2D plane normal to the line of sight [R_sun]."""
        return cast_to_normal_plane(self.vertices, self.los_vector)

    @property
    def cast_centers(self) -> Float[Array, "n_mesh_elements 2"]:
        """Face centroids projected onto the 2D plane normal to the line of sight [R_sun]."""
        return cast_to_normal_plane(self.centers, self.los_vector)

    @property
    def cast_vertex_bounding_circle_radii(self) -> Float[Array, "n_mesh_elements"]:
        """Radius of the smallest circle around each projected element, used for occlusion search [R_sun]."""
        mesh_centers = self.cast_centers
        mesh_vertices = self.cast_vertices[self.faces.astype(int)]
        return jnp.max(jnp.linalg.norm(mesh_vertices - mesh_centers[:, None, :], axis=2), axis=1)

    @property
    def cast_areas(self) -> Float[Array, "n_mesh_elements"]:
        """Projected (sky-plane) physical area of each element [R_sun^2]."""
        return get_cast_areas(self.cast_vertices[self.faces.astype(int)])

    @property
    def visible_cast_areas(self) -> Float[Array, "n_mesh_elements"]:
        """Cast area minus occluded area for front-facing elements (mu > 0), else 0 [R_sun^2].

        Includes :attr:`area_correction` (see :func:`correct_area_excess`);
        :attr:`cast_areas` and ``occluded_areas`` are the raw facet geometry.
        """
        return jnp.expand_dims(self.area_correction, -1) * jnp.where(
            self.mus > 0, self.cast_areas - jnp.nan_to_num(self.occluded_areas, 0.), 0.)


@functools.lru_cache(maxsize=None)
def _icosphere_area_correction(n_faces: int) -> float:
    """True / faceted surface area of the volume-matched unit icosphere."""
    vertices, faces, areas, _ = icosphere(n_faces)
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    volume = abs(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c)))) / 6.0
    area = 0.5 * np.sum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    area *= ((4.0 / 3.0) * np.pi / volume) ** (2.0 / 3.0)   # volume-matched, as built
    return float(4.0 * np.pi / area)


def correct_area_excess(mesh: MeshModel) -> MeshModel:
    """Remove the flux bias of a faceted mesh.

    Meshes are scaled to the volume of the surface they represent, so the
    polyhedron has slightly more surface area than the star, and since the mean
    projected area of a convex body is a quarter of its surface area, every flux
    comes out too bright by the same factor: 4.0e-3 at 320 faces, 9.9e-4 at 1280,
    2.5e-4 at 5120, 6.2e-5 at 20480. This sets :attr:`MeshModel.area_correction`
    to the ratio of true to faceted area, which scales :attr:`MeshModel.areas` and
    :attr:`MeshModel.visible_cast_areas` (and so fluxes, spectra and luminosities)
    while the geometry stays volume-matched.

    The factor depends only on the subdivision level, so it is taken from the
    icosphere with the same number of faces. It is exact for spheres and matches
    the area excess of a tidally distorted :class:`~spice.models.RocheModel` to
    0.5% of the excess (2e-5 of the flux at 320 faces). Apply it to the meshes as
    constructed, before building a binary; it carries through rotation,
    pulsation and orbits.

    Args:
        mesh: an icosphere-based mesh (``IcosphereModel`` or ``RocheModel``).

    Returns:
        The mesh with ``area_correction`` set.

    Raises:
        ValueError: if the face count is not an icosphere level (``20 * 4**L``).
    """
    n_faces = int(mesh.faces.shape[0])
    level = round(math.log(n_faces / 20, 4)) if n_faces >= 20 else -1
    if level < 0 or 20 * 4 ** level != n_faces:
        raise ValueError(f"correct_area_excess needs an icosphere-based mesh (20 * 4**L faces); "
                         f"this one has {n_faces}.")
    return mesh._replace(area_correction=_icosphere_area_correction(n_faces))


class IcosphereModel(MeshModel):
    """Icosphere-meshed stellar model — build with :meth:`IcosphereModel.construct`."""
    @classmethod
    def construct(cls, n_vertices: int,
                  radius: float,
                  mass: float,
                  parameters: Union[float, Float[Array, "n_mesh_elements n_parameters"]],
                  parameter_names: List[str],
                  max_pulsation_mode: int = DEFAULT_MAX_PULSATION_MODE_PARAMETER,
                  max_fourier_order: int = DEFAULT_FOURIER_ORDER,
                  override_log_g: bool = False,
                  log_g_index: Optional[int] = None) -> "IcosphereModel":
        """
        Constructs an IcosphereModel with specified stellar and mesh properties.

        This method generates an icosphere mesh and initializes the model with given parameters, including
        stellar properties (mass, radius, absolute luminosity) and mesh properties (vertices, faces, areas,
        centers). It also handles the calculation of surface gravity (log g) values if required.

        Args:
            n_vertices (int): Mesh resolution request. Despite the name this is a target number
                of triangular *faces* (surface elements): it is rounded up to the next icosphere
                subdivision level, ``20 * 4**s >= n_vertices`` faces with ``10 * 4**s + 2``
                vertices. E.g. ``n_vertices=1000`` gives 1280 faces and 642 vertices.
            radius (float): Radius in solar radii.
            mass (float): Mass in solar masses.
            parameters (Union[float, Float[Array, "n_mesh_elements n_parameters"]]):
                Scalar for one parameter, a list or 1-D array shared by all faces,
                or a 2-D array with one row per face. Converted to the active
                JAX floating-point dtype.
            parameter_names (List[str]): Names of the parameters, used for identifying log g parameter.
            max_pulsation_mode (int, optional): Maximum pulsation mode for the model. Defaults to a predefined value.
            max_fourier_order (int, optional): Maximum order of Fourier series for pulsation calculation. Defaults to a predefined value.
            override_log_g (bool, optional): If False (the default), SPICE computes log g per element from the model's
                mass and per-element radius, overwriting any log g value passed in parameters. Set to True to keep
                explicitly passed log g values as-is; a warning is issued. This choice is retained across
                rotation and pulsation updates: computed values are refreshed, overrides are preserved.
                Defaults to False.
            log_g_index (Optional[int], optional): Index of the log g parameter in the parameters array. Only needed
                when no name in parameter_names matches one of the recognized log g names (see LOG_G_NAMES).

        Returns:
            IcosphereModel: An instance of IcosphereModel initialized with the specified properties.
        """

        from spice.utils import log
        with log.timed(
            f"Constructing IcosphereModel (resolution request {n_vertices} faces)",
            "IcosphereModel constructed in {elapsed:.1f} s",
        ):
            vertices, faces, areas, centers = icosphere(n_vertices)
            # Cached meshes may have been created in float32. Normalize their
            # arrays to the active JAX precision so derived operations agree
            # on dtype regardless of how the cache was written.
            vertices = jnp.asarray(vertices, dtype=_float_dtype())
            areas = jnp.asarray(areas, dtype=_float_dtype())
            centers = jnp.asarray(centers, dtype=_float_dtype())
            vertices = vertices * radius
            centers = centers * radius

            mesh_volume = _mesh_volume(vertices, faces)
            target_sphere_volume = (4.0 / 3.0) * jnp.pi * jnp.power(radius, 3)
            volume_scale = jnp.where(
                mesh_volume > 0,
                jnp.power(target_sphere_volume / mesh_volume, 1.0 / 3.0),
                1.0
            )
            vertices = vertices * volume_scale
            centers = centers * volume_scale
            areas = areas * jnp.power(volume_scale, 2)
            # Face centroids sit slightly inside the mesh; project them back to the
            # requested stellar radius so center-based physics uses the model radius.
            center_norms = jnp.linalg.norm(centers, axis=1, keepdims=True)
            centers = centers * jnp.where(center_norms > 0.0, radius / center_norms, 1.0)

            parameters = jnp.atleast_1d(jnp.asarray(parameters, dtype=_float_dtype()))
            if len(parameters.shape) == 1:
                parameters = jnp.repeat(parameters[jnp.newaxis, :], repeats=areas.shape[0], axis=0)
            log_g_name_indices = [i for i, pn in enumerate(parameter_names) if pn in LOG_G_NAMES]
            if log_g_index is None and log_g_name_indices:
                log_g_index = log_g_name_indices[0]
            if override_log_g:
                if log_g_index is not None:
                    warnings.warn(
                        "override_log_g is True: using the log g values passed in parameters as-is "
                        "instead of computing them from the model's mass and per-element radius.")
                else:
                    warnings.warn(
                        f"override_log_g is True, but parameter_names {parameter_names} includes none of "
                        f"[{', '.join(LOG_G_NAMES)}] and log_g_index was not passed, so there are no "
                        "log g values to override.")
            elif log_g_index is not None:
                parameters = parameters.at[:, log_g_index].set(calculate_log_gs(mass, centers))

            harmonics_params = create_harmonics_params(max_pulsation_mode)

            if len(parameter_names) != parameters.shape[1]:
                raise ValueError("parameter_names must have the same length as the number of parameters.")

            model = MeshModel.__new__(cls,
                                     0.,
                                     radius,
                                     mass,
                                     d_vertices=vertices,
                                     faces=faces,
                                     d_centers=centers,
                                     base_areas=areas,
                                     parameters=parameters,
                                     log_g_index=log_g_index,
                                     override_log_g=override_log_g,
                                     rotation_velocities=jnp.zeros_like(centers, dtype=_float_dtype()),
                                     vertices_pulsation_offsets=jnp.zeros_like(vertices, dtype=_float_dtype()),
                                     center_pulsation_offsets=jnp.zeros_like(centers, dtype=_float_dtype()),
                                     area_pulsation_offsets=jnp.zeros_like(areas, dtype=_float_dtype()),
                                     pulsation_velocities=jnp.zeros_like(centers, dtype=_float_dtype()),
                                     rotation_axis=_default_rotation_axis(),
                                     rotation_matrix=_no_rotation_matrix(),
                                     rotation_matrix_prim=_no_rotation_matrix(),
                                     axis_radii=calculate_axis_radii(centers, _default_rotation_axis()),
                                     rotation_velocity=0.,
                                     orbital_velocity=0.,
                                     occluded_areas=jnp.zeros_like(areas, dtype=_float_dtype()),
                                     los_vector=_default_los_vector(),
                                     max_pulsation_mode=max_pulsation_mode,
                                     max_fourier_order=max_fourier_order,
                                     spherical_harmonics_parameters=harmonics_params,
                                     pulsation_periods=jnp.nan * jnp.ones(harmonics_params.shape[0], dtype=_float_dtype()),
                                     # Shape: (n_puls_orders, 3, max_fourier_order, 2)
                                     # 3 components: [radial, spheroidal, toroidal] VSH amplitudes
                                     fourier_series_parameters=jnp.nan * jnp.ones(
                                         (harmonics_params.shape[0], 3, max_fourier_order, 2), dtype=_float_dtype()),
                                     pulsation_axes=_default_rotation_axis().reshape((1, 3)).repeat(harmonics_params.shape[0], axis=0),
                                     pulsation_angles=jnp.zeros((harmonics_params.shape[0], 1), dtype=_float_dtype()),
                                     pulsation_travelling=jnp.zeros(harmonics_params.shape[0], dtype=_float_dtype()))
        return model
