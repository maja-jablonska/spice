import warnings
import jax.numpy as jnp
from functools import partial
import jax
from jax.typing import ArrayLike
from typing import List, NamedTuple, Optional, Tuple, Dict, Any
import numpy as np
from collections import namedtuple
from jax import tree_util

from spice.models.model import Model
from spice.models.mesh_transform import transform, evaluate_body_orbit
from spice.models.orbit_utils import get_orbit_jax, warn_if_epoch_precision_lost
from spice.models.mesh_view import resolve_occlusion

import jaxkd as jk

# Make PHOEBE-related imports optional. When phoebe is absent we still need
# `PhoebeConfig` etc. to resolve as names — they only appear in type
# annotations / default args on PhoebeBinary, never instantiated unless
# PHOEBE_AVAILABLE is True.
try:
    from spice.models.phoebe_model import DAY_TO_S, PhoebeModel
    from spice.models.phoebe_utils import Component, PhoebeConfig
    PHOEBE_AVAILABLE = True
except Exception:
    PHOEBE_AVAILABLE = False
    PhoebeConfig = Any   # type stub
    PhoebeModel = None
    Component = None
    DAY_TO_S = 86400.0

from spice.constants import SOLAR_MASS_KG, SOLAR_RAD_CM, SOLAR_RAD_M

YEAR_TO_SECONDS = 3.154e7
DAY_TO_YEAR = 0.0027378507871321013
DEFAULT_N_NEIGHBOURS = 32
# Lower bound for the adaptive neighbour count. The heuristic below maps
# triangles onto a fixed 50x50 grid, so once a mesh has more faces than grid
# points most triangles contain no grid point, the counts collapse and the
# estimate pins to this floor (measured: k=21 at 1280 faces but k=8 at 5120).
# A starved neighbour search silently under-counts occlusion -- measured on the
# TZ For geometry, k=8 loses 2.6% of the blocked flux at 5120 faces and 3.1% at
# 20480, while k>=20 is accurate to 0.04%. See tests/test_occlusion_accuracy.py.
MIN_N_NEIGHBOURS = 24
# Upper bound on the automatic estimate (memory: the clip work is n_faces * k).
# When the target-side estimate exceeds it -- a small, finely meshed occluder in
# front of coarse faces, e.g. a transit -- the search runs from the occluder side
# instead (see _choose_occlusion_search), where k stays small. Capping the
# target-side search used to drop most occluder faces: an Rp/R = 0.1 transit
# (5120-face planet, 320-face star) came out 62% too shallow.
MAX_N_NEIGHBOURS = 256

def zero_tree(points_shape: Tuple[int, int]) -> ArrayLike:
    return jk.build_tree(jnp.zeros(points_shape))


def _raw_n_neighbours(occluded: Model, occluder: Model, safety: float = 2.0) -> float:
    """Unclipped neighbour estimate for a search from ``occluded``'s faces."""
    visible = occluder.mus > 0
    n_visible = jnp.sum(visible)
    projected_area = jnp.sum(jnp.where(
        visible, occluder.cast_areas, jnp.asarray(0.0, dtype=occluder.cast_areas.dtype)
    ))
    r_occluded = jnp.max(occluded.cast_vertex_bounding_circle_radii)
    dtype = r_occluded.dtype
    pi = jnp.asarray(jnp.pi, dtype=dtype)
    safety = jnp.asarray(safety, dtype=dtype)
    k = float(safety * pi * jnp.square(r_occluded) * n_visible / projected_area)
    return k if np.isfinite(k) else float(DEFAULT_N_NEIGHBOURS)


def _choose_occlusion_search(occluded: Model, occluder: Model) -> Tuple[int, bool]:
    """Pick the search direction with less clipping work.

    Returns ``(k, from_occluder)``. Searching from the occluded faces costs
    ``n_occluded * k_target``; from the occluder faces ``n_occluder * k_occluder``.
    Both find the same overlapping pairs, so the cheaper one is used; it is also
    the one whose ``k`` stays under :data:`MAX_N_NEIGHBOURS`.
    """
    k_target = _raw_n_neighbours(occluded, occluder)
    k_occluder = _raw_n_neighbours(occluder, occluded)
    n_occluded = occluded.faces.shape[0]
    n_occluder = occluder.faces.shape[0]
    from_occluder = (k_target > MAX_N_NEIGHBOURS
                     and n_occluder * k_occluder < n_occluded * k_target)
    k = k_occluder if from_occluder else k_target
    if k > MAX_N_NEIGHBOURS:
        warnings.warn(
            f"Occlusion needs ~{k:.0f} neighbours per face but is capped at "
            f"{MAX_N_NEIGHBOURS}; eclipses may be too shallow. Use more similar "
            "mesh resolutions for the two bodies.", RuntimeWarning, stacklevel=3)
    return int(np.clip(np.ceil(k), MIN_N_NEIGHBOURS, MAX_N_NEIGHBOURS)), bool(from_occluder)


def _estimate_n_neighbours(occluded: Model, occluder: Model,
                           safety: float = 2.0) -> int:
    """How many occluder faces to consider per occluded face.

    ``_resolve_occlusion`` asks a KD-tree for the ``k`` nearest occluder faces
    and then keeps those within the occluded face's bounding-circle radius, so
    ``k`` must be at least the number of occluder centres that can fall inside
    that radius. Undersizing it silently drops occluders: the eclipse comes out
    too shallow, and because the shortfall worsens as the mesh refines, a mesh
    convergence test *diverges*.

    The count is set by the occluder's projected number density and the occluded
    face's projected size::

        k ~ safety * pi * R_occluded^2 * (n_visible / projected_area_occluder)

    Both factors scale as 1/N and N respectively, so the estimate is invariant
    under refining both meshes together -- which is the property the previous
    grid-sampling estimator lacked. It sampled triangle overlaps on a fixed
    50x50 grid (``construct_triangle_to_gridpts``), so once the faces were
    smaller than a grid cell most of them contained no sample point and the
    count collapsed: measured 49 -> 31 -> 24 (the MIN_N_NEIGHBOURS floor) for
    1280 -> 5120 -> 20480 elements, understating occluded area by 0.26%, 0.67%
    and 0.97%. The grid could not simply be refined because
    ``construct_points_in_circles`` is O(P^2) in the number of grid points.

    Using the summed projected area rather than pi*R_star^2 keeps this valid for
    distorted and imported (PHOEBE) meshes, which have no single radius.

    ``safety`` = 2 is calibrated against a direct measurement: for the TZ For-like
    pair the raw estimate is 25.1/25.4/25.6 at the three resolutions, and the
    occluded area is converged (to 0.03%) by k = 48.
    """
    # ``cast_areas`` is the sky-plane area in R_sun^2, i.e. the same units as
    # ``cast_vertex_bounding_circle_radii``. ``areas`` must NOT be used here: it
    # is the unit-sphere area (it sums to 4*pi for any radius), so pairing it
    # with the physically-scaled radius inflates the estimate by R^2 -- 777
    # instead of 51 for the 8.28 R_sun component.
    k = _raw_n_neighbours(occluded, occluder, safety)
    return int(np.clip(np.ceil(k), MIN_N_NEIGHBOURS, MAX_N_NEIGHBOURS))


@tree_util.register_pytree_node_class
class Binary(NamedTuple):
    """Two mesh models bound on a Keplerian orbit.

    Construct with :meth:`from_bodies`, attach orbital elements with
    :func:`add_orbit`, and obtain positioned, occlusion-resolved component
    meshes with :func:`evaluate_orbit` / :func:`evaluate_orbit_at_times`.
    State is immutable; every operation returns a new instance.
    """

    body1: Model
    body2: Model

    # Orbital elements
    P: float
    ecc: float
    T: float
    i: float
    omega: float
    Omega: float
    
    mean_anomaly: float
    reference_time: float
    vgamma: float

    evaluated_times: ArrayLike

    body1_centers: ArrayLike
    body2_centers: ArrayLike
    body1_velocities: ArrayLike
    body2_velocities: ArrayLike
    
    n_neighbours1: int
    n_neighbours2: int
    # Search occlusion from the occluder's faces (see _choose_occlusion_search).
    # ``occlusion_from_occluder1`` goes with ``n_neighbours1`` (body1 occluding body2).
    occlusion_from_occluder1: bool = False
    occlusion_from_occluder2: bool = False

    @classmethod
    def from_bodies(cls, body1: Model, body2: Model, n_neighbours1: Optional[int] = None, n_neighbours2: Optional[int] = None) -> "Binary":
        """Construct a Binary object from two mesh models.

          Args:
              body1 (Model):
              body2 (Model):

          Returns:
              Binary: a binary consisting of body1 and body2
          """
          
        # ``n_neighbours1`` is used when body2 is the occluded body (see
        # _evaluate_orbit), so it is sized from body2's face size against body1's
        # face density -- and vice versa.
        # An explicit count keeps the classic (occluded-side) search.
        from_occluder1 = from_occluder2 = False
        if n_neighbours1 is None:
            n_neighbours1, from_occluder1 = _choose_occlusion_search(body2, body1)
        if n_neighbours2 is None:
            n_neighbours2, from_occluder2 = _choose_occlusion_search(body1, body2)

        return cls(body1, body2, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                   jnp.zeros_like(body1.centers), jnp.zeros_like(body2.centers),
                   jnp.zeros_like(body1.velocities), jnp.zeros_like(body2.velocities),
                   int(n_neighbours1), int(n_neighbours2),
                   bool(from_occluder1), bool(from_occluder2))

    def tree_flatten(self):
        # Neighbour counts and search directions stay Python values so a
        # traced public wrapper can still pass them to the jitted kernel.
        children = (
            self.body1, self.body2, self.P, self.ecc, self.T, self.i, self.omega,
            self.Omega, self.mean_anomaly, self.reference_time, self.vgamma,
            self.evaluated_times, self.body1_centers, self.body2_centers,
            self.body1_velocities, self.body2_velocities,
        )
        aux = (
            self.n_neighbours1, self.n_neighbours2,
            self.occlusion_from_occluder1, self.occlusion_from_occluder2,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (body1, body2, P, ecc, T, i, omega, Omega, mean_anomaly, reference_time,
         vgamma, evaluated_times, body1_centers, body2_centers,
         body1_velocities, body2_velocities) = children
        n1, n2, from1, from2 = aux
        return cls(body1, body2, P, ecc, T, i, omega, Omega, mean_anomaly,
                   reference_time, vgamma, evaluated_times, body1_centers,
                   body2_centers, body1_velocities, body2_velocities,
                   n1, n2, from1, from2)


@tree_util.register_pytree_node_class
class PhoebeBinary(namedtuple("PhoebeBinary",
                              ["body1", "body2", "P", "ecc", "T", "i", "omega", "Omega",
                               "mean_anomaly", "reference_time", "vgamma",
                               "evaluated_times", "body1_centers", "body2_centers", "body1_velocities",
                               "body2_velocities", "phoebe_config", "parameter_labels", "parameter_values"])):
    """A binary whose geometry and orbit come from a computed PHOEBE bundle.

    The counterpart of :class:`Binary` for PHOEBE: both components are
    :class:`~spice.models.phoebe_model.PhoebeModel` meshes and the orbit is
    PHOEBE's own (``body*_centers`` / ``body*_velocities`` at
    ``evaluated_times`` [days], in solar radii and km/s in the ``uvw`` frame),
    not a Keplerian orbit recomputed by SPICE. The orbital elements are stored
    in SPICE units (``P``, ``T`` and ``reference_time`` in years, angles in
    radians). Build it with :meth:`construct`; evaluate it with
    :func:`evaluate_orbit` or :func:`evaluate_orbit_at_times` at the bundle's
    computed times.
    """

    def __new__(cls, *args, **kwargs):
        if not PHOEBE_AVAILABLE:
            raise ImportError("PHOEBE is not installed. Please install it with 'pip install stellar-spice[phoebe]'")
        return super().__new__(cls, *args, **kwargs)

    body1: Model
    body2: Model

    # Orbital elements
    P: float
    ecc: float
    T: float
    i: float
    omega: float
    Omega: float
    mean_anomaly: float
    reference_time: float
    vgamma: float

    evaluated_times: ArrayLike

    body1_centers: ArrayLike
    body2_centers: ArrayLike
    body1_velocities: ArrayLike
    body2_velocities: ArrayLike
    phoebe_config: PhoebeConfig
    parameter_labels: List[str]
    parameter_values: Dict[str, float]

    @classmethod
    def construct(cls, phoebe_config: PhoebeConfig,
                  parameter_labels: List[str] = None,
                  parameter_values: Dict[str, float] = None) -> "PhoebeBinary":
        """
        Construct a PhoebeBinary object from a PhoebeConfig.

        This method initializes a PhoebeBinary object using the provided PhoebeConfig and optional parameter labels and values.
        It constructs the primary and secondary body models and retrieves various orbital elements and properties from the config.

        Args:
            phoebe_config (PhoebeConfig): The configuration object containing the parameters and settings for the binary system.
            parameter_labels (List[str], optional): A list of parameter labels to be used for the construction of the models. Defaults to None.
            parameter_values (Dict[str, float], optional): A dictionary of parameter values corresponding to the labels. Defaults to None.

        Returns:
            PhoebeBinary: A new instance of PhoebeBinary initialized with the provided configuration and parameters.
        """
        body1 = PhoebeModel.construct(phoebe_config, phoebe_config.times[0], parameter_labels, parameter_values, Component.PRIMARY)
        body2 = PhoebeModel.construct(phoebe_config, phoebe_config.times[0], parameter_labels, parameter_values, Component.SECONDARY)
        return PhoebeBinary.__new__(cls, body1=body1, body2=body2, evaluated_times=phoebe_config.times,
                                    P=phoebe_config.get_quantity('period', component='binary') * DAY_TO_YEAR,
                                    ecc=phoebe_config.get_quantity('ecc', component='binary'),
                                    T=phoebe_config.get_quantity('t0_perpass', component='binary') * DAY_TO_YEAR,
                                    i=phoebe_config.get_quantity('incl', component='binary') * 0.017453292519943295,
                                    omega=phoebe_config.get_quantity('per0', component='binary')*0.017453292519943295,
                                    Omega=phoebe_config.get_quantity('long_an', component='binary')*0.017453292519943295,
                                    mean_anomaly=phoebe_config.get_quantity('mean_anom', component='binary')*0.017453292519943295,
                                    reference_time=phoebe_config.get_quantity('t0_ref', component='binary')*DAY_TO_YEAR,
                                    vgamma=phoebe_config.b.get_parameter('vgamma').value,
                                    body1_centers=phoebe_config.get_all_orbit_centers(str(Component.PRIMARY)),
                                    body2_centers=phoebe_config.get_all_orbit_centers(str(Component.SECONDARY)),
                                    body1_velocities=phoebe_config.get_all_orbit_velocities(str(Component.PRIMARY)),
                                    body2_velocities=phoebe_config.get_all_orbit_velocities(str(Component.SECONDARY)),
                                    phoebe_config=phoebe_config,
                                    parameter_labels=parameter_labels,
                                    parameter_values=parameter_values
                                    )
        
    def tree_flatten(self):
        children = (self.body1, self.body2, self.P, self.ecc, self.T, self.i, self.omega, self.Omega,
                    self.evaluated_times, self.body1_centers, self.body2_centers, self.body1_velocities,
                    self.body2_velocities, self.phoebe_config, self.parameter_labels, self.parameter_values)
        aux_data = {}
        return children, aux_data
    
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)
        


@partial(jax.jit, static_argnums=(10,))
def _add_orbit(binary: Binary, P: float, ecc: float,
               T: float, i: float, omega: float, Omega: float, mean_anomaly: float,
               reference_time: float, vgamma: float, orbit_resolution_points: int) -> Binary:
    orbit_resolution_times = jnp.linspace(0, P, orbit_resolution_points)
    # Apply γ along the body's chosen line of sight so that mesh.los_velocities
    # picks it up with the correct sign regardless of which axis (y or z) the
    # caller picked. Both bodies share the same LOS in normal usage.
    orbit = get_orbit_jax(orbit_resolution_times, binary.body1.mass, binary.body2.mass,
                          P, ecc, T, i, omega, Omega, mean_anomaly, reference_time, vgamma,
                          los_vector=binary.body1.los_vector)
    
    new_body1_centers = (orbit[0, :, :]+orbit[2, :, :])/SOLAR_RAD_M
    new_body2_centers = (orbit[0, :, :]+orbit[4, :, :])/SOLAR_RAD_M
    
    return binary._replace(P=P, ecc=ecc, T=T, i=i, omega=omega, Omega=Omega, mean_anomaly=mean_anomaly, reference_time=reference_time,
                           vgamma=vgamma,
                           evaluated_times=orbit_resolution_times,
                           body1_centers=new_body1_centers, body2_centers=new_body2_centers,
                           body1_velocities=(orbit[1, :, :]+orbit[3, :, :]), body2_velocities=(orbit[1, :, :]+orbit[5, :, :]))


def add_orbit(binary: Binary,
              P: float,
              ecc: float,
              T: float,
              i: float,
              omega: float,
              Omega: float,
              mean_anomaly: float,
              reference_time: float,
              vgamma: float,
              orbit_resolution_points: int) -> Binary:
    """
    Add orbit information to the binary object.

    This function calculates the orbit of the binary system and updates the Binary object
    with the new orbital information.

    Args:
        binary (Binary): The binary object to update.
        P (float): Orbital period in years.
        ecc (float): Eccentricity of the orbit.
        T (float): Time of periastron passage in years.
        i (float): Inclination of the orbit in radians.
        omega (float): Argument of periastron in radians.
        Omega (float): Longitude of the ascending node in radians.
        mean_anomaly (float): Additive phase offset in radians on top of the
            periastron timing (the orbit uses ``M(t) = mean_anomaly + n*(t - T)``).
            Set either ``mean_anomaly`` or ``T``, not both: passing PHOEBE-style
            values for both (where ``mean_anom`` at the reference time already
            encodes ``T``) double-counts the periastron phase and shifts every
            orbital event.
        reference_time (float): Reference time in years.
        vgamma (float): Systemic line-of-sight velocity in **km/s** (same units as
            PHOEBE ``vgamma@binary``). Converted to SI inside ``get_orbit_jax``.
        orbit_resolution_points (int): Number of points to use for orbit resolution.

    Returns:
        Binary: Updated binary object with new orbital information.
    """
    if isinstance(binary, PhoebeBinary):
        raise ValueError("PhoebeBinary objects are read-only - the orbit information is already added.")
    else:
        warn_if_epoch_precision_lost(P, T, reference_time)
        from spice.utils.dtypes import call_with_cpu_float64
        updated = call_with_cpu_float64(
            _add_orbit, binary, P, ecc, T, i, omega, Omega, mean_anomaly,
            reference_time, vgamma, orbit_resolution_points)
        return _keep_orbit_tables_on_cpu(updated)


def _keep_orbit_tables_on_cpu(binary: Binary) -> Binary:
    """Keep float64 orbit tables on the CPU.

    Interpolation needs those tables in float64. A Metal device cannot hold
    that arithmetic, so the tables stay on the CPU even when the meshes are
    copied back to the accelerator.
    """
    from spice.utils.dtypes import cpu_device
    cpu = cpu_device()
    if cpu is None:
        return binary
    names = (
        "evaluated_times", "body1_centers", "body2_centers",
        "body1_velocities", "body2_velocities",
    )
    updates = {}
    for name in names:
        value = getattr(binary, name)
        if value is not None and hasattr(value, "dtype"):
            updates[name] = jax.device_put(value, cpu)
    return binary._replace(**updates) if updates else binary


def interpolate_orbit(binary: Binary, time: ArrayLike) -> Tuple[Model, Model]:
    """Host wrapper around :func:`_interpolate_orbit` with CPU float64 offload."""
    from spice.utils.dtypes import call_with_cpu_float64
    return call_with_cpu_float64(_interpolate_orbit, binary, time)


@jax.jit
def _interpolate_orbit(binary: Binary, time: ArrayLike) -> Tuple[Model, Model]:
    """
    Interpolate the orbit positions and velocities at a given time.
    
    This function interpolates over each spatial coordinate separately.
    """
    # Helper function: Interpolate a 2D array of shape (n_eval, dim) along the n_eval axis.
    # It returns an array of shape (dim,) representing the interpolated values.
    def interp_for_array(arr):
        # arr has shape (n_eval, dim). We want to interpolate along the first axis.
        # Transpose so that each coordinate becomes a 1D array of length n_eval.
        # Then vmap over each coordinate.
        return jnp.transpose(
            jax.vmap(lambda col: jnp.interp(time, binary.evaluated_times, col, period=binary.P))(
                arr.T
            )
        )
    
    # Interpolate the centers and velocities for each body.
    body1_center = interp_for_array(binary.body1_centers)
    body2_center = interp_for_array(binary.body2_centers)
    body1_velocity = interp_for_array(binary.body1_velocities)
    body2_velocity = interp_for_array(binary.body2_velocities)
    
    # Apply the interpolated shifts to the models.
    body1 = evaluate_body_orbit(
        transform(binary.body1, binary.body1.center + body1_center),
        body1_velocity
    )
    body2 = evaluate_body_orbit(
        transform(binary.body2, binary.body2.center + body2_center),
        body2_velocity
    )
    
    return body1, body2



@partial(jax.jit, static_argnames=("n_neighbors1", "n_neighbors2", "from_occluder1", "from_occluder2"))
def _evaluate_orbit(binary: Binary, time: ArrayLike, n_neighbors1: int, n_neighbors2: int,
                    from_occluder1: bool = False, from_occluder2: bool = False) -> Tuple[Model, Model]:
    """Evaluate the orbit at a specific time.

    Args:
        binary (Binary): Binary to evaluate
        time (ArrayLike): Time at which to evaluate the orbit

    Returns:
        Tuple[Model, Model]: Updated primary and secondary models at the specified time
    """
    body1, body2 = _interpolate_orbit(binary, time)

    # Resolve occlusion using KD-trees
    body1 = resolve_occlusion(body1, body2, n_neighbors=n_neighbors2, from_occluder=from_occluder2)
    body2 = resolve_occlusion(body2, body1, n_neighbors=n_neighbors1, from_occluder=from_occluder1)
    
    return body1, body2

@partial(jax.jit, static_argnames=("n_neighbors1", "n_neighbors2", "from_occluder1", "from_occluder2"))
def v_evaluate_orbit_stacked(binary: Binary, times: ArrayLike, n_neighbors1: int, n_neighbors2: int,
                             from_occluder1: bool = False, from_occluder2: bool = False) -> Tuple[Model, Model]:
    """Evaluate the orbit at multiple times, returning stacked-pytree models.

    Each leaf of the returned models has a leading dimension of ``len(times)``.
    This is the natural output of the underlying ``jax.vmap`` and is suitable
    for further vmapping (e.g. batching ``simulate_observed_flux`` over time).
    """
    return jax.vmap(
        lambda t: _evaluate_orbit(binary, t, n_neighbors1=n_neighbors1, n_neighbors2=n_neighbors2,
                                  from_occluder1=from_occluder1, from_occluder2=from_occluder2)
    )(times)


def v_evaluate_orbit(binary: Binary, times: ArrayLike, n_neighbors1: int, n_neighbors2: int,
                     from_occluder1: bool = False, from_occluder2: bool = False) -> Tuple[List[Model], List[Model]]:
    """Evaluate the orbit at multiple times.

    Args:
        binary (Binary): Binary to evaluate
        times (ArrayLike): Times at which to evaluate the orbit

    Returns:
        Tuple[List[Model], List[Model]]: Lists of updated primary and secondary models at the specified times,
            where each element corresponds to a model at a specific time
    """
    result_body1, result_body2 = v_evaluate_orbit_stacked(binary, times, n_neighbors1=n_neighbors1, n_neighbors2=n_neighbors2,
                                                          from_occluder1=from_occluder1, from_occluder2=from_occluder2)

    # Convert the results to lists for each component
    body1_list = jax.tree_util.tree_map(lambda x: list(x), result_body1)
    body2_list = jax.tree_util.tree_map(lambda x: list(x), result_body2)

    # Transpose the tree structure to get a list of models
    return jax.tree_util.tree_transpose(
        outer_treedef=jax.tree_util.tree_structure(binary.body1),
        inner_treedef=jax.tree_util.tree_structure([0 for _ in range(len(times))]),
        pytree_to_transpose=body1_list
    ), jax.tree_util.tree_transpose(
        outer_treedef=jax.tree_util.tree_structure(binary.body2),
        inner_treedef=jax.tree_util.tree_structure([0 for _ in range(len(times))]),
        pytree_to_transpose=body2_list
    )


def evaluate_orbit(binary: Binary, time: ArrayLike, irradiation=None) -> Tuple[Model, Model]:
    """
    Evaluates the orbit of binary components at a specific time.

    This function computes the positions and velocities of the binary components at the specified time.
    It then resolves occlusions between the components using KD-tree based spatial search.

    Args:
        binary (Binary): The binary system to evaluate. Can be a general Binary or a PhoebeBinary.
        time (ArrayLike): Scalar time in **years**, on the same clock as the orbit's ``T`` and
            ``reference_time`` (see :func:`add_orbit`).
        irradiation (IrradiationSettings, optional): Apply the reflection effect
            (:func:`~spice.models.irradiation.mutual_irradiation`) to the
            evaluated pair. The bodies are re-derived from the intrinsic models
            at every call, so the heating never compounds.

    The number of occlusion neighbours searched per triangle is taken from the
    binary itself (``n_neighbours1`` / ``n_neighbours2``, set by :meth:`Binary.from_bodies`).

    Returns:
        Tuple[Model, Model]: A tuple containing the updated models for the primary and secondary components of
            the binary at the specified time. Each model provides the positions and velocities of the
            corresponding binary component at the specified time, with occlusions resolved.

    Note:
        This is a host wrapper. It copies float64 orbit work to the CPU and
        then calls the jitted kernel :func:`_evaluate_orbit`. ``jax.jit`` of
        this wrapper is supported on CPU. On a device without float64, call
        the wrapper itself so the host offload can run.
    """
    if isinstance(binary, PhoebeBinary):
        pair = PhoebeModel.construct(binary.phoebe_config, time, binary.parameter_labels, binary.parameter_values, Component.PRIMARY), \
               PhoebeModel.construct(binary.phoebe_config, time, binary.parameter_labels, binary.parameter_values, Component.SECONDARY)
    else:
        warn_if_epoch_precision_lost(binary.P, time)
        from spice.utils.dtypes import call_with_cpu_float64
        pair = call_with_cpu_float64(
            _evaluate_orbit, binary, time,
            n_neighbors1=int(binary.n_neighbours1), n_neighbors2=int(binary.n_neighbours2),
            from_occluder1=bool(binary.occlusion_from_occluder1),
            from_occluder2=bool(binary.occlusion_from_occluder2))
    if irradiation is not None:
        from spice.models.irradiation import apply_irradiation
        from spice.utils.dtypes import call_with_cpu_float64
        pair = call_with_cpu_float64(apply_irradiation, pair[0], pair[1], irradiation)
    return pair


def evaluate_orbit_at_times(binary: Binary, times: ArrayLike, irradiation=None) -> Tuple[List[Model], List[Model]]:
    """Evaluates the orbit of binary components at multiple specific times.

    This function leverages vectorized computation to evaluate the positions and velocities of the binary components
    at an array of given times. It uses KD-tree based spatial search for occlusion detection and resolution, then iteratively evaluates
    the orbit for each time point specified in the `times` array. This is particularly useful for simulations or
    animations where the orbit needs to be computed at several discrete time points.

    Args:
        binary (Binary): The binary system to evaluate. Can be a general Binary or a PhoebeBinary.
        times (ArrayLike): 1D array of times in **years**, on the same clock as the orbit's ``T``
            and ``reference_time`` (see :func:`add_orbit`).

    The number of occlusion neighbours searched per triangle is taken from the
    binary itself (``n_neighbours1`` / ``n_neighbours2``, set by :meth:`Binary.from_bodies`).

    ``irradiation`` (:class:`~spice.models.irradiation.IrradiationSettings`,
    optional) heats every epoch with the reflection effect, as in
    :func:`evaluate_orbit`.

    Returns:
        Tuple[List[Model], List[Model]]: A tuple containing lists of evaluated models for the primary and secondary 
            components of the binary at each time point in `times`. Each model in the lists provides the positions 
            and velocities of the binary components at the corresponding time.

    Note:
        This function is optimized for performance by using JAX's vectorized map (`vmap`) and just-in-time (`jit`)
        compilation features, enabling efficient computation over arrays of times.
    """
    from spice.utils import log
    n = len(times) if hasattr(times, '__len__') else times.shape[0]
    if not isinstance(binary, PhoebeBinary):
        warn_if_epoch_precision_lost(binary.P, times)
    with log.timed(
        f"Evaluating binary orbit at {n} time steps",
        "Binary orbit evaluated in {elapsed:.1f} s",
    ):
        if isinstance(binary, PhoebeBinary):
            result = [PhoebeModel.construct(binary.phoebe_config, t, binary.parameter_labels, binary.parameter_values, Component.PRIMARY) for t in times], \
                     [PhoebeModel.construct(binary.phoebe_config, t, binary.parameter_labels, binary.parameter_values, Component.SECONDARY) for t in times]
            if irradiation is not None:
                from spice.models.irradiation import apply_irradiation
                pairs = [apply_irradiation(a, b, irradiation) for a, b in zip(*result)]
                result = [p[0] for p in pairs], [p[1] for p in pairs]
        elif irradiation is not None:
            from spice.models.irradiation import apply_irradiation_stacked
            from spice.utils.dtypes import call_with_cpu_float64
            stacked = call_with_cpu_float64(
                v_evaluate_orbit_stacked, binary, jnp.asarray(times),
                n_neighbors1=int(binary.n_neighbours1),
                n_neighbors2=int(binary.n_neighbours2),
                from_occluder1=bool(binary.occlusion_from_occluder1),
                from_occluder2=bool(binary.occlusion_from_occluder2))
            from spice.utils.dtypes import call_with_cpu_float64 as _offload
            heated = _offload(apply_irradiation_stacked, stacked[0], stacked[1], irradiation)
            n_t = len(times)
            result = tuple([jax.tree_util.tree_map(lambda x, k=k: x[k], body) for k in range(n_t)]
                           for body in heated)
        else:
            from spice.utils.dtypes import call_with_cpu_float64
            result = call_with_cpu_float64(
                v_evaluate_orbit, binary, times,
                n_neighbors1=int(binary.n_neighbours1), n_neighbors2=int(binary.n_neighbours2),
                from_occluder1=bool(binary.occlusion_from_occluder1),
                from_occluder2=bool(binary.occlusion_from_occluder2))
    return result


def evaluate_orbit_at_times_stacked(binary: Binary, times: ArrayLike, irradiation=None) -> Tuple[Model, Model]:
    """Evaluate the orbit at multiple times, returning stacked-pytree models.

    Same as :func:`evaluate_orbit_at_times` but returns a pair of ``Model``
    pytrees whose leaves carry a leading time axis of length ``len(times)``,
    instead of Python lists. This preserves the device-side stacked layout
    produced by ``jax.vmap`` so downstream code can vmap over the time axis
    (e.g. ``jax.vmap(simulate_observed_flux, in_axes=(None, 0, ...))``)
    without re-staging the result through host-side Python lists.

    Not supported for :class:`PhoebeBinary` (PHOEBE meshes are constructed
    per-time and don't share a uniform stacked layout).

    ``irradiation`` (:class:`~spice.models.irradiation.IrradiationSettings`,
    optional) heats every epoch with the reflection effect, one epoch at a
    time (``lax.map``) so memory stays that of a single epoch.
    """
    if isinstance(binary, PhoebeBinary):
        raise NotImplementedError(
            "evaluate_orbit_at_times_stacked is not supported for PhoebeBinary; "
            "use evaluate_orbit_at_times instead."
        )

    from spice.utils import log
    n = len(times) if hasattr(times, '__len__') else times.shape[0]
    with log.timed(
        f"Evaluating binary orbit at {n} time steps (stacked)",
        "Binary orbit evaluated in {elapsed:.1f} s",
    ):
        from spice.utils.dtypes import call_with_cpu_float64
        stacked = call_with_cpu_float64(
            v_evaluate_orbit_stacked, binary, times,
            n_neighbors1=int(binary.n_neighbours1),
            n_neighbors2=int(binary.n_neighbours2),
            from_occluder1=bool(binary.occlusion_from_occluder1),
            from_occluder2=bool(binary.occlusion_from_occluder2),
        )
    if irradiation is not None:
        from spice.models.irradiation import apply_irradiation_stacked
        from spice.utils.dtypes import call_with_cpu_float64
        stacked = call_with_cpu_float64(
            apply_irradiation_stacked, stacked[0], stacked[1], irradiation)
    return stacked
