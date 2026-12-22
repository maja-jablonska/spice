from functools import partial
from importlib import import_module
from typing import Any, Callable, List, NamedTuple, Optional, Union
import warnings

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np

from .mesh_generation import face_center
from .mesh_model import MeshModel, _default_rotation_axis
from .roche import edits_base_teff, is_roche, _darken, _teff_mask
from spice.constants import G_SI, SOLAR_MASS_KG, SOLAR_RAD_M
try:
    from spice.models.phoebe_model import PhoebeModel
except Exception:
    class PhoebeModel:
        """Placeholder when PHOEBE is not installed or broken."""
        pass
from .utils import (ModelList, rotation_matrix, rotation_matrix_prim,
                    evaluate_rotation_matrix,
                    calculate_axis_radii,
                    evaluate_many_fouriers_for_value,
                    evaluate_many_fouriers_prim_for_value,
                    spherical_harmonic_with_tilt,
                    spherical_harmonic_gradient_with_tilt,
                    spherical_harmonic_toroidal_with_tilt,
                    vector_spherical_harmonic_bases_complex,
                    MAX_SPHERICAL_HARMONIC_DEGREE)

from jaxtyping import Array, Float

_PHOEBE_MODEL_CLASS = None
_PHOEBE_MODEL_RESOLVED = False


def _is_arraylike(x):
    return hasattr(x, '__array__') or hasattr(x, '__array_interface__')


def _get_phoebe_model_class():
    """Lazily resolve PhoebeModel class from optional PHOEBE integration."""
    global _PHOEBE_MODEL_CLASS, _PHOEBE_MODEL_RESOLVED

    if not _PHOEBE_MODEL_RESOLVED:
        try:
            module = import_module(".phoebe_model", "spice.models")
            _PHOEBE_MODEL_CLASS = module.PhoebeModel
        except ImportError:
            _PHOEBE_MODEL_CLASS = None
        _PHOEBE_MODEL_RESOLVED = True

    return _PHOEBE_MODEL_CLASS


def _is_phoebe_model(mesh: MeshModel) -> bool:
    # Fast path: avoid importing optional PHOEBE integration for non-PHOEBE meshes.
    if type(mesh).__name__ != "PhoebeModel":
        return False

    phoebe_model_class = _get_phoebe_model_class()
    return phoebe_model_class is not None and isinstance(mesh, phoebe_model_class)


def _is_roche(mesh) -> bool:
    return getattr(mesh, "roche_parameters", None) is not None


@jax.jit
def _transform(mesh: MeshModel, vector: ArrayLike) -> MeshModel:
    return mesh._replace(center=vector)


def transform(mesh: MeshModel, vector: Float[Array, "3"]) -> MeshModel:
    """
        Transform the position of a mesh model based on a given vector.

        This function applies a transformation to the mesh model's position by updating its center
        with the provided vector. It checks if the mesh model is an instance of PhoebeModel and raises
        an error if so, as PHOEBE models are considered read-only within SPICE.

        Args:
            mesh (MeshModel): The mesh model to be transformed.
            vector (ArrayLike): The vector by which the mesh's position is to be updated.

        Returns:
            MeshModel: The transformed mesh model with its position updated.

        Raises:
            ValueError: If the mesh model is an instance of PhoebeModel, indicating that it is read-only.
        """
    if _is_phoebe_model(mesh):
        raise ValueError(
            "PHOEBE models are read-only in SPICE - the position is already evaluated in the PHOEBE model.")
    return _transform(mesh, jnp.asarray(vector, dtype=mesh.d_centers.dtype))


@jax.jit
def _update_parameter(mesh: MeshModel, parameter_index: int, parameter_values: Float[Array, "n_mesh_elements n_parameters"]) -> MeshModel:
    return mesh._replace(parameters=mesh.parameters.at[:, parameter_index].set(parameter_values))


@edits_base_teff
def update_parameter(mesh: MeshModel, parameter: Union[str, int, ArrayLike], parameter_values: Float[Array, "n_mesh_elements n_parameters"], parameter_names: List[str] = None) -> MeshModel:
    """
    Update a specific parameter or set of parameters in the mesh model.

    On a gravity-darkened :class:`~spice.models.roche.RocheModel` a Teff edit acts on the
    intrinsic ``base_teff`` and the Teff column is darkened again (see "Effective
    temperature" in the binaries docs); with ``override_teff=True`` it sets the column.

    This function allows updating one or multiple parameters of the mesh model. It can handle
    parameter specification by name (string), index (integer), or an array-like of indices.

    Args:
        mesh (MeshModel): The mesh model to be updated.
        parameter (Union[str, int, ArrayLike]): The parameter(s) to update. Can be:
            - A string representing the parameter name.
            - An integer representing the parameter index.
            - An array-like of integers representing multiple parameter indices.
        parameter_values (Float[Array, "n_mesh_elements n_parameters"]): The new value(s) for the specified parameter(s).
            Should match the shape of the parameter specification.
        parameter_names (List[str]): A list of parameter names used for the model while constructing the mesh.

    Returns:
        MeshModel: The updated mesh model with the new parameter value(s).

    Raises:
        ValueError: If the specified parameter name is not found in the mesh model's parameter list.

    Note:
        If the mesh is an instance of PhoebeModel, this function will raise a ValueError as PHOEBE models
        are considered read-only in SPICE.
    """
    if _is_phoebe_model(mesh):
        raise ValueError(
            "PHOEBE models are read-only in SPICE - parameters cannot be updated.")

    if isinstance(parameter, str):
        if parameter_names is None:
            raise ValueError(
                "A list of parameters used for the model while constructing the mesh must be provided to update parameters by name.")
        if parameter not in parameter_names:
            raise ValueError(
                f"Parameter {parameter} not found in mesh model. Model contains parameters: {parameter_names}")
        parameter_index = parameter_names.index(parameter)
    else:
        parameter_index = parameter
    return _update_parameter(mesh, parameter_index, parameter_values)


@jax.jit
def _update_parameters(mesh: MeshModel, parameter_indices: ArrayLike, parameter_values: ArrayLike) -> MeshModel:
    def update_single_parameter(params, idx_val):
        idx, val = idx_val
        return params.at[:, idx].set(val)

    updated_parameters = jax.lax.fori_loop(
        0, len(parameter_indices),
        lambda i, params: update_single_parameter(
            params, (parameter_indices[i], parameter_values[i])),
        mesh.parameters
    )
    return mesh._replace(parameters=updated_parameters)


@edits_base_teff
def update_parameters(mesh: MeshModel, parameters: Union[List[str], List[int]], parameter_values: Float[Array, "n_mesh_elements n_parameters"], parameter_names: List[str] = None) -> MeshModel:
    """
    Update multiple parameters in the mesh model simultaneously.

    On a gravity-darkened :class:`~spice.models.roche.RocheModel` a Teff edit acts on the
    intrinsic ``base_teff`` and the Teff column is darkened again (see "Effective
    temperature" in the binaries docs); with ``override_teff=True`` it sets the column.

    This function allows updating multiple parameters of the mesh model at once. It can handle
    parameter specification by names (list of strings) or indices (list of integers).

    Args:
        mesh (MeshModel): The mesh model to be updated.
        parameters (Union[List[str], List[int]]): The parameters to update. Can be:
            - A list of strings representing parameter names.
            - A list of integers representing parameter indices.
        parameter_values (Float[Array, "n_mesh_elements n_parameters"]): The new values for the specified parameters.
            Should be an array-like with the same length as the parameters list.
        parameter_names (List[str]): A list of parameter names used for the model while constructing the mesh.

    Returns:
        MeshModel: The updated mesh model with the new parameter values.

    Raises:
        ValueError: If any specified parameter name is not found in the mesh model's parameter list,
                    or if the mesh is an instance of PhoebeModel.

    Note:
        This function is more efficient than calling update_parameter multiple times when
        updating several parameters at once.
    """
    if _is_phoebe_model(mesh):
        raise ValueError(
            "PHOEBE models are read-only in SPICE - parameters cannot be updated.")

    if not isinstance(parameters, (list, tuple, np.ndarray, jnp.ndarray)):
        raise ValueError(
            "Parameters must be a list, tuple, or array-like object.")

    if len(parameters) != len(parameter_values):
        raise ValueError(
            "The number of parameters must match the number of parameter values.")

    if isinstance(parameters[0], str):
        if parameter_names is None:
            raise ValueError(
                "A list of parameters used for the model while constructing the mesh must be provided to update parameters by name.")
        parameter_indices = []
        for param in parameters:
            if param not in parameter_names:
                raise ValueError(
                    f"Parameter {param} not found in mesh model. Model contains parameters: {parameter_names}")
            parameter_indices.append(parameter_names.index(param))
    else:
        parameter_indices = parameters

    return _update_parameters(mesh, jnp.array(parameter_indices), jnp.array(parameter_values))


@jax.jit
def _axis_perpendicular_to_los(los_vector: Float[Array, "3"]) -> Float[Array, "3"]:
    """A unit rotation axis guaranteed perpendicular to ``los_vector``.

    Takes the module default when that is already perpendicular (the usual
    case), and otherwise rejects the LOS component from it -- falling back to a
    second seed axis if the default happens to be parallel to the LOS.

    A rotation axis parallel to the line of sight projects to *zero* radial
    velocity, so the star is seen pole-on and rotational broadening vanishes
    silently. That is easy to hit whenever a caller overrides one of the two
    defaults but not the other: `tz_fornacis_spectra.py` hardcodes
    LOS = [0, 0, -1] while inheriting the default axis, which on a checkout
    whose default axis is [0, 0, 1] gave exactly 0 km/s of broadening for a
    38 km/s star.
    """
    los = los_vector / jnp.linalg.norm(los_vector)
    primary = _default_rotation_axis()
    # If the default is (nearly) parallel to the LOS, seed from another axis.
    seed = jnp.where(
        jnp.abs(jnp.dot(primary, los)) > jnp.asarray(0.99, dtype=primary.dtype),
        jnp.array([1.0, 0.0, 0.0], dtype=primary.dtype),
        primary,
    )
    seed = jnp.where(
        jnp.abs(jnp.dot(seed, los)) > jnp.asarray(0.99, dtype=primary.dtype),
        jnp.array([0.0, 1.0, 0.0], dtype=primary.dtype),
        seed,
    )
    perp = seed - jnp.dot(seed, los) * los          # reject the LOS component
    return perp / jnp.linalg.norm(perp)


def _add_rotation(mesh: MeshModel,
                  rotation_velocity: float,
                  rotation_axis: Float[Array, "3"] = None) -> MeshModel:
    if rotation_axis is None:
        rotation_axis = _axis_perpendicular_to_los(mesh.los_vector)
    rot_matrix = rotation_matrix(rotation_axis)
    rot_matrix_grad = rotation_matrix_prim(rotation_axis)

    mesh = mesh._replace(rotation_axis=rotation_axis,
                         rotation_matrix=rot_matrix,
                         rotation_matrix_prim=rot_matrix_grad,
                         rotation_velocity=jnp.asarray(rotation_velocity, dtype=mesh.d_centers.dtype))

    # Populate the per-element velocity field straight away. It used to be filled
    # only by evaluate_rotation(), so a mesh with add_rotation() applied looked
    # configured but produced NO rotational broadening. binary.py never calls
    # evaluate_rotation, so every binary synthesis silently lost v sin i --
    # measured on a 38 km/s star, line FWHM stayed at 16.19 km/s (the
    # non-rotating value) instead of broadening to 64.20 km/s.
    # Evaluating at t = 0 is a no-op for the geometry: theta = v*0/R = 0 and
    # evaluate_rotation_matrix(R, 0) is the identity, so this only fills
    # rotation_velocities and callers may still call evaluate_rotation(mesh, t)
    # afterwards at any time.
    return _evaluate_rotation(mesh, jnp.asarray(0.0, dtype=mesh.d_centers.dtype))


def add_rotation(mesh: MeshModel,
                 rotation_velocity: float,
                 rotation_axis: Float[Array, "3"] = None) -> MeshModel:
    """
    Adds rigid rotation to a mesh model based on specified velocity and axis.

    This function updates the mesh model with a new rotation velocity and axis. It checks if the mesh model
    is an instance of PhoebeModel and raises an error if so, indicating that PHOEBE models are read-only within
    SPICE and their rotation parameters cannot be modified.

    Args:
        mesh (MeshModel): The mesh model to add rotation to.
        rotation_velocity (float): Equatorial rotation speed [km/s].
        rotation_axis (Float[Array, "3"]): The rotation axis. If omitted, choose an axis
            perpendicular to the mesh's current line of sight (equator-on). Changing
            the view afterwards preserves this axis.

    Note:
        The surface moves with ``v = (v_eq / R) * (r x a)`` for unit axis ``a``,
        i.e. *clockwise* seen from the tip of ``a``: the angular momentum points
        along ``-rotation_axis``. Flip the axis to spin the other way (e.g. to
        align the spin with an orbit's angular momentum).

    Returns:
        MeshModel: The mesh model with updated rotation parameters.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating it is read-only,
            or a RocheModel, whose rotation is set by ``syncpar`` at construction.
    """
    if _is_phoebe_model(mesh):
        raise ValueError(
            "PHOEBE models are read-only in SPICE - the rotation is already evaluated in the PHOEBE model.")
    if _is_roche(mesh):
        raise ValueError(
            "RocheModel rotation is the synchronous rotation set by syncpar at construction; "
            "it is turned along the orbit by evaluate_orbit.")
    if rotation_axis is None:
        # Derive the default from the mesh's own line of sight rather than a
        # module constant, so it can never come out parallel to it. A parallel
        # axis projects to zero radial velocity: the star is seen pole-on and
        # rotational broadening vanishes silently. That is exactly what happened
        # to tz_fornacis_spectra.py, which hardcodes LOS = [0, 0, -1] while
        # inheriting a default axis of [0, 0, 1] on the geometry-provenance
        # branch -- 0 km/s of broadening for a 38 km/s star.
        rotation_axis = _axis_perpendicular_to_los(mesh.los_vector)
    return _add_rotation(mesh, rotation_velocity, rotation_axis)


def _refresh_computed_log_g(mesh: MeshModel) -> MeshModel:
    """Keep automatically managed atmosphere gravity aligned with the geometry."""
    if mesh.log_g_index is None:
        return mesh
    log_g = jax.lax.cond(
        mesh.override_log_g,
        lambda _: mesh.parameters[:, mesh.log_g_index],
        lambda _: mesh.log_gs.astype(mesh.parameters.dtype),
        operand=None,
    )
    return mesh._replace(parameters=mesh.parameters.at[:, mesh.log_g_index].set(log_g))


@jax.jit
def _evaluate_rotation(mesh: MeshModel, t: ArrayLike) -> MeshModel:
    # Preserve user rotation direction; LOS sign convention is handled when
    # projecting velocities to the line of sight.
    dtype = mesh.d_centers.dtype
    rotation_velocity_km_s = jnp.asarray(mesh.rotation_velocity, dtype=dtype)
    t = jnp.asarray(t, dtype=dtype)
    radius = jnp.asarray(mesh.radius, dtype=dtype)
    theta = (rotation_velocity_km_s * t) / (radius * jnp.asarray(695700.0, dtype=dtype))

    t_rotation_matrix = evaluate_rotation_matrix(mesh.rotation_matrix, theta)

    rotated_vertices = jnp.matmul(mesh.d_vertices, t_rotation_matrix)
    rotated_centers = jnp.matmul(mesh.d_centers, t_rotation_matrix)

    axis_hat = mesh.rotation_axis / jnp.linalg.norm(mesh.rotation_axis)

    def project_to_surface(points):
        squared_norms = jnp.sum(points**2, axis=1, keepdims=True)
        # Icosphere arrays include zero padding. Avoid evaluating sqrt(0) or
        # dividing by zero there, including in the backward pass.
        norms = jnp.sqrt(jnp.where(
            squared_norms > jnp.asarray(0.0, dtype=dtype),
            squared_norms,
            jnp.asarray(1.0, dtype=dtype),
        ))
        return points * (radius / norms)

    surface_vertices = project_to_surface(rotated_vertices)
    surface_centers = project_to_surface(rotated_centers)

    rotated_vertices_vel = (rotation_velocity_km_s / radius) * jnp.cross(surface_vertices, axis_hat)
    rotated_centers_vel = (rotation_velocity_km_s / radius) * jnp.cross(surface_centers, axis_hat)

    face_indices = mesh.faces.astype(jnp.int32)
    # Represent each triangle by the mean of its three vertex velocities and
    # its center velocity to reduce single-point sampling bias.
    averaged_face_velocities = (jnp.sum(rotated_vertices_vel[face_indices], axis=1) + rotated_centers_vel) / jnp.asarray(4.0, dtype=dtype)

    new_axis_radii = calculate_axis_radii(rotated_centers, mesh.rotation_axis)
    # Pulsation displacements and velocities are vectors attached to the
    # surface: turn them with it. Leaving them in the old directions made
    # evaluate_rotation(evaluate_pulsations(m, t), t) push vertices sideways
    # (a 90 deg turn left the pulsation RV at 0.01 instead of 0.72 km/s).
    rotated = mesh._replace(d_vertices=rotated_vertices,
                            d_centers=rotated_centers,
                            vertices_pulsation_offsets=jnp.matmul(
                                mesh.vertices_pulsation_offsets, t_rotation_matrix),
                            center_pulsation_offsets=jnp.matmul(
                                mesh.center_pulsation_offsets, t_rotation_matrix),
                            pulsation_velocities=jnp.matmul(
                                mesh.pulsation_velocities, t_rotation_matrix),
                            rotation_velocities=averaged_face_velocities,
                            axis_radii=new_axis_radii)
    return _refresh_computed_log_g(rotated)


def evaluate_rotation(mesh: MeshModel, t: float) -> MeshModel:
    """
    Evaluate the rotation of a mesh model over a specified time.

    This function determines the rotation of a mesh model at a given time `t`. It checks if the mesh model
    is an instance of PhoebeModel and raises an error if so, indicating that PHOEBE models are considered
    read-only within the SPICE framework and their rotation cannot be evaluated or modified. For models
    that are not read-only, it delegates the rotation evaluation to the `_evaluate_rotation` function.

    Args:
        mesh (MeshModel): The mesh model to evaluate rotation for.
        t (float): Time to rotate by [seconds]: the surface turns by
            ``rotation_velocity * t / R`` from its *current* orientation.

    Note:
        This is incremental: ``evaluate_rotation(evaluate_rotation(m, t1), t2)`` is
        the state at ``t1 + t2``. Always start from the un-rotated mesh to get the
        state at an absolute time. Pulsation displacements and velocities turn with
        the surface.

    Returns:
        MeshModel: The mesh model with updated rotation parameters.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating it is read-only,
            or a RocheModel, whose rotation is set by ``syncpar`` at construction.
    """
    if _is_phoebe_model(mesh):
        raise ValueError(
            "PHOEBE models are read-only in SPICE - the rotation is already evaluated in the PHOEBE model.")
    if _is_roche(mesh):
        raise ValueError(
            "RocheModel rotation is the synchronous rotation set by syncpar at construction; "
            "it is turned along the orbit by evaluate_orbit.")
    return _evaluate_rotation(mesh, jnp.asarray(t, dtype=mesh.d_centers.dtype))


_evaluate_rotation_v = jax.vmap(_evaluate_rotation, in_axes=(None, 0))


def evaluate_rotation_at_times(mesh: MeshModel, times: ArrayLike) -> ArrayLike:
    """Vectorized :func:`evaluate_rotation` over an array of times (in seconds)."""
    from spice.utils import log
    with log.timed(
        f"Evaluating rotation at {len(times)} time steps",
        "Rotation evaluated in {elapsed:.1f} s",
    ):
        result_bodies = _evaluate_rotation_v(mesh, times)
        # Convert the  results to lists for each component
        body_list = jax.tree_util.tree_map(lambda x: list(x), result_bodies)
        result = ModelList(jax.tree_util.tree_transpose(
            outer_treedef=jax.tree_util.tree_structure(mesh),
            inner_treedef=jax.tree_util.tree_structure([0 for _ in range(len(times))]),
            pytree_to_transpose=body_list
        ))
    return result


def evaluate_body_orbit(m: MeshModel, orbital_velocity: float) -> MeshModel:
    """Evaluate the effects of an orbit on a mesh model

    Args:
        m (MeshModel): Mesh model of an orbiting body
        orbital_velocity (float): Orbital velocity in km/s

    Returns:
        MeshModel: Mesh model with updated parameters
    """
    return m._replace(orbital_velocity=jnp.asarray(orbital_velocity, dtype=m.d_centers.dtype))


def _warn_jitted_full_mesh_overwrite(overwrite, overwritten_period, new_period) -> None:
    """Host side of the jit full-mesh warning; runs when the traced flag is known."""
    if bool(np.asarray(overwrite)):
        warnings.warn(
            "This mesh has no free pulsation slot left; under jax.jit a new mode "
            f"overwrites the last slot (period {float(np.asarray(overwritten_period))} "
            f"-> {float(np.asarray(new_period))}). A host call of add_pulsation or "
            "add_pulsations raises ValueError when slots are full. Add modes outside "
            "jit, or construct the model with a larger max_modes.",
            UserWarning,
            stacklevel=2,
        )


def _warn_if_full_mesh_overwrite(m: MeshModel, m_order, l_degree, period) -> None:
    """Warn when a new mode would overwrite an occupied last slot.

    Host ``add_pulsation`` / ``add_pulsations`` raise in ``_check_free_slots``
    before this write. Under ``jax.jit`` occupancy is traced, so that host check
    is skipped and ``_choose_slot`` writes the last slot even when it is occupied.
    Same ``(l, m, P)`` replace is not an overwrite.

    ``jax.experimental.checkify`` can raise on this predicate only if the caller
    wraps the function with ``checkify.checkify`` and consumes the error, which
    would break ordinary ``jax.jit``. ``jax.experimental.io_callback`` can warn
    from the traced flag, but it does not support the period gradients.
    ``jax.debug.callback`` is the jit-time warning path already used in this
    repository and keeps ``jax.jit`` and ``jax.grad`` working. JAX does not
    guarantee that a debug callback runs.
    """
    periods = m.pulsation_periods
    shp = m.spherical_harmonics_parameters
    used = jnp.isfinite(periods)
    same = used & (shp[:, 0] == m_order) & (shp[:, 1] == l_degree) & (periods == period)
    overwrite = (~jnp.any(same)) & (~jnp.any(~used))
    jax.debug.callback(_warn_jitted_full_mesh_overwrite, overwrite, periods[-1], period)


def _choose_slot(m: MeshModel, m_order, l_degree, period):
    """Slot that a mode (l, m, P) is written to; traceable, so it works under jit.

    A mode with the same (l, m) and the same period replaces that mode. Otherwise
    the mode goes to its home slot ``m + max_pulsation_mode * l`` if free, then to a
    free slot no (l, m) calls home (those of invalid pairs m > l, or the extra slots
    of ``max_modes``), then to the last free slot. Several modes may therefore share
    (l, m) with different periods, e.g. the fundamental and first-overtone radial
    modes of a double-mode Cepheid; the evaluator sums every slot.

    When every slot is occupied and the mode is new, the last slot is returned
    even though it is occupied. Host callers never reach that case: they raise
    first. Under ``jax.jit`` that write overwrites the last slot; see
    :func:`_warn_if_full_mesh_overwrite`.
    """
    _warn_if_full_mesh_overwrite(m, m_order, l_degree, period)
    shp = m.spherical_harmonics_parameters
    periods = m.pulsation_periods
    n = m.max_pulsation_mode
    n_slots = periods.shape[0]
    idx = jnp.arange(n_slots)
    used = jnp.isfinite(periods)
    same = used & (shp[:, 0] == m_order) & (shp[:, 1] == l_degree) & (periods == period)
    home = (m_order + n * l_degree).astype(int)
    spare = (~used) & ((idx >= n * n) | (idx % n > idx // n))
    last_free = n_slots - 1 - jnp.argmax((~used)[::-1])
    fallback = jnp.where(jnp.any(spare), jnp.argmax(spare), last_free)
    return jnp.where(jnp.any(same), jnp.argmax(same),
                     jnp.where(~used[home], home, fallback))


def _write_slot(m: MeshModel, slot, m_order, l_degree, period, padded,
                pulsation_axes, pulsation_angles) -> MeshModel:
    dtype = m.spherical_harmonics_parameters.dtype
    return m._replace(
        spherical_harmonics_parameters=m.spherical_harmonics_parameters.at[slot].set(
            jnp.stack([jnp.asarray(m_order, dtype), jnp.asarray(l_degree, dtype)])),
        pulsation_periods=m.pulsation_periods.at[slot].set(period),
        fourier_series_parameters=m.fourier_series_parameters.at[slot].set(padded),
        pulsation_axes=m.pulsation_axes.at[slot].set(pulsation_axes),
        pulsation_angles=m.pulsation_angles.at[slot].set(pulsation_angles),
    )


@partial(jax.jit, static_argnums=(5,))
def _add_pulsation(m: MeshModel, m_order, l_degree,
                   pulsation_periods: ArrayLike, fourier_series_parameters: ArrayLike,
                   total_pad_len: int,
                   pulsation_axes: ArrayLike, pulsation_angles: ArrayLike):
    # fourier_series_parameters: (3, n_terms, 2) -> pad to (3, max_fourier_order, 2)
    padded = jnp.pad(fourier_series_parameters, ((0, 0), (0, total_pad_len), (0, 0)))
    slot = _choose_slot(m, m_order, l_degree, pulsation_periods)
    return _write_slot(m, slot, m_order, l_degree, pulsation_periods, padded,
                       pulsation_axes, pulsation_angles), slot


def _check_free_slots(m: MeshModel, m_orders, l_degrees, periods) -> None:
    """Raise if the mesh has no free slot left; warn when a mode joins an (l, m)
    that already holds a mode with another period (skipped for traced values)."""
    try:
        ms = np.atleast_1d(np.asarray(m_orders)).astype(int)
        ls = np.atleast_1d(np.asarray(l_degrees)).astype(int)
        ps = np.atleast_1d(np.asarray(periods, dtype=float))
        cur_p = np.asarray(m.pulsation_periods, dtype=float)
        cur_lm = np.asarray(m.spherical_harmonics_parameters).astype(int)
    except Exception:  # traced values: cannot check here
        return
    used = np.isfinite(cur_p)
    existing = {(int(cur_lm[i, 1]), int(cur_lm[i, 0]), float(cur_p[i])) for i in np.flatnonzero(used)}
    new = [(int(l), int(mo), float(p)) for l, mo, p in zip(ls, ms, ps)]
    n_new = len({k for k in new if k not in existing})
    if n_new > int(np.sum(~used)):
        raise ValueError(
            f"This mesh has {cur_p.shape[0]} pulsation slots, {int(np.sum(used))} in use; "
            f"{n_new} new mode(s) do not fit. Construct the model with a larger max_modes "
            "(e.g. IcosphereModel.construct(..., max_modes=...)).")
    joined = sorted({(l, mo) for l, mo, p in new
                     if (l, mo, p) not in existing
                     and any(e[0] == l and e[1] == mo for e in existing)})
    if joined:
        warnings.warn(
            f"Pulsation mode(s) (l, m) = {joined} already set on this mesh with another "
            "period; the new mode is added alongside (e.g. an overtone), not replacing it. "
            "Call reset_pulsations first to replace.",
            UserWarning, stacklevel=3)


def _validate_mode_capacity(m: MeshModel, l_degrees) -> None:
    """Reject degrees the mesh has no pulsation slot for.

    A mode's home slot is ``m + max_pulsation_mode * l``, so only
    ``l < max_pulsation_mode`` fits. A higher degree used to produce only a
    warning and then silently do nothing (l = 5 on the default mesh gave zero
    offsets).
    """
    try:
        ls = np.atleast_1d(np.asarray(l_degrees, dtype=float))
        max_mode = int(m.max_pulsation_mode)
    except Exception:  # traced values: cannot check here
        return
    if np.any(ls >= max_mode):
        raise ValueError(
            f"Pulsation degree l = {int(np.max(ls))} does not fit this mesh model: it was "
            f"built with max_pulsation_mode = {max_mode}, which supports l <= {max_mode - 1}. "
            f"Construct the model with max_pulsation_mode > {int(np.max(ls))} (e.g. "
            f"IcosphereModel.construct(..., max_pulsation_mode={int(np.max(ls)) + 1})).")


def _validate_modes(m_orders, l_degrees) -> None:
    """Reject (m, l) pairs the real-harmonic basis cannot represent.

    Negative m used to land in another mode's slot (``m + max_mode * l``) and
    silently do nothing; l above MAX_SPHERICAL_HARMONIC_DEGREE is evaluated
    incorrectly by the fixed-``n_max`` harmonic routine.
    """
    try:
        ms = np.atleast_1d(np.asarray(m_orders, dtype=float))
        ls = np.atleast_1d(np.asarray(l_degrees, dtype=float))
    except Exception:  # traced values: cannot check here
        return
    if np.any(ms < 0):
        raise ValueError(
            "Negative azimuthal order m is not supported: modes use real spherical "
            "harmonics (standing waves), so m and -m give the same pattern up to an "
            "azimuthal rotation. Use m >= 0 (and pulsation_angles about the rotation "
            "axis to change its azimuth).")
    if np.any(ms > ls):
        raise ValueError("Azimuthal order m must satisfy m <= l.")
    if np.any(ls > MAX_SPHERICAL_HARMONIC_DEGREE):
        raise ValueError(
            f"Degree l > {MAX_SPHERICAL_HARMONIC_DEGREE} is not supported by the "
            "spherical-harmonic evaluator.")


def _validate_unique_modes(m_orders, l_degrees, periods=None) -> None:
    """Reject repeated (l, m, P) modes in one :func:`add_pulsations` call.

    Modes sharing (l, m) with different periods (overtones) are fine; an exact
    repeat would replace the earlier mode instead of adding to it.
    """
    try:
        ms = np.atleast_1d(np.asarray(m_orders)).astype(int)
        ls = np.atleast_1d(np.asarray(l_degrees)).astype(int)
        ps = (np.full(len(ms), np.nan) if periods is None
              else np.atleast_1d(np.asarray(periods, dtype=float)))
    except Exception:  # traced values: cannot check here
        return
    keys = list(zip(ls.tolist(), ms.tolist(), ps.tolist()))
    repeated = sorted({k[:2] for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(
            f"Repeated (l, m) mode(s) {repeated} with the same period: a later mode would "
            "replace an earlier one. Combine them into one mode (e.g. extra Fourier "
            "terms) or give them different periods.")


# ---------------------------------------------------------------------------
# Pulsation-induced Teff changes
# ---------------------------------------------------------------------------

class PulsationTeff(NamedTuple):
    """How one pulsation mode changes the effective temperature.

    The relative change follows the mode's own pattern (the radial basis
    ``Y_l^m``, peak 1, standing or travelling like the displacement)::

        dT/T = f_T * a_r(t + psi_T P / 2 pi) * Y  +  s(t) * Y

    ``a_r`` is the mode's radial displacement series (in stellar radii), so the
    first term is the usual non-adiabatic parametrisation dT/T = f_T xi_r / R with
    the Teff curve leading the displacement by the phase ``psi_T`` (radians, i.e.
    the whole displacement curve shifted in time, harmonics included). ``s`` is a
    free Fourier series of dT/T, ``[[amplitude, phase], ...]`` in the convention of
    the displacement series, independent of the displacement. Either part may be
    left out; all values may be JAX values and fitted.

    Attributes:
        f_T: Teff-displacement coupling (|f_T| of a few to tens for real stars;
            negative when the star is hottest when smallest).
        psi_T: Phase lag of Teff on the displacement, radians.
        series: Free dT/T Fourier series, shape ``(n_terms, 2)``, or ``None``.
    """
    f_T: Any = 0.0
    psi_T: Any = 0.0
    series: Any = None


class PulsationTeffState(NamedTuple):
    """What a custom ``teff_law`` (see :func:`evaluate_pulsations`) receives.

    Attributes:
        t: Time of the evaluation, days.
        xi_r: Radial displacement over the stellar radius of each mode at each
            element, shape ``(n_modes, n_elements)`` (zero for unused slots).
        default: dT/T per element from the modes' own laws
            (:class:`PulsationTeff`), zero where none was given.
    """
    t: Any
    xi_r: Any
    default: Any


def adiabatic_teff(period, mass, radius, nabla_ad: float = 0.4) -> PulsationTeff:
    """The adiabatic, quasi-static estimate of a mode's Teff change.

    At the photosphere ``dP/P ~ dg/g = -(2 + sigma^2) xi_r / R`` with
    ``sigma^2 = omega^2 R^3 / (G M)`` the dimensionless frequency, and an
    adiabatic perturbation gives ``dT/T = nabla_ad dP/P``, so
    ``f_T = -nabla_ad (2 + sigma^2)`` and no phase lag. Real stars are
    non-adiabatic near the surface (Cepheids lag by a large fraction of a cycle):
    treat this as a starting point, and fit ``f_T``/``psi_T`` (:class:`PulsationTeff`)
    where data allow.

    Args:
        period: Pulsation period, days.
        mass: Stellar mass, M_sun.
        radius: Stellar radius, R_sun.
        nabla_ad: Adiabatic temperature gradient (0.4 for an ideal monatomic gas;
            lower in ionisation zones).
    """
    omega = 2.0 * jnp.pi / (jnp.asarray(period) * 86400.0)
    sigma2 = omega ** 2 * (jnp.asarray(radius) * SOLAR_RAD_M) ** 3 / (G_SI * jnp.asarray(mass) * SOLAR_MASS_KG)
    return PulsationTeff(f_T=-nabla_ad * (2.0 + sigma2), psi_T=0.0)


def _resolve_teff_spec(m: MeshModel, spec, period) -> Optional[PulsationTeff]:
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec == "adiabatic":
            return adiabatic_teff(period, m.mass, m.radius)
        raise ValueError(f"unknown Teff law {spec!r}: use 'adiabatic', a PulsationTeff, or None.")
    if isinstance(spec, PulsationTeff):
        return spec
    raise TypeError("teff must be None, 'adiabatic' or a PulsationTeff "
                    "(use evaluate_pulsations(teff_law=...) for a custom law).")


def _set_teff_index(m: MeshModel, teff_index) -> MeshModel:
    if teff_index is not None:
        if is_roche(m) and getattr(m, "base_teff", None) is not None:
            try:
                roche_index = int(m.roche_parameters[7])
            except Exception:
                roche_index = None
            if roche_index is not None and roche_index != int(teff_index):
                raise ValueError(f"teff_index {teff_index} is not this RocheModel's Teff column ({roche_index}).")
        return m._replace(pulsation_teff_index=int(teff_index))
    if getattr(m, "pulsation_teff_index", None) is not None:
        return m
    if is_roche(m):
        try:
            roche_index = int(m.roche_parameters[7])
        except Exception:                      # traced (under jit): keep the array value
            return m._replace(pulsation_teff_index=m.roche_parameters[7])
        if roche_index >= 0:
            return m._replace(pulsation_teff_index=roche_index)
    raise ValueError("pass teff_index (the Teff column of the mesh parameters) "
                     "to give a pulsation mode a Teff law.")


def _set_pulsation_teff(m: MeshModel, harmonic_ind, spec: Optional[PulsationTeff]) -> MeshModel:
    """Store one mode's Teff law (``None`` clears it)."""
    n_modes = m.pulsation_periods.shape[0]
    n_terms = m.fourier_series_parameters.shape[2]     # static (max_fourier_order may be traced)
    dtype = m.parameters.dtype
    coupling = m.pulsation_teff_coupling
    series = m.pulsation_teff_series
    if coupling is None:
        coupling = jnp.zeros((n_modes, 2), dtype=dtype)
    if series is None:
        series = jnp.zeros((n_modes, n_terms, 2), dtype=dtype)
    if spec is None:
        f_T = psi_T = 0.0
        terms = jnp.zeros((n_terms, 2), dtype=dtype)
    else:
        f_T, psi_T = spec.f_T, spec.psi_T
        if spec.series is None:
            terms = jnp.zeros((n_terms, 2), dtype=dtype)
        else:
            terms = jnp.atleast_2d(jnp.asarray(spec.series, dtype=dtype))
            if terms.ndim != 2 or terms.shape[1] != 2:
                raise ValueError("PulsationTeff.series must have shape (n_terms, 2).")
            if terms.shape[0] > n_terms:
                raise ValueError(f"PulsationTeff.series has {terms.shape[0]} terms; this mesh "
                                 f"holds {n_terms} (max_fourier_order).")
            terms = jnp.pad(terms, ((0, n_terms - terms.shape[0]), (0, 0)))
    coupling = coupling.at[harmonic_ind].set(jnp.stack([jnp.asarray(f_T, dtype), jnp.asarray(psi_T, dtype)]))
    series = series.at[harmonic_ind].set(terms)
    return m._replace(pulsation_teff_coupling=coupling, pulsation_teff_series=series)


def _radial_patterns(m: MeshModel):
    """Peak-normalised radial basis of every mode at the element centres: (re, im), each (n_modes, n_faces)."""
    sense = _pulsation_travelling(m)

    def one(harmonic_parameters, axis, angle, s):
        angle = jnp.asarray(angle).reshape(-1)[0]
        cY, _, _ = vector_spherical_harmonic_bases_complex(
            harmonic_parameters[0], harmonic_parameters[1], m.d_centers, axis, angle,
            frame_axis=m.rotation_axis)
        norm = jnp.where(s != 0., jnp.max(jnp.abs(cY)), jnp.max(jnp.abs(cY.real))) + 1e-8
        return cY.real / norm, cY.imag / norm

    re, im = jax.vmap(one)(m.spherical_harmonics_parameters, m.pulsation_axes, m.pulsation_angles, sense)
    return jnp.nan_to_num(re), jnp.nan_to_num(im)


def _series_at(periods, params, t):
    """Fourier series (n, n_terms, 2) at time(s) t (scalar or (n,)); NaN-period slots give 0."""
    t = jnp.broadcast_to(jnp.asarray(t, dtype=params.dtype), periods.shape)
    vals = jax.vmap(lambda P, p, tt: evaluate_many_fouriers_for_value(
        P[None], p[None, :, 0], p[None, :, 1], tt)[0])(periods, params, t)
    return jnp.nan_to_num(vals)


@jax.jit
def _pulsation_teff_terms(m: MeshModel, t):
    """Per-mode radial displacement (xi_r / R) and the modes' own dT/T, at the element centres."""
    periods = m.pulsation_periods
    sense = _pulsation_travelling(m)[:, None]
    re, im = _radial_patterns(m)
    radial = jnp.nan_to_num(m.fourier_series_parameters[:, 0])            # (n_modes, n_terms, 2)
    quad = _quadrature_parameters(radial)
    a, b = _series_at(periods, radial, t), _series_at(periods, quad, t)
    xi_r = re * a[:, None] + sense * im * b[:, None]
    if m.pulsation_teff_coupling is None:
        return xi_r, jnp.zeros(m.d_centers.shape[0], dtype=m.parameters.dtype)
    f_T, psi_T = m.pulsation_teff_coupling[:, 0], m.pulsation_teff_coupling[:, 1]
    t_lag = t + jnp.nan_to_num(psi_T * periods / (2.0 * jnp.pi))
    series = m.pulsation_teff_series
    A = f_T * _series_at(periods, radial, t_lag) + _series_at(periods, series, t)
    B = f_T * _series_at(periods, quad, t_lag) + _series_at(periods, _quadrature_parameters(series), t)
    dT = jnp.sum(re * A[:, None] + sense * im * B[:, None], axis=0)
    return xi_r, dT


def _apply_teff_factor(m: MeshModel, factor) -> MeshModel:
    """Make ``factor`` (1 + dT/T per element) the pulsation factor on the Teff column."""
    old = m.teff_pulsation_factor
    m = m._replace(teff_pulsation_factor=factor)
    if is_roche(m) and getattr(m, "base_teff", None) is not None:
        return _darken(m)                      # base * darkening * factor
    index = m.pulsation_teff_index
    if index is None:
        raise ValueError("this mesh has no pulsation Teff column: pass teff_index.")
    ratio = factor if old is None else factor / old
    mask = jnp.arange(m.parameters.shape[1]) == index
    return m._replace(parameters=jnp.where(mask[None, :], m.parameters * ratio[:, None], m.parameters))


def _evaluate_pulsation_teff(m: MeshModel, t, teff_law: Optional[Callable]) -> MeshModel:
    xi_r, default = _pulsation_teff_terms(m, t)
    dT = default
    if teff_law is not None:
        dT = jnp.broadcast_to(jnp.asarray(teff_law(m, t, PulsationTeffState(t, xi_r, default)),
                                          dtype=m.parameters.dtype), default.shape)
    return _apply_teff_factor(m, 1.0 + dT)


_TRAVELLING_SENSE = {None: 0., "standing": 0., "prograde": -1., "retrograde": 1.}


def _travelling_sense(travelling, m_order) -> float:
    """Map 'prograde'/'retrograde'/None to the azimuthal sense used internally.

    SPICE stars spin clockwise about ``rotation_axis`` (angular momentum along
    -axis), i.e. toward decreasing longitude, so a prograde pattern moves toward
    decreasing longitude (-1) and a retrograde one toward increasing (+1).
    """
    if travelling not in _TRAVELLING_SENSE:
        raise ValueError(f"travelling must be None, 'standing', 'prograde' or 'retrograde'; got {travelling!r}")
    sense = _TRAVELLING_SENSE[travelling]
    if sense != 0. and float(np.asarray(m_order)) == 0.:
        raise ValueError("An m = 0 mode is axisymmetric and cannot travel in azimuth.")
    return sense


def _set_travelling(m: MeshModel, harmonic_indices, senses) -> MeshModel:
    current = _pulsation_travelling(m)
    return m._replace(pulsation_travelling=current.at[jnp.asarray(harmonic_indices)].set(
        jnp.asarray(senses, dtype=current.dtype)))


def add_pulsation(m: MeshModel, m_order: Float, l_degree: Float,
                  period: Float, fourier_series_parameters: Float[Array, "3 n_terms 2"],
                  pulsation_axes: Float[Array, "3"] = None, pulsation_angles: Float = None,
                  travelling: Optional[str] = None, teff=None,
                  teff_index: Optional[int] = None) -> MeshModel:
    """
    Adds pulsation effects to a mesh model using vector spherical harmonics.

    The displacement is decomposed into three orthogonal components:
        xi = a_r(t) * R_lm + a_s(t) * S_lm + a_t(t) * T_lm

    where R_lm = Y_l^m * r_hat (radial), S_lm = nabla_tangential(Y_l^m) (spheroidal),
    and T_lm = r_hat x nabla_tangential(Y_l^m) (toroidal). Each component has its own
    Fourier series amplitude.

    Args:
        m (MeshModel): The mesh model to add pulsation effects to.
        m_order (Float): The order (m) of the spherical harmonics.
        l_degree (Float): The degree (l) of the spherical harmonics.
        period (Float): Pulsation period in days (the same unit as the ``t``
            passed to ``evaluate_pulsations``; the pulsation-velocity
            conversion to km/s assumes solRad/day).
        fourier_series_parameters (Float[Array, "3 n_terms 2"]): Fourier series parameters
            for each VSH component. Shape (3, N, 2) where the first axis indexes
            [radial, spheroidal, toroidal] and each (N, 2) block contains
            [amplitude, phase] pairs. For a purely radial mode, set the spheroidal
            and toroidal rows to zeros.
        pulsation_axes (Float[Array, "3"]): Axis to tilt the mode about. The
            mode's symmetry axis is the mesh's ``rotation_axis`` (read when the
            pulsations are evaluated), tilted by ``pulsation_angles`` degrees about
            this axis. Defaults to the rotation axis, i.e. no tilt.
        pulsation_angles (Float): Tilt angle in degrees. Defaults to zero.
        travelling (str, optional): ``None`` (default) for a standing mode,
            ``"prograde"`` or ``"retrograde"`` for a mode travelling in azimuth with
            or against the star's rotation. A travelling mode is
            ``Re[Y_l^m e^{-i s w t}]`` per Fourier harmonic: its pattern keeps a
            constant shape and amplitude (the peak displacement) and moves at
            ``w / m`` in longitude about the (tilted) mode axis. Requires ``m > 0``.
        teff: How the mode changes Teff (applied by :func:`evaluate_pulsations`):
            ``None`` (default, geometry only), ``"adiabatic"``
            (:func:`adiabatic_teff` for this period, mass and radius), or a
            :class:`PulsationTeff` with a coupling ``f_T`` and lag ``psi_T`` to the
            radial displacement and/or a free dT/T Fourier series; its values may
            be fitted. For a law outside these, see ``teff_law`` in
            :func:`evaluate_pulsations`.
        teff_index (int, optional): The Teff column of ``parameters``; needed with
            ``teff`` unless the mesh is a :class:`~spice.models.roche.RocheModel`
            with a Teff column or already has one set.

    Note:
        ``m`` must satisfy ``0 <= m <= l <= 10``. Standing m != 0 modes have fixed
        nodal lines (real harmonics); use ``travelling`` for moving ones.

        A mode with the same ``(l, m)`` and period as one already on the mesh
        replaces it; with a different period it is added alongside (e.g. a radial
        overtone), and the displacement is the sum over all modes.

        A host call raises ``ValueError`` when every slot is in use. Under
        ``jax.jit`` that occupancy check cannot run, and a new mode on a full
        mesh overwrites the last slot. Same-``(l, m, P)`` replace on a full mesh
        is still allowed. Callers who need the host check should not add modes
        inside jit, or should construct the model with a larger ``max_modes``.
        A jitted overwrite emits a ``UserWarning`` through ``jax.debug.callback``.

    Returns:
        MeshModel: The mesh model with updated pulsation parameters.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating it is read-only within SPICE.
        ValueError: If ``l_degree >= m.max_pulsation_mode`` (the mesh has no slot for the
            mode; construct it with a larger ``max_pulsation_mode``), or, on a host
            call, every slot is in use (construct it with a larger ``max_modes``).
    """
    if _is_phoebe_model(m):
        raise ValueError("PHOEBE models are read-only in SPICE.")
    if _is_arraylike(period):
        period = period[0]
    # one-element arrays are accepted for (m, l) too (legacy call style)
    m_order, l_degree = (x.reshape(-1)[0] if getattr(x, "ndim", 0) else x
                         for x in (m_order, l_degree))

    dtype = m.d_centers.dtype
    fourier_series_parameters = jnp.asarray(fourier_series_parameters, dtype=dtype)
    if fourier_series_parameters.ndim == 2:
        # Legacy (n_terms, 2) -> purely radial: wrap into (3, n_terms, 2)
        fourier_series_parameters = jnp.stack([
            fourier_series_parameters,
            jnp.zeros_like(fourier_series_parameters),
            jnp.zeros_like(fourier_series_parameters),
        ])

    if pulsation_axes is None:
        pulsation_axes = m.rotation_axis
    else:
        pulsation_axes = jnp.asarray(pulsation_axes, dtype=dtype)
    if pulsation_angles is None:
        pulsation_angles = jnp.asarray(0.0, dtype=dtype)
    else:
        pulsation_angles = jnp.asarray(pulsation_angles, dtype=dtype)
    period = jnp.asarray(period, dtype=dtype)

    _validate_modes(m_order, l_degree)
    _validate_mode_capacity(m, l_degree)
    _check_free_slots(m, m_order, l_degree, period)

    sense = _travelling_sense(travelling, m_order)

    # n_terms is along axis 1 of the (3, n_terms, 2) array
    # the mesh's slot count is a static shape (m.max_fourier_order may be traced under jit)
    total_pad_len = int(m.fourier_series_parameters.shape[2] - fourier_series_parameters.shape[1])
    m, harmonic_ind = _add_pulsation(m, m_order, l_degree, period, fourier_series_parameters,
                                     total_pad_len,
                                     pulsation_axes, pulsation_angles)
    m = _set_travelling(m, harmonic_ind, sense)
    spec = _resolve_teff_spec(m, teff, period)
    if spec is not None or teff_index is not None:
        m = _set_teff_index(m, teff_index)
    if spec is not None or m.pulsation_teff_coupling is not None:
        m = _set_pulsation_teff(m, harmonic_ind, spec)
    return m


@partial(jax.jit, static_argnums=(5,))
def _add_pulsations(m: MeshModel,
                    pulsation_periods: ArrayLike,
                    fourier_series_parameters: ArrayLike,
                    m_orders: ArrayLike,
                    l_degrees: ArrayLike,
                    total_pad_len: int,
                    pulsation_axes: ArrayLike,
                    pulsation_angles: ArrayLike):

    def update_pulsation(m, inputs):
        m_order, l_degree, period, fourier_params, pulsation_axes, pulsation_angles = inputs
        # fourier_params: (3, n_terms, 2) -> pad to (3, max_fourier_order, 2)
        padded = jnp.pad(fourier_params, ((0, 0), (0, total_pad_len), (0, 0)))
        slot = _choose_slot(m, m_order, l_degree, period)
        return _write_slot(m, slot, m_order, l_degree, period, padded,
                           pulsation_axes, pulsation_angles), slot

    return jax.lax.scan(update_pulsation, m,
                        (m_orders, l_degrees,
                         pulsation_periods, fourier_series_parameters,
                         pulsation_axes, pulsation_angles))


def add_pulsations(m: MeshModel, m_orders: Float[Array, "n_pulsations"], l_degrees: Float[Array, "n_pulsations"],
                   periods: Float[Array, "n_pulsations"],
                   fourier_series_parameters: Float[Array, "n_pulsations 3 n_terms 2"],
                   pulsation_axes: Float[Array, "n_pulsations 3"] = None,
                   pulsation_angles: Float[Array, "n_pulsations"] = None,
                   travelling=None, teff=None, teff_index: Optional[int] = None) -> MeshModel:
    """
    Adds multiple pulsation effects to a mesh model using vector spherical harmonics.

    The displacement for each mode is decomposed into three orthogonal components:
        xi = a_r(t) * R_lm + a_s(t) * S_lm + a_t(t) * T_lm

    Args:
        m (MeshModel): The mesh model to add pulsation effects to.
        m_orders (Float[Array, "n_pulsations"]): Array of orders (m) of the spherical harmonics.
        l_degrees (Float[Array, "n_pulsations"]): Array of degrees (l) of the spherical harmonics.
        periods (Float[Array, "n_pulsations"]): Array of pulsation periods in days
            (the same unit as the ``t`` passed to ``evaluate_pulsations``; the
            pulsation-velocity conversion to km/s assumes solRad/day).
        fourier_series_parameters (Float[Array, "n_pulsations 3 n_terms 2"]): Fourier parameters
            for each pulsation and VSH component. Shape (K, 3, N, 2) where K is the number of
            pulsations, 3 indexes [radial, spheroidal, toroidal], N is the number of Fourier
            terms, and each innermost pair is [amplitude, phase].
        pulsation_axes (Float[Array, "n_pulsations 3"]): Tilt axes; each mode's
            symmetry axis is the mesh's rotation axis tilted about its tilt axis by
            its angle (see :func:`add_pulsation`). Defaults to the rotation axis (no tilt).
        pulsation_angles (Float[Array, "n_pulsations"]): Tilt angles in degrees. Defaults to zero.
        travelling: ``None`` (all standing), one of ``"prograde"`` / ``"retrograde"``
            for all modes, or a sequence with one entry (or ``None``) per mode. See
            :func:`add_pulsation`.
        teff: Teff law for all modes (``None``, ``"adiabatic"`` or a
            :class:`PulsationTeff`), or a sequence with one entry per mode. See
            :func:`add_pulsation`.
        teff_index (int, optional): The Teff column; see :func:`add_pulsation`.

    Returns:
        MeshModel: The mesh model with updated pulsation parameters.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating it is read-only within SPICE.
        ValueError: If the input arrays have inconsistent lengths.
        ValueError: If any degree is ``>= m.max_pulsation_mode``.
        ValueError: If two modes share the same ``(l, m)`` and the same period
            (the second would replace the first), or, on a host call, the mesh
            has no free slot left (construct it with a larger ``max_modes``).

    Note:
        Modes may share ``(l, m)`` if their periods differ, e.g. the fundamental
        and first-overtone radial modes of a double-mode Cepheid; the displacement
        is the sum over all modes.

        A host call raises ``ValueError`` when every slot is in use. Under
        ``jax.jit`` that occupancy check cannot run, and a new mode on a full
        mesh overwrites the last slot. Same-``(l, m, P)`` replace on a full mesh
        is still allowed. Callers who need the host check should not add modes
        inside jit, or should construct the model with a larger ``max_modes``.
        A jitted overwrite emits a ``UserWarning`` through ``jax.debug.callback``.
    """
    if _is_phoebe_model(m):
        raise ValueError("PHOEBE models are read-only in SPICE.")

    if not (len(m_orders) == len(l_degrees) == len(periods) == len(fourier_series_parameters)):
        raise ValueError("Input arrays must have consistent lengths.")

    _validate_unique_modes(m_orders, l_degrees, periods)

    dtype = m.d_centers.dtype
    fourier_series_parameters = jnp.asarray(fourier_series_parameters, dtype=dtype)
    periods = jnp.asarray(periods, dtype=dtype)
    if fourier_series_parameters.ndim == 3:
        # Legacy (n_pulsations, n_terms, 2) -> purely radial
        n_puls = fourier_series_parameters.shape[0]
        n_terms = fourier_series_parameters.shape[1]
        fourier_series_parameters = jnp.concatenate([
            fourier_series_parameters[:, jnp.newaxis, :, :],
            jnp.zeros((n_puls, 2, n_terms, 2), dtype=dtype),
        ], axis=1)

    if pulsation_axes is None:
        pulsation_axes = m.rotation_axis.reshape(
            (1, 3)).repeat(len(m_orders), axis=0)
    else:
        pulsation_axes = jnp.asarray(pulsation_axes, dtype=dtype)
    if pulsation_angles is None:
        pulsation_angles = jnp.zeros(len(m_orders), dtype=dtype)
    else:
        pulsation_angles = jnp.asarray(pulsation_angles, dtype=dtype)

    _validate_modes(m_orders, l_degrees)
    _validate_mode_capacity(m, l_degrees)
    _check_free_slots(m, m_orders, l_degrees, periods)

    # n_terms is along axis 2 of the (n_pulsations, 3, n_terms, 2) array
    total_pad_len = int(m.fourier_series_parameters.shape[2] -
                        fourier_series_parameters.shape[2])

    if travelling is None or isinstance(travelling, str):
        travelling = [travelling] * len(m_orders)
    if len(travelling) != len(m_orders):
        raise ValueError("travelling must have one entry per pulsation.")
    senses = [_travelling_sense(tr, mo) for tr, mo in zip(travelling, np.asarray(m_orders))]

    m, harmonic_indices = _add_pulsations(m, periods, fourier_series_parameters,
                                          jnp.asarray(m_orders), jnp.asarray(l_degrees),
                                          total_pad_len, pulsation_axes, pulsation_angles)
    m = _set_travelling(m, harmonic_indices, senses)

    if teff is None or isinstance(teff, (str, PulsationTeff)):
        teff = [teff] * len(m_orders)
    if len(teff) != len(m_orders):
        raise ValueError("teff must have one entry per pulsation.")
    specs = [_resolve_teff_spec(m, spec, periods[k]) for k, spec in enumerate(teff)]
    if any(spec is not None for spec in specs) or teff_index is not None:
        m = _set_teff_index(m, teff_index)
    if any(spec is not None for spec in specs) or m.pulsation_teff_coupling is not None:
        for k, spec in enumerate(specs):
            m = _set_pulsation_teff(m, harmonic_indices[k], spec)
    return m


@jax.jit
def _reset_pulsations(m: MeshModel) -> MeshModel:
    if m.teff_pulsation_factor is not None:
        m = _apply_teff_factor(m, jnp.ones_like(m.teff_pulsation_factor))
    m = m._replace(pulsation_teff_coupling=None, pulsation_teff_series=None,
                   teff_pulsation_factor=None)
    reset = m._replace(
        vertices_pulsation_offsets=jnp.zeros_like(
            m.vertices_pulsation_offsets),
        center_pulsation_offsets=jnp.zeros_like(m.center_pulsation_offsets),
        area_pulsation_offsets=jnp.zeros_like(m.area_pulsation_offsets),
        pulsation_velocities=jnp.zeros_like(m.pulsation_velocities),
        pulsation_periods=jnp.nan * jnp.ones_like(m.pulsation_periods),
        fourier_series_parameters=jnp.nan *
        jnp.ones_like(m.fourier_series_parameters),
        pulsation_axes=_default_rotation_axis().reshape(
            (1, 3)).repeat(m.pulsation_periods.shape[0], axis=0),
        pulsation_angles=jnp.zeros_like(m.pulsation_periods),
        pulsation_travelling=jnp.zeros_like(m.pulsation_periods),
    )
    return _refresh_computed_log_g(reset)


def reset_pulsations(m: MeshModel) -> MeshModel:
    """
    Resets the pulsation parameters of a mesh model to non-pulsating model values.

    This function resets the pulsation-related offsets and parameters of the mesh model to their default
    state, effectively removing any pulsation effects previously added, including the Teff
    change of :func:`evaluate_pulsations` (the Teff column returns to its un-pulsated value). It checks if the mesh model is an
    instance of PhoebeModel and raises an error if so, as PHOEBE models are considered read-only within SPICE
    and their pulsation parameters cannot be reset.

    Args:
        m (MeshModel): The mesh model to reset pulsation parameters for.

    Returns:
        MeshModel: The mesh model with its pulsation parameters reset to default values.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating that it is read-only.
    """
    if _is_phoebe_model(m):
        raise ValueError("PHOEBE models are read-only in SPICE.")

    return _reset_pulsations(m)


@jax.jit
def _pulsation_displacements(m: MeshModel, harmonic_parameters: ArrayLike,
                         magnitudes: Float[Array, "3"],
                         magnitudes_prim: Float[Array, "3"],
                         radius: float, pulsation_axis: ArrayLike, pulsation_angle: ArrayLike,
                         quadrature: Float[Array, "3"] = None,
                         quadrature_prim: Float[Array, "3"] = None,
                         travelling: ArrayLike = 0.):
    """Calculate pulsation displacement using vector spherical harmonics.

    The displacement is decomposed as:
        xi = a_r * R_lm + a_s * S_lm + a_t * T_lm

    where R_lm = Y_l^m * r_hat, S_lm = nabla_tangential(Y_l^m),
    T_lm = r_hat x nabla_tangential(Y_l^m).

    A standing mode (``travelling = 0``) uses the real part of each basis. A
    travelling mode (``travelling = +-1``) is ``Re[B e^{-i s w t}]`` per Fourier
    harmonic, i.e. ``a(t) Re(B) + s b(t) Im(B)`` with ``b`` the quadrature
    series (every phase shifted by pi/2): the pattern ``cos(m phi - s w t)``
    keeps its shape and moves in azimuth (``s = +1`` toward increasing phi about
    the rotation axis). Travelling bases are normalised by the peak of
    ``|B|`` so the amplitude is the constant peak displacement.

    Args:
        m: Mesh model.
        harmonic_parameters: [m_order, l_degree].
        magnitudes: (3,) vector of [radial, spheroidal, toroidal] Fourier amplitudes at time t.
        magnitudes_prim: (3,) vector of time derivatives of the amplitudes.
        radius: Stellar radius.
        pulsation_axis: Tilt axis.
        pulsation_angle: Tilt angle in degrees.
        quadrature, quadrature_prim: (3,) quadrature amplitudes and their time
            derivatives (only used for travelling modes).
        travelling: 0 (standing), +1 or -1 (sense of azimuthal motion).

    The untilted mode is symmetric about ``m.rotation_axis``; it used to be
    symmetric about +z regardless of the rotation axis, so on a default
    (+y axis) star non-radial modes were perpendicular to the spin.
    """
    scalar_pulsation_angle = jnp.where(
        jnp.size(pulsation_angle) == 1,
        pulsation_angle.reshape(()),
        pulsation_angle
    )
    if quadrature is None:
        quadrature = jnp.zeros_like(magnitudes)
    if quadrature_prim is None:
        quadrature_prim = jnp.zeros_like(magnitudes_prim)
    sense = jnp.asarray(travelling).reshape(())
    is_travelling = sense != 0.
    radius = jnp.asarray(radius, dtype=m.d_centers.dtype)

    m_ord = harmonic_parameters[0]
    l_deg = harmonic_parameters[1]

    # IcosphereModel pads d_vertices with interior filler vertices at the origin
    # that no face references. The spherical-harmonic basis (especially its
    # gradient) is singular at r=0, so those padded values dominate a plain
    # `jnp.max(...)` and squash the surface amplitudes. Mask them out before
    # normalizing so `a_r`, `a_s`, `a_t` map to the peak surface displacement.
    surface_vertex = jnp.linalg.norm(m.d_vertices, axis=1) > jnp.asarray(0.5, dtype=radius.dtype) * radius

    vY, vS, vT = vector_spherical_harmonic_bases_complex(
        m_ord, l_deg, m.d_vertices, pulsation_axis, scalar_pulsation_angle,
        frame_axis=m.rotation_axis)
    cY, cS, cT = vector_spherical_harmonic_bases_complex(
        m_ord, l_deg, m.d_centers, pulsation_axis, scalar_pulsation_angle,
        frame_axis=m.rotation_axis)

    def peak(values, mask=None):
        values = jnp.where(mask, values, jnp.asarray(0.0, dtype=values.dtype)) if mask is not None else values
        return jnp.max(values) + jnp.asarray(1e-8, dtype=values.dtype)

    def scalar_norm(z, mask=None):
        return jnp.where(is_travelling, peak(jnp.abs(z), mask), peak(jnp.abs(z.real), mask))

    def vector_norm(z, mask=None):
        full = jnp.sqrt(jnp.sum(jnp.abs(z) ** 2, axis=1))
        real = jnp.linalg.norm(z.real, axis=1)
        return jnp.where(is_travelling, peak(full, mask), peak(real, mask))

    vertex_norms = jnp.linalg.norm(m.d_vertices, axis=1, keepdims=True)
    vertex_r_hat = m.d_vertices / jnp.where(
        vertex_norms > 0., vertex_norms, jnp.asarray(1.0, dtype=m.d_vertices.dtype)
    )
    center_r_hat = m.d_centers / jnp.linalg.norm(m.d_centers, axis=1, keepdims=True)

    # Bases normalised to a peak of 1 (radial: Y r_hat; spheroidal; toroidal)
    vR = (vY / scalar_norm(vY, surface_vertex))[:, None] * vertex_r_hat
    cR = (cY / scalar_norm(cY))[:, None] * center_r_hat
    vS = vS / vector_norm(vS, surface_vertex)
    cS = cS / vector_norm(cS)
    vT = vT / vector_norm(vT, surface_vertex)
    cT = cT / vector_norm(cT)

    def combine(R, S, T, a, b):
        standing = a[0] * R.real + a[1] * S.real + a[2] * T.real
        moving = b[0] * R.imag + b[1] * S.imag + b[2] * T.imag
        return standing + sense * moving

    new_vertices = radius * combine(vR, vS, vT, magnitudes, quadrature)
    total_pulsation_velocity = radius * combine(cR, cS, cT, magnitudes_prim, quadrature_prim)

    return jnp.nan_to_num(new_vertices), jnp.nan_to_num(total_pulsation_velocity)


@jax.jit
def _pulsation_geometry_offsets(m: MeshModel, vertex_offsets: ArrayLike):
    """Measure the combined deformation relative to the reference triangles."""
    faces = m.faces.astype(jnp.int32)
    areas_for_vertices = jax.vmap(face_center, in_axes=(None, 0))
    reference_areas, _ = areas_for_vertices(m.d_vertices, faces)
    displaced_areas, _ = areas_for_vertices(m.d_vertices + vertex_offsets, faces)
    # Stored areas exclude the reference radius squared. Compare like units,
    # and subtract the same reference geometry so zero displacement is a no-op.
    radius = jnp.asarray(m.radius, dtype=m.d_centers.dtype)
    area_offsets = (displaced_areas - reference_areas) / radius**2
    # Reference centers are projected onto the stellar radius at construction.
    # Move them by the centroid displacement, without replacing that reference.
    center_offsets = jnp.mean(vertex_offsets[faces], axis=1)
    return area_offsets, center_offsets


@jax.jit
def _calculate_pulsations(m: MeshModel, harmonic_parameters: ArrayLike,
                          magnitudes: Float[Array, "3"],
                          magnitudes_prim: Float[Array, "3"],
                          radius: float, pulsation_axis: ArrayLike, pulsation_angle: ArrayLike):
    vertices, velocities = _pulsation_displacements(
        m, harmonic_parameters, magnitudes, magnitudes_prim,
        radius, pulsation_axis, pulsation_angle)
    areas, centers = _pulsation_geometry_offsets(m, vertices)
    return vertices, areas, centers, velocities


def calculate_pulsations(m: MeshModel, harmonic_parameters: ArrayLike,
                         magnitudes: Float[Array, "3"],
                         magnitudes_prim: Float[Array, "3"],
                         radius: float, pulsation_axis: ArrayLike, pulsation_angle: ArrayLike):
    """Return vertex, normalized-area, center, and velocity offsets for one mode.

    Areas and centers are measured relative to the undeformed mesh. For multiple
    modes, use :func:`evaluate_pulsations` so geometry is computed after summing
    vertex displacements; triangle areas are not additive across modes.
    """
    from spice.utils.dtypes import call_with_cpu_float64
    return call_with_cpu_float64(
        _calculate_pulsations, m, harmonic_parameters, magnitudes, magnitudes_prim,
        radius, pulsation_axis, pulsation_angle)


def _pulsation_travelling(m: MeshModel) -> ArrayLike:
    """Per-mode travelling sense (0 standing, +-1 travelling); None means all standing."""
    sense = getattr(m, "pulsation_travelling", None)
    if sense is None:
        return jnp.zeros(m.pulsation_periods.shape[0], dtype=m.pulsation_periods.dtype)
    return jnp.asarray(sense, dtype=m.pulsation_periods.dtype)


def _quadrature_parameters(fourier_params: ArrayLike) -> ArrayLike:
    """Same series with every phase shifted by pi/2: A cos(k w t - phi - pi/2) = A sin(k w t - phi)."""
    return fourier_params.at[..., 1].add(jnp.asarray(jnp.pi / 2, dtype=fourier_params.dtype))


def calculate_numerical_pulsation_velocity(m: MeshModel, t: float, dt: float = 1e-6):
    """
    Calculates pulsation velocity using numerical differentiation.

    Returns magnitudes and velocity magnitudes with shape (n_modes, 3) for the
    three VSH components [radial, spheroidal, toroidal].

    Args:
        m (MeshModel): The mesh model to calculate pulsation velocities for
        t (float): The current time in days
        dt (float, optional): The time step for numerical differentiation in days. Defaults to 1e-6.

    Returns:
        tuple: (pulsation_magnitudes, pulsation_velocity_magnitudes) each of shape (n_modes, 3)
    """
    t = jnp.nan_to_num(jnp.asarray(t, dtype=m.d_centers.dtype))
    fourier_params = jnp.nan_to_num(m.fourier_series_parameters)
    periods = jnp.nan_to_num(m.pulsation_periods)

    # fourier_params: (n_modes, 3, n_fourier, 2)
    # Reshape to evaluate all 3*n_modes Fourier series at once
    n_modes = fourier_params.shape[0]
    flat_params = fourier_params.reshape(n_modes * 3, fourier_params.shape[2], 2)
    flat_periods = jnp.repeat(periods, 3)

    mags_t = evaluate_many_fouriers_for_value(
        flat_periods, flat_params[:, :, 0], flat_params[:, :, 1], t)
    mags_t_dt = evaluate_many_fouriers_for_value(
        flat_periods, flat_params[:, :, 0], flat_params[:, :, 1], t + dt)

    vel_mags = (mags_t_dt - mags_t) / dt

    return mags_t.reshape(n_modes, 3), vel_mags.reshape(n_modes, 3)


def evaluate_pulsations(m: MeshModel, t: float, use_numerical_derivative: bool = False, dt: float = 1e-6,
                        teff_law: Optional[Callable] = None, teff_index: Optional[int] = None):
    """
    Evaluates and updates the mesh model with pulsation effects at a specific time.

    Uses vector spherical harmonics with three independent amplitude components
    (radial, spheroidal, toroidal) per mode, each driven by its own Fourier series.

    Args:
        m (MeshModel): The mesh model to evaluate pulsations for.
        t (float): The time at which to evaluate the pulsations, in days.
        use_numerical_derivative (bool, optional): Whether to use numerical differentiation for velocity calculation.
            Defaults to False (use analytical derivative).
        dt (float, optional): Time step for numerical differentiation when use_numerical_derivative is True.
            Defaults to 1e-6 days.
        teff_law (callable, optional): A custom Teff law replacing the modes' own
            (:class:`PulsationTeff`, set with ``add_pulsation(teff=...)``):
            ``teff_law(mesh, t, state) -> dT/T`` per element (or a scalar), with
            ``mesh`` the displaced mesh (areas, log g, velocities at ``t``) and
            ``state`` a :class:`PulsationTeffState` (each mode's ``xi_r / R`` and
            the modes' own ``default`` dT/T, to modify or extend). Written in JAX,
            it can be compiled and differentiated.
        teff_index (int, optional): The Teff column, if not set by ``add_pulsation``.

    Teff: when any mode has a Teff law, or ``teff_law`` is given, the Teff column
    is multiplied by ``1 + dT/T``. The factor of the previous evaluation is
    divided out first, so evaluations replace each other instead of compounding;
    on a gravity-darkened :class:`~spice.models.roche.RocheModel` the factor acts
    on the darkened Teff and survives re-darkening and
    :func:`~spice.models.irradiation.run_heating`, which heats the pulsating Teff.
    Evaluate pulsations before heating; the orbit functions do not advance them.

    Returns:
        MeshModel: The mesh model updated with pulsation effects.

    Raises:
        ValueError: If the mesh model is an instance of PhoebeModel, indicating it is read-only.
    """
    if _is_phoebe_model(m):
        raise ValueError("PHOEBE models are read-only in SPICE.")

    from spice.utils.dtypes import call_with_cpu_float64, float64_host_device
    if float64_host_device(m) is not None:
        return call_with_cpu_float64(
            evaluate_pulsations, m, t, use_numerical_derivative, dt)

    from spice.utils import log
    with log.timed(
        f"Evaluating pulsations at t={t}",
        "Pulsations evaluated in {elapsed:.1f} s",
    ):
        quadrature_model = m._replace(
            fourier_series_parameters=_quadrature_parameters(m.fourier_series_parameters))
        if use_numerical_derivative:
            # Numerical derivative: returns (n_modes, 3) directly
            pulsation_magnitudes, pulsation_velocity_magnitudes = calculate_numerical_pulsation_velocity(m, t, dt)
            quadrature_magnitudes, quadrature_velocity_magnitudes = calculate_numerical_pulsation_velocity(
                quadrature_model, t, dt)
        else:
            # Analytical Fourier evaluation for all 3 VSH components per mode
            t = jnp.nan_to_num(jnp.asarray(t, dtype=m.d_centers.dtype))
            fourier_params = jnp.nan_to_num(m.fourier_series_parameters)  # (n_modes, 3, n_fourier, 2)
            periods = jnp.nan_to_num(m.pulsation_periods)  # (n_modes,)

            n_modes = fourier_params.shape[0]
            # Flatten (n_modes, 3) -> (n_modes*3) to use the vmapped evaluator
            flat_params = fourier_params.reshape(n_modes * 3, fourier_params.shape[2], 2)
            flat_periods = jnp.repeat(periods, 3)

            flat_magnitudes = evaluate_many_fouriers_for_value(
                flat_periods, flat_params[:, :, 0], flat_params[:, :, 1], t)
            flat_velocity_magnitudes = evaluate_many_fouriers_prim_for_value(
                flat_periods, flat_params[:, :, 0], flat_params[:, :, 1], t)

            # Reshape back to (n_modes, 3)
            pulsation_magnitudes = flat_magnitudes.reshape(n_modes, 3)
            pulsation_velocity_magnitudes = flat_velocity_magnitudes.reshape(n_modes, 3)

            # Quadrature series for travelling modes (unused by standing ones)
            flat_quad = _quadrature_parameters(flat_params)
            quadrature_magnitudes = evaluate_many_fouriers_for_value(
                flat_periods, flat_quad[:, :, 0], flat_quad[:, :, 1], t).reshape(n_modes, 3)
            quadrature_velocity_magnitudes = evaluate_many_fouriers_prim_for_value(
                flat_periods, flat_quad[:, :, 0], flat_quad[:, :, 1], t).reshape(n_modes, 3)

        harmonic_params = m.spherical_harmonics_parameters

        # vmap over modes; magnitudes and magnitudes_prim are now (n_modes, 3)
        vert_offsets, pulsation_velocities = jax.vmap(
            _pulsation_displacements,
            in_axes=(None, 0, 0, 0, None, 0, 0, 0, 0, 0)
        )(m, harmonic_params,
          pulsation_magnitudes,
          pulsation_velocity_magnitudes,
          m.radius,
          m.pulsation_axes,
          m.pulsation_angles,
          quadrature_magnitudes,
          quadrature_velocity_magnitudes,
          _pulsation_travelling(m))

        dtype = m.d_centers.dtype
        combined_vertices = jnp.nan_to_num(jnp.sum(vert_offsets, axis=0)).astype(dtype)
        area_offsets, center_offsets = _pulsation_geometry_offsets(m, combined_vertices)
        # solRad/day to km/s. Keep the mesh dtype: the Python literal is float64
        # when x64 is on and would otherwise promote a float32 mesh.
        velocity_scale = jnp.asarray(8.052083333333332, dtype=dtype)
        result = m._replace(
            vertices_pulsation_offsets=combined_vertices,
            center_pulsation_offsets=jnp.asarray(center_offsets, dtype=dtype),
            area_pulsation_offsets=jnp.asarray(area_offsets, dtype=dtype),
            pulsation_velocities=jnp.nan_to_num(
                jnp.sum(pulsation_velocities, axis=0) * velocity_scale
            ).astype(dtype)
        )
        result = _refresh_computed_log_g(result)
        if teff_index is not None:
            result = _set_teff_index(result, teff_index)
        if teff_law is not None or result.pulsation_teff_coupling is not None:
            result = _evaluate_pulsation_teff(result, t, teff_law)
    return result
