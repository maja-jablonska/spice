"""Shared floating-point dtype helpers.

SPICE follows the ``jax_enable_x64`` flag by default: when 64-bit mode is on
arrays are built as float64, otherwise float32. Hybrid precision is off unless
the default device cannot run float64, or the caller opts in with
:func:`enable_hybrid_precision`. A Mac GPU that is merely visible beside a CPU
default device does not rewrite mesh dtype. Apple GPUs cannot run float64, so
the hybrid path keeps wavelengths and Doppler shifts in float64 and builds
meshes in float32. Wavelength-conditioned aemu bundles need the float64
wavelength path; the network itself runs in float32.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np

_hybrid_precision = False
_hybrid_warning_issued = False
_float64_support_cache = {}
_mac_gpu_cache = None


def _mac_gpu_present():
    """Return whether a Metal / jax-graft device is visible."""
    global _mac_gpu_cache
    if _mac_gpu_cache is not None:
        return _mac_gpu_cache
    present = False
    for backend in ("mtl", "metal"):
        try:
            if jax.devices(backend):
                present = True
                break
        except RuntimeError:
            continue
    _mac_gpu_cache = present
    return present


def _warn_once(message):
    global _hybrid_warning_issued
    if _hybrid_warning_issued:
        return
    _hybrid_warning_issued = True
    warnings.warn(message, UserWarning, stacklevel=3)


def _default_device():
    """Return the process default device, or ``None`` if none is available."""
    try:
        devices = jax.devices()
    except RuntimeError:
        return None
    return devices[0] if devices else None


def _default_device_cannot_run_float64():
    """Whether the default device is a non-CPU device without float64."""
    device = _default_device()
    if device is None or device.platform == "cpu":
        return False
    if not bool(jax.config.jax_enable_x64):
        return True
    return not device_supports_float64(device)


def _maybe_enable_for_mac_gpu():
    """Turn hybrid precision on when the default device cannot run float64.

    A Mac GPU that is visible beside a CPU default device does not change mesh
    dtype. Call :func:`enable_hybrid_precision` to opt in on that path.
    """
    global _hybrid_precision
    if _hybrid_precision:
        return
    mac_gpu = _mac_gpu_present()
    default_needs_hybrid = _default_device_cannot_run_float64()
    if not mac_gpu and not default_needs_hybrid:
        return
    if not bool(jax.config.jax_enable_x64):
        if mac_gpu or default_needs_hybrid:
            _warn_once(
                "A Mac GPU is visible, but jax_enable_x64 is off. Apple GPUs "
                "cannot run float64, and wavelength-conditioned aemu bundles need "
                "float64 wavelengths. Enable x64 before constructing meshes. "
                "See the precision notes in the SPICE documentation."
            )
        return
    if not default_needs_hybrid:
        _warn_once(
            "A Mac GPU is visible, but the default device is the CPU, so SPICE "
            "left hybrid precision off and meshes stay float64. Call "
            "spice.utils.dtypes.enable_hybrid_precision() to keep meshes "
            "float32, encode wavelengths on the CPU, and run the float32 "
            "network on the GPU. Both backends must be visible, for example "
            "JAX_PLATFORMS=cpu,mtl. See the precision notes in the SPICE "
            "documentation."
        )
        return
    _hybrid_precision = True
    cpu_note = (
        "Both backends must be visible, for example JAX_PLATFORMS=cpu,mtl."
        if cpu_device() is None
        else "Wavelength encoding stays on the CPU and the float32 network runs on the GPU."
    )
    _warn_once(
        "The default device cannot run float64, so SPICE enabled hybrid "
        "precision: meshes stay float32, while wavelengths and Doppler "
        "shifts stay float64. "
        + cpu_note
        + " See the precision notes in the SPICE documentation."
    )


def hybrid_precision_enabled():
    """Return whether hybrid mesh/wavelength precision is active."""
    _maybe_enable_for_mac_gpu()
    return _hybrid_precision


def enable_hybrid_precision():
    """Use float32 meshes while keeping wavelengths and Doppler shifts in float64.

    SPICE turns this on automatically only when the default device cannot run
    float64. A Mac GPU that is visible beside a CPU default device does not
    enable it; call this function to opt in. Requires ``jax_enable_x64`` so
    float64 wavelength arrays exist. Call this before constructing meshes.
    Wavelength-conditioned aemu bundles still need that 64-bit mode; hybrid
    precision keeps the mesh and the network in float32.

    On a Mac GPU, wavelength encoding stays on the CPU and the float32 network
    runs on the GPU. That path needs both backends visible, for example
    ``JAX_PLATFORMS=cpu,mtl``.
    """
    global _hybrid_precision
    if not bool(jax.config.jax_enable_x64):
        raise ValueError(
            "Hybrid precision needs jax_enable_x64 so wavelengths can stay "
            "float64. Call jax.config.update('jax_enable_x64', True) first."
        )
    _hybrid_precision = True


def disable_hybrid_precision():
    """Restore the default rule that mesh dtype follows ``jax_enable_x64``.

    This does not hide a Mac GPU. The next precision query enables hybrid
    precision again only when the default device still cannot run float64.
    """
    global _hybrid_precision
    _hybrid_precision = False


def float_dtype():
    """Return the mesh and default compute dtype.

    Hybrid precision keeps this at float32. Otherwise it follows
    ``jax_enable_x64``.
    """
    _maybe_enable_for_mac_gpu()
    if _hybrid_precision:
        return jnp.float32
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def np_float_dtype():
    """NumPy counterpart of :func:`float_dtype`."""
    _maybe_enable_for_mac_gpu()
    if _hybrid_precision:
        return np.float32
    return np.float64 if jax.config.jax_enable_x64 else np.float32


def wavelength_dtype():
    """Dtype for wavelength grids and Doppler shifts.

    Float64 whenever ``jax_enable_x64`` is on, including hybrid precision.
    Wavelength-conditioned aemu encodings need that precision.
    """
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def cpu_device():
    """Return the first CPU device, or ``None`` if this process has no CPU backend."""
    try:
        cpus = jax.devices("cpu")
    except RuntimeError:
        return None
    return cpus[0] if cpus else None


def device_supports_float64(device):
    """Return whether ``device`` can execute float64 arithmetic."""
    if not bool(jax.config.jax_enable_x64):
        return False
    key = (str(device.platform), int(device.id))
    cached = _float64_support_cache.get(key)
    if cached is not None:
        return cached
    supported = False
    try:
        value = jax.device_put(jnp.asarray(1.0, dtype=jnp.float64), device)
        result = value + value
        result.block_until_ready()
        supported = result.dtype == jnp.float64
    except Exception:
        supported = False
    _float64_support_cache[key] = supported
    return supported


def _accelerator_devices():
    """Non-CPU devices, including backends that are not the default.

    ``jax.devices()`` reports only the default backend. A process started with
    ``JAX_PLATFORMS=cpu,mtl`` therefore hides the Metal device unless it is
    requested by name.
    """
    devices = []
    seen = set()
    for device in jax.devices():
        if device.platform != "cpu":
            devices.append(device)
            seen.add((device.platform, device.id))
    for backend in ("cuda", "gpu", "rocm", "tpu", "mtl", "metal"):
        try:
            found = jax.devices(backend)
        except RuntimeError:
            continue
        for device in found:
            key = (device.platform, device.id)
            if key not in seen:
                devices.append(device)
                seen.add(key)
    return devices


def float32_accelerator():
    """Return a non-CPU device that cannot run float64, or ``None``."""
    for device in _accelerator_devices():
        if not device_supports_float64(device):
            return device
    return None


def wavelength_offload_enabled():
    """Whether hybrid precision should encode wavelengths on the CPU.

    True when hybrid precision is on, a CPU backend is available, and a
    visible accelerator cannot run float64.
    """
    _maybe_enable_for_mac_gpu()
    if not _hybrid_precision:
        return False
    if cpu_device() is None:
        return False
    return float32_accelerator() is not None


def _leaf_dtype(value):
    dtype = getattr(value, "dtype", None)
    return dtype


def _is_float64_leaf(value):
    dtype = _leaf_dtype(value)
    if dtype is None:
        return False
    try:
        return jnp.dtype(dtype) == jnp.dtype(jnp.float64) or jnp.dtype(dtype) == jnp.dtype(jnp.complex128)
    except Exception:
        return str(dtype) in ("float64", "complex128", "float64", "<class 'numpy.float64'>")


def put_tree(tree, device):
    """Place every array leaf of ``tree`` on ``device``.

    Float64 and complex128 leaves stay on the CPU when ``device`` cannot run
    float64. Orbit tables and wavelength grids use that rule so a Metal copy
    does not create arrays the device cannot execute.
    """
    if device is None:
        return tree
    keep_float64_on_cpu = (
        getattr(device, "platform", None) != "cpu"
        and bool(jax.config.jax_enable_x64)
        and not device_supports_float64(device)
    )
    cpu = cpu_device() if keep_float64_on_cpu else None

    def _put(value):
        if hasattr(value, "dtype") and hasattr(value, "shape"):
            if keep_float64_on_cpu and cpu is not None and _is_float64_leaf(value):
                return jax.device_put(value, cpu)
            return jax.device_put(value, device)
        return value

    return jax.tree.map(_put, tree)


def _leaf_device(value):
    devices = getattr(value, "devices", None)
    if not callable(devices):
        return None
    try:
        found = devices()
    except Exception:
        return None
    if not found:
        return None
    return next(iter(found))


def float64_host_device(tree):
    """Accelerator device when ``tree`` lives where float64 cannot run.

    ``sph_harm_y`` and jaxkd promote work to float64 under x64. Apple GPUs
    cannot run that arithmetic, so callers can move the work to the CPU and
    copy the float32 result back. Returns ``None`` when the tree is already
    on the CPU, x64 is off, no CPU backend is visible, or the values are
    tracers inside a jit.
    """
    if not bool(jax.config.jax_enable_x64):
        return None
    cpu = cpu_device()
    if cpu is None:
        return None
    for leaf in jax.tree.leaves(tree):
        if isinstance(leaf, jax.core.Tracer):
            return None
        device = _leaf_device(leaf)
        if device is None or device.platform == "cpu":
            continue
        if not device_supports_float64(device):
            return device
    return None


def tree_has_tracer(tree):
    """Return whether any leaf of ``tree`` is a JAX tracer."""
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(tree))


def reject_traced_float32_offload(tree, op_name):
    """Raise when a host offload wrapper is traced on a float32-only device.

    Host copies cannot run inside ``jax.jit``. On CPU the traced kernel can
    still execute, so this check is silent there.
    """
    if not tree_has_tracer(tree):
        return
    if _default_device_cannot_run_float64():
        raise RuntimeError(
            f"{op_name} cannot run under jax.jit on a device without float64. "
            "Call the unjitted public function, which copies float64 work to "
            "the CPU, or jit the private kernel while the arrays are already "
            "on the CPU."
        )


def call_with_cpu_float64(fn, *args, **kwargs):
    """Run ``fn`` on the CPU when its inputs sit on a float32-only device."""
    reject_traced_float32_offload((args, kwargs), getattr(fn, "__name__", "This call"))
    source = float64_host_device((args, kwargs))
    if source is None:
        return fn(*args, **kwargs)
    cpu = cpu_device()
    result = fn(*put_tree(args, cpu), **put_tree(kwargs, cpu))
    return put_tree(result, source)


def call_with_cpu_float64_keep_host(fn, *args, **kwargs):
    """Like :func:`call_with_cpu_float64`, but leave the result on the CPU.

    Used for spectra and other float64 outputs that a Mac GPU cannot hold.
    """
    reject_traced_float32_offload((args, kwargs), getattr(fn, "__name__", "This call"))
    source = float64_host_device((args, kwargs))
    if source is None:
        return fn(*args, **kwargs)
    cpu = cpu_device()
    return fn(*put_tree(args, cpu), **put_tree(kwargs, cpu))
