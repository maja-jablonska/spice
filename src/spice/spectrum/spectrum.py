import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import ArrayLike
from jax.scipy.integrate import trapezoid
from typing import Callable, Optional
from spice.models import MeshModel
import math
import warnings
from functools import partial
from spice.spectrum.utils import ERG_S_TO_W
from spice.spectrum.filter import Filter
from spice.spectrum.wavelength_coverage import warn_if_outside_emulator_range, warn_if_passband_uncovered
from spice.constants import C_KM_S, SOLAR_RAD_CM
from spice.utils.dtypes import hybrid_precision_enabled, wavelength_dtype

from jaxtyping import Array, Float

# Surface elements evaluated per jit-compiled chunk. This is a *compile-time*
# width: the intensity function is vmapped this wide and inlined into the scan
# body, so the cost of raising it is paid in tracing/compilation, not runtime.
# For a cheap closed-form intensity (Blackbody) the value barely matters, but
# for a neural emulator the whole network graph is replicated, and 1024 (the
# value used until 2026-09) did not finish compiling in 20 minutes for an aemu
# transformer bundle. 256 compiles in seconds and is, if anything, marginally
# faster at runtime for Blackbody too (0.609 s vs 0.680 s for 20480 elements x
# 2000 wavelengths), with results identical to 8 significant figures.
DEFAULT_CHUNK_SIZE: int = 256

# Wavelengths per chunk, used only as an upper bound -- see
# ``_resolve_wavelength_chunk_size``. Bounds peak memory for very long grids
# without inflating short ones.
DEFAULT_WAVELENGTH_CHUNK_SIZE: int = 1024


def _resolve_wavelength_chunk_size(wavelengths_chunk_size, n_wavelengths: int) -> int:
    """Wavelength chunk width, defaulting to "never pad beyond the grid".

    The wavelength chunkers pad the grid *up* to a whole number of chunks
    (``n_padding = (-n_wavelengths) % wavelengths_chunk_size``) and evaluate the
    intensity function on the padding too, discarding it afterwards. A fixed
    default therefore made short grids pay for wavelengths they never asked for:
    250 points against the old default of 1024 computed 1024, a 4.1x waste that
    is invisible in the output because the padding is sliced off at the end.

    Passing ``None`` (now the default) resolves to ``min(n_wavelengths, cap)``,
    so a grid at or under the cap is evaluated exactly once with no padding, and
    a longer one still gets chunked to bound peak memory. An explicit value is
    honoured unchanged.
    """
    if wavelengths_chunk_size is None:
        return max(1, min(int(n_wavelengths), DEFAULT_WAVELENGTH_CHUNK_SIZE))
    return int(wavelengths_chunk_size)


C: float = C_KM_S  # km/s
SOL_RAD_CM = SOLAR_RAD_CM  # cm


def _as_synthesis_wavelengths(log_wavelengths):
    """Keep hybrid-precision synthesis wavelengths in the float64 wavelength dtype.

    A float32 grid has already lost the digits that wavelength-conditioned aemu
    encodings need, so the cast cannot recover them. Warn in that case.
    """
    wavelengths = jnp.asarray(log_wavelengths)
    if not hybrid_precision_enabled():
        return wavelengths
    target = wavelength_dtype()
    if wavelengths.dtype != target:
        warnings.warn(
            "Hybrid precision keeps synthesis wavelengths in float64. The "
            "supplied grid was float32, so digits lost before this call cannot "
            "be recovered. Build the wavelength grid after enabling x64.",
            stacklevel=3,
        )
        wavelengths = wavelengths.astype(target)
    return wavelengths

# Map an OBSERVED wavelength (in Angstroms) to the REST-frAME wavelength at
# which the emitter's spectrum must be sampled: lambda_rest = lambda_obs / (1 + vrad/C).
# vrad is in km/s (positive = receding, matching ``MeshModel.los_velocities``),
# C is speed of light in km/s. A receding patch therefore imprints its rest-frame
# features redward of their rest wavelengths (lambda_obs = lambda_rest * (1 + vrad/C)).
# Promote the velocity to the wavelength dtype before the shift. Computing
# ``vrad / C`` in float32 and casting afterwards loses the wavelength precision
# that wavelength-conditioned aemu bundles need. Matching dtypes also keeps the
# two ``lax.cond`` branches in agreement when mesh state and wavelengths differ.
def apply_vrad(x, vrad):
    x = jnp.asarray(x)
    vrad = jnp.asarray(vrad, dtype=x.dtype)
    return x / (1.0 + vrad / C)


def apply_vrad_log(x, vrad):
    x = jnp.asarray(x)
    vrad = jnp.asarray(vrad, dtype=x.dtype)
    return x - jnp.log10(vrad / C + 1.0)
# Vectorized version that applies Doppler shift to all wavelengths for each velocity
v_apply_vrad = jax.jit(jax.vmap(apply_vrad, in_axes=(None, 0)))

# Vectorized version that applies Doppler shift to log wavelengths
# Input shapes: x (n_wavelengths,), vrad (n_vertices,)
# Output shape: (n_vertices, n_wavelengths)
v_apply_vrad_log = jax.jit(jax.vmap(apply_vrad_log, in_axes=(None, 0), out_axes=0))


@partial(jax.jit, static_argnums=(0, 6))
def __spectrum_flash_sum(intensity_fn,
                         log_wavelengths,
                         areas,
                         mus,
                         vrads,
                         parameters,
                         chunk_size: int,
                         disable_doppler_shift: bool = False):
    '''
    Each surface element has a vector of parameters (mu, LOS velocity, etc)
    Some of these parameters are the flux model's input
    '''

    # Just the 1D case for now
    n_areas = areas.shape[0]
    n_parameters = parameters.shape[-1]

    # (0, 0, 0)
    v_intensity = jax.vmap(intensity_fn, in_axes=(0, 0, 0))

    n = math.ceil(n_areas / chunk_size)

    def chunk_scanner(carries, x):
        chunk_idx, atmo_sum = carries

        k_chunk_sizes = min(chunk_size, n_areas)

        # (CHUNK_SIZE, 1)
        a_chunk = lax.dynamic_slice(areas,
                                    (chunk_idx,),
                                    (k_chunk_sizes,))

        # (CHUNK_SIZE, 1)
        m_chunk = lax.dynamic_slice(mus,
                                    (chunk_idx,),
                                    (k_chunk_sizes,))

        # (CHUNK_SIZE, 1)
        vrad_chunk = lax.dynamic_slice(vrads,
                                       (chunk_idx,),
                                       (k_chunk_sizes,))
        # (CHUNK_SIZE, n_parameters)
        p_chunk = lax.dynamic_slice(parameters,
                                    (chunk_idx, 0),
                                    (k_chunk_sizes, n_parameters))

        # The checkpoint sits INSIDE the cond branch, not around the scan body:
        # a lax.cond inside a checkpointed body is not rematerialised, so the
        # backward pass keeps every chunk's network activations (60 GB on an
        # A100 for 1800 elements x 2000 wavelengths, vs 27 GB this way).
        @partial(jax.checkpoint, prevent_cse=False)
        def evaluate_chunk(_):
            # Shape: (CHUNK_SIZE, log_wavelengths)
            shifted_log_wavelengths = jax.lax.cond(disable_doppler_shift,
                                                   lambda lv, _: jnp.repeat(lv[jnp.newaxis, :], chunk_size, axis=0),
                                                   v_apply_vrad_log,
                                                   log_wavelengths, vrad_chunk)

            # atmosphere_mul is the spectrum simulated for the corresponding wavelengths and optionally given parameters of mu, logg, and T.
            # It is then multiplied by the observed area to scale the contributions of spectra chunks

            # Shape: (n_vertices, 2, n_wavelengths)
            # Areas should be rescaled by mus
            # 2 corresponds to the two components: continuum and full spectrum with lines
            # n_wavelengths, n_verices, 2 (continuum+spectrum), 1

            # shifted_log_wavelengths (CHUNK_SIZE, n_wavelengths)
            # m_chunk (CHUNK_SIZE)
            # p_chunk (CHUNK_SIZE, n_parameters)
            v_in = v_intensity(shifted_log_wavelengths,  # (n,)
                               m_chunk[:, jnp.newaxis],
                               p_chunk)
            atmosphere_mul = jnp.multiply(
                (a_chunk)[:, jnp.newaxis, jnp.newaxis],
                v_in)
            return jnp.sum(atmosphere_mul, axis=0).astype(atmo_sum.dtype)

        # A chunk whose every element has zero projected area (far hemisphere,
        # occluded faces, chunk padding) contributes nothing, so don't pay for
        # ``intensity_fn`` on it. For a single star half the mesh is invisible,
        # and ``_simulate_observed_flux_impl`` orders visible elements first so
        # those elements collect into whole chunks that this cond skips. Under
        # an outer vmap the cond lowers to a select and both branches run --
        # still correct, just without the saving.
        chunk_sum = lax.cond(jnp.any(a_chunk > 0),
                             evaluate_chunk,
                             lambda _: jnp.zeros_like(atmo_sum),
                             operand=None)
        new_atmo_sum = atmo_sum + chunk_sum

        return (chunk_idx + k_chunk_sizes, new_atmo_sum), chunk_idx+k_chunk_sizes

    # Return (2, n_vertices) for continuum and spectrum with lines
    (_, out), _ = lax.scan(
        chunk_scanner,
        init=(0, jnp.zeros((log_wavelengths.shape[-1], 2))),
        xs=None,
        length=n)
    return out


@partial(jax.jit, static_argnums=(0, 6, 7))
def __spectrum_flash_sum_with_padding(intensity_fn,
                         log_wavelengths,
                         areas,
                         mus,
                         vrads,
                         parameters,
                         chunk_size: int,
                         wavelengths_chunk_size: int,
                         disable_doppler_shift: bool = False):
    n_padding = (-log_wavelengths.shape[0]) % wavelengths_chunk_size
    log_wavelengths_padded = jnp.pad(log_wavelengths, (0, n_padding), mode='constant', constant_values=0)
    # Reshape padded wavelengths into chunks
    wavelength_chunks = log_wavelengths_padded.reshape(-1, wavelengths_chunk_size)
    
    def scan_fn(carry, chunk):
        result = __spectrum_flash_sum(intensity_fn,
                                    chunk, 
                                    areas,
                                    mus,
                                    vrads,
                                    parameters,
                                    chunk_size,
                                    disable_doppler_shift)
        return carry, result

    _, results = lax.scan(scan_fn,
                         None,
                         wavelength_chunks)
    return results.reshape(-1, 2)


@partial(jax.jit, static_argnums=(1,))
def _adjust_dim(x: ArrayLike, chunk_size: int) -> ArrayLike:
    """Pad the leading dimension so ``x`` can be chunked evenly.

    The padding size is the smallest number that makes ``x.shape[0]`` divisible by
    ``chunk_size``.  When ``x`` already fits into an integer number of chunks no
    padding is appended.  One-dimensional arrays (areas, μs, velocities) are
    padded with zeros so the additional entries contribute nothing to the
    spectrum.  Higher dimensional arrays (e.g. the per-face parameter vectors)
    are padded by repeating the final valid row so that intensity evaluators do
    not see unphysical zeros that could lead to NaNs before the zero-area mask
    is applied.
    """

    pad_len = (-x.shape[0]) % chunk_size
    pad_shape = (pad_len, *x.shape[1:])
    zero_pad = jnp.zeros(pad_shape, dtype=x.dtype)
    repeated_pad = jnp.broadcast_to(x[-1][jnp.newaxis, ...], pad_shape)
    pad_values = lax.cond(x.ndim == 1,
                            lambda __: zero_pad,
                            lambda __: repeated_pad,
                            operand=None)
    return jnp.concatenate([x, pad_values], axis=0)


# TODO: think: change to simulate_observed_monochromatic_flux?
@partial(jax.jit, static_argnums=(0, 4, 5))
def _simulate_observed_flux_impl(intensity_fn,
                                 m: MeshModel,
                                 log_wavelengths,
                                 distance: float,
                                 chunk_size: int,
                                 wavelengths_chunk_size: int,
                                 disable_doppler_shift: bool):
    # Put the elements that actually contribute first. Far-side and occluded
    # elements have zero cast area; grouping them at the end lets
    # ``__spectrum_flash_sum`` skip whole chunks of them instead of running
    # ``intensity_fn`` on half the mesh for nothing. The disc sum is order
    # independent and the permutation is a plain gather, so jit/grad are unaffected.
    areas = m.visible_cast_areas
    order = jnp.argsort(jnp.where(areas > 0, 0, 1), stable=True)
    # `visible_cast_areas` is already in R_sun^2 (cast_vertices come from
    # `vertices * radius` with no later normalisation), so the prefactor below
    # is just the dimensionless solid-angle dilution (R_sun/pc)^2 / d_pc^2.
    return jnp.nan_to_num(__spectrum_flash_sum_with_padding(intensity_fn,
                                               log_wavelengths,
                                               _adjust_dim(areas[order], chunk_size),
                                               _adjust_dim(jnp.where(m.mus > 0, m.mus, 0.)[order], chunk_size),
                                               _adjust_dim(m.los_velocities[order], chunk_size),
                                               _adjust_dim(m.parameters[order], chunk_size),
                                               chunk_size,
                                               wavelengths_chunk_size,
                                               disable_doppler_shift) * 5.08326693599739e-16 / (
                                      distance ** 2))[:len(log_wavelengths), :]


def simulate_observed_flux(intensity_fn: Callable[[Float[Array, "n_wavelengths"], float, Float[Array, "n_mesh_elements n_parameters"]], Float[Array, "n_wavelengths 2"]],
                           m: MeshModel,
                           log_wavelengths: Float[Array, "n_wavelengths"],
                           distance: float = 10.0,
                           chunk_size: int = DEFAULT_CHUNK_SIZE,
                           wavelengths_chunk_size: Optional[int] = None,
                           disable_doppler_shift: bool = False,
                           ld_law: Optional[str] = None,
                           ld_coeffs: Optional[ArrayLike] = None) -> Float[Array, "n_wavelengths 2"]:
    """Simulate the observed flux from a mesh model.

    This function calculates the observed flux from a mesh model by combining the intensity function,
    mesh geometry, and radiative transfer effects. It accounts for visible areas, viewing angles (mu),
    line-of-sight velocities, and distance effects.

    Args:
        intensity_fn (Callable): Function that computes intensity given wavelengths, mu and parameters
        m (MeshModel): The mesh model containing geometry and physical parameters
        log_wavelengths (Float[Array, "n_wavelengths"]): Log10 wavelengths in Angstroms
        distance (float, optional): Distance to object in parsecs. Defaults to 10.0.
        chunk_size (int, optional): Surface elements per compiled chunk. Defaults to
            ``DEFAULT_CHUNK_SIZE`` (256). Raising it widens the vmap that ``intensity_fn``
            is inlined into, which costs compile time rather than runtime — expensive for
            a neural emulator, immaterial for a closed-form one.
        wavelengths_chunk_size (int, optional): Wavelengths per chunk. Defaults to None,
            meaning ``min(len(log_wavelengths), 1024)`` — the grid is never padded up to a
            larger chunk, which would evaluate ``intensity_fn`` on wavelengths that are
            then discarded.
        disable_doppler_shift (bool, optional): Whether to disable Doppler shift calculations. Defaults to False.
        ld_law (str, optional): Limb-darkening law name passed as the ``ld_law`` kwarg to
            ``intensity_fn``. ``intensity_fn`` must accept ``ld_law``/``ld_coeffs``
            keywords (e.g. the flux-emulator-based implementations in ``spice.spectrum``);
            passing them to a function that does not, such as ``Blackbody().intensity``,
            raises ``TypeError``. The accepted names are those of the intensity function
            (e.g. ``"linear"``, ``"quadratic"``, ``"nonlinear_4"`` for flux emulators).
            Defaults to None (use the function's own default).
        ld_coeffs (ArrayLike, optional): Coefficients for the chosen limb-darkening law,
            passed as the ``ld_coeffs`` kwarg to ``intensity_fn``. Defaults to None.

    Returns:
        Float[Array, "n_wavelengths 2"]: Array containing the computed flux at each wavelength point.
        The two columns are the disc-integrated versions of ``intensity_fn``'s two output
        channels — [flux, continuum] for the grid interpolators; ``Blackbody`` duplicates
        its intensity into both. Units are erg/s/cm^2/Å.
    """
    log_wavelengths = _as_synthesis_wavelengths(log_wavelengths)
    warn_if_outside_emulator_range(intensity_fn, log_wavelengths)
    if ld_law is not None or ld_coeffs is not None:
        # ``LdBoundIntensity`` hashes by (intensity_fn, ld_law, coeffs values)
        # so repeat calls with the same LD config hit the existing jit cache
        # entry instead of recompiling every time.
        from spice.spectrum.flux_limb_darkening import LdBoundIntensity
        intensity_fn = LdBoundIntensity(intensity_fn, ld_law, ld_coeffs)

    def _run(intensity_fn, m, log_wavelengths, distance, chunk_size,
             wavelengths_chunk_size, disable_doppler_shift):
        return _simulate_observed_flux_impl(
            intensity_fn, m, log_wavelengths, distance, chunk_size,
            wavelengths_chunk_size, disable_doppler_shift)

    wavelengths_chunk_size = _resolve_wavelength_chunk_size(
        wavelengths_chunk_size, jnp.shape(log_wavelengths)[0])
    from spice.utils.dtypes import call_with_cpu_float64_keep_host, float64_host_device
    if float64_host_device(m) is not None:
        # Wavelength grids stay float64. Finish the spectrum on the CPU.
        return call_with_cpu_float64_keep_host(
            _run, intensity_fn, m, log_wavelengths, distance, chunk_size,
            wavelengths_chunk_size, disable_doppler_shift)
    return _run(intensity_fn, m, log_wavelengths, distance, chunk_size,
                wavelengths_chunk_size, disable_doppler_shift)


@partial(jax.jit, static_argnums=(0, 5))
def __flux_flash_sum(flux_fn,
                     log_wavelengths,
                     areas,
                     vrads,
                     parameters,
                     chunk_size: int,
                     disable_doppler_shift: bool = False):

    # Just the 1D case for now
    n_areas = areas.shape[0]
    n_parameters = parameters.shape[-1]

    v_flux = jax.vmap(flux_fn, in_axes=(0, 0))

    @partial(jax.checkpoint, prevent_cse=False)
    def chunk_scanner(carries, _):
        chunk_idx, atmo_sum = carries

        k_chunk_sizes = min(chunk_size, n_areas)

        # (CHUNK_SIZE, 1)
        a_chunk = lax.dynamic_slice(areas,
                                    (chunk_idx,),
                                    (k_chunk_sizes,))

        # (CHUNK_SIZE, 1)
        vrad_chunk = lax.dynamic_slice(vrads,
                                       (chunk_idx,),
                                       (k_chunk_sizes,))
        # (CHUNK_SIZE, n_parameters)
        p_chunk = lax.dynamic_slice(parameters,
                                    (chunk_idx, 0),
                                    (k_chunk_sizes, n_parameters))

        # Shape: (CHUNK_SIZE, log_wavelengths)
        shifted_log_wavelengths = jax.lax.cond(disable_doppler_shift,
                                               lambda lv, _: jnp.repeat(lv[jnp.newaxis, :], chunk_size, axis=0),
                                               v_apply_vrad_log,
                                               log_wavelengths, vrad_chunk)

        # atmosphere_mul is the spectrum simulated for the corresponding wavelengths and optionally given parameters of mu, logg, and T.
        # It is then multiplied by the observed area to scale the contributions of spectra chunks

        # Shape: (n_vertices, 2, n_wavelengths)
        # Areas should be rescaled by mus
        # 2 corresponds to the two components: continuum and full spectrum with lines
        # n_wavelengths, n_verices, 2 (continuum+spectrum), 1

        # shifted_log_wavelengths (CHUNK_SIZE, n_wavelengths)
        # m_chunk (CHUNK_SIZE)
        # p_chunk (CHUNK_SIZE, n_parameters)
        v_in = v_flux(shifted_log_wavelengths,  # (n,)
                      p_chunk)

        atmosphere_mul = jnp.multiply(
            a_chunk[:, jnp.newaxis, jnp.newaxis],
            v_in)

        new_atmo_sum = atmo_sum + jnp.sum(atmosphere_mul, axis=0)

        return (chunk_idx + k_chunk_sizes, new_atmo_sum), None

    # Return (2, n_vertices) for continuum and spectrum with lines
    (_, out), _ = lax.scan(
        chunk_scanner,
        init=(0, jnp.zeros((log_wavelengths.shape[-1], 2))),
        xs=None,
        length=math.ceil(n_areas / chunk_size))
    return out


@partial(jax.jit, static_argnums=(0, 5, 6))
def __flux_flash_sum_with_padding(intensity_fn,
                         log_wavelengths,
                         areas,
                         vrads,
                         parameters,
                         chunk_size: int,
                         wavelengths_chunk_size: int,
                         disable_doppler_shift: bool = False):
    n_padding = (-log_wavelengths.shape[0]) % wavelengths_chunk_size
    log_wavelengths_padded = jnp.pad(log_wavelengths, (0, n_padding), mode='constant', constant_values=0)
    # Reshape padded wavelengths into chunks
    wavelength_chunks = log_wavelengths_padded.reshape(-1, wavelengths_chunk_size)
    
    def scan_fn(carry, chunk):
        result = __flux_flash_sum(intensity_fn,
                                    chunk,
                                    areas,
                                    vrads,
                                    parameters,
                                    chunk_size,
                                    disable_doppler_shift)
        return carry, result

    _, results = lax.scan(scan_fn,
                         None,
                         wavelength_chunks)
    return results.reshape(-1, 2)


@partial(jax.jit, static_argnums=(0, 3, 4))
def _simulate_monochromatic_luminosity_impl(flux_fn, m: MeshModel, log_wavelengths,
                                            chunk_size: int, wavelengths_chunk_size: int,
                                            disable_doppler_shift: bool):
    return jnp.nan_to_num(__flux_flash_sum_with_padding(flux_fn,
                                           log_wavelengths,
                                           _adjust_dim(m.areas, chunk_size),
                                           _adjust_dim(m.los_velocities, chunk_size),
                                           _adjust_dim(m.parameters, chunk_size),
                                           chunk_size,
                                           wavelengths_chunk_size,
                                           disable_doppler_shift) * jnp.power(m.radius, 2) * 4.8399849e+21)[:len(log_wavelengths), :]


def simulate_monochromatic_luminosity(flux_fn: Callable[[Float[Array, "n_wavelengths"], Float[Array, "n_mesh_elements n_parameters"]], Float[Array, "n_wavelengths 2"]],
                                      m: MeshModel,
                                      log_wavelengths: Float[Array, "n_wavelengths"],
                                      chunk_size: int = DEFAULT_CHUNK_SIZE,
                                      wavelengths_chunk_size: Optional[int] = None,
                                      disable_doppler_shift: bool = False) -> Float[Array, "n_wavelengths 2"]:
    """Simulate the monochromatic luminosity from a mesh model.

    Integrate emergent surface flux over every surface element, scaled to its
    physical area. This uses the full surface, including elements hidden from
    the observer; it optionally samples the flux at Doppler-shifted wavelengths.

    Args:
        flux_fn (Callable[[Float[Array, "n_wavelengths"], Float[Array, "n_mesh_elements n_parameters"]], Float[Array, "n_wavelengths 2"]]): 
            Emergent surface-flux function in erg/s/cm2/Angstrom, taking log10
            wavelengths in Angstroms and one parameter row. It must return two
            channels with shape (n_wavelengths, 2).
        m (MeshModel): The mesh model containing geometry and physical parameters
        log_wavelengths (Float[Array, "n_wavelengths"]): Log10 wavelengths in Angstroms
        chunk_size (int, optional): Surface elements per compiled chunk. Defaults to
            ``DEFAULT_CHUNK_SIZE`` (256); raising it costs compile time, not runtime.
        wavelengths_chunk_size (int, optional): Wavelengths per chunk. Defaults to None,
            meaning ``min(n_wavelengths, 1024)`` so the grid is never padded up.
        disable_doppler_shift (bool, optional): Whether to disable Doppler shift calculations. Defaults to False.

    Returns:
        Float[Array, "n_wavelengths 2"]: Luminosity density in erg/s/Angstrom.
        Both emulator channels are integrated separately; for atmosphere grids
        they are spectrum and continuum, not luminosity and uncertainty.
    """
    # Checked here, outside the jit: inside it the wavelengths are tracers and
    # the check is skipped (this function used to be jitted and never warned).
    log_wavelengths = _as_synthesis_wavelengths(log_wavelengths)
    warn_if_outside_emulator_range(flux_fn, log_wavelengths)
    return _simulate_monochromatic_luminosity_impl(flux_fn,
                                                   m,
                                                   log_wavelengths,
                                                   chunk_size,
                                                   _resolve_wavelength_chunk_size(
                                                       wavelengths_chunk_size,
                                                       jnp.shape(log_wavelengths)[0]),
                                                   disable_doppler_shift)


def luminosity(flux_fn: Callable[[Float[Array, "n_wavelengths"], Float[Array, "n_mesh_elements n_parameters"]], Float[Array, "n_wavelengths 2"]],
               model: MeshModel,
               wavelengths: Float[Array, "n_wavelengths"],
               chunk_size: int = DEFAULT_CHUNK_SIZE,
               wavelengths_chunk_size: Optional[int] = None) -> float:
    """Integrate luminosity over the supplied wavelength range.

    Integrate the first monochromatic-luminosity channel using the trapezoidal
    rule, with wavelengths in Angstroms and density in erg/s/Angstrom. The
    result approximates a bolometric luminosity only when the wavelength range
    captures essentially all of the emitted energy.

    Args:
        flux_fn (Callable[[Float[Array, "n_wavelengths"], Float[Array, "n_mesh_elements n_parameters"]], Float[Array, "n_wavelengths 2"]]):
            Emergent surface-flux function in erg/s/cm2/Angstrom, taking log10
            wavelengths in Angstroms and one parameter row. It must return two
            channels with shape (n_wavelengths, 2).
        model (MeshModel): The mesh model containing geometry and physical parameters
        wavelengths (Float[Array, "n_wavelengths"]): Increasing linear wavelengths [Angstrom]
        chunk_size (int, optional): Surface elements per compiled chunk. Defaults to
            ``DEFAULT_CHUNK_SIZE`` (256); raising it costs compile time, not runtime.
        wavelengths_chunk_size (int, optional): Wavelengths per chunk. Defaults to None,
            meaning ``min(n_wavelengths, 1024)`` so the grid is never padded up.

    Returns:
        float: Luminosity integrated over the supplied wavelength range [erg/s]
    """
    # checked here, outside the jit: inside it the wavelengths are tracers
    wavelengths = _as_synthesis_wavelengths(wavelengths)
    warn_if_outside_emulator_range(flux_fn, jnp.log10(wavelengths))
    return _luminosity_impl(flux_fn, model, wavelengths, chunk_size, wavelengths_chunk_size)


@partial(jax.jit, static_argnums=(0, 3, 4))
def _luminosity_impl(flux_fn, model, wavelengths, chunk_size=DEFAULT_CHUNK_SIZE, wavelengths_chunk_size=None):
    log_wavelengths = jnp.log10(wavelengths)
    flux = jnp.nan_to_num(_simulate_monochromatic_luminosity_impl(
        flux_fn, model, log_wavelengths, chunk_size,
        _resolve_wavelength_chunk_size(wavelengths_chunk_size, jnp.shape(log_wavelengths)[0]),
        False))
    return trapezoid(y=flux[:, 0], x=wavelengths)


@jax.jit
def filter_responses(wavelengths: ArrayLike, sample_wavelengths: ArrayLike, sample_responses: ArrayLike) -> ArrayLike:
    """Transmission at ``wavelengths``; zero outside the tabulated range.

    Bare ``jnp.interp`` clamps to the edge values, which gave a curve that does
    not end at 0 (e.g. ``Bolometric``) full transmission everywhere.
    """
    return jnp.interp(wavelengths, sample_wavelengths, sample_responses, left=0.0, right=0.0)


# TODO: rename to observed passband luminosity? how to name it so that it's consistent???
# Let's rename it to obseved_passband_flux
# later let's have AB_observed_passband_magnitude

# If we set the transmission curve to be 1.0 for all wavelengths, we get the bolometric flux (NOT MONochormatic anymore)

@partial(jax.jit, static_argnums=(0,))
def __AB_passband_luminosity_photonic(filter: Filter,
                                      wavelengths: Float[Array, "n_wavelengths"],
                                      observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the AB magnitude in a given filter passband.

    This function computes the AB magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the AB magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: AB magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    
    # Integrate in Angstroms; the AB zero point uses c in cm/s, hence 1e-8.
    return -2.5 * jnp.log10(
            1e-8 * trapezoid(x=wavelengths, y=wavelengths * observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=transmission_responses / wavelengths)
        ) + filter.AB_zeropoint
    
    
@partial(jax.jit, static_argnums=(0,))
def __AB_passband_luminosity_photonic_gaia(filter: Filter,
                                           wavelengths: Float[Array, "n_wavelengths"],
                                           observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the AB magnitude in a given filter passband.

    This function computes the AB magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the AB magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: AB magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    # Montegriffo (2023)
    # P_A/(10^9 h*c) * int(lambda * f_lambda * T_zeta dlambda)
    
    nm_lambda = wavelengths/10.
    watt_flux = 1e-2 * observed_flux  # erg/s/cm^2/Angstrom -> W/m^2/nm

    return -2.5 * jnp.log10(3663830098681164.5* 
            trapezoid(x=nm_lambda, y=nm_lambda * watt_flux * transmission_responses)
    ) + filter.AB_zeropoint

@partial(jax.jit, static_argnums=(0,))
def __AB_passband_luminosity_non_photonic(filter: Filter,
                                          wavelengths: Float[Array, "n_wavelengths"],
                                          observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the AB magnitude in a given filter passband.

    This function computes the AB magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the AB magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: AB magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)

    # Integrate in Angstroms; the AB zero point uses c in cm/s, hence 1e-8.
    return -2.5 * jnp.log10(
            1e-8 * trapezoid(x=wavelengths, y=observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=transmission_responses / wavelengths**2)
    ) + filter.AB_zeropoint
    
    
def AB_passband_luminosity(filter: Filter,
                           wavelengths: Float[Array, "n_wavelengths"],
                           observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the AB magnitude in a given filter passband.

    This function computes the AB magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the AB magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: AB magnitude in the filter passband [mag]
    """
    warn_if_passband_uncovered(filter, wavelengths)
    if 'gaia' in filter.name.lower():
        return __AB_passband_luminosity_photonic_gaia(filter, wavelengths, observed_flux)
    elif filter.non_photonic:
        return __AB_passband_luminosity_non_photonic(filter, wavelengths, observed_flux)
    else:
        return __AB_passband_luminosity_photonic(filter, wavelengths, observed_flux)


@partial(jax.jit, static_argnums=(0,))
def __ST_passband_luminosity_non_photonic(filter: Filter,
                                          wavelengths: Float[Array, "n_wavelengths"],
                                          observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the ST magnitude in a given filter passband.

    This function computes the ST magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the ST magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: ST magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    
    return -2.5 * jnp.log10(
            trapezoid(x=wavelengths, y=observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=transmission_responses)
        ) + filter.ST_zeropoint
    
    
@partial(jax.jit, static_argnums=(0,))
def __ST_passband_luminosity_photonic(filter: Filter,
                                      wavelengths: Float[Array, "n_wavelengths"],
                                      observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the ST magnitude in a given filter passband.

    This function computes the ST magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the ST magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: ST magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    
    return -2.5 * jnp.log10(
            trapezoid(x=wavelengths, y=wavelengths * observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=wavelengths * transmission_responses)
        ) + filter.ST_zeropoint
    
    
def ST_passband_luminosity(filter: Filter,
                           wavelengths: Float[Array, "n_wavelengths"],
                           observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the ST magnitude in a given filter passband.

    This function computes the ST magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the ST magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: ST magnitude in the filter passband [mag]
    """
    if 'gaia' in filter.name.lower():
        raise ValueError("Gaia filters are not supported for ST magnitude calculations.")
    warn_if_passband_uncovered(filter, wavelengths)
    if filter.non_photonic:
        return __ST_passband_luminosity_non_photonic(filter, wavelengths, observed_flux)
    else:
        return __ST_passband_luminosity_photonic(filter, wavelengths, observed_flux)


@partial(jax.jit, static_argnums=(0,))
def __Vega_passband_luminosity_photonic_gaia(filter: Filter,
                                             wavelengths: Float[Array, "n_wavelengths"],
                                             observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the Vega magnitude in a given filter passband.

    This function computes the Vega magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the Vega magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: Vega magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    # Montegriffo (2023)
    # P_A/(10^9 h*c) * int(lambda * f_lambda * T_zeta dlambda)
    
    nm_lambda = wavelengths/10.
    watt_flux = 1e-2 * observed_flux  # erg/s/cm^2/Angstrom -> W/m^2/nm

    return -2.5 * jnp.log10(3663830098681164.5* 
            trapezoid(x=nm_lambda, y=nm_lambda * watt_flux * transmission_responses)
    ) + filter.Vega_zeropoint

    
@partial(jax.jit, static_argnums=(0,))
def __Vega_passband_luminosity_non_photonic(filter: Filter,
                                            wavelengths: Float[Array, "n_wavelengths"],
                                            observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the Vega magnitude in a given filter passband.

    This function computes the Vega magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the Vega magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: Vega magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    
    return -2.5 * jnp.log10(
            trapezoid(x=wavelengths, y=observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=transmission_responses)
        ) + filter.Vega_zeropoint

@partial(jax.jit, static_argnums=(0,))
def __Vega_passband_luminosity_photonic(filter: Filter,
                                        wavelengths: Float[Array, "n_wavelengths"],
                                        observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the Vega magnitude in a given filter passband.

    This function computes the Vega magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the Vega magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: Vega magnitude in the filter passband [mag]
    """
    transmission_responses = filter.filter_responses_for_wavelengths(wavelengths)
    
    return -2.5 * jnp.log10(
            trapezoid(x=wavelengths, y=wavelengths * observed_flux * transmission_responses) /
            trapezoid(x=wavelengths, y=wavelengths * transmission_responses)
        ) + filter.Vega_zeropoint


def Vega_passband_luminosity(filter: Filter,
                             wavelengths: Float[Array, "n_wavelengths"],
                             observed_flux: Float[Array, "n_wavelengths"]) -> float:
    """Calculate the Vega magnitude in a given filter passband.

    This function computes the Vega magnitude by integrating the observed flux weighted by
    the filter transmission function and comparing to the Vega magnitude zero point.

    Args:
        filter (Filter): Filter object containing the transmission curve
        wavelengths (Float[Array, "n_wavelengths"]): Wavelength points [Angstrom]
        observed_flux (Float[Array, "n_wavelengths"]): Observed flux at each wavelength point
            [erg/s/cm^2/Å]

    Returns:
        float: Vega magnitude in the filter passband [mag]
    """
    warn_if_passband_uncovered(filter, wavelengths)
    if filter.Vega_zeropoint is None:
        if filter.AB_to_Vega_offset is not None:
            # Systems defined as an offset from AB (Bessell & Murphy 2012).
            return AB_passband_luminosity(filter, wavelengths, observed_flux) + filter.AB_to_Vega_offset
        raise ValueError("Vega zeropoint is not set for this filter.")
    
    if 'gaia' in filter.name.lower():
        return __Vega_passband_luminosity_photonic_gaia(filter, wavelengths, observed_flux)
    elif filter.non_photonic:
        return __Vega_passband_luminosity_non_photonic(filter, wavelengths, observed_flux)
    else:
        return __Vega_passband_luminosity_photonic(filter, wavelengths, observed_flux)


@jax.jit
def absolute_bol_luminosity(luminosity: float) -> float:
    """Calculate the absolute bolometric magnitude from a given luminosity.

    This function converts a bolometric luminosity in erg/s to an absolute bolometric
    magnitude using M_bol = -2.5 * log10(L / W) + 71.1974. The input is
    converted from erg/s to watts before applying this bolometric zero point.

    Args:
        luminosity (float): Total bolometric luminosity [erg/s]

    Returns:
        float: Absolute bolometric magnitude [mag]
    """
    return -2.5 * jnp.log10(luminosity * ERG_S_TO_W) + 71.1974
