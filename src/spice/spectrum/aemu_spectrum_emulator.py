from typing import List, Dict, Any, Callable, Optional, Tuple
from typing_extensions import override
from jaxtyping import ArrayLike
import numpy as np
import jax
import jax.numpy as jnp
import os
import warnings

from spice.spectrum.flux_limb_darkening import apply_flux_limb_darkening
from spice.spectrum.solar_parameters import SOLAR_PARAMETERS, solar_value
from spice.spectrum.spectrum_emulator import SpectrumEmulator
from spice.utils.dtypes import hybrid_precision_enabled, wavelength_dtype, wavelength_offload_enabled


def _lazy_import_astro_emulators_toolkit():
    try:
        import astro_emulators_toolkit
    except ImportError as e:
        raise ValueError(
            "astro_emulators_toolkit is required for this functionality but is "
            "not installed. Install via the optional extra declared in "
            "pyproject.toml: `pip install \"stellar-spice[aemu]\"`."
        ) from e
    try:
        from astro_emulators_toolkit.emulator_runtime import (
            apply_jax_runtime,
            make_frozen_apply_runtime,
        )
    except ImportError as e:
        raise ImportError(
            "astro_emulators_toolkit is installed but failed to import "
            "(commonly a flax/JAX version mismatch — newer flax.nnx requires "
            "jax._src.core.mutable_array, added in JAX 0.4.34). Original "
            f"error: {e}"
        ) from e
    return astro_emulators_toolkit, apply_jax_runtime, make_frozen_apply_runtime


aemu, _apply_jax_runtime, _make_frozen_apply_runtime = _lazy_import_astro_emulators_toolkit()


# Known-bad bundle revisions: loading one of these silently produces wrong
# science, so refuse rather than warn. Keys are HF repo ids; values map a
# revision hash to why it is rejected.
REJECTED_BUNDLE_REVISIONS: Dict[str, Dict[str, str]] = {
    "RozanskiT/TPayne-spice-harps": {
        "bcc8a6e7f4367857132ebf0b72d1c1d4580db9c9":
            "memorized its 250 K MARCS training grid instead of interpolating: "
            "output is piecewise-constant in Teff with ~20% jumps at the node "
            "midpoints (5375/5625/5875/6125 K). Superseded by revision 3df764e, "
            "which takes marcs_teff directly and varies smoothly.",
    },
}


def _reject_known_bad_revision(name: str, emulator: "aemu.Emulator") -> None:
    """Raise if ``emulator`` was loaded from a revision known to be wrong.

    ``from_pretrained`` resolves ``main`` when the hub is reachable, but on an
    offline node it can fall back to *any* cached snapshot -- including the
    superseded one, which stays in the cache indefinitely. The failure is silent
    and the resulting spectra look plausible, so check explicitly.
    """
    # Check every rejected revision against both the requested name and the
    # resolved path: a bundle can be loaded by repo id OR by a direct path to a
    # cached snapshot (which carries no repo id but does carry the hash), and
    # both routes must be blocked.
    candidates = [str(name)]
    for attr in ("bundle_path", "path", "local_dir", "_local_dir", "source"):
        candidates.append(str(getattr(emulator, attr, "") or ""))
    for repo, bad in REJECTED_BUNDLE_REVISIONS.items():
        for revision, reason in bad.items():
            if not any(revision in c for c in candidates):
                continue
            resolved = next((c for c in candidates if revision in c), str(name))
            raise ValueError(
                f"{repo} revision {revision[:7]} is known to be broken: {reason}\n"
                f"Loaded from: {resolved}\n"
                "Fetch the current revision (needs network access), or delete "
                "that snapshot from the astro_emulators_toolkit cache."
            )


def _load_emulator(name: str, revision: Optional[str] = None) -> "aemu.Emulator":
    """Load an :class:`aemu.Emulator` from ``name``.

    Accepts either a local bundle directory (loaded with ``Emulator.from_bundle``)
    or a Hugging Face repo id (loaded with ``Emulator.from_pretrained``, at
    ``revision`` -- a tag such as ``"v1.2.0"``, branch or commit hash -- when given). The
    older code path only supported the latter, which broke when ``name`` was a
    path to a bundle produced by a local training run.

    Bundle revisions listed in :data:`REJECTED_BUNDLE_REVISIONS` are refused --
    see :func:`_reject_known_bad_revision`.
    """
    try:
        is_dir = os.path.isdir(name)
    except (TypeError, ValueError):
        is_dir = False
    if is_dir:
        if revision is not None:
            raise ValueError(f"revision={revision!r} applies to a Hugging Face repo id, "
                             f"but {name!r} is a local bundle directory.")
        emulator = aemu.Emulator.from_bundle(name)
        _reject_known_bad_revision(name, emulator)
        return emulator
    if revision is None:
        emulator = aemu.Emulator.from_pretrained(name)
    else:
        emulator = aemu.Emulator.from_pretrained(name, revision=revision)
    _reject_known_bad_revision(name, emulator)
    return emulator


def _affine_section_of_combined(combined: Any, side: str) -> Optional[Dict[str, Any]]:
    """Extract the input- or output-side affine block from a *combined*
    ``reference_scaling`` block whose ``min_tree`` / ``max_tree`` are nested by
    section (``{"inputs": {...}, "outputs": {...}}``). Returns ``None`` when the
    block is absent or not laid out this way."""
    if not isinstance(combined, dict):
        return None
    min_tree = combined.get("min_tree")
    max_tree = combined.get("max_tree")
    if not isinstance(min_tree, dict) or not isinstance(max_tree, dict):
        return None
    side_min = min_tree.get(side)
    side_max = max_tree.get(side)
    if not isinstance(side_min, dict) or not isinstance(side_max, dict):
        return None
    block: Dict[str, Any] = {"min_tree": side_min, "max_tree": side_max}
    for key in ("kind", "parametrization"):
        value = combined.get(key)
        if value is not None:
            block[key] = value
    return block


def _affine_reference_scaling(emulator: "aemu.Emulator", side: str) -> Optional[Dict[str, Any]]:
    """Return ``{"min_tree": ..., "max_tree": ...}`` affine reference scaling for
    ``side`` (``"inputs"`` / ``"outputs"``), tolerating the toolkit versions we
    support:

    * older bundles expose split top-level ``reference_scaling_inputs`` /
      ``reference_scaling_outputs`` blocks (and the ``Emulator`` surfaces them
      as attributes);
    * newer bundles keep a single ``reference_scaling`` block whose
      ``min_tree`` / ``max_tree`` are nested by section.

    Falls back to reading the raw ``emulator.spec`` if the convenience
    attributes are missing entirely. Returns ``None`` when nothing usable is
    found (callers already treat ``None`` as "bundle declares no scaling").
    """
    block = getattr(emulator, f"reference_scaling_{side}", None)
    if isinstance(block, dict) and isinstance(block.get("min_tree"), dict) and isinstance(block.get("max_tree"), dict):
        return block

    section = _affine_section_of_combined(getattr(emulator, "reference_scaling", None), side)
    if section is not None:
        return section

    spec = getattr(emulator, "spec", None)
    if isinstance(spec, dict):
        block = spec.get(f"reference_scaling_{side}")
        if isinstance(block, dict) and isinstance(block.get("min_tree"), dict) and isinstance(block.get("max_tree"), dict):
            return block
        section = _affine_section_of_combined(spec.get("reference_scaling"), side)
        if section is not None:
            return section
    return None


def _input_domain_param_bounds(emulator: "aemu.Emulator", which: str) -> Optional[ArrayLike]:
    """Return the ``parameters`` leaf of ``input_domain`` ``{which}_tree``
    (``which`` is ``"min"`` / ``"max"``), tolerating both the flat
    (``{"parameters": ...}``) and section-nested (``{"inputs": {"parameters": ...}}``)
    layouts. Returns ``None`` if the bundle declares no such bounds."""
    domain = getattr(emulator, "input_domain", None)
    if not isinstance(domain, dict):
        return None
    tree = domain.get(f"{which}_tree")
    if not isinstance(tree, dict):
        return None
    if "parameters" in tree:
        return tree["parameters"]
    inputs = tree.get("inputs")
    if isinstance(inputs, dict) and "parameters" in inputs:
        return inputs["parameters"]
    return None


def _bundle_wavelength_range(emulator: "aemu.Emulator") -> Optional[Tuple[float, float]]:
    """``(min, max)`` [Angstrom] of the spectra a bundle was trained on.

    Wavelength-conditioned bundles record their training grid in the extras as
    ``source_log10_wavelength`` (or ``source_wavelength``); fixed-grid flux
    bundles as ``wavelength_angstrom``. Returns None when none is recorded."""
    extras = getattr(emulator, "bundle_extras", None) or {}
    for key, is_log in (("source_log10_wavelength", True), ("source_wavelength", False),
                        ("wavelength_angstrom", False)):
        try:
            values = np.asarray(extras.get(key, []), dtype=np.float64).ravel()
        except (TypeError, ValueError):      # an unresolved sidecar reference rather than an array
            continue
        values = values[np.isfinite(values)]
        if values.size:
            lo, hi = float(values.min()), float(values.max())
            return (10.0 ** lo, 10.0 ** hi) if is_log else (lo, hi)
    return None


def _np_parameter_helper(interpolator, parameter_values: Dict[str, Any] = None) -> ArrayLike:
    # Use ``is None`` / dict-empty check explicitly: ``if not parameter_values``
    # raises on multi-element numpy arrays ("truth value is ambiguous").
    if parameter_values is None or (isinstance(parameter_values, dict) and not parameter_values):
        parameter_values = SOLAR_PARAMETERS

    if isinstance(parameter_values, dict):
        names = interpolator.stellar_parameter_names
        if parameter_values is not SOLAR_PARAMETERS:
            from .parameters import resolve_parameter_names
            parameter_values = resolve_parameter_names(parameter_values, names)
        parameter_values = dict(parameter_values)
        parameters = np.array([parameter_values.get(name, solar_value(name)) for name in names])
        for i, name in enumerate(names):
            if name in parameter_values:
                parameters[i] = parameter_values[name]
    else:
        parameters = np.array(parameter_values)

    if not (np.all(parameters >= interpolator.min_stellar_parameters) and np.all(parameters <= interpolator.max_stellar_parameters)):
        warnings.warn("Parameters outside the source's bounds: grid interpolators clamp to the "
                      "nearest edge node, neural emulators extrapolate beyond their training range.")

    return parameters


class AemuSpectrumEmulator(SpectrumEmulator[ArrayLike]):
    """Base wrapper around a loaded ``aemu.Emulator`` (``astro-emulators-toolkit``).

    Provides what every bundle layout shares: the parameter contract
    (:attr:`stellar_parameter_names` = the bundle's input channels without
    ``mu``; :attr:`min_stellar_parameters` / :attr:`max_stellar_parameters` from
    its input domain; :attr:`wavelength_range` from its extras),
    :meth:`to_parameters`, the bundle's input min-max scaling
    (:meth:`scale_parameters`), and a frozen apply function that runs under
    ``jax.jit`` / ``vmap``. :meth:`flux` and :meth:`intensity` raise
    ``NotImplementedError``: subclass it to define the forward pass for a new
    layout, or use :class:`IntensityPretrainedAemuSpectrumEmulator` /
    :class:`FluxPretrainedAemuSpectrumEmulator` for the two published ones.

    Args:
        emulator: An already-loaded ``aemu.Emulator``.
    """

    def __init__(self, emulator: aemu.Emulator):
        self._emulator = emulator
        # Input-side affine reference scaling. Newer toolkit builds no longer
        # expose ``Emulator.reference_scaling_inputs`` directly (they keep a
        # single ``reference_scaling`` block nested by section), so resolve it
        # tolerantly. ``None`` means the bundle declares no input scaling.
        self.ref = _affine_reference_scaling(emulator, "inputs")
        self._apply: Callable[..., Any] = self._build_frozen_apply(emulator)

    @staticmethod
    def _build_frozen_apply(emulator: "aemu.Emulator") -> Callable[..., Any]:
        # Close over the current params/model_state so the inner apply can run
        # under jax.jit / vmap. Going through Emulator.predict would force a
        # device->numpy roundtrip that is incompatible with tracing.
        task = emulator._ensure_task()
        post_fn = (
            task.postprocess_pred
            if (task is not None and hasattr(task, "postprocess_pred"))
            else None
        )
        return _make_frozen_apply_runtime(
            graphdef=emulator.graphdef,
            params=emulator.params,
            model_state=emulator.model_state,
            post_fn=post_fn,
            jit=False,
        )

    @property
    def emulator(self) -> aemu.Emulator:
        return self._emulator

    def scale_parameters(self, parameters: ArrayLike) -> Dict[str, ArrayLike]:
        """Min-max scale ``parameters`` into the bundle's training space.

        Returns ``{"parameters": scaled}``, or the parameters unchanged in that
        tree when the bundle declares no input reference scaling.
        """
        # Return a ``{"parameters": ...}`` tree even when the bundle does not
        # advertise reference_scaling_inputs, so callers (notably
        # ``to_parameters``) can uniformly index ``["parameters"]``.
        if self.ref is None:
            return {"parameters": parameters}

        return aemu.normalize_tree(
            {"parameters": parameters},
            self.ref["min_tree"],
            self.ref["max_tree"],
        )

    def _bundle_parameter_names(self) -> List[str]:
        """The full ordered list of input parameter channel names recorded
        on the bundle, including ``mu`` when the bundle is an intensity
        emulator."""
        return list(self.emulator.input_spec['channel_names_tree']['parameters'])

    def _mu_index(self) -> Optional[int]:
        names = self._bundle_parameter_names()
        return names.index('mu') if 'mu' in names else None

    @override
    @property
    def stellar_parameter_names(self) -> List[str]:
        """The bundle's input parameter names, without ``mu``."""
        return [p for p in self._bundle_parameter_names() if p != 'mu']

    @override
    @property
    def min_stellar_parameters(self) -> ArrayLike:
        """Lower bounds of the bundle's input domain, in :attr:`stellar_parameter_names` order."""
        bounds = _input_domain_param_bounds(self.emulator, "min")
        if bounds is None:
            raise ValueError("Bundle does not declare input_domain parameter bounds.")
        bounds = np.asarray(bounds)
        idx = self._mu_index()
        return bounds if idx is None else np.delete(bounds, idx)

    @override
    @property
    def max_stellar_parameters(self) -> ArrayLike:
        """Upper bounds of the bundle's input domain, in :attr:`stellar_parameter_names` order."""
        bounds = _input_domain_param_bounds(self.emulator, "max")
        if bounds is None:
            raise ValueError("Bundle does not declare input_domain parameter bounds.")
        bounds = np.asarray(bounds)
        idx = self._mu_index()
        return bounds if idx is None else np.delete(bounds, idx)

    @override
    @property
    def wavelength_range(self) -> Optional[Tuple[float, float]]:
        """Training wavelength range [Angstrom] recorded in the bundle extras, or None if absent."""
        if not hasattr(self, "_wavelength_range"):
            self._wavelength_range = _bundle_wavelength_range(self.emulator)
        return self._wavelength_range

    def to_parameters(self, parameters: ArrayLike = None) -> ArrayLike:
        """Parameter array ordered as :attr:`stellar_parameter_names`, in natural units.

        Args:
            parameters: A dict of named values (missing names get solar values,
                ``teff`` and ``Teff`` are interchangeable, unknown names raise
                ``ValueError``), or an array already in bundle order. ``None`` or
                an empty dict gives the solar parameters.

        Returns:
            ArrayLike: The parameter vector (or one row per element for 2-D input).
        """
        # Convert a (possibly partial) parameter dict into an ordered array of
        # raw stellar values matching ``stellar_parameter_names``. Scaling to
        # the bundle's training space happens inside ``flux``/``intensity`` via
        # ``scale_parameters``, so callers (and ``MeshModel.parameters``) can
        # always carry the natural-units representation.
        return _np_parameter_helper(self, parameters)

    def flux(self, log_wavelengths: ArrayLike, parameters: ArrayLike) -> ArrayLike:
        raise NotImplementedError

    def intensity(self, log_wavelengths: ArrayLike, mu: float, parameters: ArrayLike) -> ArrayLike:
        """Calculate the intensity for given wavelengths and mus

        Args:
            log_wavelengths (ArrayLike): [log(angstrom)]
            mu (float): cosine of the angle between the star's radius and the line of sight
            parameters (ArrayLike): an array of predefined stellar parameters

        Returns:
            ArrayLike: intensities corresponding to passed wavelengths [erg/s/cm2/angstrom/sr]
        """
        raise NotImplementedError



# Parameter contracts a bundle must expose. The Aug-2026 TPayne-spice-harps
# retrain renamed everything (teff -> marcs_teff etc.); the superseded revision
# is the only one exposing the old names, and ``to_parameters`` silently fills
# unknown names with 0.0, so a stale bundle yields a plausible-looking spectrum
# at meaningless parameters. Check the contract as a second line of defence
# behind the revision pin, since a local bundle dir carries no revision hash.
REQUIRED_BUNDLE_PARAMETERS: Dict[str, str] = {
    "RozanskiT/TPayne-spice-harps": "marcs_teff",
}


class PretrainedAemuSpectrumEmulator(AemuSpectrumEmulator):
    """:class:`AemuSpectrumEmulator` that loads its bundle by name.

    Args:
        name (str): A Hugging Face repo id (loaded with
            ``aemu.Emulator.from_pretrained``) or a local bundle directory
            (``aemu.Emulator.from_bundle``).
        revision (str, optional): Hugging Face tag, branch or commit to load
            (default: the repo's main revision). Not allowed for a local directory.

    Raises:
        ValueError: If ``revision`` is given for a local directory, if the loaded
            revision is a known-broken one, or if the bundle lacks a parameter its
            repo is required to expose.
    """

    def __init__(self, name: str, revision: Optional[str] = None):
        # ``name`` may be a Hugging Face repo id or a local bundle directory;
        # ``revision`` pins a Hugging Face tag, branch or commit (default: main).
        emulator = _load_emulator(name, revision=revision)
        super().__init__(emulator)
        required = REQUIRED_BUNDLE_PARAMETERS.get(name)
        if required is not None and required not in self.stellar_parameter_names:
            raise ValueError(
                f"{name} does not expose {required!r}; its parameters are "
                f"{self.stellar_parameter_names}. This is the signature of a "
                "superseded bundle revision (the pre-Aug-2026 TPayne-spice-harps "
                "used 'teff'/'logg'/'[Fe/H]' with a log10 temperature and "
                "memorized its 250 K training grid). Fetch the current revision."
            )



def _infer_native_wavelengths(emulator: "aemu.Emulator") -> Optional[np.ndarray]:
    """Try to read the emulator's native flux wavelength grid (Angstroms).

    Bundles published with this toolkit usually stash the grid under
    ``bundle_extras["wavelength_angstrom"]``. Fall back to parsing
    ``output_spec.channel_names_tree['flux']`` when channel names are numeric.
    Returns None when nothing usable is found."""
    extras = emulator.bundle_extras or {}
    wave = np.asarray(extras.get("wavelength_angstrom", []), dtype=np.float32)
    if wave.size:
        return wave

    output_spec = emulator.output_spec or {}
    channel_names_tree = output_spec.get('channel_names_tree') or {}
    channels = channel_names_tree.get('flux')
    if not channels:
        return None
    try:
        return np.asarray([float(c) for c in channels], dtype=np.float64)
    except (TypeError, ValueError):
        return None


class FluxPretrainedAemuSpectrumEmulator(PretrainedAemuSpectrumEmulator):
    """Fixed-grid flux bundle: a single ``flux`` output channel sampled on a
    pre-baked wavelength grid stored in ``bundle_extras['wavelength_angstrom']``
    (or, as a fallback, parsed from numeric channel names). Use this for
    bundles like ``RozanskiT/example_bundle``.
    """

    def __init__(
        self,
        name: str,
        native_wavelengths: Optional[ArrayLike] = None,
        revision: Optional[str] = None,
    ):
        super().__init__(name, revision=revision)
        if native_wavelengths is None:
            native_wavelengths = _infer_native_wavelengths(self.emulator)
        if native_wavelengths is None:
            raise ValueError(
                "Could not infer the emulator's native wavelength grid from its "
                "output_spec.channel_names_tree['flux']. Pass native_wavelengths "
                "(Angstroms) explicitly to FluxPretrainedAemuSpectrumEmulator(...)."
            )
        self._native_wavelengths = jnp.asarray(native_wavelengths)

    def _disc_flux(self, log_wavelengths: ArrayLike, parameters: ArrayLike) -> ArrayLike:
        # The bundle's reference_scaling_inputs are applied here so the
        # caller (e.g. ``simulate_observed_flux``) can pass raw stellar
        # parameters per mesh element. ``scale_parameters`` is a no-op when
        # the bundle does not advertise scaling.
        scaled = self.scale_parameters(parameters)["parameters"]
        emu_flux = self._apply({"parameters": jnp.atleast_2d(scaled)})['flux']
        # (1, n_native) -> (n_native,)
        emu_flux = emu_flux.reshape(-1)
        target_wavelengths = jnp.power(10.0, log_wavelengths)
        return jnp.interp(target_wavelengths, self._native_wavelengths, emu_flux)

    @override
    def flux(self, log_wavelengths: ArrayLike, parameters: ArrayLike) -> ArrayLike:
        # Disc-integrated flux. Bundles in this family expose a single flux
        # channel; spice's contract is (n_wavelengths, [flux, continuum]) so
        # duplicate the curve as the continuum proxy.
        resampled = self._disc_flux(log_wavelengths, parameters)
        return jnp.stack([resampled, resampled], axis=-1)

    @override
    def intensity(
        self,
        log_wavelengths: ArrayLike,
        mu: float,
        parameters: ArrayLike,
        ld_law: str = "linear",
        ld_coeffs: Optional[ArrayLike] = None,
    ) -> ArrayLike:
        """Specific intensity at angle ``mu`` derived from the disc-integrated
        flux via flux-conservation limb darkening.

        Args:
            log_wavelengths: log10(Angstrom) sample points.
            mu: cosine of the angle from disc centre.
            parameters: stellar parameters in training order.
            ld_law: name of the limb-darkening law (``linear``, ``quadratic``,
                ``nonlinear_4``).
            ld_coeffs: coefficients for the chosen law. Defaults to
                ``[0.6, 0.6, 0, 0]`` (typical solar-type linear LD).
        """
        resampled = self._disc_flux(log_wavelengths, parameters)
        mu_value = jnp.squeeze(mu)
        intensity = apply_flux_limb_darkening(resampled, mu_value, ld_law, ld_coeffs)
        return jnp.stack([intensity, intensity], axis=-1)


class IntensityPretrainedAemuSpectrumEmulator(PretrainedAemuSpectrumEmulator):
    """Wavelength-conditioned, two-channel, log10-output intensity bundle.

    Matches bundles like ``RozanskiT/TPayne-spice-small-random`` (and the
    locally-trained "new FE" Tpayne intensity bundles):

        * Inputs:  ``{"parameters": (B, n_p), "wavelengths": (B, n_w)}`` —
          ``wavelengths`` are **log10(Angstrom)**. The full input parameter
          channel list includes ``mu`` (the bundle is a true intensity
          emulator); spice keeps ``mu`` separate from the rest of the
          stellar parameters, so this class splices it back in at call time.
        * Outputs: ``{"flux": (B, n_w, 2)}`` with channels
          ``[log10 line intensity, log10 continuum intensity]``.
        * Both ``inputs`` and ``outputs`` are min-max normalised against the
          bundle's affine reference scaling — exposed either as split
          ``reference_scaling_inputs`` / ``reference_scaling_outputs`` blocks
          (older bundles) or as a single section-nested ``reference_scaling``
          block (newer bundles); both layouts are handled here.

    The forward pass mirrors the reference quickstart shipped with the bundle:
    normalise → apply → denormalise → ``10**y``.
    """

    def __init__(self, name: str, revision: Optional[str] = None):
        """``revision`` pins a Hugging Face tag, branch or commit of ``name`` (default:
        the repo's main revision)."""
        super().__init__(name, revision=revision)
        ref_outputs = _affine_reference_scaling(self.emulator, "outputs")
        if self.ref is None or ref_outputs is None:
            raise ValueError(
                "IntensityPretrainedAemuSpectrumEmulator requires the bundle to "
                "declare both input and output reference scaling (got "
                f"reference_scaling_inputs={'present' if self.ref is not None else 'missing'}, "
                f"reference_scaling_outputs={'present' if ref_outputs is not None else 'missing'})."
            )
        mu_idx = self._mu_index()
        if mu_idx is None:
            raise ValueError(
                "IntensityPretrainedAemuSpectrumEmulator expects 'mu' in the "
                f"bundle's input parameter channel names, got "
                f"{self._bundle_parameter_names()!r}."
            )
        self._ref_outputs = ref_outputs
        self._mu_pos = mu_idx
        # Output leaf name in the bundle's output tree. The training script
        # writes the two intensity channels under "flux".
        self._output_leaf = "flux"
        self._hybrid_weights = None

    def _splice_mu(self, parameters: ArrayLike, mu: ArrayLike) -> ArrayLike:
        """Return a (n_p+1,) array with ``mu`` inserted at ``self._mu_pos``,
        matching the order of the bundle's input parameter channels."""
        params = jnp.asarray(parameters).reshape(-1)
        mu_scalar = jnp.squeeze(jnp.asarray(mu))
        return jnp.concatenate([
            params[: self._mu_pos],
            mu_scalar[None],
            params[self._mu_pos :],
        ])

    def _model_name(self) -> Optional[str]:
        cfg = getattr(self.emulator, "cfg", None)
        model = getattr(cfg, "model", None)
        name = getattr(model, "name", None)
        return str(name) if name is not None else None

    def _wavelength_array(self, log_wavelengths: ArrayLike) -> ArrayLike:
        """Keep wavelength-conditioned inputs in float64 when x64 is on."""
        wavelengths = jnp.asarray(log_wavelengths)
        if not jax.config.jax_enable_x64:
            return wavelengths
        target = wavelength_dtype()
        if wavelengths.dtype != target:
            if hybrid_precision_enabled():
                warnings.warn(
                    "Hybrid precision keeps aemu wavelengths in float64. The "
                    "supplied grid was float32, so digits lost before this call "
                    "cannot be recovered.",
                    stacklevel=3,
                )
            wavelengths = wavelengths.astype(target)
        return wavelengths

    def _hybrid_intensity(self, log_wavelengths, mu, parameters) -> ArrayLike:
        from spice.spectrum.tpayne_fast import extract_weights, hybrid_reference_forward
        if self._hybrid_weights is None:
            self._hybrid_weights = extract_weights(self)
        return hybrid_reference_forward(
            self._hybrid_weights, log_wavelengths, mu, parameters
        )

    def _intensity_at_mu(
        self,
        log_wavelengths: ArrayLike,
        parameters_with_mu: ArrayLike,
    ) -> ArrayLike:
        """Run the bundle once; return ``(n_w, 2)`` linear intensity."""
        log_wavelengths = self._wavelength_array(log_wavelengths)
        x_physical = {
            "parameters": jnp.atleast_2d(parameters_with_mu),
            "wavelengths": jnp.atleast_2d(log_wavelengths),
        }
        x_scaled = aemu.normalize_tree(
            x_physical,
            self.ref["min_tree"],
            self.ref["max_tree"],
        )
        y_scaled = self._apply(x_scaled)
        y_log10 = aemu.denormalize_tree(
            y_scaled,
            self._ref_outputs["min_tree"],
            self._ref_outputs["max_tree"],
        )
        # (1, n_w, 2) -> (n_w, 2). Bundle stores log10; convert back to linear.
        return jnp.power(10.0, y_log10[self._output_leaf][0])

    @override
    def intensity(
        self,
        log_wavelengths: ArrayLike,
        mu: float,
        parameters: ArrayLike,
    ) -> ArrayLike:
        """Specific intensity at angle ``mu``. ``mu`` is an explicit input
        parameter of the bundle, so the network already encodes the full
        I(μ, λ, θ) dependence — no external limb-darkening law is needed."""
        log_wavelengths = self._wavelength_array(log_wavelengths)
        # The fused Payne weights are the only hybrid forward this wrapper
        # knows how to extract. Other intensity bundles keep the toolkit apply.
        if wavelength_offload_enabled() and self._model_name() == "transformer_payne":
            return self._hybrid_intensity(log_wavelengths, mu, parameters)
        full_parameters = self._splice_mu(parameters, mu)
        return self._intensity_at_mu(log_wavelengths, full_parameters)

    @override
    def flux(
        self,
        log_wavelengths: ArrayLike,
        parameters: ArrayLike,
        mus_number: int = 20,
    ) -> ArrayLike:
        """Disc-integrated flux: ``F = 2π ∫₀¹ I(μ) μ dμ`` evaluated by
        Gauss–Legendre quadrature over the [0, 1] μ range, mirroring the
        approach in :class:`IntensityLazyZarrInterpolator`."""
        roots, weights = np.polynomial.legendre.leggauss(mus_number)
        roots = (roots + 1) / 2  # map [-1, 1] -> [0, 1]
        weights = weights / 2
        # Keep the quadrature in the intensity dtype. Under x64, jnp.asarray on
        # the NumPy nodes is float64, and multiplying a float32 Metal intensity
        # by those nodes promotes the product to float64.
        from spice.utils.dtypes import float_dtype
        per_mu = jax.vmap(self.intensity, in_axes=(None, 0, None))(
            log_wavelengths, jnp.asarray(roots, dtype=float_dtype()), parameters
        )
        dtype = per_mu.dtype
        roots_j = jnp.asarray(roots, dtype=dtype)
        weights_j = jnp.asarray(weights, dtype=dtype)
        flux = jnp.asarray(2.0 * np.pi, dtype=dtype) * jnp.sum(
            per_mu * roots_j[:, None, None] * weights_j[:, None, None],
            axis=0,
        )
        # Public flux stays in the wavelength dtype. Finish that cast on the
        # CPU so a Mac GPU never has to hold the float64 result.
        if jax.config.jax_enable_x64:
            from spice.utils.dtypes import cpu_device, wavelength_dtype
            target = wavelength_dtype()
            cpu = cpu_device()
            if cpu is not None:
                flux = jax.device_put(flux, cpu)
            if flux.dtype != target:
                flux = flux.astype(target)
        return flux
