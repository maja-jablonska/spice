# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.11.0] - 2026-12-23

### Added
- Hybrid precision for Mac GPUs. It stays off by default. It turns on when
  the default device cannot run float64, or when the caller opts in. A Mac
  GPU that is merely visible beside a CPU default device does not turn it on.
  The Mac GPU path keeps wavelength-conditioned aemu wavelengths and Doppler
  shifts in float64 on the CPU, builds meshes in float32, and runs the
  float32 network on the GPU.
- **Pulsation overtones.** Modes may share `(l, m)` when their periods
  differ; the displacement is the sum over all modes. The fundamental and
  first-overtone radial modes of a double-mode Cepheid can therefore live on
  one mesh. `IcosphereModel.construct` and `RocheModel.construct` take a
  `max_modes` argument (default `max_pulsation_mode**2`, so array shapes and
  pickled meshes are unchanged). A host call of `add_pulsation` /
  `add_pulsations` raises `ValueError` when every slot is in use.
- Optional `[cuda12]` and `[cuda13]` extras for NVIDIA GPU JAX on Linux.
  They are mutually exclusive; the default install is CPU JAX.
- **Native Roche geometry**, `spice.models.RocheModel`: a star meshed on its
  Roche equipotential at the volume of `requiv`, with facet-normal μ,
  log g from |∇Ω|, von Zeipel gravity darkening at conserved luminosity,
  rigid `syncpar` rotation, and per-epoch orientation toward the companion
  in `Binary` orbits. Lobe-filling stars are accepted; contact binaries are
  refused. On eccentric orbits the shape is tabulated once
  (Chebyshev series in 1/d) and re-evaluated at every epoch at constant
  volume. Against PHOEBE: 0.06 mmag rms (circular) and 0.04 mmag rms
  (e = 0.2) in V, versus 17 and 9.7 mmag for spheres. Differentiable with
  respect to `requiv`, mass, `syncpar` and eccentricity. Helpers:
  `roche_potential`, `critical_potential`, `critical_requiv`,
  `roche_eccentric_shape`, `lagrange_l1`, `semi_major_axis`,
  `eggleton_roche_lobe_radius`.
- Intrinsic Teff for Roche stars: `MeshModel.base_teff` holds the
  pre-darkening temperature and the Teff column is derived from it at every
  shape change, so Teff edits and spots made after `add_orbit` persist.
  `override_teff=True` uses the column as given. `run_darkening(mesh, beta,
  base_teff)` re-darkens a mesh (differentiable, for fitting β);
  `run_heating(body1, body2, ...)` irradiates a pair without heating twice.
- `correct_area_excess(mesh)` (opt-in): removes the faceted mesh's flux
  bias from its surface-area excess (4.0e-3 at 320 faces, 9.9e-4 at 1280,
  2.5e-4 at 5120, 6.2e-5 at 20480). Off by default, which keeps PHOEBE's
  volume convention and earlier results.
- **Pulsation-induced Teff changes.** `add_pulsation(..., teff=, teff_index=)`
  gives a mode a Teff law: `"adiabatic"` (`adiabatic_teff`,
  δT/T = −∇_ad (2 + σ²) ξ_r/R), or `PulsationTeff(f_T, psi_T, series)`, a
  coupling and phase lag to the radial displacement and/or a free δT/T Fourier
  series, all differentiable for fitting. `evaluate_pulsations(..., teff_law=)`
  takes a user function instead (it receives each mode's ξ_r/R and the built-in
  result). The factor replaces, not compounds, on re-evaluation, is undone by
  `reset_pulsations`, and on Roche stars survives re-darkening and
  `run_heating`. Pulsations without a Teff law behave as before.
- `visible_face_counts(surface1, surface2)` and an `n_visible` argument for
  the irradiation solvers (see *Changed*).
- Mesh convergence study
  (`tutorial/paper_results/mesh_convergence/convergence.py`) and a *Flux
  accuracy and out-of-eclipse normalisation* section on the *Performance*
  page. Native Roche + irradiation validated against PHOEBE light curves
  (0.004–0.023 mmag rms on 9–34 mmag reflection signals at 5120 faces).

### Changed
- **Occlusion is much faster.** Orbit epochs are evaluated sequentially
  (`lax.map`), so eclipse handling is skipped where the two bodies' sky
  discs do not touch; the neighbour search covers only faces under the
  other body's disc, and only pairs whose bounding circles overlap are
  clipped. 16 epochs at 5000 faces: 160 s → 5.8 s; an eclipse step at
  20480 faces: 70–430 s → 2.5–4.5 s. Results are unchanged. Calling
  `jax.vmap` over times yourself brings back the old cost.
- **Irradiation is faster.** The coupling is built only between faces that
  can see the companion (about a quarter of the pairs; no face is ever
  missed). Per epoch at 5120 faces: 1.03 s → 0.37 s; at 20480: ~190 s →
  5.3 s. Under your own `jit` the count cannot be taken and all faces are
  used; pass `n_visible` (from `visible_face_counts`) to keep the speed-up.
  Too small an `n_visible` raises an error, or gives NaN under `jit`. The
  limit for keeping coupling matrices in memory rose from 32M to 128M face
  pairs, and their construction is checkpointed for reverse-mode gradients.
- Light curves of circular `RocheModel` pairs are heated once and the
  heated Teff reused at every epoch (the configuration is rigid; agrees
  with per-epoch heating to < 5 mK). Spheres, mixed pairs and eccentric
  orbits are still heated at every epoch.
- A mode with the same `(l, m)` and period still replaces the existing
  mode. The same `(l, m)` with a different period is added alongside it,
  with a one-time `UserWarning`; 1.9.1 rejected a repeated `(l, m)` in
  one `add_pulsations` call. `add_pulsations` still rejects an exact
  repeat of `(l, m, P)` in one call.
- Under `jax.jit`, a new mode on a full mesh overwrites the last slot and
  emits a `UserWarning`. Same-`(l, m, P)` replace on a full mesh stays
  allowed. Callers who need the host occupancy check should not add modes
  inside jit, or should construct the model with a larger `max_modes`.
- `scipy>=1.11` is a declared project dependency (`spice.utils.fourier_fit`
  imports `scipy.optimize`).

### Fixed
- **Eclipses at high resolution were too shallow** (0.06–0.2% of the
  depth): the number of occluder faces searched per face was estimated and
  did not grow with resolution. It is now measured when the binary is set
  up. A 0.7 R sphere centred on a 1 R one now hides 0.49 of the disc
  (previously 0.4897 at 5120 and 0.4889 at 20480 faces).
- Horizontal heat redistribution (`redistribute_absorbed`) put faces lying
  exactly on a latitude-band edge, such as the equator of a symmetric mesh,
  in either band depending on rounding, so heated Teff changed with
  orientation by up to 266 K. Such faces now always go to the upper band.
- Swarm occultation samples projected faces (small panels no longer miss
  coarse meshes), unions overlapping panel coverage, and defaults to testing
  every panel (`n_nearest=None`); a nearest-panel cap that would drop an
  overlapping panel raises `ValueError`.
- Hybrid Mac GPU path keeps float64 orbit tables and jaxkd neighbour search
  on the CPU / in float64 so float32 meshes do not trip dtype mismatches.
- aemu `flux()` keeps Gauss–Legendre quadrature in the intensity dtype and
  finishes the float64 result on the CPU, so hybrid Metal evaluation of the
  disc integral stays in float32 on the GPU.

## [1.10.0] - 2026-12-02

### Added
- **Irradiation (reflection effect)**, `spice.models.irradiation`: Teff-bump
  heating from point sources, flat emitters and other meshes, and a two-body
  radiosity solver (`solve_mutual_radiosity`, `mutual_irradiation`,
  `irradiate_binary`) equivalent to PHOEBE's `irrad_method='wilson'` and
  `'horvat'`. Bolometric limb-darkened emitters (uniform, linear,
  logarithmic, quadratic, square-root; `EDDINGTON_LD`, `fit_limb_darkening`,
  `bolometric_limb_darkening`), shadowing by spherical third bodies, heat
  redistribution (global / horizontal / local, `redistribute_absorbed`),
  scattered light in the source's colours (`scattered_light`, `planck_sed`),
  PHOEBE (Roche) meshes with true facet normals, and precomputed coupling
  matrices for meshes that fit in memory. Fully differentiable.
- `irradiation=IrradiationSettings(...)` argument for `evaluate_orbit`,
  `evaluate_orbit_at_times` and `evaluate_orbit_at_times_stacked`.
- **Collector swarms**, `spice.models.swarm`: occultation by panel swarms,
  panel thermal balance, back-warming of the host, panel infrared and
  reflected flux.
- Documentation page *Irradiation and the Reflection Effect* with companion
  notebook, and a SPICE-vs-PHOEBE irradiation comparison
  (`tutorial/paper_results/phoebe_spice_comparison/irradiation_comparison.py`).

### Documentation
- `eclipse_timestamps_kepler` and the *Binaries* page now state the eclipse
  naming: SPICE's "primary eclipse" is the eclipse of the primary component
  (as PHOEBE's `t0_supconj`), not necessarily the observational primary
  minimum (Min I, the deeper eclipse).
- *Binaries* page: worked F + K eclipsing-binary example (light and RV
  curves, eccentric orbit, trailed spectrum and Rossiter-McLaughlin anomaly,
  reflection effect).
- All documentation figures restyled with a shared light/dark theme
  (`tutorial/docs_examples/docstyle.py`).

## [1.9.1] - 2026-11-21

### Added
- Documentation pages *Gradients* and *Performance*, and docstrings for the
  PHOEBE adapters (`PhoebeModel`, `PhoebeBinary`, `PhoebeConfig`, `Component`),
  the aemu emulator base classes, the zarr index builders and the
  limb-darkening and line-profile helpers.
- Tests: physics reference values (Planck, limb-darkening laws, disc flux,
  eccentric-orbit velocities, spot rotation direction), plotting smoke
  tests, `spice.cepheid_bundles` round trips and small utilities. A CI job
  installs the PHOEBE extra and fails, rather than skips, when PHOEBE is missing.

### Changed
- `Blackbody.flux` now returns the emergent surface flux,
  2π∫₀¹ I(μ) μ dμ: πB_λ without limb darkening, and a 20-point Gauss–Legendre
  integral over μ when a limb-darkening law is set. It previously returned the
  μ = 1 intensity, contrary to the `SpectrumEmulator.flux` contract, so absolute
  luminosities computed from it were low by a factor of π. Code that multiplied
  `Blackbody().flux` (or `intensity` at μ = 1) by π should now pass
  `Blackbody().flux` directly.

### Fixed
- `add_pulsations` raises `ValueError` when two modes in one call share the
  same (ℓ, m). Each (ℓ, m) has a single slot on the mesh, so the later mode used
  to overwrite the earlier one silently.
- The aemu test stand-in toolkit is removed from `sys.modules` after import, so
  it no longer leaks into later test files.

## [1.9.0] - 2026-11-10

### Added
- Documentation page *Paper data* and `tutorial/paper_results/fetch_paper_data.py`,
  which downloads the paper's grids and model outputs from the Hugging Face dataset
  `mjablonska/spice-paper-data` (tag v1.0) to the paths the paper scripts read.
- Wavelength-coverage warnings (`spice.spectrum.WavelengthCoverageWarning`).
  The passband functions warn when more than 0.5% of a filter's response lies
  outside the supplied wavelength grid, because the magnitude is then the band
  average over the covered part only. The synthesis entry points
  (`simulate_observed_flux`, `simulate_monochromatic_luminosity`,
  `luminosity`) warn when an emulator is
  asked for wavelengths outside its training range. New
  `Filter.wavelength_coverage(wavelengths)` and
  `SpectrumEmulator.wavelength_range`, read from the bundle extras for aemu
  bundles (`None`, i.e. unrestricted, by default). Checks run on concrete
  arrays only and are skipped under `jax.jit`.
- Active binary and legacy KD-tree regression tests covering orbital units,
  eclipse areas, scalar/list/stacked evaluation, and real PHOEBE integration,
  replacing the permanently skipped tests and missing pickle fixture.
- `find_binary_eclipses`: locates eclipse windows directly from a `Binary` or
  `PhoebeBinary` and returns contact times, mid-eclipse times, and eclipse
  kinds — no manual orbit evaluation needed. For a Keplerian `Binary` it
  samples a low-resolution orbit itself from the stored orbital elements; for
  a `PhoebeBinary` it scans PHOEBE's own precomputed uvw orbit samples, so
  the events match the PHOEBE meshes exactly (verified against
  `phoebe.default_binary()`: mid-eclipse at phases 0.0/0.5).

### Changed
- **Breaking**: `to_parameters` raises `ValueError` for parameter names an emulator does not
  have (aemu bundles, `Blackbody`, `GaussianLineEmulator`, `PhysicalLineEmulator`,
  `UserSpectrumInterpolator` and the zarr grid interpolators) instead of silently leaving
  that parameter at its default; `teff` and `Teff` are accepted interchangeably
  everywhere. Previously, for example, `logteff` passed to a bundle that takes `teff`
  was ignored and the spectrum computed at 5777 K.
- The `aemu` extra now requires `astro-emulators-toolkit>=0.2,<0.3`; bundles trained
  with toolkit 0.2 (such as `mjablonska/TPayne-spice-harps-interp`) cannot be loaded by
  0.1. TransformerPayne bundles need 64-bit JAX (`JAX_ENABLE_X64=1`).
- **Breaking**: the default line-of-sight vector of `MeshModel` is now
  `[0., 0., -1.]` (observer → star), homogenizing the previously mesh-specific
  `[0., 1., 0.]` default with the convention used by `get_orbit_jax` and
  `eclipse_timestamps_kepler`. PHOEBE's velocity adapter uses `[0., 0., +1.]`
  to preserve radial-velocity signs in its imported uvw frame. The default rotation axis
  changed from `[0., 0., 1.]` to `[0., 1., 0.]` so that it stays in the default
  sky plane and a rotating star is still viewed equator-on by default (with the
  old z-axis it would have become pole-on, silently zeroing `los_velocities`).
  Pass explicit `los_vector` / `rotation_axis` values to recover the old
  behavior.
- **Breaking**: `override_log_g` in `IcosphereModel.construct` has inverted
  semantics. SPICE now computes per-element log g from mass and per-element
  radius by default (previously this required `override_log_g=True`);
  passing `override_log_g=True` now means "keep the explicitly supplied
  log g values" and issues a warning. `log_g_index` is resolved from
  `parameter_names` in all cases and stored on the model.

### Fixed
- `add_rotation` now fills the per-element rotation velocity field immediately. In 1.8.0
  it stored only the rotation speed, so a mesh used without `evaluate_rotation` (as in
  the README quickstart and in binaries, which never call it) had zero rotational
  velocities and no rotational broadening.
- Keep the eclipse helper's grid size static under JAX compilation so legacy
  automatic neighbour estimation and explicit grid sizes work without tracer errors.
- Compute pulsation geometry from the combined vertex displacement, using
  consistently normalized area differences and preserving reference centers.
  Inactive modes no longer change gravity or produce negative/inflated
  luminosity. Reset also clears pulsation velocities, and evaluation reuses
  stored harmonic indices under JIT.
- Preserve wavelength coordinates in user-spectrum grids without a mu axis,
  reject dimension mismatches, and recognize the canonical `m/h` dictionary key.
- Respect arbitrary mu-axis order in Zarr intensity grids and keep wavelength
  sampling shared even when its length equals the number of model rows.
- Repair native mesh parameter updates by name and unknown-name errors.
- Apply default batch spot smoothness, compare angular spot radii consistently
  with chord distances, and keep harmonic spot patterns invariant to translation.
- Allow the packaged Gaia RVS CSV and attribution file through Git ignore rules
  so ordinary staging includes the restored data.
- Keep automatically computed atmosphere log g synchronized after rotation,
  pulsation, and reset, while retaining explicit `override_log_g=True` values.
  Rotation gradients remain finite for padded vertices and zero speed.
- Use projected triangle bounds for eclipse candidate rejection and mask
  rejected neighbours explicitly, fixing missed total eclipses for large
  foreground triangles and dependence on face storage order.
- Respect dictionary limb-darkening coefficients in `UserSpectrumInterpolator`
  and accept list, tuple, NumPy, and JAX parameter arrays, including JIT inputs.
- Repair variable-resolution convolution under JIT, including segment
  boundaries and short final segments.
- Package the official Gaia DR3 RVS response with provenance, read its
  wavelength/response columns correctly, and use separate AB and Vega
  zero points. Custom filters without explicit names now support photometry.
- Correct per-Angstrom flux conversions in AB, ST, and Vega photometry,
  including Gaia and energy-response filters. Absolute magnitudes previously
  affected by the spectral-density mismatch were offset by +20 mag.
- Integrate monochromatic luminosity over Angstroms, correcting the factor
  of 1e-8 error in bolometric luminosity.
- Align the installation with JAX 0.10: Python >=3.11 and NumPy >=2,<3;
  Read the Docs now uses Python 3.11.
- Accept scalar, list, and array parameters in mesh construction with current JAX.
- Preserve the configured rotation axis when changing the observer direction.
- Resolve occlusion for every face, including meshes with more than 60% of
  their triangles facing the observer.
- Convert rotation speeds from km/s to m/s in the centrifugal gravity term.
- Replace missing read-only PHOEBE test pickles with deterministic fixtures;
  optional-dependency smoke tests now raise on failures instead of returning False.
- The lazy-zarr interpolator tests no longer leak a stubbed `spice.utils`
  module into `sys.modules`, which broke any later test (or same-process
  import) that used `spice.utils.log`.
- `find_eclipses` no longer opens events at egress crossings, which recorded a
  bogus "eclipse" spanning the out-of-eclipse gap between two real events plus
  a degenerate zero-width event per period. It also drops events whose egress
  root collapses back onto the ingress time (scan-window-edge artifacts).
- `IcosphereModel.construct` no longer ignores `log_g_index=0` (a truthiness
  bug silently skipped the log g computation and emitted a spurious warning
  for index 0).

## [1.8.0] - 2026-07-27

### Added
- `LICENSE` (MIT), `CONTRIBUTING.md`, and `docs/requirements.txt` (the latter
  unblocks the Read the Docs build, which referenced a missing file).
- Shared `spice.constants` module collecting the physical constants that were
  previously duplicated across `spectrum/` and `models/`.
- Docstrings for the computed properties of `MeshModel`.

### Changed
- `SpectrumEmulator` now inherits from `abc.ABC`, so its abstract methods are
  enforced.
- Limb-darkening law-id maps and helpers are consolidated to avoid the
  conflicting definitions between `limb_darkening.py` and
  `flux_limb_darkening.py`.
- Progress/diagnostic `print()` calls in library code now go through
  `spice.utils.log`.

### Fixed
- `IntensityLazyZarrInterpolator.parameter_names` is now a property, matching the
  base class (it was previously a plain method).
- Array-truthiness hazard (`if not parameter_values`) in the parameter helpers,
  which raised on array inputs.
- PHOEBE/optional-dependency import guards narrowed from `except Exception` to
  `except ImportError` so genuine import errors are no longer masked.
- Removed dead code (`src/speed_test.py`), unused imports, and stale
  commented-out blocks; fixed typos ("obseved", "bonds") and an invalid string
  escape (`'$\AA$'`) that emitted a `SyntaxWarning`.

## [1.7.0]

- Baseline release prior to the changes recorded under *Unreleased*. See the
  Git history for details of earlier versions.
