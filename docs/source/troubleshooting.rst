Troubleshooting
===============

Installation conflicts
----------------------

The current package requires Python >=3.11, JAX/JAXlib >=0.10, and
NumPy >=2.0,<3. A NumPy 1.26 pin inherited from an older environment cannot
satisfy those requirements. Follow :doc:`installation` to create a fresh
environment, install the checkout, and run ``python -m pip check``.

JAX itself is a frequent source of install trouble. ``jax`` and ``jaxlib``
must be the same version. The default SPICE install is CPU JAX; an NVIDIA
GPU needs the ``cuda12`` or ``cuda13`` extra on Linux. After installing,
print ``jax.devices()``: ``CpuDevice`` after a CUDA install means the GPU
plugin did not load. On macOS, SPICE forces the CPU backend. Recreate the
environment if conda JAX, pip JAX, and a CUDA plugin have been mixed.
Details and the driver / GPU requirements are on :doc:`installation`.

Precision and wavelength grids
------------------------------

SPICE follows JAX's precision setting. Enable float64 before constructing
meshes and wavelength arrays when calculations need it:

.. code-block:: python

    import jax
    jax.config.update('jax_enable_x64', True)

Alternatively, set ``JAX_ENABLE_X64=1`` before starting Python.

Wavelength-conditioned aemu bundles need that float64 mode for wavelengths.
Hybrid precision stays off unless the default device cannot run float64, or
you opt in with ``enable_hybrid_precision()``. A Mac GPU that is merely
visible does not turn it on. Apple GPUs cannot run float64, so the Mac GPU
path keeps wavelengths in float64 while the mesh stays float32. Set
``JAX_PLATFORMS=cpu,mtl`` before importing SPICE so the CPU can hold the
float64 wavelength work, and the float64 spherical-harmonic, occlusion,
irradiation, swarm, and orbit work when a mesh is on the Mac GPU.

Unexpected magnitudes or luminosities
-------------------------------------

- Synthesis takes log10 wavelengths in Angstroms; photometry and
  ``luminosity`` take linear wavelengths in Angstroms.
- Photometry expects ``spectrum[:, 0]`` in erg/s/cm²/Å. It returns a
  magnitude, despite the historical ``*_passband_luminosity`` name.
- Use a true emergent surface flux for ``luminosity``, such as an emulator's
  ``flux`` method (``Blackbody.flux`` returns :math:`\pi B_\lambda` without limb
  darkening), not an intensity at ``mu=1``.
- Check wavelength coverage: ``luminosity`` integrates only the range
  supplied. Photometry integrates only the part of the passband the
  wavelengths cover and emits a ``WavelengthCoverageWarning`` when part of the
  response is missing, so supply the full passband range.
- Results affected by the earlier per-Angstrom conversion errors should
  be recomputed. Remove any manual unit corrections that compensated for
  those bugs; see :doc:`conventions`.

Missing rotational broadening
-----------------------------

Looking along the rotation axis gives zero projected rotational velocity.
``get_mesh_view`` preserves the physical axis. To request an equator-on
default for a custom line of sight, set the view first, then call
``add_rotation`` without an explicit axis. Rotation velocities are populated
immediately. See :doc:`mesh` for both equator-on and pole-on examples.

Resource exhaustion
-------------------

For direct synthesis, ``chunk_size`` defaults to 256 surface elements and
``wavelengths_chunk_size=None`` selects ``min(n_wavelengths, 1024)``.
Reducing either value can lower peak memory use. Given an existing emulator,
mesh, and linear wavelength grid:

.. code-block:: python

    import jax.numpy as jnp
    from spice.spectrum import simulate_observed_flux

    flux = simulate_observed_flux(
        emu.intensity, model, jnp.log10(wavelengths),
        chunk_size=128, wavelengths_chunk_size=256,
    )

Chunk sizes are static arguments, so changing them triggers compilation.

GPU buffer comparator differences
---------------------------------

If XLA reports a buffer-comparator mismatch during GPU matrix-multiplication
autotuning, increasing matmul precision may help:

.. code-block:: python

    import jax
    jax.config.update('jax_default_matmul_precision', 'high')

This setting controls matrix multiplication precision; it does not enable
float64 array storage. Compare with CPU results if a discrepancy remains.
