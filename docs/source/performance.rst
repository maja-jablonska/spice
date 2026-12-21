Performance and GPU
===================

SPICE's cost is set by three numbers: the surface elements of the mesh, the
wavelengths of the grid, and the cost of one emulator call. This page covers
what JAX compiles and when, how to set the chunk sizes, precision, GPU set-up,
and how to batch time series.

Compilation
-----------

The first call of :func:`~spice.spectrum.simulate_observed_flux` (and of the
orbit and luminosity functions) traces and compiles the computation; later
calls with the same array shapes and static arguments reuse the compiled
code. A new compilation is triggered by:

- a different number of mesh elements or wavelengths,
- a different ``chunk_size`` or ``wavelengths_chunk_size`` (static arguments),
- a different intensity function or limb-darkening configuration,
- a change of precision (``jax_enable_x64``).

Keep the mesh resolution, wavelength grid and chunk sizes fixed inside loops
and fits.

Chunk sizes
-----------

``simulate_observed_flux`` evaluates the emulator over ``chunk_size`` surface
elements at a time (default 256) and ``wavelengths_chunk_size`` wavelengths at a
time (default ``min(n_wavelengths, 1024)``), accumulating the chunks with
``jax.checkpoint`` so memory stays bounded. Smaller chunks use less memory;
larger chunks widen the vectorised emulator call. Measured on a laptop CPU
(Apple M2, 1280-element mesh; first call includes compilation, then the
median of five warm calls):

.. list-table::
   :header-rows: 1

   * - ``chunk_size``
     - Blackbody, 1000 wavelengths, float32
     - Blackbody, 1000 wavelengths, float64
     - paper emulator (aemu v1.2.0), 200 wavelengths, float64
   * - 64
     - 0.23 s, then 5.4 ms
     - 0.23 s, then 10.0 ms
     - 2.8 s, then 2.30 s
   * - 256 (default)
     - 0.19 s, then 4.4 ms
     - 0.20 s, then 10.2 ms
     - 3.0 s, then 3.26 s
   * - 1024
     - 0.19 s, then 6.5 ms
     - 0.18 s, then 14.4 ms
     - 4.9 s, then 5.55 s

For the analytic emulators the default is close to the best choice. For the
neural emulator on a CPU, *smaller* chunks are faster: 2.3 s at
``chunk_size=64`` against 5.6 s at 1024 for 1280 elements × 200 wavelengths
(about 9 µs per element and wavelength at the best setting). On a GPU, larger
chunks keep the device busy; raise ``chunk_size`` until memory or compile time
limits it, and time a few values for your mesh and grid.

Precision
---------

SPICE follows JAX's precision setting (see :doc:`troubleshooting`).
Wavelength-conditioned aemu bundles need 64-bit mode (``JAX_ENABLE_X64=1``)
for wavelength handling; the analytic emulators work in either. Hybrid
precision is off by default and turns on only when the default device cannot
run float64, or when the caller opts in. A visible Mac GPU beside a CPU
default device does not turn it on. The Mac GPU path needs
``JAX_PLATFORMS=cpu,mtl``, keeps wavelengths in float64 on the CPU, and runs
the mesh and the float32 network in float32. On a CPU, float64 costs little; on consumer
GPUs float64 throughput is a small fraction of float32, while data-centre
GPUs (V100, A100, H100) run it at half rate.

On the laptop CPU above, float64 roughly doubles the warm Blackbody
synthesis time (4.4 ms → 10.2 ms at the default chunk size).

GPU
---

SPICE runs on a GPU whenever JAX sees one. Install a CUDA extra on Linux
(``pip install "stellar-spice[cuda12]"`` or ``stellar-spice[cuda13]``, or
``uv sync --extra cuda12`` from a checkout; see :doc:`installation` and the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_),
then check with:

.. code-block:: python

    import jax
    print(jax.devices())      # [CudaDevice(id=0)] when the GPU is used

On macOS SPICE sets ``JAX_PLATFORMS=cpu`` unless you set it yourself, because
the Metal backend is slow for this workload.

By default JAX reserves 75 % of the GPU memory on first use. To share a GPU or
to see the real usage, set before importing JAX:

.. code-block:: bash

    export XLA_PYTHON_CLIENT_PREALLOCATE=false     # allocate on demand
    # or cap the reservation:
    export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5

(see `GPU memory allocation <https://docs.jax.dev/en/latest/gpu_memory_allocation.html>`_).
Out-of-memory errors in synthesis are fixed by smaller ``chunk_size`` or
``wavelengths_chunk_size``; in gradients, by forward-mode differentiation
(see :doc:`gradients`).

The emulator of the SPICE paper (``mjablonska/TPayne-spice-harps-interp``
v1.2.0) on data-centre GPUs, measured for the paper with x64,
``chunk_size=1024`` and ``wavelengths_chunk_size=min(n_wavelengths, 1024)``
(mean time per warm ``simulate_observed_flux`` call):

.. list-table::
   :header-rows: 1

   * - Configuration
     - V100-SXM2-32GB
     - A100-PCIE-40GB
   * - 5,120 elements, 200 wavelengths
     - 0.30 s
     - 0.10 s
   * - 5,120 elements, 1,000 wavelengths
     - 1.52 s
     - 0.48 s
   * - 5,120 elements, 4,000 wavelengths
     - 6.17 s
     - 1.95 s
   * - 1,280 elements, 1,024 wavelengths
     - 0.52 s
     - 0.16 s
   * - 20,480 elements, 1,024 wavelengths
     - 5.15 s
     - 1.62 s

The cost grows linearly with the number of elements times wavelengths: the
emulator is evaluated once per element and wavelength. For the analytic
emulators the same synthesis takes milliseconds.

Time series
-----------

Evaluate all epochs first and reuse one wavelength grid:
:func:`~spice.models.mesh_transform.evaluate_rotation_at_times`,
:func:`~spice.models.binary.evaluate_orbit_at_times` and
:func:`~spice.models.binary.evaluate_orbit_at_times_stacked` vectorise over
times. The synthesis itself can be a Python loop over the meshes (one
compilation, reused for every epoch) or a :func:`jax.vmap` over time, which
compiles one larger batched computation:

.. code-block:: python

    import jax
    import jax.numpy as jnp
    from spice.models.mesh_transform import evaluate_rotation

    times = jnp.linspace(0., 86400., 20)   # seconds
    spectra = jax.vmap(
        lambda t: simulate_observed_flux(emu.intensity, evaluate_rotation(star, t), log_wl)
    )(times)                                # (20, n_wavelengths, 2)

Both give identical spectra. On the laptop CPU (Blackbody, 1280 elements,
1000 wavelengths, 20 epochs), the loop is faster: 0.10 s against 0.39 s warm in
float32, 0.23 s against 0.44 s in float64, because the CPU is already busy
inside each call. The batched form can pay off on a GPU, where a single call
does not fill the device; it needs memory for all epochs at once.

Mesh resolution
---------------

The number of faces sets both cost and accuracy. The refinement levels and
their face counts are listed in :doc:`mesh`; how many are needed depends on
the problem:

- rotational broadening and line-profile variations: :doc:`spectral_synthesis`;
- luminosities and magnitudes: "Luminosity and mesh convergence" in
  :doc:`synthetic_photometry`;
- eclipses: "Occlusion and mesh resolution" in :doc:`binaries`.

.. _flux-accuracy:

Flux accuracy and out-of-eclipse normalisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A mesh's flux error has two parts with different behaviour.

**A constant bias.** Meshes are scaled to the volume of the true surface, so
the polyhedron has slightly *more* surface area than the star it represents.
The mean projected area of a convex body is a quarter of its surface area,
so every flux comes out too bright by the surface-area excess
``sum(mesh.areas) / (4 pi R^2) - 1``. For a sphere that is 4.0e-3 at 320 faces,
9.9e-4 at 1280, 2.5e-4 at 5120 and 6.1e-5 at 20480, which is 4.3, 1.1, 0.27 and
0.07 mmag. Limb darkening does not change it (the limb-darkening integral is
correct to 6e-5 or better at every level). The bias is the same at every phase
and for every mesh of the same resolution.

**A phase-dependent shape error.** What is left after dividing a light curve by
its mean. It comes from the faceted limb, from eclipse edges crossing coarse
faces and from sharp features sampled at face centres.

Dividing a light curve by its out-of-eclipse level (or its median, or a fitted
zero point) removes the bias and leaves only the shape error. Do this when
fitting relative photometry: it is the usual practice for eclipsing binaries
and transits, and the cost of a given accuracy drops by about a factor of 16
(two refinement levels). SPICE does not apply it for you, because absolute
fluxes and spectra are meaningful on their own (spectral energy distributions,
luminosities, distances), and because many light curves have no flat
out-of-eclipse level to divide by (ellipsoidal variation, reflection, spots).
Two bodies of the same resolution share the same bias, so their light ratio is
unaffected.

For absolute fluxes, remove the bias with
:func:`~spice.models.mesh_model.correct_area_excess`:

.. code-block:: python

    from spice.models import IcosphereModel, correct_area_excess

    star = correct_area_excess(IcosphereModel.construct(1280, 1.0, 1.0, ...))

It stores the ratio of true to faceted surface area in
``mesh.area_correction`` and applies it to ``areas`` and
``visible_cast_areas``, so fluxes, spectra and luminosities come out right,
while the geometry, including eclipse clipping, stays volume-matched.
The factor depends only on the subdivision level. It is exact for spheres and
matches the area excess of a :class:`~spice.models.RocheModel` to 0.5% of the
excess. In a test over 48 viewing directions the mean flux error at 320 faces
dropped from 4.0e-3 to 3e-5 for a sphere and to 7e-6 for a Roche star.
Apply it to the meshes as constructed; it carries through rotation, pulsation
and orbits, and eclipses scale by the same factor. It is off by default, which
keeps the volume-matched convention PHOEBE uses and the results of earlier
versions. Pulsations change the true area too; the correction covers only the
faceting part.

Shape errors of normalised light curves (48 phases, linear limb darkening
``u = 0.6``, 5500 A), relative to the 20480-face mesh, from
``tutorial/paper_results/mesh_convergence/convergence.py``:

.. list-table:: Normalised light-curve error (rms / max) by mesh resolution
   :header-rows: 1
   :widths: 34 22 22 22

   * - Case
     - 320 faces
     - 1280 faces
     - 5120 faces
   * - Tidally distorted (Roche) star at 70% of the critical radius
     - 3.8e-4
     - 1.1e-4
     - 1.7e-5
   * - Star filling its Roche lobe (cusp at L1)
     - 9.8e-4
     - 3.1e-4
     - 7.7e-5
   * - 15° spot with a sharp edge
     - 2.5e-3
     - 1.6e-3
     - 1.3e-4
   * - 15° spot with a smooth edge
     - 7.7e-4
     - 1.0e-4
     - 2.0e-5
   * - Central eclipse, 0.7 R on 1 R (rms / max)
     - 5.1e-4 / 1.1e-3
     - 1.3e-4 / 2.6e-4
     - 2.6e-5 / 5.4e-5
   * - Grazing eclipse, impact parameter 1.45 (rms / max)
     - 8.6e-4 / 1.7e-3
     - 2.0e-4 / 3.8e-4
     - 4.0e-5 / 7.6e-5
   * - Transit of a 0.1 R body, limb darkened (rms / max)
     - 1.2e-4 / 2.6e-4
     - 1.7e-5 / 4.2e-5
     - 3.0e-6 / 7.0e-6
   * - Reflection effect, A + K Roche pair, heated / unheated flux (rms / max)
     - 8.0e-5 / 2.0e-4
     - 1.8e-5 / 4.6e-5
     - 3.6e-6 / 9.3e-6
   * - Same, with horizontal heat redistribution on the K star (rms / max)
     - 5.8e-4 / 1.5e-3
     - 5.7e-5 / 1.5e-4
     - 6.9e-6 / 1.6e-5

Errors fall by 4-5 per level (the square of the face size) except for sharp
spot edges, which converge only once faces are much smaller than the spot
boundary. Use a smooth spot edge, or refine there. The filled Roche lobe is
3-4 times worse than a detached star because of the cusp at the L1 point.
The transit of a uniform disc agrees with the analytic overlap of two circles
to 7e-6 at 20480 faces.

The reflection rows are the error of the reflection signal alone: the heated
light curve divided by the unheated one, so that the limb and eclipse errors
above cancel. The pair is 10,000 K + 5,000 K, P = 0.55 d, i = 80°, with a
26 ppt reflection hump (19 ppt with redistribution). Heating converges like
the geometry: at 1280 faces the hump is right to 0.07% of its size, about
0.02 mmag, the same as the difference from PHOEBE at that resolution
(:doc:`irradiation`). Spheres and the wilson and horvat schemes give the same
errors. Horizontal redistribution averages over 32 latitude bands, which a
320-face mesh fills with only a few faces each: use 1280 faces or more, or
fewer bands (``n_bands``), with it.
