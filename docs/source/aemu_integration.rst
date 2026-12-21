Machine-Learning Emulators (aemu)
=================================

For realistic spectra from neural-network emulators, SPICE integrates with
the ``astro-emulators-toolkit`` (**aemu**) — trained emulators are packaged
as *bundles* (weights + parameter contract + scaling metadata) that SPICE
wraps behind the standard :class:`~spice.spectrum.SpectrumEmulator`
interface. This supersedes the earlier direct TransformerPayne integration;
TPayne-architecture models are now consumed as aemu bundles.

Install with:

.. code-block:: bash

    pip install "stellar-spice[aemu]"

.. important::

   Wavelength-conditioned aemu bundles, including the SPICE paper emulator
   ``mjablonska/TPayne-spice-harps-interp``, handle wavelengths in float64.
   Enable 64-bit JAX before importing SPICE: ``export JAX_ENABLE_X64=1``, or
   ``jax.config.update("jax_enable_x64", True)`` at the top of the script.
   Bundles trained with ``astro-emulators-toolkit`` 0.2 need toolkit 0.2 or
   newer. The paper bundle takes ``teff``, ``logg``, ``feh``, ``vmicro``, the
   six abundance offsets and ``mu``.

   Hybrid precision is off by default. SPICE turns it on only when the
   default device cannot run float64, or when the caller opts in with
   ``enable_hybrid_precision()``. A Mac GPU that is visible beside a CPU
   default device does not turn it on; SPICE warns and leaves meshes in
   float64. Apple GPUs cannot run float64, while these bundles still need
   float64 wavelengths. Hybrid precision keeps those wavelengths and the
   Doppler shift in float64, builds the mesh in float32, encodes wavelengths
   on the CPU, and runs the float32 network on the GPU.
   Start the process with both backends, for example ``JAX_PLATFORMS=cpu,mtl``,
   and enable x64 before constructing meshes. Then call
   ``enable_hybrid_precision()`` if the default device is still the CPU.
   On CPU and NVIDIA GPUs the usual precision rule stays in force: float32 by
   default, float64 after ``jax_enable_x64``.

.. note::

   Every code snippet and figure on this page has a matching section in the companion notebook
   `tutorial/docs_examples/aemu_examples.ipynb <https://github.com/maja-jablonska/spice/blob/main/tutorial/docs_examples/aemu_examples.ipynb>`_
   (requires the ``aemu`` extra; bundle downloads need network access).

Loading a bundle
----------------

A bundle name may be a Hugging Face repo id or a local bundle directory
(e.g. from your own training run). For a repo id, ``revision=`` pins a tag,
branch or commit; without it the repo's main revision is used:

.. code-block:: python

    from spice.spectrum import IntensityPretrainedAemuSpectrumEmulator

    # The emulator of the SPICE paper, pinned to its v1.2.0 release
    emu = IntensityPretrainedAemuSpectrumEmulator("mjablonska/TPayne-spice-harps-interp",
                                                  revision="v1.2.0")

    # The parameter contract comes from the bundle:
    print(emu.stellar_parameter_names)
    # ['teff', 'logg', 'feh', 'vmicro', 'a', 'c', 'n', 'o', 'r', 's']
    print(emu.wavelength_range)   # (3780.0, 6910.0) Angstrom

Three wrapper classes cover the bundle flavors:

:class:`~spice.spectrum.IntensityPretrainedAemuSpectrumEmulator`
    Wavelength-conditioned, two-channel (line + continuum), log10-output
    **intensity** bundles whose inputs include ``mu``. The natural choice
    for :func:`~spice.spectrum.simulate_observed_flux`.

:class:`~spice.spectrum.FluxPretrainedAemuSpectrumEmulator`
    Fixed-grid, single-channel **flux** bundles sampled on the wavelength
    grid baked into the bundle; angle dependence comes from
    flux-conservation limb darkening.

:class:`~spice.spectrum.AemuSpectrumEmulator`
    The base class around an already-loaded ``aemu.Emulator`` instance. Its
    ``intensity`` and ``flux`` raise ``NotImplementedError``, so for a bundle
    that matches neither pretrained layout, subclass it and implement them.

Min-max input scaling declared by the bundle (both the older split
``reference_scaling_inputs``/``outputs`` layout and the newer combined
``reference_scaling`` block) is applied automatically by both pretrained wrappers. Output
scaling is undone only by
:class:`~spice.spectrum.IntensityPretrainedAemuSpectrumEmulator`;
:class:`~spice.spectrum.FluxPretrainedAemuSpectrumEmulator` returns the bundle's
``flux`` output as is, interpolated onto the requested wavelengths.

.. warning::

   Parameter names, units and the wavelength range come from the bundle. Check
   ``emu.stellar_parameter_names`` (current TPayne bundles take linear ``teff`` in
   Kelvin; some older bundles used ``logteff``) and ``emu.wavelength_range``.
   ``emu.to_parameters`` raises ``ValueError`` for names the bundle does not have
   (``teff`` and ``Teff`` are interchangeable), and SPICE warns when an emulator is
   asked for wavelengths outside its range.

Synthesizing spectra
--------------------

The wrappers plug into the standard workflow — build a mesh with the
bundle's parameters, then synthesize:

.. code-block:: python

    import numpy as np
    import jax.numpy as jnp
    from spice.models import IcosphereModel
    from spice.spectrum import simulate_observed_flux
    from spice.models.mesh_transform import add_rotation, evaluate_rotation

    m = IcosphereModel.construct(5000, 1., 1.,
                                 emu.to_parameters(dict(teff=7000., logg=4.3)),
                                 emu.stellar_parameter_names)

    mt = evaluate_rotation(add_rotation(m, 100, jnp.array([0., 1., 0.])), 0.)

    vws = np.linspace(5000, 5020, 2000)   # the bundle covers 3780-6910 A
    spec_no_rot = simulate_observed_flux(emu.intensity, m, jnp.log10(vws))
    spec_rot = simulate_observed_flux(emu.intensity, mt, jnp.log10(vws))

.. image:: ../img/tpayne_spectrum_rotation.png
   :width: 600
   :alt: Emulator spectrum with and without rotation
   :class: only-light

.. image:: ../img/tpayne_spectrum_rotation_dark.png
   :width: 600
   :alt: Emulator spectrum with and without rotation
   :class: only-dark

Abundance spots and line profiles
---------------------------------

Because bundle parameters typically include individual abundances, surface
abundance patterns become time-dependent line-profile variations. An
iron spot on a rotating star:

.. code-block:: python

    from spice.models.spots import add_spot

    timestamps = np.linspace(0, 48*3600, 50)

    m_spotted = add_spot(m, spot_center_theta=1., spot_center_phi=1., spot_radius=30.,
                         parameter_delta=0.5,
                         parameter_index=emu.stellar_parameter_names.index('feh'))
    m_spotted = [evaluate_rotation(add_rotation(m_spotted, 25.), t) for t in timestamps]

    vws_line = np.linspace(5004.5, 5007.5, 400)   # Fe I 5005.71 + 5006.12 A
    spec_rot_spotted = [simulate_observed_flux(emu.intensity, _m, jnp.log10(vws_line))
                        for _m in m_spotted]

.. image:: ../img/feh_spot_0.png
   :width: 600
   :alt: Iron spot at phase 0
   :class: only-light

.. image:: ../img/feh_spot_0_dark.png
   :width: 600
   :alt: Iron spot at phase 0
   :class: only-dark

.. image:: ../img/feh_line_profile.png
   :width: 600
   :alt: Iron line profiles
   :class: only-light

.. image:: ../img/feh_line_profile_dark.png
   :width: 600
   :alt: Iron line profiles
   :class: only-dark

Similarly, pulsating models produce phase-dependent line profiles (see the
companion notebook for the full plotting code). The Fourier amplitude is a
fraction of the stellar radius, so on this 1 :math:`R_\odot` star a radial mode
with amplitude :math:`A = 0.03` and period :math:`P = 0.1` d changes the radius by
:math:`\pm 3` per cent and reaches a surface velocity of
:math:`2\pi A R / P \approx 15` km/s. Surface elements at disc centre shift by
:math:`\pm 0.25` Å at 5000 Å; the disc-integrated line moves by about two thirds
of that (:math:`\approx \pm 0.17` Å), because the velocity is radial and is
foreshortened towards the limb:

.. code-block:: python

    from spice.models.mesh_transform import add_pulsation, evaluate_pulsations

    # radial mode, amplitude as a fraction of the radius, period in days
    mp = add_pulsation(m, 0, 0, 0.1, jnp.array([[0.03, 0.]]))

    TIMESTAMPS = jnp.linspace(0., 0.1, 20)   # one period, in days
    mps = [evaluate_pulsations(mp, t) for t in TIMESTAMPS]
    specs = [simulate_observed_flux(emu.intensity, _m, jnp.log10(vws_line)) for _m in mps]

.. image:: ../img/tpayne_pulsation.png
   :width: 600
   :alt: Pulsation line profiles
   :class: only-light

.. image:: ../img/tpayne_pulsation_dark.png
   :width: 600
   :alt: Pulsation line profiles
   :class: only-dark

