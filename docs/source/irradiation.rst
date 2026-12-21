Irradiation and the Reflection Effect
=====================================

In a close binary each star is lit by its companion. The lit hemisphere
absorbs part of that light and re-emits it, so it is hotter and brighter than
the rest of the surface: the *reflection effect*. In systems such as sdB + dM
binaries (HW Vir, NY Vir) it dominates the light curve; in ordinary close
binaries it is a few-mmag hump at the phases where the lit side faces us.

SPICE models it in :mod:`spice.models.irradiation`. Everything is JAX, so it
works under ``jit``/``vmap`` and can be differentiated (see `Gradients`_). Every
example on this page is in the companion notebook
``tutorial/docs_examples/irradiation_examples.ipynb``.

The physics
-----------

The surface responds to the incident bolometric flux with the "Teff bump"
approximation used by eclipsing-binary codes (Wilson 1990; PHOEBE's
``irrad_method='wilson'`` and ``'horvat'``)::

    sigma * T_new**4 = sigma * T**4 + (1 - albedo) * F_inc

The absorbed flux is re-radiated locally and the interior flux is unchanged.
The heated element is then synthesised as a normal atmosphere at ``T_new``.
This gets the energy budget and the continuum right; a strongly irradiated
real atmosphere develops a different temperature structure (it can even
invert), so line depths on the lit side are approximate. PHOEBE makes the same
approximation.

Light bounces back and forth: the companion's heated side lights the first
star again. :func:`~spice.models.irradiation.solve_mutual_radiosity` solves
this two-body radiosity problem by iteration, so a pair is heated exactly as
PHOEBE heats it. The flux reaching an element is summed over all elements of
the other star that it can see, each weighted by its bolometric limb darkening
and both cosines (each must see the other above its horizon).

The reflection effect in a binary
---------------------------------

Pass :class:`~spice.models.irradiation.IrradiationSettings` to the orbit
functions. Every epoch is then heated from the intrinsic models, so the
heating never compounds:

.. code-block:: python

    import numpy as np
    from spice.models import IcosphereModel, Binary, IrradiationSettings, EDDINGTON_LD
    from spice.models.binary import add_orbit, evaluate_orbit_at_times
    from spice.models.mesh_view import get_mesh_view

    los = np.array([0.0, 0.0, -1.0])
    times = np.linspace(0.0, 0.1167 / 365.25, 8)
    sdb = get_mesh_view(IcosphereModel.construct(1280, 0.18, 0.48, [28000.0], ["Teff"]), los)
    dm = get_mesh_view(IcosphereModel.construct(1280, 0.18, 0.14, [3000.0], ["Teff"]), los)
    binary = add_orbit(Binary.from_bodies(sdb, dm), P=0.1167 / 365.25, ecc=0.0, T=0.0,
                       i=np.deg2rad(80.9), omega=0.0, Omega=0.0, mean_anomaly=0.0,
                       reference_time=0.0, vgamma=0.0, orbit_resolution_points=257)

    settings = IrradiationSettings(
        teff_index1=0,                    # Teff column (of both bodies unless teff_index2)
        albedo1=0.0, albedo2=0.4,         # PHOEBE: irrad_frac_refl_bol = 1 - albedo
        ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1],
    )
    primaries, secondaries = evaluate_orbit_at_times(binary, times, irradiation=settings)

For a single epoch, :func:`~spice.models.irradiation.run_heating` takes two
evaluated models and returns the heated pair, with the same settings or
keyword arguments: ``b1, b2 = run_heating(b1, b2, settings)``. For Roche stars
it starts from the intrinsic, gravity-darkened Teff (see "Effective
temperature" in :doc:`binaries`), so calling it twice does not heat twice.

The heated models go into :func:`~spice.spectrum.simulate_observed_flux` like
any other. For this HW Vir-like pair the M dwarf's facing side reaches
12,700 K and the V-band reflection hump is 0.12 mag:

.. image:: ../img/irradiation_lightcurve.png
   :width: 600
   :alt: Light curve of an sdB + dM binary with and without irradiation
   :class: only-light

.. image:: ../img/irradiation_lightcurve_dark.png
   :width: 600
   :alt: Light curve of an sdB + dM binary with and without irradiation
   :class: only-dark

Over one orbit, the M dwarf's facing hemisphere glows at quadrature and
turns fully towards us at phase 0.5, where the hump peaks (until the sdB
eclipses it):

.. image:: ../img/irradiation_animation.gif
   :width: 700
   :alt: Animation of the reflection effect in an sdB + dM binary with its light curve
   :class: only-light

.. image:: ../img/irradiation_animation_dark.gif
   :width: 700
   :alt: Animation of the reflection effect in an sdB + dM binary with its light curve
   :class: only-dark

(``tutorial/showcase/irradiation/animation/reflection_animation.py``.)

For an ordinary detached pair, where the effect is a few mmag, see the F + K
worked example in :doc:`binaries`.

``evaluate_orbit`` and ``evaluate_orbit_at_times_stacked`` take the same
argument. To heat a pair you evaluated yourself, call
:func:`~spice.models.irradiation.irradiate_binary` (or
:func:`~spice.models.irradiation.mutual_irradiation`) on it directly.

Choosing the parameters
^^^^^^^^^^^^^^^^^^^^^^^

``albedo1``, ``albedo2``
    Fraction of the incident flux that does *not* heat the surface. PHOEBE's
    ``irrad_frac_refl_bol`` is the fraction that *does*:
    ``albedo = 1 - irrad_frac_refl_bol``. Usual values: 0 for radiative
    envelopes (hot stars), 0.4 for convective ones (cool stars).

``ld_law1``, ``ld_coeffs1`` (and ``ld_law2``, ``ld_coeffs2``)
    *Bolometric* limb darkening of each star, which sets how its light is
    beamed onto the companion. Laws follow PHOEBE's ``ld_func``: ``uniform``,
    ``linear``, ``logarithmic``, ``quadratic``, ``square_root``.
    :data:`~spice.models.irradiation.EDDINGTON_LD` (linear, x = 0.6, the grey
    atmosphere) is a sound default. :func:`~spice.models.irradiation.fit_limb_darkening`
    fits a law to a tabulated I(mu), and
    :func:`~spice.models.irradiation.bolometric_limb_darkening` to an
    emulator's wavelength-integrated I(mu) (bolometric only if the emulator
    covers most of the star's flux).

``reflection``
    ``"wilson"`` re-emits the absorbed light with the star's limb darkening;
    ``"horvat"`` re-emits it isotropically (Horvat et al. 2019). The two
    differ by well under 1% of the heating.

``n_iterations``
    Radiosity iterations (Gauss-Seidel round trips). 1 is a single pass with
    no back-reflection. Detached pairs converge in 3-4; the default 8 covers
    gaps down to about 0.3 R between the surfaces.

``precompute``
    Hold the two mesh-to-mesh coupling matrices in memory and iterate with
    matrix-vector products. Chosen automatically up to 128 million element
    pairs (about 1 GB per matrix at float64), counting only the faces that can
    see the other star (below), so two 20,480-face stars fit; above that the
    geometry is recomputed each pass to bound memory. Same result either way.

Cost
^^^^

Only faces that can see the other star exchange light: on a close pair, about
half of each star's faces and a quarter of all face pairs. The solver keeps
just those, so the result is unchanged. A face whose normal points
away from every point of the other star's bounding sphere is left out, a test
that never drops a face that contributes. One epoch of a close Roche pair
(8 iterations) then takes 0.4 s at 5,120 faces per star and 5 s at 20,480
(on a laptop CPU; 1.0 s and about 190 s before).

The solver counts those faces itself. Inside your own ``jit`` it cannot count,
and it falls back to all pairs (same result, slower) unless you pass the
counts as ``n_visible`` (:func:`~spice.models.irradiation.visible_face_counts`;
too small a bound gives NaN). The orbit functions do this for you: they count
over all epochs before heating them.

A circular orbit of two :class:`~spice.models.roche.RocheModel` stars is one
rigid configuration that only turns with the orbit, so its heating is the same
at every epoch. ``evaluate_orbit_at_times`` and
``evaluate_orbit_at_times_stacked`` then heat the first epoch only and copy its
Teff to the others (equal to the per-epoch result to about a millikelvin, the
rounding of the orbit interpolation). Spheres, which do not turn with the orbit,
and eccentric orbits are heated epoch by epoch.

**Pulsating stars.** Give the modes a Teff law (:ref:`pulsation-teff`) and
evaluate the pulsations before heating: the heating then starts from the
pulsating Teff, also on Roche stars. The orbit functions do not advance
pulsations, so heat each pulsation phase yourself with
:func:`~spice.models.irradiation.run_heating`.

**Mesh resolution.** The reflection signal converges as fast as the rest of the
light curve (:ref:`flux accuracy <flux-accuracy>` on the *Performance* page): on a
26 ppt hump its error is 8e-5 at 320 faces per star, 1.8e-5 at 1280 and 3.6e-6 at
5120. Horizontal redistribution needs more faces per latitude band: its error is
7x larger at 320 faces and 3x at 1280.

Heat redistribution
-------------------

By default each element re-emits what it absorbs (local heating, as PHOEBE).
``redistribution1``/``redistribution2 = (fraction_global, fraction_horizontal)``
spreads part of the absorbed flux, conserving power exactly
(:func:`~spice.models.irradiation.redistribute_absorbed`; Horvat et al. 2019):

* **global**: evenly over the whole surface (efficient deep circulation);
* **horizontal**: averaged within latitude bands about the star's
  ``rotation_axis`` (zonal flows on a rotating star; ``n_bands`` bands of equal
  area);
* **local**: the rest.

.. code-block:: python

    h1, h2 = mutual_irradiation(hot, cool, 0, redistribution2=(0.0, 1.0))   # horizontal

.. image:: ../img/irradiation_redistribution.png
   :width: 600
   :alt: Teff against angle from the substellar point for three redistribution schemes
   :class: only-light

.. image:: ../img/irradiation_redistribution_dark.png
   :width: 600
   :alt: Teff against angle from the substellar point for three redistribution schemes
   :class: only-dark

With the companion along +z and the star spinning about +y, horizontal
redistribution carries the heat around each latitude circle to the night
side, leaving the equator warmer than the poles; global redistribution
leaves one temperature everywhere.

Scattered light
---------------

Heating re-emits absorbed light in the surface's *own* (hotter) spectrum.
Cold companions (planets, brown dwarfs) also scatter light unabsorbed, in the
*source's* colours. :func:`~spice.models.irradiation.scattered_light` adds that
channel: a fraction ``scattering_albedo`` of the incident flux leaves the
surface as a Lambertian scatterer. With heating ``1 - albedo``, the energy
budget needs ``scattering_albedo <= albedo``.

.. code-block:: python

    from spice.models import scattered_light, planck_sed

    h1, h2, inc1, inc2 = mutual_irradiation(b1, b2, 0, albedo2=0.4, return_incident=True)
    extra = scattered_light(log_wl, h2, inc2, planck_sed(log_wl, 28000.0),
                            scattering_albedo=0.3)
    total = (simulate_observed_flux(bb.intensity, h1, log_wl)
             + simulate_observed_flux(bb.intensity, h2, log_wl) + extra)

``planck_sed`` is a blackbody's spectral shape per unit bolometric flux; for a
realistic source pass its own synthetic spectrum divided by its bolometric
flux. Scattering uses the elements' visible projected areas, so eclipses of
the scatterer are included.

Roche meshes from PHOEBE
------------------------

:class:`~spice.models.phoebe_model.PhoebeModel` meshes can be heated too.
SPICE then works on PHOEBE's tidally distorted triangles with their true facet
normals (``normals="auto"``; force them on SPICE meshes with
``normals="geometric"``, e.g. for non-radial pulsations). Run PHOEBE with
``irrad_method="none"`` so the imported Teff is intrinsic:

.. code-block:: python

    b.run_compute(irrad_method="none")
    config = PhoebeConfig(b, mesh_dataset_name="mesh01")
    p1 = PhoebeModel.construct(config, t, component=Component.PRIMARY)
    p2 = PhoebeModel.construct(config, t, component=Component.SECONDARY)
    h1, h2 = mutual_irradiation(p1, p2, 0, albedo2=0.4)

The orbit functions accept ``irradiation=`` for a
:class:`~spice.models.binary.PhoebeBinary` as well.

Other sources and shadows
-------------------------

:func:`~spice.models.irradiation.irradiate_by_point_source` heats a mesh with
an isotropic point source (a distant companion), and
:func:`~spice.models.irradiation.irradiate_by_emitters` with any set of flat
emitters (it is what the collector swarms in :mod:`spice.models.swarm` use).
A third body can block the light: pass it as a sphere with
``occluder_centers``/``occluder_radii``. The two stars of a pair need not be
listed, because their horizons already handle them.

Gradients
---------

The orbit, occlusion, radiosity solver and synthesis are all differentiable,
including with respect to albedos, limb-darkening coefficients and
redistribution fractions (pass them as JAX values in
:class:`~spice.models.irradiation.IrradiationSettings`):

.. code-block:: python

    def v_at_half(albedo2):
        b1, b2 = evaluate_orbit(binary, 0.5 * P, irradiation=settings._replace(albedo2=albedo2))
        ...
        return AB_passband_luminosity(v_band, wavelengths, flux)

    jax.grad(v_at_half)(0.4)      # 0.0448 mag, equal to the finite difference

Two pieces are step functions and pass no gradient: whether an element is in
a third body's shadow, and which latitude band it falls in for horizontal
redistribution.

Validation against PHOEBE
-------------------------

``tutorial/paper_results/phoebe_spice_comparison/irradiation_comparison.py``
compares SPICE with PHOEBE 2.4 (``irrad_method='wilson'`` and ``'horvat'``)
on three detached systems (A + K, sdB + dM, twins), their eccentric versions
(e = 0.3, 0.5) and tidally distorted (Roche) versions, with and without
gravity darkening:

* **Same triangles.** Run on PHOEBE's own meshes, SPICE's absorbed power agrees
  with PHOEBE's to 0.01-0.07%, and the per-element heating to 0.5% rms, at
  about 22,500 triangles. The difference halves with each 4x refinement, so it
  comes from the discretisation (PHOEBE samples the vertices, SPICE the face
  centres). This holds for spheres, Roche meshes, and eccentric orbits at
  periastron and apastron.
* **Blackbody light curves**, each code with its own meshes: the reflection
  signal agrees to 0.001-0.015 mmag rms at 20,480 elements (on signals of
  4-118 mmag), converging about as 1/N.
* **Native Roche light curves.** SPICE's own
  :class:`~spice.models.roche.RocheModel` pair (tides, gravity darkening,
  circular and e = 0.25 orbits), heated with
  :func:`~spice.models.irradiation.run_heating`: the reflection signal of
  9-34 mmag agrees to 0.004-0.023 mmag rms at 5120 faces (0.015-0.085 at 1280).
* **Model atmospheres.** The MARCS emulator against PHOEBE's ck2004 and
  phoenix: the mean reflection brightening is within 1-4% of ck2004 (phoenix
  itself is 6-8% from ck2004). A smooth phase-dependent residual of
  0.1-0.3 mmag rms remains. It is independent of resolution and the same size
  as the ck2004-phoenix difference: the atmospheres disagree on how a heated
  surface brightens with viewing angle.

Limitations
-----------

* **Line depths on the lit side** are approximate (see `The physics`_). Use
  continuum and broad-band quantities with more confidence than line profiles
  on strongly heated surfaces.
* **Convex bodies only.** Self-irradiation is ignored, which is exact for
  detached stars but not for contact binaries.
* **Spherical occluders only** for third-body shadows.
* **Emulator range.** The emulator must cover the heated
  Teff: an sdB + dM's dM reaches 12,000 K, outside most cool-star emulators.
  Blackbody, or a hotter grid, is then the right atmosphere.
