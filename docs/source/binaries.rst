Binaries
========

SPICE models binary systems in two ways: **natively**, by placing two mesh
models on a Keplerian orbit, or by **importing PHOEBE meshes** for
Roche-distorted close binaries. Both produce component meshes you synthesize
with :func:`~spice.spectrum.simulate_observed_flux`.

.. note::

   Every code snippet on this page has a matching section in the companion notebook
   `tutorial/docs_examples/binaries_examples.ipynb <https://github.com/maja-jablonska/spice/blob/main/tutorial/docs_examples/binaries_examples.ipynb>`_
   (the PHOEBE sections require the ``phoebe`` extra).

Native Keplerian binaries
-------------------------

Build the two components and combine them. Both must share the line of sight
they are viewed along: the default ``[0, 0, -1]``, or one set with
``get_mesh_view`` (a no-op here, shown for completeness):

.. code-block:: python

    import numpy as np
    import jax.numpy as jnp
    from spice.models import IcosphereModel, Binary
    from spice.models.binary import add_orbit, evaluate_orbit, evaluate_orbit_at_times
    from spice.models.mesh_view import get_mesh_view
    from spice.spectrum import simulate_observed_flux, Blackbody

    bb = Blackbody()
    los = jnp.array([0.0, 0.0, -1.0])  # line of sight (observer -> star)

    primary = get_mesh_view(
        IcosphereModel.construct(1000, 1.0, 1.0, bb.solar_parameters, bb.parameter_names), los)
    secondary = get_mesh_view(
        IcosphereModel.construct(1000, 0.8, 0.8, bb.solar_parameters, bb.parameter_names), los)

    binary = Binary.from_bodies(primary, secondary)

Attach the orbit — component masses come from the meshes; the elements are:

.. code-block:: python

    binary = add_orbit(
        binary,
        P=0.01,                   # orbital period [years] (~3.65 days)
        ecc=0.0,                  # eccentricity
        T=0.0,                    # time of periastron passage [years]
        i=np.pi / 2,              # inclination [rad], edge-on so eclipses occur
        omega=0.0,                # argument of periastron [rad]
        Omega=0.0,                # longitude of the ascending node [rad]
        mean_anomaly=0.0,         # additive phase offset from periastron timing [rad]
        reference_time=0.0,       # reference time [years]
        vgamma=0.0,               # systemic velocity [km/s], positive = receding
        orbit_resolution_points=20,
    )

``orbit_resolution_points`` sets how densely the orbit is precomputed for
interpolation (positions and velocities are interpolated linearly between
the precomputed points); increase it for very eccentric orbits or when you
need the orbit more accurately than this short example does.

.. warning::

   ``mean_anomaly`` is an *additive phase offset on top of* the periastron
   timing — the orbit solver uses ``M(t) = mean_anomaly + n·(t − T)``. Set
   either ``mean_anomaly`` or ``T``, not both: passing PHOEBE-style values
   for both (where the mean anomaly at the reference epoch already encodes
   the periastron time) double-counts the periastron phase and shifts every
   orbital event. This does not affect ``PhoebeBinary``, which uses PHOEBE's
   own precomputed orbit throughout.

Evaluating the orbit
^^^^^^^^^^^^^^^^^^^^

:func:`~spice.models.binary.evaluate_orbit` returns the two component meshes
at one time — positioned, velocity-tagged, and with mutual occlusions
resolved (eclipsed area removed from the occluded component's visible
areas). :func:`~spice.models.binary.evaluate_orbit_at_times` maps this over
a time array:

.. code-block:: python

    # Each time step resolves occlusions between two 1280-face meshes;
    # on a laptop CPU these 20 steps take under a minute or two.
    times = jnp.linspace(0.0, 0.01, 20)   # one orbital period
    primaries, secondaries = evaluate_orbit_at_times(binary, times)
    # Optional reflection effect, applied from the intrinsic models at each epoch:
    # primaries, secondaries = evaluate_orbit_at_times(binary, times, irradiation=settings)

    wavelengths = np.linspace(900, 40000, 500)
    spectra = [
        simulate_observed_flux(bb.intensity, p1, np.log10(wavelengths))[:, 0]
        + simulate_observed_flux(bb.intensity, p2, np.log10(wavelengths))[:, 0]
        for p1, p2 in zip(primaries, secondaries)
    ]

Passing the summed spectra through
:func:`~spice.spectrum.AB_passband_luminosity` gives an eclipsing light
curve (see :doc:`quickstart` for the complete example), and each component's
``los_velocities`` carry the orbital radial-velocity signal, so spectral
time series show the orbital Doppler shifts (plus ``vgamma``).

The cost is dominated by the occlusion step, so it grows with the number of
time steps and the mesh resolution. Sample densely only where it matters,
for example inside the eclipse windows (see `Locating eclipses`_ below).

Occlusion and mesh resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At every time step the component that is farther along the line of sight
is the occluded one. Each of its front-facing faces (``mu > 0``) is clipped
against the overlapping front-facing faces of the nearer component in the
sky plane, and the overlap is subtracted from its visible area. No face is
dropped: an uneven tessellation can have more than half of its faces visible
without losing any of them from the calculation.

Candidate face pairs come from a nearest-neighbour search, whose size ``k``
and direction :meth:`~spice.models.binary.Binary.from_bodies` picks once, from the
meshes as passed, so the meshes must already carry the line of sight they will
be viewed along. ``k`` is measured on the sky: the largest number of front-facing
occluder faces whose bounding circles can reach an occluded face, counted at
several probe offsets across the disc, plus a 15% margin (clipped to 24-256).
The number needed grows with resolution, because faces near the limb are
foreshortened into dense slivers. Before December 2026 it was estimated from
the mean face density, which under-counted at high resolution: a central
eclipse at 5120 and 20480 faces came out 0.06-0.2% too shallow.
By default each occluded face
searches its ``k`` nearest occluder faces. When that would need more than 256
neighbours and searching from the other side is cheaper, as for a small, finely
meshed body in front of coarse faces (a planetary transit), the search runs from
the occluder side instead (``from_occluder``): each occluder face searches its
nearest occluded faces.
Both directions sum the same overlapping pairs. Before the November 2026 fix
the occluded-side search was simply capped in that case, which dropped most
of the occluder faces, and transits came out about 49-62% too shallow. Redo
transit light curves computed with earlier versions.

Only the faces that can be involved are searched: the front-facing faces under
the other body's sky disc. Only the pairs whose bounding circles overlap are
clipped. An eclipse step at 20480 faces takes a few seconds instead of minutes.

Passing ``n_neighbours1``/``n_neighbours2`` to ``from_bodies`` overrides the
estimate and always uses the occluded-side search. If even the cheaper
direction needs more than 256 neighbours, ``from_bodies`` emits a
``RuntimeWarning`` (the eclipse may come out too shallow); give the two bodies
more similar mesh resolutions. Mesh resolution still limits eclipse
accuracy, so check convergence for grazing events, very different component
sizes, and locally refined meshes.

Locating eclipses
^^^^^^^^^^^^^^^^^

:func:`~spice.models.find_binary_eclipses` locates eclipse windows directly
from a ``Binary``: it samples a low-resolution orbit itself from the
binary's stored orbital elements, so no manual orbit evaluation is needed
(for a ``PhoebeBinary`` see `Locating eclipses in a PHOEBE binary`_). It
returns the contact times (T1–T4), the mid-eclipse time, and the eclipse
``kind``. Use it to concentrate expensive synthesis time points around the
events instead of sampling the whole orbit densely:

.. code-block:: python

    from spice.models import find_binary_eclipses

    eclipses = find_binary_eclipses(binary)   # scans one period by default
    for e in eclipses:
        print(e['kind'], e['front'], e['T1'], e['mid'], e['T4'])   # times in years

    # Concentrate synthesis points inside the first eclipse window
    dense = jnp.linspace(eclipses[0]['T1'], eclipses[0]['T4'], 10)
    primaries, secondaries = evaluate_orbit_at_times(binary, dense)

``front`` is the component nearer the observer at mid-eclipse (1 for
``body1``, 2 for ``body2``), and ``kind`` is one of:

``'partial'``
    The discs overlap, but the smaller one never lies entirely inside the
    larger one. ``T2`` and ``T3`` are ``None``.
``'total'``
    The front component is at least as large as the back one and hides it
    completely between the inner contacts ``T2`` and ``T3``.
``'annular'``
    A smaller front component lies entirely inside the back one's disc
    between ``T2`` and ``T3``: a transit.
``'grazing'``
    The minimum separation reaches the inner-contact limit ``|R1 - R2|``, but
    the inner contacts cannot be resolved (totality is numerically
    borderline). ``T2`` and ``T3`` are ``None``.

For the edge-on system above this finds two eclipses per period: at phase
0.25 the smaller secondary transits the primary (``front=2``,
``kind='annular'``), and at phase 0.75 the primary hides it completely
(``front=1``, ``kind='total'``).

.. note::

   **Primary and secondary eclipses.** In the observational literature the
   *primary eclipse* (primary minimum, Min I) is the deeper of the two: the
   eclipse of the star with the higher surface brightness. Which one that is
   depends on the two stars' temperatures and can change with passband, so
   the eclipse finder does not use the words; it reports ``front``, the
   component in front. The lower-level
   :func:`~spice.models.orbit_utils.eclipse_timestamps_kepler` labels its
   windows geometrically, like PHOEBE's ``t0_supconj``: its "primary" eclipse
   is the eclipse of ``body1`` (``front=2``). For a circular orbit the
   eclipse that hides the hotter star is the deeper one, so when ``body2`` is
   the hotter star, as in TZ For (a cool giant with a hotter companion), Min I
   is the eclipse with ``front=1``.

The sky plane defaults to the plane perpendicular to ``body1``'s line of
sight — the same vector the occlusion resolution uses — so the finder agrees
with what the synthesis will actually eclipse; pass ``los_vector=`` to
override. The lower-level :func:`~spice.models.find_eclipses` remains available
for orbits sampled by other means: it takes sky-projected positions and
velocities of the two components explicitly.

Worked example: an F + K eclipsing binary
-----------------------------------------

The sections below follow one detached system through photometry,
radial velocities, an eccentric orbit, rotation and irradiation. It is an
F dwarf (1.6 R☉, 1.30 M☉, 6400 K) and a K dwarf (0.9 R☉, 0.85 M☉,
4900 K) on a 2.5-day orbit at 87° inclination. The atmosphere is
:class:`~spice.spectrum.GaussianLineEmulator`: a blackbody continuum at each
element's Teff with one Gaussian absorption line. The same model therefore
gives the light curve (the two stars differ in surface brightness) and line
profiles. For realistic spectra, swap in an emulator from
:doc:`aemu_integration`; nothing else changes.

.. code-block:: python

    from spice.spectrum import GaussianLineEmulator

    emu = GaussianLineEmulator(line_centers=[5500.0], line_widths=[0.1], line_depths=[0.6])
    los = jnp.array([0.0, 0.0, -1.0])

    P_days = 2.5
    P = P_days / 365.25                     # SPICE orbits use years

    def star(radius, mass, teff):
        return get_mesh_view(
            IcosphereModel.construct(1000, radius, mass, emu.to_parameters({"Teff": teff}),
                                     emu.parameter_names), los)

    f_star = star(1.6, 1.30, 6400.0)        # radius [R_sun], mass [M_sun], Teff [K]
    k_star = star(0.9, 0.85, 4900.0)

    orbit = dict(P=P, ecc=0.0, T=0.0, i=np.deg2rad(87.0), omega=0.0, Omega=0.0,
                 mean_anomaly=0.0, reference_time=0.0, vgamma=0.0,
                 orbit_resolution_points=200)
    binary = add_orbit(Binary.from_bodies(f_star, k_star), **orbit)
    eclipses = find_binary_eclipses(binary)

The finder reports two 4.7-hour eclipses. At phase 0.25 the K star transits
the F star (``front=2``, ``'annular'``); at phase 0.75 the F star hides the
K star completely (``front=1``, ``'total'``).

Light and radial-velocity curves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sample the orbit sparsely and the eclipse windows densely, then reduce each
epoch to a V magnitude and to the two components' radial velocities. A
component's ``orbital_velocity`` is the velocity of its centre of mass;
projected on the line of sight it is the RV of a non-rotating star:

.. code-block:: python

    from spice.spectrum.filter import JohnsonCousinsV
    from spice.models.utils import cast_to_los

    v_band = JohnsonCousinsV()
    phot_wl = np.linspace(4500.0, 7500.0, 600)

    def v_mag(m1, m2):
        flux = (simulate_observed_flux(emu.intensity, m1, np.log10(phot_wl))[:, 0]
                + simulate_observed_flux(emu.intensity, m2, np.log10(phot_wl))[:, 0])
        return float(AB_passband_luminosity(v_band, phot_wl, flux))

    def orbital_rv(m):
        """Centre-of-mass radial velocity [km/s], positive = receding."""
        return float(-cast_to_los(m.orbital_velocity, m.los_vector))

    in_eclipse = [np.linspace(e['T1'], e['T4'], 24) for e in eclipses]
    t_lc = np.sort(np.concatenate([np.linspace(0.0, P, 40, endpoint=False), *in_eclipse]))
    f_lc, k_lc = evaluate_orbit_at_times(binary, jnp.asarray(t_lc))

    mag = [v_mag(a, b) for a, b in zip(f_lc, k_lc)]
    rv_f = [orbital_rv(a) for a in f_lc]
    rv_k = [orbital_rv(b) for b in k_lc]

.. image:: ../img/binary_lc_rv.png
   :width: 700
   :alt: V-band light curve and radial-velocity curves of an F + K eclipsing binary
   :class: only-light

.. image:: ../img/binary_lc_rv_dark.png
   :width: 700
   :alt: V-band light curve and radial-velocity curves of an F + K eclipsing binary
   :class: only-dark

The eclipse of the hotter F star is the deeper one (0.37 mag in V, against
about 0.1 mag when the K star disappears). The RV semi-amplitudes, 79.9 and
122.2 km/s, are in the inverse ratio of the masses. The companion notebook
also evaluates the time series in batches of 20 epochs: the vmapped
occlusion step allocates memory for every requested time at once, so very
long series on fine meshes need the same.

Seen from the observer's side, at quadrature and at the two mid-eclipses:

.. image:: ../img/binary_sky_snapshots.png
   :width: 700
   :alt: The two stars on the sky at quadrature, mid-transit and mid-occultation
   :class: only-light

.. image:: ../img/binary_sky_snapshots_dark.png
   :width: 700
   :alt: The two stars on the sky at quadrature, mid-transit and mid-occultation
   :class: only-dark

Eccentric orbits
^^^^^^^^^^^^^^^^

Only the orbital elements change. For a strongly eccentric orbit raise
``orbit_resolution_points``, since the orbit is interpolated linearly
between the precomputed points:

.. code-block:: python

    ecc_orbit = dict(orbit, ecc=0.3, omega=np.deg2rad(60.0), orbit_resolution_points=400)
    ecc_binary = add_orbit(Binary.from_bodies(f_star, k_star), **ecc_orbit)
    ecc_eclipses = find_binary_eclipses(ecc_binary)

The eclipses now fall at phases 0.044 and 0.642 (counted from periastron),
0.599 of a period apart instead of 0.5. They last 3.6 and 6.0 hours, because
the stars move faster near periastron. The RV curves lose their sinusoidal
shape (dashed: the circular orbit):

.. image:: ../img/binary_eccentric.png
   :width: 700
   :alt: Light curve and RV curves of the same binary on an e = 0.3 orbit
   :class: only-light

.. image:: ../img/binary_eccentric_dark.png
   :width: 700
   :alt: Light curve and RV curves of the same binary on an e = 0.3 orbit
   :class: only-dark

Rotating components and the Rossiter-McLaughlin effect
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add rotation to the meshes before building the binary. The orbit moves each
mesh rigidly and keeps its rotational velocity field, so line profiles are
broadened and, during eclipses, distorted.

To align the spins with the orbit, take the orbital angular-momentum
direction from the precomputed orbit. SPICE stars spin *clockwise* about
``rotation_axis``: their angular momentum points along ``-rotation_axis``
(see :func:`~spice.models.mesh_transform.add_rotation`). A prograde,
aligned spin therefore needs ``rotation_axis=-normal``:

.. code-block:: python

    from spice.models.mesh_transform import add_rotation

    r = np.asarray(binary.body2_centers - binary.body1_centers)
    v = np.asarray(binary.body2_velocities - binary.body1_velocities)
    normal = np.cross(r, v).mean(axis=0)
    normal /= np.linalg.norm(normal)        # orbital angular momentum

    def v_sync(radius):
        """Equatorial velocity of synchronous rotation [km/s]."""
        return 2 * np.pi * radius * 695700.0 / (P_days * 86400.0)

    f_spin = add_rotation(f_star, v_sync(1.6), rotation_axis=jnp.asarray(-normal))   # 32.4 km/s
    k_spin = add_rotation(k_star, v_sync(0.9), rotation_axis=jnp.asarray(-normal))   # 18.2 km/s
    spin_binary = add_orbit(Binary.from_bodies(f_spin, k_spin), **orbit)

Synthesise each component separately; the observed spectrum is their sum.
The centroid of a component's line is the RV an observer would measure for
that star (after disentangling, in practice). Subtracting the star's orbital
RV leaves the Rossiter-McLaughlin anomaly. It is non-zero only while part of
the rotating disc is hidden:

.. code-block:: python

    line_wl = np.linspace(5495.0, 5505.0, 500)

    def centroid_rv(m):
        flux, cont = np.asarray(simulate_observed_flux(emu.intensity, m, np.log10(line_wl))).T
        depth = 1.0 - flux / cont
        return 299792.458 * (np.sum(line_wl * depth) / np.sum(depth) - 5500.0) / 5500.0

    f_rm, k_rm = evaluate_orbit_at_times(spin_binary, t_eclipse)   # epochs across the eclipses
    rm_f = [centroid_rv(a) - orbital_rv(a) for a in f_rm]
    rm_k = [centroid_rv(b) - orbital_rv(b) for b in k_rm]

.. image:: ../img/binary_rossiter_mclaughlin.png
   :width: 760
   :alt: Trailed spectrum of the double-lined binary and the Rossiter-McLaughlin RV anomaly in both eclipses
   :class: only-light

.. image:: ../img/binary_rossiter_mclaughlin_dark.png
   :width: 760
   :alt: Trailed spectrum of the double-lined binary and the Rossiter-McLaughlin RV anomaly in both eclipses
   :class: only-dark

Left: the composite line over one orbit, with the broad F-star line and the
weaker K-star line crossing at the conjunctions, where the two lines overlap
and the composite line is deepest. Right: the
anomaly. The K star crossing the F star gives ±5.6 km/s. While it
disappears behind the F star, the K star's own anomaly reaches ±12.5 km/s,
and there is no line to measure during totality. Both curves show a
redshift first: the approaching limb is covered first, as expected for
prograde spin.

The reflection effect
^^^^^^^^^^^^^^^^^^^^^

Each star heats the side of its companion that faces it. Pass
:class:`~spice.models.irradiation.IrradiationSettings` to the orbit
functions, and every epoch is heated from the intrinsic models:

.. code-block:: python

    from spice.models import IrradiationSettings, EDDINGTON_LD

    settings = IrradiationSettings(
        teff_index1=0,                 # Teff column of both stars
        albedo1=0.4, albedo2=0.4,      # convective envelopes
        ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1],
    )
    f_hot, k_hot = evaluate_orbit_at_times(binary, times, irradiation=settings)

.. image:: ../img/binary_reflection.png
   :width: 600
   :alt: Difference between the irradiated and non-irradiated V light curves of the F + K binary
   :class: only-light

.. image:: ../img/binary_reflection_dark.png
   :width: 600
   :alt: Difference between the irradiated and non-irradiated V light curves of the F + K binary
   :class: only-dark

For this 2.5-day pair the K star's facing side warms by only about 65 K,
and the system is up to 3.6 mmag brighter. The hump peaks around phase
0.75, when the K star's heated side faces us, and vanishes while the F star
hides it. Outside that eclipse the system stays about 1 mmag brighter, with
a slight extra rise near phase 0.25, when the F star's heated side faces us.
In tighter, more unequal pairs the effect dominates the light curve: see
the sdB + dM example, the physics, and the parameter choices in
:doc:`irradiation`.

These meshes are spheres. In a close pair, tidal distortion adds ellipsoidal
variation of a similar or larger size, which this example leaves out. Build
the components as Roche meshes (next section) when it matters; they can be
irradiated too.

.. _tidally-distorted-roche-components:

Tidally distorted (Roche) components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~spice.models.roche.RocheModel` meshes a star on its Roche
equipotential: the surface of constant

.. math::

    \Omega = \frac{1}{r} + q\left(\frac{1}{r_2} - x\right)
             + \frac{F^2 (1+q)}{2}\,(x^2 + y^2),

in units of the separation, with the companion at :math:`(1, 0, 0)`,
:math:`q = M_\mathrm{companion}/M_\star` and :math:`F` the synchronicity
(spin over orbital rate). The equipotential is chosen so that the mesh
encloses :math:`\tfrac43\pi R_\mathrm{equiv}^3`, as PHOEBE's ``requiv``
does. Compared with an icosphere the model

- takes :math:`\mu` from the true facet normals,
- takes log g from the potential gradient (tides and rotation),
- applies von Zeipel gravity darkening :math:`T^4 \propto g^\beta` to its Teff
  column, keeping :math:`\sum A T^4` (the luminosity) at the input Teff
  (see "Effective temperature" below),
- carries the rigid rotation :math:`F\,\Omega_\mathrm{orb}`, and
- is turned at every epoch so its long axis points at the companion.

.. code-block:: python

    from spice.models import RocheModel, critical_requiv
    from spice.models.binary import Binary, add_orbit, evaluate_orbit_at_times

    P = 1.0 / 365.25                          # 1 day, in years as add_orbit wants
    hot = RocheModel.construct(5000, requiv=2.2, mass=2.0, companion_mass=1.0,
                               parameters=[8000.0], parameter_names=["teff"],
                               period=P, gravity_darkening=1.0)    # radiative
    cool = RocheModel.construct(5000, requiv=1.4, mass=1.0, companion_mass=2.0,
                                parameters=[5500.0], parameter_names=["teff"],
                                period=P, gravity_darkening=0.32)  # convective
    binary = add_orbit(Binary.from_bodies(hot, cool), P=P, ecc=0.0, T=0.0,
                       i=np.deg2rad(75.0), omega=0.0, Omega=0.0, mean_anomaly=0.0,
                       reference_time=0.0, vgamma=0.0, orbit_resolution_points=20000)
    b1, b2 = evaluate_orbit_at_times(binary, times)

Give each star the same ``period`` (or ``separation``) and the other star's
mass: :func:`~spice.models.binary.add_orbit` refuses a pair whose shapes were
built for a different orbit or mass ratio. A Roche component can be paired
with a spherical one.

**Effective temperature.** A Roche star keeps two temperatures, as it does for
log g. ``mesh.base_teff`` is the *intrinsic* Teff of each element, before
gravity darkening: the Teff you pass to ``construct`` (one value or one per
element). The Teff column of ``mesh.parameters``, which the spectrum models
read, is derived from it:

.. math::
    T_i = T_{\mathrm{base},i} \left(\frac{g_i^\beta \sum_j A_j}{\sum_j A_j g_j^\beta}\right)^{1/4},

so a uniform base Teff keeps the luminosity :math:`\sum A T^4` at that Teff.
The column is recomputed whenever the shape changes: at construction and at
every epoch of an eccentric orbit, where gravity follows the separation.

Change the temperature through the base, never by writing the column:

- :func:`~spice.models.mesh_transform.update_parameter` and
  :func:`~spice.models.mesh_transform.update_parameters` set the intrinsic Teff
  of a Roche star, and the column is darkened again. This is differentiable, so
  the intrinsic Teff can be fitted.
- the spot functions (:func:`~spice.models.spots.add_spot`,
  :func:`~spice.models.spots.add_spots` and the spherical-harmonic versions)
  modify the base too, so spots keep their contrast through gravity darkening
  and stay on the star at every epoch of an eccentric orbit.
- :func:`~spice.models.roche.run_darkening` recomputes the column, optionally with
  a new :math:`\beta` or intrinsic Teff (both differentiable).

Darkening and heating are the two steps that turn the intrinsic Teff into the
Teff that is synthesised, and each has a function that returns new models:

.. code-block:: python

    from spice.models import run_darkening, run_heating

    star = run_darkening(star, beta=1.0)         # new beta, before Binary.from_bodies
    b1, b2 = evaluate_orbit(binary, t)            # darkened for this epoch
    b1, b2 = run_heating(b1, b2, albedo1=1.0, albedo2=0.6)   # reflection effect

:func:`~spice.models.irradiation.run_heating` always starts from the
intrinsic, darkened Teff of a Roche star (it calls ``run_darkening`` first), so
calling it again on heated meshes does not heat them twice. The orbit functions
do the same with ``irradiation=``. Edit the body before evaluating the orbit,
or edit the evaluated meshes for a single epoch; editing a heated mesh
recomputes the column from the base and drops the heating, so heat last.

To bypass all of this, build the star with ``override_teff=True``, as
``override_log_g=True`` does for log g: the Teff column is used exactly as
passed and nothing changes it, not gravity darkening, not the orbit, not
``update_parameter`` beyond setting the values you give. Use it to fit a Teff
map element by element, or to impose a temperature distribution from another
mechanism. ``base_teff`` is then ``None``. Up to December 2026 the column was
darkened once at construction, so ``update_parameter`` on a Teff column
overwrote the darkening, and on eccentric orbits any Teff change made after
``add_orbit`` was silently replaced at every epoch.

A star larger than its Roche lobe is refused (contact envelopes are not
supported). :func:`~spice.models.roche.critical_requiv` gives the lobe's
volume-equivalent radius, PHOEBE's ``requiv_max``, and a star built with
exactly that radius is lobe-filling (semi-detached), with its L1 point as a
cusp. The rotation is set by ``syncpar``, so
:func:`~spice.models.mesh_transform.add_rotation` is refused.

**Eccentric orbits.** With the companion at a separation :math:`d\,a` the
potential becomes (Wilson 1979, as in PHOEBE)

.. math::

    \Omega = \frac{1}{r} + q\left(\frac{1}{r_2} - \frac{x}{d^2}\right)
             + \frac{F^2 (1+q)}{2}\,(x^2 + y^2),

still in units of the semi-major axis, with :math:`F` relative to the mean
orbital rate. The star keeps its volume (``requiv``) and is re-shaped at every
epoch. Re-solving the surface at every time would cost a full mesh solve per
epoch; instead :func:`~spice.models.binary.add_orbit` solves it once at 12
Chebyshev nodes in :math:`1/d` over :math:`[1/(1+e),\,1/(1-e)]` (linear in the
cosine of the true anomaly) and stores, per vertex and face centre, the
Chebyshev coefficients of the radius. Each epoch then evaluates a 12-term
series, about a millisecond per star, and rebuilds the areas, log g, rotation
velocities and gravity-darkened Teff from it. The table costs about 12 circular
solves when the orbit is added (about 3 s for 1280 faces). The interpolation
error is about 1e-9 in radius up to :math:`e = 0.6` and 1e-6 at
:math:`e = 0.8`; call :func:`~spice.models.roche.roche_eccentric_shape` with a
larger ``n_nodes`` before ``add_orbit`` to tighten it. ``add_orbit`` refuses a
star that overflows its lobe at periastron, where the lobe is smallest
(``critical_requiv(..., d=1 - e)``).

Against PHOEBE on an eccentric orbit (same script with ``--ecc 0.2 --per0 60
--r1 1.8 --r2 1.1``: the stars fill 84% and 71% of their periastron lobes), the
periastron log g agrees to 0.001 dex, Teff to 0.3 K and the critical radius to
0.07%, and the V light curve to 0.04 mmag rms (0.11 mmag at most); spherical
components miss it by 9.7 mmag rms.

Against PHOEBE (``tutorial/paper_results/phoebe_spice_comparison/roche_comparison.py``,
the pair above at 82% and 72% of their critical radii, Planck atmospheres,
``gravb_bol`` 0.32, ~5000 triangles each), the per-element log g agrees to 0.001 dex, the
gravity-darkened Teff range to 1 K, the surface area to 0.03% and the
critical radius to 0.1%. The Johnson V light curve, with 38 mmag of
ellipsoidal variation and 338 mmag eclipses, agrees to 0.06 mmag rms (0.12
mmag at most); spherical SPICE components miss it by 17 mmag rms.

With irradiation on top (``irradiation_comparison.py --part lc --systems
roche-hot-cool roche-twins roche-gd-hot-cool roche-ecc-hot-cool``: tides,
von Zeipel darkening with ``gravb_bol`` 1.0/0.32, an e = 0.25 orbit, heated by
:func:`~spice.models.irradiation.run_heating` every epoch), the reflection
signal of 9-34 mmag agrees with PHOEBE's ``wilson`` and ``horvat`` to
0.004-0.023 mmag rms at 5120 faces, about 4x better than at 1280.

PHOEBE binaries
---------------

For semi-detached and contact systems where Roche geometry and tidal
distortion matter, compute the meshes in PHOEBE and wrap them for SPICE
(install with ``pip install "stellar-spice[phoebe]"``):

.. code-block:: python

    import phoebe
    import numpy as np
    from phoebe.parameters.dataset import _mesh_columns

    # Create a default binary system
    b = phoebe.default_binary()

    # Define time points (in days)
    times = np.linspace(0, 1, 100)

    # Add datasets
    b.add_dataset('mesh', compute_times=times, columns=_mesh_columns, dataset='mesh01')
    b.add_dataset('orb', compute_times=times, dataset='orb01')
    b.add_dataset('lc', compute_times=times, passband='Johnson:V', dataset='lc01')

    # Make sure to set the coordinates to 'uvw'
    b.run_compute(coordinates='uvw')

Once the bundle has been computed, wrap it for SPICE and synthesise a spectrum:

.. code-block:: python

    from spice.models import PhoebeBinary
    from spice.models.binary import evaluate_orbit
    from spice.models.phoebe_utils import PhoebeConfig
    from spice.spectrum import simulate_observed_flux, Blackbody

    bb = Blackbody()

    # Wrap the PHOEBE meshes (read-only inside SPICE)
    config = PhoebeConfig(b, 'mesh01')
    binary = PhoebeBinary.construct(config, ['teff', 'logg', 'abun'])

    # Evaluate the components at a snapshot time, then synthesise a spectrum
    primary, secondary = evaluate_orbit(binary, config.times[0])
    wavelengths = np.logspace(3, 4, 1000)
    flux = simulate_observed_flux(bb.intensity, primary, np.log10(wavelengths))

PHOEBE meshes are read-only inside SPICE — geometry, rotation, and orbital
state all come from the PHOEBE computation (times in PHOEBE's native days),
and SPICE adds the spectral synthesis on top. For more detail on the wrapper
classes see :doc:`phoebe_integration`.

Locating eclipses in a PHOEBE binary
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~spice.models.find_binary_eclipses` also accepts a ``PhoebeBinary``.
In that case it does not solve a Kepler orbit. It scans PHOEBE's own
precomputed orbit: the ``us``/``vs`` positions and ``vus``/``vvs`` velocities
of the ``orb`` dataset in the ``uvw`` frame (``u`` and ``v`` span the sky
plane, ``w`` is the line of sight). The bundle therefore needs an ``orb``
dataset computed at the same times as the mesh, with
``run_compute(coordinates='uvw')``, as in the example above. ``PhoebeConfig``
uses ``'orb01'`` automatically, or the dataset passed as
``orbit_dataset_name``. The component radii are PHOEBE's ``requiv``, so the
contact times treat Roche-distorted components as spheres of equal volume.

Times are in days (the PHOEBE clock). ``n_points``, ``times`` and
``los_vector`` are ignored. When the computed window spans at least one
orbital period, the finder pads it periodically (the samples shifted by one
period on either side), so an eclipse cut by either end of the window is still
found. It returns every eclipse whose mid time lies in ``[t[0], t[-1])``; the
contact times of an edge eclipse can fall just outside the computed times.
Padding assumes a strictly periodic orbit, with no apsidal motion or period
change. A window shorter than one period cannot be padded: the finder emits
a ``RuntimeWarning``, and eclipses cut by its ends are missed. For the bundle
above, sampled over exactly one 1-day period, it finds both eclipses, centred
at 0 and 0.5 d. The secondary is in front at 0 d (PHOEBE's superior
conjunction) and the primary at 0.5 d. Both are ``'grazing'``: the default
components have equal radii on an edge-on orbit, so their discs coincide
only for an instant at mid-eclipse:

.. code-block:: python

    from spice.models import find_binary_eclipses

    eclipses = find_binary_eclipses(binary)   # the PhoebeBinary from above
    for e in eclipses:
        print(e['kind'], e['front'], e['T1'], e['mid'], e['T4'])   # times in days
