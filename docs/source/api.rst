SPICE: API
===================================

Models
------

Model
~~~~~
.. autoclass:: spice.models.model.Model

MeshModel
~~~~~~~~~
.. autoclass:: spice.models.mesh_model.MeshModel
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: count, index

   .. py:attribute:: center
      :type: Float[Array, "3"]

      Center position vector of the mesh model.

   .. py:attribute:: radius
      :type: float

      Radius in solar radii.

   .. py:attribute:: mass
      :type: float 

      Mass in solar masses.

   .. py:attribute:: d_vertices
      :type: Float[Array, "n_vertices 3"]

      Vertices positions relative to center.

   .. py:attribute:: faces
      :type: Float[Array, "n_faces 3"]

      Triangle face indices.

   .. py:attribute:: d_centers
      :type: Float[Array, "n_mesh_elements 3"]

      Triangle centers relative to center.

   .. py:attribute:: base_areas
      :type: Float[Array, "n_mesh_elements"]

      Base surface areas of triangles.

   .. py:attribute:: parameters
      :type: Float[Array, "n_mesh_elements n_parameters"]

      Physical parameters for each mesh element.

   .. py:attribute:: rotation_velocities
      :type: Float[Array, "n_mesh_elements 3"]

      Rotation velocities in km/s.

   .. py:attribute:: vertices_pulsation_offsets
      :type: Float[Array, "n_vertices 3"]

      Pulsation displacements of the vertices in solar radii (R☉).

   .. py:attribute:: center_pulsation_offsets
      :type: Float[Array, "n_mesh_elements 3"]

      Pulsation displacements of the face centers in solar radii (R☉).

   .. py:attribute:: area_pulsation_offsets
      :type: Float[Array, "n_mesh_elements"]

      Pulsation offsets for areas.

   .. py:attribute:: pulsation_velocities
      :type: Float[Array, "n_mesh_elements 3"]

      Pulsation velocities in km/s.

   .. py:attribute:: rotation_axis
      :type: Float[Array, "3"]

      Rotation axis vector.

   .. py:attribute:: rotation_matrix
      :type: Float[Array, "3 3"]

      Rotation transformation matrix.

   .. py:attribute:: rotation_matrix_prim
      :type: Float[Array, "3 3"]

      Primary rotation transformation matrix.

   .. py:attribute:: axis_radii
      :type: Float[Array, "n_mesh_elements"]

      Radii from rotation axis.

   .. py:attribute:: occluded_areas
      :type: Float[Array, "n_mesh_elements"]

      Areas of occluded mesh elements.

   .. py:attribute:: los_vector
      :type: Float[Array, "3"]

      Line-of-sight vector.

   .. py:attribute:: spherical_harmonics_parameters
      :type: Float[Array, "n_puls_orders 2"]

      Parameters for spherical harmonics.

   .. py:attribute:: pulsation_periods
      :type: Float[Array, "n_puls_orders"]

      Periods of pulsation modes.

   .. py:attribute:: fourier_series_parameters
      :type: Float[Array, "n_puls_orders 3 n_fourier_orders 2"]

      Fourier series parameters for pulsations. The second axis indexes the
      vector-spherical-harmonic components [radial, spheroidal, toroidal];
      each innermost pair is [amplitude, phase].

   .. py:attribute:: pulsation_axes
      :type: Float[Array, "n_puls_orders 3"]

      Tilt axes of pulsation modes. Each mode is symmetric about the mesh's
      ``rotation_axis`` tilted by ``pulsation_angles`` about this axis.

   .. py:attribute:: pulsation_angles
      :type: Float[Array, "n_puls_orders 1"]

      Tilt angles of pulsation modes, in degrees.

IcosphereModel
~~~~~~~~~~~~~~
.. autoclass:: spice.models.mesh_model.IcosphereModel
   :members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: count, index, construct

   .. method:: construct(n_vertices: int, radius: float, mass: float, parameters: Union[float, Float[Array, "n_mesh_elements n_parameters"]], parameter_names: List[str], max_pulsation_mode: int = 5, max_fourier_order: int = 5, override_log_g: bool = False, log_g_index: Optional[int] = None) -> IcosphereModel
      
      Constructs an IcosphereModel with specified stellar and mesh properties.

      This method generates an icosphere mesh and initializes the model with given parameters, including
      stellar properties (mass, radius) and mesh properties (vertices, faces, areas, centers). 
      It also handles the calculation of surface gravity (log g) values if required.

      :param n_vertices: Mesh resolution request, rounded to a discrete refinement level
      :param radius: Radius of the icosphere in solar radii
      :param mass: Mass of the stellar object in solar masses
      :param parameters: Scalar for one parameter, a list or 1-D array shared by all faces, or a 2-D array with one row per face. Converted to the active JAX floating-point dtype.
      :param parameter_names: Names of the parameters, used for identifying log g parameter
      :param max_pulsation_mode: Maximum pulsation mode for the model, defaults to 5
      :param max_fourier_order: Maximum order of Fourier series for pulsation calculation, defaults to 5
      :param override_log_g: If False (default), log g parameters are computed by SPICE from the model's mass and per-element radius. If True, explicitly passed log g values are kept as-is and a warning is issued.
      :param log_g_index: Index of the log g parameter in parameters array. Only needed when no name in parameter_names matches one of the recognized log g names (see LOG_G_NAMES)
      :return: An instance of IcosphereModel initialized with the specified properties

RocheModel
~~~~~~~~~~
See :ref:`the Roche section of the binaries page <tidally-distorted-roche-components>`.

.. autoclass:: spice.models.roche.RocheModel
   :members: construct, normals, mus, log_gs, mass_ratio, syncpar, separation, potential
   :show-inheritance:

.. autofunction:: spice.models.roche.critical_requiv

.. autofunction:: spice.models.roche.critical_potential

.. autofunction:: spice.models.roche.lagrange_l1

.. autofunction:: spice.models.roche.roche_potential

.. autofunction:: spice.models.roche.roche_gradient

.. autofunction:: spice.models.roche.semi_major_axis

.. autofunction:: spice.models.roche.eggleton_roche_lobe_radius

.. autofunction:: spice.models.roche.orient_roche

.. autofunction:: spice.models.roche.roche_eccentric_shape

.. autofunction:: spice.models.roche.reshape_roche

.. autofunction:: spice.models.roche.run_darkening

Constants
~~~~~~~~~
.. data:: spice.models.mesh_model.LOG_G_NAMES
   :type: List[str]
   :value: ['logg', 'loggs', 'log_g', 'log_gs', 'log g', 'log gs', 'surface gravity', 'surface gravities', 'surface_gravity', 'surface_gravities']

   Parameter names recognized as surface gravity (log g). If one of the mesh's
   ``parameter_names`` is in this list (or ``log_g_index`` is passed), that
   column is treated as log g and, unless ``override_log_g=True``, its values are
   replaced by log g computed from the model's mass and per-element center
   radius. If no name matches and no ``log_g_index`` is given, no parameter is
   treated as log g and nothing is computed.

The default line-of-sight vector is ``[0., 0., -1.]`` (observer → star, the
standard astronomical convention shared with the binary-orbit utilities) and
the default rotation axis is ``[0., 1., 0.]`` (in the default sky plane, so
rotation is viewed equator-on); both are created internally with the dtype
matching the active precision setting.

.. data:: spice.models.mesh_model.DEFAULT_MAX_PULSATION_MODE_PARAMETER
   :type: int
   :value: 5

   Default maximum pulsation mode.

.. data:: spice.models.mesh_model.DEFAULT_FOURIER_ORDER  
   :type: int
   :value: 5

   Default Fourier order for pulsations.


.. autofunction:: spice.models.mesh_model.calculate_log_gs

.. autofunction:: spice.models.mesh_model.correct_area_excess

.. autofunction:: spice.models.mesh_generation.icosphere


Coordinates and Helpers
-----------------------

Surface coordinates: ``theta`` is the colatitude measured from the rotation
axis and ``phi`` the azimuth about it, both in radians; latitudes and
longitudes are in degrees. See :doc:`conventions`.

.. autofunction:: spice.models.utils.lat_to_theta

.. autofunction:: spice.models.utils.lon_to_phi

.. autofunction:: spice.models.utils.theta_to_lat

.. autofunction:: spice.models.utils.phi_to_lon

.. autofunction:: spice.models.utils.inclination_to_los_axis

.. autofunction:: spice.models.utils.rotation_axis_frame

.. autofunction:: spice.models.utils.velocity_to_period

.. autofunction:: spice.models.utils.period_to_velocity

.. autofunction:: spice.models.utils.horizontal_to_radial_ratio

.. autofunction:: spice.models.utils.cast_to_los


Mesh Transformations
--------------------

.. py:module:: spice.models.mesh_transform

All transformations are functional: they return a new model and never mutate
in place. See :doc:`conventions` for units and sign conventions.

.. autofunction:: spice.models.mesh_transform.transform

.. autofunction:: spice.models.mesh_transform.update_parameter

.. autofunction:: spice.models.mesh_transform.update_parameters

Rotation
~~~~~~~~

.. autofunction:: spice.models.mesh_transform.add_rotation

.. autofunction:: spice.models.mesh_transform.evaluate_rotation

.. autofunction:: spice.models.mesh_transform.evaluate_rotation_at_times

.. autofunction:: spice.models.mesh_transform.evaluate_body_orbit

Pulsations
~~~~~~~~~~

.. autofunction:: spice.models.mesh_transform.add_pulsation

.. autofunction:: spice.models.mesh_transform.add_pulsations

.. autofunction:: spice.models.mesh_transform.evaluate_pulsations

.. autofunction:: spice.models.mesh_transform.reset_pulsations

.. autoclass:: spice.models.mesh_transform.PulsationTeff

.. autoclass:: spice.models.mesh_transform.PulsationTeffState

.. autofunction:: spice.models.mesh_transform.adiabatic_teff

Spots
~~~~~

.. autofunction:: spice.models.spots.add_spot

.. autofunction:: spice.models.spots.add_spots

.. autofunction:: spice.models.spots.add_spherical_harmonic_spot

.. autofunction:: spice.models.spots.add_spherical_harmonic_spots


Mesh View and Occlusion
-----------------------

.. autofunction:: spice.models.mesh_view.get_mesh_view

.. autofunction:: spice.models.mesh_view.visible_area

.. autofunction:: spice.models.mesh_view.resolve_occlusion


Binaries and Orbits
-------------------

.. autoclass:: spice.models.binary.Binary
   :members: from_bodies

.. autofunction:: spice.models.binary.add_orbit

.. autofunction:: spice.models.binary.evaluate_orbit

.. autofunction:: spice.models.binary.evaluate_orbit_at_times

.. autofunction:: spice.models.binary.evaluate_orbit_at_times_stacked

.. autofunction:: spice.models.binary.v_evaluate_orbit

.. autofunction:: spice.models.binary.v_evaluate_orbit_stacked

.. autofunction:: spice.models.eclipse_utils.find_eclipses

.. autofunction:: spice.models.eclipse_utils.find_binary_eclipses

.. autofunction:: spice.models.orbit_utils.get_orbit_jax

.. autofunction:: spice.models.orbit_utils.true_anomaly

.. autofunction:: spice.models.orbit_utils.solve_kepler_E

.. autofunction:: spice.models.orbit_utils.relative_pos_vel_at

.. autofunction:: spice.models.orbit_utils.eclipse_timestamps_kepler

.. autofunction:: spice.models.orbit_utils.warn_if_epoch_precision_lost


Irradiation (Reflection Effect)
-------------------------------

See :doc:`irradiation`.

.. automodule:: spice.models.irradiation

.. autoclass:: spice.models.irradiation.IrradiationSettings

.. autofunction:: spice.models.irradiation.run_heating

.. autofunction:: spice.models.irradiation.irradiate_binary

.. autofunction:: spice.models.irradiation.mutual_irradiation

.. autofunction:: spice.models.irradiation.solve_mutual_radiosity

.. autofunction:: spice.models.irradiation.visible_face_counts

.. autofunction:: spice.models.irradiation.redistribute_absorbed

.. autofunction:: spice.models.irradiation.scattered_light

.. autofunction:: spice.models.irradiation.planck_sed

.. autofunction:: spice.models.irradiation.irradiate_by_mesh

.. autofunction:: spice.models.irradiation.irradiate_by_emitters

.. autofunction:: spice.models.irradiation.irradiate_by_point_source

.. autofunction:: spice.models.irradiation.apply_incident_flux

.. autofunction:: spice.models.irradiation.incident_flux_from_emitters

.. autofunction:: spice.models.irradiation.incident_flux_from_point_source

.. autofunction:: spice.models.irradiation.coupling_matrix

.. autofunction:: spice.models.irradiation.mesh_normals

.. autofunction:: spice.models.irradiation.mesh_physical_areas

.. autofunction:: spice.models.irradiation.fit_limb_darkening

.. autofunction:: spice.models.irradiation.bolometric_limb_darkening

.. autodata:: spice.models.irradiation.EDDINGTON_LD

.. autofunction:: spice.models.irradiation.limb_darkening_profile

.. autofunction:: spice.models.irradiation.limb_darkening_flux_integral


Collector Swarms
----------------

.. automodule:: spice.models.swarm

.. autoclass:: spice.models.swarm.Swarm

.. autofunction:: spice.models.swarm.dyson_swarm

.. autofunction:: spice.models.swarm.evaluate_swarm

.. autofunction:: spice.models.swarm.occlude_by_swarm

.. autofunction:: spice.models.swarm.swarm_transmission

.. autofunction:: spice.models.swarm.swarm_temperatures

.. autofunction:: spice.models.swarm.irradiate_by_swarm

.. autofunction:: spice.models.swarm.swarm_observed_flux

.. autofunction:: spice.models.swarm.swarm_visible_fractions

.. autofunction:: spice.models.swarm.reflected_fraction


PHOEBE Integration
------------------

Available with the ``phoebe`` extra; see :doc:`phoebe_integration`.

.. autoclass:: spice.models.binary.PhoebeBinary
   :members: construct

.. autoclass:: spice.models.phoebe_model.PhoebeModel
   :members: construct

.. autoclass:: spice.models.phoebe_utils.PhoebeConfig
   :members:

.. autoclass:: spice.models.phoebe_utils.Component
   :members:
   :undoc-members:


Spectral Synthesis
------------------

.. autofunction:: spice.spectrum.spectrum.simulate_observed_flux

.. autofunction:: spice.spectrum.spectrum.simulate_monochromatic_luminosity

.. autofunction:: spice.spectrum.spectrum.luminosity

.. autofunction:: spice.spectrum.spectrum.absolute_bol_luminosity

.. autofunction:: spice.spectrum.utils.apply_spectral_resolution

.. autofunction:: spice.spectrum.utils.apply_variable_resolution

Constants (``spice.spectrum``):

.. data:: spice.spectrum.utils.ERG_S_TO_W
   :value: 1e-07

   erg/s to W.

.. data:: spice.spectrum.utils.SPHERE_STERADIAN
   :value: 4π

   Solid angle of a full sphere [sr].

.. data:: spice.spectrum.utils.ZERO_POINT_LUM_W
   :value: 3.0128e+28

   Zero-point luminosity of the IAU 2015 absolute bolometric magnitude scale
   (:math:`M_\mathrm{bol} = 0`) [W].
   :func:`~spice.spectrum.spectrum.absolute_bol_luminosity` uses the equivalent
   offset :math:`2.5 \log_{10} L_0 = 71.1974` mag.

Wavelength coverage
~~~~~~~~~~~~~~~~~~~

.. automodule:: spice.spectrum.wavelength_coverage
   :members: WavelengthCoverageWarning, emulator_wavelength_range, warn_if_outside_emulator_range, warn_if_passband_uncovered

Limb darkening and line profiles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Building blocks of :class:`~spice.spectrum.blackbody.Blackbody` (optional limb
darkening), :class:`~spice.spectrum.physical_line_emulator.PhysicalLineEmulator`
and custom emulators (see :doc:`custom_emulators`).

.. autofunction:: spice.spectrum.limb_darkening.limb_darkening

.. autofunction:: spice.spectrum.limb_darkening.get_limb_darkening_law_id

.. autofunction:: spice.spectrum.line_profile.line_profile

.. autofunction:: spice.spectrum.line_profile.get_line_profile_id


Emulators
---------

.. autoclass:: spice.spectrum.spectrum_emulator.SpectrumEmulator
   :members:

.. autoclass:: spice.spectrum.blackbody.Blackbody
   :members:

.. autoclass:: spice.spectrum.gaussian_line_emulator.GaussianLineEmulator
   :members:

.. autoclass:: spice.spectrum.physical_line_emulator.PhysicalLineEmulator
   :members:

.. autoclass:: spice.spectrum.user_spectrum_interpolator.UserSpectrumInterpolator
   :members:

Neural-network bundles (``aemu`` extra; see :doc:`aemu_integration`):

.. autoclass:: spice.spectrum.aemu_spectrum_emulator.AemuSpectrumEmulator
   :members: stellar_parameter_names, min_stellar_parameters, max_stellar_parameters, wavelength_range, to_parameters, scale_parameters, flux, intensity

.. autoclass:: spice.spectrum.aemu_spectrum_emulator.PretrainedAemuSpectrumEmulator

.. autoclass:: spice.spectrum.aemu_spectrum_emulator.FluxPretrainedAemuSpectrumEmulator

.. autoclass:: spice.spectrum.aemu_spectrum_emulator.IntensityPretrainedAemuSpectrumEmulator


Grid Interpolation
------------------

Available with the ``grid`` extra; see :doc:`spectral_grids`.

.. autoclass:: spice.spectrum.lazy_zarr_interpolator.LazyZarrInterpolator
   :members: to_parameters, get_weighted_batch, is_in_bounds

.. autoclass:: spice.spectrum.lazy_zarr_interpolator.IntensityLazyZarrInterpolator
   :members: intensity, flux

.. autoclass:: spice.spectrum.lazy_zarr_interpolator.FluxLazyZarrInterpolator
   :members: intensity, flux

.. autoclass:: spice.spectrum.lazy_zarr_interpolator.GridIndex

.. autoclass:: spice.spectrum.lazy_zarr_interpolator.SparseGridIndex

.. autofunction:: spice.spectrum.generate_zarr_index.write_index_parquet

.. autofunction:: spice.spectrum.generate_zarr_index.build_index_frame_from_zarr

.. autofunction:: spice.spectrum.generate_zarr_index.geometry_labels_from_logg


Synthetic Photometry
--------------------

The available passbands are listed in :doc:`synthetic_photometry`.

.. autoclass:: spice.spectrum.filter.Filter
   :members:

.. autofunction:: spice.spectrum.spectrum.AB_passband_luminosity

.. autofunction:: spice.spectrum.spectrum.ST_passband_luminosity

.. autofunction:: spice.spectrum.spectrum.Vega_passband_luminosity


Plotting
--------

.. autofunction:: spice.plots.plot_mesh.plot_2D

.. autofunction:: spice.plots.plot_mesh.plot_3D

.. autofunction:: spice.plots.plot_mesh.plot_3D_binary

.. autofunction:: spice.plots.plot_mesh.plot_3D_sequence

.. autofunction:: spice.plots.plot_mesh.plot_3D_mesh_and_spectrum

Animations (each renders the frames, writes them to ``filename`` with
:func:`~spice.plots.plot_mesh.smart_save` and returns ``filename``):

.. autofunction:: spice.plots.plot_mesh.animate_single_star

.. autofunction:: spice.plots.plot_mesh.animate_mesh_and_spectra

.. autofunction:: spice.plots.plot_mesh.animate_binary

.. autofunction:: spice.plots.plot_mesh.animate_binary_and_spectrum

.. autofunction:: spice.plots.plot_mesh.animate_binary_and_separate_spectra

.. autofunction:: spice.plots.plot_mesh.animate_binary_and_lightcurve

.. autofunction:: spice.plots.plot_mesh.smart_save

Pulsation visualization helpers (scalar projections of
``mesh.pulsation_velocities``):

.. automodule:: spice.plots.plot_pulsations
   :members: PULSATION_FIELDS, compute_pulsation_scalar, plot_pulsation_map, plot_pulsation_components, plot_pulsation_cross_section, plot_pulsation_phase_grid, animate_pulsation_phase
