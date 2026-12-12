_lazy_imports = {
    # model.py
    "Model": ".model",
    # mesh_generation.py
    "icosphere": ".mesh_generation",
    # mesh_model.py
    "IcosphereModel": ".mesh_model",
    # roche.py
    "RocheModel": ".roche",
    "roche_potential": ".roche",
    "critical_potential": ".roche",
    "critical_requiv": ".roche",
    "run_darkening": ".roche",
    "run_heating": ".irradiation",
    "roche_eccentric_shape": ".roche",
    "lagrange_l1": ".roche",
    "semi_major_axis": ".roche",
    "eggleton_roche_lobe_radius": ".roche",
    "MeshModel": ".mesh_model",
    "correct_area_excess": ".mesh_model",
    # mesh_transform.py
    "PulsationTeff": ".mesh_transform",
    "PulsationTeffState": ".mesh_transform",
    "adiabatic_teff": ".mesh_transform",
    # spots.py
    "add_spot": ".spots",
    "add_spots": ".spots",
    "add_spherical_harmonic_spot": ".spots",
    "add_spherical_harmonic_spots": ".spots",
    # binary.py
    "Binary": ".binary",
    # utils.py
    "lat_to_theta": ".utils",
    "lon_to_phi": ".utils",
    "theta_to_lat": ".utils",
    "phi_to_lon": ".utils",
    "horizontal_to_radial_ratio": ".utils",
    # eclipse_utils.py
    "find_eclipses": ".eclipse_utils",
    "find_binary_eclipses": ".eclipse_utils",
    # irradiation.py
    "irradiate_by_point_source": ".irradiation",
    "irradiate_by_emitters": ".irradiation",
    "irradiate_by_mesh": ".irradiation",
    "apply_incident_flux": ".irradiation",
    "mutual_irradiation": ".irradiation",
    "irradiate_binary": ".irradiation",
    "IrradiationSettings": ".irradiation",
    "scattered_light": ".irradiation",
    "planck_sed": ".irradiation",
    "redistribute_absorbed": ".irradiation",
    "fit_limb_darkening": ".irradiation",
    "bolometric_limb_darkening": ".irradiation",
    "EDDINGTON_LD": ".irradiation",
    # swarm.py
    "Swarm": ".swarm",
    "dyson_swarm": ".swarm",
    "evaluate_swarm": ".swarm",
    "swarm_transmission": ".swarm",
    "occlude_by_swarm": ".swarm",
    "swarm_temperatures": ".swarm",
    "irradiate_by_swarm": ".swarm",
    "swarm_observed_flux": ".swarm",
}

# PHOEBE-related imports
_phoebe_imports = {
    "PhoebeModel": ".phoebe_model",
    "PhoebeBinary": ".binary",
}


def __getattr__(name):
    if name in _lazy_imports:
        import importlib
        module = importlib.import_module(_lazy_imports[name], __package__)
        return getattr(module, name)

    if name in _phoebe_imports:
        try:
            import importlib
            module = importlib.import_module(_phoebe_imports[name], __package__)
            return getattr(module, name)
        except Exception as e:
            # PHOEBE is an optional dependency and is notoriously fragile to
            # import (it may even raise non-ImportError errors on a version
            # mismatch), so we catch broadly — but chain the original error so
            # the real cause isn't hidden behind a generic message.
            raise AttributeError(
                f"{name} requires the optional PHOEBE dependency, which could "
                f"not be imported ({type(e).__name__}: {e})"
            ) from e

    if name == "PHOEBE_AVAILABLE":
        try:
            import importlib
            importlib.import_module(".phoebe_model", __package__)
            return True
        except Exception:
            return False

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_lazy_imports) | set(_phoebe_imports)
                  | {"PHOEBE_AVAILABLE"})
