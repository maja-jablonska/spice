![spice logo](https://raw.githubusercontent.com/maja-jablonska/spice/main/docs/img/spice_pink.svg)

# SPICE: SPectral Integration Compiled Engine

A comprehensive Python library for modeling and analyzing stellar spectra with inhomogeneous surfaces, supporting rotation, pulsations, spots, and binary star systems.

The paper is submitted and available as a [preprint](https://arxiv.org/abs/2511.10998).

## Installation

Use Python **3.11 or newer**. The current dependency constraints require
JAX/JAXlib ≥0.10 and NumPy ≥2.0,<3. Install from PyPI:

```bash
pip install stellar-spice
```

From a checkout, [uv](https://docs.astral.sh/uv/) creates `.venv` and installs
the package with the locked development dependencies:

```bash
uv sync
uv run pytest
```

That default install is **CPU JAX**. Optional extras still use pip, or
`uv sync --extra grid` (and `phoebe`, `huggingface`, `aemu`) from a checkout.

For an NVIDIA GPU on Linux, install exactly one CUDA extra:

```bash
pip install "stellar-spice[cuda12]"    # older drivers, V100-class GPUs
pip install "stellar-spice[cuda13]"    # driver >= 580, Turing or newer
# checkout:
uv sync --extra cuda12
```

CUDA wheels are Linux-only. On macOS, SPICE uses the CPU backend. Confirm
the device with `python -c "import jax; print(jax.devices())"`: `CpuDevice`
or `CudaDevice`. Details are on the installation docs page.

For PHOEBE integration support:

```bash
pip install "stellar-spice[phoebe]"
```

For zarr-backed model-atmosphere grid interpolation (`LazyZarrInterpolator` and friends):

```bash
pip install "stellar-spice[grid]"
```

For neural-network emulator bundles (aemu), such as the paper's `mjablonska/TPayne-spice-harps-interp`:

```bash
pip install "stellar-spice[aemu]"
```

Wavelength-conditioned aemu bundles need 64-bit JAX: set `JAX_ENABLE_X64=1` (or call
`jax.config.update("jax_enable_x64", True)`) before importing SPICE. Hybrid
precision stays off unless the default device cannot run float64, or you call
`spice.utils.dtypes.enable_hybrid_precision()`. A Mac GPU that is merely visible
beside a CPU default device does not turn it on. Apple GPUs cannot run float64,
so the Mac GPU path needs `JAX_PLATFORMS=cpu,mtl`: wavelengths stay float64 on
the CPU, meshes stay float32, and the float32 network runs on the GPU.
Spherical-harmonic, occlusion, and orbit float64 work also stays on the CPU.


## Documentation

📖 Read the full [documentation](https://spice.readthedocs.io) for detailed API reference and tutorials.

The grids and model outputs behind the paper are in the Hugging Face dataset [mjablonska/spice-paper-data](https://huggingface.co/datasets/mjablonska/spice-paper-data); `python tutorial/paper_results/fetch_paper_data.py` downloads them (see the *Paper data* page of the documentation).

## Key Features

### 🌟 **Stellar Surface Modeling**

- **Mesh-based stellar surfaces** using icosphere discretization
- **Inhomogeneous temperature distributions** across stellar surfaces
- **Surface gravity variations** accounting for rotation and shape distortions
- **Line-of-sight velocity calculations** for Doppler shift effects

### 🔄 **Stellar Rotation**

- **Solid-body (rigid) rotation** with a configurable axis and equatorial velocity
- **Rotational broadening** effects on spectral lines
- **Surface velocity field** calculations
- **Time-dependent spectral variations** due to rotation

### 🌊 **Stellar Pulsations**

- **Spherical harmonic pulsation modes** (l, m modes)
- **Fourier series parameterization** for complex pulsation patterns
- **Multi-mode pulsations** with different periods and amplitudes
- **Surface displacement and velocity** calculations

### 🌑 **Stellar Spots**

- **Spherical harmonic spot modeling** for complex spot distributions
- **Temperature contrast** between spots and photosphere
- **Spots that rotate with the surface**
- **Spot-induced spectral variations**

### ⭐ **Binary Star Systems**

- **Full orbital dynamics** with Keplerian orbits
- **Mutual eclipses** and occultations resolved on the projected meshes
- **Native Roche geometry** — tidally and rotationally distorted components (`RocheModel`) with gravity darkening, synchronous rotation and ellipsoidal variation, re-shaped along eccentric orbits, differentiable in their radii and mass ratio
- **PHOEBE integration** — import Roche-lobe geometry and tidally distorted binary meshes computed by PHOEBE

### ☀️ **Irradiation and the Reflection Effect**

- **Mutual heating of binary components** — a two-body radiosity solver (light bounces back and forth), equivalent to PHOEBE's Wilson and Horvat schemes and validated against PHOEBE to < 0.02 mmag in light curves and 0.001 km/s in radial velocities
- **Limb-darkened emitters**, heat **redistribution** (local, horizontal, global), **scattered light** in the source's colours, and **shadowing** by third bodies
- **Works on SPICE meshes (spherical or Roche) and PHOEBE meshes**, and in spectra: heated hemispheres change line depths and radial velocities, not just the light curve
- **Fully differentiable** — fit albedos, inclinations and radii of reflection binaries with gradients

### 📊 **Spectral Synthesis**

- **Blackbody radiation** for basic stellar modeling
- **Model-atmosphere grid interpolation** from precomputed, zarr-backed grids
- **Analytic line-profile emulators** (Gaussian and physical)
- **Neural-network emulator (aemu) bundles** for ML-based spectral synthesis
- **Custom spectral models** via the `SpectrumEmulator` interface

### 🔍 **Synthetic Photometry**

- **Multiple passband support** (Johnson, Stromgren, Gaia, etc.)
- **AB, ST and Vega magnitude systems**
- **Bolometric luminosity** computations
- **Time-series photometry** for variable stars

### 🎯 **Advanced Features**

- **JAX-based computations** for fast, differentiable calculations
- **GPU acceleration** support
- **3D visualization** of stellar surfaces and binary systems
- **Animation capabilities** for time-evolving systems
- **Occlusion handling** for complex geometries
- **Collector swarms** (`spice.models.swarm`): occultation, thermal emission, reflected light and back-warming by swarms of orbiting panels

## Quick Start

### Basic Stellar Model

```python
import numpy as np
from spice.models import IcosphereModel
from spice.models.mesh_transform import add_rotation, evaluate_rotation
from spice.spectrum import simulate_observed_flux, Blackbody

bb = Blackbody()

# Create a solar-like star
star = IcosphereModel.construct(
    n_vertices=1000,                 # Resolution request; rounded to a refinement level
    radius=1.0,                      # Solar radii
    mass=1.0,                        # Solar masses
    parameters=bb.solar_parameters,
    parameter_names=bb.parameter_names,
)

# Add solid-body rotation (equatorial velocity in km/s) and evaluate it at t = 0 s
star = evaluate_rotation(add_rotation(star, rotation_velocity=2.0), 0.)

# Generate the disc-integrated spectrum. simulate_observed_flux expects *log10*
# wavelengths and returns an (n_wavelengths, 2) array whose columns are the
# disc-integrated emulator channels (flux and continuum; column 0 is the flux).
wavelengths = np.logspace(3, 4, 1000)            # 1000-10000 Å
flux = simulate_observed_flux(bb.intensity, star, np.log10(wavelengths))
```

The flux is in erg/s/cm²/Å at the default distance of 10 pc. Pass linear
wavelengths in Å and `flux[:, 0]` directly to the AB, ST, or Vega magnitude
functions; no spectral-density conversion is needed. See the
[photometry guide](https://spice.readthedocs.io/en/latest/synthetic_photometry.html).

For a custom viewing direction, call `get_mesh_view` before `add_rotation`
to choose an equator-on default axis. Changing the view of an already
rotating model preserves its physical axis; looking along that axis gives
zero projected rotational velocity.

### Binary Star System

```python
import numpy as np
import jax.numpy as jnp
from spice.models import IcosphereModel, Binary
from spice.models.binary import add_orbit, evaluate_orbit_at_times
from spice.models.mesh_view import get_mesh_view
from spice.spectrum import simulate_observed_flux, Blackbody, AB_passband_luminosity
from spice.spectrum.filter import GaiaG

bb = Blackbody()
los = jnp.array([0.0, 0.0, -1.0])  # line of sight (observer -> star); orbit inclination is measured from +z

# Create binary components. Meshes already use the default line of sight above;
# get_mesh_view only matters for a different one, which both components must share.
primary = get_mesh_view(
    IcosphereModel.construct(1000, 1.0, 1.0, bb.solar_parameters, bb.parameter_names), los)
secondary = get_mesh_view(
    IcosphereModel.construct(1000, 0.8, 0.8, bb.solar_parameters, bb.parameter_names), los)

# Assemble the system
binary = Binary.from_bodies(primary, secondary)

# A close, edge-on orbit (P ~ 3.65 days) so the components eclipse
binary = add_orbit(
    binary,
    P=0.01,                   # orbital period [years]
    ecc=0.0,                  # eccentricity
    T=0.0,                    # time of periastron passage [years]
    i=np.pi / 2,              # inclination [rad], edge-on
    omega=0.0,                # argument of periastron [rad]
    Omega=0.0,                # longitude of the ascending node [rad]
    mean_anomaly=0.0,         # additive phase offset from periastron timing [rad]
    reference_time=0.0,       # reference time [years]
    vgamma=0.0,               # systemic velocity [km/s]
    orbit_resolution_points=20,
)

# Evaluate the orbit across one period (eclipses/occlusions resolved internally).
# Each step resolves occlusions between two 1280-face meshes; on a laptop CPU
# the 20 steps take under a minute or two.
times = jnp.linspace(0.0, 0.01, 20)
primaries, secondaries = evaluate_orbit_at_times(binary, times)

# Combined Gaia G-band light curve
wavelengths = np.linspace(900, 40000, 1000)
gaia_g = GaiaG()
light_curve = [
    AB_passband_luminosity(
        gaia_g,
        wavelengths,
        simulate_observed_flux(bb.intensity, p1, np.log10(wavelengths))[:, 0]
        + simulate_observed_flux(bb.intensity, p2, np.log10(wavelengths))[:, 0],
    )
    for p1, p2 in zip(primaries, secondaries)
]
```

### Reflection Effect

Irradiation is an option of the orbit functions: every epoch is heated from
the intrinsic models, so it never compounds.

```python
from spice.models import IrradiationSettings, EDDINGTON_LD

settings = IrradiationSettings(
    teff_index1=0,                       # Teff column (bb.parameter_names == ["Teff"])
    albedo1=0.0, albedo2=0.4,            # PHOEBE's irrad_frac_refl_bol = 1 - albedo
    ld_law1=EDDINGTON_LD[0], ld_coeffs1=EDDINGTON_LD[1],   # bolometric limb darkening
)
primaries, secondaries = evaluate_orbit_at_times(binary, times, irradiation=settings)
```

![Reflection effect in an sdB + M dwarf binary](https://raw.githubusercontent.com/maja-jablonska/spice/main/docs/img/irradiation_animation.gif)

See the *Irradiation and the Reflection Effect* page of the documentation for
heat redistribution, scattered light, PHOEBE meshes and gradient fits.

### PHOEBE Integration

```python
import numpy as np
import phoebe
from phoebe.parameters.dataset import _mesh_columns
from spice.models import PhoebeBinary
from spice.models.binary import evaluate_orbit
from spice.models.phoebe_utils import PhoebeConfig
from spice.spectrum import simulate_observed_flux, Blackbody

bb = Blackbody()

# Build a PHOEBE binary and compute a mesh dataset (standard PHOEBE workflow)
b = phoebe.default_binary()
times = np.linspace(0, 1, 10)
b.add_dataset('mesh', compute_times=times, columns=_mesh_columns, dataset='mesh01')
b.add_dataset('orb', compute_times=times, dataset='orb01')
b.run_compute(coordinates='uvw', overwrite=True)

# Wrap the PHOEBE meshes for SPICE (PHOEBE models are read-only inside SPICE)
config = PhoebeConfig(b, 'mesh01')
pb = PhoebeBinary.construct(config, ['teff', 'logg', 'abun'])

# Evaluate the components at a snapshot time, then synthesise the spectrum
# (t = 0 is the primary eclipse of the default binary, so pick a later time)
primary, secondary = evaluate_orbit(pb, config.times[2])
wavelengths = np.logspace(3, 4, 1000)
flux = simulate_observed_flux(bb.intensity, primary, np.log10(wavelengths))
```

## Performance

- **JAX-powered computations** for fast, vectorized operations
- **GPU acceleration** support for large-scale calculations
- **Efficient mesh operations** with optimized occlusion algorithms
- **Memory-efficient** spectral synthesis for time-series data

## Known internals caveat

### Mesh area conventions (slated for cleanup)

`MeshModel` currently exposes two area arrays that **follow different unit
conventions**:

| Property | Convention | Sum over the mesh |
|---|---|---|
| `m.areas` / `m.base_areas` | divided by the reference radius squared | ≈ 4π for an undeformed sphere |
| `m.cast_areas` / `m.visible_cast_areas` | physical R⊙² | ≈ 2π R² / ≈ π R² |

The sums above describe undeformed, uneclipsed spheres. Pulsations change
`m.areas` and the projected areas; the normalization still uses the reference
radius. With multiple modes, SPICE combines vertex displacements before
calculating the area change. Zero displacement preserves the original geometry.

Any code that integrates over the stellar surface must apply the matching
cgs prefactor:

- `simulate_observed_flux` integrates `m.visible_cast_areas` (already in
  R⊙²) and applies only the dimensionless dilution `(R⊙ / pc)² / d_pc²`.
- `simulate_monochromatic_luminosity` integrates `m.areas` (unit-sphere) and
  applies `R² × R⊙²[cm²]` to convert to cgs.

If you add a new integrator over either array, mirror the matching pattern.
This convention asymmetry is a known maintainability hazard and is slated
for future cleanup: once `m.areas` is normalised the same way as
`m.visible_cast_areas`, the cgs prefactor in
`simulate_monochromatic_luminosity` should be reduced to `R⊙²[cm²]` only,
matching the structure of `simulate_observed_flux`.

## Citation

If you use stellar-spice in your research, please cite:

```bibtex
@misc{spice,
      title={SPICE -- modelling synthetic spectra of stars with non-homogeneous surfaces}, 
      author={M. Jabłońska, T. Różański, L. Casagrande, H. Shah, P. A. Kołaczek-Szymański, M. Rychlicki and Yuan-Sen Ting},
      year={2025},
      eprint={2511.10998},
      archivePrefix={arXiv},
      primaryClass={astro-ph.SR},
      url={https://arxiv.org/abs/2511.10998}, 
}
```

## Contributing

We welcome contributions! Please see our [contributing guidelines](CONTRIBUTING.md) for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Built with [JAX](https://github.com/google/jax) for fast, differentiable computations
- Integrates with [PHOEBE](https://phoebe-project.org/) for binary star modeling
- Uses [astro-emulators-toolkit](https://pypi.org/project/astro-emulators-toolkit/) bundles for ML-based spectral synthesis

---

**A preprint describing SPICE is available on [arXiv](https://arxiv.org/abs/2511.10998).** See [Citation](#citation) if you use it in your work.
