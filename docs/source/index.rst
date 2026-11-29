SPICE: SPectral Integration Compiled Engine
===========================================

SPICE (SPectral Integration Compiled Engine) is a Python library designed for simulating synthetic **spectra of inhomogeneous stellar surfaces**.

The core principle of SPICE is numerical integration over a stellar surface. Here's how it works:

1. The stellar surface is divided into many small elements using tessellation.
2. For each surface element, a synthetic spectrum is calculated.
3. These individual spectra are then summed to produce the final, integrated spectrum of the entire stellar surface.

This approach allows SPICE to accurately model stars with inhomogeneous surfaces, including features like spots, temperature variations, or chemical abundance patterns.

SPICE offers the following capabilities:

1. **Stellar Surface Modeling**:
   - Create icosphere models of stellar surfaces with varying resolutions
   - Add spots and other surface features to the stellar models
   - Implement rotation and pulsations for stellar mesh models

2. **Spectral Synthesis**:
   - Generate synthetic spectra using various models (e.g., Blackbody, neural-network aemu bundles)
   - Simulate observed flux for different stellar configurations with varying resolutions
   - Account for Doppler shifts in spectral calculations

3. **Synthetic Photometry**:
   - Calculate monochromatic and bolometric luminosities
   - Compute magnitudes in various photometric systems (e.g., AB, ST)
   - Support for multiple standard filters (e.g., Johnson-Cousins, Gaia, 2MASS)

4. **Binary System Modeling**:
   - Simulate synthetic spectra and photometry for binary star systems
   - Account for eclipsing

5. **Data Visualization**:
   - 3D plotting of stellar surface models
   - Spectrum visualization tools

6. **Performance Optimization**:
   - Utilize JAX for efficient computations
   - Support for GPU acceleration

7. **Interoperability**:
   - Import of Roche-lobe geometry and binary meshes from PHOEBE


The underlying spectrum model is configurable — machine-learning emulators are consumed as ``astro-emulators-toolkit`` (aemu) bundles; see :doc:`aemu_integration`.

.. note::

   This project is under active development.

Contents
--------

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   introduction
   installation
   quickstart
   gallery

.. toctree::
   :maxdepth: 2
   :caption: User guide

   conventions
   mesh
   spectral_synthesis
   aemu_integration
   synthetic_photometry
   binaries
   irradiation
   phoebe_integration
   gradients
   performance

.. toctree::
   :maxdepth: 2
   :caption: Extending

   custom_emulators
   spectral_grids

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Data

   paper_data

Citation
--------

A preprint describing SPICE is available on
`arXiv <https://arxiv.org/abs/2511.10998>`_. Please cite it if you use SPICE
in your work.
