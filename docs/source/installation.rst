Installation
============

SPICE is published on PyPI as ``stellar-spice`` and installs as the ``spice``
package. Python 3.11 or newer is required; the current JAX backend uses
NumPy >=2.0,<3 with JAX and JAXlib >=0.10:

.. code-block:: bash

    pip install stellar-spice

The core install covers mesh modelling, blackbody and analytic line-profile
synthesis, native binaries, synthetic photometry, and plotting.

Optional extras
---------------

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - Extra
     - Enables
     - Installs
   * - ``[grid]``
     - Zarr-backed model-atmosphere grid interpolation
       (:doc:`spectral_grids`)
     - ``zarr``, ``pandas``, ``polars``, ``pyarrow``
   * - ``[phoebe]``
     - Importing Roche-lobe geometry and tidally distorted binary meshes
       from PHOEBE (:doc:`phoebe_integration`)
     - ``phoebe``
   * - ``[huggingface]``
     - Downloading pretrained emulator bundles from Hugging Face
     - ``huggingface-hub``
   * - ``[aemu]``
     - Neural-network spectrum emulators loaded as bundles
       (:doc:`aemu_integration`); TransformerPayne bundles need 64-bit JAX
     - ``astro-emulators-toolkit`` (>= 0.2)
   * - ``[dev]``
     - Running the test suite
     - ``pytest``, ``pytest-datadir``, ``coverage``, ``chex``
   * - ``[cuda12]``
     - NVIDIA GPU on Linux, CUDA 12 wheels
     - ``jax[cuda12]``
   * - ``[cuda13]``
     - NVIDIA GPU on Linux, CUDA 13 wheels
     - ``jax[cuda13]``

The science extras combine freely, e.g.:

.. code-block:: bash

    pip install "stellar-spice[grid,phoebe]"

``[cuda12]`` and ``[cuda13]`` are mutually exclusive. The default install
(no CUDA extra) is CPU JAX. See `JAX: CPU or GPU`_ below.

Updating an existing environment
--------------------------------

The former NumPy 1.26 constraint is incompatible with the current JAX
requirement. Use Python 3.11 or newer and let the package requirements
resolve together. For the development checkout, start from its root.

With uv (creates ``.venv`` from ``uv.lock`` and ``.python-version``):

.. code-block:: bash

    uv sync
    uv run python -c "import spice; print(spice.__file__)"

Add optional extras with ``uv sync --extra grid`` (and ``phoebe``,
``huggingface``, ``aemu`` as needed). For an NVIDIA GPU on Linux, add
exactly one of ``--extra cuda12`` or ``--extra cuda13``. Do not use
``uv sync --all-extras``: that requests both CUDA extras, which conflict.

With pip:

.. code-block:: bash

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -e ".[dev]"
    python -m pip check

See :doc:`conventions` for changes affecting existing scientific results.

Verifying the install
---------------------

.. code-block:: python

    from spice.models import IcosphereModel
    from spice.spectrum import Blackbody

    bb = Blackbody()
    star = IcosphereModel.construct(100, 1., 1., bb.solar_parameters, bb.parameter_names)
    print(star.d_vertices.shape)

    import jax
    print(jax.__version__, jax.devices())

JAX: CPU or GPU
---------------

``pip install stellar-spice`` and ``uv sync`` install CPU JAX (``jax`` plus a
matching ``jaxlib``). That is the right build on macOS, on Windows, and on
Linux machines without an NVIDIA GPU. A GPU is used only when a CUDA plugin
is installed *and* JAX can see the device.

CPU (default)
^^^^^^^^^^^^^

.. code-block:: bash

    pip install stellar-spice
    # or, from a checkout:
    uv sync

NVIDIA GPU (Linux only)
^^^^^^^^^^^^^^^^^^^^^^^

CUDA wheels exist for Linux x86_64 and aarch64. Pick one extra:

* ``cuda12``: NVIDIA driver >= 525, GPU compute capability >= 5.2
  (Maxwell or newer). Use this for V100 (SM 7.0) and for older drivers.
* ``cuda13``: NVIDIA driver >= 580, GPU compute capability >= 7.5
  (Turing or newer). JAX recommends this path for new installs.

.. code-block:: bash

    pip install "stellar-spice[cuda12]"
    # or: pip install "stellar-spice[cuda13]"

    # from a checkout, with the other extras you need:
    uv sync --extra cuda12 --extra grid

The CUDA extra pulls NVIDIA runtime wheels from PyPI. A system CUDA toolkit
is not required. Check the driver with ``nvidia-smi``. Its ``CUDA Version``
line is the driver's capability, not proof that a toolkit is installed.

Verify the backend
^^^^^^^^^^^^^^^^^^

.. code-block:: bash

    uv run python -c "import jax; print(jax.__version__, jax.devices())"

A CPU install prints ``CpuDevice``. A working GPU install prints
``CudaDevice``. If you asked for CUDA and still see only ``CpuDevice``, the
plugin did not load: JAX has fallen back to CPU.

Caveats
^^^^^^^

* ``jax`` and ``jaxlib`` must be the same version. The resolver normally
  keeps them matched; a mixed pair from an older environment is a common
  cause of import or runtime failures. Recreate the environment rather than
  upgrading one of the two by hand.
* JAX 0.11 and later need Python 3.12 or newer. On Python 3.11 the resolver
  installs the latest JAX that still supports 3.11 (currently 0.10.2).
* CUDA extras fail to resolve on macOS and native Windows, because those
  platforms have no CUDA plugin wheels. That failure is intentional. JAX
  treats NVIDIA GPU support on Windows WSL2 as experimental.
* On macOS, SPICE forces ``JAX_PLATFORMS=cpu`` unless you set the variable
  yourself. The experimental Metal backend is slower than CPU for this
  workload and numerically unreliable. JAX documents Mac GPU as unsupported
  and recommends the CPU install. Hybrid precision turns on only when the
  default device cannot run float64, or when you call
  ``enable_hybrid_precision()``. A visible Mac GPU beside a CPU default
  device does not rewrite mesh dtype. The Mac GPU path needs
  ``JAX_PLATFORMS=cpu,mtl``: wavelengths stay float64 on the CPU and meshes
  stay float32. See :doc:`conventions`.
* Keep a single JAX build in the environment. ``conda install jax`` from
  conda-forge can pull a CUDA ``jaxlib`` on Linux machines with an NVIDIA
  driver, which then disagrees with a pip CPU install. Recreate the uv
  environment from ``uv.lock`` if the backends have been mixed.
* If a CUDA install loads the wrong libraries, check that
  ``LD_LIBRARY_PATH`` is unset. It can override the NVIDIA wheels that came
  with the extra.
* After switching between CPU and GPU, run ``uv sync`` again with the extra
  you want, or recreate ``.venv``.
* Double precision is highly encouraged via
  ``jax.config.update("jax_enable_x64", True)``; see :doc:`conventions`.
  Consumer GPUs run float64 slowly; data-centre GPUs are the usual choice
  for SPICE on GPU. See :doc:`performance`.
