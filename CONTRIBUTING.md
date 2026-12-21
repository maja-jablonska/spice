# Contributing to SPICE

Thanks for your interest in improving SPICE (`stellar-spice`)! This document
describes how to set up a development environment and the conventions the
project follows.

## Development setup

Use Python 3.11 or newer with NumPy 2 and JAX/JAXlib 0.10 or newer,
as declared in `pyproject.toml`. A fresh virtual environment avoids carrying
over the incompatible NumPy 1.26 pin from older checkouts.

```bash
# Clone your fork, then from the repository root:
uv sync

# To work on the optional integrations as well:
uv sync --extra phoebe --extra huggingface --extra aemu --extra grid

# NVIDIA GPU on Linux: add exactly one of
#   uv sync --extra cuda12
#   uv sync --extra cuda13
```

The default environment is CPU JAX. Check the backend with
`uv run python -c "import jax; print(jax.devices())"`. CUDA extras are
Linux-only and mutually exclusive; see `docs/source/installation.rst`.

pip still works if you prefer a manual virtual environment:

```bash
pip install -e ".[dev]"
pip install -e ".[dev,phoebe,huggingface,aemu]"
```

SPICE uses a `src/` layout. The test configuration in `pyproject.toml`
(`[tool.pytest.ini_options] pythonpath = ["src"]`) puts the package on the path
for the test run, so an editable install is the most reliable way to develop.

## Running the tests

```bash
uv run pytest                                   # full suite
uv run pytest tests/test_lazy_zarr_interpolator.py        # one file
uv run pytest tests/test_absolute_flux_units.py           # absolute flux calibration
```

The suite discovers both `test_*.py` files and pytest-BDD-style
`Test*`/`Describe*` classes with `test_`/`it_`/`and_`/`but_`/`they_` methods.

PHOEBE read-only model tests use deterministic in-memory mesh fixtures.
The integration smoke test skips when the optional `phoebe` package is absent;
core import failures fail the test. No external PHOEBE pickle is needed for
these checks. The suite normally enables JAX float64.

## Building the documentation

From the repository root:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -b html -W --keep-going docs/source docs/_build/html
```

Open `docs/_build/html/index.html` to review the result. This builds the API
reference from the source docstrings and treats Sphinx warnings as errors.
Run any examples you change as well: building a `code-block` does not execute
it. Read the Docs uses Python 3.11 and the same requirements file.

## Conventions

- **No mutation of models.** `MeshModel` is a JAX pytree; update state
  functionally via `_replace` / the helpers in `models/mesh_transform.py`.
- **Lazy imports.** Public symbols are registered in each subpackage's
  `__init__.py` `_lazy_imports` map (or exposed via `__getattr__`); avoid adding
  eager `from .foo import Bar` lines for heavy modules.
- **Optional dependencies** (`phoebe`, `astro_emulators_toolkit`, the `[grid]`
  extra's `zarr`/`pandas`/`polars`/`pyarrow`) must be guarded with `try/except ImportError` and remain importable
  when the extra is absent.
- **Dtype.** Honor the `jax_enable_x64` flag via the shared `float_dtype()`
  helper rather than hardcoding `float64`. Internals may import it as
  `_float_dtype`. Wavelength grids use `wavelength_dtype()`, which stays
  float64 when x64 is on. Hybrid precision is off by default and turns on
  only when the default device cannot run float64, or when the caller opts
  in with `enable_hybrid_precision()`.
- There is no configured linter/formatter; match the surrounding style.

## Submitting changes

1. Create a feature branch off `main`.
2. Make your change with tests covering it.
3. Ensure `pytest` passes locally.
4. Open a pull request describing the change and the motivation.

## License

By contributing, you agree that your contributions will be licensed under the
[MIT License](LICENSE).
