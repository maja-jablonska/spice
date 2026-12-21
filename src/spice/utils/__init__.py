from .warnings import ExperimentalWarning, JAXWarning
from . import log

_lazy_imports = {
    "float_dtype": ".dtypes",
    "np_float_dtype": ".dtypes",
    "wavelength_dtype": ".dtypes",
    "hybrid_precision_enabled": ".dtypes",
    "enable_hybrid_precision": ".dtypes",
    "disable_hybrid_precision": ".dtypes",
    "wavelength_offload_enabled": ".dtypes",
    "cpu_device": ".dtypes",
}


def __getattr__(name):
    if name in _lazy_imports:
        import importlib
        module = importlib.import_module(_lazy_imports[name], __package__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_lazy_imports))
