import importlib.metadata

_FALLBACK_VERSION = "0.6.0"


def get_package_version() -> str:
    try:
        return importlib.metadata.version("vaquita")
    except importlib.metadata.PackageNotFoundError:
        return _FALLBACK_VERSION
