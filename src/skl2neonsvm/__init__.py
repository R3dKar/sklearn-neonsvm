from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version(__package__ or __name__)
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ['to_neonsvm', 'SklearnSVMModel']

from .convert import to_neonsvm, SklearnSVMModel
