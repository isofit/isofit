import importlib
import logging

Logger = logging.getLogger(__name__)


def optional(module: str, engine: str):
    """
    Import an engine with optional dependencies. If it fails, return a stand-in
    that raises the original ImportError only when the engine is used

    Parameters
    ----------
    module : str
    Relative path to the engine module to import from
    engine : str
    Name of the class object to import
    """
    try:
        return getattr(importlib.import_module(module, __package__), engine)
    except ImportError as e:
        error = e
        Logger.debug(f"Optional engine {engine} unavailable: {error}")

        def unavailable(*args, **kwargs):
            raise ImportError(
                f"The {engine} engine requires additional dependencies, see `isofit download` to install them"
            ) from error

        unavailable.__name__ = engine
        return unavailable


# juliacall must be called before pytorch: https://github.com/pytorch/pytorch/issues/78829
VSmartMomRT = optional(".vsmartmom", "VSmartMomRT")
from .kernel_flows import KernelFlowsRT
from .libradtran import LibRadTranRT
from .modtran import ModtranRT
from .six_s import SixSRT
from .sRTMnet import SimulatedModtranRT

Engines = {
    "vsmartmom": VSmartMomRT,
    "kernelflows": KernelFlowsRT,
    "modtran": ModtranRT,
    "sixs": SixSRT,
    "srtmnet": SimulatedModtranRT,
    "libradtran": LibRadTranRT,
    "prebuilt": None,
}
