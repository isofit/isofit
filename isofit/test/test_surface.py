import inspect
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import isofit.surface as surface_module
from isofit.configs.config import Config
from isofit.configs.sections.forward_model import ForwardModelConfig
from isofit.configs.sections.surface import SurfaceConfig
from isofit.core.multistate import SurfaceMapping
from isofit.surface import Surface


def _mock_config(category):
    config = MagicMock(spec=Config)
    config.forward_model = MagicMock(spec=ForwardModelConfig)
    config.forward_model.surface = MagicMock(spec=SurfaceConfig)
    config.forward_model.surface.surface_category = category

    return config


@pytest.fixture
def surface_inits(monkeypatch):
    """__init__ on every class exposed by isofit.surface without actually executing __init__"""
    inits = {}
    for _, cls in inspect.getmembers(surface_module, inspect.isclass):
        inits[cls] = MagicMock(return_value=None)
        monkeypatch.setattr(cls, "__init__", inits[cls])
    return inits


@pytest.mark.parametrize("category", SurfaceMapping.surface_classes.values())
def test_surface_mappings(surface_inits, category):
    config = _mock_config(category)

    result = Surface(config)

    surface_inits[type(result)].assert_called_once_with(config)
