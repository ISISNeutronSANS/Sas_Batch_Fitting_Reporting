"""
Unit tests for helper functions in Sasview_Fit+report_General.py.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from sasmodels.bumps_model import Model


class DummyParam:
    """Mock parameter with a .value attribute and .range() method."""

    def __init__(self, value: float = 1.0):
        self.value = value
        self.bounds = None

    def range(self, lower: float, upper: float):
        self.bounds = (lower, upper)

    def __float__(self):
        return float(self.value)


class DummyModel:
    """Mock model containing parameters and attributes."""

    def __init__(self):
        self.param1 = DummyParam(10.0)
        self.param2 = 25.0
        self.non_numeric = "not_a_number"
        self._param_dict = {"dict_param": DummyParam(5.0)}

    def parameters(self):
        return self._param_dict


def test_normalize_name(sfg):
    """Test parameter name normalization for fuzzy matching."""
    assert sfg.normalize_name("A_radius_polar") == "aradiuspolar"
    assert sfg.normalize_name("radius_polar_p68_low") == "radiuspolarp68low"
    assert sfg.normalize_name("Scale-Factor 1!") == "scalefactor1"
    assert sfg.normalize_name("") == ""
    assert sfg.normalize_name("A_RADIUS_POLAR") == sfg.normalize_name("a_radius_polar")


def test_set_parameter_with_bumps_model(sfg, sphere_kernel):
    """Test set_parameter with a real sasmodels BUMPS model."""
    model = Model(sphere_kernel)
    sfg.set_parameter(model, "radius", 75.0)
    assert model.parameters()["radius"].value == pytest.approx(75.0)


def test_set_parameter_with_dummy_model(sfg):
    """Test set_parameter with various mock object shapes."""
    dummy = DummyModel()
    # Test setting parameter in model.parameters()
    sfg.set_parameter(dummy, "dict_param", 12.5)
    assert dummy.parameters()["dict_param"].value == pytest.approx(12.5)

    # Test setting parameter as direct attribute with .value
    sfg.set_parameter(dummy, "param1", 42.0)
    assert dummy.param1.value == pytest.approx(42.0)

    # Test setting parameter as direct float attribute
    sfg.set_parameter(dummy, "param2", 99.0)
    assert dummy.param2 == pytest.approx(99.0)

    # Test setting with parameter_name=None is safe no-op
    sfg.set_parameter(dummy, None, 1.0)

    # Test setting non-existent parameter is safe no-op
    sfg.set_parameter(dummy, "unknown_param", 1.0)


def test_set_parameter_range_with_bumps_model(sfg, sphere_kernel):
    """Test set_parameter_range with a real sasmodels BUMPS model."""
    model = Model(sphere_kernel)
    sfg.set_parameter_range(model, "radius", 5.0, 150.0)
    param = model.parameters()["radius"]
    # In BUMPS, param.bounds is either a (lower, upper) tuple or has limits
    bounds = param.bounds.limits if hasattr(param.bounds, "limits") else param.bounds
    assert bounds == (5.0, 150.0)


def test_set_parameter_range_with_dummy_model(sfg):
    """Test set_parameter_range with dummy model and error handling."""
    dummy = DummyModel()
    # Range on parameter in parameters()
    sfg.set_parameter_range(dummy, "dict_param", 1.0, 20.0)
    assert dummy.parameters()["dict_param"].bounds == (1.0, 20.0)

    # Range on direct attribute with .range()
    sfg.set_parameter_range(dummy, "param1", 10.0, 100.0)
    assert dummy.param1.bounds == (10.0, 100.0)

    # Range with None is safe no-op
    sfg.set_parameter_range(dummy, None, 0.0, 1.0)

    # Missing parameter raises KeyError
    with pytest.raises(KeyError, match="Parameter 'non_existent' is not available"):
        sfg.set_parameter_range(dummy, "non_existent", 0.0, 1.0)


def test_get_parameter_value_with_bumps_model(sfg, sphere_kernel):
    """Test get_parameter_value with a real sasmodels BUMPS model."""
    model = Model(sphere_kernel)
    model.parameters()["radius"].value = 65.4
    assert sfg.get_parameter_value(model, "radius") == pytest.approx(65.4)


def test_get_parameter_value_with_dummy_model(sfg):
    """Test get_parameter_value with various attribute types."""
    dummy = DummyModel()
    assert sfg.get_parameter_value(dummy, "dict_param") == pytest.approx(5.0)
    assert sfg.get_parameter_value(dummy, "param1") == pytest.approx(10.0)
    assert sfg.get_parameter_value(dummy, "param2") == pytest.approx(25.0)
    assert np.isnan(sfg.get_parameter_value(dummy, "non_numeric"))
    assert np.isnan(sfg.get_parameter_value(dummy, "non_existent"))


@pytest.mark.parametrize(
    "filename,expected_type",
    [
        ("sample_FCremount_01.dat", "FCremount"),
        ("SAMPLE_FC REMOUNT_HEAT.TXT", "FCremount"),
        ("furnace_FC_run2.abs", "FC"),
        ("wq_quenched_sample.csv", "WQ"),
        ("standard_sphere_calibration.dat", "Sample"),
        ("background_blank.xml", "Sample"),
    ],
)
def test_get_sample_type(sfg, filename, expected_type):
    """Test sample classification by filename pattern."""
    assert sfg.get_sample_type(Path(filename)) == expected_type
