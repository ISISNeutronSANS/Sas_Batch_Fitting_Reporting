"""
Scientific package: physical rules, parameter introspection, and model access.
"""

from sas_batch_fitting.scientific.rules import (
    normalize_name,
    set_parameter,
    set_parameter_range,
    get_parameter_value,
    setup_model_parameters,
)
from sas_batch_fitting.scientific.models import get_sasmodel

__all__ = [
    "normalize_name",
    "set_parameter",
    "set_parameter_range",
    "get_parameter_value",
    "setup_model_parameters",
    "get_sasmodel",
]
