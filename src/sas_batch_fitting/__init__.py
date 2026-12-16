"""
SasView Batch Fitting and Reporting Suite.

An automated framework for 1D Small-Angle Scattering (SAS) batch fitting using
SasView / sasmodels and BUMPS.
"""

from __future__ import annotations

from sas_batch_fitting.config import FitConfig
from sas_batch_fitting.reduction.loader import load_sasdata
from sas_batch_fitting.reduction.classification import get_sample_type
from sas_batch_fitting.scientific.rules import (
    normalize_name,
    set_parameter,
    set_parameter_range,
    get_parameter_value,
    setup_model_parameters,
)
from sas_batch_fitting.scientific.models import get_sasmodel
from sas_batch_fitting.engine.fitting import fit_one_file
from sas_batch_fitting.engine.batch import run_batch_stage
from sas_batch_fitting.reporting.curves import write_fit_curve
from sas_batch_fitting.reporting.plots import write_plot
from sas_batch_fitting.reporting.summary import write_summary
from sas_batch_fitting.cli import main

__version__ = "0.2.0"
__all__ = [
    "FitConfig",
    "load_sasdata",
    "get_sample_type",
    "normalize_name",
    "set_parameter",
    "set_parameter_range",
    "get_parameter_value",
    "setup_model_parameters",
    "get_sasmodel",
    "fit_one_file",
    "run_batch_stage",
    "write_fit_curve",
    "write_plot",
    "write_summary",
    "main",
]
