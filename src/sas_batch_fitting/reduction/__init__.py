"""
Reduction package: ingestion, truncation, and uncertainty processing.
"""

from sas_batch_fitting.reduction.loader import load_sasdata
from sas_batch_fitting.reduction.classification import get_sample_type

__all__ = ["load_sasdata", "get_sample_type"]
