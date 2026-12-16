"""
Reporting package: fit curves, diagnostic plots, and batch summaries.
"""

from sas_batch_fitting.reporting.curves import write_fit_curve
from sas_batch_fitting.reporting.plots import write_plot
from sas_batch_fitting.reporting.summary import write_summary

__all__ = ["write_fit_curve", "write_plot", "write_summary"]
