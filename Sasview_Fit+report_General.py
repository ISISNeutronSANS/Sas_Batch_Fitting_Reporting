#!/usr/bin/env python3
"""
Batch fit 1D SAS data with SasView/sasmodels and BUMPS using dynamically loaded models.

Generalized module supporting any MODEL_NAME with dynamic parameter introspection,
rule-based initialisation, user overrides, and two-stage fitting (LM/Amoeba + DREAM).

This module re-exports the modular sas_batch_fitting package components for full
backward compatibility.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# Re-export core functions from modular sas_batch_fitting package
import sas_batch_fitting.patches  # Ensures DREAM patch is applied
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
from sas_batch_fitting.engine.batch import run_batch_stage, _log_fit_success, _print_stage_summary
from sas_batch_fitting.reporting.curves import write_fit_curve
from sas_batch_fitting.reporting.plots import write_plot
from sas_batch_fitting.reporting.summary import write_summary

# ============================================================================
# Legacy Module Configuration Constants (for backward compatibility)
# ============================================================================

DATA_DIR = Path("./Furnace_Data2026")
OUTPUT_DIR = Path("./reports/Sasview")
DREAM_OUTPUT_DIR = Path("./reports/Sasview_Dream")

MODEL_NAME = "sphere"  # Default model is 'sphere' per domain specification

FIT_METHOD = "lm"
FIT_STEPS = 50

ENABLE_STAGE2_DREAM = True
DREAM_SAMPLES = 50000
DREAM_BURN = 1000
DREAM_POP = 10

Q_MIN = 0.0045
Q_MAX = 0.295

SUPPORTED_EXTENSIONS = {
    ".dat",
    ".txt",
    ".csv",
    ".abs",
    ".xml",
    ".h5",
    ".hdf5",
}

FIT_SCALES: bool | list[str] | set[str] = ["C_scale"]

DEFAULT_SCALE_VALUE = 1.0
DEFAULT_SCALE_BOUNDS = (0.0, 1.0e4)
DEFAULT_PD_VALUE = 0.1
DEFAULT_PD_BOUNDS = (0.0, 0.5)
DEFAULT_PD_TYPE = "lognormal"
DEFAULT_RADIUS_THICKNESS_BOUNDS = (0.01, 4000.0)
DEFAULT_BACKGROUND_VALUE = 0.00001
DEFAULT_BACKGROUND_BOUNDS = (0.0, 10.0)
DEFAULT_SOLVENT_SLD = 0.0
DEFAULT_POWER = 4.0

MAGNETISM_OFF = True
VIEW_2D_OFF = True

INITIAL_VALUES: dict[str, float] = {}
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {}
FIXED_PARAMETERS: dict[str, float] = {}
FIT_PARAMETERS: list[str] | None = None


# ============================================================================
# Main Program
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch fit 1D SAS data with SasView/sasmodels and BUMPS."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=FIT_METHOD,
        choices=["lm", "amoeba"],
        help=f"Stage 1 fitting optimizer (default: {FIT_METHOD})",
    )
    parser.add_argument(
        "--no-dream",
        action="store_true",
        help="Disable Stage 2 DREAM MCMC fitting",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of data files to fit (useful for testing)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Fit only a specific file path or filename",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DREAM_SAMPLES,
        help=f"Number of samples for Stage 2 DREAM MCMC (default: {DREAM_SAMPLES})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Input data directory (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Stage 1 output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--dream-dir",
        type=Path,
        default=None,
        help=f"Stage 2 DREAM output directory (default: {DREAM_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--allow-fallback-uncertainty",
        action="store_true",
        help="Allow sqrt(I) fallback uncertainty when error columns are missing or invalid",
    )
    parser.add_argument(
        "--fit-scales",
        action="store_true",
        help="Enable fitting of scale parameters",
    )

    args = parser.parse_args(argv)

    active_model_name = args.model
    active_fit_method = args.method
    active_dream_samples = args.samples
    run_dream = ENABLE_STAGE2_DREAM and not args.no_dream

    active_data_dir = args.data_dir if args.data_dir is not None else DATA_DIR
    active_output_dir = args.output_dir if args.output_dir is not None else OUTPUT_DIR
    active_dream_dir = args.dream_dir if args.dream_dir is not None else DREAM_OUTPUT_DIR

    if not active_data_dir.exists():
        print(f"ERROR: Data directory does not exist: {active_data_dir}")
        return 1

    active_output_dir.mkdir(parents=True, exist_ok=True)
    if run_dream:
        active_dream_dir.mkdir(parents=True, exist_ok=True)

    data_files = sorted(
        path
        for path in active_data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if args.file:
        target = Path(args.file).name
        data_files = [f for f in data_files if f.name == target or f.stem == target]
        if not data_files:
            direct_path = Path(args.file)
            if direct_path.is_file():
                data_files = [direct_path]

    if args.limit and args.limit > 0:
        data_files = data_files[: args.limit]

    if not data_files:
        print(f"ERROR: No matching data files found in {active_data_dir}")
        return 1

    print(f"Found {len(data_files)} data files.")
    print(f"Loading sasmodel: {active_model_name}")

    try:
        kernel = get_sasmodel(active_model_name)
    except Exception as error:
        print(f"ERROR: Could not load the sasmodel {active_model_name!r}")
        print(f"Details: {error}")
        return 1

    # Dynamically discover and classify parameters
    use_user_overrides = (active_model_name == MODEL_NAME)
    fit_initial, fit_bounds, fixed_values, pd_configs = setup_model_parameters(
        kernel=kernel,
        initial_values_user=INITIAL_VALUES if use_user_overrides else {},
        bounds_user=PARAMETER_BOUNDS if use_user_overrides else {},
        fixed_params_user=FIXED_PARAMETERS if use_user_overrides else {},
        fit_scales=FIT_SCALES or args.fit_scales,
        fit_params_user=FIT_PARAMETERS,
    )

    fit_parameter_names = list(fit_initial.keys())
    fixed_parameter_names = list(fixed_values.keys())

    print("\n" + "=" * 70)
    print(f"MODEL CONFIGURATION: {active_model_name}")
    print("=" * 70)
    print(f"Fitted parameters ({len(fit_parameter_names)}):")
    for p in fit_parameter_names:
        init_v = fit_initial[p]
        low, high = fit_bounds[p]
        print(f"  {p:24s} = {init_v:10.5g}  range=[{low:.5g}, {high:.5g}]")

    print(f"\nFixed parameters ({len(fixed_parameter_names)}):")
    for p in fixed_parameter_names:
        print(f"  {p:24s} = {fixed_values[p]:.5g}")

    if pd_configs:
        print(f"\nPolydispersity distributions configured ({len(pd_configs)}):")
        for width_param, type_attr in pd_configs:
            print(f"  {width_param} (lognormal)")
    print("=" * 70)

    # STAGE 1: Optimization Fitting (LM / Amoeba)
    stage1_results, stage1_opt_results = run_batch_stage(
        stage_label=f"STAGE 1: {active_fit_method.upper()} BATCH FITTING",
        method=active_fit_method,
        data_files=data_files,
        kernel=kernel,
        fit_initial=fit_initial,
        fit_bounds=fit_bounds,
        fixed_values=fixed_values,
        pd_configs=pd_configs,
        output_dir=active_output_dir,
        allow_fallback_uncertainty=args.allow_fallback_uncertainty,
        model_name=active_model_name,
    )

    summary_path_stage1 = write_summary(
        results=stage1_results,
        output_dir=active_output_dir,
        fit_parameters=fit_parameter_names,
        fixed_parameters=fixed_parameter_names,
    )

    _print_stage_summary(
        stage_label=f"STAGE 1 ({active_fit_method.upper()})",
        total_files=len(data_files),
        successful_fits=len(stage1_opt_results),
        output_dir=active_output_dir,
        summary_path=summary_path_stage1,
    )

    # STAGE 2: DREAM MCMC Sampling
    if run_dream and stage1_opt_results:
        stage2_results, stage2_opt_results = run_batch_stage(
            stage_label="STAGE 2: DREAM BATCH MCMC SAMPLING",
            method="dream",
            data_files=data_files,
            kernel=kernel,
            fit_initial=fit_initial,
            fit_bounds=fit_bounds,
            fixed_values=fixed_values,
            pd_configs=pd_configs,
            output_dir=active_dream_dir,
            initial_params_map=stage1_opt_results,
            samples=active_dream_samples,
            allow_fallback_uncertainty=args.allow_fallback_uncertainty,
            model_name=active_model_name,
        )

        summary_path_stage2 = write_summary(
            results=stage2_results,
            output_dir=active_dream_dir,
            fit_parameters=fit_parameter_names,
            fixed_parameters=fixed_parameter_names,
        )

        _print_stage_summary(
            stage_label="STAGE 2 (DREAM)",
            total_files=len(data_files),
            successful_fits=len(stage2_opt_results),
            output_dir=active_dream_dir,
            summary_path=summary_path_stage2,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
