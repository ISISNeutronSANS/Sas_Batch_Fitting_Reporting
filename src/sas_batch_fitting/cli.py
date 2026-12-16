"""
Command-line interface for the SasView Batch Fitting and Reporting Suite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sas_batch_fitting.config import (
    DEFAULT_MODEL,
    DEFAULT_FIT_METHOD,
    DEFAULT_DREAM_SAMPLES,
    DEFAULT_ENABLE_STAGE2_DREAM,
    SUPPORTED_EXTENSIONS,
)
from sas_batch_fitting.scientific.models import get_sasmodel
from sas_batch_fitting.scientific.rules import setup_model_parameters
from sas_batch_fitting.engine.batch import run_batch_stage, _print_stage_summary
from sas_batch_fitting.reporting.summary import write_summary


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Batch fit 1D SAS data with SasView/sasmodels and BUMPS."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=DEFAULT_FIT_METHOD,
        choices=["lm", "amoeba"],
        help=f"Stage 1 fitting optimizer (default: {DEFAULT_FIT_METHOD})",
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
        default=DEFAULT_DREAM_SAMPLES,
        help=f"Number of samples for Stage 2 DREAM MCMC (default: {DEFAULT_DREAM_SAMPLES})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./Furnace_Data2026"),
        help="Input data directory (default: ./Furnace_Data2026)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./reports/Sasview"),
        help="Stage 1 output directory (default: ./reports/Sasview)",
    )
    parser.add_argument(
        "--dream-dir",
        type=Path,
        default=Path("./reports/Sasview_Dream"),
        help="Stage 2 DREAM output directory (default: ./reports/Sasview_Dream)",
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
    run_dream = DEFAULT_ENABLE_STAGE2_DREAM and not args.no_dream

    active_data_dir = args.data_dir
    active_output_dir = args.output_dir
    active_dream_dir = args.dream_dir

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

    fit_initial, fit_bounds, fixed_values, pd_configs = setup_model_parameters(
        kernel=kernel,
        fit_scales=args.fit_scales,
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
