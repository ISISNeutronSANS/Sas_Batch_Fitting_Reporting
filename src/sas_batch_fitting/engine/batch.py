"""
Batch fitting orchestration across multiple data files.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sas_batch_fitting.config import DEFAULT_Q_MIN, DEFAULT_Q_MAX
from sas_batch_fitting.engine.fitting import fit_one_file
from sas_batch_fitting.reporting.curves import write_fit_curve
from sas_batch_fitting.reporting.plots import write_plot


def _log_fit_success(
    result: dict,
    fit_parameter_names: list[str],
    curve_path: Path,
    plot_path: Path,
) -> None:
    """Print standard fit diagnostics to terminal."""
    print(f"  Sample type:             {result['sample_type']}")
    print(f"  Points:                  {result['n_points']}")
    print(f"  Reduced chi2:            {result['reduced_chi_squared']:.6g}")
    for p in fit_parameter_names:
        val = result.get(p, np.nan)
        print(f"  {p:24s}: {val:.6g}")
    print(f"  Curve:                   {curve_path}")
    print(f"  Plot:                    {plot_path}")


def _print_stage_summary(
    stage_label: str,
    total_files: int,
    successful_fits: int,
    output_dir: Path,
    summary_path: Path,
) -> None:
    """Print summary statistics for a completed fitting stage."""
    print()
    print("=" * 70)
    print(f"{stage_label} COMPLETE")
    print("=" * 70)
    print(f"Total files:       {total_files}")
    print(f"Successful fits:   {successful_fits}")
    print(f"Failed fits:       {total_files - successful_fits}")
    print(f"Output directory:  {output_dir}")
    print(f"Summary CSV:       {summary_path}")
    print("=" * 70)


def run_batch_stage(
    stage_label: str,
    method: str,
    data_files: list[Path],
    kernel,
    fit_initial: dict[str, float],
    fit_bounds: dict[str, tuple[float, float]],
    fixed_values: dict[str, float],
    pd_configs: list[tuple[str, str]],
    output_dir: Path,
    initial_params_map: dict[str, dict] | None = None,
    q_min: float = DEFAULT_Q_MIN,
    q_max: float = DEFAULT_Q_MAX,
    allow_fallback_uncertainty: bool = True,
    model_name: str = "Model",
    **fitter_kwargs,
) -> tuple[list[dict], dict[str, dict]]:
    """
    Execute a batch fitting stage over a collection of data files.

    Returns:
        stage_results: list of result dicts (including failed fits)
        opt_results_map: dict of {filename: result} for successful fits
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_parameter_names = list(fit_initial.keys())

    print()
    print("=" * 70)
    print(f"{stage_label} ({output_dir})")
    if initial_params_map:
        print("Using previous stage results as starting parameters")
    print("=" * 70)

    stage_results: list[dict] = []
    opt_results_map: dict[str, dict] = {}

    for index, filename in enumerate(data_files, start=1):
        print(f"\n[{index}/{len(data_files)}] [{method.upper()}] {filename.name}")

        if initial_params_map is not None and filename.name not in initial_params_map:
            print("  SKIPPED: Prior stage fit failed or unavailable.")
            stage_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": "Prior stage fit unavailable",
            })
            continue

        init_vals = initial_params_map.get(filename.name) if initial_params_map else None

        try:
            result = fit_one_file(
                filename=filename,
                kernel=kernel,
                fit_parameters=fit_initial,
                parameter_bounds=fit_bounds,
                fixed_parameters=fixed_values,
                pd_configs=pd_configs,
                method=method,
                initial_values=init_vals,
                q_min=q_min,
                q_max=q_max,
                allow_fallback_uncertainty=allow_fallback_uncertainty,
                **fitter_kwargs,
            )

            curve_path = write_fit_curve(result, output_dir=output_dir)
            plot_path = write_plot(result, output_dir=output_dir, model_name=model_name)

            stage_results.append(result)
            opt_results_map[filename.name] = result

            _log_fit_success(result, fit_parameter_names, curve_path, plot_path)

        except Exception as error:
            print(f"  FAILED: {error}")
            stage_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    return stage_results, opt_results_map
