"""
Exporting consolidated batch summary CSV files with fallback lock handling.
"""

from __future__ import annotations

import csv
from pathlib import Path
from sas_batch_fitting.scientific.rules import normalize_name


def write_summary(
    results: list[dict],
    output_dir: Path | None,
    fit_parameters: list[str],
    fixed_parameters: list[str],
) -> Path:
    """
    Write one CSV summary for all datasets.
    Reports strictly reduced_chi_squared metrics without ambiguous unnormalized values.
    """
    if output_dir is None:
        output_dir = Path("./reports/Sasview")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sasmodels_fit_summary.csv"

    columns = [
        "sample",
        "filename",
        "status",
        "sample_type",
        "n_points",
        "q_min",
        "q_max",
        "initial_reduced_chi_squared",
        "reduced_chi_squared",
    ]

    for p in fixed_parameters:
        if p not in columns:
            columns.append(p)

    for p in fit_parameters:
        if p not in columns:
            columns.append(p)

    has_ci = any("p68_intervals" in r and r["p68_intervals"] for r in results)
    if has_ci:
        for param in fit_parameters:
            columns.extend([
                f"{param}_p68_low",
                f"{param}_p68_high",
                f"{param}_std",
            ])

    columns.append("error")

    try:
        output_file = output_path.open("w", newline="", encoding="utf-8")
    except PermissionError:
        output_path = output_dir / "sasmodels_fit_summary_fallback.csv"
        print(
            f"\nWARNING: Summary CSV is locked by another program. Saving to {output_path} instead."
        )
        output_file = output_path.open("w", newline="", encoding="utf-8")

    with output_file as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for result in results:
            row = dict(result)
            # Map initial_reduced_chi_squared if legacy result only has initial_chi_squared
            if "initial_reduced_chi_squared" not in row and "initial_chi_squared" in row:
                row["initial_reduced_chi_squared"] = row["initial_chi_squared"]

            if result.get("p68_intervals"):
                ci_dict = result["p68_intervals"]
                norm_ci = {normalize_name(k): v for k, v in ci_dict.items()}
                for param in fit_parameters:
                    norm_param = normalize_name(param)
                    # Strict lookup to avoid substring collision hazard (e.g. radius matching radius_pd)
                    stat = norm_ci.get(norm_param)
                    if stat is not None:
                        row[f"{param}_p68_low"] = stat["p68_low"]
                        row[f"{param}_p68_high"] = stat["p68_high"]
                        row[f"{param}_std"] = stat["std"]

            writer.writerow(row)

    return output_path
