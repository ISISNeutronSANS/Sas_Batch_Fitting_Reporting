"""
Exporting ASCII fit curve data files (.dat).
"""

from __future__ import annotations

from pathlib import Path


def write_fit_curve(result: dict, output_dir: Path | None = None) -> Path:
    """
    Write measured data, fit, uncertainty, and normalized residuals to ASCII file.
    Includes resolution (dq) column if present in the result.
    """
    if output_dir is None:
        output_dir = Path("./reports/Sasview")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit_curve.dat"

    has_dq = result.get("dq") is not None

    with output_path.open("w", encoding="utf-8") as output:
        output.write("# SasView/sasmodels/BUMPS fit result\n")
        output.write(f"# Dataset: {result['sample']}\n")
        output.write(f"# Sample type: {result['sample_type']}\n")
        if has_dq:
            output.write(
                "# Columns: q measured_intensity uncertainty "
                "fitted_intensity normalized_residual dq\n"
            )
            for q, meas, err, fit, res, dq in zip(
                result["q"],
                result["measured"],
                result["uncertainty"],
                result["fitted"],
                result["residual"],
                result["dq"],
            ):
                output.write(f"{q:.8g}\t{meas:.8g}\t{err:.8g}\t{fit:.8g}\t{res:.8g}\t{dq:.8g}\n")
        else:
            output.write(
                "# Columns: q measured_intensity uncertainty "
                "fitted_intensity normalized_residual\n"
            )
            for q, meas, err, fit, res in zip(
                result["q"],
                result["measured"],
                result["uncertainty"],
                result["fitted"],
                result["residual"],
            ):
                output.write(f"{q:.8g}\t{meas:.8g}\t{err:.8g}\t{fit:.8g}\t{res:.8g}\n")

    return output_path
