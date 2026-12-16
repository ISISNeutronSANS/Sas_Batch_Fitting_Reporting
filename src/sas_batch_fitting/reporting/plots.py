"""
Plotting diagnostic figures (log-log fit curve and normalized residuals).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_plot(
    result: dict,
    output_dir: Path | None = None,
    model_name: str = "Model",
) -> Path:
    """Generate dual-panel PNG plot with fitted curve and residuals."""
    if output_dir is None:
        output_dir = Path("./reports/Sasview")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit.png"

    q = result["q"]
    measured = result["measured"]
    uncertainty = result["uncertainty"]
    fitted = result["fitted"]
    residual = result["residual"]
    dq = result.get("dq")

    positive = (q > 0) & (measured > 0) & (fitted > 0) & (uncertainty > 0)

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    xerr_vals = dq[positive] if dq is not None else None

    axes[0].errorbar(
        q[positive],
        measured[positive],
        yerr=uncertainty[positive],
        xerr=xerr_vals,
        fmt="o",
        markersize=3,
        alpha=0.7,
        label="Measured",
    )

    axes[0].plot(
        q[positive],
        fitted[positive],
        color="tab:red",
        linewidth=2,
        label=f"Fit ({model_name})",
    )

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Intensity")
    axes[0].set_title(
        f"{result['sample']} ({result['sample_type']})\n"
        f"Reduced chi-squared = {result['reduced_chi_squared']:.5g}"
    )
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].plot(q, residual, "o", markersize=3)
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"q ($\mathrm{\AA}^{-1}$)")
    axes[1].set_ylabel("Residual")
    axes[1].grid(True, which="both", alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

    return output_path
