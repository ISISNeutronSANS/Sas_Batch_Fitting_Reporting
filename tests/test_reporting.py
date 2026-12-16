"""
Unit tests for curve writing, plot generation, and CSV summary export.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest


@pytest.fixture
def dummy_result():
    """Create a realistic fit result dictionary for testing reporting functions."""
    q = np.array([0.01, 0.02, 0.05, 0.10, 0.20])
    measured = np.array([100.0, 50.0, 10.0, 2.0, 0.5])
    uncertainty = np.array([5.0, 2.5, 0.5, 0.1, 0.05])
    fitted = np.array([98.0, 51.0, 9.8, 2.05, 0.49])
    residual = (measured - fitted) / uncertainty

    return {
        "filename": "data/sample_FC_01.dat",
        "sample": "sample_FC_01",
        "status": "SUCCESS",
        "sample_type": "FC",
        "n_points": len(q),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "initial_chi_squared": 15.0,
        "final_chi_squared": 1.25,
        "chi_squared": 1.25,
        "reduced_chi_squared": 0.4167,
        "fit_message": "Converged",
        "p68_intervals": {},
        "q": q,
        "measured": measured,
        "uncertainty": uncertainty,
        "fitted": fitted,
        "residual": residual,
        "fit_parameters": ["radius", "background"],
        "fixed_parameters": ["scale", "sld_solvent"],
        "radius": 52.3,
        "background": 0.0012,
        "scale": 1.0,
        "sld_solvent": 0.0,
    }


def test_write_fit_curve(sfg, tmp_path, dummy_result):
    """Test writing the 5-column fit curve DAT file."""
    output_dir = tmp_path / "reports"
    curve_path = sfg.write_fit_curve(dummy_result, output_dir=output_dir)

    assert curve_path.exists()
    assert curve_path.name == "sample_FC_01_fit_curve.dat"

    lines = curve_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("# SasView")
    assert any("sample_FC_01" in l for l in lines)
    assert any("q measured_intensity uncertainty" in l for l in lines)

    # Data lines
    data_lines = [l for l in lines if not l.startswith("#")]
    assert len(data_lines) == len(dummy_result["q"])

    first_row = [float(x) for x in data_lines[0].split()]
    assert first_row[0] == pytest.approx(0.01)
    assert first_row[1] == pytest.approx(100.0)
    assert first_row[2] == pytest.approx(5.0)
    assert first_row[3] == pytest.approx(98.0)


def test_write_plot(sfg, tmp_path, dummy_result):
    """Test writing the 2-panel PNG plot."""
    output_dir = tmp_path / "plots"
    plot_path = sfg.write_plot(dummy_result, output_dir=output_dir)

    assert plot_path.exists()
    assert plot_path.name == "sample_FC_01_fit.png"
    assert plot_path.stat().st_size > 1000  # Non-trivial image file


def test_write_summary_basic(sfg, tmp_path, dummy_result):
    """Test generating CSV summary without DREAM intervals."""
    output_dir = tmp_path / "summary_basic"
    fit_params = ["radius", "background"]
    fixed_params = ["scale", "sld_solvent"]

    csv_path = sfg.write_summary(
        results=[dummy_result],
        output_dir=output_dir,
        fit_parameters=fit_params,
        fixed_parameters=fixed_params,
    )

    assert csv_path.exists()
    assert csv_path.name == "sasmodels_fit_summary.csv"

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 1
    row = reader[0]
    assert row["sample"] == "sample_FC_01"
    assert row["status"] == "SUCCESS"
    assert row["sample_type"] == "FC"
    assert float(row["radius"]) == pytest.approx(52.3)
    assert float(row["scale"]) == pytest.approx(1.0)
    assert float(row["reduced_chi_squared"]) == pytest.approx(0.4167, rel=1e-3)


def test_write_summary_with_dream_ci(sfg, tmp_path, dummy_result):
    """Test generating CSV summary with DREAM 68% credible intervals."""
    output_dir = tmp_path / "summary_dream"
    fit_params = ["radius", "background"]
    fixed_params = ["scale"]

    dummy_result_dream = dict(dummy_result)
    dummy_result_dream["p68_intervals"] = {
        "radius": {
            "p68_low": 50.1,
            "p68_high": 54.5,
            "median": 52.3,
            "mean": 52.3,
            "std": 1.1,
        },
        "background": {
            "p68_low": 0.0009,
            "p68_high": 0.0015,
            "median": 0.0012,
            "mean": 0.0012,
            "std": 0.00015,
        },
    }

    csv_path = sfg.write_summary(
        results=[dummy_result_dream],
        output_dir=output_dir,
        fit_parameters=fit_params,
        fixed_parameters=fixed_params,
    )

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 1
    row = reader[0]
    assert float(row["radius_p68_low"]) == pytest.approx(50.1)
    assert float(row["radius_p68_high"]) == pytest.approx(54.5)
    assert float(row["radius_std"]) == pytest.approx(1.1)
    assert float(row["background_p68_low"]) == pytest.approx(0.0009)


def test_write_summary_with_failed_result(sfg, tmp_path):
    """Test summary writing when a dataset fit failed."""
    output_dir = tmp_path / "summary_failed"
    failed_result = {
        "sample": "corrupted_sample",
        "filename": "corrupted_sample.dat",
        "status": "FAILED",
        "error": "No valid data points found",
    }

    csv_path = sfg.write_summary(
        results=[failed_result],
        output_dir=output_dir,
        fit_parameters=["radius"],
        fixed_parameters=["scale"],
    )

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) == 1
    row = reader[0]
    assert row["sample"] == "corrupted_sample"
    assert row["status"] == "FAILED"
    assert row["error"] == "No valid data points found"


def test_write_summary_permission_error_fallback(sfg, tmp_path, dummy_result):
    """Test fallback when target summary file is locked/raises PermissionError."""
    output_dir = tmp_path / "summary_locked"
    fit_params = ["radius"]
    fixed_params = ["scale"]

    original_open = Path.open
    call_count = 0

    def mock_open(self, *args, **kwargs):
        nonlocal call_count
        call_count += 1
        if self.name == "sasmodels_fit_summary.csv" and call_count == 1:
            raise PermissionError("File locked by Excel")
        return original_open(self, *args, **kwargs)

    with patch.object(Path, "open", mock_open):
        fallback_path = sfg.write_summary(
            results=[dummy_result],
            output_dir=output_dir,
            fit_parameters=fit_params,
            fixed_parameters=fixed_params,
        )

    assert fallback_path.name == "sasmodels_fit_summary_fallback.csv"
    assert fallback_path.exists()


def test_write_fit_curve_with_dq(sfg, tmp_path, dummy_result):
    """Test writing fit curve when resolution (dq) is present."""
    output_dir = tmp_path / "reports_dq"
    dummy_with_dq = dict(dummy_result)
    dummy_with_dq["dq"] = np.array([0.001, 0.002, 0.005, 0.010, 0.020])

    curve_path = sfg.write_fit_curve(dummy_with_dq, output_dir=output_dir)
    lines = curve_path.read_text(encoding="utf-8").strip().splitlines()

    # Verify column header mentions dq
    header_line = [l for l in lines if l.startswith("# Columns:")][0]
    assert "dq" in header_line

    # Verify 6 columns in data lines
    data_lines = [l for l in lines if not l.startswith("#")]
    assert len(data_lines) == len(dummy_with_dq["q"])
    first_row = [float(x) for x in data_lines[0].split()]
    assert len(first_row) == 6
    assert first_row[5] == pytest.approx(0.001)


def test_write_summary_strict_parameter_matching(sfg, tmp_path, dummy_result):
    """Verify that substring matching does not cross-assign stats (e.g. radius vs radius_pd)."""
    output_dir = tmp_path / "summary_strict"
    fit_params = ["radius", "radius_pd"]

    dummy_res = dict(dummy_result)
    dummy_res["p68_intervals"] = {
        "radius": {"p68_low": 50.0, "p68_high": 55.0, "std": 1.5, "median": 52.5, "mean": 52.5},
        "radius_pd": {"p68_low": 0.08, "p68_high": 0.12, "std": 0.01, "median": 0.10, "mean": 0.10},
    }

    csv_path = sfg.write_summary(
        results=[dummy_res],
        output_dir=output_dir,
        fit_parameters=fit_params,
        fixed_parameters=[],
    )

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    row = reader[0]
    assert float(row["radius_p68_low"]) == pytest.approx(50.0)
    assert float(row["radius_std"]) == pytest.approx(1.5)
    assert float(row["radius_pd_p68_low"]) == pytest.approx(0.08)
    assert float(row["radius_pd_std"]) == pytest.approx(0.01)
