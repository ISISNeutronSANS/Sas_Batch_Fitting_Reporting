"""
End-to-end integration tests for CLI interface and script execution.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch
import pytest


def test_main_missing_data_dir(sfg, tmp_path, capsys):
    """Test main() exits with code 1 when DATA_DIR does not exist."""
    non_existent = tmp_path / "does_not_exist_dir"
    with patch.object(sfg, "DATA_DIR", non_existent):
        ret = sfg.main([])
    assert ret == 1
    captured = capsys.readouterr()
    assert "Data directory does not exist" in captured.out


def test_main_no_files_found(sfg, tmp_path, capsys):
    """Test main() exits with code 1 when DATA_DIR has no matching SAS files."""
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir(parents=True, exist_ok=True)
    # Put an unsupported file
    (empty_dir / "unsupported.pdf").write_text("dummy")

    with patch.object(sfg, "DATA_DIR", empty_dir):
        ret = sfg.main([])
    assert ret == 1
    captured = capsys.readouterr()
    assert "No matching data files found" in captured.out


def test_main_end_to_end_stage1(sfg, tmp_path, create_synthetic_sas_file):
    """Test full end-to-end Stage 1 batch fitting via main()."""
    data_dir = tmp_path / "data"
    output_dir = tmp_path / "output_sasview"
    data_dir.mkdir(parents=True, exist_ok=True)

    file1 = create_synthetic_sas_file("sample1_FC.dat", parent_dir=data_dir)
    file2 = create_synthetic_sas_file("sample2_WQ.dat", parent_dir=data_dir)

    with patch.object(sfg, "DATA_DIR", data_dir), \
         patch.object(sfg, "OUTPUT_DIR", output_dir):
        ret = sfg.main(["--model", "sphere", "--no-dream", "--method", "lm"])

    assert ret == 0
    # Verify outputs generated
    assert (output_dir / "sample1_FC_fit_curve.dat").exists()
    assert (output_dir / "sample1_FC_fit.png").exists()
    assert (output_dir / "sample2_WQ_fit_curve.dat").exists()
    assert (output_dir / "sample2_WQ_fit.png").exists()
    summary_file = output_dir / "sasmodels_fit_summary.csv"
    assert summary_file.exists()
    content = summary_file.read_text(encoding="utf-8")
    assert "sample1_FC" in content
    assert "sample2_WQ" in content


def test_main_limit_argument(sfg, tmp_path, create_synthetic_sas_file):
    """Test --limit argument restricts the number of processed files."""
    data_dir = tmp_path / "data_limit"
    output_dir = tmp_path / "output_limit"
    data_dir.mkdir(parents=True, exist_ok=True)

    create_synthetic_sas_file("batch_01.dat", parent_dir=data_dir)
    create_synthetic_sas_file("batch_02.dat", parent_dir=data_dir)
    create_synthetic_sas_file("batch_03.dat", parent_dir=data_dir)

    with patch.object(sfg, "DATA_DIR", data_dir), \
         patch.object(sfg, "OUTPUT_DIR", output_dir):
        ret = sfg.main(["--limit", "1", "--no-dream"])

    assert ret == 0
    assert (output_dir / "batch_01_fit_curve.dat").exists()
    assert not (output_dir / "batch_02_fit_curve.dat").exists()
    assert not (output_dir / "batch_03_fit_curve.dat").exists()


def test_main_file_argument(sfg, tmp_path, create_synthetic_sas_file):
    """Test --file argument targets a specific file."""
    data_dir = tmp_path / "data_file"
    output_dir = tmp_path / "output_file"
    data_dir.mkdir(parents=True, exist_ok=True)

    create_synthetic_sas_file("alpha.dat", parent_dir=data_dir)
    target_file = create_synthetic_sas_file("beta.dat", parent_dir=data_dir)

    with patch.object(sfg, "DATA_DIR", data_dir), \
         patch.object(sfg, "OUTPUT_DIR", output_dir):
        ret = sfg.main(["--file", "beta.dat", "--no-dream"])

    assert ret == 0
    assert (output_dir / "beta_fit_curve.dat").exists()
    assert not (output_dir / "alpha_fit_curve.dat").exists()


def test_main_custom_dirs(sfg, tmp_path, create_synthetic_sas_file):
    """Test --data-dir, --output-dir CLI options."""
    data_dir = tmp_path / "custom_data"
    output_dir = tmp_path / "custom_output"
    data_dir.mkdir(parents=True, exist_ok=True)

    create_synthetic_sas_file("sample_custom.dat", parent_dir=data_dir)

    ret = sfg.main([
        "--data-dir", str(data_dir),
        "--output-dir", str(output_dir),
        "--model", "sphere",
        "--no-dream",
    ])
    assert ret == 0
    assert (output_dir / "sample_custom_fit_curve.dat").exists()
    assert (output_dir / "sasmodels_fit_summary.csv").exists()


def test_run_batch_stage_direct(sfg, tmp_path, sphere_kernel, create_synthetic_sas_file):
    """Test calling run_batch_stage directly as a modular batch fitting engine."""
    data_dir = tmp_path / "batch_direct"
    output_dir = tmp_path / "output_direct"
    f1 = create_synthetic_sas_file("dir1_FC.dat", parent_dir=data_dir)

    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_params_user=["radius"],
        bounds_user={"radius": (20.0, 80.0)},
        fixed_params_user={"sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "background": 0.01, "radius_pd": 0.0},
    )

    results, opt_map = sfg.run_batch_stage(
        stage_label="TEST STAGE",
        method="lm",
        data_files=[f1],
        kernel=sphere_kernel,
        fit_initial=fit_initial,
        fit_bounds=fit_bounds,
        fixed_values=fixed_values,
        pd_configs=pd_configs,
        output_dir=output_dir,
        steps=20,
    )

    assert len(results) == 1
    assert "dir1_FC.dat" in opt_map
    assert results[0]["status"] == "SUCCESS"
    assert (output_dir / "dir1_FC_fit_curve.dat").exists()


def test_ellipsoid_rasberry_wrapper_import():
    """Test that the EllipsoidRasberrry runner script imports and binds properly."""
    wrapper_path = Path(__file__).resolve().parent.parent / "Sasview_Fit+report_EllipsoidRasberrry.py"
    spec = importlib.util.spec_from_file_location("sasview_fit_ellipsoid", wrapper_path)
    module = importlib.util.module_from_spec(spec)
    # Should execute module top-level code without error
    spec.loader.exec_module(module)
    assert hasattr(module, "module")
    assert hasattr(module.module, "main")


def test_package_cli_main_direct(tmp_path, create_synthetic_sas_file):
    """Test invoking sas_batch_fitting.cli.main directly."""
    from sas_batch_fitting.cli import main as package_main

    data_dir = tmp_path / "pkg_data"
    output_dir = tmp_path / "pkg_out"
    data_dir.mkdir(parents=True, exist_ok=True)
    create_synthetic_sas_file("sample_pkg.dat", parent_dir=data_dir)

    ret = package_main([
        "--data-dir", str(data_dir),
        "--output-dir", str(output_dir),
        "--model", "sphere",
        "--no-dream",
    ])
    assert ret == 0
    assert (output_dir / "sample_pkg_fit_curve.dat").exists()
    assert (output_dir / "sasmodels_fit_summary.csv").exists()


def test_cli_fallback_uncertainty_flag(tmp_path):
    """Test that two-column data requires --allow-fallback-uncertainty in CLI."""
    from sas_batch_fitting.cli import main as package_main

    data_dir = tmp_path / "fallback_cli_data"
    output_dir = tmp_path / "fallback_cli_out"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Write 10 lines of 2-column data (no dI)
    with open(data_dir / "two_col.dat", "w", encoding="utf-8") as f:
        f.write("# Q Intensity\n")
        for i in range(1, 11):
            f.write(f"{0.01 + i * 0.01:.4f}\t{100.0 / i:.4f}\n")

    # Run without flag -> fit should record failure
    ret = package_main([
        "--data-dir", str(data_dir),
        "--output-dir", str(output_dir),
        "--model", "sphere",
        "--no-dream",
    ])
    assert ret == 0
    summary_csv = output_dir / "sasmodels_fit_summary.csv"
    assert summary_csv.exists()
    content = summary_csv.read_text(encoding="utf-8")
    assert "FAILED" in content
    assert "allow-fallback-uncertainty" in content

    # Run with flag -> should succeed
    output_dir_success = tmp_path / "fallback_cli_success"
    ret = package_main([
        "--data-dir", str(data_dir),
        "--output-dir", str(output_dir_success),
        "--model", "sphere",
        "--no-dream",
        "--allow-fallback-uncertainty",
    ])
    assert ret == 0
    summary_success = output_dir_success / "sasmodels_fit_summary.csv"
    content_success = summary_success.read_text(encoding="utf-8")
    assert "SUCCESS" in content_success
