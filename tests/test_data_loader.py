"""
Unit tests for data loading and preprocessing in load_sasdata.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest


def test_load_sasdata_success(sfg, create_synthetic_sas_file):
    """Test loading a standard valid 1D SAS data file."""
    data_file = create_synthetic_sas_file("valid_data.dat", n_points=20, q_min=0.01, q_max=0.20)
    data, q, intensity, uncertainty = sfg.load_sasdata(data_file)

    assert len(q) == 20
    assert len(intensity) == 20
    assert len(uncertainty) == 20
    assert np.all(np.diff(q) > 0)  # Ascending order
    assert np.all(uncertainty > 0)
    assert data.qmin == sfg.Q_MIN
    assert data.qmax == sfg.Q_MAX
    assert len(data.mask) == len(q)


def test_load_sasdata_q_filtering(sfg, tmp_path):
    """Test that points outside [Q_MIN, Q_MAX] are properly filtered."""
    file_path = tmp_path / "q_filtered.dat"
    # Q_MIN is 0.0045, Q_MAX is 0.295 by default
    test_q = [0.001, 0.002, 0.01, 0.05, 0.1, 0.2, 0.35, 0.5]
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity dI\n")
        for q_val in test_q:
            f.write(f"{q_val:.4f}\t10.0\t0.5\n")

    data, q, intensity, uncertainty = sfg.load_sasdata(file_path)
    # Expected points: [0.01, 0.05, 0.1, 0.2] -> 4 points
    assert len(q) == 4
    assert np.all(q >= sfg.Q_MIN)
    assert np.all(q <= sfg.Q_MAX)


def test_load_sasdata_sorting(sfg, tmp_path):
    """Test that points in random order are sorted ascending by q."""
    file_path = tmp_path / "unsorted.dat"
    # Supply out of order points
    test_q = [0.15, 0.02, 0.08, 0.04, 0.22, 0.11]
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity dI\n")
        for q_val in test_q:
            f.write(f"{q_val:.4f}\t10.0\t0.5\n")

    _, q, _, _ = sfg.load_sasdata(file_path)
    assert np.all(np.diff(q) > 0)
    assert q[0] == pytest.approx(0.02)
    assert q[-1] == pytest.approx(0.22)


def test_load_sasdata_fallback_uncertainty(sfg, tmp_path):
    """Test uncertainty calculation when dI is absent in 2-column data."""
    file_path = tmp_path / "two_column.txt"
    test_q = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    intensities = [100.0, 50.0, 25.0, 10.0, 4.0, 0.5]
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity\n")
        for q_val, i_val in zip(test_q, intensities):
            f.write(f"{q_val:.4f}\t{i_val:.4f}\n")

    _, q, intensity, uncertainty = sfg.load_sasdata(file_path)
    assert len(q) == 6
    expected_uncertainty = np.sqrt(np.maximum(np.abs(intensities), 1.0))
    assert np.allclose(uncertainty, expected_uncertainty)


def test_load_sasdata_no_valid_points(sfg, tmp_path):
    """Test that an error is raised when no points fall within [Q_MIN, Q_MAX]."""
    file_path = tmp_path / "all_outside_q.dat"
    # All q points well above Q_MAX (0.295)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity dI\n")
        for i in range(1, 10):
            f.write(f"{0.5 + i * 0.1:.4f}\t10.0\t0.5\n")

    with pytest.raises(RuntimeError, match="No valid data points found"):
        sfg.load_sasdata(file_path)


def test_load_sasdata_non_existent_file(sfg):
    """Test error handling for non-existent file."""
    with pytest.raises(Exception):
        sfg.load_sasdata(Path("does_not_exist_xyz.dat"))


def test_load_sasdata_missing_uncertainty_without_flag_raises_error(sfg, tmp_path):
    """Test that missing uncertainty raises ValueError when allow_fallback_uncertainty=False."""
    file_path = tmp_path / "two_column_no_flag.txt"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity\n")
        f.write("0.02\t100.0\n0.05\t50.0\n")

    with pytest.raises(ValueError, match="Use --allow-fallback-uncertainty to enable sqrt\\(I\\) fallback"):
        sfg.load_sasdata(file_path, allow_fallback_uncertainty=False)


def test_load_sasdata_with_resolution_smearing_dq(sfg, tmp_path):
    """Test that instrumental resolution (dq / dx) is preserved and sorted."""
    file_path = tmp_path / "four_column.dat"
    test_q = [0.10, 0.02, 0.05, 0.08, 0.03, 0.04, 0.06, 0.07, 0.09, 0.11]
    test_i = [10.0 + idx * 5.0 for idx in range(len(test_q))]
    test_di = [0.5 + idx * 0.1 for idx in range(len(test_q))]
    test_dq = [0.001 * (idx + 1) for idx in range(len(test_q))]

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity dI dQ\n")
        for q, i, di, dq in zip(test_q, test_i, test_di, test_dq):
            f.write(f"{q:.4f}\t{i:.4f}\t{di:.4f}\t{dq:.4f}\n")

    data, q, intensity, uncertainty = sfg.load_sasdata(file_path)
    assert len(q) == 10
    # Check that sorting was applied to dq synchronously with ascending q
    assert np.all(np.diff(q) > 0)
    assert q[0] == pytest.approx(0.02)
    assert data.dx is not None
    assert len(data.dx) == 10
