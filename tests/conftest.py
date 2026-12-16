"""
Pytest configuration and shared fixtures for SasView fit and reporting tests.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# Ensure src directory is in sys.path for direct imports
SRC_PATH = Path(__file__).resolve().parent.parent / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import numpy as np
import pytest
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel

# Load Sasview_Fit+report_General.py module dynamically since the '+' in filename
# prevents normal python import syntax
MODULE_PATH = Path(__file__).resolve().parent.parent / "Sasview_Fit+report_General.py"
SPEC = importlib.util.spec_from_file_location("sasview_fit_general", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["sasview_fit_general"] = MODULE
SPEC.loader.exec_module(MODULE)


@pytest.fixture(scope="session")
def sfg():
    """Return the loaded sasview_fit_general module."""
    return MODULE


@pytest.fixture(scope="session")
def sphere_kernel():
    """Return a loaded sasmodels 'sphere' kernel."""
    return load_model("sphere")


@pytest.fixture(scope="session")
def cylinder_kernel():
    """Return a loaded sasmodels 'cylinder' kernel."""
    return load_model("cylinder")


@pytest.fixture
def create_synthetic_sas_file(tmp_path):
    """Factory fixture to create synthetic 1D SAS data files for testing."""

    def _create_file(
        filename: str = "test_sample_FC.dat",
        n_points: int = 25,
        q_min: float = 0.01,
        q_max: float = 0.25,
        radius: float = 50.0,
        sld: float = 1.0,
        sld_solvent: float = 6.0,
        background: float = 0.001,
        scale: float = 1.0,
        relative_error: float = 0.05,
        parent_dir: Path | None = None,
    ) -> Path:
        target_dir = parent_dir or tmp_path
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / filename

        q = np.linspace(q_min, q_max, n_points)
        kernel = load_model("sphere")
        d_sim = empty_data1D(q)
        calc = DirectModel(d_sim, kernel)
        intensity = calc(
            radius=radius,
            sld=sld,
            sld_solvent=sld_solvent,
            background=background,
            scale=scale,
        )
        # Apply relative error with a realistic noise floor so minima do not have near-zero uncertainty
        uncertainty = np.maximum(relative_error * intensity, 0.05)

        with open(file_path, "w", encoding="utf-8") as f:
            f.write("# Synthetic SAS 1D test data\n")
            f.write("# Q\tIntensity\tdIntensity\n")
            for qi, Ii, dIi in zip(q, intensity, uncertainty):
                f.write(f"{qi:.8f}\t{Ii:.8e}\t{dIi:.8e}\n")

        return file_path

    return _create_file
