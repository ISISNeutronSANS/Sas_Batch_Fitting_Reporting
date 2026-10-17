#!/usr/bin/env python3
"""
Batch fit 1D SAS data with SasView/sasmodels and BUMPS using dynamically loaded models.

Configured for Ellipsoid_Rasberry model.

Recommended environment:
    conda activate sasview_env

Run:
    python "Sasview_Fit+report_EllipsoidRasberrry.py"
"""

from __future__ import annotations

import sys
from pathlib import Path

# Import the generalized runner from Sasview_Fit+report_General
import importlib.util

general_script_path = Path(__file__).parent / "Sasview_Fit+report_General.py"
spec = importlib.util.spec_from_file_location("sasview_fit_general", general_script_path)
module = importlib.util.module_from_spec(spec)
sys.modules["sasview_fit_general"] = module
spec.loader.exec_module(module)

if __name__ == "__main__":
    # Ensure default model is Ellipsoid_Rasberry and run
    sys.exit(module.main(["--model", "Ellipsoid_Rasberry"] + sys.argv[1:]))
