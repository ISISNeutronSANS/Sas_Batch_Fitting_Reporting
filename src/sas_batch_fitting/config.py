"""
Configuration dataclasses and default domain constants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

SUPPORTED_EXTENSIONS: set[str] = {".dat", ".txt", ".csv", ".abs", ".xml", ".h5"}

# Domain constants
DEFAULT_MODEL: str = "sphere"
DEFAULT_FIT_METHOD: str = "lm"
DEFAULT_FIT_STEPS: int = 50
DEFAULT_ENABLE_STAGE2_DREAM: bool = True
DEFAULT_DREAM_SAMPLES: int = 50000
DEFAULT_DREAM_BURN: int = 1000
DEFAULT_DREAM_POP: int = 10

DEFAULT_Q_MIN: float = 0.0045
DEFAULT_Q_MAX: float = 0.295

DEFAULT_RADIUS_THICKNESS_BOUNDS: tuple[float, float] = (0.01, 4000.0)
DEFAULT_PD_BOUNDS: tuple[float, float] = (0.0, 0.5)
DEFAULT_PD_TYPE: str = "lognormal"
DEFAULT_BACKGROUND_INIT: float = 0.00001
DEFAULT_BACKGROUND_BOUNDS: tuple[float, float] = (0.0, 10.0)
DEFAULT_SCALE_VALUE: float = 1.0
DEFAULT_SCALE_BOUNDS: tuple[float, float] = (0.0, 1.0e4)

MAGNETISM_OFF: bool = True
VIEW_2D_OFF: bool = True


@dataclass
class FitConfig:
    """Configuration container for a 1D SAS batch-fitting run."""

    model: str = DEFAULT_MODEL
    method: str = DEFAULT_FIT_METHOD
    steps: int = DEFAULT_FIT_STEPS

    run_dream: bool = DEFAULT_ENABLE_STAGE2_DREAM
    dream_samples: int = DEFAULT_DREAM_SAMPLES
    dream_burn: int = DEFAULT_DREAM_BURN
    dream_pop: int = DEFAULT_DREAM_POP

    q_min: float = DEFAULT_Q_MIN
    q_max: float = DEFAULT_Q_MAX

    data_dir: Path = field(default_factory=lambda: Path("./Furnace_Data2026"))
    output_dir: Path = field(default_factory=lambda: Path("./reports/Sasview"))
    dream_output_dir: Path = field(default_factory=lambda: Path("./reports/Sasview_Dream"))

    fit_scales: bool | Sequence[str] = False
    allow_fallback_uncertainty: bool = False

    initial_values: dict[str, float] = field(default_factory=dict)
    parameter_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    fixed_parameters: dict[str, float] = field(default_factory=dict)
    fit_parameters: list[str] | None = None
