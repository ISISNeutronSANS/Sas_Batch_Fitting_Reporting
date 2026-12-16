"""
Model loading and validation utilities using sasmodels.
"""

from __future__ import annotations

from sasmodels.core import load_model


def get_sasmodel(model_name: str):
    """
    Load a SasView / sasmodels kernel.

    Maps to built-in models or mixture expressions in sasmodels.
    Raises ValueError with a helpful message if the model cannot be found.
    """
    if not model_name or not isinstance(model_name, str):
        raise ValueError(f"Invalid model name: {model_name!r}")

    # Canonical alias mapping for common mixture models
    normalized = model_name.strip()
    if normalized.lower() in {"ellipsoid_rasberry", "ellipsoidrasberrry", "ellipsoid_raspberry"}:
        try:
            return load_model(normalized)
        except Exception:
            return load_model("ellipsoid+raspberry+power_law")

    try:
        return load_model(normalized)
    except Exception as error:
        raise ValueError(
            f"Could not load SasView model {model_name!r}. "
            "Please ensure it is a valid built-in model or mixture expression "
            f"(e.g. 'sphere', 'cylinder', 'ellipsoid+raspberry+power_law'). "
            f"Details: {error}"
        ) from error
