"""
Data loading and validation for 1D Small-Angle Scattering (SAS) curves.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from sasdata.dataloader.loader import Loader

from sas_batch_fitting.config import DEFAULT_Q_MIN, DEFAULT_Q_MAX


def load_sasdata(
    filename: Path,
    q_min: float = DEFAULT_Q_MIN,
    q_max: float = DEFAULT_Q_MAX,
    allow_fallback_uncertainty: bool = True,
) -> tuple:
    """
    Load and preprocess 1D SAS data using sasdata.

    Args:
        filename: Path to the data file.
        q_min: Lower bound for q-range filtering.
        q_max: Upper bound for q-range filtering.
        allow_fallback_uncertainty: Whether to calculate fallback uncertainties
            if errors are missing or non-positive. If False, raises ValueError.

    Returns:
        tuple: (data_object, q, intensity, uncertainty, dq)
               where dq is None or 1D ndarray of instrumental resolution.
    """
    filename = Path(filename)
    if not filename.exists():
        raise FileNotFoundError(f"Data file does not exist: {filename}")

    loader = Loader()
    data = loader.load(str(filename))

    if isinstance(data, list):
        if not data:
            raise RuntimeError(f"Could not load data from {filename}")
        data = data[0]

    if getattr(data, "x", None) is None:
        raise RuntimeError(f"{filename} does not contain q values.")

    if getattr(data, "y", None) is None:
        raise RuntimeError(f"{filename} does not contain intensity values.")

    q = np.asarray(data.x, dtype=float)
    intensity = np.asarray(data.y, dtype=float)

    has_valid_dy = (
        getattr(data, "dy", None) is not None
        and len(data.dy) == len(intensity)
        and np.any(np.asarray(data.dy, dtype=float) > 0)
    )

    if has_valid_dy:
        uncertainty = np.asarray(data.dy, dtype=float)
        invalid_err = (uncertainty <= 0.0) | ~np.isfinite(uncertainty)
        if np.any(invalid_err):
            if not allow_fallback_uncertainty:
                raise ValueError(
                    f"{filename.name} contains invalid or non-positive uncertainty values. "
                    "Use --allow-fallback-uncertainty to enable sqrt(I) fallback."
                )
            fallback_err = np.sqrt(np.maximum(np.abs(intensity), 1.0))
            uncertainty = np.where(invalid_err, fallback_err, uncertainty)
    else:
        if not allow_fallback_uncertainty:
            raise ValueError(
                f"{filename.name} does not contain uncertainty (dI) columns. "
                "Use --allow-fallback-uncertainty to enable sqrt(I) fallback."
            )
        uncertainty = np.sqrt(np.maximum(np.abs(intensity), 1.0))

    valid = (
        np.isfinite(q)
        & np.isfinite(intensity)
        & np.isfinite(uncertainty)
        & (q >= q_min)
        & (q <= q_max)
        & (uncertainty > 0.0)
    )

    if not np.any(valid):
        raise RuntimeError(f"No valid data points found in {filename} within [{q_min}, {q_max}]")

    q = q[valid]
    intensity = intensity[valid]
    uncertainty = uncertainty[valid]

    order = np.argsort(q)
    q = q[order]
    intensity = intensity[order]
    uncertainty = uncertainty[order]

    # Instrumental resolution smearing (dq) handling
    dq: np.ndarray | None = None
    if getattr(data, "dx", None) is not None:
        raw_dx = np.asarray(data.dx, dtype=float)
        if len(raw_dx) == len(valid):
            data.dx = raw_dx[valid][order]
            dq = data.dx
    if getattr(data, "dxl", None) is not None:
        raw_dxl = np.asarray(data.dxl, dtype=float)
        if len(raw_dxl) == len(valid):
            data.dxl = raw_dxl[valid][order]
    if getattr(data, "dxw", None) is not None:
        raw_dxw = np.asarray(data.dxw, dtype=float)
        if len(raw_dxw) == len(valid):
            data.dxw = raw_dxw[valid][order]

    # Configure sasdata Data1D object
    data.x = q
    data.y = intensity
    data.dy = uncertainty
    data.qmin = q_min
    data.qmax = q_max
    data.mask = np.zeros_like(q, dtype=bool)

    return data, q, intensity, uncertainty
