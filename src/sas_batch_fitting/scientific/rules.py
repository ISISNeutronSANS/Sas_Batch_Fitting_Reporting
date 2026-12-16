"""
Dynamic parameter introspection and physical domain rules engine.
"""

from __future__ import annotations

import re
from typing import Sequence
import numpy as np
from sasmodels.bumps_model import Model

from sas_batch_fitting.config import (
    DEFAULT_RADIUS_THICKNESS_BOUNDS,
    DEFAULT_PD_BOUNDS,
    DEFAULT_PD_TYPE,
    DEFAULT_BACKGROUND_INIT,
    DEFAULT_BACKGROUND_BOUNDS,
    DEFAULT_SCALE_VALUE,
    DEFAULT_SCALE_BOUNDS,
    MAGNETISM_OFF,
    VIEW_2D_OFF,
)


def normalize_name(name: str) -> str:
    """Normalize parameter string for comparison (lowercase alphanumeric only)."""
    return re.sub(r"[^a-zA-Z0-9]", "", name).lower()


def _get_param_ref(model, parameter_name: str | None):
    """Retrieve reference to a parameter object or attribute on a Model."""
    if not parameter_name:
        return None

    if hasattr(model, "parameters") and callable(model.parameters):
        params = model.parameters()
        if parameter_name in params:
            return params[parameter_name]

    if hasattr(model, parameter_name):
        return getattr(model, parameter_name)

    return None


def set_parameter(model, parameter_name: str | None, value: float) -> None:
    """Set parameter value safely across BUMPS Parameter and float attributes."""
    if not parameter_name:
        return

    param = _get_param_ref(model, parameter_name)
    if param is None:
        return

    if hasattr(param, "value"):
        param.value = value
    elif hasattr(model, parameter_name):
        setattr(model, parameter_name, value)


def set_parameter_range(
    model, parameter_name: str | None, lower: float, upper: float
) -> None:
    """Set parameter search bounds safely."""
    if not parameter_name:
        return

    param = _get_param_ref(model, parameter_name)
    if param is None:
        raise KeyError(
            f"Parameter {parameter_name!r} is not available in model for setting bounds."
        )

    if hasattr(param, "range"):
        param.range(lower, upper)
    elif hasattr(param, "bounds"):
        param.bounds = (lower, upper)


def get_parameter_value(model, parameter_name: str) -> float:
    """Get numeric value of a parameter from a Model."""
    param = _get_param_ref(model, parameter_name)
    if param is None:
        return np.nan

    if hasattr(param, "value"):
        try:
            return float(param.value)
        except (TypeError, ValueError):
            return np.nan

    try:
        return float(param)
    except (TypeError, ValueError):
        return np.nan


def setup_model_parameters(
    kernel,
    initial_values_user: dict[str, float] | None = None,
    bounds_user: dict[str, tuple[float, float]] | None = None,
    fixed_params_user: dict[str, float] | None = None,
    fit_scales: bool | Sequence[str] = False,
    fit_params_user: list[str] | None = None,
) -> tuple[dict[str, float], dict[str, tuple[float, float]], dict[str, float], list[tuple[str, str]]]:
    """
    Introspect model parameters and apply physical domain rules.

    Considers strictly 1D, unoriented, non-magnetic models.
    All 2D orientation angles, orientation polydispersity, and magnetic
    parameters are explicitly held fixed.

    Returns:
        fit_initial: Dict of initial values for parameters to be fitted.
        fit_bounds: Dict of (lower, upper) bounds for parameters to be fitted.
        fixed_values: Dict of values for parameters held fixed.
        pd_configs: List of (pd_param_name, pd_type_attr_name) tuples.
    """
    if initial_values_user is None:
        initial_values_user = {}
    if bounds_user is None:
        bounds_user = {}
    if fixed_params_user is None:
        fixed_params_user = {}

    m = Model(kernel)
    call_params = {p.name: p for p in kernel.info.parameters.call_parameters}
    bumps_params = m.parameters() if callable(m.parameters) else m.parameters

    fit_initial: dict[str, float] = {}
    fit_bounds: dict[str, tuple[float, float]] = {}
    fixed_values: dict[str, float] = {}
    pd_configs: list[tuple[str, str]] = []

    orientation_suffixes = (
        "theta", "phi", "psi",
        "theta_pd", "phi_pd", "psi_pd",
        "theta_pd_n", "phi_pd_n", "psi_pd_n",
        "theta_pd_nsigma", "phi_pd_nsigma", "psi_pd_nsigma",
    )

    for name, b_param in bumps_params.items():
        c_param = call_params.get(name)

        # 1. Rule: Magnetism off (always fixed for 1D unpolarized SAS)
        is_magnetic = False
        if c_param and getattr(c_param, "type", "") == "magnetic":
            is_magnetic = True
        elif name in {"up_frac_i", "up_frac_f", "up_theta", "up_phi"} or name.endswith(
            ("_M0", "_mtheta", "_mphi")
        ):
            is_magnetic = True

        if MAGNETISM_OFF and is_magnetic:
            fixed_values[name] = float(b_param.value)
            continue

        # 2. Rule: 2D view / Orientation off (fixed for 1D isotropic SAS)
        # Matches both prefixed (A_theta_pd) and non-prefixed (theta_pd) parameters
        is_orientation = False
        if c_param and getattr(c_param, "type", "") == "orientation":
            is_orientation = True
        elif any(name == sfx or name.endswith("_" + sfx) for sfx in orientation_suffixes):
            is_orientation = True

        if VIEW_2D_OFF and is_orientation:
            fixed_values[name] = float(b_param.value)
            continue

        # 3. User explicit fixed parameters
        if name in fixed_params_user:
            fixed_values[name] = float(fixed_params_user[name])
            continue

        # 4. Solvent SLD: fixed to 0.0 by default
        if "sld_solvent" in name or "solvent_sld" in name:
            val = fixed_params_user.get(
                name,
                initial_values_user.get(name, 0.0),
            )
            if name in bounds_user:
                fit_initial[name] = float(val)
                fit_bounds[name] = bounds_user[name]
            else:
                fixed_values[name] = float(val)
            continue

        # 5. Scales: fixed to 1.0 by default unless fit_scales enables it
        if "scale" in name:
            should_fit_scale = (
                fit_scales
                if isinstance(fit_scales, bool)
                else (name in fit_scales if hasattr(fit_scales, "__contains__") else False)
            )
            val = initial_values_user.get(name, DEFAULT_SCALE_VALUE)
            if not should_fit_scale and name not in bounds_user:
                fixed_values[name] = float(val)
            else:
                fit_initial[name] = float(val)
                fit_bounds[name] = bounds_user.get(name, DEFAULT_SCALE_BOUNDS)
            continue

        # 6. Power-law exponent: fixed to 4.0 by default (Porod law)
        if "power" in name:
            val = initial_values_user.get(name, 4.0)
            if name in bounds_user:
                fit_initial[name] = float(val)
                fit_bounds[name] = bounds_user[name]
            else:
                fixed_values[name] = float(val)
            continue

        # 7. Background: fittable by default, initialized to 1e-5
        if name in {"background", "bkg"} or name.endswith(("_background", "_bkg")):
            bnd = bounds_user.get(name, DEFAULT_BACKGROUND_BOUNDS)
            val = initial_values_user.get(name, DEFAULT_BACKGROUND_INIT)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            continue

        # 8. Polydispersity parameters: bound to [0.0, 0.5], lognormal distribution
        if name.endswith("_pd_n") or name.endswith("_pd_nsigma"):
            fixed_values[name] = float(b_param.value)
            continue

        if name.endswith("_pd"):
            bnd = bounds_user.get(name, DEFAULT_PD_BOUNDS)
            val = initial_values_user.get(name, 0.1)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            pd_type_name = name + "_type"
            pd_configs.append((name, pd_type_name))
            continue

        # 9. Spatial dimensions (radius, length, thickness)
        is_spatial = any(token in name for token in ("radius", "thickness", "length"))
        if is_spatial:
            bnd = bounds_user.get(name, DEFAULT_RADIUS_THICKNESS_BOUNDS)
            def_val = float(b_param.value)
            if not (bnd[0] <= def_val <= bnd[1]):
                def_val = min(max(def_val, bnd[0]), bnd[1])
            val = initial_values_user.get(name, def_val)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            continue

        # 10. Scattering Length Density (SLD) parameters
        if "sld" in name:
            def_val = float(b_param.value)
            bnd = bounds_user.get(
                name,
                (-10.0, 100.0) if def_val < 0.0 else (0.0, 100.0),
            )
            val = initial_values_user.get(name, def_val)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            continue

        # 11. General form-factor parameters (e.g. fractions, penetration)
        def_val = float(b_param.value)
        if "fraction" in name or "volfraction" in name:
            lim = (0.0, 1.0)
        elif "penetration" in name:
            lim = (-1.0, 1.0)
        else:
            lim = c_param.limits if c_param else (-1.0e4, 1.0e4)
            if np.isneginf(lim[0]):
                lim = (-1.0e4, lim[1])
            if np.isposinf(lim[1]):
                lim = (lim[0], 1.0e4)

        bnd = bounds_user.get(name, lim)
        val = initial_values_user.get(name, def_val)
        fit_initial[name] = float(val)
        fit_bounds[name] = bnd

    # Apply user initial value overrides to fittable parameters and clip to bounds
    for param_name, init_val in initial_values_user.items():
        if param_name in fit_initial:
            low, high = fit_bounds[param_name]
            clipped_val = float(np.clip(init_val, low, high))
            fit_initial[param_name] = clipped_val
        elif param_name in fixed_values:
            fixed_values[param_name] = float(init_val)

    # Inform user about unmatched keys in initial_values_user
    unmatched_user_init = [p for p in initial_values_user if p not in bumps_params]
    if unmatched_user_init:
        print(
            f"Note: The following parameters in INITIAL_VALUES do not exist in model {kernel.info.name!r} and are ignored:\n"
            f"  {unmatched_user_init}"
        )

    # If explicit whitelist fit_params_user is supplied, keep only those
    if fit_params_user is not None:
        target_fit = set(fit_params_user)
        for param_name in list(fit_initial.keys()):
            if param_name not in target_fit:
                val = fit_initial.pop(param_name)
                fit_bounds.pop(param_name, None)
                fixed_values[param_name] = val

    return fit_initial, fit_bounds, fixed_values, pd_configs
