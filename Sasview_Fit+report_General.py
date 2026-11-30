#!/usr/bin/env python3
"""
Batch fit 1D SAS data with SasView/sasmodels and BUMPS using dynamically loaded models.

Generalised script supporting any MODEL_NAME with dynamic parameter introspection,
rule-based initialisation, user overrides, and two-stage fitting (LM/Amoeba + DREAM).

Recommended environment:
    conda activate sasview_env

Run:
    python "Sasview_Fit+report_General.py"
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sasdata.dataloader.loader import Loader
from sasmodels.core import load_model
from sasmodels.bumps_model import Model, Experiment

from bumps.names import FitProblem
from bumps.fitters import fit
import bumps.dream.state as dream_state

# Robust patch for DREAM MCMC state outlier handling with NumPy 2.0+
_original_mark_outliers = dream_state.MCMCDraw.mark_outliers


def _safe_mark_outliers(self, *args, **kwargs):
    _original_mark_outliers(self, *args, **kwargs)
    if isinstance(self._good_chains, np.ndarray):
        if len(self._good_chains) == 0:
            self._good_chains = slice(None, None)
        elif self._good_chains.dtype != int:
            self._good_chains = self._good_chains.astype(int)


dream_state.MCMCDraw.mark_outliers = _safe_mark_outliers


# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = Path("./Furnace_Data2026")
OUTPUT_DIR = Path("./reports/Sasview")
DREAM_OUTPUT_DIR = Path("./reports/Sasview_Dream")

# Model name: can be any built-in model, custom model, or mixture model
MODEL_NAME = "Ellipsoid_Rasberry"

# Fitting method for Stage 1: 'lm' (Levenberg-Marquardt) or 'amoeba' (Nelder-Mead)
FIT_METHOD = "lm"
FIT_STEPS = 50

# Stage 2 DREAM MCMC options
ENABLE_STAGE2_DREAM = True
DREAM_SAMPLES = 50000
DREAM_BURN = 1000
DREAM_POP = 10

Q_MIN = 0.0045
Q_MAX = 0.295

SUPPORTED_EXTENSIONS = {
    ".dat",
    ".txt",
    ".csv",
    ".abs",
    ".xml",
    ".h5",
    ".hdf5",
}

# ----------------------------------------------------------------------------
# General Rules Defaults (Applied Dynamically)
# ----------------------------------------------------------------------------

# Scales should be fixed to 1, with a mechanism to select if they are fitted or not.
# Can be:
#   False: all scale parameters are fixed to 1.0 (or overwritten value)
#   True: all scale parameters are fitted
#   list/set/tuple of str: only the specified scale parameters are fitted (e.g. ["C_scale"])
FIT_SCALES: bool | list[str] | set[str] = ["C_scale"]

DEFAULT_SCALE_VALUE = 1.0
DEFAULT_SCALE_BOUNDS = (0.0, 1.0e4)

# Polydispersity parameters should be initialised with 0.1 and a bounded range 0 to 0.5.
DEFAULT_PD_VALUE = 0.1
DEFAULT_PD_BOUNDS = (0.0, 0.5)
DEFAULT_PD_TYPE = "lognormal"

# Radius and thickness parameters are bound between 0.01 and 4000.
DEFAULT_RADIUS_THICKNESS_BOUNDS = (0.01, 4000.0)

# The background is initialised with 0.00001 and bounded between 0 and 10.
DEFAULT_BACKGROUND_VALUE = 0.00001
DEFAULT_BACKGROUND_BOUNDS = (0.0, 10.0)

# The sld_solvent values are fixed, if not provided another value the default is 0.
DEFAULT_SOLVENT_SLD = 0.0

# Power values are set to 4 if not defined otherwise by the user at the start.
DEFAULT_POWER = 4.0

# Magnetism and 2D view are off.
MAGNETISM_OFF = True
VIEW_2D_OFF = True

# ----------------------------------------------------------------------------
# User Overwrites for Initial Values, Bounds, and Fixed Parameters
# It is possible to overwrite any initial parameter value by the user at the start.
# ----------------------------------------------------------------------------

INITIAL_VALUES: dict[str, float] = {
    # Furnace dataset initial values for Ellipsoid_Rasberry:
    "A_radius_polar": 400.0,
    "A_radius_equatorial": 200.0,
    "A_sld": 0.7,
    "B_radius_lg": 70.0,
    "B_radius_sm": 35.0,
    "B_sld_sm": 0.7,
    "C_scale": 1.0e-9,
    "A_radius_polar_pd": 0.1,
    "A_radius_equatorial_pd": 0.1,
    "B_radius_lg_pd": 0.1,
    "B_radius_sm_pd": 0.1,
    "background": 0.00001,
}

PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    # Optional bounds overrides:
    "C_scale": (0.0, 1.0),
}

FIXED_PARAMETERS: dict[str, float] = {
    # Explicit overrides for fixed parameters: {param_name: fixed_value}
}

# Optional explicit list/set of parameters to fit. If None, auto-determined by rules.
FIT_PARAMETERS: list[str] | set[str] | None = None


# ============================================================================
# Parameter Helpers and Dynamic Model Introspection
# ============================================================================

def normalize_name(name: str) -> str:
    """Normalize a parameter name for matching."""
    return "".join(character for character in name.lower() if character.isalnum())


def _get_param_ref(model, parameter_name: str | None):
    """Retrieve reference to a model parameter object or attribute."""
    if parameter_name is None:
        return None
    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if parameter_name in params:
            return params[parameter_name]
    if hasattr(model, parameter_name):
        return getattr(model, parameter_name)
    return None


def set_parameter(model, parameter_name: str | None, value: float) -> None:
    """Set a parameter value on a sasmodels BUMPS model."""
    target = _get_param_ref(model, parameter_name)
    if target is None:
        return
    if hasattr(target, "value"):
        target.value = float(value)
    else:
        setattr(model, parameter_name, float(value))


def set_parameter_range(
    model,
    parameter_name: str | None,
    lower: float,
    upper: float,
) -> None:
    """Set a BUMPS fitting range for a parameter."""
    if parameter_name is None:
        return
    target = _get_param_ref(model, parameter_name)
    if target is not None and hasattr(target, "range"):
        target.range(lower, upper)
        return
    raise KeyError(f"Parameter {parameter_name!r} is not available in model.")


def get_parameter_value(model, parameter_name: str) -> float:
    """Get the numeric value of a parameter from a sasmodels BUMPS model."""
    target = _get_param_ref(model, parameter_name)
    if target is not None:
        if hasattr(target, "value"):
            return float(target.value)
        try:
            return float(target)
        except (ValueError, TypeError):
            pass
    return np.nan


def setup_model_parameters(
    kernel,
    initial_values_user: dict[str, float] | None = None,
    bounds_user: dict[str, tuple[float, float]] | None = None,
    fixed_params_user: dict[str, float] | None = None,
    fit_scales: bool | list[str] | set[str] = False,
    fit_params_user: list[str] | set[str] | None = None,
) -> tuple[
    dict[str, float],
    dict[str, tuple[float, float]],
    dict[str, float],
    list[tuple[str, str]],
]:
    """
    Dynamically discover and classify parameters of a sasmodels kernel.

    Rules applied:
    - Polydispersity parameters: initialized with 0.1, bounded [0, 0.5]
    - Radius and thickness parameters: bounded [0.01, 4000]
    - Scales: fixed to 1 by default, fitted if selected via fit_scales
    - Background: initialized with 0.00001, bounded [0, 10]
    - Solvent SLDs: fixed to 0 (or user override)
    - Power values: fixed to 4 (or user override)
    - Magnetism and 2D view (orientation): off (fixed to defaults)
    - Initial values and bounds can be overwritten by user dictionaries.

    Returns:
        fit_initial: dict {param_name: initial_value} for parameters to be fitted
        fit_bounds: dict {param_name: (lower, upper)} for parameters to be fitted
        fixed_values: dict {param_name: fixed_value} for fixed parameters
        pd_configs: list of (pd_param_name, pd_type_attribute_name)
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

    for name, b_param in bumps_params.items():
        c_param = call_params.get(name)

        # Rule: Magnetism off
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

        # Rule: 2D view off (orientation angles and their polydispersity)
        is_orientation = False
        if c_param and getattr(c_param, "type", "") == "orientation":
            is_orientation = True
        elif any(
            name.endswith(suffix)
            for suffix in [
                "_theta",
                "_phi",
                "_psi",
                "_theta_pd",
                "_phi_pd",
                "_psi_pd",
                "_theta_pd_n",
                "_phi_pd_n",
                "_psi_pd_n",
                "_theta_pd_nsigma",
                "_phi_pd_nsigma",
                "_psi_pd_nsigma",
            ]
        ):
            is_orientation = True

        if VIEW_2D_OFF and is_orientation:
            fixed_values[name] = float(b_param.value)
            continue

        # Polydispersity calculation parameters (_pd_n, _pd_nsigma)
        if name.endswith("_pd_n") or name.endswith("_pd_nsigma"):
            fixed_values[name] = float(b_param.value)
            continue

        # Rule: Solvent SLDs fixed to 0 (default)
        if "sld_solvent" in name or "solvent_sld" in name:
            val = fixed_params_user.get(
                name,
                initial_values_user.get(name, DEFAULT_SOLVENT_SLD),
            )
            fixed_values[name] = float(val)
            continue

        # Rule: Scales fixed to 1, with a mechanism to select if they are fitted or not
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

        # Rule: Power values set to 4 if not defined otherwise by the user at the start
        if "power" in name:
            val = initial_values_user.get(name, DEFAULT_POWER)
            if name in bounds_user:
                fit_initial[name] = float(val)
                fit_bounds[name] = bounds_user[name]
            else:
                fixed_values[name] = float(val)
            continue

        # Rule: Background initialised with 0.00001 and bounded between 0 and 10
        if name in {"background", "bkg"}:
            val = initial_values_user.get(name, DEFAULT_BACKGROUND_VALUE)
            bnd = bounds_user.get(name, DEFAULT_BACKGROUND_BOUNDS)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            continue

        # Rule: Polydispersity parameters initialised with 0.1 and bounded range 0 to 0.5
        if name.endswith("_pd"):
            val = initial_values_user.get(name, DEFAULT_PD_VALUE)
            bnd = bounds_user.get(name, DEFAULT_PD_BOUNDS)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            base = name[:-3]
            type_attr = f"{base}_pd_type"
            pd_configs.append((name, type_attr))
            continue

        # Rule: Radius and thickness parameter bound between 0.01 and 4000
        is_radius_or_thickness = ("radius" in name or "thickness" in name)
        if is_radius_or_thickness:
            bnd = bounds_user.get(name, DEFAULT_RADIUS_THICKNESS_BOUNDS)
            def_val = float(b_param.value)
            if not (bnd[0] <= def_val <= bnd[1]):
                def_val = min(max(def_val, bnd[0]), bnd[1])
            val = initial_values_user.get(name, def_val)
            fit_initial[name] = float(val)
            fit_bounds[name] = bnd
            continue

        # SLD parameters (non-solvent)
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

        # Other form-factor parameters (e.g. volfraction, surface_fraction, penetration)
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
        if not (bnd[0] <= def_val <= bnd[1]):
            def_val = min(max(def_val, bnd[0]), bnd[1])
        val = initial_values_user.get(name, def_val)
        fit_initial[name] = float(val)
        fit_bounds[name] = bnd

    # Apply explicit fixed parameter overrides
    for param_name, fix_val in fixed_params_user.items():
        if param_name in bumps_params:
            fixed_values[param_name] = float(fix_val)
            fit_initial.pop(param_name, None)
            fit_bounds.pop(param_name, None)

    # Apply user initial value overrides
    for param_name, init_val in initial_values_user.items():
        if param_name in bumps_params:
            if param_name in fit_bounds or param_name in bounds_user:
                fit_initial[param_name] = float(init_val)
                fixed_values.pop(param_name, None)
            elif param_name in fixed_values and param_name not in bounds_user:
                fixed_values[param_name] = float(init_val)

    # Apply user bounds overrides
    for param_name, bnd_val in bounds_user.items():
        if param_name in bumps_params:
            fit_bounds[param_name] = (float(bnd_val[0]), float(bnd_val[1]))
            if param_name not in fit_initial:
                fit_initial[param_name] = float(
                    initial_values_user.get(param_name, bumps_params[param_name].value)
                )
            fixed_values.pop(param_name, None)

    # Determine the target set of parameters to fit:
    matched_user_init = [p for p in initial_values_user if p in bumps_params]
    unmatched_user_init = [p for p in initial_values_user if p not in bumps_params]

    if unmatched_user_init and matched_user_init:
        print(
            f"Note: The following parameters in INITIAL_VALUES do not exist in model {kernel.info.name!r} and are ignored:\n"
            f"  {unmatched_user_init}"
        )

    if fit_params_user is not None:
        target_fit = set(fit_params_user)
    elif matched_user_init:
        target_fit = set(matched_user_init)
    else:
        if unmatched_user_init:
            print(
                f"Notice: None of the keys in INITIAL_VALUES matched model {kernel.info.name!r}.\n"
                f"Automatically discovering and fitting all available parameters according to general rules."
            )
        target_fit = set(fit_initial.keys())

    # Keep only target_fit parameters in fit_initial and fit_bounds
    for param_name in list(fit_initial.keys()):
        if param_name not in target_fit:
            val = fit_initial.pop(param_name)
            fit_bounds.pop(param_name, None)
            fixed_values[param_name] = val

    # Ensure all initial values are clipped within their bounds
    for param_name in list(fit_initial.keys()):
        lower, upper = fit_bounds[param_name]
        fit_initial[param_name] = float(np.clip(fit_initial[param_name], lower, upper))

    return fit_initial, fit_bounds, fixed_values, pd_configs


# ============================================================================
# Data Loading & Sample Classification
# ============================================================================

def load_sasdata(filename: Path):
    """
    Load one dataset using sasdata Data1D loader.

    Returns:
        data: sasdata Data1D object
        q: q values (sorted and filtered)
        intensity: measured intensity
        uncertainty: measurement uncertainty
    """
    loader = Loader()
    loaded = loader.load(str(filename))

    if loaded is None:
        raise RuntimeError(f"No data returned for {filename}")

    if isinstance(loaded, (list, tuple)):
        if not loaded:
            raise RuntimeError(f"No data returned for {filename}")
        data = loaded[0]
    else:
        data = loaded

    if getattr(data, "x", None) is None:
        raise RuntimeError(f"{filename} does not contain q values.")

    if getattr(data, "y", None) is None:
        raise RuntimeError(f"{filename} does not contain intensity values.")

    q = np.asarray(data.x, dtype=float)
    intensity = np.asarray(data.y, dtype=float)

    if getattr(data, "dy", None) is not None and np.any(np.asarray(data.dy, dtype=float) > 0):
        uncertainty = np.asarray(data.dy, dtype=float)
        invalid_err = (uncertainty <= 0.0) | ~np.isfinite(uncertainty)
        if np.any(invalid_err):
            fallback_err = np.sqrt(np.maximum(np.abs(intensity), 1.0))
            uncertainty = np.where(invalid_err, fallback_err, uncertainty)
    else:
        uncertainty = np.sqrt(np.maximum(np.abs(intensity), 1.0))

    valid = (
        np.isfinite(q)
        & np.isfinite(intensity)
        & np.isfinite(uncertainty)
        & (q >= Q_MIN)
        & (q <= Q_MAX)
        & (uncertainty > 0.0)
    )

    if not np.any(valid):
        raise RuntimeError(f"No valid data points found in {filename}")

    q = q[valid]
    intensity = intensity[valid]
    uncertainty = uncertainty[valid]

    order = np.argsort(q)

    q = q[order]
    intensity = intensity[order]
    uncertainty = uncertainty[order]

    # Configure sasdata Data1D object
    data.x = q
    data.y = intensity
    data.dy = uncertainty
    if getattr(data, "dx", None) is not None:
        data.dx = np.asarray(data.dx, dtype=float)[valid][order]
    if getattr(data, "dxl", None) is not None:
        data.dxl = np.asarray(data.dxl, dtype=float)[valid][order]
    if getattr(data, "dxw", None) is not None:
        data.dxw = np.asarray(data.dxw, dtype=float)[valid][order]
    data.qmin = Q_MIN
    data.qmax = Q_MAX
    data.mask = np.zeros_like(q, dtype=bool)

    return data, q, intensity, uncertainty


def get_sample_type(filename: Path) -> str:
    """Classify sample based on filename."""
    name = filename.name.upper()
    if "FCREMOUNT" in name or "FC REMOUNT" in name:
        return "FCremount"
    elif "FC" in name:
        return "FC"
    elif "WQ" in name:
        return "WQ"
    return "Sample"


# ============================================================================
# Fitting Engine
# ============================================================================

def fit_one_file(
    filename: Path,
    kernel,
    fit_parameters: dict[str, float],
    parameter_bounds: dict[str, tuple[float, float]],
    fixed_parameters: dict[str, float],
    pd_configs: list[tuple[str, str]],
    method: str = FIT_METHOD,
    initial_values: dict[str, float] | None = None,
    **fitter_options,
) -> dict:
    """Fit one dataset using sasmodels and BUMPS."""
    data, q, measured, uncertainty = load_sasdata(filename)
    sample_type = get_sample_type(filename)

    model = Model(kernel)

    # 1. Set fixed parameters
    for p_name, val in fixed_parameters.items():
        set_parameter(model, p_name, val)

    # 2. Configure polydispersity distributions (lognormal)
    for pd_name, pd_type_name in pd_configs:
        if hasattr(model, pd_type_name):
            try:
                setattr(model, pd_type_name, DEFAULT_PD_TYPE)
            except Exception:
                pass

    # 3. Set fitted parameters and bounds
    for p_name in fit_parameters:
        if (
            initial_values is not None
            and p_name in initial_values
            and initial_values[p_name] is not None
            and np.isfinite(initial_values[p_name])
        ):
            val = float(initial_values[p_name])
        else:
            val = fit_parameters[p_name]

        lower, upper = parameter_bounds[p_name]
        val = float(np.clip(val, lower, upper))

        set_parameter(model, p_name, val)
        set_parameter_range(model, p_name, lower, upper)

    # 4. Build Experiment and FitProblem
    experiment = Experiment(data=data, model=model)
    problem = FitProblem(experiment)

    initial_chisq = float(problem.chisq())

    # 5. Execute optimization
    fitter_method = method.lower()
    if fitter_method == "dream":
        fitter_kwargs = {
            "samples": DREAM_SAMPLES,
            "burn": DREAM_BURN,
            "pop": DREAM_POP,
        }
        fitter_kwargs.update(fitter_options)
    elif fitter_method == "lm":
        fitter_kwargs = {"steps": FIT_STEPS}
        fitter_kwargs.update(fitter_options)
    else:
        fitter_kwargs = dict(fitter_options)

    fit_result = fit(problem, method=fitter_method, **fitter_kwargs)

    final_chisq = float(problem.chisq())

    # 6. Evaluate final curve and residuals
    fitted_intensity = np.asarray(experiment.theory(), dtype=float)
    if fitted_intensity.shape != measured.shape:
        raise RuntimeError(
            f"Model output shape {fitted_intensity.shape} does not match data shape {measured.shape}"
        )

    residual = (measured - fitted_intensity) / uncertainty
    degrees_of_freedom = max(len(q) - len(fit_parameters), 1)
    chi_squared = float(np.sum(residual**2))
    reduced_chi_squared = chi_squared / degrees_of_freedom

    # 7. Extract DREAM confidence intervals if available
    p68_intervals = {}
    if fitter_method == "dream" and hasattr(fit_result, "state") and fit_result.state is not None:
        try:
            from bumps.dream.stats import var_stats

            draw = fit_result.state.draw()
            v_stats = var_stats(draw)
            for s in v_stats:
                p68_intervals[s.label] = {
                    "p68_low": float(s.p68[0]),
                    "p68_high": float(s.p68[1]),
                    "median": float(s.median),
                    "mean": float(s.mean),
                    "std": float(s.std),
                }
        except Exception:
            pass

    # 8. Assemble result dictionary
    result = {
        "filename": str(filename),
        "sample": filename.stem,
        "status": "SUCCESS",
        "sample_type": sample_type,
        "n_points": len(q),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "initial_chi_squared": initial_chisq,
        "final_chi_squared": final_chisq,
        "chi_squared": chi_squared,
        "reduced_chi_squared": reduced_chi_squared,
        "fit_message": str(getattr(fit_result, "message", "")),
        "p68_intervals": p68_intervals,
        "q": q,
        "measured": measured,
        "uncertainty": uncertainty,
        "fitted": fitted_intensity,
        "residual": residual,
        "fit_parameters": list(fit_parameters.keys()),
        "fixed_parameters": list(fixed_parameters.keys()),
    }

    # Store all fixed and fitted parameter values
    for p in fixed_parameters:
        result[p] = get_parameter_value(model, p)
    for p in fit_parameters:
        result[p] = get_parameter_value(model, p)

    return result


# ============================================================================
# Reporting and Summary Export
# ============================================================================

def write_fit_curve(result: dict, output_dir: Path | None = None) -> Path:
    """Write measured data, fit, and normalized residuals."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit_curve.dat"

    with output_path.open("w", encoding="utf-8") as output:
        output.write("# SasView/sasmodels/BUMPS fit result\n")
        output.write(f"# Dataset: {result['sample']}\n")
        output.write(f"# Sample type: {result['sample_type']}\n")
        output.write(
            "# Columns: q measured_intensity uncertainty "
            "fitted_intensity normalized_residual\n"
        )

        for values in zip(
            result["q"],
            result["measured"],
            result["uncertainty"],
            result["fitted"],
            result["residual"],
        ):
            output.write("{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\n".format(*values))

    return output_path


def write_plot(result: dict, output_dir: Path | None = None) -> Path:
    """Write a measured-versus-fitted curve and residual plot."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{result['sample']}_fit.png"

    q = result["q"]
    measured = result["measured"]
    uncertainty = result["uncertainty"]
    fitted = result["fitted"]
    residual = result["residual"]

    positive = (q > 0) & (measured > 0) & (fitted > 0) & (uncertainty > 0)

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(8, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    axes[0].errorbar(
        q[positive],
        measured[positive],
        yerr=uncertainty[positive],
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
        label=f"Fit ({MODEL_NAME})",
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


def write_summary(
    results: list[dict],
    output_dir: Path | None,
    fit_parameters: list[str],
    fixed_parameters: list[str],
) -> Path:
    """Write one CSV summary for all datasets."""
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sasmodels_fit_summary.csv"

    columns = [
        "sample",
        "filename",
        "status",
        "sample_type",
        "n_points",
        "q_min",
        "q_max",
        "initial_chi_squared",
        "final_chi_squared",
        "chi_squared",
        "reduced_chi_squared",
    ]

    for p in fixed_parameters:
        if p not in columns:
            columns.append(p)

    for p in fit_parameters:
        if p not in columns:
            columns.append(p)

    has_ci = any("p68_intervals" in r and r["p68_intervals"] for r in results)
    if has_ci:
        for param in fit_parameters:
            columns.extend([
                f"{param}_p68_low",
                f"{param}_p68_high",
                f"{param}_std",
            ])

    columns.append("error")

    try:
        output_file = output_path.open("w", newline="", encoding="utf-8")
    except PermissionError:
        output_path = output_dir / "sasmodels_fit_summary_fallback.csv"
        print(
            f"\nWARNING: Summary CSV is locked by another program. Saving to {output_path} instead."
        )
        output_file = output_path.open("w", newline="", encoding="utf-8")

    with output_file as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for result in results:
            row = dict(result)
            if result.get("p68_intervals"):
                ci_dict = result["p68_intervals"]
                norm_ci = {normalize_name(k): v for k, v in ci_dict.items()}
                for param in fit_parameters:
                    norm_param = normalize_name(param)
                    stat = norm_ci.get(norm_param)
                    if stat is None:
                        for norm_k, v in norm_ci.items():
                            if norm_param in norm_k or norm_k in norm_param:
                                stat = v
                                break
                    if stat is not None:
                        row[f"{param}_p68_low"] = stat["p68_low"]
                        row[f"{param}_p68_high"] = stat["p68_high"]
                        row[f"{param}_std"] = stat["std"]

            writer.writerow(row)

    return output_path


def _log_fit_success(
    result: dict,
    fit_parameter_names: list[str],
    curve_path: Path,
    plot_path: Path,
) -> None:
    """Print standard fit diagnostics to terminal."""
    print(f"  Sample type:             {result['sample_type']}")
    print(f"  Points:                  {result['n_points']}")
    print(f"  Reduced chi2:            {result['reduced_chi_squared']:.6g}")
    for p in fit_parameter_names:
        val = result.get(p, np.nan)
        print(f"  {p:24s}: {val:.6g}")
    print(f"  Curve:                   {curve_path}")
    print(f"  Plot:                    {plot_path}")


def _print_stage_summary(
    stage_label: str,
    total_files: int,
    successful_fits: int,
    output_dir: Path,
    summary_path: Path,
) -> None:
    """Print summary statistics for a completed fitting stage."""
    print()
    print("=" * 70)
    print(f"{stage_label} COMPLETE")
    print("=" * 70)
    print(f"Total files:       {total_files}")
    print(f"Successful fits:   {successful_fits}")
    print(f"Failed fits:       {total_files - successful_fits}")
    print(f"Output directory:  {output_dir}")
    print(f"Summary CSV:       {summary_path}")
    print("=" * 70)


def run_batch_stage(
    stage_label: str,
    method: str,
    data_files: list[Path],
    kernel,
    fit_initial: dict[str, float],
    fit_bounds: dict[str, tuple[float, float]],
    fixed_values: dict[str, float],
    pd_configs: list[tuple[str, str]],
    output_dir: Path,
    initial_params_map: dict[str, dict] | None = None,
    **fitter_kwargs,
) -> tuple[list[dict], dict[str, dict]]:
    """
    Execute a batch fitting stage over a collection of data files.

    Returns:
        stage_results: list of result dicts (including failed fits)
        opt_results_map: dict of {filename: result} for successful fits
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_parameter_names = list(fit_initial.keys())

    print()
    print("=" * 70)
    print(f"{stage_label} ({output_dir})")
    if initial_params_map:
        print("Using previous stage results as starting parameters")
    print("=" * 70)

    stage_results: list[dict] = []
    opt_results_map: dict[str, dict] = {}

    for index, filename in enumerate(data_files, start=1):
        print(f"\n[{index}/{len(data_files)}] [{method.upper()}] {filename.name}")

        if initial_params_map is not None and filename.name not in initial_params_map:
            print("  SKIPPED: Prior stage fit failed or unavailable.")
            stage_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": "Prior stage fit unavailable",
            })
            continue

        init_vals = initial_params_map.get(filename.name) if initial_params_map else None

        try:
            result = fit_one_file(
                filename=filename,
                kernel=kernel,
                fit_parameters=fit_initial,
                parameter_bounds=fit_bounds,
                fixed_parameters=fixed_values,
                pd_configs=pd_configs,
                method=method,
                initial_values=init_vals,
                **fitter_kwargs,
            )

            curve_path = write_fit_curve(result, output_dir=output_dir)
            plot_path = write_plot(result, output_dir=output_dir)

            stage_results.append(result)
            opt_results_map[filename.name] = result

            _log_fit_success(result, fit_parameter_names, curve_path, plot_path)

        except Exception as error:
            print(f"  FAILED: {error}")
            stage_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    return stage_results, opt_results_map


# ============================================================================
# Main Program
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch fit 1D SAS data with SasView/sasmodels and BUMPS."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_NAME,
        help=f"Model name (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=FIT_METHOD,
        choices=["lm", "amoeba"],
        help=f"Stage 1 fitting optimizer (default: {FIT_METHOD})",
    )
    parser.add_argument(
        "--no-dream",
        action="store_true",
        help="Disable Stage 2 DREAM MCMC fitting",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of data files to fit (useful for testing)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Fit only a specific file path or filename",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DREAM_SAMPLES,
        help=f"Number of samples for Stage 2 DREAM MCMC (default: {DREAM_SAMPLES})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=f"Input data directory (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Stage 1 output directory (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--dream-dir",
        type=Path,
        default=None,
        help=f"Stage 2 DREAM output directory (default: {DREAM_OUTPUT_DIR})",
    )

    args = parser.parse_args(argv)

    active_model_name = args.model
    active_fit_method = args.method
    active_dream_samples = args.samples
    run_dream = ENABLE_STAGE2_DREAM and not args.no_dream

    active_data_dir = args.data_dir if args.data_dir is not None else DATA_DIR
    active_output_dir = args.output_dir if args.output_dir is not None else OUTPUT_DIR
    active_dream_dir = args.dream_dir if args.dream_dir is not None else DREAM_OUTPUT_DIR

    if not active_data_dir.exists():
        print(f"ERROR: Data directory does not exist: {active_data_dir}")
        return 1

    active_output_dir.mkdir(parents=True, exist_ok=True)
    if run_dream:
        active_dream_dir.mkdir(parents=True, exist_ok=True)

    data_files = sorted(
        path
        for path in active_data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if args.file:
        target = Path(args.file).name
        data_files = [f for f in data_files if f.name == target or f.stem == target]
        if not data_files:
            # Try direct file path
            direct_path = Path(args.file)
            if direct_path.is_file():
                data_files = [direct_path]

    if args.limit and args.limit > 0:
        data_files = data_files[: args.limit]

    if not data_files:
        print(f"ERROR: No matching data files found in {active_data_dir}")
        return 1

    print(f"Found {len(data_files)} data files.")
    print(f"Loading sasmodel: {active_model_name}")

    try:
        kernel = load_model(active_model_name)
    except Exception as error:
        print(f"ERROR: Could not load the sasmodel {active_model_name!r}")
        print(f"Details: {error}")
        return 1

    # Dynamically discover and classify parameters
    use_user_overrides = (active_model_name == MODEL_NAME)
    fit_initial, fit_bounds, fixed_values, pd_configs = setup_model_parameters(
        kernel=kernel,
        initial_values_user=INITIAL_VALUES if use_user_overrides else {},
        bounds_user=PARAMETER_BOUNDS if use_user_overrides else {},
        fixed_params_user=FIXED_PARAMETERS if use_user_overrides else {},
        fit_scales=FIT_SCALES,
        fit_params_user=FIT_PARAMETERS,
    )

    fit_parameter_names = list(fit_initial.keys())
    fixed_parameter_names = list(fixed_values.keys())

    print("\n" + "=" * 70)
    print(f"MODEL CONFIGURATION: {active_model_name}")
    print("=" * 70)
    print(f"Fitted parameters ({len(fit_parameter_names)}):")
    for p in fit_parameter_names:
        init_v = fit_initial[p]
        low, high = fit_bounds[p]
        print(f"  {p:24s} = {init_v:10.5g}  range=[{low:.5g}, {high:.5g}]")

    print(f"\nFixed parameters ({len(fixed_parameter_names)}):")
    for p in fixed_parameter_names:
        print(f"  {p:24s} = {fixed_values[p]:.5g}")

    if pd_configs:
        print(f"\nPolydispersity distributions configured ({len(pd_configs)}):")
        for width_param, type_attr in pd_configs:
            print(f"  {width_param} (type={DEFAULT_PD_TYPE})")
    print("=" * 70)

    # ========================================================================
    # STAGE 1: Optimization Fitting (LM / Amoeba)
    # ========================================================================
    stage1_results, stage1_opt_results = run_batch_stage(
        stage_label=f"STAGE 1: {active_fit_method.upper()} BATCH FITTING",
        method=active_fit_method,
        data_files=data_files,
        kernel=kernel,
        fit_initial=fit_initial,
        fit_bounds=fit_bounds,
        fixed_values=fixed_values,
        pd_configs=pd_configs,
        output_dir=active_output_dir,
    )

    summary_path_stage1 = write_summary(
        results=stage1_results,
        output_dir=active_output_dir,
        fit_parameters=fit_parameter_names,
        fixed_parameters=fixed_parameter_names,
    )

    _print_stage_summary(
        stage_label=f"STAGE 1 ({active_fit_method.upper()})",
        total_files=len(data_files),
        successful_fits=len(stage1_opt_results),
        output_dir=active_output_dir,
        summary_path=summary_path_stage1,
    )

    # ========================================================================
    # STAGE 2: DREAM MCMC Sampling
    # Uses Stage 1 fit results as starting parameters
    # ========================================================================
    if run_dream and stage1_opt_results:
        stage2_results, stage2_opt_results = run_batch_stage(
            stage_label="STAGE 2: DREAM BATCH MCMC SAMPLING",
            method="dream",
            data_files=data_files,
            kernel=kernel,
            fit_initial=fit_initial,
            fit_bounds=fit_bounds,
            fixed_values=fixed_values,
            pd_configs=pd_configs,
            output_dir=active_dream_dir,
            initial_params_map=stage1_opt_results,
            samples=active_dream_samples,
        )

        summary_path_stage2 = write_summary(
            results=stage2_results,
            output_dir=active_dream_dir,
            fit_parameters=fit_parameter_names,
            fixed_parameters=fixed_parameter_names,
        )

        _print_stage_summary(
            stage_label="STAGE 2 (DREAM)",
            total_files=len(data_files),
            successful_fits=len(stage2_opt_results),
            output_dir=active_dream_dir,
            summary_path=summary_path_stage2,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
