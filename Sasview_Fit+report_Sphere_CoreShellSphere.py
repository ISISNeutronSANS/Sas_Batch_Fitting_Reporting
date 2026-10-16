#!/usr/bin/env python3
"""
Batch fit 1D SAS data with SasView/sasmodels and BUMPS using SphereCoreShell model.

Recommended environment:
    conda activate sasview_env

Run:
    python "Sasview_Fit+report.py"
"""

from __future__ import annotations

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

# DREAM MCMC options
# 100,000 (1e5) samples needed to estimate 68% interval to two digits of precision
DREAM_SAMPLES = 100000
DREAM_BURN = 1000
DREAM_POP = 10

MODEL_NAME = "SphereCoreShell"

# Fixed parameters
A_SOLVENT_SLD = 0
B_SOLVENT_SLD = 0
A_SCALE = 1
B_SCALE = 1

# Fitting method: 'lm' (Levenberg-Marquardt)
FIT_METHOD = "lm"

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

# Initial values and bounds.
# Parameter names are logical names and are mapped to the actual custom-model
# parameter names below.
INITIAL_VALUES = {
    "A_radius": 300,
    "A_sld": 0.7,
    "B_radius": 35,
    "B_core_sld": 0.7,
    "B_shell_sld": 0.0,
    "B_thickness": 35,
    "A_radius_pd": 0.2,
    "B_radius_pd": 0.2,
    "B_thickness_pd": 0.2,
    "background": 0.1,
}

PARAMETER_BOUNDS = {
    "A_sld": (0.0, 1.0e2),
    "B_core_sld": (0.0, 1.0e2),
    "B_shell_sld": (0.0, 1.0e2),
    "A_radius": (0.1, 4000.0),
    "B_radius": (0.1, 300.0),
    "B_thickness": (0.1, 300.0),
    "A_radius_pd": (0.001, 0.5),
    "B_radius_pd": (0.001, 0.5),
    "B_thickness_pd": (0.001, 0.5),
    "background": (0.0, 1.0),
}


# ============================================================================
# Parameter-name handling
# ============================================================================

def normalize_name(name: str) -> str:
    """Normalize a parameter name for matching."""
    return "".join(character for character in name.lower() if character.isalnum())


def get_parameter_names(model) -> list[str]:
    """Return parameter names exposed by a sasmodels BUMPS model."""
    names = []
    if hasattr(model, "parameters") and model.parameters:
        if callable(model.parameters):
            names.extend(list(model.parameters().keys()))
        else:
            names.extend(list(model.parameters.keys()))

    if hasattr(model, "_pd_type_names") and model._pd_type_names:
        names.extend(model._pd_type_names)

    if hasattr(model, "params") and model.params:
        names.extend(list(model.params.keys()))

    if hasattr(model, "getParamList"):
        names.extend(list(model.getParamList()))

    if not names:
        raise RuntimeError("Could not determine the model parameter names.")

    return sorted(list(set(names)))


def find_parameter(
    parameter_names: list[str],
    aliases: list[str],
    required: bool = True,
) -> str | None:
    """
    Find an actual model parameter using a list of possible aliases.
    """
    normalized_parameters = {
        normalize_name(name): name
        for name in parameter_names
    }

    # First try exact normalized matches.
    for alias in aliases:
        normalized_alias = normalize_name(alias)

        if normalized_alias in normalized_parameters:
            return normalized_parameters[normalized_alias]

    # Then try controlled partial matching.
    for alias in aliases:
        normalized_alias = normalize_name(alias)

        matches = [
            actual_name
            for normalized_actual, actual_name in normalized_parameters.items()
            if normalized_alias in normalized_actual
        ]

        if len(matches) == 1:
            return matches[0]

    if required:
        raise KeyError(
            "Could not find a required model parameter.\n"
            f"Aliases tried: {aliases}\n"
            f"Available parameters: {parameter_names}"
        )

    return None


def make_parameter_map(model) -> dict[str, str | None]:
    """Map logical parameter names to custom-model parameter names."""
    names = get_parameter_names(model)

    return {
        "A_scale": find_parameter(
            names,
            [
                "A_scale",
                "scale_a",
                "scale_sphere",
            ],
            required=False,
        ),
        "A_radius": find_parameter(
            names,
            [
                "A_radius",
                "radius_a",
                "sphere_radius",
            ],
            required=True,
        ),
        "A_radius_pd": find_parameter(
            names,
            [
                "A_radius_pd",
                "A_radius.width",
                "A_radius_width",
                "radius_a_pd",
                "radius_a.width",
            ],
            required=True,
        ),
        "A_radius_pd_type": find_parameter(
            names,
            [
                "A_radius_pd_type",
                "A_radius.pd_type",
                "radius_a_pd_type",
                "radius_a.pd_type",
            ],
            required=False,
        ),
        "A_sld": find_parameter(
            names,
            [
                "A_sld",
                "sld_a",
                "sphere_sld",
            ],
            required=True,
        ),
        "A_solvent_sld": find_parameter(
            names,
            [
                "A_sld_solvent",
                "A_solvent_sld",
                "sld_solvent_a",
                "solvent_sld_a",
                "sphere_solvent_sld",
            ],
            required=False,
        ),
        "B_scale": find_parameter(
            names,
            [
                "B_scale",
                "scale_b",
                "scale_core_shell",
            ],
            required=False,
        ),
        "B_radius": find_parameter(
            names,
            [
                "B_radius",
                "radius_b",
                "core_shell_radius",
            ],
            required=True,
        ),
        "B_radius_pd": find_parameter(
            names,
            [
                "B_radius_pd",
                "B_radius.width",
                "B_radius_width",
                "radius_b_pd",
                "radius_b.width",
            ],
            required=True,
        ),
        "B_radius_pd_type": find_parameter(
            names,
            [
                "B_radius_pd_type",
                "B_radius.pd_type",
                "radius_b_pd_type",
                "radius_b.pd_type",
            ],
            required=False,
        ),
        "B_thickness": find_parameter(
            names,
            [
                "B_thickness",
                "thickness_b",
                "shell_thickness",
            ],
            required=True,
        ),
        "B_thickness_pd": find_parameter(
            names,
            [
                "B_thickness_pd",
                "B_thickness.width",
                "B_thickness_width",
                "thickness_b_pd",
                "thickness_b.width",
            ],
            required=True,
        ),
        "B_thickness_pd_type": find_parameter(
            names,
            [
                "B_thickness_pd_type",
                "B_thickness.pd_type",
                "thickness_b_pd_type",
                "thickness_b.pd_type",
            ],
            required=False,
        ),
        "B_core_sld": find_parameter(
            names,
            [
                "B_sld_core",
                "B_core_sld",
                "sld_core_b",
                "core_sld_b",
            ],
            required=True,
        ),
        "B_shell_sld": find_parameter(
            names,
            [
                "B_sld_shell",
                "B_shell_sld",
                "sld_shell_b",
                "shell_sld_b",
            ],
            required=True,
        ),
        "B_solvent_sld": find_parameter(
            names,
            [
                "B_sld_solvent",
                "B_solvent_sld",
                "sld_solvent_b",
                "solvent_sld_b",
            ],
            required=False,
        ),
        "background": find_parameter(
            names,
            [
                "background",
                "bkg",
            ],
            required=True,
        ),
    }


def set_parameter(model, parameter_name: str | None, value: float) -> None:
    """Set a parameter if it exists."""
    if parameter_name is not None:
        if hasattr(model, "parameters"):
            params = model.parameters() if callable(model.parameters) else model.parameters
            if parameter_name in params:
                param_obj = params[parameter_name]
                if hasattr(param_obj, "value"):
                    param_obj.value = float(value)
                else:
                    setattr(model, parameter_name, float(value))
                return
        if hasattr(model, "setParam"):
            model.setParam(parameter_name, float(value))
            return
        if hasattr(model, "params") and model.params is not None:
            if parameter_name in model.params:
                param_obj = model.params[parameter_name]
                if hasattr(param_obj, "value"):
                    param_obj.value = float(value)
                else:
                    model.params[parameter_name] = float(value)
                return
        if hasattr(model, parameter_name):
            attr = getattr(model, parameter_name)
            if hasattr(attr, "value"):
                attr.value = float(value)
            else:
                setattr(model, parameter_name, float(value))


def set_parameter_range(
    model,
    parameter_name: str | None,
    lower: float,
    upper: float,
) -> None:
    """Set a BUMPS fitting range."""
    if parameter_name is None:
        return

    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if parameter_name in params:
            params[parameter_name].range(lower, upper)
            return

    if hasattr(model, "params") and model.params is not None:
        if parameter_name in model.params:
            model.params[parameter_name].range(lower, upper)
            return

    raise KeyError(
        f"Parameter {parameter_name!r} is not available in model."
    )


def set_parameter_value(model, parameter_name: str | None, value: any) -> None:
    """Set any parameter value (either numeric Parameter or string attribute)."""
    if parameter_name is None:
        return

    # If it is a distribution type attribute (e.g. A_radius_pd_type)
    if hasattr(model, "_pd_type_names") and parameter_name in model._pd_type_names:
        setattr(model, parameter_name, str(value))
        return

    # If it is a Parameter in parameters()
    if hasattr(model, "parameters"):
        params = model.parameters() if callable(model.parameters) else model.parameters
        if parameter_name in params:
            param_obj = params[parameter_name]
            if hasattr(param_obj, "value"):
                param_obj.value = float(value)
            else:
                setattr(model, parameter_name, value)
            return

    # Support dotted attribute path, e.g. "A_radius.distribution"
    if "." in parameter_name:
        parts = parameter_name.split(".")
        obj = model
        for part in parts[:-1]:
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                obj = None
                break
        if obj is not None and hasattr(obj, parts[-1]):
            target = getattr(obj, parts[-1])
            if hasattr(target, "value"):
                target.value = float(value)
            else:
                try:
                    setattr(obj, parts[-1], value)
                except Exception:
                    pass
            return

    if hasattr(model, "setParam"):
        try:
            model.setParam(parameter_name, value)
            return
        except Exception:
            pass

    if hasattr(model, "params") and model.params is not None:
        if parameter_name in model.params:
            param_obj = model.params[parameter_name]
            if hasattr(param_obj, "value"):
                param_obj.value = float(value)
                return
            model.params[parameter_name] = value
            return

    # If it is an attribute on the model directly
    if hasattr(model, parameter_name):
        current = getattr(model, parameter_name)
        if hasattr(current, "value"):
            current.value = float(value)
        else:
            setattr(model, parameter_name, value)


def configure_lognormal_dispersion(
    model,
    width_parameter_name: str | None,
    type_parameter_name: str | None,
    initial_width: float = 0.3,
) -> None:
    """
    Configure one Sasmodels radius or thickness distribution as lognormal.

    The model must expose a dispersion width parameter and, ideally, a
    distribution-type parameter.
    """
    if width_parameter_name is None:
        raise RuntimeError(
            "The model does not expose the required dispersion width parameter."
        )

    set_parameter_value(
        model,
        width_parameter_name,
        float(initial_width),
    )

    if type_parameter_name is not None:
        set_parameter_value(
            model,
            type_parameter_name,
            "lognormal",
        )
    else:
        # Fallback: try setting pd_type attribute directly on the model if available
        base = width_parameter_name.replace(".width", "").replace("_pd", "")
        for attr in [f"{base}_pd_type", f"{base}.pd_type", f"{base}_distribution"]:
            try:
                set_parameter_value(model, attr, "lognormal")
                break
            except Exception:
                pass


def configure_fixed_parameters(model, parameter_map: dict[str, str | None]) -> None:
    """Set fixed solvent SLDs and scales."""
    set_parameter(
        model,
        parameter_map.get("A_solvent_sld"),
        A_SOLVENT_SLD,
    )

    set_parameter(
        model,
        parameter_map.get("B_solvent_sld"),
        B_SOLVENT_SLD,
    )

    set_parameter(
        model,
        parameter_map.get("A_scale"),
        A_SCALE,
    )

    set_parameter(
        model,
        parameter_map.get("B_scale"),
        B_SCALE,
    )

    if parameter_map.get("background") is not None:
        set_parameter(
            model,
            parameter_map["background"],
            INITIAL_VALUES["background"],
        )


# ============================================================================
# Data loading
# ============================================================================

def load_sasdata(filename: Path):
    """
    Load one dataset using sasdata.

    Returns:
        data: sasdata Data1D object
        q: q values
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

    if getattr(data, "dy", None) is not None:
        uncertainty = np.asarray(data.dy, dtype=float)
    else:
        # Fallback uncertainty for data files without error values.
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

    # Configure the sasdata object as in the SasView tutorials.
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


# ============================================================================
# Sample classification
# ============================================================================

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
# Fitting
# ============================================================================

def fit_one_file(
    filename: Path,
    kernel,
    method: str = "amoeba",
    initial_values: dict[str, float] | None = None,
    **fitter_options,
) -> dict:
    """Fit one dataset and return the result dictionary."""
    data, q, measured, uncertainty = load_sasdata(filename)

    # Create an independent model for this dataset.
    model = Model(kernel)

    parameter_map = make_parameter_map(model)
    parameter_names = get_parameter_names(model)

    sample_type = get_sample_type(filename)

    configure_fixed_parameters(model, parameter_map)

    # Fit independent lognormal distributions for the radii and shell thickness.
    init_A_radius_pd = (
        float(initial_values["A_radius_pd"])
        if initial_values is not None and "A_radius_pd" in initial_values and np.isfinite(initial_values["A_radius_pd"])
        else INITIAL_VALUES["A_radius_pd"]
    )
    init_B_radius_pd = (
        float(initial_values["B_radius_pd"])
        if initial_values is not None and "B_radius_pd" in initial_values and np.isfinite(initial_values["B_radius_pd"])
        else INITIAL_VALUES["B_radius_pd"]
    )
    init_B_thickness_pd = (
        float(initial_values["B_thickness_pd"])
        if initial_values is not None and "B_thickness_pd" in initial_values and np.isfinite(initial_values["B_thickness_pd"])
        else INITIAL_VALUES["B_thickness_pd"]
    )

    configure_lognormal_dispersion(
        model=model,
        width_parameter_name=parameter_map.get("A_radius_pd"),
        type_parameter_name=parameter_map.get("A_radius_pd_type"),
        initial_width=init_A_radius_pd,
    )

    configure_lognormal_dispersion(
        model=model,
        width_parameter_name=parameter_map.get("B_radius_pd"),
        type_parameter_name=parameter_map.get("B_radius_pd_type"),
        initial_width=init_B_radius_pd,
    )

    configure_lognormal_dispersion(
        model=model,
        width_parameter_name=parameter_map.get("B_thickness_pd"),
        type_parameter_name=parameter_map.get("B_thickness_pd_type"),
        initial_width=init_B_thickness_pd,
    )

    # Only fit parameters that are defined in INITIAL_VALUES and exist in the custom model.
    fit_logical_names = [
        logical_name
        for logical_name in INITIAL_VALUES.keys()
        if parameter_map.get(logical_name) is not None
    ]

    for logical_name in fit_logical_names:
        actual_name = parameter_map[logical_name]

        if actual_name is None:
            continue

        if (
            initial_values is not None
            and logical_name in initial_values
            and initial_values[logical_name] is not None
            and np.isfinite(initial_values[logical_name])
        ):
            initial_value = float(initial_values[logical_name])
        else:
            initial_value = INITIAL_VALUES[logical_name]

        lower, upper = PARAMETER_BOUNDS[logical_name]
        initial_value = float(np.clip(initial_value, lower, upper))

        set_parameter(model, actual_name, initial_value)
        set_parameter_range(model, actual_name, lower, upper)

    # The Experiment supplies the chi-squared objective to BUMPS.
    experiment = Experiment(
        data=data,
        model=model,
    )

    problem = FitProblem(experiment)

    initial_chisq = float(problem.chisq())

    fitter_method = method.lower()
    if fitter_method == "dream":
        fitter_kwargs = {
            "samples": DREAM_SAMPLES,
            "burn": DREAM_BURN,
            "pop": DREAM_POP,
        }
        fitter_kwargs.update(fitter_options)
    else:
        fitter_kwargs = dict(fitter_options)

    # Use the requested BUMPS optimizer (e.g. 'amoeba' or 'dream').
    fit_result = fit(
        problem,
        method=fitter_method,
        **fitter_kwargs,
    )

    final_chisq = float(problem.chisq())

    # Obtain the fitted curve from the experiment.
    fitted_intensity = np.asarray(
        experiment.theory(),
        dtype=float,
    )

    if fitted_intensity.shape != measured.shape:
        raise RuntimeError(
            "Model output shape does not match data shape: "
            f"{fitted_intensity.shape} versus {measured.shape}"
        )

    residual = (measured - fitted_intensity) / uncertainty

    n_fit_parameters = len(fit_logical_names)
    degrees_of_freedom = max(len(q) - n_fit_parameters, 1)

    # BUMPS reports the objective value. Recalculate from the final curve for
    # consistency with the exported residuals.
    chi_squared = float(np.sum(residual**2))
    reduced_chi_squared = chi_squared / degrees_of_freedom

    def fitted_value(logical_name: str) -> float:
        actual_name = parameter_map.get(logical_name)

        if actual_name is None:
            return np.nan

        if hasattr(model, "parameters"):
            params = model.parameters() if callable(model.parameters) else model.parameters
            if actual_name in params:
                param_obj = params[actual_name]
                if hasattr(param_obj, "value"):
                    return float(param_obj.value)
                return float(param_obj)

        if hasattr(model, "getParam"):
            return float(model.getParam(actual_name))

        if hasattr(model, "params") and model.params is not None:
            if actual_name in model.params:
                param_obj = model.params[actual_name]
                if hasattr(param_obj, "value"):
                    return float(param_obj.value)
                return float(param_obj)

        if hasattr(model, actual_name):
            attr = getattr(model, actual_name)
            if hasattr(attr, "value"):
                return float(attr.value)
            try:
                return float(attr)
            except (TypeError, ValueError):
                pass

        return np.nan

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
        except Exception as err:
            pass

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
        "A_scale": A_SCALE,
        "A_radius": fitted_value("A_radius"),
        "A_sld": fitted_value("A_sld"),
        "A_solvent_sld": A_SOLVENT_SLD,
        "A_radius_pd": fitted_value("A_radius_pd"),
        "B_scale": B_SCALE,
        "B_radius": fitted_value("B_radius"),
        "B_thickness": fitted_value("B_thickness"),
        "B_core_sld": fitted_value("B_core_sld"),
        "B_shell_sld": fitted_value("B_shell_sld"),
        "B_solvent_sld": B_SOLVENT_SLD,
        "B_radius_pd": fitted_value("B_radius_pd"),
        "B_thickness_pd": fitted_value("B_thickness_pd"),
        "background": fitted_value("background"),
        "fit_message": str(getattr(fit_result, "message", "")),
        "p68_intervals": p68_intervals,
        "q": q,
        "measured": measured,
        "uncertainty": uncertainty,
        "fitted": fitted_intensity,
        "residual": residual,
        "model_parameters": parameter_names,
    }

    return result


# ============================================================================
# Reporting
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
            output.write(
                "{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\t{:.8g}\n".format(
                    *values
                )
            )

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

    positive = (
        (q > 0)
        & (measured > 0)
        & (fitted > 0)
        & (uncertainty > 0)
    )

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
        label="Sasmodels fit",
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


def write_summary(results: list[dict], output_dir: Path | None = None) -> Path:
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
        "A_scale",
        "A_radius",
        "A_sld",
        "A_solvent_sld",
        "A_radius_pd",
        "B_scale",
        "B_radius",
        "B_thickness",
        "B_core_sld",
        "B_shell_sld",
        "B_solvent_sld",
        "B_radius_pd",
        "B_thickness_pd",
        "background",
        "error",
    ]

    fitted_params = [
        "A_radius",
        "A_sld",
        "B_radius",
        "B_thickness",
        "B_core_sld",
        "B_shell_sld",
        "A_radius_pd",
        "B_radius_pd",
        "B_thickness_pd",
        "background",
    ]

    has_ci = any("p68_intervals" in r and r["p68_intervals"] for r in results)
    if has_ci:
        for param in fitted_params:
            columns.extend([
                f"{param}_p68_low",
                f"{param}_p68_high",
                f"{param}_std",
            ])

    try:
        output_file = output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        )
    except PermissionError:
        output_path = output_dir / "sasmodels_fit_summary_fallback.csv"
        print(
            f"\nWARNING: {output_dir / 'sasmodels_fit_summary.csv'} is locked by another program."
            f"\nSaving summary to {output_path} instead."
        )
        output_file = output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        )

    with output_file as output:
        writer = csv.DictWriter(
            output,
            fieldnames=columns,
            extrasaction="ignore",
        )

        writer.writeheader()

        for result in results:
            row = dict(result)
            if "p68_intervals" in result and result["p68_intervals"]:
                ci_dict = result["p68_intervals"]
                for param in fitted_params:
                    stat = None
                    norm_param = normalize_name(param)
                    for k, v in ci_dict.items():
                        norm_k = normalize_name(k)
                        if norm_param == norm_k or norm_param in norm_k or norm_k in norm_param:
                            stat = v
                            break
                    if stat is None:
                        alias_targets = []
                        if param == "B_core_sld":
                            alias_targets = ["bsldcore", "sldcore"]
                        elif param == "B_shell_sld":
                            alias_targets = ["bsldshell", "sldshell"]
                        for target in alias_targets:
                            for k, v in ci_dict.items():
                                if target in normalize_name(k):
                                    stat = v
                                    break
                            if stat is not None:
                                break
                    if stat is not None:
                        row[f"{param}_p68_low"] = stat["p68_low"]
                        row[f"{param}_p68_high"] = stat["p68_high"]
                        row[f"{param}_std"] = stat["std"]
            writer.writerow(row)

    return output_path


# ============================================================================
# Main program
# ============================================================================

def main() -> int:
    if not DATA_DIR.exists():
        print(f"ERROR: Data directory does not exist: {DATA_DIR}")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DREAM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_files = sorted(
        path
        for path in DATA_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not data_files:
        print(f"ERROR: No supported data files found in {DATA_DIR}")
        return 1

    print(f"Found {len(data_files)} data files.")
    print(f"Loading custom model: {MODEL_NAME}")

    try:
        kernel = load_model(MODEL_NAME)
    except Exception as error:
        print("ERROR: Could not load the custom sasmodels plugin.")
        print(f"Model: {MODEL_NAME}")
        print(f"Details: {error}")
        print()
        print(
            "Check that the custom model is installed in sasview_env or "
            "that its directory is included in PYTHONPATH."
        )
        return 1

    # Print model parameters before processing data.
    try:
        inspection_model = Model(kernel)
        print("\nModel parameters:")
        for name in get_parameter_names(inspection_model):
            print(f"  {name}")
    except Exception as error:
        print(f"WARNING: Could not inspect model parameters: {error}")

    # ========================================================================
    # STAGE 1: Amoeba Nelder-Mead Simplex Fitting (reports/Sasview)
    # ========================================================================
    print()
    print("=" * 70)
    print("STAGE 1: AMOEBA BATCH FITTING (reports/Sasview)")
    print("=" * 70)

    amoeba_results = {}
    stage1_results = []
    successful_stage1 = 0

    for index, filename in enumerate(data_files, start=1):
        print()
        print(f"[{index}/{len(data_files)}] [Amoeba] {filename.name}")

        try:
            result = fit_one_file(filename, kernel, method="amoeba")

            curve_path = write_fit_curve(result, output_dir=OUTPUT_DIR)
            plot_path = write_plot(result, output_dir=OUTPUT_DIR)

            stage1_results.append(result)
            amoeba_results[filename.name] = result
            successful_stage1 += 1

            print(f"  Sample type:       {result['sample_type']}")
            print(f"  Points:             {result['n_points']}")
            print(f"  Reduced chi2:       {result['reduced_chi_squared']:.6g}")
            print(f"  A radius:           {result['A_radius']:.6g}")
            print(f"  A sld:              {result['A_sld']:.6g}")
            print(f"  B radius:           {result['B_radius']:.6g}")
            print(f"  B thickness:        {result['B_thickness']:.6g}")
            print(f"  B core sld:         {result['B_core_sld']:.6g}")
            print(f"  B shell sld:        {result['B_shell_sld']:.6g}")
            print(f"  Curve:              {curve_path}")
            print(f"  Plot:               {plot_path}")

        except Exception as error:
            print(f"  FAILED: {error}")
            stage1_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    summary_path_stage1 = write_summary(stage1_results, output_dir=OUTPUT_DIR)

    print()
    print("=" * 70)
    print("STAGE 1 (AMOEBA) COMPLETE")
    print("=" * 70)
    print(f"Total files:       {len(data_files)}")
    print(f"Successful fits:   {successful_stage1}")
    print(f"Failed fits:       {len(data_files) - successful_stage1}")
    print(f"Output directory:  {OUTPUT_DIR}")
    print(f"Summary CSV:       {summary_path_stage1}")
    print("=" * 70)

    # ========================================================================
    # STAGE 2: DREAM MCMC Sampling (reports/Sasview_Dream)
    # Uses Amoeba fit results as starting parameters
    # ========================================================================
    print()
    print("=" * 70)
    print("STAGE 2: DREAM BATCH MCMC SAMPLING (reports/Sasview_Dream)")
    print("Using Amoeba results as starting parameters")
    print("=" * 70)

    stage2_results = []
    successful_stage2 = 0

    for index, filename in enumerate(data_files, start=1):
        print()
        print(f"[{index}/{len(data_files)}] [DREAM] {filename.name}")

        if filename.name not in amoeba_results:
            print(f"  SKIPPED: Stage 1 Amoeba fit failed or unavailable.")
            stage2_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": "Stage 1 Amoeba fit unavailable",
            })
            continue

        try:
            initial_params = amoeba_results[filename.name]
            result = fit_one_file(
                filename,
                kernel,
                method="dream",
                initial_values=initial_params,
            )

            curve_path = write_fit_curve(result, output_dir=DREAM_OUTPUT_DIR)
            plot_path = write_plot(result, output_dir=DREAM_OUTPUT_DIR)

            stage2_results.append(result)
            successful_stage2 += 1

            print(f"  Sample type:       {result['sample_type']}")
            print(f"  Points:             {result['n_points']}")
            print(f"  Reduced chi2:       {result['reduced_chi_squared']:.6g}")
            print(f"  A radius:           {result['A_radius']:.6g}")
            print(f"  A sld:              {result['A_sld']:.6g}")
            print(f"  B radius:           {result['B_radius']:.6g}")
            print(f"  B thickness:        {result['B_thickness']:.6g}")
            print(f"  B core sld:         {result['B_core_sld']:.6g}")
            print(f"  B shell sld:        {result['B_shell_sld']:.6g}")
            print(f"  Curve:              {curve_path}")
            print(f"  Plot:               {plot_path}")

        except Exception as error:
            print(f"  FAILED: {error}")
            stage2_results.append({
                "sample": filename.stem,
                "filename": str(filename),
                "status": "FAILED",
                "error": str(error),
            })

    summary_path_stage2 = write_summary(stage2_results, output_dir=DREAM_OUTPUT_DIR)

    print()
    print("=" * 70)
    print("STAGE 2 (DREAM) COMPLETE")
    print("=" * 70)
    print(f"Total files:       {len(data_files)}")
    print(f"Successful fits:   {successful_stage2}")
    print(f"Failed fits:       {len(data_files) - successful_stage2}")
    print(f"Output directory:  {DREAM_OUTPUT_DIR}")
    print(f"Summary CSV:       {summary_path_stage2}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
