"""
Fitting engine executing optimization (LM, Amoeba) and Bayesian MCMC (DREAM).
"""

from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
from sasmodels.bumps_model import Model, Experiment
from bumps.names import FitProblem
from bumps.fitters import fit

import sas_batch_fitting.patches  # Ensure DREAM patches are loaded
from sas_batch_fitting.config import (
    DEFAULT_FIT_METHOD,
    DEFAULT_FIT_STEPS,
    DEFAULT_DREAM_SAMPLES,
    DEFAULT_DREAM_BURN,
    DEFAULT_DREAM_POP,
    DEFAULT_PD_TYPE,
    DEFAULT_Q_MIN,
    DEFAULT_Q_MAX,
)
from sas_batch_fitting.reduction.loader import load_sasdata
from sas_batch_fitting.reduction.classification import get_sample_type
from sas_batch_fitting.scientific.rules import (
    set_parameter,
    set_parameter_range,
    get_parameter_value,
)


def fit_one_file(
    filename: Path,
    kernel,
    fit_parameters: dict[str, float],
    parameter_bounds: dict[str, tuple[float, float]],
    fixed_parameters: dict[str, float],
    pd_configs: list[tuple[str, str]],
    method: str = DEFAULT_FIT_METHOD,
    initial_values: dict[str, float] | None = None,
    q_min: float = DEFAULT_Q_MIN,
    q_max: float = DEFAULT_Q_MAX,
    allow_fallback_uncertainty: bool = True,
    **fitter_options,
) -> dict:
    """
    Fit one SAS dataset using sasmodels and BUMPS.

    Always applies instrumental resolution smearing if dx is present in data.
    Evaluates fit quality using reduced chi-squared.
    """
    filename = Path(filename)
    data, q, measured, uncertainty = load_sasdata(
        filename=filename,
        q_min=q_min,
        q_max=q_max,
        allow_fallback_uncertainty=allow_fallback_uncertainty,
    )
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
    # Experiment automatically interprets data.dx for resolution smearing
    experiment = Experiment(data=data, model=model)
    problem = FitProblem(experiment)

    initial_reduced_chisq = float(problem.chisq())

    # 5. Execute optimization
    fitter_method = method.lower()
    if fitter_method == "dream":
        fitter_kwargs = {
            "samples": DEFAULT_DREAM_SAMPLES,
            "burn": DEFAULT_DREAM_BURN,
            "pop": DEFAULT_DREAM_POP,
        }
        fitter_kwargs.update(fitter_options)
    elif fitter_method == "lm":
        fitter_kwargs = {"steps": DEFAULT_FIT_STEPS}
        fitter_kwargs.update(fitter_options)
    else:
        fitter_kwargs = dict(fitter_options)

    fit_result = fit(problem, method=fitter_method, **fitter_kwargs)

    final_reduced_chisq = float(problem.chisq())

    # 6. Evaluate final curve and residuals
    fitted_intensity = np.asarray(experiment.theory(), dtype=float)
    if fitted_intensity.shape != measured.shape:
        raise RuntimeError(
            f"Model output shape {fitted_intensity.shape} does not match data shape {measured.shape}"
        )

    residual = (measured - fitted_intensity) / uncertainty
    degrees_of_freedom = max(len(q) - len(fit_parameters), 1)
    unnormalized_chisq = float(np.sum(residual**2))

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
        except Exception as error:
            warnings.warn(f"Could not extract DREAM statistics for {filename.name}: {error}")

    # 8. Assemble result dictionary
    result = {
        "filename": str(filename),
        "sample": filename.stem,
        "status": "SUCCESS",
        "sample_type": sample_type,
        "n_points": len(q),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "initial_reduced_chi_squared": initial_reduced_chisq,
        "reduced_chi_squared": final_reduced_chisq,
        # Legacy aliases for compatibility
        "initial_chi_squared": initial_reduced_chisq,
        "final_chi_squared": final_reduced_chisq,
        "chi_squared": unnormalized_chisq,
        "fit_message": str(getattr(fit_result, "message", "")),
        "p68_intervals": p68_intervals,
        "q": q,
        "measured": measured,
        "uncertainty": uncertainty,
        "dq": getattr(data, "dx", None),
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
