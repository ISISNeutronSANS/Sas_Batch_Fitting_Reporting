# Architecture Assessment: SasView Batch Fitting and Reporting Suite

## 1. Executive Summary

This document provides a comprehensive architectural assessment of the SasView Batch Fitting and Reporting repository. The repository contains an automated batch-fitting pipeline designed to process 1D Small-Angle Scattering (SAS) experimental data using `sasmodels` (from SasView) and the `BUMPS` optimization/Bayesian inference framework.

The codebase currently functions primarily as a monolithic script with CLI arguments and a lightweight runner script, supplemented by a 47-test pytest suite.

---

## 2. High-Level System Architecture

The software operates as a linear, staged batch pipeline executing the following phases:

```
+-----------------------------------------------------------------------------------+
|                                  CLI Invocation                                   |
|               (Sasview_Fit+report_General.py / EllipsoidRasberrry.py)             |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                        Model Introspection & Rule Engine                          |
|    - Dynamically inspects sasmodels kernel & BUMPS Model parameters               |
|    - Applies physical rules: bounds, polydispersity, scale, background, SLD       |
|    - Applies user starting values, bounds overrides, and fixed parameter filters  |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                          Data Ingestion & Preprocessing                           |
|    - Ingests 1D SAS files (.dat, .txt, .csv, .abs, .xml, .h5) via sasdata Loader  |
|    - Applies Q-range filtering [Q_MIN, Q_MAX] and ascending Q monotonic sort      |
|    - Computes fallback uncertainties when errors are absent or non-positive       |
|    - Classifies sample types from filenames (e.g. FCremount, FC, WQ, Sample)      |
+-----------------------------------------------------------------------------------+
                                         |
                                         v
+-----------------------------------------------------------------------------------+
|                        Stage 1: Local / Simplex Fitting                           |
|    - Instantiates BUMPS Experiment and FitProblem                                 |
|    - Executes optimization: Levenberg-Marquardt (LM) or Nelder-Mead (Amoeba)      |
|    - Computes residuals and reduced chi-squared                                   |
|    - Exports Stage 1 fit curve (.dat), diagnostic plot (.png), and summary (.csv) |
+-----------------------------------------------------------------------------------+
                                         |
                                         v (Optimal parameters feed Stage 2)
+-----------------------------------------------------------------------------------+
|                        Stage 2: DREAM MCMC Sampling                               |
|    - Initialized using Stage 1 converged parameter values                         |
|    - Executes Differential Evolution Adaptive Metropolis (DREAM) sampling         |
|    - Estimates parameter posteriors, medians, standard deviations, and 68% CIs    |
|    - Exports Stage 2 fit curve (.dat), diagnostic plot (.png), and summary (.csv) |
+-----------------------------------------------------------------------------------+
```

---

## 3. Component Decomposition

The repository currently consists of the following components:

### 3.1 Entry Points & CLI Runners
- **`Sasview_Fit+report_General.py`**:
  The primary monolithic script containing the entire application: configuration, parameter rules, data loading, fitting execution, reporting, and CLI entry point (`main()`).
- **`Sasview_Fit+report_EllipsoidRasberrry.py`**:
  A 30-line convenience wrapper script that imports `Sasview_Fit+report_General.py` dynamically via `importlib.util` and invokes `main(["--model", "Ellipsoid_Rasberry"] + sys.argv[1:])`.

### 3.2 Dynamic Parameter Introspection & Rules Engine
- **Location**: `Sasview_Fit+report_General.py` (lines 149–478).
- **Key Functions**:
  - `normalize_name(name: str) -> str`: Normalizes parameter strings by lowercasing and stripping non-alphanumeric characters.
  - `_get_param_ref(model, parameter_name: str | None)`: Retrieves parameter references across BUMPS parameter dictionaries and model attributes.
  - `set_parameter(model, parameter_name: str | None, value: float) -> None`: Assigns parameter numeric values.
  - `set_parameter_range(model, parameter_name: str | None, lower: float, upper: float) -> None`: Configures BUMPS parameter bounds.
  - `get_parameter_value(model, parameter_name: str) -> float`: Extracts numeric values from BUMPS parameters or model attributes.
  - `setup_model_parameters(...)`: Introspects model kernel call parameters and BUMPS model parameters, applying domain-specific heuristics and user overrides.

### 3.3 Data Ingestion & Sample Classification
- **Location**: `Sasview_Fit+report_General.py` (lines 483–559).
- **Key Functions**:
  - `load_sasdata(filename: Path) -> tuple[Data1D, np.ndarray, np.ndarray, np.ndarray]`: Loads SAS data via `sasdata.dataloader.loader.Loader`, validates $q$, intensity $I$, and uncertainty $\sigma$, enforces $[Q_{\min}, Q_{\max}]$ limits, sorts monotonically, and computes Poissonian fallback errors if needed.
  - `get_sample_type(filename: Path) -> str`: Performs regex-style classification of sample types based on file naming conventions (`FCremount`, `FC`, `WQ`, `Sample`).

### 3.4 Optimization and Inference Engine
- **Location**: `Sasview_Fit+report_General.py` (lines 565–688 and 946–1002).
- **Key Functions**:
  - `fit_one_file(...) -> dict`: Fits a single dataset against the chosen model kernel, setting up `Model`, `Experiment`, and `FitProblem`. Executes LM, Amoeba, or DREAM. Computes $\chi^2$, reduced $\chi_r^2$, residuals, and extracts 68% credible intervals (`p68_intervals`).
  - `run_batch_stage(...) -> tuple[list[dict], dict[str, dict]]`: Orchestrates batch iteration over file lists, tracks fit successes/failures, passes Stage 1 optimal parameter vectors to Stage 2, and handles output artifact generation per file.

### 3.5 Reporting & Output Generation
- **Location**: `Sasview_Fit+report_General.py` (lines 694–940).
- **Key Functions**:
  - `write_fit_curve(result: dict, output_dir: Path | None) -> Path`: Writes 5-column ASCII tab-separated `.dat` files ($q$, $I_{\text{meas}}$, $\sigma$, $I_{\text{fit}}$, normalized residual).
  - `write_plot(result: dict, output_dir: Path | None) -> Path`: Generates dual-panel PNG plots (top panel: double-logarithmic $I(q)$ vs fit; bottom panel: normalized residuals vs $q$).
  - `write_summary(results: list[dict], output_dir: Path | None, ...) -> Path`: Exports consolidated CSV summaries with parameters, fit metrics, and DREAM credible intervals. Includes fallback logic if the target file is locked.

### 3.6 Automated Test Suite
- **Location**: `tests/` directory (47 automated pytest tests).
- **Files**:
  - `conftest.py`: Fixtures for loading `Sasview_Fit+report_General.py` via `importlib.util` and synthetic SAS data generator (`create_synthetic_sas_file`).
  - `test_helpers.py`: Unit tests for parameter getters, setters, and sample classifier.
  - `test_parameter_rules.py`: Verification of dynamic rules and user overrides.
  - `test_data_loader.py`: Ingestion, truncation, sorting, and error handling tests.
  - `test_reporting.py`: Output file formatting, plot generation, and summary CSV tests.
  - `test_fitting.py`: Integration tests for LM, Amoeba, and DREAM fitting.
  - `test_cli.py`: CLI arguments and end-to-end execution tests.

### 3.7 Subdirectory Shells
The repository contains four directories created to align with ISIS software standards:
- `docs/` (contains only `AGENTS.md`)
- `gui/` (contains only `AGENTS.md`)
- `reduction/` (contains only `AGENTS.md`)
- `scientific/` (contains only `AGENTS.md`)
Currently, no functional code or documentation resides in these directories.

---

## 4. Interfaces and Data Contracts

### 4.1 Internal Data Flow Contract: `fit_one_file` Return Dictionary
The central dictionary passed between fitting, reporting, and batch stages has the following structure:

```python
{
    "filename": str,                 # Source file path
    "sample": str,                   # File stem (sample identifier)
    "status": "SUCCESS" | "FAILED",  # Fit status flag
    "sample_type": str,              # "FCremount" | "FC" | "WQ" | "Sample"
    "n_points": int,                 # Number of valid data points
    "q_min": float,                  # Minimum q included in fit
    "q_max": float,                  # Maximum q included in fit
    "initial_chi_squared": float,    # BUMPS problem.chisq() at initial parameters
    "final_chi_squared": float,      # BUMPS problem.chisq() at converged parameters
    "chi_squared": float,            # Total unnormalized sum(residual**2)
    "reduced_chi_squared": float,    # Reduced chi2 = sum(residual**2) / DOF
    "fit_message": str,              # Optimizer termination message
    "p68_intervals": dict[str, dict],# DREAM posterior stats: {p68_low, p68_high, median, mean, std}
    "q": np.ndarray,                 # 1D array of q values
    "measured": np.ndarray,          # 1D array of measured intensities
    "uncertainty": np.ndarray,       # 1D array of measurement uncertainties
    "fitted": np.ndarray,            # 1D array of model theory intensities
    "residual": np.ndarray,          # Normalized residuals: (measured - fitted) / uncertainty
    "fit_parameters": list[str],     # Names of fitted parameters
    "fixed_parameters": list[str],   # Names of fixed parameters
    "<param_name>": float,           # Current/fitted value for each model parameter
}
```

### 4.2 File Formats & Artifact Schemas
1. **Fit Curve File (`<sample>_fit_curve.dat`)**:
   - Header: 4 lines of `#` metadata.
   - Columns: 5 tab-separated values: `q`, `measured_intensity`, `uncertainty`, `fitted_intensity`, `normalized_residual`.
2. **Summary CSV (`sasmodels_fit_summary.csv`)**:
   - Base Columns: `sample`, `filename`, `status`, `sample_type`, `n_points`, `q_min`, `q_max`, `initial_chi_squared`, `final_chi_squared`, `chi_squared`, `reduced_chi_squared`.
   - Parameter Columns: All fixed parameters, all fitted parameters.
   - Credible Interval Columns (if DREAM run): `<param>_p68_low`, `<param>_p68_high`, `<param>_std`.
   - Final Column: `error`.

---

## 5. Architectural Deficiencies and Structural Debt

1. **Non-Standard Script Naming (`+` in Filename)**:
   The filenames `Sasview_Fit+report_General.py` and `Sasview_Fit+report_EllipsoidRasberrry.py` contain `+`, which is illegal in standard Python module syntax (`import Sasview_Fit+report_General` fails with a `SyntaxError`). This forces both the runner script and `tests/conftest.py` to use `importlib.util.spec_from_file_location`, hindering standard package distribution, typing tools, and linters.
2. **Monolithic Architecture**:
   All concerns (CLI parsing, runtime configuration, model reflection, optimization loops, residual calculation, ASCII/image/CSV I/O) are coupled in a single 1226-line file.
3. **Global State Mutation & Hardcoded Dataset Configurations**:
   Module-level global variables (`DATA_DIR`, `MODEL_NAME`, `INITIAL_VALUES`, etc.) hold hardcoded defaults specific to the `Furnace_Data2026` dataset and `Ellipsoid_Rasberry` model. When `--model` is changed on the CLI, `use_user_overrides = (active_model_name == MODEL_NAME)` disables `INITIAL_VALUES`, creating unintuitive coupling between CLI arguments and global state.
4. **Empty Subdirectories**:
   The `docs/`, `gui/`, `reduction/`, and `scientific/` directories contain only `AGENTS.md` templates and lack modular implementations, creating architectural dissonance between the directory tree and the code reality.

---

## 6. Proposed Target Architecture

To achieve maintainability, extensibility, and compliance with modern Python scientific package standards, the codebase should be refactored into a structured package:

```
sas_batch_fitting/
├── pyproject.toml                     # Modern build and dependency metadata
├── src/
│   └── sas_batch_fitting/
│       ├── __init__.py
│       ├── cli.py                     # Command-line interface entry points
│       ├── config.py                  # Pydantic or dataclass configuration models
│       ├── reduction/                 # Data loading, filtering, and uncertainty handling
│       │   ├── __init__.py
│       │   ├── loader.py
│       │   └── classification.py
│       ├── scientific/                # Model parameter rules and domain logic
│       │   ├── __init__.py
│       │   ├── rules.py
│       │   └── introspection.py
│       ├── engine/                    # Fitting engines (LM, Amoeba, DREAM)
│       │   ├── __init__.py
│       │   ├── fitting.py
│       │   └── patches.py             # Guarded compatibility patches (NumPy 2.x)
│       └── reporting/                 # Report generation (DAT, PNG, CSV)
│           ├── __init__.py
│           ├── curves.py
│           ├── plots.py
│           └── summary.py
└── tests/                             # Comprehensive automated test suite
```
