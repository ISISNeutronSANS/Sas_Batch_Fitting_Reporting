# SasView Batch Fitting and Reporting Suite

A generalized, automated batch-fitting framework for 1D Small-Angle Scattering (SAS) data using [SasView / sasmodels](https://www.sasview.org/) and [BUMPS](https://bumps.readthedocs.io/).

The framework dynamically discovers, classifies, and fits parameters for **any** SasView model (built-in, custom, or mixture expressions) without requiring hardcoded script modifications. It executes a two-stage fitting process combining local/simplex optimization with Bayesian Markov Chain Monte Carlo (MCMC) sampling.

---

## Table of Contents

1. [Overview & Architecture](#overview--architecture)
2. [Scripts in this Repository](#scripts-in-this-repository)
3. [Environment & Installation](#environment--installation)
4. [Dynamic Parameter Introspection & Rules Engine](#dynamic-parameter-introspection--rules-engine)
5. [User Configuration & Overrides](#user-configuration--overrides)
6. [Two-Stage Fitting Workflow](#two-stage-fitting-workflow)
7. [Data Ingestion & Preprocessing](#data-ingestion--preprocessing)
8. [Command-Line Interface (CLI) Usage](#command-line-interface-cli-usage)
9. [Generated Output Artifacts](#generated-output-artifacts)
10. [Automated Test Suite](#automated-test-suite)
11. [Verification & Benchmarks](#verification--benchmarks)

---

## Overview & Architecture

Fitting experimental SAS curves across multiple sample conditions typically requires repetitive script editing when models or parameter constraints change. This repository provides an automated pipeline that:

- **Dynamically discovers parameters** from any sasmodels kernel.
- **Applies domain-specific physical rules** (e.g. bounding radii and polydispersities, disabling unmeasured orientation/magnetism).
- **Supports user overrides** for starting guesses, parameter bounds, and fixed values.
- **Executes Stage 1 Optimization**: Rapid convergence via Levenberg-Marquardt (`lm`) or Nelder-Mead (`amoeba`).
- **Executes Stage 2 DREAM MCMC**: Comprehensive parameter uncertainty estimation and 68% credible intervals ($1\sigma$).
- **Generates publication-quality reports**: Tab-separated curve files, dual-panel log-log diagnostic plots with normalized residuals, and comprehensive CSV summaries.

---

## Scripts in this Repository

| File | Purpose |
| :--- | :--- |
| `Sasview_Fit+report_General.py` | **Core generalized batch fitting engine**. Introspects any model, applies rules, performs two-stage fitting, and generates reports. |
| `Sasview_Fit+report_EllipsoidRasberrry.py` | **Convenience runner**. Pre-configured wrapper targeting the `Ellipsoid_Rasberry` model, passing any additional CLI arguments to the general engine. |
| `pytest.ini` | Pytest configuration file with warning filters and test discovery rules. |
| `tests/` | Modular automated test suite containing 45 unit and integration tests. |

---

## Environment & Installation

The framework requires Python 3.10+ with `sasmodels`, `bumps`, `sasdata`, `numpy`, and `matplotlib`.

Activate your environment and install the package in editable mode:

```bash
conda activate sasview_env
pip install -e .
```

Verify that the core libraries and package entry point are available:

```bash
sas-batch-fit --help
python -c "import sas_batch_fitting; print('Ready:', sas_batch_fitting.__version__)"
```

---

## Dynamic Parameter Introspection & Rules Engine

The script uses `setup_model_parameters()` to dynamically inspect the model kernel (`kernel.info.parameters`) and the BUMPS model instance (`Model(kernel)`). Parameters are automatically categorized according to physical rules:

| Category | Detection Criteria | Applied Default Rule |
| :--- | :--- | :--- |
| **Polydispersity** | Parameter ends with `_pd` (e.g., `radius_pd`) | Initialized to `0.1`, bounded in `[0.0, 0.5]`. Corresponding distribution type is configured to `lognormal`. |
| **Calculation Params** | Ends with `_pd_n`, `_pd_nsigma` | Fixed to default model values (e.g., $N=35, n_\sigma=3$). |
| **Radius & Thickness** | Name contains `radius` or `thickness` | Parameter bounded in `[0.01, 4000.0]`. |
| **Scale Factors** | `scale` or ends with `_scale` | Fixed to `1.0` by default. Fitting is controlled via `FIT_SCALES`. |
| **Background** | Name is `background` or `bkg` | Initialized to `1e-5`, bounded in `[0.0, 10.0]`. |
| **Solvent SLD** | Contains `sld_solvent` or `solvent_sld` | Fixed to `0.0` by default. |
| **Power-law Exponents**| Name contains `power` | Fixed to `4.0` (Porod law default) unless overridden with user bounds. |
| **Magnetism** | Magnetic SLD/up-polarization params | Fixed to defaults when `MAGNETISM_OFF = True`. |
| **2D Orientation** | `_theta`, `_phi`, `_psi` angles & pd | Fixed to defaults when `VIEW_2D_OFF = True`. |
| **SLD (Scattering)** | Name contains `sld` (non-solvent) | Bounded in `[0.0, 100.0]` (or `[-10.0, 100.0]` if negative). |

---

## User Configuration & Overrides

Global dictionaries at the top of `Sasview_Fit+report_General.py` allow full customization without altering the fitting engine:

```python
# 1. Select scale parameters to fit:
#    False: Fix all scales to 1.0 (or user initial value)
#    True:  Fit all scale parameters
#    List:  Fit only selected scale parameters
FIT_SCALES: bool | list[str] = ["C_scale"]

# 2. Overwrite initial values for specific parameters:
INITIAL_VALUES: dict[str, float] = {
    "A_radius_polar": 400.0,
    "A_radius_equatorial": 200.0,
    "A_sld": 0.7,
    "B_radius_lg": 70.0,
    "B_radius_sm": 35.0,
    "C_scale": 1.0e-9,
}

# 3. Overwrite bounds for specific parameters:
PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "C_scale": (0.0, 1.0),
    "A_radius_polar": (50.0, 1000.0),
}

# 4. Explicitly fix specific parameters:
FIXED_PARAMETERS: dict[str, float] = {
    "A_sld": 0.7,
}

# 5. Optional explicit whitelist of parameters to fit:
#    If set, only these parameters are fitted; all others are held fixed.
FIT_PARAMETERS: list[str] | None = None
```

---

## Two-Stage Fitting Workflow

### Stage 1: Point Optimization (LM or Amoeba)
- **Levenberg-Marquardt (`lm`)**: Fast gradient-based non-linear least squares, ideal for smooth, well-conditioned models.
- **Nelder-Mead (`amoeba`)**: Robust simplex search, ideal when derivatives are discontinuous or numerical noise is present.
- Convergence evaluates reduced $\chi^2$:
  $$\chi_r^2 = \frac{1}{N - M} \sum_{i=1}^{N} \left(\frac{I_i - I_{\text{calc}}(q_i)}{\sigma_i}\right)^2$$
  where $N$ is the number of data points and $M$ is the number of fitted parameters.

### Stage 2: DREAM MCMC Uncertainty Quantification
- **DREAM** sampling explores the full posterior probability distribution.
- Starting state is initialized from the optimal parameter values converged in Stage 1.
- Computes **68% Bayesian credible intervals** ($p_{68}^{\text{low}}, p_{68}^{\text{high}}$), posterior mean, median, and standard deviation for each fitted parameter.
- Includes automated NumPy 2.0+ array compatibility handling for Markov chain outlier detection.

---

## Data Ingestion & Preprocessing

- **File Formats**: Supports `.dat`, `.txt`, `.csv`, `.abs`, `.xml`, `.h5`, `.hdf5` using `sasdata.dataloader.Loader`.
- **$Q$-Range Truncation**: Automatically filters points outside $[Q_{\min}, Q_{\max}]$ (defaults: $0.0045 \le q \le 0.295\text{ \AA}^{-1}$).
- **Monotonic Sorting**: Data points are sorted in ascending order of scattering vector magnitude $q$.
- **Robust Uncertainty Fallback**: If experimental uncertainties $\sigma_i$ are missing, zero, or negative (e.g. 2-column ASCII data), the pipeline computes Poissonian fallback uncertainties:
  $$\sigma_i = \sqrt{\max(|I_i|, 1.0)}$$
- **Sample Classification**: Automatically classifies sample types based on file naming patterns:
  - `FCREMOUNT` / `FC REMOUNT` $\rightarrow$ `FCremount`
  - `FC` $\rightarrow$ `FC`
  - `WQ` $\rightarrow$ `WQ`
  - Default $\rightarrow$ `Sample`

---

## Command-Line Interface (CLI) Usage

### Standard CLI Command (`sas-batch-fit` or `Sasview_Fit+report_General.py`)

```bash
# Run batch fit with default model (sphere) and two-stage fitting
sas-batch-fit --data-dir path/to/data

# Fit using built-in 'cylinder' model with Levenberg-Marquardt optimizer
sas-batch-fit --model cylinder --method lm --data-dir path/to/data

# Run Stage 1 optimization only (skip DREAM MCMC)
sas-batch-fit --model sphere --no-dream --data-dir path/to/data

# Allow sqrt(I) fallback uncertainty for data without error columns
sas-batch-fit --model sphere --allow-fallback-uncertainty --data-dir path/to/data

# Fit only a specific file from the data directory
sas-batch-fit --file "sample_01.dat" --data-dir path/to/data

# Test run with a limit on the number of files
sas-batch-fit --limit 2 --data-dir path/to/data

# Adjust DREAM MCMC sample size
sas-batch-fit --samples 10000 --data-dir path/to/data
```

### CLI Arguments Summary

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` | `str` | `sphere` | Model name (built-in model or standard mixture expression). |
| `--method` | `str` | `lm` | Stage 1 optimizer: `lm` (Levenberg-Marquardt) or `amoeba` (Nelder-Mead). |
| `--no-dream` | flag | `False` | Disables Stage 2 DREAM MCMC sampling. |
| `--limit` | `int` | `None` | Restricts batch processing to the first $N$ matching files. |
| `--file` | `str` | `None` | Targets an individual file by filename or path. |
| `--samples` | `int` | `50000` | Total samples for Stage 2 DREAM MCMC. |
| `--data-dir` | `Path` | `./Furnace_Data2026` | Custom input directory for SAS data files. |
| `--output-dir` | `Path` | `./reports/Sasview` | Custom directory for Stage 1 fit curves, plots, and summary CSV. |
| `--dream-dir` | `Path` | `./reports/Sasview_Dream` | Custom directory for Stage 2 DREAM MCMC output. |
| `--allow-fallback-uncertainty` | flag | `False` | Permits $\sqrt{\|I\|}$ fallback uncertainty when error columns are missing/invalid. |
| `--fit-scales` | flag | `False` | Enables fitting of scale factors. |
| `-h`, `--help`| flag | - | Display full CLI help options. |

### Specialized Runner (`Sasview_Fit+report_EllipsoidRasberrry.py`)

```bash
python "Sasview_Fit+report_EllipsoidRasberrry.py" --limit 1 --no-dream
```

---

## Generated Output Artifacts

Outputs are organized in the configured report directories (`reports/Sasview/` for Stage 1, `reports/Sasview_Dream/` for Stage 2):

1. **Curve Data Files (`<sample>_fit_curve.dat`)**:
   Tab-delimited 5- or 6-column ASCII file:
   ```
   # Columns: q  measured_intensity  uncertainty  fitted_intensity  normalized_residual  dq
   0.00512  124.510  2.410  122.980  0.63485  0.00045
   ...
   ```

2. **Diagnostic Log-Log Plots (`<sample>_fit.png`)**:
   - **Top panel**: Measured data points with error bars (and resolution error bars if $dq$ is present) versus theoretical fitted curve on a double-logarithmic scale.
   - **Bottom panel**: Normalized residuals $(I_{\text{meas}} - I_{\text{calc}}) / \sigma$ as a function of $q$.
   - Title includes the sample name, sample type, active model, and final reduced $\chi_r^2$.

3. **Batch Summary CSV (`sasmodels_fit_summary.csv`)**:
   Includes:
   - Sample identifier, file path, sample type, status (`SUCCESS` or `FAILED`).
   - $Q$-range $[q_{\min}, q_{\max}]$ and number of data points.
   - Initial and final reduced chi-squared (`initial_reduced_chi_squared`, `reduced_chi_squared`).
   - All fixed and fitted model parameter values.
   - For DREAM runs: 68% credible intervals (`<param>_p68_low`, `<param>_p68_high`, `<param>_std`).
   - Error messages if individual fits failed.
   - **Fallback mechanism**: If the file is open or locked by another application (e.g. Microsoft Excel), the summary is automatically saved to `sasmodels_fit_summary_fallback.csv`.

---

## Automated Test Suite

A modular test suite built with `pytest` verifies all components of the pipeline across 59 automated tests:

```bash
conda activate sasview_env
pytest
```

### Test Coverage Overview

- `tests/test_helpers.py` (13 tests): Parameter getters/setters, bounds assignment, name normalization, sample classification.
- `tests/test_parameter_rules.py` (13 tests): Dynamic parameter classification, rules for polydispersity, scale factors, background, SLD, power, orientation angle suppression, and user overrides decoupling.
- `tests/test_data_loader.py` (8 tests): Ingestion of 1D SAS files, $Q$-filtering, sorting, 2-column fallback uncertainty handling, instrumental resolution smearing ($dq$), error conditions.
- `tests/test_reporting.py` (8 tests): Curve export formatting (with $dq$), PNG plot generation, CSV summary writing, DREAM CI integration, permission error fallbacks, strict parameter lookup.
- `tests/test_fitting.py` (4 tests): Full numerical fits with synthetic data using LM, Amoeba, and DREAM MCMC.
- `tests/test_cli.py` (10 tests): Command-line interface argument parsing, custom directory handling, batch stage execution, batch limit/file filtering, package entry point, and fallback uncertainty flags.
- `tests/test_benchmarks.py` (3 tests): Analytical Rayleigh sphere form factor validation, Guinier low-$q$ invariant verification, and exact parameter recovery under numerical optimization.

---

## Verification & Benchmarks

- **Ellipsoid_Rasberry on Furnace Dataset**:
  Converged with LM optimizer to reduced $\chi_r^2 \approx 2.04$, successfully discovering and optimizing core polar/equatorial radii, raspberry particle dimensions, and background while holding orientation, magnetism, and solvent SLDs fixed.
- **Sphere & Cylinder Validation**:
  Verified dynamic parameter introspection and fitting across standard single-component models without requiring any manual parameter mapping.
