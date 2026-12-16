# Feature Inventory: SasView Batch Fitting and Reporting Suite

## 1. Inventory Overview

This inventory documents all implemented, partial, defective, unverified, and planned features identified during the read-only audit of the codebase. Each feature is traced to its implementation file and line numbers, accompanied by its test coverage status and risk assessment.

### Classification Categories (per REHABILITATION.md)
- **IMPLEMENTED**: Implementation evidence exists and functions.
- **PARTIAL**: Functionality is present but incomplete or restricted.
- **UNVERIFIED**: Correctness has not been established through independent evidence or tests.
- **DEFECTIVE**: A specific defect or incorrect behavior is confirmed by repository evidence.
- **UNCLEAR**: Intended behavior cannot be established from code or documentation.

---

## 2. Feature Inventory Matrix

| Feature ID | Feature Name | Status | Code Location | Test Coverage | Description & Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FEAT-01** | CLI Argument Parsing | **IMPLEMENTED** | `Sasview_Fit+report_General.py:1008-1052` | `tests/test_cli.py` (8 tests) | Implements argparse with options `--model`, `--method`, `--no-dream`, `--limit`, `--file`, `--samples`, `--data-dir`, `--output-dir`, `--dream-dir`. |
| **FEAT-02** | Model Loading via Sasmodels | **PARTIAL** | `Sasview_Fit+report_General.py:1062-1068` | `tests/test_parameter_rules.py` | Loads built-in and mixture models via `sasmodels.core.load_model`. Default model `Ellipsoid_Rasberry` depends on an uncommitted site-packages file and is not self-contained in the repo. |
| **FEAT-03** | Dynamic Parameter Discovery | **IMPLEMENTED** | `Sasview_Fit+report_General.py:258-265` | `tests/test_parameter_rules.py` | Introspects model kernel `call_parameters` and BUMPS `Model.parameters()` to dynamically build parameter sets without hardcoding. |
| **FEAT-04** | Magnetism Suppression Rule | **IMPLEMENTED** | `Sasview_Fit+report_General.py:267-277` | `tests/test_parameter_rules.py` | Detects `c_param.type == "magnetic"`, `up_*` and `*_M0` parameters, fixing them to default values when `MAGNETISM_OFF = True`. |
| **FEAT-05** | Orientation / 2D View Suppression | **DEFECTIVE** | `Sasview_Fit+report_General.py:279-303` | `tests/test_parameter_rules.py` | Intended to fix 2D orientation angles and their polydispersity when `VIEW_2D_OFF = True`. However, because suffix matching requires leading underscores (e.g. `_theta_pd`), single-component orientation polydispersity (`theta_pd`, `phi_pd`, `psi_pd`) is NOT matched and is incorrectly marked as fittable polydispersity. |
| **FEAT-06** | Polydispersity Bounds & Distribution | **IMPLEMENTED** | `Sasview_Fit+report_General.py:341-350` | `tests/test_parameter_rules.py` | Identifies `_pd` parameters, bounds them in `[0.0, 0.5]`, sets initial guess `0.1`, and configures distribution type to `lognormal`. |
| **FEAT-07** | Radius & Thickness Bounds | **IMPLEMENTED** | `Sasview_Fit+report_General.py:352-362` | `tests/test_parameter_rules.py` | Bounds parameters containing `radius` or `thickness` in `[0.01, 4000.0]`. |
| **FEAT-08** | Scale Factor Selection | **IMPLEMENTED** | `Sasview_Fit+report_General.py:314-325` | `tests/test_parameter_rules.py` | Controls fitting of scale parameters via `FIT_SCALES` (boolean or list of scale names). Unselected scales are fixed to 1.0. |
| **FEAT-09** | Background Bounds & Init | **IMPLEMENTED** | `Sasview_Fit+report_General.py:333-339` | `tests/test_parameter_rules.py` | Identifies `background` or `bkg`, initializes to `1e-5`, and bounds in `[0.0, 10.0]`. |
| **FEAT-10** | Solvent SLD Fixing | **IMPLEMENTED** | `Sasview_Fit+report_General.py:307-312` | `tests/test_parameter_rules.py` | Fixes parameters containing `sld_solvent` or `solvent_sld` to `0.0` (or user override). |
| **FEAT-11** | Power-law Exponent Fixing | **IMPLEMENTED** | `Sasview_Fit+report_General.py:327-331` | `tests/test_parameter_rules.py` | Fixes parameters containing `power` to `4.0` (Porod law default) unless custom bounds are provided. |
| **FEAT-12** | Scattering Length Density (SLD) Rule | **PARTIAL** | `Sasview_Fit+report_General.py:364-373` | `tests/test_parameter_rules.py` | Bounded in `[0.0, 100.0]` unless default is negative (`[-10.0, 100.0]`). Prevents searching negative SLDs for neutron scattering if default happens to be positive. |
| **FEAT-13** | User Overrides & Initial Whitelist | **DEFECTIVE** | `Sasview_Fit+report_General.py:393-440` | `tests/test_parameter_rules.py` | Providing any parameter in `INITIAL_VALUES` implicitly acts as an exclusive whitelist, silently fixing all other fittable parameters not in `INITIAL_VALUES`. Contradicts documented `FIT_PARAMETERS` behavior. |
| **FEAT-14** | Data Ingestion via sasdata | **IMPLEMENTED** | `Sasview_Fit+report_General.py:483-507` | `tests/test_data_loader.py` (6 tests) | Loads 1D ASCII and binary formats using `sasdata.dataloader.loader.Loader`. |
| **FEAT-15** | Q-range Truncation & Sorting | **IMPLEMENTED** | `Sasview_Fit+report_General.py:521-536` | `tests/test_data_loader.py` | Filters data outside $[Q_{\min}, Q_{\max}]$ and sorts points monotonically ascending by $q$. |
| **FEAT-16** | Fallback Uncertainty Computation | **UNVERIFIED** / **DEFECTIVE** | `Sasview_Fit+report_General.py:512-519` | `tests/test_data_loader.py` | Computes $\sigma_i = \sqrt{\max(\|I_i\|, 1.0)}$ for missing or non-positive errors. Physically dubious for absolute cross sections in $\text{cm}^{-1}$. |
| **FEAT-17** | Sample Type Classification | **IMPLEMENTED** | `Sasview_Fit+report_General.py:551-559` | `tests/test_helpers.py` | Classifies samples into `FCremount`, `FC`, `WQ`, or `Sample` using filename string patterns. |
| **FEAT-18** | Stage 1 Point Optimization | **IMPLEMENTED** | `Sasview_Fit+report_General.py:609-618` | `tests/test_fitting.py` | Executes Levenberg-Marquardt (`lm`) or Nelder-Mead (`amoeba`) via BUMPS `fit()`. |
| **FEAT-19** | Residuals & Chi-Squared Metrics | **DEFECTIVE** / **UNCLEAR** | `Sasview_Fit+report_General.py:627-638` | `tests/test_reporting.py`, `tests/test_fitting.py` | Records `initial_chi_squared` and `final_chi_squared` from `problem.chisq()`. In BUMPS, `problem.chisq()` is already reduced $\chi_r^2$. The script also computes `chi_squared = sum(residual**2)` and `reduced_chi_squared = chi_squared / DOF`. Results in metric confusion in CSV outputs. |
| **FEAT-20** | Stage 2 DREAM MCMC Sampling | **IMPLEMENTED** | `Sasview_Fit+report_General.py:640-660, 1145-1175` | `tests/test_fitting.py` | Runs DREAM MCMC sampling initialized with Stage 1 converged parameters. |
| **FEAT-21** | NumPy 2.x DREAM Compatibility Patch | **IMPLEMENTED** | `Sasview_Fit+report_General.py:37-50` | Implicit in test runs | Monkey-patches `dream_state.MCMCDraw.mark_outliers` to prevent indexing errors under NumPy 2.0+. |
| **FEAT-22** | Credible Intervals Extraction | **PARTIAL** | `Sasview_Fit+report_General.py:640-660` | `tests/test_reporting.py` | Extracts 68% credible intervals, median, mean, and std. Silently swallows exceptions if calculation fails (`except Exception: pass`). |
| **FEAT-23** | 5-Column DAT Fit Curve Export | **IMPLEMENTED** | `Sasview_Fit+report_General.py:694-722` | `tests/test_reporting.py` | Exports tab-separated $q$, $I_{\text{meas}}$, $\sigma$, $I_{\text{fit}}$, normalized residual. Omits instrumental resolution $dq$. |
| **FEAT-24** | Diagnostic PNG Plot Generation | **IMPLEMENTED** | `Sasview_Fit+report_General.py:725-783` | `tests/test_reporting.py` | Generates 2-panel PNG: log-log $I(q)$ vs fit on top, normalized residuals on bottom. |
| **FEAT-25** | Summary CSV Export & Lock Fallback | **IMPLEMENTED** | `Sasview_Fit+report_General.py:786-887` | `tests/test_reporting.py` | Exports consolidated CSV of all results. Falls back to `sasmodels_fit_summary_fallback.csv` on `PermissionError`. Contains substring matching hazard for parameter stats. |
| **FEAT-26** | Two-Stage Batch Runner | **IMPLEMENTED** | `Sasview_Fit+report_General.py:946-1002` | `tests/test_cli.py` | Orchestrates batch execution across file lists, handles per-file failure isolation, skips files when Stage 1 fails. |
| **FEAT-27** | Ellipsoid_Rasberry Runner Wrapper | **PARTIAL** | `Sasview_Fit+report_EllipsoidRasberrry.py:1-30` | `tests/test_cli.py` | Convenience script wrapper. Filename contains typo (`Rasberrry` with 3 r's) and `+` symbol requiring `importlib.util`. |

---

## 3. Analysis of Critical Deficiencies in Features

### 3.1 Orientation Polydispersity Defect (FEAT-05)
- **Observed Behavior**: For single unoriented models like `cylinder`, parameters `theta_pd` and `phi_pd` are classified as fittable polydispersities with lognormal distributions.
- **Root Cause**: Lines 285–298 only match names ending with `_theta_pd` (with an underscore). For `cylinder`, the parameter is named `theta_pd` (no prefix or underscore), bypassing the orientation rule and falling into the general `_pd` polydispersity rule.
- **Impact**: Optimization fits non-physical orientation polydispersity on 1D isotropic scattering curves, wasting degrees of freedom and slowing convergence.

### 3.2 INITIAL_VALUES Whitelist Side Effect (FEAT-13)
- **Observed Behavior**: Specifying even a single parameter in `INITIAL_VALUES` (e.g. `{"radius": 50.0}`) causes all other parameters of the model (e.g. `background`, `sld`, `radius_pd`) to be converted into fixed parameters.
- **Root Cause**: Line 427 sets `target_fit = set(matched_user_init)` whenever `matched_user_init` is non-empty, overriding general parameter discovery.
- **Impact**: Contradicts documentation where `FIT_PARAMETERS` is defined as the whitelist mechanism. Users cannot adjust starting guesses without manually specifying all parameters they wish to fit.

### 3.3 Ambiguous Chi-Squared Reporting (FEAT-19)
- **Observed Behavior**: In `sasmodels_fit_summary.csv`, `initial_chi_squared` and `final_chi_squared` represent reduced $\chi_r^2$ from BUMPS, whereas `chi_squared` represents the total sum of squared residuals, and `reduced_chi_squared` is computed manually.
- **Root Cause**: Lack of distinction between BUMPS normalized objective and total sum of squared errors.
- **Impact**: Confusion among scientific users reviewing fit metrics.
