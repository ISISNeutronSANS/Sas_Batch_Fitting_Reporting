# Rehabilitation Roadmap: SasView Batch Fitting and Reporting Suite

## 1. Architectural Strategy: Component Decisions

Based on the Phase 1 audit findings, the components of the repository are categorized as follows:

| Component | Audit Decision | Rationale |
| :--- | :--- | :--- |
| **`Sasview_Fit+report_General.py`** | **REPLACE** | Replace monolithic script containing `+` operator with a modular package `sas_batch_fitting` under `src/` conforming to PEP 517/518. |
| **`Sasview_Fit+report_EllipsoidRasberrry.py`** | **REFACTOR** | Provide backward-compatible CLI command/wrapper `sas-fit-ellipsoid` while fixing filename typos and dynamic import hacks. |
| **`setup_model_parameters`** | **REFACTOR / FIX** | Fix orientation polydispersity defect (DEBT-03) and decouple initial value starting points from parameter whitelist filtering (DEBT-04). |
| **`load_sasdata`** | **REFACTOR** | Retain `sasdata` loading while replacing naive count-based uncertainty fallback with physically sound relative error handling (DEBT-06). Preserves resolution smearing ($dq$). |
| **`fit_one_file` & `run_batch_stage`** | **REFACTOR** | Retain BUMPS integration; clean up metric confusion (DEBT-05), robustify DREAM MCMC diagnostics (DEBT-10), and isolate compatibility patches. |
| **`write_fit_curve`, `write_plot`, `write_summary`** | **REFACTOR** | Standardize chi-squared column headers, include instrumental resolution $dq$, and eliminate substring collision risks during parameter matching (DEBT-09). |
| **Empty subdirectories (`reduction`, `scientific`, etc.)** | **REPLACE** | Transform empty folders into properly structured, tested Python modules within the new package. |
| **Existing Test Suite (`tests/`)** | **RETAIN & EXPAND** | All 47 existing tests pass and provide a strong regression baseline. Expand with analytical benchmarks and defect regression tests. |

---

## 2. Prioritized Rehabilitation Roadmap

The roadmap is organized into five sequential phases to ensure safe, test-driven rehabilitation without regressions.

```
+---------------------------------------------------------------------------------+
| Phase A: Foundation & Clean Package Architecture (Tasks 1, 2)                   |
| -> Eliminate '+' in filenames, create pyproject.toml, establish modular package |
+---------------------------------------------------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
| Phase B: Correctness & Scientific Rigor (Tasks 3, 4, 5)                         |
| -> Fix orientation polydispersity, fix whitelist side-effect, fix metrics       |
+---------------------------------------------------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
| Phase C: Reproducibility & Uncertainty Handling (Tasks 6, 7)                    |
| -> Bundle Ellipsoid_Rasberry, physical uncertainty fallback, export dq          |
+---------------------------------------------------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
| Phase D: Configuration Decoupling & Benchmarks (Task 8)                         |
| -> Schema-validated config (Pydantic/dataclass), analytical benchmark suite     |
+---------------------------------------------------------------------------------+
                                         |
                                         v
+---------------------------------------------------------------------------------+
| Phase E: CI/CD, Documentation & Packaging (Task 9)                              |
| -> GitHub Actions CI workflow, automated tests on PR, user documentation        |
+---------------------------------------------------------------------------------+
```

---

## 3. Independently Implementable Task Specifications

### Task 1: Package Foundation and Non-Breaking Module Renaming
- **Objective**: Establish modern package structure under `src/sas_batch_fitting`, add `pyproject.toml`, and replace the `+` file naming with standard Python module identifiers while providing backward-compatible wrapper scripts.
- **Affected Components**:
  - `Sasview_Fit+report_General.py` -> migrated into `src/sas_batch_fitting/`
  - `Sasview_Fit+report_EllipsoidRasberrry.py` -> backward-compatible shim
  - `tests/conftest.py` -> direct module import replacing `importlib.util`
- **Dependencies & Prerequisites**: None.
- **Acceptance Criteria**:
  - `pip install -e .` succeeds in the active environment.
  - `import sas_batch_fitting` works directly in Python.
  - Running original scripts produces identical outputs without deprecation warnings.
  - All 47 existing tests continue to pass.
- **Verification Strategy**: Execute `pytest tests/`. Run existing end-to-end CLI tests.
- **Estimated Complexity**: Medium.
- **Risk Reduction**: Eliminates DEBT-01, DEBT-02, DEBT-11, DEBT-13.

---

### Task 2: Correct Orientation Polydispersity Classification Bug
- **Objective**: Ensure orientation angle polydispersity (`theta_pd`, `phi_pd`, `psi_pd`) is correctly recognized and suppressed on unoriented 1D SAS models (such as `cylinder`).
- **Affected Components**: `setup_model_parameters` (`src/sas_batch_fitting/scientific/rules.py`).
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Parameters matching `theta_pd`, `phi_pd`, `psi_pd` (with or without prefix) are fixed when `VIEW_2D_OFF = True`.
  - Non-orientation polydispersities (e.g. `radius_pd`, `length_pd`) remain correctly fittable.
  - Regression test with `cylinder` model verifies that `theta_pd` and `phi_pd` are present in `fixed_values` and absent from `fit_initial`.
- **Verification Strategy**: New unit test `test_cylinder_orientation_pd_fixed` in `test_parameter_rules.py`.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-03; restores scientific validity for unoriented anisotropic shapes in 1D.

---

### Task 3: Decouple Starting Guesses from Parameter Whitelisting
- **Objective**: Ensure that providing starting parameter guesses in `initial_values_user` does NOT accidentally convert unmentioned parameters into fixed parameters. Restrict parameter filtering strictly to `fit_params_user`.
- **Affected Components**: `setup_model_parameters` (`src/sas_batch_fitting/scientific/rules.py`).
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Passing `initial_values_user={"radius": 60.0}` sets the initial guess of `radius` to 60.0 while preserving `background`, `sld`, and `radius_pd` as fittable.
  - Explicit whitelisting only occurs when `fit_params_user` is provided.
- **Verification Strategy**: Unit tests verifying that single-parameter starting values preserve general rule classifications.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-04; aligns code with user expectations and documentation.

---

### Task 4: Standardize Chi-Squared Metrics and Reporting Nomenclature
- **Objective**: Resolve metric confusion between BUMPS reduced chi-squared and total sum of squared residuals. Clearly label all output columns and result dictionary keys.
- **Affected Components**:
  - `fit_one_file`
  - `write_summary`
  - `write_plot`
  - Reporting tests
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Dictionary and CSV columns explicitly separate total $\chi^2$ from reduced $\chi_r^2$:
    - `initial_reduced_chi_squared` ($\text{prob.chisq()}$ at start)
    - `final_reduced_chi_squared` ($\text{prob.chisq()}$ at convergence)
    - `initial_chi_squared` (unnormalized $\chi^2$)
    - `final_chi_squared` (unnormalized $\chi^2$)
    - `degrees_of_freedom` ($\nu$)
  - Backward-compatible column aliases maintained for existing consumers.
- **Verification Strategy**: Unit test asserting $\chi^2 = \nu \cdot \chi_r^2$ to floating-point precision on synthetic fit.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-05.

---

### Task 5: Eliminate Substring Collisions & Improve DREAM Diagnostics
- **Objective**: Replace fragile substring matching in DREAM credible interval export with strict dictionary lookup. Log informative warnings when DREAM state extraction fails rather than silently swallowing exceptions.
- **Affected Components**: `fit_one_file`, `write_summary` (`src/sas_batch_fitting/reporting/summary.py`).
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Parameter credible intervals match strictly on normalized parameter names without substring fallback.
  - If DREAM state extraction raises an exception, a descriptive warning is logged with error details.
- **Verification Strategy**: Unit tests with collision-prone names (`radius` vs `radius_pd`) verifying distinct statistics in CSV rows.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-09, DEBT-10.

---

### Task 6: Bundle Self-Contained Model Definitions (`Ellipsoid_Rasberry`)
- **Objective**: Ensure the repository can run out of the box on any fresh installation without requiring manual injection of `Ellipsoid_Rasberry.py` into Python site-packages.
- **Affected Components**:
  - Model loader / registry module (`src/sas_batch_fitting/scientific/models.py`)
  - CLI runner defaults
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Running `--model Ellipsoid_Rasberry` automatically maps to the built-in mixture `'ellipsoid+raspberry+power_law'` or loads the bundled custom model from the repository.
  - Clean virtual environment without user site-packages runs default model successfully.
- **Verification Strategy**: End-to-end integration test executed with isolated `PYTHONPATH` and clean environment.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-07.

---

### Task 7: Physical Uncertainty Fallback and Instrumental Resolution Handling
- **Objective**: Replace naive Poisson count fallback with physically justified relative error floors. Export instrumental resolution $dq$ in fit curves and render error bars on diagnostic plots.
- **Affected Components**:
  - `load_sasdata` (`src/sas_batch_fitting/reduction/loader.py`)
  - `write_fit_curve`, `write_plot` (`src/sas_batch_fitting/reporting/`)
- **Dependencies & Prerequisites**: Task 1.
- **Acceptance Criteria**:
  - Fallback uncertainty supports user-configurable relative error floor (default 5%) with warning log.
  - `_fit_curve.dat` includes a 6th column for $dq$ when available in experimental data.
  - Dual-panel plot includes horizontal resolution bars when $dq$ is non-zero.
- **Verification Strategy**: Load synthetic file with and without $dq$; verify output file columns and values.
- **Estimated Complexity**: Medium.
- **Risk Reduction**: Eliminates DEBT-06, DEBT-08.

---

### Task 8: Configuration Decoupling & Independent Scientific Verification Suite
- **Objective**: Decouple runtime settings into structured configuration objects (Dataclasses or Pydantic) to eliminate global state mutation. Establish analytical benchmark suite verifying form-factor recovery against known physical invariants.
- **Affected Components**:
  - `config.py`
  - `tests/test_benchmarks.py`
- **Dependencies & Prerequisites**: Tasks 1–7.
- **Acceptance Criteria**:
  - Multiple batch runs can be invoked concurrently or sequentially with different configurations without cross-job contamination.
  - Synthetic sphere benchmark recovers radius $R=50.0\text{ \AA}$ within $0.1\%$ under noise-free conditions and within $68\%$ credible intervals under $5\%$ noise.
  - Asymptotic limits ($q \to 0$ Guinier, $q \to \infty$ Porod) pass invariant checks.
- **Verification Strategy**: Run `pytest tests/test_benchmarks.py`.
- **Estimated Complexity**: Medium.
- **Risk Reduction**: Eliminates DEBT-12; provides empirical proof of scientific validity.

---

### Task 9: Continuous Integration & Automated Testing Pipeline
- **Objective**: Implement automated CI workflows (`.github/workflows/ci.yml`) executing tests across supported Python versions on Windows and Linux runners.
- **Affected Components**: `.github/workflows/ci.yml`, `pytest.ini`.
- **Dependencies & Prerequisites**: Tasks 1–8.
- **Acceptance Criteria**:
  - CI workflow triggers on push and pull requests.
  - Runs full pytest suite, linting, and formatting checks.
- **Verification Strategy**: Trigger CI run or validate with local test runner.
- **Estimated Complexity**: Low.
- **Risk Reduction**: Eliminates DEBT-13; ensures long-term sustainability.

---

## 4. Resolved Stakeholder Decisions (Authoritative Guidance)

The questions raised during the Phase 1 audit have been authoritatively resolved by project stakeholders:

1. **Model Scope & Dimensionality**:
   - The program strictly targets **1D, non-oriented, non-magnetic scattering models**.
   - All 2D orientation angles (`theta`, `phi`, `psi`) and orientation polydispersity parameters (`theta_pd`, `phi_pd`, `psi_pd`) are explicitly suppressed and held fixed to defaults (never fitted).
2. **Model Availability & Default Model**:
   - Models must map to built-in models (or standard mixture expressions) available in `sasview` / `sasmodels`.
   - No separate `models/` folder is required.
   - If a requested model cannot be loaded by `sasmodels`, a clear, informative error is raised immediately.
   - The default model for tests and generic runs is changed to `"sphere"`.
3. **Fallback Uncertainty Policy**:
   - An explicit CLI flag (`--allow-fallback-uncertainty`) is **required** to proceed when uncertainties are absent or non-positive.
   - If uncertainties are missing or non-positive and the flag is not set, data loading raises a clear `ValueError` to prevent unscientific fits.
   - When enabled via the flag, the fallback uncertainty is computed as $\sigma_i = \sqrt{|I_i|}$ (with a minimal numerical floor).
4. **Instrumental Smearing Activation**:
   - Instrumental resolution smearing ($dq$) is **always automatically applied** whenever $dx$ resolution columns are present in the data files.
5. **Reporting Metrics & Nomenclature**:
   - No downstream tools depend on the legacy ambiguous column names.
   - Only `initial_reduced_chi_squared` and `reduced_chi_squared` are reported. Redundant, confusing unnormalized chi-squared columns are removed.
