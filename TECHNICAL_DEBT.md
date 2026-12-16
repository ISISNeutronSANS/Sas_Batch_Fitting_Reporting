# Technical Debt and Risk Register: SasView Batch Fitting and Reporting Suite

## 1. Overview and Assessment Methodology

This register documents all technical debt, code defects, architectural deficiencies, and reproducibility risks identified during the read-only audit.

Each item is classified according to:
- **Classification**:
  - **FACT**: Empirically verified with direct code evidence.
  - **INFERENCE**: Logically derived from code and runtime behavior.
  - **HYPOTHESIS**: Probable risk requiring further empirical validation.
  - **UNKNOWN**: Uncertainty requiring human/domain input.
- **Severity**: `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`.
- **Confidence**: `HIGH`, `MEDIUM`, `LOW`.

---

## 2. Technical Debt Findings

### DEBT-01: Non-Standard Module Naming with `+` Character
- **Description**: The script files `Sasview_Fit+report_General.py` and `Sasview_Fit+report_EllipsoidRasberrry.py` contain the `+` character. In Python syntax, `+` is an operator, preventing standard `import` statements.
- **Evidence**: `tests/conftest.py:16-21` and `Sasview_Fit+report_EllipsoidRasberrry.py:17-23` must use `importlib.util.spec_from_file_location` workarounds.
- **Classification**: FACT.
- **Severity**: HIGH.
- **Confidence**: HIGH.
- **Recommended Action**: Rename scripts to valid Python identifiers (e.g. `sasview_fit_general.py`) and encapsulate functionality into a proper `sas_batch_fitting` package under `src/`.
- **Required Verification**: Standard Python imports succeed without `importlib.util`. All tests pass.

---

### DEBT-02: Monolithic Script Architecture
- **Description**: A single 1226-line file combines CLI argument parsing, runtime configuration, dynamic reflection, data loading, optimization algorithms, plot rendering, and CSV export.
- **Evidence**: `Sasview_Fit+report_General.py` (lines 1–1226).
- **Classification**: FACT.
- **Severity**: HIGH.
- **Confidence**: HIGH.
- **Recommended Action**: Decouple into modular components: `cli.py`, `config.py`, `reduction/loader.py`, `scientific/rules.py`, `engine/fitting.py`, and `reporting/export.py`.
- **Required Verification**: Modular unit tests with isolated mock boundaries.

---

### DEBT-03: Orientation Polydispersity Classification Bug
- **Description**: In 1D isotropic SAS, 2D orientation angles and their polydispersities should be fixed. While `theta` and `phi` are fixed, `theta_pd` and `phi_pd` on non-prefixed models (e.g. `cylinder`) fail the regex `_theta_pd` because they lack a leading underscore. Consequently, they are classified as fittable polydispersities with lognormal distributions.
- **Evidence**: `Sasview_Fit+report_General.py:285-298`. Verified empirically with `cylinder` model: `theta_pd` and `phi_pd` appear in `fit_initial`.
- **Classification**: FACT.
- **Severity**: HIGH.
- **Confidence**: HIGH.
- **Recommended Action**: Update regex / prefix checking to match `name.endswith(...)` without mandatory leading underscore, or check `c_param.type == "orientation"` across all orientation parameters and their derivatives.
- **Required Verification**: Add unit tests for `cylinder` verifying `theta_pd` and `phi_pd` are fixed.

---

### DEBT-04: User `INITIAL_VALUES` Overrides Act as Silent Parameter Whitelist
- **Description**: If a user supplies any parameter in `INITIAL_VALUES` (e.g. `{"radius": 50.0}`), line 427 sets `target_fit = set(matched_user_init)`. This silently strips all other fittable parameters (e.g. `background`, `sld`, `radius_pd`) from `fit_initial` and freezes them, even though `FIT_PARAMETERS` is documented as the sole whitelist mechanism.
- **Evidence**: `Sasview_Fit+report_General.py:426-440`. Verified empirically: passing `{"radius": 60.0}` fixes `background`, `sld`, and `radius_pd`.
- **Classification**: FACT.
- **Severity**: HIGH.
- **Confidence**: HIGH.
- **Recommended Action**: Decouple initial guess overrides from parameter fitting selection. Parameter selection must only be filtered if `fit_params_user` is explicitly provided.
- **Required Verification**: Supplying `initial_values_user={"radius": 50.0}` keeps `background` and other valid parameters fittable.

---

### DEBT-05: Ambiguous Chi-Squared Nomenclature in Reporting
- **Description**: In BUMPS, `problem.chisq()` returns reduced $\chi_r^2$. The script stores `problem.chisq()` in `initial_chi_squared` and `final_chi_squared`, while also computing `chi_squared = sum(res**2)` and `reduced_chi_squared = chi_squared / dof`. As a result, `final_chi_squared` and `reduced_chi_squared` have duplicate values, while `initial_chi_squared` is normalized and `chi_squared` is unnormalized.
- **Evidence**: `Sasview_Fit+report_General.py:608, 617, 636-638, 796-807`. Verified empirically.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Standardize column nomenclature: `initial_reduced_chisq`, `final_reduced_chisq`, `initial_total_chisq`, `final_total_chisq`, `dof`.
- **Required Verification**: Validate CSV headers and numeric values against direct residual calculations.

---

### DEBT-06: Scientifically Questionable Fallback Uncertainty
- **Description**: When uncertainties $\sigma_i$ are missing or non-positive, the script computes $\sigma_i = \sqrt{\max(|I_i|, 1.0)}$. This Poissonian assumption is valid only for unnormalized detector counts and breaks down for reduced data in $\text{cm}^{-1}$.
- **Evidence**: `Sasview_Fit+report_General.py:512-519`.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Support relative uncertainty fallback (e.g. 5% relative error floor) and log explicit warnings when fallback uncertainty is applied.
- **Required Verification**: Test two-column data ingestion with configurable relative error.

---

### DEBT-07: External Site-Packages Dependency for `Ellipsoid_Rasberry`
- **Description**: The default model `Ellipsoid_Rasberry` exists only in the local machine's `site-packages\sasmodels\models\Ellipsoid_Rasberry.py` and is neither in the git repository nor upstream `sasmodels`.
- **Evidence**: Local filesystem inspection. In clean environments, `load_model("Ellipsoid_Rasberry")` fails.
- **Classification**: FACT.
- **Severity**: HIGH.
- **Confidence**: HIGH.
- **Recommended Action**: Use the standard built-in mixture string `'ellipsoid+raspberry+power_law'` or track custom model definitions inside the repository.
- **Required Verification**: Verify model loading on a clean environment without user site-packages.

---

### DEBT-08: Neglected Instrumental Resolution Smearing ($dq$)
- **Description**: While `load_sasdata` extracts `data.dx` / `dxl` / `dxw`, the resolution values are not exported to `_fit_curve.dat` nor rendered on the diagnostic plot.
- **Evidence**: `Sasview_Fit+report_General.py:538-543, 694-783`.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Export $dq$ as a column in `_fit_curve.dat` and depict horizontal error bars on diagnostic plots when present.
- **Required Verification**: Synthetic file with $dq$ verified in output curve and plot.

---

### DEBT-09: Substring Collision Hazard in DREAM CSV Export
- **Description**: Lines 874–878 match parameter names against DREAM credible intervals using `if norm_param in norm_k or norm_k in norm_param: stat = v`. If exact match fails, `radius` will match `radiuspd`, incorrectly assigning polydispersity credible intervals to the core radius.
- **Evidence**: `Sasview_Fit+report_General.py:874-878`.
- **Classification**: INFERENCE.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Use strict normalized dictionary key matching without substring fallback.
- **Required Verification**: Unit test verifying parameter statistics assignment with similarly named parameters.

---

### DEBT-10: Silent Failure in DREAM Credible Intervals Extraction
- **Description**: Credible interval extraction from DREAM MCMC states is wrapped in an unlogged `try...except Exception: pass`, silently swallowing errors.
- **Evidence**: `Sasview_Fit+report_General.py:648-658`.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Log diagnostic warnings detailing why DREAM intervals could not be computed (e.g. non-convergence, missing stats).
- **Required Verification**: Test with un-converged DREAM state emits informative warning.

---

### DEBT-11: Empty Subdirectories
- **Description**: `docs/`, `gui/`, `reduction/`, and `scientific/` contain only `AGENTS.md` and no actual code or package files (`__init__.py`).
- **Evidence**: Repository structure inspection.
- **Classification**: FACT.
- **Severity**: LOW.
- **Confidence**: HIGH.
- **Recommended Action**: Populate these modules as part of the package restructuring.
- **Required Verification**: Directory contents match target architecture.

---

### DEBT-12: Global State Mutation & Fragile Override Mechanism
- **Description**: Global variables (`DATA_DIR`, `MODEL_NAME`, `INITIAL_VALUES`, etc.) are defined at module level. CLI argument handling conditionally applies overrides based on whether `--model` matches global `MODEL_NAME`.
- **Evidence**: `Sasview_Fit+report_General.py:1056-1070`.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Encapsulate configuration in a dedicated configuration class/dataclass.
- **Required Verification**: Test running multiple batch jobs sequentially with different configurations without cross-job contamination.

---

### DEBT-13: Missing Package Configuration & CI/CD
- **Description**: No `pyproject.toml`, `setup.py`, or GitHub Actions / GitLab CI workflows exist in the repository.
- **Evidence**: Repository root inspection.
- **Classification**: FACT.
- **Severity**: MEDIUM.
- **Confidence**: HIGH.
- **Recommended Action**: Add `pyproject.toml` (specifying build-system, dependencies, and entry-points) and GitHub Actions CI workflow.
- **Required Verification**: `pip install -e .` succeeds and automated CI runs pytest.

---

### DEBT-14: Filename and Documentation Typos
- **Description**: `Sasview_Fit+report_EllipsoidRasberrry.py` contains 3 'r's in Raspberry. `ReleaseNotesGuides.md` has an extra 's' relative to the standard reference `ReleaseNotesGuide.md`.
- **Evidence**: Filenames in repository root.
- **Classification**: FACT.
- **Severity**: LOW.
- **Confidence**: HIGH.
- **Recommended Action**: Fix typos during refactoring while maintaining backward-compatible aliases if necessary.
- **Required Verification**: Clean filenames without typographical errors.
