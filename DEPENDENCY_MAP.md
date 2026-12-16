# Dependency Map: SasView Batch Fitting and Reporting Suite

## 1. Overview

This document maps all internal couplings, external libraries, runtime constraints, and environment dependencies across the codebase.

---

## 2. Internal Dependency Graph

The repository currently exhibits high coupling centered on a single monolithic file:

```
[Sasview_Fit+report_EllipsoidRasberrry.py]
                   |
                   | (dynamic import via importlib.util)
                   v
     [Sasview_Fit+report_General.py] <----------- [tests/conftest.py]
                   |                                      |
                   |                                      +---> [tests/test_cli.py]
                   |                                      +---> [tests/test_data_loader.py]
                   |                                      +---> [tests/test_fitting.py]
                   |                                      +---> [tests/test_helpers.py]
                   |                                      +---> [tests/test_parameter_rules.py]
                   |                                      +---> [tests/test_reporting.py]
                   v
     (Filesystem: ./reports/Sasview, ./reports/Sasview_Dream)
```

### 2.1 Non-Standard Import Coupling
Because `Sasview_Fit+report_General.py` contains `+` in its filename:
- Neither `Sasview_Fit+report_EllipsoidRasberrry.py` nor `tests/conftest.py` can use standard `import Sasview_Fit_General`.
- Both must resort to:
  ```python
  import importlib.util
  spec = importlib.util.spec_from_file_location("sasview_fit_general", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  ```
- This prevents standard Python packaging tools (`pip install -e .`), static type checkers (mypy/pyright), and IDE auto-completion from operating natively on the repository.

---

## 3. External Runtime & Test Dependencies

| Package | Version Observed | Usage & Criticality | Direct / Transitive | Risk Level |
| :--- | :--- | :--- | :--- | :--- |
| **`bumps`** | `1.0.5` | Optimization (`FitProblem`, `fit`), DREAM MCMC sampler, parameter bounds. | Direct | **HIGH**: Incompatible with NumPy 2.x without runtime monkey-patch. |
| **`sasmodels`** | `1.1.0` | Scattering kernels, form-factor evaluation, dispersion calculations, `Model`, `Experiment`. | Direct | **MEDIUM**: Deep dependence on C/OpenCL compiled kernels and internal model registry. |
| **`sasdata`** | `0.12.2` | Ingestion of 1D SAS experimental curves (`Loader`, `Data1D`). | Direct | **LOW**: Standard data loader for SAS data formats. |
| **`numpy`** | `2.4.6` (also `1.x`) | Array operations, vector math, clipping, array masking. | Direct | **MEDIUM**: Stricter indexing rules in NumPy 2.x exposed upstream bugs in `bumps`. |
| **`matplotlib`** | `3.11.0` | Dual-panel diagnostic PNG plotting (`Agg` headless backend). | Direct | **LOW**: Standard visualization library. Headless `Agg` backend must be maintained. |
| **`pytest`** | `9.1.1` | Automated test discovery and execution. | Test Only | **LOW**: Standard testing framework. |
| **`pytest-mock`** | `3.15.1` | Mocking and patching in test suite. | Test Only | **LOW**: Standard testing utility. |

---

## 4. Implicit and Environmental Coupling

### 4.1 Uncommitted Site-Packages Model Dependency (`Ellipsoid_Rasberry`)
- **Finding**: Running the default CLI command `python "Sasview_Fit+report_General.py"` executes `load_model("Ellipsoid_Rasberry")`.
- **Evidence**: On the development machine, `Ellipsoid_Rasberry.py` is located in `site-packages\sasmodels\models\Ellipsoid_Rasberry.py`. It is NOT tracked in git, nor is it part of upstream `sasmodels`.
- **Impact**: On any fresh environment or standard CI runner, `load_model("Ellipsoid_Rasberry")` will raise a `ValueError` or `ModuleNotFoundError`.
- **Resolution**: Use standard built-in mixture notation (`load_model("ellipsoid+raspberry+power_law")`) or bundle custom model definitions in a tracked repository directory (e.g. `src/sas_batch_fitting/models/`).

### 4.2 Conda Environment Naming Assumption
- **Documentation**: `Readme.md` instructs users to activate `conda activate sasview_env`.
- **Code State**: No environment file (`environment.yml`, `requirements.txt`, or `pyproject.toml`) is version-controlled in the repository to guarantee reproducible creation of `sasview_env`.

### 4.3 Hardcoded File Paths & Data Directory
- **Finding**: The global configuration sets:
  ```python
  DATA_DIR = Path("./Furnace_Data2026")
  OUTPUT_DIR = Path("./reports/Sasview")
  DREAM_OUTPUT_DIR = Path("./reports/Sasview_Dream")
  ```
- **Evidence**: `./Furnace_Data2026` does not exist in the git repository. When executed without arguments, `main()` immediately fails with:
  `ERROR: Data directory does not exist: Furnace_Data2026`.
- **Resolution**: Require `--data-dir` as a required argument or default to a standard local folder while providing clear validation and informative error messaging.

---

## 5. Dependency Risk Analysis

```
+-------------------+--------------------------------------------------------------+
| Dependency        | Identified Risk & Mitigation Strategy                        |
+-------------------+--------------------------------------------------------------+
| bumps 1.0.5       | Risk: `dream_state.MCMCDraw.mark_outliers` throws IndexError |
|                   | on NumPy 2.x when `_good_chains` is empty or float array.    |
|                   | Mitigation: Keep defensive patch isolated in an engine       |
|                   | compatibility module until fixed upstream in BUMPS.          |
+-------------------+--------------------------------------------------------------+
| sasmodels 1.1.0   | Risk: Missing C compilers or OpenCL drivers on client systems|
|                   | causes silent fallback to pure Python kernels, degrading     |
|                   | performance by 10x-100x during DREAM MCMC.                   |
|                   | Mitigation: Add kernel capability check and performance      |
|                   | warnings at startup.                                         |
+-------------------+--------------------------------------------------------------+
| sasdata 0.12.2    | Risk: Loader returns list of Data1D or empty list for some   |
|                   | multi-frame formats, which can trigger index errors.         |
|                   | Mitigation: Robust list unpack with defensive type guards.   |
+-------------------+--------------------------------------------------------------+
```
