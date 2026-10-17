 The generalized batch fitting script has been created in Sasview_Fit+report_General.py (and hooked into
  Sasview_Fit+report_EllipsoidRasberrry.py).

  Key Capabilities & Rule Implementations

   1. Dynamic Parameter Introspection (MODEL_NAME):
      - Accepts any SasView model name (built-in, custom, or mixture expressions like Ellipsoid_Rasberry, SphereCoreShell,
        sphere, etc.).
      - Dynamically inspects kernel.info.parameters.call_parameters and BUMPS Model(kernel) to discover all parameters.

   2. Rule-Based Defaults:
      - Polydispersity: Initialized to 0.1, bounded in [0.0, 0.5], with dispersion distribution set to lognormal.
      - Radius & Thickness: Bounded in [0.01, 4000.0].
      - Scales: Fixed to 1.0 by default. Controlled by FIT_SCALES mechanism (False to fix all scales, True to fit all
        scales, or a list like ["C_scale"] to fit selected scales).
      - Background: Initialized to 0.00001, bounded in [0.0, 10.0].
      - Solvent SLD (sld_solvent / solvent_sld): Fixed to 0.0 by default.
      - Power (power): Set to 4.0 (fixed by default).
      - Magnetism & 2D Orientation: Excluded from fitting and kept fixed to defaults (MAGNETISM_OFF = True, VIEW_2D_OFF =
        True).

   3. User Overwrites at the Top:
      - INITIAL_VALUES: Overwrite any initial parameter value. Parameters listed in INITIAL_VALUES that exist in the active
        model are fitted; if empty ({}), all candidate parameters are dynamically discovered and fitted.
      - PARAMETER_BOUNDS: Overwrite bounds for any parameter (lower, upper).
      - FIXED_PARAMETERS: Explicitly specify parameters to hold fixed.
      - FIT_PARAMETERS: Optional explicit whitelist of parameters to fit.

   4. Dynamic Downstream Reporting:
      - Replaced all hardcoded parameter names in fit_one_file, the result dictionary, plot generation, terminal logging,
        and write_summary.
      - CSV export dynamically builds columns from the active model's fixed and fitted parameters, including DREAM MCMC 68%
        credible intervals (p68_low, p68_high, std).

  Verification & Testing
   - Tested on Furnace_Data2026 with Ellipsoid_Rasberry: Successfully converged with LM optimizer (reduced_chi_squared ≈
     2.04), producing _fit_curve.dat, _fit.png, and sasmodels_fit_summary.csv.
   - Cross-tested with SphereCoreShell: Successfully discovered and fitted model parameters dynamically without manual
     changes.