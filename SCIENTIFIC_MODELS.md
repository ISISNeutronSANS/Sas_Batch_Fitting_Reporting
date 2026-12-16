# Scientific Models & Algorithms: SasView Batch Fitting and Reporting Suite

## 1. Physical and Mathematical Foundations

Small-Angle Scattering (SAS: SAXS and SANS) measures the elastic scattering of X-rays or neutrons at small angles to probe structural features on the nanometer length scale ($1\text{ nm} \text{ to } 1000\text{ nm}$).

### 1.1 1D Scattering Intensity Formulation
For monodisperse, randomly oriented, non-interacting particles, the theoretical scattering cross-section per unit volume is given by:

$$I_{\text{calc}}(q) = \text{scale} \cdot \left[ \frac{\Phi}{V} P(q) S(q) \right] + \text{background}$$

where:
- $q = \frac{4\pi}{\lambda}\sin(\theta/2)$ is the scattering vector magnitude ($\text{\AA}^{-1}$).
- $P(q)$ is the single-particle form factor ($\text{\AA}^4$ or $\text{\AA}^6$ depending on normalization convention).
- $S(q)$ is the inter-particle structure factor (approximated as $S(q) = 1$ in dilute solutions).
- $\Phi$ is the particle volume fraction, and $V$ is particle volume ($\text{\AA}^3$).
- $\text{scale}$ is an overall instrumental/volume scaling factor (dimensionless or volume-scaled).
- $\text{background}$ is the incoherent or solvent background scattering ($\text{cm}^{-1}$).

### 1.2 Polydispersity Integration
When size polydispersity is enabled on a parameter $R$ (e.g. radius or thickness), $I(q)$ is averaged over a probability density function $f(R)$:

$$\langle I(q) \rangle = \frac{\int f(R) V(R)^2 P(q, R) dR}{\int f(R) V(R)^2 dR}$$

The codebase configures `DEFAULT_PD_TYPE = "lognormal"`:

$$f(R) = \frac{1}{R \sigma \sqrt{2\pi}} \exp\left( -\frac{(\ln(R) - \mu)^2}{2\sigma^2} \right)$$

where $\sigma$ corresponds to the relative polydispersity parameter (`_pd`), bounded by the rules engine to $[0.0, 0.5]$.

---

## 2. Statistical Objective and Inference Formulation

### 2.1 Weighted Least-Squares Objective
Point estimation in Stage 1 optimizes the parameter vector $\mathbf{p} = (p_1, \dots, p_M)$ by minimizing the weighted sum of squared residuals:

$$\chi^2(\mathbf{p}) = \sum_{i=1}^N \left( \frac{I_{\text{meas}}(q_i) - I_{\text{calc}}(q_i, \mathbf{p})}{\sigma_i} \right)^2$$

where $N$ is the number of filtered data points and $\sigma_i$ is the measurement uncertainty.

The reduced chi-squared statistic evaluates goodness-of-fit:

$$\chi_r^2 = \frac{\chi^2}{\nu} = \frac{1}{N - M} \sum_{i=1}^N R_i^2$$

where $\nu = \max(N - M, 1)$ represents the degrees of freedom, and $R_i = \frac{I_{\text{meas}}(q_i) - I_{\text{calc}}(q_i)}{\sigma_i}$ is the normalized residual at point $i$.

### 2.2 Bayesian Posterior Sampling (DREAM MCMC)
Stage 2 uses Differential Evolution Adaptive Metropolis (DREAM) to sample the posterior distribution:

$$P(\mathbf{p} \mid \mathbf{I}_{\text{meas}}) \propto P(\mathbf{I}_{\text{meas}} \mid \mathbf{p}) P(\mathbf{p}) = \exp\left( -\frac{1}{2} \chi^2(\mathbf{p}) \right) \prod_{j=1}^M \mathcal{U}(a_j, b_j)$$

where priors $\mathcal{U}(a_j, b_j)$ are uniform distributions defined by `parameter_bounds`.

Stage 2 outputs:
- **Posterior Mean and Median**: Central tendencies of the parameter marginals.
- **Posterior Standard Deviation**: Parameter estimation standard error $\sigma_p$.
- **68% Credible Intervals**: Bayesian equal-tailed $1\sigma$ intervals $[p_{68}^{\text{low}}, p_{68}^{\text{high}}]$.

---

## 3. Evaluated Models

### 3.1 `Ellipsoid_Rasberry` (Mixture Model)
A composite three-component model designed for core-shell/raspberry nanoparticle systems:
1. **Component A (`ellipsoid`)**: Core triaxial or oblate/prolate spheroid with polar radius $R_{\text{polar}}$, equatorial radius $R_{\text{equat}}$, and scattering length density $\rho_{\text{core}}$.
2. **Component B (`raspberry`)**: Corona of small spherical nanoparticles attached to the core surface, parameterized by small/large radii, volume fractions, and surface penetration.
3. **Component C (`power_law`)**: Porod power-law background term $I(q) = C_{\text{scale}} q^{-C_{\text{power}}}$, representing large-scale aggregate surfaces or low-$q$ upturn.

### 3.2 Standard Single-Component Models
- **`sphere`**: Monodisperse or polydisperse hard sphere.
- **`cylinder`**: Solid cylinder with radius $R$ and length $L$.
- **`core_shell_sphere`**: Core-shell sphere with distinct core and shell SLDs.

---

## 4. Scientific Deficiencies, Assumptions, and Risks

### 4.1 Chi-Squared Metric Confusion in Reporting (FACT)
- **Code Reference**: `Sasview_Fit+report_General.py:608, 617, 636-638, 796-807`.
- **Finding**: In BUMPS, `FitProblem.chisq()` returns the normalized (reduced) chi-squared:
  $$\text{prob.chisq()} = \frac{1}{\nu}\sum R_i^2 = \chi_r^2$$
  However, the script records:
  ```python
  initial_chisq = float(problem.chisq())   # Stored in column 'initial_chi_squared'
  final_chisq = float(problem.chisq())     # Stored in column 'final_chi_squared'
  chi_squared = float(np.sum(residual**2)) # Stored in column 'chi_squared'
  reduced_chi_squared = chi_squared / dof  # Stored in column 'reduced_chi_squared'
  ```
- **Consequence**: `final_chi_squared` and `reduced_chi_squared` contain identical values (both are reduced $\chi_r^2$). Meanwhile, `initial_chi_squared` is reduced while `chi_squared` is unnormalized total $\chi^2$. In CSV summaries, users comparing `initial_chi_squared` ($1.2$) and `chi_squared` ($120.0$) will incorrectly conclude that the fit deteriorated by two orders of magnitude.

### 4.2 Fallback Uncertainty Calculation (FACT / SCIENTIFIC RISK)
- **Code Reference**: `Sasview_Fit+report_General.py:512-519`.
- **Finding**: When uncertainties $\sigma_i$ are missing or non-positive, the script computes:
  $$\sigma_i = \sqrt{\max(|I_i|, 1.0)}$$
- **Scientific Limitation**: This equation assumes raw detector counts following Poisson statistics. However, SAS data ingested by `load_sasdata` is typically already reduced to absolute differential scattering cross section in $\text{cm}^{-1}$ (where typical values range from $10^{-4}$ to $10^2 \text{ cm}^{-1}$). Assigning $\sigma = 1.0 \text{ cm}^{-1}$ to an intensity of $10^{-3} \text{ cm}^{-1}$ sets the uncertainty to 1000 times the signal, effectively eliminating high-$q$ data from the fit.
- **Recommended Remediation**: Provide a percentage-based relative error fallback (e.g. $\sigma_i = \max(0.05 \cdot |I_i|, \sigma_{\min})$) or require explicit user confirmation when uncertainties are synthesized.

### 4.3 Orientation Polydispersity Defect on 1D Isotropic Data (FACT / DEFECT)
- **Code Reference**: `Sasview_Fit+report_General.py:279-303`.
- **Finding**: For single-component unoriented models (e.g. `cylinder`), orientation angles $\theta, \phi$ are correctly fixed, but their polydispersity parameters `theta_pd` and `phi_pd` are misclassified as fittable form-factor polydispersities with lognormal distributions.
- **Scientific Impact**: 1D isotropic scattering is orientationally averaged over $4\pi$ steradians. Introducing orientation angle polydispersity into 1D fitting has no physical basis and distorts parameter correlation matrices.

### 4.4 Neglected Instrumental Resolution Smearing ($dq$) (FACT / SCIENTIFIC DEFICIENCY)
- **Code Reference**: `Sasview_Fit+report_General.py:538-543, 694-722`.
- **Finding**: In `load_sasdata`, `data.dx` (pinhole resolution) and `data.dxl`/`data.dxw` (slit resolution) are loaded and sorted if present in the data file. However:
  1. Instrumental smearing is not explicitly logged or validated.
  2. The exported fit curve (`_fit_curve.dat`) discards $dq$ entirely, writing only $(q, I_{\text{meas}}, \sigma, I_{\text{fit}}, R)$.
  3. The diagnostic plot does not depict horizontal resolution error bars.

### 4.5 SLD Lower Bounds in Neutron Scattering (FACT / SCIENTIFIC RISK)
- **Code Reference**: `Sasview_Fit+report_General.py:364-373`.
- **Finding**: SLD parameters default to $[0.0, 100.0]$ unless the initial model value is negative. In neutron scattering (SANS), negative scattering lengths are common (e.g. $^1\text{H}$, $\text{Ti}$, $\text{Mn}$). If a user fits a system containing hydrogenous or titanium phases using a standard model where the default SLD is positive, the optimizer is strictly blocked from reaching the true negative SLD minimum.

---

## 5. Verification and Benchmark Requirements

To establish scientific validity before further changes:
1. **Analytical Benchmark**: Compare simulated and fitted sphere scattering against the Rayleigh analytical expression:
   $$P(q, R) = \left( 3 \frac{\sin(qR) - qR\cos(qR)}{(qR)^3} \right)^2$$
   Assert that fitted radius recovers input radius within $0.1\%$ under noise-free conditions and within $1\sigma$ credible intervals under Gaussian noise.
2. **Guinier Limit Verification**: In the limit $q \to 0$, verify that:
   $$\ln I(q) \approx \ln I(0) - \frac{R_g^2}{3} q^2$$
   is consistent with fitted radii ($R_g = \sqrt{3/5} R$ for spheres).
3. **Porod Limit Verification**: For smooth interfaces, verify asymptotic convergence $I(q) \to 2\pi (\Delta\rho)^2 S_{\text{spec}} q^{-4}$ as $q \to \infty$.
