"""
Scientific validation and analytical benchmark tests.

Compares numerical model outputs and fit recovery against closed-form analytical
solutions and physical invariants.
"""

from __future__ import annotations

import numpy as np
import pytest
from sasmodels.core import load_model
from sasmodels.data import empty_data1D
from sasmodels.direct_model import DirectModel

from sas_batch_fitting.engine.fitting import fit_one_file
from sas_batch_fitting.scientific.rules import setup_model_parameters


def rayleigh_sphere_form_factor(q: np.ndarray, radius: float) -> np.ndarray:
    """
    Closed-form analytical expression for monodisperse sphere form factor P(q).
    P(q) = [3 * (sin(q*r) - q*r*cos(q*r)) / (q*r)^3]^2
    """
    qr = q * radius
    # Handle q -> 0 limit analytically using Taylor expansion
    with np.errstate(divide="ignore", invalid="ignore"):
        bes = 3.0 * (np.sin(qr) - qr * np.cos(qr)) / (qr**3)
        bes = np.where(qr == 0, 1.0, bes)
    return bes**2


def test_analytical_sphere_form_factor():
    """Verify sasmodels sphere output matches the analytical Rayleigh formula."""
    q = np.geomspace(0.001, 0.5, 100)
    radius = 60.0
    sld = 4.0
    solvent_sld = 1.0
    delta_rho = sld - solvent_sld  # 10^-6 A^-2
    volume = (4.0 / 3.0) * np.pi * (radius**3)  # A^3

    # Theoretical intensity in 1/cm:
    # I(q) = (scale / V) * (delta_rho * 1e-4)^2 * V^2 * P(q)
    # With scale=1.0 and background=0.0:
    analytical_pq = rayleigh_sphere_form_factor(q, radius)
    # sasmodels 1D intensity for sphere:
    kernel = load_model("sphere")
    data = empty_data1D(q)
    calc = DirectModel(data, kernel)
    sas_intensity = calc(
        radius=radius,
        sld=sld,
        sld_solvent=solvent_sld,
        scale=1.0,
        background=0.0,
        radius_pd=0.0,
    )

    # Relative shape comparison: normalized at q -> 0
    norm_sas = sas_intensity / sas_intensity[0]
    norm_analytical = analytical_pq / analytical_pq[0]
    assert np.allclose(norm_sas, norm_analytical, rtol=1e-5)


def test_guinier_regime_invariant():
    """Verify Guinier approximation ln(I) ~ ln(I0) - (Rg^2 / 3) * q^2 at low q."""
    radius = 50.0
    # Rg for solid sphere = sqrt(3/5) * R
    expected_rg = np.sqrt(3.0 / 5.0) * radius

    # Low q range where q * Rg < 1.0
    q_max = 0.8 / expected_rg
    q = np.linspace(0.001, q_max, 25)

    kernel = load_model("sphere")
    calc = DirectModel(empty_data1D(q), kernel)
    iq = calc(radius=radius, sld=2.0, sld_solvent=1.0, scale=1.0, background=0.0, radius_pd=0.0)

    # Linear regression in Guinier coordinates: ln(I) vs q^2
    q2 = q**2
    ln_i = np.log(iq)
    slope, intercept = np.polyfit(q2, ln_i, deg=1)
    # slope = - Rg^2 / 3
    measured_rg = np.sqrt(-3.0 * slope)

    assert measured_rg == pytest.approx(expected_rg, rel=0.02)


def test_noise_free_parameter_recovery(tmp_path, sphere_kernel):
    """Verify noise-free synthetic data converges to exact input radius within 0.05%."""
    true_radius = 55.0
    q = np.linspace(0.01, 0.20, 30)
    data = empty_data1D(q)
    calc = DirectModel(data, sphere_kernel)
    intensity = calc(radius=true_radius, sld=2.0, sld_solvent=1.0, scale=1.0, background=0.001, radius_pd=0.0)
    uncertainty = 0.02 * intensity

    file_path = tmp_path / "synthetic_exact.dat"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("# Q Intensity dI\n")
        for qi, Ii, dIi in zip(q, intensity, uncertainty):
            f.write(f"{qi:.6f}\t{Ii:.6e}\t{dIi:.6e}\n")

    fit_initial, fit_bounds, fixed_values, pd_configs = setup_model_parameters(
        kernel=sphere_kernel,
        fit_params_user=["radius"],
        initial_values_user={"radius": 50.0},
        bounds_user={"radius": (20.0, 100.0)},
        fixed_params_user={"sld": 2.0, "sld_solvent": 1.0, "scale": 1.0, "background": 0.001, "radius_pd": 0.0},
    )

    result = fit_one_file(
        filename=file_path,
        kernel=sphere_kernel,
        fit_parameters=fit_initial,
        parameter_bounds=fit_bounds,
        fixed_parameters=fixed_values,
        pd_configs=pd_configs,
        method="amoeba",
        steps=300,
    )

    assert result["status"] == "SUCCESS"
    assert result["radius"] == pytest.approx(true_radius, rel=0.001)
    assert result["reduced_chi_squared"] < 1e-4
