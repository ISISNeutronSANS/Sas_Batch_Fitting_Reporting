"""
Integration tests for the fitting engine (fit_one_file) with LM, Amoeba, and DREAM.
"""

from __future__ import annotations

import numpy as np
import pytest


def test_fit_one_file_lm(sfg, sphere_kernel, create_synthetic_sas_file):
    """Test fitting with Levenberg-Marquardt (LM) optimizer."""
    # Create synthetic data with known radius=50.0, sld=1.0, solvent=6.0, bkg=0.01, scale=1.0
    data_file = create_synthetic_sas_file(
        "sample_FC_lm.dat",
        n_points=25,
        q_min=0.01,
        q_max=0.15,
        radius=50.0,
        sld=1.0,
        sld_solvent=6.0,
        background=0.01,
        scale=1.0,
        relative_error=0.02,
    )

    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user={"radius": 48.0, "background": 0.01, "sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "radius_pd": 0.0},
        bounds_user={"radius": (30.0, 70.0)},
        fixed_params_user={"sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "background": 0.01, "radius_pd": 0.0},
        fit_params_user=["radius"],
    )

    result = sfg.fit_one_file(
        filename=data_file,
        kernel=sphere_kernel,
        fit_parameters=fit_initial,
        parameter_bounds=fit_bounds,
        fixed_parameters=fixed_values,
        pd_configs=pd_configs,
        method="lm",
        steps=30,
    )

    assert result["status"] == "SUCCESS"
    assert result["sample"] == "sample_FC_lm"
    assert result["sample_type"] == "FC"
    assert result["n_points"] == 25
    assert result["final_chi_squared"] < result["initial_chi_squared"]
    # Fitted radius should converge near 50.0
    assert result["radius"] == pytest.approx(50.0, rel=0.05)

    # Check math: residual = (measured - fitted) / uncertainty
    expected_residual = (result["measured"] - result["fitted"]) / result["uncertainty"]
    assert np.allclose(result["residual"], expected_residual)


def test_fit_one_file_amoeba(sfg, sphere_kernel, create_synthetic_sas_file):
    """Test fitting with Nelder-Mead (Amoeba) simplex optimizer."""
    data_file = create_synthetic_sas_file(
        "sample_WQ_amoeba.dat",
        n_points=20,
        q_min=0.01,
        q_max=0.15,
        radius=35.0,
        sld=1.0,
        sld_solvent=6.0,
        background=0.01,
        scale=1.0,
    )

    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user={"radius": 33.0, "background": 0.01, "sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "radius_pd": 0.0},
        bounds_user={"radius": (20.0, 50.0)},
        fixed_params_user={"sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "background": 0.01, "radius_pd": 0.0},
        fit_params_user=["radius"],
    )

    result = sfg.fit_one_file(
        filename=data_file,
        kernel=sphere_kernel,
        fit_parameters=fit_initial,
        parameter_bounds=fit_bounds,
        fixed_parameters=fixed_values,
        pd_configs=pd_configs,
        method="amoeba",
        steps=50,
    )

    assert result["status"] == "SUCCESS"
    assert result["sample_type"] == "WQ"
    assert result["radius"] == pytest.approx(35.0, rel=0.05)


def test_fit_one_file_dream(sfg, sphere_kernel, create_synthetic_sas_file):
    """Test DREAM MCMC sampling and credible interval extraction."""
    data_file = create_synthetic_sas_file(
        "sample_dream.dat",
        n_points=15,
        radius=40.0,
        sld=1.0,
        sld_solvent=6.0,
        background=0.01,
        scale=1.0,
    )

    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user={"radius": 40.0, "sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "radius_pd": 0.0},
        bounds_user={"radius": (20.0, 60.0)},
        fixed_params_user={"sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "background": 0.01, "radius_pd": 0.0},
        fit_params_user=["radius"],
    )

    result = sfg.fit_one_file(
        filename=data_file,
        kernel=sphere_kernel,
        fit_parameters=fit_initial,
        parameter_bounds=fit_bounds,
        fixed_parameters=fixed_values,
        pd_configs=pd_configs,
        method="dream",
        samples=50,
        burn=10,
        pop=5,
    )

    assert result["status"] == "SUCCESS"
    assert "radius" in result["p68_intervals"]
    stats = result["p68_intervals"]["radius"]
    assert "p68_low" in stats
    assert "p68_high" in stats
    assert "median" in stats
    assert "std" in stats
    assert stats["p68_low"] <= stats["median"] <= stats["p68_high"]


def test_fit_one_file_with_initial_values_dict(sfg, sphere_kernel, create_synthetic_sas_file):
    """Test passing initial_values dictionary to fit_one_file."""
    data_file = create_synthetic_sas_file(
        "sample_init.dat",
        n_points=15,
        q_min=0.01,
        q_max=0.15,
        radius=45.0,
        sld=1.0,
        sld_solvent=6.0,
        background=0.01,
        scale=1.0,
    )

    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_params_user=["radius"],
        bounds_user={"radius": (25.0, 65.0)},
        fixed_params_user={"sld": 1.0, "sld_solvent": 6.0, "scale": 1.0, "background": 0.01, "radius_pd": 0.0},
    )

    # Initial value passed specifically in initial_values argument
    result = sfg.fit_one_file(
        filename=data_file,
        kernel=sphere_kernel,
        fit_parameters=fit_initial,
        parameter_bounds=fit_bounds,
        fixed_parameters=fixed_values,
        pd_configs=pd_configs,
        method="lm",
        initial_values={"radius": 44.0},
        steps=20,
    )

    assert result["status"] == "SUCCESS"
    assert result["radius"] == pytest.approx(45.0, rel=0.05)
