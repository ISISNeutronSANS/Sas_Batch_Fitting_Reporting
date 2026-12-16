"""
Unit tests for dynamic parameter introspection and rule application in setup_model_parameters.
"""

from __future__ import annotations

import pytest
from sasmodels.core import load_model


def test_default_rules_sphere(sfg, sphere_kernel):
    """Test dynamic parameter classification on standard sphere model."""
    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user={},
        bounds_user={},
        fixed_params_user={},
        fit_scales=False,
    )

    # Polydispersity rule
    assert "radius_pd" in fit_initial
    assert fit_initial["radius_pd"] == pytest.approx(0.1)
    assert fit_bounds["radius_pd"] == (0.0, 0.5)

    # Radius rule: bound in [0.01, 4000.0]
    assert "radius" in fit_initial
    assert fit_bounds["radius"] == (0.01, 4000.0)

    # Background rule: init 0.00001, bound in [0.0, 10.0]
    assert "background" in fit_initial
    assert fit_initial["background"] == pytest.approx(0.00001)
    assert fit_bounds["background"] == (0.0, 10.0)

    # Scale rule: fixed to 1.0 when fit_scales=False
    assert "scale" in fixed_values
    assert fixed_values["scale"] == pytest.approx(1.0)
    assert "scale" not in fit_initial

    # Solvent SLD rule: fixed to 0.0
    assert "sld_solvent" in fixed_values
    assert fixed_values["sld_solvent"] == pytest.approx(0.0)

    # Magnetism / 2D view rules
    for mag_param in ["up_frac_i", "up_frac_f", "up_theta", "up_phi", "sld_M0"]:
        assert mag_param in fixed_values
        assert mag_param not in fit_initial

    # Polydispersity configuration
    assert ("radius_pd", "radius_pd_type") in pd_configs


def test_fit_scales_options(sfg, sphere_kernel):
    """Test FIT_SCALES mechanism: boolean True, boolean False, or list."""
    # When fit_scales=True, scale should be fitted
    fi_true, fb_true, fx_true, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_scales=True,
    )
    assert "scale" in fi_true
    assert "scale" in fb_true
    assert fb_true["scale"] == (0.0, 1.0e4)
    assert "scale" not in fx_true

    # When fit_scales=["scale"], scale should be fitted
    fi_list, fb_list, fx_list, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_scales=["scale"],
    )
    assert "scale" in fi_list
    assert "scale" not in fx_list

    # When fit_scales=["other_scale"], scale should NOT be fitted
    fi_other, _, fx_other, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_scales=["other_scale"],
    )
    assert "scale" not in fi_other
    assert "scale" in fx_other


def test_cylinder_radius_and_length(sfg, cylinder_kernel):
    """Test cylinder model: radius and length bounds and polydispersity."""
    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=cylinder_kernel,
        fit_scales=False,
    )
    # Both radius and length should be classified
    assert "radius" in fit_initial
    assert fit_bounds["radius"] == (0.01, 4000.0)
    assert "length" in fit_initial

    # Both polydispersities should be configured
    assert "radius_pd" in fit_initial
    assert "length_pd" in fit_initial
    pd_names = [name for name, _ in pd_configs]
    assert "radius_pd" in pd_names
    assert "length_pd" in pd_names


def test_user_initial_values_override(sfg, sphere_kernel):
    """Test overriding initial parameter values and bound clipping."""
    custom_init = {
        "radius": 120.0,
        "background": 0.005,
    }
    fit_initial, fit_bounds, _, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user=custom_init,
    )
    assert fit_initial["radius"] == pytest.approx(120.0)
    assert fit_initial["background"] == pytest.approx(0.005)


def test_user_initial_value_clipping(sfg, sphere_kernel):
    """Test that initial values exceeding bounds are clipped."""
    # Radius bounds are [0.01, 4000.0]
    out_of_bounds_init = {"radius": 10000.0}
    fit_initial, fit_bounds, _, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user=out_of_bounds_init,
    )
    assert fit_initial["radius"] == pytest.approx(4000.0)

    # Test lower bound clipping
    below_bounds_init = {"radius": -5.0}
    fit_initial, fit_bounds, _, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user=below_bounds_init,
    )
    assert fit_initial["radius"] == pytest.approx(0.01)


def test_user_bounds_override(sfg, sphere_kernel):
    """Test overriding bounds for a parameter."""
    custom_bounds = {"radius": (25.0, 75.0)}
    fit_initial, fit_bounds, _, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        bounds_user=custom_bounds,
    )
    assert fit_bounds["radius"] == (25.0, 75.0)


def test_user_bounds_override_promotes_fixed_to_fitted(sfg, sphere_kernel):
    """Test that overriding bounds for a normally fixed parameter promotes it to fitted."""
    # Scale is fixed by default with fit_scales=False
    custom_bounds = {"scale": (0.5, 2.0)}
    fit_initial, fit_bounds, fixed_values, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        bounds_user=custom_bounds,
        fit_scales=False,
    )
    assert "scale" in fit_initial
    assert fit_bounds["scale"] == (0.5, 2.0)
    assert "scale" not in fixed_values


def test_user_fixed_params_override(sfg, sphere_kernel):
    """Test explicitly holding a parameter fixed."""
    custom_fixed = {"radius": 50.0}
    fit_initial, fit_bounds, fixed_values, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fixed_params_user=custom_fixed,
    )
    assert "radius" in fixed_values
    assert fixed_values["radius"] == pytest.approx(50.0)
    assert "radius" not in fit_initial
    assert "radius" not in fit_bounds


def test_fit_params_user_whitelist(sfg, sphere_kernel):
    """Test explicit whitelist via fit_params_user."""
    # Only fit 'radius' and 'background'
    whitelist = ["radius", "background"]
    fit_initial, fit_bounds, fixed_values, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        fit_params_user=whitelist,
    )
    assert set(fit_initial.keys()) == {"radius", "background"}
    assert "radius_pd" in fixed_values
    assert "sld" in fixed_values


def test_unmatched_initial_values(sfg, sphere_kernel, capsys):
    """Test that keys in INITIAL_VALUES not present in model are safely handled."""
    custom_init = {
        "non_existent_radius": 100.0,
        "radius": 35.0,
    }
    fit_initial, _, _, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user=custom_init,
    )
    assert "radius" in fit_initial
    assert fit_initial["radius"] == pytest.approx(35.0)
    assert "non_existent_radius" not in fit_initial
    captured = capsys.readouterr()
    assert "non_existent_radius" in captured.out


def test_cylinder_orientation_parameters_suppressed(sfg, cylinder_kernel):
    """Verify that orientation angles and orientation polydispersity are fixed in 1D SAS."""
    fit_initial, fit_bounds, fixed_values, pd_configs = sfg.setup_model_parameters(
        kernel=cylinder_kernel,
    )
    # Form-factor parameters fittable
    assert "radius" in fit_initial
    assert "length" in fit_initial
    assert "radius_pd" in fit_initial
    assert "length_pd" in fit_initial

    # 1D isotropic: 2D orientation angles and orientation polydispersities must be fixed
    assert "theta" in fixed_values
    assert "phi" in fixed_values
    assert "theta_pd" in fixed_values
    assert "phi_pd" in fixed_values
    assert "theta_pd" not in fit_initial
    assert "phi_pd" not in fit_initial

    # Orientation polydispersity must not be configured for lognormal integration
    pd_names = [name for name, _ in pd_configs]
    assert "theta_pd" not in pd_names
    assert "phi_pd" not in pd_names


def test_initial_values_decoupled_from_whitelist(sfg, sphere_kernel):
    """Test that supplying a starting value does NOT act as an exclusive whitelist."""
    fit_initial, _, fixed_values, _ = sfg.setup_model_parameters(
        kernel=sphere_kernel,
        initial_values_user={"radius": 72.0},
    )
    assert fit_initial["radius"] == pytest.approx(72.0)
    # background, sld, and radius_pd should remain fittable
    assert "background" in fit_initial
    assert "radius_pd" in fit_initial
    assert "sld" in fit_initial


def test_unknown_model_raises_value_error():
    """Test that loading an unknown model raises an informative ValueError."""
    from sas_batch_fitting.scientific.models import get_sasmodel

    with pytest.raises(ValueError, match="Could not load SasView model 'non_existent_sas_model_123'"):
        get_sasmodel("non_existent_sas_model_123")
