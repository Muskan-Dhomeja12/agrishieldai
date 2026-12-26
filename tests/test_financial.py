"""Tests for deterministic financial calculations."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from financial_engine import calculate_scenario_metrics
from schemas import FinancialAssumptions


def test_valid_financial_calculations():
    m = calculate_scenario_metrics(
        expected_total_revenue=200_000,
        total_farm_acres=5.0,
        affected_acres=1.0,
        loss_rate=0.30,
        intervention_cost=3_500,
        effectiveness=0.55,
        available_budget=8_000,
    )
    assert m.affected_area_fraction == pytest.approx(0.20)
    assert m.estimated_revenue_exposure == pytest.approx(40_000)
    assert m.baseline_potential_loss == pytest.approx(12_000)
    assert m.residual_potential_loss == pytest.approx(5_400)
    assert m.total_financial_impact == pytest.approx(8_900)
    assert m.net_potential_savings == pytest.approx(3_100)
    assert m.remaining_budget == pytest.approx(4_500)
    assert m.estimated_revenue_retained == pytest.approx(194_600)
    assert m.roi_percentage == pytest.approx((3_100 / 3_500) * 100, rel=1e-2)


def test_zero_intervention_cost_roi_is_none():
    m = calculate_scenario_metrics(
        expected_total_revenue=200_000,
        total_farm_acres=5.0,
        affected_acres=1.0,
        loss_rate=0.30,
        intervention_cost=0.0,
        effectiveness=0.0,
        available_budget=8_000,
    )
    assert m.roi_percentage is None
    assert m.net_potential_savings == 0.0
    assert m.total_financial_impact == m.baseline_potential_loss
    assert m.remaining_budget == 8_000


def test_zero_affected_acreage():
    m = calculate_scenario_metrics(
        expected_total_revenue=160_000,
        total_farm_acres=4.0,
        affected_acres=0.0,
        loss_rate=0.25,
        intervention_cost=0.0,
        effectiveness=0.0,
        available_budget=6_000,
    )
    assert m.affected_area_fraction == 0.0
    assert m.estimated_revenue_exposure == 0.0
    assert m.baseline_potential_loss == 0.0
    assert m.residual_potential_loss == 0.0
    assert m.estimated_revenue_retained == 160_000


def test_negative_net_savings_allowed_when_cost_exceeds_benefit():
    m = calculate_scenario_metrics(
        expected_total_revenue=100_000,
        total_farm_acres=5.0,
        affected_acres=0.5,
        loss_rate=0.10,
        intervention_cost=5_000,
        effectiveness=0.50,
        available_budget=10_000,
    )
    # Exposure = 10,000; Baseline loss = 1,000; Residual = 500; Total impact = 5,500
    assert m.baseline_potential_loss == pytest.approx(1_000)
    assert m.total_financial_impact == pytest.approx(5_500)
    assert m.net_potential_savings == pytest.approx(-4_500)
    assert m.roi_percentage == pytest.approx(-90.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_farm_acres": 0.0},
        {"affected_acres": -0.5},
        {"affected_acres": 6.0},
        {"expected_total_revenue": -100},
        {"available_budget": -10},
        {"intervention_cost": -50},
        {"loss_rate": -0.1},
        {"loss_rate": 1.2},
        {"effectiveness": -0.05},
        {"effectiveness": 1.05},
    ],
)
def test_invalid_financial_inputs_raise_value_error(kwargs):
    params = dict(
        expected_total_revenue=200_000,
        total_farm_acres=5.0,
        affected_acres=1.0,
        loss_rate=0.30,
        intervention_cost=2_000,
        effectiveness=0.50,
        available_budget=8_000,
    )
    params.update(kwargs)
    with pytest.raises(ValueError):
        calculate_scenario_metrics(**params)


def test_financial_assumptions_ordering_and_bounds():
    with pytest.raises(ValidationError):
        FinancialAssumptions(loss_rate_low=0.4, loss_rate_base=0.2, loss_rate_high=0.5)
    with pytest.raises(ValidationError):
        FinancialAssumptions(loss_rate_low=0.1, loss_rate_base=0.3, loss_rate_high=1.5)
    valid = FinancialAssumptions(loss_rate_low=0.1, loss_rate_base=0.3, loss_rate_high=0.5)
    assert valid.loss_rate_base == 0.3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expected_total_revenue": float("nan")},
        {"expected_total_revenue": float("inf")},
        {"total_farm_acres": float("nan")},
        {"affected_acres": float("nan")},
        {"intervention_cost": float("nan")},
        {"available_budget": float("inf")},
        {"loss_rate": float("nan")},
        {"effectiveness": float("nan")},
    ],
)
def test_non_finite_financial_inputs_raise_value_error(kwargs):
    params = dict(
        expected_total_revenue=200_000,
        total_farm_acres=5.0,
        affected_acres=1.0,
        loss_rate=0.30,
        intervention_cost=2_000,
        effectiveness=0.50,
        available_budget=8_000,
    )
    params.update(kwargs)
    with pytest.raises(ValueError, match="finite"):
        calculate_scenario_metrics(**params)


def test_format_inr_avoids_negative_zero():
    from config import format_inr

    assert format_inr(-0.4) == "₹0"
    assert format_inr(-0.0) == "₹0"
    assert format_inr(-0.6) == "-₹1"
    assert format_inr(0.4, show_sign=True) == "₹0"
    assert format_inr(125_000) == "₹1,25,000"
