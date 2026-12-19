"""Tests for budget-aware scenario evaluation and ranking."""

from __future__ import annotations

from decision_engine import default_scenarios_for_farm, evaluate_and_rank_scenarios
from sample_data import get_demo_scenarios
from schemas import FinancialAssumptions, ScenarioInput


def test_budget_filtering_and_ranking_tomato_demo():
    demo = get_demo_scenarios()["tomato_early_blight"]
    farm = demo["farm"]
    assessment = demo["assessment"]
    assumptions = FinancialAssumptions(loss_rate_low=0.15, loss_rate_base=0.30, loss_rate_high=0.45)
    scenarios = default_scenarios_for_farm(farm, assessment)

    summary = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)

    assert summary.recommended is not None
    assert summary.recommended.feasible is True
    assert summary.recommended.rank == 1
    assert summary.recommended.base.intervention_cost <= farm.available_budget_inr
    # Ensure feasible scenarios are strictly ranked in non-decreasing total financial impact
    feasible = [r for r in summary.results if r.feasible]
    impacts = [r.base.total_financial_impact for r in feasible]
    assert impacts == sorted(impacts)
    # Any scenario exceeding budget must be marked infeasible
    for r in summary.results:
        if r.scenario.intervention_cost_inr > farm.available_budget_inr:
            assert r.affordable is False
            assert r.feasible is False
            assert r.rank is None


def test_no_active_intervention_affordable():
    demo = get_demo_scenarios()["potato_late_blight"]
    farm = demo["farm"].model_copy(update={"available_budget_inr": 200.0})
    assessment = demo["assessment"]
    assumptions = FinancialAssumptions(loss_rate_low=0.30, loss_rate_base=0.50, loss_rate_high=0.72)
    scenarios = default_scenarios_for_farm(farm, assessment)

    summary = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)

    assert summary.no_active_affordable is True
    assert summary.recommended is not None
    assert summary.recommended.scenario.is_baseline is True
    assert "Budget Constraint" in summary.headline
    # Urgency safeguard must appear for urgent review even when baseline is ₹0
    assert summary.urgent_advisory_note is not None


def test_resource_constraint_excludes_worker_shortage():
    demo = get_demo_scenarios()["tomato_early_blight"]
    farm = demo["farm"].model_copy(update={"available_workers": 1, "available_budget_inr": 50_000.0})
    assessment = demo["assessment"]
    assumptions = FinancialAssumptions(loss_rate_low=0.15, loss_rate_base=0.30, loss_rate_high=0.45)
    scenarios = [
        ScenarioInput(
            scenario_id="base",
            name="Monitor",
            description="Baseline",
            intervention_cost_inr=0.0,
            effectiveness=0.0,
            required_workers=0,
            requires_inputs_level="none",
            resource_requirements="None",
            uncertainties="Spread risk",
            is_baseline=True,
        ),
        ScenarioInput(
            scenario_id="heavy",
            name="Crew Heavy",
            description="Needs 5 workers",
            intervention_cost_inr=2_000.0,
            effectiveness=0.80,
            required_workers=5,
            requires_inputs_level="minimal",
            resource_requirements="5 workers",
            uncertainties="Crew availability",
        ),
    ]
    summary = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)
    heavy = next(r for r in summary.results if r.scenario.scenario_id == "heavy")
    assert heavy.affordable is True
    assert heavy.resource_feasible is False
    assert heavy.feasible is False


def test_healthy_crop_does_not_recommend_unnecessary_intervention():
    demo = get_demo_scenarios()["healthy_crop"]
    farm = demo["farm"]
    assessment = demo["assessment"]
    assumptions = FinancialAssumptions(loss_rate_low=0.0, loss_rate_base=0.0, loss_rate_high=0.0)
    scenarios = default_scenarios_for_farm(farm, assessment)

    summary = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)

    assert summary.recommended is not None
    assert summary.recommended.scenario.is_baseline is True
    assert summary.recommended.base.intervention_cost == 0.0
    assert "No Active Intervention Recommended" in summary.headline
