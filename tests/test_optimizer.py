"""Tests for deterministic multi-field shared resource optimization."""

from __future__ import annotations

import pytest

from config import MAX_OPTIMIZER_FIELDS
from optimizer_engine import optimize_multi_field_allocation
from sample_data import get_multi_field_demo_scenario
from schemas import FieldRecord, SharedResourceConfig


def _make_field(
    field_id: str,
    name: str,
    *,
    crop: str = "Tomato",
    total_acres: float = 5.0,
    affected_acres: float = 2.0,
    expected_revenue: float = 100_000.0,
    loss_rate: float = 0.50,
    cost: float = 5_000.0,
    effectiveness: float = 0.80,
    hours: float = 8.0,
    units: float = 4.0,
    tier: str = "minimal",
    severity: str = "moderate",
    urgent: bool = False,
) -> FieldRecord:
    return FieldRecord(
        field_id=field_id,
        field_name=name,
        crop_type=crop,
        total_acres=total_acres,
        affected_acres=affected_acres,
        expected_revenue_inr=expected_revenue,
        loss_rate=loss_rate,
        intervention_cost_inr=cost,
        effectiveness=effectiveness,
        required_worker_hours=hours,
        required_input_units=units,
        required_input_tier=tier,  # type: ignore[arg-type]
        visible_severity=severity,  # type: ignore[arg-type]
        expert_review_required=urgent,
        urgency="urgent_expert_review" if urgent else "elevated_monitoring",
    )


def test_demo_three_field_exact_expected_results():
    demo = get_multi_field_demo_scenario()
    result = optimize_multi_field_allocation(demo["fields"], demo["resources"])
    opt = result.optimal

    # Independently derived by exact itertools optimization (Fields B & C)
    assert set(opt.selected_field_ids) == {"FIELD-B", "FIELD-C"}
    assert set(opt.deferred_field_ids) == {"FIELD-A"}
    assert opt.total_baseline_loss == pytest.approx(125_000.0)
    assert opt.total_intervention_cost == pytest.approx(15_000.0)
    assert opt.total_loss_avoided == pytest.approx(75_000.0)
    assert opt.total_net_savings == pytest.approx(60_000.0)
    assert opt.total_residual_loss == pytest.approx(50_000.0)
    assert opt.remaining_budget == pytest.approx(0.0)
    assert opt.allocated_worker_hours <= demo["resources"].total_worker_hours
    assert opt.allocated_input_units <= demo["resources"].total_input_units
    # Field A requires expert review but was deferred -> safeguard note must trigger
    assert result.urgent_safeguard_note is not None
    assert "Field A" in result.urgent_safeguard_note

    # Verify all 4 comparison strategies exist under identical constraints
    assert len(result.strategy_comparisons) == 4
    opt_comp = next(s for s in result.strategy_comparisons if s.strategy_id == "optimized")
    for other in result.strategy_comparisons:
        assert opt_comp.total_net_savings >= other.total_net_savings


def test_shared_labour_constraint_filters_combinations():
    fields = [
        _make_field("A", "Field A", cost=4_000, hours=12, expected_revenue=200_000, affected_acres=2.5),
        _make_field("B", "Field B", cost=4_000, hours=12, expected_revenue=200_000, affected_acres=2.5),
    ]
    # Plenty of budget, but only 15 worker-hours -> only ONE field can be funded
    res = SharedResourceConfig(total_budget_inr=20_000, total_worker_hours=15, total_input_units=20, input_availability_tier="good")
    result = optimize_multi_field_allocation(fields, res)
    assert len(result.optimal.selected_field_ids) == 1
    assert result.optimal.allocated_worker_hours <= 15.0


def test_input_availability_units_and_tier_constraints():
    f_good_only = _make_field("G", "Good Tier Field", cost=3_000, units=5, tier="good")
    f_minimal = _make_field("M", "Minimal Tier Field", cost=3_000, units=10, tier="minimal")

    # Tier restriction excludes "good" tier field when farm only has "minimal"
    res_tier = SharedResourceConfig(total_budget_inr=20_000, total_worker_hours=40, total_input_units=50, input_availability_tier="minimal")
    r1 = optimize_multi_field_allocation([f_good_only, f_minimal], res_tier)
    assert r1.optimal.selected_field_ids == ["M"]

    # Unit cap excludes minimal field when only 6 input units available
    res_units = SharedResourceConfig(total_budget_inr=20_000, total_worker_hours=40, total_input_units=6, input_availability_tier="good")
    r2 = optimize_multi_field_allocation([f_good_only, f_minimal], res_units)
    assert r2.optimal.selected_field_ids == ["G"]


def test_zero_budget_and_no_feasible_active_intervention():
    demo = get_multi_field_demo_scenario()
    zero_res = SharedResourceConfig(total_budget_inr=0.0, total_worker_hours=24.0, total_input_units=20.0, input_availability_tier="good")
    result = optimize_multi_field_allocation(demo["fields"], zero_res)
    assert result.no_feasible_active_intervention is True
    assert result.optimal.selected_field_ids == []
    assert result.optimal.total_intervention_cost == 0.0
    assert result.optimal.total_net_savings == 0.0
    assert result.optimal.remaining_budget == 0.0


def test_dynamic_budget_changes_update_optimal_selection():
    demo = get_multi_field_demo_scenario()
    # At ₹10,000 budget, Field B alone (₹50,000 net savings) beats A (₹18,000) and C (₹10,000)
    r_10k = optimize_multi_field_allocation(
        demo["fields"],
        demo["resources"].model_copy(update={"total_budget_inr": 10_000.0}),
    )
    assert r_10k.optimal.selected_field_ids == ["FIELD-B"]

    # At ₹15,000 budget, {B, C} wins (₹60,000 net savings)
    r_15k = optimize_multi_field_allocation(
        demo["fields"],
        demo["resources"].model_copy(update={"total_budget_inr": 15_000.0}),
    )
    assert set(r_15k.optimal.selected_field_ids) == {"FIELD-B", "FIELD-C"}

    # At ₹25,000 budget with sufficient labour/inputs, ALL three fields {A, B, C} are selected
    r_25k = optimize_multi_field_allocation(
        demo["fields"],
        SharedResourceConfig(total_budget_inr=25_000.0, total_worker_hours=40.0, total_input_units=30.0, input_availability_tier="good"),
    )
    assert set(r_25k.optimal.selected_field_ids) == {"FIELD-A", "FIELD-B", "FIELD-C"}
    assert r_25k.optimal.total_net_savings == pytest.approx(78_000.0)


def test_negative_net_savings_not_selected_by_optimizer():
    # Exposure = 10,000; Baseline loss = 2,000; Avoided = 1,000; Cost = 8,000 -> Net savings = -7,000
    f_bad = _make_field(
        "NEG",
        "Overpriced Field",
        total_acres=5.0,
        affected_acres=0.5,
        expected_revenue=100_000.0,
        loss_rate=0.20,
        cost=8_000.0,
        effectiveness=0.50,
    )
    res = SharedResourceConfig(total_budget_inr=20_000, total_worker_hours=20, total_input_units=20, input_availability_tier="good")
    result = optimize_multi_field_allocation([f_bad], res)
    assert result.has_negative_savings_candidates is True
    assert result.optimal.selected_field_ids == []
    assert result.field_evaluations[0].net_savings_if_treated < 0


def test_field_addition_removal_and_mvp_limit():
    demo = get_multi_field_demo_scenario()
    fields = list(demo["fields"])
    extra = _make_field("FIELD-D", "Field D — Chilli", crop="Chilli", cost=4_000, hours=4, units=3, expected_revenue=160_000, affected_acres=2.0)
    fields.append(extra)
    r_added = optimize_multi_field_allocation(fields, demo["resources"])
    assert len(r_added.field_evaluations) == 4

    # Remove Field B and confirm optimizer adapts immediately
    fields_without_b = [f for f in fields if f.field_id != "FIELD-B"]
    r_removed = optimize_multi_field_allocation(fields_without_b, demo["resources"])
    assert len(r_removed.field_evaluations) == 3
    assert "FIELD-B" not in r_removed.optimal.selected_field_ids

    # Exceeding MAX_OPTIMIZER_FIELDS raises explicit ValueError
    too_many = [_make_field(f"F{i}", f"Field {i}") for i in range(MAX_OPTIMIZER_FIELDS + 1)]
    with pytest.raises(ValueError):
        optimize_multi_field_allocation(too_many, demo["resources"])
