"""Deterministic multi-field shared resource optimization engine.

Reuses `financial_engine.calculate_scenario_metrics` so single-field and multi-field
financial logic share one single source of truth. Uses exact exhaustive combination
search via `itertools.combinations` (capped at MAX_OPTIMIZER_FIELDS for predictable
interactive performance in the MVP).
"""

from __future__ import annotations

import itertools

from config import MAX_OPTIMIZER_FIELDS, format_inr
from financial_engine import calculate_scenario_metrics
from schemas import (
    AllocationStrategyResult,
    FieldEvaluation,
    FieldRecord,
    MultiFieldOptimizationResult,
    SharedResourceConfig,
)

_INPUT_TIER_ORDER = {
    "none": 0,
    "minimal": 1,
    "moderate": 2,
    "good": 3,
}

_SEVERITY_PRIORITY = {
    "high": 0,
    "moderate": 1,
    "low": 2,
    "unknown": 3,
}


def evaluate_field(field: FieldRecord, resources: SharedResourceConfig) -> FieldEvaluation:
    """Evaluate one field using the existing deterministic financial engine."""
    metrics = calculate_scenario_metrics(
        expected_total_revenue=field.expected_revenue_inr,
        total_farm_acres=field.total_acres,
        affected_acres=field.affected_acres,
        loss_rate=field.loss_rate,
        intervention_cost=field.intervention_cost_inr,
        effectiveness=field.effectiveness,
        available_budget=resources.total_budget_inr,
    )
    loss_avoided = metrics.baseline_potential_loss - metrics.residual_potential_loss
    input_tier_ok = _INPUT_TIER_ORDER[field.required_input_tier] <= _INPUT_TIER_ORDER[resources.input_availability_tier]

    return FieldEvaluation(
        field=field,
        affected_area_fraction=metrics.affected_area_fraction,
        estimated_revenue_exposure=metrics.estimated_revenue_exposure,
        baseline_potential_loss=metrics.baseline_potential_loss,
        intervention_cost=metrics.intervention_cost,
        residual_loss_if_treated=metrics.residual_potential_loss,
        loss_avoided_if_treated=round(loss_avoided, 2),
        net_savings_if_treated=metrics.net_potential_savings,
        roi_percentage=metrics.roi_percentage,
        input_tier_feasible=input_tier_ok,
    )


def _summarize_selection(
    strategy_id: str,
    strategy_name: str,
    description: str,
    selected_evals: list[FieldEvaluation],
    all_evals: list[FieldEvaluation],
    resources: SharedResourceConfig,
    rationale: str,
) -> AllocationStrategyResult:
    selected_ids = {ev.field.field_id for ev in selected_evals}
    deferred_evals = [ev for ev in all_evals if ev.field.field_id not in selected_ids]

    total_baseline = sum(ev.baseline_potential_loss for ev in all_evals)
    total_cost = sum(ev.intervention_cost for ev in selected_evals)
    total_avoided = sum(ev.loss_avoided_if_treated for ev in selected_evals)
    # Residual loss across ALL fields = residual loss on treated fields + full baseline loss on untreated fields
    total_residual = sum(ev.residual_loss_if_treated for ev in selected_evals) + sum(
        ev.baseline_potential_loss for ev in deferred_evals
    )
    total_net_savings = total_avoided - total_cost
    alloc_hours = sum(ev.field.required_worker_hours for ev in selected_evals)
    alloc_inputs = sum(ev.field.required_input_units for ev in selected_evals)

    urgent_deferred = [
        ev.field.field_name
        for ev in deferred_evals
        if ev.field.expert_review_required or ev.field.urgency == "urgent_expert_review"
    ]

    return AllocationStrategyResult(
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        description=description,
        selected_field_ids=[ev.field.field_id for ev in selected_evals],
        selected_field_names=[ev.field.field_name for ev in selected_evals],
        deferred_field_ids=[ev.field.field_id for ev in deferred_evals],
        deferred_field_names=[ev.field.field_name for ev in deferred_evals],
        total_baseline_loss=round(total_baseline, 2),
        total_intervention_cost=round(total_cost, 2),
        total_loss_avoided=round(total_avoided, 2),
        total_residual_loss=round(total_residual, 2),
        total_net_savings=round(total_net_savings, 2),
        allocated_worker_hours=round(alloc_hours, 2),
        remaining_worker_hours=round(resources.total_worker_hours - alloc_hours, 2),
        allocated_input_units=round(alloc_inputs, 2),
        remaining_input_units=round(resources.total_input_units - alloc_inputs, 2),
        remaining_budget=round(resources.total_budget_inr - total_cost, 2),
        urgent_deferred_fields=urgent_deferred,
        rationale=rationale,
    )


def _is_subset_feasible(subset: tuple[FieldEvaluation, ...] | list[FieldEvaluation], resources: SharedResourceConfig) -> bool:
    eps = 1e-6
    cost = sum(ev.intervention_cost for ev in subset)
    hours = sum(ev.field.required_worker_hours for ev in subset)
    units = sum(ev.field.required_input_units for ev in subset)
    if cost > resources.total_budget_inr + eps:
        return False
    if hours > resources.total_worker_hours + eps:
        return False
    if units > resources.total_input_units + eps:
        return False
    if any(not ev.input_tier_feasible for ev in subset):
        return False
    return True


def _greedy_allocate(
    ordered_evals: list[FieldEvaluation],
    resources: SharedResourceConfig,
    require_positive_savings: bool = False,
) -> list[FieldEvaluation]:
    selected: list[FieldEvaluation] = []
    for ev in ordered_evals:
        if ev.baseline_potential_loss <= 0 and ev.intervention_cost == 0:
            continue
        if require_positive_savings and ev.net_savings_if_treated <= 0:
            continue
        if not ev.input_tier_feasible:
            continue
        candidate = selected + [ev]
        if _is_subset_feasible(candidate, resources):
            selected.append(ev)
    return selected


def optimize_multi_field_allocation(
    fields: list[FieldRecord],
    resources: SharedResourceConfig,
) -> MultiFieldOptimizationResult:
    """Find the feasible subset of field interventions maximizing total estimated net savings.

    Uses exact exhaustive subset evaluation via `itertools.combinations` up to MAX_OPTIMIZER_FIELDS.
    """
    if len(fields) > MAX_OPTIMIZER_FIELDS:
        raise ValueError(
            f"Exhaustive MVP optimizer supports up to {MAX_OPTIMIZER_FIELDS} fields at once "
            f"(received {len(fields)}). Remove or consolidate fields to run exact search."
        )

    evaluations = [evaluate_field(f, resources) for f in fields]
    negative_candidates = [ev for ev in evaluations if ev.intervention_cost > 0 and ev.net_savings_if_treated < 0]

    # Exact exhaustive combination search over eligible active-intervention candidates
    candidates = [ev for ev in evaluations if ev.input_tier_feasible and ev.baseline_potential_loss > 0]
    best_subset: tuple[FieldEvaluation, ...] = ()
    best_key: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (net_savings, loss_avoided, -cost)
    combos_checked = 0

    for r in range(0, len(candidates) + 1):
        for subset in itertools.combinations(candidates, r):
            combos_checked += 1
            if not _is_subset_feasible(subset, resources):
                continue
            net_sav = round(sum(ev.net_savings_if_treated for ev in subset), 6)
            avoided = round(sum(ev.loss_avoided_if_treated for ev in subset), 6)
            cost = round(sum(ev.intervention_cost for ev in subset), 6)
            key = (net_sav, avoided, -cost)
            if key > best_key:
                best_key = key
                best_subset = subset

    selected_opt = list(best_subset)
    no_feasible_active = len(selected_opt) == 0

    if not evaluations:
        opt_rationale = "No fields added yet. Add one or more fields to compute resource allocation."
    elif no_feasible_active:
        opt_rationale = (
            "No active intervention combination yields positive net savings within the current shared "
            f"budget ({format_inr(resources.total_budget_inr)}), labour ({resources.total_worker_hours:.1f} hrs), "
            f"and input constraints ({resources.total_input_units:.1f} units)."
        )
    else:
        names_str = ", ".join(ev.field.field_name for ev in selected_opt)
        opt_rationale = (
            f"Exact evaluation of {combos_checked} feasible/infeasible subset(s) selected [{names_str}] "
            f"to maximize total estimated net savings ({format_inr(best_key[0], show_sign=True)}) while staying "
            f"within {format_inr(resources.total_budget_inr)} budget, {resources.total_worker_hours:.1f} worker-hours, "
            f"and {resources.total_input_units:.1f} input units."
        )

    optimal = _summarize_selection(
        strategy_id="optimized",
        strategy_name="Optimized Allocation",
        description="Exact combination search maximizing total estimated net savings under all shared constraints.",
        selected_evals=selected_opt,
        all_evals=evaluations,
        resources=resources,
        rationale=opt_rationale,
    )

    # Fair comparison strategies under IDENTICAL constraints and assumptions
    no_intervention = _summarize_selection(
        strategy_id="none",
        strategy_name="No Intervention",
        description="Comparison baseline: spend ₹0 on active interventions and absorb estimated baseline loss.",
        selected_evals=[],
        all_evals=evaluations,
        resources=resources,
        rationale="Zero upfront spend; full baseline potential loss remains unmitigated.",
    )

    sev_ordered = sorted(
        evaluations,
        key=lambda ev: (_SEVERITY_PRIORITY.get(ev.field.visible_severity, 3), -ev.baseline_potential_loss),
    )
    sev_selected = _greedy_allocate(sev_ordered, resources, require_positive_savings=False)
    severity_first = _summarize_selection(
        strategy_id="severity_first",
        strategy_name="Highest Visible Severity First",
        description="Heuristic triage: allocate resources to the highest visible-severity fields first.",
        selected_evals=sev_selected,
        all_evals=evaluations,
        resources=resources,
        rationale=(
            f"Prioritizes visually severe fields greedily until constraints fill; selected "
            f"{', '.join(ev.field.field_name for ev in sev_selected) or 'no fields'}."
        ),
    )

    cost_ordered = sorted(
        evaluations,
        key=lambda ev: (ev.intervention_cost, -ev.net_savings_if_treated),
    )
    cost_selected = _greedy_allocate(cost_ordered, resources, require_positive_savings=False)
    lowest_cost = _summarize_selection(
        strategy_id="lowest_cost_first",
        strategy_name="Lowest Intervention Cost First",
        description="Heuristic budget-stretch: fund the cheapest field interventions first.",
        selected_evals=cost_selected,
        all_evals=evaluations,
        resources=resources,
        rationale=(
            f"Funds lowest-cost fields first to cover count over value; selected "
            f"{', '.join(ev.field.field_name for ev in cost_selected) or 'no fields'}."
        ),
    )

    urgent_safeguard: str | None = None
    if optimal.urgent_deferred_fields:
        joined = ", ".join(optimal.urgent_deferred_fields)
        urgent_safeguard = (
            f"Urgent Expert Assessment Override Guardrail: Field(s) [{joined}] are flagged for urgent or mandatory "
            "expert review but were not financially selected under current constraints. Do NOT delay qualified "
            "agronomist / KVK inspection simply because another combination maximizes net financial savings."
        )

    scalability_note = (
        f"Exact subset optimization evaluated {combos_checked} combination(s) across {len(fields)} field(s). "
        f"MVP exact search supports up to {MAX_OPTIMIZER_FIELDS} fields (2^{MAX_OPTIMIZER_FIELDS} = 4,096 subsets); "
        "larger enterprise portfolios would transition to mixed-integer linear programming (MILP)."
    )

    return MultiFieldOptimizationResult(
        field_evaluations=evaluations,
        optimal=optimal,
        strategy_comparisons=[no_intervention, severity_first, lowest_cost, optimal],
        combinations_evaluated=combos_checked,
        no_feasible_active_intervention=no_feasible_active,
        has_negative_savings_candidates=len(negative_candidates) > 0,
        scalability_note=scalability_note,
        urgent_safeguard_note=urgent_safeguard,
    )
