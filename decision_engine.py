"""Budget-aware, resource-constrained intervention scenario ranking engine."""

from __future__ import annotations

from dataclasses import dataclass

from config import format_inr
from financial_engine import evaluate_scenario
from schemas import (
    CropAssessment,
    FarmProfile,
    FinancialAssumptions,
    ScenarioInput,
    ScenarioResult,
)


_INPUT_LEVEL_RANK = {
    "none": 0,
    "minimal": 1,
    "moderate": 2,
    "full": 3,
}


def _available_input_rank(input_availability: str) -> int:
    text = (input_availability or "").lower()
    if text.startswith("good"):
        return 3
    if text.startswith("moderate"):
        return 2
    if text.startswith("limited"):
        return 1
    if text.startswith("none"):
        return 0
    return 2


def default_scenarios_for_farm(
    farm: FarmProfile,
    assessment: CropAssessment,
) -> list[ScenarioInput]:
    """Generate realistic, editable financial planning scenarios scaled to farm acreage."""
    affected = max(0.0, farm.affected_acres)
    total = max(0.1, farm.total_farm_acres)
    is_healthy_or_invalid = assessment.assessment_status in ("healthy", "invalid_image")

    # Planning cost benchmarks per acre (editable by the user; NOT agronomic prescriptions)
    base_affected = max(affected, 0.5) if not is_healthy_or_invalid else 0.0
    targeted_cost = round(min(max(1200.0, base_affected * 3500.0), max(4500.0, farm.expected_revenue_inr * 0.08)) / 100.0) * 100.0
    broader_cost = round(min(max(3000.0, max(affected, total * 0.35) * 4200.0), max(12000.0, farm.expected_revenue_inr * 0.16)) / 100.0) * 100.0
    intensive_cost = round(min(max(6500.0, total * 5200.0), max(24000.0, farm.expected_revenue_inr * 0.25)) / 100.0) * 100.0

    # Ensure strictly distinct sensible tiers when non-healthy
    if is_healthy_or_invalid:
        targeted_cost = 500.0
        broader_cost = 2500.0
        intensive_cost = 6000.0
    else:
        if broader_cost <= targeted_cost:
            broader_cost = targeted_cost + 2000.0
        if intensive_cost <= broader_cost:
            intensive_cost = broader_cost + 4000.0

    return [
        ScenarioInput(
            scenario_id="no_intervention",
            name="No Immediate Intervention (Monitor)",
            description=(
                "Financial comparison baseline: spend ₹0 on active intervention while continuing visual monitoring."
            ),
            intervention_cost_inr=0.0,
            effectiveness=0.0,
            required_workers=0,
            requires_inputs_level="none",
            resource_requirements="Minimal routine scouting only; no additional inputs.",
            uncertainties=(
                "If a disease is present and spreads rapidly, actual losses may exceed the assumed loss band."
            ),
            is_baseline=True,
        ),
        ScenarioInput(
            scenario_id="targeted",
            name="Expert Inspection & Targeted Action",
            description=(
                "Prioritize agronomist/KVK verification and budget only for localized action on reported affected patches."
            ),
            intervention_cost_inr=targeted_cost,
            effectiveness=0.55 if not is_healthy_or_invalid else 0.0,
            required_workers=1,
            requires_inputs_level="minimal",
            resource_requirements="At least 1 worker and minimal local supplies / inspection access.",
            uncertainties=(
                "Effectiveness assumes the condition is localized and confirmed early before wider spread."
            ),
        ),
        ScenarioInput(
            scenario_id="broader",
            name="Broader Field Intervention",
            description=(
                "Expand verified protective/corrective coverage beyond visibly affected rows to reduce spread risk."
            ),
            intervention_cost_inr=broader_cost,
            effectiveness=0.72 if not is_healthy_or_invalid else 0.0,
            required_workers=2,
            requires_inputs_level="moderate",
            resource_requirements="At least 2 workers and moderate local input availability.",
            uncertainties=(
                "Requires timely supplier access and confirmation that broader coverage is agronomically warranted."
            ),
        ),
        ScenarioInput(
            scenario_id="intensive",
            name="Intensive Intervention",
            description=(
                "Comprehensive high-effort response across most or all farm acreage after expert confirmation."
            ),
            intervention_cost_inr=intensive_cost,
            effectiveness=0.82 if not is_healthy_or_invalid else 0.0,
            required_workers=3,
            requires_inputs_level="full",
            resource_requirements="At least 3 workers and full local input availability.",
            uncertainties=(
                "Higher upfront cost can reduce net savings if affected area is small or the suspected disease is unconfirmed."
            ),
        ),
    ]


@dataclass
class DecisionSummary:
    """Outcome of budget-aware scenario evaluation and ranking."""

    results: list[ScenarioResult]
    recommended: ScenarioResult | None
    headline: str
    rationale: str
    trade_offs: list[str]
    no_active_affordable: bool
    urgent_advisory_note: str | None


def evaluate_and_rank_scenarios(
    scenarios: list[ScenarioInput],
    farm: FarmProfile,
    assumptions: FinancialAssumptions,
    assessment: CropAssessment,
) -> DecisionSummary:
    """Evaluate budget & resource feasibility and rank feasible scenarios by lowest total impact."""
    available_input_lvl = _available_input_rank(farm.input_availability)
    evaluated: list[ScenarioResult] = []

    for sc in scenarios:
        low, base, high = evaluate_scenario(sc, farm, assumptions)
        reasons: list[str] = []

        affordable = sc.intervention_cost_inr <= farm.available_budget_inr + 1e-6
        if not affordable:
            shortfall = sc.intervention_cost_inr - farm.available_budget_inr
            reasons.append(
                f"Exceeds available budget by {format_inr(shortfall)} "
                f"(cost {format_inr(sc.intervention_cost_inr)} vs budget {format_inr(farm.available_budget_inr)})."
            )

        resource_ok = True
        if sc.required_workers > farm.available_workers:
            resource_ok = False
            reasons.append(
                f"Requires {sc.required_workers} worker(s); {farm.available_workers} reported available."
            )
        if _INPUT_LEVEL_RANK[sc.requires_inputs_level] > available_input_lvl:
            resource_ok = False
            reasons.append(
                f"Requires '{sc.requires_inputs_level}' input access; current availability may constrain timely execution."
            )

        feasible = affordable and resource_ok
        if feasible:
            status_label = "Feasible"
        elif not affordable and not resource_ok:
            status_label = "Over Budget & Resource Constrained"
        elif not affordable:
            status_label = "Over Budget"
        else:
            status_label = "Resource Constrained"

        evaluated.append(
            ScenarioResult(
                scenario=sc,
                low=low,
                base=base,
                high=high,
                affordable=affordable,
                resource_feasible=resource_ok,
                feasible=feasible,
                feasibility_status=status_label,
                infeasibility_reasons=reasons,
                rank=None,
            )
        )

    feasible_list = [r for r in evaluated if r.feasible]
    # Rank by lowest total financial impact (base case), tie-break by lower cost, then baseline first
    feasible_list.sort(
        key=lambda r: (
            r.base.total_financial_impact,
            r.base.intervention_cost,
            0 if r.scenario.is_baseline else 1,
        )
    )
    for idx, item in enumerate(feasible_list, start=1):
        item.rank = idx

    # Keep display order deterministic: ranked feasible first, then infeasible by lowest total impact
    infeasible_list = sorted(
        [r for r in evaluated if not r.feasible],
        key=lambda r: (r.base.total_financial_impact, r.base.intervention_cost),
    )
    ordered_results = feasible_list + infeasible_list

    recommended = feasible_list[0] if feasible_list else None
    active_feasible = [r for r in feasible_list if not r.scenario.is_baseline]
    active_affordable = [r for r in evaluated if not r.scenario.is_baseline and r.affordable]
    no_active_affordable = len(active_affordable) == 0

    urgent_note: str | None = None
    if assessment.recommended_urgency in ("urgent_expert_review", "prompt_expert_review"):
        urgent_note = (
            "Urgency Safeguard: Even if a zero-cost baseline ranks low on immediate expenditure, "
            "do NOT delay qualified agricultural expert inspection when symptoms appear moderate, high, "
            "or rapidly spreading. Early verification helps avoid larger downstream losses."
        )

    # Healthy crop messaging
    if assessment.assessment_status == "healthy":
        baseline = next((r for r in feasible_list if r.scenario.is_baseline), recommended)
        return DecisionSummary(
            results=ordered_results,
            recommended=baseline,
            headline="No Active Intervention Recommended (Healthy Visual Screening)",
            rationale=(
                "No visible disease symptoms were observed in the uploaded image. "
                "Routine monitoring (₹0 intervention spend) avoids unnecessary expenditure while preserving your full budget."
            ),
            trade_offs=[
                "Keep budget reserved for routine scouting or future localized issues.",
                "Re-scan if new spots, wilting, or discoloration appear across the plot.",
            ],
            no_active_affordable=False,
            urgent_advisory_note=None,
        )

    if assessment.assessment_status == "invalid_image":
        baseline = next((r for r in feasible_list if r.scenario.is_baseline), recommended)
        return DecisionSummary(
            results=ordered_results,
            recommended=baseline,
            headline="Defer Spending — Resubmit a Clear Crop Image First",
            rationale=(
                "Because the submitted image could not be reliably evaluated, financial intervention "
                "commitments should wait until a clearer photo or in-person inspection is completed."
            ),
            trade_offs=[
                "Retaking a clear photo costs ₹0 and prevents misallocated farm expenditure.",
            ],
            no_active_affordable=False,
            urgent_advisory_note=None,
        )

    if recommended is None:
        return DecisionSummary(
            results=ordered_results,
            recommended=None,
            headline="No Feasible Scenario Found Under Current Constraints",
            rationale=(
                "No scenario met both budget and resource constraints. Consider using low-cost government "
                "extension support (e.g., KVK advisory) and adjusting scenario assumptions."
            ),
            trade_offs=[],
            no_active_affordable=True,
            urgent_advisory_note=urgent_note,
        )

    # Build explanation and trade-offs dynamically from calculated metrics
    if recommended.scenario.is_baseline:
        if no_active_affordable:
            headline = f"Budget Constraint: Only Monitoring Baseline Fits ({format_inr(farm.available_budget_inr)} Budget)"
            rationale = (
                f"None of the active intervention scenarios fit within your available budget of "
                f"{format_inr(farm.available_budget_inr)}. Prioritize free or low-cost expert assessment "
                f"(such as a local Krishi Vigyan Kendra or agricultural extension officer) and document affected rows "
                f"before seeking micro-credit, cooperative support, or staged intervention."
            )
        elif not active_feasible:
            headline = "Resource Constraint: Active Scenarios Exceed Available Workforce or Inputs"
            rationale = (
                "No active intervention currently fits both your reported workforce and input availability. "
                "Start with low-cost expert verification while checking whether temporary labour or local inputs "
                "can be arranged if disease is confirmed."
            )
        else:
            headline = f"Lowest Estimated Financial Impact: {recommended.scenario.name}"
            rationale = (
                f"Under the current editable assumptions, '{recommended.scenario.name}' produces the lowest "
                f"estimated total financial impact ({format_inr(recommended.base.total_financial_impact)}). "
                f"Active scenarios currently cost more than the base-case loss reduction they are assumed to achieve."
            )
    else:
        headline = f"Top Ranked Feasible Scenario: {recommended.scenario.name}"
        roi_str = (
            f"{recommended.base.roi_percentage:.0f}%"
            if recommended.base.roi_percentage is not None
            else "N/A"
        )
        rationale = (
            f"'{recommended.scenario.name}' ranks #1 among feasible scenarios because it delivers the lowest "
            f"estimated total financial impact ({format_inr(recommended.base.total_financial_impact)} = "
            f"{format_inr(recommended.base.intervention_cost)} cost + {format_inr(recommended.base.residual_potential_loss)} "
            f"residual loss). That yields {format_inr(recommended.base.net_potential_savings, show_sign=True)} "
            f"in net potential savings vs. doing nothing (est. ROI: {roi_str}), leaving "
            f"{format_inr(recommended.base.remaining_budget)} in remaining budget."
        )

    trade_offs: list[str] = []
    for alt in ordered_results:
        if recommended and alt.scenario.scenario_id == recommended.scenario.scenario_id:
            continue
        if alt.feasible:
            delta_impact = alt.base.total_financial_impact - recommended.base.total_financial_impact
            trade_offs.append(
                f"{alt.scenario.name} (Feasible, Rank #{alt.rank}): "
                f"{format_inr(alt.base.intervention_cost)} cost, "
                f"{format_inr(abs(delta_impact))} {'higher' if delta_impact >= 0 else 'lower'} total impact "
                f"than #1; High-loss impact = {format_inr(alt.high.total_financial_impact)}."
            )
        else:
            reason_summary = " ".join(alt.infeasibility_reasons)
            trade_offs.append(f"{alt.scenario.name} (Not Feasible): {reason_summary}")

    return DecisionSummary(
        results=ordered_results,
        recommended=recommended,
        headline=headline,
        rationale=rationale,
        trade_offs=trade_offs,
        no_active_affordable=no_active_affordable,
        urgent_advisory_note=urgent_note,
    )
