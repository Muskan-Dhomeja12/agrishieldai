"""Deterministic financial impact engine and Plotly charts (no LLM math)."""

from __future__ import annotations

import math
from typing import Optional

import plotly.graph_objects as go

from config import DEFAULT_LOSS_RATES_BY_SEVERITY, format_inr
from schemas import (
    AllocationStrategyResult,
    CropAssessment,
    FarmProfile,
    FieldEvaluation,
    FinancialAssumptions,
    MultiFieldOptimizationResult,
    ScenarioInput,
    ScenarioMetrics,
    ScenarioResult,
)


def default_assumptions_for_assessment(assessment: CropAssessment) -> FinancialAssumptions:
    """Return editable low/base/high affected-area loss rate assumptions."""
    if assessment.assessment_status in ("healthy", "invalid_image"):
        return FinancialAssumptions(loss_rate_low=0.0, loss_rate_base=0.0, loss_rate_high=0.0)
    band = DEFAULT_LOSS_RATES_BY_SEVERITY.get(
        assessment.visible_severity,
        DEFAULT_LOSS_RATES_BY_SEVERITY["unknown"],
    )
    return FinancialAssumptions(
        loss_rate_low=band["low"],
        loss_rate_base=band["base"],
        loss_rate_high=band["high"],
    )


def calculate_scenario_metrics(
    expected_total_revenue: float,
    total_farm_acres: float,
    affected_acres: float,
    loss_rate: float,
    intervention_cost: float,
    effectiveness: float,
    available_budget: float,
) -> ScenarioMetrics:
    """Compute transparent deterministic financial metrics for one scenario and loss rate.

    Formulas:
      Affected Area Fraction = Affected Acreage / Total Farm Acreage
      Estimated Revenue Exposure = Expected Total Revenue * Affected Area Fraction
      Baseline Potential Loss = Estimated Revenue Exposure * Loss Rate Within Affected Area
      Residual Potential Loss = Baseline Potential Loss * (1 - Effectiveness)
      Total Financial Impact = Intervention Cost + Residual Potential Loss
      Net Potential Savings = Baseline Potential Loss - Total Financial Impact
      Remaining Budget = Available Budget - Intervention Cost
      Estimated Revenue Retained = Expected Total Revenue - Residual Potential Loss
      ROI Percentage = Net Potential Savings / Intervention Cost * 100 (None if cost == 0)
    """
    for label, value in (
        ("Expected total revenue", expected_total_revenue),
        ("Total farm acreage", total_farm_acres),
        ("Affected acreage", affected_acres),
        ("Loss rate", loss_rate),
        ("Intervention cost", intervention_cost),
        ("Intervention effectiveness", effectiveness),
        ("Available budget", available_budget),
    ):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number.")
    if total_farm_acres <= 0:
        raise ValueError("Total farm acreage must be greater than zero.")
    if affected_acres < 0 or affected_acres > total_farm_acres:
        raise ValueError("Affected acreage must be between 0 and total farm acreage.")
    if expected_total_revenue < 0:
        raise ValueError("Expected total revenue cannot be negative.")
    if available_budget < 0:
        raise ValueError("Available budget cannot be negative.")
    if intervention_cost < 0:
        raise ValueError("Intervention cost cannot be negative.")
    if not (0.0 <= loss_rate <= 1.0):
        raise ValueError("Loss rate must be between 0% and 100% (0.0 to 1.0).")
    if not (0.0 <= effectiveness <= 1.0):
        raise ValueError("Intervention effectiveness must be between 0% and 100% (0.0 to 1.0).")

    affected_fraction = affected_acres / total_farm_acres
    revenue_exposure = expected_total_revenue * affected_fraction
    baseline_loss = revenue_exposure * loss_rate
    residual_loss = baseline_loss * (1.0 - effectiveness)
    total_impact = intervention_cost + residual_loss
    net_savings = baseline_loss - total_impact
    remaining_budget = available_budget - intervention_cost
    # Clamp only against negative impossible revenue if edge inputs exceed total revenue; never hide loss
    revenue_retained = max(0.0, expected_total_revenue - residual_loss)

    roi_pct: Optional[float]
    if intervention_cost == 0:
        roi_pct = None
    else:
        roi_pct = (net_savings / intervention_cost) * 100.0

    return ScenarioMetrics(
        expected_total_revenue=round(expected_total_revenue, 2),
        affected_area_fraction=round(affected_fraction, 6),
        estimated_revenue_exposure=round(revenue_exposure, 2),
        loss_rate=round(loss_rate, 6),
        baseline_potential_loss=round(baseline_loss, 2),
        intervention_cost=round(intervention_cost, 2),
        effectiveness=round(effectiveness, 6),
        residual_potential_loss=round(residual_loss, 2),
        total_financial_impact=round(total_impact, 2),
        net_potential_savings=round(net_savings, 2),
        remaining_budget=round(remaining_budget, 2),
        estimated_revenue_retained=round(revenue_retained, 2),
        roi_percentage=round(roi_pct, 2) if roi_pct is not None else None,
    )


def evaluate_scenario(
    scenario: ScenarioInput,
    farm: FarmProfile,
    assumptions: FinancialAssumptions,
) -> tuple[ScenarioMetrics, ScenarioMetrics, ScenarioMetrics]:
    """Evaluate a scenario across low, base, and high loss rate assumptions."""
    low = calculate_scenario_metrics(
        expected_total_revenue=farm.expected_revenue_inr,
        total_farm_acres=farm.total_farm_acres,
        affected_acres=farm.affected_acres,
        loss_rate=assumptions.loss_rate_low,
        intervention_cost=scenario.intervention_cost_inr,
        effectiveness=scenario.effectiveness,
        available_budget=farm.available_budget_inr,
    )
    base = calculate_scenario_metrics(
        expected_total_revenue=farm.expected_revenue_inr,
        total_farm_acres=farm.total_farm_acres,
        affected_acres=farm.affected_acres,
        loss_rate=assumptions.loss_rate_base,
        intervention_cost=scenario.intervention_cost_inr,
        effectiveness=scenario.effectiveness,
        available_budget=farm.available_budget_inr,
    )
    high = calculate_scenario_metrics(
        expected_total_revenue=farm.expected_revenue_inr,
        total_farm_acres=farm.total_farm_acres,
        affected_acres=farm.affected_acres,
        loss_rate=assumptions.loss_rate_high,
        intervention_cost=scenario.intervention_cost_inr,
        effectiveness=scenario.effectiveness,
        available_budget=farm.available_budget_inr,
    )
    return low, base, high


def build_cost_and_impact_chart(results: list[ScenarioResult]) -> go.Figure:
    """Bar chart comparing Intervention Cost, Residual Potential Loss, and Total Financial Impact (Base)."""
    names = [r.scenario.name for r in results]
    costs = [r.base.intervention_cost for r in results]
    residual = [r.base.residual_potential_loss for r in results]
    totals = [r.base.total_financial_impact for r in results]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Intervention Cost",
            x=names,
            y=costs,
            marker_color="#0f766e",
            hovertemplate="%{x}<br>Intervention Cost: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Residual Potential Loss",
            x=names,
            y=residual,
            marker_color="#d97706",
            hovertemplate="%{x}<br>Residual Loss: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Total Financial Impact",
            x=names,
            y=totals,
            mode="markers+text",
            marker=dict(size=11, color="#991b1b", symbol="diamond"),
            text=[format_inr(t) for t in totals],
            textposition="top center",
            textfont=dict(size=10.5, color="#7f1d1d"),
            hovertemplate="%{x}<br>Total Impact: ₹%{y:,.0f}<extra></extra>",
        )
    )

    fig.update_layout(
        barmode="stack",
        height=370,
        margin=dict(l=16, r=16, t=44, b=68),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#faf9f6",
        title=dict(text="Total Financial Impact Breakdown (Base Loss Scenario)", font=dict(size=13.5, color="#14532d")),
        yaxis=dict(title="Amount (INR ₹)", gridcolor="#e2e8f0", tickprefix="₹"),
        xaxis=dict(tickangle=-12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5),
    )
    return fig


def build_revenue_retained_chart(results: list[ScenarioResult]) -> go.Figure:
    """Horizontal/bar chart comparing Estimated Revenue Retained (NOT net profit)."""
    names = [r.scenario.name for r in results]
    retained = [r.base.estimated_revenue_retained for r in results]
    colors = [
        "#15803d" if r.rank == 1 else ("#0284c7" if r.feasible else "#94a3b8")
        for r in results
    ]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=retained,
            marker_color=colors,
            text=[format_inr(v) for v in retained],
            textposition="outside",
            hovertemplate="%{x}<br>Est. Revenue Retained: ₹%{y:,.0f}<extra></extra>",
        )
    )
    max_rev = max([r.base.expected_total_revenue for r in results] + [1.0])
    fig.update_layout(
        height=340,
        margin=dict(l=16, r=16, t=44, b=68),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#faf9f6",
        title=dict(
            text="Estimated Revenue Retained — Base Case (Before Full Farm Costs)",
            font=dict(size=13.5, color="#14532d"),
        ),
        yaxis=dict(title="Est. Revenue Retained (INR ₹)", gridcolor="#e2e8f0", tickprefix="₹", range=[0, max_rev * 1.18]),
        xaxis=dict(tickangle=-12),
        showlegend=False,
    )
    return fig


def build_sensitivity_chart(results: list[ScenarioResult]) -> go.Figure:
    """Grouped bar chart showing Low, Base, and High total financial impact across scenarios."""
    names = [r.scenario.name for r in results]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Low Loss Rate",
            x=names,
            y=[r.low.total_financial_impact for r in results],
            marker_color="#22c55e",
            hovertemplate="%{x}<br>Low Total Impact: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Base Loss Rate",
            x=names,
            y=[r.base.total_financial_impact for r in results],
            marker_color="#d97706",
            hovertemplate="%{x}<br>Base Total Impact: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="High Loss Rate",
            x=names,
            y=[r.high.total_financial_impact for r in results],
            marker_color="#dc2626",
            hovertemplate="%{x}<br>High Total Impact: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=350,
        margin=dict(l=16, r=16, t=44, b=68),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        title=dict(
            text="Low / Base / High Total Financial Impact Sensitivity",
            font=dict(size=13.5, color="#12372A"),
        ),
        yaxis=dict(title="Total Financial Impact (INR ₹)", gridcolor="#E2E8F0", tickprefix="₹"),
        xaxis=dict(tickangle=-12),
        legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5),
    )
    return fig


# ---------------------------------------------------------------------------
# Multi-Field Executive Visualizations (Consistent AgriShield Palette)
# ---------------------------------------------------------------------------
def build_field_risk_comparison_chart(evals: list[FieldEvaluation]) -> go.Figure:
    """Compare revenue exposure and baseline potential loss across fields."""
    names = [ev.field.field_name for ev in evals]
    exposure = [ev.estimated_revenue_exposure for ev in evals]
    baseline = [ev.baseline_potential_loss for ev in evals]
    sev_colors = [
        "#DC2626" if ev.field.visible_severity == "high"
        else ("#F59E0B" if ev.field.visible_severity == "moderate" else "#22C55E")
        for ev in evals
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Revenue Exposure",
            x=names,
            y=exposure,
            marker_color="#CBD5E1",
            hovertemplate="%{x}<br>Revenue Exposure: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Baseline Potential Loss",
            x=names,
            y=baseline,
            marker_color=sev_colors,
            text=[format_inr(v) for v in baseline],
            textposition="outside",
            hovertemplate="%{x}<br>Baseline Loss: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=16, r=16, t=46, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        title=dict(text="Field Risk Exposure vs. Baseline Potential Loss", font=dict(size=13.5, color="#12372A")),
        yaxis=dict(title="Amount (INR ₹)", gridcolor="#E8F3EB", tickprefix="₹"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def build_loss_vs_residual_chart(opt: MultiFieldOptimizationResult) -> go.Figure:
    """Compare baseline loss vs residual loss after optimal allocation for each field."""
    selected = set(opt.optimal.selected_field_ids)
    names = [ev.field.field_name for ev in opt.field_evaluations]
    baseline = [ev.baseline_potential_loss for ev in opt.field_evaluations]
    residual = [
        ev.residual_loss_if_treated if ev.field.field_id in selected else ev.baseline_potential_loss
        for ev in opt.field_evaluations
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline Potential Loss",
            x=names,
            y=baseline,
            marker_color="#DC2626",
            opacity=0.82,
            hovertemplate="%{x}<br>Baseline Loss: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Residual Loss (Post-Allocation)",
            x=names,
            y=residual,
            marker_color="#12372A",
            text=[format_inr(v) for v in residual],
            textposition="outside",
            hovertemplate="%{x}<br>Residual Loss: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=340,
        margin=dict(l=16, r=16, t=46, b=52),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        title=dict(text="Potential Loss vs. Residual Loss (Optimized Plan)", font=dict(size=13.5, color="#12372A")),
        yaxis=dict(title="Amount (INR ₹)", gridcolor="#E8F3EB", tickprefix="₹"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig


def build_budget_allocation_chart(opt: MultiFieldOptimizationResult) -> go.Figure:
    """Donut chart showing budget allocation across selected fields and remaining reserve."""
    selected = set(opt.optimal.selected_field_ids)
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    palette = ["#12372A", "#22C55E", "#0F766E", "#15803D", "#166534", "#047857"]

    for i, ev in enumerate(opt.field_evaluations):
        if ev.field.field_id in selected and ev.intervention_cost > 0:
            labels.append(ev.field.field_name)
            values.append(ev.intervention_cost)
            colors.append(palette[i % len(palette)])

    if opt.optimal.remaining_budget > 0 or not values:
        labels.append("Remaining Budget")
        values.append(max(0.0, opt.optimal.remaining_budget))
        colors.append("#CBD5E1")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                hovertemplate="%{label}: ₹%{value:,.0f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        height=340,
        margin=dict(l=16, r=16, t=46, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text="Shared Budget Allocation", font=dict(size=13.5, color="#12372A")),
        showlegend=False,
    )
    return fig


def build_strategy_net_savings_chart(comparisons: list[AllocationStrategyResult]) -> go.Figure:
    """Compare net potential savings and intervention spend across triage strategies."""
    names = [s.strategy_name for s in comparisons]
    savings = [s.total_net_savings for s in comparisons]
    spend = [s.total_intervention_cost for s in comparisons]
    bar_colors = [
        "#22C55E" if s.strategy_id == "optimized"
        else ("#94A3B8" if s.strategy_id == "none" else "#12372A")
        for s in comparisons
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Total Net Potential Savings",
            x=names,
            y=savings,
            marker_color=bar_colors,
            text=[format_inr(v, show_sign=True) for v in savings],
            textposition="outside",
            hovertemplate="%{x}<br>Net Savings: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Intervention Expenditure",
            x=names,
            y=spend,
            marker_color="#F59E0B",
            hovertemplate="%{x}<br>Expenditure: ₹%{y:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        height=360,
        margin=dict(l=16, r=16, t=46, b=64),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        title=dict(text="Strategy Comparison: Net Savings vs. Intervention Spend", font=dict(size=13.5, color="#12372A")),
        yaxis=dict(title="Amount (INR ₹)", gridcolor="#E8F3EB", tickprefix="₹"),
        xaxis=dict(tickangle=-8),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig
