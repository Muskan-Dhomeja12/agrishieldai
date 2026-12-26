"""Self-contained HTML analysis report generator for AgriShield AI."""

from __future__ import annotations

import html
from typing import Iterable

from config import (
    APP_NAME,
    APP_TAGLINE,
    APP_TITLE,
    CERTAINTY_LABELS,
    STATUS_LABELS,
    URGENCY_LABELS,
    format_inr,
)
from decision_engine import DecisionSummary
from schemas import (
    ActionPlan,
    AnalysisRecord,
    FinancialAssumptions,
    MultiFieldOptimizationResult,
    OperationalImpactItem,
    SharedResourceConfig,
)


def _esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def _bullet_html(items: Iterable[str], empty_text: str = "None specified.") -> str:
    vals = [str(x).strip() for x in items if str(x).strip()]
    if not vals:
        return f"<p class='muted'>{_esc(empty_text)}</p>"
    lis = "".join(f"<li>{_esc(v)}</li>" for v in vals)
    return f"<ul>{lis}</ul>"


def generate_html_report(
    record: AnalysisRecord,
    operational_items: list[OperationalImpactItem],
    assumptions: FinancialAssumptions,
    decision: DecisionSummary,
    action_plan: ActionPlan,
) -> str:
    """Build a polished, print-friendly, XSS-safe HTML report for download."""
    farm = record.farm
    ai = record.assessment
    rec = decision.recommended

    mode_banner = (
        f"<div class='banner banner-demo'><strong>SIMULATED DEMO REPORT:</strong> "
        f"{_esc(record.demo_label or 'Demonstration Scenario')} — Generated locally for illustration, "
        f"not from a live Gemini API analysis.</div>"
        if record.mode == "demo_simulated"
        else f"<div class='banner banner-live'><strong>LIVE AI ANALYSIS REPORT</strong> — "
        f"Model: {_esc(record.model_used)} • Analysis ID: {_esc(record.analysis_id)}</div>"
    )

    affected_pct = (farm.affected_acres / farm.total_farm_acres * 100.0) if farm.total_farm_acres > 0 else 0.0

    ops_rows = "".join(
        f"""
        <tr>
          <td><strong>{_esc(item.operation)}</strong></td>
          <td>{_esc(item.impact_status)}</td>
          <td>{_esc(item.priority)}</td>
          <td>{_esc(item.impact_explanation)}</td>
          <td>{_esc(item.business_consequence)}</td>
          <td>{_esc(item.suggested_mitigation)}</td>
        </tr>"""
        for item in operational_items
    )

    scenario_rows = ""
    for r in decision.results:
        roi_text = f"{r.base.roi_percentage:.0f}%" if r.base.roi_percentage is not None else "N/A"
        rank_text = f"#{r.rank}" if r.rank is not None else "—"
        is_rec = rec is not None and r.scenario.scenario_id == rec.scenario.scenario_id
        row_cls = " class='rec-row'" if is_rec else ""
        scenario_rows += f"""
        <tr{row_cls}>
          <td>{_esc(rank_text)}</td>
          <td><strong>{_esc(r.scenario.name)}</strong><br><span class='muted'>{_esc(r.scenario.description)}</span></td>
          <td class='num'>{_esc(format_inr(r.base.intervention_cost))}</td>
          <td class='num'>{r.base.effectiveness * 100:.0f}%</td>
          <td class='num'>{_esc(format_inr(r.base.residual_potential_loss))}</td>
          <td class='num'>{_esc(format_inr(r.base.total_financial_impact))}</td>
          <td class='num'>{_esc(format_inr(r.base.net_potential_savings, show_sign=True))}</td>
          <td class='num'>{_esc(format_inr(r.base.remaining_budget))}</td>
          <td class='num'>{_esc(roi_text)}</td>
          <td>{_esc(r.feasibility_status)}</td>
        </tr>"""

    rec_kpi_html = ""
    if rec is not None:
        roi_disp = f"{rec.base.roi_percentage:.0f}%" if rec.base.roi_percentage is not None else "N/A"
        rec_kpi_html = f"""
        <div class='kpi-grid'>
          <div class='kpi'><div class='kpi-label'>Expected Revenue</div><div class='kpi-val'>{_esc(format_inr(rec.base.expected_total_revenue))}</div></div>
          <div class='kpi'><div class='kpi-label'>Revenue Exposure</div><div class='kpi-val'>{_esc(format_inr(rec.base.estimated_revenue_exposure))}</div></div>
          <div class='kpi'><div class='kpi-label'>Baseline Potential Loss</div><div class='kpi-val'>{_esc(format_inr(rec.base.baseline_potential_loss))}</div></div>
          <div class='kpi'><div class='kpi-label'>Est. Intervention Cost</div><div class='kpi-val'>{_esc(format_inr(rec.base.intervention_cost))}</div></div>
          <div class='kpi'><div class='kpi-label'>Net Potential Savings</div><div class='kpi-val'>{_esc(format_inr(rec.base.net_potential_savings, show_sign=True))}</div></div>
          <div class='kpi'><div class='kpi-label'>Remaining Budget</div><div class='kpi-val'>{_esc(format_inr(rec.base.remaining_budget))}</div></div>
          <div class='kpi'><div class='kpi-label'>Est. Revenue Retained*</div><div class='kpi-val'>{_esc(format_inr(rec.base.estimated_revenue_retained))}</div></div>
          <div class='kpi'><div class='kpi-label'>Estimated ROI</div><div class='kpi-val'>{_esc(roi_disp)}</div></div>
        </div>
        <p class='muted'>*Estimated Revenue Retained reflects Expected Revenue minus Residual Potential Loss. It is NOT net farm profit unless all other farm expenses are subtracted.</p>
        """

    urgency_block = (
        f"<div class='banner banner-warn'><strong>Urgency Safeguard:</strong> {_esc(decision.urgent_advisory_note)}</div>"
        if decision.urgent_advisory_note
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(APP_NAME)} — Analysis Report ({_esc(farm.farm_name)})</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    color: #1c2420;
    background: #f7f5f0;
    margin: 0;
    padding: 28px;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1020px;
    margin: 0 auto;
    background: #ffffff;
    border: 1px solid #d7e2da;
    border-radius: 14px;
    padding: 32px 36px;
    box-shadow: 0 4px 20px rgba(20, 83, 45, 0.06);
  }}
  .header {{
    border-bottom: 3px solid #14532d;
    padding-bottom: 18px;
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
  }}
  h1 {{ margin: 0; color: #14532d; font-size: 28px; }}
  .tagline {{ color: #15803d; font-weight: 600; font-size: 14px; margin-top: 4px; }}
  .meta {{ font-size: 12px; color: #475569; text-align: right; }}
  h2 {{
    color: #14532d;
    font-size: 18px;
    margin-top: 28px;
    margin-bottom: 10px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 6px;
  }}
  h3 {{ color: #1e293b; font-size: 14px; margin: 14px 0 6px; }}
  .banner {{
    padding: 12px 16px;
    border-radius: 8px;
    margin: 14px 0;
    font-size: 13px;
  }}
  .banner-demo {{ background: #fffbeb; border: 1px solid #f59e0b; color: #92400e; }}
  .banner-live {{ background: #ecfdf5; border: 1px solid #10b981; color: #065f46; }}
  .banner-warn {{ background: #fef2f2; border: 1px solid #ef4444; color: #991b1b; }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: #faf9f6;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 13.5px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin: 14px 0;
  }}
  .kpi {{
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 11px; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #14532d; margin-top: 4px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin: 12px 0 16px;
  }}
  th, td {{
    border: 1px solid #e2e8f0;
    padding: 8px 10px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #14532d; color: #ffffff; font-weight: 600; }}
  tr:nth-child(even) {{ background: #faf9f6; }}
  tr.rec-row {{ background: #ecfdf5 !important; border: 2px solid #059669; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .muted {{ color: #64748b; font-size: 12px; }}
  ul {{ margin: 6px 0 10px 18px; padding: 0; font-size: 13px; }}
  li {{ margin-bottom: 4px; }}
  .footer {{
    margin-top: 30px;
    padding-top: 14px;
    border-top: 1px solid #cbd5e1;
    font-size: 12px;
    color: #475569;
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .container {{ border: none; box-shadow: none; padding: 12px; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>{_esc(APP_NAME)}</h1>
      <div class="tagline">{_esc(APP_TAGLINE)}</div>
      {"" if APP_TITLE == APP_NAME else f"<div class='muted'>{_esc(APP_TITLE)}</div>"}
    </div>
    <div class="meta">
      <div><strong>Generated:</strong> {_esc(record.timestamp_iso)}</div>
      <div><strong>Farm:</strong> {_esc(farm.farm_name)}</div>
      <div><strong>Location:</strong> {_esc(farm.farm_location)}</div>
    </div>
  </div>

  {mode_banner}

  <h2>1. Farm Profile</h2>
  <div class="grid-2">
    <div class="card">
      <strong>Farm Name:</strong> {_esc(farm.farm_name)}<br>
      <strong>Location:</strong> {_esc(farm.farm_location)}<br>
      <strong>Selected Crop:</strong> {_esc(farm.crop_type)}<br>
      <strong>Growth Stage:</strong> {_esc(farm.growth_stage)}
    </div>
    <div class="card">
      <strong>Total Farm Size:</strong> {farm.total_farm_acres:.2f} acres<br>
      <strong>User-Reported Affected Area:</strong> {farm.affected_acres:.2f} acres ({affected_pct:.1f}%)<br>
      <strong>Expected Total Revenue:</strong> {_esc(format_inr(farm.expected_revenue_inr))}<br>
      <strong>Available Budget:</strong> {_esc(format_inr(farm.available_budget_inr))}<br>
      <strong>Workers Available:</strong> {farm.available_workers}<br>
      <strong>Input Availability:</strong> {_esc(farm.input_availability)}
    </div>
  </div>
  <p><strong>Farmer Observations:</strong> {_esc(farm.farmer_observations or "None provided.")}</p>

  <h2>2. AI Crop Visual Assessment (Suspected Screening)</h2>
  <div class="grid-2">
    <div class="card">
      <strong>Detected Crop:</strong> {_esc(ai.detected_crop)}<br>
      <strong>Assessment Status:</strong> {_esc(STATUS_LABELS.get(ai.assessment_status, ai.assessment_status))}<br>
      <strong>Suspected Condition:</strong> {_esc(ai.suspected_disease)}<br>
      <strong>Category:</strong> {_esc(ai.disease_category)}<br>
      <strong>Visible Severity (Leaf/Photo Only):</strong> {_esc(ai.visible_severity.title())}<br>
      <strong>Qualitative Certainty:</strong> {_esc(CERTAINTY_LABELS.get(ai.qualitative_certainty, ai.qualitative_certainty))}<br>
      <strong>Recommended Urgency:</strong> {_esc(URGENCY_LABELS.get(ai.recommended_urgency, ai.recommended_urgency))}
    </div>
    <div class="card">
      <strong>Image Quality:</strong> {_esc(ai.image_quality)}<br><br>
      <strong>Alternative Possible Causes / Diagnoses:</strong>
      {_bullet_html(ai.alternative_diagnoses, "None listed.")}
    </div>
  </div>
  <h3>Visible Symptoms Observed</h3>
  {_bullet_html(ai.visible_symptoms)}
  <h3>Potential Spread Concerns</h3>
  <p>{_esc(ai.potential_spread_concerns)}</p>
  <h3>Recommended Expert Verification</h3>
  <p>{_esc(ai.recommended_expert_verification)}</p>

  <h2>3. Operational Domino-Effect Assessment</h2>
  <p class="muted">Distinguishes potentially affected operations from indirect exposure and low immediate exposure. Not all downstream operations are confirmed to be affected.</p>
  <table>
    <thead>
      <tr>
        <th>Operation</th>
        <th>Status</th>
        <th>Priority</th>
        <th>Impact Explanation</th>
        <th>Possible Consequence</th>
        <th>Suggested Mitigation</th>
      </tr>
    </thead>
    <tbody>
      {ops_rows}
    </tbody>
  </table>

  <h2>4. Financial Impact &amp; Scenario Assumptions (Base Case Estimates)</h2>
  <p>Editable affected-area loss rate assumptions:
     <strong>Low:</strong> {assumptions.loss_rate_low * 100:.0f}% &nbsp;|&nbsp;
     <strong>Base:</strong> {assumptions.loss_rate_base * 100:.0f}% &nbsp;|&nbsp;
     <strong>High:</strong> {assumptions.loss_rate_high * 100:.0f}%.
     All figures are deterministic scenario estimates, not scientifically validated yield forecasts.
  </p>
  {rec_kpi_html}
  {urgency_block}

  <h2>5. Budget-Aware Decision Comparison</h2>
  <div class="card">
    <strong>{_esc(decision.headline)}</strong><br>
    <p style="margin:6px 0 0;">{_esc(decision.rationale)}</p>
  </div>
  <table>
    <thead>
      <tr>
        <th>Rank</th>
        <th>Scenario</th>
        <th class="num">Est. Cost</th>
        <th class="num">Assumed Eff.</th>
        <th class="num">Residual Loss</th>
        <th class="num">Total Impact</th>
        <th class="num">Net Savings</th>
        <th class="num">Remaining Budget</th>
        <th class="num">ROI</th>
        <th>Feasibility</th>
      </tr>
    </thead>
    <tbody>
      {scenario_rows}
    </tbody>
  </table>
  <h3>Alternative Trade-Offs &amp; Constraints</h3>
  {_bullet_html(decision.trade_offs, "No alternative trade-offs noted.")}

  <h2>6. Recovery and Prevention Action Plan</h2>
  <div class="grid-2">
    <div class="card"><h3>Immediate Actions (Within 24 Hours)</h3>{_bullet_html(action_plan.immediate_24h)}</div>
    <div class="card"><h3>Short-Term Actions (2–7 Days)</h3>{_bullet_html(action_plan.short_term_2_7d)}</div>
    <div class="card"><h3>Long-Term Preventive Measures</h3>{_bullet_html(action_plan.long_term_preventive)}</div>
    <div class="card"><h3>Expert Verification Requirements</h3>{_bullet_html(action_plan.expert_verification_notes)}</div>
  </div>

  <h2>7. Important Limitations &amp; Disclaimer</h2>
  {_bullet_html(ai.important_limitations)}
  <p class="muted">{_esc(action_plan.important_disclaimer)}</p>

  <div class="footer">
    <strong>{_esc(APP_NAME)}</strong> — Functional AI-powered MVP for agricultural decision support.
    Not a clinically or agronomically validated disease diagnosis system. No chemical dosages or
    guaranteed treatment outcomes are provided.
  </div>
</div>
</body>
</html>
"""


def generate_multi_field_html_report(
    opt: MultiFieldOptimizationResult,
    resources: SharedResourceConfig,
    timestamp_iso: str,
    has_simulated_fields: bool = False,
) -> str:
    """Build a self-contained, print-friendly, XSS-safe HTML report for multi-field budget allocation."""
    best = opt.optimal
    selected_ids = set(best.selected_field_ids)

    mode_banner = (
        "<div class='banner banner-demo'><strong>SIMULATED / MIXED DEMO REPORT:</strong> "
        "One or more fields in this portfolio use simulated sample data. Financial outputs are "
        "deterministic scenario estimates, not live AI predictions or guaranteed farm savings.</div>"
        if has_simulated_fields
        else "<div class='banner banner-live'><strong>MULTI-FIELD ALLOCATION REPORT</strong> — "
        "Generated deterministically from user-entered and/or AI-assisted field profiles.</div>"
    )

    safeguard_block = (
        f"<div class='banner banner-warn'><strong>Urgent Expert Review Safeguard:</strong> "
        f"{_esc(opt.urgent_safeguard_note)}</div>"
        if opt.urgent_safeguard_note
        else ""
    )

    field_rows = ""
    for ev in opt.field_evaluations:
        f = ev.field
        is_sel = f.field_id in selected_ids
        row_cls = " class='rec-row'" if is_sel else ""
        rec_label = (
            "Prioritize"
            if is_sel
            else ("No Immediate Intervention" if ev.baseline_potential_loss <= 0 else "Monitor / Review")
        )
        field_rows += f"""
        <tr{row_cls}>
          <td><strong>{_esc(f.field_name)}</strong><br><span class='muted'>{_esc(f.crop_type)}</span></td>
          <td>{_esc(f.data_source_label)}</td>
          <td>{_esc(f.known_or_suspected_problem)}</td>
          <td>{_esc(f.visible_severity.title())}</td>
          <td class='num'>{f.affected_acres:.2f} / {f.total_acres:.2f}</td>
          <td class='num'>{_esc(format_inr(ev.baseline_potential_loss))}</td>
          <td class='num'>{_esc(format_inr(ev.intervention_cost))}</td>
          <td class='num'>{f.effectiveness * 100:.0f}%</td>
          <td class='num'>{_esc(format_inr(ev.net_savings_if_treated, show_sign=True))}</td>
          <td><strong>{_esc(rec_label)}</strong></td>
        </tr>"""

    strategy_rows = ""
    for s in opt.strategy_comparisons:
        row_cls = " class='rec-row'" if s.strategy_id == "optimized" else ""
        selected_txt = ", ".join(s.selected_field_names) if s.selected_field_names else "None"
        strategy_rows += f"""
        <tr{row_cls}>
          <td><strong>{_esc(s.strategy_name)}</strong><br><span class='muted'>{_esc(s.description)}</span></td>
          <td>{_esc(selected_txt)}</td>
          <td class='num'>{_esc(format_inr(s.total_intervention_cost))}</td>
          <td class='num'>{_esc(format_inr(s.total_loss_avoided))}</td>
          <td class='num'>{_esc(format_inr(s.total_residual_loss))}</td>
          <td class='num'>{_esc(format_inr(s.total_net_savings, show_sign=True))}</td>
          <td class='num'>{_esc(format_inr(s.remaining_budget))}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(APP_NAME)} — Multi-Field Budget Allocation Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    color: #1f2923;
    background: #fafaf8;
    margin: 0;
    padding: 28px;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1060px;
    margin: 0 auto;
    background: #ffffff;
    border: 1px solid #dde2de;
    border-radius: 10px;
    padding: 30px 34px;
  }}
  .header {{
    border-bottom: 3px solid #234e3d;
    padding-bottom: 16px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
  }}
  h1 {{ margin: 0; color: #234e3d; font-size: 26px; }}
  .tagline {{ color: #5c6660; font-size: 13.5px; margin-top: 3px; }}
  .meta {{ font-size: 12px; color: #5c6660; text-align: right; }}
  h2 {{
    color: #234e3d;
    font-size: 17px;
    margin-top: 26px;
    margin-bottom: 10px;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 5px;
  }}
  .banner {{
    padding: 12px 15px;
    border-radius: 6px;
    margin: 12px 0;
    font-size: 13px;
  }}
  .banner-demo {{ background: #fff9eb; border: 1px solid #e8c772; color: #7a5200; }}
  .banner-live {{ background: #eef4f1; border: 1px solid #c2d6cc; color: #234e3d; }}
  .banner-warn {{ background: #fdf2f2; border: 1px solid #e5b4b4; color: #8c2323; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin: 14px 0 18px;
  }}
  .kpi {{
    background: #fafaf8;
    border: 1px solid #dde2de;
    border-radius: 6px;
    padding: 12px 14px;
  }}
  .kpi-highlight {{ border-top: 3px solid #234e3d; background: #eef4f1; }}
  .kpi-label {{ font-size: 11px; color: #5c6660; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #1f2923; margin-top: 4px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.2px;
    margin: 10px 0 16px;
  }}
  th, td {{
    border: 1px solid #dde2de;
    padding: 8px 9px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background: #234e3d; color: #ffffff; font-weight: 600; }}
  tr:nth-child(even) {{ background: #fafaf8; }}
  tr.rec-row {{ background: #eef4f1 !important; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .muted {{ color: #5c6660; font-size: 11.5px; }}
  .card {{
    background: #fafaf8;
    border: 1px solid #dde2de;
    border-radius: 6px;
    padding: 12px 15px;
    font-size: 13px;
  }}
  .footer {{
    margin-top: 26px;
    padding-top: 12px;
    border-top: 1px solid #dde2de;
    font-size: 11.5px;
    color: #5c6660;
  }}
  @media print {{
    body {{ background: #ffffff; padding: 0; }}
    .container {{ border: none; padding: 10px; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <div>
      <h1>{_esc(APP_NAME)}</h1>
      <div class="tagline">{_esc(APP_TAGLINE)} &mdash; Multi-Field Budget Allocation Report</div>
    </div>
    <div class="meta">
      <div><strong>Generated:</strong> {_esc(timestamp_iso)}</div>
      <div><strong>Fields Evaluated:</strong> {len(opt.field_evaluations)}</div>
      <div><strong>Subsets Checked:</strong> {opt.combinations_evaluated}</div>
    </div>
  </div>

  {mode_banner}

  <h2>1. Executive Allocation Summary</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Available Budget</div><div class="kpi-val">{_esc(format_inr(resources.total_budget_inr))}</div></div>
    <div class="kpi"><div class="kpi-label">Potential Loss Without Action</div><div class="kpi-val">{_esc(format_inr(best.total_baseline_loss))}</div></div>
    <div class="kpi"><div class="kpi-label">Recommended Expenditure</div><div class="kpi-val">{_esc(format_inr(best.total_intervention_cost))}</div></div>
    <div class="kpi kpi-highlight"><div class="kpi-label">Net Potential Savings</div><div class="kpi-val">{_esc(format_inr(best.total_net_savings, show_sign=True))}</div></div>
  </div>
  <div class="card">
    <strong>Optimization Rationale:</strong> {_esc(best.rationale)}<br>
    <span class="muted">Remaining Budget: {_esc(format_inr(best.remaining_budget))} &middot;
    Loss Avoided: {_esc(format_inr(best.total_loss_avoided))} &middot;
    Residual Loss: {_esc(format_inr(best.total_residual_loss))} &middot;
    Planning Horizon: {resources.planning_horizon_days} days</span>
  </div>
  {safeguard_block}

  <h2>2. Field-by-Field Assessment &amp; Allocation</h2>
  <table>
    <thead>
      <tr>
        <th>Field / Crop</th>
        <th>Source</th>
        <th>Suspected Issue</th>
        <th>Severity</th>
        <th class="num">Affected / Total (ac)</th>
        <th class="num">Baseline Loss</th>
        <th class="num">Intervention Cost</th>
        <th class="num">Assumed Eff.</th>
        <th class="num">Net Savings</th>
        <th>Recommendation</th>
      </tr>
    </thead>
    <tbody>
      {field_rows}
    </tbody>
  </table>

  <h2>3. What-If Strategy Comparison (Same Budget Constraints)</h2>
  <p class="muted">Note: The "Highest Visible Severity First" and "Lowest Intervention Cost First" baselines are greedy heuristics that do not filter out negative net-savings candidates, illustrating why value-aware optimization can outperform naive triage.</p>
  <table>
    <thead>
      <tr>
        <th>Strategy</th>
        <th>Selected Fields</th>
        <th class="num">Intervention Spend</th>
        <th class="num">Loss Avoided</th>
        <th class="num">Residual Loss</th>
        <th class="num">Net Savings</th>
        <th class="num">Remaining Budget</th>
      </tr>
    </thead>
    <tbody>
      {strategy_rows}
    </tbody>
  </table>

  <h2>4. Limitations &amp; Methodology Note</h2>
  <div class="card">
    {_esc(opt.scalability_note)}<br><br>
    Suspected conditions are screening indicators, not confirmed agronomic diagnoses. No chemical dosages or mixing instructions are provided.
    All financial figures are deterministic scenario estimates calculated in Python from editable assumptions — not guaranteed savings or net farm profit.
  </div>

  <div class="footer">
    <strong>{_esc(APP_NAME)}</strong> — Decision-support MVP. Always confirm suspected crop diseases with a qualified agronomist or local Krishi Vigyan Kendra (KVK) prior to disease-specific treatment.
  </div>
</div>
</body>
</html>
"""
