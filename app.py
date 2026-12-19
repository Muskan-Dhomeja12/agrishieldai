"""AgriShield AI — Simple, intuitive 2-step crop assessment and budget allocation tool."""

from __future__ import annotations

import html
import uuid
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_engine import (
    AIEngineError,
    ImageValidationError,
    analyze_crop_image,
    validate_and_prepare_image,
)
from config import (
    APP_NAME,
    APP_TAGLINE,
    CROP_OPTIONS,
    MAX_OPTIMIZER_FIELDS,
    MAX_UPLOAD_SIZE_MB,
    SUPPORTED_IMAGE_FORMATS,
    format_inr,
    has_gemini_api_key,
)
from financial_engine import default_assumptions_for_assessment
from optimizer_engine import optimize_multi_field_allocation
from sample_data import get_multi_field_demo_scenario
from schemas import (
    FarmProfile,
    FieldRecord,
    SharedResourceConfig,
    UrgencyLevel,
    VisibleSeverity,
)

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon=":material/eco:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

FIELD_CROPS = [c for c in CROP_OPTIONS if c != "Auto-detect from image"]


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "page": "Crop Assessment",
        "fields": [],
        "budget_inr": 15000.0,
        "demo_mode": False,
        "ai_verified": False,
        "ai_error": None,
        "optimization_triggered": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _load_sample_farm() -> None:
    """Load the clearly labelled 3-field simulated farm demonstration."""
    demo = get_multi_field_demo_scenario()
    st.session_state["fields"] = [f.model_copy(deep=True) for f in demo["fields"]]
    st.session_state["budget_inr"] = float(demo["resources"].total_budget_inr)
    st.session_state["budget_input"] = float(demo["resources"].total_budget_inr)
    st.session_state["demo_mode"] = True
    st.session_state["ai_error"] = None
    st.session_state["optimization_triggered"] = True


def _clear_farm() -> None:
    st.session_state["fields"] = []
    st.session_state["budget_inr"] = 15000.0
    st.session_state["budget_input"] = 15000.0
    st.session_state["demo_mode"] = False
    st.session_state["ai_error"] = None
    st.session_state["optimization_triggered"] = False


def _shared_resources_for_budget(budget: float) -> SharedResourceConfig:
    """Build shared resource constraints from the user's available budget.

    Because the simplified Smart Allocation view exposes only the budget control,
    labour and input unit ceilings are sized to cover the loaded fields so hidden
    caps never silently override the user's budget decision.
    """
    fields: list[FieldRecord] = st.session_state["fields"]
    total_hrs = max(24.0, sum(f.required_worker_hours for f in fields))
    total_units = max(20.0, sum(f.required_input_units for f in fields))
    return SharedResourceConfig(
        total_budget_inr=float(budget),
        total_worker_hours=total_hrs,
        total_input_units=total_units,
        input_availability_tier="good",
        planning_horizon_days=7,
    )


def _header_and_steps() -> None:
    if st.session_state["demo_mode"]:
        status_html = "<span class='ag-status-note ag-status-sim'>Simulated sample data</span>"
    elif st.session_state["ai_error"]:
        status_html = "<span class='ag-status-note'>AI unavailable</span>"
    elif st.session_state["ai_verified"]:
        status_html = "<span class='ag-status-note ag-status-live'>AI verified</span>"
    elif has_gemini_api_key():
        status_html = "<span class='ag-status-note'>AI ready</span>"
    else:
        status_html = "<span class='ag-status-note'>AI not configured</span>"

    st.markdown(
        f"""
        <div class="ag-top">
          <div>
            <div class="ag-brand">{_esc(APP_NAME)}</div>
            <div class="ag-tagline">{_esc(APP_TAGLINE)}</div>
          </div>
          <div>{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current = st.session_state["page"]
    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "1. Assess Crops",
            type="primary" if current == "Crop Assessment" else "secondary",
            width="stretch",
        ):
            st.session_state["page"] = "Crop Assessment"
            st.rerun()
    with c2:
        if st.button(
            "2. Allocate Budget",
            type="primary" if current == "Smart Allocation" else "secondary",
            width="stretch",
        ):
            st.session_state["page"] = "Smart Allocation"
            st.rerun()


def _source_chip(field: FieldRecord) -> tuple[str, str]:
    if st.session_state["demo_mode"] or "simulated" in field.data_source_label.lower():
        return "Simulated sample", "ag-source ag-source-sim"
    if field.assessment_mode == "ai_image":
        return "AI Assessment", "ag-source ag-source-ai"
    return "Farmer-reported", "ag-source"


def _recommended_next_step(field: FieldRecord) -> str:
    if field.ai_assessment is not None:
        ai = field.ai_assessment
        if ai.assessment_status in ("uncertain", "invalid_image"):
            return "Upload a clearer photo or ask a local agronomist to inspect the field."
        if ai.assessment_status == "healthy":
            return "Continue routine weekly checks. No immediate intervention needed."
        return ai.recommended_expert_verification
    if field.visible_severity == "high" or field.expert_review_required:
        return "Arrange prompt agronomist or KVK field verification before spending."
    if field.visible_severity == "moderate":
        return "Inspect nearby rows and confirm the issue before deciding on intervention."
    if field.affected_acres <= 0:
        return "Continue routine monitoring. No immediate intervention needed."
    return "Monitor affected plants over the next 2–7 days and confirm before broad action."


def _key_symptoms_text(field: FieldRecord) -> str:
    if field.ai_assessment is not None and field.ai_assessment.visible_symptoms:
        return "; ".join(field.ai_assessment.visible_symptoms[:3])
    if field.notes:
        return field.notes
    return "No detailed symptoms logged."


def _default_cost_estimate(expected_revenue: float, affected_acres: float) -> float:
    if affected_acres <= 0 or expected_revenue <= 0:
        return 0.0
    raw = min(max(1500.0, affected_acres * 3500.0), max(2500.0, expected_revenue * 0.12))
    return float(round(raw / 500.0) * 500.0)


def _render_impact_chart(total_baseline_loss: float, total_residual_loss: float, total_spend: float) -> go.Figure:
    """Single clean comparison chart: financial impact before vs. after allocation."""
    after_total = total_residual_loss + total_spend
    fig = go.Figure(
        data=[
            go.Bar(
                name="Estimated Loss Without Action",
                x=["Before Allocation", "After Recommended Allocation"],
                y=[total_baseline_loss, total_residual_loss],
                marker_color=["#B84A39", "#64748B"],
                text=[format_inr(total_baseline_loss), format_inr(total_residual_loss)],
                textposition="outside",
                hovertemplate="%{x}<br>Remaining Crop Loss: ₹%{y:,.0f}<extra></extra>",
            ),
            go.Bar(
                name="Recommended Intervention Cost",
                x=["Before Allocation", "After Recommended Allocation"],
                y=[0.0, total_spend],
                marker_color=["rgba(0,0,0,0)", "#234E3D"],
                text=["", format_inr(total_spend) if total_spend > 0 else ""],
                textposition="outside",
                hovertemplate="%{x}<br>Intervention Cost: ₹%{y:,.0f}<extra></extra>",
            ),
        ]
    )
    max_y = max(total_baseline_loss, after_total, 1.0)
    fig.update_layout(
        barmode="stack",
        height=320,
        margin=dict(l=16, r=16, t=44, b=48),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        title=dict(
            text="Estimated Financial Impact: Before vs. After Allocation",
            font=dict(size=14, color="#1F2923"),
            x=0.01,
        ),
        yaxis=dict(
            title="INR (₹)",
            gridcolor="#EDF0ED",
            tickprefix="₹",
            range=[0, max_y * 1.24],
        ),
        xaxis=dict(tickfont=dict(size=12, color="#1F2923")),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.26,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color="#5C6660"),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Page 1: Crop Assessment
# ---------------------------------------------------------------------------
def _page_crop_assessment() -> None:
    st.markdown("<div class='ag-h2'>Step 1: Add your fields</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='ag-lead'>Assess your crops and make better decisions with limited resources. "
        "Upload a photo for AI screening or enter a problem you already know.</div>",
        unsafe_allow_html=True,
    )

    fields: list[FieldRecord] = st.session_state["fields"]

    # Top action row (Try Sample Farm clearly accessible)
    a1, a2, _ = st.columns([1.2, 1.0, 2.2])
    with a1:
        if st.button("Try Sample Farm", type="secondary", width="stretch"):
            _load_sample_farm()
            st.rerun()
    with a2:
        if fields and st.button("Clear All Fields", type="secondary", width="stretch"):
            _clear_farm()
            st.rerun()

    if st.session_state["demo_mode"]:
        st.markdown(
            "<div class='ag-notice ag-notice-sim'><strong>Simulated sample farm loaded.</strong> "
            "Field details, conditions, and financial figures are simulated examples for demonstration, "
            "not live AI analysis.</div>",
            unsafe_allow_html=True,
        )

    if st.session_state["ai_error"]:
        st.markdown(
            f"<div class='ag-notice ag-notice-warn'><strong>AI screening could not be completed:</strong> "
            f"{_esc(st.session_state['ai_error'])} No results were fabricated.</div>",
            unsafe_allow_html=True,
        )

    # Add a new field
    with st.expander("Add a field", expanded=(len(fields) == 0)):
        if len(fields) >= MAX_OPTIMIZER_FIELDS:
            st.warning(f"Maximum of {MAX_OPTIMIZER_FIELDS} fields supported.")
        else:
            method = st.radio(
                "How would you like to assess this field?",
                options=[
                    "Enter an already-known disease or crop problem",
                    "Upload a crop image for AI assessment",
                ],
                horizontal=True,
                key="add_method",
            )
            use_image = method.startswith("Upload")

            with st.form("simple_add_field", clear_on_submit=True):
                c1, c2 = st.columns(2)
                with c1:
                    f_name = st.text_input("Field name", placeholder="e.g., North Plot")
                    f_total = st.number_input("Total acreage", min_value=0.1, max_value=10000.0, value=5.0, step=0.5)
                    f_revenue = st.number_input("Expected crop revenue (₹ INR)", min_value=0.0, value=200000.0, step=5000.0)
                with c2:
                    f_crop = st.selectbox("Crop type", options=FIELD_CROPS)
                    f_affected = st.number_input("Affected acreage", min_value=0.0, max_value=10000.0, value=1.0, step=0.25)

                    if use_image:
                        f_upload = st.file_uploader(
                            f"Crop or leaf image ({', '.join(x.upper() for x in SUPPORTED_IMAGE_FORMATS)}, max {MAX_UPLOAD_SIZE_MB} MB)",
                            type=list(SUPPORTED_IMAGE_FORMATS),
                        )
                        f_known_problem = ""
                        f_known_sev = "moderate"
                    else:
                        f_upload = None
                        f_known_problem = st.text_input("Known disease or crop problem", placeholder="e.g., Early Blight")
                        f_known_sev = st.selectbox("Risk level / severity", options=["low", "moderate", "high"], index=1)

                submitted = st.form_submit_button("Add Field", type="primary")
                if submitted:
                    st.session_state["ai_error"] = None
                    if not f_name.strip():
                        st.error("Please enter a field name.")
                    elif f_affected > f_total:
                        st.error("Affected acreage cannot exceed total acreage.")
                    elif use_image and f_upload is None:
                        st.error("Please upload a crop image, or switch to entering a known problem.")
                    else:
                        problem = f_known_problem.strip() or ("No problem specified" if f_affected == 0 else "Suspected crop stress")
                        severity: VisibleSeverity = ("low" if f_affected == 0 else f_known_sev)  # type: ignore[assignment]
                        urgency: UrgencyLevel = (
                            "urgent_expert_review" if severity == "high"
                            else ("prompt_expert_review" if severity == "moderate" else "routine_monitoring")
                        )
                        loss_rate = {"low": 0.15, "moderate": 0.35, "high": 0.50}.get(severity, 0.30)
                        if f_affected == 0:
                            loss_rate = 0.0
                        effectiveness = 0.0 if f_affected == 0 else 0.70
                        cost = _default_cost_estimate(float(f_revenue), float(f_affected))
                        source_label = "Farmer-reported"
                        mode_val = "farmer_reported"
                        ai_obj = None
                        uncertain_flag = False

                        if use_image and f_upload is not None:
                            if not has_gemini_api_key():
                                st.session_state["ai_error"] = (
                                    "GEMINI_API_KEY is not configured. Add it to your environment to analyze images, "
                                    "or enter a known crop problem directly."
                                )
                                st.rerun()
                            try:
                                prepared, _, _, _ = validate_and_prepare_image(f_upload.getvalue(), f_upload.name)
                                farm_ctx = FarmProfile(
                                    farm_name=f_name.strip(),
                                    crop_type=f_crop,
                                    total_farm_acres=float(f_total),
                                    affected_acres=float(f_affected),
                                    expected_revenue_inr=float(f_revenue),
                                    available_budget_inr=float(st.session_state["budget_inr"]),
                                    available_workers=2,
                                )
                                with st.spinner("Analyzing crop image..."):
                                    ai_obj, _ = analyze_crop_image(prepared, farm_ctx)
                                st.session_state["ai_verified"] = True
                                st.session_state["demo_mode"] = False
                                mode_val = "ai_image"
                                source_label = "AI Assessment"
                                problem = ai_obj.suspected_disease
                                severity = ai_obj.visible_severity
                                urgency = ai_obj.recommended_urgency
                                loss_rate = default_assumptions_for_assessment(ai_obj).loss_rate_base
                                if ai_obj.assessment_status in ("healthy", "invalid_image"):
                                    cost = 0.0
                                    effectiveness = 0.0
                                if ai_obj.assessment_status in ("uncertain", "invalid_image"):
                                    uncertain_flag = True
                                if ai_obj.detected_crop and ai_obj.detected_crop != "Unknown":
                                    f_crop = ai_obj.detected_crop
                            except (ImageValidationError, AIEngineError) as exc:
                                st.session_state["ai_error"] = str(exc)
                                st.rerun()

                        new_field = FieldRecord(
                            field_id=f"F-{uuid.uuid4().hex[:5].upper()}",
                            field_name=f_name.strip(),
                            crop_type=f_crop,
                            total_acres=float(f_total),
                            affected_acres=float(f_affected),
                            expected_revenue_inr=float(f_revenue),
                            assessment_mode=mode_val,  # type: ignore[arg-type]
                            data_source_label=source_label,
                            known_or_suspected_problem=problem,
                            visible_severity=severity,
                            loss_rate=loss_rate,
                            intervention_cost_inr=cost,
                            effectiveness=effectiveness,
                            required_worker_hours=max(4.0, float(f_affected) * 4.0) if f_affected > 0 else 0.0,
                            required_input_units=max(2.0, float(f_affected) * 2.5) if f_affected > 0 else 0.0,
                            required_input_tier="none" if f_affected == 0 else "minimal",
                            urgency=urgency,
                            expert_review_required=bool(
                                severity == "high"
                                or urgency in ("urgent_expert_review", "prompt_expert_review")
                                or uncertain_flag
                            ),
                            ai_assessment=ai_obj,
                            image_bytes_available=bool(use_image and ai_obj is not None),
                        )
                        st.session_state["fields"].append(new_field)
                        st.session_state["demo_mode"] = False
                        st.rerun()

    # Empty state
    if not fields:
        st.markdown(
            """
            <div class="ag-empty">
              <div class="ag-empty-title">No fields added yet</div>
              <div class="ag-empty-text">Add a field above to begin, or click <strong>Try Sample Farm</strong>
              to explore a simulated 3-field example.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Compact list of assessed fields
    st.markdown(f"<div class='ag-h2' style='font-size:1.05rem; margin-top:18px;'>Assessed Fields ({len(fields)})</div>", unsafe_allow_html=True)

    for idx, field in enumerate(fields):
        src_label, src_cls = _source_chip(field)
        symptoms = _key_symptoms_text(field)
        next_step = _recommended_next_step(field)
        uncertainty_banner = ""
        if field.ai_assessment is not None and field.ai_assessment.assessment_status in ("uncertain", "invalid_image"):
            uncertainty_banner = (
                "<div class='ag-notice ag-notice-sim' style='margin:8px 0 0; padding:8px 10px;'>"
                "This image could not be reliably assessed. Please upload a clearer photo or consult a local agronomist."
                "</div>"
            )

        st.markdown(
            f"""
            <div class="ag-field">
              <div class="ag-field-top">
                <div>
                  <div class="ag-field-title">{_esc(field.field_name)} &mdash; {_esc(field.crop_type)}</div>
                  <div class="ag-field-sub">{field.affected_acres:.1f} of {field.total_acres:.1f} acres affected &middot; Expected revenue {format_inr(field.expected_revenue_inr)}</div>
                </div>
                <span class="{src_cls}">{_esc(src_label)}</span>
              </div>
              <div class="ag-field-grid">
                <div>
                  <div class="ag-label">Suspected issue</div>
                  <div class="ag-value">{_esc(field.known_or_suspected_problem)}</div>
                </div>
                <div>
                  <div class="ag-label">Visible severity</div>
                  <div class="ag-value">{_esc(field.visible_severity.title())}</div>
                </div>
                <div>
                  <div class="ag-label">Observed symptoms</div>
                  <div class="ag-value" style="font-weight:500;">{_esc(symptoms)}</div>
                </div>
              </div>
              <div class="ag-note"><strong>Next step:</strong> {_esc(next_step)}</div>
              {uncertainty_banner}
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander(f"Edit or remove {field.field_name}", expanded=False):
            ec1, ec2, ec3, ec4 = st.columns([1.4, 1.0, 1.0, 0.8])
            new_prob = ec1.text_input("Suspected issue", value=field.known_or_suspected_problem, key=f"ed_prob_{field.field_id}")
            new_sev = ec2.selectbox(
                "Severity",
                options=["low", "moderate", "high", "unknown"],
                index=["low", "moderate", "high", "unknown"].index(field.visible_severity),
                key=f"ed_sev_{field.field_id}",
            )
            new_aff = ec3.number_input(
                "Affected acres",
                min_value=0.0,
                max_value=float(field.total_acres),
                value=float(field.affected_acres),
                step=0.25,
                key=f"ed_aff_{field.field_id}",
            )
            save_col, rm_col = st.columns([1, 1])
            if save_col.button("Save changes", key=f"save_{field.field_id}"):
                st.session_state["fields"][idx] = field.model_copy(
                    update={
                        "known_or_suspected_problem": new_prob.strip() or field.known_or_suspected_problem,
                        "visible_severity": new_sev,
                        "affected_acres": float(new_aff),
                        "expert_review_required": bool(new_sev == "high" or field.expert_review_required),
                    }
                )
                st.rerun()
            if rm_col.button("Remove field", key=f"rm_{field.field_id}"):
                st.session_state["fields"].pop(idx)
                st.rerun()

    st.write("")
    if st.button("Continue to Smart Allocation", type="primary", width="stretch"):
        st.session_state["page"] = "Smart Allocation"
        st.rerun()


# ---------------------------------------------------------------------------
# Page 2: Smart Allocation (Primary Business Feature)
# ---------------------------------------------------------------------------
def _page_smart_allocation() -> None:
    st.markdown("<div class='ag-h2'>Make the Most of Your Available Budget</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='ag-lead'>Compare affected fields and identify which intervention combination could "
        "prevent the greatest estimated financial loss within your available budget.</div>",
        unsafe_allow_html=True,
    )

    fields: list[FieldRecord] = st.session_state["fields"]
    if not fields:
        st.markdown(
            """
            <div class="ag-empty">
              <div class="ag-empty-title">No fields ready for allocation</div>
              <div class="ag-empty-text">Add at least one field in Step 1, or load the simulated 3-field sample farm.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        if c1.button("Back to Crop Assessment", type="secondary", width="stretch"):
            st.session_state["page"] = "Crop Assessment"
            st.rerun()
        if c2.button("Try Sample Farm", type="primary", width="stretch"):
            _load_sample_farm()
            st.rerun()
        return

    if st.session_state["demo_mode"]:
        st.markdown(
            "<div class='ag-notice ag-notice-sim'><strong>Simulated estimates.</strong> "
            "Field losses, costs, and savings below use simulated sample assumptions, not live AI predictions or guaranteed outcomes.</div>",
            unsafe_allow_html=True,
        )

    # Budget input (instant What-If recalculation right here — zero Gemini API calls)
    if "budget_input" not in st.session_state:
        st.session_state["budget_input"] = float(st.session_state["budget_inr"])
    bcol1, bcol2 = st.columns([2.2, 1.0])
    with bcol1:
        budget = st.number_input(
            "Total available budget (₹ INR)",
            min_value=0.0,
            max_value=100000000.0,
            step=1000.0,
            key="budget_input",
            help="Change your budget to immediately compare which fields fit best.",
        )
        st.session_state["budget_inr"] = float(budget)
    with bcol2:
        st.write("")
        st.write("")
        if st.button("Optimize Budget", type="primary", width="stretch"):
            st.session_state["optimization_triggered"] = True

    # Editable financial assumptions (tucked cleanly inside a collapsed expander)
    with st.expander("Adjust field financial assumptions", expanded=False):
        st.caption(
            "All calculations run deterministically in Python. Updating these values updates the allocation immediately without re-running AI."
        )
        updated: list[FieldRecord] = []
        for field in fields:
            exposure = field.expected_revenue_inr * (field.affected_acres / field.total_acres if field.total_acres else 0.0)
            current_baseline_loss = exposure * field.loss_rate
            st.markdown(f"**{field.field_name}** ({field.crop_type})")
            fc1, fc2, fc3 = st.columns(3)
            new_cost = fc1.number_input(
                "Estimated intervention cost (₹)",
                min_value=0.0,
                max_value=10000000.0,
                value=float(field.intervention_cost_inr),
                step=500.0,
                key=f"alloc_cost_{field.field_id}",
            )
            new_loss = fc2.number_input(
                "Estimated potential loss (₹)",
                min_value=0.0,
                max_value=float(max(exposure, current_baseline_loss, 1.0)),
                value=float(round(current_baseline_loss, 2)),
                step=1000.0,
                key=f"alloc_loss_{field.field_id}",
                disabled=(exposure <= 0),
            )
            new_eff_pct = fc3.number_input(
                "Intervention effectiveness (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(round(field.effectiveness * 100, 2)),
                step=1.0,
                key=f"alloc_eff_{field.field_id}",
            )
            # Preserve exact ratios when rounded values haven't been changed by the user
            loss_rate = (
                field.loss_rate
                if abs(new_loss - round(current_baseline_loss, 2)) < 0.01 or exposure <= 0
                else min(1.0, new_loss / exposure)
            )
            eff = (
                field.effectiveness
                if abs(new_eff_pct - round(field.effectiveness * 100, 2)) < 1e-6
                else new_eff_pct / 100.0
            )
            updated.append(
                field.model_copy(
                    update={
                        "intervention_cost_inr": float(new_cost),
                        "loss_rate": loss_rate,
                        "effectiveness": eff,
                    }
                )
            )
        fields = updated
        st.session_state["fields"] = updated

    # Deterministic optimization
    resources = _shared_resources_for_budget(budget)
    opt = optimize_multi_field_allocation(fields, resources)
    best = opt.optimal
    selected_ids = set(best.selected_field_ids)

    # EXACTLY 4 KPI CARDS
    st.markdown(
        f"""
        <div class="ag-kpis">
          <div class="ag-kpi">
            <div class="ag-kpi-label">Available Budget</div>
            <div class="ag-kpi-val">{format_inr(resources.total_budget_inr)}</div>
          </div>
          <div class="ag-kpi">
            <div class="ag-kpi-label">Potential Loss Without Intervention</div>
            <div class="ag-kpi-val">{format_inr(best.total_baseline_loss)}</div>
          </div>
          <div class="ag-kpi">
            <div class="ag-kpi-label">Recommended Expenditure</div>
            <div class="ag-kpi-val">{format_inr(best.total_intervention_cost)}</div>
          </div>
          <div class="ag-kpi ag-kpi-highlight">
            <div class="ag-kpi-label">Net Potential Savings</div>
            <div class="ag-kpi-val">{format_inr(best.total_net_savings, show_sign=True)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Recommended Allocation Table (exact required columns)
    st.markdown("<div class='ag-h2' style='font-size:1.08rem;'>Recommended Allocation</div>", unsafe_allow_html=True)

    rows = []
    for ev in opt.field_evaluations:
        f = ev.field
        if f.field_id in selected_ids:
            rec_label = "Prioritize"
        elif ev.baseline_potential_loss <= 0:
            rec_label = "No Immediate Intervention"
        else:
            rec_label = "Monitor / Review"

        rows.append(
            {
                "Field": f.field_name,
                "Crop": f.crop_type,
                "Risk Level": f.visible_severity.title(),
                "Estimated Intervention Cost": format_inr(ev.intervention_cost),
                "Estimated Net Savings": format_inr(ev.net_savings_if_treated, show_sign=True),
                "Recommendation": rec_label,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # One concise calculated explanation
    if best.selected_field_names:
        sel_text = " and ".join(best.selected_field_names) if len(best.selected_field_names) <= 2 else ", ".join(best.selected_field_names[:-1]) + f", and {best.selected_field_names[-1]}"
        def_text = ""
        if best.deferred_field_names:
            d_join = " and ".join(best.deferred_field_names) if len(best.deferred_field_names) <= 2 else ", ".join(best.deferred_field_names)
            def_text = f" {d_join} should continue to be monitored and reviewed by an expert."
        explanation = (
            f"{sel_text} provide the highest estimated net savings ({format_inr(best.total_net_savings, show_sign=True)}) "
            f"within your {format_inr(resources.total_budget_inr)} budget, avoiding an estimated "
            f"{format_inr(best.total_loss_avoided)} in loss.{def_text}"
        )
    else:
        explanation = (
            f"No active field intervention delivers positive net savings within your "
            f"{format_inr(resources.total_budget_inr)} budget. Consider low-cost local expert assessment first."
        )

    st.markdown(f"<div class='ag-notice ag-notice-summary'>{_esc(explanation)}</div>", unsafe_allow_html=True)

    # Urgent expert safeguard (never imply deferred fields are safe to ignore)
    if best.urgent_deferred_fields:
        joined = ", ".join(best.urgent_deferred_fields)
        st.markdown(
            f"<div class='ag-notice ag-notice-warn'><strong>Expert assessment still required:</strong> "
            f"{_esc(joined)} {'is' if len(best.urgent_deferred_fields) == 1 else 'are'} flagged for expert review. "
            f"Do not ignore deferred fields solely due to budget limits.</div>",
            unsafe_allow_html=True,
        )

    # EXACTLY ONE comparison chart: Before vs. After Allocation
    st.plotly_chart(
        _render_impact_chart(
            total_baseline_loss=best.total_baseline_loss,
            total_residual_loss=best.total_residual_loss,
            total_spend=best.total_intervention_cost,
        ),
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Main Entry
# ---------------------------------------------------------------------------
def main() -> None:
    _header_and_steps()

    if st.session_state["page"] == "Crop Assessment":
        _page_crop_assessment()
    else:
        _page_smart_allocation()

    st.markdown(
        "<div class='ag-footer'>Assess crop health. Allocate limited resources. Reduce potential financial losses. "
        "Suspected conditions are not confirmed diagnoses; financial figures are editable scenario estimates, not guaranteed savings.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
