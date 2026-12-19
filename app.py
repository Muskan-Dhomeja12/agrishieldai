"""AgriShield AI — AI-Powered Farm Triage and Resource Optimization."""

from __future__ import annotations

import hashlib
import html
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from ai_engine import (
    AIEngineError,
    ImageValidationError,
    analyze_crop_image,
    generate_ai_action_plan,
    validate_and_prepare_image,
)
from config import (
    AI_STATUS_CONFIGURED_UNVERIFIED,
    AI_STATUS_DEMO,
    AI_STATUS_FAILED,
    AI_STATUS_NOT_CONFIGURED,
    AI_STATUS_VERIFIED,
    APP_NAME,
    APP_TAGLINE,
    APP_TITLE,
    CERTAINTY_LABELS,
    CROP_OPTIONS,
    GROWTH_STAGE_OPTIONS,
    INPUT_AVAILABILITY_OPTIONS,
    MAX_OPTIMIZER_FIELDS,
    MAX_UPLOAD_SIZE_MB,
    STATUS_LABELS,
    SUPPORTED_IMAGE_FORMATS,
    URGENCY_LABELS,
    format_inr,
    get_gemini_model,
    has_gemini_api_key,
)
from decision_engine import default_scenarios_for_farm, evaluate_and_rank_scenarios
from financial_engine import (
    build_budget_allocation_chart,
    build_cost_and_impact_chart,
    build_field_risk_comparison_chart,
    build_loss_vs_residual_chart,
    build_revenue_retained_chart,
    build_sensitivity_chart,
    build_strategy_net_savings_chart,
    default_assumptions_for_assessment,
)
from impact_engine import OperationalDependencyEngine
from optimizer_engine import optimize_multi_field_allocation
from report_generator import generate_html_report
from sample_data import get_demo_scenarios, get_multi_field_demo_scenario
from schemas import (
    AnalysisRecord,
    FarmProfile,
    FieldRecord,
    FinancialAssumptions,
    InputTier,
    ScenarioInput,
    SharedResourceConfig,
    UrgencyLevel,
    VisibleSeverity,
)

# ---------------------------------------------------------------------------
# Page Config & Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — Farm Triage & Resource Optimization",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

NAV_PAGES = [
    "Overview",
    "AI Crop Scanner",
    "Farm Triage",
    "Operational Intelligence",
    "Financial Intelligence",
    "Resource Optimizer",
    "Recovery Plan",
    "Reports",
]

INPUT_TIER_OPTIONS: list[tuple[InputTier, str]] = [
    ("good", "Good — Sufficient local supply"),
    ("moderate", "Moderate — Partial stock on hand"),
    ("minimal", "Minimal — Limited supplies"),
    ("none", "None — No inputs available"),
]


# ---------------------------------------------------------------------------
# Session State Management
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "nav_page": "Overview",
        "analysis_record": None,
        "preview_bytes": None,
        "preview_label": None,
        "last_image_hash": None,
        "last_api_error": None,
        "ai_verified": False,
        "demo_mode_active": False,
        "demo_label": None,
        "assumptions": None,
        "scenarios": None,
        "enriched_action_plan": None,
        # Multi-field triage & shared resources
        "fields": [],
        "shared_resources": SharedResourceConfig(
            total_budget_inr=15000.0,
            total_worker_hours=24.0,
            total_input_units=20.0,
            input_availability_tier="good",
            planning_horizon_days=7,
        ),
        # Single-field scanner form values
        "form_farm_name": "",
        "form_farm_location": "",
        "form_crop_type": CROP_OPTIONS[0],
        "form_total_acres": 5.0,
        "form_affected_acres": 1.0,
        "form_growth_stage": GROWTH_STAGE_OPTIONS[3],
        "form_expected_revenue": 200000.0,
        "form_available_budget": 8000.0,
        "form_available_workers": 3,
        "form_input_availability": INPUT_AVAILABILITY_OPTIONS[1],
        "form_observations": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _go(page: str) -> None:
    if page in NAV_PAGES:
        st.session_state["nav_page"] = page
        st.rerun()


def _compute_ai_status() -> tuple[str, str]:
    """Return exact (label, css_pill_class) without falsely marking AI as operational."""
    if st.session_state["demo_mode_active"]:
        return AI_STATUS_DEMO, "ag-pill-demo"
    if st.session_state["last_api_error"]:
        return AI_STATUS_FAILED, "ag-pill-err"
    if st.session_state["ai_verified"]:
        return AI_STATUS_VERIFIED, "ag-pill-ok"
    if has_gemini_api_key():
        return AI_STATUS_CONFIGURED_UNVERIFIED, "ag-pill-warn"
    return AI_STATUS_NOT_CONFIGURED, "ag-pill-warn"


def _load_single_demo(scenario_key: str) -> None:
    demo = get_demo_scenarios()[scenario_key]
    farm: FarmProfile = demo["farm"]
    assessment = demo["assessment"]

    st.session_state["form_farm_name"] = farm.farm_name
    st.session_state["form_farm_location"] = farm.farm_location
    st.session_state["form_crop_type"] = farm.crop_type if farm.crop_type in CROP_OPTIONS else "Other"
    st.session_state["form_total_acres"] = float(farm.total_farm_acres)
    st.session_state["form_affected_acres"] = float(farm.affected_acres)
    st.session_state["form_growth_stage"] = farm.growth_stage if farm.growth_stage in GROWTH_STAGE_OPTIONS else GROWTH_STAGE_OPTIONS[-1]
    st.session_state["form_expected_revenue"] = float(farm.expected_revenue_inr)
    st.session_state["form_available_budget"] = float(farm.available_budget_inr)
    st.session_state["form_available_workers"] = int(farm.available_workers)
    st.session_state["form_input_availability"] = (
        farm.input_availability if farm.input_availability in INPUT_AVAILABILITY_OPTIONS else INPUT_AVAILABILITY_OPTIONS[1]
    )
    st.session_state["form_observations"] = farm.farmer_observations

    record = AnalysisRecord(
        analysis_id=f"DEMO-{uuid.uuid4().hex[:8].upper()}",
        timestamp_iso=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        mode="demo_simulated",
        model_used="Simulated Local Demo (No API call)",
        demo_label=demo["label"],
        farm=farm,
        assessment=assessment,
        action_plan=demo["action_plan"],
        image_filename=f"{scenario_key}_demo.png",
        image_width=720,
        image_height=480,
    )
    st.session_state["analysis_record"] = record
    st.session_state["preview_bytes"] = demo["image_bytes"]
    st.session_state["preview_label"] = f"{demo['badge']} — Illustrative placeholder"
    st.session_state["last_api_error"] = None
    st.session_state["demo_mode_active"] = True
    st.session_state["demo_label"] = demo["label"]
    st.session_state["assumptions"] = default_assumptions_for_assessment(assessment)
    st.session_state["scenarios"] = default_scenarios_for_farm(farm, assessment)
    st.session_state["enriched_action_plan"] = demo["action_plan"]


def _load_multi_field_demo() -> None:
    mf = get_multi_field_demo_scenario()
    st.session_state["fields"] = [f.model_copy(deep=True) for f in mf["fields"]]
    st.session_state["shared_resources"] = mf["resources"].model_copy(deep=True)
    # Also load Tomato Early Blight single-field context so Operational/Financial/Report pages are populated
    _load_single_demo("tomato_early_blight")
    st.session_state["demo_mode_active"] = True
    st.session_state["demo_label"] = mf["label"]


def _reset_workspace() -> None:
    st.session_state["analysis_record"] = None
    st.session_state["preview_bytes"] = None
    st.session_state["preview_label"] = None
    st.session_state["last_image_hash"] = None
    st.session_state["last_api_error"] = None
    st.session_state["demo_mode_active"] = False
    st.session_state["demo_label"] = None
    st.session_state["assumptions"] = None
    st.session_state["scenarios"] = None
    st.session_state["enriched_action_plan"] = None
    st.session_state["fields"] = []
    st.session_state["shared_resources"] = SharedResourceConfig(
        total_budget_inr=15000.0,
        total_worker_hours=24.0,
        total_input_units=20.0,
        input_availability_tier="good",
        planning_horizon_days=7,
    )


def _kpi_card(label: str, value: str, sub: str = "", accent: str = "primary") -> str:
    cls = f"ag-card-{accent}" if accent in ("primary", "accent", "warning", "critical") else "ag-card-primary"
    return (
        f"<div class='ag-card {cls}'>"
        f"<div class='ag-card-title'>{_esc(label)}</div>"
        f"<div class='ag-card-value'>{_esc(value)}</div>"
        f"<div class='ag-card-sub'>{_esc(sub)}</div>"
        f"</div>"
    )


def _progress_bar(label: str, used: float, total: float, unit_fmt: str = "num") -> str:
    pct = min(100.0, (used / total * 100.0)) if total > 0 else (100.0 if used > 0 else 0.0)
    fill_cls = "ag-progress-fill-crit" if pct >= 95 else ("ag-progress-fill-warn" if pct >= 75 else "ag-progress-fill")
    if unit_fmt == "inr":
        right = f"{format_inr(used)} / {format_inr(total)} ({pct:.0f}%)"
    else:
        right = f"{used:.1f} / {total:.1f} {unit_fmt} ({pct:.0f}%)"
    return (
        f"<div class='ag-progress-wrap'>"
        f"<div class='ag-progress-top'><span>{_esc(label)}</span><span>{_esc(right)}</span></div>"
        f"<div class='ag-progress-track'><div class='{fill_cls}' style='width:{pct:.1f}%'></div></div>"
        f"</div>"
    )


def _severity_badge(sev: str) -> str:
    s = (sev or "unknown").lower()
    cls = {"low": "ag-badge-low", "moderate": "ag-badge-moderate", "high": "ag-badge-high"}.get(s, "ag-badge-unknown")
    return f"<span class='ag-badge {cls}'>{_esc(s)} severity</span>"


def _source_badge(mode: str, is_demo: bool = False) -> str:
    if is_demo:
        return "<span class='ag-badge ag-badge-moderate'>Simulated Demo</span>"
    if mode == "ai_image":
        return "<span class='ag-badge ag-badge-ai'>AI Image</span>"
    return "<span class='ag-badge ag-badge-farmer'>Farmer-Reported</span>"


def _render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    status_label, pill_cls = _compute_ai_status()
    st.markdown(
        f"""
        <div class="ag-header">
          <div>
            <div class="ag-header-eyebrow">{_esc(eyebrow)}</div>
            <h1 class="ag-header-title">{_esc(title)}</h1>
            <div class="ag-header-sub">{_esc(subtitle)}</div>
          </div>
          <div>
            <span class="ag-pill {pill_cls}"><span class="ag-dot"></span>{_esc(status_label)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_demo_banner() -> None:
    if st.session_state["demo_mode_active"]:
        lbl = st.session_state["demo_label"] or "Simulated demonstration data active"
        st.markdown(
            f"<div class='ag-banner ag-banner-demo'><strong>SIMULATED DEMO DATA:</strong> "
            f"{_esc(lbl)} — All figures and visual assessments shown below are simulated locally "
            f"for demonstration, not live Gemini API outputs.</div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="ag-brand">
              <div class="ag-brand-mark">AS</div>
              <div>
                <div class="ag-brand-name">{_esc(APP_NAME)}</div>
                <div class="ag-brand-sub">Farm Triage &amp; Optimization</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation
        selected = st.radio(
            "Navigation",
            options=NAV_PAGES,
            index=NAV_PAGES.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in NAV_PAGES else 0,
            label_visibility="collapsed",
        )
        if selected != st.session_state["nav_page"]:
            st.session_state["nav_page"] = selected
            st.rerun()

        # AI connection status card
        status_label, pill_cls = _compute_ai_status()
        mode_text = (
            "Simulated Demo"
            if st.session_state["demo_mode_active"]
            else ("Live Workspace" if st.session_state["analysis_record"] or st.session_state["fields"] else "Ready / Onboarding")
        )
        st.markdown(
            f"""
            <div class="ag-ai-box">
              <div class="ag-ai-label">AI Connection Status</div>
              <span class="ag-pill {pill_cls}" style="padding:4px 9px; font-size:0.7rem;">
                <span class="ag-dot"></span>{_esc(status_label)}
              </span>
              <div style="margin-top:8px; color:#64748B; font-size:0.73rem;">
                <strong>Mode:</strong> {_esc(mode_text)}<br>
                <strong>Model:</strong> <code>{_esc(get_gemini_model())}</code>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Demo loaders
        st.markdown("##### Demonstration Data")
        if st.button("Load 3-Field Demo", width="stretch", type="secondary"):
            _load_multi_field_demo()
            st.rerun()

        with st.expander("Single-Field Demos"):
            if st.button("Tomato · Early Blight", width="stretch"):
                _load_single_demo("tomato_early_blight")
                st.rerun()
            if st.button("Potato · Late Blight", width="stretch"):
                _load_single_demo("potato_late_blight")
                st.rerun()
            if st.button("Healthy Crop Baseline", width="stretch"):
                _load_single_demo("healthy_crop")
                st.rerun()

        if st.session_state["analysis_record"] or st.session_state["fields"]:
            st.divider()
            if st.button("Reset Workspace", width="stretch"):
                _reset_workspace()
                st.rerun()

        st.divider()
        st.caption(
            "Privacy: Uploaded images in Real AI mode are sent in memory to Google Gemini and are not stored permanently."
        )

    return st.session_state["nav_page"]


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------
def _page_overview() -> None:
    _render_page_header(
        "Enterprise Agricultural Decision Platform",
        APP_TITLE,
        f"{APP_TAGLINE} Crop disease detection is the intake signal — operational risk visibility, "
        "loss prevention, and shared resource optimization drive the business decision.",
    )
    _render_demo_banner()

    # Primary actions
    cta1, cta2, cta3, _ = st.columns([1.2, 1.2, 1.2, 2.0])
    with cta1:
        if st.button("Start New Analysis", type="primary", width="stretch"):
            _go("AI Crop Scanner")
    with cta2:
        if st.button("Explore Demo", type="secondary", width="stretch"):
            _load_multi_field_demo()
            st.session_state["nav_page"] = "Resource Optimizer"
            st.rerun()
    with cta3:
        if st.button("Open Farm Triage", type="secondary", width="stretch"):
            _go("Farm Triage")

    fields: list[FieldRecord] = st.session_state["fields"]
    resources: SharedResourceConfig = st.session_state["shared_resources"]
    record: AnalysisRecord | None = st.session_state["analysis_record"]

    # Workflow explanation strip
    st.markdown(
        """
        <div class="ag-workflow">
          <div class="ag-wf-step">
            <div class="ag-wf-num">01 · Intake</div>
            <div class="ag-wf-title">Scan or Report</div>
            <div class="ag-wf-desc">Upload a leaf photo for Gemini screening or log a farmer-reported field issue.</div>
          </div>
          <div class="ag-wf-step">
            <div class="ag-wf-num">02 · Diagnose</div>
            <div class="ag-wf-title">Assess</div>
            <div class="ag-wf-desc">Capture suspected condition, visible severity, certainty, and expert verification needs.</div>
          </div>
          <div class="ag-wf-step">
            <div class="ag-wf-num">03 · Triage</div>
            <div class="ag-wf-title">Prioritize</div>
            <div class="ag-wf-desc">Compare fields by exposure, baseline loss, and cascading operational risk.</div>
          </div>
          <div class="ag-wf-step">
            <div class="ag-wf-num">04 · Allocate</div>
            <div class="ag-wf-title">Optimize</div>
            <div class="ag-wf-desc">Maximize total net savings within shared budget, worker-hours, and input stock.</div>
          </div>
          <div class="ag-wf-step">
            <div class="ag-wf-num">05 · Execute</div>
            <div class="ag-wf-title">Act</div>
            <div class="ag-wf-desc">Follow prioritized 24h and 7-day action plans and export advisory reports.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not fields and record is None:
        st.markdown(
            """
            <div class="ag-empty">
              <h3>No Farm Data Loaded Yet</h3>
              <p>Start by scanning a crop image in <strong>AI Crop Scanner</strong>, adding fields in <strong>Farm Triage</strong>,
              or clicking <strong>Explore Demo</strong> to load the simulated 3-field optimization scenario (₹15,000 shared budget).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Aggregate live KPIs (never fabricated)
    if fields:
        opt = optimize_multi_field_allocation(fields, resources)
        n_fields = len(fields)
        affected_acres = sum(f.affected_acres for f in fields)
        total_acres = sum(f.total_acres for f in fields)
        exposure = sum(ev.estimated_revenue_exposure for ev in opt.field_evaluations)
        net_savings = opt.optimal.total_net_savings
        budget_display = format_inr(resources.total_budget_inr)
        high_risk = sum(1 for f in fields if f.visible_severity == "high" or f.expert_review_required)
        risk_summary = f"{high_risk} high/urgent field(s)"
        risk_accent = "critical" if high_risk > 0 else "accent"
    else:
        assert record is not None
        n_fields = 1
        affected_acres = record.farm.affected_acres
        total_acres = record.farm.total_farm_acres
        assumptions = st.session_state["assumptions"] or default_assumptions_for_assessment(record.assessment)
        scenarios = st.session_state["scenarios"] or default_scenarios_for_farm(record.farm, record.assessment)
        dec = evaluate_and_rank_scenarios(scenarios, record.farm, assumptions, record.assessment)
        exposure = dec.recommended.base.estimated_revenue_exposure if dec.recommended else 0.0
        net_savings = dec.recommended.base.net_potential_savings if dec.recommended else 0.0
        budget_display = format_inr(record.farm.available_budget_inr)
        risk_summary = f"Severity: {record.assessment.visible_severity.title()}"
        risk_accent = "critical" if record.assessment.visible_severity == "high" else ("warning" if record.assessment.visible_severity == "moderate" else "accent")

    st.markdown(
        f"""
        <div class="ag-kpi-grid">
          {_kpi_card("Fields Assessed", str(n_fields), f"{total_acres:.1f} total acres tracked", "primary")}
          {_kpi_card("Affected Acreage", f"{affected_acres:.1f} ac", f"{(affected_acres / total_acres * 100) if total_acres else 0:.1f}% of tracked farm", "warning" if affected_acres > 0 else "accent")}
          {_kpi_card("Financial Exposure", format_inr(exposure), "Revenue at risk (user inputs)", "critical" if exposure > 0 else "accent")}
          {_kpi_card("Est. Net Savings", format_inr(net_savings, show_sign=True), "Optimal feasible allocation", "accent" if net_savings >= 0 else "critical")}
          {_kpi_card("Available Budget", budget_display, "Shared intervention cap", "primary")}
          {_kpi_card("Operational Risk", risk_summary, "Expert review flags monitored", risk_accent)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if fields:
        opt = optimize_multi_field_allocation(fields, resources)
        st.markdown("<div class='ag-section-title'>Portfolio Snapshot</div>", unsafe_allow_html=True)
        c1, c2 = st.columns([1.3, 1.0])
        with c1:
            st.plotly_chart(build_field_risk_comparison_chart(opt.field_evaluations), width="stretch")
        with c2:
            st.plotly_chart(build_budget_allocation_chart(opt), width="stretch")


# ---------------------------------------------------------------------------
# Page 2: AI Crop Scanner (Preserved Single-Field Real Gemini Workflow)
# ---------------------------------------------------------------------------
def _page_scanner() -> None:
    _render_page_header(
        "Supporting Intake Capability",
        "AI Crop Scanner",
        "Upload a crop or leaf photo for structured Gemini multimodal screening. "
        "Suspected findings can be sent directly into Multi-Field Farm Triage.",
    )
    _render_demo_banner()

    if st.session_state["last_api_error"]:
        st.error(st.session_state["last_api_error"])
        st.info(
            "AgriShield AI never silently replaces a failed AI call with fabricated results. "
            "Check your API configuration and retry, or load a clearly labelled Demo Scenario."
        )

    col_form, col_upload = st.columns([1.25, 0.95], gap="large")
    with col_form:
        st.markdown("<div class='ag-section-title'>Farm &amp; Field Context</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            farm_name = st.text_input("Farm / Field Name *", key="form_farm_name", placeholder="e.g., North Tomato Block")
            crop_type = st.selectbox("Crop Type", options=CROP_OPTIONS, key="form_crop_type")
            total_acres = st.number_input("Total Size (acres) *", min_value=0.1, max_value=100000.0, step=0.5, format="%.2f", key="form_total_acres")
            expected_revenue = st.number_input("Expected Revenue (INR) *", min_value=0.0, max_value=10000000000.0, step=5000.0, format="%.0f", key="form_expected_revenue")
            available_workers = st.number_input("Available Workers", min_value=0, max_value=100000, step=1, key="form_available_workers")
        with c2:
            farm_location = st.text_input("Location", key="form_farm_location", placeholder="e.g., Nashik, Maharashtra")
            growth_stage = st.selectbox("Growth Stage", options=GROWTH_STAGE_OPTIONS, key="form_growth_stage")
            affected_acres = st.number_input("Affected Acreage (user-supplied)", min_value=0.0, max_value=100000.0, step=0.25, format="%.2f", key="form_affected_acres")
            available_budget = st.number_input("Available Budget (INR) *", min_value=0.0, max_value=10000000000.0, step=1000.0, format="%.0f", key="form_available_budget")
            input_availability = st.selectbox("Input Availability", options=INPUT_AVAILABILITY_OPTIONS, key="form_input_availability")

        if affected_acres > total_acres:
            st.error("Estimated affected acreage cannot exceed total farm size.")
        farmer_observations = st.text_area("Optional Farmer Observations", key="form_observations", max_chars=1000, height=78)

    with col_upload:
        st.markdown("<div class='ag-section-title'>Leaf / Crop Image Upload</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            f"Supported: {', '.join(f.upper() for f in SUPPORTED_IMAGE_FORMATS)} (max {MAX_UPLOAD_SIZE_MB} MB)",
            type=list(SUPPORTED_IMAGE_FORMATS),
            accept_multiple_files=False,
        )

        validated_bytes: bytes | None = None
        img_dims: tuple[int, int] | None = None
        upload_error: str | None = None
        uploaded_filename: str | None = None
        uploaded_hash: str | None = None

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            uploaded_filename = uploaded_file.name
            uploaded_hash = hashlib.sha256(raw_bytes).hexdigest()
            try:
                validated_bytes, width, height, fmt = validate_and_prepare_image(raw_bytes, uploaded_filename)
                img_dims = (width, height)
                st.image(validated_bytes, caption=f"{uploaded_filename} ({width}x{height} px, {fmt})", width="stretch")
            except ImageValidationError as exc:
                upload_error = str(exc)
                st.error(upload_error)
        elif st.session_state["preview_bytes"] is not None:
            st.image(st.session_state["preview_bytes"], caption=st.session_state["preview_label"] or "Loaded preview", width="stretch")
        else:
            st.markdown(
                "<div class='ag-empty' style='padding:24px 16px;'><h3>No Image Selected</h3>"
                "<p>Upload a clear photo of a leaf or crop area, or load a Demo Scenario from the sidebar.</p></div>",
                unsafe_allow_html=True,
            )

        b1, b2 = st.columns(2)
        analyze_clicked = b1.button("Analyze Crop", type="primary", width="stretch")
        demo_clicked = b2.button("Load Single-Field Demo", type="secondary", width="stretch")

        if demo_clicked:
            _load_single_demo("tomato_early_blight")
            st.rerun()

        if analyze_clicked:
            st.session_state["last_api_error"] = None
            if not farm_name.strip():
                st.error("Please enter a Farm / Field Name before analyzing.")
                return
            if upload_error is not None:
                st.error(upload_error)
                return
            if validated_bytes is None or uploaded_hash is None:
                st.error("Please upload a valid crop image (JPG, JPEG, PNG, or WebP) first.")
                return
            try:
                farm = FarmProfile(
                    farm_name=farm_name,
                    farm_location=farm_location or "Not specified",
                    crop_type=crop_type,
                    total_farm_acres=float(total_acres),
                    affected_acres=float(affected_acres),
                    growth_stage=growth_stage,
                    expected_revenue_inr=float(expected_revenue),
                    available_budget_inr=float(available_budget),
                    available_workers=int(available_workers),
                    input_availability=input_availability,
                    farmer_observations=farmer_observations,
                )
            except ValidationError as exc:
                st.error(exc.errors()[0].get("msg", "Invalid farm input values."))
                return

            if not has_gemini_api_key():
                st.session_state["last_api_error"] = (
                    "GEMINI_API_KEY is not configured. Add it to .env locally or Render environment variables "
                    "to run live image analysis."
                )
                st.rerun()

            with st.spinner("Analyzing crop image with Gemini multimodal AI..."):
                try:
                    assessment, model_used = analyze_crop_image(validated_bytes, farm)
                except AIEngineError as exc:
                    st.session_state["last_api_error"] = str(exc)
                    st.session_state["ai_verified"] = False
                    st.rerun()

            # Mark AI as verified ONLY after a real API call succeeded!
            st.session_state["ai_verified"] = True
            st.session_state["demo_mode_active"] = False
            st.session_state["demo_label"] = None

            assumptions = default_assumptions_for_assessment(assessment)
            scenarios = default_scenarios_for_farm(farm, assessment)
            decision = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)

            with st.spinner("Generating prioritized recovery plan..."):
                action_plan = generate_ai_action_plan(farm, assessment, decision.recommended)

            record = AnalysisRecord(
                analysis_id=f"AG-{uuid.uuid4().hex[:8].upper()}",
                timestamp_iso=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                mode="real_ai",
                model_used=model_used,
                demo_label=None,
                farm=farm,
                assessment=assessment,
                action_plan=action_plan,
                image_filename=uploaded_filename,
                image_width=img_dims[0] if img_dims else None,
                image_height=img_dims[1] if img_dims else None,
            )
            st.session_state["analysis_record"] = record
            st.session_state["preview_bytes"] = validated_bytes
            st.session_state["preview_label"] = f"Uploaded: {uploaded_filename}"
            st.session_state["last_image_hash"] = uploaded_hash
            st.session_state["assumptions"] = assumptions
            st.session_state["scenarios"] = scenarios
            st.session_state["enriched_action_plan"] = action_plan
            st.rerun()

    # Display active assessment below scanner
    record: AnalysisRecord | None = st.session_state["analysis_record"]
    if record is not None:
        ai = record.assessment
        st.divider()
        st.markdown("<div class='ag-section-title'>Latest Visual Screening Result</div>", unsafe_allow_html=True)
        left, right = st.columns([1.3, 0.9], gap="large")
        with left:
            st.markdown(
                f"""
                <div class="ag-card {'ag-card-critical' if ai.visible_severity == 'high' else ('ag-card-warning' if ai.assessment_status in ('suspected_disease', 'uncertain') else 'ag-card-accent')}">
                  <div class="ag-card-title">Suspected Condition Screening (Not Confirmed Diagnosis)</div>
                  <div style="font-size:1.25rem; font-weight:800; color:#0B2118; margin-bottom:6px;">
                    {_esc(ai.detected_crop)} — {_esc(ai.suspected_disease)}
                  </div>
                  {_severity_badge(ai.visible_severity)}
                  <span class="ag-badge ag-badge-farmer">Certainty: {_esc(CERTAINTY_LABELS.get(ai.qualitative_certainty, ai.qualitative_certainty))}</span>
                  <span class="ag-badge ag-badge-unknown">Urgency: {_esc(URGENCY_LABELS.get(ai.recommended_urgency, ai.recommended_urgency))}</span>
                  <div class="ag-card-sub" style="margin-top:8px;">
                    Status: {_esc(STATUS_LABELS.get(ai.assessment_status, ai.assessment_status))} &nbsp;|&nbsp;
                    Category: {_esc(ai.disease_category)}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if ai.visible_symptoms:
                st.markdown("**Visible Symptoms**")
                for s in ai.visible_symptoms:
                    st.markdown(f"- {s}")
            if ai.alternative_diagnoses:
                st.markdown("**Alternative Possible Diagnoses**")
                for alt in ai.alternative_diagnoses:
                    st.markdown(f"- {alt}")
        with right:
            st.markdown(
                f"<div class='ag-card ag-card-warning'><div class='ag-card-title'>Expert Verification</div>"
                f"<div style='font-size:0.86rem;'>{_esc(ai.recommended_expert_verification)}</div></div>",
                unsafe_allow_html=True,
            )
            if st.button("Add This Field to Farm Triage", type="primary", width="stretch"):
                loss_default = default_assumptions_for_assessment(ai).loss_rate_base
                cost_default = round(max(1500.0, record.farm.affected_acres * 3500.0) / 100.0) * 100.0
                new_field = FieldRecord(
                    field_id=f"F-{uuid.uuid4().hex[:5].upper()}",
                    field_name=record.farm.farm_name,
                    crop_type=ai.detected_crop if ai.detected_crop != "Unknown" else record.farm.crop_type,
                    total_acres=record.farm.total_farm_acres,
                    affected_acres=record.farm.affected_acres,
                    growth_stage=record.farm.growth_stage,
                    expected_revenue_inr=record.farm.expected_revenue_inr,
                    assessment_mode="ai_image",
                    data_source_label="Simulated AI Assessment (Demo)" if record.mode == "demo_simulated" else f"AI Image ({record.model_used})",
                    known_or_suspected_problem=ai.suspected_disease,
                    visible_severity=ai.visible_severity,
                    loss_rate=loss_default,
                    intervention_cost_inr=0.0 if ai.assessment_status == "healthy" else cost_default,
                    effectiveness=0.0 if ai.assessment_status == "healthy" else 0.60,
                    required_worker_hours=0.0 if ai.assessment_status == "healthy" else max(4.0, record.farm.affected_acres * 4.0),
                    required_input_units=0.0 if ai.assessment_status == "healthy" else max(2.0, record.farm.affected_acres * 3.0),
                    required_input_tier="none" if ai.assessment_status == "healthy" else "moderate",
                    urgency=ai.recommended_urgency,
                    expert_review_required=ai.recommended_urgency in ("urgent_expert_review", "prompt_expert_review"),
                    ai_assessment=ai,
                    image_bytes_available=True,
                )
                if len(st.session_state["fields"]) < MAX_OPTIMIZER_FIELDS:
                    st.session_state["fields"].append(new_field)
                    st.success(f"Added '{new_field.field_name}' to Farm Triage.")
                else:
                    st.error(f"MVP optimizer limit reached ({MAX_OPTIMIZER_FIELDS} fields).")


# ---------------------------------------------------------------------------
# Page 3: Multi-Field Farm Triage (Core Innovation)
# ---------------------------------------------------------------------------
def _page_farm_triage() -> None:
    _render_page_header(
        "Core Innovation · Multi-Field Portfolio",
        "Farm Triage",
        "Manage independent agricultural fields using either AI image-based screening or "
        "farmer-reported known issues — no image upload required when the issue is already known.",
    )
    _render_demo_banner()

    fields: list[FieldRecord] = st.session_state["fields"]
    resources: SharedResourceConfig = st.session_state["shared_resources"]

    # Add new field form
    with st.expander("Add a New Field to Triage Portfolio", expanded=(len(fields) == 0)):
        if len(fields) >= MAX_OPTIMIZER_FIELDS:
            st.warning(f"Maximum of {MAX_OPTIMIZER_FIELDS} fields reached for exact MVP optimization.")
        else:
            mode_choice = st.radio(
                "Assessment Mode",
                options=["Farmer-reported known disease (no image required)", "AI image-based assessment (optional image)"],
                horizontal=True,
                key="new_field_mode",
            )
            is_ai_mode = mode_choice.startswith("AI image")
            with st.form("add_field_form", clear_on_submit=True):
                fc1, fc2, fc3 = st.columns(3)
                with fc1:
                    f_name = st.text_input("Field Name *", placeholder="e.g., Field D — West Block")
                    f_crop = st.selectbox("Crop Type", options=[c for c in CROP_OPTIONS if c != "Auto-detect from image"])
                    f_total = st.number_input("Total Acreage *", min_value=0.1, max_value=10000.0, value=5.0, step=0.5)
                    f_affected = st.number_input("Affected Acreage", min_value=0.0, max_value=10000.0, value=1.0, step=0.25)
                with fc2:
                    f_stage = st.selectbox("Growth Stage", options=GROWTH_STAGE_OPTIONS)
                    f_revenue = st.number_input("Expected Revenue (INR) *", min_value=0.0, value=200000.0, step=5000.0)
                    f_problem = st.text_input("Known Disease / Suspected Problem", placeholder="e.g., Early Blight")
                    f_sev = st.selectbox("Visible Severity", options=["low", "moderate", "high", "unknown"], index=1)
                with fc3:
                    f_loss_pct = st.slider("Assumed Loss Rate (%)", 0, 100, 35, step=1)
                    f_cost = st.number_input("Est. Intervention Cost (INR)", min_value=0.0, value=6000.0, step=500.0)
                    f_eff_pct = st.slider("Assumed Effectiveness (%)", 0, 100, 65, step=5)
                    f_hrs = st.number_input("Required Worker-Hours", min_value=0.0, value=8.0, step=1.0)
                fc4, fc5, fc6 = st.columns(3)
                with fc4:
                    f_units = st.number_input("Required Input Units", min_value=0.0, value=5.0, step=1.0)
                with fc5:
                    f_tier = st.selectbox("Required Input Tier", options=[t[0] for t in INPUT_TIER_OPTIONS], index=1)
                with fc6:
                    f_urgent = st.checkbox("Urgent / Expert Review Required", value=False)

                f_image = None
                if is_ai_mode:
                    f_image = st.file_uploader(
                        "Optional Crop Image (used with Gemini when GEMINI_API_KEY is configured)",
                        type=list(SUPPORTED_IMAGE_FORMATS),
                        key="new_field_img",
                    )

                submitted = st.form_submit_button("Add Field to Portfolio", type="primary")
                if submitted:
                    if not f_name.strip():
                        st.error("Field Name is required.")
                    elif f_affected > f_total:
                        st.error("Affected acreage cannot exceed total acreage.")
                    else:
                        detected_prob = f_problem.strip() or "Unspecified condition"
                        detected_sev: VisibleSeverity = f_sev  # type: ignore[assignment]
                        detected_urg: UrgencyLevel = "urgent_expert_review" if f_urgent else "elevated_monitoring"
                        source_label = "Farmer-reported"
                        ai_obj = None
                        has_img = False

                        if is_ai_mode and f_image is not None:
                            try:
                                raw = f_image.getvalue()
                                prep_bytes, _, _, _ = validate_and_prepare_image(raw, f_image.name)
                                has_img = True
                                if has_gemini_api_key():
                                    tmp_farm = FarmProfile(
                                        farm_name=f_name,
                                        crop_type=f_crop,
                                        total_farm_acres=float(f_total),
                                        affected_acres=float(f_affected),
                                        growth_stage=f_stage,
                                        expected_revenue_inr=float(f_revenue),
                                        available_budget_inr=resources.total_budget_inr,
                                        available_workers=1,
                                    )
                                    with st.spinner("Screening uploaded field image with Gemini..."):
                                        ai_obj, model_used = analyze_crop_image(prep_bytes, tmp_farm)
                                    st.session_state["ai_verified"] = True
                                    st.session_state["demo_mode_active"] = False
                                    detected_prob = ai_obj.suspected_disease
                                    detected_sev = ai_obj.visible_severity
                                    detected_urg = ai_obj.recommended_urgency
                                    source_label = f"AI Image ({model_used})"
                                else:
                                    source_label = "Image attached (AI key not set; user-entered risk used)"
                            except (ImageValidationError, AIEngineError) as exc:
                                st.warning(f"Image screening skipped: {exc}")
                                source_label = "Farmer-reported (image screening failed)"

                        rec = FieldRecord(
                            field_id=f"F-{uuid.uuid4().hex[:5].upper()}",
                            field_name=f_name.strip(),
                            crop_type=f_crop,
                            total_acres=float(f_total),
                            affected_acres=float(f_affected),
                            growth_stage=f_stage,
                            expected_revenue_inr=float(f_revenue),
                            assessment_mode="ai_image" if (is_ai_mode and ai_obj is not None) else "farmer_reported",
                            data_source_label=source_label,
                            known_or_suspected_problem=detected_prob,
                            visible_severity=detected_sev,
                            loss_rate=f_loss_pct / 100.0,
                            intervention_cost_inr=float(f_cost),
                            effectiveness=f_eff_pct / 100.0,
                            required_worker_hours=float(f_hrs),
                            required_input_units=float(f_units),
                            required_input_tier=f_tier,  # type: ignore[arg-type]
                            urgency=detected_urg,
                            expert_review_required=bool(f_urgent or detected_urg == "urgent_expert_review"),
                            ai_assessment=ai_obj,
                            image_bytes_available=has_img,
                        )
                        st.session_state["fields"].append(rec)
                        st.success(f"Added '{rec.field_name}'.")
                        st.rerun()

    if not fields:
        st.markdown(
            "<div class='ag-empty'><h3>No Fields Added Yet</h3>"
            "<p>Use the form above to add fields, or click <strong>Load 3-Field Demo</strong> in the sidebar "
            "to inspect the simulated Tomato, Potato, and Soybean triage portfolio.</p></div>",
            unsafe_allow_html=True,
        )
        return

    # Evaluate fields deterministically
    opt = optimize_multi_field_allocation(fields, resources)
    st.plotly_chart(build_field_risk_comparison_chart(opt.field_evaluations), width="stretch")

    # Field-level risk cards
    st.markdown("<div class='ag-section-title'>Field Risk Cards &amp; Data Provenance</div>", unsafe_allow_html=True)
    cols = st.columns(min(3, len(fields)))
    for idx, ev in enumerate(opt.field_evaluations):
        f = ev.field
        card_cls = "ag-field-urgent" if f.expert_review_required else ("ag-field-selected" if ev.net_savings_if_treated > 0 else "ag-field-deferred")
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="ag-field-card {card_cls}">
                  <div class="ag-field-head">
                    <div>
                      <div class="ag-field-name">{_esc(f.field_name)}</div>
                      <div class="ag-field-meta">{_esc(f.crop_type)} · {f.affected_acres:.1f}/{f.total_acres:.1f} ac · {_esc(f.growth_stage)}</div>
                    </div>
                  </div>
                  <div style="margin-bottom:8px;">
                    {_source_badge(f.assessment_mode, is_demo=st.session_state['demo_mode_active'])}
                    {_severity_badge(f.visible_severity)}
                    {"<span class='ag-badge ag-badge-high'>Expert Review</span>" if f.expert_review_required else ""}
                  </div>
                  <div style="font-size:0.8rem; color:#172B20; margin-bottom:8px;">
                    {_esc(f.known_or_suspected_problem)}
                  </div>
                  <div class="ag-field-metrics">
                    <div><div class="ag-metric-lbl">Baseline Loss</div><div class="ag-metric-val">{format_inr(ev.baseline_potential_loss)}</div></div>
                    <div><div class="ag-metric-lbl">Intv. Cost</div><div class="ag-metric-val">{format_inr(ev.intervention_cost)}</div></div>
                    <div><div class="ag-metric-lbl">Residual</div><div class="ag-metric-val">{format_inr(ev.residual_loss_if_treated)}</div></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Comparison table
    st.markdown("<div class='ag-section-title'>Field Comparison Table</div>", unsafe_allow_html=True)
    df = pd.DataFrame(
        [
            {
                "Field": ev.field.field_name,
                "Crop": ev.field.crop_type,
                "Source": ev.field.data_source_label,
                "Severity": ev.field.visible_severity.title(),
                "Affected / Total (ac)": f"{ev.field.affected_acres:.1f} / {ev.field.total_acres:.1f}",
                "Baseline Loss": format_inr(ev.baseline_potential_loss),
                "Intv. Cost": format_inr(ev.intervention_cost),
                "Residual Loss": format_inr(ev.residual_loss_if_treated),
                "Loss Avoided": format_inr(ev.loss_avoided_if_treated),
                "Net Savings": format_inr(ev.net_savings_if_treated, show_sign=True),
                "Worker-Hours": f"{ev.field.required_worker_hours:.1f}",
                "Input Units": f"{ev.field.required_input_units:.1f}",
                "Expert Review": "Required" if ev.field.expert_review_required else "Standard",
            }
            for ev in opt.field_evaluations
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)

    # Edit or remove fields
    with st.expander("Edit or Remove Existing Fields", expanded=False):
        for idx, f in enumerate(fields):
            ec1, ec2, ec3, ec4, ec5 = st.columns([1.8, 1.0, 1.0, 1.0, 0.7])
            ec1.markdown(f"**{f.field_name}** ({f.crop_type})")
            new_loss = ec2.number_input("Loss %", 0.0, 100.0, float(round(f.loss_rate * 100, 2)), step=1.0, key=f"edit_loss_{f.field_id}")
            new_cost = ec3.number_input("Cost (INR)", 0.0, 10000000.0, float(f.intervention_cost_inr), step=500.0, key=f"edit_cost_{f.field_id}")
            new_eff = ec4.number_input("Eff. %", 0.0, 100.0, float(round(f.effectiveness * 100, 2)), step=1.0, key=f"edit_eff_{f.field_id}")
            if ec5.button("Remove", key=f"rm_field_{f.field_id}", width="stretch"):
                st.session_state["fields"].pop(idx)
                st.rerun()
            # Apply live inline edits cleanly
            st.session_state["fields"][idx] = f.model_copy(
                update={
                    "loss_rate": new_loss / 100.0,
                    "intervention_cost_inr": float(new_cost),
                    "effectiveness": new_eff / 100.0,
                }
            )


# ---------------------------------------------------------------------------
# Page 4: Operational Intelligence (Enhanced Domino Graph)
# ---------------------------------------------------------------------------
def _page_operational() -> None:
    _render_page_header(
        "Dependency Intelligence",
        "Operational Intelligence",
        "Visualize potential cascading consequences across 12 interconnected farm operations. "
        "Distinguishes potentially affected areas from indirect and low immediate exposure.",
    )
    _render_demo_banner()

    record: AnalysisRecord | None = st.session_state["analysis_record"]
    if record is None:
        st.markdown(
            "<div class='ag-empty'><h3>No Operational Assessment Available</h3>"
            "<p>Run an image scan in <strong>AI Crop Scanner</strong> or load a Demo Scenario from the sidebar "
            "to inspect the interactive domino-effect dependency graph.</p></div>",
            unsafe_allow_html=True,
        )
        return

    engine = OperationalDependencyEngine()
    items, node_status = engine.analyze_impacts(record.assessment, record.farm)

    counts = {
        "Potentially Affected": sum(1 for v in node_status.values() if v == "Potentially Affected"),
        "Monitor Closely": sum(1 for v in node_status.values() if v == "Monitor Closely"),
        "Indirect Exposure": sum(1 for v in node_status.values() if v == "Indirect Exposure"),
        "Low Immediate Exposure": sum(1 for v in node_status.values() if v == "Low Immediate Exposure"),
    }
    st.markdown(
        f"""
        <div class="ag-kpi-grid">
          {_kpi_card("Potentially Affected", str(counts["Potentially Affected"]), "Direct operational exposure", "critical" if counts["Potentially Affected"] else "accent")}
          {_kpi_card("Monitor Closely", str(counts["Monitor Closely"]), "Watch for cascading triggers", "warning" if counts["Monitor Closely"] else "accent")}
          {_kpi_card("Indirect Exposure", str(counts["Indirect Exposure"]), "Downstream dependency path", "primary")}
          {_kpi_card("Low Immediate", str(counts["Low Immediate Exposure"]), "Routine watch only", "accent")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(engine.build_plotly_graph(node_status, record.assessment), width="stretch")

    st.markdown("<div class='ag-section-title'>Operational Priority &amp; Business Consequences</div>", unsafe_allow_html=True)
    df = pd.DataFrame(
        [
            {
                "Operation": it.operation,
                "Status": it.impact_status,
                "Priority": it.priority,
                "Impact Explanation": it.impact_explanation,
                "Possible Consequence": it.business_consequence,
                "Suggested Mitigation": it.suggested_mitigation,
                "Dependency Path": it.dependency_path,
            }
            for it in items
        ]
    )
    st.dataframe(df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 5: Financial Intelligence (Preserved Single-Field Deterministic Analytics)
# ---------------------------------------------------------------------------
def _page_financial() -> None:
    _render_page_header(
        "Deterministic Financial Analytics",
        "Financial Intelligence",
        "Transparent scenario calculations run entirely in Python — edit loss rates, costs, "
        "and effectiveness instantaneously with zero AI re-calls.",
    )
    _render_demo_banner()

    record: AnalysisRecord | None = st.session_state["analysis_record"]
    if record is None:
        st.markdown(
            "<div class='ag-empty'><h3>No Field Analysis Active</h3>"
            "<p>Complete a scan in <strong>AI Crop Scanner</strong> or load a Demo Scenario to inspect "
            "Low/Base/High financial impact scenarios.</p></div>",
            unsafe_allow_html=True,
        )
        return

    farm = record.farm
    ai = record.assessment
    if st.session_state["assumptions"] is None:
        st.session_state["assumptions"] = default_assumptions_for_assessment(ai)
    if st.session_state["scenarios"] is None:
        st.session_state["scenarios"] = default_scenarios_for_farm(farm, ai)

    cur_assumptions: FinancialAssumptions = st.session_state["assumptions"]
    with st.expander("Adjust Loss Rate Assumptions (Low / Base / High %)", expanded=True):
        s1, s2, s3 = st.columns(3)
        low_pct = s1.slider("Low Loss Rate (%)", 0, 100, int(round(cur_assumptions.loss_rate_low * 100)), key=f"fin_low_{record.analysis_id}")
        base_pct = s2.slider("Base Loss Rate (%)", 0, 100, int(round(cur_assumptions.loss_rate_base * 100)), key=f"fin_base_{record.analysis_id}")
        high_pct = s3.slider("High Loss Rate (%)", 0, 100, int(round(cur_assumptions.loss_rate_high * 100)), key=f"fin_high_{record.analysis_id}")
        if not (low_pct <= base_pct <= high_pct):
            st.warning("Loss rates ordered automatically so Low ≤ Base ≤ High.")
            low_pct, base_pct, high_pct = sorted([low_pct, base_pct, high_pct])

    assumptions = FinancialAssumptions(
        loss_rate_low=low_pct / 100.0,
        loss_rate_base=base_pct / 100.0,
        loss_rate_high=high_pct / 100.0,
    )
    st.session_state["assumptions"] = assumptions

    current_scenarios: list[ScenarioInput] = st.session_state["scenarios"]
    edited_scenarios: list[ScenarioInput] = []
    with st.expander("Customize Scenario Costs & Effectiveness", expanded=False):
        for sc in current_scenarios:
            if sc.is_baseline:
                edited_scenarios.append(sc)
                continue
            c1, c2, c3 = st.columns([1.6, 1.0, 1.0])
            c1.markdown(f"**{sc.name}**")
            nc = c2.number_input("Cost (INR)", 0.0, 10000000.0, float(sc.intervention_cost_inr), step=500.0, key=f"sc_cost_{record.analysis_id}_{sc.scenario_id}")
            ne = c3.slider("Eff. (%)", 0, 100, int(round(sc.effectiveness * 100)), step=5, key=f"sc_eff_{record.analysis_id}_{sc.scenario_id}")
            edited_scenarios.append(sc.model_copy(update={"intervention_cost_inr": float(nc), "effectiveness": ne / 100.0}))
    st.session_state["scenarios"] = edited_scenarios

    decision = evaluate_and_rank_scenarios(edited_scenarios, farm, assumptions, ai)
    rec = decision.recommended

    banner_cls = "ag-banner-warn" if decision.no_active_affordable and ai.assessment_status not in ("healthy", "invalid_image") else "ag-banner-rec"
    st.markdown(f"<div class='ag-banner {banner_cls}'><strong>{_esc(decision.headline)}</strong><br>{_esc(decision.rationale)}</div>", unsafe_allow_html=True)
    if decision.urgent_advisory_note:
        st.markdown(f"<div class='ag-banner ag-banner-warn'><strong>Urgency Safeguard:</strong> {_esc(decision.urgent_advisory_note)}</div>", unsafe_allow_html=True)

    if rec is not None:
        b = rec.base
        roi_str = f"{b.roi_percentage:.0f}%" if b.roi_percentage is not None else "N/A (₹0 cost)"
        st.markdown(
            f"""
            <div class="ag-kpi-grid">
              {_kpi_card("Expected Revenue", format_inr(b.expected_total_revenue), "Gross user estimate", "primary")}
              {_kpi_card("Revenue Exposure", format_inr(b.estimated_revenue_exposure), f"{b.affected_area_fraction * 100:.1f}% affected", "warning")}
              {_kpi_card("Baseline Loss", format_inr(b.baseline_potential_loss), f"At {b.loss_rate * 100:.0f}% loss rate", "critical")}
              {_kpi_card("Intervention Cost", format_inr(b.intervention_cost), f"ROI: {roi_str}", "primary")}
              {_kpi_card("Net Potential Savings", format_inr(b.net_potential_savings, show_sign=True), "vs. no intervention", "accent" if b.net_potential_savings >= 0 else "critical")}
              {_kpi_card("Remaining Budget", format_inr(b.remaining_budget), f"of {format_inr(farm.available_budget_inr)}", "accent" if b.remaining_budget >= 0 else "critical")}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"Estimated Revenue Retained (Base): **{format_inr(b.estimated_revenue_retained)}** "
            "(NOT net farm profit — routine operating expenses are excluded)."
        )

    c1, c2 = st.columns(2)
    c1.plotly_chart(build_cost_and_impact_chart(decision.results), width="stretch")
    c2.plotly_chart(build_revenue_retained_chart(decision.results), width="stretch")
    st.plotly_chart(build_sensitivity_chart(decision.results), width="stretch")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Rank": f"#{r.rank}" if r.rank is not None else "Excluded",
                    "Scenario": r.scenario.name,
                    "Feasibility": r.feasibility_status,
                    "Cost": format_inr(r.base.intervention_cost),
                    "Eff.": f"{r.base.effectiveness * 100:.0f}%",
                    "Residual Loss": format_inr(r.base.residual_potential_loss),
                    "Total Impact": format_inr(r.base.total_financial_impact),
                    "Net Savings": format_inr(r.base.net_potential_savings, show_sign=True),
                    "Remaining Budget": format_inr(r.base.remaining_budget),
                    "ROI": f"{r.base.roi_percentage:.0f}%" if r.base.roi_percentage is not None else "N/A",
                }
                for r in decision.results
            ]
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page 6: Resource Optimizer & What-If Simulator (Hero Differentiation)
# ---------------------------------------------------------------------------
def _page_optimizer() -> None:
    _render_page_header(
        "Core Product Differentiation · What-If Simulator",
        "Shared Resource Optimizer",
        "Exact deterministic combination search maximizes total estimated net savings across multiple fields "
        "under shared budget, labour, and input constraints — recalculated instantaneously with zero AI calls.",
    )
    _render_demo_banner()

    fields: list[FieldRecord] = st.session_state["fields"]
    if not fields:
        st.markdown(
            "<div class='ag-empty'><h3>No Multi-Field Portfolio Loaded</h3>"
            "<p>Add fields in <strong>Farm Triage</strong> or click <strong>Explore 3-Field Demo</strong> below "
            "to run exact shared resource optimization across Tomato, Potato, and Soybean blocks.</p></div>",
            unsafe_allow_html=True,
        )
        if st.button("Explore 3-Field Demo (Simulated)", type="primary"):
            _load_multi_field_demo()
            st.rerun()
        return

    cur_res: SharedResourceConfig = st.session_state["shared_resources"]

    # Interactive Shared Resource Controls (What-If Simulator)
    st.markdown("<div class='ag-section-title'>Shared Farm Constraints (What-If Controls)</div>", unsafe_allow_html=True)
    rc1, rc2, rc3, rc4, rc5 = st.columns(5)
    budget = rc1.number_input("Shared Budget (INR)", min_value=0.0, max_value=100000000.0, value=float(cur_res.total_budget_inr), step=1000.0)
    hours = rc2.number_input("Worker-Hours Available", min_value=0.0, max_value=10000.0, value=float(cur_res.total_worker_hours), step=2.0)
    units = rc3.number_input("Input Units Available", min_value=0.0, max_value=10000.0, value=float(cur_res.total_input_units), step=1.0)
    tier_keys = [t[0] for t in INPUT_TIER_OPTIONS]
    tier = rc4.selectbox("Input Supply Tier", options=tier_keys, index=tier_keys.index(cur_res.input_availability_tier))
    horizon = rc5.number_input("Horizon (Days)", min_value=1, max_value=90, value=int(cur_res.planning_horizon_days), step=1)

    resources = SharedResourceConfig(
        total_budget_inr=float(budget),
        total_worker_hours=float(hours),
        total_input_units=float(units),
        input_availability_tier=tier,  # type: ignore[arg-type]
        planning_horizon_days=int(horizon),
    )
    st.session_state["shared_resources"] = resources

    # Optional field-level What-If overrides right inside the simulator (zero AI calls)
    with st.expander("What-If Field Assumptions (Loss Rates, Costs, Effectiveness)", expanded=False):
        updated_fields: list[FieldRecord] = []
        for f in fields:
            wc1, wc2, wc3, wc4 = st.columns([1.6, 1.0, 1.0, 1.0])
            wc1.markdown(f"**{f.field_name}** ({f.crop_type})")
            w_loss = wc2.slider(
                "Loss %",
                0,
                100,
                int(round(f.loss_rate * 100)),
                step=1,
                key=f"wi_loss_{f.field_id}",
            )
            w_cost = wc3.number_input(
                "Cost (INR)",
                0.0,
                10000000.0,
                float(f.intervention_cost_inr),
                step=500.0,
                key=f"wi_cost_{f.field_id}",
            )
            w_eff = wc4.number_input(
                "Eff. %",
                0.0,
                100.0,
                float(round(f.effectiveness * 100, 2)),
                step=1.0,
                key=f"wi_eff_{f.field_id}",
            )
            # Preserve exact float effectiveness when user has not changed rounded percentage
            eff_val = f.effectiveness if abs(w_eff - round(f.effectiveness * 100, 2)) < 1e-6 else w_eff / 100.0
            loss_val = f.loss_rate if w_loss == int(round(f.loss_rate * 100)) else w_loss / 100.0
            updated_fields.append(
                f.model_copy(
                    update={
                        "loss_rate": loss_val,
                        "intervention_cost_inr": float(w_cost),
                        "effectiveness": eff_val,
                    }
                )
            )
        fields = updated_fields
        st.session_state["fields"] = updated_fields

    opt = optimize_multi_field_allocation(fields, resources)
    best = opt.optimal

    # Rationale banner + Urgent expert guardrail
    b_cls = "ag-banner-warn" if opt.no_feasible_active_intervention else "ag-banner-rec"
    st.markdown(
        f"<div class='ag-banner {b_cls}'><strong>Optimal Financial Allocation: "
        f"{_esc(', '.join(best.selected_field_names) if best.selected_field_names else 'No Active Interventions Selected')}</strong><br>"
        f"{_esc(best.rationale)}</div>",
        unsafe_allow_html=True,
    )
    if opt.urgent_safeguard_note:
        st.markdown(
            f"<div class='ag-banner ag-banner-warn'><strong>Safety Override Notice:</strong> {_esc(opt.urgent_safeguard_note)}</div>",
            unsafe_allow_html=True,
        )

    # Executive Optimization KPIs
    st.markdown(
        f"""
        <div class="ag-kpi-grid">
          {_kpi_card("Baseline Potential Loss", format_inr(best.total_baseline_loss), f"Across {len(fields)} field(s)", "critical")}
          {_kpi_card("Total Expenditure", format_inr(best.total_intervention_cost), f"Remaining: {format_inr(best.remaining_budget)}", "primary")}
          {_kpi_card("Est. Loss Avoided", format_inr(best.total_loss_avoided), "On selected fields", "accent")}
          {_kpi_card("Net Potential Savings", format_inr(best.total_net_savings, show_sign=True), "Avoided minus expenditure", "accent" if best.total_net_savings > 0 else "warning")}
          {_kpi_card("Residual Loss (Farm)", format_inr(best.total_residual_loss), "Treated + untreated fields", "warning")}
          {_kpi_card("Remaining Budget", format_inr(best.remaining_budget), f"Of {format_inr(resources.total_budget_inr)} cap", "primary")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Resource utilization progress bars
    st.markdown("<div class='ag-section-title'>Shared Resource Utilization</div>", unsafe_allow_html=True)
    pb1, pb2, pb3 = st.columns(3)
    pb1.markdown(_progress_bar("Budget Allocated", best.total_intervention_cost, resources.total_budget_inr, "inr"), unsafe_allow_html=True)
    pb2.markdown(_progress_bar("Worker-Hours Allocated", best.allocated_worker_hours, resources.total_worker_hours, "hrs"), unsafe_allow_html=True)
    pb3.markdown(_progress_bar("Input Units Allocated", best.allocated_input_units, resources.total_input_units, "units"), unsafe_allow_html=True)

    # Selected vs Deferred Intervention Cards
    st.markdown("<div class='ag-section-title'>Selected vs. Deferred Field Interventions</div>", unsafe_allow_html=True)
    sel_ids = set(best.selected_field_ids)
    col_sel, col_def = st.columns(2, gap="large")
    with col_sel:
        st.markdown(f"**Selected for Allocation ({len(best.selected_field_ids)})**")
        sel_evals = [ev for ev in opt.field_evaluations if ev.field.field_id in sel_ids]
        if not sel_evals:
            st.caption("No active interventions fit profitably inside current constraints.")
        for ev in sel_evals:
            st.markdown(
                f"""
                <div class="ag-field-card ag-field-selected">
                  <div class="ag-field-head">
                    <div>
                      <div class="ag-field-name">{_esc(ev.field.field_name)}</div>
                      <div class="ag-field-meta">{_esc(ev.field.crop_type)} · {_esc(ev.field.known_or_suspected_problem)}</div>
                    </div>
                    <span class="ag-badge ag-badge-low">Selected</span>
                  </div>
                  <div class="ag-field-metrics">
                    <div><div class="ag-metric-lbl">Cost</div><div class="ag-metric-val">{format_inr(ev.intervention_cost)}</div></div>
                    <div><div class="ag-metric-lbl">Loss Avoided</div><div class="ag-metric-val">{format_inr(ev.loss_avoided_if_treated)}</div></div>
                    <div><div class="ag-metric-lbl">Net Savings</div><div class="ag-metric-val">{format_inr(ev.net_savings_if_treated, show_sign=True)}</div></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with col_def:
        st.markdown(f"**Deferred Under Current Constraints ({len(best.deferred_field_ids)})**")
        def_evals = [ev for ev in opt.field_evaluations if ev.field.field_id not in sel_ids]
        if not def_evals:
            st.caption("All fields are funded under the current resource envelope.")
        for ev in def_evals:
            urgent_tag = "<span class='ag-badge ag-badge-high'>Inspect First</span>" if ev.field.expert_review_required else "<span class='ag-badge ag-badge-unknown'>Deferred</span>"
            st.markdown(
                f"""
                <div class="ag-field-card {'ag-field-urgent' if ev.field.expert_review_required else 'ag-field-deferred'}">
                  <div class="ag-field-head">
                    <div>
                      <div class="ag-field-name">{_esc(ev.field.field_name)}</div>
                      <div class="ag-field-meta">{_esc(ev.field.crop_type)} · {_esc(ev.field.known_or_suspected_problem)}</div>
                    </div>
                    {urgent_tag}
                  </div>
                  <div class="ag-field-metrics">
                    <div><div class="ag-metric-lbl">Baseline Loss</div><div class="ag-metric-val">{format_inr(ev.baseline_potential_loss)}</div></div>
                    <div><div class="ag-metric-lbl">Est. Cost</div><div class="ag-metric-val">{format_inr(ev.intervention_cost)}</div></div>
                    <div><div class="ag-metric-lbl">Net Savings</div><div class="ag-metric-val">{format_inr(ev.net_savings_if_treated, show_sign=True)}</div></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Charts
    ch1, ch2 = st.columns(2)
    ch1.plotly_chart(build_loss_vs_residual_chart(opt), width="stretch")
    ch2.plotly_chart(build_budget_allocation_chart(opt), width="stretch")

    # What-If Strategy Comparison
    st.markdown("<div class='ag-section-title'>What-If Strategy Comparison (Same Constraints)</div>", unsafe_allow_html=True)
    st.plotly_chart(build_strategy_net_savings_chart(opt.strategy_comparisons), width="stretch")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Strategy": s.strategy_name,
                    "Selected Fields": ", ".join(s.selected_field_names) or "None",
                    "Baseline Loss": format_inr(s.total_baseline_loss),
                    "Expenditure": format_inr(s.total_intervention_cost),
                    "Loss Avoided": format_inr(s.total_loss_avoided),
                    "Residual Loss": format_inr(s.total_residual_loss),
                    "Net Savings": format_inr(s.total_net_savings, show_sign=True),
                    "Remaining Budget": format_inr(s.remaining_budget),
                    "Labour Used": f"{s.allocated_worker_hours:.1f} / {resources.total_worker_hours:.1f} hrs",
                }
                for s in opt.strategy_comparisons
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        f"**Planning Note:** Recommendations represent financial planning scenarios, NOT confirmed agronomic "
        f"treatment prescriptions. {opt.scalability_note}"
    )


# ---------------------------------------------------------------------------
# Page 7: Recovery Plan
# ---------------------------------------------------------------------------
def _page_recovery() -> None:
    _render_page_header(
        "Execution Roadmap",
        "Recovery & Prevention Plan",
        "Prioritized 24-hour, 2–7 day, and long-term preventive guidance adapted to visual findings, "
        "resources, and assessment certainty.",
    )
    _render_demo_banner()

    record: AnalysisRecord | None = st.session_state["analysis_record"]
    fields: list[FieldRecord] = st.session_state["fields"]

    if fields:
        opt = optimize_multi_field_allocation(fields, st.session_state["shared_resources"])
        if opt.optimal.urgent_deferred_fields:
            st.markdown(
                f"<div class='ag-banner ag-banner-warn'><strong>Priority Inspection Needed:</strong> "
                f"Schedule agronomist / KVK verification for {_esc(', '.join(opt.optimal.urgent_deferred_fields))} "
                "even though those fields are deferred in the financial allocation.</div>",
                unsafe_allow_html=True,
            )

    if record is None:
        st.markdown(
            "<div class='ag-empty'><h3>No Field Action Plan Yet</h3>"
            "<p>Run an image scan in <strong>AI Crop Scanner</strong> or load a Demo Scenario to view "
            "a structured recovery and prevention plan.</p></div>",
            unsafe_allow_html=True,
        )
        return

    plan = st.session_state["enriched_action_plan"] or record.action_plan
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='ag-card ag-card-critical'><div class='ag-card-title'>Immediate Actions · Within 24 Hours</div></div>", unsafe_allow_html=True)
        for item in plan.immediate_24h:
            st.markdown(f"- {item}")
        st.markdown("<div class='ag-card ag-card-accent' style='margin-top:14px;'><div class='ag-card-title'>Long-Term Preventive Measures</div></div>", unsafe_allow_html=True)
        for item in plan.long_term_preventive:
            st.markdown(f"- {item}")
    with c2:
        st.markdown("<div class='ag-card ag-card-warning'><div class='ag-card-title'>Short-Term Actions · 2–7 Days</div></div>", unsafe_allow_html=True)
        for item in plan.short_term_2_7d:
            st.markdown(f"- {item}")
        st.markdown("<div class='ag-card ag-card-primary' style='margin-top:14px;'><div class='ag-card-title'>Expert Verification Notes</div></div>", unsafe_allow_html=True)
        for note in plan.expert_verification_notes:
            st.markdown(f"- {note}")

    st.info(plan.important_disclaimer)


# ---------------------------------------------------------------------------
# Page 8: Reports & Export
# ---------------------------------------------------------------------------
def _page_reports() -> None:
    _render_page_header(
        "Executive Export Center",
        "Reports",
        "Download self-contained HTML reports for advisors, FPOs, or farm records, "
        "plus CSV summaries for multi-field resource allocation.",
    )
    _render_demo_banner()

    record: AnalysisRecord | None = st.session_state["analysis_record"]
    fields: list[FieldRecord] = st.session_state["fields"]

    if record is None and not fields:
        st.markdown(
            "<div class='ag-empty'><h3>Nothing to Export Yet</h3>"
            "<p>Run an analysis or load a Demo Scenario before downloading reports.</p></div>",
            unsafe_allow_html=True,
        )
        return

    if record is not None:
        engine = OperationalDependencyEngine()
        items, _ = engine.analyze_impacts(record.assessment, record.farm)
        assumptions = st.session_state["assumptions"] or default_assumptions_for_assessment(record.assessment)
        scenarios = st.session_state["scenarios"] or default_scenarios_for_farm(record.farm, record.assessment)
        decision = evaluate_and_rank_scenarios(scenarios, record.farm, assumptions, record.assessment)
        plan = st.session_state["enriched_action_plan"] or record.action_plan
        html_report = generate_html_report(record, items, assumptions, decision, plan)
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in record.farm.farm_name)[:40] or "farm"
        st.markdown("<div class='ag-card ag-card-primary'><div class='ag-card-title'>Single-Field Assessment Report (HTML)</div>"
                    "<div class='ag-card-sub'>Includes farm profile, visual assessment, domino-effect table, "
                    "financial assumptions, scenario comparison, action plan, limitations, and timestamp.</div></div>", unsafe_allow_html=True)
        st.download_button(
            "Download Full HTML Report",
            data=html_report.encode("utf-8"),
            file_name=f"agrishield_report_{safe_name}_{record.analysis_id}.html",
            mime="text/html",
        )

    if fields:
        opt = optimize_multi_field_allocation(fields, st.session_state["shared_resources"])
        sel_ids = set(opt.optimal.selected_field_ids)
        csv_df = pd.DataFrame(
            [
                {
                    "Field ID": ev.field.field_id,
                    "Field Name": ev.field.field_name,
                    "Crop": ev.field.crop_type,
                    "Source": ev.field.data_source_label,
                    "Decision": "Selected" if ev.field.field_id in sel_ids else "Deferred",
                    "Baseline Loss (INR)": ev.baseline_potential_loss,
                    "Intervention Cost (INR)": ev.intervention_cost,
                    "Residual Loss If Treated (INR)": ev.residual_loss_if_treated,
                    "Loss Avoided (INR)": ev.loss_avoided_if_treated,
                    "Net Savings (INR)": ev.net_savings_if_treated,
                    "Worker Hours": ev.field.required_worker_hours,
                    "Input Units": ev.field.required_input_units,
                    "Expert Review Required": ev.field.expert_review_required,
                }
                for ev in opt.field_evaluations
            ]
        )
        st.markdown("<div class='ag-card ag-card-accent' style='margin-top:16px;'><div class='ag-card-title'>Multi-Field Allocation Summary (CSV)</div>"
                    "<div class='ag-card-sub'>Export the exact deterministic optimization table for spreadsheet review or cooperative budgeting.</div></div>", unsafe_allow_html=True)
        st.download_button(
            "Download Multi-Field Allocation CSV",
            data=csv_df.to_csv(index=False).encode("utf-8"),
            file_name="agrishield_multifield_allocation.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def main() -> None:
    page = _render_sidebar()

    routes = {
        "Overview": _page_overview,
        "AI Crop Scanner": _page_scanner,
        "Farm Triage": _page_farm_triage,
        "Operational Intelligence": _page_operational,
        "Financial Intelligence": _page_financial,
        "Resource Optimizer": _page_optimizer,
        "Recovery Plan": _page_recovery,
        "Reports": _page_reports,
    }
    routes.get(page, _page_overview)()

    st.markdown(
        f"<div class='ag-footer'>{_esc(APP_NAME)} · {_esc(APP_TAGLINE)} · "
        "Decision-support MVP. Financial figures are scenario estimates; confirm suspected crop conditions with a qualified agronomist or KVK.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
