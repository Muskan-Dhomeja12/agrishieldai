"""AgriShield AI — AI-Powered Crop Disease Detection and Business Impact Intelligence."""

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
    build_structured_action_plan,
    generate_ai_action_plan,
    validate_and_prepare_image,
)
from config import (
    APP_NAME,
    APP_TAGLINE,
    APP_TITLE,
    CERTAINTY_LABELS,
    CROP_OPTIONS,
    GROWTH_STAGE_OPTIONS,
    INPUT_AVAILABILITY_OPTIONS,
    MAX_UPLOAD_SIZE_MB,
    STATUS_LABELS,
    SUPPORTED_IMAGE_FORMATS,
    URGENCY_LABELS,
    format_inr,
    get_gemini_model,
    has_gemini_api_key,
)
from decision_engine import (
    default_scenarios_for_farm,
    evaluate_and_rank_scenarios,
)
from financial_engine import (
    build_cost_and_impact_chart,
    build_revenue_retained_chart,
    build_sensitivity_chart,
    default_assumptions_for_assessment,
)
from impact_engine import OperationalDependencyEngine
from report_generator import generate_html_report
from sample_data import get_demo_scenarios
from schemas import (
    AnalysisRecord,
    FarmProfile,
    FinancialAssumptions,
    ScenarioInput,
)

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — Crop Disease & Business Impact Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_PATH = Path(__file__).parent / "assets" / "styles.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "analysis_record": None,
        "preview_bytes": None,
        "preview_label": None,
        "last_image_hash": None,
        "last_api_error": None,
        "assumptions": None,
        "scenarios": None,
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
        "action_plan_enriched_for": None,
        "enriched_action_plan": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _load_demo_scenario(scenario_key: str) -> None:
    """Populate farm inputs, simulated AI assessment, and scenario defaults from a clearly labelled demo."""
    demo_map = get_demo_scenarios()
    demo = demo_map[scenario_key]
    farm: FarmProfile = demo["farm"]

    # Sync form fields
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

    assessment = demo["assessment"]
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
    st.session_state["preview_label"] = f"{demo['badge']} — Illustrative placeholder image"
    st.session_state["last_api_error"] = None
    st.session_state["assumptions"] = default_assumptions_for_assessment(assessment)
    st.session_state["scenarios"] = default_scenarios_for_farm(farm, assessment)
    st.session_state["action_plan_enriched_for"] = record.analysis_id
    st.session_state["enriched_action_plan"] = demo["action_plan"]


def _severity_badge_html(severity: str) -> str:
    sev = (severity or "unknown").lower()
    cls = {
        "low": "ag-badge-low",
        "moderate": "ag-badge-moderate",
        "high": "ag-badge-high",
    }.get(sev, "ag-badge-unknown")
    return f"<span class='ag-badge {cls}'>Visible Severity: {_esc(sev.title())}</span>"


def _kpi_card(label: str, value: str, sub: str = "", accent: str = "good") -> str:
    accent_cls = {
        "good": "ag-card-good",
        "warn": "ag-card-warn",
        "risk": "ag-card-risk",
        "info": "ag-card-info",
    }.get(accent, "ag-card-good")
    return (
        f"<div class='ag-card {accent_cls}'>"
        f"<div class='ag-card-title'>{_esc(label)}</div>"
        f"<div class='ag-card-value'>{_esc(value)}</div>"
        f"<div class='ag-card-sub'>{_esc(sub)}</div>"
        f"</div>"
    )


def _render_hero(record: AnalysisRecord | None) -> None:
    if record is None:
        pill = "<span class='ag-status-pill ag-pill-idle'>● Awaiting Analysis</span>"
    elif record.mode == "demo_simulated":
        pill = "<span class='ag-status-pill ag-pill-demo'>◆ Simulated Demo Mode</span>"
    else:
        pill = "<span class='ag-status-pill ag-pill-live'>● Real AI Analysis Active</span>"

    st.markdown(
        f"""
        <div class="ag-hero">
          <div>
            <div class="ag-hero-title">🛡️ {_esc(APP_NAME)}</div>
            <div class="ag-hero-tagline">{_esc(APP_TAGLINE)}</div>
            <div class="ag-hero-desc">
              Disease-to-Business Impact Intelligence: connect multimodal crop image screening
              with operational domino-effect mapping, transparent scenario financials, and
              budget-aware decision support.
            </div>
          </div>
          <div>{pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(f"### 🛡️ {APP_NAME}")
        st.caption(APP_TITLE)
        st.divider()

        api_ready = has_gemini_api_key()
        model_name = get_gemini_model()
        if api_ready:
            st.success(f"Gemini API Configured\n\nModel: `{model_name}`")
        else:
            st.warning(
                "Gemini API Key Not Set\n\n"
                "Set `GEMINI_API_KEY` in `.env` or Render environment variables for real image analysis. "
                "Simulated Demo Scenarios remain available below."
            )

        st.divider()
        st.markdown("#### Quick Demo Scenarios")
        st.caption("Explicitly labelled simulated data — does NOT call Gemini.")
        if st.button("Load Demo 1: Tomato · Early Blight", width="stretch"):
            _load_demo_scenario("tomato_early_blight")
            st.rerun()
        if st.button("Load Demo 2: Potato · Late Blight", width="stretch"):
            _load_demo_scenario("potato_late_blight")
            st.rerun()
        if st.button("Load Demo 3: Healthy Crop", width="stretch"):
            _load_demo_scenario("healthy_crop")
            st.rerun()

        record: AnalysisRecord | None = st.session_state["analysis_record"]
        if record is not None:
            st.divider()
            st.markdown("#### Current Session Summary")
            st.markdown(f"**Mode:** {'Simulated Demo' if record.mode == 'demo_simulated' else 'Real Gemini AI'}")
            st.markdown(f"**Farm:** {record.farm.farm_name}")
            st.markdown(f"**Crop:** {record.assessment.detected_crop}")
            st.markdown(f"**Budget:** {format_inr(record.farm.available_budget_inr)}")
            if st.button("Reset Analysis", width="stretch"):
                st.session_state["analysis_record"] = None
                st.session_state["preview_bytes"] = None
                st.session_state["preview_label"] = None
                st.session_state["last_image_hash"] = None
                st.session_state["last_api_error"] = None
                st.session_state["assumptions"] = None
                st.session_state["scenarios"] = None
                st.session_state["enriched_action_plan"] = None
                st.session_state["action_plan_enriched_for"] = None
                st.rerun()

        st.divider()
        st.caption(
            "Privacy Notice: In Real AI Mode, uploaded crop images and entered farm context "
            "are sent to Google Gemini for visual analysis. Images are processed in memory and "
            "are not permanently stored by this app."
        )


def _render_scanner_section() -> None:
    record: AnalysisRecord | None = st.session_state["analysis_record"]

    # Overview cards when idle
    if record is None:
        st.markdown(
            """
            <div class="ag-step-grid">
              <div class="ag-step">
                <div class="ag-step-num">Step 1 · Scan</div>
                <div class="ag-step-title">Upload Crop Image & Farm Profile</div>
                <div class="ag-step-desc">Provide acreage, expected revenue, budget, workforce, and a clear leaf photo.</div>
              </div>
              <div class="ag-step">
                <div class="ag-step-num">Step 2 · Detect</div>
                <div class="ag-step-title">Multimodal AI Screening</div>
                <div class="ag-step-desc">Gemini identifies suspected disease cues, visible severity, and qualitative certainty.</div>
              </div>
              <div class="ag-step">
                <div class="ag-step-num">Step 3 · Map</div>
                <div class="ag-step-title">Operational Domino Effect</div>
                <div class="ag-step-desc">NetworkX maps potential cascading impacts across 12 interconnected farm operations.</div>
              </div>
              <div class="ag-step">
                <div class="ag-step-num">Step 4 · Decide</div>
                <div class="ag-step-title">Budget-Aware Optimization</div>
                <div class="ag-step-desc">Deterministic Python financials rank feasible options and produce a downloadable plan.</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

    if st.session_state["last_api_error"]:
        st.error(st.session_state["last_api_error"])
        col_err1, col_err2 = st.columns([2, 1])
        with col_err1:
            st.info(
                "AgriShield AI never silently replaces a failed AI call with fabricated results. "
                "You can retry after checking your API configuration, or explore a clearly labelled simulated demo."
            )
        with col_err2:
            if st.button("Explore Demo 1 (Simulated)", width="stretch", key="err_demo_btn"):
                _load_demo_scenario("tomato_early_blight")
                st.rerun()

    col_form, col_upload = st.columns([1.25, 0.95], gap="large")

    with col_form:
        st.markdown("<div class='ag-section-heading'>Farm Profile & Resource Context</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            farm_name = st.text_input(
                "Farm Name *",
                key="form_farm_name",
                placeholder="e.g., GreenValley Farm",
            )
            crop_type = st.selectbox(
                "Crop Type",
                options=CROP_OPTIONS,
                key="form_crop_type",
            )
            total_acres = st.number_input(
                "Total Farm Size (acres) *",
                min_value=0.1,
                max_value=100000.0,
                step=0.5,
                format="%.2f",
                key="form_total_acres",
            )
            expected_revenue = st.number_input(
                "Expected Total Crop Revenue (₹ INR) *",
                min_value=0.0,
                max_value=10000000000.0,
                step=5000.0,
                format="%.0f",
                key="form_expected_revenue",
            )
            available_workers = st.number_input(
                "Available Workers",
                min_value=0,
                max_value=100000,
                step=1,
                key="form_available_workers",
            )

        with c2:
            farm_location = st.text_input(
                "Farm Location",
                key="form_farm_location",
                placeholder="e.g., Nashik, Maharashtra",
            )
            growth_stage = st.selectbox(
                "Current Crop Growth Stage",
                options=GROWTH_STAGE_OPTIONS,
                key="form_growth_stage",
            )
            affected_acres = st.number_input(
                "Estimated Affected Acreage (user-supplied)",
                min_value=0.0,
                max_value=100000.0,
                step=0.25,
                format="%.2f",
                key="form_affected_acres",
                help="Distinguished from visible severity on the single photographed leaf.",
            )
            available_budget = st.number_input(
                "Available Intervention Budget (₹ INR) *",
                min_value=0.0,
                max_value=10000000000.0,
                step=1000.0,
                format="%.0f",
                key="form_available_budget",
            )
            input_availability = st.selectbox(
                "Agricultural Input Availability",
                options=INPUT_AVAILABILITY_OPTIONS,
                key="form_input_availability",
            )

        affected_pct_display = (affected_acres / total_acres * 100.0) if total_acres > 0 else 0.0
        if affected_acres > total_acres:
            st.error(
                f"Estimated affected acreage ({affected_acres:.2f} ac) cannot exceed "
                f"total farm size ({total_acres:.2f} ac)."
            )
        else:
            st.caption(
                f"User-reported affected fraction: **{affected_pct_display:.1f}%** "
                f"({affected_acres:.2f} of {total_acres:.2f} acres)"
            )

        farmer_observations = st.text_area(
            "Optional Farmer Observations",
            key="form_observations",
            max_chars=1000,
            height=80,
            placeholder="Describe any visible patterns, recent weather, watering changes, or spread across rows...",
        )

    with col_upload:
        st.markdown("<div class='ag-section-heading'>Crop / Leaf Image Scanner</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            f"Upload a clear crop or leaf photo ({', '.join(f.upper() for f in SUPPORTED_IMAGE_FORMATS)}, max {MAX_UPLOAD_SIZE_MB} MB)",
            type=list(SUPPORTED_IMAGE_FORMATS),
            accept_multiple_files=False,
            help="Uploaded images are validated, resized in memory to optimize API latency, and sent to Google Gemini for analysis.",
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
                st.image(
                    validated_bytes,
                    caption=f"Preview: {uploaded_filename} ({width}×{height} px, {fmt})",
                    width="stretch",
                )
            except ImageValidationError as exc:
                upload_error = str(exc)
                st.error(upload_error)
        elif st.session_state["preview_bytes"] is not None:
            st.image(
                st.session_state["preview_bytes"],
                caption=st.session_state["preview_label"] or "Loaded image",
                width="stretch",
            )
        else:
            st.markdown(
                """
                <div class="ag-empty" style="padding: 28px 18px;">
                  <h3>📸 No Image Selected Yet</h3>
                  <p>Upload a sharp, well-lit photo of a single leaf or plant area, or load one of the clearly labelled Demo Scenarios from the sidebar.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            "External AI Notice: Clicking **Analyze Crop** sends your uploaded image and non-secret farm context "
            "to Google Gemini. Do not upload sensitive personal documents."
        )

        btn_col1, btn_col2 = st.columns([1.2, 1.0])
        with btn_col1:
            analyze_clicked = st.button("🔍 Analyze Crop", type="primary", width="stretch")
        with btn_col2:
            demo_clicked = st.button("▶ Load Demo Scenario", type="secondary", width="stretch")

        if demo_clicked:
            _load_demo_scenario("tomato_early_blight")
            st.rerun()

        if analyze_clicked:
            st.session_state["last_api_error"] = None
            if not farm_name.strip():
                st.error("Please enter a **Farm Name** before analyzing.")
                return
            if upload_error is not None:
                st.error(upload_error)
                return
            if validated_bytes is None or uploaded_hash is None:
                st.error("Please upload a valid crop or leaf image (JPG, JPEG, PNG, or WebP) before clicking Analyze Crop.")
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
                    "GEMINI_API_KEY is not configured in this environment. "
                    "Add your key to `.env` locally or to Render Environment Variables to run real AI image analysis. "
                    "In the meantime, click **Load Demo Scenario** to explore simulated workflows."
                )
                st.rerun()

            with st.spinner("Analyzing crop image with Gemini multimodal AI..."):
                try:
                    assessment, model_used = analyze_crop_image(validated_bytes, farm)
                except AIEngineError as exc:
                    st.session_state["last_api_error"] = str(exc)
                    st.rerun()

            assumptions = default_assumptions_for_assessment(assessment)
            scenarios = default_scenarios_for_farm(farm, assessment)
            decision = evaluate_and_rank_scenarios(scenarios, farm, assumptions, assessment)

            with st.spinner("Building prioritized recovery and prevention plan..."):
                action_plan = generate_ai_action_plan(farm, assessment, decision.recommended)

            analysis_id = f"AG-{uuid.uuid4().hex[:8].upper()}"
            record = AnalysisRecord(
                analysis_id=analysis_id,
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
            st.session_state["action_plan_enriched_for"] = analysis_id
            st.session_state["enriched_action_plan"] = action_plan
            st.success(f"Analysis complete ({model_used})! Explore the tabs above for operational, financial, and decision intelligence.")
            st.rerun()

    # If an analysis is active, show concise summary card below scanner
    if record is not None:
        st.divider()
        mode_note = (
            f"<div class='ag-banner ag-banner-demo'><strong>SIMULATED DEMO DATA ACTIVE:</strong> "
            f"{_esc(record.demo_label)} — These results are illustrative simulations, not a live Gemini API response.</div>"
            if record.mode == "demo_simulated"
            else f"<div class='ag-banner ag-banner-rec'><strong>Live Analysis Active:</strong> "
            f"ID {_esc(record.analysis_id)} · Model <code>{_esc(record.model_used)}</code> · "
            f"Timestamp {_esc(record.timestamp_iso)}</div>"
        )
        st.markdown(mode_note, unsafe_allow_html=True)
        c_sum1, c_sum2, c_sum3, c_sum4 = st.columns(4)
        c_sum1.markdown(_kpi_card("Detected Crop", record.assessment.detected_crop, f"Status: {STATUS_LABELS.get(record.assessment.assessment_status, '')}", "info"), unsafe_allow_html=True)
        c_sum2.markdown(_kpi_card("Suspected Condition", record.assessment.suspected_disease, f"Category: {record.assessment.disease_category}", "warn" if record.assessment.assessment_status != "healthy" else "good"), unsafe_allow_html=True)
        c_sum3.markdown(_kpi_card("Visible Severity", record.assessment.visible_severity.title(), "Photographed sample only", "risk" if record.assessment.visible_severity == "high" else ("warn" if record.assessment.visible_severity == "moderate" else "good")), unsafe_allow_html=True)
        c_sum4.markdown(_kpi_card("Farm Exposure (User)", f"{record.farm.affected_acres:.2f} / {record.farm.total_farm_acres:.2f} ac", f"Budget: {format_inr(record.farm.available_budget_inr)}", "info"), unsafe_allow_html=True)


def _render_disease_tab(record: AnalysisRecord) -> None:
    ai = record.assessment
    if record.mode == "demo_simulated":
        st.markdown(
            f"<div class='ag-banner ag-banner-demo'><strong>SIMULATED DEMO ASSESSMENT:</strong> "
            f"{_esc(record.demo_label)}</div>",
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.3, 0.9], gap="large")
    with col_left:
        st.markdown(
            f"""
            <div class="ag-card {'ag-card-risk' if ai.visible_severity == 'high' else ('ag-card-warn' if ai.assessment_status in ('suspected_disease', 'uncertain') else 'ag-card-good')}">
              <div class="ag-card-title">Primary Visual Screening (Not a Confirmed Diagnosis)</div>
              <div style="font-size:1.35rem; font-weight:800; color:#14532d; margin-bottom:8px;">
                {_esc(ai.detected_crop)} — {_esc(ai.suspected_disease)}
              </div>
              <div>
                {_severity_badge_html(ai.visible_severity)}
                <span class="ag-badge ag-badge-info">Certainty: {_esc(CERTAINTY_LABELS.get(ai.qualitative_certainty, ai.qualitative_certainty))}</span>
                <span class="ag-badge ag-badge-unknown">Urgency: {_esc(URGENCY_LABELS.get(ai.recommended_urgency, ai.recommended_urgency))}</span>
              </div>
              <div class="ag-card-sub" style="margin-top:10px;">
                <strong>Assessment Status:</strong> {_esc(STATUS_LABELS.get(ai.assessment_status, ai.assessment_status))} &nbsp;|&nbsp;
                <strong>Category:</strong> {_esc(ai.disease_category)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Observable Visible Symptoms")
        if ai.visible_symptoms:
            for s in ai.visible_symptoms:
                st.markdown(f"- {s}")
        else:
            st.caption("No distinct visible symptoms reported.")

        st.markdown("#### Possible Contributing Causes")
        if ai.possible_causes:
            for cause in ai.possible_causes:
                st.markdown(f"- {cause}")
        else:
            st.caption("None identified from this sample.")

        st.markdown("#### Alternative Possible Diagnoses / Explanations")
        if ai.alternative_diagnoses:
            for alt in ai.alternative_diagnoses:
                st.markdown(f"- {alt}")
        else:
            st.caption("No alternative diagnoses highlighted.")

        st.markdown("#### Potential Spread Concerns")
        st.write(ai.potential_spread_concerns)

    with col_right:
        if st.session_state["preview_bytes"] is not None:
            st.image(
                st.session_state["preview_bytes"],
                caption=st.session_state["preview_label"] or "Analyzed crop image",
                width="stretch",
            )

        st.markdown(
            f"""
            <div class="ag-card ag-card-info">
              <div class="ag-card-title">Image Quality & Scope Check</div>
              <div style="font-size:0.88rem; margin-bottom:8px;">{_esc(ai.image_quality)}</div>
              <div class="ag-card-sub">
                <strong>Visible Leaf Severity:</strong> {_esc(ai.visible_severity.title())} (photo only)<br>
                <strong>User-Reported Farm Affected Area:</strong> {record.farm.affected_acres:.2f} of {record.farm.total_farm_acres:.2f} acres
                ({(record.farm.affected_acres / record.farm.total_farm_acres * 100):.1f}%)
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ag-card ag-card-warn">
              <div class="ag-card-title">Recommended Expert Verification</div>
              <div style="font-size:0.88rem;">{_esc(ai.recommended_expert_verification)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Suggested Non-Chemical Immediate Precautions")
        if ai.suggested_non_chemical_actions:
            for act in ai.suggested_non_chemical_actions:
                st.markdown(f"- {act}")
        else:
            st.caption("Routine observation only.")

    with st.expander("Important Limitations & Scientific Safeguards", expanded=True):
        for lim in ai.important_limitations:
            st.markdown(f"- {lim}")
        st.caption(
            "No numeric confidence percentages are invented, and no pesticide dosages, chemical mixing instructions, "
            "or guaranteed treatment outcomes are provided."
        )


def _render_operational_tab(
    record: AnalysisRecord,
    impact_items: list,
    node_status: dict[str, str],
    engine: OperationalDependencyEngine,
) -> None:
    st.markdown("<div class='ag-section-heading'>Operational Domino-Effect Intelligence</div>", unsafe_allow_html=True)
    st.caption(
        "Directional NetworkX dependency map linking visual crop health findings to interconnected farm operations. "
        "Nodes distinguish **Potentially Affected** operations from **Monitor Closely**, **Indirect Exposure**, "
        "and **Low Immediate Exposure** — downstream operations are NOT assumed definitely affected."
    )

    # Summary strip
    counts = {
        "Potentially Affected": sum(1 for v in node_status.values() if v == "Potentially Affected"),
        "Monitor Closely": sum(1 for v in node_status.values() if v == "Monitor Closely"),
        "Indirect Exposure": sum(1 for v in node_status.values() if v == "Indirect Exposure"),
        "Low Immediate Exposure": sum(1 for v in node_status.values() if v == "Low Immediate Exposure"),
    }
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.markdown(_kpi_card("Potentially Affected", str(counts["Potentially Affected"]), "Direct operational exposure", "risk" if counts["Potentially Affected"] > 0 else "good"), unsafe_allow_html=True)
    mc2.markdown(_kpi_card("Monitor Closely", str(counts["Monitor Closely"]), "Watch for cascading triggers", "warn" if counts["Monitor Closely"] > 0 else "good"), unsafe_allow_html=True)
    mc3.markdown(_kpi_card("Indirect Exposure", str(counts["Indirect Exposure"]), "Downstream dependency path", "info"), unsafe_allow_html=True)
    mc4.markdown(_kpi_card("Low Immediate", str(counts["Low Immediate Exposure"]), "No immediate disruption signal", "good"), unsafe_allow_html=True)

    fig = engine.build_plotly_graph(node_status, record.assessment)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Operational Priority & Business Consequence Table")
    table_df = pd.DataFrame(
        [
            {
                "Operation": item.operation,
                "Status": item.impact_status,
                "Priority": item.priority,
                "Impact Explanation": item.impact_explanation,
                "Possible Business Consequence": item.business_consequence,
                "Suggested Mitigation": item.suggested_mitigation,
                "Dependency Path": item.dependency_path,
            }
            for item in impact_items
        ]
    )
    st.dataframe(table_df, width="stretch", hide_index=True)


def _render_financial_and_decision_tab(record: AnalysisRecord) -> tuple[FinancialAssumptions, object]:
    farm = record.farm
    ai = record.assessment

    if st.session_state["assumptions"] is None:
        st.session_state["assumptions"] = default_assumptions_for_assessment(ai)
    if st.session_state["scenarios"] is None:
        st.session_state["scenarios"] = default_scenarios_for_farm(farm, ai)

    st.markdown("<div class='ag-section-heading'>Editable Scenario Assumptions (No AI Re-Call Needed)</div>", unsafe_allow_html=True)
    st.caption(
        "All financial metrics are calculated deterministically in Python. Adjust affected-area loss rates "
        "or intervention costs below to compare alternatives instantly. Outputs are **scenario estimates**, "
        "not scientifically validated forecasts or net farm profit."
    )

    cur_assumptions: FinancialAssumptions = st.session_state["assumptions"]
    with st.expander("Adjust Loss Rate Assumptions (Low / Base / High % within affected area)", expanded=True):
        s1, s2, s3 = st.columns(3)
        low_pct = s1.slider(
            "Low Loss Rate (%)",
            min_value=0,
            max_value=100,
            value=int(round(cur_assumptions.loss_rate_low * 100)),
            step=1,
            key=f"low_lr_{record.analysis_id}",
        )
        base_pct = s2.slider(
            "Base Loss Rate (%)",
            min_value=0,
            max_value=100,
            value=int(round(cur_assumptions.loss_rate_base * 100)),
            step=1,
            key=f"base_lr_{record.analysis_id}",
        )
        high_pct = s3.slider(
            "High Loss Rate (%)",
            min_value=0,
            max_value=100,
            value=int(round(cur_assumptions.loss_rate_high * 100)),
            step=1,
            key=f"high_lr_{record.analysis_id}",
        )
        # Keep valid ordering cleanly with clear user note
        if not (low_pct <= base_pct <= high_pct):
            st.warning("Loss rates were automatically ordered so Low ≤ Base ≤ High.")
            ordered = sorted([low_pct, base_pct, high_pct])
            low_pct, base_pct, high_pct = ordered[0], ordered[1], ordered[2]

    assumptions = FinancialAssumptions(
        loss_rate_low=low_pct / 100.0,
        loss_rate_base=base_pct / 100.0,
        loss_rate_high=high_pct / 100.0,
    )
    st.session_state["assumptions"] = assumptions

    current_scenarios: list[ScenarioInput] = st.session_state["scenarios"]
    edited_scenarios: list[ScenarioInput] = []
    with st.expander("Customize Intervention Scenario Costs & Assumed Effectiveness", expanded=False):
        for sc in current_scenarios:
            if sc.is_baseline:
                edited_scenarios.append(sc)
                st.caption(f"**{sc.name}:** Fixed comparison baseline (₹0 cost, 0% effectiveness).")
                continue
            ec1, ec2, ec3 = st.columns([1.4, 1.0, 1.0])
            ec1.markdown(f"**{sc.name}**\n\n<span style='font-size:0.8rem;color:#526158'>{_esc(sc.description)}</span>", unsafe_allow_html=True)
            new_cost = ec2.number_input(
                "Est. Cost (₹ INR)",
                min_value=0.0,
                max_value=10000000.0,
                value=float(sc.intervention_cost_inr),
                step=500.0,
                key=f"cost_{record.analysis_id}_{sc.scenario_id}",
            )
            new_eff = ec3.slider(
                "Assumed Eff. (%)",
                min_value=0,
                max_value=100,
                value=int(round(sc.effectiveness * 100)),
                step=5,
                key=f"eff_{record.analysis_id}_{sc.scenario_id}",
            )
            edited_scenarios.append(
                sc.model_copy(update={"intervention_cost_inr": float(new_cost), "effectiveness": new_eff / 100.0})
            )
    st.session_state["scenarios"] = edited_scenarios

    # Evaluate and rank deterministically
    decision = evaluate_and_rank_scenarios(edited_scenarios, farm, assumptions, ai)
    rec = decision.recommended

    # Recommendation banner
    st.markdown("<div class='ag-section-heading'>Budget-Aware Recommended Financial Scenario</div>", unsafe_allow_html=True)
    banner_cls = "ag-banner-warn" if decision.no_active_affordable and ai.assessment_status not in ("healthy", "invalid_image") else "ag-banner-rec"
    st.markdown(
        f"""
        <div class="ag-banner {banner_cls}">
          <div style="font-size:1.05rem; font-weight:800; margin-bottom:4px;">{_esc(decision.headline)}</div>
          <div>{_esc(decision.rationale)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if decision.urgent_advisory_note:
        st.markdown(
            f"<div class='ag-banner ag-banner-warn'><strong>⚠️ Urgency Safeguard:</strong> {_esc(decision.urgent_advisory_note)}</div>",
            unsafe_allow_html=True,
        )

    # KPI Cards
    if rec is not None:
        base = rec.base
        roi_str = f"{base.roi_percentage:.0f}%" if base.roi_percentage is not None else "N/A (₹0 cost)"
        st.markdown(
            f"""
            <div class="ag-kpi-grid">
              {_kpi_card("Expected Farm Revenue", format_inr(base.expected_total_revenue), "User-reported gross estimate", "info")}
              {_kpi_card("Estimated Revenue Exposure", format_inr(base.estimated_revenue_exposure), f"{base.affected_area_fraction * 100:.1f}% affected acreage", "warn" if base.estimated_revenue_exposure > 0 else "good")}
              {_kpi_card("Baseline Potential Loss", format_inr(base.baseline_potential_loss), f"At {base.loss_rate * 100:.0f}% base loss rate", "risk" if base.baseline_potential_loss > 0 else "good")}
              {_kpi_card("Rec. Intervention Cost", format_inr(base.intervention_cost), f"Est. ROI: {roi_str}", "info")}
              {_kpi_card("Net Potential Savings", format_inr(base.net_potential_savings, show_sign=True), "vs. no intervention baseline", "good" if base.net_potential_savings >= 0 else "risk")}
              {_kpi_card("Remaining Budget", format_inr(base.remaining_budget), f"Of {format_inr(farm.available_budget_inr)} available", "good" if base.remaining_budget >= 0 else "risk")}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            f"**Estimated Revenue Retained (Base Case):** {format_inr(base.estimated_revenue_retained)} "
            "(Expected Total Revenue minus Residual Potential Loss). This is **NOT** net farm profit, "
            "because routine seed, fertilizer, rent, and other farm expenses are not included."
        )

    # Interactive Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(build_cost_and_impact_chart(decision.results), width="stretch")
    with ch2:
        st.plotly_chart(build_revenue_retained_chart(decision.results), width="stretch")

    st.plotly_chart(build_sensitivity_chart(decision.results), width="stretch")

    # Comparison Table
    st.markdown("#### Alternative Intervention Scenario Comparison (Base Loss Rate)")
    rows = []
    for r in decision.results:
        roi_cell = f"{r.base.roi_percentage:.0f}%" if r.base.roi_percentage is not None else "N/A"
        rows.append(
            {
                "Rank": f"#{r.rank}" if r.rank is not None else "Excluded",
                "Scenario": r.scenario.name,
                "Feasibility": r.feasibility_status,
                "Est. Cost": format_inr(r.base.intervention_cost),
                "Assumed Eff.": f"{r.base.effectiveness * 100:.0f}%",
                "Residual Loss": format_inr(r.base.residual_potential_loss),
                "Total Impact (Base)": format_inr(r.base.total_financial_impact),
                "Total Impact (High)": format_inr(r.high.total_financial_impact),
                "Net Savings": format_inr(r.base.net_potential_savings, show_sign=True),
                "Remaining Budget": format_inr(r.base.remaining_budget),
                "ROI": roi_cell,
                "Resource Requirements": r.scenario.resource_requirements,
                "Key Uncertainty": r.scenario.uncertainties,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if decision.trade_offs:
        with st.expander("Alternative Trade-Offs & Feasibility Constraints", expanded=True):
            for note in decision.trade_offs:
                st.markdown(f"- {note}")

    with st.expander("Transparent Calculation Formulas", expanded=False):
        st.markdown(
            """
            - **Affected Area Fraction** = Affected Acreage ÷ Total Farm Acreage
            - **Estimated Revenue Exposure** = Expected Total Revenue × Affected Area Fraction
            - **Baseline Potential Loss** = Estimated Revenue Exposure × Assumed Loss Rate Within Affected Area
            - **Residual Potential Loss** = Baseline Potential Loss × (1 − Assumed Intervention Effectiveness)
            - **Total Financial Impact** = Intervention Cost + Residual Potential Loss
            - **Net Potential Savings** = Baseline Potential Loss − Total Financial Impact
            - **Remaining Budget** = Available Budget − Intervention Cost
            - **Estimated Revenue Retained** = Expected Total Revenue − Residual Potential Loss *(not net farm profit)*
            - **ROI Percentage** = (Net Potential Savings ÷ Intervention Cost) × 100 *(shown as N/A when cost = ₹0)*
            """
        )

    return assumptions, decision


def _render_action_and_export_tab(
    record: AnalysisRecord,
    impact_items: list,
    assumptions: FinancialAssumptions,
    decision: object,
) -> None:
    plan = st.session_state["enriched_action_plan"] or record.action_plan
    source_label = {
        "ai_generated": "Gemini AI-Generated (Structured & Guardrailed)",
        "demo_simulated": "Simulated Demo Action Plan",
        "structured_fallback": "Structured Rule-Based Guidance",
    }.get(plan.plan_source, "Structured Guidance")

    st.markdown("<div class='ag-section-heading'>Recovery and Prevention Action Plan</div>", unsafe_allow_html=True)
    st.caption(f"Plan source: **{source_label}** — Adapted to crop, growth stage, resources, and assessment certainty.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='ag-card ag-card-risk'><div class='ag-card-title'>Immediate Actions · Within 24 Hours</div></div>", unsafe_allow_html=True)
        for step in plan.immediate_24h:
            st.markdown(f"- {step}")

        st.markdown("<div class='ag-card ag-card-good' style='margin-top:14px;'><div class='ag-card-title'>Long-Term Preventive Actions</div></div>", unsafe_allow_html=True)
        for step in plan.long_term_preventive:
            st.markdown(f"- {step}")

    with c2:
        st.markdown("<div class='ag-card ag-card-warn'><div class='ag-card-title'>Short-Term Actions · 2–7 Days</div></div>", unsafe_allow_html=True)
        for step in plan.short_term_2_7d:
            st.markdown(f"- {step}")

        st.markdown("<div class='ag-card ag-card-info' style='margin-top:14px;'><div class='ag-card-title'>Expert Verification Requirements</div></div>", unsafe_allow_html=True)
        for note in plan.expert_verification_notes:
            st.markdown(f"- {note}")

    st.info(plan.important_disclaimer)

    st.divider()
    st.markdown("<div class='ag-section-heading'>Download Complete Analysis Report</div>", unsafe_allow_html=True)
    st.caption(
        "Exports a self-contained, print-friendly HTML report containing farm profile, AI assessment, "
        "operational domino impacts, financial assumptions, alternative scenarios, recommended scenario, "
        "action plan, limitations, and timestamp."
    )

    html_report = generate_html_report(
        record=record,
        operational_items=impact_items,
        assumptions=assumptions,
        decision=decision,  # type: ignore[arg-type]
        action_plan=plan,
    )
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in record.farm.farm_name)[:40] or "farm"
    filename = f"agrishield_report_{safe_name}_{record.analysis_id}.html"

    dl_col1, dl_col2 = st.columns([1.2, 2.0])
    with dl_col1:
        st.download_button(
            label="📥 Download Full HTML Report",
            data=html_report.encode("utf-8"),
            file_name=filename,
            mime="text/html",
            width="stretch",
        )
    with dl_col2:
        st.caption(f"Report file: `{filename}` ({len(html_report) / 1024:.1f} KB) — Open in any browser and press Print → Save as PDF if needed.")


# ---------------------------------------------------------------------------
# Main Application Layout
# ---------------------------------------------------------------------------
def main() -> None:
    _render_sidebar()
    record: AnalysisRecord | None = st.session_state["analysis_record"]
    _render_hero(record)

    if record is None:
        _render_scanner_section()
        st.markdown(
            "<div class='ag-footer'>AgriShield AI · Functional AI-powered MVP for smart farming decision support. "
            "Not a clinically or agronomically validated diagnosis system. Financial outputs are editable scenario estimates.</div>",
            unsafe_allow_html=True,
        )
        return

    # Precompute operational graph deterministically (instant, zero API calls)
    op_engine = OperationalDependencyEngine()
    impact_items, node_status = op_engine.analyze_impacts(record.assessment, record.farm)

    tabs = st.tabs(
        [
            "📷 Overview & Scanner",
            "🔬 Disease Intelligence",
            "🔗 Operational Domino",
            "💰 Financial & Decision",
            "📋 Action Plan & Report",
        ]
    )

    with tabs[0]:
        _render_scanner_section()

    with tabs[1]:
        _render_disease_tab(record)

    with tabs[2]:
        _render_operational_tab(record, impact_items, node_status, op_engine)

    with tabs[3]:
        assumptions, decision = _render_financial_and_decision_tab(record)

    with tabs[4]:
        _render_action_and_export_tab(record, impact_items, assumptions, decision)

    st.markdown(
        "<div class='ag-footer'>AgriShield AI · Detect the Disease. Predict the Impact. Protect the Profit. · "
        "Scenario estimates are for decision-support planning only; confirm suspected crop conditions with a qualified agronomist or KVK.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
