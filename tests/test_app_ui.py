"""Headless Streamlit AppTest regression and end-to-end UI tests (no live Gemini calls)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_empty_state_initial_render():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    md = "\n".join(m.value for m in at.markdown)
    assert "AgriShield AI" in md
    assert "No fields added yet" in md


def test_sample_farm_budget_sweeps_and_advanced_expander():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    next(b for b in at.button if b.label == "Try Sample Farm").click().run()
    assert not at.exception
    assert len(at.session_state["fields"]) == 3

    next(b for b in at.button if b.label == "2. Allocate Budget").click().run()
    assert not at.exception

    # Default ₹15,000 budget -> Field B + Field C selected, Field A safeguard triggered
    df15 = at.dataframe[0].value
    assert dict(zip(df15["Field"], df15["Recommendation"])) == {
        "Field A": "Monitor / Review",
        "Field B": "Prioritize",
        "Field C": "Prioritize",
    }
    md15 = "\n".join(m.value for m in at.markdown)
    assert "+₹60,000" in md15
    assert "₹1,25,000" in md15
    assert "Expert assessment still required" in md15

    # What-If strategy comparison table inside collapsed expander must have 4 strategies
    assert len(at.dataframe) >= 2
    strat_df = at.dataframe[1].value
    assert list(strat_df["Strategy"]) == [
        "No Intervention",
        "Highest Visible Severity First",
        "Lowest Intervention Cost First",
        "Optimized Allocation",
    ]

    # Dynamic budget updates: ₹10k -> B, ₹22k -> A+B+C, ₹0 -> none
    at.number_input(key="budget_input").set_value(10000.0).run()
    assert not at.exception
    df10 = at.dataframe[0].value
    assert dict(zip(df10["Field"], df10["Recommendation"])) == {
        "Field A": "Monitor / Review",
        "Field B": "Prioritize",
        "Field C": "Monitor / Review",
    }

    at.number_input(key="budget_input").set_value(22000.0).run()
    assert not at.exception
    df22 = at.dataframe[0].value
    assert dict(zip(df22["Field"], df22["Recommendation"])) == {
        "Field A": "Prioritize",
        "Field B": "Prioritize",
        "Field C": "Prioritize",
    }

    at.number_input(key="budget_input").set_value(0.0).run()
    assert not at.exception
    df0 = at.dataframe[0].value
    assert dict(zip(df0["Field"], df0["Recommendation"])) == {
        "Field A": "Monitor / Review",
        "Field B": "Monitor / Review",
        "Field C": "Monitor / Review",
    }


def test_manual_field_validation_and_mixed_simulated_banner():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()

    # Empty / whitespace-only name rejected
    at.text_input[0].set_value("   ")
    next(b for b in at.button if b.label == "Add Field").click().run()
    assert any("field name" in e.value.lower() for e in at.error)

    # Affected > total rejected
    at.text_input[0].set_value("Bad Plot")
    ni = {x.label: x for x in at.number_input}
    ni["Total acreage"].set_value(2.0)
    ni["Affected acreage"].set_value(5.0)
    next(b for b in at.button if b.label == "Add Field").click().run()
    assert any("cannot exceed" in e.value.lower() for e in at.error)

    # Load Sample Farm then add a manual field -> simulated notice must stay visible
    next(b for b in at.button if b.label == "Try Sample Farm").click().run()
    at.text_input[0].set_value("Real Plot")
    ni = {x.label: x for x in at.number_input}
    ni["Total acreage"].set_value(4.0)
    ni["Affected acreage"].set_value(1.0)
    ni["Expected crop revenue (₹ INR)"].set_value(150000.0)
    next(b for b in at.button if b.label == "Add Field").click().run()
    assert not at.exception
    assert len(at.session_state["fields"]) == 4
    md = "\n".join(m.value for m in at.markdown)
    assert "Simulated sample data present" in md
    assert "Real Plot" in md


def test_edit_field_recalculates_dependent_values_regression():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    next(b for b in at.button if b.label == "Try Sample Farm").click().run()

    # Regression 1: Downgrading severity high -> low updates loss_rate, urgency, expert flag
    at.selectbox(key="ed_sev_FIELD-B").set_value("low")
    next(b for b in at.button if b.key == "save_FIELD-B").click().run()
    assert not at.exception
    fb = next(f for f in at.session_state["fields"] if f.field_id == "FIELD-B")
    assert fb.visible_severity == "low"
    assert fb.loss_rate == 0.15
    assert fb.urgency == "routine_monitoring"
    assert fb.expert_review_required is False

    # Regression 2: Setting affected_acres -> 0 resets cost, loss_rate, effectiveness, hours, units, expert flag
    at.number_input(key="ed_aff_FIELD-A").set_value(0.0)
    next(b for b in at.button if b.key == "save_FIELD-A").click().run()
    assert not at.exception
    fa = next(f for f in at.session_state["fields"] if f.field_id == "FIELD-A")
    assert fa.affected_acres == 0.0
    assert fa.loss_rate == 0.0
    assert fa.intervention_cost_inr == 0.0
    assert fa.effectiveness == 0.0
    assert fa.required_worker_hours == 0.0
    assert fa.required_input_units == 0.0
    assert fa.required_input_tier == "none"
    assert fa.expert_review_required is False


def test_step1_xss_escaped_and_clear_all():
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    at.text_input[0].set_value("<script>alert(1)</script>")
    ni = {x.label: x for x in at.number_input}
    ni["Total acreage"].set_value(5.0)
    ni["Affected acreage"].set_value(1.0)
    ni["Expected crop revenue (₹ INR)"].set_value(100000.0)
    next(b for b in at.button if b.label == "Add Field").click().run()
    md = "\n".join(m.value for m in at.markdown)
    assert "<script>alert(1)</script>" not in md
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in md

    next(b for b in at.button if b.label == "Clear All Fields").click().run()
    assert not at.exception
    assert len(at.session_state["fields"]) == 0
    assert at.session_state["demo_mode"] is False
