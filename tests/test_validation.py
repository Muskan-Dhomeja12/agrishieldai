"""Tests for input validation, image handling, and mocked Gemini AI structured output."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

from ai_engine import (
    AIEngineError,
    ImageValidationError,
    analyze_crop_image,
    validate_and_prepare_image,
)
from sample_data import get_demo_scenarios
from schemas import CropAssessment, FarmProfile


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 240)) -> bytes:
    img = Image.new("RGB", size, (48, 128, 56))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_farm_profile_validation():
    farm = FarmProfile(
        farm_name="Test Farm",
        farm_location="Pune",
        crop_type="Tomato",
        total_farm_acres=5.0,
        affected_acres=1.0,
        expected_revenue_inr=200_000,
        available_budget_inr=8_000,
        available_workers=2,
    )
    assert farm.affected_acres == 1.0

    with pytest.raises(ValidationError):
        FarmProfile(
            farm_name="Bad Acreage Farm",
            total_farm_acres=3.0,
            affected_acres=5.0,
            expected_revenue_inr=100_000,
            available_budget_inr=5_000,
            available_workers=1,
        )

    with pytest.raises(ValidationError):
        FarmProfile(
            farm_name="Negative Budget Farm",
            total_farm_acres=3.0,
            affected_acres=1.0,
            expected_revenue_inr=100_000,
            available_budget_inr=-500,
            available_workers=1,
        )


def test_validate_and_prepare_image_formats_and_resize():
    for fmt in ("PNG", "JPEG", "WEBP"):
        raw = _make_image_bytes(fmt=fmt, size=(1600, 1200))
        prepared, w, h, detected_fmt = validate_and_prepare_image(raw, f"leaf.{fmt.lower()}")
        assert w == 1600 and h == 1200
        assert detected_fmt == fmt
        with Image.open(io.BytesIO(prepared)) as out:
            assert max(out.size) <= 1280
            assert out.format == "JPEG"


def test_invalid_and_corrupted_images_rejected():
    with pytest.raises(ImageValidationError):
        validate_and_prepare_image(b"", "empty.jpg")

    with pytest.raises(ImageValidationError):
        validate_and_prepare_image(b"not really an image file", "fake.jpg")

    # Unsupported GIF format
    gif_buf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 100, 10)).save(gif_buf, format="GIF")
    with pytest.raises(ImageValidationError):
        validate_and_prepare_image(gif_buf.getvalue(), "anim.gif")

    # Too small
    tiny = _make_image_bytes(size=(20, 20))
    with pytest.raises(ImageValidationError):
        validate_and_prepare_image(tiny, "tiny.png")


def test_mocked_gemini_structured_response_validation():
    demo = get_demo_scenarios()["tomato_early_blight"]
    sample_assessment: CropAssessment = demo["assessment"].model_copy(
        update={"potentially_affected_operations": ["Crop Health", "Fake Nonexistent Op", "Harvesting"]}
    )

    class _MockModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=sample_assessment.model_dump_json(), parsed=None)

    mock_client = SimpleNamespace(models=_MockModels())
    img_bytes = _make_image_bytes(fmt="JPEG", size=(300, 300))

    result, model_used = analyze_crop_image(
        prepared_image_bytes=img_bytes,
        farm=demo["farm"],
        client=mock_client,
        model_name="gemini-2.5-flash",
    )
    assert model_used == "gemini-2.5-flash"
    assert isinstance(result, CropAssessment)
    assert "Crop Health" in result.potentially_affected_operations
    assert "Harvesting" in result.potentially_affected_operations
    # Non-canonical operation must be stripped
    assert "Fake Nonexistent Op" not in result.potentially_affected_operations
    # Single-image limitation must always be preserved
    assert any("single" in item.lower() for item in result.important_limitations)


def test_mocked_gemini_error_sanitizes_secret():
    demo = get_demo_scenarios()["tomato_early_blight"]
    secret_like = "AIzaSyFAKE_SECRET_KEY_123456"

    class _FailingModels:
        def generate_content(self, model, contents, config):
            raise RuntimeError(f"401 UNAUTHENTICATED: invalid api_key {secret_like}")

    mock_client = SimpleNamespace(models=_FailingModels())
    img_bytes = _make_image_bytes(fmt="JPEG", size=(300, 300))

    with pytest.raises(AIEngineError) as exc_info:
        analyze_crop_image(
            prepared_image_bytes=img_bytes,
            farm=demo["farm"],
            client=mock_client,
            model_name="gemini-2.5-flash",
        )
    assert secret_like not in str(exc_info.value)
    assert "authentication" in str(exc_info.value).lower()


def test_html_report_generation_escapes_untrusted_text():
    from datetime import datetime, timezone

    from decision_engine import default_scenarios_for_farm, evaluate_and_rank_scenarios
    from financial_engine import default_assumptions_for_assessment
    from impact_engine import OperationalDependencyEngine
    from report_generator import generate_html_report
    from schemas import AnalysisRecord

    demo = get_demo_scenarios()["tomato_early_blight"]
    xss_farm = demo["farm"].model_copy(update={"farm_name": "<script>alert('x')</script> Farm"})
    ai = demo["assessment"]
    assumptions = default_assumptions_for_assessment(ai)
    scenarios = default_scenarios_for_farm(xss_farm, ai)
    decision = evaluate_and_rank_scenarios(scenarios, xss_farm, assumptions, ai)
    items, _ = OperationalDependencyEngine().analyze_impacts(ai, xss_farm)
    record = AnalysisRecord(
        analysis_id="TEST-001",
        timestamp_iso=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        mode="demo_simulated",
        model_used="Simulated Local Demo",
        demo_label=demo["label"],
        farm=xss_farm,
        assessment=ai,
        action_plan=demo["action_plan"],
    )
    report = generate_html_report(record, items, assumptions, decision, demo["action_plan"])
    assert "<script>alert('x')</script>" not in report
    assert "&lt;script&gt;alert" in report
    assert "SIMULATED DEMO REPORT" in report
    assert "AgriShield AI" in report
    # Ensure APP_TITLE isn't rendered redundantly directly under the tagline when equal to APP_NAME
    assert "<div class='muted'>AgriShield AI</div>" not in report


def test_whitespace_only_names_rejected():
    from schemas import FieldRecord

    with pytest.raises(ValidationError):
        FarmProfile(
            farm_name="   \t  ",
            total_farm_acres=5.0,
            affected_acres=1.0,
            expected_revenue_inr=100_000,
            available_budget_inr=5_000,
            available_workers=1,
        )

    with pytest.raises(ValidationError):
        FieldRecord(
            field_id="F-1",
            field_name="   ",
            crop_type="Tomato",
            total_acres=5.0,
            affected_acres=1.0,
            expected_revenue_inr=100_000,
        )

    # Null bytes and surrounding whitespace are cleaned cleanly for valid names
    valid = FieldRecord(
        field_id=" F-1 ",
        field_name="  North\x00  Plot  ",
        crop_type=" Tomato ",
        total_acres=5.0,
        affected_acres=1.0,
        expected_revenue_inr=100_000,
    )
    assert valid.field_id == "F-1"
    assert valid.field_name == "North Plot"
    assert valid.crop_type == "Tomato"


def test_empty_gemini_response_preserves_specific_message(monkeypatch):
    import ai_engine

    monkeypatch.setattr(ai_engine.time, "sleep", lambda *_: None)
    demo = get_demo_scenarios()["tomato_early_blight"]

    class _EmptyModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text="   ", parsed=None)

    mock_client = SimpleNamespace(models=_EmptyModels())
    img_bytes = _make_image_bytes(fmt="JPEG", size=(200, 200))

    with pytest.raises(AIEngineError) as exc_info:
        analyze_crop_image(
            prepared_image_bytes=img_bytes,
            farm=demo["farm"],
            client=mock_client,
            model_name="gemini-2.5-flash",
        )
    msg = str(exc_info.value).lower()
    assert "empty response" in msg
    assert "gemini_model is unavailable" not in msg


def test_invalid_argument_error_not_misclassified_as_auth(monkeypatch):
    import ai_engine

    monkeypatch.setattr(ai_engine.time, "sleep", lambda *_: None)
    demo = get_demo_scenarios()["tomato_early_blight"]
    secret_like = "AIzaSyFAKE_SECRET_999999"
    calls = {"n": 0}

    class _InvalidArgModels:
        def generate_content(self, model, contents, config):
            calls["n"] += 1
            raise RuntimeError(f"400 INVALID_ARGUMENT: bad payload {secret_like}")

    mock_client = SimpleNamespace(models=_InvalidArgModels())
    img_bytes = _make_image_bytes(fmt="JPEG", size=(200, 200))

    with pytest.raises(AIEngineError) as exc_info:
        analyze_crop_image(
            prepared_image_bytes=img_bytes,
            farm=demo["farm"],
            client=mock_client,
            model_name="gemini-2.5-flash",
        )
    msg = str(exc_info.value).lower()
    assert calls["n"] == 1
    assert secret_like not in str(exc_info.value)
    assert "invalid" in msg
    assert "authentication" not in msg


def test_multi_field_html_report_escapes_xss_and_includes_strategies():
    from optimizer_engine import optimize_multi_field_allocation
    from report_generator import generate_multi_field_html_report
    from sample_data import get_multi_field_demo_scenario

    demo = get_multi_field_demo_scenario()
    xss = "<img src=x onerror=alert(1)>"
    fields = [demo["fields"][0].model_copy(update={"field_name": f"{xss} Field"})] + demo["fields"][1:]
    opt = optimize_multi_field_allocation(fields, demo["resources"])

    html_out = generate_multi_field_html_report(
        opt=opt,
        resources=demo["resources"],
        timestamp_iso="2026-12-26 08:00 UTC",
        has_simulated_fields=True,
    )
    assert xss not in html_out
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_out
    assert "What-If Strategy Comparison" in html_out
    assert "Highest Visible Severity First" in html_out
    assert "Optimized Allocation" in html_out
    assert "Urgent Expert Review Safeguard" in html_out
    assert "SIMULATED / MIXED DEMO REPORT" in html_out
