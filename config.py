"""Configuration, constants, and formatting helpers for AgriShield AI."""

from __future__ import annotations

import os
from typing import Final

from dotenv import load_dotenv

# Load local .env if present; existing environment variables take precedence.
load_dotenv(override=False)

APP_NAME: Final[str] = "AgriShield AI"
APP_TITLE: Final[str] = "AI-Powered Farm Triage and Resource Optimization"
APP_TAGLINE: Final[str] = "Protect Every Acre. Optimize Every Decision."

# Exact palette — AgriShield Enterprise Design System
PALETTE: Final[dict[str, str]] = {
    "primary": "#12372A",
    "dark": "#0B2118",
    "accent": "#22C55E",
    "sage": "#E8F3EB",
    "bg": "#F7F9F6",
    "card": "#FFFFFF",
    "text": "#172B20",
    "muted": "#64748B",
    "warning": "#F59E0B",
    "critical": "#DC2626",
}

MAX_OPTIMIZER_FIELDS: Final[int] = 12

# Clearly labelled AI connection / session states
AI_STATUS_NOT_CONFIGURED: Final[str] = "AI not configured"
AI_STATUS_CONFIGURED_UNVERIFIED: Final[str] = "AI configured but not verified"
AI_STATUS_VERIFIED: Final[str] = "AI verified and operational"
AI_STATUS_DEMO: Final[str] = "Demo mode"
AI_STATUS_FAILED: Final[str] = "AI request failed"

INPUT_UNIT_LABELS: Final[list[str]] = [
    "Good (Sufficient stock available)",
    "Moderate (Standard local stock)",
    "Limited (Constrained supply)",
    "None (No inputs currently available)",
]

DEFAULT_GEMINI_MODEL: Final[str] = "gemini-2.5-flash"
FALLBACK_GEMINI_MODELS: Final[tuple[str, ...]] = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
)

SUPPORTED_IMAGE_FORMATS: Final[tuple[str, ...]] = ("jpg", "jpeg", "png", "webp")
ALLOWED_PIL_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG", "WEBP"})
MAX_UPLOAD_SIZE_MB: Final[int] = 10
MAX_UPLOAD_SIZE_BYTES: Final[int] = MAX_UPLOAD_SIZE_MB * 1024 * 1024
MAX_IMAGE_DIMENSION: Final[int] = 1280
MIN_IMAGE_DIMENSION: Final[int] = 64

API_TIMEOUT_SECONDS: Final[float] = 45.0
API_MAX_RETRIES: Final[int] = 2

AUTO_DETECT_CROP: Final[str] = "Auto-detect from image"

CROP_OPTIONS: Final[list[str]] = [
    AUTO_DETECT_CROP,
    "Tomato",
    "Potato",
    "Rice (Paddy)",
    "Wheat",
    "Maize (Corn)",
    "Cotton",
    "Chilli",
    "Onion",
    "Soybean",
    "Grapes",
    "Mango",
    "Banana",
    "Sugarcane",
    "Other",
]

GROWTH_STAGE_OPTIONS: Final[list[str]] = [
    "Seedling / Nursery",
    "Vegetative",
    "Flowering",
    "Fruiting / Grain Filling",
    "Maturity / Pre-Harvest",
    "Post-Harvest",
    "Unknown / Not Sure",
]

INPUT_AVAILABILITY_OPTIONS: Final[list[str]] = [
    "Good — Basic inputs & tools available locally",
    "Moderate — Partial inputs on hand; procurement may take 2–3 days",
    "Limited — Minimal inputs on hand; local supply constrained",
    "None — No inputs currently available",
]

SEVERITY_COLORS: Final[dict[str, str]] = {
    "low": "#15803d",
    "moderate": "#b45309",
    "high": "#b91c1c",
    "unknown": "#475569",
}

URGENCY_LABELS: Final[dict[str, str]] = {
    "routine_monitoring": "Routine Monitoring",
    "elevated_monitoring": "Elevated Monitoring",
    "prompt_expert_review": "Prompt Expert Review (48–72 hrs)",
    "urgent_expert_review": "Urgent Expert Review (Within 24 hrs)",
    "resubmit_image": "Resubmit Clearer Image",
}

STATUS_LABELS: Final[dict[str, str]] = {
    "healthy": "No Visible Disease Symptoms",
    "suspected_disease": "Suspected Disease Detected",
    "uncertain": "Uncertain — Further Review Needed",
    "invalid_image": "Invalid / Unusable Image",
}

CERTAINTY_LABELS: Final[dict[str, str]] = {
    "high": "High (Qualitative)",
    "moderate": "Moderate (Qualitative)",
    "low": "Low (Qualitative)",
    "insufficient_evidence": "Insufficient Evidence",
}

# Default baseline loss rates within affected area (editable scenario assumptions)
DEFAULT_LOSS_RATES_BY_SEVERITY: Final[dict[str, dict[str, float]]] = {
    "low": {"low": 0.05, "base": 0.12, "high": 0.22},
    "moderate": {"low": 0.15, "base": 0.30, "high": 0.45},
    "high": {"low": 0.30, "base": 0.50, "high": 0.72},
    "unknown": {"low": 0.10, "base": 0.25, "high": 0.45},
}


def get_gemini_api_key() -> str | None:
    """Return configured Gemini API key without exposing or logging it."""
    value = os.getenv("GEMINI_API_KEY", "").strip()
    if not value or value.lower().startswith("your_"):
        return None
    return value


def get_gemini_model() -> str:
    """Return configured Gemini model name."""
    value = os.getenv("GEMINI_MODEL", "").strip()
    return value if value else DEFAULT_GEMINI_MODEL


def has_gemini_api_key() -> bool:
    """Check whether a non-placeholder Gemini API key is configured."""
    return get_gemini_api_key() is not None


def format_inr(amount: float, show_sign: bool = False) -> str:
    """Format a numeric value as Indian Rupees with Indian digit grouping."""
    negative = amount < 0
    abs_val = round(abs(amount))
    digits = str(abs_val)

    if len(digits) > 3:
        last_three = digits[-3:]
        rest = digits[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last_three
    else:
        formatted = digits

    if negative:
        return f"-₹{formatted}"
    if show_sign and abs_val > 0:
        return f"+₹{formatted}"
    return f"₹{formatted}"


def sanitize_text(text: str, max_len: int = 1000) -> str:
    """Trim and sanitize user-supplied free text before including in prompts or UI."""
    cleaned = " ".join((text or "").replace("\x00", "").split())
    return cleaned[:max_len]
