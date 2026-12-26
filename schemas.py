"""Pydantic schemas for AgriShield AI inputs, AI outputs, and analytical results."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class FarmProfile(BaseModel):
    """Validated farm context entered by the user."""

    farm_name: str = Field(..., min_length=1, max_length=120)
    farm_location: str = Field(default="Not specified", max_length=120)
    crop_type: str = Field(default="Auto-detect from image", max_length=80)
    total_farm_acres: float = Field(..., gt=0, le=100_000)
    affected_acres: float = Field(..., ge=0, le=100_000)
    growth_stage: str = Field(default="Unknown / Not Sure", max_length=80)
    expected_revenue_inr: float = Field(..., ge=0, le=10_000_000_000)
    available_budget_inr: float = Field(..., ge=0, le=10_000_000_000)
    available_workers: int = Field(..., ge=0, le=100_000)
    input_availability: str = Field(
        default="Moderate — Partial inputs on hand; procurement may take 2–3 days",
        max_length=160,
    )
    farmer_observations: str = Field(default="", max_length=1000)

    @field_validator("farm_name", "farm_location", "crop_type", "growth_stage", "input_availability", mode="before")
    @classmethod
    def strip_text(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.replace("\x00", "").split())
        return value

    @model_validator(mode="after")
    def validate_affected_area(self) -> "FarmProfile":
        if self.affected_acres > self.total_farm_acres:
            raise ValueError(
                f"Estimated affected acreage ({self.affected_acres:.2f} ac) cannot exceed "
                f"total farm size ({self.total_farm_acres:.2f} ac)."
            )
        return self


AssessmentStatus = Literal["healthy", "suspected_disease", "uncertain", "invalid_image"]
VisibleSeverity = Literal["low", "moderate", "high", "unknown"]
QualitativeCertainty = Literal["low", "moderate", "high", "insufficient_evidence"]
UrgencyLevel = Literal[
    "routine_monitoring",
    "elevated_monitoring",
    "prompt_expert_review",
    "urgent_expert_review",
    "resubmit_image",
]


class CropAssessment(BaseModel):
    """Structured multimodal crop assessment returned by Gemini (no fabricated % confidence)."""

    detected_crop: str = Field(..., description="Likely crop visible in the image, or 'Unknown'.")
    assessment_status: AssessmentStatus = Field(
        ...,
        description="healthy, suspected_disease, uncertain, or invalid_image.",
    )
    suspected_disease: str = Field(
        ...,
        description="Primary suspected condition name, 'None observed', or 'Undetermined'. Never presented as confirmed.",
    )
    alternative_diagnoses: list[str] = Field(
        default_factory=list,
        description="Other plausible conditions, pests, or nutrient/abiotic causes.",
    )
    disease_category: str = Field(
        default="Unknown",
        description="e.g., Fungal (suspected), Bacterial (suspected), Viral (suspected), Abiotic/Nutrient, None, or Unknown.",
    )
    visible_symptoms: list[str] = Field(
        default_factory=list,
        description="Observable visual cues strictly from the uploaded image.",
    )
    visible_severity: VisibleSeverity = Field(
        ...,
        description="Visible severity on the photographed plant/leaf ONLY: low, moderate, high, or unknown.",
    )
    qualitative_certainty: QualitativeCertainty = Field(
        ...,
        description="Qualitative assessment certainty without numeric percentages.",
    )
    image_quality: str = Field(
        ...,
        description="Brief assessment of lighting, focus, framing, and leaf visibility.",
    )
    possible_causes: list[str] = Field(
        default_factory=list,
        description="Environmental or biological factors that can contribute to such symptoms.",
    )
    potential_spread_concerns: str = Field(
        ...,
        description="Potential spread considerations (clearly distinguished from confirmed field prevalence).",
    )
    recommended_urgency: UrgencyLevel = Field(
        ...,
        description="Recommended urgency level for monitoring or expert verification.",
    )
    potentially_affected_operations: list[str] = Field(
        default_factory=list,
        description="Canonical farm operation names that may potentially be impacted.",
    )
    suggested_non_chemical_actions: list[str] = Field(
        default_factory=list,
        description="Low-risk, non-chemical immediate precautions. No chemical dosages or mixing instructions.",
    )
    recommended_expert_verification: str = Field(
        ...,
        description="Specific guidance on consulting an agronomist or local agricultural extension officer.",
    )
    preventive_measures: list[str] = Field(
        default_factory=list,
        description="General preventive crop management practices.",
    )
    important_limitations: list[str] = Field(
        default_factory=list,
        description="Key caveats, including that a single image cannot confirm diagnosis or farm-wide prevalence.",
    )


class OperationalImpactItem(BaseModel):
    """Row in the operational domino-effect impact table."""

    operation: str
    impact_status: Literal["Potentially Affected", "Monitor Closely", "Indirect Exposure", "Low Immediate Exposure"]
    priority: Literal["High", "Medium", "Low"]
    impact_explanation: str
    business_consequence: str
    suggested_mitigation: str
    dependency_path: str


class FinancialAssumptions(BaseModel):
    """Editable deterministic financial scenario assumptions."""

    loss_rate_low: float = Field(..., ge=0.0, le=1.0)
    loss_rate_base: float = Field(..., ge=0.0, le=1.0)
    loss_rate_high: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def ensure_ordered_rates(self) -> "FinancialAssumptions":
        if not (self.loss_rate_low <= self.loss_rate_base <= self.loss_rate_high):
            raise ValueError("Loss rates must satisfy: Low ≤ Base ≤ High (each between 0% and 100%).")
        return self


class ScenarioInput(BaseModel):
    """Editable financial planning intervention scenario."""

    scenario_id: str
    name: str
    description: str
    intervention_cost_inr: float = Field(..., ge=0.0)
    effectiveness: float = Field(..., ge=0.0, le=1.0)
    required_workers: int = Field(default=0, ge=0)
    requires_inputs_level: Literal["none", "minimal", "moderate", "full"] = "none"
    resource_requirements: str
    uncertainties: str
    is_baseline: bool = False


class ScenarioMetrics(BaseModel):
    """Calculated deterministic financial metrics for a single loss rate and scenario."""

    expected_total_revenue: float
    affected_area_fraction: float
    estimated_revenue_exposure: float
    loss_rate: float
    baseline_potential_loss: float
    intervention_cost: float
    effectiveness: float
    residual_potential_loss: float
    total_financial_impact: float
    net_potential_savings: float
    remaining_budget: float
    estimated_revenue_retained: float
    roi_percentage: Optional[float] = None  # None when intervention_cost == 0


class ScenarioResult(BaseModel):
    """Evaluated financial planning scenario across low/base/high loss bands."""

    scenario: ScenarioInput
    low: ScenarioMetrics
    base: ScenarioMetrics
    high: ScenarioMetrics
    affordable: bool
    resource_feasible: bool
    feasible: bool
    feasibility_status: str
    infeasibility_reasons: list[str] = Field(default_factory=list)
    rank: Optional[int] = None


class ActionPlan(BaseModel):
    """Prioritized recovery and prevention action plan."""

    immediate_24h: list[str] = Field(default_factory=list)
    short_term_2_7d: list[str] = Field(default_factory=list)
    long_term_preventive: list[str] = Field(default_factory=list)
    expert_verification_notes: list[str] = Field(default_factory=list)
    plan_source: Literal["ai_generated", "structured_fallback", "demo_simulated"] = "structured_fallback"
    important_disclaimer: str = (
        "This plan is decision-support guidance based on a suspected visual assessment and "
        "scenario estimates. Confirm diagnosis with a qualified agronomist or local Krishi "
        "Vigyan Kendra (KVK) before applying disease-specific chemical treatments."
    )


class AnalysisRecord(BaseModel):
    """Complete immutable snapshot of an analysis run (for session state and report export)."""

    analysis_id: str
    timestamp_iso: str
    mode: Literal["real_ai", "demo_simulated"]
    model_used: str
    demo_label: Optional[str] = None
    farm: FarmProfile
    assessment: CropAssessment
    action_plan: ActionPlan
    image_filename: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None


# ---------------------------------------------------------------------------
# Multi-Field Farm Triage & Shared Resource Optimization Schemas
# ---------------------------------------------------------------------------
AssessmentMode = Literal["ai_image", "farmer_reported"]
InputTier = Literal["none", "minimal", "moderate", "good"]


class FieldRecord(BaseModel):
    """Independent agricultural field profile for multi-field triage and optimization."""

    field_id: str = Field(..., min_length=1, max_length=40)
    field_name: str = Field(..., min_length=1, max_length=100)
    crop_type: str = Field(..., min_length=1, max_length=80)
    total_acres: float = Field(..., gt=0, le=100_000)
    affected_acres: float = Field(..., ge=0, le=100_000)
    growth_stage: str = Field(default="Fruiting / Grain Filling", max_length=80)
    expected_revenue_inr: float = Field(..., ge=0, le=10_000_000_000)
    assessment_mode: AssessmentMode = "farmer_reported"
    data_source_label: str = Field(default="Farmer-reported", max_length=80)
    known_or_suspected_problem: str = Field(default="None reported", max_length=200)
    visible_severity: VisibleSeverity = "unknown"
    loss_rate: float = Field(default=0.30, ge=0.0, le=1.0)
    intervention_cost_inr: float = Field(default=0.0, ge=0.0, le=100_000_000)
    effectiveness: float = Field(default=0.0, ge=0.0, le=1.0)
    required_worker_hours: float = Field(default=0.0, ge=0.0, le=100_000)
    required_input_units: float = Field(default=0.0, ge=0.0, le=100_000)
    required_input_tier: InputTier = "minimal"
    urgency: UrgencyLevel = "routine_monitoring"
    expert_review_required: bool = False
    ai_assessment: Optional[CropAssessment] = None
    image_bytes_available: bool = False
    notes: str = Field(default="", max_length=1000)

    @field_validator(
        "field_id",
        "field_name",
        "crop_type",
        "growth_stage",
        "data_source_label",
        "known_or_suspected_problem",
        mode="before",
    )
    @classmethod
    def strip_field_text(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.replace("\x00", "").split())
        return value

    @model_validator(mode="after")
    def validate_field_area(self) -> "FieldRecord":
        if self.affected_acres > self.total_acres:
            raise ValueError(
                f"Field '{self.field_name}': affected acreage ({self.affected_acres:.2f} ac) "
                f"cannot exceed total acreage ({self.total_acres:.2f} ac)."
            )
        return self


class SharedResourceConfig(BaseModel):
    """Farm-wide shared resource constraints across all fields."""

    total_budget_inr: float = Field(..., ge=0.0, le=10_000_000_000)
    total_worker_hours: float = Field(..., ge=0.0, le=100_000)
    total_input_units: float = Field(..., ge=0.0, le=100_000)
    input_availability_tier: InputTier = "good"
    planning_horizon_days: int = Field(default=7, ge=1, le=90)


class FieldEvaluation(BaseModel):
    """Deterministic financial evaluation of a single field (reuses core financial_engine formulas)."""

    field: FieldRecord
    affected_area_fraction: float
    estimated_revenue_exposure: float
    baseline_potential_loss: float
    intervention_cost: float
    residual_loss_if_treated: float
    loss_avoided_if_treated: float
    net_savings_if_treated: float
    roi_percentage: Optional[float] = None
    input_tier_feasible: bool = True


class AllocationStrategyResult(BaseModel):
    """Result of applying an allocation strategy under identical shared constraints."""

    strategy_id: str
    strategy_name: str
    description: str
    selected_field_ids: list[str]
    selected_field_names: list[str]
    deferred_field_ids: list[str]
    deferred_field_names: list[str]
    total_baseline_loss: float
    total_intervention_cost: float
    total_loss_avoided: float
    total_residual_loss: float
    total_net_savings: float
    allocated_worker_hours: float
    remaining_worker_hours: float
    allocated_input_units: float
    remaining_input_units: float
    remaining_budget: float
    urgent_deferred_fields: list[str] = Field(default_factory=list)
    rationale: str


class MultiFieldOptimizationResult(BaseModel):
    """Complete outcome of exhaustive multi-field shared resource optimization."""

    field_evaluations: list[FieldEvaluation]
    optimal: AllocationStrategyResult
    strategy_comparisons: list[AllocationStrategyResult]
    combinations_evaluated: int
    no_feasible_active_intervention: bool
    has_negative_savings_candidates: bool
    scalability_note: str
    urgent_safeguard_note: Optional[str] = None
