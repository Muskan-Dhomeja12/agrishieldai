"""Clearly labelled simulated demonstration scenarios for AgriShield AI."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from schemas import ActionPlan, CropAssessment, FarmProfile, FieldRecord, SharedResourceConfig


def _generate_demo_leaf_image(title: str, subtitle: str, leaf_color: tuple[int, int, int], spot_color: tuple[int, int, int] | None) -> bytes:
    """Create a clean, explicitly watermarked synthetic illustration for demo mode."""
    width, height = 720, 480
    img = Image.new("RGB", (width, height), (238, 242, 236))
    draw = ImageDraw.Draw(img)

    # Subtle background frame
    draw.rectangle([18, 18, width - 18, height - 18], fill=(247, 245, 240), outline=(20, 83, 45), width=2)

    # Draw stylized leaf silhouette
    cx, cy = width // 2, height // 2 + 6
    leaf_bbox = [cx - 170, cy - 110, cx + 170, cy + 110]
    draw.ellipse(leaf_bbox, fill=leaf_color, outline=(20, 83, 45), width=4)
    # Leaf midrib & veins
    draw.line([(cx - 165, cy), (cx + 165, cy)], fill=(214, 235, 214), width=5)
    for dx in (-95, -45, 5, 55, 105):
        draw.line([(cx + dx, cy), (cx + dx - 30, cy - 58)], fill=(195, 224, 195), width=2)
        draw.line([(cx + dx, cy), (cx + dx - 30, cy + 58)], fill=(195, 224, 195), width=2)

    # Optional schematic spots for simulated disease illustration
    if spot_color is not None:
        spots = [
            (cx - 75, cy - 34, 24),
            (cx - 18, cy + 28, 30),
            (cx + 48, cy - 22, 26),
            (cx + 95, cy + 24, 18),
            (cx - 110, cy + 22, 16),
        ]
        for sx, sy, sr in spots:
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=spot_color, outline=(66, 32, 6), width=2)
            draw.ellipse([sx - sr // 2, sy - sr // 2, sx + sr // 2, sy + sr // 2], fill=(92, 54, 22))

    # Clear watermark banner at top and bottom
    draw.rectangle([18, 18, width - 18, 74], fill=(20, 83, 45))
    draw.rectangle([18, height - 66, width - 18, height - 18], fill=(180, 83, 9))

    try:
        font_lg = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.text((40, 33), title, fill=(255, 255, 255), font=font_lg)
    draw.text((40, height - 50), subtitle, fill=(255, 255, 255), font=font_sm)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_demo_scenarios() -> dict[str, dict[str, Any]]:
    """Return the three required demonstration scenarios (explicitly simulated)."""
    return {
        "tomato_early_blight": {
            "label": "Demo 1 (Simulated): Tomato — Suspected Early Blight",
            "short_name": "Tomato · Early Blight",
            "badge": "SIMULATED DEMO DATA",
            "farm": FarmProfile(
                farm_name="GreenValley Demo Farm",
                farm_location="Nashik, Maharashtra",
                crop_type="Tomato",
                total_farm_acres=5.0,
                affected_acres=1.0,
                growth_stage="Fruiting / Grain Filling",
                expected_revenue_inr=200000.0,
                available_budget_inr=8000.0,
                available_workers=3,
                input_availability="Moderate — Partial inputs on hand; procurement may take 2–3 days",
                farmer_observations="Lower leaves show concentric brown spots with slight yellowing around edges.",
            ),
            "assessment": CropAssessment(
                detected_crop="Tomato",
                assessment_status="suspected_disease",
                suspected_disease="Suspected Early Blight (Alternaria-like spotting)",
                alternative_diagnoses=[
                    "Septoria leaf spot",
                    "Target spot",
                    "Nutrient stress / physiological senescence on older leaves",
                ],
                disease_category="Fungal (suspected)",
                visible_symptoms=[
                    "Dark brown lesions with concentric ring-like patterns on leaf surface (simulated)",
                    "Mild chlorotic halo surrounding older spots (simulated)",
                    "Concentrated on lower foliage indicators",
                ],
                visible_severity="moderate",
                qualitative_certainty="moderate",
                image_quality="Simulated demo illustration — not a real field photograph.",
                possible_causes=[
                    "Prolonged leaf wetness or warm humid microclimate",
                    "Splash dispersal from soil onto lower leaves",
                    "Dense canopy reducing airflow",
                ],
                potential_spread_concerns=(
                    "Under warm, humid conditions, fungal leaf spots can progress upward toward younger foliage "
                    "if unmonitored. Single-leaf observation does not confirm farm-wide prevalence."
                ),
                recommended_urgency="prompt_expert_review",
                potentially_affected_operations=[
                    "Crop Health",
                    "Pest and Disease Management",
                    "Irrigation",
                    "Labour Management",
                    "Inventory Management",
                    "Quality Management",
                ],
                suggested_non_chemical_actions=[
                    "Inspect nearby rows and lower foliage to gauge whether symptoms are localized.",
                    "Avoid overhead irrigation late in the day to reduce prolonged leaf wetness.",
                    "Sanitize hand tools after handling visibly spotted leaves.",
                ],
                recommended_expert_verification=(
                    "Share clear field photos of upper and lower leaves with a local agronomist or Krishi Vigyan Kendra "
                    "(KVK) specialist to confirm before deciding on disease-specific chemical treatment."
                ),
                preventive_measures=[
                    "Maintain adequate plant spacing and canopy airflow.",
                    "Practice crop rotation with non-solanaceous crops next season.",
                    "Remove and dispose of heavily blighted crop debris safely away from the field.",
                ],
                important_limitations=[
                    "SIMULATED DEMO SCENARIO — Generated locally for product demonstration, not from a real Gemini API call.",
                    "A single leaf image cannot confirm a diagnosis or establish disease prevalence across the entire farm.",
                ],
            ),
            "action_plan": ActionPlan(
                immediate_24h=[
                    "Inspect additional tomato plants across all 5 acres to verify whether spotting stays within the estimated 1 acre.",
                    "Capture clear, dated photos of lower and middle leaves for KVK or agronomist review.",
                    "Limit moving tools or baskets from affected rows directly into healthy rows.",
                ],
                short_term_2_7d=[
                    "Review irrigation scheduling to minimize overhead leaf wetness and morning-to-evening humidity.",
                    "Check on-hand inventory and confirm worker scheduling (3 workers available) before acting.",
                    "Re-evaluate affected acreage after expert confirmation before spending from the ₹8,000 budget.",
                ],
                long_term_preventive=[
                    "Keep a dated scouting log across fruiting cycles to catch leaf spotting earlier.",
                    "Plan mulching, airflow spacing, and crop rotation for the next tomato planting.",
                ],
                expert_verification_notes=[
                    "Confirm whether lesions are Early Blight, Septoria, or nutrient stress before any disease-specific treatment.",
                ],
                plan_source="demo_simulated",
            ),
            "image_bytes": _generate_demo_leaf_image(
                "DEMO 1: Tomato — Suspected Early Blight (Simulated)",
                "ILLUSTRATIVE PLACEHOLDER ONLY • NOT A REAL FIELD PHOTOGRAPH",
                leaf_color=(62, 128, 62),
                spot_color=(133, 77, 14),
            ),
        },
        "potato_late_blight": {
            "label": "Demo 2 (Simulated): Potato — Suspected Late Blight",
            "short_name": "Potato · Late Blight",
            "badge": "SIMULATED DEMO DATA",
            "farm": FarmProfile(
                farm_name="Highland Tuber Demo Farm",
                farm_location="Hassan, Karnataka",
                crop_type="Potato",
                total_farm_acres=10.0,
                affected_acres=3.0,
                growth_stage="Fruiting / Grain Filling",
                expected_revenue_inr=400000.0,
                available_budget_inr=15000.0,
                available_workers=4,
                input_availability="Moderate — Partial inputs on hand; procurement may take 2–3 days",
                farmer_observations="Cool misty mornings this week; dark water-soaked patches appearing on leaves.",
            ),
            "assessment": CropAssessment(
                detected_crop="Potato",
                assessment_status="suspected_disease",
                suspected_disease="Suspected Late Blight (Phytophthora-like lesions)",
                alternative_diagnoses=[
                    "Early blight",
                    "Bacterial wilt / leaf scorch",
                    "Frost or windburn injury",
                ],
                disease_category="Oomycete / Fungal-like (suspected)",
                visible_symptoms=[
                    "Irregular dark greenish-brown blotches (simulated)",
                    "Water-soaked appearance around lesion margins (simulated)",
                    "Potential rapid leaf collapse indicator on affected sample",
                ],
                visible_severity="high",
                qualitative_certainty="moderate",
                image_quality="Simulated demo illustration — not a real field photograph.",
                possible_causes=[
                    "Cool, humid, overcast, or misty weather conditions",
                    "Dense foliage retaining moisture after rain or irrigation",
                    "Possible infected seed tubers or neighboring inoculum",
                ],
                potential_spread_concerns=(
                    "Suspected late blight-like conditions can spread rapidly under cool, wet conditions. "
                    "Prompt expert confirmation across multiple field zones is strongly advised."
                ),
                recommended_urgency="urgent_expert_review",
                potentially_affected_operations=[
                    "Crop Health",
                    "Pest and Disease Management",
                    "Irrigation",
                    "Labour Management",
                    "Inventory Management",
                    "Procurement",
                    "Harvesting",
                    "Quality Management",
                    "Storage",
                    "Market Sales",
                ],
                suggested_non_chemical_actions=[
                    "Flag visibly affected patches immediately and limit foot/equipment traffic through damp foliage.",
                    "Pause unnecessary overhead irrigation while awaiting rapid expert inspection.",
                    "Document weather conditions and collect representative samples/photos for urgent advisory review.",
                ],
                recommended_expert_verification=(
                    "Contact a local agronomist, Plant Pathology desk, or Krishi Vigyan Kendra within 24 hours "
                    "for confirmation prior to committing funds to broad or intensive treatments."
                ),
                preventive_measures=[
                    "Use certified, healthy seed tubers in future cycles.",
                    "Improve ridge drainage and avoid prolonged wet foliage.",
                    "Monitor local weather advisories during cool, humid stretches.",
                ],
                important_limitations=[
                    "SIMULATED DEMO SCENARIO — Generated locally for product demonstration, not from a real Gemini API call.",
                    "A single leaf image cannot confirm a diagnosis or establish disease prevalence across the entire farm.",
                ],
            ),
            "action_plan": ActionPlan(
                immediate_24h=[
                    "Arrange urgent agronomist or KVK inspection within 24 hours — do not delay verification.",
                    "Survey all 10 acres along edges and low-lying damp spots to refine the 3-acre estimate.",
                    "Restrict unnecessary movement through wet canopy to limit potential spread.",
                ],
                short_term_2_7d=[
                    "Coordinate available workforce (4 workers) and confirm local supplier lead times if action is verified.",
                    "Evaluate harvest and storage segregation risks for produce coming from stressed sections.",
                    "Track daily progression against the ₹15,000 available budget before scaling spending.",
                ],
                long_term_preventive=[
                    "Record seed source, weather patterns, and blight alerts in a seasonal farm log.",
                    "Review field drainage, spacing, and tolerant variety options for the next planting season.",
                ],
                expert_verification_notes=[
                    "Late blight requires urgent expert confirmation because weather-driven spread can quickly affect harvest quality and storage.",
                ],
                plan_source="demo_simulated",
            ),
            "image_bytes": _generate_demo_leaf_image(
                "DEMO 2: Potato — Suspected Late Blight (Simulated)",
                "ILLUSTRATIVE PLACEHOLDER ONLY • NOT A REAL FIELD PHOTOGRAPH",
                leaf_color=(52, 110, 58),
                spot_color=(68, 52, 42),
            ),
        },
        "healthy_crop": {
            "label": "Demo 3 (Simulated): Healthy Crop — No Visible Disease",
            "short_name": "Healthy Crop · Baseline",
            "badge": "SIMULATED DEMO DATA",
            "farm": FarmProfile(
                farm_name="Sunrise Healthy Plot (Demo)",
                farm_location="Pune, Maharashtra",
                crop_type="Tomato",
                total_farm_acres=4.0,
                affected_acres=0.0,
                growth_stage="Vegetative",
                expected_revenue_inr=160000.0,
                available_budget_inr=6000.0,
                available_workers=2,
                input_availability="Good — Basic inputs & tools available locally",
                farmer_observations="Leaves appear uniform green and upright during morning walk.",
            ),
            "assessment": CropAssessment(
                detected_crop="Tomato",
                assessment_status="healthy",
                suspected_disease="None observed",
                alternative_diagnoses=[],
                disease_category="None",
                visible_symptoms=[
                    "Uniform green leaf color with no visible spots, lesions, or blight margins (simulated)",
                    "No obvious wilting or distortion visible on sample",
                ],
                visible_severity="low",
                qualitative_certainty="high",
                image_quality="Simulated demo illustration — not a real field photograph.",
                possible_causes=[],
                potential_spread_concerns="No visible spread concerns identified from this simulated healthy sample.",
                recommended_urgency="routine_monitoring",
                potentially_affected_operations=[],
                suggested_non_chemical_actions=[
                    "Continue routine scouting across multiple rows every 3–5 days.",
                    "Maintain balanced watering and avoid standing moisture near stems.",
                ],
                recommended_expert_verification=(
                    "No urgent expert intervention indicated. Routine seasonal advisory check-ins remain good practice."
                ),
                preventive_measures=[
                    "Keep regular photo baselines to detect future changes promptly.",
                    "Maintain field sanitation and balanced nutrition.",
                ],
                important_limitations=[
                    "SIMULATED DEMO SCENARIO — Generated locally for product demonstration, not from a real Gemini API call.",
                    "A single healthy leaf photo does not guarantee the absence of early or localized stress elsewhere in the field.",
                ],
            ),
            "action_plan": ActionPlan(
                immediate_24h=[
                    "Continue routine visual scouting without incurring unnecessary disease-treatment costs.",
                    "Log today's healthy baseline observation.",
                ],
                short_term_2_7d=[
                    "Recheck lower leaves and new growth after rain or humid weather.",
                    "Keep your ₹6,000 budget reserved for contingencies later in the season.",
                ],
                long_term_preventive=[
                    "Maintain scheduled weekly scouting and clean irrigation practices.",
                    "Document growth milestones and seasonal weather trends.",
                ],
                expert_verification_notes=[
                    "No urgent disease verification required unless new symptoms appear in the field.",
                ],
                plan_source="demo_simulated",
            ),
            "image_bytes": _generate_demo_leaf_image(
                "DEMO 3: Healthy Crop — No Visible Symptoms (Simulated)",
                "ILLUSTRATIVE PLACEHOLDER ONLY • NO INTERVENTION RECOMMENDED",
                leaf_color=(46, 145, 76),
                spot_color=None,
            ),
        },
    }


def get_multi_field_demo_scenario() -> dict[str, Any]:
    """Presentation-ready 3-field simulated scenario for shared resource optimization.

    All numerical outputs are computed dynamically by `optimizer_engine.optimize_multi_field_allocation`:
      Field A (Tomato):  Baseline ₹35,000 | Cost ₹7,000  | Residual ₹10,000 | Net Savings ₹18,000
      Field B (Potato):  Baseline ₹70,000 | Cost ₹10,000 | Residual ₹10,000 | Net Savings ₹50,000
      Field C (Soybean): Baseline ₹20,000 | Cost ₹5,000  | Residual ₹5,000  | Net Savings ₹10,000
      Shared budget: ₹15,000 -> Optimal selection: {Field B, Field C}
        Total baseline: ₹1,25,000 | Spend: ₹15,000 | Avoided: ₹75,000 | Net Savings: ₹60,000 | Remaining: ₹0
    """
    fields = [
        FieldRecord(
            field_id="FIELD-A",
            field_name="Field A — North Plot",
            crop_type="Tomato",
            total_acres=5.0,
            affected_acres=2.0,
            growth_stage="Fruiting / Grain Filling",
            expected_revenue_inr=175000.0,
            assessment_mode="ai_image",
            data_source_label="Simulated AI Assessment (Demo)",
            known_or_suspected_problem="Suspected Early Blight (Alternaria-like spotting)",
            visible_severity="moderate",
            loss_rate=0.50,  # 175,000 * (2/5) * 0.50 = ₹35,000
            intervention_cost_inr=7000.0,
            effectiveness=5.0 / 7.0,  # residual = 35,000 * (2/7) = ₹10,000
            required_worker_hours=10.0,
            required_input_units=6.0,
            required_input_tier="moderate",
            urgency="prompt_expert_review",
            expert_review_required=True,
            notes="SIMULATED DEMO — Lower canopy leaf spotting reported across north block.",
        ),
        FieldRecord(
            field_id="FIELD-B",
            field_name="Field B — East Valley",
            crop_type="Potato",
            total_acres=10.0,
            affected_acres=4.0,
            growth_stage="Fruiting / Grain Filling",
            expected_revenue_inr=350000.0,
            assessment_mode="ai_image",
            data_source_label="Simulated AI Assessment (Demo)",
            known_or_suspected_problem="Suspected Late Blight (Phytophthora-like lesions)",
            visible_severity="high",
            loss_rate=0.50,  # 350,000 * (4/10) * 0.50 = ₹70,000
            intervention_cost_inr=10000.0,
            effectiveness=6.0 / 7.0,  # residual = 70,000 * (1/7) = ₹10,000
            required_worker_hours=14.0,
            required_input_units=10.0,
            required_input_tier="moderate",
            urgency="urgent_expert_review",
            expert_review_required=True,
            notes="SIMULATED DEMO — High-value potato block exposed after cool, misty mornings.",
        ),
        FieldRecord(
            field_id="FIELD-C",
            field_name="Field C — South Ridge",
            crop_type="Soybean",
            total_acres=6.0,
            affected_acres=2.0,
            growth_stage="Vegetative",
            expected_revenue_inr=150000.0,
            assessment_mode="farmer_reported",
            data_source_label="Simulated Farmer Report (Demo)",
            known_or_suspected_problem="Farmer-reported early rust / foliar stress",
            visible_severity="low",
            loss_rate=0.40,  # 150,000 * (2/6) * 0.40 = ₹20,000
            intervention_cost_inr=5000.0,
            effectiveness=0.75,  # residual = 20,000 * 0.25 = ₹5,000
            required_worker_hours=8.0,
            required_input_units=5.0,
            required_input_tier="minimal",
            urgency="elevated_monitoring",
            expert_review_required=False,
            notes="SIMULATED DEMO — Localized yellowing spotted by field scout.",
        ),
    ]
    resources = SharedResourceConfig(
        total_budget_inr=15000.0,
        total_worker_hours=24.0,
        total_input_units=20.0,
        input_availability_tier="good",
        planning_horizon_days=7,
    )
    return {
        "label": "Multi-Field Demo (Simulated): 3 Fields · ₹15,000 Shared Budget",
        "fields": fields,
        "resources": resources,
        "badge": "SIMULATED DEMO DATA",
    }
