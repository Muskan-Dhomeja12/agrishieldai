# AgriShield AI

**AI-Powered Crop Health Assessment & Smart Budget Allocation**  
*Healthier Crops. Smarter Decisions.*

AgriShield AI is a lightweight, decision-support MVP for agricultural triage and resource-constrained budget allocation. Multimodal crop image screening via Google Gemini acts as the **supporting intake signal**, while **deterministic financial modeling**, **multi-field exact budget optimization**, **operational domino-effect mapping**, and **report export** turn raw assessments into transparent action decisions.

> **Important Disclaimer:** AgriShield AI is a functional decision-support MVP, **not** an agronomically or clinically validated disease diagnosis system. Suspected conditions are never presented as confirmed diagnoses, no chemical dosages or mixing instructions are provided, and all financial outputs are editable scenario estimates rather than guaranteed savings or net farm profit. Sample Farm figures are explicitly simulated for demonstration.

---

## Screenshots (Simulated Sample Farm)

| Step 1: Crop Assessment | Step 2: Smart Budget Allocation |
| --- | --- |
| ![Step 1 Crop Assessment](assets/screenshots/step1_crop_assessment.png) | ![Step 2 Smart Budget Allocation](assets/screenshots/step2_smart_allocation.png) |

| Advanced Analysis: What-If Strategies & Export | Downloaded Multi-Field HTML Report |
| --- | --- |
| ![Step 2 Advanced Analysis](assets/screenshots/step2_advanced_analysis.png) | ![Multi-Field HTML Report](assets/screenshots/multi_field_html_report.png) |

---

## Core Workflow (Focused 2-Step UI)

The interface intentionally keeps daily workflows simple with two top-level steps and a collapsed **Advanced Analysis** expander for power-user features:

1. **Step 1 — Assess Crops**
   - Load the clearly labelled **Try Sample Farm** (3 simulated fields: Tomato, Potato, Soybean) or add your own fields.
   - Choose either **manual entry** (known disease/crop problem + severity) or **AI crop image upload** (`JPG`, `JPEG`, `PNG`, `WebP`, up to 10 MB) validated via Pillow and sent to Gemini (`google-genai` SDK) with strict Pydantic structured output.
   - Edit or remove fields anytime — dependent risk, cost, labour, and expert-review defaults recalculate cleanly when acreage or severity changes.
   - Source chips clearly label every field as `Simulated sample`, `AI Assessment`, or `Farmer-reported`.

2. **Step 2 — Allocate Budget**
   - Enter a total available budget (₹ INR) for instant deterministic recalculation — **zero Gemini API calls** on budget or assumption changes.
   - View **4 executive KPI cards** (*Available Budget*, *Potential Loss Without Intervention*, *Recommended Expenditure*, *Net Potential Savings*), the **Recommended Allocation** table, an **Urgent Expert Review Safeguard** banner whenever a high-risk/expert-flagged field is deferred due to budget limits, and a single **Before vs. After Allocation** Plotly chart.
   - Customize intervention cost, potential loss, and effectiveness inside **Adjust field financial assumptions**.
   - Expand **Advanced analysis: What-If strategies & report export** for:
     - **What-If Strategies:** Compares *No Intervention*, *Highest Visible Severity First*, *Lowest Intervention Cost First*, and *Optimized Allocation* under identical budget constraints, with comparison table and chart.
     - **Field Deep-Dive & Domino Map:** Interactive 12-node NetworkX operational dependency graph, single-field budget/worker scenario ranking, structured action plan, and single-field HTML report download.
     - **Export HTML Report:** Self-contained, print-friendly, XSS-safe multi-field HTML portfolio report download.

### Header AI Connection Status Labels
The top-right status badge transparently reflects session state:
- `Simulated sample data`
- `AI unavailable`
- `AI verified`
- `AI ready` *(API key configured, not yet verified by a live call)*
- `AI not configured`

---

## Presentation-Ready 3-Field Sample Farm (Simulated)

With a **₹15,000 shared budget** (simulated scenario):
- **Field A (Tomato):** Baseline loss `₹35,000`, cost `₹7,000`, residual `₹10,000` → Net savings `+₹18,000` *(deferred financially; expert-review safeguard flagged)*
- **Field B (Potato):** Baseline loss `₹70,000`, cost `₹10,000`, residual `₹10,000` → Net savings `+₹50,000` *(selected)*
- **Field C (Soybean):** Baseline loss `₹20,000`, cost `₹5,000`, residual `₹5,000` → Net savings `+₹10,000` *(selected)*

Calculated dynamically by `optimizer_engine.py` (exact `itertools.combinations` search — zero hardcoding):
- **Selected:** Field B + Field C
- **Total Baseline Potential Loss:** `₹1,25,000`
- **Recommended Expenditure:** `₹15,000`
- **Estimated Loss Avoided:** `₹75,000`
- **Net Potential Savings:** `+₹60,000`
- **Remaining Budget:** `₹0`

At **₹22,000**, all three fields (`Field A`, `Field B`, `Field C`) are selected (`+₹78,000` net savings), because the simplified Step 2 UI sizes hidden labour/input ceilings to cover loaded fields so only the visible budget control governs allocation.

> **Optimizer Note:** Exact subset search is capped at **12 fields** (`2^12 = 4,096` subsets; runs in ~8 ms locally). The greedy *Highest Visible Severity First* and *Lowest Intervention Cost First* comparison baselines do not filter out negative net-savings fields, illustrating why value-aware optimization can outperform naive triage.

---

## Architecture

```mermaid
flowchart LR
  A["Step 1: Field Entry<br/>Manual or Leaf Image"] --> B["Pillow Validation & Resize<br/>(ai_engine.py)"]
  B --> C["Gemini Multimodal Flash<br/>(google-genai SDK)"]
  C --> D["Pydantic CropAssessment<br/>(schemas.py)"]
  A --> E["FieldRecord State<br/>(app.py)"]
  D --> E
  E --> F["Deterministic Financials<br/>(financial_engine.py)"]
  F --> G["Exact Subset Optimizer<br/>(optimizer_engine.py)"]
  G --> H["Step 2: KPIs, Table & Chart"]
  E --> I["Collapsed Advanced Analysis:<br/>What-If Strategies, NetworkX Domino Map<br/>(impact_engine.py), Single-Field Ranking<br/>(decision_engine.py) & HTML Reports<br/>(report_generator.py)"]
  G --> I
```

### Key Guardrails
- **No fabricated AI metrics:** `CropAssessment` contains qualitative certainty only (no invented numeric confidence percentages).
- **Zero LLM arithmetic:** Every rupee amount, ROI, and allocation decision runs deterministically in Python (`math.isfinite` and bounds checked).
- **Prompt & output safety:** User text and images are treated as untrusted data; API errors sanitize credentials and distinguish auth, invalid-argument, quota, model-not-found, empty-response, and timeout failures; HTML exports escape all untrusted fields via `html.escape`.
- **No silent fake fallbacks:** Failed Gemini calls display a clear error banner and never fabricate disease assessments.

---

## Technology Stack

- **Python 3.11** (`.python-version`: `3.11.11`)
- **Streamlit** (`>=1.50.0,<2.0.0`) — UI and server
- **Google Gen AI SDK (`google-genai`)** — configurable multimodal Flash model (`GEMINI_MODEL`, default `gemini-2.5-flash`)
- **Pillow** — format, magic-byte decode, size/resolution validation, EXIF stripping, downscaling
- **Pydantic v2** — strict input & structured AI response validation (whitespace stripping & finiteness guards)
- **NetworkX** — extensible 12-node directed operational dependency graph
- **Plotly** — interactive comparison, strategy, and domino-effect charts
- **Pandas** — tabular presentation
- **python-dotenv** — local `.env` loading
- **Pytest** — automated unit, mocked integration, regression, and Streamlit `AppTest` UI tests
- **Render Free Web Services** (`render.yaml`)

---

## Project Structure

```text
.
├── app.py                  # Focused 2-step Streamlit UI + collapsed Advanced Analysis expander
├── ai_engine.py            # Pillow validation, Gemini multimodal calls, error sanitization, action plans
├── financial_engine.py     # Deterministic financial math (finite-checked) & Plotly charts
├── optimizer_engine.py     # Exact multi-field shared resource optimizer + 4 What-If strategies
├── impact_engine.py        # Extensible 12-node NetworkX operational domino-effect engine
├── decision_engine.py      # Single-field budget- & resource-aware scenario ranker
├── report_generator.py     # XSS-safe single-field & multi-field HTML report exports
├── schemas.py              # Pydantic v2 models with strict validation
├── config.py               # Environment config, constants, Indian INR formatting
├── sample_data.py          # Simulated 3-field & single-field demo scenarios
├── requirements.txt
├── render.yaml             # Render free-tier Blueprint config
├── .python-version
├── .env.example
├── .gitignore
├── assets/
│   └── styles.css          # Minimal AgriTech UI styling
├── .streamlit/
│   └── config.toml         # Theme, upload limit (10 MB), XSRF protection
└── tests/
    ├── conftest.py
    ├── test_financial.py
    ├── test_decision.py
    ├── test_impact.py
    ├── test_optimizer.py
    ├── test_validation.py
    └── test_app_ui.py      # Headless Streamlit AppTest regression & flow suite
```

---

## Financial Formulas

All calculations run deterministically in Python (`financial_engine.py`):

- **Affected Area Fraction** = `Affected Acreage / Total Farm Acreage`
- **Estimated Revenue Exposure** = `Expected Total Revenue × Affected Area Fraction`
- **Baseline Potential Loss** = `Estimated Revenue Exposure × Assumed Loss Rate Within Affected Area`
- **Residual Potential Loss** = `Baseline Potential Loss × (1 − Assumed Intervention Effectiveness)`
- **Total Financial Impact** = `Intervention Cost + Residual Potential Loss`
- **Net Potential Savings** = `Baseline Potential Loss − Total Financial Impact`
- **Remaining Budget** = `Available Budget − Intervention Cost`
- **Estimated Revenue Retained** = `max(0, Expected Total Revenue − Residual Potential Loss)` *(not net farm profit)*
- **ROI Percentage** = `(Net Potential Savings / Intervention Cost) × 100` *(returns `None` / `N/A` when cost is ₹0)*

---

## Local Setup & Running

```bash
# 1. Create and activate virtual environment (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional — Sample Farm & manual entry work without a key)
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY (never commit .env)

# 4. Run the application
streamlit run app.py
```

Open `http://localhost:8501`.

### Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | For AI Image Analysis | — | Google Gemini API key (via `.env` locally or Render env vars). |
| `GEMINI_MODEL` | Optional | `gemini-2.5-flash` | Configurable multimodal Flash model identifier. |

---

## Automated Testing

```bash
pytest -v
```

Automated tests cover:
- Deterministic financial math, zero cost (`ROI = N/A`), zero affected area, negative savings, bounds, `NaN`/`Inf` rejection, and `format_inr(-0.4) == "₹0"`
- Pydantic validation including whitespace-only name rejection and null-byte stripping
- Image validation (format, empty, corrupted, spoofed extensions, resolution bounds, resizing, RGB conversion)
- Mocked Gemini structured JSON/parsed responses, retries, secret sanitization, empty-response classification, and `400 INVALID_ARGUMENT` handling
- Multi-field exact optimization, budget sweeps (`₹0`, `₹10k`, `₹15k`, `₹22k`), labour/input constraints, urgent expert safeguard, and 12-field limit
- NetworkX operational domino graph traversal and extensibility
- Single-field and multi-field HTML report XSS escaping
- Headless Streamlit `AppTest` flows (empty state, Sample Farm, dynamic budgets, manual add/validation, Step 1 edit recalculation, mixed simulated banner, What-If expander, Domino Map, HTML downloads, Clear All)

---

## Render Free-Tier Cloud Deployment

This repository includes `render.yaml` targeting a **free** Render Python Web Service:

1. Push this repository to GitHub (verify `.env` and `.venv` remain ignored).
2. In the Render Dashboard, choose **New + → Blueprint** (or **Web Service**) and connect the repository.
3. Render uses:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
   - **Health Check Path:** `/_stcore/health`
4. Set `GEMINI_API_KEY` and `GEMINI_MODEL` in Render Environment Variables (if using live image analysis).
5. Verify `https://<your-service>.onrender.com/_stcore/health` returns `ok`.

---

## Current Limitations & Future Roadmap

**Current MVP Limitations:**
- Single leaf photographs cannot confirm a diagnosis or establish farm-wide disease prevalence.
- No database persistence or authentication — session data resets on browser reload.
- Simplified Step 2 UI optimizes on budget directly (labour/input-unit caps are exposed in `optimizer_engine.py` and tests, not as primary UI sliders).
- No empirical accuracy benchmark has been published yet for live Gemini leaf classifications.
- Financial outputs are scenario estimates, not full farm P&L accounting.
- Render free-tier web services spin down after inactivity (cold-start delay on first request).

**Future Roadmap (Not Implemented):**
- MILP solver for >12 fields, persistent database & multi-farm auth, weather intelligence, smart irrigation alerts, machinery maintenance, inventory forecasting, harvest scheduling, market price intelligence, IoT sensors, satellite imagery, and offline image-eval benchmarks.
