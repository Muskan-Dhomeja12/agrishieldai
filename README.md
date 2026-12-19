# AgriShield AI

**AI-Powered Farm Triage and Resource Optimization**  
*Protect Every Acre. Optimize Every Decision.*

AgriShield AI is an enterprise-style agricultural decision-support SaaS MVP. Crop disease detection via Google Gemini is the **supporting intake signal**, while **multi-field farm triage**, **operational domino-effect intelligence**, **financial loss prevention**, and **shared resource optimization** are the primary business solutions.

> **Important Disclaimer:** AgriShield AI is a functional decision-support MVP, **not** a clinically or agronomically validated disease diagnosis system. Suspected conditions are never presented as confirmed diagnoses, no chemical dosages or mixing instructions are provided, and all financial outputs are editable scenario estimates rather than guaranteed forecasts or net farm profit.

---

## Core Differentiation: Multi-Field Farm Triage & Shared Resource Optimization

Instead of treating each leaf scan in isolation, AgriShield AI answers the real operational question farmers and cooperatives face when budgets, labour, and inputs are limited:

> *Given multiple affected fields and shared budget, worker-hours, and input stock, **which combination of interventions maximizes total net potential savings** — and which deferred fields still require urgent expert inspection?*

**Workflow:** `Scan or Report → Assess → Prioritize → Optimize → Act`

### Presentation-Ready 3-Field Demo (Simulated)
Under a **₹15,000 shared budget**, **24 worker-hours**, and **20 input units**:
- **Field A (Tomato):** Baseline loss `₹35,000`, cost `₹7,000`, residual `₹10,000` → Net savings `₹18,000` *(deferred financially; expert-review guardrail flagged)*
- **Field B (Potato):** Baseline loss `₹70,000`, cost `₹10,000`, residual `₹10,000` → Net savings `₹50,000` *(selected)*
- **Field C (Soybean):** Baseline loss `₹20,000`, cost `₹5,000`, residual `₹5,000` → Net savings `₹10,000` *(selected)*

Dynamically calculated by `optimizer_engine.py` (`itertools.combinations` exact search — zero hardcoding):
- **Selected:** Field B + Field C
- **Total Baseline Potential Loss:** `₹1,25,000`
- **Total Intervention Expenditure:** `₹15,000`
- **Estimated Loss Avoided:** `₹75,000`
- **Net Potential Savings:** `₹60,000`
- **Remaining Budget:** `₹0`

### What-If Strategy Comparison
Under identical shared constraints, the What-If Simulator compares:
1. **No Intervention**
2. **Highest Visible Severity First**
3. **Lowest Intervention Cost First**
4. **Optimized Allocation** (exact combination search)

### AI Integration Status States
The sidebar and page headers explicitly distinguish 5 states (never marking AI as operational solely because a key exists):
- `AI not configured`
- `AI configured but not verified`
- `AI verified and operational`
- `Demo mode`
- `AI request failed`

### Optimizer Scalability Note
The MVP uses exact exhaustive subset search (`itertools.combinations`) capped at **12 fields** (`2^12 = 4,096` subsets) for instant interactive updates. Larger enterprise portfolios should transition to mixed-integer linear programming (MILP).

---

## Problem Statement

Most crop disease detection apps stop at naming a possible disease and printing generic tips. Farmers and agribusinesses also need to answer practical business questions:
- *Which farm operations could be disrupted next?*
- *How much revenue is exposed under realistic loss assumptions?*
- *Which options fit within the available budget and workforce?*
- *Should we spend money right now, or verify with an expert first?*

## Core Unique Selling Proposition

**Disease-to-Business Impact Intelligence** — linking visual AI screening directly to operational dependency intelligence, transparent scenario financials, and resource-constrained decision optimization.

---

## Complete Workflow & Architecture

```mermaid
flowchart LR
  A["Farm Inputs & Leaf Image"] --> B["Pillow Validation & Resize"]
  B --> C["Gemini Multimodal Flash<br/>(google-genai SDK)"]
  C --> D["Pydantic Structured<br/>CropAssessment"]
  D --> E["NetworkX Operational<br/>Domino Engine"]
  D --> F["Deterministic Financial<br/>Engine (Python)"]
  E --> G["Plotly Interactive Graph<br/>& Priority Table"]
  F --> H["Budget-Aware Decision<br/>Engine (Ranked Scenarios)"]
  G --> I["Streamlit Dashboard<br/>& HTML Report Export"]
  H --> I
```

1. Enter farm context (size, user-reported affected acreage, expected revenue, budget, workers, input access).
2. Upload a crop or leaf image (`JPG`, `JPEG`, `PNG`, `WebP`, up to 10 MB).
3. Validate and optimize image in memory via Pillow.
4. Send image + sanitized context to Gemini (`GEMINI_MODEL`) via `google-genai` structured JSON output.
5. Validate response with Pydantic (`CropAssessment`) — no invented numerical confidence percentages.
6. Map potentially affected operations across 12 interconnected farm nodes using NetworkX.
7. Compute transparent Low / Base / High loss estimates deterministically in Python.
8. Filter scenarios by budget and resources, then rank feasible alternatives by lowest total financial impact.
9. Adjust assumptions live via sliders/inputs **without re-calling the Gemini API**.
10. Generate a prioritized action plan (24h, 2–7 days, long-term prevention) and download a self-contained HTML report.

---

## Technology Stack

- **Python 3.11**
- **Streamlit** (frontend & application server)
- **Google Gen AI SDK (`google-genai`)** with configurable Gemini multimodal Flash model (`GEMINI_MODEL`, default `gemini-2.5-flash`)
- **Pillow** (image validation, orientation fix, EXIF stripping, downscaling)
- **Pydantic v2** (strict input & structured AI response validation)
- **NetworkX** (reusable directed operational dependency graph)
- **Plotly** (interactive domino graph & financial sensitivity charts)
- **Pandas** (tabular display)
- **python-dotenv** (local environment loading)
- **Pytest** (automated unit and mocked integration tests)
- **Render Web Services** (`render.yaml` deployment config)

---

## Project Structure

```text
.
├── app.py                  # Streamlit dashboard & state management
├── ai_engine.py            # Image validation, Gemini multimodal calls, action plan
├── impact_engine.py        # Extensible NetworkX domino-effect engine + Plotly graph
├── financial_engine.py     # Deterministic financial calculations + charts
├── decision_engine.py      # Budget- & resource-aware scenario ranking
├── schemas.py              # Pydantic models for inputs, AI outputs, results
├── config.py               # Environment config, constants, INR formatting
├── report_generator.py     # Self-contained, XSS-safe HTML report export
├── sample_data.py          # 3 explicitly labelled simulated demo scenarios
├── requirements.txt
├── render.yaml
├── .python-version
├── .env.example
├── .gitignore
├── assets/
│   └── styles.css          # AgriTech SaaS visual design system
├── .streamlit/
│   └── config.toml         # Theme & server settings
└── tests/
    ├── test_financial.py
    ├── test_decision.py
    ├── test_impact.py
    └── test_validation.py
```

---

## Local Setup & Running

```bash
# 1. Create and activate virtual environment (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env and add your real GEMINI_API_KEY (never commit .env)

# 4. Run the application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Environment Variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | For Real AI Mode | — | Google Gemini API key (configured via `.env` or Render env vars). |
| `GEMINI_MODEL` | Optional | `gemini-2.5-flash` | Configurable multimodal Flash model identifier. |

Without `GEMINI_API_KEY`, the app still runs cleanly and provides three clearly labelled **Simulated Demo Scenarios**. Failed real API calls are never silently replaced with fabricated results.

---

## Financial Calculation Formulas

All financial calculations run deterministically in Python (`financial_engine.py`):

- **Affected Area Fraction** = `Affected Acreage / Total Farm Acreage`
- **Estimated Revenue Exposure** = `Expected Total Revenue × Affected Area Fraction`
- **Baseline Potential Loss** = `Estimated Revenue Exposure × Assumed Loss Rate Within Affected Area`
- **Residual Potential Loss** = `Baseline Potential Loss × (1 − Assumed Intervention Effectiveness)`
- **Total Financial Impact** = `Intervention Cost + Residual Potential Loss`
- **Net Potential Savings** = `Baseline Potential Loss − Total Financial Impact`
- **Remaining Budget** = `Available Budget − Intervention Cost`
- **Estimated Revenue Retained** = `Expected Total Revenue − Residual Potential Loss` *(not net farm profit)*
- **ROI Percentage** = `(Net Potential Savings / Intervention Cost) × 100` *(displayed as `N/A` when cost is ₹0)*

---

## Operational Dependency Logic

`impact_engine.py` models 12 interconnected farm operations:
`Crop Health`, `Pest and Disease Management`, `Irrigation`, `Labour Management`, `Inventory Management`, `Procurement`, `Harvesting`, `Quality Management`, `Storage`, `Logistics`, `Market Sales`, and `Finance`.

It distinguishes four states rather than assuming every downstream step is definitely impacted:
- **Potentially Affected**
- **Monitor Closely**
- **Indirect Exposure**
- **Low Immediate Exposure**

New operations and directed dependencies can be added dynamically via `add_operation()` and `add_dependency()`.

---

## Demonstration Scenarios (Simulated)

1. **Tomato — Suspected Early Blight:** 5 acres, 1 acre affected, ₹2,00,000 expected revenue, ₹8,000 budget.
2. **Potato — Suspected Late Blight:** 10 acres, 3 acres affected, ₹4,00,000 expected revenue, ₹15,000 budget.
3. **Healthy Crop (Baseline):** 4 acres, 0 acres affected, ₹1,60,000 expected revenue, ₹6,000 budget — confirms the app does not recommend unnecessary intervention.

---

## Automated Testing

```bash
pytest -v
```

Tests cover valid financial math, zero intervention cost (`ROI = N/A`), zero affected acreage, invalid acreage/financial inputs, loss-rate bounds, negative net savings, budget/resource filtering, scenario ranking, healthy crop behavior, NetworkX dependency traversal & extensibility, invalid/corrupted image rejection, Pydantic validation, mocked Gemini structured responses, and API error secret sanitization.

---

## Render Cloud Deployment

This repository includes a ready-to-use `render.yaml` Blueprint targeting a **free** Render Python Web Service:

1. Push this repository to GitHub (verify `.env` and `.venv` are excluded by `.gitignore`).
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New + → Blueprint** (or **Web Service**) and connect the GitHub repository.
3. Render automatically picks up `render.yaml`:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
   - Health Check Path: `/_stcore/health`
4. In Render **Environment Variables**, add:
   - `GEMINI_API_KEY` = *(your Gemini API key entered directly in Render)*
   - `GEMINI_MODEL` = `gemini-2.5-flash` *(or another multimodal Flash model supported by your account)*
5. Deploy and verify `https://<your-service>.onrender.com/_stcore/health` returns `ok`.

---

## Limitations & Future Scalability

**Current MVP Limitations:**
- Single leaf photos cannot confirm a diagnosis or establish disease prevalence across an entire farm.
- Financial figures are editable scenario estimates and do not represent full farm P&L accounting (net profit requires complete operating cost inputs).
- Intervention cost benchmarks are planning defaults intended to be customized by the farmer or advisor.

**Future Roadmap (Outside Current MVP):**
- Weather intelligence, smart irrigation alerts, machinery maintenance scheduling, inventory forecasting, harvest scheduling, market price intelligence, multi-farm management, IoT sensors, satellite imagery, and farm digital twins.
