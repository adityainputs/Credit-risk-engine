# Credit Risk & Explainability Engine

**Live Demo:** https://credit-risk-engine-sxxzbopeyt7xaneehyoeid.streamlit.app  
**Live API Docs (Swagger):** https://credit-risk-engine-zrqn.onrender.com/docs  
*(Note: The API is hosted on Render's free tier and may take ~30–50 seconds to wake up on the first request after inactivity.)*


An end-to-end machine learning microservice that predicts loan default probability, returns per-applicant SHAP explanations in real time, and logs every prediction and ground-truth outcome to PostgreSQL for auditability and monitoring.

## Architecture & Request Flow

1. **Client / Demo UI (`ui/demo.py`):** Streamlit dashboard submits applicant details as JSON and renders risk tiers, decisions, and top 3 risk drivers.
2. **Validation Layer (`src/schemas.py`):** Pydantic v2 enforces schema types, domain bounds (`18 <= person_age <= 100`), and cross-field business rules (`person_emp_length <= person_age - 14`), rejecting invalid payloads with HTTP `422`.
3. **Inference & Explainability (`src/app.py`, `src/explainer.py`):** FastAPI loads the serialized `scikit-learn` + `XGBoost` pipeline (`models/model.bin`) once at startup via `lifespan`, scores the applicant, and computes the top 3 SHAP (`TreeExplainer`) risk drivers.
4. **Audit Persistence (`src/db.py`):** Every scored request is written to PostgreSQL (`predictions_log`) with a `UUID` primary key, `JSONB` payload/drivers, and latency telemetry; `POST /feedback` updates the row once the real-world repayment outcome is known.

## Model Performance (Held-Out Test Set)

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **PR-AUC** | **0.9154** | Primary optimization metric for imbalanced default detection |
| **ROC-AUC** | **0.9548** | Ranking quality across all thresholds |
| **F1 Score** | **0.8506** | Evaluated at tuned decision threshold `0.35` |

### Key Engineering Decisions
* **Leakage-free pipeline:** All preprocessing (median imputation, missingness indicators, one-hot encoding) and the `XGBClassifier` are bundled inside a single `ColumnTransformer` pipeline.
* **Missingness as a signal:** EDA revealed that applicants with missing employment length defaulted at **31.5%** vs. **21.5%** baseline; adding explicit missingness indicators (`missingindicator_person_emp_length`) preserved this predictive signal through inference and SHAP explanations.
* **Threshold tuning:** Configured the operational decision threshold at `0.35` (configurable via `DECISION_THRESHOLD`) to balance default recall against false-positive rejections.
* **Resilient logging:** Parameterized SQL queries via `psycopg` prevent SQL injection, and database write failures degrade gracefully without crashing live inference.

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status, model load state, PostgreSQL connectivity, threshold, and test metrics |
| `POST` | `/predict` | Validates input, returns `default_probability`, `risk_tier` (`LOW`/`MEDIUM`/`HIGH`), `decision`, top 3 SHAP drivers, and `latency_ms` |
| `POST` | `/feedback` | Records ground-truth `actual_default` (`0` or `1`) and optional notes for an existing `request_id` (`404` if unknown) |

## Tech Stack
* **ML & Explainability:** Python 3.12, XGBoost, scikit-learn, SHAP, pandas, joblib
* **Backend & Database:** FastAPI, Uvicorn, Pydantic v2, PostgreSQL 16, psycopg
* **Tooling & Deployment:** uv, pytest, httpx, Docker, Streamlit

## Quickstart (Local)

### 1. Install Dependencies & Train Model
```bash
uv sync
uv run python -m src.train
```

### 2. Start PostgreSQL & Configure Environment
```bash
docker run --name credit-risk-pg \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=credit_risk \
  -p 5432:5432 -d postgres:16
```
Copy `.env.example` to `.env` and set your `DATABASE_URL`:
```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/credit_risk
DECISION_THRESHOLD=0.35
```

### 3. Run the FastAPI Service
```bash
uv run uvicorn src.app:app --reload
```
Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### 4. Run the Streamlit Demo UI
In a second terminal:
```bash
uv run streamlit run ui/demo.py
```

## Run with Docker
```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 \
  -e DATABASE_URL=postgresql://postgres:postgres@host.docker.internal:5432/credit_risk \
  credit-risk-api
```

## Run Automated Tests
With PostgreSQL running, execute the 6-test `pytest` suite covering `/health`, high/low-risk predictions, `422` validation guardrails, and the `/feedback` database roundtrip:
```bash
uv run pytest -v
```