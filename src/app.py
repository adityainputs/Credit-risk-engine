from contextlib import asynccontextmanager
import logging
import time
import uuid

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.config import CAT_COLS, MODEL_PATH, NUM_COLS
from src.db import (
    check_db_connection,
    get_database_url,
    init_db,
    log_prediction,
    save_feedback,
)
from src.explainer import RiskExplainer
from src.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    LoanApplication,
    PredictionResponse,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. Run `uv run python -m src.train` first."
        )
    artifact = joblib.load(MODEL_PATH)
    app.state.pipeline = artifact["pipeline"]
    app.state.threshold = artifact["threshold"]
    app.state.metrics = artifact["metrics"]
    app.state.explainer = RiskExplainer(
        artifact["pipeline"], artifact["feature_names"]
    )
    if get_database_url():
        init_db()
    yield


app = FastAPI(
    title="Credit Risk & Explainability Engine",
    version="1.0.0",
    lifespan=lifespan,
)


def classify_risk_tier(prob: float, threshold: float) -> str:
    if prob < 0.20:
        return "LOW"
    if prob < threshold:
        return "MEDIUM"
    return "HIGH"


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "model_loaded": hasattr(request.app.state, "pipeline"),
        "db_connected": check_db_connection(),
        "threshold": request.app.state.threshold,
        "test_metrics": request.app.state.metrics,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: LoanApplication, request: Request) -> PredictionResponse:
    start = time.perf_counter()

    row = payload.model_dump()
    df_row = pd.DataFrame([row])[NUM_COLS + CAT_COLS]
    for col in NUM_COLS:
        df_row[col] = pd.to_numeric(df_row[col], errors="coerce")

    try:
        prob = float(request.app.state.pipeline.predict_proba(df_row)[0, 1])
        top_drivers = request.app.state.explainer.explain_one(df_row, top_k=3)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    request_id = str(uuid.uuid4())
    prob_rounded = round(prob, 4)
    threshold = request.app.state.threshold
    risk_tier = classify_risk_tier(prob, threshold)
    decision = "REVIEW_OR_REJECT" if prob >= threshold else "APPROVE"
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    try:
        log_prediction(
            request_id=request_id,
            payload=row,
            default_probability=prob_rounded,
            risk_tier=risk_tier,
            decision=decision,
            threshold_used=threshold,
            top_risk_drivers=top_drivers,
            latency_ms=latency_ms,
        )
    except Exception as exc:
        logger.warning("Failed to log prediction %s to DB: %s", request_id, exc)

    return PredictionResponse(
        request_id=request_id,
        default_probability=prob_rounded,
        risk_tier=risk_tier,
        decision=decision,
        threshold_used=threshold,
        top_risk_drivers=top_drivers,
        latency_ms=latency_ms,
    )


@app.post("/feedback", response_model=FeedbackResponse)
def record_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    if not get_database_url():
        raise HTTPException(
            status_code=503, detail="Database is not configured for feedback logging."
        )
    try:
        updated = save_feedback(
            request_id=str(payload.request_id),
            actual_default=payload.actual_default,
            notes=payload.notes,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc

    if not updated:
        raise HTTPException(status_code=404, detail="Prediction request_id not found.")

    return FeedbackResponse(
        request_id=str(payload.request_id),
        actual_default=payload.actual_default,
        status="recorded",
    )