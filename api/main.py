"""FastAPI app that scores one transaction at a time.

Train first (``python -m src.train``), then start the server and see
``/docs`` for the request format.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import FraudPredictResponse, TransactionFeatures
from src.config import FEATURES, MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once. Without one the API still starts and /predict returns 503."""
    app.state.artifact = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None
    if app.state.artifact is None:
        logger.warning("No model at %s. Run: python -m src.train", MODEL_PATH)
    yield


app = FastAPI(title="Credit Card Fraud Detection API", version="0.3.0", lifespan=lifespan)


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    return {"status": "healthy", "model_loaded": request.app.state.artifact is not None}


@app.post("/predict", response_model=FraudPredictResponse)
def predict(body: TransactionFeatures, request: Request) -> FraudPredictResponse:
    """Score a transaction and compare it with the threshold chosen in training."""
    artifact = request.app.state.artifact
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run: python -m src.train")
    row = pd.DataFrame([body.model_dump()])[FEATURES]
    score = float(artifact["model"].predict_proba(row)[0, 1])
    return FraudPredictResponse(
        fraud=score >= artifact["threshold"],
        risk_score=score,
        threshold=artifact["threshold"],
        model=artifact["name"],
    )
