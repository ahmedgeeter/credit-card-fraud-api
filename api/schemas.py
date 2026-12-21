"""Request and response models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import FEATURES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


TransactionFeatures = create_model(
    "TransactionFeatures",
    __base__=_Strict,
    __doc__="V1 to V28 are the dataset's anonymised PCA components.",
    Time=(float | None, Field(None, description="Accepted for compatibility; the model ignores it.")),
    Amount=(float, Field(ge=0, description="Transaction amount.")),
    **{name: (float, ...) for name in FEATURES if name != "Amount"},
)


class FraudPredictResponse(BaseModel):
    fraud: bool = Field(description="True when risk_score reaches the threshold.")
    risk_score: float = Field(description="Model score from 0 to 1. Not a calibrated probability.")
    threshold: float
    model: str
