"""FastAPI service for real-time and batch machine failure predictions."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
import pandera.pandas as pa
from pydantic import BaseModel, Field

from machine_failure.step6_predict import load_model_bundle, predict_records


class SensorInput(BaseModel):
    type: Literal["L", "M", "H"] | None = Field(
        default=None, description="Machine quality variant (L, M, or H)", examples=["M"]
    )
    air_temperature: float | None = Field(
        default=None, description="Air temperature in Kelvin", examples=[298.1]
    )
    process_temperature: float | None = Field(
        default=None, description="Process temperature in Kelvin", examples=[308.6]
    )
    rotational_speed: float | None = Field(
        default=None, description="Rotational speed in rpm", examples=[1551.0]
    )
    torque: float | None = Field(
        default=None, description="Torque in Nm", examples=[42.8]
    )
    tool_wear: float | None = Field(
        default=None, description="Tool wear in minutes", examples=[50.0]
    )


class PredictionOutput(BaseModel):
    failure_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Predicted failure probability"
    )
    prediction: Literal[0, 1] = Field(
        ..., description="Binary prediction (0 = normal, 1 = failure)"
    )
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ..., description="Risk tier based on decision threshold"
    )
    threshold: float = Field(
        ..., ge=0.0, le=1.0, description="Classification threshold used"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_model_bundle()
    yield


app = FastAPI(title="Machine Failure Prediction API", version="0.1.0", lifespan=lifespan)


def get_bundle():
    """Return cached model bundle, loading it on demand if needed."""
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        bundle = load_model_bundle()
        app.state.bundle = bundle
    return bundle


@app.get("/")
def root():
    return {
        "service": "Machine Failure Prediction API",
        "health": "/health",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    bundle = get_bundle()
    return {
        "status": "ok",
        "model_loaded": True,
        "threshold": float(bundle["threshold"]),
        "feature_cols": bundle["feature_cols"],
    }


def _run_prediction(records: list[dict]) -> list[dict]:
    """Reject all-null records for active model features and run validated inference."""
    bundle = get_bundle()
    active_cols = bundle["feature_cols"]
    if any(all(rec.get(col) is None for col in active_cols) for rec in records):
        raise HTTPException(status_code=422, detail="At least one sensor value must be provided.")
    try:
        return predict_records(records, bundle=bundle)
    except (pa.errors.SchemaErrors, ValueError) as err:
        raise HTTPException(status_code=422, detail=str(err))


@app.post("/predict", response_model=PredictionOutput)
def predict_one(payload: SensorInput):
    return _run_prediction([payload.model_dump()])[0]


@app.post("/predict/batch", response_model=list[PredictionOutput])
def predict_batch(payload: list[SensorInput]):
    if not payload:
        raise HTTPException(status_code=422, detail="Batch payload cannot be empty.")
    records = [item.model_dump() for item in payload]
    return _run_prediction(records)
