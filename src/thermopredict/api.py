"""FastAPI app serving the saved models (Phase 5).

Endpoints
  GET  /health    is the service up, and which artefacts did it load?
  GET  /models    the served models, their settings and their CV / validation scores
  GET  /experiments   the Phase 2–4 leaderboard (every model compared, best first)
  POST /predict   predict PE (MW) for one set of inputs
  POST /predict/batch   the same for up to 10,000 rows in one request

Run from the project root:
    uvicorn thermopredict.api:app --app-dir src

The models are loaded once, at start-up, from artifacts/ (or from the folder in
the THERMOPREDICT_ARTIFACTS environment variable). Nothing here reads data files.

Browsers may call the API only from the origins in THERMOPREDICT_CORS_ORIGINS
(comma-separated; default: the Vite dashboard's development server). CORS only
controls which web pages may *read* responses; it is not access control.
"""

from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import FEATURES, serving

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(os.environ.get("THERMOPREDICT_ARTIFACTS", PROJECT_ROOT / "artifacts"))
LEADERBOARD = Path(__file__).with_name("leaderboard.json")   # ships with the package
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "THERMOPREDICT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

ModelName = Literal["linear", "xgboost", "network_ensemble"]
STATE = {}                         # filled at start-up: models, metadata


@asynccontextmanager
async def lifespan(app):
    STATE["models"], STATE["meta"] = serving.load_all(ARTIFACTS)
    STATE["experiments"] = Experiments.model_validate(json.loads(LEADERBOARD.read_text()))
    yield
    STATE.clear()


app = FastAPI(title="ThermoPredict-AI", version="0.5.0", lifespan=lifespan,
              description="Predicts the net electrical output (PE, MW) of a combined cycle "
                          "power plant from ambient temperature, exhaust vacuum, ambient "
                          "pressure and relative humidity.")

app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])     # JSON POSTs need a preflight that allows it


def _json_safe(obj):
    """Replace NaN and ±inf (not valid JSON) by strings, recursively."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    """FastAPI's default 422, except that it can echo back a NaN or inf input
    (the default handler crashes with a 500 trying to encode one)."""
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


# ------------------------------------------------------------ request / response schemas

def number(description, **limits):
    """A required JSON number: strict (no strings or booleans), finite (no NaN or inf)."""
    return Field(..., description=description, strict=True, allow_inf_nan=False, **limits)


# Physical limits: deliberately loose. They reject values no plant could see (which
# also keeps every model's arithmetic finite), not merely unusual ones; inputs
# outside the *training* range are allowed and are prediction S2's concern.
class Inputs(BaseModel):
    """One set of plant conditions."""
    model_config = ConfigDict(extra="forbid")       # a misspelt field is an error, not ignored

    AT: float = number("Ambient temperature, °C (Earth's records: −89 to 57)", ge=-90, le=60)
    V: float = number("Exhaust vacuum, cm Hg (training data: 25–82)", gt=0, le=200)
    AP: float = number("Ambient pressure, mbar (about 600 at 4,000 m; sea-level record 1,084)",
                       ge=500, le=1100)
    RH: float = number("Relative humidity, % (sensor tolerance above 100)", ge=0, le=100.2)


class PredictRequest(Inputs):
    model: ModelName = "xgboost"


MAX_BATCH = 10_000                 # rows per batch request: bounds memory and time per request


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[Inputs] = Field(..., min_length=1, max_length=MAX_BATCH)
    model: ModelName = "xgboost"


class OutOfRange(BaseModel):
    feature: str
    value: float
    training_min: float
    training_max: float


class PredictResponse(BaseModel):
    model: ModelName
    PE_MW: float
    inputs: dict[str, float]
    in_training_range: bool = Field(description="True if every input lies within the min–max "
                                                "of the training data (inclusive)")
    out_of_range: list[OutOfRange] = Field(description="Inputs outside the training range; the "
                                                       "prediction is an extrapolation for these")


class BatchPrediction(BaseModel):
    PE_MW: float
    in_training_range: bool
    out_of_range: list[OutOfRange]


class BatchResponse(BaseModel):
    model: ModelName
    n_rows: int
    n_out_of_range: int = Field(description="Rows with at least one input outside the training range")
    predictions: list[BatchPrediction] = Field(description="One per input row, in the same order")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    models: list[ModelName]
    artefacts_created_utc: str
    artefacts_git_commit: str


class Range(BaseModel):
    min: float
    max: float


class AcceptedRange(BaseModel):
    """What /predict accepts for one input (its physical limits), read from the request schema."""
    min: float
    max: float
    min_exclusive: bool
    max_exclusive: bool


def accepted_ranges():
    out = {}
    for f in FEATURES:
        limits = {}                         # e.g. {"Ge": -90, "Le": 60}, from Field(ge=..., le=...)
        for m in PredictRequest.model_fields[f].metadata:
            kind = type(m).__name__
            if kind in ("Ge", "Gt", "Le", "Lt"):
                limits[kind] = getattr(m, kind.lower())
        out[f] = AcceptedRange(min=limits.get("Ge", limits.get("Gt")), max=limits.get("Le", limits.get("Lt")),
                               min_exclusive="Gt" in limits, max_exclusive="Lt" in limits)
    return out


class ValidationScores(BaseModel):
    rmse: float
    mae: float
    r2: float


class ServedModel(BaseModel):
    description: str
    settings: dict[str, Any]
    experiment: str
    cv_rmse: float = Field(description="5-fold CV RMSE on the training set, MW")
    validation: ValidationScores


class ModelsResponse(BaseModel):
    features: list[str]
    target: str
    units: dict[str, str]
    training_rows: int
    training_range: dict[str, Range]
    accepted_range: dict[str, AcceptedRange] = Field(
        description="What /predict accepts (physical limits); wider than the training range")
    models: dict[ModelName, ServedModel]


class Baseline(BaseModel):
    name: str
    experiment: str
    val_rmse: float
    val_mae: float


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    family: Literal["linear", "kernel", "neural network", "tree ensemble"]
    phase: int
    experiment: str = Field(description="Experiment-log entries (docs/experiment_log.md)")
    cv_rmse: float = Field(description="5-fold CV RMSE on the training set, MW")
    val_rmse: float
    val_mae: float | None
    val_r2: float | None
    served_as: ModelName | None = Field(description="Name in /models if this model is served")


class Experiments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    cv: str
    validation_rows: int
    test_set_used: Literal[False]
    baseline: Baseline
    models: list[Experiment] = Field(description="Best cross-validated model first")


def out_of_range(inputs, training_range):
    """Inputs outside [min, max] of the training data, one feature at a time.

    This is a per-feature (box) check: it cannot see combinations that never occur
    together in training (e.g. a hot day with a very low exhaust vacuum) while each
    value is individually in range.
    """
    return [{"feature": f, "value": v, "training_min": training_range[f]["min"],
             "training_max": training_range[f]["max"]}
            for f, v in inputs.items()
            if not training_range[f]["min"] <= v <= training_range[f]["max"]]


# ------------------------------------------------------------ endpoints

@app.get("/health", response_model=HealthResponse)
def health():
    meta = STATE["meta"]
    return {"status": "ok", "models": list(STATE["models"]),
            "artefacts_created_utc": meta["created_utc"], "artefacts_git_commit": meta["git_commit"]}


@app.get("/experiments", response_model=Experiments)
def experiments():
    board = STATE["experiments"]
    return board.model_copy(update={"models": sorted(board.models, key=lambda m: m.cv_rmse)})


@app.get("/models", response_model=ModelsResponse)
def models():
    meta = STATE["meta"]
    return {"features": meta["features"], "target": meta["target"], "units": meta["units"],
            "training_rows": meta["training_data"]["rows"],
            "training_range": meta["training_range"],
            "accepted_range": accepted_ranges(),
            "models": meta["models"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    x = np.array([[getattr(req, f) for f in FEATURES]])
    pe = float(STATE["models"][req.model].predict(x)[0])
    inputs = {f: getattr(req, f) for f in FEATURES}
    flags = out_of_range(inputs, STATE["meta"]["training_range"])
    return {"model": req.model, "PE_MW": pe, "inputs": inputs,
            "in_training_range": not flags, "out_of_range": flags}


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    """Many rows, one model, one call to the model (vectorised)."""
    X = np.array([[getattr(r, f) for f in FEATURES] for r in req.rows])
    pe = STATE["models"][req.model].predict(X)
    rng = STATE["meta"]["training_range"]
    preds = []
    for x, y in zip(X, pe):
        flags = out_of_range(dict(zip(FEATURES, map(float, x))), rng)
        preds.append({"PE_MW": float(y), "in_training_range": not flags, "out_of_range": flags})
    return {"model": req.model, "n_rows": len(preds),
            "n_out_of_range": sum(not p["in_training_range"] for p in preds), "predictions": preds}
