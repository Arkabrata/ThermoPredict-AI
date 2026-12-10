"""The HTTP API: endpoints, validation (S5), the out-of-range flag (S2) and batches."""

import json

import numpy as np
import pytest

from conftest import GOOD, MODELS
from thermopredict import FEATURES
from thermopredict.api import MAX_BATCH, STATE


# ------------------------------------------------------------ endpoints

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["models"] == MODELS


def test_models_lists_scores_and_ranges(client):
    body = client.get("/models").json()
    assert set(body["models"]) == set(MODELS)
    for m in body["models"].values():
        assert {"cv_rmse", "validation", "experiment"} <= set(m)
    assert set(body["training_range"]) == set(FEATURES) | {"PE"}


@pytest.mark.parametrize("name", MODELS)
def test_predict_matches_serving_code(client, val, name):
    for x in val[0][:5]:
        body = dict(zip(FEATURES, map(float, x)))
        r = client.post("/predict", json={**body, "model": name})
        assert r.status_code == 200
        assert r.json()["PE_MW"] == STATE["models"][name].predict(x[None, :])[0]
        assert r.json()["inputs"] == body


def test_default_model_is_xgboost(client):
    assert client.post("/predict", json=GOOD).json()["model"] == "xgboost"


# ------------------------------------------------------------ S5: invalid input → 422, never 500

INVALID = {
    "missing RH": {k: v for k, v in GOOD.items() if k != "RH"},
    "empty object": {},
    "list body": [GOOD],
    "null": {**GOOD, "AT": None},
    "numeric string": {**GOOD, "AT": "14.96"},
    "text": {**GOOD, "AT": "hot"},
    "boolean": {**GOOD, "AT": True},
    "RH below 0": {**GOOD, "RH": -1},
    "RH above 100.2": {**GOOD, "RH": 100.3},
    "V zero": {**GOOD, "V": 0},
    "AP negative": {**GOOD, "AP": -5},
    "AP too high": {**GOOD, "AP": 1200},
    "AT just past limit": {**GOOD, "AT": 60.01},
    "AT huge": {**GOOD, "AT": 1e308},
    "misspelt field": {**GOOD, "Rh": 70},
    "unknown model": {**GOOD, "model": "svr"},
}


@pytest.mark.parametrize("body", INVALID.values(), ids=INVALID.keys())
def test_invalid_json_body_is_422(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert r.json()["detail"]


RAW = {
    "no body": None,
    "not JSON": "hello",
    "NaN": json.dumps({**GOOD, "AT": float("nan")}),
    "inf": json.dumps({**GOOD, "AT": float("inf")}),
    "1e400": json.dumps(GOOD).replace("14.96", "1e400"),
}


@pytest.mark.parametrize("content", RAW.values(), ids=RAW.keys())
def test_invalid_raw_body_is_422_and_json(client, content):
    """Including NaN / inf, whose echo once crashed the error response (E22)."""
    r = client.post("/predict", content=content,
                    headers={"Content-Type": "application/json"} if content else {})
    assert r.status_code == 422
    json.loads(r.text)                       # the error body itself is valid JSON


CORNERS = [{"AT": -90.0, "V": 200.0, "AP": 500.0, "RH": 0.0},
           {"AT": 60.0, "V": 0.01, "AP": 1100.0, "RH": 100.2}]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("corner", CORNERS, ids=["corner1", "corner2"])
def test_physical_limits_give_finite_predictions(client, name, corner):
    r = client.post("/predict", json={**corner, "model": name})
    assert r.status_code == 200
    assert isinstance(r.json()["PE_MW"], float) and np.isfinite(r.json()["PE_MW"])


# ------------------------------------------------------------ S2: out-of-range flag

def test_in_range_not_flagged(client):
    r = client.post("/predict", json=GOOD).json()
    assert r["in_training_range"] is True and r["out_of_range"] == []


def test_training_edge_is_in_range(client):
    at_max = STATE["meta"]["training_range"]["AT"]["max"]
    assert client.post("/predict", json={**GOOD, "AT": at_max}).json()["in_training_range"] is True


def test_out_of_range_flags_each_feature(client):
    r = client.post("/predict", json={**GOOD, "AT": 45.0, "RH": 15.0}).json()
    assert r["in_training_range"] is False
    assert [o["feature"] for o in r["out_of_range"]] == ["AT", "RH"]
    assert r["out_of_range"][0]["training_max"] == STATE["meta"]["training_range"]["AT"]["max"]


def test_xgboost_flat_beyond_training_edge(client):
    """Prediction S2: trees cannot extrapolate; beyond the edge XGBoost is exactly constant."""
    preds = {client.post("/predict", json={**GOOD, "AT": at}).json()["PE_MW"]
             for at in (37.11, 40.0, 50.0, 60.0)}
    assert len(preds) == 1


def test_linear_keeps_changing_beyond_edge(client):
    p = [client.post("/predict", json={**GOOD, "AT": at, "model": "linear"}).json()["PE_MW"]
         for at in (40.0, 50.0, 60.0)]
    assert p[0] > p[1] > p[2]


# ------------------------------------------------------------ batches

@pytest.mark.parametrize("name", MODELS)
def test_batch_matches_serving_and_keeps_order(client, val, name):
    X = val[0]
    rows = [dict(zip(FEATURES, map(float, x))) for x in X]
    r = client.post("/predict/batch", json={"rows": rows, "model": name})
    assert r.status_code == 200
    body = r.json()
    assert body["n_rows"] == len(rows) and body["n_out_of_range"] == 3
    p = np.array([q["PE_MW"] for q in body["predictions"]])
    # row-major input, as the API builds it: then the match is exact (E24)
    np.testing.assert_array_equal(p, STATE["models"][name].predict(np.ascontiguousarray(X)))


def test_batch_reverse_order_reverses_predictions(client, val):
    rows = [dict(zip(FEATURES, map(float, x))) for x in val[0][:20]]
    fwd = [q["PE_MW"] for q in client.post("/predict/batch", json={"rows": rows}).json()["predictions"]]
    rev = [q["PE_MW"] for q in client.post("/predict/batch", json={"rows": rows[::-1]}).json()["predictions"]]
    assert fwd == rev[::-1]


def test_batch_bad_row_is_located(client):
    rows = [GOOD] * 5 + [{**GOOD, "RH": 120.0}] + [GOOD] * 4
    d = client.post("/predict/batch", json={"rows": rows}).json()["detail"][0]
    assert d["loc"][1:] == ["rows", 5, "RH"]


@pytest.mark.parametrize("n", [0, MAX_BATCH + 1])
def test_batch_size_limits(client, n):
    assert client.post("/predict/batch", json={"rows": [GOOD] * n}).status_code == 422


def test_batch_at_max_size_works(client):
    r = client.post("/predict/batch", json={"rows": [GOOD] * MAX_BATCH})
    assert r.status_code == 200 and r.json()["n_rows"] == MAX_BATCH


# ------------------------------------------------------------ published limits = enforced limits

@pytest.mark.parametrize("feature", FEATURES)
def test_accepted_range_matches_what_predict_accepts(client, feature):
    """/models publishes each input's accepted range; /predict must enforce exactly that."""
    r = client.get("/models").json()["accepted_range"][feature]
    status = lambda v: client.post("/predict", json={**GOOD, feature: v}).status_code
    eps = 1e-9
    assert status(r["min"]) == (422 if r["min_exclusive"] else 200)
    assert status(r["min"] - eps) == 422 and status(r["min"] + eps) == 200
    assert status(r["max"]) == (422 if r["max_exclusive"] else 200)
    assert status(r["max"] + eps) == 422 and status(r["max"] - eps) == 200
