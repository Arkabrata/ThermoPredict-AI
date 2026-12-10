"""The saved models, loaded by the serving code (prediction S1 and the metadata)."""

import json

import numpy as np
import pytest

from conftest import ARTIFACTS, MODELS
from thermopredict import FEATURES, serving


@pytest.fixture(scope="module")
def loaded():
    return serving.load_all(ARTIFACTS)


def test_all_models_load(loaded):
    models, meta = loaded
    assert list(models) == MODELS
    assert set(meta["models"]) == set(MODELS)
    assert meta["features"] == list(FEATURES)


@pytest.mark.parametrize("name", MODELS)
def test_validation_scores_reproduce(loaded, val, name):
    """The reloaded model reproduces the validation RMSE recorded when it was trained."""
    models, meta = loaded
    X, y = val
    rmse = np.sqrt(np.mean((y - models[name].predict(X)) ** 2))
    assert rmse == pytest.approx(meta["models"][name]["validation"]["rmse"], abs=5e-5)


@pytest.mark.parametrize("name", MODELS)
def test_predictions_are_finite_and_plausible(loaded, val, name):
    models, meta = loaded
    p = models[name].predict(val[0])
    assert p.shape == (len(val[0]),) and np.all(np.isfinite(p))
    lo, hi = meta["training_range"]["PE"]["min"], meta["training_range"]["PE"]["max"]
    assert np.all((p > lo - 30) & (p < hi + 30))     # in-range inputs → near-range outputs


def test_network_ensemble_is_mean_of_members(loaded, val):
    ens = loaded[0]["network_ensemble"]
    each = ens.predict_each(val[0][:50])
    assert each.shape == (5, 50)
    np.testing.assert_array_equal(ens.predict(val[0][:50]), each.mean(axis=0))


def test_linear_round_trip(tmp_path, loaded):
    lin = loaded[0]["linear"]
    serving.save_linear(lin, tmp_path / "lin.json")
    again = serving.load_linear(tmp_path / "lin.json")
    assert again.intercept == lin.intercept
    np.testing.assert_array_equal(again.weights, lin.weights)


def test_network_round_trip(tmp_path, loaded, val):
    ens = loaded[0]["network_ensemble"]
    serving.save_network_ensemble(ens, tmp_path / "net.npz")
    again = serving.load_network_ensemble(tmp_path / "net.npz")
    np.testing.assert_array_equal(again.predict(val[0]), ens.predict(val[0]))


def test_metadata_is_valid_json_with_provenance():
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    for key in ("created_utc", "git_commit", "training_data", "training_range", "libraries"):
        assert key in meta
    assert meta["training_data"]["rows"] == 6698
