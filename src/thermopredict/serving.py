"""Load the saved models from artifacts/ and predict PE (MW) from raw inputs.

Deliberately independent of scripts/: it re-implements only what prediction
needs (a linear formula, an XGBoost booster, a tanh network forward pass), so
the API does not depend on research code. scripts/train_final_models.py checks
that these predictions match the research code exactly (prediction S1).

Every model takes a raw input array of shape (n, 4) in the order AT, V, AP, RH
and returns predictions in MW. Any scaling a model needs is stored with it.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from . import FEATURES


@dataclass
class LinearModel:
    intercept: float
    weights: np.ndarray            # one per feature, MW per unit of input

    def predict(self, X):
        return self.intercept + np.asarray(X, dtype=float) @ self.weights


@dataclass
class XGBoostModel:
    booster: xgb.Booster

    def predict(self, X):
        return self.booster.predict(xgb.DMatrix(np.asarray(X, dtype=float))).astype(float)


@dataclass
class NetworkEnsemble:
    """Average of several tanh networks sharing one set of scaling statistics."""
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    networks: list                 # each: list of (W, b) per layer

    @staticmethod
    def _forward(layers, Z):
        A = Z
        for i, (W, b) in enumerate(layers):
            A = A @ W + b
            if i < len(layers) - 1:
                A = np.tanh(A)
        return A.ravel()

    def predict_each(self, X):
        Z = (np.asarray(X, dtype=float) - self.x_mean) / self.x_std
        return np.array([self._forward(net, Z) * self.y_std + self.y_mean for net in self.networks])

    def predict(self, X):
        return self.predict_each(X).mean(axis=0)


# ------------------------------------------------------------ save / load

def save_linear(model, path):
    Path(path).write_text(json.dumps(
        {"intercept": float(model.intercept), "weights": dict(zip(FEATURES, map(float, model.weights)))},
        indent=2))


def load_linear(path):
    d = json.loads(Path(path).read_text())
    return LinearModel(d["intercept"], np.array([d["weights"][f] for f in FEATURES]))


def save_network_ensemble(model, path):
    arrays = {"x_mean": model.x_mean, "x_std": model.x_std,
              "y_mean": np.array(model.y_mean), "y_std": np.array(model.y_std)}
    for k, net in enumerate(model.networks):
        for i, (W, b) in enumerate(net):
            arrays[f"net{k}_W{i}"] = W
            arrays[f"net{k}_b{i}"] = b
    np.savez(path, **arrays)


def load_network_ensemble(path):
    d = np.load(path)
    n_nets = 1 + max(int(k[3:].split("_")[0]) for k in d.files if k.startswith("net"))
    n_layers = 1 + max(int(k.split("_W")[1]) for k in d.files if "_W" in k)
    nets = [[(d[f"net{k}_W{i}"], d[f"net{k}_b{i}"]) for i in range(n_layers)] for k in range(n_nets)]
    return NetworkEnsemble(d["x_mean"], d["x_std"], float(d["y_mean"]), float(d["y_std"]), nets)


def load_xgboost(path):
    booster = xgb.Booster()
    booster.load_model(str(path))
    return XGBoostModel(booster)


def load_all(artifact_dir):
    """Return ({name: model}, metadata) from a directory written by train_final_models.py."""
    artifact_dir = Path(artifact_dir)
    meta = json.loads((artifact_dir / "metadata.json").read_text())
    models = {
        "linear": load_linear(artifact_dir / "linear.json"),
        "xgboost": load_xgboost(artifact_dir / "xgboost.json"),
        "network_ensemble": load_network_ensemble(artifact_dir / "network_ensemble.npz"),
    }
    return models, meta
