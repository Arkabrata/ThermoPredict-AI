"""Step 5.2 — Send real requests to the FastAPI app and check prediction S5.

Uses FastAPI's TestClient, which runs the app in-process (start-up included) and
sends genuine HTTP requests to it, so no server needs to be running. Server
errors are returned as status codes rather than raised, so a crash shows up
as a 500 in the table instead of stopping the script.

  1. /health and /models answer.
  2. Valid requests: /predict agrees with the serving code called directly,
     for three validation rows and every model.
  3. Prediction S5: invalid requests get a 422 validation error, never a 500.

Validation rows only; the test set is not touched.

Run from anywhere:
    python scripts/check_api.py
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from fastapi.testclient import TestClient  # noqa: E402

from thermopredict import FEATURES  # noqa: E402
from thermopredict.api import app  # noqa: E402

MODELS = ["linear", "xgboost", "network_ensemble"]
GOOD = {"AT": 14.96, "V": 41.76, "AP": 1024.07, "RH": 73.17}


def short_error(r):
    """First validation message from a 422, or the start of the body."""
    try:
        detail = r.json()["detail"]
        if isinstance(detail, list):
            d = detail[0]
            return f"{'.'.join(map(str, d['loc'][1:])) or 'body'}: {d['msg']}"
        return str(detail)[:60]
    except Exception:
        return r.text[:60]


def main():
    val = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "val.csv")
    print("Step 5.2 — The FastAPI app")
    print("=" * 78)

    with TestClient(app, raise_server_exceptions=False) as client:
        from thermopredict.api import STATE   # filled by start-up
        # ---------------------------------------------- 1. health and models
        r = client.get("/health")
        print(f"1. GET /health -> {r.status_code} {r.json()}")
        r = client.get("/models")
        m = r.json()
        print(f"   GET /models -> {r.status_code}; models "
              + ", ".join(f"{k} (CV {v['cv_rmse']}, val {v['validation']['rmse']})"
                          for k, v in m["models"].items()))
        print()

        # ---------------------------------------------- 2. valid requests
        print("2. Valid requests: API vs serving code called directly (3 validation rows)")
        print(f"   {'row':>5s}  {'actual PE':>9s}  " + "  ".join(f"{n:>17s}" for n in MODELS))
        worst = 0.0
        for i in (0, 1, 2):
            row = val.iloc[i]
            body = {f: float(row[f]) for f in FEATURES}
            cells = []
            for name in MODELS:
                r = client.post("/predict", json={**body, "model": name})
                assert r.status_code == 200, (r.status_code, r.text)
                direct = STATE["models"][name].predict(np.array([[body[f] for f in FEATURES]]))[0]
                worst = max(worst, abs(r.json()["PE_MW"] - direct))
                cells.append(f"{r.json()['PE_MW']:17.3f}")
            print(f"   {i:5d}  {row['PE']:9.2f}  " + "  ".join(cells))
        r = client.post("/predict", json=GOOD)
        print(f"   no 'model' field -> {r.json()['model']} (the default)")
        print(f"   max |API − direct| over all rows and models: {worst:.1e} MW")
        print()

        # ---------------------------------------------- 3. invalid requests (S5)
        cases = [
            ("missing RH", {k: v for k, v in GOOD.items() if k != "RH"}),
            ("empty object {}", {}),
            ("JSON list instead of object", [GOOD]),
            ("AT is null", {**GOOD, "AT": None}),
            ("AT is the string \"14.96\"", {**GOOD, "AT": "14.96"}),
            ("AT is the string \"hot\"", {**GOOD, "AT": "hot"}),
            ("AT is true", {**GOOD, "AT": True}),
            ("RH = −1", {**GOOD, "RH": -1}),
            ("RH = 100.3", {**GOOD, "RH": 100.3}),
            ("V = 0", {**GOOD, "V": 0}),
            ("AP = −5", {**GOOD, "AP": -5}),
            ("misspelt field 'Rh'", {**GOOD, "Rh": 70}),
            ("unknown model 'svr'", {**GOOD, "model": "svr"}),
        ]
        raw = [
            ("no body at all", None),
            ("body is not JSON", "hello"),
            ("AT is NaN", json.dumps({**GOOD, "AT": float("nan")})),
            ("AT is 1e400 (overflows to inf)", json.dumps(GOOD).replace("14.96", "1e400")),
        ]
        extreme = [(f"AT = 1e308, {n}", {**GOOD, "AT": 1e308, "model": n}) for n in MODELS]
        extreme += [("AT = 60.01 (just past the limit)", {**GOOD, "AT": 60.01}),
                    ("AP = 1200", {**GOOD, "AP": 1200})]
        # every model at the corners of the physical limits: must give a finite number
        corners = [{"AT": -90.0, "V": 200.0, "AP": 500.0, "RH": 0.0},
                   {"AT": 60.0, "V": 0.01, "AP": 1100.0, "RH": 100.2}]
        boundary = [(f"limits corner {j + 1}, {n}", {**c, "model": n})
                    for j, c in enumerate(corners) for n in MODELS]

        print("3. Prediction S5: invalid and edge-case requests")
        print(f"   {'request':38s}{'status':>7s}  response")
        results = []
        for label, body in cases + extreme + boundary:
            r = client.post("/predict", json=body)
            results.append((label, r))
        for label, content in raw:
            r = client.post("/predict", content=content,
                            headers={"Content-Type": "application/json"} if content else {})
            results.append((label, r))
        for label, r in results:
            if r.status_code == 200:
                pe = r.json()["PE_MW"]
                msg = f"PE {pe:.3f} MW" if isinstance(pe, float) else f"PE_MW = {json.dumps(pe)}"
            else:
                msg = short_error(r)
            print(f"   {label:38s}{r.status_code:7d}  {msg}")
        n500 = sum(r.status_code >= 500 for _, r in results)
        print(f"\n   server errors (5xx): {n500} of {len(results)} requests")


if __name__ == "__main__":
    main()
