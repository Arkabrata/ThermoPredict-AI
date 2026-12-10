"""Step 5.4 — Batch predictions and speed (predictions S3 and S4).

Starts the real API (uvicorn, one worker, a free localhost port) in a separate
process and sends it HTTP requests from this process, so timings are end to end:
client JSON encoding, HTTP over localhost, validation, the model, the response.

  1. /predict/batch on all 1,435 validation rows: agrees with the serving code,
     reproduces the logged validation scores, and rejects bad batches with a 422.
  2. Prediction S3: one-row /predict latency (100 requests per model, after warm-up).
  3. Prediction S4: a batch of all 1,435 validation rows (10 requests per model).
  For 2 and 3, the time spent in the model alone (in-process) is shown alongside.

Validation rows only; the test set is not touched. Timings depend on the machine.

Run from anywhere (under a minute):
    python scripts/api_performance.py
"""

import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from thermopredict import FEATURES as _FEATURES, serving  # noqa: E402

FEATURES = list(_FEATURES)
MODELS = ["linear", "xgboost", "network_ensemble"]
N_SINGLE, N_BATCH, WARMUP = 100, 10, 10


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port):
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "thermopredict.api:app",
                             "--app-dir", str(PROJECT_ROOT / "src"), "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 60:
        if proc.poll() is not None:
            raise RuntimeError("server exited:\n" + proc.stdout.read())
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                return proc, time.perf_counter() - t0
        except httpx.TransportError:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError("server did not start within 60 s")


def ms(times):
    t = np.array(times) * 1000
    return np.median(t), np.percentile(t, 95), t.max()


def main():
    val = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "val.csv")
    X_va, y_va = val[FEATURES].to_numpy(), val["PE"].to_numpy()
    rows = [dict(zip(FEATURES, map(float, x))) for x in X_va]
    models, meta = serving.load_all(PROJECT_ROOT / "artifacts")

    print("Step 5.4 — Batch predictions and speed (S3, S4)")
    print("=" * 78)
    print(f"Machine: {platform.platform()}, {platform.machine()}, {os.cpu_count()} CPUs; "
          f"Python {platform.python_version()}")
    port = free_port()
    proc, startup = start_server(port)
    print(f"uvicorn (1 worker) on 127.0.0.1:{port}, ready in {startup:.1f} s")
    print()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            # ------------------------------------------------- 1. batch correctness
            print(f"1. POST /predict/batch with all {len(rows)} validation rows")
            print(f"   {'model':18s}{'max |API − direct|':>19s}{'val RMSE':>10s}{'logged':>9s}"
                  f"{'flagged rows':>14s}{'batch vs one-by-one':>21s}")
            for name in MODELS:
                r = client.post("/predict/batch", json={"rows": rows, "model": name})
                assert r.status_code == 200, r.text[:300]
                body = r.json()
                p = np.array([q["PE_MW"] for q in body["predictions"]])
                direct = models[name].predict(X_va)
                one_by_one = np.array([models[name].predict(x[None, :])[0] for x in X_va])
                rmse = np.sqrt(np.mean((y_va - p) ** 2))
                print(f"   {name:18s}{np.max(np.abs(p - direct)):19.1e}{rmse:10.4f}"
                      f"{meta['models'][name]['validation']['rmse']:9.4f}{body['n_out_of_range']:14d}"
                      f"{np.max(np.abs(direct - one_by_one)):21.1e}")
            bad = [("row 5 has RH = 120", {"rows": rows[:5] + [{**rows[5], "RH": 120.0}] + rows[6:10]}),
                   ("empty list", {"rows": []}),
                   ("10,001 rows", {"rows": rows * 6 + rows[:10_001 - 6 * len(rows)]}),
                   ("'rows' missing", {"model": "linear"})]
            for label, payload in bad:
                r = client.post("/predict/batch", json=payload)
                d = r.json()["detail"][0]
                print(f"   bad batch, {label:20s}-> {r.status_code}  "
                      f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}")
            print()

            # ------------------------------------------------- 2. S3: one-row latency
            print(f"2. Prediction S3: one-row POST /predict, {N_SINGLE} requests per model "
                  f"(after {WARMUP} warm-up), milliseconds")
            print(f"   {'model':18s}{'median':>8s}{'p95':>8s}{'max':>8s}{'model only (median)':>22s}")
            single = {}
            for name in MODELS:
                body = {**rows[0], "model": name}
                for _ in range(WARMUP):
                    client.post("/predict", json=body)
                times = []
                for i in range(N_SINGLE):
                    b = {**rows[i], "model": name}
                    t0 = time.perf_counter()
                    r = client.post("/predict", json=b)
                    times.append(time.perf_counter() - t0)
                    assert r.status_code == 200
                inner = []
                for i in range(N_SINGLE):
                    t0 = time.perf_counter()
                    models[name].predict(X_va[i:i + 1])
                    inner.append(time.perf_counter() - t0)
                single[name] = ms(times)
                print(f"   {name:18s}" + "".join(f"{v:8.2f}" for v in single[name])
                      + f"{ms(inner)[0]:22.3f}")
            print()

            # ------------------------------------------------- 3. S4: a batch of 1,435 rows
            print(f"3. Prediction S4: POST /predict/batch with {len(rows)} rows, {N_BATCH} requests "
                  f"per model (after 1 warm-up), milliseconds")
            print(f"   {'model':18s}{'median':>8s}{'max':>8s}{'per row':>9s}{'model only (median)':>22s}")
            for name in MODELS:
                payload = {"rows": rows, "model": name}
                client.post("/predict/batch", json=payload)
                times = []
                for _ in range(N_BATCH):
                    t0 = time.perf_counter()
                    r = client.post("/predict/batch", json=payload)
                    times.append(time.perf_counter() - t0)
                    assert r.status_code == 200
                inner = []
                for _ in range(N_BATCH):
                    t0 = time.perf_counter()
                    models[name].predict(X_va)
                    inner.append(time.perf_counter() - t0)
                med, _, mx = ms(times)
                print(f"   {name:18s}{med:8.1f}{mx:8.1f}{med / len(rows):9.3f}{ms(inner)[0]:22.2f}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
