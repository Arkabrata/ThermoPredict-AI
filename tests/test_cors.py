"""CORS: browsers may read API responses only from the dashboard's origin (prediction T1).

CORS is enforced by the browser, not the server: a disallowed origin still gets
its GET answered, just without the Access-Control-Allow-Origin header, so the
browser refuses to hand the response to the page. A JSON POST needs a preflight
(OPTIONS) first; for a disallowed origin that fails, so the POST is never sent.
"""

import json
import os
import subprocess
import sys

import pytest

from conftest import PROJECT_ROOT

ALLOWED = ["http://localhost:5173", "http://127.0.0.1:5173"]
OTHERS = ["http://localhost:5174", "https://evil.example", "null"]


def preflight(client, origin):
    return client.options("/predict", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "content-type"})


@pytest.mark.parametrize("origin", ALLOWED)
def test_dashboard_origin_may_read(client, origin):
    r = client.get("/health", headers={"Origin": origin})
    assert r.headers["access-control-allow-origin"] == origin        # echoed, never "*"


@pytest.mark.parametrize("origin", ALLOWED)
def test_dashboard_preflight_allows_json_post(client, origin):
    r = preflight(client, origin)
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == origin
    assert "POST" in r.headers["access-control-allow-methods"]
    assert "content-type" in r.headers["access-control-allow-headers"].lower()


@pytest.mark.parametrize("origin", OTHERS)
def test_other_origins_get_no_cors_header(client, origin):
    r = client.get("/health", headers={"Origin": origin})
    assert r.status_code == 200                                       # answered ...
    assert "access-control-allow-origin" not in r.headers            # ... but not readable by the page


@pytest.mark.parametrize("origin", OTHERS)
def test_other_origins_fail_preflight(client, origin):
    r = preflight(client, origin)
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_no_origin_header_means_no_cors_headers(client):
    """Non-browser clients (Python, curl) send no Origin and are unaffected."""
    r = client.get("/health")
    assert r.status_code == 200 and "access-control-allow-origin" not in r.headers


def test_origins_configurable_by_environment():
    env = {**os.environ, "THERMOPREDICT_CORS_ORIGINS": " https://dash.example ,http://localhost:3000,"}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c",
                          "import json, thermopredict.api as a; print(json.dumps(a.CORS_ORIGINS))"],
                         cwd=PROJECT_ROOT, env={**env, "PYTHONPATH": str(PROJECT_ROOT / "src")},
                         capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == ["https://dash.example", "http://localhost:3000"]
