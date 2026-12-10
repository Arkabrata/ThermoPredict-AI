"""The committed OpenAPI schema and generated TypeScript types match the API (T4's other half).

The dashboard's types are generated from frontend/openapi.json, which is exported
from the app. If the API changes and nobody re-runs scripts/export_openapi.py, the
dashboard would be type-checked against a stale contract; these tests catch that.
"""

import importlib.util
import json

import pytest

from conftest import PROJECT_ROOT

spec = importlib.util.spec_from_file_location("export_openapi", PROJECT_ROOT / "scripts" / "export_openapi.py")
export_openapi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_openapi)

STALE = "out of date: run  python scripts/export_openapi.py"


@pytest.mark.parametrize("path", list(export_openapi.outputs()), ids=lambda p: p.name)
def test_committed_file_matches_the_app(path):
    assert path.read_text() == export_openapi.outputs()[path], f"{path.name} is {STALE}"


def test_every_endpoint_declares_a_typed_response():
    """No endpoint may return an undeclared shape (`{}` in the schema, `unknown` in TypeScript)."""
    spec = json.loads((PROJECT_ROOT / "frontend" / "openapi.json").read_text())
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            schema = op["responses"]["200"]["content"]["application/json"]["schema"]
            assert "$ref" in schema, f"{method.upper()} {path} has no response model"


def test_generator_rejects_unknown_schema_features():
    with pytest.raises(ValueError):
        export_openapi.ts_type({"type": "string", "pattern": "^[a-z]+$"})
    with pytest.raises(ValueError):
        export_openapi.ts_type({"oneOf": [{"type": "string"}, {"type": "number"}]})


@pytest.mark.parametrize("schema, expected", [
    ({"type": "number"}, "number"),
    ({"type": "integer"}, "number"),
    ({"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}, "(string | number)[]"),
    ({"type": "object", "additionalProperties": {"$ref": "#/components/schemas/Range"}}, "Record<string, Range>"),
    ({"type": "object", "additionalProperties": True}, "Record<string, unknown>"),
    ({"type": "object", "additionalProperties": {"type": "integer"}, "propertyNames": {"enum": ["a", "b"]}},
     'Record<"a" | "b", number>'),
    ({"anyOf": [{"type": "number"}, {"type": "null"}]}, "number | null"),
    ({"const": False}, "false"),
    ({}, "unknown"),
])
def test_generator_translations(schema, expected):
    assert export_openapi.ts_type(schema) == expected
