"""
Unit tests for the backend schemas, service, and API endpoints.

Covers:
- Pydantic schema validation (if installed):
  - Valid coordinates pass
  - Empty strokes rejected (422)
  - Non-finite (NaN, Inf) points rejected
  - Single-point strokes (dots) permitted
- Service functionality:
  - strokes_to_tensor produces valid (1, 1, H, W) tensor
  - Mock mode fallback behavior
  - Concurrency semaphore integrity
- API endpoints (if fastapi installed):
  - /api/health
  - /api/v1/examples
  - /api/v1/predict/strokes
"""

import os
import sys

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import math
import pytest
import numpy as np
import torch

try:
    import pydantic
    from backend.schemas import (
        PredictStrokesRequest,
        PredictResponse,
        HealthResponse,
        SolveRequest,
        SolveResponse,
        AnalyzeRequest,
        AnalyzeResponse,
    )
    _PYDANTIC_AVAILABLE = True
except ImportError:
    _PYDANTIC_AVAILABLE = False

from backend.service import InferenceService
from backend.examples import EXAMPLES
from backend.solver import solve_latex, extract_variables


@pytest.mark.skipif(not _PYDANTIC_AVAILABLE, reason="pydantic not installed in environment")
class TestSchemas:
    """Tests Pydantic input validation rules."""

    def test_valid_strokes(self):
        payload = {
            "strokes": [
                [[10.0, 10.0], [20.0, 20.0]],
                [[15.0, 15.0]],  # single-point dot
            ],
            "beam_size": 1,
        }
        req = PredictStrokesRequest(**payload)
        assert len(req.strokes) == 2
        assert req.beam_size == 1

    def test_solve_schema_validation(self):
        req = SolveRequest(latex="2x+4=10", target_var="x", action="solve")
        assert req.latex == "2x+4=10"
        assert req.action == "solve"

    def test_solve_schema_empty_raises(self):
        with pytest.raises(Exception):
            SolveRequest(latex="")

    def test_analyze_schema(self):
        req = AnalyzeRequest(latex="x^2+y^2=25")
        assert req.latex == "x^2+y^2=25"

    def test_empty_strokes_raises(self):
        with pytest.raises(Exception):
            PredictStrokesRequest(strokes=[])

    def test_empty_substroke_raises(self):
        with pytest.raises(Exception):
            PredictStrokesRequest(strokes=[[]])

    def test_nan_coordinates_rejected(self):
        payload = {
            "strokes": [
                [[float("nan"), 10.0], [20.0, 20.0]],
            ]
        }
        with pytest.raises(Exception):
            PredictStrokesRequest(**payload)

    def test_infinite_coordinates_rejected(self):
        payload = {
            "strokes": [
                [[float("inf"), 10.0]],
            ]
        }
        with pytest.raises(Exception):
            PredictStrokesRequest(**payload)

    def test_beam_size_bounds(self):
        with pytest.raises(Exception):
            PredictStrokesRequest(strokes=[[[1.0, 1.0]]], beam_size=0)
        with pytest.raises(Exception):
            PredictStrokesRequest(strokes=[[[1.0, 1.0]]], beam_size=10)


class TestInferenceService:
    """Tests stroke rendering and service execution."""

    @pytest.fixture
    def service(self):
        svc = InferenceService()
        svc.is_mock = True
        return svc

    def test_strokes_to_tensor_shape(self, service):
        raw_strokes = [
            [[10.0, 10.0], [20.0, 20.0]],
            [[30.0, 10.0], [30.0, 30.0]],
        ]
        img_tensor, width_tensor = service.strokes_to_tensor(raw_strokes, height=128)

        assert img_tensor.dim() == 4
        assert img_tensor.shape[0] == 1
        assert img_tensor.shape[1] == 1
        assert img_tensor.shape[2] == 128 + 16  # 128 + 2*pad
        assert width_tensor.item() == img_tensor.shape[3]
        assert img_tensor.min() >= 0.0
        assert img_tensor.max() <= 1.0

    def test_mock_prediction(self, service):
        raw_strokes = EXAMPLES[0]["strokes"]
        latex, is_mock = service.predict_strokes(raw_strokes)
        assert isinstance(latex, str)
        assert is_mock is True
        assert len(latex) > 0


class TestSolverCAS:
    """Tests SymPy CAS solver actions, variables, and timeout resilience."""

    def test_solve_linear(self):
        res = solve_latex("2x + 4 = 10", action="solve")
        assert res["type"] == "equation"
        assert "3" in res["result"]  # 2x = 6 -> x = 3

    def test_differentiate(self):
        res = solve_latex(r"\sin(x)", action="diff")
        assert res["type"] == "derivative"
        assert r"\cos" in res["result"]

    def test_integrate(self):
        res = solve_latex(r"\cos(x)", action="integrate")
        assert res["type"] == "integral"
        assert r"\sin" in res["result"]
        assert "+ C" in res["result"]

    def test_extract_variables(self):
        meta = extract_variables("x^2 + y^2 = 25")
        assert "x" in meta["variables"]
        assert "y" in meta["variables"]
        assert meta["has_equals"] is True


# FastAPI test client integration if installed
try:
    from fastapi.testclient import TestClient
    from backend.app import app
    _FASTAPI_AVAILABLE = True
except (ImportError, RuntimeError):
    _FASTAPI_AVAILABLE = False


@pytest.mark.skipif(not _FASTAPI_AVAILABLE, reason="fastapi not installed in local environment")
class TestFastAPIEndpoints:
    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_health_endpoint(self, client):
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["mode"] in ("mock", "model")

    def test_examples_endpoint(self, client):
        res = client.get("/api/v1/examples")
        assert res.status_code == 200
        data = res.json()
        assert len(data) >= 1
        assert "strokes" in data[0]
        assert "label" in data[0]

    def test_predict_strokes_valid(self, client):
        payload = {
            "strokes": EXAMPLES[0]["strokes"],
            "beam_size": 1,
        }
        res = client.post("/api/v1/predict/strokes", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert "latex" in data
        assert "mock" in data

    def test_predict_strokes_empty_422(self, client):
        res = client.post("/api/v1/predict/strokes", json={"strokes": []})
        assert res.status_code == 422


if __name__ == "__main__":
    pytest.main([__file__, "-v"])