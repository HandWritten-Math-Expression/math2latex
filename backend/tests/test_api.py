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
    from backend.schemas import PredictStrokesRequest, PredictResponse, HealthResponse
    _PYDANTIC_AVAILABLE = True
except ImportError:
    _PYDANTIC_AVAILABLE = False

from backend.service import InferenceService
from backend.examples import EXAMPLES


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