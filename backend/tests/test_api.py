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
from backend.insights import compute_function_insights
from backend.practice import generate_similar_problem, check_practice_answer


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
        assert len(res["steps"]) >= 3
        assert any("Isolate" in s["title"] for s in res["steps"])

    def test_solve_quadratic_steps(self):
        res = solve_latex("x^2 - 5x + 6 = 0", action="solve")
        assert res["type"] == "equation"
        assert "2" in res["result"] and "3" in res["result"]
        assert any("Discriminant" in s["title"] for s in res["steps"])

    def test_differentiate(self):
        res = solve_latex(r"\sin(x)", action="diff")
        assert res["type"] == "derivative"
        assert r"\cos" in res["result"]
        assert len(res["steps"]) >= 2

    def test_differentiate_chain_and_product(self):
        res_chain = solve_latex(r"\sin(x^2)", action="diff")
        assert any("Chain Rule" in s["title"] for s in res_chain["steps"])

        res_prod = solve_latex(r"x \cos(x)", action="diff")
        assert any("Product Rule" in s["title"] for s in res_prod["steps"])

    def test_differentiate_explicit_ddx_forms(self):
        # Bare product after d/dx (must not strip closing paren of \sin(x))
        for action in ("auto", "diff"):
            res = solve_latex(r"\frac{d}{dx} x \sin(x)", action=action)
            assert res["error"] is None
            assert res["type"] == "derivative"
            assert res["label"] == "d/dx"
            assert r"\cos" in res["result"] and r"\sin" in res["result"]

            # \left(...\right) wrapper
            res_left = solve_latex(r"\frac{d}{dx}\left(x \sin(x)\right)", action=action)
            assert res_left["error"] is None
            assert res_left["type"] == "derivative"
            assert r"\cos" in res_left["result"] and r"\sin" in res_left["result"]

            # Handwritten OCR output where 'x' after d/dx was recognized as \times
            res_times = solve_latex(r"\frac{d}{d x}\times \sin ( x )", action=action)
            assert res_times["error"] is None
            assert res_times["type"] == "derivative"
            assert r"\cos" in res_times["result"]

        # Product of two parenthesized groups must keep both groups intact
        res_groups = solve_latex(r"\frac{d}{dx} (x + 1)(x - 1)", action="auto")
        assert res_groups["error"] is None
        assert "2 x" in res_groups["result"] or "2x" in res_groups["result"]

    def test_integrate(self):
        res = solve_latex(r"\cos(x)", action="integrate")
        assert res["type"] == "integral"
        assert r"\sin" in res["result"]
        assert "+ C" in res["result"]
        assert len(res["steps"]) >= 2

    def test_integrate_by_parts_and_u_sub(self):
        res_parts = solve_latex(r"x \sin(x)", action="integrate")
        assert any("Integration by Parts" in s["title"] for s in res_parts["steps"])
        parts_apply = [s for s in res_parts["steps"] if s["title"] == "Apply Parts Formula"]
        assert parts_apply and r"+ \int \cos" in parts_apply[0]["latex"]

        res_usub = solve_latex(r"2 x \cos(x^2)", action="integrate")
        assert any("u-Substitution" in s["title"] for s in res_usub["steps"])

    def test_integrate_fallback(self):
        res = solve_latex(r"e^{-x^2}", action="integrate")
        assert res["type"] == "integral"
        assert len(res["steps"]) >= 1

    def test_factor_and_irreducible(self):
        res_fact = solve_latex(r"x^2 - 4", action="factor")
        assert any("Factored Form" in s["title"] for s in res_fact["steps"])

        res_irred = solve_latex(r"x + 1", action="factor")
        assert any("Irreducible" in s["title"] for s in res_irred["steps"])

    def test_continuity_and_differentiability_steps(self):
        res_cont = solve_latex(r"\frac{1}{x - 2}", action="continuity")
        assert res_cont["type"] == "expression"
        assert any("Denominator Constraint" in s["title"] for s in res_cont["steps"])

        res_diff = solve_latex(r"|x - 1|", action="differentiability")
        assert res_diff["type"] == "derivative"
        assert len(res_diff["steps"]) >= 2

    def test_expand_and_limits(self):
        res_exp = solve_latex("(x + 2)^3", action="expand")
        assert res_exp["type"] == "expression"
        assert "12 x" in res_exp["result"] or "12x" in res_exp["result"]
        assert any("Binomial" in s["title"] for s in res_exp["steps"])

        res_lim = solve_latex(r"\frac{\sin(x)}{x}", action="limit", limit_to="0")
        assert res_lim["result"] == "1"
        assert any("Indeterminate" in s["title"] for s in res_lim["steps"])

        res_lim_inf = solve_latex(r"\frac{1}{x}", action="limit", limit_to="oo")
        assert res_lim_inf["result"] == "0"

        res_auto_lim = solve_latex(r"\lim_{x \to 0} \frac{\sin(x)}{x}")
        assert res_auto_lim["result"] == "1"

    def test_euler_e_constant_handling(self):
        meta = extract_variables(r"x e^{x}")
        assert meta["variables"] == ["x"]

        res_int = solve_latex(r"x e^{x}", action="integrate")
        assert "e" in res_int["result"]
        assert any("Integration by Parts" in s["title"] for s in res_int["steps"])

        # Uppercase E in E = mc^2 must remain a solveable symbol
        res_emc2 = solve_latex(r"E = m c^{2}", target_var="m", action="solve")
        assert "E" in res_emc2["result"]

    def test_definite_integral_and_bounds(self):
        res = solve_latex("x^2", action="integrate", lower_bound="0", upper_bound="3")
        assert res["type"] == "integral"
        assert res["result"] == "9"
        assert res["integral_bounds"] == ["0", "3"]
        assert res["antiderivative_latex"] == r"\frac{x^{3}}{3}"
        assert any("Fundamental Theorem" in s["title"] for s in res["steps"])

        # Explicit y = f(x) equations should integrate f(x), not (y - f(x))
        res_yx = solve_latex("y = 3x^2 + 7", target_var="x", action="integrate", lower_bound="2", upper_bound="3")
        assert res_yx["result"] == "26"
        assert res_yx["antiderivative_latex"] == r"x \left(x^{2} + 7\right)"

    def test_function_insights(self):
        ins = compute_function_insights("x^2 - 4")
        assert ins["supported"] is True
        assert "-2" in ins["roots"] and "2" in ins["roots"]
        assert ins["y_intercept"] == "(0, -4)"
        assert ins["symmetry"] == "Even"
        assert any(p["kind"] == "min" and p["x"] == 0.0 and p["y"] == -4.0 for p in ins["points"])

        implicit = compute_function_insights("x^2 + y^2 = 25")
        assert implicit["supported"] is False

    def test_practice_generate_and_symbolic_check(self):
        prob_eq = generate_similar_problem("2x + 4 = 10", action="solve", target_var="x")
        assert prob_eq["action"] == "solve"
        chk_ok = check_practice_answer(prob_eq["prompt_latex"], prob_eq["answer_latex"], action="solve", target_var="x")
        assert chk_ok["correct"] is True
        chk_bad = check_practice_answer(prob_eq["prompt_latex"], "9999", action="solve", target_var="x")
        assert chk_bad["correct"] is False

        # Integral grading ignores + C differences
        chk_int = check_practice_answer(r"\int 2x \, dx", "x^2 + 42", action="integrate", target_var="x")
        assert chk_int["correct"] is True

        # Factoring requires factored form, not unfactored expanded form
        chk_unfactored = check_practice_answer("x^2 - 9", "x^2 - 9", action="factor")
        assert chk_unfactored["correct"] is False
        chk_factored = check_practice_answer("x^2 - 9", "(x - 3)(x + 3)", action="factor")
        assert chk_factored["correct"] is True

        # Student writing y = <expr> or <expr> = 0 on non-equation problems should not crash
        chk_y_eq = check_practice_answer(r"\frac{d}{dx}\left[x^3\right]", "y = 3x^2", action="diff", target_var="x")
        assert chk_y_eq["correct"] is True
        chk_eq_zero = check_practice_answer("x^2 - 9", "(x - 3)(x + 3) = 0", action="factor")
        assert chk_eq_zero["correct"] is False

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

    def test_landing_and_workspace_routes(self, client):
        home = client.get("/")
        assert home.status_code == 200
        assert "Open the workspace" in home.text
        assert "/assets/logo.png" in home.text
        assert 'href="/app"' in home.text

        workspace = client.get("/app")
        assert workspace.status_code == 200
        assert "mathCanvas" in workspace.text
        assert "/assets/logo.png" in workspace.text

        logo = client.get("/assets/logo.png")
        assert logo.status_code == 200
        assert logo.headers["content-type"].startswith("image/png")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])