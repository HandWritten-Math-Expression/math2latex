"""
FastAPI application for Math2LaTeX.

Provides:
- GET  /api/health              Health check, mock status, and active checkpoint info
- GET  /api/v1/examples         Curated recorded stroke examples for one-click testing
- POST /api/v1/predict/strokes  Synchronous prediction endpoint (run in threadpool)
"""

import os
import sys
import logging
from typing import List, Dict, Any

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.schemas import (
    PredictStrokesRequest,
    PredictResponse,
    HealthResponse,
    SolveRequest,
    SolveResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    InsightsResponse,
    # PracticeGenerateRequest,
    # PracticeGenerateResponse,
    # PracticeCheckRequest,
    # PracticeCheckResponse,
)
from backend.service import get_service, InferenceService
from backend.examples import EXAMPLES
from backend.solver import solve_latex, extract_variables
from backend.insights import compute_function_insights
# from backend.practice import generate_similar_problem, check_practice_answer

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Math2LaTeX API",
    description="Converts handwritten mathematical strokes to LaTeX markup.",
    version="1.0.0",
)

# CORS Middleware: W3C compliant configuration
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "").strip()
if allowed_origins_env:
    origins = [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
    allow_credentials = True
else:
    origins = ["*"]
    allow_credentials = False  # Wildcard cannot be used with credentials per W3C CORS spec

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_landing():
    """Serves the product landing page from FastAPI root URL."""
    landing_path = os.path.join(REPO_ROOT, "frontend", "landing.html")
    if os.path.exists(landing_path):
        return FileResponse(landing_path)
    index_path = os.path.join(REPO_ROOT, "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Math2LaTeX API is running. Check /docs or /api/health"}


@app.get("/app", include_in_schema=False)
def serve_workspace():
    """Serves the interactive Math2LaTeX drawing and CAS workspace."""
    index_path = os.path.join(REPO_ROOT, "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Workspace not found. Check /docs or /api/health"}


def _logo_file_response() -> FileResponse:
    """Returns the shared brand logo PNG response or raises 404 if missing."""
    logo_path = os.path.join(REPO_ROOT, "frontend", "assets", "logo.png")
    if os.path.exists(logo_path):
        return FileResponse(logo_path, media_type="image/png")
    raise HTTPException(status_code=404, detail="Logo not found")


@app.get("/assets/logo.png", include_in_schema=False)
def serve_logo():
    """Serves the Math2LaTeX brand logo image."""
    return _logo_file_response()


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    """Serves the Math2LaTeX brand logo as the browser favicon."""
    return _logo_file_response()


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Returns system status, active mode ('model' vs 'mock'), and checkpoint path."""
    service = get_service()
    return HealthResponse(
        status="ok",
        mode="mock" if service.is_mock else "model",
        checkpoint=service.checkpoint_path if not service.is_mock else None,
        device=str(service.device),
    )


@app.get("/api/v1/examples", response_model=List[Dict[str, Any]])
def get_examples() -> List[Dict[str, Any]]:
    """Returns curated recorded stroke examples for UI demonstration."""
    return EXAMPLES


@app.post(
    "/api/v1/predict/strokes",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
)
def predict_strokes(payload: PredictStrokesRequest) -> PredictResponse:
    """Predicts LaTeX markup from raw canvas stroke coordinates.

    Note: Defined as a synchronous 'def' so FastAPI executes it in the
    worker threadpool, preventing PyTorch CPU computation from blocking the event loop.
    """
    service = get_service()

    try:
        latex_result, is_mock = service.predict_strokes(
            raw_strokes=payload.strokes,
            beam_size=payload.beam_size,
        )
        return PredictResponse(latex=latex_result, mock=is_mock)
    except Exception as e:
        logger.error(f"Inference error during predict_strokes: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {str(e)}",
        )


@app.post(
    "/api/v1/solve",
    response_model=SolveResponse,
    status_code=status.HTTP_200_OK,
)
def solve_expression(payload: SolveRequest) -> SolveResponse:
    """Solves / simplifies a LaTeX expression using SymPy CAS.

    Body: {
        "latex": "2x+3y=12",
        "target_var": "y",           // optional — solve for this variable
        "action": "auto"             // optional — "auto"|"solve"|"simplify"|"factor"|"diff"|"integrate"
    }
    Returns: { "type", "label", "result", "numeric", "variables", "error" }
    """
    latex = payload.latex.strip()
    if not latex:
        raise HTTPException(status_code=400, detail="latex field cannot be empty")
    target_var = payload.target_var
    action = payload.action or "auto"
    try:
        raw_res = solve_latex(
            latex,
            target_var=target_var,
            action=action,
            limit_to=payload.limit_to,
            lower_bound=payload.lower_bound,
            upper_bound=payload.upper_bound,
        )
        return SolveResponse(**raw_res)
    except Exception as exc:
        logger.error("Solver error: %s", exc, exc_info=True)
        return SolveResponse(
            type="error",
            label="Error",
            result="",
            numeric=None,
            variables=[],
            error=str(exc),
        )


@app.post(
    "/api/v1/analyze",
    response_model=AnalyzeResponse,
    status_code=status.HTTP_200_OK,
)
def analyze_expression(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Analyzes a LaTeX expression — returns free variables and graphability.

    Body: { "latex": "x^{2}+y^{2}=25" }
    Returns: { "variables": ["x","y"], "graphable": true, "has_equals": true }
    """
    latex = payload.latex.strip()
    if not latex:
        return AnalyzeResponse(variables=[], graphable=False, has_equals=False)
    try:
        raw_res = extract_variables(latex)
        return AnalyzeResponse(**raw_res)
    except Exception as exc:
        logger.error("Analyze error: %s", exc, exc_info=True)
        return AnalyzeResponse(variables=[], graphable=False, has_equals=False)


@app.post(
    "/api/v1/insights",
    response_model=InsightsResponse,
    status_code=status.HTTP_200_OK,
)
def get_function_insights(payload: AnalyzeRequest) -> InsightsResponse:
    """Computes roots, y-intercept, extrema, and symmetry for a 1-var function."""
    try:
        res = compute_function_insights(payload.latex)
        return InsightsResponse(**res)
    except Exception as exc:
        logger.error("Insights error: %s", exc, exc_info=True)
        return InsightsResponse(supported=False)


# [Disabled: Practice Similar endpoints]
# @app.post(
#     "/api/v1/practice/generate",
#     response_model=PracticeGenerateResponse,
#     status_code=status.HTTP_200_OK,
# )
# def practice_generate(payload: PracticeGenerateRequest) -> PracticeGenerateResponse:
#     """Generates a randomized practice problem similar to the given expression."""
#     try:
#         res = generate_similar_problem(
#             latex=payload.latex,
#             action=payload.action or "auto",
#             target_var=payload.target_var,
#         )
#         return PracticeGenerateResponse(**res)
#     except Exception as exc:
#         logger.error("Practice generate error: %s", exc, exc_info=True)
#         raise HTTPException(status_code=500, detail=str(exc))
#
#
# @app.post(
#     "/api/v1/practice/check",
#     response_model=PracticeCheckResponse,
#     status_code=status.HTTP_200_OK,
# )
# def practice_check(payload: PracticeCheckRequest) -> PracticeCheckResponse:
#     """Symbolically checks a student's practice answer using SymPy."""
#     try:
#         res = check_practice_answer(
#             problem_latex=payload.problem_latex,
#             student_latex=payload.student_latex,
#             action=payload.action or "auto",
#             target_var=payload.target_var,
#         )
#         return PracticeCheckResponse(**res)
#     except Exception as exc:
#         logger.error("Practice check error: %s", exc, exc_info=True)
#         return PracticeCheckResponse(correct=False, feedback=f"Could not grade: {exc}", expected_latex="")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port, reload=True)