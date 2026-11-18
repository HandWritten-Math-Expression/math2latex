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

from backend.schemas import PredictStrokesRequest, PredictResponse, HealthResponse
from backend.service import get_service, InferenceService
from backend.examples import EXAMPLES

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

# CORS Middleware: allow all origins in local dev (including file:// origin "null", localhost, 127.0.0.1)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serves the frontend directly from FastAPI root URL."""
    index_path = os.path.join(REPO_ROOT, "frontend", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Math2LaTeX API is running. Check /docs or /api/health"}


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


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.app:app", host="0.0.0.0", port=port, reload=True)