"""
Pydantic schemas for the Math2LaTeX FastAPI backend.

Enforces strict input validation:
- Non-empty strokes list
- Max strokes (<= 100) and max points per stroke (<= 2000)
- Finite numbers only (rejects NaNs / Infs)
- Single-point strokes (dots) permitted
"""

import math
from typing import List, Optional

try:
    from pydantic import BaseModel, Field, field_validator

    class PredictStrokesRequest(BaseModel):
        """Request payload containing stroke coordinates from drawing canvas."""

        strokes: List[List[List[float]]] = Field(
            ...,
            description="List of strokes. Each stroke is a list of [x, y] coordinate pairs.",
            min_length=1,
            max_length=100,
        )
        beam_size: int = Field(
            default=1,
            ge=1,
            le=5,
            description="Beam size for decoding (1 = fast greedy default, 3-5 = beam search).",
        )

        @field_validator("strokes")
        @classmethod
        def validate_stroke_points(cls, strokes: List[List[List[float]]]) -> List[List[List[float]]]:
            if not strokes:
                raise ValueError("Strokes list must not be empty.")

            for s_idx, stroke in enumerate(strokes):
                if not stroke:
                    raise ValueError(f"Stroke at index {s_idx} is empty.")
                if len(stroke) > 2000:
                    raise ValueError(f"Stroke at index {s_idx} exceeds maximum 2000 points.")

                for p_idx, pt in enumerate(stroke):
                    if len(pt) < 2:
                        raise ValueError(f"Point {p_idx} in stroke {s_idx} must have at least 2 coordinates [x, y].")
                    x, y = pt[0], pt[1]
                    if not (math.isfinite(x) and math.isfinite(y)):
                        raise ValueError(f"Point ({x}, {y}) at index {p_idx} in stroke {s_idx} is not a finite number.")

            return strokes

    class PredictResponse(BaseModel):
        """Response payload containing generated LaTeX."""
        latex: str = Field(..., description="Recognized mathematical expression in LaTeX format.")
        mock: bool = Field(default=False, description="Whether this prediction came from mock mode.")

    class HealthResponse(BaseModel):
        """Health check response."""
        status: str = Field(default="ok")
        mode: str = Field(..., description="'model' if weights loaded, 'mock' if running synthetic fallback.")
        checkpoint: Optional[str] = Field(default=None, description="Path to active checkpoint file.")
        device: str = Field(default="cpu", description="Compute device used for inference.")

    class SolveRequest(BaseModel):
        """Request payload for SymPy solver."""
        latex: str = Field(..., min_length=1, max_length=1000, description="LaTeX math expression to solve or analyze.")
        target_var: Optional[str] = Field(default=None, max_length=20, description="Optional target variable to solve for or differentiate with respect to.")
        action: Optional[str] = Field(
            default="auto",
            description="CAS action to perform: 'auto', 'solve', 'simplify', 'factor', 'diff', 'integrate', 'continuity', 'differentiability'."
        )

    class SolveResponse(BaseModel):
        """Response payload from SymPy solver."""
        type: str = Field(..., description="Result type: 'equation', 'derivative', 'integral', 'expression', 'numeric', or 'error'.")
        label: str = Field(..., description="Short descriptive label for the result.")
        result: str = Field(default="", description="LaTeX string of computed answer.")
        numeric: Optional[str] = Field(default=None, description="Optional decimal approximation.")
        variables: List[str] = Field(default_factory=list, description="Free variables detected in the expression.")
        error: Optional[str] = Field(default=None, description="Error message if computation failed.")

    class AnalyzeRequest(BaseModel):
        """Request payload to extract metadata and free variables from LaTeX expression."""
        latex: str = Field(..., min_length=1, max_length=1000, description="LaTeX expression to analyze.")

    class AnalyzeResponse(BaseModel):
        """Response payload with extracted variables and graphability."""
        variables: List[str] = Field(default_factory=list, description="Sorted list of free variable names.")
        graphable: bool = Field(default=False, description="Whether the expression can be plotted.")
        has_equals: bool = Field(default=False, description="Whether the expression contains an equals sign.")

except ImportError:
    # Lightweight fallback when pydantic is not yet installed
    class PredictStrokesRequest:
        pass

    class PredictResponse:
        pass

    class HealthResponse:
        pass

    class SolveRequest:
        pass

    class SolveResponse:
        pass

    class AnalyzeRequest:
        pass

    class AnalyzeResponse:
        pass
