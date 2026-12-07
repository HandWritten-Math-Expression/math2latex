"""
Function insights extractor for Math2LaTeX.

Given a single-variable function f(x) or explicit equation y = f(x), computes:
- Real roots (x-intercepts)
- y-intercept
- Local extrema (critical points + second-derivative classification)
- Symmetry (Even / Odd)
- Plottable (x, y) coordinates for Desmos point overlays
"""

import math
import concurrent.futures
from typing import Dict, List, Optional

from sympy import (
    latex as sym_latex,
    simplify,
    diff,
    solve,
    Symbol,
    Eq,
    N,
)

from backend.solver import (
    SYMPY_OK,
    SOLVER_TIMEOUT,
    _SOLVER_EXECUTOR,
    _normalise,
    _safe_parse,
    _apply_euler_e,
)


def _to_real_float(expr_val) -> Optional[float]:
    """Convert a SymPy numeric expression to finite real float, or None."""
    try:
        c = complex(N(expr_val, 10))
        if abs(c.imag) > 1e-7:
            return None
        if not math.isfinite(c.real):
            return None
        return round(float(c.real), 6)
    except Exception:
        return None


def _extract_fx(parsed, x_sym: Symbol, y_sym: Symbol):
    """Return f(x) if parsed is a single-var expression in x or explicit y = f(x)."""
    if isinstance(parsed, Eq):
        if parsed.lhs == y_sym and y_sym not in parsed.rhs.free_symbols and parsed.rhs.free_symbols <= {x_sym}:
            return parsed.rhs
        if parsed.rhs == y_sym and y_sym not in parsed.lhs.free_symbols and parsed.lhs.free_symbols <= {x_sym}:
            return parsed.lhs
        return None
    if parsed.free_symbols <= {x_sym} and x_sym in parsed.free_symbols:
        return parsed
    return None


def _compute_sync(latex: str) -> dict:
    empty = {
        "supported": False,
        "roots": [],
        "y_intercept": None,
        "extrema": [],
        "symmetry": None,
        "points": [],
    }
    if not SYMPY_OK:
        return empty

    norm = _normalise(latex.strip())
    if not norm:
        return empty

    parsed = _safe_parse(norm)
    if parsed is None:
        return empty
    parsed = _apply_euler_e(parsed)

    x_sym = Symbol("x")
    y_sym = Symbol("y")
    fx = _extract_fx(parsed, x_sym, y_sym)
    if fx is None:
        return empty

    points: List[Dict] = []
    seen_coords = set()

    def _add_point(xv: float, yv: float, label: str, kind: str) -> None:
        key = (round(xv, 4), round(yv, 4), kind)
        if key in seen_coords:
            return
        seen_coords.add(key)
        points.append({"x": xv, "y": yv, "label": label, "kind": kind})

    # 1. Real roots (x-intercepts)
    roots_tex: List[str] = []
    try:
        raw_roots = solve(fx, x_sym)
        if isinstance(raw_roots, list):
            for r in raw_roots[:6]:
                rf = _to_real_float(r)
                if rf is not None:
                    roots_tex.append(sym_latex(simplify(r)))
                    _add_point(rf, 0.0, f"({rf:g}, 0)", "root")
    except Exception:
        pass

    # 2. y-intercept
    y_int_tex: Optional[str] = None
    try:
        y0 = simplify(fx.subs(x_sym, 0))
        y0f = _to_real_float(y0)
        if y0f is not None:
            y_int_tex = f"(0, {sym_latex(y0)})"
            _add_point(0.0, y0f, f"(0, {y0f:g})", "y_intercept")
    except Exception:
        pass

    # 3. Critical points & local extrema via second derivative
    extrema_tex: List[str] = []
    try:
        dfx = diff(fx, x_sym)
        d2fx = diff(dfx, x_sym)
        crit_pts = solve(dfx, x_sym)
        if isinstance(crit_pts, list):
            for cp in crit_pts[:6]:
                xc = _to_real_float(cp)
                if xc is None:
                    continue
                yc_sym = simplify(fx.subs(x_sym, cp))
                yc = _to_real_float(yc_sym)
                if yc is None:
                    continue
                d2_val = _to_real_float(d2fx.subs(x_sym, cp))
                if d2_val is not None and d2_val > 1e-7:
                    kind, tag = "min", "Min"
                elif d2_val is not None and d2_val < -1e-7:
                    kind, tag = "max", "Max"
                else:
                    continue
                extrema_tex.append(rf"\text{{{tag} }} ({sym_latex(simplify(cp))}, {sym_latex(yc_sym)})")
                _add_point(xc, yc, f"{tag} ({xc:g}, {yc:g})", kind)
    except Exception:
        pass

    # 4. Symmetry (Even / Odd)
    symmetry: Optional[str] = None
    try:
        f_neg = fx.subs(x_sym, -x_sym)
        if simplify(f_neg - fx) == 0:
            symmetry = "Even"
        elif simplify(f_neg + fx) == 0:
            symmetry = "Odd"
    except Exception:
        pass

    return {
        "supported": True,
        "roots": roots_tex,
        "y_intercept": y_int_tex,
        "extrema": extrema_tex,
        "symmetry": symmetry,
        "points": points,
    }


def compute_function_insights(latex: str) -> dict:
    """Compute function insights safely within SOLVER_TIMEOUT."""
    try:
        future = _SOLVER_EXECUTOR.submit(_compute_sync, latex)
        return future.result(timeout=SOLVER_TIMEOUT)
    except (concurrent.futures.TimeoutError, Exception):
        return {
            "supported": False,
            "roots": [],
            "y_intercept": None,
            "extrema": [],
            "symmetry": None,
            "points": [],
        }
