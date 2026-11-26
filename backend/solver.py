"""
SymPy-powered CAS solver for Math2LaTeX.

Takes a canonical LaTeX string (from the model) and returns:
- type:   "equation" | "derivative" | "integral" | "expression" | "numeric"
- result: human-readable LaTeX of the computed answer
- steps:  short list of step strings shown in the UI
- error:  non-None if parsing/solving failed

Supports targeted solving: solve for a specific variable, or apply
explicit actions (simplify, factor, differentiate, integrate).
"""

import os
import re
import logging
import concurrent.futures
from typing import Optional, List

logger = logging.getLogger(__name__)

# Execution timeout for SymPy computations (seconds)
SOLVER_TIMEOUT = float(os.environ.get("SOLVER_TIMEOUT_SECONDS", "3.5"))
_SOLVER_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=2)

# ---------------------------------------------------------------------------
# Lazy import SymPy so the app starts even if antlr4 is missing
# ---------------------------------------------------------------------------
try:
    from sympy import (
        latex as sym_latex,
        simplify, factor, expand, solve, diff, integrate,
        symbols, Eq, Symbol, N, Rational,
        sqrt, pi, E as euler_e,
    )
    from sympy.parsing.latex import parse_latex as _parse_latex
    SYMPY_OK = True
except Exception:  # pragma: no cover
    SYMPY_OK = False
    logger.warning("SymPy / antlr4 not available — solver disabled")


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------
def extract_variables(latex: str) -> dict:
    """
    Parse a LaTeX expression and return metadata about its free symbols
    and whether it's graphable.

    Returns:
    {
        "variables":  ["x", "y", ...],   # sorted list of free symbol names
        "graphable":  bool,              # True if has x or y
        "has_equals": bool,              # True if it's an equation
    }
    """
    if not SYMPY_OK:
        return {"variables": [], "graphable": False, "has_equals": False}

    latex = _normalise(latex.strip())
    if not latex:
        return {"variables": [], "graphable": False, "has_equals": False}

    parsed = _safe_parse(latex)
    if parsed is None:
        # Fallback: regex-based variable detection
        return _regex_variables(latex)

    from sympy import Eq as SymEq
    free = sorted([str(s) for s in parsed.free_symbols])
    has_eq = isinstance(parsed, SymEq)
    # Any mathematical expression or equation can be visualized in Desmos
    graphable = True

    return {
        "variables":  free,
        "graphable":  graphable,
        "has_equals": has_eq,
    }


def solve_latex(
    latex: str,
    target_var: Optional[str] = None,
    action: Optional[str] = "auto",
) -> dict:
    """
    Solve / simplify / differentiate / factor a LaTeX expression.

    Args:
        latex:      The LaTeX expression string.
        target_var: Optional. Variable name to solve/differentiate with respect to.
        action:     "auto" (default), "solve", "simplify", "factor", "diff", "integrate".

    Returns a dict:
    {
        "type":     str,           # "equation" | "derivative" | "expression" | "numeric" | "error"
        "label":    str,           # Short human label
        "result":   str,           # LaTeX string of the answer
        "numeric":  str | None,    # Decimal approximation if meaningful
        "variables": list[str],    # Detected free variables
        "error":    str | None,
    }
    """
    if not SYMPY_OK:
        return _err("SymPy not available (antlr4 missing)")

    latex = latex.strip()
    if not latex:
        return _err("Empty expression")

    latex = _normalise(latex)

    def _execute():
        return _dispatch(latex, target_var=target_var, action=action)

    try:
        future = _SOLVER_EXECUTOR.submit(_execute)
        return future.result(timeout=SOLVER_TIMEOUT)
    except concurrent.futures.TimeoutError:
        logger.warning("Solver timed out (>%ss) for %r (action=%s, target_var=%s)", SOLVER_TIMEOUT, latex, action, target_var)
        return _err(f"Computation timed out (expression is too complex to solve within {SOLVER_TIMEOUT}s)")
    except Exception as exc:
        logger.warning("Solver failed for %r: %s", latex, exc)
        return _err(f"Could not parse: {exc}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _normalise(s: str) -> str:
    """Light normalisation of model output before passing to parse_latex."""
    s = s.strip()

    # 1. Merge adjacent digits separated by whitespace: '2 5' -> '25'
    while re.search(r"(\d)\s+(\d)", s):
        s = re.sub(r"(\d)\s+(\d)", r"\1\2", s)

    # 2. Model outputs uppercase X/Y — SymPy parse_latex expects lowercase
    s = re.sub(r'(?<![a-zA-Z\\])X(?![a-zA-Z])', 'x', s)
    s = re.sub(r'(?<![a-zA-Z\\])Y(?![a-zA-Z])', 'y', s)

    # 3. Strip redundant braces around standalone terms like {x^{2}} -> x^{2}
    s = re.sub(r'(^|[\+\-\=\(\[\s])\s*\{([a-zA-Z0-9\^_\{\}\s]+?)\}', r'\1\2', s)

    return s.strip()


def _regex_variables(latex: str) -> dict:
    """Fallback variable detection using regex when parse_latex fails."""
    # Find standalone single letters that aren't part of LaTeX commands
    tokens = re.findall(r'(?<![a-zA-Z\\])([a-zA-Z])(?![a-zA-Z])', latex)
    # Filter out common LaTeX command fragments
    skip = {'d', 'e', 'i', 'f', 'r', 'c', 's', 't', 'l', 'n', 'g', 'q'}
    variables = sorted(set(t.lower() for t in tokens if t.lower() not in skip))
    graphable = True
    has_eq = "=" in latex and not re.search(r'\\[a-z]*=', latex)  # not inside a command
    return {"variables": variables, "graphable": graphable, "has_equals": has_eq}


def _get_free_vars(parsed) -> List[str]:
    """Get sorted list of free variable names from a parsed expression."""
    if parsed is None:
        return []
    return sorted([str(s) for s in parsed.free_symbols])


def _dispatch(latex: str, target_var: Optional[str] = None, action: Optional[str] = "auto") -> dict:
    """Route the expression to the right solver based on structure and action."""

    # ── Explicit actions override auto-detection ──
    if action and action != "auto":
        return _handle_explicit_action(latex, target_var, action)

    # ── Auto-detection path (original behavior) ──

    # 1. Derivative: \frac{d}{dx}(...) or \frac{d}{dx}[...]
    if re.search(r'\\frac\s*\{d\}\s*\{d\s*[a-z]\}', latex):
        return _solve_derivative(latex)

    # 2. Integral: \int
    if r'\int' in latex:
        return _solve_integral(latex)

    # 3. Parse and dispatch by type
    parsed = _safe_parse(latex)
    if parsed is None:
        return _err("Could not parse LaTeX expression")

    free_vars = _get_free_vars(parsed)

    from sympy import Eq as SymEq, Derivative, Integral
    if isinstance(parsed, SymEq):
        return _solve_equation(parsed, target_var=target_var, variables=free_vars)

    if isinstance(parsed, Derivative):
        result = _solve_derivative_expr(parsed)
        result["variables"] = free_vars
        return result

    if isinstance(parsed, Integral):
        result = _solve_integral_expr(parsed)
        result["variables"] = free_vars
        return result

    # 4. Pure expression — simplify / evaluate
    return _solve_expression(parsed, variables=free_vars)


def _handle_explicit_action(latex: str, target_var: Optional[str], action: str) -> dict:
    """Handle explicit user-requested action (solve, simplify, factor, diff, integrate)."""
    parsed = _safe_parse(latex)
    if parsed is None:
        return _err(f"Could not parse expression for action '{action}'")

    free_vars = _get_free_vars(parsed)
    var = Symbol(target_var) if target_var else (Symbol(free_vars[0]) if free_vars else None)

    if action == "solve":
        from sympy import Eq as SymEq
        if isinstance(parsed, SymEq):
            return _solve_equation(parsed, target_var=target_var, variables=free_vars)
        # If not an equation, try solving expr = 0
        if var:
            solutions = solve(parsed, var)
            if solutions:
                parts = [f"{sym_latex(var)} = {sym_latex(s)}" for s in solutions]
                return _ok("equation", f"Solve {var}=0", r",\quad ".join(parts), free_vars)
        return _err("Cannot solve: not an equation and no variable to solve for")

    elif action == "simplify":
        result = simplify(parsed)
        return _ok("expression", "Simplified", sym_latex(result), free_vars)

    elif action == "factor":
        try:
            result = factor(parsed)
            return _ok("expression", "Factored", sym_latex(result), free_vars)
        except Exception:
            return _err("Cannot factor this expression")

    elif action == "diff":
        if not var:
            return _err("No variable to differentiate with respect to")
        from sympy import Eq as SymEq
        expr = parsed.lhs - parsed.rhs if isinstance(parsed, SymEq) else parsed
        result = simplify(diff(expr, var))
        return _ok("derivative", f"d/d{target_var or free_vars[0]}", sym_latex(result), free_vars)

    elif action == "integrate":
        if not var:
            return _err("No variable to integrate with respect to")
        from sympy import Eq as SymEq
        expr = parsed.lhs - parsed.rhs if isinstance(parsed, SymEq) else parsed
        result = simplify(integrate(expr, var))
        return _ok("integral", f"∫ d{target_var or free_vars[0]}", sym_latex(result) + r" + C", free_vars)

    elif action in ("continuity", "differentiability"):
        if not var:
            return _err(f"No variable to check {action} for")
        from sympy import Eq as SymEq, S, Abs, Intersection, FiniteSet, Complement
        from sympy.calculus.util import continuous_domain
        expr = parsed.lhs - parsed.rhs if isinstance(parsed, SymEq) else parsed
        var_name = target_var or free_vars[0]
        var_real = Symbol(var_name, real=True)
        expr_r = expr.subs(var, var_real)
        try:
            c_dom = continuous_domain(expr_r, var_real, S.Reals)
            if action == "continuity":
                return _ok("expression", f"Continuity ({var_name})", r"\text{Continuous on } " + sym_latex(c_dom), free_vars)

            d_expr = diff(expr_r, var_real)
            try:
                d_dom = continuous_domain(d_expr, var_real, S.Reals)
                final_dom = Intersection(c_dom, d_dom)
                return _ok("derivative", f"Differentiability ({var_name})", r"\text{Differentiable on } " + sym_latex(final_dom), free_vars)
            except NotImplementedError:
                abs_args = [a.args[0] for a in expr_r.atoms(Abs)]
                non_diff = []
                for arg in abs_args:
                    non_diff.extend(solve(arg, var_real))
                if non_diff:
                    final_dom = Complement(c_dom, FiniteSet(*non_diff))
                    return _ok("derivative", f"Differentiability ({var_name})", r"\text{Differentiable on } " + sym_latex(final_dom), free_vars)
                return _ok("derivative", f"Differentiability ({var_name})", r"\text{Continuous on } " + sym_latex(c_dom), free_vars)
        except Exception:
            return _err(f"Could not determine {action} for this expression")

    else:
        return _err(f"Unknown action: {action}")


def _safe_parse(latex: str):
    """Parse latex → SymPy expr; return None on failure.

    Includes multi-stage fallback:
    1. Direct _parse_latex
    2. Cleaned operators and whitespace
    3. Equation split on '=': Eq(lhs, rhs)
    """
    if not latex or not latex.strip():
        return None
    s = latex.strip()
    try:
        return _parse_latex(s)
    except Exception as exc:
        logger.debug("Direct _parse_latex failed for %r: %s", s, exc)

    # Fallback 1: Normalise redundant spacing around operators
    clean_s = re.sub(r'\s+', ' ', s)
    clean_s = re.sub(r'\s*=\s*', '=', clean_s)
    clean_s = re.sub(r'\s*\+\s*', '+', clean_s)
    clean_s = re.sub(r'\s*-\s*', '-', clean_s)
    try:
        return _parse_latex(clean_s)
    except Exception:
        pass

    # Fallback 2: Handle equations by splitting on '='
    if "=" in s:
        parts = s.split("=")
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            try:
                lhs = _safe_parse(parts[0])
                rhs = _safe_parse(parts[1])
                if lhs is not None and rhs is not None:
                    from sympy import Eq as SymEq
                    return SymEq(lhs, rhs)
            except Exception:
                pass

    return None


# ── Derivative ──────────────────────────────────────────────────────────────
def _solve_derivative(latex: str) -> dict:
    """Handle \\frac{d}{dx}(expr) form."""
    m = re.search(r'\\frac\s*\{d\}\s*\{d\s*([a-z])\}\s*[\(\[]?(.*?)[\)\]]?$', latex)
    if not m:
        parsed = _safe_parse(latex)
        if parsed is None:
            return _err("Could not parse derivative")
        result = _solve_derivative_expr(parsed)
        result["variables"] = _get_free_vars(parsed)
        return result

    var_char, body = m.group(1), m.group(2).strip()
    body_expr = _safe_parse(body)
    if body_expr is None:
        return _err(f"Could not parse derivative body: {body!r}")

    var = Symbol(var_char)
    result = diff(body_expr, var)
    result_simplified = simplify(result)
    free_vars = _get_free_vars(body_expr)
    return {
        "type":      "derivative",
        "label":     f"d/d{var_char}",
        "result":    sym_latex(result_simplified),
        "numeric":   None,
        "variables": free_vars,
        "error":     None,
    }


def _solve_derivative_expr(expr) -> dict:
    """Handle a parsed Derivative object."""
    result = simplify(expr.doit())
    return {
        "type":      "derivative",
        "label":     "Derivative",
        "result":    sym_latex(result),
        "numeric":   None,
        "variables": _get_free_vars(expr),
        "error":     None,
    }


# ── Integral ─────────────────────────────────────────────────────────────────
def _solve_integral(latex: str) -> dict:
    parsed = _safe_parse(latex)
    if parsed is None:
        return _err("Could not parse integral")
    result = _solve_integral_expr(parsed)
    result["variables"] = _get_free_vars(parsed)
    return result


def _solve_integral_expr(expr) -> dict:
    try:
        result = expr.doit()
        result_simplified = simplify(result)
        return {
            "type":      "integral",
            "label":     "Integral",
            "result":    sym_latex(result_simplified),
            "numeric":   None,
            "variables": _get_free_vars(expr),
            "error":     None,
        }
    except Exception as exc:
        return _err(f"Could not integrate: {exc}")


# ── Equation ─────────────────────────────────────────────────────────────────
def _solve_equation(eq, target_var: Optional[str] = None, variables: Optional[List[str]] = None) -> dict:
    """Solve Eq(lhs, rhs) for specified or first free symbol."""
    free = eq.free_symbols
    if variables is None:
        variables = sorted([str(s) for s in free])

    if not free:
        from sympy import simplify as sym_simplify
        truth = sym_simplify(eq.lhs - eq.rhs) == 0
        return {
            "type":      "equation",
            "label":     "Result",
            "result":    r"\text{True}" if truth else r"\text{False}",
            "numeric":   None,
            "variables": variables,
            "error":     None,
        }

    # Determine which variable to solve for
    if target_var:
        # Find the matching symbol
        var = None
        for s in free:
            if str(s) == target_var:
                var = s
                break
        if var is None:
            return _err(f"Variable '{target_var}' not found in expression (available: {variables})")
    else:
        var = sorted(free, key=lambda s: s.name)[0]

    try:
        solutions = solve(eq, var)
        if not solutions:
            return {
                "type":      "equation",
                "label":     f"Solve for {var}",
                "result":    r"\text{No real solution}",
                "numeric":   None,
                "variables": variables,
                "error":     None,
            }
        parts = [f"{sym_latex(var)} = {sym_latex(s)}" for s in solutions]
        result_str = r",\quad ".join(parts)
        num_str = None
        if len(solutions) == 1:
            try:
                num_val = float(N(solutions[0], 6))
                if not solutions[0].is_Integer and not solutions[0].is_Rational:
                    num_str = f"≈ {num_val:.4f}"
            except Exception:
                pass
        return {
            "type":      "equation",
            "label":     f"Solve for {var}",
            "result":    result_str,
            "numeric":   num_str,
            "variables": variables,
            "error":     None,
        }
    except Exception as exc:
        return _err(f"Could not solve: {exc}")


# ── Expression ───────────────────────────────────────────────────────────────
def _solve_expression(expr, variables: Optional[List[str]] = None) -> dict:
    """Simplify / evaluate a plain expression."""
    free = expr.free_symbols
    if variables is None:
        variables = sorted([str(s) for s in free])

    if not free:
        try:
            simplified = simplify(expr)
            num_val = float(N(simplified, 10))
            is_exact = simplified.is_Integer or simplified.is_Rational
            result_str = sym_latex(simplified)
            num_str = None if is_exact else f"≈ {num_val:.6g}"
            return {
                "type":      "numeric",
                "label":     "Evaluated",
                "result":    result_str,
                "numeric":   num_str,
                "variables": variables,
                "error":     None,
            }
        except Exception:
            pass

    simplified = simplify(expr)
    factored   = factor(expr)
    simplified_str = sym_latex(simplified)
    factored_str   = sym_latex(factored)
    result_str = factored_str if len(factored_str) <= len(simplified_str) else simplified_str

    return {
        "type":      "expression",
        "label":     "Simplified",
        "result":    result_str,
        "numeric":   None,
        "variables": variables,
        "error":     None,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────
def _ok(type_: str, label: str, result: str, variables: List[str], numeric: str = None) -> dict:
    return {
        "type":      type_,
        "label":     label,
        "result":    result,
        "numeric":   numeric,
        "variables": variables,
        "error":     None,
    }


def _err(msg: str) -> dict:
    return {
        "type":      "error",
        "label":     "Error",
        "result":    "",
        "numeric":   None,
        "variables": [],
        "error":     msg,
    }
