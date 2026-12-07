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
from typing import Optional, List, Tuple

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
        simplify, factor, expand, solve, diff, integrate, Integral, Derivative, limit,
        symbols, Eq, Symbol, N, Rational,
        sqrt, pi, oo, E as euler_e,
    )
    from sympy.parsing.latex import parse_latex as _parse_latex
    from backend.steps import (
        steps_for_integrate,
        steps_for_diff,
        steps_for_solve,
        steps_for_factor,
        steps_for_expand,
        steps_for_simplify,
        steps_for_limit,
        steps_for_domain,
    )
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

    parsed = _apply_euler_e(parsed)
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
    limit_to: Optional[str] = "0",
    lower_bound: Optional[str] = None,
    upper_bound: Optional[str] = None,
) -> dict:
    """
    Solve / simplify / differentiate / integrate / limit / factor a LaTeX expression.

    Args:
        latex:       The LaTeX expression string.
        target_var:  Optional. Variable name to solve/differentiate with respect to.
        action:      "auto" (default), "solve", "simplify", "factor", "expand",
                     "diff", "integrate", "limit", "continuity", "differentiability".
        limit_to:    Target value when action="limit" (default "0").
        lower_bound: Optional lower bound for definite integration.
        upper_bound: Optional upper bound for definite integration.
    """
    if not SYMPY_OK:
        return _err("SymPy not available (antlr4 missing)")

    latex = latex.strip()
    if not latex:
        return _err("Empty expression")

    latex = _normalise(latex)

    def _execute():
        return _dispatch(
            latex,
            target_var=target_var,
            action=action,
            limit_to=limit_to,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )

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


def _apply_euler_e(expr, target_var: Optional[str] = None):
    """Interpret lowercase `e` as Euler's constant E unless user explicitly targets `e`
    or `e` is the sole symbol in an algebraic equation (e.g. `2e + 4 = 10`).
    Uppercase `E` (such as `E = m c^2`) is never touched.
    """
    if expr is None or target_var == "e":
        return expr
    e_sym = Symbol("e")
    if e_sym not in expr.free_symbols:
        return expr
    from sympy import Eq as SymEq
    if isinstance(expr, SymEq) and expr.free_symbols == {e_sym}:
        # Keep `e` as solve variable if it's the sole unknown in an equation without e^(...)
        from sympy import Pow
        has_exp_base = any(p.base == e_sym for p in expr.atoms(Pow))
        if not has_exp_base:
            return expr
    return expr.subs(e_sym, euler_e)


def _parse_limit_point(limit_to: Optional[str]):
    """Parse user-entered limit target such as '0', 'oo', 'inf', '-oo', '\\infty', 'pi/2'."""
    if not limit_to or not limit_to.strip():
        return S.Zero
    raw = limit_to.strip()
    low = raw.lower()
    if low in ("oo", "inf", "+oo", "+inf", r"\infty", r"+\infty"):
        return oo
    if low in ("-oo", "-inf", r"-\infty"):
        return -oo
    parsed_pt = _safe_parse(raw)
    if parsed_pt is not None:
        return _apply_euler_e(parsed_pt)
    return S.Zero


def _get_free_vars(parsed) -> List[str]:
    """Get sorted list of free variable names from a parsed expression."""
    if parsed is None:
        return []
    return sorted([str(s) for s in parsed.free_symbols])


def _dispatch(
    latex: str,
    target_var: Optional[str] = None,
    action: Optional[str] = "auto",
    limit_to: Optional[str] = "0",
    lower_bound: Optional[str] = None,
    upper_bound: Optional[str] = None,
) -> dict:
    """Route the expression to the right solver based on structure and action."""

    # ── Explicit actions override auto-detection ──
    if action and action != "auto":
        return _handle_explicit_action(
            latex,
            target_var,
            action,
            limit_to=limit_to,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
        )

    # ── Auto-detection path (original behavior) ──

    # 1. Derivative: \frac{d}{dx}(...) or \frac{d}{dx}[...]
    if _DERIV_PREFIX_RE.search(latex):
        return _solve_derivative(latex)

    # 2. Integral: \int
    if r'\int' in latex:
        return _solve_integral(latex)

    # 3. Parse and dispatch by type
    parsed = _safe_parse(latex)
    if parsed is None:
        return _err("Could not parse LaTeX expression")

    parsed = _apply_euler_e(parsed, target_var=target_var)
    free_vars = _get_free_vars(parsed)

    from sympy import Eq as SymEq, Derivative, Integral, Limit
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

    if isinstance(parsed, Limit):
        result = _solve_limit_expr(parsed)
        result["variables"] = free_vars
        return result

    # 4. Pure expression — simplify / evaluate
    return _solve_expression(parsed, variables=free_vars)


def _extract_calculus_expr(parsed, var: Optional[Symbol]):
    """For explicit y = f(x) equations, extract f(x) when operating w.r.t. x."""
    from sympy import Eq as SymEq
    if not isinstance(parsed, SymEq):
        return parsed
    y_sym = Symbol("y")
    if var != y_sym:
        if parsed.lhs == y_sym and y_sym not in parsed.rhs.free_symbols:
            return parsed.rhs
        if parsed.rhs == y_sym and y_sym not in parsed.lhs.free_symbols:
            return parsed.lhs
    return parsed.lhs - parsed.rhs


def _handle_explicit_action(
    latex: str,
    target_var: Optional[str],
    action: str,
    limit_to: Optional[str] = "0",
    lower_bound: Optional[str] = None,
    upper_bound: Optional[str] = None,
) -> dict:
    """Handle explicit user-requested action (solve, simplify, factor, expand, diff, integrate, limit, ...)."""
    if action == "diff" and _DERIV_PREFIX_RE.search(latex):
        return _solve_derivative(latex)

    if action == "integrate":
        lb_str = (lower_bound or "").strip()
        ub_str = (upper_bound or "").strip()
        if r"\int" in latex and not (lb_str and ub_str):
            return _solve_integral(latex)

    parsed = _safe_parse(latex)
    if parsed is None:
        return _err(f"Could not parse expression for action '{action}'")

    parsed = _apply_euler_e(parsed, target_var=target_var)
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
                steps = _safe_steps(steps_for_solve, SymEq(parsed, 0), var, solutions)
                return _ok("equation", f"Solve {var}=0", r",\quad ".join(parts), free_vars, steps=steps)
        return _err("Cannot solve: not an equation and no variable to solve for")

    elif action == "simplify":
        result = simplify(parsed)
        steps = _safe_steps(steps_for_simplify, parsed, result)
        return _ok("expression", "Simplified", sym_latex(result), free_vars, steps=steps)

    elif action == "factor":
        try:
            result = factor(parsed)
            steps = _safe_steps(steps_for_factor, parsed, result)
            return _ok("expression", "Factored", sym_latex(result), free_vars, steps=steps)
        except Exception:
            return _err("Cannot factor this expression")

    elif action == "expand":
        try:
            result = expand(parsed)
            steps = _safe_steps(steps_for_expand, parsed, result)
            return _ok("expression", "Expanded", sym_latex(result), free_vars, steps=steps)
        except Exception:
            return _err("Cannot expand this expression")

    elif action == "limit":
        from sympy import Limit as SymLimit
        if isinstance(parsed, SymLimit):
            return _solve_limit_expr(parsed)
        if not var:
            return _err("No variable to take limit with respect to")
        expr = _extract_calculus_expr(parsed, var)
        pt = _parse_limit_point(limit_to)
        try:
            res = simplify(limit(expr, var, pt))
            steps = _safe_steps(steps_for_limit, expr, var, pt, res)
            return _ok("expression", f"lim {var}→{sym_latex(pt)}", sym_latex(res), free_vars, steps=steps)
        except Exception as exc:
            return _err(f"Could not evaluate limit: {exc}")

    elif action == "diff":
        if isinstance(parsed, Derivative):
            return _solve_derivative_expr(parsed)
        if not var:
            return _err("No variable to differentiate with respect to")
        expr = _extract_calculus_expr(parsed, var)
        result = simplify(diff(expr, var))
        steps = _safe_steps(steps_for_diff, expr, var, result)
        return _ok("derivative", f"d/d{target_var or free_vars[0]}", sym_latex(result), free_vars, steps=steps)

    elif action == "integrate":
        if not var:
            return _err("No variable to integrate with respect to")
        expr = _extract_calculus_expr(parsed, var)
        lb_str = (lower_bound or "").strip()
        ub_str = (upper_bound or "").strip()
        if lb_str and ub_str:
            lo = _parse_bound_value(lb_str)
            hi = _parse_bound_value(ub_str)
            if lo is None or hi is None:
                return _err(f"Could not parse definite integral bounds [{lb_str}, {ub_str}]")
            result = simplify(integrate(expr, (var, lo, hi)))
            antideriv_latex = _compute_antiderivative_latex(expr, var)
            steps = _safe_steps(steps_for_integrate, expr, var, result, True, lo, hi)
            num_str = None
            try:
                if not result.is_Integer and not result.is_Rational:
                    num_val = float(N(result, 6))
                    num_str = f"≈ {num_val:.4f}"
            except Exception:
                pass
            vname = target_var or free_vars[0]
            return _ok(
                "integral",
                f"∫[{sym_latex(lo)},{sym_latex(hi)}] d{vname}",
                sym_latex(result),
                free_vars,
                numeric=num_str,
                steps=steps,
                integral_bounds=[sym_latex(lo), sym_latex(hi)],
                antiderivative_latex=antideriv_latex,
            )
        result = simplify(integrate(expr, var))
        steps = _safe_steps(steps_for_integrate, expr, var, result, False)
        return _ok("integral", f"∫ d{target_var or free_vars[0]}", sym_latex(result) + r" + C", free_vars, steps=steps)

    elif action in ("continuity", "differentiability"):
        if not var:
            return _err(f"No variable to check {action} for")
        from sympy import S, Abs, Intersection, FiniteSet, Complement
        from sympy.calculus.util import continuous_domain
        expr = _extract_calculus_expr(parsed, var)
        var_name = target_var or free_vars[0]
        var_real = Symbol(var_name, real=True)
        expr_r = expr.subs(var, var_real)
        try:
            c_dom = continuous_domain(expr_r, var_real, S.Reals)
            if action == "continuity":
                steps = _safe_steps(steps_for_domain, expr_r, var_real, "continuity", c_dom, c_dom)
                return _ok("expression", f"Continuity ({var_name})", r"\text{Continuous on } " + sym_latex(c_dom), free_vars, steps=steps)

            d_expr = diff(expr_r, var_real)
            try:
                d_dom = continuous_domain(d_expr, var_real, S.Reals)
                final_dom = Intersection(c_dom, d_dom)
                steps = _safe_steps(steps_for_domain, expr_r, var_real, "differentiability", c_dom, final_dom, d_expr=d_expr)
                return _ok("derivative", f"Differentiability ({var_name})", r"\text{Differentiable on } " + sym_latex(final_dom), free_vars, steps=steps)
            except NotImplementedError:
                abs_args = [a.args[0] for a in expr_r.atoms(Abs)]
                non_diff = []
                for arg in abs_args:
                    non_diff.extend(solve(arg, var_real))
                if non_diff:
                    final_dom = Complement(c_dom, FiniteSet(*non_diff))
                    steps = _safe_steps(steps_for_domain, expr_r, var_real, "differentiability", c_dom, final_dom, d_expr=d_expr, non_diff=non_diff)
                    return _ok("derivative", f"Differentiability ({var_name})", r"\text{Differentiable on } " + sym_latex(final_dom), free_vars, steps=steps)
                steps = _safe_steps(steps_for_domain, expr_r, var_real, "differentiability", c_dom, c_dom, d_expr=d_expr)
                return _ok("derivative", f"Differentiability ({var_name})", r"\text{Continuous on } " + sym_latex(c_dom), free_vars, steps=steps)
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
_DERIV_PREFIX_RE = re.compile(
    r'\\frac\s*\{\s*(?:\\mathrm\s*\{\s*d\s*\}|d)\s*\}\s*\{\s*(?:\\mathrm\s*\{\s*d\s*\}|d)\s*([a-zA-Z])\s*\}'
)
_LEADING_OP_RE = re.compile(r'^(?:\\times|\\cdot|\*)\s*')


def _strip_outer_delimiters(body: str) -> str:
    """Strip matched outer grouping delimiters only when they wrap the entire expression."""
    s = body.strip()
    while s:
        if s.startswith(r"\left"):
            rest = s[len(r"\left"):].lstrip()
            open_tok = rest[:2] if rest.startswith(r"\{") else rest[:1]
            close_tok = {"(": ")", "[": "]", r"\{": r"\}"}.get(open_tok)
            if close_tok:
                end_marker = r"\right" + close_tok
                if s.endswith(end_marker):
                    depth = 0
                    i = 0
                    matched_full = False
                    while i < len(s):
                        if s.startswith(r"\left", i):
                            depth += 1
                            i += len(r"\left")
                            continue
                        if s.startswith(r"\right", i):
                            depth -= 1
                            i += len(r"\right")
                            if depth == 0:
                                matched_full = (i + len(close_tok) == len(s))
                                break
                            continue
                        i += 1
                    if matched_full:
                        inner_start = len(s) - len(rest) + len(open_tok)
                        s = s[inner_start:-len(end_marker)].strip()
                        continue
            break

        pairs = {"(": ")", "[": "]", "{": "}"}
        if s[0] in pairs and s[-1] == pairs[s[0]]:
            open_ch, close_ch = s[0], pairs[s[0]]
            depth = 0
            matched_full = False
            for idx, ch in enumerate(s):
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        matched_full = (idx == len(s) - 1)
                        break
            if matched_full:
                s = s[1:-1].strip()
                continue
        break
    return s


def _extract_derivative_parts(latex: str) -> Optional[Tuple[str, str]]:
    """Extract (var_char, body_latex) from a \\frac{d}{dx} expression."""
    m = _DERIV_PREFIX_RE.search(latex)
    if not m:
        return None
    var_char = m.group(1)
    tail = latex[m.end():].strip()
    tail = _LEADING_OP_RE.sub("", tail).strip()
    body = _strip_outer_delimiters(tail)
    return var_char, body


def _solve_derivative(latex: str) -> dict:
    """Handle \\frac{d}{dx}(expr) and bare \\frac{d}{dx} expr forms."""
    parts = _extract_derivative_parts(latex)
    if not parts:
        parsed = _safe_parse(latex)
        if parsed is None:
            return _err("Could not parse derivative")
        result = _solve_derivative_expr(parsed)
        result["variables"] = _get_free_vars(parsed)
        return result

    var_char, body = parts
    if not body:
        return _err("Could not parse derivative body: ''")

    body_expr = _safe_parse(body)
    if body_expr is None:
        return _err(f"Could not parse derivative body: {body!r}")

    body_expr = _apply_euler_e(body_expr, target_var=var_char)
    var = Symbol(var_char)
    result = diff(body_expr, var)
    result_simplified = simplify(result)
    free_vars = _get_free_vars(body_expr)
    steps = _safe_steps(steps_for_diff, body_expr, var, result_simplified)
    return _ok("derivative", f"d/d{var_char}", sym_latex(result_simplified), free_vars, steps=steps)


def _solve_derivative_expr(expr) -> dict:
    """Handle a parsed Derivative object."""
    expr = _apply_euler_e(expr)
    result = simplify(expr.doit())
    var = expr.variables[0] if getattr(expr, "variables", None) else Symbol("x")
    steps = _safe_steps(steps_for_diff, expr.expr, var, result)
    return _ok("derivative", f"d/d{var}", sym_latex(result), _get_free_vars(expr), steps=steps)


# ── Integral ─────────────────────────────────────────────────────────────────
def _solve_integral(latex: str) -> dict:
    parsed = _safe_parse(latex)
    if parsed is None:
        return _err("Could not parse integral")
    parsed = _apply_euler_e(parsed)
    result = _solve_integral_expr(parsed)
    result["variables"] = _get_free_vars(parsed)
    return result


def _solve_limit_expr(expr) -> dict:
    """Handle a parsed SymPy Limit object."""
    try:
        inner, var, pt, _ = expr.args
        inner = _apply_euler_e(inner, target_var=str(var))
        result_simplified = simplify(limit(inner, var, pt))
        steps = _safe_steps(steps_for_limit, inner, var, pt, result_simplified)
        return {
            "type":      "expression",
            "label":     f"lim {var}→{sym_latex(pt)}",
            "result":    sym_latex(result_simplified),
            "numeric":   None,
            "variables": _get_free_vars(inner),
            "steps":     steps,
            "error":     None,
        }
    except Exception as exc:
        return _err(f"Could not evaluate limit: {exc}")


def _parse_bound_value(bound_str: str):
    """Parse an integration bound (supports pi, e, oo, -oo, fractions, numbers)."""
    low = bound_str.strip().lower()
    if low in ("oo", "inf", "+oo", "+inf", r"\infty", r"+\infty"):
        return oo
    if low in ("-oo", "-inf", r"-\infty"):
        return -oo
    parsed_b = _safe_parse(_normalise(bound_str))
    if parsed_b is None:
        return None
    return _apply_euler_e(parsed_b)


def _compute_antiderivative_latex(expr, var) -> Optional[str]:
    """Return closed-form antiderivative LaTeX without +C when integrable, else None."""
    try:
        anti = simplify(integrate(expr, var))
        if anti is not None and not anti.has(Integral):
            return sym_latex(anti)
    except Exception:
        pass
    return None


def _solve_integral_expr(expr) -> dict:
    try:
        result = expr.doit()
        result_simplified = simplify(result)
        steps = []
        bounds = None
        antideriv_latex = None
        if hasattr(expr, "limits") and expr.limits:
            lim = expr.limits[0]
            var = lim[0]
            is_def = len(lim) == 3
            lower = lim[1] if is_def else None
            upper = lim[2] if is_def else None
            if is_def:
                bounds = [sym_latex(lower), sym_latex(upper)]
                antideriv_latex = _compute_antiderivative_latex(expr.function, var)
            steps = _safe_steps(steps_for_integrate, expr.function, var, result_simplified, is_def, lower, upper)
        return {
            "type":                 "integral",
            "label":                "Definite Integral" if bounds else "Integral",
            "result":               sym_latex(result_simplified) + ("" if bounds else r" + C"),
            "numeric":              None,
            "variables":            _get_free_vars(expr),
            "steps":                steps,
            "integral_bounds":      bounds,
            "antiderivative_latex": antideriv_latex,
            "error":                None,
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
        steps = _safe_steps(steps_for_solve, eq, var, solutions)
        return {
            "type":      "equation",
            "label":     f"Solve for {var}",
            "result":    result_str,
            "numeric":   num_str,
            "variables": variables,
            "steps":     steps,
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
    use_factored = len(factored_str) <= len(simplified_str)
    result_str = factored_str if use_factored else simplified_str
    steps = _safe_steps(steps_for_factor, expr, factored) if use_factored else _safe_steps(steps_for_simplify, expr, simplified)

    return {
        "type":      "expression",
        "label":     "Simplified",
        "result":    result_str,
        "numeric":   None,
        "variables": variables,
        "steps":     steps,
        "error":     None,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────
def _safe_steps(fn, *args, **kwargs) -> List[dict]:
    """Generate steps safely without ever breaking primary CAS result."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        logger.debug("Step generation failed (%s): %s", fn.__name__, exc)
        return []


def _ok(
    type_: str,
    label: str,
    result: str,
    variables: List[str],
    numeric: str = None,
    steps: Optional[List[dict]] = None,
    integral_bounds: Optional[List[str]] = None,
    antiderivative_latex: Optional[str] = None,
) -> dict:
    return {
        "type":                 type_,
        "label":                label,
        "result":               result,
        "numeric":              numeric,
        "variables":            variables,
        "steps":                steps or [],
        "integral_bounds":      integral_bounds,
        "antiderivative_latex": antiderivative_latex,
        "error":                None,
    }


def _err(msg: str) -> dict:
    return {
        "type":                 "error",
        "label":                "Error",
        "result":               "",
        "numeric":              None,
        "variables":            [],
        "steps":                [],
        "integral_bounds":      None,
        "antiderivative_latex": None,
        "error":                msg,
    }
