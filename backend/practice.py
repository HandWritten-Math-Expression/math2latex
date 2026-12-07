"""
Practice problem generator & symbolic answer grader for Math2LaTeX.

Generates randomized problems matching the current mathematical pattern
(linear equations, quadratics, factoring, expansion, derivatives, integrals)
and grades student answers symbolically using SymPy so algebraically
equivalent answers (and integrals up to arbitrary constant + C) are accepted.
"""

import random
import re
import concurrent.futures
from typing import Optional

from sympy import (
    latex as sym_latex,
    simplify,
    expand,
    factor,
    diff,
    integrate,
    solve,
    Poly,
    Symbol,
    Eq,
    sin,
    cos,
    exp,
)

from backend.solver import (
    SYMPY_OK,
    SOLVER_TIMEOUT,
    _SOLVER_EXECUTOR,
    _normalise,
    _safe_parse,
    _apply_euler_e,
)


def _nz_randint(lo: int, hi: int) -> int:
    """Random integer in [lo, hi] excluding 0."""
    choices = [n for n in range(lo, hi + 1) if n != 0]
    return random.choice(choices)


def _generate_sync(latex: str, action: str = "auto", target_var: Optional[str] = None) -> dict:
    var_name = target_var or "x"
    norm = _normalise(latex.strip())
    parsed = _safe_parse(norm) if norm else None
    parsed = _apply_euler_e(parsed, target_var=target_var) if parsed is not None else None

    if parsed is not None and not target_var and parsed.free_symbols:
        var_name = sorted(str(s) for s in parsed.free_symbols)[0]
    v = Symbol(var_name)

    act = (action or "auto").lower()

    # Determine problem family
    is_eq = isinstance(parsed, Eq)
    if act == "auto" and is_eq:
        act = "solve"

    # 1. Equations / Solving
    if act == "solve" or (act == "auto" and parsed is not None and is_eq):
        deg = 1
        if is_eq:
            try:
                deg = Poly(expand(parsed.lhs - parsed.rhs), v).degree()
            except Exception:
                deg = 1

        if deg >= 2:
            r1 = _nz_randint(-6, 6)
            r2 = _nz_randint(-6, 6)
            while r2 == r1:
                r2 = _nz_randint(-6, 6)
            poly_expr = expand((v - r1) * (v - r2))
            roots = sorted([r1, r2])
            return {
                "prompt_latex": rf"{sym_latex(poly_expr)} = 0",
                "instruction": f"Solve the quadratic equation for {var_name}",
                "hint": f"Factor into ({var_name} - r₁)({var_name} - r₂) = 0 or compute the discriminant Δ = b² - 4ac.",
                "answer_latex": ", ".join(str(r) for r in roots),
                "action": "solve",
                "target_var": var_name,
            }

        a = _nz_randint(2, 7)
        root = _nz_randint(-8, 8)
        b = _nz_randint(-12, 12)
        rhs = a * root + b
        lhs = a * v + b
        return {
            "prompt_latex": rf"{sym_latex(lhs)} = {rhs}",
            "instruction": f"Solve the linear equation for {var_name}",
            "hint": f"Move {b:+d} to the right-hand side, then divide both sides by {a}.",
            "answer_latex": str(root),
            "action": "solve",
            "target_var": var_name,
        }

    # 2. Factoring
    if act == "factor":
        r1 = _nz_randint(-6, 6)
        r2 = _nz_randint(-6, 6)
        if random.random() < 0.35:
            # Difference of squares: x^2 - k^2
            k = random.randint(2, 7)
            prob = v**2 - k**2
            ans = factor(prob)
            return {
                "prompt_latex": sym_latex(prob),
                "instruction": "Factor the expression completely",
                "hint": "Use the difference of squares identity: a² − b² = (a − b)(a + b).",
                "answer_latex": sym_latex(ans),
                "action": "factor",
                "target_var": var_name,
            }
        prob = expand((v - r1) * (v - r2))
        ans = factor(prob)
        return {
            "prompt_latex": sym_latex(prob),
            "instruction": "Factor the quadratic expression",
            "hint": f"Find two integers whose product is {r1 * r2} and sum is {-(r1 + r2)}.",
            "answer_latex": sym_latex(ans),
            "action": "factor",
            "target_var": var_name,
        }

    # 3. Expanding
    if act == "expand":
        a = _nz_randint(1, 3)
        b = _nz_randint(-5, 5)
        c = _nz_randint(-5, 5)
        if random.random() < 0.5:
            prob = (a * v + b) ** 2
            hint = "Apply (A + B)² = A² + 2AB + B²."
        else:
            prob = (v + b) * (v + c)
            hint = "Distribute each term in the first factor across the second (FOIL)."
        return {
            "prompt_latex": sym_latex(prob),
            "instruction": "Expand and collect like terms",
            "hint": hint,
            "answer_latex": sym_latex(expand(prob)),
            "action": "expand",
            "target_var": var_name,
        }

    # 4. Differentiation & Integration (trig / exp / polynomial matched!)
    is_integral = act == "integrate" or (parsed is not None and r"\int" in norm)
    has_trig = parsed is not None and (parsed.has(sin) or parsed.has(cos))
    has_exp = parsed is not None and parsed.has(exp)

    if has_trig:
        c = _nz_randint(2, 6)
        k = _nz_randint(2, 4)
        trig_fn = random.choice([sin, cos])
        expr = c * trig_fn(k * v)
        hint = f"Use the Chain Rule / u-substitution with u = {k}{var_name}."
    elif has_exp:
        c = _nz_randint(2, 5)
        k = _nz_randint(2, 4)
        expr = c * exp(k * v)
        hint = f"Remember d/d{var_name}[e^(k{var_name})] = k·e^(k{var_name}) and ∫ e^(k{var_name}) d{var_name} = (1/k)e^(k{var_name})."
    else:
        c1 = _nz_randint(2, 6)
        p1 = random.randint(2, 4)
        c2 = _nz_randint(-7, 7)
        expr = c1 * v**p1 + c2 * v
        hint = f"Apply the Power Rule term-by-term with respect to {var_name}."

    if is_integral:
        ans = simplify(integrate(expr, v))
        return {
            "prompt_latex": rf"\int \left({sym_latex(expr)}\right)\,d{var_name}",
            "instruction": f"Compute the indefinite integral with respect to {var_name} (+ C optional)",
            "hint": hint,
            "answer_latex": sym_latex(ans) + " + C",
            "action": "integrate",
            "target_var": var_name,
        }

    ans = simplify(diff(expr, v))
    return {
        "prompt_latex": rf"\frac{{d}}{{d{var_name}}}\left[{sym_latex(expr)}\right]",
        "instruction": f"Differentiate with respect to {var_name}",
        "hint": hint,
        "answer_latex": sym_latex(ans),
        "action": "diff",
        "target_var": var_name,
    }


def _unwrap_student_expr(stud_parsed):
    """If student wrote `y = <expr>` or `f(x) = <expr>`, extract RHS expression.
    Returns (expr_or_none, error_feedback_or_none).
    """
    if isinstance(stud_parsed, Eq):
        if stud_parsed.rhs == 0:
            return None, "Please enter an expression rather than an equation ending in '= 0'."
        return stud_parsed.rhs, None
    return stud_parsed, None


def _strip_integral_constant(student_latex: str) -> str:
    """Strip trailing arbitrary constant (+ C or + c) before parsing student integrals."""
    return re.sub(r'\s*\+\s*[cC]\s*$', '', student_latex.strip()).strip()


def _check_sync(
    problem_latex: str,
    student_latex: str,
    action: str = "auto",
    target_var: Optional[str] = None,
) -> dict:
    if not SYMPY_OK:
        return {"correct": False, "feedback": "SymPy is unavailable.", "expected_latex": ""}

    prob_norm = _normalise(problem_latex.strip())
    stud_raw = student_latex.strip()
    if not stud_raw:
        return {"correct": False, "feedback": "Please enter an answer first.", "expected_latex": ""}

    prob_parsed = _safe_parse(prob_norm)
    if prob_parsed is None:
        return {"correct": False, "feedback": "Could not parse problem.", "expected_latex": ""}
    prob_parsed = _apply_euler_e(prob_parsed, target_var=target_var)

    var_name = target_var or (sorted(str(s) for s in prob_parsed.free_symbols)[0] if prob_parsed.free_symbols else "x")
    v = Symbol(var_name)
    act = (action or "auto").lower()

    # 1. Solve / Equation grading: accept "3", "x = 3", "2, 3", "x=2, x=3"
    if act == "solve" or isinstance(prob_parsed, Eq):
        sols = solve(prob_parsed, v)
        expected_tex = r",\quad ".join(f"{sym_latex(v)} = {sym_latex(s)}" for s in sols)

        # Parse comma-separated student answers
        pieces = [p.strip() for p in re.split(r'[,;]+', stud_raw) if p.strip()]
        stud_vals = []
        for piece in pieces:
            p_parsed = _safe_parse(_normalise(piece))
            p_parsed = _apply_euler_e(p_parsed, target_var=var_name) if p_parsed is not None else None
            if p_parsed is None:
                return {"correct": False, "feedback": f"Could not parse '{piece}'.", "expected_latex": expected_tex}
            if isinstance(p_parsed, Eq):
                if p_parsed.lhs == v:
                    stud_vals.append(simplify(p_parsed.rhs))
                elif p_parsed.rhs == v:
                    stud_vals.append(simplify(p_parsed.lhs))
                else:
                    return {"correct": False, "feedback": "Write values like '3' or 'x = 3'.", "expected_latex": expected_tex}
            else:
                stud_vals.append(simplify(p_parsed))

        if not stud_vals:
            return {"correct": False, "feedback": "No valid solution parsed.", "expected_latex": expected_tex}

        # Check bijection between student set and expected solution set
        remaining = list(sols)
        all_matched = len(stud_vals) == len(remaining)
        if all_matched:
            for sv in stud_vals:
                idx = next((i for i, rv in enumerate(remaining) if simplify(sv - rv) == 0), None)
                if idx is None:
                    all_matched = False
                    break
                remaining.pop(idx)

        if all_matched:
            return {"correct": True, "feedback": "Exact match! Your solution satisfies the equation.", "expected_latex": expected_tex}
        return {"correct": False, "feedback": "Not quite — check signs or missing roots and try again.", "expected_latex": expected_tex}

    # 2. Integral grading: check d/dx(student) == integrand (handles + C automatically!)
    if act == "integrate" or hasattr(prob_parsed, "limits"):
        integrand = prob_parsed.function if hasattr(prob_parsed, "function") else prob_parsed
        expected = simplify(integrate(integrand, v))
        expected_tex = sym_latex(expected) + " + C"

        cleaned_stud = _strip_integral_constant(stud_raw)
        stud_parsed = _safe_parse(_normalise(cleaned_stud))
        stud_parsed = _apply_euler_e(stud_parsed, target_var=var_name) if stud_parsed is not None else None
        if stud_parsed is None:
            return {"correct": False, "feedback": "Could not parse your antiderivative.", "expected_latex": expected_tex}

        stud_expr, unwrap_err = _unwrap_student_expr(stud_parsed)
        if unwrap_err:
            return {"correct": False, "feedback": unwrap_err, "expected_latex": expected_tex}

        if simplify(diff(stud_expr, v) - integrand) == 0:
            return {"correct": True, "feedback": "Correct antiderivative! Differentiating your answer recovers the integrand.", "expected_latex": expected_tex}
        return {"correct": False, "feedback": "Differentiating your answer doesn't match the integrand yet.", "expected_latex": expected_tex}

    # 3. Derivative / Factor / Expand / Simplify
    if act == "diff" or hasattr(prob_parsed, "expr"):
        inner = prob_parsed.expr if hasattr(prob_parsed, "expr") else prob_parsed
        expected = simplify(diff(inner, v))
    elif act == "factor":
        expected = factor(prob_parsed)
    elif act == "expand":
        expected = expand(prob_parsed)
    else:
        expected = simplify(prob_parsed)

    expected_tex = sym_latex(expected)
    stud_parsed = _safe_parse(_normalise(stud_raw))
    stud_parsed = _apply_euler_e(stud_parsed, target_var=var_name) if stud_parsed is not None else None
    if stud_parsed is None:
        return {"correct": False, "feedback": "Could not parse your LaTeX answer.", "expected_latex": expected_tex}

    stud_expr, unwrap_err = _unwrap_student_expr(stud_parsed)
    if unwrap_err:
        return {"correct": False, "feedback": unwrap_err, "expected_latex": expected_tex}

    if isinstance(expected, Eq) or isinstance(stud_expr, Eq):
        return {"correct": False, "feedback": "Please enter a single expression matching the question format.", "expected_latex": expected_tex}

    if simplify(stud_expr - expected) != 0:
        return {"correct": False, "feedback": "Algebraically not equivalent to the expected result.", "expected_latex": expected_tex}

    if act == "factor" and stud_expr.is_Add and not expected.is_Add:
        return {"correct": False, "feedback": "Equivalent expression, but make sure it is written in factored form!", "expected_latex": expected_tex}

    return {"correct": True, "feedback": "Correct! Algebraically verified by SymPy.", "expected_latex": expected_tex}


def generate_similar_problem(latex: str, action: str = "auto", target_var: Optional[str] = None) -> dict:
    """Generate a similar practice problem safely within SOLVER_TIMEOUT."""
    future = _SOLVER_EXECUTOR.submit(_generate_sync, latex, action, target_var)
    return future.result(timeout=SOLVER_TIMEOUT)


def check_practice_answer(
    problem_latex: str,
    student_latex: str,
    action: str = "auto",
    target_var: Optional[str] = None,
) -> dict:
    """Symbolically grade a student's practice answer within SOLVER_TIMEOUT."""
    future = _SOLVER_EXECUTOR.submit(_check_sync, problem_latex, student_latex, action, target_var)
    return future.result(timeout=SOLVER_TIMEOUT)
