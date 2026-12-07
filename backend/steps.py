"""
Step-by-step explanation generator for Math2LaTeX SymPy CAS.

Produces clean, pedagogically structured steps (title, plain-English
explanation, and intermediate LaTeX) for:
- Integration (via sympy.integrals.manualintegrate rule trees)
- Differentiation (via recursive calculus rule traversal)
- Equation solving (linear, quadratic formula/discriminant, general)
- Simplification & Factoring (including irreducible polynomial explanations)
- Continuity & Differentiability domain analysis
"""

from typing import List, Optional, Tuple
import sympy as sp
from sympy import (
    latex as sym_latex,
    simplify,
    expand,
    factor,
    together,
    diff,
    solve,
    limit,
    fraction,
    Poly,
    Symbol,
    Eq,
    Abs,
    Pow,
    Add,
    Mul,
    S,
    oo,
    sin,
    cos,
    tan,
    cot,
    sec,
    csc,
    exp,
    log,
    asin,
    acos,
    atan,
)
from sympy.integrals.manualintegrate import (
    integral_steps,
    AddRule,
    AlternativeRule,
    ConstantRule,
    ConstantTimesRule,
    PartsRule,
    CyclicPartsRule,
    PowerRule,
    ReciprocalRule,
    ExpRule,
    SinRule,
    CosRule,
    Sec2Rule,
    Csc2Rule,
    SecTanRule,
    CscCotRule,
    ArctanRule,
    ArcsinRule,
    RewriteRule,
    URule,
    CompleteSquareRule,
    TrigSubstitutionRule,
    PiecewiseRule,
    DontKnowRule,
)

MAX_STEPS = 12


def _step(title: str, explanation: str, expr_latex: str) -> dict:
    return {
        "title": title,
        "explanation": explanation,
        "latex": expr_latex,
    }


def _dedupe_and_cap(steps: List[dict], max_steps: int = MAX_STEPS) -> List[dict]:
    """Remove adjacent identical steps and cap list length for readability."""
    cleaned: List[dict] = []
    for st in steps:
        if cleaned and cleaned[-1]["title"] == st["title"] and cleaned[-1]["latex"] == st["latex"]:
            continue
        cleaned.append(st)
        if len(cleaned) >= max_steps:
            break
    return cleaned


def _pretty_u_latex(expr, u_var: Optional[Symbol] = None) -> str:
    """Render SymPy expression replacing internal `_u` dummy symbols with clean `u`."""
    if u_var is not None and str(u_var).startswith("_"):
        clean_sym = Symbol(str(u_var).lstrip("_") or "u")
        expr = expr.subs(u_var, clean_sym)
    return sym_latex(expr)


# ---------------------------------------------------------------------------
# 1. INTEGRATION STEPS
# ---------------------------------------------------------------------------
def _has_dont_know(rule) -> bool:
    """Recursively check whether a manualintegrate rule tree contains DontKnowRule."""
    if isinstance(rule, DontKnowRule):
        return True
    if isinstance(rule, AlternativeRule):
        return all(_has_dont_know(alt) for alt in rule.alternatives)
    for attr in ("substep", "v_step", "second_step"):
        child = getattr(rule, attr, None)
        if child is not None and _has_dont_know(child):
            return True
    for attr in ("substeps", "parts_rules"):
        children = getattr(rule, attr, None)
        if children and any(_has_dont_know(c) for c in children):
            return True
    return False


def _pick_alternative(rule: AlternativeRule):
    for alt in rule.alternatives:
        if not _has_dont_know(alt):
            return alt
    return rule.alternatives[0]


def _walk_integral_rule(rule, steps: List[dict], u_alias: Optional[Symbol] = None) -> None:
    """Walk SymPy manualintegrate Rule tree and append human-readable steps."""
    if len(steps) >= MAX_STEPS - 1:
        return

    if isinstance(rule, AlternativeRule):
        _walk_integral_rule(_pick_alternative(rule), steps, u_alias=u_alias)
        return

    if isinstance(rule, DontKnowRule):
        return

    var = rule.variable
    var_tex = sym_latex(Symbol("u") if (u_alias is not None and var == u_alias) else var)

    if isinstance(rule, AddRule):
        terms_tex = " + ".join(
            rf"\int {_pretty_u_latex(sub.integrand, u_alias)}\,d{var_tex}"
            for sub in rule.substeps
        )
        steps.append(_step(
            "Sum / Linearity Rule",
            "Split the integral across each additive term.",
            terms_tex,
        ))
        for sub in rule.substeps:
            _walk_integral_rule(sub, steps, u_alias=u_alias)
        return

    if isinstance(rule, ConstantTimesRule):
        const_tex = _pretty_u_latex(rule.constant, u_alias)
        other_tex = _pretty_u_latex(rule.other, u_alias)
        # Only log Constant Multiple explicitly if substep is nontrivial or constant != 1/-1
        if not isinstance(rule.substep, (ConstantRule, PowerRule, SinRule, CosRule, ExpRule, ReciprocalRule)):
            steps.append(_step(
                "Constant Multiple Rule",
                f"Factor the constant {const_tex} outside the integral.",
                rf"{const_tex} \int {other_tex}\,d{var_tex}",
            ))
        _walk_integral_rule(rule.substep, steps, u_alias=u_alias)
        return

    if isinstance(rule, RewriteRule):
        steps.append(_step(
            "Rewrite Integrand",
            "Rewrite the integrand into an equivalent trigonometric or algebraic form.",
            rf"\int {_pretty_u_latex(rule.integrand, u_alias)}\,d{var_tex} = \int {_pretty_u_latex(rule.rewritten, u_alias)}\,d{var_tex}",
        ))
        _walk_integral_rule(rule.substep, steps, u_alias=u_alias)
        return

    if isinstance(rule, URule):
        u_func = rule.u_func
        du_expr = diff(u_func, var)
        u_tex = sym_latex(u_func)
        du_tex = sym_latex(du_expr)
        sub_int_tex = _pretty_u_latex(rule.substep.integrand, rule.u_var)
        steps.append(_step(
            "u-Substitution",
            f"Substitute u = {u_tex}, so du = ({du_tex}) d{sym_latex(var)}.",
            rf"u = {u_tex},\quad \int {sub_int_tex}\,du",
        ))
        _walk_integral_rule(rule.substep, steps, u_alias=rule.u_var)
        evaluated = simplify(rule.eval())
        steps.append(_step(
            "Substitute Back",
            f"Replace u with {u_tex} to express the antiderivative in terms of {sym_latex(var)}.",
            sym_latex(evaluated),
        ))
        return

    if isinstance(rule, PartsRule):
        u = rule.u
        dv = rule.dv
        du = simplify(diff(u, var))
        v = simplify(rule.v_step.eval())
        steps.append(_step(
            "Integration by Parts",
            "Use the formula ∫ u dv = u·v − ∫ v du with chosen u and dv.",
            rf"u = {sym_latex(u)},\quad dv = {sym_latex(dv)}\,d{var_tex} \;\implies\; du = {sym_latex(du)}\,d{var_tex},\quad v = {sym_latex(v)}",
        ))
        second_int = rule.second_step.integrand
        # SymPy's PartsRule defines result = u*v - integral(second_step)
        if str(second_int).startswith("-") and (-second_int) != second_int:
            parts_expr_tex = rf"{sym_latex(simplify(u * v))} + \int {sym_latex(-second_int)}\,d{var_tex}"
        else:
            parts_expr_tex = rf"{sym_latex(simplify(u * v))} - \int {sym_latex(second_int)}\,d{var_tex}"
        steps.append(_step(
            "Apply Parts Formula",
            "Substitute u, v, and du into u·v − ∫ v du.",
            parts_expr_tex,
        ))
        _walk_integral_rule(rule.second_step, steps, u_alias=u_alias)
        return

    if isinstance(rule, CyclicPartsRule):
        steps.append(_step(
            "Cyclic Integration by Parts",
            "Repeated integration by parts reproduces the original integral; solve algebraically for I.",
            sym_latex(simplify(rule.eval())),
        ))
        return

    if isinstance(rule, CompleteSquareRule):
        steps.append(_step(
            "Complete the Square",
            "Rewrite the quadratic expression in completed-square form.",
            rf"\int {_pretty_u_latex(rule.rewritten, u_alias)}\,d{var_tex}",
        ))
        _walk_integral_rule(rule.substep, steps, u_alias=u_alias)
        return

    if isinstance(rule, TrigSubstitutionRule):
        steps.append(_step(
            "Trigonometric Substitution",
            f"Use trigonometric substitution {sym_latex(rule.theta)} to eliminate the radical.",
            rf"{sym_latex(rule.func)},\quad \int {sym_latex(rule.rewritten)}\,d{sym_latex(rule.theta)}",
        ))
        _walk_integral_rule(rule.substep, steps, u_alias=u_alias)
        return

    # Elementary / leaf rules
    val_tex = _pretty_u_latex(simplify(rule.eval()), u_alias)
    int_tex = _pretty_u_latex(rule.integrand, u_alias)

    if isinstance(rule, ConstantRule):
        steps.append(_step(
            "Constant Rule",
            "The integral of a constant k with respect to x is k·x.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, PowerRule):
        exp_tex = _pretty_u_latex(rule.exp, u_alias)
        steps.append(_step(
            "Power Rule",
            f"Apply ∫ {var_tex}ⁿ d{var_tex} = {var_tex}^(n+1)/(n+1) with n = {exp_tex}.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, ReciprocalRule):
        steps.append(_step(
            "Reciprocal (Logarithm) Rule",
            "The antiderivative of 1/u is ln|u|.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, ExpRule):
        steps.append(_step(
            "Exponential Rule",
            "Integrate the exponential term directly.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, (SinRule, CosRule, Sec2Rule, Csc2Rule, SecTanRule, CscCotRule)):
        steps.append(_step(
            "Trigonometric Antiderivative",
            "Apply the standard trigonometric antiderivative identity.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, (ArctanRule, ArcsinRule)):
        steps.append(_step(
            "Inverse Trigonometric Rule",
            "Match the rational/radical integrand to the standard inverse trig antiderivative.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))
    elif isinstance(rule, PiecewiseRule):
        steps.append(_step(
            "Piecewise Evaluation",
            "Evaluate the antiderivative separately on each valid parameter branch.",
            val_tex,
        ))
    else:
        steps.append(_step(
            "Integrate Term",
            "Evaluate the standard antiderivative.",
            rf"\int {int_tex}\,d{var_tex} = {val_tex}",
        ))


def steps_for_integrate(
    expr,
    var: Symbol,
    final_result,
    is_definite: bool = False,
    lower=None,
    upper=None,
) -> List[dict]:
    """Generate step-by-step explanation for an indefinite or definite integral."""
    steps: List[dict] = []
    if is_definite and lower is not None and upper is not None:
        steps.append(_step(
            "Set Up Definite Integral",
            f"Find the antiderivative of the integrand with respect to {sym_latex(var)}, then evaluate from {sym_latex(lower)} to {sym_latex(upper)}.",
            rf"\int_{{{sym_latex(lower)}}}^{{{sym_latex(upper)}}} {sym_latex(expr)}\,d{sym_latex(var)}",
        ))
    else:
        steps.append(_step(
            "Set Up Indefinite Integral",
            f"Integrate the expression with respect to {sym_latex(var)}.",
            rf"\int {sym_latex(expr)}\,d{sym_latex(var)}",
        ))

    try:
        rule = integral_steps(expr, var)
        if _has_dont_know(rule):
            steps.append(_step(
                "Symbolic Integration",
                "Applied SymPy's symbolic Risch/hypergeometric integration algorithm.",
                sym_latex(final_result) + ("" if is_definite else " + C"),
            ))
        else:
            _walk_integral_rule(rule, steps)
    except Exception:
        steps.append(_step(
            "Symbolic Integration",
            "Evaluated antiderivative symbolically.",
            sym_latex(final_result) + ("" if is_definite else " + C"),
        ))

    if is_definite and lower is not None and upper is not None:
        try:
            antideriv = simplify(sp.integrate(expr, var))
            steps.append(_step(
                "Fundamental Theorem of Calculus",
                f"Evaluate the antiderivative F({sym_latex(upper)}) − F({sym_latex(lower)}).",
                rf"\Big[{sym_latex(antideriv)}\Big]_{{{sym_latex(lower)}}}^{{{sym_latex(upper)}}} = {sym_latex(final_result)}",
            ))
        except Exception:
            steps.append(_step("Final Value", "Evaluated definite integral bounds.", sym_latex(final_result)))
    else:
        steps.append(_step(
            "Combine & Add Constant",
            "Simplify the final antiderivative and include the arbitrary constant of integration C.",
            sym_latex(final_result) + " + C",
        ))

    return _dedupe_and_cap(steps)


# ---------------------------------------------------------------------------
# 2. DIFFERENTIATION STEPS
# ---------------------------------------------------------------------------
_DIFF_NAMES = {
    sin: ("Sine Rule", r"\cos"),
    cos: ("Cosine Rule", r"-\sin"),
    tan: ("Tangent Rule", r"\sec^{2}"),
    cot: ("Cotangent Rule", r"-\csc^{2}"),
    sec: ("Secant Rule", r"\sec \tan"),
    csc: ("Cosecant Rule", r"-\csc \cot"),
    exp: ("Exponential Rule", r"e^{u}"),
    log: ("Logarithm Rule", r"1/u"),
    asin: ("Inverse Sine Rule", r"1/\sqrt{1-u^2}"),
    acos: ("Inverse Cosine Rule", r"-1/\sqrt{1-u^2}"),
    atan: ("Inverse Tangent Rule", r"1/(1+u^2)"),
}


def _split_quotient(expr: Mul) -> Optional[Tuple[sp.Expr, sp.Expr]]:
    """If Mul represents num / denom cleanly, return (num, denom)."""
    num, den = fraction(expr)
    if den != 1:
        return num, den
    return None


def _walk_diff(expr, var: Symbol, steps: List[dict]) -> None:
    if len(steps) >= MAX_STEPS - 1:
        return

    v_tex = sym_latex(var)

    if var not in expr.free_symbols:
        steps.append(_step(
            "Constant Rule",
            f"The derivative of a constant with respect to {v_tex} is 0.",
            rf"\frac{{d}}{{d{v_tex}}}\left({sym_latex(expr)}\right) = 0",
        ))
        return

    if expr == var:
        steps.append(_step(
            "Identity / Power Rule",
            f"The derivative of {v_tex} with respect to itself is 1.",
            rf"\frac{{d}}{{d{v_tex}}}({v_tex}) = 1",
        ))
        return

    if isinstance(expr, Add):
        parts = [rf"\frac{{d}}{{d{v_tex}}}\left({sym_latex(arg)}\right)" for arg in expr.args]
        steps.append(_step(
            "Sum / Difference Rule",
            "Differentiate each term individually and sum the results.",
            " + ".join(parts),
        ))
        for arg in expr.args:
            if var in arg.free_symbols:
                _walk_diff(arg, var, steps)
        return

    if isinstance(expr, Mul):
        coeff, rest = expr.as_coeff_Mul()
        if coeff != 1:
            steps.append(_step(
                "Constant Multiple Rule",
                f"Factor the constant {sym_latex(coeff)} out of the derivative.",
                rf"{sym_latex(coeff)} \cdot \frac{{d}}{{d{v_tex}}}\left({sym_latex(rest)}\right)",
            ))
            _walk_diff(rest, var, steps)
            return

        quot = _split_quotient(expr)
        if quot is not None and var in quot[1].free_symbols and var in quot[0].free_symbols:
            u, v = quot
            du, dv = simplify(diff(u, var)), simplify(diff(v, var))
            steps.append(_step(
                "Quotient Rule",
                "Apply (u/v)' = (u'·v − u·v') / v².",
                rf"\frac{{({sym_latex(du)})({sym_latex(v)}) - ({sym_latex(u)})({sym_latex(dv)})}}{{({sym_latex(v)})^{{2}}}}",
            ))
            return

        var_factors = [a for a in expr.args if var in a.free_symbols]
        if len(var_factors) >= 2:
            u = var_factors[0]
            v = Mul(*var_factors[1:])
            du, dv = simplify(diff(u, var)), simplify(diff(v, var))
            steps.append(_step(
                "Product Rule",
                "Apply (u·v)' = u'·v + u·v' to the multiplied factors.",
                rf"({sym_latex(du)})({sym_latex(v)}) + ({sym_latex(u)})({sym_latex(dv)})",
            ))
            return

    if isinstance(expr, Pow):
        base, exponent = expr.as_base_exp()
        if var not in exponent.free_symbols:
            outer = exponent * Pow(base, exponent - 1)
            if base == var:
                steps.append(_step(
                    "Power Rule",
                    f"Bring down exponent {sym_latex(exponent)} and decrease power by 1.",
                    rf"\frac{{d}}{{d{v_tex}}}\left({sym_latex(expr)}\right) = {sym_latex(simplify(outer))}",
                ))
            else:
                inner_d = simplify(diff(base, var))
                steps.append(_step(
                    "Chain & Power Rule",
                    f"Differentiate outer power with u = {sym_latex(base)}, then multiply by u' = {sym_latex(inner_d)}.",
                    rf"\left({sym_latex(outer)}\right) \cdot \frac{{d}}{{d{v_tex}}}\left({sym_latex(base)}\right) = \left({sym_latex(outer)}\right)\left({sym_latex(inner_d)}\right)",
                ))
                _walk_diff(base, var, steps)
            return
        elif var not in base.free_symbols:
            inner_d = simplify(diff(exponent, var))
            res = simplify(diff(expr, var))
            steps.append(_step(
                "Exponential & Chain Rule",
                f"Use d/d{v_tex}[aᵘ] = aᵘ · ln(a) · u'.",
                sym_latex(res) if exponent == var else rf"{sym_latex(expr)} \ln({sym_latex(base)}) \cdot ({sym_latex(inner_d)})",
            ))
            return

    func_cls = type(expr)
    if func_cls in _DIFF_NAMES and len(expr.args) == 1:
        arg = expr.args[0]
        rule_title, _ = _DIFF_NAMES[func_cls]
        outer_deriv = simplify(diff(func_cls(Symbol("_u")), Symbol("_u")).subs(Symbol("_u"), arg))
        if arg == var:
            steps.append(_step(
                rule_title,
                f"Apply the standard derivative rule for {func_cls.__name__}({v_tex}).",
                rf"\frac{{d}}{{d{v_tex}}}\left({sym_latex(expr)}\right) = {sym_latex(outer_deriv)}",
            ))
        else:
            inner_d = simplify(diff(arg, var))
            steps.append(_step(
                f"Chain Rule ({rule_title})",
                f"Differentiate the outer function at u = {sym_latex(arg)}, then multiply by u' = {sym_latex(inner_d)}.",
                rf"\left({sym_latex(outer_deriv)}\right) \cdot \left({sym_latex(inner_d)}\right)",
            ))
            _walk_diff(arg, var, steps)
        return

    steps.append(_step(
        "Symbolic Differentiation",
        f"Differentiate with respect to {v_tex}.",
        sym_latex(simplify(diff(expr, var))),
    ))


def steps_for_diff(expr, var: Symbol, final_result) -> List[dict]:
    """Generate step-by-step explanation for differentiating `expr` w.r.t. `var`."""
    v_tex = sym_latex(var)
    steps: List[dict] = [
        _step(
            "Set Up Derivative",
            f"Differentiate the expression with respect to {v_tex}.",
            rf"\frac{{d}}{{d{v_tex}}}\left[{sym_latex(expr)}\right]",
        )
    ]
    try:
        _walk_diff(expr, var, steps)
    except Exception:
        pass
    steps.append(_step(
        "Simplify Result",
        "Combine coefficients and simplify the final derivative.",
        sym_latex(final_result),
    ))
    return _dedupe_and_cap(steps)


# ---------------------------------------------------------------------------
# 3. EQUATION SOLVING STEPS
# ---------------------------------------------------------------------------
def steps_for_solve(eq: Eq, var: Symbol, solutions: list) -> List[dict]:
    """Generate algebraic steps for solving Eq(lhs, rhs) for `var`."""
    steps: List[dict] = [
        _step(
            "Original Equation",
            f"Solve the equation for {sym_latex(var)}.",
            sym_latex(eq),
        )
    ]
    expr = simplify(eq.lhs - eq.rhs)
    if eq.rhs != 0:
        steps.append(_step(
            "Standard Form",
            "Move all terms to the left-hand side so the right-hand side equals 0.",
            rf"{sym_latex(expr)} = 0",
        ))

    try:
        poly = Poly(expand(expr), var)
        deg = poly.degree()
        coeffs = poly.all_coeffs()

        if deg == 1:
            a, b = coeffs
            steps.append(_step(
                "Isolate Variable Term",
                f"Move the constant term {sym_latex(b)} to the right-hand side.",
                rf"{sym_latex(a * var)} = {sym_latex(-b)}",
            ))
            if a != 1:
                steps.append(_step(
                    "Divide by Coefficient",
                    f"Divide both sides by {sym_latex(a)}.",
                    rf"{sym_latex(var)} = \frac{{{sym_latex(-b)}}}{{{sym_latex(a)}}} = {sym_latex(simplify(-b / a))}",
                ))
        elif deg == 2:
            a, b, c = coeffs
            disc = simplify(b**2 - 4 * a * c)
            steps.append(_step(
                "Identify Quadratic Coefficients",
                f"Recognize quadratic form a{sym_latex(var)}² + b{sym_latex(var)} + c = 0.",
                rf"a = {sym_latex(a)},\quad b = {sym_latex(b)},\quad c = {sym_latex(c)}",
            ))
            steps.append(_step(
                "Compute Discriminant",
                "Evaluate Δ = b² − 4ac to determine the nature of the roots.",
                rf"\Delta = ({sym_latex(b)})^{{2}} - 4({sym_latex(a)})({sym_latex(c)}) = {sym_latex(disc)}",
            ))
            steps.append(_step(
                "Apply Quadratic Formula",
                f"Substitute a, b, and Δ into {sym_latex(var)} = (−b ± √Δ) / (2a).",
                rf"{sym_latex(var)} = \frac{{{sym_latex(-b)} \pm \sqrt{{{sym_latex(disc)}}}}}{{{sym_latex(2 * a)}}}",
            ))
        elif deg >= 3:
            fact = factor(expr)
            if fact != expr:
                steps.append(_step(
                    "Factor Polynomial",
                    "Factor the polynomial and set each factor equal to zero.",
                    rf"{sym_latex(fact)} = 0",
                ))
    except Exception:
        pass

    if solutions:
        parts = [f"{sym_latex(var)} = {sym_latex(s)}" for s in solutions]
        steps.append(_step(
            "Final Solution",
            f"Obtained {len(solutions)} solution(s) for {sym_latex(var)}.",
            r",\quad ".join(parts),
        ))
    else:
        steps.append(_step(
            "No Solution Found",
            f"No closed-form solution found for {sym_latex(var)}.",
            r"\text{No real solution}",
        ))

    return _dedupe_and_cap(steps)


# ---------------------------------------------------------------------------
# 4. SIMPLIFY & FACTOR STEPS
# ---------------------------------------------------------------------------
def steps_for_factor(expr, result) -> List[dict]:
    """Explain polynomial / algebraic factoring or irreducibility."""
    steps: List[dict] = [
        _step("Original Expression", "Inspect the expression for common factors or algebraic identities.", sym_latex(expr))
    ]
    expanded = expand(expr)
    if expanded != expr and expanded != result:
        steps.append(_step("Expand Terms", "Expand into standard polynomial form before factoring.", sym_latex(expanded)))

    if simplify(result - expr) == 0 and str(result) == str(expr):
        steps.append(_step(
            "Irreducible Expression",
            "No non-trivial factors exist over the integers/rationals; the expression is already in irreducible form.",
            sym_latex(result),
        ))
    else:
        steps.append(_step(
            "Factored Form",
            "Express the polynomial as a product of irreducible factors.",
            sym_latex(result),
        ))
    return _dedupe_and_cap(steps)


def steps_for_simplify(expr, result) -> List[dict]:
    """Explain algebraic simplification stages."""
    steps: List[dict] = [
        _step("Original Expression", "Begin with the given expression.", sym_latex(expr))
    ]
    combined = together(expr)
    if combined != expr and combined != result:
        steps.append(_step("Combine Terms", "Combine fractions over a common denominator.", sym_latex(combined)))
    else:
        expanded = expand(expr)
        if expanded != expr and expanded != result:
            steps.append(_step("Expand & Group", "Expand brackets and group like terms.", sym_latex(expanded)))

    steps.append(_step(
        "Simplified Result",
        "Cancel common factors and reduce to simplest canonical form.",
        sym_latex(result),
    ))
    return _dedupe_and_cap(steps)


# ---------------------------------------------------------------------------
# 5. CONTINUITY & DIFFERENTIABILITY STEPS
# ---------------------------------------------------------------------------
def steps_for_expand(expr, result) -> List[dict]:
    """Explain algebraic expansion via distributive property or binomial theorem."""
    steps: List[dict] = [
        _step("Original Expression", "Begin with the factored or grouped expression.", sym_latex(expr))
    ]
    if isinstance(expr, Pow) and expr.exp.is_Integer and int(expr.exp) >= 2:
        n_val = int(expr.exp)
        steps.append(_step(
            "Binomial / Power Expansion",
            f"Multiply {sym_latex(expr.base)} by itself {n_val} times using binomial coefficients.",
            sym_latex(result),
        ))
    elif expr.is_Mul:
        steps.append(_step(
            "Distributive Property",
            "Multiply each term in the first factor across every term in the remaining factors.",
            sym_latex(result),
        ))
    else:
        steps.append(_step(
            "Expand & Collect Like Terms",
            "Remove parentheses and combine coefficients of matching powers.",
            sym_latex(result),
        ))
    return _dedupe_and_cap(steps)


def steps_for_limit(expr, var: Symbol, point, result) -> List[dict]:
    """Explain limit evaluation using direct substitution, indeterminate checks, or L'Hopital's rule."""
    v_tex = sym_latex(var)
    p_tex = sym_latex(point)
    steps: List[dict] = [
        _step(
            "Set Up Limit",
            f"Evaluate the behavior of the expression as {v_tex} approaches {p_tex}.",
            rf"\lim_{{{v_tex} \to {p_tex}}} \left({sym_latex(expr)}\right)",
        )
    ]

    if point in (oo, -oo):
        steps.append(_step(
            "Asymptotic Behavior at Infinity",
            f"Analyze the dominant leading terms as {v_tex} grows without bound toward {p_tex}.",
            sym_latex(result),
        ))
        return _dedupe_and_cap(steps)

    num, den = fraction(expr)
    try:
        den_at_p = simplify(den.subs(var, point)) if den != 1 else S.One
        num_at_p = simplify(num.subs(var, point))
    except Exception:
        den_at_p, num_at_p = S.NaN, S.NaN

    if den != 1 and den_at_p == 0 and num_at_p == 0:
        d_num = simplify(diff(num, var))
        d_den = simplify(diff(den, var))
        steps.append(_step(
            "Indeterminate Form (0 / 0)",
            f"Direct substitution at {v_tex} = {p_tex} yields 0/0. Apply L'Hôpital's rule or cancel common factors.",
            rf"\lim_{{{v_tex} \to {p_tex}}} \frac{{{sym_latex(d_num)}}}{{{sym_latex(d_den)}}}",
        ))
    elif den != 1 and den_at_p == 0:
        steps.append(_step(
            "Denominator Approaches Zero",
            f"Denominator vanishes at {v_tex} = {p_tex} while numerator is {sym_latex(num_at_p)}; examine one-sided asymptotic behavior.",
            sym_latex(result),
        ))
    else:
        try:
            direct = simplify(expr.subs(var, point))
            if direct.is_finite is True:
                steps.append(_step(
                    "Direct Substitution",
                    f"The function is continuous at {v_tex} = {p_tex}; substitute directly.",
                    rf"{sym_latex(expr.subs(var, point))} = {sym_latex(result)}",
                ))
        except Exception:
            pass

    steps.append(_step(
        "Limit Value",
        f"Final limiting value as {v_tex} → {p_tex}.",
        sym_latex(result),
    ))
    return _dedupe_and_cap(steps)


def steps_for_domain(
    expr,
    var_real: Symbol,
    action: str,
    c_dom,
    final_dom,
    d_expr=None,
    non_diff: Optional[List] = None,
) -> List[dict]:
    """Explain domain restrictions for continuity and differentiability."""
    v_tex = sym_latex(var_real)
    steps: List[dict] = [
        _step(
            "Inspect Function",
            f"Analyze real-valued behavior of f({v_tex}) over ℝ.",
            rf"f({v_tex}) = {sym_latex(expr)}",
        )
    ]

    _, den = fraction(expr)
    if den != 1 and var_real in den.free_symbols:
        steps.append(_step(
            "Denominator Constraint",
            "Rational expressions are discontinuous where the denominator equals zero.",
            rf"{sym_latex(den)} \neq 0",
        ))

    if expr.atoms(log):
        steps.append(_step(
            "Logarithm Domain",
            "Logarithm arguments must be strictly positive (> 0).",
            sym_latex(c_dom),
        ))

    steps.append(_step(
        "Continuous Domain",
        f"Points where f({v_tex}) is defined and continuous.",
        sym_latex(c_dom),
    ))

    if action == "differentiability":
        if d_expr is not None:
            steps.append(_step(
                "Compute First Derivative",
                f"Examine where f'({v_tex}) exists and is finite.",
                rf"f'({v_tex}) = {sym_latex(simplify(d_expr))}",
            ))
        if non_diff:
            pts = ", ".join(sym_latex(p) for p in non_diff)
            steps.append(_step(
                "Exclude Sharp Corners / Cusps",
                f"Absolute value vertices cause left and right derivatives to differ at {v_tex} = {pts}.",
                rf"{v_tex} \neq {pts}",
            ))
        steps.append(_step(
            "Differentiable Domain",
            f"Final set of real values where f({v_tex}) is differentiable.",
            sym_latex(final_dom),
        ))

    return _dedupe_and_cap(steps)
