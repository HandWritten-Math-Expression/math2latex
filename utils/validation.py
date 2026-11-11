"""
LaTeX mathematical validation utilities using SymPy.

Checks:
1. Syntax validity: Whether a generated LaTeX string can be parsed into a mathematical expression.
2. Semantic / Mathematical equivalence: Checks whether two LaTeX expressions
   are mathematically equivalent (e.g. `x + y` and `y + x`, `\frac{2}{4}` and `\frac{1}{2}`).
   Falls back gracefully to canonical normalization comparison if antlr4-python3-runtime
   is not installed.
"""

import re
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Try importing sympy's parse_latex
_LATEX_PARSER_AVAILABLE = False
try:
    from sympy.parsing.latex import parse_latex
    import sympy
    # Quick probe to see if antlr4 runtime is present
    try:
        _probe = parse_latex("1 + 1")
        _LATEX_PARSER_AVAILABLE = True
    except Exception:
        _LATEX_PARSER_AVAILABLE = False
except ImportError:
    _LATEX_PARSER_AVAILABLE = False


def check_bracket_balance(latex_str: str) -> bool:
    """Checks whether braces, brackets, and parentheses are balanced."""
    stack = []
    pairs = {"{": "}", "[": "]", "(": ")"}
    for char in latex_str:
        if char in pairs:
            stack.append(pairs[char])
        elif char in pairs.values():
            if not stack or stack[-1] != char:
                return False
            stack.pop()
    return len(stack) == 0


def is_valid_latex(latex_str: str) -> bool:
    """Checks if a LaTeX string has basic syntax validity.

    Validates:
    - Balanced braces, brackets, and parentheses
    - Non-empty
    - If SymPy's parse_latex is available, verifies parseability.
    """
    cleaned = latex_str.strip()
    if not cleaned:
        return False

    if not check_bracket_balance(cleaned):
        return False

    if _LATEX_PARSER_AVAILABLE:
        try:
            parse_latex(cleaned)
            return True
        except Exception:
            return False

    return True


def are_expressions_equivalent(
    expr1_latex: str,
    expr2_latex: str,
    timeout_sec: float = 2.0,
) -> bool:
    """Tests if two LaTeX strings represent mathematically equivalent expressions.

    Uses SymPy to simplify (expr1 - expr2) == 0.
    If SymPy antlr4 is unavailable or parsing fails, falls back to stripped comparison.

    Args:
        expr1_latex: First LaTeX string.
        expr2_latex: Second LaTeX string.
        timeout_sec: Maximum time to spend on simplification.

    Returns:
        bool indicating mathematical equivalence.
    """
    s1 = expr1_latex.strip()
    s2 = expr2_latex.strip()

    # Exact string match is always equivalent
    if s1 == s2:
        return True

    if not _LATEX_PARSER_AVAILABLE:
        # Canonical string fallback
        from data.normalize_latex import normalize_latex
        return normalize_latex(s1) == normalize_latex(s2)

    try:
        parsed1 = parse_latex(s1)
        parsed2 = parse_latex(s2)
        diff = sympy.simplify(parsed1 - parsed2)
        return diff == 0
    except Exception:
        # Fall back to normalized string equality on parse failure
        from data.normalize_latex import normalize_latex
        return normalize_latex(s1) == normalize_latex(s2)


def compute_sympy_accuracy(
    predictions: list,
    targets: list,
) -> float:
    """Computes SymPy mathematical equivalence accuracy over a list of samples.

    Args:
        predictions: List of predicted LaTeX strings.
        targets: List of ground-truth LaTeX strings.

    Returns:
        Float score in [0.0, 1.0].
    """
    if not predictions:
        return 0.0

    matches = sum(
        1 for pred, tgt in zip(predictions, targets)
        if are_expressions_equivalent(pred, tgt)
    )
    return matches / len(predictions)

