"""
Tests for LaTeX mathematical validation utilities (utils/validation.py).

Covers:
- Bracket and brace balance checker
- Basic validity checking
- Mathematical equivalence and normalization fallbacks
- compute_sympy_accuracy metric
"""

import pytest
from utils.validation import (
    check_bracket_balance,
    is_valid_latex,
    are_expressions_equivalent,
    compute_sympy_accuracy,
)


class TestBracketBalance:
    def test_balanced_brackets(self):
        assert check_bracket_balance("{x + y}") is True
        assert check_bracket_balance("\\frac{1}{2}") is True
        assert check_bracket_balance("([{}])") is True

    def test_unbalanced_brackets(self):
        assert check_bracket_balance("{x + y") is False
        assert check_bracket_balance("\\frac{1}{2") is False
        assert check_bracket_balance("([)]") is False

    def test_empty_string(self):
        assert check_bracket_balance("") is True


class TestIsValidLaTeX:
    def test_valid_latex(self):
        assert is_valid_latex("x + y = z") is True
        assert is_valid_latex("\\frac{a}{b}") is True

    def test_invalid_latex(self):
        assert is_valid_latex("") is False
        assert is_valid_latex("   ") is False
        assert is_valid_latex("{x + y") is False


class TestExpressionEquivalence:
    def test_exact_match(self):
        assert are_expressions_equivalent("x + 1", "x + 1") is True

    def test_canonical_equivalent(self):
        assert are_expressions_equivalent("x  +  1", "x + 1") is True

    def test_different_expressions(self):
        assert are_expressions_equivalent("x + 1", "y + 2") is False


class TestComputeSympyAccuracy:
    def test_accuracy_calculation(self):
        preds = ["x + 1", "a + b", "x"]
        targets = ["x + 1", "a + b", "y"]
        acc = compute_sympy_accuracy(preds, targets)
        assert acc == pytest.approx(2.0 / 3.0)

    def test_empty_lists(self):
        assert compute_sympy_accuracy([], []) == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

