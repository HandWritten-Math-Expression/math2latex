"""
Evaluation metrics for Math2LaTeX.

Implements Expression Recognition Rate (ExpRate) and BLEU score
on normalized LaTeX token sequences.
"""

import logging
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def compute_exprate(
    predictions: List[str],
    targets: List[str],
) -> float:
    """Compute Expression Recognition Rate (exact match).
    
    Both predictions and targets should already be normalized.
    
    Args:
        predictions: List of predicted LaTeX strings.
        targets: List of ground-truth LaTeX strings.
        
    Returns:
        ExpRate as a float in [0, 1].
    """
    assert len(predictions) == len(targets), (
        f"Length mismatch: {len(predictions)} predictions vs {len(targets)} targets"
    )
    
    if not predictions:
        return 0.0
    
    correct = sum(
        1 for pred, tgt in zip(predictions, targets)
        if pred.strip() == tgt.strip()
    )
    return correct / len(predictions)


def _edit_distance(s1: List[str], s2: List[str]) -> int:
    """Compute token-level edit distance (Levenshtein)."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1],  # substitution
                )
    
    return dp[m][n]


def compute_exprate_tolerance(
    predictions: List[str],
    targets: List[str],
    max_errors: int = 1,
) -> float:
    """Compute ExpRate with edit distance tolerance.
    
    A prediction is "correct" if it has ≤ max_errors token-level
    edits from the target.
    
    Args:
        predictions: Predicted LaTeX strings.
        targets: Ground-truth LaTeX strings.
        max_errors: Maximum allowed edit distance.
        
    Returns:
        Tolerant ExpRate as float in [0, 1].
    """
    from data.normalize_latex import tokenize_latex
    
    assert len(predictions) == len(targets)
    
    if not predictions:
        return 0.0
    
    correct = 0
    for pred, tgt in zip(predictions, targets):
        pred_tokens = tokenize_latex(pred)
        tgt_tokens = tokenize_latex(tgt)
        dist = _edit_distance(pred_tokens, tgt_tokens)
        if dist <= max_errors:
            correct += 1
    
    return correct / len(predictions)


def compute_bleu(
    predictions: List[str],
    targets: List[str],
    max_n: int = 4,
) -> float:
    """Compute corpus-level BLEU score on tokenized LaTeX.
    
    Args:
        predictions: Predicted LaTeX strings.
        targets: Ground-truth LaTeX strings.
        max_n: Maximum n-gram order (default 4 for BLEU-4).
        
    Returns:
        BLEU score as float in [0, 1].
    """
    from data.normalize_latex import tokenize_latex
    
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    except ImportError:
        logger.warning("nltk not installed, returning BLEU=0")
        return 0.0
    
    references = []
    hypotheses = []
    
    for pred, tgt in zip(predictions, targets):
        pred_tokens = tokenize_latex(pred)
        tgt_tokens = tokenize_latex(tgt)
        references.append([tgt_tokens])  # corpus_bleu expects list of references
        hypotheses.append(pred_tokens)
    
    # Use smoothing to handle short sequences
    smooth = SmoothingFunction().method1
    
    weights = tuple(1.0 / max_n for _ in range(max_n))
    
    try:
        score = corpus_bleu(
            references,
            hypotheses,
            weights=weights,
            smoothing_function=smooth,
        )
    except (ZeroDivisionError, ValueError):
        score = 0.0
    
    return score


def compute_all_metrics(
    predictions: List[str],
    targets: List[str],
) -> dict:
    """Compute all evaluation metrics.
    
    Args:
        predictions: Predicted LaTeX strings (normalized).
        targets: Ground-truth LaTeX strings (normalized).
        
    Returns:
        Dict with all metric values.
    """
    return {
        "exprate": compute_exprate(predictions, targets),
        "exprate_leq1": compute_exprate_tolerance(predictions, targets, max_errors=1),
        "exprate_leq2": compute_exprate_tolerance(predictions, targets, max_errors=2),
        "exprate_leq3": compute_exprate_tolerance(predictions, targets, max_errors=3),
        "bleu": compute_bleu(predictions, targets),
        "n_samples": len(predictions),
    }
