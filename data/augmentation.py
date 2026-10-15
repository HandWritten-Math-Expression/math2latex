"""
Stroke-level augmentation for Math2LaTeX.

All augmentations operate on raw stroke coordinate arrays BEFORE
rasterization. This avoids pixel-level artifacts (blurring, aliasing)
and lets us simulate real handwriting variation more naturally.

Augmentation is applied after height normalization but before rasterization:
    strokes = shift_to_origin(strokes)
    strokes = scale_to_height(strokes, height)
    strokes = augment_strokes(strokes, height)   # ← here
    image = rasterize(strokes, ...)

Jitter magnitudes are fractions of height so they mean the same thing
regardless of the expression's absolute size.
"""

import numpy as np
from typing import List, Optional
import random


def jitter_points(
    strokes: List[np.ndarray],
    sigma_frac: float = 0.01,
    height: float = 128.0,
) -> List[np.ndarray]:
    """Add small random offsets to each point.
    
    Args:
        strokes: List of (N_i, 2) arrays (already height-scaled).
        sigma_frac: Jitter std as a fraction of height.
        height: The target render height (for scaling sigma).
        
    Returns:
        Jittered strokes.
    """
    sigma = sigma_frac * height
    return [
        s + np.random.normal(0, sigma, s.shape).astype(np.float32)
        for s in strokes
    ]


def random_rotate(
    strokes: List[np.ndarray],
    max_deg: float = 5.0,
) -> List[np.ndarray]:
    """Rotate all strokes by a small random angle around the centroid.
    
    Args:
        strokes: Stroke arrays.
        max_deg: Maximum rotation in degrees.
        
    Returns:
        Rotated strokes.
    """
    angle = np.random.uniform(-max_deg, max_deg)
    theta = np.radians(angle)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
    
    # Rotate around the centroid of all points
    all_points = np.concatenate(strokes, axis=0)
    centroid = all_points.mean(axis=0)
    
    return [
        (s - centroid) @ rot.T + centroid
        for s in strokes
    ]


def random_scale(
    strokes: List[np.ndarray],
    scale_range: tuple = (0.9, 1.1),
) -> List[np.ndarray]:
    """Apply uniform random scale.
    
    Args:
        strokes: Stroke arrays.
        scale_range: (min_scale, max_scale).
        
    Returns:
        Scaled strokes.
    """
    scale = np.random.uniform(*scale_range)
    return [s * scale for s in strokes]


def random_anisotropic_scale(
    strokes: List[np.ndarray],
    x_range: tuple = (0.9, 1.1),
    y_range: tuple = (0.95, 1.05),
) -> List[np.ndarray]:
    """Apply different random scales to x and y axes.
    
    Simulates variation in writing width vs height.
    
    Args:
        strokes: Stroke arrays.
        x_range: Scale range for x axis.
        y_range: Scale range for y axis.
        
    Returns:
        Scaled strokes.
    """
    sx = np.random.uniform(*x_range)
    sy = np.random.uniform(*y_range)
    scale = np.array([sx, sy], dtype=np.float32)
    return [s * scale for s in strokes]


def random_shear(
    strokes: List[np.ndarray],
    max_shear: float = 0.1,
) -> List[np.ndarray]:
    """Apply random horizontal shear.
    
    Args:
        strokes: Stroke arrays.
        max_shear: Maximum shear factor.
        
    Returns:
        Sheared strokes.
    """
    shear = np.random.uniform(-max_shear, max_shear)
    shear_matrix = np.array(
        [[1.0, shear], [0.0, 1.0]], dtype=np.float32
    )
    return [s @ shear_matrix.T for s in strokes]


def vary_thickness(
    strokes: List[np.ndarray],
    base_line_frac: float = 0.02,
    variation: float = 0.5,
) -> float:
    """Return a randomly varied line thickness.
    
    This doesn't modify strokes — it returns a modified line_frac
    to pass to the renderer.
    
    Args:
        strokes: Unused (signature kept for pipeline consistency).
        base_line_frac: Base line width as fraction of height.
        variation: Fractional variation (0.5 = ±50% of base).
        
    Returns:
        Modified line_frac value.
    """
    factor = np.random.uniform(1.0 - variation, 1.0 + variation)
    return base_line_frac * factor


def random_point_dropout(
    strokes: List[np.ndarray],
    p: float = 0.05,
    min_points: int = 3,
) -> List[np.ndarray]:
    """Randomly drop points from strokes.
    
    Simulates faster/sloppier writing. Never drops below min_points
    per stroke to keep the stroke meaningful.
    
    Args:
        strokes: Stroke arrays.
        p: Probability of dropping each point.
        min_points: Minimum points to keep per stroke.
        
    Returns:
        Strokes with some points removed.
    """
    result = []
    for s in strokes:
        if len(s) <= min_points:
            result.append(s)
            continue
        
        mask = np.random.random(len(s)) > p
        # Always keep first and last point
        mask[0] = True
        mask[-1] = True
        
        filtered = s[mask]
        if len(filtered) < min_points:
            # Keep original if too many were dropped
            result.append(s)
        else:
            result.append(filtered)
    
    return result


def coarser_sampling(
    strokes: List[np.ndarray],
    keep_frac: float = 0.7,
    min_points: int = 3,
) -> List[np.ndarray]:
    """Subsample points to simulate coarser input (e.g., mouse vs pen).
    
    Mouse input typically has fewer, more widely spaced points than
    a pen tablet. This augmentation helps the model handle both.
    
    Args:
        strokes: Stroke arrays.
        keep_frac: Fraction of points to keep.
        min_points: Minimum points per stroke.
        
    Returns:
        Subsampled strokes.
    """
    result = []
    for s in strokes:
        n = len(s)
        if n <= min_points:
            result.append(s)
            continue
        
        n_keep = max(min_points, int(n * keep_frac))
        indices = np.linspace(0, n - 1, n_keep, dtype=int)
        result.append(s[indices])
    
    return result


def augment_strokes(
    strokes: List[np.ndarray],
    height: float = 128.0,
    p: float = 0.8,
    line_frac: float = 0.02,
) -> tuple:
    """Full augmentation pipeline.
    
    Returns augmented strokes and a (possibly modified) line_frac.
    Each transform is applied with independent probability.
    
    Args:
        strokes: Height-scaled strokes.
        height: Render height (for scaling jitter).
        p: Overall probability of applying augmentation.
        line_frac: Base line width as fraction of height.  Passed through
            (and optionally varied) so the caller's configured value is
            respected rather than hard-coded.
        
    Returns:
        (augmented_strokes, line_frac) tuple.
    """
    if random.random() > p:
        return strokes, line_frac
    
    # Apply transforms with individual probabilities
    if random.random() < 0.7:
        strokes = jitter_points(strokes, sigma_frac=0.01, height=height)
    
    if random.random() < 0.5:
        strokes = random_rotate(strokes, max_deg=5.0)
    
    if random.random() < 0.3:
        strokes = random_anisotropic_scale(strokes)
    
    if random.random() < 0.2:
        strokes = random_shear(strokes, max_shear=0.1)
    
    if random.random() < 0.3:
        strokes = random_point_dropout(strokes, p=0.05)
    
    if random.random() < 0.2:
        strokes = coarser_sampling(strokes, keep_frac=0.7)
    
    if random.random() < 0.5:
        line_frac = vary_thickness(strokes, base_line_frac=line_frac, variation=0.4)
    
    return strokes, line_frac

