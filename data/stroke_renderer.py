"""
Stroke renderer for Math2LaTeX.

Converts stroke data (list of (x, y) coordinate arrays) into grayscale images.
Height-normalized, variable width, configurable line thickness.

This exact function is used in both training and serving (FastAPI).
The React canvas sends raw strokes → the backend runs the same
render path → same distribution as training data.
"""

import numpy as np
from PIL import Image, ImageDraw
from typing import List, Tuple, Optional


def shift_to_origin(strokes: List[np.ndarray]) -> List[np.ndarray]:
    """Shift all strokes so the bounding box starts at (0, 0).
    
    Args:
        strokes: List of stroke arrays, each (N_i, 2).
        
    Returns:
        Shifted strokes.
    """
    if not strokes:
        return strokes
    
    all_points = np.concatenate(strokes, axis=0)
    min_x, min_y = all_points.min(axis=0)
    
    return [s - np.array([min_x, min_y], dtype=np.float32) for s in strokes]


def scale_to_height(
    strokes: List[np.ndarray],
    target_height: int,
) -> List[np.ndarray]:
    """Scale strokes to fit a target height, preserving aspect ratio.
    
    Args:
        strokes: List of stroke arrays (already shifted to origin).
        target_height: Target height in pixels.
        
    Returns:
        Scaled strokes.
    """
    if not strokes:
        return strokes
    
    all_points = np.concatenate(strokes, axis=0)
    max_y = all_points[:, 1].max()
    
    if max_y < 1e-6:
        # Degenerate case: all points on the same y — scale by x instead
        max_x = all_points[:, 0].max()
        if max_x < 1e-6:
            return strokes
        scale = target_height / max_x
    else:
        scale = target_height / max_y
    
    return [s * scale for s in strokes]


def compute_width(strokes: List[np.ndarray]) -> int:
    """Compute the width needed to contain all strokes.
    
    Args:
        strokes: Scaled strokes.
        
    Returns:
        Width in pixels (integer).
    """
    if not strokes:
        return 1
    
    all_points = np.concatenate(strokes, axis=0)
    return int(np.ceil(all_points[:, 0].max())) + 1


def rasterize(
    strokes: List[np.ndarray],
    height: int,
    width: int,
    line_px: float = 2.0,
    pad: int = 8,
) -> np.ndarray:
    """Rasterize strokes into a grayscale image.
    
    Args:
        strokes: Scaled stroke arrays.
        height: Image height (before padding).
        width: Image width (before padding).
        line_px: Line width in pixels.
        pad: Padding in pixels on all sides.
        
    Returns:
        Grayscale image as np.ndarray of shape (H+2*pad, W+2*pad), uint8.
        Black ink on white background (0 = ink, 255 = background).
    """
    img_h = height + 2 * pad
    img_w = width + 2 * pad
    
    # White background
    img = Image.new("L", (img_w, img_h), 255)
    draw = ImageDraw.Draw(img)
    
    for stroke in strokes:
        if len(stroke) < 2:
            # Single point — draw a dot
            if len(stroke) == 1:
                x = float(stroke[0][0]) + pad
                y = float(stroke[0][1]) + pad
                r = max(1, line_px / 2)
                draw.ellipse(
                    [x - r, y - r, x + r, y + r],
                    fill=0,
                )
            continue
        
        # Draw connected line segments
        points = [(float(x) + pad, float(y) + pad) for x, y in stroke]
        draw.line(points, fill=0, width=max(1, int(round(line_px))))
        
        # Draw circles at each point for smoother joins
        r = max(0.5, line_px / 2)
        for x, y in points:
            draw.ellipse(
                [x - r, y - r, x + r, y + r],
                fill=0,
            )
    
    return np.array(img, dtype=np.uint8)


def render(
    strokes: List[np.ndarray],
    height: int = 128,
    line_frac: float = 0.02,
    pad: int = 8,
) -> np.ndarray:
    """Full render pipeline: normalize → scale → rasterize.
    
    This is THE canonical render function used in training and serving.
    
    Order matters:
    1. Shift strokes to origin
    2. Scale to target height (keep aspect ratio)
    3. Rasterize with proportional line width
    
    Augmentation happens BETWEEN steps 2 and 3 (in augmentation.py),
    so jitter is a fraction of height, not raw pixels.
    
    Args:
        strokes: Raw strokes, list of (N_i, 2) arrays.
        height: Target height in pixels (hyperparameter, start at 128).
        line_frac: Line width as a fraction of height.
        pad: Padding in pixels.
        
    Returns:
        Grayscale image as np.ndarray, shape (H, W), uint8.
        H = height + 2*pad, W = variable + 2*pad.
    """
    if not strokes or all(len(s) == 0 for s in strokes):
        # Degenerate: return a small blank image
        return np.full((height + 2 * pad, 32 + 2 * pad), 255, dtype=np.uint8)
    
    strokes = shift_to_origin(strokes)
    strokes = scale_to_height(strokes, height)
    width = compute_width(strokes)
    line_px = line_frac * height
    
    return rasterize(strokes, height, width, line_px=line_px, pad=pad)


def check_y_axis(
    strokes: List[np.ndarray],
    source: str = "inkml",
) -> List[np.ndarray]:
    """Flip y-axis if needed.
    
    InkML typically has y increasing downward (screen coordinates).
    If a source has y increasing upward (math coordinates), flip it.
    
    Check this once by eyeballing renders from each source
    (InkML vs React canvas). If both use screen coordinates, this is a no-op.
    
    Args:
        strokes: Raw strokes.
        source: "inkml" or "canvas". Currently both use screen coords.
        
    Returns:
        Strokes with correct y orientation.
    """
    # Both InkML and HTML Canvas use y-down (screen coordinates).
    # If you find a source with y-up, flip here:
    # all_points = np.concatenate(strokes, axis=0)
    # max_y = all_points[:, 1].max()
    # return [np.column_stack([s[:, 0], max_y - s[:, 1]]) for s in strokes]
    
    return strokes
