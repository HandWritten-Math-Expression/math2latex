"""
Handwritten stroke examples for Math2LaTeX.

Provides natural curved handwritten stroke trajectories for:
- Quick testing without drawing manually
- Frontend example gallery buttons
- Mock mode fallback predictions
"""

import math
import random
from typing import Any, Dict, List


def _catmull_rom(pts: List[List[float]], samples_per_seg: int = 6) -> List[List[float]]:
    """Interpolate a polyline via centripetal/uniform Catmull-Rom splines."""
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        return [
            [
                round(x0 + (x1 - x0) * (i / samples_per_seg), 2),
                round(y0 + (y1 - y0) * (i / samples_per_seg), 2),
            ]
            for i in range(samples_per_seg + 1)
        ]
    ext = [pts[0]] + pts + [pts[-1]]
    out: List[List[float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for j in range(samples_per_seg):
            t = j / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append([round(x, 2), round(y, 2)])
    out.append([round(pts[-1][0], 2), round(pts[-1][1], 2)])
    return out


def _humanize(
    strokes: List[List[List[float]]],
    slant: float = 0.14,
    y_ref: float = 35.0,
    seed: int = 42,
) -> List[List[List[float]]]:
    """Apply subtle natural pen slant, baseline variance, and organic flow."""
    rng = random.Random(seed)
    res: List[List[List[float]]] = []
    for s in strokes:
        dy = rng.uniform(-0.7, 0.7)
        pts: List[List[float]] = []
        for idx, (x, y) in enumerate(s):
            nx = x + slant * (y_ref - y) + rng.uniform(-0.22, 0.22)
            ny = y + dy + 0.35 * math.sin(idx * 0.6)
            pts.append([round(nx, 2), round(ny, 2)])
        res.append(pts)
    return res


def _g_x(ox: float, oy: float, w: float = 11.0, h: float = 14.0) -> List[List[List[float]]]:
    s1 = _catmull_rom(
        [[ox, oy + 24], [ox + w * 0.35, oy + 24 + h * 0.35], [ox + w * 0.7, oy + 24 + h * 0.78], [ox + w, oy + 24 + h]],
        4,
    )
    s2 = _catmull_rom(
        [[ox + w * 0.95, oy + 24], [ox + w * 0.55, oy + 24 + h * 0.48], [ox + w * 0.05, oy + 24 + h * 0.95], [ox - 1.0, oy + 24 + h]],
        4,
    )
    return [s1, s2]


def _g_sup_x(ox: float, oy: float) -> List[List[List[float]]]:
    s1 = _catmull_rom([[ox, oy], [ox + 3.2, oy + 4.0], [ox, oy + 8.0]], 4)
    s2 = _catmull_rom([[ox + 7.0, oy], [ox + 3.8, oy + 4.0], [ox + 7.0, oy + 8.0]], 4)
    return [s1, s2]


def _g_sup2(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox, oy + 2], [ox + 5, oy], [ox + 8, oy + 3], [ox + 5, oy + 7], [ox, oy + 10.5], [ox + 5, oy + 10.2], [ox + 10, oy + 10.6]], 3)]


def _g_2(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox, oy + 6], [ox + 6, oy + 1], [ox + 12, oy + 5], [ox + 8, oy + 13], [ox + 1, oy + 22], [ox + 7, oy + 21.5], [ox + 15, oy + 22.5]], 3)]


def _g_4(ox: float, oy: float) -> List[List[List[float]]]:
    s1 = _catmull_rom([[ox + 9, oy + 2], [ox + 4, oy + 12], [ox + 1, oy + 18], [ox + 9, oy + 17.5], [ox + 16, oy + 18.2]], 3)
    s2 = _catmull_rom([[ox + 12.5, oy + 2], [ox + 12.0, oy + 14], [ox + 11.5, oy + 27]], 4)
    return [s1, s2]


def _g_5(ox: float, oy: float) -> List[List[List[float]]]:
    s1 = _catmull_rom([[ox + 13, oy + 2], [ox + 7, oy + 2.4], [ox + 2, oy + 2.2]], 3)
    s2 = _catmull_rom([[ox + 2, oy + 2.2], [ox + 1.5, oy + 12], [ox + 9, oy + 11.5], [ox + 14, oy + 17], [ox + 10, oy + 24], [ox + 2, oy + 23.5], [ox, oy + 21]], 3)
    return [s1, s2]


def _g_minus(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox, oy + 0.6], [ox + 7, oy - 0.3], [ox + 14, oy + 0.4]], 4)]


def _g_plus(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox + 7, oy - 7], [ox + 6.7, oy], [ox + 7.2, oy + 8]], 4),
        _catmull_rom([[ox, oy + 0.5], [ox + 7, oy - 0.2], [ox + 14, oy + 0.3]], 4),
    ]


def _g_eq(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox, oy - 3.5], [ox + 7.5, oy - 4.1], [ox + 15, oy - 3.6]], 4),
        _catmull_rom([[ox + 0.5, oy + 3.8], [ox + 8, oy + 3.2], [ox + 15.5, oy + 3.6]], 4),
    ]


def _g_E(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox + 1, oy], [ox + 0.3, oy + 14], [ox + 0.8, oy + 28]], 4),
        _catmull_rom([[ox + 1, oy + 0.4], [ox + 8, oy - 0.5], [ox + 15, oy + 0.3]], 4),
        _catmull_rom([[ox + 0.5, oy + 14], [ox + 6, oy + 13.4], [ox + 11.5, oy + 14.1]], 4),
        _catmull_rom([[ox + 0.8, oy + 28], [ox + 8, oy + 27.2], [ox + 15.5, oy + 28.2]], 4),
    ]


def _g_m(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox, oy + 24], [ox + 0.4, oy + 31], [ox + 0.2, oy + 38]], 4),
        _catmull_rom([[ox + 0.2, oy + 28], [ox + 4.5, oy + 23.5], [ox + 8.5, oy + 27], [ox + 9.2, oy + 38]], 3),
        _catmull_rom([[ox + 9.2, oy + 28], [ox + 14.0, oy + 23.5], [ox + 18.2, oy + 27], [ox + 19.0, oy + 37.5], [ox + 20.5, oy + 38]], 3),
    ]


def _g_c(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox + 10, oy + 26], [ox + 5, oy + 23.5], [ox + 0.5, oy + 29], [ox + 1.5, oy + 36.5], [ox + 7.5, oy + 38.2], [ox + 12, oy + 36]], 3)]


def _g_y(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox, oy + 24], [ox + 2.5, oy + 31], [ox + 6, oy + 37]], 4),
        _catmull_rom([[ox + 12, oy + 24], [ox + 7, oy + 35], [ox + 2, oy + 45], [ox - 1.5, oy + 49]], 4),
    ]


def _g_sin(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox + 11, oy + 24], [ox + 5, oy + 22], [ox + 0.5, oy + 25.5], [ox + 6, oy + 29.5], [ox + 11.5, oy + 33.5], [ox + 6, oy + 38], [ox, oy + 36]], 3),
        _catmull_rom([[ox + 20, oy + 24], [ox + 19.6, oy + 31], [ox + 20.5, oy + 38]], 4),
        _catmull_rom([[ox + 20, oy + 15.5], [ox + 20.8, oy + 16.5], [ox + 19.8, oy + 17.2]], 3),
        _catmull_rom([[ox + 29, oy + 24], [ox + 28.8, oy + 31], [ox + 29.2, oy + 38]], 4),
        _catmull_rom([[ox + 29, oy + 28], [ox + 34, oy + 23.5], [ox + 39, oy + 27], [ox + 39.5, oy + 37.5], [ox + 41, oy + 38]], 3),
    ]


def _g_lparen(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox + 6, oy + 14], [ox + 1.5, oy + 22], [ox + 0.5, oy + 28], [ox + 2.5, oy + 35], [ox + 6, oy + 41]], 3)]


def _g_rparen(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox, oy + 14], [ox + 4, oy + 22], [ox + 5, oy + 28], [ox + 3.5, oy + 35], [ox, oy + 41]], 3)]


def _g_e(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox + 1.5, oy + 31.5], [ox + 9, oy + 31], [ox + 12.5, oy + 28], [ox + 10, oy + 23], [ox + 4.5, oy + 23.2], [ox + 0.5, oy + 28.5], [ox + 1.2, oy + 36.5], [ox + 7.5, oy + 38.5], [ox + 13, oy + 36]], 3)]


def _g_a(ox: float, oy: float) -> List[List[List[float]]]:
    return [_catmull_rom([[ox + 11, oy + 25.5], [ox + 6, oy + 22.5], [ox + 1, oy + 27.5], [ox + 1.5, oy + 36], [ox + 7, oy + 38], [ox + 11.5, oy + 31], [ox + 11.8, oy + 24], [ox + 12.2, oy + 34], [ox + 13.5, oy + 38]], 3)]


def _g_b(ox: float, oy: float) -> List[List[List[float]]]:
    return [
        _catmull_rom([[ox + 1, oy + 12], [ox + 0.8, oy + 25], [ox + 1.2, oy + 38]], 4),
        _catmull_rom([[ox + 1.2, oy + 28.5], [ox + 6.5, oy + 24], [ox + 11.5, oy + 27.5], [ox + 11, oy + 35], [ox + 6, oy + 38.2], [ox + 1.2, oy + 35.5]], 3),
    ]


def _g_bar(x0: float, x1: float, y: float) -> List[List[List[float]]]:
    xm = (x0 + x1) / 2.0
    return [_catmull_rom([[x0, y + 0.4], [xm, y - 0.6], [x1, y + 0.3]], 6)]


EXAMPLES: List[Dict[str, Any]] = [
    {
        "id": "quad_diff_squares",
        "label": "x² - 4",
        "latex": "x^{2} - 4",
        "strokes": _humanize(_g_x(10, 0, 10, 13) + _g_sup2(22, 12) + _g_minus(42, 31) + _g_4(64, 14), seed=1),
    },
    {
        "id": "e_mc2",
        "label": "E = mc²",
        "latex": "E = m c^{2}",
        "strokes": _humanize(_g_E(10, 11) + _g_eq(34, 25) + _g_m(58, 0) + _g_c(88, 0) + _g_sup2(103, 12), seed=2),
    },
    {
        "id": "circle_eq",
        "label": "x² + y² = 25",
        "latex": "x^{2} + y^{2} = 25",
        "strokes": _humanize(_g_x(10, 0) + _g_sup2(24, 10) + _g_plus(43, 30) + _g_y(66, 0) + _g_sup2(83, 12) + _g_eq(108, 29) + _g_2(133, 16) + _g_5(154, 16), seed=3),
    },
    {
        "id": "sin_wave",
        "label": "sin(x)",
        "latex": r"\sin(x)",
        "strokes": _humanize(_g_sin(10, 0) + _g_lparen(59, 0) + _g_x(71, 0) + _g_rparen(89, 0), seed=4),
    },
    {
        "id": "int_by_parts",
        "label": "x·sin(x)",
        "latex": r"x \sin(x)",
        "strokes": _humanize(_g_x(10, 0) + _g_sin(28, 0) + _g_lparen(75, 0) + _g_x(86, 0) + _g_rparen(103, 0), seed=5),
    },
    {
        "id": "sinc_limit",
        "label": "sin(x)/x",
        "latex": r"\frac{\sin(x)}{x}",
        "strokes": _humanize(_g_sin(18, 6) + _g_lparen(66, 6) + _g_x(77, 6) + _g_rparen(94, 6) + _g_bar(10, 112, 54) + _g_x(55, 42), seed=6),
    },
    {
        "id": "euler_exp",
        "label": "x·eˣ",
        "latex": r"x e^{x}",
        "strokes": _humanize(_g_x(10, 0) + _g_e(29, 0) + _g_sup_x(47, 13), seed=7),
    },
    {
        "id": "rational_disc",
        "label": "(x²-4)/(x-2)",
        "latex": r"\frac{x^{2} - 4}{x - 2}",
        "strokes": _humanize(_g_x(14, 4) + _g_sup2(28, 14) + _g_minus(48, 35) + _g_4(70, 20) + _g_bar(8, 96, 52) + _g_x(20, 42) + _g_minus(40, 73) + _g_2(64, 59), seed=8),
    },
    {
        "id": "param_parabola",
        "label": "ax² + bx + c",
        "latex": r"a x^{2} + b x + c",
        "strokes": _humanize(_g_a(10, 0) + _g_x(29, 0) + _g_sup2(44, 10) + _g_plus(61, 30) + _g_b(83, 0) + _g_x(102, 0) + _g_plus(120, 30) + _g_c(142, 0), seed=9),
    },
]
