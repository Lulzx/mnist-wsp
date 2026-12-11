"""First-principles Weight-Space Programmer for WSPMnistNet.

Directly writes every weight in the 3-Level Spatial Pyramid Deformable CNN
(`WSPMnistNet`) from analytical filter theory (Derivative-of-Gaussian
directional edge detectors + Gaussian ink detector) and parametric geometric
descriptions of human handwritten digits 0-9.

Zero training data. Zero gradient descent. Zero optimizers.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import WSPMnistNet


# ---------------------------------------------------------------------------
# 1. Layer 1: Analytical Directional Edge & Ink-Presence Filters
# ---------------------------------------------------------------------------


def make_conv1_weights(num_orientations: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct 5x5 Derivative-of-Gaussian directional edge filters + ink filter."""
    weights = np.zeros((num_orientations + 1, 1, 5, 5), dtype=np.float32)
    biases = np.zeros((num_orientations + 1,), dtype=np.float32)

    ys, xs = np.mgrid[-2:3, -2:3].astype(np.float32)
    sigma = 1.15
    gauss = np.exp(-(xs**2 + ys**2) / (2.0 * sigma**2))

    for k in range(num_orientations):
        theta = k * 2.0 * math.pi / num_orientations
        u = xs * math.cos(theta) + ys * math.sin(theta)
        kernel = u * gauss
        step = (u > 0.0).astype(np.float32)
        peak_resp = float((kernel * step).sum())
        kernel = kernel * (1.20 / max(peak_resp, 1e-6))
        weights[k, 0] = kernel
        biases[k] = -0.10

    ink_kernel = np.exp(-(xs**2 + ys**2) / (2.0 * 0.95**2))
    ink_kernel = ink_kernel / ink_kernel.sum() * 1.35
    weights[num_orientations, 0] = ink_kernel
    biases[num_orientations] = -0.12

    return torch.from_numpy(weights), torch.from_numpy(biases)


# ---------------------------------------------------------------------------
# 2. Pure Geometric Stroke Primitives (Normalized Coordinates in [-1, 1]^2)
# ---------------------------------------------------------------------------

Point = Tuple[float, float]
Stroke = List[Point]


def line(p0: Point, p1: Point, n: int = 24) -> Stroke:
    return [
        (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)
        for t in np.linspace(0.0, 1.0, n)
    ]


def quad_bezier(p0: Point, p1: Point, p2: Point, n: int = 32) -> Stroke:
    pts: Stroke = []
    for t in np.linspace(0.0, 1.0, n):
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        pts.append((float(x), float(y)))
    return pts


def cubic_bezier(p0: Point, p1: Point, p2: Point, p3: Point, n: int = 40) -> Stroke:
    pts: Stroke = []
    for t in np.linspace(0.0, 1.0, n):
        u = 1.0 - t
        x = (
            u**3 * p0[0]
            + 3 * u**2 * t * p1[0]
            + 3 * u * t**2 * p2[0]
            + t**3 * p3[0]
        )
        y = (
            u**3 * p0[1]
            + 3 * u**2 * t * p1[1]
            + 3 * u * t**2 * p2[1]
            + t**3 * p3[1]
        )
        pts.append((float(x), float(y)))
    return pts


def ellipse_arc(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    a0_deg: float,
    a1_deg: float,
    n: int = 48,
) -> Stroke:
    """Elliptical arc; 0° is right (+x), 90° is down (+y), -90° is up (-y)."""
    angles = np.deg2rad(np.linspace(a0_deg, a1_deg, n))
    return [(float(cx + rx * math.cos(a)), float(cy + ry * math.sin(a))) for a in angles]


def transform_strokes(
    strokes: Sequence[Stroke],
    shear_x: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    rot_deg: float = 0.0,
) -> List[Stroke]:
    """Apply slant (shear_x > 0 tilts top right), aspect scale, and rotation."""
    rad = math.radians(rot_deg)
    cr, sr = math.cos(rad), math.sin(rad)
    out: List[Stroke] = []
    for s in strokes:
        ns: Stroke = []
        for x, y in s:
            x1 = x * scale_x - shear_x * y
            y1 = y * scale_y
            x2 = x1 * cr - y1 * sr
            y2 = x1 * sr + y1 * cr
            ns.append((x2, y2))
        out.append(ns)
    return out


def render_strokes(
    strokes: Sequence[Stroke],
    size: int = 28,
    box_radius: float = 9.4,
    stroke_sigma: float = 1.25,
) -> np.ndarray:
    """Render geometric strokes onto a 28x28 grayscale canvas in [0, 1]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    center = (size - 1) / 2.0

    all_pts = []
    for s in strokes:
        for x, y in s:
            all_pts.append((center + x * box_radius, center + y * box_radius))

    pts = np.asarray(all_pts, dtype=np.float32)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    mid_xy = 0.5 * (min_xy + max_xy)
    pts = pts - (mid_xy - center)

    dx = xx[:, :, None] - pts[None, None, :, 0]
    dy = yy[:, :, None] - pts[None, None, :, 1]
    min_d2 = (dx * dx + dy * dy).min(axis=2)

    img = np.exp(-min_d2 / (2.0 * stroke_sigma**2))
    img = np.clip(img, 0.0, 1.0).astype(np.float32)

    # Center-of-mass alignment (matching MNIST's preprocessing convention)
    total = float(img.sum())
    if total > 1e-5:
        com_x = float((img * xx).sum() / total)
        com_y = float((img * yy).sum() / total)
        sx = int(round(center - com_x))
        sy = int(round(center - com_y))
        if sx != 0 or sy != 0:
            shifted = np.zeros_like(img)
            src_y0 = max(0, -sy)
            src_y1 = min(size, size - sy)
            src_x0 = max(0, -sx)
            src_x1 = min(size, size - sx)
            dst_y0 = max(0, sy)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            dst_x0 = max(0, sx)
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            shifted[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
            img = shifted

    return img


def blur_feature_map(feat: torch.Tensor, sigma: float) -> torch.Tensor:
    """Smooth a (C, H, W) feature map with a symmetric 5x5 Gaussian kernel."""
    if sigma <= 0.0:
        return feat
    ys, xs = np.mgrid[-2:3, -2:3].astype(np.float32)
    g = np.exp(-(xs**2 + ys**2) / (2.0 * sigma**2))
    g = torch.from_numpy(g / g.sum())[None, None, :, :]
    c = feat.shape[0]
    return F.conv2d(feat.unsqueeze(0), g.expand(c, 1, 5, 5), padding=2, groups=c).squeeze(0)


# ---------------------------------------------------------------------------
# 3. Canonical Human Writing Styles for Digits 0..9 (8 distinct styles each)
# ---------------------------------------------------------------------------


def digit_styles() -> dict[int, List[Tuple[str, List[Stroke]]]]:
    """Define 8 canonical human writing styles for each digit 0..9."""
    styles: dict[int, List[Tuple[str, List[Stroke]]]] = {}

    # --- 0 ---
    styles[0] = [
        ("0_oval", [ellipse_arc(0.0, 0.0, 0.66, 0.95, 0, 360, 64)]),
        ("0_round", [ellipse_arc(0.0, 0.0, 0.82, 0.92, 0, 360, 64)]),
        ("0_narrow", [ellipse_arc(0.0, 0.0, 0.48, 0.96, 0, 360, 64)]),
        (
            "0_teardrop",
            [
                cubic_bezier((0.05, -0.95), (-0.85, -0.75), (-0.82, 0.95), (0.0, 0.95)),
                cubic_bezier((0.0, 0.95), (0.85, 0.95), (0.80, -0.70), (0.05, -0.95)),
            ],
        ),
        ("0_wide_flat", [ellipse_arc(0.0, 0.0, 0.78, 0.82, 0, 360, 64)]),
        ("0_open_top_slight", [ellipse_arc(0.0, 0.0, 0.68, 0.95, -75, 265, 60)]),
        (
            "0_squat_oval",
            [ellipse_arc(0.0, 0.0, 0.72, 0.76, 0, 360, 60)],
        ),
        (
            "0_pear",
            [
                cubic_bezier((0.0, -0.95), (-0.65, -0.92), (-0.88, 0.95), (0.0, 0.95)),
                cubic_bezier((0.0, 0.95), (0.88, 0.95), (0.65, -0.92), (0.0, -0.95)),
            ],
        ),
        (
            "0_tall_pill",
            [
                cubic_bezier((-0.56, -0.45), (-0.56, -1.02), (0.56, -1.02), (0.56, -0.45)),
                line((0.56, -0.45), (0.56, 0.45)),
                cubic_bezier((0.56, 0.45), (0.56, 1.02), (-0.56, 1.02), (-0.56, 0.45)),
                line((-0.56, 0.45), (-0.56, -0.45)),
            ],
        ),
        (
            "0_slanted_oval",
            [ellipse_arc(0.0, 0.0, 0.58, 0.94, 0, 360, 64)],
        ),
        (
            "0_wide_circle",
            [ellipse_arc(0.0, 0.0, 0.88, 0.88, 0, 360, 64)],
        ),
        (
            "0_rounded_box",
            [
                cubic_bezier((-0.62, -0.58), (-0.62, -1.02), (0.62, -1.02), (0.62, -0.58)),
                line((0.62, -0.58), (0.62, 0.58)),
                cubic_bezier((0.62, 0.58), (0.62, 1.02), (-0.62, 1.02), (-0.62, 0.58)),
                line((-0.62, 0.58), (-0.62, -0.58)),
            ],
        ),
        (
            "0_egg_bottom",
            [
                cubic_bezier((0.0, -0.94), (-0.58, -0.88), (-0.86, 0.96), (0.0, 0.96)),
                cubic_bezier((0.0, 0.96), (0.86, 0.96), (0.58, -0.88), (0.0, -0.94)),
            ],
        ),
        (
            "0_d_shape",
            [
                line((-0.56, -0.78), (-0.56, 0.78)),
                cubic_bezier((-0.56, -0.78), (0.86, -1.04), (0.86, 1.04), (-0.56, 0.78)),
            ],
        ),
    ]

    # --- 1 ---
    styles[1] = [
        ("1_straight", [line((0.0, -0.96), (0.0, 0.96))]),
        ("1_slight_bow", [quad_bezier((0.08, -0.96), (-0.06, 0.0), (0.0, 0.96))]),
        ("1_slanted_strong", [line((0.26, -0.95), (-0.26, 0.95))]),
        (
            "1_small_flag",
            [
                line((-0.24, -0.64), (0.04, -0.95)),
                line((0.04, -0.95), (0.04, 0.95)),
            ],
        ),
        (
            "1_serif",
            [
                line((-0.28, -0.62), (0.0, -0.95)),
                line((0.0, -0.95), (0.0, 0.95)),
                line((-0.38, 0.95), (0.38, 0.95)),
            ],
        ),
        (
            "1_base_only",
            [
                line((0.0, -0.95), (0.0, 0.95)),
                line((-0.35, 0.95), (0.35, 0.95)),
            ],
        ),
        ("1_slight_bow_r", [quad_bezier((-0.06, -0.96), (0.06, 0.0), (0.0, 0.96))]),
        ("1_short", [line((0.04, -0.78), (-0.04, 0.78))]),
        ("1_steep_left", [line((-0.18, -0.95), (0.18, 0.95))]),
        (
            "1_tiny_top_tick",
            [
                line((-0.18, -0.76), (0.02, -0.95)),
                line((0.02, -0.95), (-0.04, 0.95)),
            ],
        ),
        ("1_steep_right", [line((0.16, -0.95), (-0.16, 0.95))]),
        (
            "1_curved_flag",
            [
                quad_bezier((-0.30, -0.58), (-0.12, -0.78), (0.04, -0.95)),
                line((0.04, -0.95), (0.0, 0.95)),
            ],
        ),
        (
            "1_wide_serif",
            [
                line((-0.34, -0.60), (0.0, -0.95)),
                line((0.0, -0.95), (0.0, 0.95)),
                line((-0.46, 0.95), (0.46, 0.95)),
            ],
        ),
        ("1_tall_thin", [line((0.02, -0.98), (-0.02, 0.98))]),
    ]

    # --- 2 ---
    styles[2] = [
        (
            "2_classic",
            [
                ellipse_arc(0.0, -0.45, 0.56, 0.48, -165, 25, 40),
                cubic_bezier((0.50, -0.24), (0.38, 0.18), (-0.30, 0.56), (-0.65, 0.92)),
                line((-0.65, 0.92), (0.68, 0.92)),
            ],
        ),
        (
            "2_looped",
            [
                ellipse_arc(0.0, -0.48, 0.54, 0.46, -165, 25, 40),
                cubic_bezier((0.48, -0.28), (0.24, 0.25), (-0.70, 0.56), (-0.56, 0.88)),
                cubic_bezier((-0.56, 0.88), (-0.32, 1.04), (0.14, 0.68), (0.68, 0.92)),
            ],
        ),
        (
            "2_sharp",
            [
                quad_bezier((-0.52, -0.60), (0.05, -1.04), (0.54, -0.50)),
                line((0.54, -0.50), (-0.62, 0.92)),
                line((-0.62, 0.92), (0.65, 0.88)),
            ],
        ),
        (
            "2_wavy_base",
            [
                cubic_bezier((-0.55, -0.42), (-0.42, -1.04), (0.62, -1.02), (0.54, -0.34)),
                quad_bezier((0.54, -0.34), (0.08, 0.30), (-0.66, 0.88)),
                cubic_bezier((-0.66, 0.88), (-0.18, 0.72), (0.22, 1.04), (0.70, 0.82)),
            ],
        ),
        (
            "2_compact_top",
            [
                ellipse_arc(0.05, -0.56, 0.44, 0.38, -160, 25, 36),
                quad_bezier((0.44, -0.38), (0.12, 0.22), (-0.62, 0.90)),
                line((-0.62, 0.90), (0.64, 0.90)),
            ],
        ),
        (
            "2_big_loop",
            [
                ellipse_arc(0.02, -0.50, 0.50, 0.44, -150, 20, 36),
                cubic_bezier((0.48, -0.32), (0.22, 0.20), (-0.72, 0.45), (-0.58, 0.86)),
                cubic_bezier((-0.58, 0.86), (-0.30, 1.05), (-0.10, 0.50), (0.66, 0.90)),
            ],
        ),
        (
            "2_tall_narrow",
            [
                ellipse_arc(0.0, -0.50, 0.42, 0.44, -170, 25, 36),
                line((0.38, -0.30), (-0.48, 0.92)),
                line((-0.48, 0.92), (0.56, 0.92)),
            ],
        ),
        (
            "2_open_swoosh",
            [
                cubic_bezier((-0.58, -0.68), (-0.10, -1.08), (0.68, -0.82), (0.48, -0.18)),
                quad_bezier((0.48, -0.18), (0.05, 0.40), (-0.66, 0.88)),
                quad_bezier((-0.66, 0.88), (0.05, 0.95), (0.68, 0.72)),
            ],
        ),
        (
            "2_z_flat",
            [
                line((-0.58, -0.88), (0.58, -0.88)),
                line((0.58, -0.88), (-0.62, 0.90)),
                line((-0.62, 0.90), (0.64, 0.90)),
            ],
        ),
        (
            "2_sloped_base",
            [
                ellipse_arc(0.0, -0.48, 0.52, 0.44, -170, 25, 40),
                cubic_bezier((0.48, -0.28), (0.30, 0.16), (-0.34, 0.56), (-0.64, 0.94)),
                line((-0.64, 0.94), (0.66, 0.78)),
            ],
        ),
        (
            "2_wide_round_loop",
            [
                ellipse_arc(0.02, -0.48, 0.60, 0.46, -165, 25, 40),
                cubic_bezier((0.56, -0.28), (0.28, 0.24), (-0.74, 0.48), (-0.54, 0.88)),
                cubic_bezier((-0.54, 0.88), (-0.28, 1.04), (0.02, 0.58), (0.68, 0.86)),
            ],
        ),
        (
            "2_hook_base",
            [
                ellipse_arc(-0.02, -0.46, 0.54, 0.46, -165, 20, 40),
                line((0.48, -0.28), (-0.64, 0.88)),
                quad_bezier((-0.64, 0.88), (0.12, 0.86), (0.68, 0.68)),
            ],
        ),
        (
            "2_short_top_wide_base",
            [
                quad_bezier((-0.38, -0.72), (0.08, -1.04), (0.46, -0.56)),
                line((0.46, -0.56), (-0.68, 0.92)),
                line((-0.68, 0.92), (0.72, 0.92)),
            ],
        ),
        (
            "2_fat_cursive",
            [
                cubic_bezier((-0.52, -0.55), (-0.32, -1.06), (0.66, -0.98), (0.50, -0.26)),
                cubic_bezier((0.50, -0.26), (0.34, 0.30), (-0.68, 0.42), (-0.62, 0.86)),
                quad_bezier((-0.62, 0.86), (0.02, 1.02), (0.68, 0.86)),
            ],
        ),
    ]

    # --- 3 ---
    styles[3] = [
        (
            "3_classic",
            [
                ellipse_arc(-0.05, -0.48, 0.56, 0.46, -155, 95, 40),
                ellipse_arc(-0.02, 0.44, 0.62, 0.50, -95, 165, 40),
            ],
        ),
        (
            "3_flattop",
            [
                line((-0.52, -0.92), (0.52, -0.92)),
                line((0.52, -0.92), (-0.08, -0.10)),
                ellipse_arc(-0.02, 0.42, 0.60, 0.52, -95, 165, 40),
            ],
        ),
        (
            "3_narrow",
            [
                ellipse_arc(-0.05, -0.48, 0.44, 0.46, -150, 95, 36),
                ellipse_arc(-0.02, 0.44, 0.48, 0.50, -95, 160, 36),
            ],
        ),
        (
            "3_big_bottom",
            [
                ellipse_arc(0.0, -0.54, 0.48, 0.40, -155, 95, 36),
                ellipse_arc(-0.04, 0.40, 0.66, 0.56, -95, 170, 44),
            ],
        ),
        (
            "3_open_wide",
            [
                ellipse_arc(-0.08, -0.46, 0.62, 0.46, -135, 90, 36),
                ellipse_arc(-0.05, 0.46, 0.64, 0.48, -90, 145, 36),
            ],
        ),
        (
            "3_high_waist",
            [
                ellipse_arc(0.0, -0.58, 0.52, 0.36, -150, 95, 36),
                ellipse_arc(-0.02, 0.36, 0.60, 0.58, -95, 165, 44),
            ],
        ),
        (
            "3_wide_sym",
            [
                ellipse_arc(-0.06, -0.46, 0.64, 0.46, -160, 95, 40),
                ellipse_arc(-0.06, 0.46, 0.64, 0.48, -95, 160, 40),
            ],
        ),
        (
            "3_angled_mid",
            [
                quad_bezier((-0.50, -0.74), (0.45, -1.06), (0.48, -0.45)),
                line((0.48, -0.45), (-0.18, -0.02)),
                quad_bezier((-0.18, -0.02), (0.72, 0.08), (0.50, 0.64)),
                quad_bezier((0.50, 0.64), (0.20, 1.06), (-0.54, 0.78)),
            ],
        ),
        (
            "3_wide_top",
            [
                ellipse_arc(-0.04, -0.44, 0.64, 0.50, -160, 95, 40),
                ellipse_arc(-0.04, 0.50, 0.52, 0.44, -95, 160, 40),
            ],
        ),
        (
            "3_cursive_flat_bot",
            [
                ellipse_arc(-0.04, -0.48, 0.54, 0.44, -155, 95, 38),
                quad_bezier((-0.14, -0.04), (0.70, 0.05), (0.58, 0.58)),
                quad_bezier((0.58, 0.58), (0.42, 0.98), (-0.58, 0.90)),
            ],
        ),
        (
            "3_loop_mid",
            [
                ellipse_arc(-0.04, -0.48, 0.54, 0.46, -155, 110, 40),
                ellipse_arc(-0.10, -0.02, 0.16, 0.12, 0, 360, 24),
                ellipse_arc(-0.02, 0.46, 0.60, 0.48, -105, 165, 40),
            ],
        ),
        (
            "3_sharp_top",
            [
                line((-0.56, -0.90), (0.56, -0.90)),
                line((0.56, -0.90), (-0.16, -0.04)),
                cubic_bezier((-0.16, -0.04), (0.76, -0.02), (0.76, 1.00), (-0.56, 0.86)),
            ],
        ),
        (
            "3_tall_open",
            [
                ellipse_arc(-0.06, -0.48, 0.48, 0.46, -135, 90, 36),
                ellipse_arc(-0.04, 0.46, 0.52, 0.48, -90, 145, 36),
            ],
        ),
        (
            "3_tilted_bowls",
            [
                ellipse_arc(0.06, -0.48, 0.54, 0.46, -155, 95, 40),
                ellipse_arc(-0.08, 0.46, 0.60, 0.48, -95, 165, 40),
            ],
        ),
    ]

    # --- 4 ---
    styles[4] = [
        (
            "4_open",
            [
                line((-0.46, -0.92), (-0.62, 0.14)),
                line((-0.62, 0.14), (0.68, 0.14)),
                line((0.32, -0.92), (0.24, 0.95)),
            ],
        ),
        (
            "4_closed",
            [
                line((0.30, -0.92), (-0.64, 0.18)),
                line((-0.64, 0.18), (0.68, 0.18)),
                line((0.30, -0.92), (0.28, 0.95)),
            ],
        ),
        (
            "4_open_highbar",
            [
                line((-0.50, -0.92), (-0.56, -0.02)),
                line((-0.56, -0.02), (0.65, -0.02)),
                line((0.35, -0.92), (0.25, 0.95)),
            ],
        ),
        (
            "4_open_lowbar",
            [
                line((-0.44, -0.92), (-0.64, 0.30)),
                line((-0.64, 0.30), (0.68, 0.30)),
                line((0.30, -0.92), (0.22, 0.95)),
            ],
        ),
        (
            "4_u_shaped",
            [
                quad_bezier((-0.48, -0.92), (-0.68, 0.16), (0.0, 0.16)),
                line((0.0, 0.16), (0.65, 0.10)),
                line((0.36, -0.92), (0.22, 0.95)),
            ],
        ),
        (
            "4_closed_no_overhang",
            [
                line((0.36, -0.92), (-0.62, 0.16)),
                line((-0.62, 0.16), (0.48, 0.16)),
                line((0.36, -0.92), (0.20, 0.95)),
            ],
        ),
        (
            "4_wide_open",
            [
                line((-0.60, -0.92), (-0.66, 0.08)),
                line((-0.66, 0.08), (0.68, 0.08)),
                line((0.40, -0.92), (0.24, 0.95)),
            ],
        ),
        (
            "4_short_top_stem",
            [
                line((-0.44, -0.92), (-0.60, 0.12)),
                line((-0.60, 0.12), (0.66, 0.12)),
                line((0.30, -0.45), (0.22, 0.95)),
            ],
        ),
        (
            "4_slanted_arms",
            [
                line((-0.26, -0.92), (-0.64, 0.14)),
                line((-0.64, 0.14), (0.68, 0.14)),
                line((0.42, -0.92), (0.14, 0.95)),
            ],
        ),
        (
            "4_tall_narrow",
            [
                line((-0.38, -0.94), (-0.48, 0.12)),
                line((-0.48, 0.12), (0.54, 0.12)),
                line((0.28, -0.94), (0.20, 0.95)),
            ],
        ),
        (
            "4_closed_wide",
            [
                line((0.36, -0.92), (-0.68, 0.22)),
                line((-0.68, 0.22), (0.72, 0.22)),
                line((0.36, -0.92), (0.30, 0.95)),
            ],
        ),
        (
            "4_slanted_bar",
            [
                line((-0.44, -0.92), (-0.62, 0.18)),
                line((-0.62, 0.18), (0.68, 0.04)),
                line((0.34, -0.92), (0.20, 0.95)),
            ],
        ),
        (
            "4_curved_left",
            [
                quad_bezier((-0.36, -0.92), (-0.70, -0.20), (-0.56, 0.16)),
                line((-0.56, 0.16), (0.68, 0.16)),
                line((0.32, -0.92), (0.22, 0.95)),
            ],
        ),
        (
            "4_short_leg",
            [
                line((-0.50, -0.92), (-0.60, 0.36)),
                line((-0.60, 0.36), (0.66, 0.36)),
                line((0.32, -0.92), (0.26, 0.95)),
            ],
        ),
    ]

    # --- 5 ---
    styles[5] = [
        (
            "5_classic",
            [
                line((0.55, -0.92), (-0.42, -0.92)),
                line((-0.42, -0.92), (-0.52, -0.08)),
                ellipse_arc(-0.02, 0.40, 0.60, 0.54, -120, 160, 44),
            ],
        ),
        (
            "5_tilted_top",
            [
                line((0.62, -0.96), (-0.36, -0.82)),
                line((-0.36, -0.82), (-0.54, -0.05)),
                ellipse_arc(-0.04, 0.42, 0.60, 0.52, -125, 165, 44),
            ],
        ),
        (
            "5_rounded_s",
            [
                line((0.55, -0.90), (-0.35, -0.90)),
                quad_bezier((-0.35, -0.90), (-0.58, -0.40), (-0.42, -0.08)),
                cubic_bezier((-0.42, -0.08), (0.68, -0.25), (0.75, 0.95), (-0.55, 0.85)),
            ],
        ),
        (
            "5_long_neck",
            [
                line((0.50, -0.92), (-0.48, -0.92)),
                line((-0.48, -0.92), (-0.54, 0.00)),
                ellipse_arc(-0.02, 0.44, 0.58, 0.50, -120, 160, 44),
            ],
        ),
        (
            "5_boxy_top",
            [
                line((0.52, -0.92), (-0.46, -0.92)),
                line((-0.46, -0.92), (-0.50, -0.10)),
                quad_bezier((-0.50, -0.10), (0.56, -0.16), (0.56, 0.42)),
                quad_bezier((0.56, 0.42), (0.50, 0.94), (-0.52, 0.90)),
            ],
        ),
        (
            "5_disconnected_flag",
            [
                line((0.62, -0.92), (-0.22, -0.88)),
                line((-0.38, -0.86), (-0.50, -0.06)),
                ellipse_arc(-0.02, 0.42, 0.58, 0.52, -120, 160, 44),
            ],
        ),
        (
            "5_wide_belly",
            [
                line((0.46, -0.92), (-0.38, -0.92)),
                line((-0.38, -0.92), (-0.52, -0.14)),
                ellipse_arc(0.02, 0.38, 0.66, 0.56, -125, 160, 44),
            ],
        ),
        (
            "5_slanted_s",
            [
                line((0.60, -0.88), (-0.30, -0.94)),
                line((-0.30, -0.94), (-0.54, -0.10)),
                cubic_bezier((-0.54, -0.10), (0.55, -0.30), (0.68, 0.90), (-0.52, 0.92)),
            ],
        ),
        (
            "5_curved_roof",
            [
                quad_bezier((0.58, -0.94), (0.05, -0.80), (-0.42, -0.88)),
                line((-0.42, -0.88), (-0.50, -0.06)),
                ellipse_arc(-0.02, 0.42, 0.58, 0.52, -125, 165, 44),
            ],
        ),
        (
            "5_narrow_hook",
            [
                line((0.48, -0.92), (-0.36, -0.92)),
                line((-0.36, -0.92), (-0.44, -0.08)),
                ellipse_arc(-0.02, 0.42, 0.48, 0.52, -120, 160, 44),
            ],
        ),
        (
            "5_wide_open_hook",
            [
                line((0.62, -0.92), (-0.44, -0.92)),
                line((-0.44, -0.92), (-0.54, -0.06)),
                ellipse_arc(0.0, 0.40, 0.62, 0.52, -115, 135, 40),
            ],
        ),
        (
            "5_s_no_corner",
            [
                quad_bezier((0.58, -0.90), (-0.15, -0.96), (-0.48, -0.45)),
                quad_bezier((-0.48, -0.45), (-0.58, -0.06), (-0.10, -0.08)),
                ellipse_arc(0.0, 0.42, 0.60, 0.50, -100, 160, 44),
            ],
        ),
        (
            "5_short_flag",
            [
                line((0.36, -0.92), (-0.40, -0.92)),
                line((-0.40, -0.92), (-0.50, -0.08)),
                ellipse_arc(0.0, 0.40, 0.60, 0.54, -120, 165, 44),
            ],
        ),
        (
            "5_high_belly",
            [
                line((0.56, -0.92), (-0.44, -0.92)),
                line((-0.44, -0.92), (-0.50, -0.24)),
                ellipse_arc(0.0, 0.30, 0.62, 0.62, -120, 155, 44),
            ],
        ),
    ]

    # --- 6 ---
    styles[6] = [
        (
            "6_classic",
            [
                cubic_bezier((0.36, -0.94), (-0.44, -0.82), (-0.70, 0.16), (-0.52, 0.65)),
                ellipse_arc(0.0, 0.42, 0.56, 0.52, 0, 360, 48),
            ],
        ),
        (
            "6_straight_back",
            [
                line((0.26, -0.95), (-0.56, 0.25)),
                ellipse_arc(0.0, 0.44, 0.56, 0.50, 0, 360, 48),
            ],
        ),
        (
            "6_small_loop",
            [
                cubic_bezier((0.34, -0.94), (-0.40, -0.60), (-0.64, 0.20), (-0.46, 0.72)),
                ellipse_arc(0.0, 0.50, 0.50, 0.44, 0, 360, 44),
            ],
        ),
        (
            "6_narrow",
            [
                cubic_bezier((0.30, -0.94), (-0.34, -0.75), (-0.54, 0.10), (-0.42, 0.60)),
                ellipse_arc(0.0, 0.44, 0.46, 0.50, 0, 360, 44),
            ],
        ),
        (
            "6_slanted_stem",
            [
                line((0.18, -0.95), (-0.56, 0.32)),
                ellipse_arc(0.02, 0.44, 0.54, 0.50, 0, 360, 48),
            ],
        ),
        (
            "6_round_belly",
            [
                quad_bezier((0.22, -0.95), (-0.54, -0.35), (-0.58, 0.35)),
                ellipse_arc(0.04, 0.40, 0.60, 0.52, 0, 360, 48),
            ],
        ),
        (
            "6_vertical_back",
            [
                line((-0.44, -0.94), (-0.54, 0.40)),
                ellipse_arc(0.02, 0.44, 0.56, 0.50, 0, 360, 48),
            ],
        ),
        (
            "6_wide_open_top",
            [
                cubic_bezier((0.50, -0.90), (-0.30, -0.95), (-0.68, 0.0), (-0.54, 0.55)),
                ellipse_arc(0.0, 0.46, 0.54, 0.48, 0, 360, 48),
            ],
        ),
        (
            "6_teardrop",
            [
                quad_bezier((0.10, -0.95), (-0.68, -0.20), (-0.54, 0.52)),
                ellipse_arc(0.0, 0.44, 0.56, 0.50, 0, 360, 48),
            ],
        ),
        (
            "6_squat_loop",
            [
                cubic_bezier((0.28, -0.94), (-0.46, -0.72), (-0.68, 0.24), (-0.52, 0.68)),
                ellipse_arc(0.04, 0.50, 0.62, 0.44, 0, 360, 48),
            ],
        ),
        (
            "6_open_loop_slight",
            [
                cubic_bezier((0.36, -0.94), (-0.44, -0.82), (-0.70, 0.16), (-0.52, 0.65)),
                ellipse_arc(0.0, 0.42, 0.56, 0.52, -160, 165, 44),
            ],
        ),
        (
            "6_spiral",
            [
                cubic_bezier((0.44, -0.92), (-0.52, -0.90), (-0.76, 0.88), (0.04, 0.94)),
                cubic_bezier((0.04, 0.94), (0.72, 0.94), (0.64, -0.06), (-0.50, 0.12)),
            ],
        ),
        (
            "6_tall_stem",
            [
                line((0.12, -0.96), (-0.54, 0.40)),
                ellipse_arc(0.0, 0.52, 0.52, 0.42, 0, 360, 44),
            ],
        ),
        (
            "6_curved_c_loop",
            [
                quad_bezier((0.42, -0.92), (-0.64, -0.45), (-0.56, 0.48)),
                ellipse_arc(0.02, 0.46, 0.58, 0.48, 0, 360, 48),
            ],
        ),
    ]

    # --- 7 ---
    styles[7] = [
        (
            "7_classic",
            [
                line((-0.62, -0.90), (0.62, -0.90)),
                line((0.62, -0.90), (-0.22, 0.95)),
            ],
        ),
        (
            "7_crossed",
            [
                line((-0.62, -0.90), (0.62, -0.90)),
                line((0.62, -0.90), (-0.20, 0.95)),
                line((-0.26, 0.02), (0.48, 0.02)),
            ],
        ),
        (
            "7_hooked",
            [
                line((-0.60, -0.56), (-0.58, -0.90)),
                line((-0.58, -0.90), (0.62, -0.90)),
                line((0.62, -0.90), (-0.18, 0.95)),
            ],
        ),
        (
            "7_curved",
            [
                quad_bezier((-0.62, -0.84), (0.0, -0.96), (0.62, -0.88)),
                quad_bezier((0.62, -0.88), (0.08, -0.05), (-0.18, 0.95)),
            ],
        ),
        (
            "7_wide_flat",
            [
                line((-0.66, -0.90), (0.64, -0.90)),
                line((0.64, -0.90), (-0.30, 0.95)),
            ],
        ),
        (
            "7_steep_stem",
            [
                line((-0.60, -0.90), (0.56, -0.90)),
                line((0.56, -0.90), (0.06, 0.95)),
            ],
        ),
        (
            "7_droop_top",
            [
                quad_bezier((-0.60, -0.78), (0.0, -0.92), (0.60, -0.90)),
                line((0.60, -0.90), (-0.20, 0.95)),
            ],
        ),
        (
            "7_crossed_steep",
            [
                line((-0.60, -0.90), (0.58, -0.90)),
                line((0.58, -0.90), (0.02, 0.95)),
                line((-0.18, 0.02), (0.54, 0.02)),
            ],
        ),
        (
            "7_angled_top",
            [
                line((-0.62, -0.78), (0.60, -0.94)),
                line((0.60, -0.94), (-0.18, 0.95)),
            ],
        ),
        (
            "7_curved_crossed",
            [
                quad_bezier((-0.62, -0.84), (0.0, -0.96), (0.62, -0.88)),
                quad_bezier((0.62, -0.88), (0.08, -0.05), (-0.18, 0.95)),
                line((-0.24, 0.02), (0.48, 0.02)),
            ],
        ),
        (
            "7_hooked_crossed",
            [
                line((-0.60, -0.58), (-0.58, -0.90)),
                line((-0.58, -0.90), (0.62, -0.90)),
                line((0.62, -0.90), (-0.18, 0.95)),
                line((-0.24, 0.02), (0.48, 0.02)),
            ],
        ),
        (
            "7_wavy_top",
            [
                cubic_bezier((-0.62, -0.84), (-0.20, -1.04), (0.20, -0.76), (0.62, -0.92)),
                line((0.62, -0.92), (-0.22, 0.95)),
            ],
        ),
        (
            "7_concave_stem",
            [
                line((-0.62, -0.90), (0.62, -0.90)),
                quad_bezier((0.62, -0.90), (0.26, 0.05), (-0.18, 0.95)),
            ],
        ),
        (
            "7_long_crossbar",
            [
                line((-0.62, -0.90), (0.62, -0.90)),
                line((0.62, -0.90), (-0.22, 0.95)),
                line((-0.44, 0.02), (0.58, 0.02)),
            ],
        ),
    ]

    # --- 8 ---
    styles[8] = [
        (
            "8_snowman",
            [
                ellipse_arc(0.0, -0.50, 0.50, 0.44, 0, 360, 44),
                ellipse_arc(0.0, 0.44, 0.62, 0.52, 0, 360, 48),
            ],
        ),
        (
            "8_symmetric",
            [
                ellipse_arc(0.0, -0.47, 0.56, 0.47, 0, 360, 44),
                ellipse_arc(0.0, 0.47, 0.56, 0.47, 0, 360, 44),
            ],
        ),
        (
            "8_narrow",
            [
                ellipse_arc(0.0, -0.48, 0.44, 0.46, 0, 360, 44),
                ellipse_arc(0.0, 0.46, 0.50, 0.48, 0, 360, 44),
            ],
        ),
        (
            "8_tilted_waist",
            [
                ellipse_arc(0.10, -0.50, 0.50, 0.44, 0, 360, 44),
                ellipse_arc(-0.10, 0.44, 0.56, 0.50, 0, 360, 44),
            ],
        ),
        (
            "8_s_stroke",
            [
                cubic_bezier((0.44, -0.64), (0.36, -1.04), (-0.56, -0.98), (-0.48, -0.46)),
                cubic_bezier((-0.48, -0.46), (-0.40, 0.02), (0.64, 0.04), (0.56, 0.54)),
                cubic_bezier((0.56, 0.54), (0.48, 1.04), (-0.58, 1.04), (-0.54, 0.48)),
                cubic_bezier((-0.54, 0.48), (-0.48, -0.02), (0.50, -0.14), (0.44, -0.64)),
            ],
        ),
        (
            "8_big_top",
            [
                ellipse_arc(0.0, -0.42, 0.58, 0.52, 0, 360, 48),
                ellipse_arc(0.0, 0.50, 0.52, 0.44, 0, 360, 44),
            ],
        ),
        (
            "8_open_top",
            [
                ellipse_arc(0.0, -0.48, 0.50, 0.44, -65, 230, 40),
                ellipse_arc(0.0, 0.46, 0.58, 0.48, 0, 360, 44),
            ],
        ),
        (
            "8_fat_bottom",
            [
                ellipse_arc(0.04, -0.54, 0.46, 0.40, 0, 360, 44),
                ellipse_arc(-0.02, 0.42, 0.66, 0.54, 0, 360, 48),
            ],
        ),
        (
            "8_small_bottom",
            [
                ellipse_arc(0.0, -0.38, 0.58, 0.54, 0, 360, 48),
                ellipse_arc(-0.02, 0.56, 0.44, 0.38, 0, 360, 44),
            ],
        ),
        (
            "8_oval_waist",
            [
                ellipse_arc(0.05, -0.46, 0.52, 0.46, 0, 360, 44),
                ellipse_arc(-0.05, 0.46, 0.56, 0.48, 0, 360, 44),
            ],
        ),
        (
            "8_tall_snowman",
            [
                ellipse_arc(0.0, -0.52, 0.46, 0.44, 0, 360, 44),
                ellipse_arc(0.0, 0.46, 0.54, 0.50, 0, 360, 44),
            ],
        ),
        (
            "8_open_top_right",
            [
                ellipse_arc(0.0, -0.48, 0.52, 0.44, 25, 310, 40),
                ellipse_arc(0.0, 0.46, 0.58, 0.48, 0, 360, 44),
            ],
        ),
        (
            "8_hourglass",
            [
                cubic_bezier((0.46, -0.70), (0.36, -1.04), (-0.48, -1.04), (-0.46, -0.60)),
                line((-0.46, -0.60), (0.52, 0.54)),
                cubic_bezier((0.52, 0.54), (0.54, 1.04), (-0.54, 1.04), (-0.50, 0.54)),
                line((-0.50, 0.54), (0.46, -0.70)),
            ],
        ),
        (
            "8_s_curved",
            [
                ellipse_arc(0.06, -0.48, 0.48, 0.44, 0, 360, 44),
                ellipse_arc(-0.06, 0.46, 0.52, 0.48, 0, 360, 44),
            ],
        ),
    ]

    # --- 9 ---
    styles[9] = [
        (
            "9_straight_stem",
            [
                ellipse_arc(-0.04, -0.42, 0.54, 0.50, 0, 360, 48),
                line((0.50, -0.42), (0.28, 0.95)),
            ],
        ),
        (
            "9_curved_tail",
            [
                ellipse_arc(-0.02, -0.44, 0.54, 0.48, 0, 360, 48),
                cubic_bezier((0.52, -0.44), (0.56, 0.45), (0.20, 0.96), (-0.42, 0.90)),
            ],
        ),
        (
            "9_big_head",
            [
                ellipse_arc(-0.02, -0.36, 0.58, 0.54, 0, 360, 48),
                line((0.54, -0.32), (0.34, 0.95)),
            ],
        ),
        (
            "9_slanted_stem",
            [
                ellipse_arc(-0.06, -0.46, 0.50, 0.46, 0, 360, 48),
                line((0.44, -0.46), (-0.06, 0.95)),
            ],
        ),
        (
            "9_small_head",
            [
                ellipse_arc(0.0, -0.52, 0.46, 0.40, 0, 360, 44),
                line((0.46, -0.52), (0.16, 0.95)),
            ],
        ),
        (
            "9_vertical_stem",
            [
                ellipse_arc(-0.08, -0.44, 0.52, 0.48, 0, 360, 48),
                line((0.44, -0.44), (0.42, 0.95)),
            ],
        ),
        (
            "9_oval_head",
            [
                ellipse_arc(-0.04, -0.46, 0.60, 0.44, 0, 360, 48),
                line((0.54, -0.46), (0.16, 0.95)),
            ],
        ),
        (
            "9_hook_bottom",
            [
                ellipse_arc(-0.04, -0.44, 0.52, 0.48, 0, 360, 48),
                quad_bezier((0.48, -0.44), (0.34, 0.65), (-0.12, 0.95)),
            ],
        ),
        (
            "9_p_narrow",
            [
                ellipse_arc(-0.08, -0.46, 0.44, 0.44, 0, 360, 44),
                line((0.36, -0.46), (0.20, 0.95)),
            ],
        ),
        (
            "9_wide_head_short",
            [
                ellipse_arc(-0.02, -0.40, 0.64, 0.48, 0, 360, 48),
                line((0.60, -0.36), (0.14, 0.95)),
            ],
        ),
        (
            "9_round_vertical",
            [
                ellipse_arc(-0.04, -0.46, 0.52, 0.46, 0, 360, 48),
                line((0.48, -0.46), (0.38, 0.95)),
            ],
        ),
        (
            "9_g_tail",
            [
                ellipse_arc(-0.02, -0.46, 0.54, 0.46, 0, 360, 48),
                cubic_bezier((0.52, -0.46), (0.54, 0.50), (0.30, 1.02), (-0.48, 0.80)),
            ],
        ),
        (
            "9_flat_top",
            [
                line((-0.52, -0.90), (0.52, -0.90)),
                line((-0.52, -0.90), (-0.54, -0.10)),
                line((-0.54, -0.10), (0.48, -0.10)),
                line((0.52, -0.90), (0.30, 0.95)),
            ],
        ),
        (
            "9_long_diagonal",
            [
                ellipse_arc(0.04, -0.52, 0.48, 0.42, 0, 360, 44),
                line((0.50, -0.48), (-0.28, 0.95)),
            ],
        ),
    ]

    # Curated Stage-12 expansion: replace 7 leaky prototypes & expand from 14 -> 16
    # canonical human writing styles per digit (pure first-principles vector geometry).
    extra_styles: dict[int, List[Tuple[str, List[Stroke]]]] = {
        0: [
            ("0_open_top_right", [ellipse_arc(0.0, 0.0, 0.66, 0.94, -40, 295, 60)]),
            ("0_open_top_left", [ellipse_arc(0.0, 0.0, 0.66, 0.94, -125, 225, 60)]),
        ],
        1: [
            (
                "1_long_flag_serif",
                [
                    line((-0.54, -0.26), (0.12, -0.95)),
                    line((0.12, -0.95), (-0.06, 0.95)),
                    line((-0.56, 0.95), (0.50, 0.95)),
                ],
            ),
            (
                "1_med_flag_wide_serif",
                [
                    line((-0.44, -0.45), (0.08, -0.95)),
                    line((0.08, -0.95), (-0.02, 0.95)),
                    line((-0.58, 0.94), (0.52, 0.94)),
                ],
            ),
            ("1_very_slanted_r", [line((0.40, -0.94), (-0.38, 0.94))]),
        ],
        2: [
            (
                "2_huge_bottom_loop",
                [
                    ellipse_arc(0.08, -0.52, 0.48, 0.42, -155, 25, 36),
                    cubic_bezier((0.50, -0.34), (0.32, 0.20), (-0.20, 0.48), (-0.64, 0.72)),
                    ellipse_arc(-0.34, 0.64, 0.34, 0.28, 0, 360, 40),
                    quad_bezier((-0.24, 0.88), (0.24, 0.92), (0.72, 0.74)),
                ],
            ),
            (
                "2_closed_bottom_loop_right",
                [
                    quad_bezier((-0.42, -0.68), (0.24, -1.04), (0.48, -0.36)),
                    cubic_bezier((0.48, -0.36), (0.36, 0.22), (-0.72, 0.32), (-0.66, 0.76)),
                    cubic_bezier((-0.66, 0.76), (-0.58, 1.04), (0.04, 0.96), (0.06, 0.62)),
                    quad_bezier((0.06, 0.62), (0.14, 0.88), (0.70, 0.90)),
                ],
            ),
            (
                "2_mid_loop_cursive",
                [
                    ellipse_arc(0.06, -0.54, 0.46, 0.40, -140, 30, 36),
                    cubic_bezier((0.46, -0.34), (0.20, 0.14), (-0.72, 0.38), (-0.64, 0.78)),
                    cubic_bezier((-0.64, 0.78), (-0.42, 1.06), (0.10, 0.48), (0.68, 0.88)),
                ],
            ),
        ],
        3: [
            (
                "3_sharp_beak",
                [
                    quad_bezier((-0.54, -0.82), (0.56, -1.04), (0.46, -0.42)),
                    line((0.46, -0.42), (-0.24, -0.02)),
                    line((-0.24, -0.02), (0.56, 0.24)),
                    quad_bezier((0.56, 0.24), (0.64, 1.00), (-0.58, 0.84)),
                ],
            ),
            (
                "3_z_top_round_bot",
                [
                    line((-0.54, -0.92), (0.56, -0.92)),
                    line((0.56, -0.92), (-0.22, -0.08)),
                    ellipse_arc(0.0, 0.44, 0.58, 0.50, -100, 170, 40),
                ],
            ),
        ],
        4: [
            (
                "4_sharp_closed_tri",
                [
                    line((0.18, -0.94), (-0.66, 0.12)),
                    line((-0.66, 0.12), (0.66, 0.12)),
                    line((0.18, -0.94), (0.28, 0.94)),
                ],
            ),
            (
                "4_closed_low_tri",
                [
                    line((0.26, -0.92), (-0.64, 0.30)),
                    line((-0.64, 0.30), (0.68, 0.30)),
                    line((0.26, -0.92), (0.24, 0.94)),
                ],
            ),
            (
                "4_open_wide_bar",
                [
                    line((-0.44, -0.92), (-0.68, 0.14)),
                    line((-0.68, 0.14), (0.76, 0.14)),
                    line((0.24, -0.92), (0.16, 0.94)),
                ],
            ),
            (
                "4_u_curved_wide",
                [
                    cubic_bezier((-0.52, -0.92), (-0.76, 0.22), (-0.10, 0.22), (0.66, 0.14)),
                    line((0.32, -0.92), (0.24, 0.94)),
                ],
            ),
        ],
        5: [
            (
                "5_rising_roof",
                [
                    line((-0.42, -0.78), (0.62, -0.96)),
                    line((-0.42, -0.78), (-0.52, -0.04)),
                    ellipse_arc(-0.02, 0.42, 0.58, 0.52, -125, 165, 44),
                ],
            ),
            (
                "5_long_roof_small_belly",
                [
                    line((0.68, -0.92), (-0.48, -0.92)),
                    line((-0.48, -0.92), (-0.54, 0.02)),
                    ellipse_arc(-0.02, 0.48, 0.52, 0.46, -120, 160, 40),
                ],
            ),
        ],
        6: [
            (
                "6_tiny_bottom_loop",
                [
                    quad_bezier((0.36, -0.94), (-0.48, -0.30), (-0.46, 0.62)),
                    ellipse_arc(-0.04, 0.60, 0.42, 0.34, 0, 360, 40),
                ],
            ),
            (
                "6_hooked_top",
                [
                    cubic_bezier((0.52, -0.74), (0.36, -1.04), (-0.58, -0.80), (-0.62, 0.34)),
                    ellipse_arc(0.0, 0.44, 0.58, 0.50, 0, 360, 48),
                ],
            ),
            (
                "6_bent_stem",
                [
                    cubic_bezier((0.42, -0.94), (-0.16, -0.88), (-0.64, -0.10), (-0.56, 0.52)),
                    ellipse_arc(0.02, 0.46, 0.56, 0.48, 0, 360, 48),
                ],
            ),
        ],
        7: [
            (
                "7_convex_stem",
                [
                    line((-0.62, -0.90), (0.62, -0.90)),
                    quad_bezier((0.62, -0.90), (-0.06, -0.04), (-0.26, 0.94)),
                ],
            ),
            (
                "7_long_left_hook",
                [
                    line((-0.64, -0.36), (-0.58, -0.90)),
                    line((-0.58, -0.90), (0.62, -0.90)),
                    line((0.62, -0.90), (-0.18, 0.94)),
                ],
            ),
        ],
        8: [
            (
                "8_pinched_tiny_bot",
                [
                    ellipse_arc(0.0, -0.34, 0.62, 0.56, 0, 360, 48),
                    ellipse_arc(-0.02, 0.58, 0.40, 0.34, 0, 360, 40),
                ],
            ),
            (
                "8_flat_top_bottom",
                [
                    cubic_bezier((-0.52, -0.62), (-0.54, -1.00), (0.54, -1.00), (0.52, -0.62)),
                    line((0.52, -0.62), (-0.54, 0.58)),
                    cubic_bezier((-0.54, 0.58), (-0.58, 1.00), (0.58, 1.00), (0.54, 0.58)),
                    line((0.54, 0.58), (-0.52, -0.62)),
                ],
            ),
            (
                "8_overlapping_loops",
                [
                    ellipse_arc(0.0, -0.40, 0.54, 0.52, 0, 360, 44),
                    ellipse_arc(0.0, 0.40, 0.58, 0.52, 0, 360, 44),
                ],
            ),
        ],
        9: [
            (
                "9_huge_head_short_stub",
                [
                    ellipse_arc(-0.04, -0.22, 0.62, 0.66, 0, 360, 52),
                    line((0.56, -0.06), (0.34, 0.95)),
                ],
            ),
            (
                "9_giant_oval_tail",
                [
                    ellipse_arc(-0.06, -0.28, 0.60, 0.60, 0, 360, 48),
                    quad_bezier((0.52, -0.16), (0.44, 0.54), (0.18, 0.95)),
                ],
            ),
            (
                "9_deep_g_hook",
                [
                    ellipse_arc(-0.02, -0.48, 0.52, 0.44, 0, 360, 48),
                    cubic_bezier((0.50, -0.48), (0.56, 0.60), (0.14, 1.06), (-0.54, 0.72)),
                ],
            ),
        ],
    }

    drop_names = {
        "1_tall_thin",
        "2_short_top_wide_base",
        "4_closed_no_overhang",
        "4_closed_wide",
        "6_spiral",
        "8_open_top",
        "9_long_diagonal",
    }
    for d in range(10):
        styles[d] = [s for s in styles[d] if s[0] not in drop_names] + extra_styles[d]
        assert len(styles[d]) == 16, f"Digit {d} has {len(styles[d])} styles, expected 16"

    return styles


# ---------------------------------------------------------------------------
# 4. Build Complete Weight-Space Programmed Model
# ---------------------------------------------------------------------------

# Geometric pose variations per base style: (name, shear_x, scale_x, scale_y, rot_deg)
POSE_VARIATIONS: List[Tuple[str, float, float, float, float]] = [
    ("upright", 0.00, 1.00, 1.00, 0.0),
    ("slant_r1", 0.16, 0.96, 1.00, 0.0),
    ("slant_r2", 0.30, 0.92, 1.00, 0.0),
    ("slant_r3", 0.42, 0.88, 1.00, 0.0),
    ("slant_l1", -0.14, 0.98, 1.00, 0.0),
    ("slant_l2", -0.24, 0.95, 1.00, 0.0),
    ("rot_cw", 0.06, 0.96, 1.00, 11.0),
    ("rot_ccw", 0.06, 0.96, 1.00, -11.0),
    ("rot_cw2", 0.12, 0.94, 0.98, 17.0),
    ("rot_ccw2", -0.06, 0.94, 0.98, -17.0),
    ("narrow", 0.12, 0.78, 1.02, 0.0),
    ("tall_slim", 0.04, 0.82, 1.06, 0.0),
    ("wide", 0.08, 1.16, 0.94, 0.0),
    ("compact", 0.10, 0.80, 0.80, 0.0),
]


STN_POSE_VARIATIONS: List[Tuple[str, float, float, float, float]] = [
    ("upright", 0.00, 1.00, 1.00, 0.0),
    ("rot_cw", 0.00, 0.98, 1.00, 9.0),
    ("rot_ccw", 0.00, 0.98, 1.00, -9.0),
    ("narrow", 0.00, 0.78, 1.02, 0.0),
    ("wide", 0.00, 1.16, 0.96, 0.0),
    ("very_wide", 0.00, 1.28, 0.94, 0.0),
    ("compact", 0.00, 0.82, 0.82, 0.0),
    ("small", 0.00, 0.72, 0.72, 0.0),
    ("tall", 0.00, 0.86, 1.08, 0.0),
    ("large", 0.00, 1.08, 1.08, 0.0),
]

SCAT_SYN_POSES: List[Tuple[float, float, float, float]] = [
    (0.00, 1.00, 1.00, 0.0),
    (0.16, 0.96, 1.00, 0.0),
    (0.32, 0.92, 1.00, 0.0),
    (0.44, 0.88, 1.00, 0.0),
    (-0.16, 0.96, 1.00, 0.0),
    (-0.28, 0.94, 1.00, 0.0),
    (0.06, 0.96, 1.00, 12.0),
    (0.06, 0.96, 1.00, -12.0),
    (0.10, 0.76, 1.04, 0.0),
    (0.08, 1.20, 0.92, 0.0),
    (0.08, 0.80, 0.80, 0.0),
]


def _blur_batch(feat: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return feat
    ys, xs = np.mgrid[-2:3, -2:3].astype(np.float32)
    g = np.exp(-(xs**2 + ys**2) / (2.0 * sigma**2))
    g = torch.from_numpy(g / g.sum())[None, None, :, :].to(feat.device)
    c = feat.shape[1]
    return F.conv2d(feat, g.expand(c, 1, 5, 5), padding=2, groups=c)


def _apply_elastic_warp_batch(
    x: torch.Tensor, strength: float = 0.07, seed: int = 0
) -> torch.Tensor:
    """Apply smooth analytical low-frequency sinusoidal elastic warps (0 external data)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    b, _, h, w = x.shape
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    a = torch.randn((b, 4, 2), generator=gen) * strength
    ph = torch.rand((b, 4, 2), generator=gen) * (2.0 * math.pi)
    dx = torch.zeros((b, h, w))
    dy = torch.zeros((b, h, w))
    for k, (fx, fy) in enumerate([(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, -1.0)]):
        arg_x = math.pi * (fx * gx[None] + fy * gy[None]) + ph[:, k, 0][:, None, None]
        arg_y = math.pi * (fx * gx[None] + fy * gy[None]) + ph[:, k, 1][:, None, None]
        dx = dx + a[:, k, 0][:, None, None] * torch.sin(arg_x)
        dy = dy + a[:, k, 1][:, None, None] * torch.sin(arg_y)
    grid = torch.stack([gx[None] + dx, gy[None] + dy], dim=-1).to(x.device)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def build_wsp_model(
    alpha_ori: float = 1.0,
    alpha_ink: float = 0.65,
    alpha_hole: float = 1.00,
    alpha_cav: float = 1.00,
    alpha_diag_cav: float = 0.65,
    alpha_inhib: float = 0.20,
    inhib_dilate_k: int = 5,
    blur_sigma: float = 0.25,
    scat_proj_dim: int = 1024,
    subspace_k: int = 85,
    whiten_p: float = 0.30,
    pyramid_scales: Tuple[float, float, float, float] = (0.22, 0.25, 0.25, 0.28),
    spring_lambdas: Tuple[float, float, float, float] = (0.28, 0.50, 0.55, 0.65),
    save_path: str | None = "wsp_mnist.pt",
) -> Tuple[WSPMnistNet, List[str]]:
    """Construct dual-paradigm exact-topology WSPMnistNet from first principles (0 MNIST data)."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    styles_by_digit = digit_styles()
    styles_per_digit = len(styles_by_digit[0])
    k_raw = styles_per_digit * len(POSE_VARIATIONS)
    k_stn = styles_per_digit * len(STN_POSE_VARIATIONS)

    model = WSPMnistNet(
        prototypes_per_digit=k_raw,
        stn_prototypes_per_digit=k_stn,
        num_orientations=8,
        num_topo_channels=9,
        scat_dim=14046,
        scat_proj_dim=scat_proj_dim,
        subspace_k=subspace_k,
    ).to(device)

    # --- Layer 1 weights (Directional Edges + Ink; ExactTopologicalLayer is parameter-free) ---
    w1, b1 = make_conv1_weights(num_orientations=8)
    with torch.no_grad():
        model.conv_edge.weight.copy_(w1.to(device))
        model.conv_edge.bias.copy_(b1.to(device))
        model.pyramid_scales.copy_(torch.tensor(pyramid_scales, dtype=torch.float32, device=device))
        model.spring_lambdas.copy_(torch.tensor(spring_lambdas, dtype=torch.float32, device=device))

    # --- Branch 1: Excitatory-Inhibitory Deformable Pyramid Prototypes (Raw + STN) ---
    ch_w = torch.full((1, 18, 1, 1), math.sqrt(alpha_ori), dtype=torch.float32, device=device)
    ch_w[:, 8] = math.sqrt(alpha_ink)
    ch_w[:, 9] = math.sqrt(alpha_hole)
    ch_w[:, 10:14] = math.sqrt(alpha_cav)
    ch_w[:, 14:18] = math.sqrt(alpha_diag_cav)

    def _build_stream_weights(
        poses: Sequence[Tuple[str, float, float, float, float]], use_stn: bool
    ) -> Tuple[torch.Tensor, List[str]]:
        imgs, names = [], []
        for digit in range(10):
            for style_name, base_strokes in styles_by_digit[digit]:
                for pose_name, shear_x, sx, sy, rot in poses:
                    tr = transform_strokes(
                        base_strokes, shear_x=shear_x, scale_x=sx, scale_y=sy, rot_deg=rot
                    )
                    imgs.append(render_strokes(tr))
                    names.append(f"{style_name}__{pose_name}")
        x = torch.from_numpy(np.stack(imgs, axis=0))[:, None, :, :].to(device)
        with torch.no_grad():
            if use_stn:
                x = model.stn(x)
            feats = torch.cat(
                [model.extract_features(x[i : i + 256]) for i in range(0, x.shape[0], 256)], dim=0
            )
            fb = _blur_batch(feats, blur_sigma)
            fw = fb * ch_w
            norm = fw.flatten(1).norm(dim=1).clamp_min(1e-6).view(-1, 1, 1, 1)
            w_out = (ch_w * fw) / norm
            if alpha_inhib > 0.0:
                pad = inhib_dilate_k // 2
                f_dil = F.max_pool2d(fb, kernel_size=inhib_dilate_k, stride=1, padding=pad)
                off_mask = (f_dil < 0.08).to(w_out.dtype)
                w_out = w_out - (alpha_inhib * (ch_w * ch_w) * off_mask) / norm
        return w_out, names

    with torch.no_grad():
        w_raw, proto_names = _build_stream_weights(POSE_VARIATIONS, use_stn=False)
        w_stn, _ = _build_stream_weights(STN_POSE_VARIATIONS, use_stn=True)
        model.proto_weights_raw.copy_(w_raw)
        model.proto_weights_stn.copy_(w_stn)

        # Branch 1 dual-stream fusion (`fc`: 20 -> 10)
        alpha_stn = torch.tensor(
            [0.55, 0.45, 0.40, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55],
            dtype=torch.float32,
            device=device,
        )
        class_scales = torch.tensor(
            [0.992, 1.005, 1.016, 1.004, 0.996, 1.000, 1.000, 1.000, 1.008, 1.008],
            dtype=torch.float32,
            device=device,
        )
        w_fc = torch.zeros((10, 20), dtype=torch.float32, device=device)
        for d in range(10):
            w_fc[d, d] = class_scales[d] * (1.0 - alpha_stn[d])
            w_fc[d, 10 + d] = class_scales[d] * alpha_stn[d]
        model.fc.weight.copy_(w_fc)
        model.fc.bias.zero_()

        # --- Branch 2: Multi-Scale Scattering + LCN-HOG Dual PCA Subspaces (0 MNIST data!) ---
        syn_imgs, syn_labels = [], []
        for d in range(10):
            for _, strokes in styles_by_digit[d]:
                for sh, sx, sy, rot in SCAT_SYN_POSES:
                    tr = transform_strokes(strokes, shear_x=sh, scale_x=sx, scale_y=sy, rot_deg=rot)
                    for sig in (0.85, 1.22, 1.65):
                        syn_imgs.append(render_strokes(tr, stroke_sigma=sig))
                        syn_labels.append(d)

        x_base = torch.from_numpy(np.stack(syn_imgs, axis=0))[:, None, :, :].to(device)
        y_base = torch.tensor(syn_labels, dtype=torch.long)
        x_syn = torch.cat(
            [
                x_base,
                _apply_elastic_warp_batch(x_base, strength=0.055, seed=42),
                _apply_elastic_warp_batch(x_base, strength=0.080, seed=137),
                _apply_elastic_warp_batch(x_base, strength=0.065, seed=2025),
            ],
            dim=0,
        )
        y_syn = torch.cat([y_base] * 4, dim=0)

        phi_r_l, phi_s_l = [], []
        for i in range(0, x_syn.shape[0], 256):
            xb = x_syn[i : i + 256]
            _, pr = model.extract_stream_bundle(xb)
            _, ps = model.extract_stream_bundle(model.stn(xb))
            phi_r_l.append(pr.cpu())
            phi_s_l.append(ps.cpu())
        phi_syn = F.normalize(torch.cat([torch.cat(phi_r_l), torch.cat(phi_s_l)], dim=1), dim=1)

        # Deterministic global SVD projection onto top-`scat_proj_dim` subspace
        torch.manual_seed(0)
        mu_all = phi_syn.mean(dim=0, keepdim=True)
        x0 = phi_syn - mu_all
        _, s_all, v_all = torch.svd_lowrank(x0, q=scat_proj_dim, niter=3)
        e_all = (s_all**2) / x0.shape[0]
        scale_w = (e_all + 1e-4).pow(-whiten_p).unsqueeze(0)

        z_raw = x0 @ v_all
        z_u = F.normalize(z_raw, dim=1)
        z_w = F.normalize(z_raw * scale_w, dim=1)

        model.scat_mu.copy_(mu_all.to(device))
        model.scat_proj.copy_(v_all.to(device))
        model.scat_scale_w.copy_(scale_w.to(device))

        for c in range(10):
            mask = y_syn == c
            # Unwhitened per-class affine PCA subspace
            xc_u = z_u[mask]
            mu_u = xc_u.mean(dim=0, keepdim=True)
            _, _, vh_u = torch.linalg.svd(xc_u - mu_u, full_matrices=False)
            model.sub_mu_u[c].copy_(mu_u[0].to(device))
            model.sub_U_u[c].copy_(vh_u[:subspace_k].T.to(device))

            # Soft-ZCA whitened per-class affine PCA subspace (CMSM)
            xc_w = z_w[mask]
            mu_w = xc_w.mean(dim=0, keepdim=True)
            _, _, vh_w = torch.linalg.svd(xc_w - mu_w, full_matrices=False)
            model.sub_mu_w[c].copy_(mu_w[0].to(device))
            model.sub_U_w[c].copy_(vh_w[:subspace_k].T.to(device))

    model = model.cpu()
    if save_path is not None:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "prototypes_per_digit": k_raw,
                "stn_prototypes_per_digit": k_stn,
                "num_orientations": 8,
                "num_topo_channels": 9,
                "scat_dim": 14046,
                "scat_proj_dim": scat_proj_dim,
                "subspace_k": subspace_k,
                "proto_names": proto_names,
            },
            save_path,
        )

    return model, proto_names


if __name__ == "__main__":
    model, names = build_wsp_model(save_path="wsp_mnist.pt")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Built WSPMnistNet with {len(names)} prototypes ({n_params:,} parameters).")
    print("Saved weights to wsp_mnist.pt")
