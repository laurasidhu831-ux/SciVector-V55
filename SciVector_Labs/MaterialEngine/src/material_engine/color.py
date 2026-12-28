"""Perceptual color science (sRGB <-> Linear RGB <-> OKLab <-> CIELAB) and stop optimization."""
from __future__ import annotations

import numpy as np

from .types import GradientStop, RGB


def hex_to_rgb(h: str) -> RGB:
    s = h.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {h!r}")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def rgb_to_hex(rgb: RGB | np.ndarray) -> str:
    r = int(min(255, max(0, round(float(rgb[0])))))
    g = int(min(255, max(0, round(float(rgb[1])))))
    b = int(min(255, max(0, round(float(rgb[2])))))
    return f"#{r:02x}{g:02x}{b:02x}"


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB in [0, 255] to linear RGB in [0, 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64) / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB in [0, 1] to sRGB in [0, 255]."""
    c = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return np.clip(out * 255.0, 0.0, 255.0)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (..., 3) in [0, 255] to OKLab (..., 3) (Björn Ottosson)."""
    lin = srgb_to_linear(rgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_ = np.cbrt(np.maximum(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b))
    m_ = np.cbrt(np.maximum(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b))
    s_ = np.cbrt(np.maximum(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1)


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) to sRGB (..., 3) in [0, 255]."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return linear_to_srgb(np.stack([r, g, b_], axis=-1))


def oklab_delta_e(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Perceptual OKLab distance scaled by 100 (roughly comparable to CIELAB ΔE)."""
    d = rgb_to_oklab(rgb1) - rgb_to_oklab(rgb2)
    return np.sqrt(np.sum(d * d, axis=-1)) * 100.0


def rgb_luma(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def eval_stops_srgb(t: np.ndarray, stops: tuple[GradientStop, ...] | list[GradientStop]) -> tuple[np.ndarray, np.ndarray]:
    """Exact SVG 1.1 sRGB linear interpolation of gradient stops at parameter t in [0, 1].

    Returns (rgb [..., 3] float64 in [0,255], opacity [...] float64 in [0,1]).
    """
    if not stops:
        shape = np.shape(t)
        return np.zeros(shape + (3,), dtype=np.float64), np.ones(shape, dtype=np.float64)
    ordered = sorted(stops, key=lambda s: s.offset)
    offs = np.array([s.offset for s in ordered], dtype=np.float64)
    cols = np.array([s.color for s in ordered], dtype=np.float64)
    ops = np.array([s.opacity for s in ordered], dtype=np.float64)
    t_arr = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    flat_t = t_arr.ravel()
    rgb_out = np.empty((flat_t.size, 3), dtype=np.float64)
    for c in range(3):
        rgb_out[:, c] = np.interp(flat_t, offs, cols[:, c])
    op_out = np.interp(flat_t, offs, ops)
    return rgb_out.reshape(t_arr.shape + (3,)), op_out.reshape(t_arr.shape)


def adaptive_knot_offsets(t_vals: np.ndarray, rgb_vals: np.ndarray, n_stops: int = 6) -> np.ndarray:
    """Choose gradient stop offsets in [0, 1] guided by OKLab color-change density."""
    n_stops = max(2, int(n_stops))
    if t_vals.size < 8 or n_stops == 2:
        return np.linspace(0.0, 1.0, n_stops)
    t_clip = np.clip(np.asarray(t_vals, dtype=np.float64), 0.0, 1.0)
    n_bins = min(64, max(16, n_stops * 6))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    lab = rgb_to_oklab(rgb_vals)
    bin_idx = np.clip(np.searchsorted(edges, t_clip, side="right") - 1, 0, n_bins - 1)
    bin_lab = np.zeros((n_bins, 3), dtype=np.float64)
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    for k in range(3):
        np.add.at(bin_lab[:, k], bin_idx, lab[:, k])
    np.add.at(bin_cnt, bin_idx, 1.0)
    valid = bin_cnt > 0
    if np.count_nonzero(valid) < 3:
        return np.linspace(0.0, 1.0, n_stops)
    for k in range(3):
        bin_lab[valid, k] /= bin_cnt[valid]
        bin_lab[:, k] = np.interp(centers, centers[valid], bin_lab[valid, k])
    # Arc-length + curvature density in OKLab
    d1 = np.linalg.norm(np.diff(bin_lab, axis=0), axis=1)
    d2 = np.zeros_like(d1)
    if d1.size >= 2:
        curv = np.linalg.norm(np.diff(bin_lab, n=2, axis=0), axis=1)
        d2[:-1] += 0.5 * curv
        d2[1:] += 0.5 * curv
    density = d1 + 1.5 * d2 + 0.004
    cdf = np.concatenate([[0.0], np.cumsum(density)])
    cdf /= max(cdf[-1], 1e-9)
    targets = np.linspace(0.0, 1.0, n_stops)
    bin_pos = np.linspace(0.0, 1.0, n_bins)
    knots = np.interp(targets, cdf, bin_pos)
    knots[0] = 0.0
    knots[-1] = 1.0
    # Enforce minimum spacing to avoid degenerate duplicate stops
    for i in range(1, n_stops - 1):
        knots[i] = max(knots[i], knots[i - 1] + 0.025)
    for i in range(n_stops - 2, 0, -1):
        knots[i] = min(knots[i], knots[i + 1] - 0.025)
    return np.clip(knots, 0.0, 1.0)


def fit_stops_lsq(
    t_vals: np.ndarray,
    rgb_vals: np.ndarray,
    offsets: np.ndarray | list[float],
    weights: np.ndarray | None = None,
    ridge: float = 1e-2,
    smooth_reg: float = 2e-2,
    suppress_dips: bool = True,
) -> tuple[GradientStop, ...]:
    """Closed-form ridge + 2nd-difference regularized piecewise-linear stop color fitter.

    Solves exact sRGB basis weights so SVG 1.1 rendering matches orig RGB directly,
    with optional dark-dip / AA-flare suppression along interior knots.
    """
    offs = np.asarray(sorted(set(float(np.clip(o, 0.0, 1.0)) for o in offsets)), dtype=np.float64)
    if offs.size < 2 or offs[0] > 0.0 or offs[-1] < 1.0:
        offs = np.unique(np.concatenate([[0.0], offs, [1.0]]))
    k = offs.size
    t = np.clip(np.asarray(t_vals, dtype=np.float64).ravel(), 0.0, 1.0)
    y = np.asarray(rgb_vals, dtype=np.float64).reshape(-1, 3)
    if t.size == 0:
        return tuple(GradientStop(float(o), (128, 128, 128)) for o in offs)
    w = np.ones(t.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    w = np.maximum(w, 0.0)
    if np.sum(w) <= 1e-9:
        w = np.ones(t.size, dtype=np.float64)

    # Piecewise-linear hat basis B (N x K)
    idx = np.clip(np.searchsorted(offs, t, side="right") - 1, 0, k - 2)
    denom = np.maximum(offs[idx + 1] - offs[idx], 1e-6)
    alpha = np.clip((t - offs[idx]) / denom, 0.0, 1.0)

    # Assemble normal equations A = B^T W B + R, b = B^T W Y without allocating N x K dense matrix
    A = np.zeros((k, k), dtype=np.float64)
    b = np.zeros((k, 3), dtype=np.float64)
    w0 = w * (1.0 - alpha)
    w1 = w * alpha
    np.add.at(A, (idx, idx), w0 * (1.0 - alpha))
    np.add.at(A, (idx + 1, idx + 1), w1 * alpha)
    cross = w0 * alpha
    np.add.at(A, (idx, idx + 1), cross)
    np.add.at(A, (idx + 1, idx), cross)
    for ch in range(3):
        np.add.at(b[:, ch], idx, w0 * y[:, ch])
        np.add.at(b[:, ch], idx + 1, w1 * y[:, ch])

    scale = float(np.sum(w)) / max(k, 1)
    # 1st-diff anchor + 2nd-diff smoothness regularization prevents wild extrapolation at sparse ends
    mean_rgb = np.average(y, axis=0, weights=w)
    A += (ridge * scale) * np.eye(k)
    b += (ridge * scale) * mean_rgb[None, :]
    if k >= 3 and smooth_reg > 0.0:
        D2 = np.zeros((k - 2, k), dtype=np.float64)
        for i in range(k - 2):
            D2[i, i] = 1.0
            D2[i, i + 1] = -2.0
            D2[i, i + 2] = 1.0
        A += (smooth_reg * scale) * (D2.T @ D2)

    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]

    # Clamp to robust data range (+ small margin) to kill edge/corner extrapolation overshoot
    lo = np.percentile(y, 1.0, axis=0) - 6.0
    hi = np.percentile(y, 99.0, axis=0) + 6.0
    sol = np.clip(sol, np.maximum(0.0, lo), np.minimum(255.0, hi))

    if suppress_dips and k >= 3:
        # Suppress narrow isolated luminance dips/spikes (AA-bleed or shadowed stop poisoning)
        lum = rgb_luma(sol)
        for i in range(1, k - 1):
            t_frac = (offs[i] - offs[i - 1]) / max(offs[i + 1] - offs[i - 1], 1e-6)
            interp_rgb = sol[i - 1] * (1.0 - t_frac) + sol[i + 1] * t_frac
            interp_lum = float(rgb_luma(interp_rgb))
            # Check if stop i is a sharp non-physical dip below BOTH neighbors when data density is sparse
            near = np.abs(t - offs[i]) < 0.06
            if lum[i] < min(lum[i - 1], lum[i + 1]) - 10.0 and (interp_lum - lum[i]) > 14.0:
                if np.count_nonzero(near) < max(6, int(0.015 * t.size)):
                    sol[i] = 0.75 * interp_rgb + 0.25 * sol[i]

    stops = [
        GradientStop(
            offset=round(float(offs[i]), 4),
            color=(
                int(min(255, max(0, round(sol[i, 0])))),
                int(min(255, max(0, round(sol[i, 1])))),
                int(min(255, max(0, round(sol[i, 2])))),
            ),
            opacity=1.0,
        )
        for i in range(k)
    ]
    return tuple(stops)


def simplify_stops(stops: tuple[GradientStop, ...], max_de_err: float = 0.85, min_stops: int = 2) -> tuple[GradientStop, ...]:
    """Prune redundant interior stops whose OKLab interpolation error is below `max_de_err`."""
    cur = list(sorted((s.clamped() for s in stops), key=lambda s: s.offset))
    while len(cur) > max(2, min_stops):
        best_i = -1
        best_err = float("inf")
        for i in range(1, len(cur) - 1):
            a, b, c = cur[i - 1], cur[i], cur[i + 1]
            span = max(c.offset - a.offset, 1e-6)
            f = (b.offset - a.offset) / span
            pred_rgb = np.array(a.color, dtype=np.float64) * (1.0 - f) + np.array(c.color, dtype=np.float64) * f
            pred_op = a.opacity * (1.0 - f) + c.opacity * f
            err = float(oklab_delta_e(pred_rgb, np.array(b.color, dtype=np.float64))) + abs(pred_op - b.opacity) * 40.0
            if err < best_err:
                best_err = err
                best_i = i
        if best_i >= 0 and best_err <= max_de_err:
            cur.pop(best_i)
        else:
            break
    return tuple(cur)
