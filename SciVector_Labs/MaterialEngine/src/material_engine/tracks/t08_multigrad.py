"""Track 08: Multi-Gradient Joint Fitting (M1 single optimal -> M2/M3/M4 stacked Porter-Duff gradients).

Pure standard SVG 1.1 ONLY:
- Zero <image>, zero <filter>/<feGaussianBlur>, zero <meshgradient>.
- Strict Illustrator focal safety ||f - c|| <= 0.85 * r (smoothly bounded <= 0.83 * r).
- Deterministic pure-NumPy/SciPy optimization with exact analytical gradients.
- Three distinct mathematical optimization routes:
    * Route A ("route_a" / "greedy"): Greedy Residual Boosting with Exact Porter-Duff Alpha Inversion
      (4M x 4M premultiplied inversion + gamut-bound alpha inversion + exact straight-sRGB polish)
      and spatial-correlation-adjusted BIC parsimony stopping.
    * Route B ("route_b" / "joint"): Alternating Exact-Transmittance Block Coordinate Descent +
      Simultaneous Joint Analytic-Gradient L-BFGS-B Refinement across ALL layer geometries
      (linear endpoints AND rotated elliptical radial cx,cy,r,phi,sy,fx,fy) and ALL (stop-color,
      stop-opacity) knots simultaneously through the exact Porter-Duff forward model.
    * Route C ("route_c" / "multihue"): Multi-Hue / Alpha-Fade Gradient Specialist using OKLab
      Chroma-vs-Luminance Structure Tensor axis separation, OKLab-curvature-adaptive stop knots,
      monotonic alpha-fade wash initialization, and perceptual OKLab-weighted joint refinement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from scipy.optimize import minimize

from ..color import (
    adaptive_knot_offsets,
    fit_stops_lsq,
    oklab_delta_e,
    rgb_luma,
    rgb_to_oklab,
    simplify_stops,
)
from ..raster import eval_paint_on_grid
from ..types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    RadialGradientSpec,
    SceneContext,
    SolidPaint,
    SvgPaint,
    SvgPrimitive,
    VERSION_ORDER,
)

TRACK_ID = "t08_multigrad"

# Focal safety ceiling kept strictly inside SVG 1.1 / Illustrator 0.85 * r limit
_FOCAL_MAX_RATIO = 0.83
_EPS_NORM = 1e-4
_EPS_SQRT = 1e-10

# OKLab matrices (Björn Ottosson) for exact differentiable perceptual loss
_M_SRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Internal Differentiable Layer Representation
# ---------------------------------------------------------------------------


@dataclass
class _LayerParam:
    """Mutable internal representation of one SVG 1.1 gradient layer."""

    kind: Literal["linear", "radial"]
    # linear: [x1, y1, x2, y2]
    # radial: [cx, cy, log_rx, phi, log_sy, u_f, v_f]
    geom: np.ndarray
    offsets: np.ndarray  # (M,) float64 in [0, 1], sorted, 0 -> 1
    colors: np.ndarray  # (M, 3) float64 in [0, 255]
    opacities: np.ndarray  # (M,) float64 in [0, 1] (all 1.0 for base layer)
    is_base: bool = False

    def copy(self) -> "_LayerParam":
        return _LayerParam(
            kind=self.kind,
            geom=self.geom.copy(),
            offsets=self.offsets.copy(),
            colors=self.colors.copy(),
            opacities=self.opacities.copy(),
            is_base=self.is_base,
        )


def _disk_from_uv(u_f: float, v_f: float) -> tuple[float, float, float]:
    """Smooth C-infinity bijection R^2 -> open disk ||(fu, fv)|| < _FOCAL_MAX_RATIO."""
    d = math.sqrt(1.0 + u_f * u_f + v_f * v_f)
    return (_FOCAL_MAX_RATIO * u_f / d, _FOCAL_MAX_RATIO * v_f / d, d)


def _uv_from_disk(fu: float, fv: float) -> tuple[float, float]:
    r2 = fu * fu + fv * fv
    lim = _FOCAL_MAX_RATIO * 0.995
    if r2 >= lim * lim:
        scale = lim / max(math.sqrt(r2), 1e-9)
        fu *= scale
        fv *= scale
        r2 = fu * fu + fv * fv
    denom = math.sqrt(max(_FOCAL_MAX_RATIO * _FOCAL_MAX_RATIO - r2, 1e-6))
    return (fu / denom, fv / denom)


def _eval_t_linear(geom: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = float(geom[0]), float(geom[1]), float(geom[2]), float(geom[3])
    dx = x2 - x1
    dy = y2 - y1
    len2 = dx * dx + dy * dy + _EPS_NORM
    t_raw = ((xs - x1) * dx + (ys - y1) * dy) / len2
    return np.clip(t_raw, 0.0, 1.0), t_raw


def _eval_t_radial(geom: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, log_rx, phi, log_sy, u_f, v_f = (float(v) for v in geom)
    rx = math.exp(min(10.0, max(-4.0, log_rx)))
    sy = math.exp(min(3.0, max(-3.0, log_sy)))
    fu, fv, _ = _disk_from_uv(u_f, v_f)
    c_phi = math.cos(phi)
    s_phi = math.sin(phi)
    px = xs - cx
    py = ys - cy
    qx = px * c_phi + py * s_phi
    qy = -px * s_phi + py * c_phi
    X = qx / rx
    Y = qy / (rx * sy)
    dx = X - fu
    dy = Y - fv
    a = max(1.0 - fu * fu - fv * fv, 1e-4)
    b = -(dx * fu + dy * fv)
    c = dx * dx + dy * dy
    S = np.sqrt(np.maximum(0.0, b * b + a * c) + _EPS_SQRT)
    t_raw = (-b + S) / a
    return np.clip(t_raw, 0.0, 1.0), t_raw


def _eval_t(layer: _LayerParam, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if layer.kind == "linear":
        return _eval_t_linear(layer.geom, xs, ys)
    return _eval_t_radial(layer.geom, xs, ys)


def _eval_stops_fast(
    t: np.ndarray,
    offsets: np.ndarray,
    colors: np.ndarray,
    opacities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = offsets.size
    idx = np.clip(np.searchsorted(offsets, t, side="right") - 1, 0, m - 2)
    inv_span = 1.0 / np.maximum(offsets[idx + 1] - offsets[idx], 1e-6)
    frac = np.clip((t - offsets[idx]) * inv_span, 0.0, 1.0)
    f0 = 1.0 - frac
    rgb = colors[idx] * f0[:, None] + colors[idx + 1] * frac[:, None]
    alpha = opacities[idx] * f0 + opacities[idx + 1] * frac
    return rgb, alpha, idx, frac, inv_span


def _layer_forward_and_cache(
    lyr: _LayerParam,
    xs: np.ndarray,
    ys: np.ndarray,
) -> dict[str, Any]:
    """Forward pass for one layer, caching all intermediates for exact analytical backprop."""
    if lyr.kind == "linear":
        t, t_raw = _eval_t_linear(lyr.geom, xs, ys)
        gc: dict[str, Any] = {"t_raw": t_raw}
    else:
        cx, cy, log_rx, phi, log_sy, u_f, v_f = (float(v) for v in lyr.geom)
        rx = math.exp(min(10.0, max(-4.0, log_rx)))
        sy = math.exp(min(3.0, max(-3.0, log_sy)))
        fu, fv, df = _disk_from_uv(u_f, v_f)
        c_phi, s_phi = math.cos(phi), math.sin(phi)
        px = xs - cx
        py = ys - cy
        qx = px * c_phi + py * s_phi
        qy = -px * s_phi + py * c_phi
        X = qx / rx
        Y = qy / (rx * sy)
        dx = X - fu
        dy = Y - fv
        a_q = max(1.0 - fu * fu - fv * fv, 1e-4)
        b_q = -(dx * fu + dy * fv)
        c_q = dx * dx + dy * dy
        S = np.sqrt(np.maximum(0.0, b_q * b_q + a_q * c_q) + _EPS_SQRT)
        t_raw = (-b_q + S) / a_q
        t = np.clip(t_raw, 0.0, 1.0)
        gc = {
            "t_raw": t_raw,
            "rx": rx,
            "sy": sy,
            "fu": fu,
            "fv": fv,
            "df": df,
            "u_f": u_f,
            "v_f": v_f,
            "c_phi": c_phi,
            "s_phi": s_phi,
            "qx": qx,
            "qy": qy,
            "X": X,
            "Y": Y,
            "dx": dx,
            "dy": dy,
            "a_q": a_q,
            "b_q": b_q,
            "c_q": c_q,
            "S": S,
        }
    ck, ak, idx, frac, inv_span = _eval_stops_fast(t, lyr.offsets, lyr.colors, lyr.opacities)
    return {
        "geom": gc,
        "C": ck,
        "a": ak,
        "idx": idx,
        "frac": frac,
        "inv_span": inv_span,
    }


def _layer_backward(
    lyr: _LayerParam,
    cache: dict[str, Any],
    xs: np.ndarray,
    ys: np.ndarray,
    dL_dC: np.ndarray,
    dL_da: np.ndarray,
    smooth_c_reg: float,
    smooth_a_reg: float,
    d1_c_reg: float,
) -> tuple[float, np.ndarray]:
    """Exact analytical gradient of loss + smoothness regularizers w.r.t. packed layer vector."""
    m = lyr.offsets.size
    idx = cache["idx"]
    frac = cache["frac"]
    inv_span = cache["inv_span"]
    f0 = 1.0 - frac
    f1 = frac

    d_cols = np.empty((m, 3), dtype=np.float64)
    idx1 = idx + 1
    for ch in range(3):
        v_ch = dL_dC[:, ch]
        d_cols[:, ch] = np.bincount(idx, weights=v_ch * f0, minlength=m) + np.bincount(
            idx1, weights=v_ch * f1, minlength=m
        )

    if not lyr.is_base:
        d_ops = np.bincount(idx, weights=dL_da * f0, minlength=m) + np.bincount(
            idx1, weights=dL_da * f1, minlength=m
        )
    else:
        d_ops = np.zeros(m, dtype=np.float64)

    reg_loss = 0.0
    c_n = lyr.colors / 255.0
    d_cols_n = d_cols * 255.0

    if m >= 3 and smooth_c_reg > 0.0:
        d2c = c_n[:-2] - 2.0 * c_n[1:-1] + c_n[2:]
        reg_loss += smooth_c_reg * float(np.sum(d2c * d2c)) / m
        fac = 2.0 * smooth_c_reg / m
        d_cols_n[:-2] += fac * d2c
        d_cols_n[1:-1] -= 2.0 * fac * d2c
        d_cols_n[2:] += fac * d2c

    if m >= 2 and d1_c_reg > 0.0:
        w_d1 = d1_c_reg * (2.5 if not lyr.is_base else 0.4)
        d1c = c_n[1:] - c_n[:-1]
        reg_loss += w_d1 * float(np.sum(d1c * d1c)) / m
        fac1 = 2.0 * w_d1 / m
        d_cols_n[:-1] -= fac1 * d1c
        d_cols_n[1:] += fac1 * d1c

    if not lyr.is_base and m >= 3 and smooth_a_reg > 0.0:
        d2a = lyr.opacities[:-2] - 2.0 * lyr.opacities[1:-1] + lyr.opacities[2:]
        reg_loss += smooth_a_reg * float(np.sum(d2a * d2a)) / m
        faca = 2.0 * smooth_a_reg / m
        d_ops[:-2] += faca * d2a
        d_ops[1:-1] -= 2.0 * faca * d2a
        d_ops[2:] += faca * d2a

    slope_c = (lyr.colors[idx + 1] - lyr.colors[idx]) * inv_span[:, None]
    dL_dt = np.sum(dL_dC * slope_c, axis=-1)
    if not lyr.is_base:
        slope_a = (lyr.opacities[idx + 1] - lyr.opacities[idx]) * inv_span
        dL_dt += dL_da * slope_a

    gc = cache["geom"]
    t_raw = gc["t_raw"]
    active = (t_raw > 0.0) & (t_raw < 1.0)
    g_t = np.where(active, dL_dt, 0.0)

    if lyr.kind == "linear":
        x1, y1, x2, y2 = (float(v) for v in lyr.geom)
        dx = x2 - x1
        dy = y2 - y1
        len2 = dx * dx + dy * dy + _EPS_NORM
        ux = xs - x1
        uy = ys - y1
        g_x1 = float(np.sum(g_t * (-ux + (2.0 * t_raw - 1.0) * dx) / len2))
        g_y1 = float(np.sum(g_t * (-uy + (2.0 * t_raw - 1.0) * dy) / len2))
        g_x2 = float(np.sum(g_t * (ux - 2.0 * t_raw * dx) / len2))
        g_y2 = float(np.sum(g_t * (uy - 2.0 * t_raw * dy) / len2))
        g_geom = np.array([g_x1, g_y1, g_x2, g_y2], dtype=np.float64)
    else:
        rx = gc["rx"]
        sy = gc["sy"]
        fu = gc["fu"]
        fv = gc["fv"]
        df = gc["df"]
        u_f = gc["u_f"]
        v_f = gc["v_f"]
        c_phi = gc["c_phi"]
        s_phi = gc["s_phi"]
        qx = gc["qx"]
        qy = gc["qy"]
        X = gc["X"]
        Y = gc["Y"]
        dx = gc["dx"]
        dy = gc["dy"]
        a_q = gc["a_q"]
        b_q = gc["b_q"]
        c_q = gc["c_q"]
        S = gc["S"]

        g_a = g_t * (c_q / (2.0 * S) - t_raw) / a_q
        g_b = g_t * (-1.0 + b_q / S) / a_q
        g_c = g_t / (2.0 * S)

        g_dx = -g_b * fu + 2.0 * g_c * dx
        g_dy = -g_b * fv + 2.0 * g_c * dy
        g_X = g_dx
        g_Y = g_dy

        g_fu = float(np.sum(-2.0 * fu * g_a - g_b * dx - g_dx))
        g_fv = float(np.sum(-2.0 * fv * g_a - g_b * dy - g_dy))
        df3 = df * df * df
        g_uf = (_FOCAL_MAX_RATIO / df3) * ((1.0 + v_f * v_f) * g_fu - u_f * v_f * g_fv)
        g_vf = (_FOCAL_MAX_RATIO / df3) * (-u_f * v_f * g_fu + (1.0 + u_f * u_f) * g_fv)

        g_qx = g_X / rx
        g_qy = g_Y / (rx * sy)
        g_log_rx = float(np.sum(-g_X * X - g_Y * Y))
        g_log_sy = float(np.sum(-g_Y * Y))

        g_px = g_qx * c_phi - g_qy * s_phi
        g_py = g_qx * s_phi + g_qy * c_phi
        g_cx = -float(np.sum(g_px))
        g_cy = -float(np.sum(g_py))
        g_phi = float(np.sum(g_qx * qy - g_qy * qx))

        g_geom = np.array([g_cx, g_cy, g_log_rx, g_phi, g_log_sy, g_uf, g_vf], dtype=np.float64)

    parts = [g_geom, d_cols_n.ravel()]
    if not lyr.is_base:
        parts.append(d_ops)
    return reg_loss, np.concatenate(parts)


def _eval_stack_forward(
    layers: list[_LayerParam],
    xs: np.ndarray,
    ys: np.ndarray,
) -> np.ndarray:
    """Exact SVG 1.1 straight-sRGB Porter-Duff source-over forward pass."""
    t0, _ = _eval_t(layers[0], xs, ys)
    buf, _, _, _, _ = _eval_stops_fast(t0, layers[0].offsets, layers[0].colors, layers[0].opacities)
    for layer in layers[1:]:
        tk, _ = _eval_t(layer, xs, ys)
        ck, ak, _, _, _ = _eval_stops_fast(tk, layer.offsets, layer.colors, layer.opacities)
        ak_c = np.clip(ak, 0.0, 1.0)[:, None]
        buf = buf * (1.0 - ak_c) + ck * ak_c
    return buf


def _oklab_forward_and_grad(
    pred_rgb: np.ndarray,
    target_lab: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact OKLab squared loss (scaled by 100^2) and analytic dL/d(pred_rgb) in [0, 255]."""
    s_raw = pred_rgb / 255.0
    s = np.clip(s_raw, 0.0, 1.0)
    in_bounds = (s_raw >= 0.0) & (s_raw <= 1.0)
    low = s <= 0.04045
    lin = np.where(low, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    dlin_ds = np.where(low, 1.0 / 12.92, (2.4 / 1.055) * (((s + 0.055) / 1.055) ** 1.4))
    dlin_drgb = np.where(in_bounds, dlin_ds / 255.0, 0.0)

    lms_raw = lin @ _M_SRGB_TO_LMS.T
    lms = np.maximum(lms_raw, 1e-7)
    u = np.cbrt(lms)
    lab = u @ _M_LMS_TO_OKLAB.T

    diff = (lab - target_lab) * 100.0
    w_sum = max(float(np.sum(weights)), 1e-9)
    loss = float(np.sum(weights[:, None] * (diff * diff))) / (3.0 * w_sum)

    d_lab = (2.0 * 100.0 / (3.0 * w_sum)) * (weights[:, None] * diff)
    d_u = d_lab @ _M_LMS_TO_OKLAB
    du_dlms = np.where(lms_raw > 1e-7, 1.0 / (3.0 * np.maximum(u * u, 1e-12)), 0.0)
    d_lms = d_u * du_dlms
    d_lin = d_lms @ _M_SRGB_TO_LMS
    d_rgb = d_lin * dlin_drgb
    return loss, d_rgb


# ---------------------------------------------------------------------------
# Region Pixel Sampling & Geometry Utilities
# ---------------------------------------------------------------------------


@dataclass
class _RegionSample:
    """Clean interior pixel representation with multi-resolution deterministic subsamples."""

    bbox: tuple[int, int, int, int]
    eval_mask: np.ndarray  # bool (bh, bw)
    full_mask: np.ndarray  # bool (bh, bw)
    # Evaluation set (all eval_mask pixels up to max_eval_pts via deterministic stride)
    xs_eval: np.ndarray
    ys_eval: np.ndarray
    rgb_eval: np.ndarray
    lab_eval: np.ndarray
    n_eval_total: int
    # Optimization set (<= max_opt_pts)
    xs_opt: np.ndarray
    ys_opt: np.ndarray
    rgb_opt: np.ndarray
    lab_opt: np.ndarray
    w_opt: np.ndarray
    # Coarse seed-screening set (<= 600 pts)
    xs_coarse: np.ndarray
    ys_coarse: np.ndarray
    rgb_coarse: np.ndarray
    w_coarse: np.ndarray
    # Geometry stats
    cx: float
    cy: float
    diag: float
    pca_angle: float
    pca_rx: float
    pca_ry: float
    patch_rgb: np.ndarray


def _deterministic_subsample(n_tot: int, max_n: int) -> np.ndarray | None:
    if n_tot <= max_n:
        return None
    sel = np.linspace(0, n_tot - 1, max_n).round().astype(np.int64)
    return sel


def _extract_region_sample(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
    max_opt_pts: int = 750,
    max_eval_pts: int = 4500,
) -> _RegionSample | None:
    H, W = orig_rgb.shape[:2]
    x0, y0, x1, y1 = region.bbox
    x0c = max(0, min(W - 1, int(x0)))
    y0c = max(0, min(H - 1, int(y0)))
    x1c = max(x0c + 1, min(W, int(x1)))
    y1c = max(y0c + 1, min(H, int(y1)))

    bh, bw = region.mask.shape
    patch_h = min(bh, y1c - y0c)
    patch_w = min(bw, x1c - x0c)
    if patch_h <= 0 or patch_w <= 0:
        return None

    mask = region.mask[:patch_h, :patch_w].astype(bool)
    pure = region.pure_mask[:patch_h, :patch_w].astype(bool) & mask
    patch_rgb = orig_rgb[y0c : y0c + patch_h, x0c : x0c + patch_w].astype(np.float64)

    if context is not None and context.stroke_mask is not None:
        sm = context.stroke_mask[y0c : y0c + patch_h, x0c : x0c + patch_w].astype(bool)
        pure_clean = pure & (~sm)
        if np.count_nonzero(pure_clean) >= 16:
            pure = pure_clean

    n_mask = int(np.count_nonzero(mask))
    if n_mask < 8:
        return None

    n_pure = int(np.count_nonzero(pure))
    if n_pure >= max(16, int(0.12 * n_mask)):
        eval_mask = pure
    else:
        dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        dt_mask = mask & (dt >= 1.0)
        eval_mask = dt_mask if np.count_nonzero(dt_mask) >= 12 else mask

    iy, ix = np.nonzero(eval_mask)
    n_tot = int(iy.size)
    if n_tot < 6:
        return None

    xs_all = ix.astype(np.float64) + x0c + 0.5
    ys_all = iy.astype(np.float64) + y0c + 0.5
    rgb_all = patch_rgb[iy, ix]

    sel_ev = _deterministic_subsample(n_tot, max_eval_pts)
    if sel_ev is not None:
        xs_eval = xs_all[sel_ev]
        ys_eval = ys_all[sel_ev]
        rgb_eval = rgb_all[sel_ev]
    else:
        xs_eval, ys_eval, rgb_eval = xs_all, ys_all, rgb_all
    lab_eval = rgb_to_oklab(rgb_eval)

    sel_opt = _deterministic_subsample(xs_eval.size, max_opt_pts)
    if sel_opt is not None:
        xs_opt = xs_eval[sel_opt]
        ys_opt = ys_eval[sel_opt]
        rgb_opt = rgb_eval[sel_opt]
        lab_opt = lab_eval[sel_opt]
    else:
        xs_opt, ys_opt, rgb_opt, lab_opt = xs_eval, ys_eval, rgb_eval, lab_eval
    w_opt = np.ones(xs_opt.size, dtype=np.float64)

    sel_c = _deterministic_subsample(xs_opt.size, 360)
    if sel_c is not None:
        xs_coarse = xs_opt[sel_c]
        ys_coarse = ys_opt[sel_c]
        rgb_coarse = rgb_opt[sel_c]
    else:
        xs_coarse, ys_coarse, rgb_coarse = xs_opt, ys_opt, rgb_opt
    w_coarse = np.ones(xs_coarse.size, dtype=np.float64)

    # PCA geometry on mask (subsampled if huge)
    my, mx = np.nonzero(mask)
    sel_m = _deterministic_subsample(my.size, 4000)
    if sel_m is not None:
        my, mx = my[sel_m], mx[sel_m]
    mxs = mx.astype(np.float64) + x0c + 0.5
    mys = my.astype(np.float64) + y0c + 0.5
    cx = float(np.mean(mxs))
    cy = float(np.mean(mys))
    dx = mxs - cx
    dy = mys - cy
    cov = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx_max = int(np.argmax(eigvals))
    v_maj = eigvecs[:, idx_max]
    pca_angle = float(math.atan2(v_maj[1], v_maj[0])) % math.pi
    l_maj = max(float(eigvals[idx_max]), 1.0)
    l_min = max(float(eigvals[1 - idx_max]), 1.0)
    pca_rx = max(2.5, 2.0 * math.sqrt(l_maj))
    pca_ry = max(2.0, 2.0 * math.sqrt(l_min))
    diag = max(4.0, math.hypot(float(patch_w), float(patch_h)))

    return _RegionSample(
        bbox=(x0c, y0c, x0c + patch_w, y0c + patch_h),
        eval_mask=eval_mask,
        full_mask=mask,
        xs_eval=xs_eval,
        ys_eval=ys_eval,
        rgb_eval=rgb_eval,
        lab_eval=lab_eval,
        n_eval_total=n_tot,
        xs_opt=xs_opt,
        ys_opt=ys_opt,
        rgb_opt=rgb_opt,
        lab_opt=lab_opt,
        w_opt=w_opt,
        xs_coarse=xs_coarse,
        ys_coarse=ys_coarse,
        rgb_coarse=rgb_coarse,
        w_coarse=w_coarse,
        cx=cx,
        cy=cy,
        diag=diag,
        pca_angle=pca_angle,
        pca_rx=pca_rx,
        pca_ry=pca_ry,
        patch_rgb=patch_rgb,
    )


def _linear_geom_from_angle(
    angle: float,
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    q_lo: float = 1.0,
    q_hi: float = 99.0,
) -> np.ndarray:
    ux, uy = math.cos(angle), math.sin(angle)
    proj = (xs - cx) * ux + (ys - cy) * uy
    p0 = float(np.percentile(proj, q_lo))
    p1 = float(np.percentile(proj, q_hi))
    if p1 - p0 < 1.0:
        mid = 0.5 * (p0 + p1)
        p0, p1 = mid - 1.0, mid + 1.0
    return np.array([cx + p0 * ux, cy + p0 * uy, cx + p1 * ux, cy + p1 * uy], dtype=np.float64)


def _compute_metrics(pred_rgb: np.ndarray, target_rgb: np.ndarray, target_lab: np.ndarray | None = None) -> dict[str, float]:
    diff = pred_rgb - target_rgb
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    if target_lab is None:
        de = oklab_delta_e(pred_rgb, target_rgb)
    else:
        lab_p = rgb_to_oklab(np.clip(pred_rgb, 0.0, 255.0))
        d_lab = lab_p - target_lab
        de = np.sqrt(np.sum(d_lab * d_lab, axis=-1)) * 100.0
    return {
        "mae": mae,
        "mse": mse,
        "rmse": math.sqrt(max(mse, 0.0)),
        "oklab_de": float(np.mean(de)),
        "oklab_de_p95": float(np.percentile(de, 95.0)) if de.size else 0.0,
    }


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Closed-Form Base & Porter-Duff Overlay Stop Solvers
# ---------------------------------------------------------------------------


def _hat_basis_stats(t: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = offsets.size
    t_c = np.clip(t, 0.0, 1.0)
    idx = np.clip(np.searchsorted(offsets, t_c, side="right") - 1, 0, k - 2)
    denom = np.maximum(offsets[idx + 1] - offsets[idx], 1e-6)
    frac = np.clip((t_c - offsets[idx]) / denom, 0.0, 1.0)
    return idx, frac


def _d1_matrix(k: int) -> np.ndarray:
    if k < 2:
        return np.zeros((0, k), dtype=np.float64)
    D1 = np.zeros((k - 1, k), dtype=np.float64)
    for i in range(k - 1):
        D1[i, i] = -1.0
        D1[i, i + 1] = 1.0
    return D1


def _d2_matrix(k: int) -> np.ndarray:
    if k < 3:
        return np.zeros((0, k), dtype=np.float64)
    D2 = np.zeros((k - 2, k), dtype=np.float64)
    for i in range(k - 2):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    return D2


def _solve_bounded_qp_fast(Q: np.ndarray, rhs: np.ndarray, lo: float, hi: float, n_sweeps: int = 18) -> np.ndarray:
    """Exact microsecond pure-NumPy solver for small k x k box-constrained SPD QP."""
    k = rhs.size
    try:
        x_unc = np.linalg.solve(Q, rhs)
        if np.all(x_unc >= lo) and np.all(x_unc <= hi):
            return x_unc
        x = np.clip(x_unc, lo, hi)
    except np.linalg.LinAlgError:
        x = np.full(k, 0.5 * (lo + hi), dtype=np.float64)

    diag = np.maximum(np.diag(Q), 1e-12)
    for _ in range(n_sweeps):
        max_delta = 0.0
        for i in range(k):
            ri = rhs[i] - (float(np.dot(Q[i], x)) - Q[i, i] * x[i])
            xi_new = min(hi, max(lo, ri / diag[i]))
            d = abs(xi_new - x[i])
            if d > max_delta:
                max_delta = d
            x[i] = xi_new
        if max_delta < 1e-7:
            break
    return x


def _tridiag_gram(idx: np.ndarray, f0: np.ndarray, f1: np.ndarray, w_pix: np.ndarray, k: int) -> np.ndarray:
    """Fast C-level bincount assembly of H^T diag(w_pix) H for piecewise-linear hat basis."""
    A = np.zeros((k, k), dtype=np.float64)
    diag = np.bincount(idx, weights=w_pix * f0 * f0, minlength=k) + np.bincount(
        idx + 1, weights=w_pix * f1 * f1, minlength=k
    )
    np.fill_diagonal(A, diag)
    if k >= 2:
        off = np.bincount(idx, weights=w_pix * f0 * f1, minlength=k - 1)[: k - 1]
        ar = np.arange(k - 1)
        A[ar, ar + 1] = off
        A[ar + 1, ar] = off
    return A


def _solve_weighted_stops_rgb(
    t: np.ndarray,
    offsets: np.ndarray,
    target_rgb: np.ndarray,
    pixel_scale: np.ndarray,
    weights: np.ndarray,
    ridge_d1: float = 5e-3,
    smooth_d2: float = 2e-2,
    anchor_rgb: np.ndarray | None = None,
    anchor_weight: float = 1e-3,
    clamp_bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    k = offsets.size
    idx, frac = _hat_basis_stats(t, offsets)
    f0 = 1.0 - frac
    f1 = frac
    ws = weights * pixel_scale
    A = _tridiag_gram(idx, f0, f1, ws * pixel_scale, k)
    idx1 = idx + 1
    b = np.empty((k, 3), dtype=np.float64)
    for ch in range(3):
        wy = ws * target_rgb[:, ch]
        b[:, ch] = np.bincount(idx, weights=wy * f0, minlength=k) + np.bincount(
            idx1, weights=wy * f1, minlength=k
        )

    scale = max(float(np.sum(weights * pixel_scale * pixel_scale)) / max(k, 1), 1e-4)
    D1 = _d1_matrix(k)
    D2 = _d2_matrix(k)
    if ridge_d1 > 0.0 and D1.shape[0] > 0:
        A += (ridge_d1 * scale) * (D1.T @ D1)
    if smooth_d2 > 0.0 and D2.shape[0] > 0:
        A += (smooth_d2 * scale) * (D2.T @ D2)

    if anchor_rgb is None:
        anchor_rgb = np.array([128.0, 128.0, 128.0], dtype=np.float64)
    A += (anchor_weight * scale) * np.eye(k)
    b += (anchor_weight * scale) * anchor_rgb[None, :]

    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, b, rcond=None)[0]

    if clamp_bounds is not None:
        sol = np.clip(sol, clamp_bounds[0], clamp_bounds[1])
    else:
        sol = np.clip(sol, 0.0, 255.0)
    return sol


def _solve_bounded_alpha(
    t: np.ndarray,
    offsets: np.ndarray,
    delta_rgb: np.ndarray,
    residual_rgb: np.ndarray,
    transmittance: np.ndarray,
    weights: np.ndarray,
    smooth_d2: float = 3e-2,
    l2_reg: float = 3e-3,
    max_alpha: float = 0.96,
) -> np.ndarray:
    k = offsets.size
    idx, frac = _hat_basis_stats(t, offsets)
    f0 = 1.0 - frac
    f1 = frac
    T2 = transmittance * transmittance
    s_i = weights * T2 * np.sum(delta_rgb * delta_rgb, axis=-1)
    g_i = weights * transmittance * np.sum(delta_rgb * residual_rgb, axis=-1)

    Q = _tridiag_gram(idx, f0, f1, s_i, k)
    rhs = np.bincount(idx, weights=g_i * f0, minlength=k) + np.bincount(idx + 1, weights=g_i * f1, minlength=k)

    scale = max(float(np.sum(s_i)) / max(k, 1), 1.0)
    D2 = _d2_matrix(k)
    if smooth_d2 > 0.0 and D2.shape[0] > 0:
        Q += (smooth_d2 * scale) * (D2.T @ D2)
    Q += (l2_reg * scale) * np.eye(k)
    Q = 0.5 * (Q + Q.T)
    return _solve_bounded_qp_fast(Q, rhs, 0.0, max_alpha)


def _clean_zero_alpha_stop_colors(colors: np.ndarray, opacities: np.ndarray, eps: float = 0.025) -> np.ndarray:
    """Propagate visible stop colors into near-transparent stops for Skia/Cairo/Illustrator invariance."""
    out = colors.copy()
    vis = np.flatnonzero(opacities >= eps)
    if vis.size == 0 or vis.size == opacities.size:
        return out
    for i in range(opacities.size):
        if opacities[i] < eps:
            nearest = int(vis[np.argmin(np.abs(vis - i))])
            out[i] = out[nearest]
    return out


def _solve_porter_duff_overlay_stops(
    t: np.ndarray,
    offsets: np.ndarray,
    base_rgb: np.ndarray,
    target_rgb: np.ndarray,
    weights: np.ndarray,
    transmittance: np.ndarray | None = None,
    foreground_above: np.ndarray | None = None,
    n_alt_iters: int = 3,
    max_alpha: float = 0.96,
    init_alpha: np.ndarray | None = None,
    try_gamut_init: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve optimal straight-sRGB (colors, opacities) for an SVG 1.1 Porter-Duff overlay layer.

    Combines 4M x 4M Exact Premultiplied Linear Inversion + Gamut-Bound Alpha Inversion
    with exact straight-sRGB alternating (color, bounded-alpha) refinement.
    """
    k = offsets.size
    n = t.size
    T = np.ones(n, dtype=np.float64) if transmittance is None else transmittance
    A_above = np.zeros_like(target_rgb) if foreground_above is None else foreground_above
    R_eff = (target_rgb - A_above) - T[:, None] * base_rgb

    idx, frac = _hat_basis_stats(t, offsets)
    f0 = 1.0 - frac
    f1 = frac
    mean_tgt = np.average(target_rgb, axis=0, weights=weights)

    init_alphas: list[np.ndarray] = []
    if init_alpha is not None:
        init_alphas.append(np.clip(init_alpha, 0.0, max_alpha))
    else:
        # 1) Exact 4M x 4M Premultiplied Linear System: T * (H p - (H a) * B) ~ R_eff
        M_sys = np.zeros((4 * k, 4 * k), dtype=np.float64)
        rhs_sys = np.zeros(4 * k, dtype=np.float64)
        wT2 = weights * T * T
        wT = weights * T

        H00 = _tridiag_gram(idx, f0, f1, wT2, k)
        B_sq = np.sum(base_rgb * base_rgb, axis=-1)
        wB2 = wT2 * B_sq
        Haa = _tridiag_gram(idx, f0, f1, wB2, k)
        idx1 = idx + 1

        for ch in range(3):
            s = ch * k
            M_sys[s : s + k, s : s + k] = H00
            Hpa = _tridiag_gram(idx, f0, f1, -wT2 * base_rgb[:, ch], k)
            M_sys[s : s + k, 3 * k : 4 * k] = Hpa
            M_sys[3 * k : 4 * k, s : s + k] = Hpa.T

            wR = wT * R_eff[:, ch]
            rhs_sys[s : s + k] = np.bincount(idx, weights=wR * f0, minlength=k) + np.bincount(
                idx1, weights=wR * f1, minlength=k
            )

        M_sys[3 * k : 4 * k, 3 * k : 4 * k] = Haa
        wBR = -wT * np.sum(base_rgb * R_eff, axis=-1)
        rhs_sys[3 * k : 4 * k] = np.bincount(idx, weights=wBR * f0, minlength=k) + np.bincount(
            idx1, weights=wBR * f1, minlength=k
        )

        D2 = _d2_matrix(k)
        D2T2 = D2.T @ D2 if D2.shape[0] > 0 else np.zeros((k, k))
        scale_p = max(float(np.sum(wT2)) / max(k, 1), 1e-4)
        scale_a = max(float(np.sum(wB2)) / max(k, 1), 1.0)
        for ch in range(3):
            s = ch * k
            M_sys[s : s + k, s : s + k] += (2.5e-2 * scale_p) * D2T2 + (4e-3 * scale_p) * np.eye(k)
        M_sys[3 * k : 4 * k, 3 * k : 4 * k] += (3.5e-2 * scale_a) * D2T2 + (6e-3 * scale_a) * np.eye(k)

        try:
            sol_pa = np.linalg.solve(M_sys, rhs_sys)
        except np.linalg.LinAlgError:
            sol_pa = np.linalg.lstsq(M_sys, rhs_sys, rcond=None)[0]
        a_pre = np.clip(sol_pa[3 * k : 4 * k], 0.0, max_alpha)
        init_alphas.append(a_pre)

        # 2) Exact Gamut-Bound Alpha Inversion (physical minimum feasible opacity)
        if try_gamut_init:
            T_safe = np.maximum(T, 0.08)[:, None]
            R_pix = R_eff / T_safe
            a_pos = np.where(R_pix > 0.0, R_pix / np.maximum(255.0 - base_rgb, 4.0), 0.0)
            a_neg = np.where(R_pix < 0.0, -R_pix / np.maximum(base_rgb, 4.0), 0.0)
            a_min_pix = np.clip(np.max(np.maximum(a_pos, a_neg), axis=-1), 0.0, max_alpha)
            a_gamut = np.zeros(k, dtype=np.float64)
            for m_i in range(k):
                lo_t = 0.0 if m_i == 0 else 0.5 * (offsets[m_i - 1] + offsets[m_i])
                hi_t = 1.0 if m_i == k - 1 else 0.5 * (offsets[m_i] + offsets[m_i + 1])
                in_bin = (t >= lo_t) & (t <= hi_t)
                if np.count_nonzero(in_bin) >= 3:
                    a_gamut[m_i] = float(np.clip(np.percentile(a_min_pix[in_bin], 78.0) * 1.15, 0.02, max_alpha))
                else:
                    a_gamut[m_i] = 0.15
            init_alphas.append(a_gamut)

    best_c: np.ndarray | None = None
    best_a: np.ndarray | None = None
    best_err = float("inf")

    for a_init in init_alphas:
        a_cur = a_init.copy()
        c_cur = np.tile(mean_tgt[None, :], (k, 1))
        for _ in range(max(1, n_alt_iters)):
            alpha_pix = np.clip(a_cur[idx] * f0 + a_cur[idx + 1] * f1, 0.0, 1.0)
            p_scale = T * alpha_pix
            y_c = (target_rgb - A_above) - (T * (1.0 - alpha_pix))[:, None] * base_rgb
            c_cur = _solve_weighted_stops_rgb(
                t=t,
                offsets=offsets,
                target_rgb=y_c,
                pixel_scale=p_scale,
                weights=weights,
                ridge_d1=1.5e-2,
                smooth_d2=2.5e-2,
                anchor_rgb=mean_tgt,
                anchor_weight=2e-3,
            )
            C_pix = c_cur[idx] * f0[:, None] + c_cur[idx + 1] * f1[:, None]
            delta = C_pix - base_rgb
            a_cur = _solve_bounded_alpha(
                t=t,
                offsets=offsets,
                delta_rgb=delta,
                residual_rgb=R_eff,
                transmittance=T,
                weights=weights,
                smooth_d2=3.0e-2,
                l2_reg=2.5e-3,
                max_alpha=max_alpha,
            )

        alpha_pix = np.clip(a_cur[idx] * f0 + a_cur[idx + 1] * f1, 0.0, 1.0)
        C_pix = c_cur[idx] * f0[:, None] + c_cur[idx + 1] * f1[:, None]
        pred = A_above + T[:, None] * (base_rgb * (1.0 - alpha_pix[:, None]) + C_pix * alpha_pix[:, None])
        err = float(np.mean(weights[:, None] * (pred - target_rgb) ** 2))
        if err < best_err:
            best_err = err
            best_c = c_cur
            best_a = a_cur

    assert best_c is not None and best_a is not None
    best_c = _clean_zero_alpha_stop_colors(best_c, best_a)
    return best_c, best_a


# ---------------------------------------------------------------------------
# Packing, Single-Layer & Full-Stack Analytic-Gradient L-BFGS-B Engines
# ---------------------------------------------------------------------------


def _pack_layers(
    layers: list[_LayerParam],
    bbox: tuple[int, int, int, int],
    diag: float,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Pack all layer geometries (diag-normalized to O(1)) + stops into L-BFGS-B vector."""
    x0, y0, x1, y1 = bbox
    bw, bh = float(x1 - x0), float(y1 - y0)
    cx0, cy0 = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    inv_d = 1.0 / max(diag, 1.0)
    min_log_r = math.log(max(2.5, 0.10 * diag))
    max_log_r = math.log(max(8.0, 2.5 * diag))
    vec: list[float] = []
    bounds: list[tuple[float, float]] = []

    for lyr in layers:
        if lyr.kind == "linear":
            g = lyr.geom
            vec.extend(
                [
                    (float(g[0]) - cx0) * inv_d,
                    (float(g[1]) - cy0) * inv_d,
                    (float(g[2]) - cx0) * inv_d,
                    (float(g[3]) - cy0) * inv_d,
                ]
            )
            bx = ((x0 - 1.2 * bw - cx0) * inv_d, (x1 + 1.2 * bw - cx0) * inv_d)
            by = ((y0 - 1.2 * bh - cy0) * inv_d, (y1 + 1.2 * bh - cy0) * inv_d)
            bounds.extend([bx, by, bx, by])
        else:
            g = lyr.geom
            vec.extend(
                [
                    (float(g[0]) - cx0) * inv_d,
                    (float(g[1]) - cy0) * inv_d,
                    float(g[2]),
                    float(g[3]),
                    float(g[4]),
                    float(g[5]),
                    float(g[6]),
                ]
            )
            bounds.extend(
                [
                    ((x0 - 0.9 * bw - cx0) * inv_d, (x1 + 0.9 * bw - cx0) * inv_d),
                    ((y0 - 0.9 * bh - cy0) * inv_d, (y1 + 0.9 * bh - cy0) * inv_d),
                    (min_log_r, max_log_r),
                    (-2.0 * math.pi, 3.0 * math.pi),
                    (math.log(0.18), math.log(5.5)),
                    (-3.5, 3.5),
                    (-3.5, 3.5),
                ]
            )
        c_norm = np.clip(lyr.colors / 255.0, 0.0, 1.0).ravel()
        vec.extend(float(v) for v in c_norm)
        bounds.extend([(0.0, 1.0)] * c_norm.size)

        if not lyr.is_base:
            a_clip = np.clip(lyr.opacities, 0.0, 0.98)
            vec.extend(float(v) for v in a_clip)
            bounds.extend([(0.0, 0.98)] * a_clip.size)

    return np.array(vec, dtype=np.float64), bounds


def _unpack_layers(
    x: np.ndarray,
    template: list[_LayerParam],
    bbox: tuple[int, int, int, int] = (0, 0, 1, 1),
    diag: float = 1.0,
) -> list[_LayerParam]:
    x0, y0, x1, y1 = bbox
    cx0, cy0 = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    d = max(diag, 1.0)
    out: list[_LayerParam] = []
    pos = 0
    for lyr in template:
        g_len = 4 if lyr.kind == "linear" else 7
        geom = x[pos : pos + g_len].copy()
        if lyr.kind == "linear":
            geom[0] = cx0 + geom[0] * d
            geom[1] = cy0 + geom[1] * d
            geom[2] = cx0 + geom[2] * d
            geom[3] = cy0 + geom[3] * d
        else:
            geom[0] = cx0 + geom[0] * d
            geom[1] = cy0 + geom[1] * d
        pos += g_len
        m = lyr.offsets.size
        cols = (x[pos : pos + 3 * m].reshape(m, 3) * 255.0).copy()
        pos += 3 * m
        if lyr.is_base:
            ops = np.ones(m, dtype=np.float64)
        else:
            ops = x[pos : pos + m].copy()
            pos += m
        out.append(_LayerParam(lyr.kind, geom, lyr.offsets.copy(), cols, ops, is_base=lyr.is_base))
    return out


def _joint_loss_and_grad(
    x: np.ndarray,
    template: list[_LayerParam],
    xs: np.ndarray,
    ys: np.ndarray,
    target_rgb: np.ndarray,
    target_lab: np.ndarray,
    weights: np.ndarray,
    oklab_weight: float = 0.45,
    smooth_c_reg: float = 4.0,
    smooth_a_reg: float = 8.0,
    d1_c_reg: float = 0.6,
    bbox: tuple[int, int, int, int] = (0, 0, 1, 1),
    diag: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Exact forward pass + exact analytical backprop through K-layer SVG 1.1 Porter-Duff stack."""
    layers = _unpack_layers(x, template, bbox=bbox, diag=diag)
    d_scale = max(diag, 1.0)
    K = len(layers)
    n = xs.size
    w_sum = max(float(np.sum(weights)), 1e-9)

    caches: list[dict[str, Any]] = []
    B_states: list[np.ndarray] = []

    for k_i, lyr in enumerate(layers):
        cache = _layer_forward_and_cache(lyr, xs, ys)
        caches.append(cache)
        if k_i == 0:
            B_cur = cache["C"]
        else:
            ak = cache["a"][:, None]
            B_cur = B_states[-1] * (1.0 - ak) + cache["C"] * ak
        B_states.append(B_cur)

    pred_rgb = B_states[-1]
    diff_rgb = pred_rgb - target_rgb
    mse_rgb = float(np.sum(weights[:, None] * (diff_rgb * diff_rgb))) / (3.0 * w_sum)
    dL_dpred = (1.0 - oklab_weight) * (2.0 / (3.0 * w_sum)) * (weights[:, None] * diff_rgb)
    loss = (1.0 - oklab_weight) * mse_rgb

    if oklab_weight > 0.0:
        ok_scale = 4.84
        ok_loss, d_ok_rgb = _oklab_forward_and_grad(pred_rgb, target_lab, weights)
        loss += oklab_weight * ok_scale * ok_loss
        dL_dpred += (oklab_weight * ok_scale) * d_ok_rgb

    dL_dB = dL_dpred
    grads_per_layer: list[np.ndarray] = [np.empty(0)] * K

    for k_i in range(K - 1, -1, -1):
        lyr = layers[k_i]
        cache = caches[k_i]
        if k_i == 0:
            dL_dC = dL_dB
            dL_da = np.zeros(n, dtype=np.float64)
        else:
            B_prev = B_states[k_i - 1]
            ak = cache["a"]
            dL_dC = dL_dB * ak[:, None]
            dL_da = np.sum(dL_dB * (cache["C"] - B_prev), axis=-1)
            dL_dB = dL_dB * (1.0 - ak[:, None])

        reg_l, g_lyr = _layer_backward(
            lyr, cache, xs, ys, dL_dC, dL_da, smooth_c_reg, smooth_a_reg, d1_c_reg
        )
        # Chain rule for diag-normalized spatial coordinates
        if lyr.kind == "linear":
            g_lyr[:4] *= d_scale
        else:
            g_lyr[:2] *= d_scale
        loss += reg_l
        grads_per_layer[k_i] = g_lyr

    return float(loss), np.concatenate(grads_per_layer)


def _single_overlay_lbfgsb_refine(
    sample: _RegionSample,
    base_rgb_opt: np.ndarray,
    overlay: _LayerParam,
    maxiter: int = 22,
    oklab_weight: float = 0.25,
) -> _LayerParam:
    """Fast analytic-gradient L-BFGS-B polish of one overlay layer over fixed base_rgb_opt."""
    xs, ys, tgt, tgt_lab, w = sample.xs_opt, sample.ys_opt, sample.rgb_opt, sample.lab_opt, sample.w_opt
    w_sum = max(float(np.sum(w)), 1e-9)
    d_scale = max(sample.diag, 1.0)
    x0_vec, bounds = _pack_layers([overlay], sample.bbox, sample.diag)
    x0_vec = np.array([float(np.clip(x0_vec[i], bounds[i][0], bounds[i][1])) for i in range(x0_vec.size)])

    def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
        lyr = _unpack_layers(vec, [overlay], bbox=sample.bbox, diag=sample.diag)[0]
        cache = _layer_forward_and_cache(lyr, xs, ys)
        ck = cache["C"]
        ak = cache["a"]
        pred = base_rgb_opt * (1.0 - ak[:, None]) + ck * ak[:, None]

        diff = pred - tgt
        mse = float(np.sum(w[:, None] * (diff * diff))) / (3.0 * w_sum)
        dL_dpred = (1.0 - oklab_weight) * (2.0 / (3.0 * w_sum)) * (w[:, None] * diff)
        loss = (1.0 - oklab_weight) * mse
        if oklab_weight > 0.0:
            ok_scale = 4.84
            ok_l, d_ok = _oklab_forward_and_grad(pred, tgt_lab, w)
            loss += oklab_weight * ok_scale * ok_l
            dL_dpred += (oklab_weight * ok_scale) * d_ok

        dL_dC = dL_dpred * ak[:, None]
        dL_da = np.sum(dL_dpred * (ck - base_rgb_opt), axis=-1)
        reg_l, grad = _layer_backward(lyr, cache, xs, ys, dL_dC, dL_da, 4.0, 8.0, 0.6)
        if lyr.kind == "linear":
            grad[:4] *= d_scale
        else:
            grad[:2] *= d_scale
        return float(loss + reg_l), grad

    res = minimize(
        _obj,
        x0_vec,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-5, "gtol": 1e-3},
    )
    out = _unpack_layers(res.x, [overlay], bbox=sample.bbox, diag=sample.diag)[0]
    out.colors = _clean_zero_alpha_stop_colors(out.colors, out.opacities)
    return out


def _joint_lbfgsb_refine(
    sample: _RegionSample,
    layers: list[_LayerParam],
    maxiter: int = 45,
    oklab_weight: float = 0.45,
    smooth_c_reg: float = 4.0,
) -> list[_LayerParam]:
    """Simultaneous Joint Analytic-Gradient L-BFGS-B across all layer geometries & stops."""
    if not layers:
        return layers
    x0_vec, bounds = _pack_layers(layers, sample.bbox, sample.diag)
    x0_vec = np.array([float(np.clip(x0_vec[i], bounds[i][0], bounds[i][1])) for i in range(x0_vec.size)])

    def _obj(vec: np.ndarray) -> tuple[float, np.ndarray]:
        return _joint_loss_and_grad(
            vec,
            layers,
            sample.xs_opt,
            sample.ys_opt,
            sample.rgb_opt,
            sample.lab_opt,
            sample.w_opt,
            oklab_weight=oklab_weight,
            smooth_c_reg=smooth_c_reg,
            bbox=sample.bbox,
            diag=sample.diag,
        )

    res = minimize(
        _obj,
        x0_vec,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter, "ftol": 1e-6, "gtol": 1e-4},
    )
    refined = _unpack_layers(res.x, layers, bbox=sample.bbox, diag=sample.diag)
    for lyr in refined[1:]:
        lyr.colors = _clean_zero_alpha_stop_colors(lyr.colors, lyr.opacities)

    pred_old = _eval_stack_forward(layers, sample.xs_eval, sample.ys_eval)
    pred_new = _eval_stack_forward(refined, sample.xs_eval, sample.ys_eval)
    m_old = _compute_metrics(pred_old, sample.rgb_eval, sample.lab_eval)
    m_new = _compute_metrics(pred_new, sample.rgb_eval, sample.lab_eval)
    score_old = m_old["mae"] + 1.15 * m_old["oklab_de"]
    score_new = m_new["mae"] + 1.15 * m_new["oklab_de"]
    return refined if score_new <= score_old + 0.04 else layers


# ---------------------------------------------------------------------------
# Fast Single Gradient Solver (Linear vs Rotated Elliptical Radial)
# ---------------------------------------------------------------------------


def _fit_base_linear(sample: _RegionSample, n_stops: int = 6) -> tuple[_LayerParam, float]:
    """Multi-angle sweep + fast analytic-gradient L-BFGS-B polish for single linear gradient."""
    xs_c, ys_c, rgb_c, w_c = sample.xs_coarse, sample.ys_coarse, sample.rgb_coarse, sample.w_coarse
    lo = np.maximum(0.0, np.percentile(rgb_c, 0.5, axis=0) - 8.0)
    hi = np.minimum(255.0, np.percentile(rgb_c, 99.5, axis=0) + 8.0)
    mean_rgb = np.mean(rgb_c, axis=0)
    ones_c = np.ones(xs_c.size, dtype=np.float64)

    angles = list(np.linspace(0.0, math.pi, 12, endpoint=False))
    angles.extend([sample.pca_angle, (sample.pca_angle + 0.5 * math.pi) % math.pi])

    A_lin = np.column_stack([xs_c - sample.cx, ys_c - sample.cy, ones_c])
    coef, _, _, _ = np.linalg.lstsq(A_lin, rgb_c, rcond=None)
    gx, gy = coef[0], coef[1]
    J_lin = np.array([[np.dot(gx, gx), np.dot(gx, gy)], [np.dot(gx, gy), np.dot(gy, gy)]], dtype=np.float64)
    ev, evec = np.linalg.eigh(J_lin)
    dom_v = evec[:, int(np.argmax(ev))]
    angles.append(float(math.atan2(dom_v[1], dom_v[0])) % math.pi)

    uni_offs = np.linspace(0.0, 1.0, max(2, n_stops))
    best_ang = angles[0]
    best_mse = float("inf")
    best_cols = np.tile(mean_rgb[None, :], (uni_offs.size, 1))
    best_geom = _linear_geom_from_angle(best_ang, xs_c, ys_c, sample.cx, sample.cy)

    for ang in angles:
        geom = _linear_geom_from_angle(ang, xs_c, ys_c, sample.cx, sample.cy)
        t, _ = _eval_t_linear(geom, xs_c, ys_c)
        cols = _solve_weighted_stops_rgb(t, uni_offs, rgb_c, ones_c, w_c, 4e-3, 1.5e-2, mean_rgb, 1e-3, (lo, hi))
        pred, _, _, _, _ = _eval_stops_fast(t, uni_offs, cols, np.ones(uni_offs.size))
        mse = float(np.mean((pred - rgb_c) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_ang = ang
            best_geom = geom
            best_cols = cols

    # Adaptive OKLab knots + fast analytic-gradient L-BFGS-B polish of (x1, y1, x2, y2, stops)
    t_opt, _ = _eval_t_linear(best_geom, sample.xs_opt, sample.ys_opt)
    offs = adaptive_knot_offsets(t_opt, sample.rgb_opt, n_stops=n_stops)
    stops0 = fit_stops_lsq(t_opt, sample.rgb_opt, offs, ridge=8e-3, smooth_reg=2e-2, suppress_dips=True)
    cols0 = np.array([s.color for s in stops0], dtype=np.float64)
    offs_arr = np.array([s.offset for s in stops0], dtype=np.float64)
    init_lyr = _LayerParam("linear", best_geom, offs_arr, cols0, np.ones(offs_arr.size), is_base=True)

    polished = _joint_lbfgsb_refine(sample, [init_lyr], maxiter=32, oklab_weight=0.30, smooth_c_reg=1.5)[0]

    # Final adaptive-knot + dip-suppressed refit on eval pixels (matches _fit_base_radial)
    t_ev, _ = _eval_t_linear(polished.geom, sample.xs_eval, sample.ys_eval)
    offs_ad = adaptive_knot_offsets(t_ev, sample.rgb_eval, n_stops=n_stops)
    stops_f = fit_stops_lsq(t_ev, sample.rgb_eval, offs_ad, ridge=4e-3, smooth_reg=1.0e-2, suppress_dips=True)
    cols_f = np.array([s.color for s in stops_f], dtype=np.float64)
    offs_f = np.array([s.offset for s in stops_f], dtype=np.float64)
    pred_p, _, _, _, _ = _eval_stops_fast(t_ev, polished.offsets, polished.colors, polished.opacities)
    pred_f, _, _, _, _ = _eval_stops_fast(t_ev, offs_f, cols_f, np.ones(offs_f.size))
    mae_p = float(np.mean(np.abs(pred_p - sample.rgb_eval)))
    mae_f = float(np.mean(np.abs(pred_f - sample.rgb_eval)))
    if mae_f <= mae_p + 0.10:
        polished = _LayerParam("linear", polished.geom, offs_f, cols_f, np.ones(offs_f.size), is_base=True)
        return polished, mae_f
    return polished, mae_p


def _find_radial_seeds(sample: _RegionSample, field_rgb: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> list[np.ndarray]:
    """Generate physics-guided multi-start elliptical radial seeds (bright/dark/chroma/centered)."""
    rx0 = max(3.0, sample.pca_rx * 1.08)
    sy0 = float(np.clip(sample.pca_ry / max(sample.pca_rx, 1.0), 0.28, 1.0))
    phi0 = sample.pca_angle

    lum = rgb_luma(field_rgb)
    mean_rgb = np.mean(field_rgb, axis=0)
    dist_mean = np.linalg.norm(field_rgb - mean_rgb[None, :], axis=-1)

    seeds: list[np.ndarray] = [
        np.array([sample.cx, sample.cy, math.log(rx0), phi0, math.log(sy0), 0.0, 0.0], dtype=np.float64)
    ]

    def _seed_toward(px: float, py: float, radius_mult: float = 1.10, centered_on_peak: bool = False) -> np.ndarray:
        if centered_on_peak:
            return np.array(
                [px, py, math.log(max(3.0, rx0 * radius_mult)), phi0, math.log(sy0), 0.0, 0.0],
                dtype=np.float64,
            )
        dx = px - sample.cx
        dy = py - sample.cy
        c_p, s_p = math.cos(phi0), math.sin(phi0)
        rx = max(3.0, rx0 * radius_mult)
        fu = (dx * c_p + dy * s_p) / rx
        fv = (-dx * s_p + dy * c_p) / (rx * sy0)
        uf, vf = _uv_from_disk(fu * 0.85, fv * 0.85)
        return np.array([sample.cx, sample.cy, math.log(rx), phi0, math.log(sy0), uf, vf], dtype=np.float64)

    hi_mask = lum >= np.percentile(lum, 94.0)
    if np.count_nonzero(hi_mask) >= 2:
        hx, hy = float(np.mean(xs[hi_mask])), float(np.mean(ys[hi_mask]))
        seeds.append(_seed_toward(hx, hy, 1.10, centered_on_peak=False))
        seeds.append(_seed_toward(hx, hy, 0.92, centered_on_peak=True))

    lo_mask = lum <= np.percentile(lum, 6.0)
    if np.count_nonzero(lo_mask) >= 2:
        lx, ly = float(np.mean(xs[lo_mask])), float(np.mean(ys[lo_mask]))
        seeds.append(_seed_toward(lx, ly, 1.10, centered_on_peak=False))

    pk_mask = dist_mean >= np.percentile(dist_mean, 93.0)
    if np.count_nonzero(pk_mask) >= 2:
        kx, ky = float(np.mean(xs[pk_mask])), float(np.mean(ys[pk_mask]))
        seeds.append(_seed_toward(kx, ky, 0.88, centered_on_peak=True))

    return seeds


def _fit_base_radial(sample: _RegionSample, n_stops: int = 6) -> tuple[_LayerParam, float]:
    """Multi-start rotated elliptical non-centered radial gradient solver via analytic L-BFGS-B."""
    xs_c, ys_c, rgb_c, w_c = sample.xs_coarse, sample.ys_coarse, sample.rgb_coarse, sample.w_coarse
    lo = np.maximum(0.0, np.percentile(rgb_c, 0.5, axis=0) - 8.0)
    hi = np.minimum(255.0, np.percentile(rgb_c, 99.5, axis=0) + 8.0)
    mean_rgb = np.mean(rgb_c, axis=0)
    ones_c = np.ones(xs_c.size, dtype=np.float64)
    uni_offs = np.linspace(0.0, 1.0, max(2, n_stops))

    seeds = _find_radial_seeds(sample, rgb_c, xs_c, ys_c)
    scored: list[tuple[float, np.ndarray, np.ndarray]] = []
    for s in seeds:
        t_v, _ = _eval_t_radial(s, xs_c, ys_c)
        c_v = _solve_weighted_stops_rgb(t_v, uni_offs, rgb_c, ones_c, w_c, 4e-3, 1.5e-2, mean_rgb, 1e-3, (lo, hi))
        pred_v, _, _, _, _ = _eval_stops_fast(t_v, uni_offs, c_v, np.ones(uni_offs.size))
        mse = float(np.mean((pred_v - rgb_c) ** 2))
        scored.append((mse, s, c_v))
    scored.sort(key=lambda item: item[0])

    # Refine top 2 seeds with fast analytic-gradient L-BFGS-B (7D elliptical geom + stops!)
    best_lyr: _LayerParam | None = None
    best_mae = float("inf")
    for _, seed, c_init in scored[:2]:
        lyr0 = _LayerParam("radial", seed.copy(), uni_offs.copy(), c_init.copy(), np.ones(uni_offs.size), is_base=True)
        pol = _joint_lbfgsb_refine(sample, [lyr0], maxiter=28, oklab_weight=0.35)[0]
        t_ev, _ = _eval_t_radial(pol.geom, sample.xs_eval, sample.ys_eval)
        pred_ev, _, _, _, _ = _eval_stops_fast(t_ev, pol.offsets, pol.colors, pol.opacities)
        mae = float(np.mean(np.abs(pred_ev - sample.rgb_eval)))
        if mae < best_mae:
            best_mae = mae
            best_lyr = pol

    assert best_lyr is not None
    # Adaptive knot refit on eval pixels
    t_ev, _ = _eval_t_radial(best_lyr.geom, sample.xs_eval, sample.ys_eval)
    offs_ad = adaptive_knot_offsets(t_ev, sample.rgb_eval, n_stops=n_stops)
    stops_ad = fit_stops_lsq(t_ev, sample.rgb_eval, offs_ad, ridge=6e-3, smooth_reg=1.8e-2, suppress_dips=True)
    cols_ad = np.array([s.color for s in stops_ad], dtype=np.float64)
    offs_arr = np.array([s.offset for s in stops_ad], dtype=np.float64)
    pred_ad, _, _, _, _ = _eval_stops_fast(t_ev, offs_arr, cols_ad, np.ones(offs_arr.size))
    mae_ad = float(np.mean(np.abs(pred_ad - sample.rgb_eval)))
    if mae_ad <= best_mae + 0.10:
        best_lyr = _LayerParam("radial", best_lyr.geom, offs_arr, cols_ad, np.ones(offs_arr.size), is_base=True)
        best_mae = mae_ad
    return best_lyr, best_mae


def _layer_to_svg_paint(
    layer: _LayerParam,
    grad_id: str,
    prune_stops: bool = True,
) -> LinearGradientSpec | RadialGradientSpec:
    """Convert internal _LayerParam into clean Illustrator-safe SVG 1.1 GradientSpec."""
    cols = np.clip(layer.colors, 0.0, 255.0)
    ops = np.ones_like(layer.opacities) if layer.is_base else np.clip(layer.opacities, 0.0, 1.0)
    if not layer.is_base:
        ops = np.where(ops < 0.015, 0.0, ops)
        cols = _clean_zero_alpha_stop_colors(cols, ops, eps=0.02)

    stops = tuple(
        GradientStop(
            offset=round(float(np.clip(layer.offsets[i], 0.0, 1.0)), 4),
            color=(int(round(cols[i, 0])), int(round(cols[i, 1])), int(round(cols[i, 2]))),
            opacity=1.0 if layer.is_base else round(float(ops[i]), 4),
        ).clamped()
        for i in range(layer.offsets.size)
    )
    if prune_stops and len(stops) > 2:
        stops = simplify_stops(stops, max_de_err=0.55, min_stops=2)

    if layer.kind == "linear":
        x1, y1, x2, y2 = (float(v) for v in layer.geom)
        if math.hypot(x2 - x1, y2 - y1) < 1e-2:
            x2 = x1 + 1.0
        return LinearGradientSpec(id=grad_id, x1=x1, y1=y1, x2=x2, y2=y2, stops=stops)

    cx, cy, log_rx, phi, log_sy, u_f, v_f = (float(v) for v in layer.geom)
    rx = max(0.5, math.exp(min(10.0, max(-4.0, log_rx))))
    sy = math.exp(min(3.0, max(-3.0, log_sy)))
    fu, fv, _ = _disk_from_uv(u_f, v_f)

    if sy > 1.0:
        rx = rx * sy
        sy = 1.0 / sy
        phi = phi + 0.5 * math.pi
        fu, fv = fv, -fu

    phi_deg = math.degrees(phi) % 360.0
    if abs(sy - 1.0) < 0.008:
        c_p, s_p = math.cos(phi), math.sin(phi)
        fx = cx + rx * (fu * c_p - fv * s_p)
        fy = cy + rx * (fu * s_p + fv * c_p)
        return RadialGradientSpec(
            id=grad_id,
            cx=cx,
            cy=cy,
            r=rx,
            fx=fx,
            fy=fy,
            stops=stops,
            gradient_transform=None,
        ).clamped_focal(0.85)

    fx = fu * rx
    fy = fv * rx
    tf = f"translate({cx:.2f},{cy:.2f}) rotate({phi_deg:.2f}) scale(1,{sy:.4f})"
    return RadialGradientSpec(
        id=grad_id,
        cx=0.0,
        cy=0.0,
        r=rx,
        fx=fx,
        fy=fy,
        stops=stops,
        gradient_transform=tf,
    ).clamped_focal(0.85)


def fit_single_gradient(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    n_stops: int = 6,
    *,
    allow_solid: bool = False,
    context: SceneContext | None = None,
) -> tuple[SvgPaint, float]:
    """Fast high-accuracy single linear vs rotated elliptical radial gradient solver (M1/M2).

    Returns (best_paint, mae_on_region_interior).
    """
    sample = _extract_region_sample(region, orig_rgb, context=context, max_opt_pts=750)
    if sample is None:
        x0, y0, x1, y1 = region.bbox
        patch = orig_rgb[max(0, y0) : max(1, y1), max(0, x0) : max(1, x1)]
        med = np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.array([128.0, 128.0, 128.0])
        col = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
        if allow_solid:
            return SolidPaint(col), 0.0
        g = LinearGradientSpec(
            f"t08_{region.region_id}_L0",
            float(x0),
            float(y0),
            float(max(x1, x0 + 1)),
            float(y0),
            (GradientStop(0.0, col), GradientStop(1.0, col)),
        )
        return g, 0.0

    lin_layer, lin_mae = _fit_base_linear(sample, n_stops=n_stops)
    rad_layer, rad_mae = _fit_base_radial(sample, n_stops=n_stops)

    if rad_mae + 0.30 < lin_mae:
        best_layer, best_mae = rad_layer, rad_mae
    else:
        best_layer, best_mae = lin_layer, lin_mae

    if allow_solid:
        med = np.median(sample.rgb_eval, axis=0)
        solid_mae = float(np.mean(np.abs(sample.rgb_eval - med[None, :])))
        if solid_mae <= 1.2 and (solid_mae - best_mae) < 0.35:
            col = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
            return SolidPaint(col), solid_mae

    paint = _layer_to_svg_paint(best_layer, f"t08_{region.region_id}_L0", prune_stops=True)
    return paint, best_mae


# ---------------------------------------------------------------------------
# Region Suitability Scorer (`score_region`)
# ---------------------------------------------------------------------------


def score_region(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    context: SceneContext | None = None,
) -> float:
    """Score [0, 1] how strongly a region benefits from Multi-Gradient Joint Stacking.

    Uses robust Huberized L1 low-frequency residual energy + 2D OKLab rank-2 structure
    so smooth multi-axis / dual-lit / multi-hue regions score high (0.65-0.98) while flat
    solids, exact single gradients, strokes, and noisy high-frequency textures score low.
    """
    if region.is_stroke_or_text or region.area < 24 or region.width < 4 or region.height < 4:
        return 0.0

    sample = _extract_region_sample(region, orig_rgb, context=context, max_opt_pts=800, max_eval_pts=2400)
    if sample is None or sample.xs_eval.size < 16:
        return 0.0

    med = np.median(sample.rgb_coarse, axis=0)
    solid_mae = float(np.mean(np.abs(sample.rgb_coarse - med[None, :])))
    if solid_mae < 1.8:
        return 0.0

    # Fast single-gradient baseline (8-angle linear + 3 radial seeds)
    xs_c, ys_c, rgb_c, w_c = sample.xs_coarse, sample.ys_coarse, sample.rgb_coarse, sample.w_coarse
    ones_c = np.ones(xs_c.size, dtype=np.float64)
    mean_rgb = np.mean(rgb_c, axis=0)
    offs_q = np.linspace(0.0, 1.0, 6)
    best_mse = float("inf")
    best_layer: _LayerParam | None = None

    for ang in list(np.linspace(0.0, math.pi, 8, endpoint=False)) + [sample.pca_angle]:
        g = _linear_geom_from_angle(ang, xs_c, ys_c, sample.cx, sample.cy)
        t_v, _ = _eval_t_linear(g, xs_c, ys_c)
        c_v = _solve_weighted_stops_rgb(t_v, offs_q, rgb_c, ones_c, w_c, 5e-3, 2e-2, mean_rgb, 1e-3)
        p_v, _, _, _, _ = _eval_stops_fast(t_v, offs_q, c_v, np.ones(offs_q.size))
        mse = float(np.mean((p_v - rgb_c) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_layer = _LayerParam("linear", g, offs_q, c_v, np.ones(offs_q.size), is_base=True)

    for seed in _find_radial_seeds(sample, rgb_c, xs_c, ys_c)[:3]:
        t_v, _ = _eval_t_radial(seed, xs_c, ys_c)
        c_v = _solve_weighted_stops_rgb(t_v, offs_q, rgb_c, ones_c, w_c, 5e-3, 2e-2, mean_rgb, 1e-3)
        p_v, _, _, _, _ = _eval_stops_fast(t_v, offs_q, c_v, np.ones(offs_q.size))
        mse = float(np.mean((p_v - rgb_c) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_layer = _LayerParam("radial", seed, offs_q, c_v, np.ones(offs_q.size), is_base=True)

    assert best_layer is not None
    # Downsample very large patches for fast spatial smoothness check (max side <= 220px)
    x0, y0, x1, y1 = sample.bbox
    bh, bw = sample.eval_mask.shape
    scale = min(1.0, 220.0 / max(bw, bh))
    if scale < 0.99:
        sw, sh = max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))
        patch_s = cv2.resize(sample.patch_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(sample.eval_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        gx_grid, gy_grid = np.meshgrid(
            np.linspace(x0 + 0.5, x1 - 0.5, sw),
            np.linspace(y0 + 0.5, y1 - 0.5, sh),
        )
    else:
        sw, sh = bw, bh
        patch_s = sample.patch_rgb
        mask_s = sample.eval_mask
        gx_grid, gy_grid = np.meshgrid(
            np.arange(x0, x1, dtype=np.float64) + 0.5,
            np.arange(y0, y1, dtype=np.float64) + 0.5,
        )

    if np.count_nonzero(mask_s) < 9:
        return 0.0

    t_grid, _ = _eval_t(best_layer, gx_grid.ravel(), gy_grid.ravel())
    pred_grid, _, _, _, _ = _eval_stops_fast(t_grid, best_layer.offsets, best_layer.colors, best_layer.opacities)
    pred_img = pred_grid.reshape(sh, sw, 3)

    res_img = patch_s - pred_img
    r_raw_all = res_img[mask_s]
    mae_1 = float(np.mean(np.abs(r_raw_all)))
    de_1 = float(np.mean(oklab_delta_e(pred_img[mask_s], patch_s[mask_s])))
    if mae_1 < 1.25 and de_1 < 1.35:
        return 0.05

    # Robust Huberized clipping of stray >3.5*MAD outlier spikes (e.g. unmasked 1px edges)
    med_abs = float(np.median(np.abs(r_raw_all)))
    clip_lim = max(12.0, 4.0 * max(med_abs, 2.0))
    res_clip = np.clip(res_img, -clip_lim, clip_lim)

    m_f = mask_s.astype(np.float64)
    dt_s = cv2.distanceTransform(mask_s.astype(np.uint8), cv2.DIST_L2, 3)
    half_thick = float(np.percentile(dt_s[mask_s], 75.0)) if np.any(mask_s) else 3.0
    sigma = float(np.clip(0.32 * half_thick, 1.15, 4.2))
    ksize = max(5, (int(2 * round(2.5 * sigma) + 1)) | 1)
    m_blur = np.maximum(cv2.GaussianBlur(m_f, (ksize, ksize), sigma, borderType=cv2.BORDER_CONSTANT), 1e-5)
    res_smooth = np.empty_like(res_clip)
    for ch in range(3):
        res_smooth[:, :, ch] = (
            cv2.GaussianBlur(res_clip[:, :, ch] * m_f, (ksize, ksize), sigma, borderType=cv2.BORDER_CONSTANT) / m_blur
        )

    r_c = res_clip[mask_s]
    r_lf = res_smooth[mask_s]
    mae_clip = float(np.mean(np.abs(r_c)))
    smooth_mae = float(np.mean(np.abs(r_lf)))
    # Robust L1 low-frequency fraction: ~0.65-0.98 for smooth 2D shading, ~0.08-0.26 for high-freq noise/stipple
    lf_ratio_l1 = float(np.clip(smooth_mae / max(mae_clip, 1e-6), 0.0, 1.0))

    # 2D rank-2 ratio of smoothed OKLab color field
    lab_img = rgb_to_oklab(patch_s)
    lab_smooth = np.empty_like(lab_img)
    for ch in range(3):
        lab_smooth[:, :, ch] = cv2.GaussianBlur(lab_img[:, :, ch] * m_f, (ksize, ksize), sigma) / m_blur
    inner = cv2.erode(mask_s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(inner) < 9:
        inner = mask_s
    J = np.zeros((2, 2), dtype=np.float64)
    for ch, wt in ((0, 1.0), (1, 1.8), (2, 1.8)):
        gy_c, gx_c = np.gradient(lab_smooth[:, :, ch])
        vx = gx_c[inner]
        vy = gy_c[inner]
        J[0, 0] += wt * float(np.mean(vx * vx))
        J[0, 1] += wt * float(np.mean(vx * vy))
        J[1, 1] += wt * float(np.mean(vy * vy))
    J[1, 0] = J[0, 1]
    ev = np.linalg.eigvalsh(J)
    rank2_ratio = float(max(0.0, ev[0]) / max(ev[1], 1e-9))

    err_term = float(np.clip((smooth_mae - 0.85) / 5.5, 0.0, 1.0))
    de_term = float(np.clip((de_1 * lf_ratio_l1 - 0.95) / 4.2, 0.0, 1.0))
    mag_term = max(err_term, de_term)
    smooth_term = float(np.clip((lf_ratio_l1 - 0.34) / 0.36, 0.0, 1.0))
    rank_bonus = 0.16 * float(np.clip(rank2_ratio / 0.18, 0.0, 1.0))

    score = (0.86 * mag_term + rank_bonus * float(np.clip(smooth_mae / 2.0, 0.0, 1.0))) * smooth_term
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Route A: Greedy Residual Boosting with Exact Porter-Duff Alpha Inversion
# ---------------------------------------------------------------------------


def _fit_next_overlay_greedy(
    sample: _RegionSample,
    cur_base_opt: np.ndarray,
    cur_base_coarse: np.ndarray,
    prev_layers: list[_LayerParam],
    n_stops: int = 6,
    allow_radial: bool = True,
    max_alpha: float = 0.96,
) -> tuple[_LayerParam, float]:
    """Fast coarse seed screen + exact analytic-gradient L-BFGS-B polish for next overlay layer."""
    xs_c, ys_c, rgb_c, w_c = sample.xs_coarse, sample.ys_coarse, sample.rgb_coarse, sample.w_coarse
    xs_o, ys_o, rgb_o, w_o = sample.xs_opt, sample.ys_opt, sample.rgb_opt, sample.w_opt
    res_c = rgb_c - cur_base_coarse
    uni_offs = np.linspace(0.0, 1.0, max(2, n_stops))

    # --- 1) Fast coarse angle screen for linear overlay ---
    A_lin = np.column_stack([xs_c - sample.cx, ys_c - sample.cy, np.ones(xs_c.size, dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A_lin, res_c, rcond=None)
    gx, gy = coef[0], coef[1]
    J_res = np.array([[np.dot(gx, gx), np.dot(gx, gy)], [np.dot(gx, gy), np.dot(gy, gy)]], dtype=np.float64)
    ev, evec = np.linalg.eigh(J_res)
    dom_v = evec[:, int(np.argmax(ev))]
    res_ang = float(math.atan2(dom_v[1], dom_v[0])) % math.pi

    angles = list(np.linspace(0.0, math.pi, 10, endpoint=False))
    angles.extend([res_ang, (res_ang + 0.5 * math.pi) % math.pi, sample.pca_angle, (sample.pca_angle + 0.5 * math.pi) % math.pi])
    for pl in prev_layers:
        if pl.kind == "linear":
            pa = math.atan2(pl.geom[3] - pl.geom[1], pl.geom[2] - pl.geom[0])
            angles.append((pa + 0.5 * math.pi) % math.pi)

    best_lin_mse = float("inf")
    best_lin_geom = _linear_geom_from_angle(res_ang, xs_c, ys_c, sample.cx, sample.cy)
    for ang in angles:
        g = _linear_geom_from_angle(ang, xs_c, ys_c, sample.cx, sample.cy)
        t_v, _ = _eval_t_linear(g, xs_c, ys_c)
        c_v, a_v = _solve_porter_duff_overlay_stops(
            t_v, uni_offs, cur_base_coarse, rgb_c, w_c, n_alt_iters=1, max_alpha=max_alpha, try_gamut_init=False
        )
        C_p, A_p, _, _, _ = _eval_stops_fast(t_v, uni_offs, c_v, a_v)
        pred = cur_base_coarse * (1.0 - A_p[:, None]) + C_p * A_p[:, None]
        mse = float(np.mean((pred - rgb_c) ** 2))
        if mse < best_lin_mse:
            best_lin_mse = mse
            best_lin_geom = g

    # Full 2-init Porter-Duff solve + fast analytic L-BFGS-B polish for linear overlay
    t_lin, _ = _eval_t_linear(best_lin_geom, xs_o, ys_o)
    lin_c, lin_a = _solve_porter_duff_overlay_stops(
        t_lin, uni_offs, cur_base_opt, rgb_o, w_o, n_alt_iters=3, max_alpha=max_alpha, try_gamut_init=True
    )
    lin_lyr = _LayerParam("linear", best_lin_geom, uni_offs.copy(), lin_c, lin_a, is_base=False)
    lin_lyr = _single_overlay_lbfgsb_refine(sample, cur_base_opt, lin_lyr, maxiter=16, oklab_weight=0.0)
    t_l2, _ = _eval_t_linear(lin_lyr.geom, xs_o, ys_o)
    C_l, A_l, _, _, _ = _eval_stops_fast(t_l2, lin_lyr.offsets, lin_lyr.colors, lin_lyr.opacities)
    lin_mse = float(np.mean((cur_base_opt * (1.0 - A_l[:, None]) + C_l * A_l[:, None] - rgb_o) ** 2))

    best_layer = lin_lyr
    best_mse = lin_mse

    # --- 2) Fast coarse seed screen + analytic L-BFGS-B polish for rotated elliptical radial overlay ---
    if allow_radial:
        res_lum = rgb_luma(res_c)
        res_mag = np.linalg.norm(res_c, axis=-1)
        phi0 = sample.pca_angle
        rx0 = max(3.0, sample.pca_rx * 0.85)
        sy0 = float(np.clip(sample.pca_ry / max(sample.pca_rx, 1.0), 0.30, 1.0))

        rad_seeds: list[np.ndarray] = [
            np.array([sample.cx, sample.cy, math.log(rx0 * 1.10), phi0, math.log(sy0), 0.0, 0.0], dtype=np.float64),
        ]
        pos_m = res_lum >= np.percentile(res_lum, 92.0)
        if np.count_nonzero(pos_m) >= 3 and float(np.mean(res_lum[pos_m])) > 1.8:
            px, py = float(np.mean(xs_c[pos_m])), float(np.mean(ys_c[pos_m]))
            rad_seeds.append(
                np.array([px, py, math.log(max(3.0, 0.36 * sample.pca_rx)), phi0, math.log(0.85), 0.0, 0.0], dtype=np.float64)
            )
        neg_m = res_lum <= np.percentile(res_lum, 8.0)
        if np.count_nonzero(neg_m) >= 3 and float(np.mean(res_lum[neg_m])) < -1.8:
            nx, ny = float(np.mean(xs_c[neg_m])), float(np.mean(ys_c[neg_m]))
            rad_seeds.append(
                np.array([nx, ny, math.log(max(3.0, 0.38 * sample.pca_rx)), phi0, math.log(0.85), 0.0, 0.0], dtype=np.float64)
            )
        mag_m = res_mag >= np.percentile(res_mag, 92.0)
        if np.count_nonzero(mag_m) >= 3:
            mx, my = float(np.mean(xs_c[mag_m])), float(np.mean(ys_c[mag_m]))
            rad_seeds.append(
                np.array([mx, my, math.log(max(3.0, 0.50 * sample.pca_rx)), phi0, math.log(sy0), 0.0, 0.0], dtype=np.float64)
            )

        scored_r: list[tuple[float, np.ndarray]] = []
        for s in rad_seeds:
            t_v, _ = _eval_t_radial(s, xs_c, ys_c)
            c_v, a_v = _solve_porter_duff_overlay_stops(
                t_v, uni_offs, cur_base_coarse, rgb_c, w_c, n_alt_iters=1, max_alpha=max_alpha, try_gamut_init=False
            )
            C_p, A_p, _, _, _ = _eval_stops_fast(t_v, uni_offs, c_v, a_v)
            pred = cur_base_coarse * (1.0 - A_p[:, None]) + C_p * A_p[:, None]
            scored_r.append((float(np.mean((pred - rgb_c) ** 2)), s))
        scored_r.sort(key=lambda item: item[0])

        for _, seed in scored_r[:2]:
            t_r, _ = _eval_t_radial(seed, xs_o, ys_o)
            rad_c, rad_a = _solve_porter_duff_overlay_stops(
                t_r, uni_offs, cur_base_opt, rgb_o, w_o, n_alt_iters=3, max_alpha=max_alpha, try_gamut_init=True
            )
            rad_lyr = _LayerParam("radial", seed.copy(), uni_offs.copy(), rad_c, rad_a, is_base=False)
            rad_lyr = _single_overlay_lbfgsb_refine(sample, cur_base_opt, rad_lyr, maxiter=22, oklab_weight=0.0)
            t_r2, _ = _eval_t_radial(rad_lyr.geom, xs_o, ys_o)
            C_r, A_r, _, _, _ = _eval_stops_fast(t_r2, rad_lyr.offsets, rad_lyr.colors, rad_lyr.opacities)
            rad_mse = float(np.mean((cur_base_opt * (1.0 - A_r[:, None]) + C_r * A_r[:, None] - rgb_o) ** 2))
            if rad_mse < best_mse * 0.99:
                best_layer = rad_lyr
                best_mse = rad_mse

    return best_layer, best_mse


def _bic_score(mse: float, n_pixels: int, layers: list[_LayerParam]) -> float:
    """Spatial-correlation-adjusted BIC for parsimonious gradient layer stopping."""
    n_eff = max(40.0, min(float(n_pixels), float(n_pixels) / 5.0))
    p_eff = 0.0
    for lyr in layers:
        g_dof = 3.0 if lyr.kind == "linear" else 6.0
        s_dof = 1.4 * lyr.offsets.size if lyr.is_base else 1.9 * lyr.offsets.size
        p_eff += g_dof + s_dof
    return 3.0 * n_eff * math.log(max(mse, 0.30)) + 0.50 * p_eff * math.log(3.0 * n_eff)


def _route_a_greedy(
    sample: _RegionSample,
    max_layers: int = 3,
    n_stops: int = 6,
    allow_radial_overlays: bool = True,
    use_bic_stopping: bool = True,
) -> tuple[list[_LayerParam], dict[str, Any]]:
    """Route A: Greedy Residual Boosting with Exact Porter-Duff Alpha Inversion & BIC Stopping."""
    lin0, lin_mae = _fit_base_linear(sample, n_stops=n_stops)
    rad0, rad_mae = _fit_base_radial(sample, n_stops=n_stops)
    base = rad0 if (rad_mae + 0.30 < lin_mae) else lin0
    layers: list[_LayerParam] = [base]

    pred_ev = _eval_stack_forward(layers, sample.xs_eval, sample.ys_eval)
    cur_m = _compute_metrics(pred_ev, sample.rgb_eval, sample.lab_eval)
    cur_bic = _bic_score(cur_m["mse"], sample.n_eval_total, layers)
    history = [{"k": 1, "mae": cur_m["mae"], "oklab_de": cur_m["oklab_de"], "bic": cur_bic, "kind": base.kind}]

    for k in range(2, max_layers + 1):
        if use_bic_stopping and cur_m["mae"] < 0.70 and cur_m["oklab_de"] < 0.70:
            break
        cur_opt = _eval_stack_forward(layers, sample.xs_opt, sample.ys_opt)
        cur_coarse = _eval_stack_forward(layers, sample.xs_coarse, sample.ys_coarse)
        ov, _ = _fit_next_overlay_greedy(
            sample,
            cur_opt,
            cur_coarse,
            layers,
            n_stops=n_stops,
            allow_radial=allow_radial_overlays,
        )
        if float(np.max(ov.opacities)) < 0.03:
            break

        cand_layers = layers + [ov]
        cand_ev = _eval_stack_forward(cand_layers, sample.xs_eval, sample.ys_eval)
        cand_m = _compute_metrics(cand_ev, sample.rgb_eval, sample.lab_eval)
        cand_bic = _bic_score(cand_m["mse"], sample.n_eval_total, cand_layers)

        mae_gain = cur_m["mae"] - cand_m["mae"]
        de_gain = cur_m["oklab_de"] - cand_m["oklab_de"]
        rel_mse_drop = (cur_m["mse"] - cand_m["mse"]) / max(cur_m["mse"], 1e-6)

        if use_bic_stopping:
            if not (cand_bic < cur_bic and (mae_gain >= 0.25 or de_gain >= 0.25) and rel_mse_drop >= 0.07):
                break
        elif mae_gain <= 0.02 and de_gain <= 0.02:
            break

        layers = cand_layers
        cur_m = cand_m
        cur_bic = cand_bic
        history.append({"k": k, "mae": cur_m["mae"], "oklab_de": cur_m["oklab_de"], "bic": cur_bic, "kind": ov.kind})

    return layers, {"route": "route_a", "history": history, "metrics": cur_m}


# ---------------------------------------------------------------------------
# Route B: Alternating Exact-Transmittance Coordinate + Analytic-Grad L-BFGS-B
# ---------------------------------------------------------------------------


def _compute_transmittance_and_fg(
    layers: list[_LayerParam],
    xs: np.ndarray,
    ys: np.ndarray,
    skip_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (B_before, T_after, A_after) around layer `skip_idx` in exact Porter-Duff stack."""
    n = xs.size
    B_before = np.zeros((n, 3), dtype=np.float64) if skip_idx == 0 else _eval_stack_forward(layers[:skip_idx], xs, ys)
    T_after = np.ones(n, dtype=np.float64)
    A_after = np.zeros((n, 3), dtype=np.float64)
    for m_i in range(skip_idx + 1, len(layers)):
        lyr = layers[m_i]
        tm, _ = _eval_t(lyr, xs, ys)
        cm, am, _, _, _ = _eval_stops_fast(tm, lyr.offsets, lyr.colors, lyr.opacities)
        am_c = np.clip(am, 0.0, 1.0)
        one_m = 1.0 - am_c
        T_after = T_after * one_m
        A_after = A_after * one_m[:, None] + cm * am_c[:, None]
    return B_before, T_after, A_after


def _alternating_block_coordinate_refine(
    sample: _RegionSample,
    layers: list[_LayerParam],
    n_sweeps: int = 2,
) -> list[_LayerParam]:
    """Exact-transmittance alternating block coordinate descent across all layers."""
    cur = [l.copy() for l in layers]
    xs, ys, rgb, w = sample.xs_opt, sample.ys_opt, sample.rgb_opt, sample.w_opt
    mean_rgb = np.mean(rgb, axis=0)
    if len(cur) < 2:
        return cur

    for _ in range(n_sweeps):
        for j in range(len(cur)):
            B_before, T_after, A_after = _compute_transmittance_and_fg(cur, xs, ys, j)
            lyr = cur[j]
            tj, _ = _eval_t(lyr, xs, ys)
            if j == 0:
                lyr.colors = _solve_weighted_stops_rgb(
                    t=tj,
                    offsets=lyr.offsets,
                    target_rgb=rgb - A_after,
                    pixel_scale=T_after,
                    weights=w,
                    ridge_d1=8e-3,
                    smooth_d2=2e-2,
                    anchor_rgb=mean_rgb,
                    anchor_weight=1.5e-3,
                )
            else:
                new_c, new_a = _solve_porter_duff_overlay_stops(
                    t=tj,
                    offsets=lyr.offsets,
                    base_rgb=B_before,
                    target_rgb=rgb,
                    weights=w,
                    transmittance=T_after,
                    foreground_above=A_after,
                    n_alt_iters=3,
                    init_alpha=lyr.opacities,
                    try_gamut_init=False,
                )
                lyr.colors = new_c
                lyr.opacities = new_a
    return cur


def _route_b_joint(
    sample: _RegionSample,
    max_layers: int = 3,
    n_stops: int = 6,
    allow_radial_overlays: bool = True,
    use_bic_stopping: bool = True,
) -> tuple[list[_LayerParam], dict[str, Any]]:
    """Route B: Progressive Boosting + Alternating Exact-Transmittance Coordinate + Joint L-BFGS-B."""
    lin0, lin_mae = _fit_base_linear(sample, n_stops=n_stops)
    rad0, rad_mae = _fit_base_radial(sample, n_stops=n_stops)
    base = rad0 if (rad_mae + 0.30 < lin_mae) else lin0

    best_layers: list[_LayerParam] = [base]
    pred0 = _eval_stack_forward(best_layers, sample.xs_eval, sample.ys_eval)
    best_m = _compute_metrics(pred0, sample.rgb_eval, sample.lab_eval)
    best_bic = _bic_score(best_m["mse"], sample.n_eval_total, best_layers)
    history = [{"k": 1, "mae": best_m["mae"], "oklab_de": best_m["oklab_de"], "bic": best_bic, "kind": base.kind}]

    for k in range(2, max_layers + 1):
        if use_bic_stopping and best_m["mae"] < 0.65 and best_m["oklab_de"] < 0.65:
            break
        cur_opt = _eval_stack_forward(best_layers, sample.xs_opt, sample.ys_opt)
        cur_coarse = _eval_stack_forward(best_layers, sample.xs_coarse, sample.ys_coarse)
        next_ov, _ = _fit_next_overlay_greedy(
            sample,
            cur_opt,
            cur_coarse,
            best_layers,
            n_stops=n_stops,
            allow_radial=allow_radial_overlays,
        )
        if float(np.max(next_ov.opacities)) < 0.03:
            break

        trial = [l.copy() for l in best_layers] + [next_ov]
        trial = _alternating_block_coordinate_refine(sample, trial, n_sweeps=2)
        trial = _joint_lbfgsb_refine(sample, trial, maxiter=42 if k <= 3 else 50, oklab_weight=0.45)

        if float(np.max(trial[-1].opacities)) < 0.03:
            break

        pred_k = _eval_stack_forward(trial, sample.xs_eval, sample.ys_eval)
        m_k = _compute_metrics(pred_k, sample.rgb_eval, sample.lab_eval)
        bic_k = _bic_score(m_k["mse"], sample.n_eval_total, trial)

        mae_gain = best_m["mae"] - m_k["mae"]
        de_gain = best_m["oklab_de"] - m_k["oklab_de"]
        rel_mse_drop = (best_m["mse"] - m_k["mse"]) / max(best_m["mse"], 1e-6)

        if use_bic_stopping:
            if bic_k < best_bic and (mae_gain >= 0.22 or de_gain >= 0.22) and rel_mse_drop >= 0.07:
                best_layers = trial
                best_m = m_k
                best_bic = bic_k
                history.append({"k": k, "mae": best_m["mae"], "oklab_de": best_m["oklab_de"], "bic": best_bic, "kind": trial[-1].kind})
            else:
                break
        else:
            if mae_gain > 0.02 or de_gain > 0.02:
                best_layers = trial
                best_m = m_k
                best_bic = bic_k
                history.append({"k": k, "mae": best_m["mae"], "oklab_de": best_m["oklab_de"], "bic": best_bic, "kind": trial[-1].kind})
            else:
                break

    return best_layers, {"route": "route_b", "history": history, "metrics": best_m, "n_layers": len(best_layers)}


# ---------------------------------------------------------------------------
# Route C: Multi-Hue / Alpha-Fade Gradient Specialist
# ---------------------------------------------------------------------------


def _analyze_oklab_axes(sample: _RegionSample) -> dict[str, float]:
    """Decompose spatial OKLab field into independent Luminance vs Chromaticity principal axes."""
    bh, bw = sample.eval_mask.shape
    scale = min(1.0, 220.0 / max(bw, bh))
    if scale < 0.99:
        sw, sh = max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))
        patch_s = cv2.resize(sample.patch_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_s = cv2.resize(sample.eval_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        sw, sh = bw, bh
        patch_s = sample.patch_rgb
        mask_s = sample.eval_mask

    m_f = mask_s.astype(np.float64)
    lab_img = rgb_to_oklab(patch_s)
    sigma = float(np.clip(0.045 * min(sw, sh), 1.5, 5.5))
    ksize = max(5, (int(2 * round(2.5 * sigma) + 1)) | 1)
    m_blur = np.maximum(cv2.GaussianBlur(m_f, (ksize, ksize), sigma), 1e-5)
    lab_s = np.empty_like(lab_img)
    for ch in range(3):
        lab_s[:, :, ch] = cv2.GaussianBlur(lab_img[:, :, ch] * m_f, (ksize, ksize), sigma) / m_blur

    inner = cv2.erode(mask_s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(inner) < 9:
        inner = mask_s

    gLy, gLx = np.gradient(lab_s[:, :, 0])
    gay, gax = np.gradient(lab_s[:, :, 1])
    gby, gbx = np.gradient(lab_s[:, :, 2])

    JL = np.array(
        [
            [float(np.mean(gLx[inner] ** 2)), float(np.mean(gLx[inner] * gLy[inner]))],
            [float(np.mean(gLx[inner] * gLy[inner])), float(np.mean(gLy[inner] ** 2))],
        ],
        dtype=np.float64,
    )
    JC = np.array(
        [
            [
                float(np.mean(gax[inner] ** 2 + gbx[inner] ** 2)),
                float(np.mean(gax[inner] * gay[inner] + gbx[inner] * gby[inner])),
            ],
            [
                float(np.mean(gax[inner] * gay[inner] + gbx[inner] * gby[inner])),
                float(np.mean(gay[inner] ** 2 + gby[inner] ** 2)),
            ],
        ],
        dtype=np.float64,
    )
    _, vL = np.linalg.eigh(JL)
    _, vC = np.linalg.eigh(JC)
    uL = vL[:, 1]
    uC = vC[:, 1]
    ang_L = float(math.atan2(uL[1], uL[0])) % math.pi
    ang_C = float(math.atan2(uC[1], uC[0])) % math.pi
    sep_rad = float(math.acos(min(1.0, abs(float(np.dot(uL, uC))))))

    lab_pts = sample.lab_opt
    chroma = np.hypot(lab_pts[:, 1], lab_pts[:, 2]) * 100.0
    chroma_span = float(np.percentile(chroma, 96.0) - np.percentile(chroma, 4.0))
    ab_spread = float(
        math.hypot(
            np.percentile(lab_pts[:, 1], 96.0) - np.percentile(lab_pts[:, 1], 4.0),
            np.percentile(lab_pts[:, 2], 96.0) - np.percentile(lab_pts[:, 2], 4.0),
        )
        * 100.0
    )
    luma_span = float((np.percentile(lab_pts[:, 0], 96.0) - np.percentile(lab_pts[:, 0], 4.0)) * 100.0)

    J_tot = JL + 2.0 * JC
    eT, vT = np.linalg.eigh(J_tot)
    ang_1 = float(math.atan2(vT[1, 1], vT[0, 1])) % math.pi
    ang_2 = float(math.atan2(vT[1, 0], vT[0, 0])) % math.pi

    return {
        "ang_L": ang_L,
        "ang_C": ang_C,
        "ang_1": ang_1,
        "ang_2": ang_2,
        "sep_deg": math.degrees(sep_rad),
        "chroma_span": chroma_span,
        "ab_spread": ab_spread,
        "luma_span": luma_span,
        "rank2_ratio": float(max(0.0, eT[0]) / max(eT[1], 1e-9)),
    }


def _route_c_multihue(
    sample: _RegionSample,
    max_layers: int = 3,
    n_stops: int = 7,
    allow_radial_overlays: bool = True,
    use_bic_stopping: bool = True,
) -> tuple[list[_LayerParam], dict[str, Any]]:
    """Route C: Multi-Hue / Alpha-Fade Gradient Specialist.

    Explicitly separates OKLab chromaticity/hue axis from luminance/fade axis using
    three structured multi-layer hypotheses + OKLab-curvature-adaptive stop knots +
    perceptual OKLab-weighted joint L-BFGS-B refinement:
      C1: Hue-axis adaptive-knot base + Luminance/shading overlay (luma/orthogonal axis).
      C2: Base-mode body shading + Monotonic alpha-fade chromatic wash overlay
          (ideal for dye-tipped epithelial cells & soft fading multi-hue arrows).
      C3: Principal-Jacobian crossed linear pair (+ optional elliptical radial accent).
    """
    axes = _analyze_oklab_axes(sample)
    xs, ys, rgb, w = sample.xs_opt, sample.ys_opt, sample.rgb_opt, sample.w_opt
    ones = np.ones(xs.size, dtype=np.float64)
    mean_rgb = np.mean(rgb, axis=0)
    k_stops = max(5, int(n_stops))

    candidates: list[tuple[str, list[_LayerParam]]] = []

    # C1: Chroma-axis OKLab-adaptive base + Luma/orthogonal alpha overlay
    g_c = _linear_geom_from_angle(axes["ang_C"], xs, ys, sample.cx, sample.cy, 0.5, 99.5)
    t_c, _ = _eval_t_linear(g_c, xs, ys)
    offs_c = adaptive_knot_offsets(t_c, rgb, n_stops=k_stops)
    cols_c = _solve_weighted_stops_rgb(t_c, offs_c, rgb, ones, w, 3e-3, 1.2e-2, mean_rgb, 1e-3)
    base_c1 = _LayerParam("linear", g_c, offs_c, cols_c, np.ones(offs_c.size), is_base=True)

    if max_layers >= 2:
        ang_ov1 = axes["ang_L"] if axes["sep_deg"] >= 20.0 else (axes["ang_C"] + 0.5 * math.pi) % math.pi
        g_l = _linear_geom_from_angle(ang_ov1, xs, ys, sample.cx, sample.cy, 0.5, 99.5)
        t_l, _ = _eval_t_linear(g_l, xs, ys)
        offs_l = np.linspace(0.0, 1.0, min(k_stops, 6))
        pred_c1 = _eval_stack_forward([base_c1], xs, ys)
        c_ov1, a_ov1 = _solve_porter_duff_overlay_stops(t_l, offs_l, pred_c1, rgb, w, n_alt_iters=3)
        ov_c1 = _LayerParam("linear", g_l, offs_l, c_ov1, a_ov1, is_base=False)
        candidates.append(("C1_hue_plus_luma", [base_c1, ov_c1]))
    else:
        candidates.append(("C1_hue_only", [base_c1]))

    # C2: Dominant-hue body base + Monotonic Alpha-Fade Chromatic Wash
    if max_layers >= 2:
        med_lo = np.median(rgb[t_c <= 0.35], axis=0) if np.count_nonzero(t_c <= 0.35) >= 4 else mean_rgb
        med_hi = np.median(rgb[t_c >= 0.65], axis=0) if np.count_nonzero(t_c >= 0.65) >= 4 else mean_rgb
        d_lo = np.linalg.norm(rgb - med_lo[None, :], axis=-1)
        d_hi = np.linalg.norm(rgb - med_hi[None, :], axis=-1)
        body_is_lo = int(np.count_nonzero(d_lo < d_hi)) >= int(np.count_nonzero(d_hi <= d_lo))
        w_body = np.clip(1.0 - t_c, 0.05, 1.0) ** 2 if body_is_lo else np.clip(t_c, 0.05, 1.0) ** 2

        ang_body = axes["ang_L"] if axes["sep_deg"] >= 22.0 else (axes["ang_C"] + 0.5 * math.pi) % math.pi
        g_body = _linear_geom_from_angle(ang_body, xs, ys, sample.cx, sample.cy, 0.5, 99.5)
        t_body, _ = _eval_t_linear(g_body, xs, ys)
        offs_b = np.linspace(0.0, 1.0, min(k_stops, 6))
        cols_b = _solve_weighted_stops_rgb(t_body, offs_b, rgb, ones, w * w_body, 5e-3, 2e-2, mean_rgb, 2e-3)
        base_c2 = _LayerParam("linear", g_body, offs_b, cols_b, np.ones(offs_b.size), is_base=True)

        offs_wash = adaptive_knot_offsets(t_c, rgb, n_stops=k_stops)
        init_a = np.power(offs_wash, 1.2) * 0.92 if body_is_lo else np.power(1.0 - offs_wash, 1.2) * 0.92
        pred_b2 = _eval_stack_forward([base_c2], xs, ys)
        c_wash, a_wash = _solve_porter_duff_overlay_stops(
            t_c, offs_wash, pred_b2, rgb, w, n_alt_iters=3, init_alpha=init_a, try_gamut_init=False
        )
        ov_wash = _LayerParam("linear", g_c.copy(), offs_wash, c_wash, a_wash, is_base=False)
        candidates.append(("C2_body_plus_alpha_wash", [base_c2, ov_wash]))

    # C3: Principal-Jacobian Crossed Linear Pair (u1, u2)
    if max_layers >= 2:
        g1 = _linear_geom_from_angle(axes["ang_1"], xs, ys, sample.cx, sample.cy, 0.5, 99.5)
        t1, _ = _eval_t_linear(g1, xs, ys)
        offs1 = adaptive_knot_offsets(t1, rgb, n_stops=k_stops)
        cols1 = _solve_weighted_stops_rgb(t1, offs1, rgb, ones, w, 3e-3, 1.2e-2, mean_rgb, 1e-3)
        base_c3 = _LayerParam("linear", g1, offs1, cols1, np.ones(offs1.size), is_base=True)

        g2 = _linear_geom_from_angle(axes["ang_2"], xs, ys, sample.cx, sample.cy, 0.5, 99.5)
        t2, _ = _eval_t_linear(g2, xs, ys)
        offs2 = np.linspace(0.0, 1.0, min(k_stops, 6))
        pred_3 = _eval_stack_forward([base_c3], xs, ys)
        c2, a2 = _solve_porter_duff_overlay_stops(t2, offs2, pred_3, rgb, w, n_alt_iters=3)
        ov_c3 = _LayerParam("linear", g2, offs2, c2, a2, is_base=False)
        candidates.append(("C3_jacobian_cross", [base_c3, ov_c3]))

    # Refine each hypothesis with alternating coordinate + perceptual OKLab L-BFGS-B
    best_name = ""
    best_layers: list[_LayerParam] = []
    best_score = float("inf")
    best_m: dict[str, float] = {}

    for name, init_stack in candidates:
        st = _alternating_block_coordinate_refine(sample, init_stack, n_sweeps=2)
        st = _joint_lbfgsb_refine(sample, st, maxiter=42, oklab_weight=0.60)
        pred = _eval_stack_forward(st, sample.xs_eval, sample.ys_eval)
        m = _compute_metrics(pred, sample.rgb_eval, sample.lab_eval)
        sc = m["mae"] + 1.40 * m["oklab_de"]
        if sc < best_score:
            best_score = sc
            best_name = name
            best_layers = st
            best_m = m

    # Expand to layers 3..max_layers (rotated elliptical radial or secondary linear accent)
    best_bic = _bic_score(best_m["mse"], sample.n_eval_total, best_layers)
    for k in range(len(best_layers) + 1, max_layers + 1):
        if use_bic_stopping and best_m["mae"] < 0.65 and best_m["oklab_de"] < 0.65:
            break
        cur_opt = _eval_stack_forward(best_layers, xs, ys)
        cur_coarse = _eval_stack_forward(best_layers, sample.xs_coarse, sample.ys_coarse)
        ov_k, _ = _fit_next_overlay_greedy(
            sample,
            cur_opt,
            cur_coarse,
            best_layers,
            n_stops=min(k_stops, 6),
            allow_radial=allow_radial_overlays,
        )
        if float(np.max(ov_k.opacities)) < 0.03:
            break
        trial = [l.copy() for l in best_layers] + [ov_k]
        trial = _alternating_block_coordinate_refine(sample, trial, n_sweeps=2)
        trial = _joint_lbfgsb_refine(sample, trial, maxiter=44, oklab_weight=0.60)
        if float(np.max(trial[-1].opacities)) < 0.03:
            break

        pred_k = _eval_stack_forward(trial, sample.xs_eval, sample.ys_eval)
        m_k = _compute_metrics(pred_k, sample.rgb_eval, sample.lab_eval)
        bic_k = _bic_score(m_k["mse"], sample.n_eval_total, trial)

        mae_gain = best_m["mae"] - m_k["mae"]
        de_gain = best_m["oklab_de"] - m_k["oklab_de"]
        rel_mse_drop = (best_m["mse"] - m_k["mse"]) / max(best_m["mse"], 1e-6)

        if use_bic_stopping:
            if bic_k < best_bic and (mae_gain >= 0.22 or de_gain >= 0.22) and rel_mse_drop >= 0.07:
                best_layers = trial
                best_m = m_k
                best_bic = bic_k
            else:
                break
        else:
            if mae_gain > 0.02 or de_gain > 0.02:
                best_layers = trial
                best_m = m_k
                best_bic = bic_k
            else:
                break

    # Check if 1-layer alone wins by BIC (for genuinely 1D multi-hue fades)
    if use_bic_stopping and len(best_layers) >= 2:
        one_layer = _joint_lbfgsb_refine(sample, [base_c1.copy()], maxiter=24, oklab_weight=0.55)
        p1 = _eval_stack_forward(one_layer, sample.xs_eval, sample.ys_eval)
        m1 = _compute_metrics(p1, sample.rgb_eval, sample.lab_eval)
        bic1 = _bic_score(m1["mse"], sample.n_eval_total, one_layer)
        if bic1 <= best_bic and (m1["mae"] - best_m["mae"]) < 0.30 and (m1["oklab_de"] - best_m["oklab_de"]) < 0.30:
            best_layers = one_layer
            best_m = m1

    return best_layers, {
        "route": "route_c",
        "winner_hypothesis": best_name,
        "axes": axes,
        "metrics": best_m,
        "n_layers": len(best_layers),
    }


# ---------------------------------------------------------------------------
# Candidate Construction & Public Track API (`reconstruct`)
# ---------------------------------------------------------------------------


def _eval_candidate_on_points(cand: MaterialCandidate, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast exact analytical evaluation of quantized SVG candidate on coordinate arrays."""
    buf = np.full((xs.size, 3), 255.0, dtype=np.float64)
    if cand.base_fill is not None:
        rgb, op = eval_paint_on_grid(cand.base_fill, xs, ys)
        a = op[:, None]
        buf = rgb * a + buf * (1.0 - a)
    for ov in cand.overlays:
        paint = ov.fill if ov.fill is not None else ov.stroke
        if paint is None:
            continue
        rgb, op = eval_paint_on_grid(paint, xs, ys)
        a = (op * ov.opacity)[:, None]
        buf = rgb * a + buf * (1.0 - a)
    return np.clip(buf, 0.0, 255.0)


def _build_candidate(
    region: MaterialRegion,
    sample: _RegionSample,
    layers: list[_LayerParam],
    version: EngineVersion,
    diagnostics: dict[str, Any],
) -> MaterialCandidate:
    """Emit compact Illustrator-safe MaterialCandidate using <rect> overlays inside <clipPath>."""
    active_layers = [layers[0]] + [l for l in layers[1:] if float(np.max(l.opacities)) >= 0.025]

    base_paint = _layer_to_svg_paint(active_layers[0], f"t08_{region.region_id}_L0", prune_stops=True)
    x0, y0, x1, y1 = sample.bbox
    rect_attrs = {
        "x": str(x0 - 1),
        "y": str(y0 - 1),
        "width": str((x1 - x0) + 2),
        "height": str((y1 - y0) + 2),
    }

    overlays: list[SvgPrimitive] = []
    for idx_ov, lyr in enumerate(active_layers[1:], start=1):
        ov_paint = _layer_to_svg_paint(lyr, f"t08_{region.region_id}_L{idx_ov}", prune_stops=True)
        overlays.append(
            SvgPrimitive(
                tag="rect",
                attrs=dict(rect_attrs),
                fill=ov_paint,
                opacity=1.0,
                role=f"multigrad_overlay_{idx_ov}",
            )
        )

    if len(overlays) == 0:
        mat_cls = (
            MaterialClass.RADIAL_GRADIENT
            if isinstance(base_paint, RadialGradientSpec)
            else MaterialClass.LINEAR_GRADIENT
        )
        min_ver = EngineVersion.M1
    elif len(overlays) == 1:
        mat_cls = MaterialClass.MULTI_GRADIENT_COMPOSITE
        min_ver = EngineVersion.M2
    elif len(overlays) == 2:
        mat_cls = MaterialClass.MULTI_GRADIENT_COMPOSITE
        min_ver = EngineVersion.M3
    else:
        mat_cls = MaterialClass.MULTI_GRADIENT_COMPOSITE
        min_ver = EngineVersion.M4

    cand = MaterialCandidate(
        track_id=TRACK_ID,
        material_class=mat_cls,
        min_version=min_ver,
        region_id=region.region_id,
        clip_path_d=region.path_d,
        fill_rule=region.fill_rule,
        base_fill=base_paint,
        overlays=overlays,
        replaces_region_ids=list(region.source_region_ids or [region.region_id]),
        complexity_cost=1.0 + 0.85 * len(overlays),
        diagnostics=dict(diagnostics),
    )

    pred_q = _eval_candidate_on_points(cand, sample.xs_eval, sample.ys_eval)
    m_final = _compute_metrics(pred_q, sample.rgb_eval, sample.lab_eval)
    cand.predicted_mae = m_final["mae"]
    cand.predicted_oklab_de = m_final["oklab_de"]
    cand.confidence = float(np.clip(1.0 - m_final["oklab_de"] / 18.0, 0.15, 0.99))
    cand.diagnostics["final_metrics"] = m_final
    cand.diagnostics["layer_count"] = len(active_layers)
    cand.diagnostics["layer_kinds"] = [l.kind for l in active_layers]
    return cand


def reconstruct(
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion = EngineVersion.M3,
    context: SceneContext | None = None,
    *,
    route: Literal["auto", "route_a", "route_b", "route_c", "greedy", "joint", "multihue"] = "auto",
    max_layers: int | None = None,
    n_stops: int = 6,
    use_bic_stopping: bool = True,
) -> MaterialCandidate | None:
    """Reconstruct a region using Multi-Gradient Joint Optimization (M1 -> M4/M5).

    Version mapping:
      - M1: 1 optimal gradient (fast linear vs rotated elliptical radial).
      - M2: up to 2 gradients (base + 1 Porter-Duff alpha overlay).
      - M3: up to 3 jointly optimized gradients.
      - M4 / M5: up to 4 jointly optimized gradients with rotated elliptical radial + alpha stops.
    """
    if region.is_stroke_or_text or region.area < 16 or region.width < 3 or region.height < 3:
        return None

    sample = _extract_region_sample(region, orig_rgb, context=context, max_opt_pts=750)
    if sample is None:
        return None

    v_ord = VERSION_ORDER[version]
    if max_layers is None:
        if v_ord <= 1:
            k_max = 1
        elif v_ord == 2:
            k_max = 2
        elif v_ord == 3:
            k_max = 3
        else:
            k_max = 4
    else:
        k_max = max(1, min(4, int(max_layers)))

    route_norm = {
        "greedy": "route_a",
        "joint": "route_b",
        "multihue": "route_c",
    }.get(route, route)

    if k_max == 1 and route_norm == "auto":
        lin0, lin_mae = _fit_base_linear(sample, n_stops=n_stops)
        rad0, rad_mae = _fit_base_radial(sample, n_stops=n_stops)
        best0 = rad0 if (rad_mae + 0.30 < lin_mae) else lin0
        return _build_candidate(
            region,
            sample,
            [best0],
            version,
            {"route": "m1_single", "lin_mae": lin_mae, "rad_mae": rad_mae},
        )

    allow_radial_ov = v_ord >= 3 or k_max >= 3 or route_norm in ("route_a", "route_b", "route_c")

    if route_norm == "route_a":
        layers, diag = _route_a_greedy(
            sample,
            max_layers=k_max,
            n_stops=n_stops,
            allow_radial_overlays=allow_radial_ov,
            use_bic_stopping=use_bic_stopping,
        )
        return _build_candidate(region, sample, layers, version, diag)

    if route_norm == "route_b":
        layers, diag = _route_b_joint(
            sample,
            max_layers=k_max,
            n_stops=n_stops,
            allow_radial_overlays=allow_radial_ov,
            use_bic_stopping=use_bic_stopping,
        )
        return _build_candidate(region, sample, layers, version, diag)

    if route_norm == "route_c":
        layers, diag = _route_c_multihue(
            sample,
            max_layers=k_max,
            n_stops=max(n_stops, 7),
            allow_radial_overlays=allow_radial_ov,
            use_bic_stopping=use_bic_stopping,
        )
        return _build_candidate(region, sample, layers, version, diag)

    # route == "auto": run Route B and compete Route C on multi-hue / axis-separated regions
    axes = _analyze_oklab_axes(sample)
    is_multihue = (axes["ab_spread"] >= 7.0) or (axes["chroma_span"] >= 5.5 and axes["sep_deg"] >= 20.0)

    layers_b, diag_b = _route_b_joint(
        sample,
        max_layers=k_max,
        n_stops=n_stops,
        allow_radial_overlays=allow_radial_ov,
        use_bic_stopping=use_bic_stopping,
    )
    diag_b["selected_route"] = "route_b"
    cand_b = _build_candidate(region, sample, layers_b, version, diag_b)

    run_route_c = k_max >= 2 and (
        is_multihue
        or (axes["rank2_ratio"] >= 0.05 and (cand_b.predicted_mae or 0.0) >= 1.45)
        or (cand_b.predicted_mae or 0.0) >= 2.2
    )
    if run_route_c:
        layers_c, diag_c = _route_c_multihue(
            sample,
            max_layers=k_max,
            n_stops=max(n_stops, 7),
            allow_radial_overlays=allow_radial_ov,
            use_bic_stopping=use_bic_stopping,
        )
        diag_c["selected_route"] = "route_c"
        cand_c = _build_candidate(region, sample, layers_c, version, diag_c)
        score_b = (cand_b.predicted_mae or 0.0) + 1.25 * (cand_b.predicted_oklab_de or 0.0) + 0.15 * cand_b.paint_count()
        score_c = (cand_c.predicted_mae or 0.0) + 1.25 * (cand_c.predicted_oklab_de or 0.0) + 0.15 * cand_c.paint_count()
        cand_b.diagnostics["route_b_score"] = score_b
        cand_b.diagnostics["route_c_score"] = score_c
        cand_c.diagnostics["route_b_score"] = score_b
        cand_c.diagnostics["route_c_score"] = score_c
        if score_c < score_b:
            return cand_c

    return cand_b
