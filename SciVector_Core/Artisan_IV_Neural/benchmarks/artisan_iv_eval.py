#!/usr/bin/env python3
"""Artisan IV (V41-V48 Neural Reconstruction) Evaluation Suite.

Implements the exact Section 14 7-pillar evaluation rubric & objective metrics
with ZERO text/OCR weight (`text_weight = 0.0`):
  1. shape_abstraction             (25%): hand-drawn quality, micro-paths, compactness, segment length
  2. volume_shading_material       (20%): 3D volume, continuous shading, anti-banding, coherence, dips
  3. perceptual_fidelity           (15%): MAE, SSIM, MS-SSIM, grad_corr (Sobel), edge24 & edge96 (SEPARATE!)
  4. bezier_curve_quality          (15%): curvature osc, spike density, G1 kinks, G2 osc, anchor economy
  5. structural_integrity_topology (10%): ShMis, real cracks, pore count/recall, clip_ok, zero_raster_ok
  6. editability_layering          (10%): semantic layers, multi-path object groups, paths/obj, primitives
  7. runtime_efficiency            ( 5%): svg_bytes, runtime_s, peak_rss_mb

Mandatory Guardrails:
  - Exact pixel-identical (`max_abs_diff == 0`) ALWAYS scores `50.0` and verdict `TIE`.
  - Hard-asserts `frontend in ("v2", "v4")` for Artisan IV candidates (NEVER `predict_2x_v0`).
  - Explicitly labels `blind_a3` as `regression_set` (NEVER a quarantined holdout!).
  - Blocks private paths from public manifests.
  - Zero-raster verification (`<image>`, `data:image/`) and `<clipPath>` integrity checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CORE_ROOT = Path(__file__).resolve().parents[2]
A2_METRICS = CORE_ROOT / "Artisan_II_V34" / "metrics"
FORK_EVAL = CORE_ROOT / "Artisan_V18_Fork" / "eval"
for _p in (str(CORE_ROOT), str(A2_METRICS), str(FORK_EVAL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from artisan_evaluator import (  # noqa: E402
    _analyze_svg_vector_dimensions,
    _apply_affine,
    _compute_pixel_dimensions,
    _iter_elements_with_transform,
)
from benchmarks.topology_audit import (  # noqa: E402
    _eval_seg,
    audit_svg_topology,
    load_rgb_on_white,
    parse_svg_path_subpaths,
    render_svg_to_rgb,
)

# ---------------------------------------------------------------------------
# Exact Section 14 Rubric Weights (ZERO text/OCR weight)
# ---------------------------------------------------------------------------
TEXT_OCR_WEIGHT: float = 0.0

ARTISAN_IV_WEIGHTS: dict[str, float] = {
    "shape_abstraction": 0.25,
    "volume_shading_material": 0.20,
    "perceptual_fidelity": 0.15,
    "bezier_curve_quality": 0.15,
    "structural_integrity_topology": 0.10,
    "editability_layering": 0.10,
    "runtime_efficiency": 0.05,
}
assert TEXT_OCR_WEIGHT == 0.0, "Artisan IV hard rule: text/OCR weight must be 0%"
assert abs(sum(ARTISAN_IV_WEIGHTS.values()) - 1.0) < 1e-9, "Section 14 weights must sum to 1.0"

ALLOWED_CANDIDATE_FRONTENDS = ("v2", "v4")
HISTORICAL_REFERENCE_FRONTENDS = (
    "external_reference_VAI",
    "historical_v18_frozen",
    "historical_v31a_frozen",
)

# Private folders, order codes and legacy project paths must stay local.
# Match substrings in both slash styles, including embedded identifiers.
_PRIVATE_PATH = re.compile(
    r"private_local_refs|客户|o(?:rder_?)?[0-9]{2}|c[0-9]{2}_legacy|[/\\]c[0-9]{2}_"
)


# ---------------------------------------------------------------------------
# Guardrails: Frontend, Dataset Role, Quarantine & Privacy Safety
# ---------------------------------------------------------------------------
def assert_valid_frontend(
    frontend: str,
    ckpt_path: str | Path | None = None,
    allow_historical_ref: bool = False,
) -> str:
    """Hard assert that Artisan IV candidates strictly use Neural V2 or V4 (NEVER v0!)."""
    f_norm = (frontend or "").strip()
    if "v0" in f_norm.lower() or "predict_2x_v0" in f_norm.lower():
        raise ValueError(
            f"FORBIDDEN FRONTEND '{frontend}': predict_2x_v0 / v0 is strictly banned in Artisan IV! "
            "Must use frontend='v2' or frontend='v4'."
        )
    if ckpt_path is not None:
        cs = str(ckpt_path)
        if "v0" in Path(cs).name.lower() or "predict_2x_v0" in cs.lower():
            raise ValueError(f"FORBIDDEN CHECKPOINT '{cs}': v0 frontend is banned in Artisan IV!")
    if f_norm in ALLOWED_CANDIDATE_FRONTENDS:
        return f_norm
    if allow_historical_ref and f_norm in HISTORICAL_REFERENCE_FRONTENDS:
        return f_norm
    raise ValueError(
        f"Invalid Artisan IV frontend '{frontend}'. Allowed candidate frontends: {ALLOWED_CANDIDATE_FRONTENDS}"
    )


def assert_public_safe_path(path: str | Path) -> None:
    """Ensure private customer artifacts never enter public benchmarks/ manifests or metrics."""
    if _PRIVATE_PATH.search(str(path).lower()):
        raise PermissionError("PRIVACY GUARDRAIL BLOCKED: private paths cannot be published.")


def classify_dataset_role(dataset_name_or_path: str | Path) -> dict[str, Any]:
    """Explicitly classify dataset role so `blind_a3` is ALWAYS labeled `regression_set`."""
    s = str(dataset_name_or_path).lower()
    if _PRIVATE_PATH.search(s):
        return {
            "dataset_role": "private_local_only_NEVER_PUBLIC",
            "is_quarantined_holdout": False,
            "public_allowed": False,
            "note": "Private customer reference; strictly isolated in private_local_refs/.",
        }
    if "holdout_a4" in s or "a4h_" in s:
        return {
            "dataset_role": "quarantined_holdout",
            "is_quarantined_holdout": True,
            "public_allowed": True,
            "note": "Brand-new Artisan IV zero-text holdout; STRICTLY QUARANTINED until V48 final freeze!",
        }
    if "blind_a3" in s or "a3b_" in s:
        return {
            "dataset_role": "regression_set",
            "is_quarantined_holdout": False,
            "public_allowed": True,
            "note": "blind_a3 was exposed during Artisan III / Artisan IV dev; MUST be labeled regression_set (NOT blind holdout).",
        }
    if any(k in s for k in ("blind18", "blind_textfree", "hist_reg", "blind34", "blind_artisan_30", "art_")):
        return {
            "dataset_role": "historical_regression_set",
            "is_quarantined_holdout": False,
            "public_allowed": True,
            "note": "Historical Artisan I/II/III regression benchmark.",
        }
    if any(k in s for k in ("core7", "roi_1_1", "dev_complex", "1.1.png")):
        return {
            "dataset_role": "dev_benchmark",
            "is_quarantined_holdout": False,
            "public_allowed": True,
            "note": "Standard Artisan IV development & ablation benchmark.",
        }
    return {
        "dataset_role": "custom_eval",
        "is_quarantined_holdout": False,
        "public_allowed": True,
        "note": "Unclassified public evaluation input.",
    }


# ---------------------------------------------------------------------------
# SVG Structural, Clip, Zero-Raster, and Layering Inspection
# ---------------------------------------------------------------------------
def check_clip_integrity(svg_text: str) -> dict[str, Any]:
    """Detect orphaned <clipPath> definitions or dangling url(#...) refs."""
    defined = set(re.findall(r'<clipPath[^>]*\bid="([^"]+)"', svg_text))
    used = set(re.findall(r'clip-path="url\(#([^")]+)\)"', svg_text))
    orphaned = sorted(defined - used)
    dangling = sorted(used - defined)
    return {
        "defined_clips": len(defined),
        "used_clips": len(used),
        "orphaned_clips": orphaned,
        "dangling_clips": dangling,
        "clip_ok": (len(dangling) == 0 and len(orphaned) == 0),
    }


def check_zero_raster(svg_text: str, root: ET.Element) -> dict[str, Any]:
    """Hard check for zero embedded raster images (<image> / data:image/) + cheat diagnostics."""
    image_tags = len(re.findall(r"<image\b", svg_text, flags=re.I))
    data_image_uris = len(re.findall(r"data:image/", svg_text, flags=re.I))
    fe_blur_count = len(re.findall(r"<feGaussianBlur\b", svg_text, flags=re.I))

    tiny_rects = 0
    for el in root.iter():
        if el.tag.split("}")[-1] == "rect":
            try:
                rw = float(re.sub(r"[a-z%]+$", "", el.attrib.get("width", "0") or "0"))
                rh = float(re.sub(r"[a-z%]+$", "", el.attrib.get("height", "0") or "0"))
                if 0 < rw <= 3.0 and 0 < rh <= 3.0:
                    tiny_rects += 1
            except ValueError:
                pass

    embedded_raster_count = image_tags + data_image_uris
    pixel_rect_mosaic_suspect = tiny_rects >= 64
    return {
        "image_tags": image_tags,
        "data_image_uris": data_image_uris,
        "embedded_raster_count": embedded_raster_count,
        "zero_raster_ok": (embedded_raster_count == 0),
        "fe_blur_count": fe_blur_count,
        "tiny_rect_count": tiny_rects,
        "pixel_rect_mosaic_suspect": pixel_rect_mosaic_suspect,
    }


def analyze_svg_layering(root: ET.Element, total_paths: int) -> dict[str, Any]:
    """Measure genuine Illustrator-style object layering & semantic hierarchy.

    Anti-gaming: wrapping every individual fragment in a 1-child `<g>` does NOT
    improve `layering_quality`; genuine object groups bundle `2..200` co-owned
    elements (body + shading + highlight + outline) inside semantic layers.
    """
    all_groups = 0
    obj_groups = 0
    named_groups = 0
    semantic_layers = 0
    multi_path_obj_groups = 0
    paths_in_valid_obj_groups = 0
    max_group_depth = 0
    circles = ellipses = rects = polygons = polylines = lines = texts = 0
    lin_grads = rad_grads = 0

    layer_prefixes = (
        "layer_",
        "background",
        "base_objects",
        "foreground",
        "occluder",
        "shadows",
        "highlights",
        "outlines",
        "strokes",
        "details",
        "vessels",
        "cells",
    )

    def _walk(el: ET.Element, depth: int) -> None:
        nonlocal all_groups, obj_groups, named_groups, semantic_layers
        nonlocal multi_path_obj_groups, paths_in_valid_obj_groups, max_group_depth
        nonlocal circles, ellipses, rects, polygons, polylines, lines, texts
        nonlocal lin_grads, rad_grads

        tag = el.tag.split("}")[-1]
        if tag == "circle":
            circles += 1
        elif tag == "ellipse":
            ellipses += 1
        elif tag == "rect":
            rects += 1
        elif tag == "polygon":
            polygons += 1
        elif tag == "polyline":
            polylines += 1
        elif tag == "line":
            lines += 1
        elif tag == "text":
            texts += 1
        elif tag == "linearGradient":
            lin_grads += 1
        elif tag == "radialGradient":
            rad_grads += 1
        elif tag == "g":
            all_groups += 1
            nd = depth + 1
            if nd > max_group_depth:
                max_group_depth = nd
            gid = (el.attrib.get("id", "") or "").strip()
            gl = gid.lower()
            if gid:
                named_groups += 1
            if gid.startswith("Obj_") or el.attrib.get("data-object-id"):
                obj_groups += 1
            if (
                any(gl.startswith(p) for p in layer_prefixes)
                or el.attrib.get("data-layer")
                or el.attrib.get("inkscape:groupmode") == "layer"
            ):
                semantic_layers += 1

            # Count direct shape children & descendant paths to detect true object consolidation
            direct_shapes = sum(
                1
                for ch in el
                if ch.tag.split("}")[-1] in ("path", "circle", "ellipse", "rect", "polygon", "polyline", "line")
            )
            desc_paths = sum(1 for d_el in el.iter() if d_el.tag.split("}")[-1] == "path")
            # A genuine object group owns 2..200 shapes and isn't a single canvas wrapper containing all paths
            is_canvas_wrapper = total_paths > 25 and desc_paths >= int(0.92 * total_paths)
            if gid and not is_canvas_wrapper and 2 <= direct_shapes <= 200:
                multi_path_obj_groups += 1
                paths_in_valid_obj_groups += direct_shapes

            for ch in el:
                _walk(ch, nd)
            return

        for ch in el:
            _walk(ch, depth)

    _walk(root, 0)

    grouped_coverage = min(1.0, paths_in_valid_obj_groups / float(max(1, total_paths)))
    layer_score = 0.4 if semantic_layers >= 2 else (0.2 if semantic_layers == 1 else 0.0)
    depth_score = 0.2 if max_group_depth >= 2 else (0.1 if max_group_depth == 1 and multi_path_obj_groups > 0 else 0.0)
    layering_quality = round(layer_score + 0.4 * grouped_coverage + depth_score, 4)

    eff_group_denom = max(1, obj_groups if obj_groups > 0 else multi_path_obj_groups)
    return {
        "svg_total_groups": all_groups,
        "obj_groups": obj_groups,
        "named_groups": named_groups,
        "semantic_layers": semantic_layers,
        "multi_path_obj_groups": multi_path_obj_groups,
        "grouped_coverage": round(grouped_coverage, 4),
        "max_group_depth": max_group_depth,
        "layering_quality": layering_quality,
        "paths_per_obj_full": round(total_paths / float(eff_group_denom), 2),
        "svg_total_lin_grads": lin_grads,
        "svg_total_rad_grads": rad_grads,
        "svg_total_grads": lin_grads + rad_grads,
        "circles": circles,
        "ellipses": ellipses,
        "rects": rects,
        "polygons": polygons,
        "polylines": polylines,
        "lines": lines,
        "texts": texts,
        "native_primitives_full": circles + ellipses + rects + polygons + polylines + lines,
    }


# ---------------------------------------------------------------------------
# Perceptual Gradient / Sobel Similarity (`grad_corr`)
# ---------------------------------------------------------------------------
def compute_perceptual_grad_similarity(ref_rgb: np.ndarray, svg_rgb: np.ndarray) -> dict[str, float]:
    """Compute perceptual gradient/Sobel similarity on LAB luminance channel.

    Returns:
      - grad_mag_corr: Pearson correlation of Sobel gradient magnitudes (0..1 ideal)
      - grad_dir_cos: magnitude-weighted cosine similarity of gradient orientations
      - grad_corr: 0.5 * grad_mag_corr + 0.5 * grad_dir_cos (1.0 for identical images)
    """
    if ref_rgb.shape != svg_rgb.shape:
        svg_rgb = cv2.resize(svg_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    r_l = cv2.cvtColor(ref_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    s_l = cv2.cvtColor(svg_rgb.astype(np.uint8), cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)

    rgx = cv2.Sobel(r_l, cv2.CV_32F, 1, 0, ksize=3)
    rgy = cv2.Sobel(r_l, cv2.CV_32F, 0, 1, ksize=3)
    sgx = cv2.Sobel(s_l, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(s_l, cv2.CV_32F, 0, 1, ksize=3)

    rmag = np.hypot(rgx, rgy)
    smag = np.hypot(sgx, sgy)

    # Pearson correlation of gradient magnitudes over full frame
    rm_c = rmag - float(np.mean(rmag))
    sm_c = smag - float(np.mean(smag))
    denom = float(np.sqrt(np.sum(rm_c * rm_c) * np.sum(sm_c * sm_c)))
    if denom < 1e-8:
        grad_mag_corr = 1.0 if float(np.max(np.abs(rmag - smag))) < 1e-4 else 0.0
    else:
        grad_mag_corr = float(np.clip(np.sum(rm_c * sm_c) / denom, -1.0, 1.0))

    # Magnitude-weighted gradient orientation cosine similarity on active pixels
    active = rmag > 2.0
    if np.any(active):
        dot = rgx[active] * sgx[active] + rgy[active] * sgy[active]
        den = np.maximum(1e-6, rmag[active] * smag[active])
        cos_v = np.clip(dot / den, -1.0, 1.0)
        # Where SVG flattened a gradient to 0, cosine is 0 (lost shading/edge!)
        cos_v = np.where(smag[active] < 1e-4, 0.0, cos_v)
        w = rmag[active]
        grad_dir_cos = float(np.sum(cos_v * w) / max(1e-6, float(np.sum(w))))
    else:
        grad_dir_cos = 1.0

    grad_corr = 0.5 * grad_mag_corr + 0.5 * grad_dir_cos
    return {
        "grad_corr": round(grad_corr, 6),
        "grad_mag_corr": round(grad_mag_corr, 6),
        "grad_dir_cos": round(grad_dir_cos, 6),
    }


# ---------------------------------------------------------------------------
# General Physics-Grounded Cavity / Pore Detector (Zero Hardcoding!)
# ---------------------------------------------------------------------------
def detect_pores_in_rgb(rgb: np.ndarray) -> list[dict[str, float]]:
    """Detect compact dark cavities/pores via local Gaussian-neighborhood luminance deficit.

    100% general (zero color/coord hardcoding): works on trabecular bone pores,
    mesoporous silica cavities, porous nanoparticles, skull pores, and membrane pits.
    Uses mild Gaussian pre-smoothing so raster AA and vector renders behave consistently.
    """
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    fg_u8 = cv2.morphologyEx((gray < 250).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
    local_bg = cv2.GaussianBlur(gf, (15, 15), 4.5)
    deficit = local_bg - gf

    cand = ((deficit >= 18.0) & (fg_u8 > 0)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ncc, labels, stats, centroids = cv2.connectedComponentsWithStats(cand, connectivity=8)

    pores: list[dict[str, float]] = []
    h, w = gray.shape
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for cid in range(1, ncc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 10 or area > 500:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if x0 <= 1 or y0 <= 1 or x0 + cw >= w - 1 or y0 + ch >= h - 1:
            continue
        aspect = max(cw, ch) / float(max(1, min(cw, ch)))
        if aspect > 2.4:
            continue

        pad = 3
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(w, x0 + cw + pad), min(h, y0 + ch + pad)
        sub_mask = (labels[py0:py1, px0:px1] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        perim = float(cv2.arcLength(cnts[0], True))
        if perim < 1.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.45:
            continue

        dil = cv2.dilate(sub_mask, ring_kernel, iterations=1)
        ring = (dil > 0) & (sub_mask == 0)
        sub_gf = gf[py0:py1, px0:px1]
        sub_fg = fg_u8[py0:py1, px0:px1] > 0
        ring_fg_frac = float(np.mean(sub_fg[ring])) if np.any(ring) else 0.0
        if ring_fg_frac < 0.80:
            continue
        inner_l = float(np.mean(sub_gf[sub_mask > 0]))
        ring_l = float(np.mean(sub_gf[ring]))
        if ring_l - inner_l < 14.0:
            continue

        pores.append(
            {
                "cx": float(centroids[cid][0]),
                "cy": float(centroids[cid][1]),
                "area": float(area),
                "circ": round(circ, 3),
                "contrast": round(ring_l - inner_l, 2),
            }
        )
    return pores


def evaluate_pore_preservation(ref_rgb: np.ndarray, svg_rgb: np.ndarray) -> dict[str, Any]:
    """Compare detected pores in rendered SVG vs reference image."""
    if ref_rgb.shape != svg_rgb.shape:
        svg_rgb = cv2.resize(svg_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    ref_pores = detect_pores_in_rgb(ref_rgb)
    svg_pores = detect_pores_in_rgb(svg_rgb)
    n_ref = len(ref_pores)
    n_svg = len(svg_pores)

    # Greedy nearest-neighbor matching within radius <= 6px
    matched = 0
    used_svg: set[int] = set()
    for rp in ref_pores:
        best_j = -1
        best_d = 6.5
        for j, sp in enumerate(svg_pores):
            if j in used_svg:
                continue
            d = math.hypot(rp["cx"] - sp["cx"], rp["cy"] - sp["cy"])
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_svg.add(best_j)
            matched += 1

    pore_recall = round(matched / float(n_ref), 4) if n_ref > 0 else 1.0
    pore_count_err = round(abs(n_svg - n_ref) / float(n_ref), 4) if n_ref > 0 else (0.0 if n_svg == 0 else float(n_svg))
    return {
        "ref_pore_count": n_ref,
        "pore_count": n_svg,
        "pore_matched": matched,
        "pore_recall": pore_recall,
        "pore_count_err": pore_count_err,
    }


# ---------------------------------------------------------------------------
# Fast Single-Pass Artisan II Geometry Extractor (Reuses Parsed Root!)
# ---------------------------------------------------------------------------
def _seg_len(seg: dict[str, Any]) -> float:
    pts = [_eval_seg(seg, t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(4))


def _seg_tangent(seg: dict[str, Any], t: float) -> tuple[float, float]:
    a = _eval_seg(seg, max(0.0, t - 0.03))
    b = _eval_seg(seg, min(1.0, t + 0.03))
    return (b[0] - a[0], b[1] - a[1])


def _angle_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def _poly_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def _extract_roi_curve_and_shading(
    root: ET.Element,
    ref_roi: np.ndarray,
    ren_roi: np.ndarray,
    roi_box: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Compute ROI-filtered curve, micro-path, anchor, and shading coherence metrics."""
    x0, y0, x1, y1 = roi_box
    roi_area = float(max(1, (x1 - x0) * (y1 - y0)))

    seg_lens: list[float] = []
    areas: list[float] = []
    total_paths = 0
    micro_paths = 0
    micro_area = 0.0
    total_anchors = 0
    curv_osc_count = 0
    spike_corners = 0
    junction_bins: Counter = Counter()
    total_perim = 0.0
    long_contour_len = 0.0

    for el, xform in _iter_elements_with_transform(root):
        if el.tag.split("}")[-1] != "path":
            continue
        d = el.attrib.get("d", "")
        if not d:
            continue
        subs = parse_svg_path_subpaths(d)
        if not subs:
            continue
        path_pts: list[tuple[float, float]] = []
        path_segs: list[dict[str, Any]] = []
        is_id = np.allclose(xform, np.eye(3))
        for sp in subs:
            segs = sp.get("segments") if isinstance(sp, dict) else sp
            if not segs:
                continue
            for sg in segs:
                if is_id:
                    p0, p1 = sg["p0"], sg["p1"]
                    ctrl = sg.get("ctrl", [])
                else:
                    p0 = _apply_affine(sg["p0"], xform)
                    p1 = _apply_affine(sg["p1"], xform)
                    ctrl = [_apply_affine(cp, xform) for cp in sg.get("ctrl", [])]
                path_segs.append({"cmd": sg["cmd"], "p0": p0, "p1": p1, "ctrl": ctrl})
                path_pts.append(p0)
            path_pts.append(segs[-1]["p1"] if is_id else _apply_affine(segs[-1]["p1"], xform))
        if not path_pts:
            continue
        xs = [p[0] for p in path_pts]
        ys = [p[1] for p in path_pts]
        if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
            continue

        total_paths += 1
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        area = _poly_area(path_pts)
        areas.append(area)
        if area < 12.0 or max(bw, bh) < 3.0:
            micro_paths += 1
            micro_area += area

        perim = 0.0
        prev_sign = 0
        for i, sg in enumerate(path_segs):
            sl = _seg_len(sg)
            seg_lens.append(sl)
            perim += sl
            total_anchors += 1
            junction_bins[(round(sg["p0"][0]), round(sg["p0"][1]))] += 1
            if i + 1 < len(path_segs):
                t_a = _seg_tangent(sg, 1.0)
                t_b = _seg_tangent(path_segs[i + 1], 0.0)
                ang = _angle_deg(t_a, t_b)
                if 20.0 <= ang <= 75.0:
                    spike_corners += 1
                cross = t_a[0] * t_b[1] - t_a[1] * t_b[0]
                if abs(cross) > 1e-4:
                    sgn = 1 if cross > 0 else -1
                    if prev_sign and sgn != prev_sign:
                        curv_osc_count += 1
                    prev_sign = sgn
        total_perim += perim
        if perim >= 24.0:
            long_contour_len += perim

    t_junctions = sum(1 for v in junction_bins.values() if v >= 3)
    n_segs = max(1, len(seg_lens))
    short_segs = sum(1 for s in seg_lens if s < 3.0)
    mean_seg = float(np.mean(seg_lens)) if seg_lens else 0.0

    # Smooth-interior shading coherence (LAB L gradient alignment)
    ref_lab = cv2.cvtColor(ref_roi.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    ren_lab = cv2.cvtColor(ren_roi.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    gx_r = cv2.Sobel(ref_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_r = cv2.Sobel(ref_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    gx_s = cv2.Sobel(ren_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(ren_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    mag_r = np.hypot(gx_r, gy_r)
    smooth = (mag_r > 2.0) & (mag_r < 24.0)
    if np.any(smooth):
        dot = gx_r[smooth] * gx_s[smooth] + gy_r[smooth] * gy_s[smooth]
        denom = np.maximum(1e-4, mag_r[smooth] * np.hypot(gx_s[smooth], gy_s[smooth]))
        shading_coherence = float(np.mean(np.clip(dot / denom, -1.0, 1.0)))
    else:
        shading_coherence = 1.0

    return {
        "osc": round(curv_osc_count / max(1.0, total_perim / 100.0), 3),
        "spike": round(spike_corners / max(1.0, total_perim / 100.0), 3),
        "short3": round(short_segs / n_segs, 4),
        "micro_paths": micro_paths,
        "micro_area_frac": round(micro_area / max(1.0, sum(areas)), 5),
        "effective_anchor_util": round(total_perim / max(1.0, total_anchors), 3),
        "mean_seg": round(mean_seg, 3),
        "main_contour_continuity": round(long_contour_len / max(1.0, total_perim), 4),
        "shade_cos": round(shading_coherence, 4),
        "object_compactness": round(total_paths / max(1.0, roi_area / 1000.0), 3),
        "t_junc": t_junctions,
        "roi_paths": total_paths,
        "roi_anchors": total_anchors,
    }


def compute_shading_continuity_score(
    banding: float,
    art_steps: int,
    false_cb: int,
    shade_cos: float,
    smooth_interior_px: int,
    roi_area_px: float,
) -> float:
    """Bounded [0, 1] composite continuous-shading score (higher = smoother 3D shading)."""
    anti_banding = max(0.0, min(1.0, 1.0 - banding))
    step_rate = art_steps / float(max(1, smooth_interior_px))
    anti_step = math.exp(-8.0 * step_rate)
    fcb_rate = false_cb / float(max(1.0, roi_area_px))
    anti_fcb = math.exp(-15.0 * fcb_rate)
    sc_01 = 0.5 * (max(-1.0, min(1.0, shade_cos)) + 1.0)
    return round(0.35 * anti_banding + 0.25 * anti_step + 0.20 * anti_fcb + 0.20 * sc_01, 4)


# ---------------------------------------------------------------------------
# Main Single-Candidate Evaluator
# ---------------------------------------------------------------------------
def evaluate_artisan_iv(
    img_path: Path,
    svg_path: Path,
    roi: tuple[int, int, int, int] | None = None,
    run_topology: bool = False,
    runtime_s: float | None = None,
    peak_rss_mb: float | None = None,
    frontend: str = "v2",
    allow_historical_ref: bool = False,
    dataset_name: str | None = None,
    enforce_public_safe: bool = True,
    pre_ref_full: tuple[np.ndarray, np.ndarray | None] | None = None,
    pre_ren_full: np.ndarray | None = None,
    pre_svg_text: str | None = None,
    pre_root: ET.Element | None = None,
    pre_topology: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate SVG under the exact Artisan IV Section 14 rubric (text=0%)."""
    assert_valid_frontend(frontend, allow_historical_ref=allow_historical_ref)
    if enforce_public_safe:
        assert_public_safe_path(img_path)
        assert_public_safe_path(svg_path)

    ds_info = classify_dataset_role(dataset_name or str(img_path))

    ref_full, ref_alpha = pre_ref_full if pre_ref_full is not None else load_rgb_on_white(img_path)
    ren_full = pre_ren_full if pre_ren_full is not None else render_svg_to_rgb(
        svg_path, scale=1.0, background="#ffffff", seam_fix=False
    )
    h, w = ref_full.shape[:2]
    if ren_full.shape[:2] != (h, w):
        ren_full = cv2.resize(ren_full, (w, h), interpolation=cv2.INTER_AREA)

    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        roi_box = (x0, y0, x1, y1)
        ref_roi = ref_full[y0:y1, x0:x1]
        ren_roi = ren_full[y0:y1, x0:x1]
    else:
        roi_box = (0, 0, w, h)
        ref_roi = ref_full
        ren_roi = ren_full

    roi_area = float(max(1, (roi_box[2] - roi_box[0]) * (roi_box[3] - roi_box[1])))

    svg_text = pre_svg_text if pre_svg_text is not None else svg_path.read_text(encoding="utf-8", errors="replace")
    root = pre_root if pre_root is not None else ET.fromstring(svg_text)
    svg_bytes = svg_path.stat().st_size

    # Vector dimensions (V24) + pixel dimensions (C, D, G with edge24 & edge96 strictly separated)
    vec = _analyze_svg_vector_dimensions(root, ref_roi, roi=roi)
    c_pix, d_pix, g_pix = _compute_pixel_dimensions(ref_roi, ren_roi)

    # ROI-filtered curve geometry & smooth shading coherence
    geom = _extract_roi_curve_and_shading(root, ref_roi, ren_roi, roi_box)

    # Perceptual gradient/Sobel similarity (`grad_corr`)
    grad_sim = compute_perceptual_grad_similarity(ref_roi, ren_roi)

    # Pores / cavities preservation (zero-hardcoding)
    pores = evaluate_pore_preservation(ref_roi, ren_roi)

    # Clip integrity, zero-raster check, and full SVG layering
    clips = check_clip_integrity(svg_text)
    raster = check_zero_raster(svg_text, root)
    full_path_count = sum(1 for el in root.iter() if el.tag.split("}")[-1] == "path")
    layering = analyze_svg_layering(root, full_path_count)

    # Topology audit (full-image)
    topo: dict[str, Any] = {}
    if pre_topology is not None:
        topo = pre_topology
    elif run_topology and roi is None:
        t_raw = audit_svg_topology(svg_path, src_rgb=ref_full, src_alpha=ref_alpha, run_render_leak_check=True)
        topo = {
            "mismatched_shared_edges": int(t_raw["shared_boundary_audit"]["mismatched_shared_edges"]),
            "unexpected_leak_pixels": int(t_raw["checks"]["b_backdrop_leak"].get("unexpected_leak_pixels", 0)),
            "real_crack_pixels": int(t_raw["checks"]["b_backdrop_leak"].get("real_crack_pixels", 0)),
        }

    # Combine XML + pixel metrics
    d_b = vec["B_curve_naturalness"]
    d_c_xml = vec["C_color_block_integrity_xml"]
    d_d_xml = vec["D_gradient_stops"]
    d_f = vec["F_editability"]

    sh_mis = topo.get("mismatched_shared_edges") if topo else None
    crack_px = topo.get("real_crack_pixels") if topo else None

    shading_continuity = compute_shading_continuity_score(
        banding=float(d_pix["banding_score"]),
        art_steps=int(d_pix["artificial_step_count"]),
        false_cb=int(c_pix["false_color_boundary_px"]),
        shade_cos=float(geom["shade_cos"]),
        smooth_interior_px=int(d_pix["smooth_interior_px"]),
        roi_area_px=roi_area,
    )

    # Consistent ROI-aware counts (fixes Artisan III ROI global-path-count bug!)
    paths_count = int(geom["roi_paths"]) if roi is not None else int(full_path_count)
    anchors_count = int(geom["roi_anchors"])
    grads_count = int(d_d_xml["used_gradients_in_roi"]) if roi is not None else int(layering["svg_total_grads"])
    lin_grads_count = int(d_c_xml["linear_grad_paths_in_roi"]) if roi is not None else int(layering["svg_total_lin_grads"])
    rad_grads_count = int(d_c_xml["radial_grad_paths_in_roi"]) if roi is not None else int(layering["svg_total_rad_grads"])

    # Hard vetoes
    vetoes: list[str] = []
    if not raster["zero_raster_ok"]:
        vetoes.append(f"embedded_raster:{raster['embedded_raster_count']}")
    if clips["dangling_clips"]:
        vetoes.append(f"dangling_clip:{clips['dangling_clips']}")
    if clips["orphaned_clips"]:
        vetoes.append(f"orphaned_clip:{clips['orphaned_clips']}")
    if sh_mis is not None and sh_mis > 0:
        vetoes.append(f"shared_edge_mismatch:{sh_mis}")
    if crack_px is not None and crack_px > 10:
        vetoes.append(f"real_crack_px:{crack_px}")

    pillars = {
        "shape_abstraction": {
            "weight": ARTISAN_IV_WEIGHTS["shape_abstraction"],
            "micro_paths": int(geom["micro_paths"]),
            "micro_area_frac": float(geom["micro_area_frac"]),
            "paths": paths_count,
            "svg_total_paths": int(full_path_count),
            "mean_seg": float(geom["mean_seg"]),
            "short3": float(geom["short3"]),
            "object_compactness": float(geom["object_compactness"]),
            "main_contour_continuity": float(geom["main_contour_continuity"]),
            "t_junc": int(geom["t_junc"]),
        },
        "volume_shading_material": {
            "weight": ARTISAN_IV_WEIGHTS["volume_shading_material"],
            "shading_continuity": shading_continuity,
            "banding": float(d_pix["banding_score"]),
            "art_steps": int(d_pix["artificial_step_count"]),
            "false_cb": int(c_pix["false_color_boundary_px"]),
            "dip": int(d_d_xml["suspicious_dark_dip_stops"]),
            "shade_cos": float(geom["shade_cos"]),
            "grad_split": int(d_c_xml["gradient_split_count"]),
            "luma_2nd_deriv_excess": float(d_pix["luma_2nd_deriv_excess"]),
            "grads": grads_count,
            "lin_grads": lin_grads_count,
            "rad_grads": rad_grads_count,
            "svg_total_grads": int(layering["svg_total_grads"]),
        },
        "perceptual_fidelity": {
            "weight": ARTISAN_IV_WEIGHTS["perceptual_fidelity"],
            "MAE": float(g_pix["full_mae"]),
            "SSIM": float(g_pix["ssim"]),
            "MS_SSIM": float(g_pix["ms_ssim"]),
            "grad_corr": float(grad_sim["grad_corr"]),
            "grad_mag_corr": float(grad_sim["grad_mag_corr"]),
            "grad_dir_cos": float(grad_sim["grad_dir_cos"]),
            "edge24_mae": float(g_pix["edge24_mae"]),
            "edge96_mae": float(g_pix["edge96_mae"]),
            "lab_edge_mae": float(g_pix["lab_edge_mae"]),
            "ms_edge_05x_mae": float(g_pix["ms_edge_05x_mae"]),
        },
        "bezier_curve_quality": {
            "weight": ARTISAN_IV_WEIGHTS["bezier_curve_quality"],
            "osc": float(geom["osc"]),
            "spike": float(geom["spike"]),
            "g1_kinks": int(d_b["g1_soft_kinks_12_65deg"]),
            "g2_osc": int(d_b["g2_curvature_oscillations"]),
            "anchors": anchors_count,
            "nodes": int(d_f["total_path_nodes"]),
            "effective_anchor_util": float(geom["effective_anchor_util"]),
            "handle_anomalies": int(d_b["handle_ratio_anomalies"]),
        },
        "structural_integrity_topology": {
            "weight": ARTISAN_IV_WEIGHTS["structural_integrity_topology"],
            "ShMis": sh_mis,
            "crack_px": crack_px,
            "pore_count": int(pores["pore_count"]),
            "ref_pore_count": int(pores["ref_pore_count"]),
            "pore_matched": int(pores["pore_matched"]),
            "pore_recall": float(pores["pore_recall"]),
            "pore_count_err": float(pores["pore_count_err"]),
            "clip_ok": bool(clips["clip_ok"]),
            "orphaned_clips": len(clips["orphaned_clips"]),
            "dangling_clips": len(clips["dangling_clips"]),
            "zero_raster_ok": bool(raster["zero_raster_ok"]),
            "embedded_raster_count": int(raster["embedded_raster_count"]),
            "fe_blur_count": int(raster["fe_blur_count"]),
            "pixel_rect_mosaic_suspect": bool(raster["pixel_rect_mosaic_suspect"]),
        },
        "editability_layering": {
            "weight": ARTISAN_IV_WEIGHTS["editability_layering"],
            "paths_per_obj": float(layering["paths_per_obj_full"]) if roi is None else round(paths_count / float(max(1, layering["obj_groups"] or layering["multi_path_obj_groups"])), 2),
            "obj_groups": int(layering["obj_groups"]),
            "named_groups": int(layering["named_groups"]),
            "semantic_layers": int(layering["semantic_layers"]),
            "multi_path_obj_groups": int(layering["multi_path_obj_groups"]),
            "grouped_coverage": float(layering["grouped_coverage"]),
            "max_group_depth": int(layering["max_group_depth"]),
            "layering_quality": float(layering["layering_quality"]),
            "native_primitives": int(d_f["native_primitives"]) if roi is not None else int(layering["native_primitives_full"]),
            "effective_objects": int(d_f["effective_objects"]),
        },
        "runtime_efficiency": {
            "weight": ARTISAN_IV_WEIGHTS["runtime_efficiency"],
            "svg_bytes": int(svg_bytes),
            "runtime_s": float(runtime_s) if runtime_s is not None else None,
            "peak_rss_mb": float(peak_rss_mb) if peak_rss_mb is not None else None,
        },
    }

    flat = {
        "MAE": float(g_pix["full_mae"]),
        "SSIM": float(g_pix["ssim"]),
        "MS_SSIM": float(g_pix["ms_ssim"]),
        "grad_corr": float(grad_sim["grad_corr"]),
        "grad_mag_corr": float(grad_sim["grad_mag_corr"]),
        "grad_dir_cos": float(grad_sim["grad_dir_cos"]),
        "edge24_mae": float(g_pix["edge24_mae"]),
        "edge96_mae": float(g_pix["edge96_mae"]),
        "shading_continuity": shading_continuity,
        "banding": float(d_pix["banding_score"]),
        "art_steps": int(d_pix["artificial_step_count"]),
        "false_cb": int(c_pix["false_color_boundary_px"]),
        "dip": int(d_d_xml["suspicious_dark_dip_stops"]),
        "shade_cos": float(geom["shade_cos"]),
        "grad_split": int(d_c_xml["gradient_split_count"]),
        "osc": float(geom["osc"]),
        "spike": float(geom["spike"]),
        "g1_kinks": int(d_b["g1_soft_kinks_12_65deg"]),
        "g2_osc": int(d_b["g2_curvature_oscillations"]),
        "micro_paths": int(geom["micro_paths"]),
        "micro_area_frac": float(geom["micro_area_frac"]),
        "mean_seg": float(geom["mean_seg"]),
        "short3": float(geom["short3"]),
        "main_contour_continuity": float(geom["main_contour_continuity"]),
        "effective_anchor_util": float(geom["effective_anchor_util"]),
        "t_junc": int(geom["t_junc"]),
        "paths": paths_count,
        "svg_total_paths": int(full_path_count),
        "anchors": anchors_count,
        "nodes": int(d_f["total_path_nodes"]),
        "grads": grads_count,
        "lin_grads": lin_grads_count,
        "rad_grads": rad_grads_count,
        "svg_total_grads": int(layering["svg_total_grads"]),
        "ShMis": sh_mis,
        "crack_px": crack_px,
        "pore_count": int(pores["pore_count"]),
        "ref_pore_count": int(pores["ref_pore_count"]),
        "pore_recall": float(pores["pore_recall"]),
        "pore_count_err": float(pores["pore_count_err"]),
        "obj_groups": int(layering["obj_groups"]),
        "named_groups": int(layering["named_groups"]),
        "semantic_layers": int(layering["semantic_layers"]),
        "multi_path_obj_groups": int(layering["multi_path_obj_groups"]),
        "layering_quality": float(layering["layering_quality"]),
        "paths_per_obj": pillars["editability_layering"]["paths_per_obj"],
        "native_primitives": pillars["editability_layering"]["native_primitives"],
        "svg_bytes": int(svg_bytes),
        "peak_rss_mb": float(peak_rss_mb) if peak_rss_mb is not None else None,
        "runtime_s": float(runtime_s) if runtime_s is not None else None,
        "clip_ok": bool(clips["clip_ok"]),
        "zero_raster_ok": bool(raster["zero_raster_ok"]),
        "fe_blur_count": int(raster["fe_blur_count"]),
        "pixel_rect_mosaic_suspect": bool(raster["pixel_rect_mosaic_suspect"]),
    }

    return {
        "schema": "artisan_iv_eval_v1",
        "image": img_path.name,
        "svg": svg_path.name,
        "roi": list(roi_box) if roi is not None else None,
        "frontend": frontend,
        "dataset_role": ds_info["dataset_role"],
        "is_quarantined_holdout": ds_info["is_quarantined_holdout"],
        "text_weight": TEXT_OCR_WEIGHT,
        "rubric_weights": dict(ARTISAN_IV_WEIGHTS),
        "pillars": pillars,
        "vetoes": vetoes,
        "passed_hard_vetoes": (len(vetoes) == 0),
        "flat": flat,
    }


def evaluate_rois_batch(
    img_path: Path,
    svg_path: Path,
    rois: list[dict[str, Any]],
    frontend: str = "v2",
    allow_historical_ref: bool = False,
    runtime_s: float | None = None,
    peak_rss_mb: float | None = None,
    dataset_name: str | None = None,
) -> list[dict[str, Any]]:
    """Fast batch ROI evaluation: renders SVG and parses XML ONCE across all ROIs."""
    assert_valid_frontend(frontend, allow_historical_ref=allow_historical_ref)
    assert_public_safe_path(img_path)
    assert_public_safe_path(svg_path)

    ref_full = load_rgb_on_white(img_path)
    ren_full = render_svg_to_rgb(svg_path, scale=1.0, background="#ffffff", seam_fix=False)
    svg_text = svg_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(svg_text)

    out = []
    for r in rois:
        bbox = tuple(int(v) for v in r["bbox"])
        res = evaluate_artisan_iv(
            img_path=img_path,
            svg_path=svg_path,
            roi=bbox,
            run_topology=False,
            runtime_s=runtime_s,
            peak_rss_mb=peak_rss_mb,
            frontend=frontend,
            allow_historical_ref=allow_historical_ref,
            dataset_name=dataset_name,
            pre_ref_full=ref_full,
            pre_ren_full=ren_full,
            pre_svg_text=svg_text,
            pre_root=root,
        )
        res["roi_id"] = r.get("id")
        res["roi_zone"] = r.get("zone")
        res["roi_label"] = r.get("label")
        out.append(res)
    return out


# ---------------------------------------------------------------------------
# Pairwise 7-Pillar Comparison (Exact Section 14 Weights + Pixel-TIE Guard)
# ---------------------------------------------------------------------------
def _rel_score(cand: float, ref: float, lower_better: bool) -> float:
    """Bounded 0..100 score centered at 50 when cand == ref."""
    if abs(cand - ref) <= 1e-12:
        return 50.0
    denom = max(abs(ref), abs(cand), 1e-6)
    rel = (ref - cand) / denom if lower_better else (cand - ref) / denom
    return round(50.0 + 50.0 * math.tanh(2.5 * rel), 2)


def compare_pair_artisan_iv(
    cand_eval: dict[str, Any],
    ref_eval: dict[str, Any],
    cand_svg: Path | None = None,
    ref_svg: Path | None = None,
    roi: tuple[int, int, int, int] | None = None,
    cand_rgb: np.ndarray | None = None,
    ref_rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare candidate vs reference under exact Section 14 7-pillar weights (ref = 50.0).

    HARD GUARDRAIL: exact pixel-identical (`max_abs_diff == 0`) ALWAYS yields
    `pixel_tie = True`, `weighted_7pillar_vs_ref50 = 50.0`, `verdict = "TIE"`.
    """
    cand_flat = cand_eval["flat"] if "flat" in cand_eval else cand_eval
    ref_flat = ref_eval["flat"] if "flat" in ref_eval else ref_eval

    pixel_tie = False
    max_diff: int | None = None
    pct_chg: float | None = None

    c_img = cand_rgb
    r_img = ref_rgb
    if c_img is None and cand_svg is not None and cand_svg.exists():
        c_img = render_svg_to_rgb(cand_svg, scale=1.0, background="#ffffff", seam_fix=False)
    if r_img is None and ref_svg is not None and ref_svg.exists():
        r_img = render_svg_to_rgb(ref_svg, scale=1.0, background="#ffffff", seam_fix=False)

    if c_img is not None and r_img is not None:
        if c_img.shape != r_img.shape:
            c_img = cv2.resize(c_img, (r_img.shape[1], r_img.shape[0]), interpolation=cv2.INTER_AREA)
        if roi is not None:
            x0, y0, x1, y1 = [int(v) for v in roi]
            c_img = c_img[y0:y1, x0:x1]
            r_img = r_img[y0:y1, x0:x1]
        d = np.abs(c_img.astype(np.int16) - r_img.astype(np.int16))
        max_diff = int(d.max())
        pct_chg = round(float((d.max(axis=2) > 0).mean() * 100.0), 4)
        pixel_tie = (max_diff == 0)

    def mean_sc(items: list[tuple[str, bool]]) -> float:
        vals: list[float] = []
        for k, lb in items:
            cv_val, rv_val = cand_flat.get(k), ref_flat.get(k)
            if cv_val is None or rv_val is None:
                continue
            vals.append(_rel_score(float(cv_val), float(rv_val), lb))
        return round(float(np.mean(vals)), 2) if vals else 50.0

    # Structural integrity metrics include topology & pores when present
    struct_items: list[tuple[str, bool]] = [
        ("clip_ok", False),
        ("zero_raster_ok", False),
    ]
    if cand_flat.get("ShMis") is not None and ref_flat.get("ShMis") is not None:
        struct_items.append(("ShMis", True))
    if cand_flat.get("crack_px") is not None and ref_flat.get("crack_px") is not None:
        struct_items.append(("crack_px", True))
    if (cand_flat.get("ref_pore_count") or 0) > 0:
        struct_items.extend([("pore_recall", False), ("pore_count_err", True)])

    pillar_scores = {
        "shape_abstraction": mean_sc([
            ("micro_paths", True),
            ("micro_area_frac", True),
            ("paths", True),
            ("mean_seg", False),
            ("short3", True),
            ("main_contour_continuity", False),
        ]),
        "volume_shading_material": mean_sc([
            ("shading_continuity", False),
            ("banding", True),
            ("art_steps", True),
            ("false_cb", True),
            ("dip", True),
            ("shade_cos", False),
        ]),
        "perceptual_fidelity": mean_sc([
            ("MAE", True),
            ("SSIM", False),
            ("MS_SSIM", False),
            ("grad_corr", False),
            ("edge24_mae", True),
            ("edge96_mae", True),
        ]),
        "bezier_curve_quality": mean_sc([
            ("osc", True),
            ("spike", True),
            ("g1_kinks", True),
            ("g2_osc", True),
            ("effective_anchor_util", False),
        ]),
        "structural_integrity_topology": mean_sc(struct_items),
        "editability_layering": mean_sc([
            ("paths_per_obj", True),
            ("anchors", True),
            ("layering_quality", False),
            ("native_primitives", False),
        ]),
        "runtime_efficiency": mean_sc([
            ("svg_bytes", True),
            ("runtime_s", True),
            ("peak_rss_mb", True),
        ]),
    }

    weighted = round(sum(pillar_scores[k] * ARTISAN_IV_WEIGHTS[k] for k in ARTISAN_IV_WEIGHTS), 2)
    cand_vetoed = not cand_eval.get("passed_hard_vetoes", True) if isinstance(cand_eval, dict) else False

    if pixel_tie:
        verdict = "TIE"
        final_score = 50.0
    elif cand_vetoed:
        verdict = "VETO"
        final_score = weighted
    elif weighted > 51.0:
        verdict = "BETTER"
        final_score = weighted
    elif weighted < 49.0:
        verdict = "WORSE"
        final_score = weighted
    else:
        verdict = "PARITY"
        final_score = weighted

    return {
        "pixel_tie": pixel_tie,
        "max_abs_diff": max_diff,
        "pct_changed_px": pct_chg,
        "text_weight": TEXT_OCR_WEIGHT,
        "rubric_weights": dict(ARTISAN_IV_WEIGHTS),
        "pillar_scores_vs_ref50": pillar_scores,
        "weighted_7pillar_vs_ref50": final_score,
        "cand_passed_hard_vetoes": not cand_vetoed,
        "verdict": verdict,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Artisan IV Section 14 7-Pillar Evaluator (text=0%)")
    ap.add_argument("--img", required=True, type=Path, help="Reference raster image")
    ap.add_argument("--svg", required=True, type=Path, help="Candidate SVG")
    ap.add_argument("--ref-svg", default=None, type=Path, help="Optional reference SVG for 7-pillar pairwise score")
    ap.add_argument("--roi", default=None, help="Optional ROI bbox x0,y0,x1,y1")
    ap.add_argument("--topology", action="store_true", help="Run full shared-edge & crack topology audit (full-image)")
    ap.add_argument("--runtime-s", type=float, default=None)
    ap.add_argument("--peak-rss-mb", type=float, default=None)
    ap.add_argument("--frontend", default="v2", help="Frontend tag (v2|v4; v0 strictly rejected)")
    ap.add_argument("--allow-historical-ref", action="store_true", help="Allow historical baseline frontend tags")
    ap.add_argument("--dataset", default=None, help="Dataset name for role/quarantine tagging")
    ap.add_argument("--out", default=None, type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    roi = tuple(int(x) for x in args.roi.split(",")) if args.roi else None
    res = evaluate_artisan_iv(
        img_path=args.img,
        svg_path=args.svg,
        roi=roi,
        run_topology=args.topology,
        runtime_s=args.runtime_s,
        peak_rss_mb=args.peak_rss_mb,
        frontend=args.frontend,
        allow_historical_ref=args.allow_historical_ref,
        dataset_name=args.dataset,
    )
    if args.ref_svg:
        ref_res = evaluate_artisan_iv(
            img_path=args.img,
            svg_path=args.ref_svg,
            roi=roi,
            run_topology=args.topology,
            frontend=args.frontend,
            allow_historical_ref=args.allow_historical_ref,
            dataset_name=args.dataset,
        )
        res["vs_ref"] = compare_pair_artisan_iv(
            res, ref_res, cand_svg=args.svg, ref_svg=args.ref_svg, roi=roi
        )

    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    else:
        print(txt)


if __name__ == "__main__":
    main()
