#!/usr/bin/env python3
"""Clean, Read-Only Reusable Adapter Bridge between Neural V2 SVGs (V40.1+/V45) and MaterialEngine.

This adapter NEVER modifies `SciVector_Labs/MaterialEngine/`.
It imports MaterialEngine read-only and provides:
  1. `mode="stock"`   : Exact unmodified MaterialEngine M1..M5 execution for honest auditing.
  2. `mode="v2_safe"` : Hardened Neural-V2 adapter fixing audit-identified integration defects:
       - Preserves V40.1/V31A same-paint anti-seam hairline strokes (`stroke-width <= 0.6`, e.g. `.3`)
         on replaced base paths so shared-boundary cracks are NEVER opened.
       - Protects V40.1 watertight subpixel B-rep geometry by disabling 1x binary-mask
         `field_unifier` contour re-tracing by default (`enable_field_unifier=False`).
       - Applies a flat-region anti-plasticization guard (blocks gradient injection on genuinely
         flat regions whose interior OKLab ΔE p90 is below threshold, e.g. flat Servier icons).
       - Exposes unstarved per-track / scene-level helpers (`consolidate_highlights_unstarved`,
         `invoke_specialist_track`, `recover_swallowed_cores_v2`, `detect_vanished_translucent_v2`)
         bypassing `engine.py`'s `max_heavy_regions=18` and `[:40]/[:70]/[:80]` starvation caps.
       - Enforces strict SVG 1.1 purity (`0 <image>`, `0 data:image`, `0 <filter>`, `0 <feGaussianBlur>`,
         `0 <meshgradient>`, focal `<= 0.85r`, `0 NaN/Inf`) AND `<clipPath>` integrity (`clip_ok`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ME_SRC = Path(
    os.environ.get(
        "MATERIAL_ENGINE_SRC",
        str(Path(__file__).resolve().parents[4] / "SciVector_Labs/MaterialEngine/src"),
    )
)


def _ensure_me_importable(me_src: Path = DEFAULT_ME_SRC) -> None:
    src_s = str(me_src)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)


_ensure_me_importable()

from material_engine.color import oklab_delta_e  # noqa: E402
from material_engine.engine import (  # noqa: E402
    ALL_TRACK_IDS,
    EngineConfig,
    ReconstructionResult,
    reconstruct_document,
)
from material_engine.geometry_frontend import (  # noqa: E402
    ParsedSvgDocument,
    extract_region_graph_from_svg,
)
from material_engine.raster import (  # noqa: E402
    load_rgb_on_white,
    render_svg_roi_zoom,
    render_svg_to_rgb,
)
from material_engine.svg_io import (  # noqa: E402
    SvgDefsBuilder,
    audit_svg_illustrator_compliance,
    build_svg_document,
    render_candidate_xml,
)
from material_engine.tracks import (  # noqa: E402
    t01_spheres,
    t02_vessels,
    t03_cells,
    t04_membranes,
    t05_crystals,
    t06_backgrounds,
    t07_lighting,
    t08_multigrad,
    t09_mesh_svg,
    t10_banding_qa,
)
from material_engine.types import (  # noqa: E402
    EngineVersion,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
)

TRACK_REGISTRY: dict[str, Any] = {
    "t01_spheres": t01_spheres,
    "t02_vessels": t02_vessels,
    "t03_cells": t03_cells,
    "t04_membranes": t04_membranes,
    "t05_crystals": t05_crystals,
    "t06_backgrounds": t06_backgrounds,
    "t07_lighting": t07_lighting,
    "t08_multigrad": t08_multigrad,
    "t09_mesh_svg": t09_mesh_svg,
    "t10_banding_qa": t10_banding_qa,
}

SPECIALIST_TRACKS = {
    "t01_spheres",
    "t02_vessels",
    "t03_cells",
    "t04_membranes",
    "t05_crystals",
    "t06_backgrounds",
    "t07_lighting",
    "t09_mesh_svg",
}


@dataclass
class BridgeConfig:
    """Configuration for MaterialEngine V2 Bridge."""

    version: str = "M5"
    mode: str = "stock"  # "stock" or "v2_safe"
    enabled_tracks: set[str] = field(default_factory=lambda: set(ALL_TRACK_IDS))
    # Hardened v2_safe options (ignored in stock mode)
    preserve_antiseam_hairlines: bool = True
    disable_mask_retrace_unifier: bool = True
    enable_scene_recovery: bool = True
    validate_floating_overlays: bool = True
    min_region_min_dim_px: int = 4
    flat_guard_de_p90: float = 3.0
    max_heavy_regions: int = 48
    max_m1_grad_regions: int = 400
    verify_exact_render: bool = False


def audit_svg_strict(svg_text: str) -> dict[str, Any]:
    """Combined Illustrator SVG 1.1 compliance + clipPath integrity + zero embedded raster check."""
    comp = audit_svg_illustrator_compliance(svg_text)
    defined_clips = set(re.findall(r'<clipPath[^>]*\bid="([^"]+)"', svg_text))
    used_clips = set(re.findall(r'clip-path="url\(#([^")]+)\)"', svg_text))
    orphaned_clips = sorted(defined_clips - used_clips)
    dangling_clips = sorted(used_clips - defined_clips)
    clip_ok = len(orphaned_clips) == 0 and len(dangling_clips) == 0

    low = svg_text.lower()
    has_embedded_raster = ("<image" in low) or ("data:image/" in low)
    has_filter = ("<filter" in low) or ("fegaussianblur" in low)
    has_mesh = "<meshgradient" in low

    lin_grads = len(re.findall(r"<linearGradient\b", svg_text))
    rad_grads = len(re.findall(r"<radialGradient\b", svg_text))
    path_tags = len(re.findall(r"<path\b", svg_text))

    return {
        "illustrator_compliant": bool(comp["compliant"]),
        "issues": list(comp["issues"]),
        "clip_ok": clip_ok,
        "defined_clips": len(defined_clips),
        "used_clips": len(used_clips),
        "orphaned_clips": orphaned_clips,
        "dangling_clips": dangling_clips,
        "embedded_raster_count": int(has_embedded_raster),
        "zero_embedded_raster": not has_embedded_raster,
        "has_filter": has_filter,
        "has_meshgradient": has_mesh,
        "svg_bytes": int(comp["svg_bytes"]),
        "linear_gradients": lin_grads,
        "radial_gradients": rad_grads,
        "gradient_count": int(comp["gradient_count"]),
        "shape_count": int(comp["shape_count"]),
        "path_count": path_tags,
    }


def _extract_antiseam_hairline_map(base_svg_text: str) -> dict[str, str]:
    """Map region element id -> stroke-width string for same-paint anti-seam hairlines (sw <= 0.6)."""
    hairlines: dict[str, str] = {}
    try:
        root = ET.fromstring(base_svg_text)
    except Exception:
        return hairlines
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("path", "circle", "ellipse", "rect", "polygon"):
            continue
        eid = el.attrib.get("id", "")
        if not eid:
            continue
        fill = el.attrib.get("fill", "")
        stroke = el.attrib.get("stroke", "none")
        sw_s = el.attrib.get("stroke-width", "0")
        if not fill or fill == "none" or stroke != fill:
            continue
        try:
            sw = float(re.sub(r"[^0-9.eE+-]", "", sw_s) or "0")
        except ValueError:
            sw = 0.0
        if 0.0 < sw <= 0.65:
            hairlines[eid] = sw_s
    return hairlines


def _restore_antiseam_hairlines(svg_text: str, hairline_map: dict[str, str]) -> tuple[str, int]:
    """Re-attach matching same-paint anti-seam hairline strokes to reconstructed ME_<rid> paths."""
    if not hairline_map:
        return svg_text, 0
    restored = 0
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(svg_text)
    except Exception:
        return svg_text, 0

    for el in root.iter():
        tag = el.tag.split("}")[-1]
        eid = el.attrib.get("id", "")
        if not eid.startswith("ME_"):
            continue
        rid = eid[3:]
        if rid.startswith("UniCluster_"):
            rid = rid[len("UniCluster_") :]
        sw = hairline_map.get(rid)
        if not sw:
            continue
        target_el: ET.Element | None = None
        if tag == "path":
            target_el = el
        elif tag == "g":
            # First direct <path> child is the base fill path emitted by render_candidate_xml
            for ch in el:
                if ch.tag.split("}")[-1] == "path":
                    target_el = ch
                    break
        if target_el is None:
            continue
        fill = target_el.attrib.get("fill", "")
        if fill and fill != "none" and "stroke" not in target_el.attrib:
            target_el.attrib["stroke"] = fill
            target_el.attrib["stroke-width"] = sw
            target_el.attrib["stroke-linejoin"] = "round"
            restored += 1

    if restored == 0:
        return svg_text, 0
    out = ET.tostring(root, encoding="unicode")
    out = out.replace("ns0:", "").replace(":ns0", "")
    return out, restored


def _clone_doc_for_v2_safe(
    doc: ParsedSvgDocument,
    orig_rgb: np.ndarray,
    flat_guard_de_p90: float,
    min_region_min_dim_px: int = 4,
) -> tuple[ParsedSvgDocument, int, int]:
    """Shallow-copy ParsedSvgDocument, guarding flat regions and ultra-thin strips (<4px)."""
    from copy import copy

    guarded_regions: list[MaterialRegion] = []
    flat_guarded = 0
    thin_guarded = 0
    for r in doc.regions:
        rc = copy(r)
        if not rc.is_stroke_or_text:
            if min(rc.width, rc.height) < min_region_min_dim_px:
                rc.is_stroke_or_text = True
                thin_guarded += 1
            elif rc.area >= 24 and flat_guard_de_p90 > 0.0:
                x0, y0, x1, y1 = rc.bbox
                patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
                pm = rc.pure_mask if np.any(rc.pure_mask) else rc.mask
                px = patch[pm]
                if px.size > 0:
                    med = np.median(px, axis=0)
                    de_p90 = float(np.percentile(oklab_delta_e(px, med[None, :]), 90))
                    if de_p90 < flat_guard_de_p90:
                        base_ok = True
                        if doc.context.base_rendered_rgb is not None:
                            bpx = doc.context.base_rendered_rgb[y0:y1, x0:x1].astype(np.float64)[pm]
                            b_mae = float(np.mean(np.abs(px - bpx)))
                            if b_mae > 4.0:
                                base_ok = False
                        if base_ok:
                            rc.is_stroke_or_text = True
                            flat_guarded += 1
        guarded_regions.append(rc)

    ctx_copy = copy(doc.context)
    ctx_copy.global_light_dir = None
    doc_copy = ParsedSvgDocument(
        width=doc.width,
        height=doc.height,
        background_hex=doc.background_hex,
        defs_xml=doc.defs_xml,
        regions=guarded_regions,
        z_items=list(doc.z_items),
        context=ctx_copy,
        meta=dict(doc.meta),
    )
    return doc_copy, flat_guarded, thin_guarded


def _prune_unused_defs_xml(root: ET.Element) -> None:
    """Remove any unreferenced <clipPath>/<linearGradient>/<radialGradient> in <defs>."""
    defs_el = None
    for ch in root:
        if ch.tag.split("}")[-1] == "defs":
            defs_el = ch
            break
    if defs_el is None:
        return
    body_parts = [ET.tostring(ch, encoding="unicode") for ch in root if ch is not defs_el]
    body_txt = "".join(body_parts)
    used = set(re.findall(r"url\(#([^)\"'\s]+)\)", body_txt))
    # Transitive closure inside defs
    changed = True
    while changed:
        changed = False
        for el in list(defs_el):
            eid = el.attrib.get("id", "")
            if eid and eid in used:
                t = ET.tostring(el, encoding="unicode")
                for ref in re.findall(r"(?:url\(#|href=\"#)([^)\"'\s]+)", t):
                    if ref not in used:
                        used.add(ref)
                        changed = True
    for el in list(defs_el):
        eid = el.attrib.get("id", "")
        if eid and eid not in used:
            defs_el.remove(el)


def _validate_and_prune_floating_overlays(
    svg_text: str,
    orig_rgb: np.ndarray,
    base_rgb: np.ndarray | None,
    width: int,
    height: int,
    background_hex: str | None = "#ffffff",
) -> tuple[str, int, int]:
    """Exact librsvg ROI gate for `ME_Recovered_Materials` (kills false-positive translucent orbs!).

    Returns (cleaned_svg_text, kept_count, dropped_count).
    """
    if 'id="ME_Recovered_Materials"' not in svg_text or base_rgb is None:
        return svg_text, 0, 0
    from material_engine.raster import sample_svg_path_polylines

    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(svg_text)
    except Exception:
        return svg_text, 0, 0

    rec_parent = None
    rec_group = None
    for parent in root.iter():
        for ch in list(parent):
            if ch.attrib.get("id") == "ME_Recovered_Materials":
                rec_parent = parent
                rec_group = ch
                break
        if rec_group is not None:
            break
    if rec_group is None:
        return svg_text, 0, 0

    # Render full svg WITH floating overlays vs WITHOUT floating overlays once for fast exact gating
    children = list(rec_group)
    if not children:
        return svg_text, 0, 0

    with_rgb = render_svg_to_rgb(svg_text, scale=1.0, background=background_hex or "#ffffff", target_size=(width, height))
    # Build SVG without ME_Recovered_Materials to get exact underlying render
    rec_parent.remove(rec_group)
    without_svg = ET.tostring(root, encoding="unicode").replace("ns0:", "").replace(":ns0", "")
    without_rgb = render_svg_to_rgb(without_svg, scale=1.0, background=background_hex or "#ffffff", target_size=(width, height))
    rec_parent.append(rec_group)

    kept = 0
    dropped = 0
    for ch in children:
        d_str = ch.attrib.get("d", "")
        if not d_str:
            for sub in ch.iter():
                if sub.attrib.get("d"):
                    d_str = sub.attrib["d"]
                    break
        pts = [pt for poly, _ in sample_svg_path_polylines(d_str) for pt in poly] if d_str else []
        if not pts:
            rec_group.remove(ch)
            dropped += 1
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0 = max(0, int(np.floor(min(xs))) - 3)
        y0 = max(0, int(np.floor(min(ys))) - 3)
        x1 = min(width, int(np.ceil(max(xs))) + 3)
        y1 = min(height, int(np.ceil(max(ys))) + 3)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            rec_group.remove(ch)
            dropped += 1
            continue
        op = orig_rgb[y0:y1, x0:x1].astype(np.float64)
        wp = with_rgb[y0:y1, x0:x1].astype(np.float64)
        np_ = without_rgb[y0:y1, x0:x1].astype(np.float64)
        mae_with = float(np.mean(np.abs(op - wp)))
        mae_without = float(np.mean(np.abs(op - np_)))
        # Keep floating recovered vesicle ONLY if it genuinely improves local exact MAE by >= 0.40!
        if mae_with <= mae_without - 0.40:
            kept += 1
        else:
            rec_group.remove(ch)
            dropped += 1

    if dropped == 0:
        return svg_text, kept, 0
    if len(list(rec_group)) == 0:
        rec_parent.remove(rec_group)
    _prune_unused_defs_xml(root)
    cleaned = ET.tostring(root, encoding="unicode").replace("ns0:", "").replace(":ns0", "")
    return cleaned, kept, dropped


def compute_coverage_telemetry(
    doc: ParsedSvgDocument,
    orig_rgb: np.ndarray,
    out_svg_text: str,
    stats: dict[str, Any],
    base_rgb: np.ndarray | None = None,
    out_rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact object coverage, pixel change rate, and specialist vs fallback composition."""
    total_regions = len(doc.regions)
    eligible_regions = sum(1 for r in doc.regions if not r.is_stroke_or_text and r.area >= 24)
    reconstructed = int(stats.get("reconstructed_objects", 0))
    recovered_floating = int(stats.get("recovered_floating", 0))
    absorbed = int((stats.get("unify_stats") or {}).get("regions_absorbed", 0))

    # Regions replaced (including multi-region merged members)
    replaced_root_ids = set(re.findall(r'id="ME_(?:UniCluster_)?([^"]+)"', out_svg_text))
    reg_area_by_id = {r.region_id: r.area for r in doc.regions}
    total_reg_area = max(1, sum(r.area for r in doc.regions))
    eligible_area = max(1, sum(r.area for r in doc.regions if not r.is_stroke_or_text and r.area >= 24))
    replaced_root_area = sum(reg_area_by_id.get(rid, 0) for rid in replaced_root_ids)

    track_counts: dict[str, int] = dict(stats.get("track_counts") or {})
    tier_counts: dict[str, int] = dict(stats.get("tier_counts") or {})
    fallback_cnt = track_counts.get("fallback_linear", 0) + track_counts.get("fallback_solid", 0)
    t08_cnt = track_counts.get("t08_multigrad", 0)
    specialist_cnt = sum(v for k, v in track_counts.items() if k in SPECIALIST_TRACKS)
    total_chosen = max(1, sum(track_counts.values()))
    m2plus_cnt = sum(tier_counts.get(k, 0) for k in ("M2", "M3", "M4"))

    changed_px_pct = None
    changed_gt2_px_pct = None
    if base_rgb is not None and out_rgb is not None and base_rgb.shape == out_rgb.shape:
        diff = np.abs(out_rgb.astype(np.int16) - base_rgb.astype(np.int16)).max(axis=-1)
        changed_px_pct = round(float(np.mean(diff > 0) * 100.0), 3)
        changed_gt2_px_pct = round(float(np.mean(diff > 2) * 100.0), 3)

    return {
        "input_regions": total_regions,
        "eligible_regions": eligible_regions,
        "reconstructed_objects": reconstructed,
        "recovered_floating": recovered_floating,
        "regions_absorbed_by_unifier": absorbed,
        "coverage_pct_all_regions": round(100.0 * (reconstructed + absorbed) / max(1, total_regions), 2),
        "coverage_pct_eligible_regions": round(100.0 * (reconstructed + absorbed) / max(1, eligible_regions), 2),
        "root_area_coverage_pct": round(100.0 * replaced_root_area / total_reg_area, 2),
        "eligible_root_area_coverage_pct": round(100.0 * replaced_root_area / eligible_area, 2),
        "changed_px_pct_gt0": changed_px_pct,
        "changed_px_pct_gt2": changed_gt2_px_pct,
        "fallback_count": fallback_cnt,
        "t08_multigrad_count": t08_cnt,
        "specialist_count": specialist_cnt,
        "specialist_share_pct": round(100.0 * specialist_cnt / total_chosen, 2),
        "m2plus_tier_count": m2plus_cnt,
        "m2plus_tier_share_pct": round(100.0 * m2plus_cnt / total_chosen, 2),
        "track_counts": track_counts,
        "tier_counts": tier_counts,
    }


def run_material_engine_v2(
    input_png: Path | str,
    base_svg: Path | str,
    output_svg: Path | str | None = None,
    bridge_cfg: BridgeConfig | None = None,
    parsed_doc: ParsedSvgDocument | None = None,
    orig_rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run MaterialEngine over a Neural V2 (or V31A) base SVG in either `stock` or `v2_safe` mode.

    Returns a dictionary containing `svg_text`, `elapsed_parse_s`, `elapsed_reconstruct_s`,
    `elapsed_total_s`, `stats`, `compliance`, `coverage`, and `bridge_notes`.
    """
    cfg = bridge_cfg or BridgeConfig()
    ver = EngineVersion(cfg.version)
    img_p = Path(input_png)
    svg_p = Path(base_svg)
    base_svg_text = svg_p.read_text(encoding="utf-8", errors="replace")

    if orig_rgb is None:
        orig_rgb = load_rgb_on_white(img_p)

    t_parse0 = time.perf_counter()
    if parsed_doc is None:
        doc = extract_region_graph_from_svg(svg_p, orig_rgb)
        parse_s = time.perf_counter() - t_parse0
    else:
        doc = parsed_doc
        parse_s = 0.0

    bridge_notes: dict[str, Any] = {"mode": cfg.mode, "version": ver.value}

    if cfg.mode == "stock":
        me_cfg = EngineConfig(
            version=ver,
            enabled_tracks=set(cfg.enabled_tracks),
            verify_exact_render=cfg.verify_exact_render,
        )
        run_doc = doc
    elif cfg.mode == "v2_safe":
        run_doc, flat_guarded, thin_guarded = _clone_doc_for_v2_safe(
            doc, orig_rgb, cfg.flat_guard_de_p90, cfg.min_region_min_dim_px
        )
        bridge_notes["flat_regions_guarded"] = flat_guarded
        bridge_notes["thin_strips_guarded"] = thin_guarded
        me_cfg = EngineConfig(
            version=ver,
            enabled_tracks=set(cfg.enabled_tracks),
            enable_field_unifier=not cfg.disable_mask_retrace_unifier,
            enable_scene_recovery=cfg.enable_scene_recovery,
            enable_rollback=True,
            max_heavy_regions=cfg.max_heavy_regions,
            max_m1_grad_regions=cfg.max_m1_grad_regions,
            verify_exact_render=cfg.verify_exact_render,
        )
    else:
        raise ValueError(f"Unsupported bridge mode: {cfg.mode!r} (expected 'stock' or 'v2_safe')")

    t_rec0 = time.perf_counter()
    res: ReconstructionResult = reconstruct_document(orig_rgb, run_doc, me_cfg)
    rec_s = time.perf_counter() - t_rec0

    svg_text = res.svg_text
    if cfg.mode == "v2_safe" and cfg.validate_floating_overlays:
        svg_text, f_kept, f_drop = _validate_and_prune_floating_overlays(
            svg_text, orig_rgb, doc.context.base_rendered_rgb, doc.width, doc.height, doc.background_hex
        )
        bridge_notes["floating_overlays_kept"] = f_kept
        bridge_notes["floating_overlays_dropped"] = f_drop
    if cfg.mode == "v2_safe" and cfg.preserve_antiseam_hairlines:
        hmap = _extract_antiseam_hairline_map(base_svg_text)
        svg_text, restored_cnt = _restore_antiseam_hairlines(svg_text, hmap)
        bridge_notes["antiseam_hairlines_restored"] = restored_cnt

    strict_comp = audit_svg_strict(svg_text)
    if not strict_comp["illustrator_compliant"] or not strict_comp["zero_embedded_raster"] or not strict_comp["clip_ok"]:
        raise ValueError(f"MaterialEngine V2 Bridge refused non-compliant SVG: {strict_comp}")

    if output_svg is not None:
        out_p = Path(output_svg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(svg_text, encoding="utf-8")

    # Compute pixel change telemetry against base SVG render
    out_rgb = render_svg_to_rgb(
        svg_text,
        scale=1.0,
        background=doc.background_hex or "#ffffff",
        target_size=(doc.width, doc.height),
    )
    coverage = compute_coverage_telemetry(
        doc=doc,
        orig_rgb=orig_rgb,
        out_svg_text=svg_text,
        stats=res.stats,
        base_rgb=doc.context.base_rendered_rgb,
        out_rgb=out_rgb,
    )

    return {
        "svg_text": svg_text,
        "out_rgb": out_rgb,
        "elapsed_parse_s": round(parse_s, 3),
        "elapsed_reconstruct_s": round(rec_s, 3),
        "elapsed_total_s": round(parse_s + rec_s, 3),
        "stats": res.stats,
        "compliance": strict_comp,
        "coverage": coverage,
        "bridge_notes": bridge_notes,
    }


# ---------------------------------------------------------------------------
# Unstarved Selective Track Helpers for V45 Surface & V48 Fusion Integration
# ---------------------------------------------------------------------------


def invoke_specialist_track(
    track_id: str,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: str = "M3",
    context: Any = None,
) -> tuple[float, MaterialCandidate | None]:
    """Score and reconstruct a single region with a named MaterialEngine track (bypasses engine.py caps)."""
    mod = TRACK_REGISTRY.get(track_id)
    if mod is None:
        raise KeyError(f"Unknown track_id: {track_id}")
    sc = float(mod.score_region(region, orig_rgb, context=context)) if hasattr(mod, "score_region") else 0.0
    if sc <= 0.0 or not hasattr(mod, "reconstruct"):
        return sc, None
    cand = mod.reconstruct(region, orig_rgb, version=EngineVersion(version), context=context)
    return sc, cand


def consolidate_highlights_unstarved(
    doc: ParsedSvgDocument,
    orig_rgb: np.ndarray,
    min_shard_area: int = 4,
    max_parent_candidates: int = 250,
) -> list[MaterialCandidate]:
    """Call Track 07 highlight consolidation WITHOUT engine.py's area>=60 & [:70] shard starvation bug."""
    if doc.context.global_light_dir is None:
        doc.context.global_light_dir = t07_lighting.estimate_scene_light_direction(doc.regions, orig_rgb)
    # Keep medium/large parents AND small highlight shards that sit adjacent to them
    by_id = {r.region_id: r for r in doc.regions}
    parents = sorted(
        [r for r in doc.regions if not r.is_stroke_or_text and r.area >= 80],
        key=lambda r: -r.area,
    )[:max_parent_candidates]
    selected_ids: set[str] = {r.region_id for r in parents}
    for p in parents:
        for nb_id in p.neighbors:
            nb = by_id.get(nb_id)
            if nb is not None and not nb.is_stroke_or_text and nb.area >= min_shard_area:
                selected_ids.add(nb_id)
    pool = [by_id[rid] for rid in selected_ids if rid in by_id]
    return list(t07_lighting.consolidate_highlight_fragments(pool, orig_rgb, context=doc.context) or [])


def recover_swallowed_cores_v2(
    doc: ParsedSvgDocument,
    orig_rgb: np.ndarray,
    version: str = "M3",
) -> list[MaterialCandidate]:
    """Recover a core obscured by the surrounding dark ring."""
    return list(
        t01_spheres.recover_swallowed_cores(
            doc.regions, orig_rgb, context=doc.context, version=EngineVersion(version)
        )
        or []
    )


def detect_vanished_translucent_v2(
    doc: ParsedSvgDocument,
    orig_rgb: np.ndarray,
) -> list[MaterialCandidate]:
    """Recover a faint translucent vesicle."""
    if doc.context.base_rendered_rgb is None:
        return []
    return list(
        t03_cells.detect_vanished_translucent_objects(
            orig_rgb, doc.context.base_rendered_rgb, doc.regions, context=doc.context
        )
        or []
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MaterialEngine Neural-V2 Bridge Adapter")
    ap.add_argument("--input", "-i", required=True, type=Path, help="Original raster PNG")
    ap.add_argument("--base-svg", "-b", required=True, type=Path, help="Neural V2 base SVG (e.g. V40.1)")
    ap.add_argument("--output", "-o", required=True, type=Path, help="Output pure SVG 1.1 path")
    ap.add_argument("--version", "-v", choices=["M1", "M2", "M3", "M4", "M5"], default="M5")
    ap.add_argument("--mode", choices=["stock", "v2_safe"], default="v2_safe")
    ap.add_argument("--flat-guard-de", type=float, default=3.0, help="OKLab ΔE p90 flat guard (v2_safe)")
    ap.add_argument("--max-heavy", type=int, default=48, help="Heavy specialist region cap (v2_safe)")
    ap.add_argument("--stats-json", type=Path, default=None, help="Optional JSON telemetry output")
    args = ap.parse_args(argv)

    bcfg = BridgeConfig(
        version=args.version,
        mode=args.mode,
        flat_guard_de_p90=args.flat_guard_de,
        max_heavy_regions=args.max_heavy,
    )
    res = run_material_engine_v2(args.input, args.base_svg, args.output, bridge_cfg=bcfg)
    payload = {
        "output": str(args.output),
        "version": args.version,
        "mode": args.mode,
        "elapsed_parse_s": res["elapsed_parse_s"],
        "elapsed_reconstruct_s": res["elapsed_reconstruct_s"],
        "elapsed_total_s": res["elapsed_total_s"],
        "compliance": res["compliance"],
        "coverage": res["coverage"],
        "bridge_notes": res["bridge_notes"],
    }
    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
