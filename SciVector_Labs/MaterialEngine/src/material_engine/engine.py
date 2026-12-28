"""MaterialEngine M1-M5 Orchestrator — Progressive 3D Material & Gradient Reconstruction.

Versions:
  M1 (Standard)       : Fast clean Illustrator-safe multi-stop OKLab linear/radial gradients & corner-safe backgrounds
  M2 (High Quality)   : Continuous field unification + intrinsic lighting/specular/shadow separation + translucency & facet guards
  M3 (3D Volumetric)  : Full physical 3D shaders (spheres, curved vessels/tubes, translucent cells, lipid bilayers, crystals/glass/metal, multi-gradient)
  M4 (Ultimate)       : M3 + Pure SVG 1.1 Gradient Mesh Approximation (zero bitmaps, zero blur)
  M5 (Smart Selector) : Per-object Pareto selector across Solid/M1..M4 guided by Track 10 banding & aesthetic QA + atomic rollback
"""
from __future__ import annotations

import importlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .color import adaptive_knot_offsets, fit_stops_lsq, oklab_delta_e, rgb_luma
from .field_unifier import UnifyConfig, unify_continuous_fields
from .geometry_frontend import (
    ParsedSvgDocument,
    extract_region_graph_from_svg,
    extract_region_graph_standalone,
)
from .raster import load_rgb_on_white, render_candidate_fast, render_svg_to_rgb
from .svg_io import (
    SvgDefsBuilder,
    audit_svg_illustrator_compliance,
    build_svg_document,
    render_candidate_xml,
)
from .types import (
    EngineVersion,
    GradientStop,
    LinearGradientSpec,
    MaterialCandidate,
    MaterialClass,
    MaterialRegion,
    QualityReport,
    RadialGradientSpec,
    SceneContext,
    SolidPaint,
    SvgPaint,
)

ALL_TRACK_IDS = (
    "t01_spheres",
    "t02_vessels",
    "t03_cells",
    "t04_membranes",
    "t05_crystals",
    "t06_backgrounds",
    "t07_lighting",
    "t08_multigrad",
    "t09_mesh_svg",
    "t10_banding_qa",
)


@dataclass
class EngineConfig:
    version: EngineVersion = EngineVersion.M5
    enabled_tracks: set[str] = field(default_factory=lambda: set(ALL_TRACK_IDS))
    enable_field_unifier: bool = True
    enable_scene_recovery: bool = True
    enable_rollback: bool = True
    standalone_edge_threshold: float = 16.0
    standalone_min_area: int = 16
    complexity_penalty_m5: float = 0.28
    min_region_area_for_shading: int = 24
    max_mesh_regions_m4: int = 6
    max_mesh_regions_m5: int = 5
    max_heavy_regions: int = 18
    max_m1_grad_regions: int = 240
    verify_exact_render: bool = True


@dataclass
class ReconstructionResult:
    svg_text: str
    version: EngineVersion
    elapsed_sec: float
    compliance: dict[str, Any]
    quality: QualityReport | None
    stats: dict[str, Any]


def _load_tracks(enabled: set[str]) -> dict[str, Any]:
    mods: dict[str, Any] = {}
    for tid in ALL_TRACK_IDS:
        if tid not in enabled:
            continue
        try:
            mods[tid] = importlib.import_module(f".tracks.{tid}", package=__package__)
        except Exception:
            pass
    return mods


def _sanitize_paint_stops(paint: SvgPaint | None, allow_metallic: bool = False) -> SvgPaint | None:
    """Eliminate suspicious interior dark-dip stops (shadow contamination) and clamp focals."""
    if paint is None or isinstance(paint, SolidPaint):
        return paint
    if isinstance(paint, RadialGradientSpec):
        paint = paint.clamped_focal(0.84)
    if allow_metallic or len(paint.stops) < 3:
        return paint
    stops = list(sorted((s.clamped() for s in paint.stops), key=lambda s: s.offset))
    # Iterative interior dark-dip smoothing (matches Track 10 dark-dip criterion!)
    for _ in range(2):
        changed = False
        for i in range(1, len(stops) - 1):
            a, b, c = stops[i - 1], stops[i], stops[i + 1]
            # Only sanitize opaque/matched-opacity stops
            if abs(a.opacity - b.opacity) > 0.25 or abs(c.opacity - b.opacity) > 0.25:
                continue
            span = max(c.offset - a.offset, 1e-6)
            frac = (b.offset - a.offset) / span
            interp = np.array(a.color, dtype=np.float64) * (1.0 - frac) + np.array(c.color, dtype=np.float64) * frac
            lum_a = float(rgb_luma(np.array(a.color)))
            lum_b = float(rgb_luma(np.array(b.color)))
            lum_c = float(rgb_luma(np.array(c.color)))
            lum_i = float(rgb_luma(interp))
            dip_vs_neighbors = min(lum_a, lum_c) - lum_b
            dip_vs_chord = lum_i - lum_b
            if dip_vs_neighbors > 7.5 and dip_vs_chord > 10.0:
                fixed = tuple(int(min(255, max(0, round(v)))) for v in (0.85 * interp + 0.15 * np.array(b.color)))
                stops[i] = GradientStop(offset=b.offset, color=fixed, opacity=b.opacity)
                changed = True
        if not changed:
            break
    if isinstance(paint, LinearGradientSpec):
        return LinearGradientSpec(
            id=paint.id,
            x1=paint.x1,
            y1=paint.y1,
            x2=paint.x2,
            y2=paint.y2,
            stops=tuple(stops),
            gradient_transform=paint.gradient_transform,
            spread_method=paint.spread_method,
        )
    return RadialGradientSpec(
        id=paint.id,
        cx=paint.cx,
        cy=paint.cy,
        r=paint.r,
        fx=paint.fx,
        fy=paint.fy,
        stops=tuple(stops),
        gradient_transform=paint.gradient_transform,
        spread_method=paint.spread_method,
    ).clamped_focal(0.84)


def _sanitize_candidate(cand: MaterialCandidate) -> MaterialCandidate:
    """Enforce zero dark-dip stops and focal safety on a candidate."""
    is_metal = (
        cand.material_class == MaterialClass.CRYSTAL_GLASS_METAL
        and cand.diagnostics.get("optical_class") == "metal"
    )
    cand.base_fill = _sanitize_paint_stops(cand.base_fill, allow_metallic=is_metal)
    for ov in cand.overlays:
        ov.fill = _sanitize_paint_stops(ov.fill, allow_metallic=is_metal)
        ov.stroke = _sanitize_paint_stops(ov.stroke, allow_metallic=is_metal)
    for ex in cand.extra_unclipped:
        ex.fill = _sanitize_paint_stops(ex.fill, allow_metallic=is_metal)
        ex.stroke = _sanitize_paint_stops(ex.stroke, allow_metallic=is_metal)
    return cand


def _fit_fallback_solid_or_linear(region: MaterialRegion, orig_rgb: np.ndarray) -> MaterialCandidate:
    """Zero-dependency fast M1 fallback when track modules are disabled in ablations."""
    x0, y0, x1, y1 = region.bbox
    patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    pm = region.pure_mask if np.any(region.pure_mask) else region.mask
    px = patch[pm]
    if px.size == 0:
        return MaterialCandidate(
            track_id="fallback_solid",
            material_class=MaterialClass.SOLID,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=SolidPaint((200, 200, 200)),
            complexity_cost=0.2,
        )
    med = np.median(px, axis=0)
    de_spread = float(np.percentile(oklab_delta_e(px, med[None, :]), 90))
    if de_spread < 2.2 or region.area < 28:
        col = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
        return MaterialCandidate(
            track_id="fallback_solid",
            material_class=MaterialClass.SOLID,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=SolidPaint(col),
            complexity_cost=0.2,
        )
    ys, xs = np.nonzero(pm)
    gx = xs.astype(np.float64) + x0 + 0.5
    gy = ys.astype(np.float64) + y0 + 0.5
    lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
    A = np.column_stack([gx - gx.mean(), gy - gy.mean(), np.ones_like(gx)])
    coef, _, _, _ = np.linalg.lstsq(A, lum, rcond=None)
    vx, vy = float(coef[0]), float(coef[1])
    vn = float(np.hypot(vx, vy))
    vx, vy = (1.0, 0.0) if vn < 1e-6 else (vx / vn, vy / vn)
    proj = (gx - gx.mean()) * vx + (gy - gy.mean()) * vy
    p_lo, p_hi = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
    if p_hi - p_lo < 1.0:
        p_lo, p_hi = float(proj.min()), float(proj.max()) + 1.0
    t_vals = np.clip((proj - p_lo) / max(p_hi - p_lo, 1e-4), 0.0, 1.0)
    knots = adaptive_knot_offsets(t_vals, px, n_stops=5)
    stops = fit_stops_lsq(t_vals, px, knots)
    mx, my = float(gx.mean()), float(gy.mean())
    paint = LinearGradientSpec(
        id=f"fb_{region.region_id}",
        x1=mx + p_lo * vx,
        y1=my + p_lo * vy,
        x2=mx + p_hi * vx,
        y2=my + p_hi * vy,
        stops=stops,
    )
    return _sanitize_candidate(
        MaterialCandidate(
            track_id="fallback_linear",
            material_class=MaterialClass.LINEAR_GRADIENT,
            min_version=EngineVersion.M1,
            region_id=region.region_id,
            clip_path_d=region.path_d,
            fill_rule=region.fill_rule,
            base_fill=paint,
            complexity_cost=1.0,
        )
    )


def _eval_candidate_objective(
    cand: MaterialCandidate,
    region: MaterialRegion,
    orig_patch: np.ndarray,
    bg_patch: np.ndarray,
    qa_mod: Any | None,
    complexity_weight: float,
) -> tuple[float, float, float, list[str]]:
    """Evaluate candidate via fast analytical renderer + Track 10 defect & stop-audit gates.

    Returns (loss_lower_is_better, mae, oklab_de, vetoes).
    """
    cand = _sanitize_candidate(cand)
    ren = render_candidate_fast(cand, region.bbox, region.mask, bg_rgb=bg_patch)
    pm = region.pure_mask if np.any(region.pure_mask) else region.mask
    mae_pure = float(np.mean(np.abs(orig_patch[pm] - ren[pm])))
    mae_full = float(np.mean(np.abs(orig_patch[region.mask] - ren[region.mask])))
    mae = 0.65 * mae_pure + 0.35 * mae_full
    de = float(np.mean(oklab_delta_e(orig_patch[pm], ren[pm])))
    cand.predicted_mae = round(mae_full, 4)
    cand.predicted_oklab_de = round(de, 4)
    vetoes: list[str] = []
    hard_cut_s = 0.0

    if qa_mod is not None:
        try:
            # Strict paint/stop compliance audit (catches CAND_DARK_DIP_STOP & unsafe focals!)
            if hasattr(qa_mod, "audit_candidate_paints"):
                p_aud = qa_mod.audit_candidate_paints(cand)
                if isinstance(p_aud, dict):
                    p_vetoes = p_aud.get("vetoes", [])
                    if p_aud.get("dark_dip_stop_count", 0) > 0:
                        vetoes.append("CAND_DARK_DIP_STOP")
                    if p_aud.get("unsafe_focal_count", 0) > 0 or p_aud.get("unsafe_focal_85_count", 0) > 0:
                        vetoes.append("CAND_UNSAFE_FOCAL_RADIUS")
                    vetoes.extend(v for v in p_vetoes if v not in vetoes)
            if hasattr(qa_mod, "evaluate_candidate_pareto"):
                pareto_score, rep = qa_mod.evaluate_candidate_pareto(orig_patch, ren, region.mask, pm, cand)
                cand.banding_score = round(float(rep.banding_index), 4)
                hard_cut_s = float(rep.hard_cut_score)
                vetoes.extend(v for v in rep.vetoes if v not in vetoes)
                # Blend Track 10's Pareto score (higher is better -> convert to loss) with full-mask edge fidelity
                defect_pen = (
                    2.6 * float(rep.banding_index)
                    + 2.8 * hard_cut_s
                    + 1.6 * float(rep.highlight_fragment_score)
                    + 2.4 * float(rep.whitewash_score)
                    + 2.4 * float(rep.shadow_contamination_score)
                    + max(0.0, 0.72 - float(rep.shading_coherence)) * 2.5
                    + (8.0 * len(vetoes))
                )
                loss = mae + 0.50 * de + defect_pen + complexity_weight * float(cand.complexity_cost) - 0.015 * float(pareto_score)
                return loss, mae_full, de, vetoes, hard_cut_s
            if hasattr(qa_mod, "detect_region_defects"):
                rep = qa_mod.detect_region_defects(orig_patch, ren, region.mask, pm)
                cand.banding_score = round(float(rep.banding_index), 4)
                hard_cut_s = float(rep.hard_cut_score)
                vetoes.extend(v for v in rep.vetoes if v not in vetoes)
                defect_pen = (
                    2.6 * float(rep.banding_index)
                    + 2.8 * hard_cut_s
                    + 1.6 * float(rep.highlight_fragment_score)
                    + 2.4 * float(rep.whitewash_score)
                    + 2.4 * float(rep.shadow_contamination_score)
                    + max(0.0, 0.72 - float(rep.shading_coherence)) * 2.5
                    + (8.0 * len(vetoes))
                )
                loss = mae + 0.50 * de + defect_pen + complexity_weight * float(cand.complexity_cost)
                return loss, mae_full, de, vetoes, hard_cut_s
        except Exception:
            pass

    loss = mae + 0.50 * de + (8.0 * len(vetoes)) + complexity_weight * float(cand.complexity_cost)
    return loss, mae_full, de, vetoes, hard_cut_s


def _eval_base_loss(
    region: MaterialRegion,
    orig_patch: np.ndarray,
    base_patch: np.ndarray,
    qa_mod: Any | None,
) -> tuple[float, float, float, float, float, float]:
    """Return (loss, mae_full, mae_pure, oklab_de, max_defect_signal, hard_cut_score)."""
    pm = region.pure_mask if np.any(region.pure_mask) else region.mask
    mae_pure = float(np.mean(np.abs(orig_patch[pm] - base_patch[pm])))
    mae_full = float(np.mean(np.abs(orig_patch[region.mask] - base_patch[region.mask])))
    mae = 0.65 * mae_pure + 0.35 * mae_full
    de = float(np.mean(oklab_delta_e(orig_patch[pm], base_patch[pm])))
    if qa_mod is not None and hasattr(qa_mod, "detect_region_defects"):
        try:
            rep = qa_mod.detect_region_defects(orig_patch, base_patch, region.mask, pm)
            hc = float(rep.hard_cut_score)
            defect_pen = (
                2.6 * float(rep.banding_index)
                + 2.8 * hc
                + 1.6 * float(rep.highlight_fragment_score)
                + 2.4 * float(rep.whitewash_score)
                + 2.4 * float(rep.shadow_contamination_score)
                + max(0.0, 0.72 - float(rep.shading_coherence)) * 2.5
                + (8.0 * len(rep.vetoes))
            )
            max_def = max(
                float(rep.banding_index),
                hc,
                float(rep.highlight_fragment_score),
                float(rep.whitewash_score),
                float(rep.shadow_contamination_score),
            )
            return mae + 0.50 * de + defect_pen, mae_full, mae_pure, de, max_def, hc
        except Exception:
            pass
    return mae + 0.50 * de, mae_full, mae_pure, de, 0.0, 0.0


def _call_track_reconstruct(
    mod: Any,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    version: EngineVersion,
    ctx: SceneContext,
) -> MaterialCandidate | None:
    if mod is None or not hasattr(mod, "reconstruct"):
        return None
    try:
        return mod.reconstruct(region, orig_rgb, version=version, context=ctx)
    except TypeError:
        try:
            return mod.reconstruct(region, orig_rgb, version, ctx)
        except Exception:
            return None
    except Exception:
        return None


def _call_track_score(
    mod: Any,
    region: MaterialRegion,
    orig_rgb: np.ndarray,
    ctx: SceneContext,
) -> float:
    if mod is None or not hasattr(mod, "score_region"):
        return 0.0
    try:
        return float(mod.score_region(region, orig_rgb, context=ctx))
    except TypeError:
        try:
            return float(mod.score_region(region, orig_rgb, ctx))
        except Exception:
            return 0.0
    except Exception:
        return 0.0


def _validate_scene_candidate(
    sc: MaterialCandidate,
    reg_by_id: dict[str, MaterialRegion],
    orig_rgb: np.ndarray,
    ctx: SceneContext,
    qa_mod: Any | None,
    enable_rollback: bool,
) -> bool:
    """Gate scene-level candidates via exact fast-render vs base SVG & zero-veto compliance."""
    sc = _sanitize_candidate(sc)
    rep_ids = sc.replaces_region_ids or [sc.region_id]
    members = [reg_by_id[rid] for rid in rep_ids if rid in reg_by_id]
    if not members:
        return True  # e.g. newly recovered vanished translucent vesicle not tied to a base region

    # Reject any candidate with hard stop-dip or focal violations
    if qa_mod is not None and hasattr(qa_mod, "audit_candidate_paints"):
        try:
            pa = qa_mod.audit_candidate_paints(sc)
            if (
                pa.get("dark_dip_stop_count", 0) > 0
                or pa.get("unsafe_focal_count", 0) > 0
                or pa.get("unsafe_focal_85_count", 0) > 0
            ):
                return False
        except Exception:
            pass

    if not enable_rollback or ctx.base_rendered_rgb is None:
        return True

    # Build union bbox & mask across replaced member regions
    x0 = min(m.bbox[0] for m in members)
    y0 = min(m.bbox[1] for m in members)
    x1 = max(m.bbox[2] for m in members)
    y1 = max(m.bbox[3] for m in members)
    bh, bw = y1 - y0, x1 - x0
    u_mask = np.zeros((bh, bw), dtype=bool)
    u_pure = np.zeros((bh, bw), dtype=bool)
    for m in members:
        mx0, my0, mx1, my1 = m.bbox
        u_mask[my0 - y0 : my1 - y0, mx0 - x0 : mx1 - x0] |= m.mask
        u_pure[my0 - y0 : my1 - y0, mx0 - x0 : mx1 - x0] |= m.pure_mask
    if not np.any(u_pure):
        u_pure = u_mask

    orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
    base_patch = ctx.base_rendered_rgb[y0:y1, x0:x1].astype(np.float64)
    ren_patch = render_candidate_fast(sc, (x0, y0, x1, y1), u_mask, bg_rgb=base_patch)
    cand_mae = float(np.mean(np.abs(orig_patch[u_pure] - ren_patch[u_pure])))
    base_mae = float(np.mean(np.abs(orig_patch[u_pure] - base_patch[u_pure])))
    cand_de = float(np.mean(oklab_delta_e(orig_patch[u_pure], ren_patch[u_pure])))
    base_de = float(np.mean(oklab_delta_e(orig_patch[u_pure], base_patch[u_pure])))

    # Allow scene merge ONLY when it delivers a real multi-pixel win with zero Z-flip/seam regression!
    is_multi = len(members) > 1
    if is_multi:
        z_span = max(m.z_index for m in members) - min(m.z_index for m in members)
        if z_span > 10:
            return False
        return cand_mae <= base_mae - 0.65 and cand_de <= base_de - 0.18
    return cand_mae <= base_mae - 0.35 and cand_de <= base_de - 0.10


def reconstruct_document(
    orig_rgb: np.ndarray,
    doc: ParsedSvgDocument,
    config: EngineConfig | None = None,
) -> ReconstructionResult:
    """Run MaterialEngine M1..M5 on a parsed RegionGraph document."""
    t0 = time.perf_counter()
    cfg = config or EngineConfig()
    ver = cfg.version
    tracks = _load_tracks(cfg.enabled_tracks)
    qa_mod = tracks.get("t10_banding_qa")
    ctx = doc.context

    # Step 1: Reset & estimate global scene illumination direction cleanly (no cross-run state leakage!)
    ctx.global_light_dir = None
    if ver != EngineVersion.M1 and "t07_lighting" in tracks:
        t07 = tracks["t07_lighting"]
        if hasattr(t07, "estimate_scene_light_direction"):
            try:
                ctx.global_light_dir = t07.estimate_scene_light_direction(doc.regions, orig_rgb)
            except Exception:
                ctx.global_light_dir = None

    # Step 2: Cross-region continuous color-field unification (M2+, eliminates zebra banding & hard cuts)
    unify_stats = {"clusters_merged": 0, "regions_absorbed": 0, "blocked_circular": 0, "blocked_edge": 0}
    working_regions = list(doc.regions)
    if ver != EngineVersion.M1 and cfg.enable_field_unifier:
        working_regions, unify_stats = unify_continuous_fields(working_regions, orig_rgb, ctx, UnifyConfig())

    orig_reg_by_id = {r.region_id: r for r in doc.regions}
    work_reg_by_id = {r.region_id: r for r in working_regions}
    for r in working_regions:
        for sid in r.source_region_ids:
            work_reg_by_id.setdefault(sid, r)

    # Step 3: Scene-level cross-region object recovery & harmonization (M2+)
    chosen_by_root: dict[str, MaterialCandidate] = {}
    suppressed_ids: set[str] = set()
    claimed_source_ids: set[str] = set()
    extra_floating_overlays: list[MaterialCandidate] = []
    track_counts: dict[str, int] = {}
    tier_counts: dict[str, int] = {"Solid": 0, "M1": 0, "M2": 0, "M3": 0, "M4": 0, "Rollback": 0}

    if ver != EngineVersion.M1 and cfg.enable_scene_recovery:
        # 3a. Recover radial cores obscured by dark rings.
        # IMPORTANT: Replace in-place at the collapsed region's exact z_index so text above stays crisp!
        if "t01_spheres" in tracks and hasattr(tracks["t01_spheres"], "recover_swallowed_cores"):
            try:
                core_ver = EngineVersion.M2 if ver == EngineVersion.M2 else EngineVersion.M3
                for c in tracks["t01_spheres"].recover_swallowed_cores(
                    doc.regions, orig_rgb, context=ctx, version=core_ver
                ):
                    if c is None:
                        continue
                    c = _sanitize_candidate(c)
                    rep_ids = c.replaces_region_ids or ([c.region_id] if c.region_id in orig_reg_by_id else [])
                    if rep_ids and rep_ids[0] in orig_reg_by_id:
                        root_id = rep_ids[0]
                        chosen_by_root[root_id] = c
                        claimed_source_ids.update(rep_ids)
                        for sid in rep_ids[1:]:
                            suppressed_ids.add(sid)
                        track_counts[c.track_id] = track_counts.get(c.track_id, 0) + 1
                        tier_counts[c.min_version.value] = tier_counts.get(c.min_version.value, 0) + 1
                    else:
                        extra_floating_overlays.append(c)
            except Exception:
                pass

        # 3b. Recover faint translucent vesicles.
        if (
            "t03_cells" in tracks
            and ctx.base_rendered_rgb is not None
            and hasattr(tracks["t03_cells"], "detect_vanished_translucent_objects")
        ):
            try:
                for c in tracks["t03_cells"].detect_vanished_translucent_objects(
                    orig_rgb, ctx.base_rendered_rgb, working_regions, context=ctx
                ):
                    if c is not None:
                        extra_floating_overlays.append(_sanitize_candidate(c))
            except Exception:
                pass

        # 3c. Multi-region curved tubes / lipid bilayers / background stripes / highlight fragments (M3+)
        if ver in (EngineVersion.M3, EngineVersion.M4, EngineVersion.M5) and ctx.base_rendered_rgb is not None:
            non_text_regs = [r for r in working_regions if not r.is_stroke_or_text and r.area >= 60]
            tube_regs = sorted([r for r in non_text_regs if r.area >= 120], key=lambda r: -r.area)[:40]
            scene_hooks = [
                ("t02_vessels", "reconstruct_scene_objects", tube_regs),
                ("t06_backgrounds", "reconstruct_scene_objects", non_text_regs[:80]),
                ("t07_lighting", "consolidate_highlight_fragments", sorted(non_text_regs, key=lambda r: -r.area)[:70]),
                ("t04_membranes", "reconstruct_scene_objects", sorted(non_text_regs, key=lambda r: -r.area)[:80]),
            ]
            for tid, fn_name, sub_regs in scene_hooks:
                mod = tracks.get(tid)
                if mod is None or not hasattr(mod, fn_name) or not sub_regs:
                    continue
                try:
                    fn = getattr(mod, fn_name)
                    try:
                        res_list = fn(sub_regs, orig_rgb, version=ver, context=ctx)
                    except TypeError:
                        res_list = fn(sub_regs, orig_rgb, context=ctx)
                    for c in res_list or []:
                        if c is None:
                            continue
                        rep_ids = list(c.replaces_region_ids or [c.region_id])
                        # Expand any unified cluster IDs back to original source region IDs
                        flat_src: list[str] = []
                        for rid in rep_ids:
                            wr = work_reg_by_id.get(rid)
                            if wr is not None and wr.source_region_ids:
                                flat_src.extend(wr.source_region_ids)
                            else:
                                flat_src.append(rid)
                        flat_src = list(dict.fromkeys(flat_src))
                        if set(flat_src) & claimed_source_ids:
                            continue
                        if not _validate_scene_candidate(c, orig_reg_by_id, orig_rgb, ctx, qa_mod, cfg.enable_rollback):
                            continue
                        c.replaces_region_ids = flat_src
                        root_id = flat_src[0]
                        chosen_by_root[root_id] = c
                        claimed_source_ids.update(flat_src)
                        for sid in flat_src[1:]:
                            suppressed_ids.add(sid)
                        track_counts[c.track_id] = track_counts.get(c.track_id, 0) + 1
                        tier_counts[c.min_version.value] = tier_counts.get(c.min_version.value, 0) + 1
                except Exception:
                    pass

    # Step 4: Fast Impact-Prioritized Per-Region / Per-Cluster Material Synthesis
    mesh_budget = cfg.max_mesh_regions_m4 if ver == EngineVersion.M4 else cfg.max_mesh_regions_m5
    mesh_used = 0
    heavy_used = 0
    m1_grad_used = 0

    # Pre-score priority = area * (base_error + defect_signal) so biggest material flaws get full optimization first!
    work_queue: list[tuple[float, MaterialRegion, float, float, float, float, float]] = []
    for reg in working_regions:
        src_ids = reg.source_region_ids or [reg.region_id]
        if any(sid in claimed_source_ids for sid in src_ids):
            continue
        if reg.is_stroke_or_text or reg.area < cfg.min_region_area_for_shading:
            continue
        x0, y0, x1, y1 = reg.bbox
        orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
        pm = reg.pure_mask if np.any(reg.pure_mask) else reg.mask
        px = orig_patch[pm]
        if px.size == 0:
            continue
        med = np.median(px, axis=0)
        de_p90 = float(np.percentile(oklab_delta_e(px, med[None, :]), 90))
        is_unified = len(src_ids) > 1

        if ctx.base_rendered_rgb is not None:
            base_patch = ctx.base_rendered_rgb[y0:y1, x0:x1].astype(np.float64)
            base_loss, b_mae, b_mae_pure, b_de, b_def, b_hc = _eval_base_loss(reg, orig_patch, base_patch, qa_mod)
            # Fast pre-screen on pure interior error (keeps speed fast while rollback still protects full-mask edges!)
            if (
                not is_unified
                and b_mae_pure < 1.55
                and b_de < 0.65
                and b_def < 0.10
                and not (reg.area >= 4000 and de_p90 >= 1.2)
            ):
                tier_counts["Rollback"] += 1
                continue
            priority = (b_mae_pure + 4.0 * b_def + (3.0 if is_unified else 0.0)) * (reg.area ** 0.45)
            work_queue.append((priority, reg, base_loss, b_mae, de_p90, b_def, b_hc))
        else:
            priority = (de_p90 + 1.0) * (reg.area ** 0.45)
            work_queue.append((priority, reg, 999.0, 999.0, de_p90, 0.0, 1.0))

    work_queue.sort(key=lambda item: -item[0])

    for _prio, reg, base_loss, b_mae, de_p90, _b_def, b_hc in work_queue:
        src_ids = reg.source_region_ids or [reg.region_id]
        is_unified = len(src_ids) > 1
        x0, y0, x1, y1 = reg.bbox
        orig_patch = orig_rgb[y0:y1, x0:x1].astype(np.float64)
        base_patch = (
            ctx.base_rendered_rgb[y0:y1, x0:x1].astype(np.float64)
            if ctx.base_rendered_rgb is not None
            else np.full_like(orig_patch, ctx.canvas_bg_rgb, dtype=np.float64)
        )

        candidates: list[MaterialCandidate] = [_fit_fallback_solid_or_linear(reg, orig_rgb)]
        allow_heavy = heavy_used < cfg.max_heavy_regions

        # Progressive Superset Invariant: M1..M5 ALL include fast M1 linear/radial/background base candidates
        # so higher versions NEVER regress on medium/small regions beyond the heavy specialist cap!
        if "t06_backgrounds" in tracks and reg.area >= 1200 and _call_track_score(tracks["t06_backgrounds"], reg, orig_rgb, ctx) >= 0.45:
            bg_v = EngineVersion.M1 if ver == EngineVersion.M1 else (EngineVersion.M2 if ver == EngineVersion.M2 else EngineVersion.M3)
            c = _call_track_reconstruct(tracks["t06_backgrounds"], reg, orig_rgb, bg_v, ctx)
            if c:
                candidates.append(c)
        if "t01_spheres" in tracks and reg.area >= 100 and _call_track_score(tracks["t01_spheres"], reg, orig_rgb, ctx) >= 0.52:
            sp_v = EngineVersion.M1 if ver == EngineVersion.M1 or not allow_heavy else (EngineVersion.M2 if ver == EngineVersion.M2 else EngineVersion.M3)
            c = _call_track_reconstruct(tracks["t01_spheres"], reg, orig_rgb, sp_v, ctx)
            if c:
                candidates.append(c)
        if m1_grad_used < cfg.max_m1_grad_regions and "t08_multigrad" in tracks and (b_mae > 1.8 or reg.area >= 220 or is_unified):
            c = _call_track_reconstruct(tracks["t08_multigrad"], reg, orig_rgb, EngineVersion.M1, ctx)
            if c:
                candidates.append(c)
                m1_grad_used += 1

        if ver != EngineVersion.M1 and allow_heavy:
            domain_tracks = [
                ("t02_vessels", 0.46),
                ("t03_cells", 0.44),
                ("t04_membranes", 0.50),
                ("t05_crystals", 0.45),
                ("t07_lighting", 0.48),
            ]
            call_ver = EngineVersion.M2 if ver == EngineVersion.M2 else (
                EngineVersion.M3 if ver == EngineVersion.M3 else EngineVersion.M4
            )
            scored: list[tuple[float, str]] = []
            for tid, thresh in domain_tracks:
                if tid not in tracks:
                    continue
                if ver == EngineVersion.M2 and tid in ("t02_vessels", "t04_membranes"):
                    continue
                sc = _call_track_score(tracks[tid], reg, orig_rgb, ctx)
                if sc >= thresh:
                    scored.append((sc, tid))
            scored.sort(key=lambda t: -t[0])

            ran_spec = False
            for _sc, tid in scored[:2]:
                if reg.area < 160 and tid in ("t02_vessels", "t04_membranes", "t07_lighting"):
                    continue
                target_v = EngineVersion.M3 if ver == EngineVersion.M5 else call_ver
                c = _call_track_reconstruct(tracks[tid], reg, orig_rgb, target_v, ctx)
                if c:
                    candidates.append(c)
                    ran_spec = True

            # Multi-gradient joint fitting for high-residual or unified shaded regions
            if "t08_multigrad" in tracks and reg.area >= 200 and (b_mae > 2.8 or is_unified or de_p90 >= 8.0):
                mg_sc = _call_track_score(tracks["t08_multigrad"], reg, orig_rgb, ctx)
                if mg_sc >= 0.42 or is_unified:
                    mg_ver = EngineVersion.M2 if ver == EngineVersion.M2 else (
                        EngineVersion.M4 if ver == EngineVersion.M4 else EngineVersion.M3
                    )
                    c_mg = _call_track_reconstruct(tracks["t08_multigrad"], reg, orig_rgb, mg_ver, ctx)
                    if c_mg:
                        candidates.append(c_mg)
                        ran_spec = True

            # Pure SVG 1.1 Gradient Mesh Approximation (M4 & M5 for complex non-separable 2D smooth regions)
            if (
                ver in (EngineVersion.M4, EngineVersion.M5)
                and "t09_mesh_svg" in tracks
                and mesh_used < mesh_budget
                and reg.area >= 600
                and b_mae > 2.5
            ):
                mesh_sc = _call_track_score(tracks["t09_mesh_svg"], reg, orig_rgb, ctx)
                if mesh_sc >= (0.40 if ver == EngineVersion.M4 else 0.50):
                    c_mesh = _call_track_reconstruct(tracks["t09_mesh_svg"], reg, orig_rgb, EngineVersion.M4, ctx)
                    if c_mesh:
                        candidates.append(c_mesh)
                        ran_spec = True

            if ran_spec:
                heavy_used += 1

        c_weight = cfg.complexity_penalty_m5 if ver == EngineVersion.M5 else (
            0.08 if ver == EngineVersion.M4 else (0.14 if ver == EngineVersion.M3 else 0.16)
        )
        best_cand: MaterialCandidate | None = None
        best_loss = float("inf")
        best_mae = float("inf")
        best_vetoes: list[str] = []
        best_hc = 1.0

        for cand in candidates:
            loss, mae, _de, vetoes, cand_hc = _eval_candidate_objective(cand, reg, orig_patch, base_patch, qa_mod, c_weight)
            # Hard-reject candidates introducing stop dark-dips or unsafe focal points!
            if "CAND_DARK_DIP_STOP" in vetoes or "CAND_UNSAFE_FOCAL_RADIUS" in vetoes:
                continue
            if cand.overlays and cand.min_version in (EngineVersion.M3, EngineVersion.M4):
                loss += 0.18
            if loss < best_loss:
                best_loss = loss
                best_mae = mae
                best_cand = cand
                best_vetoes = vetoes
                best_hc = cand_hc

        if best_cand is None:
            tier_counts["Rollback"] += 1
            continue

        # Atomic rollback check against base SVG render (protects full-mask edges & prevents hard-cut regressions!)
        if cfg.enable_rollback and ctx.base_rendered_rgb is not None:
            if best_vetoes and b_mae < 4.0:
                tier_counts["Rollback"] += 1
                continue
            # Prevent introducing new hard cuts along boundaries where base was smooth!
            if best_hc > b_hc + 0.025 and best_mae > b_mae - 1.0:
                tier_counts["Rollback"] += 1
                continue
            loss_margin = -0.15 if is_unified else 0.20
            mae_margin = 0.05 if is_unified else 0.18
            if best_loss > base_loss - loss_margin or best_mae > b_mae - mae_margin:
                tier_counts["Rollback"] += 1
                continue

        if best_cand.material_class == MaterialClass.GRADIENT_MESH_SVG:
            mesh_used += 1

        root_id = src_ids[0]
        best_cand.replaces_region_ids = list(src_ids)
        chosen_by_root[root_id] = best_cand
        for sid in src_ids[1:]:
            suppressed_ids.add(sid)
        track_counts[best_cand.track_id] = track_counts.get(best_cand.track_id, 0) + 1
        if best_cand.material_class == MaterialClass.SOLID:
            tier_counts["Solid"] += 1
        else:
            tier_counts[best_cand.min_version.value] = tier_counts.get(best_cand.min_version.value, 0) + 1

    # Step 5: Emit final pure SVG 1.1 document preserving exact Z-order + pruned clean <defs>
    defs = SvgDefsBuilder()
    body_frags: list[str] = []
    floating_inserted = False

    for kind, payload in doc.z_items:
        if kind == "passthrough":
            if not floating_inserted and extra_floating_overlays and 'id="Stroke_' in payload:
                body_frags.append('<g id="ME_Recovered_Materials">')
                for fc in extra_floating_overlays:
                    body_frags.append(render_candidate_xml(fc, defs))
                    track_counts[fc.track_id] = track_counts.get(fc.track_id, 0) + 1
                body_frags.append("</g>")
                floating_inserted = True
            body_frags.append(payload)
        else:
            rid = payload
            if rid in suppressed_ids:
                continue
            if rid in chosen_by_root:
                body_frags.append(render_candidate_xml(chosen_by_root[rid], defs))
            else:
                orig_r = orig_reg_by_id.get(rid)
                if orig_r is not None and orig_r.original_elem_xml:
                    body_frags.append(orig_r.original_elem_xml)

    if not floating_inserted and extra_floating_overlays:
        body_frags.append('<g id="ME_Recovered_Materials">')
        for fc in extra_floating_overlays:
            body_frags.append(render_candidate_xml(fc, defs))
            track_counts[fc.track_id] = track_counts.get(fc.track_id, 0) + 1
        body_frags.append("</g>")

    svg_text = build_svg_document(
        width=doc.width,
        height=doc.height,
        body_fragments=body_frags,
        defs=defs,
        background_hex=doc.background_hex,
        extra_defs_xml=doc.defs_xml,
    )
    compliance = audit_svg_illustrator_compliance(svg_text)

    quality: QualityReport | None = None
    if cfg.verify_exact_render:
        if qa_mod is None or not hasattr(qa_mod, "evaluate_reconstruction"):
            raise RuntimeError("verify_exact_render=True requires Track 10 (t10_banding_qa) to be enabled")
        ren = render_svg_to_rgb(
            svg_text,
            scale=1.0,
            background=doc.background_hex or "#ffffff",
            target_size=(doc.width, doc.height),
        )
        quality = qa_mod.evaluate_reconstruction(orig_rgb, ren, svg_text, regions=doc.regions)

    elapsed = round(time.perf_counter() - t0, 3)
    stats = {
        "version": ver.value,
        "elapsed_sec": elapsed,
        "input_regions": len(doc.regions),
        "unified_regions": len(working_regions),
        "unify_stats": unify_stats,
        "reconstructed_objects": len(chosen_by_root),
        "recovered_floating": len(extra_floating_overlays),
        "mesh_used": mesh_used,
        "track_counts": dict(sorted(track_counts.items())),
        "tier_counts": tier_counts,
        "global_light_dir": ctx.global_light_dir,
        "svg_bytes": compliance["svg_bytes"],
        "gradient_count": compliance["gradient_count"],
        "shape_count": compliance["shape_count"],
        "illustrator_compliant": compliance["compliant"],
    }
    return ReconstructionResult(
        svg_text=svg_text,
        version=ver,
        elapsed_sec=elapsed,
        compliance=compliance,
        quality=quality,
        stats=stats,
    )


def reconstruct_image(
    input_png: Path | str,
    output_svg: Path | str,
    version: EngineVersion = EngineVersion.M5,
    base_svg: Path | str | None = None,
    config: EngineConfig | None = None,
    stats_out: Path | str | None = None,
) -> ReconstructionResult:
    """High-level entry point: reconstruct PNG (standalone or over base SVG) -> SVG file."""
    orig_rgb = load_rgb_on_white(input_png)
    cfg = config or EngineConfig(version=version)
    cfg.version = version

    if base_svg is not None:
        doc = extract_region_graph_from_svg(base_svg, orig_rgb)
    else:
        doc = extract_region_graph_standalone(
            orig_rgb,
            edge_threshold=cfg.standalone_edge_threshold,
            min_area=cfg.standalone_min_area,
        )

    res = reconstruct_document(orig_rgb, doc, cfg)
    if not res.compliance["compliant"]:
        raise ValueError(f"Refusing to emit non-compliant SVG: {res.compliance['issues']}")
    out_p = Path(output_svg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(res.svg_text, encoding="utf-8")

    if stats_out is not None:
        payload = {"stats": res.stats, "compliance": res.compliance}
        if res.quality is not None:
            payload["quality"] = {k: v for k, v in res.quality.__dict__.items() if k != "details"}
        Path(stats_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
