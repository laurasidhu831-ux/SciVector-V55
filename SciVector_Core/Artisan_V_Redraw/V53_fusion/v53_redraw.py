#!/usr/bin/env python3
"""Internal fusion routines. This distribution supports the V53D route used by V55."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Canonical Read-Only Upstream Module Imports (ZERO edits outside V53_fusion!)
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
A4_ROOT = CORE_ROOT / "Artisan_IV_Neural"
LAB_ROOT = CORE_ROOT.parent / "SciVector_Labs" / "Neural_Redraw_Lab"

for _p in (
    str(THIS_DIR),
    str(A5_ROOT / "01_interface"),
    str(A5_ROOT / "V49_object_redraw"),
    str(A5_ROOT / "V50_continuous_shading"),
    str(A5_ROOT / "V51_handdrawn_curves"),
    str(A5_ROOT / "V52_generalization"),
    str(A5_ROOT / "V54_independent_qa"),
    str(A4_ROOT / "V48_fusion"),
    str(A4_ROOT / "benchmarks"),
    str(CORE_ROOT),
    str(LAB_ROOT),
    str(LAB_ROOT / "02_object"),
    str(LAB_ROOT / "03_shading"),
    str(LAB_ROOT / "04_microstructure"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_interface as si  # noqa: E402
import v49_frontend_adapter as v49fe  # noqa: E402
import v49_object_redraw as v49obj  # noqa: E402
import v50_continuous_shading as v50sh  # noqa: E402
import v50_sanitizer_and_dom as v50dom  # noqa: E402
import v51_handdrawn_curves as v51crv  # noqa: E402
import v52_frontend_api as v52api  # noqa: E402
from v48_fusion_engine import run_v48_route  # noqa: E402
from v48_stage_wrappers import (  # noqa: E402
    run_v46_safe,
    sanitize_v48_final_svg,
)
from artisan_v_eval import detect_ghost_orb_suspects  # noqa: E402
from infer_obj_contour import predict_obj_contour_2x  # noqa: E402
from infer_shading import (  # noqa: E402
    default_checkpoint_path as _nrl_default_shading_ckpt,
    infer_shading_2x as _nrl_infer_shading_2x,
)

VALID_V53_ROUTES: tuple[str, ...] = ("v53a", "v53b", "v53c", "v53d", "v53e")

ROUTE_INFO: dict[str, dict[str, str]] = {
    "v53a": {
        "name": "V53A_V48D_plus_V50_V51",
        "stage_order": "V48D -> V51_all -> V50_all",
        "description": "Frozen V48D base + V51_all hand-drawn curves + V50_all continuous shading",
    },
    "v53b": {
        "name": "V53B_V49C_full_stack",
        "stage_order": "V49_fused -> Rust-V49 -> V49C -> V51_all -> V46(guarded) -> V50_all",
        "description": "Full V49C object redraw stack + V51_all + guarded V46 layering + V50_all shading",
    },
    "v53c": {
        "name": "V53C_V52hyb_full_stack",
        "stage_order": "V52_hybrid(0-V2) -> Rust-V49 -> V49C -> V51_all -> V46(guarded) -> V50_all(V52-maps)",
        "description": "Zero-V2 V52_hybrid full stack testing #365 conditional admission inside V49C+V51+V46+V50",
    },
    "v53d": {
        "name": "V53D_Object_Adaptive",
        "stage_order": "Adaptive(V52+V49_fused) -> Rust-V49 -> V49C(V52-cval) -> V51(adaptive) -> V46(verified) -> V50(adaptive,V52-maps)",
        "description": "V52 uncertainty/contact_valley/shading_grad/normal adaptive fusion with per-stage & per-object exact-raster rollback",
    },
    "v53e": {
        "name": "V53E_Conservative_Pareto",
        "stage_order": "V49_fused -> Rust-V49 -> V49C -> V51(tight) -> V46(strict-Pareto) -> V50(strict-Pareto,V52-maps)",
        "description": "Strict zero-regression Pareto-guarded full stack across complex 3D illustrations and crisp scientific diagrams",
    },
}

MAX_SAFE_FOCAL_EMIT: float = 0.774  # Strictly <= 0.780r even after 2-decimal SVG formatting
MAX_SAFE_FOCAL_AUDIT: float = 0.780


def _set_deterministic_seeds() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)


def _clear_mps_cache() -> None:
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Pure-Vector, Focal (<= 0.78r), Clip & Topology Defense-in-Depth Helpers
# ---------------------------------------------------------------------------
def _enforce_v53_svg_hygiene(svg_path: Path, max_focal_ratio: float = MAX_SAFE_FOCAL_EMIT) -> dict[str, int]:
    """Defense-in-depth sanitizer guaranteeing focal <= 0.78r, clip_ok, twin-sync (ShMis=0), 2-cubic clip guard."""
    # 1. Twin sync + orphaned clip prune + focal clamp
    st_v48 = sanitize_v48_final_svg(svg_path, max_focal_ratio=max_focal_ratio, ensure_antiseam=False)

    # 2. Exact V50 focal sanitizer (handles gradientTransform / % coords) + unused defs prune + V49 2-cubic clip guard
    txt = svg_path.read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(txt)
    f_info = v50dom.sanitize_radial_focals_inplace(root, max_ratio=max_focal_ratio)
    n_lenses = v49obj._fix_clippath_2cubic_lenses(root)
    pruned_res = v50dom.prune_unused_defs(root)
    if isinstance(pruned_res, dict):
        n_pruned = sum(int(v) for v in pruned_res.values() if isinstance(v, (int, float)))
    else:
        n_pruned = int(pruned_res or 0)

    if f_info["focals_clamped"] > 0 or n_lenses > 0 or n_pruned > 0:
        ET.register_namespace("", si.SVG_NS)
        ET.register_namespace("xlink", si.XLINK_NS)
        out_txt = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
        svg_path.write_text(out_txt, encoding="utf-8")

    return {
        "focals_clamped": int(st_v48["focals_clamped"]) + int(f_info["focals_clamped"]),
        "clips_pruned": int(st_v48["clips_pruned"]) + int(n_pruned),
        "twins_synced": int(st_v48["twins_synced"]),
        "lenses_fixed": int(n_lenses),
    }


def _quick_raster_metrics(svg_path: Path, orig_rgb: np.ndarray) -> dict[str, Any]:
    """Fast exact 1x render + MAE, banding proxy, pore preservation, and ghost-orb check."""
    h, w = int(orig_rgb.shape[0]), int(orig_rgb.shape[1])
    ren = si.render_svg_same_scale(svg_path, w=w, h=h, scale=1.0)
    mae = float(np.mean(np.abs(orig_rgb.astype(np.float32) - ren.astype(np.float32))))
    pores = si.evaluate_pore_preservation(orig_rgb, ren)
    ghost = detect_ghost_orb_suspects(orig_rgb, ren)
    return {
        "mae": round(mae, 5),
        "pore_recall": round(float(pores["pore_recall"]), 4),
        "ref_pore_count": int(pores["ref_pore_count"]),
        "ghost_orb_suspects": int(ghost["ghost_orb_suspects"]),
        "ghost_bg_stray_px": int(ghost["ghost_bg_stray_px"]),
        "ren_rgb": ren,
    }


def _repair_cracks_minimal(svg_path: Path, orig_rgb: np.ndarray) -> dict[str, Any]:
    """Run V51's topological crack repair ONLY (zero curve refit) when V46 or upstream leaves >0 cracks."""
    graph = v51crv.V51SharedBRep(svg_path, orig_rgb)
    with tempfile.TemporaryDirectory(prefix="a5_v53_crk_") as td:
        info = v51crv.repair_topological_cracks(graph, orig_rgb, Path(td))
        graph.write_svg(svg_path)
    _enforce_v53_svg_hygiene(svg_path)
    return info


# ---------------------------------------------------------------------------
# Neural Signal Computation & In-Memory Caching (Zero Disk Bloat)
# ---------------------------------------------------------------------------
def _get_v52_bundle(
    rgb_1x: np.ndarray,
    mode: str,
    shared_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = f"v52::{mode}::{v52api.DEFAULT_V52_CKPT.resolve()}"
    if shared_cache is not None and key in shared_cache:
        return shared_cache[key]
    out = v52api.infer_v52_frontend(rgb_1x, mode=mode)
    _clear_mps_cache()
    if shared_cache is not None:
        shared_cache[key] = out
    return out


def _get_v49_neural(
    img_path: Path,
    mode: str = "v49_fused",
    shared_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = f"v49_neural::{mode}"
    if shared_cache is not None and key in shared_cache:
        return shared_cache[key]
    out = v49fe.compute_v49_neural_context(img_path, mode=mode)
    _clear_mps_cache()
    if shared_cache is not None:
        shared_cache[key] = out
    return out


def _get_obj_contour_2x(
    rgb_1x: np.ndarray,
    shared_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Reuse obj_preds_2x from v49_neural if already computed (saves an inference pass!)
    if shared_cache is not None:
        if "obj_contour_2x" in shared_cache:
            return shared_cache["obj_contour_2x"]
        if "v49_neural::v49_fused" in shared_cache:
            return shared_cache["v49_neural::v49_fused"]["obj_preds_2x"]
    out = predict_obj_contour_2x(rgb_1x, ckpt_path=v49fe.OBJ_CONTOUR_V5_CKPT)
    _clear_mps_cache()
    if shared_cache is not None:
        shared_cache["obj_contour_2x"] = out
    return out


def _get_shading_v5_maps_2x(
    rgb_1x: np.ndarray,
    shared_cache: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    key = "shading_v5_2x"
    if shared_cache is not None and key in shared_cache:
        return shared_cache[key]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m2, _meta = _nrl_infer_shading_2x(rgb_1x, ckpt_path=_nrl_default_shading_ckpt(), device_override=dev)
    _clear_mps_cache()
    if shared_cache is not None:
        shared_cache[key] = m2
    return m2


# ---------------------------------------------------------------------------
# V52 Scene Diagnostics for Adaptive Routing (100% General, Zero Hardcoding!)
# ---------------------------------------------------------------------------
def analyze_scene_v52(
    orig_rgb: np.ndarray,
    v52_fmaps: dict[str, np.ndarray | None],
) -> dict[str, Any]:
    """Compute general physics + neural scene profile from `v52_general_frontend.pt` signals."""
    mat = np.asarray(v52_fmaps["material_type"], dtype=np.uint8)
    unc = np.asarray(v52_fmaps["uncertainty"], dtype=np.float32)
    shg = np.asarray(v52_fmaps["shading_grad"], dtype=np.float32)
    cval = np.asarray(v52_fmaps["contact_valley"], dtype=np.float32)
    frim = np.asarray(v52_fmaps["faint_rim"], dtype=np.float32)
    mpore = np.asarray(v52_fmaps["micro_pore"], dtype=np.float32)
    alp = np.asarray(v52_fmaps["alpha"], dtype=np.float32)
    nrm = np.asarray(v52_fmaps["normal"], dtype=np.float32)

    # Foreground pixels (union of non-white RGB and non-bg material_type)
    fg = (mat != 0) | (np.min(orig_rgb, axis=2) < 246)
    n_fg = int(fg.sum())
    if n_fg < 64:
        fg = np.ones_like(mat, dtype=bool)
        n_fg = int(fg.size)

    mat_counts = {
        "flat": int(((mat == 1) & fg).sum()),
        "linear_grad": int(((mat == 2) & fg).sum()),
        "radial_3d": int(((mat == 3) & fg).sum()),
        "tubular": int(((mat == 4) & fg).sum()),
        "translucent": int(((mat == 5) & fg).sum()),
        "cavity_ao": int(((mat == 6) & fg).sum()),
    }
    fracs = {k: round(v / float(max(1, n_fg)), 4) for k, v in mat_counts.items()}
    frac_3d = round(fracs["linear_grad"] + fracs["radial_3d"] + fracs["tubular"] + fracs["cavity_ao"], 4)
    frac_flat = fracs["flat"]

    # Normal tilt curvature: genuine 3D domes have significant in-plane (nx, ny) curvature
    nrm_tilt = np.hypot(nrm[:, :, 0], nrm[:, :, 1])
    fg_mean_tilt = round(float(np.mean(nrm_tilt[fg])), 4)

    # Photometric smooth-shading fraction on orig_rgb (pure image physics cross-check)
    lab_l = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(np.float32)
    gmag = np.hypot(cv2.Sobel(lab_l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab_l, cv2.CV_32F, 0, 1, ksize=3))
    orig_smooth_frac = round(float(np.mean(((gmag > 2.0) & (gmag < 24.0))[fg])), 4)

    # Detect flat illustrations with bold outlines.
    dark_ink_frac = round(float(np.mean((lab_l[fg] < 38.0))), 4)

    fg_mean_unc = round(float(np.mean(unc[fg])), 4)
    fg_p90_unc = round(float(np.percentile(unc[fg], 90)), 4)
    fg_mean_shg = round(float(np.mean(shg[fg])), 4)
    cval_density = round(float(np.mean((cval[fg] > 0.35))), 4)
    frim_density = round(float(np.mean((frim[fg] > 0.35) & (shg[fg] < 0.32))), 4)
    mpore_density = round(float(np.mean((mpore[fg] > 0.35) & (shg[fg] < 0.35))), 4)
    trans_alpha_frac = round(float(np.mean((alp[fg] > 0.08) & (alp[fg] < 0.85))), 4)

    # General 3-tier scene profile (zero hardcoding!)
    if (frac_flat >= 0.56 and fg_mean_shg < 0.14) or (orig_smooth_frac < 0.16 and fg_mean_shg < 0.14):
        profile = "crisp_flat_or_schematic"
    elif (frac_3d >= 0.30 and fg_mean_shg >= 0.15) or (orig_smooth_frac >= 0.30 and fg_mean_tilt >= 0.22):
        profile = "rich_3d_shaded_illustration"
    else:
        profile = "mixed_scientific_illustration"

    return {
        "scene_profile": profile,
        "fg_pixel_count": n_fg,
        "material_fracs": fracs,
        "frac_3d_shaded": frac_3d,
        "frac_flat": frac_flat,
        "orig_smooth_shading_frac": orig_smooth_frac,
        "dark_ink_frac": dark_ink_frac,
        "fg_mean_normal_tilt": fg_mean_tilt,
        "fg_mean_uncertainty": fg_mean_unc,
        "fg_p90_uncertainty": fg_p90_unc,
        "fg_mean_shading_grad": fg_mean_shg,
        "contact_valley_density": cval_density,
        "faint_rim_density": frim_density,
        "micro_pore_density": mpore_density,
        "translucent_alpha_frac": trans_alpha_frac,
    }


def _vectorize_candidates(jobs, width: int, height: int) -> None:
    """Run independent Rust calls only. Selection and all checks stay in order."""
    # Cap extra temporary packets and memory. Large canvases always run serially.
    parallel = (len(jobs) > 1 and (os.cpu_count() or 1) > 1
                and width * height <= 2_097_152
                and os.environ.get("SCIVECTOR_RUST_WORKERS") != "1")
    if not parallel:
        for preds, svg in jobs:
            v49fe.run_rust_v49(preds, width, height, svg)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(v49fe.run_rust_v49, preds, width, height, svg)
                   for preds, svg in jobs]
        for future in futures:
            future.result()


def _build_v52_augmented_v49_preds(
    v49_neural: dict[str, Any],
    v52_out: dict[str, Any],
    scene_diag: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build V52-augmented V49 frontend predictions using calibrated uncertainty + contact_valley + micro_pore.

    Keeps V49_fused's sharp clean_rgb_2x, zero-chalk eff_thin, and 5.1/4.1 precision, while
    selectively injecting high-confidence V52 contact_valley (separating dense touching 3D spheres)
    and low-uncertainty V52 micro_pore (preserving tiny trabecular bone cavities) strictly outside
    smooth 3D shading ramps.
    """
    p49 = v49_neural["preds_v49"]
    m2 = v52_out["maps_2x"]

    unc2 = m2["uncertainty"].astype(np.float32)
    shg2 = m2["shading_grad_mask"].astype(np.float32)
    cval2 = m2["contact_valley_prob"].astype(np.float32)
    pore2 = m2["micro_pore_prob"].astype(np.float32)
    frim2 = m2["faint_rim_prob"].astype(np.float32)

    def _sstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    # Low-uncertainty gate: trust V52 specialist cues where calibrated uncertainty is low!
    conf_gate = _sstep(0.45 - unc2, 0.05, 0.30)
    cval_inj = cval2 * _sstep(cval2, 0.44, 0.72) * np.clip((0.55 - shg2) / 0.22, 0.0, 1.0) * conf_gate
    pore_inj = pore2 * _sstep(pore2, 0.48, 0.76) * np.clip((0.30 - shg2) / 0.16, 0.0, 1.0) * conf_gate
    frim_inj = frim2 * _sstep(frim2, 0.50, 0.78) * np.clip((0.26 - shg2) / 0.14, 0.0, 1.0) * conf_gate

    eff_bnd_aug = np.ascontiguousarray(
        np.clip(
            np.maximum.reduce([
                p49["eff_boundary"].astype(np.float32),
                0.92 * cval_inj,
                0.88 * pore_inj,
                0.85 * frim_inj,
            ]),
            0.0,
            1.0,
        ),
        dtype=np.float32,
    )

    preds_aug = {
        "clean_rgb_2x": p49["clean_rgb_2x"],
        "orig_rgb_2x": p49["orig_rgb_2x"],
        "eff_boundary": eff_bnd_aug,
        "eff_thin": p49["eff_thin"],
    }

    # Also reinforce V49C's true_obj_boundary barrier with V52 contact_valley so touching spheres never merge!
    obj_p_aug = dict(v49_neural["obj_preds_2x"])
    obj_p_aug["true_obj_boundary"] = np.ascontiguousarray(
        np.maximum(obj_p_aug["true_obj_boundary"].astype(np.float32), 0.90 * cval_inj),
        dtype=np.float32,
    )

    fmaps_aug = dict(v49_neural["frontend_maps"])
    # Supply V52's superior calibrated intrinsic maps to downstream stages
    for k in ("albedo", "shading", "normal", "highlight", "shadow", "alpha", "material_type", "uncertainty"):
        if v52_out["frontend_maps"].get(k) is not None:
            fmaps_aug[k] = v52_out["frontend_maps"][k]
    fmaps_aug["contact_valley"] = v52_out["frontend_maps"]["contact_valley"]
    fmaps_aug["faint_rim"] = v52_out["frontend_maps"]["faint_rim"]
    fmaps_aug["micro_pore"] = v52_out["frontend_maps"]["micro_pore"]

    aug_stats = {
        "cval_injected_pct": round(float((cval_inj > 0.35).mean() * 100.0), 4),
        "pore_injected_pct": round(float((pore_inj > 0.35).mean() * 100.0), 4),
        "frim_injected_pct": round(float((frim_inj > 0.35).mean() * 100.0), 4),
    }
    return preds_aug, obj_p_aug, {"frontend_maps": fmaps_aug, "aug_stats": aug_stats}


# ---------------------------------------------------------------------------
# Stage Runners with Exact-Raster Guardrails & Explicit Rollback Logging
# ---------------------------------------------------------------------------
def _run_v49c_from_v52_hybrid(
    ctx: si.RedrawContext,
    v52_hyb: dict[str, Any],
    obj_preds_2x: dict[str, Any],
    out_svg: Path,
    run_topology: bool = True,
) -> tuple[si.ModuleResult, dict[str, Any]]:
    """Run ZERO-V2 `V52_hybrid -> sci-vector-core-v49 -> V49C_base_detail` cleanly via `run_v49`."""
    # Reinforce obj_preds_2x true_obj_boundary with V52 contact_valley barrier (0 V2!)
    obj_p = dict(obj_preds_2x)
    cval_2x = v52_hyb["maps_2x"]["contact_valley_prob"].astype(np.float32)
    shg_2x = v52_hyb["maps_2x"]["shading_grad_mask"].astype(np.float32)
    cval_bar = cval_2x * np.clip((0.62 - shg_2x) / 0.25, 0.0, 1.0)
    obj_p["true_obj_boundary"] = np.ascontiguousarray(
        np.maximum(obj_p["true_obj_boundary"].astype(np.float32), cval_bar),
        dtype=np.float32,
    )

    fmaps = dict(v52_hyb["frontend_maps"])
    fmaps["v49_micro_pore_prob"] = fmaps.get("micro_pore")
    fmaps["v49_thin_filament_prob"] = fmaps.get("thin_stroke")
    fmaps["v49_faint_rim_prob"] = fmaps.get("faint_rim")

    neural_shim = {
        "preds_v49": v52_hyb["preds_rust"],
        "frontend_maps": fmaps,
        "obj_preds_2x": obj_p,
    }
    mres = v49obj.run_v49(
        ctx,
        variant="v49c_base_detail",
        frontend_mode="v52_hybrid",
        out_svg=out_svg,
        run_topology=run_topology,
        precomputed_neural=neural_shim,
    )
    _enforce_v53_svg_hygiene(out_svg)
    ctx.svg_path = out_svg
    ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
    return mres, {"zero_v2": True, "v52_infer_s": v52_hyb["meta"]["infer_wall_s"]}


def _run_v46_guarded(
    ctx: si.RedrawContext,
    in_svg: Path,
    out_svg: Path,
    *,
    max_mae_increase: float = 0.12,
    max_pore_drop: float = 0.04,
    allow_crack_repair: bool = True,
    stage_label: str = "V46_amodal_layering",
) -> tuple[bool, dict[str, Any], list[si.DecisionEntry]]:
    """Run V46 clean amodal layering with exact-raster & topology verification + automatic rollback."""
    t0 = time.perf_counter()
    orig_rgb = ctx.orig_rgb
    before = _quick_raster_metrics(in_svg, orig_rgb)

    decisions: list[si.DecisionEntry] = []
    with tempfile.TemporaryDirectory(prefix="a5_v53_v46_") as td:
        cand_svg = Path(td) / "v46_cand.svg"
        try:
            v46_sum = run_v46_safe(in_svg, cand_svg, normalize_antiseam=False)
            hyg = _enforce_v53_svg_hygiene(cand_svg)
        except Exception as exc:
            shutil.copy2(in_svg, out_svg)
            reason = f"rollback:v46_exception:{type(exc).__name__}"
            decisions.append(si.DecisionEntry(
                stage=stage_label, obj_id="GLOBAL_LAYERS", action="v46_rollback",
                reason=reason, accepted=False,
                metrics_before={"mae": before["mae"], "pore_recall": before["pore_recall"]},
            ))
            return False, {"accepted": False, "rollback_reason": reason, "elapsed_sec": round(time.perf_counter() - t0, 3)}, decisions

        gs = si.audit_vector_integrity(cand_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
        if allow_crack_repair and (gs.crack_px or 0) > 0 and gs.sh_mis == 0:
            _repair_cracks_minimal(cand_svg, orig_rgb)
            gs = si.audit_vector_integrity(cand_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)

        after = _quick_raster_metrics(cand_svg, orig_rgb)
        d_mae = after["mae"] - before["mae"]
        d_pore = before["pore_recall"] - after["pore_recall"]

        rb_reason: str | None = None
        if not (gs.pure_vector and gs.zero_raster and gs.clip_ok and gs.focal_ok):
            rb_reason = f"rollback:v46_guardrail_veto:{gs.vetoes}"
        elif (gs.sh_mis or 0) > 0:
            rb_reason = f"rollback:v46_ShMis_{gs.sh_mis}"
        elif (gs.crack_px or 0) > 0:
            rb_reason = f"rollback:v46_crack_px_{gs.crack_px}"
        elif after["ghost_orb_suspects"] > before["ghost_orb_suspects"]:
            rb_reason = f"rollback:v46_ghost_orb_{before['ghost_orb_suspects']}->{after['ghost_orb_suspects']}"
        elif d_mae > max_mae_increase:
            rb_reason = f"rollback:v46_mae_spike_{d_mae:+.4f}>{max_mae_increase:.3f}"
        elif before["ref_pore_count"] >= 5 and d_pore > max_pore_drop and (d_pore * before["ref_pore_count"]) >= 1.8:
            rb_reason = f"rollback:v46_pore_loss_{d_pore:+.4f}>{max_pore_drop:.3f}"

        if rb_reason is not None:
            shutil.copy2(in_svg, out_svg)
            decisions.append(si.DecisionEntry(
                stage=stage_label,
                obj_id="GLOBAL_LAYERS",
                action="v46_rollback",
                reason=rb_reason,
                accepted=False,
                metrics_before={"mae": before["mae"], "pore_recall": before["pore_recall"]},
                metrics_after={"mae": after["mae"], "pore_recall": after["pore_recall"], "ShMis": gs.sh_mis, "crack_px": gs.crack_px},
            ))
            return False, {
                "accepted": False,
                "rollback_reason": rb_reason,
                "mae_before": before["mae"],
                "mae_after_rejected": after["mae"],
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }, decisions

        shutil.copy2(cand_svg, out_svg)
        decisions.append(si.DecisionEntry(
            stage=stage_label,
            obj_id="GLOBAL_LAYERS",
            action="v46_amodal_layering",
            reason=f"accepted:dmae={d_mae:+.4f},ShMis=0,crk=0,objs={v46_sum['scene_graph']['obj_groups_created']}",
            accepted=True,
            metrics_before={"mae": before["mae"], "pore_recall": before["pore_recall"]},
            metrics_after={"mae": after["mae"], "pore_recall": after["pore_recall"], "ShMis": gs.sh_mis, "crack_px": gs.crack_px},
        ))
        ctx.svg_path = out_svg
        ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
        return True, {
            "accepted": True,
            "rollback_reason": None,
            "mae_before": before["mae"],
            "mae_after": after["mae"],
            "delta_mae": round(d_mae, 5),
            "obj_groups_created": int(v46_sum["scene_graph"]["obj_groups_created"]),
            "completions_total": int(v46_sum["completions"]["total"]),
            "hygiene": hyg,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }, decisions


def _run_v51_guarded(
    ctx: si.RedrawContext,
    in_svg: Path,
    out_svg: Path,
    *,
    max_global_mae_delta: float = 0.085,
    max_pore_drop: float = 0.045,
    stage_label: str = "V51_handdrawn_curves",
    refit_cache: dict | None = None,
) -> tuple[si.ModuleResult, bool, str | None]:
    """Run V51_all hand-drawn curves with strict ShMis=0, crack=0, focal<=0.78r, pore & MAE rollback guard."""
    orig_rgb = ctx.orig_rgb
    before = _quick_raster_metrics(in_svg, orig_rgb)
    ctx.svg_path = in_svg
    ctx.svg_tree = ET.fromstring(in_svg.read_text(encoding="utf-8", errors="replace"))

    with tempfile.TemporaryDirectory(prefix="a5_v53_v51_") as td:
        cand_svg = Path(td) / "v51_cand.svg"
        mres = v51crv.run_v51(
            ctx,
            out_svg=cand_svg,
            refit_cache=refit_cache,
            mode="v51_all",
            run_full_audit=True,
            max_global_mae_delta=max_global_mae_delta,
        )
        _enforce_v53_svg_hygiene(cand_svg)
        gs = si.audit_vector_integrity(cand_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
        after = _quick_raster_metrics(cand_svg, orig_rgb)

        d_mae = after["mae"] - before["mae"]
        d_pore = before["pore_recall"] - after["pore_recall"]
        rb_reason: str | None = None
        if not (gs.pure_vector and gs.zero_raster and gs.clip_ok and gs.focal_ok):
            rb_reason = f"rollback:v51_guardrail_veto:{gs.vetoes}"
        elif (gs.sh_mis or 0) > 0:
            rb_reason = f"rollback:v51_ShMis_{gs.sh_mis}"
        elif (gs.crack_px or 0) > 0:
            rb_reason = f"rollback:v51_crack_px_{gs.crack_px}"
        elif after["ghost_orb_suspects"] > before["ghost_orb_suspects"]:
            rb_reason = f"rollback:v51_ghost_orb_{before['ghost_orb_suspects']}->{after['ghost_orb_suspects']}"
        elif d_mae > max_global_mae_delta + 0.015:
            rb_reason = f"rollback:v51_mae_spike_{d_mae:+.4f}"
        elif before["ref_pore_count"] >= 5 and d_pore > max_pore_drop and (d_pore * before["ref_pore_count"]) >= 1.8:
            rb_reason = f"rollback:v51_pore_loss_{d_pore:+.4f}>{max_pore_drop:.3f}"

        if rb_reason is not None:
            shutil.copy2(in_svg, out_svg)
            _enforce_v53_svg_hygiene(out_svg)
            gs_fb = si.audit_vector_integrity(out_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
            ctx.svg_path = out_svg
            ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
            rb_dec = ctx.log_decision(
                stage=stage_label,
                obj_id="GLOBAL_BREP",
                action="v51_stage_rollback",
                reason=rb_reason,
                accepted=False,
                metrics_before={"mae": before["mae"], "pore_recall": before["pore_recall"]},
                metrics_after={"mae": after["mae"], "pore_recall": after["pore_recall"]},
            )
            mres.decisions.append(rb_dec)
            mres.guardrail_status = gs_fb
            mres.objects_rolled_back += max(1, mres.objects_modified)
            mres.objects_modified = 0
            return mres, False, rb_reason

        shutil.copy2(cand_svg, out_svg)
        ctx.svg_path = out_svg
        ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
        mres.svg_out = out_svg
        mres.guardrail_status = gs
        return mres, True, None


def _run_v50_guarded(
    ctx: si.RedrawContext,
    in_svg: Path,
    out_svg: Path,
    *,
    mode: str = "v50_all",
    cfg: v50sh.V50Config | None = None,
    maps_2x: dict[str, np.ndarray] | None = None,
    strict_pareto: bool = False,
    stage_label: str = "V50_continuous_shading",
) -> tuple[si.ModuleResult, bool, str | None]:
    """Run V50 continuous shading with strict focal<=0.78r, ShMis=0, crack=0, ghost-orb & MAE guard."""
    orig_rgb = ctx.orig_rgb
    before = _quick_raster_metrics(in_svg, orig_rgb)
    ctx.svg_path = in_svg
    ctx.svg_tree = ET.fromstring(in_svg.read_text(encoding="utf-8", errors="replace"))

    use_cfg = cfg if cfg is not None else v50sh.V50Config(max_focal_ratio=0.76)
    with tempfile.TemporaryDirectory(prefix="a5_v53_v50_") as td:
        cand_svg = Path(td) / "v50_cand.svg"
        mres = v50sh.run_v50(
            ctx=ctx,
            out_svg=cand_svg,
            mode=mode,
            cfg=use_cfg,
            maps_2x=maps_2x,
            run_topology_audit=True,
        )
        _enforce_v53_svg_hygiene(cand_svg)
        gs = si.audit_vector_integrity(cand_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
        after = _quick_raster_metrics(cand_svg, orig_rgb)

        d_mae = after["mae"] - before["mae"]
        d_pore = before["pore_recall"] - after["pore_recall"]
        mae_cap = 0.008 if strict_pareto else 0.045
        pore_cap = 0.020 if strict_pareto else 0.040

        rb_reason: str | None = None
        if not (gs.pure_vector and gs.zero_raster and gs.clip_ok and gs.focal_ok):
            rb_reason = f"rollback:v50_guardrail_veto:{gs.vetoes}"
        elif (gs.sh_mis or 0) > 0:
            rb_reason = f"rollback:v50_ShMis_{gs.sh_mis}"
        elif (gs.crack_px or 0) > 0:
            rb_reason = f"rollback:v50_crack_px_{gs.crack_px}"
        elif after["ghost_orb_suspects"] > before["ghost_orb_suspects"]:
            rb_reason = f"rollback:v50_ghost_orb_{before['ghost_orb_suspects']}->{after['ghost_orb_suspects']}"
        elif d_mae > mae_cap:
            rb_reason = f"rollback:v50_mae_regression_{d_mae:+.4f}>{mae_cap:.3f}"
        elif before["ref_pore_count"] >= 5 and d_pore > pore_cap and (d_pore * before["ref_pore_count"]) >= 1.8:
            rb_reason = f"rollback:v50_pore_loss_{d_pore:+.4f}>{pore_cap:.3f}"

        if rb_reason is not None:
            shutil.copy2(in_svg, out_svg)
            _enforce_v53_svg_hygiene(out_svg)
            gs_fb = si.audit_vector_integrity(out_svg, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
            ctx.svg_path = out_svg
            ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
            rb_dec = ctx.log_decision(
                stage=stage_label,
                obj_id="GLOBAL_SHADING",
                action="v50_stage_rollback",
                reason=rb_reason,
                accepted=False,
                metrics_before={"mae": before["mae"], "pore_recall": before["pore_recall"]},
                metrics_after={"mae": after["mae"], "pore_recall": after["pore_recall"]},
            )
            mres.decisions.append(rb_dec)
            mres.guardrail_status = gs_fb
            mres.objects_rolled_back += max(1, mres.objects_modified)
            mres.objects_modified = 0
            return mres, False, rb_reason

        shutil.copy2(cand_svg, out_svg)
        ctx.svg_path = out_svg
        ctx.svg_tree = ET.fromstring(out_svg.read_text(encoding="utf-8", errors="replace"))
        mres.svg_out = out_svg
        mres.guardrail_status = gs
        return mres, True, None


# ---------------------------------------------------------------------------
# Main Public V53 Unified Fusion Engine (`run_v53_route`)
# ---------------------------------------------------------------------------
def run_v53_route(
    route: str,
    input_png: Path | str,
    output_svg: Path | str,
    *,
    decision_log_path: Path | str | None = None,
    shared_cache: dict[str, Any] | None = None,
    precomputed_v48d_svg: Path | str | None = None,
    v52_checkpoint: Path | None = None,
    pair_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one of the 5 Artisan V V53 Fusion Routes (`v53a`..`v53e`) on ANY input PNG.

    Returns a structured decision log dict (also saved to `decision_log_path` when supplied).
    """
    route = route.strip().lower()
    if route not in VALID_V53_ROUTES:
        raise ValueError(f"Unsupported V53 route {route!r}; expected one of {VALID_V53_ROUTES}")

    _set_deterministic_seeds()
    t_total0 = time.perf_counter()

    img_p = Path(input_png).resolve()
    out_p = Path(output_svg).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ctx = si.RedrawContext.from_image(img_p, parse_svg=False, enforce_public_safe=True)
    orig_rgb = ctx.orig_rgb
    w1x, h1x = ctx.width, ctx.height

    stage_timings: dict[str, float] = {}
    all_decisions: list[si.DecisionEntry] = []
    rollback_reasons: Counter[str] = Counter()
    objects_modified = 0
    objects_rolled_back = 0
    frontend_chosen = ""
    scene_diagnostics: dict[str, Any] = {}
    stage_details: dict[str, Any] = {}

    def _collect_decisions(decs: list[si.DecisionEntry]) -> None:
        all_decisions.extend(decs)
        for d in decs:
            if not d.accepted:
                rollback_reasons[d.reason] += 1

    with tempfile.TemporaryDirectory(prefix=f"a5_{route}_") as td:
        td_p = Path(td)

        # ===================================================================
        # Route 1: v53a (`V48D_plus_V50_V51`)
        #   Frozen V48D base -> V51_all -> V50_all (empirically verified order)
        # ===================================================================
        if route == "v53a":
            frontend_chosen = "v48d_v41u_safe"
            s_base = td_p / "s0_v48d.svg"
            t0 = time.perf_counter()
            if precomputed_v48d_svg is not None and Path(precomputed_v48d_svg).exists():
                shutil.copy2(Path(precomputed_v48d_svg), s_base)
                stage_details["v48d_base"] = {"reused_frozen": True}
            else:
                v48_bundle = shared_cache.get("v48_bundle") if shared_cache is not None else None
                v48_meta = run_v48_route("v48d", img_p, s_base, shared_bundle=v48_bundle)
                stage_details["v48d_base"] = {"reused_frozen": False, "v48d_wall_s": v48_meta.get("total_wall_s")}
            _enforce_v53_svg_hygiene(s_base)
            stage_timings["v48d_base"] = round(time.perf_counter() - t0, 3)

            # V51_all hand-drawn curves
            s_v51 = td_p / "s1_v51.svg"
            t0 = time.perf_counter()
            res_v51, ok_v51, rb_v51 = _run_v51_guarded(ctx, s_base, s_v51, max_global_mae_delta=0.085)
            stage_timings["v51_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v51.objects_modified
            objects_rolled_back += res_v51.objects_rolled_back
            _collect_decisions(res_v51.decisions)
            stage_details["v51"] = {"accepted": ok_v51, "rollback_reason": rb_v51, **res_v51.extra_metrics}

            # V50_all continuous shading
            t0 = time.perf_counter()
            sh_maps_2x = _get_shading_v5_maps_2x(orig_rgb, shared_cache=shared_cache)
            res_v50, ok_v50, rb_v50 = _run_v50_guarded(ctx, s_v51, out_p, mode="v50_all", maps_2x=sh_maps_2x)
            stage_timings["v50_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v50.objects_modified
            objects_rolled_back += res_v50.objects_rolled_back
            _collect_decisions(res_v50.decisions)
            stage_details["v50"] = {"accepted": ok_v50, "rollback_reason": rb_v50, "delta_mae": res_v50.extra_metrics.get("delta_mae")}

        # ===================================================================
        # Route 2: v53b (`V49C_full_stack`)
        #   V49_fused -> Rust-V49 -> V49C -> V51_all -> V46(guarded) -> V50_all
        # ===================================================================
        elif route == "v53b":
            frontend_chosen = "v49_fused"
            t0 = time.perf_counter()
            v49_neural = _get_v49_neural(img_p, mode="v49_fused", shared_cache=shared_cache)
            stage_timings["v49_frontend"] = round(time.perf_counter() - t0, 3)

            s_v49c = td_p / "s1_v49c.svg"
            t0 = time.perf_counter()
            res_v49 = v49obj.run_v49(
                ctx,
                variant="v49c_base_detail",
                frontend_mode="v49_fused",
                out_svg=s_v49c,
                run_topology=True,
                precomputed_neural=v49_neural,
            )
            _enforce_v53_svg_hygiene(s_v49c)
            stage_timings["v49c_object_redraw"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v49.objects_modified
            objects_rolled_back += res_v49.objects_rolled_back
            _collect_decisions(res_v49.decisions)
            stage_details["v49c"] = res_v49.extra_metrics

            s_v51 = td_p / "s2_v51.svg"
            t0 = time.perf_counter()
            res_v51, ok_v51, rb_v51 = _run_v51_guarded(ctx, s_v49c, s_v51, max_global_mae_delta=0.085)
            stage_timings["v51_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v51.objects_modified
            objects_rolled_back += res_v51.objects_rolled_back
            _collect_decisions(res_v51.decisions)
            stage_details["v51"] = {"accepted": ok_v51, "rollback_reason": rb_v51, **res_v51.extra_metrics}

            s_v46 = td_p / "s3_v46.svg"
            t0 = time.perf_counter()
            ok_v46, det_v46, dec_v46 = _run_v46_guarded(ctx, s_v51, s_v46, max_mae_increase=0.14, max_pore_drop=0.045)
            stage_timings["v46_layering"] = round(time.perf_counter() - t0, 3)
            _collect_decisions(dec_v46)
            if not ok_v46:
                objects_rolled_back += 1
            stage_details["v46"] = det_v46

            t0 = time.perf_counter()
            sh_maps_2x = _get_shading_v5_maps_2x(orig_rgb, shared_cache=shared_cache)
            res_v50, ok_v50, rb_v50 = _run_v50_guarded(ctx, s_v46, out_p, mode="v50_all", maps_2x=sh_maps_2x)
            stage_timings["v50_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v50.objects_modified
            objects_rolled_back += res_v50.objects_rolled_back
            _collect_decisions(res_v50.decisions)
            stage_details["v50"] = {"accepted": ok_v50, "rollback_reason": rb_v50, "delta_mae": res_v50.extra_metrics.get("delta_mae")}

        # ===================================================================
        # Route 3: v53c (`V52hyb_full_stack` — ZERO V2!)
        #   V52_hybrid -> Rust-V49 -> V49C -> V51_all -> V46(guarded) -> V50_all(V52 maps)
        # ===================================================================
        elif route == "v53c":
            frontend_chosen = "v52_hybrid_zero_v2"
            t0 = time.perf_counter()
            v52_hyb = _get_v52_bundle(orig_rgb, mode="v52_hybrid", shared_cache=shared_cache)
            obj_p = _get_obj_contour_2x(orig_rgb, shared_cache=shared_cache)
            scene_diagnostics = analyze_scene_v52(orig_rgb, v52_hyb["frontend_maps"])
            stage_timings["v52_hybrid_frontend"] = round(time.perf_counter() - t0, 3)

            s_v49c = td_p / "s1_v49c_v52hyb.svg"
            t0 = time.perf_counter()
            res_v49, shim_info = _run_v49c_from_v52_hybrid(ctx, v52_hyb, obj_p, s_v49c, run_topology=True)
            stage_timings["v49c_object_redraw"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v49.objects_modified
            objects_rolled_back += res_v49.objects_rolled_back
            _collect_decisions(res_v49.decisions)
            stage_details["v49c"] = {**res_v49.extra_metrics, **shim_info}

            s_v51 = td_p / "s2_v51.svg"
            t0 = time.perf_counter()
            res_v51, ok_v51, rb_v51 = _run_v51_guarded(ctx, s_v49c, s_v51, max_global_mae_delta=0.085)
            stage_timings["v51_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v51.objects_modified
            objects_rolled_back += res_v51.objects_rolled_back
            _collect_decisions(res_v51.decisions)
            stage_details["v51"] = {"accepted": ok_v51, "rollback_reason": rb_v51, **res_v51.extra_metrics}

            s_v46 = td_p / "s3_v46.svg"
            t0 = time.perf_counter()
            ok_v46, det_v46, dec_v46 = _run_v46_guarded(ctx, s_v51, s_v46, max_mae_increase=0.14, max_pore_drop=0.045)
            stage_timings["v46_layering"] = round(time.perf_counter() - t0, 3)
            _collect_decisions(dec_v46)
            if not ok_v46:
                objects_rolled_back += 1
            stage_details["v46"] = det_v46

            t0 = time.perf_counter()
            res_v50, ok_v50, rb_v50 = _run_v50_guarded(
                ctx, s_v46, out_p, mode="v50_all", maps_2x=v52_hyb["maps_2x"]
            )
            stage_timings["v50_all"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v50.objects_modified
            objects_rolled_back += res_v50.objects_rolled_back
            _collect_decisions(res_v50.decisions)
            stage_details["v50"] = {"accepted": ok_v50, "rollback_reason": rb_v50, "maps_source": "v52_hybrid", "delta_mae": res_v50.extra_metrics.get("delta_mae")}

        # ===================================================================
        # Route 4: v53d (`Object_Adaptive`)
        #   Uses v52_general_frontend.pt uncertainty + contact_valley +
        #   shading_grad + normal to adaptively route frontend, V49C, V51,
        #   V46, and V50 with exact-raster verification & explicit rollback!
        # ===================================================================
        elif route == "v53d":
            t0 = time.perf_counter()
            # A V55 invocation always computes its own V52 pass. Never let a
            # mode-only lookup reuse predictions from a different checkpoint.
            if v52_checkpoint is None:
                v52_net = _get_v52_bundle(orig_rgb, mode="v52_net", shared_cache=shared_cache)
            else:
                v52_net = v52api.infer_v52_frontend(orig_rgb, mode="v52_net", ckpt_path=v52_checkpoint)
                _clear_mps_cache()
            if pair_cache is None:
                v49_neural = _get_v49_neural(img_p, mode="v49_fused", shared_cache=shared_cache)
            else:
                cached = pair_cache.get("v49")
                if cached is None or not np.array_equal(cached["rgb_1x"], orig_rgb):
                    pair_cache.clear()
                    fixed = _get_v49_neural(img_p)
                    # Do not retain the large V48 working set between passes.
                    pair_cache["v49"] = {k: fixed[k] for k in (
                        "rgb_1x", "preds_v49", "frontend_maps", "obj_preds_2x", "micro_preds_2x",
                    )}
                    del fixed
                v49_neural = pair_cache["v49"]
            scene_diagnostics = analyze_scene_v52(orig_rgb, v52_net["frontend_maps"])
            profile = scene_diagnostics["scene_profile"]
            stage_timings["v52_and_v49_frontends"] = round(time.perf_counter() - t0, 3)

            # Adaptive frontend competition at Rust-V49 base level:
            # Compare V49_fused vs V49_fused + V52(contact_valley, micro_pore, faint_rim)
            # AND on dense touching-sphere / high-pore scenes (cval_density >= 0.012 or mpore_density >= 0.018),
            # also test V52_hybrid (zero V2) and pick strictly by multi-axis local raster + topology verification!
            t0 = time.perf_counter()
            preds_aug, obj_p_aug, aug_pack = _build_v52_augmented_v49_preds(v49_neural, v52_net, scene_diagnostics)

            svg_fe_v49 = td_p / "fe_v49.svg"
            svg_fe_aug = td_p / "fe_v49_v52aug.svg"
            jobs = []
            fixed_hit = pair_cache is not None and "v49_svg" in pair_cache
            if fixed_hit:
                svg_fe_v49.write_bytes(pair_cache["v49_svg"])
            else:
                jobs.append((v49_neural["preds_v49"], svg_fe_v49))
            jobs.append((preds_aug, svg_fe_aug))

            # Also test pure V52_hybrid when V52 detects strong contact valleys or high pore density & low uncertainty
            test_hybrid = (
                scene_diagnostics["contact_valley_density"] >= 0.010
                or scene_diagnostics["micro_pore_density"] >= 0.015
            ) and scene_diagnostics["fg_mean_uncertainty"] <= 0.25
            if test_hybrid:
                if (v52_checkpoint is not None
                        and v49fe.MICRO_NET_V5_CKPT == v52api.MICRO_NET_V5_CKPT
                        and np.array_equal(v49_neural["rgb_1x"], orig_rgb)):
                    v52_hyb = v52api.hybrid_from_predictions(
                        orig_rgb, v52_net, v49_neural["micro_preds_2x"],
                    )
                elif v52_checkpoint is not None:
                    v52_hyb = v52api.infer_v52_frontend(orig_rgb, mode="v52_hybrid", ckpt_path=v52_checkpoint)
                    _clear_mps_cache()
                else:
                    v52_hyb = _get_v52_bundle(orig_rgb, mode="v52_hybrid", shared_cache=shared_cache)
                svg_fe_hyb = td_p / "fe_v52hyb.svg"
                jobs.append((v52_hyb["preds_rust"], svg_fe_hyb))

            _vectorize_candidates(jobs, w1x, h1x)
            if pair_cache is not None and not fixed_hit:
                pair_cache["v49_svg"] = svg_fe_v49.read_bytes()

            _enforce_v53_svg_hygiene(svg_fe_v49)
            m_v49 = _quick_raster_metrics(svg_fe_v49, orig_rgb)
            gs_v49 = si.audit_vector_integrity(svg_fe_v49, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)

            _enforce_v53_svg_hygiene(svg_fe_aug)
            m_aug = _quick_raster_metrics(svg_fe_aug, orig_rgb)
            gs_aug = si.audit_vector_integrity(svg_fe_aug, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)

            # Multi-axis frontend selector (lower MAE, higher pore_recall, ZERO cracks/ShMis/ghost_orbs)
            chosen_base_svg = svg_fe_v49
            chosen_neural = {
                "preds_v49": v49_neural["preds_v49"],
                "frontend_maps": aug_pack["frontend_maps"],  # always carry V52 intrinsic/cval/unc maps
                "obj_preds_2x": obj_p_aug,
            }
            frontend_chosen = "v49_fused"
            best_m = m_v49

            aug_safe = gs_aug.passed_all and (gs_aug.sh_mis == 0) and ((gs_aug.crack_px or 0) == 0) and (m_aug["ghost_orb_suspects"] <= m_v49["ghost_orb_suspects"])
            aug_better = aug_safe and (
                (m_aug["mae"] < m_v49["mae"] - 0.008 and m_aug["pore_recall"] >= m_v49["pore_recall"] - 0.01)
                or (m_aug["pore_recall"] > m_v49["pore_recall"] + 0.025 and m_aug["mae"] <= m_v49["mae"] + 0.025)
            )
            if aug_better:
                chosen_base_svg = svg_fe_aug
                chosen_neural["preds_v49"] = preds_aug
                frontend_chosen = "v49_fused_plus_v52_cval_pore"
                best_m = m_aug
                all_decisions.append(si.DecisionEntry(
                    stage="V53D_adaptive_frontend",
                    obj_id="GLOBAL_FRONTEND",
                    action="select_v49_plus_v52_aug",
                    reason=f"accepted:mae_{m_v49['mae']:.4f}->{m_aug['mae']:.4f},poreR_{m_v49['pore_recall']:.3f}->{m_aug['pore_recall']:.3f}",
                    accepted=True,
                    metrics_before={"mae": m_v49["mae"], "pore_recall": m_v49["pore_recall"]},
                    metrics_after={"mae": m_aug["mae"], "pore_recall": m_aug["pore_recall"]},
                ))
            else:
                rb_r = (
                    f"rollback:v52_aug_guardrail:{gs_aug.vetoes}"
                    if not aug_safe
                    else f"rollback:v52_aug_no_gain(dmae={m_aug['mae']-m_v49['mae']:+.4f},dpore={m_aug['pore_recall']-m_v49['pore_recall']:+.3f})"
                )
                all_decisions.append(si.DecisionEntry(
                    stage="V53D_adaptive_frontend",
                    obj_id="GLOBAL_FRONTEND",
                    action="keep_v49_fused",
                    reason=rb_r,
                    accepted=False,
                    metrics_before={"mae": m_v49["mae"], "pore_recall": m_v49["pore_recall"]},
                    metrics_after={"mae": m_aug["mae"], "pore_recall": m_aug["pore_recall"]},
                ))
                rollback_reasons[rb_r] += 1

            if test_hybrid:
                _enforce_v53_svg_hygiene(svg_fe_hyb)
                m_hyb = _quick_raster_metrics(svg_fe_hyb, orig_rgb)
                gs_hyb = si.audit_vector_integrity(svg_fe_hyb, orig_rgb, run_topology=True, max_focal_ratio=MAX_SAFE_FOCAL_AUDIT, max_crack_px=0)
                hyb_safe = gs_hyb.passed_all and (gs_hyb.sh_mis == 0) and ((gs_hyb.crack_px or 0) == 0) and (m_hyb["ghost_orb_suspects"] <= best_m["ghost_orb_suspects"])
                # Admit V52_hybrid ONLY when it strictly wins MAE without statistically significant pore loss
                # (same >= 2-pore statistical guard used across V51/V46/V50), or wins pores massively!
                hyb_pore_drop = best_m["pore_recall"] - m_hyb["pore_recall"]
                hyb_pore_ok = (hyb_pore_drop <= 0.015) or (hyb_pore_drop * best_m["ref_pore_count"] < 1.8)
                hyb_better = hyb_safe and (
                    (m_hyb["mae"] < best_m["mae"] - 0.015 and hyb_pore_ok)
                    or (m_hyb["pore_recall"] > best_m["pore_recall"] + 0.05 and m_hyb["mae"] <= best_m["mae"] + 0.02)
                )
                if hyb_better:
                    chosen_base_svg = svg_fe_hyb
                    fmaps_h = dict(v52_hyb["frontend_maps"])
                    fmaps_h["v49_micro_pore_prob"] = fmaps_h.get("micro_pore")
                    fmaps_h["v49_thin_filament_prob"] = fmaps_h.get("thin_stroke")
                    fmaps_h["v49_faint_rim_prob"] = fmaps_h.get("faint_rim")
                    chosen_neural = {
                        "preds_v49": v52_hyb["preds_rust"],
                        "frontend_maps": fmaps_h,
                        "obj_preds_2x": obj_p_aug,
                    }
                    frontend_chosen = "v52_hybrid_zero_v2"
                    best_m = m_hyb
                    all_decisions.append(si.DecisionEntry(
                        stage="V53D_adaptive_frontend",
                        obj_id="GLOBAL_FRONTEND",
                        action="select_v52_hybrid",
                        reason=f"accepted:mae={m_hyb['mae']:.4f},poreR={m_hyb['pore_recall']:.3f},crk=0",
                        accepted=True,
                    ))
                else:
                    rb_h = f"rollback:v52_hybrid_trails_base(dmae={m_hyb['mae']-best_m['mae']:+.4f},dpore={m_hyb['pore_recall']-best_m['pore_recall']:+.3f},crk={gs_hyb.crack_px})"
                    all_decisions.append(si.DecisionEntry(
                        stage="V53D_adaptive_frontend",
                        obj_id="GLOBAL_FRONTEND",
                        action="reject_v52_hybrid",
                        reason=rb_h,
                        accepted=False,
                    ))
                    rollback_reasons[rb_h] += 1

            stage_timings["adaptive_frontend_select"] = round(time.perf_counter() - t0, 3)
            stage_details["frontend_select"] = {
                "chosen": frontend_chosen,
                "v49_mae": m_v49["mae"],
                "aug_mae": m_aug["mae"],
                "v49_poreR": m_v49["pore_recall"],
                "aug_poreR": m_aug["pore_recall"],
                **aug_pack["aug_stats"],
            }

            # V49C object reconstruction on chosen clean base SVG
            s_v49c = td_p / "s1_v49c.svg"
            t0 = time.perf_counter()
            res_v49 = v49obj.run_v49(
                ctx,
                variant="v49c_base_detail",
                frontend_mode=frontend_chosen,
                out_svg=s_v49c,
                run_topology=True,
                precomputed_neural=chosen_neural,
                precomputed_base_svg=chosen_base_svg,
            )
            _enforce_v53_svg_hygiene(s_v49c)
            stage_timings["v49c_object_redraw"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v49.objects_modified
            objects_rolled_back += res_v49.objects_rolled_back
            _collect_decisions(res_v49.decisions)
            stage_details["v49c"] = res_v49.extra_metrics

            # Adaptive V51 curve fairing (tighter MAE cap on crisp flat schematics or dark-ink cel art)
            v51_cap = 0.055 if (profile == "crisp_flat_or_schematic" or scene_diagnostics["dark_ink_frac"] >= 0.08) else 0.085
            s_v51 = td_p / "s2_v51.svg"
            t0 = time.perf_counter()
            res_v51, ok_v51, rb_v51 = _run_v51_guarded(
                ctx, s_v49c, s_v51, max_global_mae_delta=v51_cap,
                refit_cache=pair_cache.setdefault("refit", {}) if pair_cache is not None else None,
            )
            stage_timings["v51_adaptive"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v51.objects_modified
            objects_rolled_back += res_v51.objects_rolled_back
            _collect_decisions(res_v51.decisions)
            stage_details["v51"] = {"accepted": ok_v51, "mae_cap": v51_cap, "rollback_reason": rb_v51, **res_v51.extra_metrics}

            # Adaptive V46 layering (stricter MAE & pore gate on crisp/high-uncertainty scenes)
            v46_mae_cap = 0.06 if profile == "crisp_flat_or_schematic" else 0.12
            v46_pore_cap = 0.025 if profile == "crisp_flat_or_schematic" else 0.040
            s_v46 = td_p / "s3_v46.svg"
            t0 = time.perf_counter()
            ok_v46, det_v46, dec_v46 = _run_v46_guarded(
                ctx, s_v51, s_v46, max_mae_increase=v46_mae_cap, max_pore_drop=v46_pore_cap
            )
            stage_timings["v46_adaptive"] = round(time.perf_counter() - t0, 3)
            _collect_decisions(dec_v46)
            if not ok_v46:
                objects_rolled_back += 1
            stage_details["v46"] = det_v46

            # Adaptive V50 continuous shading using V52's superior intrinsic maps + profile-tuned V50Config!
            if profile == "crisp_flat_or_schematic":
                v50_cfg = v50sh.V50Config(
                    max_focal_ratio=0.76,
                    flat_orig_de_p90=3.20,
                    flat_luma_std=1.90,
                    hl_max_peak_alpha=0.34,
                    shd_max_peak_alpha=0.22,
                    shd_high_luma_max_alpha=0.16,
                    exact_max_hole_drift=1.5,
                )
            elif profile == "rich_3d_shaded_illustration":
                v50_cfg = v50sh.V50Config(
                    max_focal_ratio=0.76,
                    flat_orig_de_p90=2.25,
                    flat_luma_std=1.40,
                    hl_max_peak_alpha=0.46,
                    shd_max_peak_alpha=0.30,
                    shd_high_luma_max_alpha=0.20,
                    exact_max_hole_drift=2.0,
                )
            else:
                v50_cfg = v50sh.V50Config(
                    max_focal_ratio=0.76,
                    flat_orig_de_p90=2.65,
                    flat_luma_std=1.60,
                    hl_max_peak_alpha=0.40,
                    shd_max_peak_alpha=0.26,
                    shd_high_luma_max_alpha=0.18,
                    exact_max_hole_drift=1.8,
                )

            t0 = time.perf_counter()
            res_v50, ok_v50, rb_v50 = _run_v50_guarded(
                ctx,
                s_v46,
                out_p,
                mode="v50_all",
                cfg=v50_cfg,
                maps_2x=v52_net["maps_2x"],
                strict_pareto=(profile == "crisp_flat_or_schematic"),
            )
            stage_timings["v50_adaptive"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v50.objects_modified
            objects_rolled_back += res_v50.objects_rolled_back
            _collect_decisions(res_v50.decisions)
            stage_details["v50"] = {
                "accepted": ok_v50,
                "rollback_reason": rb_v50,
                "scene_profile": profile,
                "maps_source": "v52_net",
                "delta_mae": res_v50.extra_metrics.get("delta_mae"),
            }

        # ===================================================================
        # Route 5: v53e (`Conservative_Pareto`)
        #   Strictly Pareto-guarded stack enforcing zero-regression floor
        #   across complex 3D illustrations AND crisp scientific diagrams!
        # ===================================================================
        elif route == "v53e":
            frontend_chosen = "v49_fused_pareto"
            t0 = time.perf_counter()
            v52_net = _get_v52_bundle(orig_rgb, mode="v52_net", shared_cache=shared_cache)
            v49_neural = _get_v49_neural(img_p, mode="v49_fused", shared_cache=shared_cache)
            scene_diagnostics = analyze_scene_v52(orig_rgb, v52_net["frontend_maps"])
            profile = scene_diagnostics["scene_profile"]
            stage_timings["v49_and_v52_frontends"] = round(time.perf_counter() - t0, 3)

            s_v49c = td_p / "s1_v49c.svg"
            t0 = time.perf_counter()
            res_v49 = v49obj.run_v49(
                ctx,
                variant="v49c_base_detail",
                frontend_mode="v49_fused",
                out_svg=s_v49c,
                run_topology=True,
                precomputed_neural=v49_neural,
            )
            _enforce_v53_svg_hygiene(s_v49c)
            stage_timings["v49c_object_redraw"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v49.objects_modified
            objects_rolled_back += res_v49.objects_rolled_back
            _collect_decisions(res_v49.decisions)
            stage_details["v49c"] = res_v49.extra_metrics

            # Tight-MAE V51_all (<= 0.048 MAE drift; falls back cleanly to handle-only G1/G2 + crack repair!)
            s_v51 = td_p / "s2_v51_pareto.svg"
            t0 = time.perf_counter()
            res_v51, ok_v51, rb_v51 = _run_v51_guarded(
                ctx, s_v49c, s_v51, max_global_mae_delta=0.048, max_pore_drop=0.025
            )
            stage_timings["v51_pareto"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v51.objects_modified
            objects_rolled_back += res_v51.objects_rolled_back
            _collect_decisions(res_v51.decisions)
            stage_details["v51"] = {"accepted": ok_v51, "rollback_reason": rb_v51, **res_v51.extra_metrics}

            # Strict-Pareto V46 gate (keeps V46 only when zero crack/ShMis, dMAE <= +0.035, pore drop <= 0.020)
            s_v46 = td_p / "s3_v46_pareto.svg"
            t0 = time.perf_counter()
            ok_v46, det_v46, dec_v46 = _run_v46_guarded(
                ctx, s_v51, s_v46, max_mae_increase=0.035, max_pore_drop=0.020
            )
            stage_timings["v46_pareto"] = round(time.perf_counter() - t0, 3)
            _collect_decisions(dec_v46)
            if not ok_v46:
                objects_rolled_back += 1
            stage_details["v46"] = det_v46

            # Strict-Pareto V50 shading (v50a on flat schematics to prevent any overlay artifacts; v50_all w/ v52 maps on 3D)
            v50_mode = "v50a" if profile == "crisp_flat_or_schematic" else "v50_all"
            v50_cfg = v50sh.V50Config(
                max_focal_ratio=0.76,
                flat_orig_de_p90=3.00 if profile == "crisp_flat_or_schematic" else 2.35,
                flat_luma_std=1.80 if profile == "crisp_flat_or_schematic" else 1.45,
                hl_max_peak_alpha=0.38,
                shd_max_peak_alpha=0.24,
                shd_high_luma_max_alpha=0.16,
                exact_max_hole_drift=1.5,
            )
            t0 = time.perf_counter()
            res_v50, ok_v50, rb_v50 = _run_v50_guarded(
                ctx,
                s_v46,
                out_p,
                mode=v50_mode,
                cfg=v50_cfg,
                maps_2x=v52_net["maps_2x"],
                strict_pareto=True,
            )
            stage_timings["v50_pareto"] = round(time.perf_counter() - t0, 3)
            objects_modified += res_v50.objects_modified
            objects_rolled_back += res_v50.objects_rolled_back
            _collect_decisions(res_v50.decisions)
            stage_details["v50"] = {
                "accepted": ok_v50,
                "mode": v50_mode,
                "rollback_reason": rb_v50,
                "delta_mae": res_v50.extra_metrics.get("delta_mae"),
            }

    # Final mandatory defense-in-depth hygiene & strict guardrail audit (`focal <= 0.78r`, `ShMis=0`, `crack_px=0`)
    t0 = time.perf_counter()
    final_hyg = _enforce_v53_svg_hygiene(out_p, max_focal_ratio=MAX_SAFE_FOCAL_EMIT)
    gs_final = si.audit_vector_integrity(
        out_p,
        orig_rgb,
        run_topology=True,
        max_focal_ratio=MAX_SAFE_FOCAL_AUDIT,
        max_crack_px=0,
    )
    if (gs_final.crack_px or 0) > 0 and gs_final.sh_mis == 0:
        _repair_cracks_minimal(out_p, orig_rgb)
        gs_final = si.audit_vector_integrity(
            out_p,
            orig_rgb,
            run_topology=True,
            max_focal_ratio=MAX_SAFE_FOCAL_AUDIT,
            max_crack_px=0,
        )
    stage_timings["final_guardrail_audit"] = round(time.perf_counter() - t0, 3)

    elapsed_sec = round(time.perf_counter() - t_total0, 3)

    # Keep structured decision log concise and fully auditable (all rollbacks + representative accepted decisions)
    rb_entries = [d.to_dict() for d in all_decisions if not d.accepted]
    acc_entries = [d.to_dict() for d in all_decisions if d.accepted]
    per_object_decisions = acc_entries[:80] + rb_entries[:80]

    log_payload: dict[str, Any] = {
        "schema": "artisan_v_v53_decision_log_v1",
        "route": route,
        "route_name": ROUTE_INFO[route]["name"],
        "stage_order": ROUTE_INFO[route]["stage_order"],
        "input_image": str(img_p),
        "output_svg": str(out_p),
        "svg_sha256": si.sha256_file(out_p),
        "svg_bytes": int(out_p.stat().st_size),
        "elapsed_sec": elapsed_sec,
        "stage_timings": stage_timings,
        "frontend_chosen": frontend_chosen,
        "scene_diagnostics": scene_diagnostics,
        "objects_modified": int(objects_modified),
        "objects_rolled_back": int(objects_rolled_back),
        "n_decisions_total": len(all_decisions),
        "n_decisions_accepted": len(acc_entries),
        "n_decisions_rolled_back": len(rb_entries),
        "per_object_decisions": per_object_decisions,
        "rollback_reasons": dict(rollback_reasons),
        "stage_details": stage_details,
        "final_hygiene": final_hyg,
        "guardrail_status": gs_final.to_dict(),
    }

    if decision_log_path is not None:
        dlp = Path(decision_log_path)
        dlp.parent.mkdir(parents=True, exist_ok=True)
        dlp.write_text(json.dumps(log_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return log_payload


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Project Artisan V — V53 Unified Interface & Adaptive Fusion Engine"
    )
    ap.add_argument(
        "--route",
        required=True,
        choices=list(VALID_V53_ROUTES),
        help="Fusion route: v53a|v53b|v53c|v53d|v53e",
    )
    ap.add_argument("--input", required=True, type=Path, help="Input raster PNG path")
    ap.add_argument("--output", required=True, type=Path, help="Output pure-vector SVG path")
    ap.add_argument(
        "--decision-log",
        default=None,
        type=Path,
        help="Optional structured JSON decision log output path",
    )
    args = ap.parse_args()

    payload = run_v53_route(
        route=args.route,
        input_png=args.input,
        output_svg=args.output,
        decision_log_path=args.decision_log,
    )
    gs = payload["guardrail_status"]
    summary = {
        "route": payload["route"],
        "route_name": payload["route_name"],
        "output_svg": payload["output_svg"],
        "svg_sha256": payload["svg_sha256"][:16],
        "elapsed_sec": payload["elapsed_sec"],
        "frontend_chosen": payload["frontend_chosen"],
        "objects_modified": payload["objects_modified"],
        "objects_rolled_back": payload["objects_rolled_back"],
        "rollback_reasons": payload["rollback_reasons"],
        "passed_all": gs["passed_all"],
        "pure_vector": gs["pure_vector"],
        "sh_mis": gs["sh_mis"],
        "crack_px": gs["crack_px"],
        "clip_ok": gs["clip_ok"],
        "focal_ok": gs["focal_ok"],
        "max_focal_ratio": gs["max_focal_ratio"],
        "vetoes": gs["vetoes"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if gs["passed_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
