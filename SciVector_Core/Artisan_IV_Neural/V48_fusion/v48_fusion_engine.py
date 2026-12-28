#!/usr/bin/env python3
"""V48 Multi-Route Neural-Vector Fusion Engine (`V48A`–`V48F`).

Project Artisan IV — Section 12: Clean, Modular, Deterministic CLI & Python API
supporting ANY arbitrary input scientific figure (zero filename/coord/color hardcoding,
zero `<image>`, zero Base64, zero `<feGaussianBlur>`, zero pixel-rect mosaics).

6 Fusion Routes (`--route`):
  - `v48a` (Geometry First) : V41U_safe -> V42A2 -> V43_all (handle-only <2k) -> V46 layering
  - `v48b` (Neural First)   : V41U_safe -> V42A2 -> V42B (affinity + crystal guard) -> V42C (hierarchical + crystal guard)
  - `v48c` (Material First) : V2 -> V42A2 -> V44_all -> V45_all (gentle shadow cap) -> V47_grad_only
  - `v48d` (Artist Hybrid)  : V41U_safe -> V42A2 -> V42B -> V43_all -> V46 -> V45_all (gentle shadow) -> V47_grad_only
  - `v48e` (Adaptive Router): V41B.uncertainty + V41C.material_type + geometry diagnostics adaptively
                              routing frontend, per-pair V42B tau, V43 vertex freedom, V46 layering,
                              and per-object V45/V47 shading with automatic rollback & decision log JSON!
  - `v48f` (Conservative)   : V2 -> V42A2 -> V42B (conservative tau=0.72 + crystal guard)
                              -> V45 (conservative gentle shadow) -> V47_grad_only (strict floor)

CLI usage:
  python v48_fusion_engine.py --route v48d --input fig.png --output out.svg [--meta-json meta.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
A4_ROOT = THIS_DIR.parent
CORE_ROOT = A4_ROOT.parent
V45_DIR = A4_ROOT / "V45_surface" / "V45_reconstruction"
for _p in (str(THIS_DIR), str(CORE_ROOT), str(V45_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.topology_audit import render_svg_to_rgb  # noqa: E402
from v48_frontend import (  # noqa: E402
    compute_shared_neural_bundle,
    make_adaptive_v41u_safe_preds,
    run_rust_v42a2,
    sha256_file,
)
from v48_stage_wrappers import (  # noqa: E402
    audit_v48_compliance,
    ensure_unique_svg_ids,
    run_v42b_safe,
    run_v42c_safe,
    run_v43_safe,
    run_v44_safe,
    run_v45_gentle,
    run_v46_safe,
    run_v47_grad_safe,
    sanitize_v48_final_svg,
)

VALID_ROUTES = ("v48a", "v48b", "v48c", "v48d", "v48e", "v48f")

ROUTE_META: dict[str, dict[str, Any]] = {
    "v48a": {
        "name": "V48A_Geometry_First",
        "frontend": "v4",
        "description": "V41U_safe -> V42A2 -> V43_all (<2k handle-only guard) -> V46 occlusion/object layering",
    },
    "v48b": {
        "name": "V48B_Neural_First",
        "frontend": "v4",
        "description": "V41U_safe -> V42A2 -> V42B learned affinity (+ crystal guard) -> V42C hierarchical objects",
    },
    "v48c": {
        "name": "V48C_Material_First",
        "frontend": "v2",
        "description": "V2 -> V42A2 -> V44_all continuous 2D shading -> V45_all (gentle shadow cap) -> V47_grad_only",
    },
    "v48d": {
        "name": "V48D_Artist_Hybrid",
        "frontend": "v4",
        "description": "V41U_safe -> V42A2 -> V42B -> V43_all -> V46 layering -> V45_all (gentle shadow) -> V47_grad_only",
    },
    "v48e": {
        "name": "V48E_Adaptive_Router",
        "frontend": "v4",
        "description": "Adaptive V41B.uncertainty + V41C.material_type scene & per-object router with rollback log",
    },
    "v48f": {
        "name": "V48F_Conservative",
        "frontend": "v2",
        "description": "V2 -> V42A2 -> V42B conservative (tau=0.72) -> V45 conservative (gentle shadow) -> V47_grad_only",
    },
}


def _set_deterministic_seeds() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)


def _compute_mae_vs_orig(svg_path: Path, orig_rgb: np.ndarray) -> float:
    ren = render_svg_to_rgb(svg_path, scale=1.0, background="#ffffff", seam_fix=False)
    if ren.shape[:2] != orig_rgb.shape[:2]:
        import cv2
        ren = cv2.resize(ren, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.mean(np.abs(orig_rgb.astype(np.float32) - ren.astype(np.float32))))


def _analyze_scene_for_v48e(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute general image-level neural diagnostics from V41B + V41C + V2 for V48E routing."""
    nm = bundle["neural_maps"]
    mat = nm.material_type  # 0:bg, 1:flat, 2:linear_grad, 3:radial_3d, 4:tubular, 5:translucent, 6:cavity_ao
    unc = nm.uncertainty
    shg = nm.shading_grad_mask
    alp = nm.alpha_mask

    fg = mat != 0
    n_fg = int(fg.sum())
    if n_fg < 100:
        fg = np.ones_like(mat, dtype=bool)
        n_fg = int(fg.size)

    counts = {
        "bg": int((mat == 0).sum()),
        "flat": int((mat == 1).sum()),
        "linear_grad": int((mat == 2).sum()),
        "radial_3d": int((mat == 3).sum()),
        "tubular": int((mat == 4).sum()),
        "translucent": int((mat == 5).sum()),
        "cavity_ao": int((mat == 6).sum()),
    }
    fracs = {k: round(counts[k] / float(max(1, n_fg)), 4) for k in counts if k != "bg"}
    frac_3d = round(fracs["linear_grad"] + fracs["radial_3d"] + fracs["tubular"] + fracs["cavity_ao"], 4)
    frac_flat = fracs["flat"]
    frac_translucent = fracs["translucent"]

    fg_unc = unc[fg]
    fg_mean_unc = round(float(np.mean(fg_unc)), 4)
    fg_p90_unc = round(float(np.percentile(fg_unc, 90)), 4)
    fg_mean_shg = round(float(np.mean(shg[fg])), 4)
    fg_trans_alpha = round(float(np.mean((alp[fg] > 0.08) & (alp[fg] < 0.88))), 4)

    # Disagreement between V2 and V41U outside smooth 3D shading -> indicates subtle flat/translucent rims
    v2_b = bundle["preds_v2"]["eff_boundary"]
    v41_b = bundle["preds_v41u_raw"]["eff_boundary"]
    shg_2x = bundle["preds_v41u_raw"]["v41b_sidecar"]["shading_grad_mask"]
    faint_disagree = round(
        float(np.mean((v2_b > 0.45) & (v41_b < 0.15) & (shg_2x < 0.36))),
        5,
    )

    # Classify scene profile (purely from neural signals, zero hardcoding!)
    if (frac_flat >= 0.55 and fg_mean_shg < 0.16) or fg_mean_unc >= 0.28 or (faint_disagree >= 0.008 and fg_mean_shg < 0.18):
        profile = "high_precision_diagram_or_uncertain"
    elif frac_3d >= 0.35 and fg_mean_shg >= 0.16 and fg_mean_unc < 0.24:
        profile = "rich_3d_organic_shaded"
    else:
        profile = "mixed_scientific_illustration"

    return {
        "scene_profile": profile,
        "fg_pixel_count": n_fg,
        "fg_material_fracs": fracs,
        "frac_3d_shaded": frac_3d,
        "frac_flat": frac_flat,
        "frac_translucent": frac_translucent,
        "fg_mean_uncertainty": fg_mean_unc,
        "fg_p90_uncertainty": fg_p90_unc,
        "fg_mean_shading_grad": fg_mean_shg,
        "fg_translucent_alpha_frac": fg_trans_alpha,
        "v2_vs_v41u_faint_disagree": faint_disagree,
    }


def _run_v48e_adaptive_surface_and_grad(
    img_path: Path,
    in_svg: Path,
    out_svg: Path,
    orig_rgb: np.ndarray,
    bundle: dict[str, Any],
    scene_diag: dict[str, Any],
) -> dict[str, Any]:
    """Per-object confidence-routed V45 (gentle shadow) + V47_grad_only with explicit decision log."""
    import v45_surface_25d as v45
    from v45a_surface_field import analyze_document_surface_fields
    from v45_neural_io import inspect_base_svg_elements
    from material_engine.geometry_frontend import extract_region_graph_from_svg
    from v48_stage_wrappers import _gentle_v45c_shadow_cap

    t0 = time.perf_counter()
    nm = bundle["neural_maps"]
    profile = scene_diag["scene_profile"]
    is_conservative_scene = profile == "high_precision_diagram_or_uncertain"

    with tempfile.TemporaryDirectory(prefix="v48e_adapt_") as td:
        td_p = Path(td)
        id_svg = td_p / "in_ids.svg"
        ensure_unique_svg_ids(in_svg, id_svg)
        base_svg_text = id_svg.read_text(encoding="utf-8", errors="replace")

        # Pre-inspect per-object neural fields so every object gets an explicit routing decision!
        doc = extract_region_graph_from_svg(id_svg, orig_rgb)
        elem_meta = inspect_base_svg_elements(base_svg_text)
        scene_light, fields, scene_summary = analyze_document_surface_fields(
            doc=doc,
            orig_rgb=orig_rgb,
            neural=nm,
            elem_meta_map=elem_meta,
            flat_guard_de_p90=2.8,
            min_dim_px=4,
        )

        # Build explicit per-object routing decisions based on V41B.uncertainty + V41C.material_type + 3D conf
        route_counts = {
            "v45_full_25d_gentle": 0,
            "v45_base_grad_only": 0,
            "v47_diff_grad_candidate": 0,
            "preserve_protected": 0,
        }
        object_decisions: list[dict[str, Any]] = []
        # Store per-region max-overlay permission for adaptive routing inside V45
        overlay_allowed_ids: set[str] = set()
        v45_eligible_ids: set[str] = set()

        for r in doc.regions:
            sf = fields[r.region_id]
            unc_r = float(sf.mean_uncertainty)
            gcls = str(sf.geometry_class)
            conf3d = float(sf.flat_vs_3d_conf)

            if sf.is_protected or gcls == "flat" or r.area < 24 or min(r.width, r.height) < 4:
                decision = "preserve_protected"
                reason = "protected_or_flat_or_tiny"
            elif unc_r > (0.50 if is_conservative_scene else 0.62):
                decision = "preserve_protected"
                reason = f"high_uncertainty({unc_r:.2f})"
            elif gcls in ("radial_3d", "tubular", "cell_dome", "cavity_ao") and unc_r <= (0.38 if is_conservative_scene else 0.48) and conf3d >= 0.30:
                decision = "v45_full_25d_gentle"
                reason = f"{gcls}_confident_3d(unc={unc_r:.2f},c3d={conf3d:.2f})"
                v45_eligible_ids.add(r.region_id)
                overlay_allowed_ids.add(r.region_id)
            elif unc_r <= (0.48 if is_conservative_scene else 0.58) and sf.base_mae >= 1.8:
                decision = "v45_base_grad_only"
                reason = f"{gcls}_moderate_conf_base_only(unc={unc_r:.2f})"
                v45_eligible_ids.add(r.region_id)
            else:
                decision = "v47_diff_grad_candidate"
                reason = f"light_polish_only(mae={sf.base_mae:.2f},unc={unc_r:.2f})"

            route_counts[decision] += 1
            if len(object_decisions) < 80 or decision in ("v45_full_25d_gentle", "v45_base_grad_only"):
                object_decisions.append({
                    "region_id": r.region_id,
                    "area_px": int(r.area),
                    "geometry_class": gcls,
                    "mean_uncertainty": round(unc_r, 3),
                    "flat_vs_3d_conf": round(conf3d, 3),
                    "base_mae": round(float(sf.base_mae), 3),
                    "routed_module": decision,
                    "reason": reason,
                })

        # Keep top 60 highest-impact object decisions in JSON so meta JSON stays crisp & readable
        object_decisions.sort(key=lambda d: (-d["area_px"] * max(0.5, d["base_mae"]), d["region_id"]))
        logged_decisions = object_decisions[:60]

        # Run V45 with per-object overlay gating + gentle shadow cap!
        import v45c_lighting_synthesis as v45c
        orig_synth = v45c.synthesize_v45c_lighting

        def _routed_synth(cand, region, sf, orig_rgb_a, bg_patch, neural_a, scene_light_a):
            if region.region_id not in overlay_allowed_ids:
                return cand, {"specular_ellipse": 0, "specular_ridge": 0, "contact_shadow": 0, "rim_bounce": 0}
            return orig_synth(cand, region, sf, orig_rgb_a, bg_patch, neural_a, scene_light_a)

        cfg = v45.V45Config(
            mode="v45_all",
            max_me_specialist_regions=20 if is_conservative_scene else 24,
            min_mae_gain_fast=0.14 if is_conservative_scene else 0.10,
            min_mae_gain_exact=0.10 if is_conservative_scene else 0.07,
            uncertainty_margin_scale=0.36 if is_conservative_scene else 0.30,
            max_uncertainty_for_overlays=0.40 if is_conservative_scene else 0.50,
            min_3d_conf_for_overlays=0.34 if is_conservative_scene else 0.30,
            auto_infer_sidecars=False,
        )

        v45_svg = td_p / "after_v45.svg"
        v45c.synthesize_v45c_lighting = _routed_synth
        try:
            with _gentle_v45c_shadow_cap(
                max_shadow_alpha=0.30 if is_conservative_scene else 0.34,
                high_luma_thresh=75.0,
                high_luma_max_alpha=0.22 if is_conservative_scene else 0.24,
                high_luma_min_gain=0.48,
            ) as cap_stats:
                res_v45 = v45.reconstruct_surface_25d(
                    img_path=img_path,
                    base_svg_path=id_svg,
                    output_svg_path=v45_svg,
                    mode="v45_all",
                    config=cfg,
                    parsed_doc=doc,
                    orig_rgb=orig_rgb,
                    neural_maps=nm,
                )
        finally:
            v45c.synthesize_v45c_lighting = orig_synth

        # Follow with fast differentiable gradient-only polish on remaining faces
        res_v47 = run_v47_grad_safe(
            in_svg=v45_svg,
            img_path=img_path,
            out_svg=out_svg,
            max_objects=160 if is_conservative_scene else 200,
            steps=18 if is_conservative_scene else 20,
            allow_promote_grad=not is_conservative_scene,
        )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "per_object_route_counts": route_counts,
        "shadow_cap_stats": cap_stats,
        "v45_stats": res_v45["stats"],
        "v47_stats": {
            "accepted": res_v47["object_stats"]["accepted"],
            "promoted_grads": res_v47["object_stats"]["promoted_grads"],
            "fixed_dips": res_v47["object_stats"]["fixed_dips"],
            "rolled_back": res_v47["object_stats"]["rolled_back"],
            "total_sec": res_v47["total_sec"],
        },
        "per_object_decisions_sample": logged_decisions,
    }


def run_v48_route(
    route: str,
    input_png: Path | str,
    output_svg: Path | str,
    meta_json: Path | str | None = None,
    shared_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one of the 6 V48 Fusion Routes (`v48a`–`v48f`) on ANY input image."""
    route = route.strip().lower()
    if route not in VALID_ROUTES:
        raise ValueError(f"Unsupported V48 route {route!r}; expected one of {VALID_ROUTES}")

    _set_deterministic_seeds()
    img_p = Path(input_png)
    out_p = Path(output_svg)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    t_all0 = time.perf_counter()
    bundle_was_shared = shared_bundle is not None
    bundle = shared_bundle if shared_bundle is not None else compute_shared_neural_bundle(img_p)

    orig_rgb = bundle["rgb_1x"]
    w1x, h1x = bundle["w1x"], bundle["h1x"]
    nm = bundle["neural_maps"]
    v2_ctx = bundle["v2_ctx_1x"]

    # Honest single-image neural time attribution (even when bundle is shared across routes in competition!)
    if route in ("v48c", "v48f"):
        # V2 frontend + V41B/C sidecars for V45
        attributed_neural_s = bundle["timings_s"]["total_neural_s"]
    elif route in ("v48a", "v48b"):
        # V41U_safe = V41U + V2
        attributed_neural_s = bundle["timings_s"]["total_neural_s"]
    else:
        attributed_neural_s = bundle["timings_s"]["total_neural_s"]

    stage_log: list[dict[str, Any]] = []
    routing_decision_log: dict[str, Any] | None = None
    t_pipe0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"v48_{route}_") as td:
        td_p = Path(td)

        if route == "v48a":
            # V48A (Geometry First): V41U_safe -> V42A2 -> V43_all (<2k handle-only) -> V46 layering
            s1 = td_p / "s1_v42a2.svg"
            st1 = run_rust_v42a2(bundle["preds_v41u_safe"], w1x, h1x, s1)
            stage_log.append({"stage": "v41u_safe_v42a2", "wall_s": st1["rust_wall_s"], "rust_stats": st1["rust_stats"]})

            s2 = td_p / "s2_v43.svg"
            st2 = run_v43_safe(s1, img_p, s2, b_steps=55, simple_anchor_thresh=2000)
            stage_log.append({
                "stage": "v43_all_safe",
                "wall_s": st2["total_sec"],
                "n_anchors_init": st2["n_anchors_init"],
                "handle_only_mode": st2["handle_only_mode"],
                "final_segs": st2["final_segs"],
            })

            st3 = run_v46_safe(s2, out_p, normalize_antiseam=False)
            stage_log.append({
                "stage": "v46_layers",
                "wall_s": st3["wrapper_runtime_s"],
                "reordered_pairs": st3["reordered_occlusion_pairs"],
                "completions_total": st3["completions"]["total"],
                "scene_graph": st3["scene_graph"],
            })

        elif route == "v48b":
            # V48B (Neural First): V41U_safe -> V42A2 -> V42B (affinity + crystal guard) -> V42C (hierarchical + crystal guard)
            s1 = td_p / "s1_v42a2.svg"
            st1 = run_rust_v42a2(bundle["preds_v41u_safe"], w1x, h1x, s1)
            stage_log.append({"stage": "v41u_safe_v42a2", "wall_s": st1["rust_wall_s"], "rust_stats": st1["rust_stats"]})

            s2 = td_p / "s2_v42b.svg"
            st2 = run_v42b_safe(s1, orig_rgb, s2, tau=0.65, crystal_guard=True, unwrap_for_downstream=False)
            stage_log.append({
                "stage": "v42b_affinity",
                "wall_s": st2["wrapper_runtime_s"],
                "clusters_accepted": st2["n_clusters_accepted"],
                "clusters_rolled_back": st2["n_clusters_rolled_back"],
                "crystal_pairs_blocked": st2["crystal_pairs_blocked"],
            })

            st3 = run_v42c_safe(img_p, s2, out_p, v2_ctx_1x=v2_ctx, crystal_guard=True)
            stage_log.append({
                "stage": "v42c_hierarchical",
                "wall_s": st3["wrapper_runtime_s"],
                "objects_accepted": st3["objects_accepted"],
                "objects_rolled_back": st3["objects_rolled_back"],
                "net_paths_eliminated": st3["net_paths_eliminated"],
                "crystal_candidates_guarded": st3["crystal_candidates_guarded"],
            })

        elif route == "v48c":
            # V48C (Material First): V2 -> V42A2 -> V44_all -> V45_all (gentle shadow cap) -> V47_grad_only
            s1 = td_p / "s1_v2_v42a2.svg"
            st1 = run_rust_v42a2(bundle["preds_v2"], w1x, h1x, s1)
            stage_log.append({"stage": "v2_v42a2", "wall_s": st1["rust_wall_s"], "rust_stats": st1["rust_stats"]})

            s2 = td_p / "s2_v44.svg"
            st2 = run_v44_safe(s1, img_p, s2, mode="v44_all", v2_ctx_1x=v2_ctx)
            stage_log.append({
                "stage": "v44_all",
                "wall_s": st2["wrapper_runtime_s"],
                "v44c": st2["v44c"],
                "counters": st2["counters"],
            })

            s3 = td_p / "s3_v45.svg"
            st3 = run_v45_gentle(
                img_p, s2, s3, orig_rgb=orig_rgb, neural_maps=nm,
                mode="v45_all", conservative=False, max_me_specialists=24,
                max_shadow_alpha=0.34, high_luma_max_alpha=0.24,
            )
            stage_log.append({
                "stage": "v45_all_gentle",
                "wall_s": st3["elapsed_s"],
                "accepted_final": st3["stats"]["accepted_final"],
                "v45c_surviving": st3["stats"]["v45c_surviving_layers"],
                "shadow_cap_stats": st3["shadow_cap_stats"],
            })

            st4 = run_v47_grad_safe(s3, img_p, out_p, max_objects=200, steps=20, allow_promote_grad=True)
            stage_log.append({
                "stage": "v47_grad_only",
                "wall_s": st4["wrapper_runtime_s"],
                "accepted": st4["object_stats"]["accepted"],
                "fixed_dips": st4["object_stats"]["fixed_dips"],
                "promoted_grads": st4["object_stats"]["promoted_grads"],
            })

        elif route == "v48d":
            # V48D (Artist Hybrid): V41U_safe -> V42A2 -> V42B -> V43_all -> V46 -> V45_all (gentle shadow) -> V47_grad_only
            s1 = td_p / "s1_v42a2.svg"
            st1 = run_rust_v42a2(bundle["preds_v41u_safe"], w1x, h1x, s1)
            stage_log.append({"stage": "v41u_safe_v42a2", "wall_s": st1["rust_wall_s"], "rust_stats": st1["rust_stats"]})

            s2 = td_p / "s2_v42b.svg"
            st2 = run_v42b_safe(s1, orig_rgb, s2, tau=0.65, crystal_guard=True, unwrap_for_downstream=True)
            stage_log.append({
                "stage": "v42b_affinity",
                "wall_s": st2["wrapper_runtime_s"],
                "clusters_accepted": st2["n_clusters_accepted"],
                "crystal_pairs_blocked": st2["crystal_pairs_blocked"],
            })

            s3 = td_p / "s3_v43.svg"
            st3 = run_v43_safe(s2, img_p, s3, b_steps=55, simple_anchor_thresh=2000)
            stage_log.append({
                "stage": "v43_all_safe",
                "wall_s": st3["total_sec"],
                "n_anchors_init": st3["n_anchors_init"],
                "handle_only_mode": st3["handle_only_mode"],
            })

            s4 = td_p / "s4_v46.svg"
            st4 = run_v46_safe(s3, s4, normalize_antiseam=False)
            stage_log.append({
                "stage": "v46_layers",
                "wall_s": st4["wrapper_runtime_s"],
                "reordered_pairs": st4["reordered_occlusion_pairs"],
                "completions_total": st4["completions"]["total"],
                "scene_graph": st4["scene_graph"],
            })

            s5 = td_p / "s5_v45.svg"
            st5 = run_v45_gentle(
                img_p, s4, s5, orig_rgb=orig_rgb, neural_maps=nm,
                mode="v45_all", conservative=False, max_me_specialists=24,
                max_shadow_alpha=0.34, high_luma_max_alpha=0.24,
            )
            stage_log.append({
                "stage": "v45_all_gentle",
                "wall_s": st5["elapsed_s"],
                "accepted_final": st5["stats"]["accepted_final"],
                "v45c_surviving": st5["stats"]["v45c_surviving_layers"],
                "shadow_cap_stats": st5["shadow_cap_stats"],
            })

            st6 = run_v47_grad_safe(s5, img_p, out_p, max_objects=200, steps=20, allow_promote_grad=True)
            stage_log.append({
                "stage": "v47_grad_only",
                "wall_s": st6["wrapper_runtime_s"],
                "accepted": st6["object_stats"]["accepted"],
                "fixed_dips": st6["object_stats"]["fixed_dips"],
                "promoted_grads": st6["object_stats"]["promoted_grads"],
            })

        elif route == "v48e":
            # V48E (Adaptive Confidence Router): V41B.uncertainty + V41C.material_type + geometry diagnostics
            scene_diag = _analyze_scene_for_v48e(bundle)
            profile = scene_diag["scene_profile"]

            # 1. Adaptive frontend routing (always stays on crack-free, crisp V41U_safe!)
            fe_preds = bundle["preds_v41u_safe"]
            if profile == "high_precision_diagram_or_uncertain":
                fe_choice = "v41u_safe_high_precision"
                tau_base = 0.72
                force_handle = True
            elif profile == "rich_3d_organic_shaded":
                fe_choice = "v41u_safe_organic_3d"
                tau_base = 0.64
                force_handle = False
            else:
                fe_choice = "v41u_safe_balanced"
                tau_base = 0.66
                force_handle = False

            s1 = td_p / "s1_v42a2.svg"
            st1 = run_rust_v42a2(fe_preds, w1x, h1x, s1)
            mae_s1 = _compute_mae_vs_orig(s1, orig_rgb)
            stage_log.append({"stage": fe_choice, "wall_s": st1["rust_wall_s"], "mae": round(mae_s1, 4)})

            # 2. Adaptive per-pair V42B unification (modulated by V41B.uncertainty & V41C.material_type)
            s2 = td_p / "s2_v42b.svg"
            st2 = run_v42b_safe(
                s1, orig_rgb, s2, tau=tau_base, crystal_guard=True,
                unwrap_for_downstream=True, neural_maps=nm, adaptive_tau=True,
            )
            mae_s2 = _compute_mae_vs_orig(s2, orig_rgb)
            v42b_rolled_back = False
            if mae_s2 > mae_s1 + 0.25:
                shutil.copy2(s1, s2)
                v42b_rolled_back = True
                mae_s2 = mae_s1
            stage_log.append({
                "stage": "v42b_adaptive",
                "wall_s": st2["wrapper_runtime_s"],
                "tau_base": tau_base,
                "clusters_accepted": st2["n_clusters_accepted"],
                "crystal_pairs_blocked": st2["crystal_pairs_blocked"],
                "adaptive_pairs_blocked": st2["adaptive_pairs_blocked"],
                "rolled_back_global": v42b_rolled_back,
                "mae": round(mae_s2, 4),
            })

            # 3. Adaptive V43 geometry fairing (handle-only on flat/uncertain/<2k-anchor scenes)
            s3 = td_p / "s3_v43.svg"
            st3 = run_v43_safe(
                s2, img_p, s3, b_steps=55, simple_anchor_thresh=2000,
                force_handle_only=force_handle,
            )
            mae_s3 = _compute_mae_vs_orig(s3, orig_rgb)
            v43_rolled_back = False
            if mae_s3 > mae_s2 + 0.30:
                shutil.copy2(s2, s3)
                v43_rolled_back = True
                mae_s3 = mae_s2
            stage_log.append({
                "stage": "v43_adaptive",
                "wall_s": st3["total_sec"],
                "handle_only_mode": st3["handle_only_mode"],
                "n_anchors_init": st3["n_anchors_init"],
                "rolled_back_global": v43_rolled_back,
                "mae": round(mae_s3, 4),
            })

            # 4. V46 artist layering & occlusion
            s4 = td_p / "s4_v46.svg"
            st4 = run_v46_safe(s3, s4, normalize_antiseam=False)
            mae_s4 = _compute_mae_vs_orig(s4, orig_rgb)
            v46_rolled_back = False
            if mae_s4 > mae_s3 + 0.25:
                shutil.copy2(s3, s4)
                v46_rolled_back = True
                mae_s4 = mae_s3
            stage_log.append({
                "stage": "v46_layers",
                "wall_s": st4["wrapper_runtime_s"],
                "reordered_pairs": st4["reordered_occlusion_pairs"],
                "completions_total": st4["completions"]["total"],
                "rolled_back_global": v46_rolled_back,
                "mae": round(mae_s4, 4),
            })

            # 5. Per-object confidence-routed V45 (gentle shadow) + V47_grad_only
            s5 = td_p / "s5_adapt_surf.svg"
            st5 = _run_v48e_adaptive_surface_and_grad(img_p, s4, s5, orig_rgb, bundle, scene_diag)
            mae_s5 = _compute_mae_vs_orig(s5, orig_rgb)
            surf_rolled_back = False
            if mae_s5 > mae_s4 + 0.15:
                shutil.copy2(s4, out_p)
                surf_rolled_back = True
                mae_s5 = mae_s4
            else:
                shutil.copy2(s5, out_p)
            stage_log.append({
                "stage": "v45_v47_adaptive_surface",
                "wall_s": st5["elapsed_s"],
                "per_object_route_counts": st5["per_object_route_counts"],
                "shadow_cap_stats": st5["shadow_cap_stats"],
                "rolled_back_global": surf_rolled_back,
                "mae": round(mae_s5, 4),
            })

            routing_decision_log = {
                "image": img_p.name,
                "scene_diagnostics": scene_diag,
                "frontend_decision": {
                    "selected": fe_choice,
                    "tau_base": tau_base,
                    "v43_force_handle_only": force_handle,
                },
                "global_rollbacks": {
                    "v42b": v42b_rolled_back,
                    "v43": v43_rolled_back,
                    "v46": v46_rolled_back,
                    "surface_v45_v47": surf_rolled_back,
                },
                "mae_trajectory": {
                    "after_v42a2": round(mae_s1, 4),
                    "after_v42b": round(mae_s2, 4),
                    "after_v43": round(mae_s3, 4),
                    "after_v46": round(mae_s4, 4),
                    "final": round(mae_s5, 4),
                },
                "per_object_route_counts": st5["per_object_route_counts"],
                "per_object_decisions_sample": st5["per_object_decisions_sample"],
            }

        elif route == "v48f":
            # V48F (Conservative): V2 -> V42A2 -> V42B conservative (tau=0.72) -> V45 conservative -> V47_grad_only
            s1 = td_p / "s1_v2_v42a2.svg"
            st1 = run_rust_v42a2(bundle["preds_v2"], w1x, h1x, s1)
            stage_log.append({"stage": "v2_v42a2", "wall_s": st1["rust_wall_s"], "rust_stats": st1["rust_stats"]})

            s2 = td_p / "s2_v42b_cons.svg"
            st2 = run_v42b_safe(s1, orig_rgb, s2, tau=0.72, crystal_guard=True, unwrap_for_downstream=False)
            stage_log.append({
                "stage": "v42b_conservative",
                "wall_s": st2["wrapper_runtime_s"],
                "clusters_accepted": st2["n_clusters_accepted"],
                "crystal_pairs_blocked": st2["crystal_pairs_blocked"],
            })

            s3 = td_p / "s3_v45_cons.svg"
            st3 = run_v45_gentle(
                img_p, s2, s3, orig_rgb=orig_rgb, neural_maps=nm,
                mode="v45_all", conservative=True, max_me_specialists=20,
                max_shadow_alpha=0.28, high_luma_max_alpha=0.20,
            )
            stage_log.append({
                "stage": "v45_conservative_gentle",
                "wall_s": st3["elapsed_s"],
                "accepted_final": st3["stats"]["accepted_final"],
                "v45c_surviving": st3["stats"]["v45c_surviving_layers"],
                "shadow_cap_stats": st3["shadow_cap_stats"],
            })

            st4 = run_v47_grad_safe(s3, img_p, out_p, max_objects=160, steps=18, allow_promote_grad=False)
            stage_log.append({
                "stage": "v47_grad_conservative",
                "wall_s": st4["wrapper_runtime_s"],
                "accepted": st4["object_stats"]["accepted"],
                "fixed_dips": st4["object_stats"]["fixed_dips"],
            })

    pipe_s = time.perf_counter() - t_pipe0
    # True end-to-end single-image wall time (always includes neural inference honestly!)
    true_e2e_s = round(attributed_neural_s + pipe_s, 3) if bundle_was_shared else round(time.perf_counter() - t_all0, 3)

    sanitize_stats = sanitize_v48_final_svg(out_p, max_focal_ratio=0.80)
    compliance = audit_v48_compliance(out_p)
    compliance["sanitize_stats"] = sanitize_stats
    if not compliance["v48_pure_ok"]:
        raise RuntimeError(f"V48 {route} failed pure Illustrator-native SVG compliance on {img_p.name}: {compliance}")

    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    result: dict[str, Any] = {
        "schema": "artisan_iv_v48_run_v1",
        "route": route,
        "route_name": ROUTE_META[route]["name"],
        "frontend": ROUTE_META[route]["frontend"],
        "description": ROUTE_META[route]["description"],
        "input_png": str(img_p),
        "output_svg": str(out_p),
        "output_svg_sha256": sha256_file(out_p),
        "output_svg_bytes": int(out_p.stat().st_size),
        "canvas": [w1x, h1x],
        "assets_sha256": bundle["assets"],
        "timings_s": {
            "neural_s": round(attributed_neural_s, 3),
            "pipeline_s": round(pipe_s, 3),
            "total_e2e_s": true_e2e_s,
            "shared_bundle_reused": bundle_was_shared,
        },
        "peak_rss_mb": peak_rss_mb,
        "compliance": compliance,
        "stages": stage_log,
    }
    if routing_decision_log is not None:
        result["routing_decision_log"] = routing_decision_log

    if meta_json is not None:
        mp = Path(meta_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Project Artisan IV — V48 Multi-Route Fusion Engine (V48A–V48F)")
    ap.add_argument("--route", required=True, choices=list(VALID_ROUTES), help="Fusion route (v48a..v48f)")
    ap.add_argument("--input", required=True, type=Path, help="Input raster image (PNG/JPG)")
    ap.add_argument("--output", required=True, type=Path, help="Output pure Illustrator-native SVG")
    ap.add_argument("--meta-json", default=None, type=Path, help="Optional JSON telemetry & routing decision log")
    args = ap.parse_args(argv)

    res = run_v48_route(
        route=args.route,
        input_png=args.input,
        output_svg=args.output,
        meta_json=args.meta_json,
    )
    brief = {
        "route": res["route"],
        "input": Path(res["input_png"]).name,
        "output": str(res["output_svg"]),
        "bytes": res["output_svg_bytes"],
        "sha256": res["output_svg_sha256"][:16],
        "total_e2e_s": res["timings_s"]["total_e2e_s"],
        "v48_pure_ok": res["compliance"]["v48_pure_ok"],
    }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
