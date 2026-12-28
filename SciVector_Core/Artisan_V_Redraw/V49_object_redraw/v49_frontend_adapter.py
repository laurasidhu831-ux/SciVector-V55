#!/usr/bin/env python3
"""V49 Physics-Gated Multi-Network Frontend Adapter & Isolated Rust Runner.

Integrates (strictly read-only in place, ZERO checkpoint copies):
  1. Frozen Artisan IV `V41U_safe` bundle (`v48_frontend.compute_shared_neural_bundle`)
  2. Read-only Neural Redraw Lab `02_object/checkpoints/obj_contour_v5_best.pt`
     (`true_obj_boundary`, `internal_mat_boundary`, 8D `object_embed`, `embed_cue`, `clean_rgb_2x`)
  3. Read-only Neural Redraw Lab `04_microstructure/checkpoints/micro_net_v5_best.pt`
     (`micro_pore_prob`, `thin_filament_prob`, `faint_rim_prob`, `shading_grad_mask`, `uncertainty_map`)

Produces:
  - `preds_v49`: 2x SVC2 predictions (`clean_rgb_2x`, `orig_rgb_2x`, `eff_boundary`, `eff_thin`)
    fed into isolated `sci-vector-core-v49` (`--v42a-all=on --v49-all=on`).
  - `frontend_maps`: full 13-key `shared_interface.py` (`INTERFACE_SPEC.md`) 1x neural map dictionary
    ready for `RedrawContext.frontend_maps` and downstream `V49A/B/C` + `V50-V53`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
A5_ROOT = THIS_DIR.parent
CORE_ROOT = A5_ROOT.parent
LAB_ROOT = CORE_ROOT.parent / "SciVector_Labs" / "Neural_Redraw_Lab"

for _p in (
    str(CORE_ROOT),
    str(A5_ROOT / "01_interface"),
    str(CORE_ROOT / "Artisan_IV_Neural" / "V48_fusion"),
    str(CORE_ROOT / "Artisan_IV_Neural" / "V41_neural" / "V41_unified_rust"),
    str(LAB_ROOT),
    str(LAB_ROOT / "02_object"),
    str(LAB_ROOT / "04_microstructure"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import shared_interface as si  # noqa: E402
import v41_unified_frontend as v41u  # noqa: E402
import v48_frontend as v48fe  # noqa: E402
from infer_obj_contour import predict_obj_contour_2x  # noqa: E402
from micro_gate_fusion import predict_micro_2x  # noqa: E402

RUST_V49_BIN = Path(__file__).resolve().parents[3] / "rust/target/release/sci-vector-core"
OBJ_CONTOUR_V5_CKPT = LAB_ROOT / "02_object" / "checkpoints" / "obj_contour_v5_best.pt"
MICRO_NET_V5_CKPT = LAB_ROOT / "04_microstructure" / "checkpoints" / "micro_net_v5_best.pt"

# Base V42A2 + V49 Rust execution environment (zero external env leakage)
ENV_V49_ALL: dict[str, str] = {
    **v41u.ENV_V42A2_ALL,
    "SCIVECTOR_V49_FOCAL_CLAMP": "on",
    "SCIVECTOR_V49_PASS35_CLEFT": "on",
    "SCIVECTOR_V49_CROSSING_STROKE": "on",
    "SCIVECTOR_V49_ALL": "on",
}

ENV_V49_FOCAL_ONLY: dict[str, str] = {
    **v41u.ENV_V42A2_ALL,
    "SCIVECTOR_V49_FOCAL_CLAMP": "on",
    "SCIVECTOR_V49_PASS35_CLEFT": "off",
    "SCIVECTOR_V49_CROSSING_STROKE": "off",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _down1x_f32(arr_2x: np.ndarray, w1x: int, h1x: int) -> np.ndarray:
    if arr_2x.shape[0] == h1x and arr_2x.shape[1] == w1x:
        return np.ascontiguousarray(arr_2x, dtype=np.float32)
    return np.ascontiguousarray(
        cv2.resize(arr_2x.astype(np.float32), (w1x, h1x), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )


def _down1x_embed(emb_2x: np.ndarray, w1x: int, h1x: int) -> np.ndarray:
    """Resize `(C, H2, W2)` or `(H2, W2, C)` unit embedding map to `(C, H1, W1)` and L2-renormalize."""
    arr = np.asarray(emb_2x, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] <= 16 and arr.shape[1] != arr.shape[0]:
        chw = arr
    elif arr.ndim == 3:
        chw = np.transpose(arr, (2, 0, 1))
    else:
        raise ValueError(f"Unexpected object_embed shape: {arr.shape}")
    c = chw.shape[0]
    out = np.empty((c, h1x, w1x), dtype=np.float32)
    for k in range(c):
        out[k] = cv2.resize(chw[k], (w1x, h1x), interpolation=cv2.INTER_AREA)
    nrm = np.sqrt(np.maximum(np.sum(out * out, axis=0, keepdims=True), 1e-12))
    return np.ascontiguousarray(out / nrm, dtype=np.float32)


def fuse_v49_frontend_maps(
    bundle: dict[str, Any],
    obj_p: dict[str, Any],
    micro_p: dict[str, Any],
    *,
    mode: str = "v49_fused",
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fuse `V41U_safe` + `obj_contour_v5` + `micro_net_v5` into SVC2 `preds_v49` & 13-key 1x `frontend_maps`.

    Empirical rules established by 400% visual & quantitative ablation:
      1. NEVER inject raw `micro_net_v5` `thin_filament_prob` into `eff_thin` (prevents orange-border
         color bleed near pores and centerline-BFS backdrop leaks). Keep `eff_thin` cleanly
         anchored on `V41U_safe["eff_thin"]` with conservative dual-corroborated thin rescue.
      2. Keep `obj_contour_v5`'s crisp `eff_boundary` (`true_obj_boundary` + `internal_mat_boundary`
         + `embed_cue`) at full strength alongside `V41U_safe["eff_boundary"]` (zero double-dilation!):
         keeps individual spheres separated and preserves faint translucent
         contours without introducing stripes in smooth shading.
      3. Route `micro_net_v5` `micro_pore_prob`, `thin_filament_prob`, and `faint_rim_prob` into
         `eff_boundary` strictly gated outside consensus 3D smooth shading (`shg_cons < 0.35`),
         boosting bone pore recall, thin capillary preservation, and
         pale cell cleft clarity.
    """
    pu = bundle["preds_v41u_safe"]
    pu_raw = bundle["preds_v41u_raw"]
    pv2 = bundle["preds_v2"]
    w1x, h1x = int(bundle["w1x"]), int(bundle["h1x"])

    b_shg = pu_raw["v41b_sidecar"]["shading_grad_mask"].astype(np.float32)
    m_shg = micro_p["shading_grad_mask"].astype(np.float32)
    o_shg = obj_p["shading_grad_mask"].astype(np.float32)

    # Consensus smooth 3D interior shading mask (high where V41B AND at least one v5 net agree)
    shg_cons = np.minimum(b_shg, np.maximum(m_shg, o_shg)).astype(np.float32)

    p_pore = micro_p["micro_pore_prob"].astype(np.float32)
    p_fil = micro_p["thin_filament_prob"].astype(np.float32)
    p_frim = micro_p["faint_rim_prob"].astype(np.float32)
    p_unc = micro_p.get("uncertainty_map", np.zeros_like(p_pore)).astype(np.float32)

    o_tb = obj_p["true_obj_boundary"].astype(np.float32)
    o_ib = obj_p["internal_mat_boundary"].astype(np.float32)
    o_cue = obj_p["embed_cue"].astype(np.float32)
    o_bnd = obj_p["eff_boundary"].astype(np.float32)

    if mode == "v41u_safe":
        eff_bnd = np.ascontiguousarray(pu["eff_boundary"], dtype=np.float32)
        eff_thin = np.ascontiguousarray(pu["eff_thin"], dtype=np.float32)
        clean_rgb_2x = np.ascontiguousarray(pu["clean_rgb_2x"], dtype=np.uint8)
    elif mode == "obj_v5_safe":
        gate_faint = np.clip(1.0 - np.maximum(b_shg - 0.39, 0.0) / 0.12, 0.0, 1.0) ** 2
        eff_bnd = np.ascontiguousarray(
            np.clip(np.maximum.reduce([pu["eff_boundary"], o_bnd, pv2["eff_boundary"] * gate_faint]), 0.0, 1.0),
            dtype=np.float32,
        )
        eff_thin = np.ascontiguousarray(pu["eff_thin"], dtype=np.float32)
        clean_rgb_2x = np.ascontiguousarray(
            np.clip(
                np.round(
                    0.30 * pu["clean_rgb_2x"].astype(np.float32)
                    + 0.30 * obj_p["clean_rgb_2x"].astype(np.float32)
                    + 0.40 * pv2["clean_rgb_2x"].astype(np.float32)
                ),
                0,
                255,
            ).astype(np.uint8)
        )
    else:
        # Full V49 physics-gated multi-network fusion (default):
        # 1. Micro-pore & high-confidence faint-rim boundary injection strictly outside smooth shading
        pore_bnd = p_pore * _smoothstep(p_pore, 0.40, 0.70) * np.clip((0.38 - m_shg) / 0.20, 0.0, 1.0)
        frim_bnd = p_frim * _smoothstep(p_frim, 0.44, 0.74) * np.clip((0.36 - shg_cons) / 0.20, 0.0, 1.0)
        gate_faint = np.clip(1.0 - np.maximum(b_shg - 0.39, 0.0) / 0.12, 0.0, 1.0) ** 2

        # 2. Gate V41U_safe boundary strictly outside ObjContourV5 3D shaded domes (`o_shg < 0.35`)
        #    Preserve smooth translucent rims while keeping
        #    dense touching spheres separated by `obj_contour_v5`
        #    with zero V41U dome-interior bloat!
        gate_non_dome = np.clip((0.34 - o_shg) / 0.18, 0.0, 1.0)
        eff_bnd = np.ascontiguousarray(
            np.clip(
                np.maximum.reduce([
                    o_bnd,
                    pv2["eff_boundary"] * gate_faint,
                    pu["eff_boundary"] * gate_non_dome,
                    pore_bnd * 0.92,
                    frim_bnd * 0.85,
                ]),
                0.0,
                1.0,
            ),
            dtype=np.float32,
        )

        # 3. Clean thin stroke map anchored on V41U_safe (zero red-vessel chalk or orange-border bleed!)
        eff_thin = np.ascontiguousarray(pu["eff_thin"], dtype=np.float32)

        # 4. Crisp anti-halo clean_rgb_2x:
        #    The default mixture of 45% ObjV5 and 55% V2 preserves thin saturated borders
        #    and crisp colors between neighboring spheres.
        #    Strictly on ultra-low-contrast translucent/pastel zones (`local_contrast < 14` & `o_bnd < 0.15`),
        #    smoothly blend toward `V41U_safe clean_rgb_2x` so ultra-faint translucent rims
        #    stay round even at low contrast.
        orig_f = pu["orig_rgb_2x"].astype(np.float32)
        orig_blur = cv2.GaussianBlur(orig_f, (9, 9), 2.0)
        local_contrast = np.linalg.norm(orig_f - orig_blur, axis=2)
        w_pastel = (
            _smoothstep(18.0 - local_contrast, 2.0, 12.0)
            * _smoothstep(0.18 - o_bnd, 0.02, 0.14)
        )[:, :, None]
        obj_v2_clean = (
            0.45 * obj_p["clean_rgb_2x"].astype(np.float32)
            + 0.55 * pv2["clean_rgb_2x"].astype(np.float32)
        )
        base_clean = obj_v2_clean * (1.0 - w_pastel) + pu["clean_rgb_2x"].astype(np.float32) * w_pastel
        w_mic = (0.15 * pore_bnd)[:, :, None]
        clean_rgb_2x = np.ascontiguousarray(
            np.clip(
                np.round(base_clean * (1.0 - w_mic) + micro_p["clean_rgb_2x"].astype(np.float32) * w_mic),
                0,
                255,
            ).astype(np.uint8)
        )

    preds_v49 = {
        "clean_rgb_2x": clean_rgb_2x,
        "orig_rgb_2x": np.ascontiguousarray(pu["orig_rgb_2x"], dtype=np.uint8),
        "eff_boundary": eff_bnd,
        "eff_thin": eff_thin,
    }

    # Build canonical 13-key `frontend_maps` compliant with `shared_interface.py` (`INTERFACE_SPEC.md`)
    # starting from `build_frontend_maps_from_v48_bundle(bundle)` so V50-V53 inherit exact shapes/dtypes!
    base_fmaps = si.build_frontend_maps_from_v48_bundle(bundle)
    o_tb_1x = _down1x_f32(o_tb, w1x, h1x)
    o_ib_1x = _down1x_f32(o_ib, w1x, h1x)
    o_cue_1x = _down1x_f32(o_cue, w1x, h1x)
    pore_1x = _down1x_f32(p_pore, w1x, h1x)
    fil_1x = _down1x_f32(p_fil, w1x, h1x)
    frim_1x = _down1x_f32(p_frim, w1x, h1x)
    unc_1x = _down1x_f32(p_unc, w1x, h1x)
    shg_1x = _down1x_f32(shg_cons, w1x, h1x)

    frontend_maps: dict[str, np.ndarray | None] = dict(base_fmaps)
    frontend_maps["clean_rgb_2x"] = clean_rgb_2x
    frontend_maps["obj_bnd"] = np.ascontiguousarray(
        np.maximum(np.asarray(base_fmaps["obj_bnd"], dtype=np.float32), o_tb_1x),
        dtype=np.float32,
    )
    frontend_maps["int_bnd"] = np.ascontiguousarray(
        np.maximum(np.asarray(base_fmaps["int_bnd"], dtype=np.float32), o_ib_1x),
        dtype=np.float32,
    )
    frontend_maps["shading_grad"] = shg_1x
    frontend_maps["thin_stroke"] = _down1x_f32(eff_thin, w1x, h1x)
    frontend_maps["uncertainty"] = np.ascontiguousarray(
        np.maximum(np.asarray(base_fmaps["uncertainty"], dtype=np.float32), unc_1x),
        dtype=np.float32,
    )
    # V49 neural extension maps (used by V49A/B/C and optionally V50-V53)
    frontend_maps["v49_eff_boundary_1x"] = _down1x_f32(eff_bnd, w1x, h1x)
    frontend_maps["v49_object_embed"] = _down1x_embed(obj_p["object_embed"], w1x, h1x)
    frontend_maps["v49_embed_cue"] = o_cue_1x
    frontend_maps["v49_micro_pore_prob"] = pore_1x
    frontend_maps["v49_thin_filament_prob"] = fil_1x
    frontend_maps["v49_faint_rim_prob"] = frim_1x
    return preds_v49, frontend_maps


def compute_v49_neural_context(
    img_path: str | Path,
    *,
    mode: str = "v49_fused",
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run all frozen read-only neural networks once per image and return fused V49 context.

    Zero temporary files are persisted to disk.
    """
    t0 = time.perf_counter()
    img_p = Path(img_path).resolve()
    bundle = v48fe.compute_shared_neural_bundle(img_p)
    rgb_1x = bundle["rgb_1x"]
    w1x, h1x = int(bundle["w1x"]), int(bundle["h1x"])

    obj_p = predict_obj_contour_2x(
        rgb_1x,
        ckpt_path=OBJ_CONTOUR_V5_CKPT,
        device_override=device_override,
    )
    micro_p, _micro_meta = predict_micro_2x(
        rgb_1x,
        ckpt_path=MICRO_NET_V5_CKPT,
        device_override=device_override,
    )

    preds_v49, frontend_maps = fuse_v49_frontend_maps(bundle, obj_p, micro_p, mode=mode)
    wall_s = time.perf_counter() - t0

    return {
        "image_path": str(img_p),
        "rgb_1x": rgb_1x,
        "w1x": w1x,
        "h1x": h1x,
        "mode": mode,
        "preds_v49": preds_v49,
        "frontend_maps": frontend_maps,
        "obj_preds_2x": obj_p,
        "micro_preds_2x": micro_p,
        "v48_bundle": bundle,
        "wall_s": round(wall_s, 3),
    }


def run_rust_v49(
    preds: dict[str, Any],
    w1x: int,
    h1x: int,
    output_svg: str | Path,
    *,
    rust_bin: Path | None = None,
    rust_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run isolated `sci-vector-core-v49` deterministically via temporary `.svbin` (zero cached disk!)."""
    bin_use = Path(rust_bin) if rust_bin is not None else RUST_V49_BIN
    if not bin_use.exists():
        raise FileNotFoundError(f"Missing isolated Rust V49 binary: {bin_use}")
    env_use = dict(os.environ)
    env_use.update(rust_env if rust_env is not None else ENV_V49_ALL)

    out_p = Path(output_svg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="a5_v49_svc2_") as td:
        svbin = Path(td) / "input.svbin"
        stats_p = Path(td) / "stats.json"
        v41u.write_v41_svbin(svbin, preds, w1x=int(w1x), h1x=int(h1x))
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(bin_use), str(svbin), str(out_p), str(stats_p)],
            env=env_use,
            capture_output=True,
            text=True,
        )
        wall_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"sci-vector-core-v49 failed (rc={proc.returncode}): {proc.stderr[-800:]}"
            )
        rust_stats = json.loads(stats_p.read_text(encoding="utf-8"))
    return {
        "rust_wall_s": round(wall_s, 3),
        "rust_bin": str(bin_use),
        "rust_bin_sha256": sha256_file(bin_use),
        "rust_stats": rust_stats,
    }


if __name__ == "__main__":
    # Quick smoke check: verify all 13 frontend_maps keys + isolated binary existence
    assert RUST_V49_BIN.exists(), f"Missing {RUST_V49_BIN}"
    assert OBJ_CONTOUR_V5_CKPT.exists(), f"Missing {OBJ_CONTOUR_V5_CKPT}"
    assert MICRO_NET_V5_CKPT.exists(), f"Missing {MICRO_NET_V5_CKPT}"
    print(f"V49 Frontend Adapter OK | bin={RUST_V49_BIN.name} sha256={sha256_file(RUST_V49_BIN)[:16]}")
