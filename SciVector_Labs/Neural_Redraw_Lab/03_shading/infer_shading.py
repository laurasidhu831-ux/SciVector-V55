#!/usr/bin/env python3
"""Inference, compressed sidecar I/O, and V42A2 frontend adapter for ShadingIntrinsicNetV2.

Public API (for 03_shading, 09_acceptance, and 11_fusion):
  - load_shading_model(ckpt_path, expected_sha256=None, device=None)
  - infer_shading_2x(rgb_1x, ckpt_path=..., tile=384, overlap=48, ...)
  - build_v42a2_frontend_tensors(maps_2x, seal_4conn=True, ...)
  - save_shading_sidecar_npz(npz_path, maps_2x, meta)
  - load_shading_sidecar_npz(npz_path)
  - run_shading_frontend_v42a2(img_path, output_svg, ckpt_path, ...)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common.contract import (  # noqa: E402
    assert_lab_write_path,
    hann_tile_infer,
    load_nrl_checkpoint,
    load_rgb_on_white,
    run_fixed_v42a2_from_preds,
    seal_4conn_boundary,
    select_device,
)
from model_shading_net import MATERIAL_NAMES, ShadingIntrinsicNetV2, build_shading_model  # noqa: E402

_MODEL_CACHE: dict[str, tuple[ShadingIntrinsicNetV2, torch.device, str, dict[str, Any]]] = {}


def default_checkpoint_path() -> Path:
    """Resolve latest trained checkpoint inside 03_shading/checkpoints/ (v5 fine-tuned > v4)."""
    ckpt_dir = THIS_DIR / "checkpoints"
    for name in ("shading_v5_best.pt", "shading_v4_best.pt"):
        p = ckpt_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No trained shading checkpoint found in {ckpt_dir}")


def load_shading_model(
    ckpt_path: Path | str | None = None,
    expected_sha256: str | None = None,
    device_override: str | None = None,
) -> tuple[ShadingIntrinsicNetV2, torch.device, str, dict[str, Any]]:
    """Load ShadingIntrinsicNetV2 from nrl_v1 checkpoint with SHA-256 verification."""
    cp = Path(ckpt_path) if ckpt_path is not None else default_checkpoint_path()
    dev = select_device(device_override)
    key = f"{cp.resolve()}::{dev}"
    if key in _MODEL_CACHE and expected_sha256 is None:
        return _MODEL_CACHE[key]

    ckpt, sha = load_nrl_checkpoint(cp, expected_sha256=expected_sha256, map_location="cpu")
    cfg = ckpt.get("config", {})
    model = build_shading_model(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(dev).eval()
    meta = {
        "ckpt_path": str(cp),
        "ckpt_sha256": sha,
        "arch": ckpt.get("arch"),
        "version": ckpt.get("version"),
        "epoch": ckpt.get("epoch"),
        "config": cfg,
    }
    _MODEL_CACHE[key] = (model, dev, sha, meta)
    return model, dev, sha, meta


def _alpha_rim_gradient(alpha_2x: np.ndarray, gain: float = 1.8) -> np.ndarray:
    gx = cv2.Sobel(alpha_2x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(alpha_2x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) / 4.0
    gmag = np.hypot(gx, gy)
    trans_zone = ((alpha_2x > 0.04) & (alpha_2x < 0.94)).astype(np.float32)
    trans_dil = cv2.dilate(trans_zone, np.ones((3, 3), np.uint8))
    return np.clip(gmag * float(gain) * trans_dil, 0.0, 1.0).astype(np.float32)


def build_v42a2_frontend_tensors(
    maps_2x: dict[str, np.ndarray],
    seal_4conn: bool = True,
    int_weight: float = 0.78,
    alpha_rim_weight: float = 0.55,
    shading_suppress: float = 0.55,
    thin_shading_suppress: float = 0.85,
) -> dict[str, np.ndarray]:
    """Convert raw 2x intrinsic predictions into standardized V42A2 frontend tensors."""
    obj = maps_2x["true_obj_boundary"].astype(np.float32)
    ib = maps_2x["internal_mat_boundary"].astype(np.float32)
    shg = maps_2x["shading_grad_mask"].astype(np.float32)
    thn = maps_2x["thin_stroke"].astype(np.float32)
    alp = maps_2x.get("alpha_mask")

    # Use max(obj, int_weight*ib) so overlapping walls never double-thicken (0 cracks!),
    # while guarding obj, ib, and translucent alpha_rim against smooth-shading suppression!
    a_rim = _alpha_rim_gradient(alp, gain=2.2) if alp is not None else np.zeros_like(obj)
    base_edge = np.clip(np.maximum(obj, float(int_weight) * ib) + float(alpha_rim_weight) * a_rim, 0.0, 1.0)
    edge_guard = np.clip(1.0 - np.maximum(obj, np.maximum(ib * 0.90, a_rim * 0.90)) * 1.4, 0.0, 1.0)
    eff_raw = np.clip(base_edge - float(shading_suppress) * shg * edge_guard, 0.0, 1.0).astype(np.float32)

    eff_bnd = seal_4conn_boundary(eff_raw, shading_grad_mask=shg, use_cross=True) if seal_4conn else eff_raw
    eff_thin = np.clip(thn * (1.0 - float(thin_shading_suppress) * shg), 0.0, 1.0).astype(np.float32)

    return {
        "clean_rgb_2x": np.ascontiguousarray(maps_2x["clean_rgb_2x"], dtype=np.uint8),
        "eff_boundary_raw": np.ascontiguousarray(eff_raw, dtype=np.float32),
        "eff_boundary": np.ascontiguousarray(eff_bnd, dtype=np.float32),
        "eff_thin": np.ascontiguousarray(eff_thin, dtype=np.float32),
    }


@torch.no_grad()
def infer_shading_2x(
    rgb_1x: np.ndarray,
    ckpt_path: Path | str | None = None,
    expected_sha256: str | None = None,
    tile: int = 384,
    overlap: int = 48,
    seal_4conn: bool = True,
    device_override: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run seamless Hann-tiled 2x intrinsic decomposition + V42A2 frontend inference on RGB image."""
    t0 = time.perf_counter()
    model, dev, sha, mmeta = load_shading_model(
        ckpt_path=ckpt_path,
        expected_sha256=expected_sha256,
        device_override=device_override,
    )

    def _tile_fn(xt: torch.Tensor, ph2: int, pw2: int) -> dict[str, np.ndarray]:
        out = model(xt)
        mat_p = F.softmax(out["material_logits"], dim=1)
        return {
            "clean_rgb_2x": out["clean_rgb_2x"][0].permute(1, 2, 0).cpu().numpy(),
            "albedo_2x": out["albedo_2x"][0].permute(1, 2, 0).cpu().numpy(),
            "shading_2x": out["shading_2x"][0, 0].cpu().numpy(),
            "normal_2x": out["normal_2x"][0].permute(1, 2, 0).cpu().numpy(),
            "depth_2x": out["depth_2x"][0, 0].cpu().numpy(),
            "highlight_mask": out["highlight_mask"][0, 0].cpu().numpy(),
            "spec_residual_2x": out["spec_residual_2x"][0].permute(1, 2, 0).cpu().numpy(),
            "shadow_mask": out["shadow_mask"][0, 0].cpu().numpy(),
            "shading_grad_mask": out["shading_grad_mask"][0, 0].cpu().numpy(),
            "alpha_mask": out["alpha_mask"][0, 0].cpu().numpy(),
            "material_probs": mat_p[0].permute(1, 2, 0).cpu().numpy(),
            "true_obj_boundary": torch.sigmoid(out["true_obj_boundary_logits"][0, 0]).cpu().numpy(),
            "internal_mat_boundary": torch.sigmoid(out["internal_mat_boundary_logits"][0, 0]).cpu().numpy(),
            "thin_stroke": torch.sigmoid(out["thin_stroke_logits"][0, 0]).cpu().numpy(),
        }

    raw = hann_tile_infer(rgb_1x, _tile_fn, tile=tile, overlap=overlap, device=dev, pad_multiple=8)

    # Renormalize blended surface normals to exact unit L2 norm
    nrm = raw["normal_2x"]
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nlen > 1e-5, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    maps_2x: dict[str, np.ndarray] = {
        "clean_rgb_2x": np.clip(np.round(raw["clean_rgb_2x"] * 255.0), 0, 255).astype(np.uint8),
        "albedo_2x": np.clip(np.round(raw["albedo_2x"] * 255.0), 0, 255).astype(np.uint8),
        "shading_2x": np.clip(raw["shading_2x"], 0.0, 2.5).astype(np.float32),
        "normal_2x": np.ascontiguousarray(nrm, dtype=np.float32),
        "depth_2x": np.clip(raw["depth_2x"], 0.0, 1.0).astype(np.float32),
        "highlight_mask": np.clip(raw["highlight_mask"], 0.0, 1.0).astype(np.float32),
        "spec_residual_2x": np.clip(raw["spec_residual_2x"], 0.0, 1.0).astype(np.float32),
        "shadow_mask": np.clip(raw["shadow_mask"], 0.0, 1.0).astype(np.float32),
        "shading_grad_mask": np.clip(raw["shading_grad_mask"], 0.0, 1.0).astype(np.float32),
        "alpha_mask": np.clip(raw["alpha_mask"], 0.0, 1.0).astype(np.float32),
        "material_type": np.argmax(raw["material_probs"], axis=-1).astype(np.uint8),
        "material_probs": np.ascontiguousarray(raw["material_probs"], dtype=np.float32),
        "true_obj_boundary": np.clip(raw["true_obj_boundary"], 0.0, 1.0).astype(np.float32),
        "internal_mat_boundary": np.clip(raw["internal_mat_boundary"], 0.0, 1.0).astype(np.float32),
        "thin_stroke": np.clip(raw["thin_stroke"], 0.0, 1.0).astype(np.float32),
    }

    fe = build_v42a2_frontend_tensors(maps_2x, seal_4conn=seal_4conn)
    maps_2x.update(fe)

    meta = {
        **mmeta,
        "height_1x": int(rgb_1x.shape[0]),
        "width_1x": int(rgb_1x.shape[1]),
        "scale": 2,
        "device": str(dev),
        "tile": tile,
        "overlap": overlap,
        "infer_s": round(time.perf_counter() - t0, 4),
    }
    return maps_2x, meta


def save_shading_sidecar_npz(npz_path: Path, maps_2x: dict[str, np.ndarray], meta: dict[str, Any]) -> Path:
    """Save compressed uint8/float16 sidecar matching CONTRACT.md Section 3.2."""
    assert_lab_write_path(npz_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantize shading & normals to clean float16 grid for compact zlib compression
    sh_q = (np.round(maps_2x["shading_2x"] * 128.0) / 128.0).astype(np.float16)
    nrm_q = (np.round(maps_2x["normal_2x"] * 128.0) / 128.0).astype(np.float16)

    def _u8(arr: np.ndarray) -> np.ndarray:
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

    np.savez_compressed(
        npz_path,
        clean_rgb_2x=maps_2x["clean_rgb_2x"].astype(np.uint8),
        albedo_2x=maps_2x["albedo_2x"].astype(np.uint8),
        shading_2x=sh_q,
        normal_2x=nrm_q,
        highlight_mask=_u8(maps_2x["highlight_mask"]),
        shadow_mask=_u8(maps_2x["shadow_mask"]),
        shading_grad_mask=_u8(maps_2x["shading_grad_mask"]),
        alpha_mask=_u8(maps_2x["alpha_mask"]),
        material_type=maps_2x["material_type"].astype(np.uint8),
        true_obj_boundary=_u8(maps_2x["true_obj_boundary"]),
        internal_mat_boundary=_u8(maps_2x["internal_mat_boundary"]),
        thin_stroke=_u8(maps_2x["thin_stroke"]),
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    return npz_path


def load_shading_sidecar_npz(npz_path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load compressed shading sidecar back into float32/uint8 working dict."""
    with np.load(npz_path, allow_pickle=False) as z:
        nrm = z["normal_2x"].astype(np.float32)
        nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where(nlen > 1e-5, nrm / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        maps: dict[str, np.ndarray] = {
            "clean_rgb_2x": z["clean_rgb_2x"].astype(np.uint8),
            "albedo_2x": z["albedo_2x"].astype(np.uint8),
            "shading_2x": z["shading_2x"].astype(np.float32),
            "normal_2x": nrm.astype(np.float32),
            "highlight_mask": z["highlight_mask"].astype(np.float32) / 255.0,
            "shadow_mask": z["shadow_mask"].astype(np.float32) / 255.0,
            "shading_grad_mask": z["shading_grad_mask"].astype(np.float32) / 255.0,
            "alpha_mask": z["alpha_mask"].astype(np.float32) / 255.0,
            "material_type": z["material_type"].astype(np.uint8),
            "true_obj_boundary": z["true_obj_boundary"].astype(np.float32) / 255.0,
            "internal_mat_boundary": z["internal_mat_boundary"].astype(np.float32) / 255.0,
            "thin_stroke": z["thin_stroke"].astype(np.float32) / 255.0,
        }
        meta = json.loads(str(z["meta_json"])) if "meta_json" in z else {}
    maps.update(build_v42a2_frontend_tensors(maps, seal_4conn=True))
    return maps, meta


def run_shading_frontend_v42a2(
    img_path: Path | str,
    output_svg: Path | str,
    ckpt_path: Path | str | None = None,
    sidecar_out: Path | str | None = None,
    device_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run ShadingIntrinsicNetV2 frontend -> fixed sci-vector-core-v42a2 backend."""
    img_p = Path(img_path)
    out_svg = Path(output_svg)
    rgb_1x = load_rgb_on_white(img_p)
    maps_2x, imeta = infer_shading_2x(rgb_1x, ckpt_path=ckpt_path, device_override=device_override)
    if sidecar_out is not None:
        save_shading_sidecar_npz(Path(sidecar_out), maps_2x, imeta)
    v42_res = run_fixed_v42a2_from_preds(
        rgb_1x=rgb_1x,
        clean_rgb_2x=maps_2x["clean_rgb_2x"],
        eff_boundary=maps_2x["eff_boundary"],
        eff_thin=maps_2x["eff_thin"],
        output_svg=out_svg,
    )
    return {"infer_meta": imeta, "v42a2": v42_res}, maps_2x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run ShadingIntrinsicNetV2 inference + optional V42A2 vectorization.")
    p.add_argument("--img", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out-svg", default=None)
    p.add_argument("--out-npz", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    rgb = load_rgb_on_white(Path(args.img))
    maps, meta = infer_shading_2x(rgb, ckpt_path=args.ckpt, device_override=args.device)
    print(f"Inferred {args.img} ({rgb.shape[1]}x{rgb.shape[0]}) in {meta['infer_s']:.3f}s on {meta['device']}")
    if args.out_npz:
        save_shading_sidecar_npz(Path(args.out_npz), maps, meta)
        print(f"Saved sidecar: {args.out_npz}")
    if args.out_svg:
        res = run_fixed_v42a2_from_preds(
            rgb_1x=rgb,
            clean_rgb_2x=maps["clean_rgb_2x"],
            eff_boundary=maps["eff_boundary"],
            eff_thin=maps["eff_thin"],
            output_svg=Path(args.out_svg),
        )
        print(f"Saved SVG: {args.out_svg} (pure_vector_ok={res['svg_hygiene']['pure_vector_ok']})")
