#!/usr/bin/env python3
"""Inference & Standardized Frontend/Sidecar API for Stage A (`ObjContourEmbedNet`).

Exposes clean, Hann-tiled inference usable on arbitrary image sizes by:
  - `02_object` Stage B fragment affinity & SVG object grouping
  - Fixed `sci-vector-core-v42a2` backend evaluation (`common.contract.run_fixed_v42a2_from_preds`)
  - Downstream `11_fusion` integration

Standard 2x outputs returned by `predict_obj_contour_2x(...)`:
  - `clean_rgb_2x`          : `(2H, 2W, 3)` uint8 `[0, 255]`
  - `eff_boundary`          : `(2H, 2W)` float32 `[0, 1]` (4-conn sealed)
  - `eff_thin`              : `(2H, 2W)` float32 `[0, 1]`
  - `true_obj_boundary`     : `(2H, 2W)` float32 `[0, 1]`
  - `internal_mat_boundary` : `(2H, 2W)` float32 `[0, 1]`
  - `shading_grad_mask`     : `(2H, 2W)` float32 `[0, 1]`
  - `thin_stroke`           : `(2H, 2W)` float32 `[0, 1]`
  - `object_embed`          : `(2H, 2W, 8)` float32 unit-norm vectors
  - `embed_cue`             : `(2H, 2W)` float32 `[0, 1]`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from model_obj_contour import ObjContourEmbedNet  # noqa: E402

_CACHE: dict[str, tuple[ObjContourEmbedNet, torch.device, str, dict[str, Any]]] = {}


def load_obj_contour_model(
    ckpt_path: Path,
    expected_sha256: str | None = None,
    device_override: str | None = None,
) -> tuple[ObjContourEmbedNet, torch.device, str, dict[str, Any]]:
    """Load verified `nrl_v1` ObjContourEmbedNet checkpoint (zero silent fallback)."""
    dev = select_device(device_override)
    key = f"{ckpt_path.resolve()}::{dev}"
    if key in _CACHE and expected_sha256 is None:
        return _CACHE[key]

    ckpt, sha = load_nrl_checkpoint(ckpt_path, expected_sha256=expected_sha256, map_location="cpu")
    cfg = ckpt.get("config", {})
    model = ObjContourEmbedNet(
        base=int(cfg.get("base", 32)),
        embed_dim=int(cfg.get("embed_dim", 8)),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(dev).eval()
    _CACHE[key] = (model, dev, sha, ckpt)
    return model, dev, sha, ckpt


def compose_effective_frontend(
    true_obj_boundary: np.ndarray,
    internal_mat_boundary: np.ndarray,
    shading_grad_mask: np.ndarray,
    thin_stroke: np.ndarray,
    embed_cue: np.ndarray | None = None,
    w_int: float = 0.85,
    w_cue: float = 0.18,
    w_shg_suppress: float = 0.50,
    seal_4conn: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose calibrated `(eff_boundary, eff_thin, eff_boundary_raw)` for fixed `V42A2`.

    Crucially gates smooth-shading suppression by `(1 - max(true_obj, internal_mat))`
    so faint translucent outer rims & micro-pores are NEVER subtracted away by mild
    shading probabilities, while smooth interior 3D shading stays suppressed!
    """
    tb = np.clip(true_obj_boundary.astype(np.float32), 0.0, 1.0)
    ib = np.clip(internal_mat_boundary.astype(np.float32), 0.0, 1.0)
    sh = np.clip(shading_grad_mask.astype(np.float32), 0.0, 1.0)
    th = np.clip(thin_stroke.astype(np.float32), 0.0, 1.0)

    bnd_base = np.maximum(tb, w_int * ib)
    if embed_cue is not None and w_cue > 0.0:
        cue = np.clip(embed_cue.astype(np.float32), 0.0, 1.0)
        # Gate cue above flat-region floor so zero checkerboard/noise leaks onto clean canvases
        cue_clean = np.clip((cue - 0.22) / 0.78, 0.0, 1.0)
        bnd_base = np.clip(bnd_base + w_cue * cue_clean * np.clip(1.0 - sh * 1.4, 0.0, 1.0), 0.0, 1.0)

    # Protected gating: suppress false interior shading without hurting true edges or faint rims
    edge_protect = np.clip(np.maximum(tb, ib) * 2.2, 0.0, 1.0)
    sh_suppress = w_shg_suppress * np.clip((sh - 0.25) / 0.75, 0.0, 1.0) * (1.0 - edge_protect)
    eff_raw = np.ascontiguousarray(np.clip(bnd_base - sh_suppress, 0.0, 1.0), dtype=np.float32)

    eff_bnd = seal_4conn_boundary(eff_raw, shading_grad_mask=sh, use_cross=True) if seal_4conn else eff_raw
    eff_thin = np.ascontiguousarray(
        np.clip(th * (1.0 - 0.85 * np.clip((sh - 0.20) / 0.80, 0.0, 1.0)), 0.0, 1.0),
        dtype=np.float32,
    )
    return eff_bnd, eff_thin, eff_raw


@torch.no_grad()
def predict_obj_contour_2x(
    rgb_1x: np.ndarray,
    ckpt_path: Path,
    tile: int = 384,
    overlap: int = 48,
    device_override: str | None = None,
    seal_4conn: bool = True,
    w_int: float = 0.85,
    w_cue: float = 0.18,
    w_shg_suppress: float = 0.50,
) -> dict[str, Any]:
    """Run seamless zero-floor Hann-tiled 2x inference on any RGB image `(H, W, 3)` uint8."""
    t0 = time.perf_counter()
    model, dev, sha, _ = load_obj_contour_model(ckpt_path, device_override=device_override)

    def _tile_fn(xt: torch.Tensor, ph2: int, pw2: int) -> dict[str, np.ndarray]:
        out = model(xt)
        clean = out["clean_rgb_2x"][0, :, :ph2, :pw2].permute(1, 2, 0).detach().cpu().numpy()
        tb = torch.sigmoid(out["true_obj_boundary"][0, 0, :ph2, :pw2]).detach().cpu().numpy()
        ib = torch.sigmoid(out["internal_mat_boundary"][0, 0, :ph2, :pw2]).detach().cpu().numpy()
        shg = torch.sigmoid(out["shading_grad_mask"][0, 0, :ph2, :pw2]).detach().cpu().numpy()
        thin = torch.sigmoid(out["thin_stroke"][0, 0, :ph2, :pw2]).detach().cpu().numpy()
        emb = out["object_embed"][0, :, :ph2, :pw2].permute(1, 2, 0).detach().cpu().numpy()
        cue = out["embed_cue"][0, 0, :ph2, :pw2].detach().cpu().numpy()
        return {
            "clean_rgb_f": clean,
            "true_obj_boundary": tb,
            "internal_mat_boundary": ib,
            "shading_grad_mask": shg,
            "thin_stroke": thin,
            "object_embed": emb,
            "embed_cue": cue,
        }

    raw = hann_tile_infer(rgb_1x, _tile_fn, tile=tile, overlap=overlap, device=dev, pad_multiple=8)

    # Anti-checkerboard 3x3 Gaussian smoothing of 2x PixelShuffle object_embed + unit-sphere renorm
    import cv2

    emb_s = cv2.GaussianBlur(raw["object_embed"], (3, 3), sigmaX=0.85)
    norms = np.linalg.norm(emb_s, axis=2, keepdims=True)
    emb = np.ascontiguousarray(emb_s / np.maximum(norms, 1e-6), dtype=np.float32)

    # Recompute clean discontinuity cue directly from anti-checkerboard smoothed unit embeddings
    e_r = np.pad(emb, ((0, 0), (0, 2), (0, 0)), mode="edge")[:, 2:, :]
    e_d = np.pad(emb, ((0, 2), (0, 0), (0, 0)), mode="edge")[2:, :, :]
    cos_r = np.clip((emb * e_r).sum(axis=2), -1.0, 1.0)
    cos_d = np.clip((emb * e_d).sum(axis=2), -1.0, 1.0)
    cue_clean = np.ascontiguousarray(0.5 * (1.0 - np.minimum(cos_r, cos_d)), dtype=np.float32)

    clean_u8 = np.ascontiguousarray(np.clip(np.round(raw["clean_rgb_f"] * 255.0), 0, 255).astype(np.uint8))
    eff_bnd, eff_thin, eff_raw = compose_effective_frontend(
        raw["true_obj_boundary"],
        raw["internal_mat_boundary"],
        raw["shading_grad_mask"],
        raw["thin_stroke"],
        embed_cue=cue_clean,
        w_int=w_int,
        w_cue=w_cue,
        w_shg_suppress=w_shg_suppress,
        seal_4conn=seal_4conn,
    )

    return {
        "clean_rgb_2x": clean_u8,
        "eff_boundary": eff_bnd,
        "eff_boundary_raw": eff_raw,
        "eff_thin": eff_thin,
        "true_obj_boundary": raw["true_obj_boundary"],
        "internal_mat_boundary": raw["internal_mat_boundary"],
        "shading_grad_mask": raw["shading_grad_mask"],
        "thin_stroke": raw["thin_stroke"],
        "object_embed": emb,
        "embed_cue": cue_clean,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": sha,
        "infer_wall_s": round(time.perf_counter() - t0, 4),
    }


def save_object_sidecar_npz(preds: dict[str, Any], out_npz: Path) -> Path:
    """Save compact compressed uint8/float16 Object-Lab 2x sidecar matching CONTRACT.md."""
    assert_lab_write_path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        true_obj_boundary=np.clip(np.round(preds["true_obj_boundary"] * 255.0), 0, 255).astype(np.uint8),
        internal_mat_boundary=np.clip(np.round(preds["internal_mat_boundary"] * 255.0), 0, 255).astype(np.uint8),
        shading_grad_mask=np.clip(np.round(preds["shading_grad_mask"] * 255.0), 0, 255).astype(np.uint8),
        thin_stroke=np.clip(np.round(preds["thin_stroke"] * 255.0), 0, 255).astype(np.uint8),
        object_embed=preds["object_embed"].astype(np.float16),
    )
    return out_npz


def load_object_sidecar_npz(npz_path: Path) -> dict[str, np.ndarray]:
    z = np.load(npz_path)
    emb = z["object_embed"].astype(np.float32)
    norms = np.linalg.norm(emb, axis=2, keepdims=True)
    emb = emb / np.maximum(norms, 1e-6)
    return {
        "true_obj_boundary": z["true_obj_boundary"].astype(np.float32) / 255.0,
        "internal_mat_boundary": z["internal_mat_boundary"].astype(np.float32) / 255.0,
        "shading_grad_mask": z["shading_grad_mask"].astype(np.float32) / 255.0,
        "thin_stroke": z["thin_stroke"].astype(np.float32) / 255.0,
        "object_embed": emb,
    }


def run_obj_contour_v42a2(
    img_path: Path,
    out_svg: Path,
    ckpt_path: Path,
    sidecar_out: Path | None = None,
    seal_4conn: bool = True,
    device_override: str | None = None,
) -> dict[str, Any]:
    """End-to-end Stage A inference -> fixed `sci-vector-core-v42a2` SVG."""
    rgb_1x = load_rgb_on_white(img_path)
    preds = predict_obj_contour_2x(
        rgb_1x,
        ckpt_path=ckpt_path,
        device_override=device_override,
        seal_4conn=seal_4conn,
    )
    if sidecar_out is not None:
        save_object_sidecar_npz(preds, sidecar_out)
    v42_res = run_fixed_v42a2_from_preds(
        rgb_1x=rgb_1x,
        clean_rgb_2x=preds["clean_rgb_2x"],
        eff_boundary=preds["eff_boundary"],
        eff_thin=preds["eff_thin"],
        output_svg=out_svg,
    )
    return {
        "image": str(img_path),
        "ckpt_path": preds["ckpt_path"],
        "ckpt_sha256": preds["ckpt_sha256"],
        "infer_wall_s": preds["infer_wall_s"],
        **v42_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage A ObjContourEmbedNet inference -> fixed V42A2")
    ap.add_argument("--img", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-svg", type=Path, required=True)
    ap.add_argument("--sidecar-npz", type=Path, default=None)
    ap.add_argument("--no-seal", action="store_true")
    args = ap.parse_args()
    res = run_obj_contour_v42a2(
        img_path=args.img,
        out_svg=args.out_svg,
        ckpt_path=args.ckpt,
        sidecar_out=args.sidecar_npz,
        seal_4conn=not args.no_seal,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
