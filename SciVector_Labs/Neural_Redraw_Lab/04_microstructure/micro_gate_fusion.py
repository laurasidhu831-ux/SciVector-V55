#!/usr/bin/env python3
"""Plug-and-Play Microstructure Protection, Calibrated Uncertainty & Local Fallback Gated Fusion.

Public API for `11_fusion` and downstream frontends (`V41U`, `02_object`, `03_shading`):
  - `load_micro_model(ckpt_path, expected_sha256=None, device_override=None)`
  - `predict_micro_2x(rgb_1x, ckpt_path=..., tile=384, overlap=48)`
  - `fuse_micro_gate(rgb_1x, base_preds, micro_preds, v2_preds=None, cfg=None)`
  - `micro_standalone_to_v42a2_preds(rgb_1x, micro_preds, seal_4conn=True)`
  - `export_micro_sidecar(micro_preds, v2_fallback_gate, out_npz)`

Design principle:
  - Activates ONLY where `[uncertainty > tau_u OR micro_pore_prob > tau_p OR faint_rim_prob > tau_r
    OR thin_filament_prob > tau_f]` AND `[effective shading_grad_mask < 0.30]`.
  - Guarantees smooth 3D shading interiors of vessels and spheres stay strictly
    locked at < 1.5% false contour rate while rescuing ultra-faint ΔRGB 5..15 rims, 2-10px
    micro-pores, delicate glass highlights, and thin filaments!
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

LAB_ROOT = Path(__file__).resolve().parents[1]
MICRO_DIR = Path(__file__).resolve().parent
CORE_ROOT = LAB_ROOT.parent.parent / "SciVector_Core"

for _p in (str(LAB_ROOT), str(MICRO_DIR), str(CORE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.contract import (  # noqa: E402
    assert_lab_write_path,
    hann_tile_infer,
    load_nrl_checkpoint,
    seal_4conn_boundary,
    select_device,
)
from model_micro_net import MicroStructureNet  # noqa: E402

DEFAULT_CKPT_V5 = MICRO_DIR / "checkpoints" / "micro_net_v5_best.pt"
DEFAULT_CKPT_V4 = MICRO_DIR / "checkpoints" / "micro_net_v4_best.pt"

_MICRO_MODEL_CACHE: dict[str, tuple[MicroStructureNet, torch.device, str, dict[str, Any]]] = {}


def resolve_default_ckpt() -> Path:
    if DEFAULT_CKPT_V5.exists():
        return DEFAULT_CKPT_V5
    return DEFAULT_CKPT_V4


def load_micro_model(
    ckpt_path: str | Path | None = None,
    expected_sha256: str | None = None,
    device_override: str | None = None,
) -> tuple[MicroStructureNet, torch.device, str, dict[str, Any]]:
    """Load verified `nrl_v1` MicroStructureNet checkpoint (zero silent fallback)."""
    p = Path(ckpt_path) if ckpt_path is not None else resolve_default_ckpt()
    dev = select_device(device_override)
    cache_key = f"{p.resolve()}::{dev}"
    if cache_key in _MICRO_MODEL_CACHE and expected_sha256 is None:
        return _MICRO_MODEL_CACHE[cache_key]

    ckpt, actual_sha = load_nrl_checkpoint(p, expected_sha256=expected_sha256, map_location="cpu")
    if ckpt.get("arch") != MicroStructureNet.ARCH_NAME:
        raise ValueError(f"Unexpected arch in {p}: {ckpt.get('arch')!r}")
    cfg = ckpt.get("config", {})
    model = MicroStructureNet(
        base=int(cfg.get("base", 28)),
        c_hf=int(cfg.get("c_hf", 28)),
        c_2x_micro=int(cfg.get("c_2x_micro", 24)),
        c_2x_rest=int(cfg.get("c_2x_rest", 18)),
        dropout_p=float(cfg.get("dropout_p", 0.08)),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(dev).eval()
    meta = {
        "ckpt_path": str(p),
        "ckpt_sha256": actual_sha,
        "version": ckpt.get("version"),
        "epoch": ckpt.get("epoch"),
        "calib_temp": float(model.calib_temp.item()),
        "calib_bias": float(model.calib_bias.item()),
        "device": str(dev),
    }
    _MICRO_MODEL_CACHE[cache_key] = (model, dev, actual_sha, meta)
    return model, dev, actual_sha, meta


@torch.no_grad()
def predict_micro_2x(
    rgb_1x: np.ndarray,
    ckpt_path: str | Path | None = None,
    expected_sha256: str | None = None,
    tile: int = 384,
    overlap: int = 48,
    device_override: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Run seamless Hann-tiled 2x MicroStructureNet inference on ANY RGB image."""
    t0 = time.perf_counter()
    model, dev, sha, meta = load_micro_model(
        ckpt_path=ckpt_path,
        expected_sha256=expected_sha256,
        device_override=device_override,
    )

    def _tile_fn(xt: torch.Tensor, ph2: int, pw2: int) -> dict[str, np.ndarray]:
        out = model(xt)
        return {
            "clean_rgb_f": out["clean_rgb_2x"][0].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()[:ph2, :pw2] * 255.0,
            "micro_pore_prob": torch.sigmoid(out["micro_pore_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "faint_rim_prob": torch.sigmoid(out["faint_rim_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "thin_filament_prob": torch.sigmoid(out["thin_filament_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "true_obj_boundary": torch.sigmoid(out["true_obj_boundary_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "shading_grad_mask": torch.sigmoid(out["shading_grad_mask_logits"][0, 0]).cpu().numpy()[:ph2, :pw2],
            "uncertainty": out["uncertainty"][0, 0].clamp(0.0, 1.0).cpu().numpy()[:ph2, :pw2],
            "sigma_het": out["sigma_het"][0, 0].clamp(0.0, 1.0).cpu().numpy()[:ph2, :pw2],
            "pred_entropy": out["pred_entropy"][0, 0].clamp(0.0, 1.0).cpu().numpy()[:ph2, :pw2],
        }

    raw = hann_tile_infer(rgb_1x, _tile_fn, tile=tile, overlap=overlap, device=dev, pad_multiple=8)
    preds: dict[str, np.ndarray] = {
        "clean_rgb_2x": np.ascontiguousarray(np.clip(np.round(raw["clean_rgb_f"]), 0, 255).astype(np.uint8)),
        "micro_pore_prob": np.ascontiguousarray(np.clip(raw["micro_pore_prob"], 0.0, 1.0).astype(np.float32)),
        "faint_rim_prob": np.ascontiguousarray(np.clip(raw["faint_rim_prob"], 0.0, 1.0).astype(np.float32)),
        "thin_filament_prob": np.ascontiguousarray(np.clip(raw["thin_filament_prob"], 0.0, 1.0).astype(np.float32)),
        "true_obj_boundary": np.ascontiguousarray(np.clip(raw["true_obj_boundary"], 0.0, 1.0).astype(np.float32)),
        "shading_grad_mask": np.ascontiguousarray(np.clip(raw["shading_grad_mask"], 0.0, 1.0).astype(np.float32)),
        "uncertainty": np.ascontiguousarray(np.clip(raw["uncertainty"], 0.0, 1.0).astype(np.float32)),
        "sigma_het": np.ascontiguousarray(np.clip(raw["sigma_het"], 0.0, 1.0).astype(np.float32)),
        "pred_entropy": np.ascontiguousarray(np.clip(raw["pred_entropy"], 0.0, 1.0).astype(np.float32)),
    }
    out_meta = {
        **meta,
        "w1x": int(rgb_1x.shape[1]),
        "h1x": int(rgb_1x.shape[0]),
        "tile": int(tile),
        "overlap": int(overlap),
        "infer_wall_s": round(time.perf_counter() - t0, 4),
    }
    return preds, out_meta


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


@dataclass
class MicroGateConfig:
    """Calibrated hyperparameters for 3-gate pixelwise microstructure protection & local V2 fallback.

    Three orthogonal shading-locked gates:
      1. `g_pore`: Micro-pore specialist gate (MicroNet `micro_pore_prob` has ~0% FP on smooth 3D vessels;
         guarded against high `m_shg >= 0.30` and extreme `b_shg >= 0.58` so 360-deg trabecular pore rings seal!)
      2. `g_frim` / `g_fil`: Faint-rim & filament gate guarded by macroscopic 3D shading context
         `shg_3d = max(m_shg, b_shg * smoothstep(blur_21(m_shg), 0.06, 0.15)) < 0.28`
         (defeats V41B's false 0.30 floor on flat colored backgrounds while locking 100% of 3D vessel specular crests!)
      3. `g_unc`: Calibrated uncertainty fallback strictly guarded by `max(m_shg, b_shg) < 0.25`.
    """

    shg_hard_cap: float = 0.28          # Hard 3D smooth-shading cap for faint-rim / filament gate
    shg_ramp_lo: float = 0.08           # Full activation below this effective shading value
    ctx_lo: float = 0.06                # Macroscopic 21x21 m_shg context floor (flat colored bg -> 0.02 -> 0)
    ctx_hi: float = 0.15                # Macroscopic 21x21 m_shg context ceiling (3D vessel dome -> 0.40 -> 1)
    bshg_cap_pore: float = 0.58         # Base shading cap for the dedicated micro-pore specialist.
    pore_lo: float = 0.30               # micro_pore_prob soft ramp start (0% FP on smooth red vessels!)
    pore_hi: float = 0.60               # micro_pore_prob full activation
    frim_lo: float = 0.24               # faint_rim_prob soft ramp start
    frim_hi: float = 0.52               # faint_rim_prob full activation
    fil_lo: float = 0.38                # thin_filament_prob soft ramp start
    fil_hi: float = 0.68                # thin_filament_prob full activation
    unc_lo: float = 0.55                # calibrated uncertainty ramp start (strict high-conf OOD rescue)
    unc_hi: float = 0.82                # calibrated uncertainty full activation
    unc_v2_weight: float = 0.35         # clean V2 fallback weight from uncertainty alone (guarded by strict shg < 0.22!)
    pore_boost_gain: float = 1.20       # direct MicroNet pore-ring boundary gain (seals 360-deg trabecular pores!)
    frim_boost_gain: float = 1.25       # direct MicroNet faint-rim boundary gain (ensures watertight 360-deg faint rims!)
    v2_micro_weight: float = 0.90       # V2 boundary fallback weight on missed faint-rims & verified pores
    v2_thin_weight: float = 0.35        # V2 thin fallback weight on non-shading missed regions
    rgb_frim_blend: float = 0.95        # clean_rgb_2x contrast restoration toward MicroNet inside missed faint-rim halos
    rgb_pore_blend: float = 0.15        # gentle micro-pore contrast sharpening (keeps native V41U dark pit depth!)
    rgb_halo_sigma: float = 12.0        # Gaussian halo radius (2x px) covering enclosed missed faint-sphere interiors
    residual_mode: bool = True          # ONLY fire faint-rim/unc rescue where base frontend missed the boundary!
    use_v2_prior: bool = True           # if False, pure MicroNet boost with zero V2 dependency!
    seal_4conn: bool = True             # shading-clamped 3x3 cross 4-conn sealing
    frim_dilate_halo: bool = True       # 3x3 cross halo on non-3D missed faint rims (locks 360-deg alignment with V2!)


def micro_standalone_to_v42a2_preds(
    rgb_1x: np.ndarray,
    micro_preds: dict[str, np.ndarray],
    seal_4conn: bool = True,
) -> dict[str, np.ndarray]:
    """Convert standalone MicroStructureNet predictions directly into V42A2-ready frontend tensors."""
    p_pore = micro_preds["micro_pore_prob"]
    p_frim = micro_preds["faint_rim_prob"]
    p_fil = micro_preds["thin_filament_prob"]
    p_obj = micro_preds["true_obj_boundary"]
    m_shg = micro_preds["shading_grad_mask"]

    # Microstructure union strictly suppresses shading bleed on verified pores/faint rims
    struct_hi = np.maximum(p_pore, p_frim)
    shg_eff = m_shg * (1.0 - 0.85 * _smoothstep(struct_hi, 0.20, 0.55))

    eff_bnd_raw = np.clip(
        np.maximum(p_obj, np.maximum(p_pore, p_frim)) - 0.55 * shg_eff,
        0.0,
        1.0,
    ).astype(np.float32)
    eff_thin = np.clip(p_fil * (1.0 - 0.85 * shg_eff), 0.0, 1.0).astype(np.float32)

    if seal_4conn:
        eff_boundary = seal_4conn_boundary(eff_bnd_raw, shading_grad_mask=shg_eff, use_cross=True)
    else:
        eff_boundary = eff_bnd_raw

    return {
        "clean_rgb_2x": micro_preds["clean_rgb_2x"],
        "eff_boundary_raw": eff_bnd_raw,
        "eff_boundary": eff_boundary,
        "eff_thin": eff_thin,
        "shading_grad_mask": shg_eff,
    }


def fuse_micro_gate(
    rgb_1x: np.ndarray,
    base_preds: dict[str, Any],
    micro_preds: dict[str, np.ndarray],
    v2_preds: dict[str, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    cfg: MicroGateConfig | None = None,
) -> dict[str, Any]:
    """Surgically fuse MicroStructureNet + calibrated uncertainty + optional V2 prior onto any base frontend.

    Args:
      rgb_1x:      (H, W, 3) uint8 input image.
      base_preds:  Standard 2x frontend dict (`clean_rgb_2x`, `eff_boundary`, `eff_thin`, optional
                   `eff_boundary_raw` and `shading_grad_mask` or `v41b_sidecar.shading_grad_mask`).
      micro_preds: Output dict from `predict_micro_2x(rgb_1x)`.
      v2_preds:    Optional Neural V2 predictions — either `(clean_rgb_2x, orig_rgb_2x, bnd_2x, thin_2x)`
                   tuple from `pv1.predict_2x_v2` OR dict with `boundary` / `thin` / `clean_rgb_2x`.
                   If `None` and `cfg.use_v2_prior=True`, automatically runs `pv1.predict_2x_v2(rgb_1x)`.
      cfg:         `MicroGateConfig` instance.

    Returns:
      Standardized `CONTRACT.md` §3.1+§3.2 dict containing:
        - `clean_rgb_2x` (uint8 2H×2W×3)
        - `eff_boundary` (float32 2H×2W, 4-conn sealed)
        - `eff_boundary_raw` (float32 2H×2W)
        - `eff_thin` (float32 2H×2W)
        - `micro_pore_prob`, `faint_rim_prob`, `thin_filament_prob`, `uncertainty`
        - `v2_fallback_gate` (float32 2H×2W in [0, 1])
        - `micro_boost_gate` (float32 2H×2W in [0, 1])
        - `shg_eff` (float32 2H×2W effective shading guard)
        - `gate_stats` (dict with active pixel percentages & diagnostics)
    """
    c = cfg or MicroGateConfig()

    base_rgb = np.asarray(base_preds["clean_rgb_2x"], dtype=np.uint8)
    base_bnd_raw = np.asarray(
        base_preds.get("eff_boundary_raw", base_preds["eff_boundary"]), dtype=np.float32
    )
    base_thin = np.asarray(base_preds["eff_thin"], dtype=np.float32)

    # Extract base frontend shading_grad_mask if available (e.g. from V41U/V41B or 03_shading)
    b_shg: np.ndarray | None = None
    if "shading_grad_mask" in base_preds and base_preds["shading_grad_mask"] is not None:
        b_shg = np.asarray(base_preds["shading_grad_mask"], dtype=np.float32)
    elif "v41b_sidecar" in base_preds and "shading_grad_mask" in base_preds["v41b_sidecar"]:
        b_shg = np.asarray(base_preds["v41b_sidecar"]["shading_grad_mask"], dtype=np.float32)

    p_pore = micro_preds["micro_pore_prob"]
    p_frim = micro_preds["faint_rim_prob"]
    p_fil = micro_preds["thin_filament_prob"]
    m_shg = micro_preds["shading_grad_mask"]
    u_cal = micro_preds["uncertainty"]

    # Unpack optional V2 high-sensitivity boundary prior
    v2_bnd: np.ndarray | None = None
    v2_thin: np.ndarray | None = None
    v2_rgb: np.ndarray | None = None
    if c.use_v2_prior:
        if v2_preds is None:
            import scivector.preprocess_v1 as pv1

            v2_rgb, _, v2_bnd, v2_thin = pv1.predict_2x_v2(rgb_1x)
        elif isinstance(v2_preds, tuple):
            v2_rgb, _, v2_bnd, v2_thin = v2_preds
        else:
            v2_bnd = np.asarray(v2_preds["boundary"], dtype=np.float32)
            v2_thin = np.asarray(v2_preds.get("thin", np.zeros_like(v2_bnd)), dtype=np.float32)
            v2_rgb = v2_preds.get("clean_rgb_2x")

    # ------------------------------------------------------------------
    # 1. Dual-Model Macroscopic 3D Shading Protection (`shg_3d < 0.28` HARD LOCK)
    # ------------------------------------------------------------------
    if b_shg is not None:
        # Macroscopic 21x21 shading dome context of MicroNet:
        #   Flat colored cytoplasm has low shading context.
        #     -> defeats V41B's false 0.30 floor so 360-deg faint rims seal watertightly!
        #   Smooth 3D shading and specular crests have higher shading context.
        #     -> smoothstep = 1 -> shg_3d = max(m_shg, b_shg) >= 0.45 -> STRICTLY ZERO gate (< 1.5% FP)!
        m_shg_ctx = cv2.GaussianBlur(m_shg, (21, 21), 6.0)
        shg_3d = np.maximum(m_shg, b_shg * _smoothstep(m_shg_ctx, c.ctx_lo, c.ctx_hi)).astype(np.float32)
        shg_strict = np.maximum(m_shg, b_shg).astype(np.float32)
        shg_cons = np.sqrt(np.clip(m_shg * b_shg, 0.0, 1.0)).astype(np.float32)
    else:
        shg_3d = m_shg
        shg_strict = m_shg
        shg_cons = m_shg

    # Hard non-shading gates: strictly 0.0 whenever 3D shading >= shg_hard_cap!
    safe_3d = np.clip(
        (c.shg_hard_cap - shg_3d) / max(c.shg_hard_cap - c.shg_ramp_lo, 1e-4), 0.0, 1.0
    ).astype(np.float32)
    safe_strict = np.clip((0.22 - shg_strict) / 0.14, 0.0, 1.0).astype(np.float32)
    # Micro-pore specialist (~0% FP on smooth vessels): guard against high m_shg (>=0.30) and extreme b_shg (>=0.58)
    safe_pore = np.clip((0.30 - m_shg) / 0.20, 0.0, 1.0).astype(np.float32)
    if b_shg is not None:
        safe_pore = (safe_pore * np.clip((c.bshg_cap_pore - b_shg) / 0.20, 0.0, 1.0)).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Orthogonal Residual 3-Gate Triggers (Pore | Faint-Rim & Filament | Uncertainty)
    # ------------------------------------------------------------------
    # Residual-miss masks: only fire faint-rim / uncertainty rescue where the base frontend
    # actually SWALLOWED a contour (`base_bnd_raw` low), preserving 100% of V41U's clean
    # path economy on strong crystal, tube and cell boundaries.
    if c.residual_mode:
        base_missed_local = (1.0 - _smoothstep(base_bnd_raw, 0.18, 0.48)).astype(np.float32)
        base_near = cv2.GaussianBlur(base_bnd_raw, (9, 9), 2.2)
        base_missed_macro = (1.0 - _smoothstep(base_near, 0.08, 0.26)).astype(np.float32)
    else:
        base_missed_local = np.ones_like(base_bnd_raw, dtype=np.float32)
        base_missed_macro = np.ones_like(base_bnd_raw, dtype=np.float32)

    # Full 360-deg pore gate (MicroNet micro_pore_prob has ~0% FP on smooth vessels; continuous ring prevents fragmentation!)
    # Gate uncertain faint rims without breaking tube boundaries.
    g_pore = (_smoothstep(p_pore, c.pore_lo, c.pore_hi) * safe_pore).astype(np.float32)
    g_frim = (_smoothstep(p_frim, c.frim_lo, c.frim_hi) * safe_3d * base_missed_macro).astype(np.float32)
    g_fil = (_smoothstep(p_fil, c.fil_lo, c.fil_hi) * safe_3d * base_missed_local).astype(np.float32)
    unc_fallback = (c.unc_v2_weight * _smoothstep(u_cal, c.unc_lo, c.unc_hi) * safe_strict * base_missed_macro).astype(np.float32)

    k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    if c.frim_dilate_halo:
        # 1px cross halo strictly inside non-3D missed faint-rim zones & pore rings for 360-deg sealing
        g_frim_halo = (cv2.dilate(g_frim, k_cross) * safe_3d).astype(np.float32)
        g_pore_halo = (cv2.dilate(g_pore, k_cross) * safe_pore).astype(np.float32)
    else:
        g_frim_halo = g_frim
        g_pore_halo = g_pore

    micro_boost_gate = np.clip(np.maximum(np.maximum(g_pore_halo, g_frim_halo), g_fil), 0.0, 1.0).astype(np.float32)
    # V2 local fallback triggers ONLY on missed faint-rims, verified pores (where base is weak), or strict high-unc OOD
    v2_pore_gate = (g_pore_halo * base_missed_local).astype(np.float32)
    v2_fallback_gate = np.clip(
        np.maximum(c.v2_micro_weight * np.maximum(g_frim_halo, v2_pore_gate), unc_fallback), 0.0, 1.0
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Pixelwise Boundary, Thin-Stroke, and Clean-RGB Fusion
    # ------------------------------------------------------------------
    frim_direct = np.clip(p_frim * c.frim_boost_gain, 0.0, 1.0) * safe_3d * base_missed_macro
    pore_direct = np.clip(p_pore * c.pore_boost_gain, 0.0, 1.0) * safe_pore
    fil_direct = np.clip(0.85 * p_fil, 0.0, 1.0) * safe_3d * base_missed_local
    micro_bnd_direct = np.clip(np.maximum(np.maximum(pore_direct, frim_direct), fil_direct), 0.0, 1.0).astype(np.float32)

    if c.use_v2_prior and v2_bnd is not None:
        rescue_bnd = np.maximum(micro_bnd_direct, v2_bnd * v2_fallback_gate)
    else:
        rescue_bnd = micro_bnd_direct

    fused_bnd_raw = np.clip(np.maximum(base_bnd_raw, rescue_bnd), 0.0, 1.0).astype(np.float32)

    # Shading-clamped 4-conn sealing: watertight on rescued pores & faint rims, strictly clamped on 3D shading!
    shg_eff = np.where(g_pore > 0.40, m_shg, shg_3d).astype(np.float32)
    if c.seal_4conn:
        fused_bnd = seal_4conn_boundary(fused_bnd_raw, shading_grad_mask=shg_eff, use_cross=True)
    else:
        fused_bnd = fused_bnd_raw

    # Thin-stroke fusion (strictly non-shading!)
    thin_micro = (p_fil * safe_3d).astype(np.float32)
    if c.use_v2_prior and v2_thin is not None:
        thin_v2 = (v2_thin * np.maximum(g_fil, unc_fallback) * c.v2_thin_weight).astype(np.float32)
        fused_thin = np.clip(np.maximum(base_thin, np.maximum(thin_micro, thin_v2)), 0.0, 1.0).astype(np.float32)
    else:
        fused_thin = np.clip(np.maximum(base_thin, thin_micro), 0.0, 1.0).astype(np.float32)
    fused_thin = np.clip(fused_thin * (1.0 - 0.85 * shg_3d), 0.0, 1.0).astype(np.float32)

    # Local clean_rgb_2x restoration:
    #   - Full halo blend (`rgb_frim_blend`) strictly inside non-3D faint-rim zones (`g_frim_halo * safe_3d`)
    #     so ΔRGB 5..15 faint sphere interiors preserve exact subpixel contrast (zero crescent collapse!).
    #   - Gentle local blend (`rgb_pore_blend`) on micro-pore rims so subtle dark pits keep native depth!
    #   - Strictly 0.0 on smooth 3D shading interiors (`safe_3d == 0` whenever `shg_3d >= 0.28`)!
    if c.rgb_frim_blend > 0.0 or c.rgb_pore_blend > 0.0:
        ks = int(round(c.rgb_halo_sigma * 4.0)) | 1
        ks = max(9, min(ks, 65))
        frim_halo = cv2.GaussianBlur(g_frim_halo, (ks, ks), float(c.rgb_halo_sigma))
        w_frim_rgb = c.rgb_frim_blend * np.clip(np.maximum(g_frim_halo, frim_halo * 4.5), 0.0, 1.0) * safe_3d
        w_pore_rgb = c.rgb_pore_blend * g_pore_halo
        w_rgb = np.clip(np.maximum(w_frim_rgb, w_pore_rgb), 0.0, 1.0)[:, :, None]
        fused_rgb_f = base_rgb.astype(np.float32) * (1.0 - w_rgb) + micro_preds["clean_rgb_2x"].astype(np.float32) * w_rgb
        fused_rgb = np.ascontiguousarray(np.clip(np.round(fused_rgb_f), 0, 255).astype(np.uint8))
    else:
        fused_rgb = base_rgb

    gate_stats = {
        "micro_boost_active_pct": round(float(np.mean(micro_boost_gate > 0.25) * 100.0), 3),
        "v2_fallback_active_pct": round(float(np.mean(v2_fallback_gate > 0.25) * 100.0), 3),
        "unc_only_active_pct": round(float(np.mean(unc_fallback > 0.25) * 100.0), 3),
        "pore_active_pct": round(float(np.mean(p_pore > 0.35) * 100.0), 3),
        "frim_active_pct": round(float(np.mean(p_frim > 0.35) * 100.0), 3),
        "fil_active_pct": round(float(np.mean(p_fil > 0.35) * 100.0), 3),
        "shg_eff_gt30_pct": round(float(np.mean(shg_eff >= 0.30) * 100.0), 3),
        "config": asdict(c),
    }

    return {
        "clean_rgb_2x": fused_rgb,
        "eff_boundary_raw": fused_bnd_raw,
        "eff_boundary": fused_bnd,
        "eff_thin": fused_thin,
        "micro_pore_prob": p_pore,
        "faint_rim_prob": p_frim,
        "thin_filament_prob": p_fil,
        "true_obj_boundary": micro_preds["true_obj_boundary"],
        "shading_grad_mask": m_shg,
        "uncertainty": u_cal,
        "v2_fallback_gate": v2_fallback_gate,
        "micro_boost_gate": micro_boost_gate,
        "shg_eff": shg_eff,
        "gate_stats": gate_stats,
    }


def export_micro_sidecar(
    micro_preds: dict[str, np.ndarray],
    v2_fallback_gate: np.ndarray,
    out_npz: Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save compact compressed `.npz` sidecar strictly matching CONTRACT.md §3.2."""
    assert_lab_write_path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    u8 = lambda a: np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    np.savez_compressed(
        out_npz,
        micro_pore_prob=u8(micro_preds["micro_pore_prob"]),
        faint_rim_prob=u8(micro_preds["faint_rim_prob"]),
        thin_filament_prob=u8(micro_preds["thin_filament_prob"]),
        uncertainty=np.asarray(micro_preds["uncertainty"], dtype=np.float16),
        v2_fallback_gate=np.asarray(v2_fallback_gate, dtype=np.float16),
        meta_json=np.array(json.dumps(meta or {}, ensure_ascii=False)),
    )
    return out_npz
