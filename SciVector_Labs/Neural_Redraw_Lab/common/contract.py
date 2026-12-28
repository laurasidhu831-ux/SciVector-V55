#!/usr/bin/env python3
"""Unified tensor, checkpoint, Hann-tiled inference, and fixed-V42A2 interface for Neural_Redraw_Lab.

STRICT ISOLATION:
  - Read-only references to `SciVector_Core/` and `Artisan_IV_Neural/`.
  - All writes MUST stay inside `SciVector_Labs/Neural_Redraw_Lab/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

LAB_ROOT = Path(__file__).resolve().parents[1]
SCIVECTOR_LABS_ROOT = LAB_ROOT.parent
SVG_DEV_ROOT = SCIVECTOR_LABS_ROOT.parent
CORE_ROOT = SVG_DEV_ROOT / "SciVector_Core"
A4_ROOT = CORE_ROOT / "Artisan_IV_Neural"
DATASET_V4_DIR = A4_ROOT / "02_training_data" / "dataset_v4"
V2_CKPT_PATH = CORE_ROOT / "models" / "subpixel_vector_net_v2.pt"
V42A2_BIN_PATH = A4_ROOT / "V41_neural" / "V41_unified_rust" / "sci-vector-core-v42a2"
V401_BIN_PATH = A4_ROOT / "00_baselines" / "binaries" / "sci-vector-core-v40.1"
DEFAULT_PYTHON = SCIVECTOR_LABS_ROOT / "NeuralVector" / ".venv" / "bin" / "python"

NRL_SCHEMA_VERSION = "nrl_v1"

ENV_CLEAN = {k: v for k, v in os.environ.items() if not k.startswith("SCIVECTOR_V")}
ENV_V401 = {
    **ENV_CLEAN,
    "SCIVECTOR_V29_ABSTRACT": "c",
    "SCIVECTOR_V30_MODE": "artisan2_safe",
    "SCIVECTOR_V37A_MODE": "2",
}
ENV_V42A2_ALL = {
    **ENV_V401,
    "SCIVECTOR_V42A_PASS35_GATE": "1",
    "SCIVECTOR_V42A_PAL_EXEMPT": "1",
    "SCIVECTOR_V42A_SHADE_RAG": "1",
    "SCIVECTOR_V42A_ANTI_DIP": "1",
}


def assert_lab_write_path(path: Path) -> Path:
    """Hard guardrail: refuse any write outside Neural_Redraw_Lab (except system tmp)."""
    rp = path.resolve()
    lr = LAB_ROOT.resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    if lr not in rp.parents and rp != lr and tmp_root not in rp.parents:
        raise PermissionError(f"Write blocked outside Neural_Redraw_Lab: {rp}")
    return rp


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_device(device_override: str | None = None) -> torch.device:
    if device_override:
        return torch.device(device_override)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def save_nrl_checkpoint(
    path: Path,
    model: torch.nn.Module,
    arch: str,
    version: str,
    config: dict[str, Any],
    epoch: int,
    metrics: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save resumable checkpoint inside Neural_Redraw_Lab and return manifest metadata + SHA-256."""
    assert_lab_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": NRL_SCHEMA_VERSION,
        "arch": arch,
        "version": version,
        "config": config,
        "epoch": int(epoch),
        "metrics": metrics,
        "saved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload["extra"] = extra

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    digest = sha256_file(path)
    meta = {
        "path": str(path),
        "arch": arch,
        "version": version,
        "epoch": int(epoch),
        "sha256": digest,
        "bytes": path.stat().st_size,
        "metrics": metrics,
    }
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def load_nrl_checkpoint(
    path: Path,
    expected_sha256: str | None = None,
    map_location: str = "cpu",
) -> tuple[dict[str, Any], str]:
    """Load checkpoint with optional hard SHA-256 check (zero silent fallback)."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha}")
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    if ckpt.get("schema_version") != NRL_SCHEMA_VERSION:
        raise ValueError(f"Unexpected schema_version in {path}: {ckpt.get('schema_version')!r}")
    return ckpt, actual_sha


def _make_hann_window_2x(
    th2: int,
    tw2: int,
    overlap_1x: int,
    touch_top: bool,
    touch_bottom: bool,
    touch_left: bool,
    touch_right: bool,
) -> np.ndarray:
    """Zero-floor raised-cosine Hann window in 2x coordinates (exact partition of unity)."""
    wy = np.ones(th2, dtype=np.float32)
    wx = np.ones(tw2, dtype=np.float32)
    guard = min(overlap_1x, th2 // 6, tw2 // 6)
    ramp = min(overlap_1x * 2, (th2 - 2 * guard) // 2, (tw2 - 2 * guard) // 2)
    if ramp > 1:
        idx = np.arange(ramp, dtype=np.float32)
        cos_up = 0.5 * (1.0 - np.cos(np.pi * (idx + 0.5) / float(ramp)))
        cos_dn = cos_up[::-1]
        if not touch_top:
            wy[:guard] = 0.0
            wy[guard : guard + ramp] = cos_up
        if not touch_bottom:
            wy[th2 - guard :] = 0.0
            wy[th2 - guard - ramp : th2 - guard] = cos_dn
        if not touch_left:
            wx[:guard] = 0.0
            wx[guard : guard + ramp] = cos_up
        if not touch_right:
            wx[tw2 - guard :] = 0.0
            wx[tw2 - guard - ramp : tw2 - guard] = cos_dn
    return wy[:, None] * wx[None, :]


def _compute_tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = max(64, tile - overlap * 2)
    starts = list(range(0, max(1, length - tile + 1), step))
    if not starts or starts[-1] + tile < length:
        starts.append(max(0, length - tile))
    return list(dict.fromkeys(starts))


@torch.no_grad()
def hann_tile_infer(
    rgb_1x: np.ndarray,
    tile_fn: Callable[[torch.Tensor, int, int], dict[str, np.ndarray]],
    tile: int = 384,
    overlap: int = 48,
    device: torch.device | None = None,
    pad_multiple: int = 8,
) -> dict[str, np.ndarray]:
    """Run arbitrary multi-head 2x model via seamless zero-floor Hann tiling.

    `tile_fn(xt, ph2, pw2)` receives `(1, 3, H_pad, W_pad)` float32 in [0, 1]
    and returns a dict of float32 numpy arrays of shape `(ph2, pw2)` or `(ph2, pw2, C)`.
    """
    dev = device or select_device()
    h, w = rgb_1x.shape[:2]
    h2, w2 = h * 2, w * 2
    pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
    pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
    img_pad = cv2.copyMakeBorder(rgb_1x, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
    hp, wp = img_pad.shape[:2]
    hp2, wp2 = hp * 2, wp * 2

    acc_w = np.zeros((hp2, wp2), dtype=np.float32)
    acc: dict[str, np.ndarray] = {}

    ys = _compute_tile_starts(hp, tile, overlap)
    xs = _compute_tile_starts(wp, tile, overlap)

    for y0 in ys:
        y1 = min(hp, y0 + tile)
        for x0 in xs:
            x1 = min(wp, x0 + tile)
            patch = img_pad[y0:y1, x0:x1]
            ph, pw = patch.shape[:2]
            ep_h = (pad_multiple - ph % pad_multiple) % pad_multiple
            ep_w = (pad_multiple - pw % pad_multiple) % pad_multiple
            if ep_h or ep_w:
                patch = cv2.copyMakeBorder(patch, 0, ep_h, 0, ep_w, cv2.BORDER_REPLICATE)
            xt = (
                torch.from_numpy(np.ascontiguousarray(patch).transpose(2, 0, 1))
                .float()
                .unsqueeze(0)
                .to(dev)
                / 255.0
            )
            ph2, pw2 = ph * 2, pw * 2
            win = _make_hann_window_2x(
                th2=ph2,
                tw2=pw2,
                overlap_1x=overlap,
                touch_top=(y0 == 0),
                touch_bottom=(y1 == hp),
                touch_left=(x0 == 0),
                touch_right=(x1 == wp),
            )
            outs = tile_fn(xt, ph2, pw2)
            sy0, sy1 = y0 * 2, y1 * 2
            sx0, sx1 = x0 * 2, x1 * 2
            acc_w[sy0:sy1, sx0:sx1] += win
            for k, arr in outs.items():
                arr_f = np.asarray(arr, dtype=np.float32)
                if k not in acc:
                    shape = (hp2, wp2) if arr_f.ndim == 2 else (hp2, wp2, arr_f.shape[2])
                    acc[k] = np.zeros(shape, dtype=np.float32)
                if arr_f.ndim == 2:
                    acc[k][sy0:sy1, sx0:sx1] += arr_f[:ph2, :pw2] * win
                else:
                    acc[k][sy0:sy1, sx0:sx1] += arr_f[:ph2, :pw2, :] * win[:, :, None]

    if dev.type == "mps":
        torch.mps.empty_cache()

    inv_w = 1.0 / np.maximum(acc_w[:h2, :w2], 1e-6)
    result: dict[str, np.ndarray] = {}
    for k, buf in acc.items():
        sl = buf[:h2, :w2]
        result[k] = np.ascontiguousarray(sl * inv_w if sl.ndim == 2 else sl * inv_w[:, :, None], dtype=np.float32)
    return result


def seal_4conn_boundary(
    bnd_2x: np.ndarray,
    shading_grad_mask: np.ndarray | None = None,
    use_cross: bool = True,
) -> np.ndarray:
    """Standard 3x3 cross 4-conn boundary sealing clamped inside smooth shading."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)) if use_cross else np.ones((3, 3), np.uint8)
    dil = cv2.dilate(bnd_2x.astype(np.float32), kernel)
    if shading_grad_mask is not None:
        dil = np.where(
            shading_grad_mask > 0.30,
            np.minimum(dil, np.clip(bnd_2x * 1.15, 0.0, 1.0)),
            dil,
        )
    return np.ascontiguousarray(np.clip(dil, 0.0, 1.0), dtype=np.float32)


def load_rgb_on_white(img_path: Path) -> np.ndarray:
    if str(CORE_ROOT) not in sys.path:
        sys.path.insert(0, str(CORE_ROOT))
    from scivector.pipeline import _load_rgb_on_white

    loaded = _load_rgb_on_white(img_path)
    return loaded[0] if isinstance(loaded, tuple) else loaded


def run_fixed_v42a2_from_preds(
    rgb_1x: np.ndarray,
    clean_rgb_2x: np.ndarray,
    eff_boundary: np.ndarray,
    eff_thin: np.ndarray,
    output_svg: Path,
    stats_out: Path | None = None,
    rust_bin: Path = V42A2_BIN_PATH,
    rust_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run the frozen `sci-vector-core-v42a2` backend on standardized 2x frontend tensors.

    Required tensor shapes for input `(H, W, 3)` uint8:
      - `clean_rgb_2x`: `(2H, 2W, 3)` uint8
      - `eff_boundary`: `(2H, 2W)` float32 in `[0, 1]`
      - `eff_thin`: `(2H, 2W)` float32 in `[0, 1]`
    """
    assert_lab_write_path(output_svg)
    if stats_out is not None:
        assert_lab_write_path(stats_out)
    if not rust_bin.exists():
        raise FileNotFoundError(f"Fixed V42A2 binary not found: {rust_bin}")

    if str(CORE_ROOT) not in sys.path:
        sys.path.insert(0, str(CORE_ROOT))
    from scivector.pipeline import VectorizeConfig, _write_svbin

    h1x, w1x = rgb_1x.shape[:2]
    h2, w2 = h1x * 2, w1x * 2
    assert clean_rgb_2x.shape == (h2, w2, 3) and clean_rgb_2x.dtype == np.uint8
    assert eff_boundary.shape == (h2, w2)
    assert eff_thin.shape == (h2, w2)

    orig_rgb_2x = cv2.resize(rgb_1x, (w2, h2), interpolation=cv2.INTER_CUBIC)
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    env_use = rust_env if rust_env is not None else ENV_V42A2_ALL

    with tempfile.TemporaryDirectory(prefix="nrl_v42a2_") as td:
        svbin = Path(td) / "input.svbin"
        st_path = stats_out if stats_out is not None else (Path(td) / "stats.json")
        st_path.parent.mkdir(parents=True, exist_ok=True)
        _write_svbin(
            svbin,
            w1x=w1x,
            h1x=h1x,
            scale=2,
            cfg=VectorizeConfig(frontend="v2"),
            clean_rgb=np.ascontiguousarray(clean_rgb_2x, dtype=np.uint8),
            orig_rgb=np.ascontiguousarray(orig_rgb_2x, dtype=np.uint8),
            boundary=np.ascontiguousarray(eff_boundary, dtype=np.float32),
            thin=np.ascontiguousarray(eff_thin, dtype=np.float32),
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(rust_bin), str(svbin), str(output_svg), str(st_path)],
            env=env_use,
            capture_output=True,
            text=True,
        )
        wall_s = round(time.perf_counter() - t0, 4)
        if proc.returncode != 0:
            raise RuntimeError(f"sci-vector-core-v42a2 failed: {proc.stderr[-1000:]}")
        rust_stats = json.loads(st_path.read_text(encoding="utf-8"))

    svg_check = check_pure_vector_svg(output_svg)
    return {
        "output_svg": str(output_svg),
        "output_svg_sha256": sha256_file(output_svg),
        "rust_bin": str(rust_bin),
        "rust_bin_sha256": sha256_file(rust_bin),
        "rust_wall_s": wall_s,
        "rust_stats": rust_stats,
        "svg_hygiene": svg_check,
    }


def check_pure_vector_svg(svg_path: Path) -> dict[str, Any]:
    """Verify strict pure-vector SVG compliance (zero <image>, zero data:image, zero foreignObject)."""
    txt = svg_path.read_text(encoding="utf-8", errors="replace")
    has_image_tag = bool(re.search(r"<\s*image\b", txt, re.I))
    has_data_image = "data:image/" in txt.lower()
    has_foreign = bool(re.search(r"<\s*foreignObject\b", txt, re.I))
    fe_blur_count = len(re.findall(r"<\s*feGaussianBlur\b", txt, re.I))
    lin_grads = len(re.findall(r"<\s*linearGradient\b", txt, re.I))
    rad_grads = len(re.findall(r"<\s*radialGradient\b", txt, re.I))
    paths = len(re.findall(r"<\s*path\b", txt, re.I))
    return {
        "pure_vector_ok": not (has_image_tag or has_data_image or has_foreign),
        "has_image_tag": has_image_tag,
        "has_data_image": has_data_image,
        "has_foreign_object": has_foreign,
        "fe_blur_count": fe_blur_count,
        "linear_gradients": lin_grads,
        "radial_gradients": rad_grads,
        "path_count": paths,
        "bytes": svg_path.stat().st_size,
    }


class TrainingLogger:
    """Standardized epoch curve & failure logger writing JSONL + curve PNG."""

    def __init__(self, log_dir: Path, run_name: str) -> None:
        assert_lab_write_path(log_dir)
        self.log_dir = log_dir
        self.run_name = run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.log_dir / f"{run_name}_history.json"
        self.failure_log = self.log_dir / f"{run_name}_failures.log"
        self.records: list[dict[str, Any]] = []
        if self.history_path.exists():
            try:
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self.records = data
            except Exception:
                pass

    def log_epoch(self, epoch: int, metrics: dict[str, Any]) -> None:
        rec = {"epoch": int(epoch), "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **metrics}
        self.records.append(rec)
        self.history_path.write_text(json.dumps(self.records, indent=2, ensure_ascii=False), encoding="utf-8")

    def log_failure(self, stage: str, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.failure_log.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] [{stage}] {message}\n")

    def plot_curves(self, keys: list[str], out_png: Path | None = None) -> Path | None:
        if not self.records:
            return None
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        target = out_png or (self.log_dir / f"{self.run_name}_curves.png")
        assert_lab_write_path(target)
        epochs = [r["epoch"] for r in self.records]
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
        for k in keys:
            ys = [r.get(k) for r in self.records]
            if any(y is not None for y in ys):
                ax.plot(epochs, [np.nan if y is None else float(y) for y in ys], marker="o", ms=3, label=k)
        ax.set_title(f"{self.run_name} Training Curves")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(target)
        plt.close(fig)
        return target
