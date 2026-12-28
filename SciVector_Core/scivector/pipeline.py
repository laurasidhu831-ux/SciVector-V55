#!/usr/bin/env python3
"""SciVector-Core Python Driver & Pluggable Backend for 科研分层SVG引擎_v01."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

from scivector.preprocess_v0 import predict_2x_v0

CORE_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = CORE_ROOT / "rust_core" / "target" / "release" / "sci-vector-core"


@dataclass
class VectorizeConfig:
    color_merge_lab: float = 11.5
    barrier_weight: float = 2.6
    min_region_area: float = 2.0  # in 1x px^2
    curve_tol_px: float = 0.42
    grad_fit_tol: float = 6.8
    stroke_bleed_px: float = 0.30
    palette_de: float = 7.2
    min_facet_area: float = 3.0  # in 1x px^2 (low-contrast residual micro-facets; preserves pores/dots)
    max_colors: int = 148
    enable_gradients: bool = True
    enable_circles: bool = True
    enable_palette_snap: bool = True
    enable_strokes: bool = True
    frontend: str = "v2"  # "v0" (analytical), "v1" (neural V1), "v2" (neural V2), or "v3" (experimental)
    model_path: str | None = None
    adaptive: bool = False  # V22 10-category Router_full + lowres_jpeg circle-locked f4_jpeg + raster photo warning


def _write_svbin(
    path: Path,
    w1x: int,
    h1x: int,
    scale: int,
    cfg: VectorizeConfig,
    clean_rgb: np.ndarray,
    orig_rgb: np.ndarray,
    boundary: np.ndarray,
    thin: np.ndarray,
) -> None:
    flags = 0
    if cfg.enable_gradients:
        flags |= 1
    if cfg.enable_circles:
        flags |= 2
    if cfg.enable_palette_snap:
        flags |= 4
    if cfg.enable_strokes:
        flags |= 8

    header = struct.pack(
        "<4sIIIIffffffffI",
        b"SVC2",
        w1x,
        h1x,
        scale,
        flags,
        float(cfg.color_merge_lab),
        float(cfg.barrier_weight),
        float(cfg.min_region_area),
        float(cfg.curve_tol_px),
        float(cfg.grad_fit_tol),
        float(cfg.stroke_bleed_px),
        float(cfg.palette_de),
        float(cfg.min_facet_area),
        int(max(0, cfg.max_colors)),
    )
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(clean_rgb, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(orig_rgb, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(boundary, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(thin, dtype=np.float32).tobytes())


def vectorize_array(
    rgb_1x: np.ndarray,
    output_svg: Path,
    cfg: VectorizeConfig | None = None,
    debug_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = cfg or VectorizeConfig()
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust binary not found at {RUST_BIN}. Run cargo build --release.")

    t0 = time.perf_counter()
    h1x, w1x = rgb_1x.shape[:2]

    cfg_eff = cfg
    adaptive_meta: dict[str, Any] | None = None
    if cfg.adaptive and cfg.frontend == "v2":
        from scivector.adaptive_v22 import apply_policy_to_config, predict_2x_adaptive_v22

        clean_2x, orig_2x, b_2x, thin_2x, route_report = predict_2x_adaptive_v22(
            rgb_1x, model_path=cfg.model_path
        )
        cfg_eff = apply_policy_to_config(cfg, route_report.policy)
        adaptive_meta = route_report.to_dict()
    elif cfg.frontend == "v3":
        from scivector.preprocess_v1 import predict_2x_v3

        clean_2x, orig_2x, b_2x, thin_2x = predict_2x_v3(rgb_1x, model_path=cfg.model_path)
    elif cfg.frontend == "v2":
        from scivector.preprocess_v1 import predict_2x_v2

        clean_2x, orig_2x, b_2x, thin_2x = predict_2x_v2(rgb_1x, model_path=cfg.model_path)
    elif cfg.frontend == "v1":
        from scivector.preprocess_v1 import predict_2x_v1

        clean_2x, orig_2x, b_2x, thin_2x = predict_2x_v1(rgb_1x, model_path=cfg.model_path)
    elif cfg.frontend == "v0":
        clean_2x, orig_2x, b_2x, thin_2x = predict_2x_v0(rgb_1x)
    else:
        raise ValueError(
            f"Unsupported frontend {cfg.frontend!r}; expected one of 'v0', 'v1', 'v2', 'v3'."
        )
    t_pre = time.perf_counter() - t0

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(clean_2x).save(debug_dir / "stage2a_clean_2x.png")
        Image.fromarray(np.clip(b_2x * 255.0, 0, 255).astype(np.uint8)).save(debug_dir / "stage2a_boundary_2x.png")
        Image.fromarray(np.clip(thin_2x * 255.0, 0, 255).astype(np.uint8)).save(debug_dir / "stage2a_thin_2x.png")

    scale = clean_2x.shape[1] // w1x
    with tempfile.TemporaryDirectory() as td:
        svbin = Path(td) / "input.svbin"
        stats_json = Path(td) / "stats.json"
        _write_svbin(svbin, w1x, h1x, scale, cfg_eff, clean_2x, orig_2x, b_2x, thin_2x)
        t_rust0 = time.perf_counter()
        subprocess.run(
            [str(RUST_BIN), str(svbin), str(output_svg), str(stats_json)],
            capture_output=True,
            text=True,
            check=True,
        )
        t_rust = time.perf_counter() - t_rust0
        stats = json.loads(stats_json.read_text(encoding="utf-8"))

    stats["frontend"] = cfg.frontend
    stats["adaptive_enabled"] = bool(cfg.adaptive)
    if adaptive_meta is not None:
        stats["adaptive_v22"] = adaptive_meta
        stats["preserve_raster_warning"] = bool(adaptive_meta["preserve_raster_warning"])
    elif cfg.adaptive:
        stats["adaptive_skipped_reason"] = f"frontend={cfg.frontend}!=v2"
        stats["preserve_raster_warning"] = False
    stats["python_preprocess_sec"] = round(t_pre, 4)
    stats["rust_wall_sec"] = round(t_rust, 4)
    stats["total_wall_sec"] = round(time.perf_counter() - t0, 4)
    return stats


def _load_rgb_on_white(path: Path) -> np.ndarray:
    """Load any PNG/JPG/RGBA/LA/P image as RGB, alpha-compositing transparent pixels onto white."""
    with Image.open(path) as im:
        has_alpha = (
            im.mode in ("RGBA", "LA", "PA")
            or (im.mode == "P" and "transparency" in im.info)
        )
        if has_alpha:
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(bg, rgba).convert("RGB")
            return np.array(comp, dtype=np.uint8)
        return np.array(im.convert("RGB"), dtype=np.uint8)


def vectorize_file(
    input_png: Path,
    output_svg: Path,
    cfg: VectorizeConfig | None = None,
    debug_dir: Path | None = None,
) -> dict[str, Any]:
    rgb = _load_rgb_on_white(input_png)
    return vectorize_array(rgb, output_svg, cfg=cfg, debug_dir=debug_dir)


class SciVectorLocalBackend:
    """Drop-in local backend compatible with 科研分层SVG引擎_v01/engine/vectorize_backends.py."""

    def __init__(self, cfg: VectorizeConfig | None = None) -> None:
        self.cfg = cfg or VectorizeConfig()

    def vectorize_png(self, png_path: Path, output_svg_path: Path) -> dict[str, Any]:
        stats = vectorize_file(png_path, output_svg_path, cfg=self.cfg)
        return {
            "backend": f"scivector_local_{self.cfg.frontend}",
            "credits_used_this_call": 0,
            **stats,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="SciVector-Core CLI")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frontend", choices=["v0", "v1", "v2", "v3"], default="v2")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--merge-lab", type=float, default=11.5)
    ap.add_argument("--barrier-weight", type=float, default=2.6)
    ap.add_argument("--curve-tol", type=float, default=0.42)
    ap.add_argument("--grad-tol", type=float, default=6.8)
    ap.add_argument("--bleed", type=float, default=0.30)
    ap.add_argument("--palette-de", type=float, default=7.2)
    ap.add_argument("--min-facet", type=float, default=3.0)
    ap.add_argument("--max-colors", type=int, default=148)
    ap.add_argument("--no-gradients", action="store_true")
    ap.add_argument("--no-circles", action="store_true")
    ap.add_argument("--no-strokes", action="store_true")
    adp_grp = ap.add_mutually_exclusive_group()
    adp_grp.add_argument("--adaptive", dest="adaptive", action="store_true", default=False, help="Enable V22 10-category adaptive routing + lowres_jpeg f4_jpeg + raster warning.")
    adp_grp.add_argument("--no-adaptive", dest="adaptive", action="store_false", default=False, help="Disable V22 adaptive routing (default).")
    ap.add_argument("--debug-dir", type=Path, default=None)
    ap.add_argument("--semantic-plan", type=Path, default=None, help="Optional Agent semantic gradient JSON plan.")
    sem_grp = ap.add_mutually_exclusive_group()
    sem_grp.add_argument(
        "--semantic",
        "--semantic-v18",
        dest="semantic_v18",
        action="store_true",
        default=False,
        help="Run V18 verified OCR/native text, chart & motif hierarchy layer.",
    )
    sem_grp.add_argument(
        "--no-semantic",
        "--no-semantic-v18",
        dest="semantic_v18",
        action="store_false",
        default=False,
        help="Disable semantic layer (default).",
    )
    ap.add_argument("--ocr-cache", type=Path, default=None, help="Optional JSON cache path for deterministic OCR replay.")
    ap.add_argument("--semantic-engine", choices=["v23", "v18"], default="v18", help="Semantic layer backend when --semantic is enabled.")
    ap.add_argument("--v23-profile", choices=["fast-geometry", "high-fidelity", "scientific-strict", "editable-illustration", "auto"], default="scientific-strict", help="Profile for --semantic-engine v23.")
    ap.add_argument("--v18-no-text", action="store_true", help="With --semantic-v18, skip native <text> recovery.")
    ap.add_argument("--v18-no-charts", action="store_true", help="With --semantic-v18, skip chart recognition.")
    ap.add_argument("--v18-no-motifs", action="store_true", help="With --semantic-v18, skip repeating motif clustering.")
    args = ap.parse_args()

    cfg = VectorizeConfig(
        color_merge_lab=args.merge_lab,
        barrier_weight=args.barrier_weight,
        curve_tol_px=args.curve_tol,
        grad_fit_tol=args.grad_tol,
        stroke_bleed_px=args.bleed,
        palette_de=args.palette_de,
        min_facet_area=args.min_facet,
        max_colors=args.max_colors,
        enable_gradients=not args.no_gradients,
        enable_circles=not args.no_circles,
        enable_strokes=not args.no_strokes,
        frontend=args.frontend,
        model_path=args.model,
        adaptive=args.adaptive,
    )
    stats = vectorize_file(args.input, args.output, cfg=cfg, debug_dir=args.debug_dir)
    if args.semantic_plan is not None:
        from scivector.semantic_director import apply_semantic_plan

        orig_rgb = _load_rgb_on_white(args.input)
        plan_obj = json.loads(args.semantic_plan.read_text(encoding="utf-8"))
        stats["semantic_director"] = apply_semantic_plan(orig_rgb, args.output, plan_obj, args.output)
    if args.semantic_v18:
        if args.semantic_engine == "v23":
            from scivector.semantic_v23 import process_svg_v23

            stats["semantic_v23"] = process_svg_v23(
                orig_png=args.input,
                input_svg=args.output,
                output_svg=args.output,
                profile=args.v23_profile,
                verify_full_render=True,
                ocr_cache=args.ocr_cache.resolve() if args.ocr_cache is not None else None,
            )
        else:
            from scivector.semantic_v18 import process_svg_v18

            stats["semantic_v18"] = process_svg_v18(
                orig_png=args.input,
                input_svg=args.output,
                output_svg=args.output,
                enable_text_recovery=not args.v18_no_text,
                enable_chart_recognition=not args.v18_no_charts,
                enable_primitive_upgrade=not args.v18_no_charts,
                enable_motif_grouping=not args.v18_no_motifs,
                verify_full_render=True,
                ocr_cache=args.ocr_cache.resolve() if args.ocr_cache is not None else None,
            )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
