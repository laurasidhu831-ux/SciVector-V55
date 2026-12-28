#!/usr/bin/env python3
"""Project Artisan V (V49-V54) Shared Cross-Module Interface & Guardrails.

Single source of truth for inter-module data contracts, deterministic same-scale
SVG rendering, pure-vector & structural integrity auditing, and frozen V48
frontend bridging across V49, V50, V51, V52, V53, and V54.

HARD RULES:
  - Strictly text-free scientific illustrations (TEXT_OCR_WEIGHT = 0.0).
  - Pure Illustrator-native SVG 1.1 ONLY:
      * 0 <image> tags, 0 Base64 / data:image/ URIs
      * 0 <feGaussianBlur> filters
      * 0 pixel-rect mosaics
      * clip_ok == True (0 orphaned / 0 dangling <clipPath>)
      * Every <radialGradient> focal clamped to dist(f, c) <= 0.80 * r
      * ShMis == 0, real cracks guarded, pores preserved
      * Exact pixel-identical (max_abs_diff == 0) ALWAYS -> TIE
  - Never mutate read-only Artisan II/III/IV or private customer paths.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Canonical Paths (Read-only upstream imports; zero mutation outside A5)
# ---------------------------------------------------------------------------
A5_ROOT = Path(__file__).resolve().parents[1]
CORE_ROOT = A5_ROOT.parent
A4_ROOT = CORE_ROOT / "Artisan_IV_Neural"
A4_BENCH = A4_ROOT / "benchmarks"
A4_V48 = A4_ROOT / "V48_fusion"

for _p in (str(CORE_ROOT), str(A4_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.topology_audit import (  # noqa: E402
    render_svg_to_rgb,
    audit_svg_topology,
    load_rgb_on_white,
)
from artisan_iv_eval import (  # noqa: E402
    TEXT_OCR_WEIGHT,
    assert_public_safe_path,
    check_clip_integrity,
    check_zero_raster,
    evaluate_pore_preservation,
)

assert TEXT_OCR_WEIGHT == 0.0, "Artisan V hard rule: text/OCR weight MUST be 0%"

# ---------------------------------------------------------------------------
# Schema Enums & Constants
# ---------------------------------------------------------------------------
ObjectRole = Literal[
    "cell_body",
    "vessel",
    "pore",
    "sphere",
    "crystal",
    "filament",
    "organelle",
    "background",
    "other",
]

VALID_OBJECT_ROLES: tuple[str, ...] = (
    "cell_body",
    "vessel",
    "pore",
    "sphere",
    "crystal",
    "filament",
    "organelle",
    "background",
    "other",
)

FRONTEND_MAP_KEYS: tuple[str, ...] = (
    "clean_rgb_2x",
    "obj_bnd",
    "int_bnd",
    "shading_grad",
    "thin_stroke",
    "highlight",
    "shadow",
    "alpha",
    "uncertainty",
    "albedo",
    "shading",
    "normal",
    "material_type",
)

MATERIAL_TYPE_ENUM: dict[int, str] = {
    0: "bg",
    1: "flat",
    2: "linear_grad",
    3: "radial_3d",
    4: "tubular",
    5: "translucent",
    6: "cavity_ao",
}

MAX_RADIAL_FOCAL_RATIO: float = 0.80
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Core Cross-Module Data Contracts (V49 <-> V50 <-> V51 <-> V52 <-> V53 <-> V54)
# ---------------------------------------------------------------------------
@dataclass
class DecisionEntry:
    """Auditable per-object or global routing / rollback decision record."""

    stage: str
    obj_id: str
    action: str
    reason: str
    accepted: bool = True
    metrics_before: dict[str, Any] = field(default_factory=dict)
    metrics_after: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DecisionEntry":
        return cls(
            stage=str(d["stage"]),
            obj_id=str(d["obj_id"]),
            action=str(d["action"]),
            reason=str(d["reason"]),
            accepted=bool(d.get("accepted", True)),
            metrics_before=dict(d.get("metrics_before", {})),
            metrics_after=dict(d.get("metrics_after", {})),
            timestamp_utc=str(d.get("timestamp_utc") or utc_now_iso()),
        )


@dataclass
class ObjectRecord:
    """Semantic vector object record shared across V49-V54 stages."""

    obj_id: str
    role: ObjectRole
    base_path_id: str
    child_detail_ids: list[str] = field(default_factory=list)
    shading_layer_ids: list[str] = field(default_factory=list)
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    confidence: float = 1.0
    route_chosen: str = "v48d_inherit"
    rollback_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in VALID_OBJECT_ROLES:
            raise ValueError(
                f"Invalid ObjectRecord.role='{self.role}'. Must be one of {VALID_OBJECT_ROLES}."
            )
        if len(self.bbox) != 4:
            raise ValueError(f"ObjectRecord.bbox must have 4 floats (x0, y0, x1, y1), got {self.bbox}")
        self.bbox = tuple(float(v) for v in self.bbox)  # type: ignore[assignment]
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ObjectRecord":
        bb = d.get("bbox", (0.0, 0.0, 0.0, 0.0))
        return cls(
            obj_id=str(d["obj_id"]),
            role=str(d.get("role", "other")),  # type: ignore[arg-type]
            base_path_id=str(d.get("base_path_id", "")),
            child_detail_ids=list(d.get("child_detail_ids", [])),
            shading_layer_ids=list(d.get("shading_layer_ids", [])),
            bbox=(float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
            confidence=float(d.get("confidence", 1.0)),
            route_chosen=str(d.get("route_chosen", "v48d_inherit")),
            rollback_reason=d.get("rollback_reason"),
            metadata=dict(d.get("metadata", {})),
        )


@dataclass
class GuardrailStatus:
    """Pure-vector, geometry, topology, focal, pore, and pixel-TIE audit status."""

    pure_vector: bool
    zero_raster: bool
    sh_mis: int | None
    crack_px: int | None
    clip_ok: bool
    pore_preserved: bool
    # Extended diagnostics (always explicit, never hidden)
    image_tags: int = 0
    data_image_uris: int = 0
    fe_blur_count: int = 0
    tiny_rect_count: int = 0
    pixel_rect_mosaic: bool = False
    orphaned_clips: list[str] = field(default_factory=list)
    dangling_clips: list[str] = field(default_factory=list)
    focal_ok: bool = True
    radial_grad_count: int = 0
    max_focal_ratio: float = 0.0
    focal_violations: list[dict[str, Any]] = field(default_factory=list)
    pore_count: int = 0
    ref_pore_count: int = 0
    pore_recall: float = 1.0
    max_abs_diff: int | None = None
    pct_changed_px: float | None = None
    pixel_tie: bool | None = None
    vetoes: list[str] = field(default_factory=list)
    passed_all: bool = True

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "GuardrailStatus":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kw = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**kw)


@dataclass
class RedrawContext:
    """Shared mutable pipeline state passed sequentially through V49 -> V50 -> V51 -> V52 -> V53."""

    image_path: Path
    orig_rgb: np.ndarray
    width: int
    height: int
    frontend_maps: dict[str, np.ndarray | None] = field(default_factory=dict)
    svg_path: Path | None = None
    svg_tree: ET.Element | None = None
    objects: list[ObjectRecord] = field(default_factory=list)
    decision_log: list[DecisionEntry] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.image_path = Path(self.image_path)
        if self.svg_path is not None:
            self.svg_path = Path(self.svg_path)
        if self.orig_rgb.ndim != 3 or self.orig_rgb.shape[2] != 3:
            raise ValueError(f"orig_rgb must be [H, W, 3] RGB uint8, got shape {self.orig_rgb.shape}")
        if self.orig_rgb.dtype != np.uint8:
            self.orig_rgb = np.ascontiguousarray(np.clip(self.orig_rgb, 0, 255), dtype=np.uint8)
        h, w = int(self.orig_rgb.shape[0]), int(self.orig_rgb.shape[1])
        if self.width != w or self.height != h:
            raise ValueError(
                f"RedrawContext width/height ({self.width}x{self.height}) != orig_rgb ({w}x{h})"
            )
        # Ensure all 13 canonical frontend_maps keys exist (None if not yet populated)
        for k in FRONTEND_MAP_KEYS:
            self.frontend_maps.setdefault(k, None)

    @classmethod
    def from_image(
        cls,
        image_path: str | Path,
        svg_path: str | Path | None = None,
        frontend_maps: Mapping[str, np.ndarray | None] | None = None,
        objects: Sequence[ObjectRecord] | None = None,
        parse_svg: bool = True,
        enforce_public_safe: bool = True,
    ) -> "RedrawContext":
        ip = Path(image_path)
        if enforce_public_safe:
            assert_public_safe_path(ip)
        rgb, _alpha = load_rgb_on_white(ip)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        fmaps: dict[str, np.ndarray | None] = {k: None for k in FRONTEND_MAP_KEYS}
        if frontend_maps:
            for k, v in frontend_maps.items():
                fmaps[k] = v
        sp = Path(svg_path) if svg_path is not None else None
        tree: ET.Element | None = None
        if sp is not None and parse_svg and sp.exists():
            if enforce_public_safe:
                assert_public_safe_path(sp)
            tree = ET.fromstring(sp.read_text(encoding="utf-8", errors="replace"))
        return cls(
            image_path=ip,
            orig_rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
            width=w,
            height=h,
            frontend_maps=fmaps,
            svg_path=sp,
            svg_tree=tree,
            objects=list(objects) if objects else [],
        )

    def ensure_svg_tree(self) -> ET.Element:
        if self.svg_tree is not None:
            return self.svg_tree
        if self.svg_path is not None and self.svg_path.exists():
            self.svg_tree = ET.fromstring(self.svg_path.read_text(encoding="utf-8", errors="replace"))
            return self.svg_tree
        raise ValueError("RedrawContext has neither svg_tree nor an existing svg_path.")

    def svg_text(self) -> str:
        if self.svg_tree is not None:
            return ET.tostring(self.svg_tree, encoding="unicode")
        if self.svg_path is not None and self.svg_path.exists():
            return self.svg_path.read_text(encoding="utf-8", errors="replace")
        raise ValueError("RedrawContext has no SVG content.")

    def write_svg(self, out_path: str | Path) -> Path:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        txt = self.svg_text()
        if not txt.lstrip().startswith("<?xml"):
            txt = '<?xml version="1.0" encoding="UTF-8"?>\n' + txt
        op.write_text(txt, encoding="utf-8")
        self.svg_path = op
        return op

    def log_decision(
        self,
        stage: str,
        obj_id: str,
        action: str,
        reason: str,
        accepted: bool = True,
        metrics_before: dict[str, Any] | None = None,
        metrics_after: dict[str, Any] | None = None,
    ) -> DecisionEntry:
        entry = DecisionEntry(
            stage=stage,
            obj_id=obj_id,
            action=action,
            reason=reason,
            accepted=accepted,
            metrics_before=dict(metrics_before or {}),
            metrics_after=dict(metrics_after or {}),
        )
        self.decision_log.append(entry)
        return entry

    def get_object(self, obj_id: str) -> ObjectRecord | None:
        for obj in self.objects:
            if obj.obj_id == obj_id:
                return obj
        return None

    def available_frontend_maps(self) -> list[str]:
        return [k for k in FRONTEND_MAP_KEYS if self.frontend_maps.get(k) is not None]

    def export_state_dict(self) -> dict[str, Any]:
        """Serialize lightweight state (excluding raw image/tensor arrays) for logging/handoff."""
        return {
            "schema": "artisan_v_redraw_context_v1",
            "image_path": str(self.image_path),
            "width": self.width,
            "height": self.height,
            "svg_path": str(self.svg_path) if self.svg_path is not None else None,
            "available_frontend_maps": self.available_frontend_maps(),
            "n_objects": len(self.objects),
            "objects": [o.to_dict() for o in self.objects],
            "n_decisions": len(self.decision_log),
            "decision_log": [d.to_dict() for d in self.decision_log],
            "metadata": dict(self.metadata),
        }


@dataclass
class ModuleResult:
    """Standard return contract for every Artisan V module (V49, V50, V51, V52, V53)."""

    svg_out: Path | str
    elapsed_sec: float
    objects_modified: int
    objects_rolled_back: int
    decisions: list[DecisionEntry]
    guardrail_status: GuardrailStatus
    stage: str = ""
    extra_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "artisan_v_module_result_v1",
            "stage": self.stage,
            "svg_out": str(self.svg_out),
            "elapsed_sec": round(float(self.elapsed_sec), 4),
            "objects_modified": int(self.objects_modified),
            "objects_rolled_back": int(self.objects_rolled_back),
            "decisions": [d.to_dict() for d in self.decisions],
            "guardrail_status": self.guardrail_status.to_dict(),
            "extra_metrics": dict(self.extra_metrics),
        }


# ---------------------------------------------------------------------------
# Frozen V48 Frontend Adapter (Zero Glue Hacks!)
# ---------------------------------------------------------------------------
def build_frontend_maps_from_v48_bundle(bundle: Mapping[str, Any]) -> dict[str, np.ndarray | None]:
    """Map an in-memory V48 `compute_shared_neural_bundle()` dict into canonical `frontend_maps`.

    Populates all 13 canonical Artisan V keys:
      - `clean_rgb_2x`: [2H, 2W, 3] uint8 (`V41U_safe` blended clean RGB)
      - 1x semantic/material/geometry maps (`[H, W]` float32 / uint8 / `[H, W, 3]`):
        `obj_bnd`, `int_bnd`, `shading_grad`, `thin_stroke`, `highlight`, `shadow`,
        `alpha`, `uncertainty`, `albedo`, `shading`, `normal`, `material_type`
    """
    nm = bundle["neural_maps"]
    pu_safe = bundle["preds_v41u_safe"]
    h1x, w1x = int(bundle["h1x"]), int(bundle["w1x"])
    eff_thin_2x = pu_safe["eff_thin"]
    thin_1x = cv2.resize(
        np.asarray(eff_thin_2x, dtype=np.float32),
        (w1x, h1x),
        interpolation=cv2.INTER_AREA,
    )
    fmaps: dict[str, np.ndarray | None] = {
        "clean_rgb_2x": np.ascontiguousarray(pu_safe["clean_rgb_2x"], dtype=np.uint8),
        "obj_bnd": np.ascontiguousarray(nm.true_obj_boundary, dtype=np.float32),
        "int_bnd": np.ascontiguousarray(nm.internal_mat_boundary, dtype=np.float32),
        "shading_grad": np.ascontiguousarray(nm.shading_grad_mask, dtype=np.float32),
        "thin_stroke": np.ascontiguousarray(thin_1x, dtype=np.float32),
        "highlight": np.ascontiguousarray(nm.highlight_mask, dtype=np.float32),
        "shadow": np.ascontiguousarray(nm.shadow_mask, dtype=np.float32),
        "alpha": np.ascontiguousarray(nm.alpha_mask, dtype=np.float32),
        "uncertainty": np.ascontiguousarray(nm.uncertainty, dtype=np.float32),
        "albedo": np.ascontiguousarray(nm.albedo, dtype=np.float32),
        "shading": np.ascontiguousarray(nm.shading, dtype=np.float32),
        "normal": np.ascontiguousarray(nm.normal, dtype=np.float32),
        "material_type": np.ascontiguousarray(nm.material_type, dtype=np.uint8),
    }
    # Optional helpful pass-through maps
    if getattr(nm, "depth", None) is not None:
        fmaps["depth"] = np.ascontiguousarray(nm.depth, dtype=np.float32)
    if "eff_boundary" in pu_safe:
        fmaps["eff_boundary_2x"] = np.ascontiguousarray(pu_safe["eff_boundary"], dtype=np.float32)
    return fmaps


def validate_frontend_maps(
    frontend_maps: Mapping[str, np.ndarray | None],
    width: int,
    height: int,
    require_all: bool = False,
) -> list[str]:
    """Validate canonical keys and spatial dimensions of `frontend_maps`. Returns list of issues."""
    issues: list[str] = []
    for k in FRONTEND_MAP_KEYS:
        if k not in frontend_maps:
            issues.append(f"missing_key:{k}")
            continue
        arr = frontend_maps[k]
        if arr is None:
            if require_all:
                issues.append(f"none_value:{k}")
            continue
        if not isinstance(arr, np.ndarray):
            issues.append(f"not_ndarray:{k}")
            continue
        if k == "clean_rgb_2x":
            if arr.shape != (height * 2, width * 2, 3):
                issues.append(f"bad_shape:{k}:{arr.shape}!=({height*2},{width*2},3)")
        elif k in ("albedo", "normal"):
            if arr.shape not in ((height, width, 3), (height * 2, width * 2, 3)):
                issues.append(f"bad_shape:{k}:{arr.shape}")
        else:
            if arr.shape[:2] not in ((height, width), (height * 2, width * 2)):
                issues.append(f"bad_shape:{k}:{arr.shape}")
    return issues


# ---------------------------------------------------------------------------
# Shared Deterministic Same-Scale SVG Renderer (scale = 1 | 4 | any float)
# ---------------------------------------------------------------------------
def _coerce_svg_text(svg: Path | str | ET.Element) -> tuple[str, Path | None]:
    """Resolve an SVG input (Path, file path string, inline XML string, or ET.Element) to text."""
    if isinstance(svg, ET.Element):
        return ET.tostring(svg, encoding="unicode"), None
    if isinstance(svg, Path):
        return svg.read_text(encoding="utf-8", errors="replace"), svg
    s = str(svg)
    if "<svg" in s[:512]:
        return s, None
    p = Path(s)
    return p.read_text(encoding="utf-8", errors="replace"), p


def _normalize_svg_viewport(
    svg_text: str,
    w: int,
    h: int,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[str, int, int]:
    """Rewrite root `<svg>` width/height/viewBox deterministically for exact same-scale or ROI rendering."""
    m_svg = re.search(r"<svg\b[^>]*>", svg_text, flags=re.S)
    if not m_svg:
        raise ValueError("Invalid SVG content: missing <svg> opening tag.")
    open_tag = m_svg.group(0)

    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0 = max(0, min(w - 1, x0))
        y0 = max(0, min(h - 1, y0))
        x1 = max(x0 + 1, min(w, x1))
        y1 = max(y0 + 1, min(h, y1))
        rw, rh = x1 - x0, y1 - y0
        target_vb = f"{x0} {y0} {rw} {rh}"
        target_w, target_h = rw, rh
    else:
        m_vb = re.search(r'viewBox\s*=\s*"([^"]+)"', open_tag)
        target_vb = m_vb.group(1) if m_vb else f"0 0 {w} {h}"
        target_w, target_h = int(w), int(h)

    new_tag = re.sub(r'\s+width\s*=\s*"[^"]*"', "", open_tag)
    new_tag = re.sub(r'\s+height\s*=\s*"[^"]*"', "", new_tag)
    new_tag = re.sub(r'\s+viewBox\s*=\s*"[^"]*"', "", new_tag)
    new_tag = new_tag[:-1] + f' width="{target_w}" height="{target_h}" viewBox="{target_vb}">'
    norm = svg_text[: m_svg.start()] + new_tag + svg_text[m_svg.end() :]
    return norm, target_w, target_h


def render_svg_same_scale(
    svg: Path | str | ET.Element,
    w: int,
    h: int,
    scale: float = 1,
    roi: tuple[int, int, int, int] | None = None,
    background: str = "#ffffff",
) -> np.ndarray:
    """Deterministic native-vector renderer guaranteeing exact `(round(H*scale), round(W*scale), 3)` RGB.

    Uses the canonical resvg CLI (`render_svg_png.cjs`, `--no-seam-fix`) shared across
    Artisan IV & V. When `roi=(x0,y0,x1,y1)` is supplied (e.g. `scale=4` for 400% strips),
    crops via native SVG `viewBox` so vectors render directly at 4x resolution with zero
    bitmap upsampling blur and minimal RAM.
    """
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    svg_text, _src_path = _coerce_svg_text(svg)
    norm_svg, tw, th = _normalize_svg_viewport(svg_text, int(w), int(h), roi=roi)
    exp_w = max(1, int(round(tw * float(scale))))
    exp_h = max(1, int(round(th * float(scale))))

    with tempfile.TemporaryDirectory(prefix="a5_render_") as td:
        in_svg = Path(td) / "viewport.svg"
        in_svg.write_text(norm_svg, encoding="utf-8")
        arr = render_svg_to_rgb(
            in_svg, scale=float(f"{float(scale):g}"), background=background, seam_fix=False,
        )

    if arr.shape[:2] != (exp_h, exp_w):
        interp = cv2.INTER_AREA if arr.shape[0] > exp_h else cv2.INTER_CUBIC
        arr = cv2.resize(arr, (exp_w, exp_h), interpolation=interp)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def render_comparison_strip(
    orig_rgb: np.ndarray,
    svg_panels: Sequence[tuple[str, Path | str | ET.Element]],
    roi: tuple[int, int, int, int] | None = None,
    scale: float = 4.0,
    out_path: str | Path | None = None,
    orig_label: str = "Orig",
) -> np.ndarray:
    """Build a crisp same-scale visual comparison strip (Orig + native-vector SVG renders)."""
    h, w = int(orig_rgb.shape[0]), int(orig_rgb.shape[1])
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        orig_crop = orig_rgb[y0:y1, x0:x1]
        pw = max(1, int(round((x1 - x0) * scale)))
        ph = max(1, int(round((y1 - y0) * scale)))
    else:
        orig_crop = orig_rgb
        pw = max(1, int(round(w * scale)))
        ph = max(1, int(round(h * scale)))

    # Nearest-neighbor for Orig at >=2x so pixel grid is honestly visible (matches Artisan IV strips)
    orig_interp = cv2.INTER_NEAREST if scale >= 2.0 else cv2.INTER_AREA
    orig_scaled = cv2.resize(orig_crop, (pw, ph), interpolation=orig_interp)

    rendered_panels: list[tuple[str, np.ndarray]] = [(orig_label, orig_scaled)]
    for lbl, svg_item in svg_panels:
        ren = render_svg_same_scale(svg_item, w=w, h=h, scale=scale, roi=roi)
        if ren.shape[:2] != (ph, pw):
            ren = cv2.resize(ren, (pw, ph), interpolation=cv2.INTER_AREA)
        rendered_panels.append((lbl, ren))

    hdr_h = 28
    gap = 4
    total_w = len(rendered_panels) * pw + (len(rendered_panels) - 1) * gap
    canvas = Image.new("RGB", (total_w, hdr_h + ph), (242, 244, 248))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except Exception:
        font = ImageFont.load_default()

    for idx, (lbl, arr) in enumerate(rendered_panels):
        ox = idx * (pw + gap)
        draw.rectangle([ox, 0, ox + pw - 1, hdr_h - 1], fill=(24, 28, 36))
        draw.text((ox + 8, 6), lbl, fill=(240, 243, 248), font=font)
        canvas.paste(Image.fromarray(arr), (ox, hdr_h))

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(op, optimize=True)
    return np.asarray(canvas, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Radial Gradient Focal Checker (`dist(f, c) <= 0.80 * r`)
# ---------------------------------------------------------------------------
def _parse_svg_coord(val: str | None, default: float) -> tuple[float, bool]:
    """Parse an SVG length/percentage coordinate; returns (value_in_unit_or_px, is_percent)."""
    if val is None or not str(val).strip():
        return default, True
    s = str(val).strip()
    if s.endswith("%"):
        try:
            return float(s[:-1]) / 100.0, True
        except ValueError:
            return default, True
    s_num = re.sub(r"[a-zA-Z]+$", "", s)
    try:
        return float(s_num), False
    except ValueError:
        return default, False


def check_radial_gradient_focals(
    root: ET.Element,
    max_ratio: float = MAX_RADIAL_FOCAL_RATIO,
) -> dict[str, Any]:
    """Audit every `<radialGradient>` in an SVG tree for safe focal distance (`<= 0.80 * r`)."""
    rad_count = 0
    max_seen = 0.0
    violations: list[dict[str, Any]] = []

    for el in root.iter():
        if el.tag.split("}")[-1] != "radialGradient":
            continue
        rad_count += 1
        gid = el.attrib.get("id", f"rad_{rad_count}")
        units = (el.attrib.get("gradientUnits") or "objectBoundingBox").strip()
        is_obb = units != "userSpaceOnUse"

        default_c = 0.5 if is_obb else 0.0
        default_r = 0.5 if is_obb else 1.0
        cx, _ = _parse_svg_coord(el.attrib.get("cx"), default_c)
        cy, _ = _parse_svg_coord(el.attrib.get("cy"), default_c)
        r, _ = _parse_svg_coord(el.attrib.get("r"), default_r)
        fx_raw = el.attrib.get("fx")
        fy_raw = el.attrib.get("fy")
        if fx_raw is None and fy_raw is None:
            continue
        fx, _ = _parse_svg_coord(fx_raw, cx)
        fy, _ = _parse_svg_coord(fy_raw, cy)

        if r <= 1e-9:
            violations.append(
                {"id": gid, "reason": "non_positive_radius", "r": r, "ratio": float("inf")}
            )
            max_seen = max(max_seen, 999.0)
            continue

        dist = math.hypot(fx - cx, fy - cy)
        ratio = dist / r
        if ratio > max_seen:
            max_seen = ratio
        if ratio > max_ratio + 1e-6:
            violations.append(
                {
                    "id": gid,
                    "cx": round(cx, 4),
                    "cy": round(cy, 4),
                    "fx": round(fx, 4),
                    "fy": round(fy, 4),
                    "r": round(r, 4),
                    "ratio": round(ratio, 4),
                    "limit": max_ratio,
                }
            )

    return {
        "radial_grad_count": rad_count,
        "max_focal_ratio": round(max_seen, 4),
        "focal_violations": violations,
        "focal_ok": len(violations) == 0,
    }


# ---------------------------------------------------------------------------
# Pure-Vector & Structural Integrity Checker
# ---------------------------------------------------------------------------
def audit_vector_integrity(
    svg: Path | str | ET.Element,
    orig_rgb: np.ndarray,
    ref_svg: Path | str | ET.Element | None = None,
    ref_rgb: np.ndarray | None = None,
    run_topology: bool = True,
    roi: tuple[int, int, int, int] | None = None,
    pore_recall_min: float = 0.70,
    max_focal_ratio: float = MAX_RADIAL_FOCAL_RATIO,
    max_crack_px: int = 10,
) -> GuardrailStatus:
    """Comprehensive Artisan V pure-vector, topology, focal, pore, and pixel-TIE auditor.

    Checks:
      - 0 `<image>` tags and 0 Base64 / `data:image/` URIs (`zero_raster`)
      - 0 pixel-rect mosaics (`tiny_rect_count < 64`)
      - 0 `<feGaussianBlur>` tags (`fe_blur_count == 0`) -> `pure_vector`
      - `clip_ok`: 0 orphaned and 0 dangling `<clipPath>`
      - `focal_ok`: every `<radialGradient>` has `dist(f, c) <= 0.80 * r`
      - `ShMis == 0` and `crack_px <= max_crack_px` (full-image topology audit when `run_topology=True`)
      - `pore_preserved`: cavity/pore recall check against `orig_rgb`
      - `max_abs_diff == 0 -> pixel_tie = True` (TIE guard when `ref_svg` or `ref_rgb` is supplied)
    """
    svg_text, src_path = _coerce_svg_text(svg)
    root = ET.fromstring(svg_text)
    h, w = int(orig_rgb.shape[0]), int(orig_rgb.shape[1])

    clips = check_clip_integrity(svg_text)
    raster = check_zero_raster(svg_text, root)
    focals = check_radial_gradient_focals(root, max_ratio=max_focal_ratio)

    zero_raster = bool(raster["zero_raster_ok"])
    fe_blur_count = int(raster["fe_blur_count"])
    tiny_rect_count = int(raster["tiny_rect_count"])
    pixel_rect_mosaic = bool(raster["pixel_rect_mosaic_suspect"])
    pure_vector = zero_raster and (fe_blur_count == 0) and (not pixel_rect_mosaic)

    # Render candidate at 1x for pore preservation and optional pixel-TIE check
    ren_1x = render_svg_same_scale(svg_text, w=w, h=h, scale=1.0, roi=roi)
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        orig_cmp = orig_rgb[y0:y1, x0:x1]
    else:
        orig_cmp = orig_rgb
    if ren_1x.shape != orig_cmp.shape:
        ren_1x = cv2.resize(ren_1x, (orig_cmp.shape[1], orig_cmp.shape[0]), interpolation=cv2.INTER_AREA)

    pores = evaluate_pore_preservation(orig_cmp, ren_1x)
    ref_pore_count = int(pores["ref_pore_count"])
    pore_count = int(pores["pore_count"])
    pore_recall = float(pores["pore_recall"])
    pore_preserved = True if ref_pore_count == 0 else (pore_recall >= pore_recall_min)

    # Topology audit (full-image)
    sh_mis: int | None = None
    crack_px: int | None = None
    if run_topology and roi is None:
        if src_path is not None and src_path.exists():
            t_raw = audit_svg_topology(src_path, src_rgb=orig_rgb, src_alpha=None, run_render_leak_check=True)
        else:
            with tempfile.TemporaryDirectory(prefix="a5_topo_") as td:
                tmp_svg = Path(td) / "cand.svg"
                tmp_svg.write_text(svg_text, encoding="utf-8")
                t_raw = audit_svg_topology(tmp_svg, src_rgb=orig_rgb, src_alpha=None, run_render_leak_check=True)
        sh_mis = int(t_raw["shared_boundary_audit"]["mismatched_shared_edges"])
        crack_px = int(t_raw["checks"]["b_backdrop_leak"].get("real_crack_pixels", 0))

    # Optional pixel-TIE check vs ref_svg / ref_rgb (`max_abs_diff == 0 -> TIE`)
    max_abs_diff: int | None = None
    pct_changed_px: float | None = None
    pixel_tie: bool | None = None
    ref_cmp = ref_rgb
    if ref_cmp is None and ref_svg is not None:
        ref_cmp = render_svg_same_scale(ref_svg, w=w, h=h, scale=1.0, roi=roi)
    if ref_cmp is not None:
        if ref_cmp.shape != ren_1x.shape:
            ref_cmp = cv2.resize(ref_cmp, (ren_1x.shape[1], ren_1x.shape[0]), interpolation=cv2.INTER_AREA)
        diff = np.abs(ren_1x.astype(np.int16) - ref_cmp.astype(np.int16))
        max_abs_diff = int(diff.max())
        pct_changed_px = round(float((diff.max(axis=2) > 0).mean() * 100.0), 4)
        pixel_tie = (max_abs_diff == 0)

    vetoes: list[str] = []
    if not zero_raster:
        vetoes.append(f"embedded_raster:{raster['embedded_raster_count']}")
    if fe_blur_count > 0:
        vetoes.append(f"fe_gaussian_blur:{fe_blur_count}")
    if pixel_rect_mosaic:
        vetoes.append(f"pixel_rect_mosaic:{tiny_rect_count}")
    if clips["dangling_clips"]:
        vetoes.append(f"dangling_clip:{len(clips['dangling_clips'])}")
    if clips["orphaned_clips"]:
        vetoes.append(f"orphaned_clip:{len(clips['orphaned_clips'])}")
    if not focals["focal_ok"]:
        vetoes.append(f"radial_focal_exceeds_{max_focal_ratio:.2f}r:{len(focals['focal_violations'])}")
    if sh_mis is not None and sh_mis > 0:
        vetoes.append(f"shared_edge_mismatch:{sh_mis}")
    if crack_px is not None and crack_px > max_crack_px:
        vetoes.append(f"real_crack_px:{crack_px}")

    return GuardrailStatus(
        pure_vector=pure_vector,
        zero_raster=zero_raster,
        sh_mis=sh_mis,
        crack_px=crack_px,
        clip_ok=bool(clips["clip_ok"]),
        pore_preserved=pore_preserved,
        image_tags=int(raster["image_tags"]),
        data_image_uris=int(raster["data_image_uris"]),
        fe_blur_count=fe_blur_count,
        tiny_rect_count=tiny_rect_count,
        pixel_rect_mosaic=pixel_rect_mosaic,
        orphaned_clips=list(clips["orphaned_clips"]),
        dangling_clips=list(clips["dangling_clips"]),
        focal_ok=bool(focals["focal_ok"]),
        radial_grad_count=int(focals["radial_grad_count"]),
        max_focal_ratio=float(focals["max_focal_ratio"]),
        focal_violations=list(focals["focal_violations"]),
        pore_count=pore_count,
        ref_pore_count=ref_pore_count,
        pore_recall=pore_recall,
        max_abs_diff=max_abs_diff,
        pct_changed_px=pct_changed_px,
        pixel_tie=pixel_tie,
        vetoes=vetoes,
        passed_all=(len(vetoes) == 0),
    )


# ---------------------------------------------------------------------------
# Self-Test Suite (`python shared_interface.py --self-test`)
# ---------------------------------------------------------------------------
def run_self_test() -> dict[str, Any]:
    """Verify dataclasses, same-scale 1x/4x renderer, focal/clip/raster/blur/mosaic/TIE guards."""
    results: dict[str, Any] = {"tests": {}, "all_passed": False}

    # 1. Dataclass contracts & validation
    dummy_rgb = np.full((64, 80, 3), 255, dtype=np.uint8)
    cv2.circle(dummy_rgb, (40, 32), 20, (220, 90, 90), -1)
    cv2.circle(dummy_rgb, (36, 28), 4, (60, 20, 20), -1)

    with tempfile.TemporaryDirectory(prefix="a5_selftest_") as td:
        td_p = Path(td)
        img_p = td_p / "test_cell.png"
        Image.fromarray(dummy_rgb).save(img_p)

        clean_svg_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="64" viewBox="0 0 80 64">'
            '<defs>'
            '<radialGradient id="rg_ok" cx="0.5" cy="0.5" r="0.5" fx="0.30" fy="0.30">'
            '<stop offset="0%" stop-color="#f28080"/>'
            '<stop offset="100%" stop-color="#b83838"/>'
            '</radialGradient>'
            '<clipPath id="cp_body"><circle cx="40" cy="32" r="20" fill="none"/></clipPath>'
            '</defs>'
            '<g id="Layer_Base_Objects">'
            '<g id="Obj_001" data-role="cell_body">'
            '<path id="p_body" d="M 20,32 A 20,20 0 1,0 60,32 A 20,20 0 1,0 20,32 Z" fill="url(#rg_ok)"/>'
            '<path id="p_pore" d="M 32,28 A 4,4 0 1,0 40,28 A 4,4 0 1,0 32,28 Z" fill="#3c1414" clip-path="url(#cp_body)"/>'
            '</g>'
            '</g>'
            '</svg>'
        )
        clean_svg_p = td_p / "clean.svg"
        clean_svg_p.write_text(clean_svg_xml, encoding="utf-8")

        ctx = RedrawContext.from_image(img_p, svg_path=clean_svg_p)
        assert ctx.width == 80 and ctx.height == 64
        assert set(FRONTEND_MAP_KEYS).issubset(ctx.frontend_maps.keys())

        rec = ObjectRecord(
            obj_id="Obj_001",
            role="cell_body",
            base_path_id="p_body",
            child_detail_ids=["p_pore"],
            shading_layer_ids=["rg_ok"],
            bbox=(20.0, 12.0, 60.0, 52.0),
            confidence=0.95,
            route_chosen="v49_redraw",
        )
        ctx.objects.append(rec)
        ctx.log_decision("V49_object_redraw", "Obj_001", "redraw", "self-test smooth cell")
        st = ctx.export_state_dict()
        assert st["n_objects"] == 1 and st["n_decisions"] == 1
        assert ObjectRecord.from_dict(rec.to_dict()).obj_id == "Obj_001"
        assert DecisionEntry.from_dict(ctx.decision_log[0].to_dict()).action == "redraw"
        results["tests"]["dataclasses_and_serialization"] = "PASS"

        # 2. Invalid role rejection
        role_err = False
        try:
            ObjectRecord(obj_id="bad", role="invalid_role", base_path_id="p0")  # type: ignore[arg-type]
        except ValueError:
            role_err = True
        assert role_err, "Expected ValueError for invalid ObjectRole"
        results["tests"]["invalid_role_guard"] = "PASS"

        # 3. Deterministic same-scale rendering (1x & 4x & ROI)
        r1a = render_svg_same_scale(clean_svg_p, 80, 64, scale=1)
        r1b = render_svg_same_scale(clean_svg_p, 80, 64, scale=1)
        r4 = render_svg_same_scale(clean_svg_p, 80, 64, scale=4)
        r4_roi = render_svg_same_scale(clean_svg_p, 80, 64, scale=4, roi=(20, 12, 60, 52))
        assert r1a.shape == (64, 80, 3) and np.array_equal(r1a, r1b)
        assert r4.shape == (256, 320, 3)
        assert r4_roi.shape == (160, 160, 3)
        # Verify ROI 4x render matches exact slice of full 4x render (0 or <=1px AA tolerance)
        diff_roi = int(np.abs(r4_roi.astype(np.int16) - r4[48:208, 80:240].astype(np.int16)).max())
        assert diff_roi <= 2, f"ROI 4x render drifted from full 4x slice: max_diff={diff_roi}"
        results["tests"]["same_scale_render_1x_4x_roi"] = f"PASS (roi_vs_full_4x_max_diff={diff_roi})"

        # 4. Clean SVG passes all guardrails + self-compare triggers pixel_tie == True
        gs_clean = audit_vector_integrity(
            clean_svg_p, dummy_rgb, ref_svg=clean_svg_p, run_topology=False
        )
        assert gs_clean.passed_all and gs_clean.pure_vector and gs_clean.zero_raster
        assert gs_clean.clip_ok and gs_clean.focal_ok
        assert gs_clean.max_abs_diff == 0 and gs_clean.pixel_tie is True
        mod_res = ModuleResult(
            svg_out=clean_svg_p,
            elapsed_sec=0.12,
            objects_modified=1,
            objects_rolled_back=0,
            decisions=ctx.decision_log,
            guardrail_status=gs_clean,
            stage="self_test",
        )
        assert mod_res.to_dict()["guardrail_status"]["pure_vector"] is True
        results["tests"]["clean_svg_guardrails_and_tie"] = "PASS"

        # 5. Bad SVG catches: <image>, Base64, <feGaussianBlur>, orphaned clip, focal > 0.80r, pixel mosaic
        tiny_rects = "".join(f'<rect x="{i % 10}" y="{i // 10}" width="1" height="1" fill="#111"/>' for i in range(70))
        bad_svg_xml = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="64" viewBox="0 0 80 64">'
            '<defs>'
            '<filter id="f1"><feGaussianBlur stdDeviation="2"/></filter>'
            '<radialGradient id="rg_bad" cx="0.5" cy="0.5" r="0.5" fx="0.95" fy="0.5">'
            '<stop offset="0%" stop-color="#fff"/><stop offset="100%" stop-color="#000"/>'
            '</radialGradient>'
            '<clipPath id="cp_orphan"><rect width="10" height="10"/></clipPath>'
            '</defs>'
            '<image href="data:image/png;base64,AAAA" width="10" height="10"/>'
            f'<rect width="80" height="64" fill="url(#rg_bad)" filter="url(#f1)"/>{tiny_rects}'
            '</svg>'
        )
        gs_bad = audit_vector_integrity(bad_svg_xml, dummy_rgb, run_topology=False)
        assert not gs_bad.passed_all
        assert not gs_bad.zero_raster
        assert not gs_bad.pure_vector
        assert gs_bad.fe_blur_count == 1
        assert gs_bad.pixel_rect_mosaic is True
        assert not gs_bad.clip_ok and "cp_orphan" in gs_bad.orphaned_clips
        assert not gs_bad.focal_ok and gs_bad.max_focal_ratio > 0.80
        results["tests"]["cheat_and_veto_detectors"] = f"PASS (vetoes={gs_bad.vetoes})"

        # 6. Audit the bundled synthetic illustration at full resolution.
        examples = CORE_ROOT.parent / "examples"
        demo_rgb, _ = load_rgb_on_white(examples / "demo.png")
        demo_svg = examples / "expected.svg"
        status = audit_vector_integrity(demo_svg, demo_rgb, ref_svg=demo_svg, run_topology=True)
        assert status.passed_all and status.sh_mis == 0 and status.crack_px == 0
        assert status.focal_ok and status.clip_ok and status.pixel_tie is True
        results["tests"]["demo_full_topology"] = (
            f"PASS (ShMis={status.sh_mis}, crack={status.crack_px}, "
            f"max_focal={status.max_focal_ratio}, TIE={status.pixel_tie})"
        )

    results["all_passed"] = True
    return results


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Artisan V Shared Cross-Module Interface")
    ap.add_argument("--self-test", action="store_true", help="Run interface & guardrail self-tests")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
