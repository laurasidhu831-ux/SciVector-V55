"""Core immutable data contracts for MaterialEngine (M1-M5)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Union

import numpy as np


class EngineVersion(str, Enum):
    M1 = "M1"  # Standard: fast clean Illustrator-safe linear/radial OKLab gradients
    M2 = "M2"  # High Quality: field unification + lighting separation + translucency & facet guards
    M3 = "M3"  # 3D Volumetric: full spheres, curved tubes, bilayers, crystals, multi-gradient overlays
    M4 = "M4"  # Ultimate: M3 + pure-SVG 1.1 Gradient Mesh Approximation for complex 3D fields
    M5 = "M5"  # Smart Selector: per-object Pareto selection across Solid/M1..M4 + QA rollback


VERSION_ORDER: dict[EngineVersion, int] = {
    EngineVersion.M1: 1,
    EngineVersion.M2: 2,
    EngineVersion.M3: 3,
    EngineVersion.M4: 4,
    EngineVersion.M5: 5,
}


class MaterialClass(str, Enum):
    SOLID = "solid"
    LINEAR_GRADIENT = "linear_gradient"
    RADIAL_GRADIENT = "radial_gradient"
    SPHERE_NANOPARTICLE = "sphere_nanoparticle"
    CURVED_VESSEL_TUBE = "curved_vessel_tube"
    TRANSLUCENT_CELL_VESICLE = "translucent_cell_vesicle"
    LIPID_BILAYER_MEMBRANE = "lipid_bilayer_membrane"
    CRYSTAL_GLASS_METAL = "crystal_glass_metal"
    LOW_CONTRAST_BACKGROUND = "low_contrast_background"
    LIT_SURFACE_SEPARATED = "lit_surface_separated"
    MULTI_GRADIENT_COMPOSITE = "multi_gradient_composite"
    GRADIENT_MESH_SVG = "gradient_mesh_svg"


RGB = tuple[int, int, int]


@dataclass(frozen=True)
class GradientStop:
    offset: float  # [0.0, 1.0]
    color: RGB
    opacity: float = 1.0

    def clamped(self) -> "GradientStop":
        off = float(min(1.0, max(0.0, self.offset)))
        op = float(min(1.0, max(0.0, self.opacity)))
        r = int(min(255, max(0, round(self.color[0]))))
        g = int(min(255, max(0, round(self.color[1]))))
        b = int(min(255, max(0, round(self.color[2]))))
        return GradientStop(offset=off, color=(r, g, b), opacity=op)


@dataclass(frozen=True)
class SolidPaint:
    color: RGB
    opacity: float = 1.0

    def clamped(self) -> "SolidPaint":
        op = float(min(1.0, max(0.0, self.opacity)))
        r = int(min(255, max(0, round(self.color[0]))))
        g = int(min(255, max(0, round(self.color[1]))))
        b = int(min(255, max(0, round(self.color[2]))))
        return SolidPaint(color=(r, g, b), opacity=op)


@dataclass(frozen=True)
class LinearGradientSpec:
    id: str
    x1: float
    y1: float
    x2: float
    y2: float
    stops: tuple[GradientStop, ...]
    gradient_transform: str | None = None
    spread_method: str = "pad"


@dataclass(frozen=True)
class RadialGradientSpec:
    id: str
    cx: float
    cy: float
    r: float
    fx: float
    fy: float
    stops: tuple[GradientStop, ...]
    gradient_transform: str | None = None
    spread_method: str = "pad"

    def clamped_focal(self, max_ratio: float = 0.85) -> "RadialGradientSpec":
        """Enforce SVG 1.1 & Adobe Illustrator safe focal radius ||f - c|| <= max_ratio * r."""
        r_safe = max(1e-2, float(self.r))
        dx = float(self.fx) - float(self.cx)
        dy = float(self.fy) - float(self.cy)
        dist = (dx * dx + dy * dy) ** 0.5
        limit = max_ratio * r_safe
        if dist > limit and dist > 1e-6:
            scale = limit / dist
            fx_new = float(self.cx) + dx * scale
            fy_new = float(self.cy) + dy * scale
        else:
            fx_new = float(self.fx)
            fy_new = float(self.fy)
        return RadialGradientSpec(
            id=self.id,
            cx=float(self.cx),
            cy=float(self.cy),
            r=r_safe,
            fx=fx_new,
            fy=fy_new,
            stops=tuple(s.clamped() for s in sorted(self.stops, key=lambda s: s.offset)),
            gradient_transform=self.gradient_transform,
            spread_method=self.spread_method,
        )


SvgPaint = Union[SolidPaint, LinearGradientSpec, RadialGradientSpec]


@dataclass
class SvgPrimitive:
    """One pure standard SVG 1.1 vector primitive (zero bitmaps, zero filters)."""

    tag: Literal["path", "circle", "ellipse", "rect", "polygon"]
    attrs: dict[str, str]
    fill: SvgPaint | None = None
    stroke: SvgPaint | None = None
    stroke_width: float = 0.0
    stroke_linecap: str = "round"
    stroke_linejoin: str = "round"
    stroke_dasharray: str | None = None
    opacity: float = 1.0
    fill_rule: str = "nonzero"
    role: str = "layer"


@dataclass
class MaterialRegion:
    """Vector + raster representation of one region or unified region cluster."""

    region_id: str
    z_index: int
    path_d: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in 1x pixel coords
    mask: np.ndarray  # bool (bh, bw)
    pure_mask: np.ndarray  # bool (bh, bw), eroded interior
    area: int
    perimeter: float
    fill_rule: str = "nonzero"
    orig_paint_hex: str | None = None
    original_elem_xml: str | None = None
    source_region_ids: list[str] = field(default_factory=list)
    neighbors: list[str] = field(default_factory=list)
    is_background_touching: bool = False
    is_stroke_or_text: bool = False
    has_outer_ring_stroke: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


@dataclass
class SceneContext:
    """Scene-wide optical context shared across tracks during reconstruction."""

    width: int
    height: int
    canvas_bg_rgb: RGB = (255, 255, 255)
    global_light_dir: tuple[float, float] | None = None  # estimated 2D key light unit vector (lx, ly)
    label_map: np.ndarray | None = None  # int32 (H, W), -1 = background/unassigned
    region_index: dict[str, int] = field(default_factory=dict)
    stroke_mask: np.ndarray | None = None  # bool (H, W), crisp strokes/outlines/text guard
    base_rendered_rgb: np.ndarray | None = None  # uint8 (H, W, 3) of base SVG if available
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MaterialCandidate:
    """Reconstructed SVG material plan for a single region or merged region cluster."""

    track_id: str
    material_class: MaterialClass
    min_version: EngineVersion
    region_id: str
    clip_path_d: str
    fill_rule: str = "nonzero"
    base_fill: SvgPaint | None = None
    overlays: list[SvgPrimitive] = field(default_factory=list)
    extra_unclipped: list[SvgPrimitive] = field(default_factory=list)
    replaces_region_ids: list[str] = field(default_factory=list)
    confidence: float = 0.5
    predicted_mae: float | None = None
    predicted_oklab_de: float | None = None
    banding_score: float | None = None
    complexity_cost: float = 1.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def paint_count(self) -> int:
        n = 0
        if isinstance(self.base_fill, (LinearGradientSpec, RadialGradientSpec)):
            n += 1
        for ov in self.overlays + self.extra_unclipped:
            if isinstance(ov.fill, (LinearGradientSpec, RadialGradientSpec)):
                n += 1
            if isinstance(ov.stroke, (LinearGradientSpec, RadialGradientSpec)):
                n += 1
        return n

    def primitive_count(self) -> int:
        return (1 if self.base_fill is not None else 0) + len(self.overlays) + len(self.extra_unclipped)


@dataclass
class RegionDefectReport:
    """Per-region banding, hard-cut, washout, shadow, and highlight defect breakdown."""

    mae: float
    oklab_de_mean: float
    oklab_de_p95: float
    shading_coherence: float
    banding_index: float
    hard_cut_score: float
    highlight_fragment_score: float
    whitewash_score: float
    shadow_contamination_score: float
    translucency_retention: float
    vetoes: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    """Full-image or ROI independent quality, banding, aesthetic, and compliance report."""

    mae: float
    rmse: float
    oklab_de_mean: float
    oklab_de_p95: float
    edge24_mae: float
    edge96_mae: float
    ssim: float
    shading_coherence_cos: float
    banding_index: float
    hard_cut_count: int
    highlight_fragment_score: float
    background_whitewash_score: float
    shadow_contamination_score: float
    translucency_retention_score: float
    aesthetic_score: float  # 0..100
    editability_score: float  # 0..100
    illustrator_compliant: bool
    svg_bytes: int
    gradient_count: int
    path_count: int
    vetoes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
