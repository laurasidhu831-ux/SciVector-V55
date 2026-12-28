#!/usr/bin/env python3
"""V41C: 4-Scale Intrinsic-Decomposition-Guided Continuous Shading Preservation Network.

Architecture (base=36, 4-scale down to 1/8x -> wide ERF for curved 3D illumination,
MPS-optimized with 1x dual-branch specialization + sleek 2x PixelShuffle towers):
  - Shared 4-scale Residual FPN U-Net (36/72/108/144) + dilated SE bottleneck at 1/8x.
  - 1x Branch Specialization (4x faster + 2x wider ERF than heavy 2x blocks):
      * intr_1x   -> PixelShuffle 2x (24ch) -> Branch A (Intrinsic & 2.5D) + Branch B (Clean RGB)
      * struct_1x -> PixelShuffle 2x (24ch) -> Branch C (Shading-Decoupled Boundary & Thin Stroke)
  - Branch A (Intrinsic & 2.5D Geometry):
      * albedo_2x      : (B, 3, H2, W2) in [0, 1]   intrinsic diffuse reflectance
      * shading_2x     : (B, 1, H2, W2) in (0, 2.5) continuous irradiance / AO / cast shadow
      * normal_2x      : (B, 3, H2, W2) unit L2     surface normal (nx, ny, nz), ||n|| = 1
      * depth_2x       : (B, 1, H2, W2) in [0, 1]   relative 2.5D depth (0=bg, 1=closest)
      * material_logits: (B, 7, H2, W2)             7-class material logits (0..6)
  - Branch B (Intrinsic-Guided Restoration):
      * clean_rgb_2x   : (B, 3, H2, W2) in [0, 1]   conditioned on albedo, shading & albedo*shading
  - Branch C (Shading-Decoupled Structure):
      * Conditioned on detached albedo, shading, normal, depth & their spatial gradients so smooth
        3D shading gradients explicitly suppress false boundaries & false thin strokes:
      * true_obj_boundary_logits     : (B, 1, H2, W2)
      * internal_mat_boundary_logits : (B, 1, H2, W2)
      * thin_stroke_logits           : (B, 1, H2, W2)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MATERIAL_NAMES = (
    "bg",
    "flat",
    "linear_grad",
    "radial_3d",
    "tubular",
    "translucent",
    "cavity_ao",
)


class SEBlock(nn.Module):
    """Lightweight channel squeeze-and-excitation for global lighting context."""

    def __init__(self, c: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(12, c // reduction)
        self.fc1 = nn.Conv2d(c, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w


class ResBlock(nn.Module):
    """MPS-native dense 3x3 Conv + SiLU residual block with optional dilation & SE."""

    def __init__(self, c: int, dilation: int = 1, use_se: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, padding=dilation, dilation=dilation)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.se = SEBlock(c) if use_se else nn.Identity()
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.se(self.conv2(self.act(self.conv1(x))))
        return x + y * self.scale


def _spatial_grad_mag(t: torch.Tensor) -> torch.Tensor:
    """Fast finite-difference spatial gradient magnitude (B, 1, H, W)."""
    dx = F.pad(t[:, :, :, 1:] - t[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(t[:, :, 1:, :] - t[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
    return torch.sqrt((dx * dx + dy * dy).mean(dim=1, keepdim=True) + 1e-6)


class V41CShadingNet(nn.Module):
    """4-scale intrinsic-decomposition-guided neural frontend (base=36)."""

    def __init__(self, base: int = 36, num_materials: int = 7) -> None:
        super().__init__()
        self.base = int(base)
        self.num_materials = int(num_materials)
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4  # 36, 72, 108, 144
        c2x = max(16, base // 2 + 2)  # 20ch at 2x resolution for fast MPS throughput

        # ---- 4-Scale Encoder (1x -> 1/2x -> 1/4x -> 1/8x) ----
        self.intro = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.enc1 = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3))
        self.down3 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        # Wide-ERF dilated + SE context bottleneck at 1/8x (ERF > 180px at 1x!)
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
        )

        # ---- 4-Scale PixelShuffle Decoder + Multi-Scale FPN Context ----
        self.up3 = nn.Sequential(nn.Conv2d(c4, c3 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, kernel_size=1),
            nn.SiLU(inplace=True),
            ResBlock(c3),
        )

        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, kernel_size=1),
            nn.SiLU(inplace=True),
            ResBlock(c2),
        )

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1),
            nn.SiLU(inplace=True),
            ResBlock(c1),
        )

        # Multi-scale FPN fusion at 1x
        fpn_c = max(16, c1 // 2)
        self.fpn3 = nn.Conv2d(c3, fpn_c, kernel_size=1)
        self.fpn2 = nn.Conv2d(c2, fpn_c, kernel_size=1)
        self.fuse_1x = nn.Sequential(
            nn.Conv2d(c1 + fpn_c * 2, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )

        # ---- Dual 1x Specialized Towers -> 2x PixelShuffle (fast MPS + wide ERF!) ----
        self.intr_1x = ResBlock(c1, use_se=True)
        self.up2x_intr = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))
        self.intr_2x = nn.Sequential(
            nn.Conv2d(c2x + 3, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )

        self.struct_1x = ResBlock(c1)
        self.up2x_struct = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))

        # ---- Branch A: Fused Intrinsic & 2.5D Geometry Head (3+1+3+1+7 = 15ch in 1 kernel!) ----
        self.head_intr_fused = nn.Conv2d(c2x, 8 + num_materials, kernel_size=3, padding=1)

        # Physics-centered initializations:
        # [0:3]=albedo delta(0), [3:4]=shading raw(log(1/1.5)->1.0), [4:7]=normal(0,0,1), [7:8]=depth(-1), [8:]=mat(0)
        with torch.no_grad():
            self.head_intr_fused.bias.zero_()
            self.head_intr_fused.bias[3] = math.log(1.0 / 1.5)
            self.head_intr_fused.bias[6] = 1.0
            self.head_intr_fused.bias[7] = -1.0

        # ---- Branch B: Intrinsic-Guided Clean RGB Reconstruction ----
        # [h_intr_2x (c2x), x2_base (3), albedo (3), shading (1), recon_rgb (3)] = c2x + 10
        self.rgb_2x = nn.Sequential(
            nn.Conv2d(c2x + 10, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.rgb_2x[-1].bias)

        # ---- Branch C: Shading-Decoupled Boundary & Thin-Stroke Tower (3ch fused head) ----
        # [u2_struct (c2x), albedo(3), |∇albedo|(1), shading(1), |∇shading|(1),
        #  normal(3), |∇normal|(1), depth(1), |∇depth|(1)] = c2x + 12
        self.struct_2x = nn.Sequential(
            nn.Conv2d(c2x + 12, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )
        nn.init.constant_(self.struct_2x[-1].bias, -2.5)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h1, w1 = x.shape[2], x.shape[3]
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

        # 4-scale encoder
        f1 = self.enc1(self.intro(x))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))
        fm = self.mid(self.down3(f3))

        # 4-scale decoder
        d3 = self.dec3(torch.cat([self.up3(fm), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        # Multi-scale FPN fusion at 1x
        p3 = F.interpolate(self.fpn3(d3), size=(h1, w1), mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.fpn2(d2), size=(h1, w1), mode="bilinear", align_corners=False)
        f1_fused = self.fuse_1x(torch.cat([d1, p2, p3], dim=1))

        # Dual 1x towers -> 2x PixelShuffle
        h_intr_2x = self.intr_2x(torch.cat([self.up2x_intr(self.intr_1x(f1_fused)), x2_base], dim=1))
        u_struct_2x = self.up2x_struct(self.struct_1x(f1_fused))

        # Branch A: Intrinsic decomposition & 2.5D geometry (single fused conv + split)
        intr_raw = self.head_intr_fused(h_intr_2x)
        alb_d_raw, sh_raw, nrm_raw, dep_raw, material_logits = torch.split(
            intr_raw, [3, 1, 3, 1, self.num_materials], dim=1
        )
        albedo_2x = torch.clamp(x2_base + alb_d_raw, 0.0, 1.0)
        shading_2x = 2.5 * torch.sigmoid(sh_raw)
        normal_2x = F.normalize(nrm_raw, p=2, dim=1, eps=1e-6)
        depth_2x = torch.sigmoid(dep_raw)

        # Physics diffuse reconstruction
        recon_rgb_2x = torch.clamp(albedo_2x * shading_2x, 0.0, 1.0)

        # Branch B: Intrinsic-guided clean RGB restoration
        rgb_in = torch.cat([h_intr_2x, x2_base, albedo_2x, shading_2x, recon_rgb_2x], dim=1)
        clean_rgb_2x = torch.clamp(x2_base + self.rgb_2x(rgb_in), 0.0, 1.0)

        # Branch C: Shading-decoupled boundary & thin-stroke prediction
        alb_d = albedo_2x.detach()
        sh_d = shading_2x.detach()
        nrm_d = normal_2x.detach()
        dep_d = depth_2x.detach()
        struct_in = torch.cat(
            [
                u_struct_2x,
                alb_d,
                _spatial_grad_mag(alb_d),
                sh_d,
                _spatial_grad_mag(sh_d),
                nrm_d,
                _spatial_grad_mag(nrm_d),
                dep_d,
                _spatial_grad_mag(dep_d),
            ],
            dim=1,
        )
        struct_raw = self.struct_2x(struct_in)
        obj_bnd_logits, int_bnd_logits, thin_logits = torch.split(struct_raw, [1, 1, 1], dim=1)

        return {
            "clean_rgb_2x": clean_rgb_2x,
            "recon_rgb_2x": recon_rgb_2x,
            "albedo_2x": albedo_2x,
            "shading_2x": shading_2x,
            "normal_2x": normal_2x,
            "depth_2x": depth_2x,
            "material_logits": material_logits,
            "true_obj_boundary_logits": obj_bnd_logits,
            "internal_mat_boundary_logits": int_bnd_logits,
            "thin_stroke_logits": thin_logits,
        }


def build_v41c_model(cfg: dict[str, Any] | None = None) -> V41CShadingNet:
    cfg = cfg or {}
    return V41CShadingNet(
        base=int(cfg.get("base_ch", 36)),
        num_materials=int(cfg.get("num_materials", 7)),
    )


if __name__ == "__main__":
    import time

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = V41CShadingNet(base=36).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"V41CShadingNet(base=36): {n_params:,} params ({n_params/1e6:.2f}M) on {dev}", flush=True)

    x = torch.rand(4, 3, 192, 192, device=dev)
    # Warmup
    out = m(x)
    loss = sum(v.mean() for v in out.values())
    loss.backward()
    if dev.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(5):
        out = m(x)
        loss = sum(v.mean() for v in out.values())
        loss.backward()
    if dev.type == "mps":
        torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / 5.0
    print(f"Forward+Backward (B=4, 192->384): {dt*1000:.1f} ms/batch", flush=True)
    for k, v in out.items():
        vd = v.detach()
        extra = ""
        if k == "normal_2x":
            nrm = torch.linalg.norm(vd, dim=1)
            extra = f" | ||n|| in [{float(nrm.min()):.5f}, {float(nrm.max()):.5f}]"
        print(f"  {k:30s} shape={tuple(vd.shape)} range=[{float(vd.min()):.3f}, {float(vd.max()):.3f}]{extra}")
