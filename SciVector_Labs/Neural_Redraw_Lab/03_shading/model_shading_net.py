#!/usr/bin/env python3
"""ShadingIntrinsicNetV2: Physics-Guided 2x Intrinsic Decomposition & Shading Network.

Designed for Neural_Redraw_Lab/03_shading (MPS-fast, ~2.8M params, 4-scale FPN U-Net):
  Input:
    rgb_1x : (B, 3, H, W) float32 in [0, 1]

  Outputs (all 2x resolution (2H, 2W)):
    - clean_rgb_2x                 : (B, 3, 2H, 2W) in [0, 1]  clean antialiased RGB
    - albedo_2x                    : (B, 3, 2H, 2W) in [0, 1]  intrinsic diffuse reflectance
    - shading_2x                   : (B, 1, 2H, 2W) in (0, 2.5) continuous irradiance/AO/cast shadow
    - normal_2x                    : (B, 3, 2H, 2W) unit L2     surface normal (nx, ny, nz), ||n||=1
    - depth_2x                     : (B, 1, 2H, 2W) in [0, 1]   local 2.5D relief
    - highlight_logits             : (B, 1, 2H, 2W)             specular highlight logits
    - highlight_mask               : (B, 1, 2H, 2W) in [0, 1]   sigmoid(highlight_logits)
    - spec_residual_2x             : (B, 3, 2H, 2W) in [0, 1]   additive specular residual (gated)
    - shadow_logits                : (B, 1, 2H, 2W)             contact/cast shadow & concave AO logits
    - shadow_mask                  : (B, 1, 2H, 2W) in [0, 1]   sigmoid(shadow_logits)
    - shading_grad_logits          : (B, 1, 2H, 2W)             smooth 3D shading gradient mask logits
    - shading_grad_mask            : (B, 1, 2H, 2W) in [0, 1]   sigmoid(shading_grad_logits)
    - alpha_mask                   : (B, 1, 2H, 2W) in [0, 1]   translucent opacity field
    - material_logits              : (B, 7, 2H, 2W)             7-class material logits (0..6)
    - diffuse_rgb_2x               : (B, 3, 2H, 2W) in [0, 1]   clamp(albedo_2x * shading_2x)
    - recon_rgb_2x                 : (B, 3, 2H, 2W) in [0, 1]   clamp(albedo_2x * shading_2x + spec_residual_2x)
    - true_obj_boundary_logits     : (B, 1, 2H, 2W)             shading-decoupled silhouette logits
    - internal_mat_boundary_logits : (B, 1, 2H, 2W)             internal material partition logits
    - thin_stroke_logits           : (B, 1, 2H, 2W)             shading-clean thin stroke logits

Key upgrades over V41CShadingNet:
  1. Explicit specular-residual + diffuse physics model:
       recon_rgb_2x = clamp(albedo_2x * shading_2x + highlight_mask * spec_color, 0, 1)
     Eliminates specular washout & albedo contamination!
  2. Unified highlight_mask, shadow_mask (cast/contact/AO), shading_grad_mask, and alpha_mask heads
     in one coherent intrinsic backbone (no separate V41B dependency required!).
  3. Global lighting context pooling at 1/8x bottleneck (avg+max pool -> lighting vector broadcast
     into intrinsic decoder) for tile-coherent illumination & normal direction.
  4. High-frequency 1x skip connection + decoupled detached intrinsic features feeding Branch C
     (true_obj_boundary, internal_mat_boundary, thin_stroke) so smooth 3D ramps never cause false
     boundaries while subtle rims & thin strokes stay razor-sharp.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_NAME = "ShadingIntrinsicNetV2"

MATERIAL_NAMES: tuple[str, ...] = (
    "bg",
    "flat",
    "linear_grad",
    "radial_3d",
    "tubular",
    "translucent",
    "cavity_ao",
)


class SEBlock(nn.Module):
    """Lightweight squeeze-and-excitation for channel lighting reweighting."""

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


class GlobalLightingContext(nn.Module):
    """Global avg+max pooled illumination/material context injected at bottleneck."""

    def __init__(self, c: int) -> None:
        super().__init__()
        mid = max(24, c // 2)
        self.proj = nn.Sequential(
            nn.Conv2d(c * 2, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c * 2, kernel_size=1),
        )
        nn.init.zeros_(self.proj[-1].bias)
        nn.init.normal_(self.proj[-1].weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g_avg = x.mean(dim=(2, 3), keepdim=True)
        g_max = x.amax(dim=(2, 3), keepdim=True)
        gamma, beta = self.proj(torch.cat([g_avg, g_max], dim=1)).chunk(2, dim=1)
        return x * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta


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


class ShadingIntrinsicNetV2(nn.Module):
    """4-Scale Physics-Guided Intrinsic Decomposition & Continuous Shading Network."""

    ARCH_NAME = ARCH_NAME

    def __init__(self, base: int = 36, num_materials: int = 7) -> None:
        super().__init__()
        self.base = int(base)
        self.num_materials = int(num_materials)
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4  # 36, 72, 108, 144
        c2x = max(18, base // 2 + 4)  # 22ch at 2x resolution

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

        # Wide-ERF dilated + SE + Global Lighting Context bottleneck at 1/8x
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
            GlobalLightingContext(c4),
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

        # ---- Dual 1x Specialized Towers -> 2x PixelShuffle ----
        # Tower A: Intrinsic Decomposition, Lighting & 2.5D Geometry
        self.intr_1x = nn.Sequential(ResBlock(c1, use_se=True), ResBlock(c1, use_se=True))
        self.up2x_intr = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))
        self.intr_2x = nn.Sequential(
            nn.Conv2d(c2x + 3, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )

        # Tower C: High-Frequency Structure (Boundaries & Thin Strokes)
        self.struct_1x = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.up2x_struct = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))

        # ---- Branch A: Fused Intrinsic + Lighting + Material Head ----
        # Channels:
        #   0:3   albedo delta
        #   3:4   shading raw -> 2.5 * sigmoid
        #   4:7   normal raw  -> L2 normalize
        #   7:8   depth raw   -> sigmoid
        #   8:9   highlight_logits
        #   9:12  spec_color raw -> 0.90 * sigmoid (gated by highlight_mask)
        #   12:13 shadow_logits
        #   13:14 shading_grad_logits
        #   14:15 alpha_logits
        #   15:15+num_materials  material_logits (7ch)
        self._intr_splits = [3, 1, 3, 1, 1, 3, 1, 1, 1, self.num_materials]
        total_intr_ch = sum(self._intr_splits)
        self.head_intr_fused = nn.Conv2d(c2x, total_intr_ch, kernel_size=3, padding=1)

        # Physics-centered bias initialization
        with torch.no_grad():
            self.head_intr_fused.bias.zero_()
            self.head_intr_fused.bias[3] = math.log(1.0 / 1.5)  # shading ≈ 1.0
            self.head_intr_fused.bias[6] = 1.0                  # normal ≈ (0, 0, 1)
            self.head_intr_fused.bias[7] = -1.0                 # depth ≈ 0.27
            self.head_intr_fused.bias[8] = -2.5                 # sparse highlights
            self.head_intr_fused.bias[9:12] = -0.8              # mild initial spec color
            self.head_intr_fused.bias[12] = -2.2                # sparse shadows
            self.head_intr_fused.bias[13] = -1.2                # shading_grad_mask
            self.head_intr_fused.bias[14] = 2.0                 # mostly opaque alpha ≈ 0.88

        # ---- Branch B: Physics-Guided Clean RGB Restoration ----
        # Input: [h_intr_2x(c2x), x2_base(3), albedo(3), shading(1), spec_res(3), recon_rgb(3), hl(1), shd(1)]
        self.rgb_2x = nn.Sequential(
            nn.Conv2d(c2x + 15, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.rgb_2x[-1].bias)

        # ---- Branch C: Shading-Decoupled Structure Tower ----
        # Input: [u2_struct(c2x), x2_base(3),
        #         albedo(3), |∇albedo|(1), shading(1), |∇shading|(1),
        #         normal(3), |∇normal|(1), depth(1), |∇depth|(1),
        #         hl(1), shd(1), shg(1), alpha(1), |∇alpha|(1)] = c2x + 20
        self.struct_2x = nn.Sequential(
            nn.Conv2d(c2x + 20, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )
        nn.init.constant_(self.struct_2x[-1].bias, -2.5)

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": self.ARCH_NAME,
            "base_ch": self.base,
            "num_materials": self.num_materials,
            "material_names": list(MATERIAL_NAMES),
        }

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

        # Branch A: Fused Intrinsic, Lighting & 2.5D Geometry
        intr_raw = self.head_intr_fused(h_intr_2x)
        (
            alb_d_raw,
            sh_raw,
            nrm_raw,
            dep_raw,
            hl_logits,
            spec_raw,
            shd_logits,
            shg_logits,
            alpha_logits,
            material_logits,
        ) = torch.split(intr_raw, self._intr_splits, dim=1)

        albedo_2x = torch.clamp(x2_base + alb_d_raw, 0.0, 1.0)
        shading_2x = 2.5 * torch.sigmoid(sh_raw)
        normal_2x = F.normalize(nrm_raw, p=2, dim=1, eps=1e-6)
        depth_2x = torch.sigmoid(dep_raw)
        highlight_mask = torch.sigmoid(hl_logits)
        shadow_mask = torch.sigmoid(shd_logits)
        shading_grad_mask = torch.sigmoid(shg_logits)
        alpha_mask = torch.sigmoid(alpha_logits)

        # Explicit physical forward shading model: I = clamp(A * S + highlight * spec_rgb, 0, 1)
        spec_color = 0.90 * torch.sigmoid(spec_raw)
        spec_residual_2x = highlight_mask * spec_color
        diffuse_rgb_2x = torch.clamp(albedo_2x * shading_2x, 0.0, 1.0)
        recon_rgb_2x = torch.clamp(albedo_2x * shading_2x + spec_residual_2x, 0.0, 1.0)

        # Branch B: Physics-Guided Clean RGB Restoration
        rgb_in = torch.cat(
            [
                h_intr_2x,
                x2_base,
                albedo_2x,
                shading_2x,
                spec_residual_2x,
                recon_rgb_2x,
                highlight_mask,
                shadow_mask,
            ],
            dim=1,
        )
        clean_rgb_2x = torch.clamp(x2_base + self.rgb_2x(rgb_in), 0.0, 1.0)

        # Branch C: Shading-Decoupled Structure Prediction (detached intrinsics!)
        alb_d = albedo_2x.detach()
        sh_d = shading_2x.detach()
        nrm_d = normal_2x.detach()
        dep_d = depth_2x.detach()
        hl_d = highlight_mask.detach()
        shd_d = shadow_mask.detach()
        shg_d = shading_grad_mask.detach()
        alp_d = alpha_mask.detach()

        struct_in = torch.cat(
            [
                u_struct_2x,
                x2_base,
                alb_d,
                _spatial_grad_mag(alb_d),
                sh_d,
                _spatial_grad_mag(sh_d),
                nrm_d,
                _spatial_grad_mag(nrm_d),
                dep_d,
                _spatial_grad_mag(dep_d),
                hl_d,
                shd_d,
                shg_d,
                alp_d,
                _spatial_grad_mag(alp_d),
            ],
            dim=1,
        )
        struct_raw = self.struct_2x(struct_in)
        obj_bnd_logits, int_bnd_logits, thin_logits = torch.split(struct_raw, [1, 1, 1], dim=1)

        return {
            "clean_rgb_2x": clean_rgb_2x,
            "diffuse_rgb_2x": diffuse_rgb_2x,
            "recon_rgb_2x": recon_rgb_2x,
            "albedo_2x": albedo_2x,
            "shading_2x": shading_2x,
            "normal_2x": normal_2x,
            "depth_2x": depth_2x,
            "highlight_logits": hl_logits,
            "highlight_mask": highlight_mask,
            "spec_residual_2x": spec_residual_2x,
            "shadow_logits": shd_logits,
            "shadow_mask": shadow_mask,
            "shading_grad_logits": shg_logits,
            "shading_grad_mask": shading_grad_mask,
            "alpha_logits": alpha_logits,
            "alpha_mask": alpha_mask,
            "material_logits": material_logits,
            "true_obj_boundary_logits": obj_bnd_logits,
            "internal_mat_boundary_logits": int_bnd_logits,
            "thin_stroke_logits": thin_logits,
        }


def build_shading_model(cfg: dict[str, Any] | None = None) -> ShadingIntrinsicNetV2:
    cfg = cfg or {}
    return ShadingIntrinsicNetV2(
        base=int(cfg.get("base_ch", 36)),
        num_materials=int(cfg.get("num_materials", 7)),
    )


if __name__ == "__main__":
    import time

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = ShadingIntrinsicNetV2(base=36).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"ShadingIntrinsicNetV2(base=36): {n_params:,} params ({n_params/1e6:.2f}M) on {dev}", flush=True)

    x = torch.rand(4, 3, 192, 192, device=dev)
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
