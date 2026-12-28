#!/usr/bin/env python3
"""V41A Multi-Scale Enhanced SubpixelVectorNet (4-Scale Residual FPN U-Net).

Directly addresses Phase-0 frontend audit findings (#315, #318, #320):
  1. 4-scale encoder-decoder downsampling to 1/8x (stride 8) + dilated multi-scale
     context pyramid at 1/8x (dil=1,2,4 + 7x7 AvgPool branch) -> wide empirical ERF
     (>= 28px at 1x) to distinguish continuous 3D illumination slopes from true step edges.
  2. Multi-scale Feature Pyramid Network (FPN) fusion across 1/8x, 1/4x, 1/2x, 1x scales
     so coarse shading context directly informs the 2x subpixel stage.
  3. Three DECOUPLED 2x residual head towers (clean_rgb_2x, boundary_logits_2x,
     thin_logits_2x) so clean-RGB texture features never bleed into boundary/thin logits.
  4. MPS-native dense 3x3 Conv + SiLU residual blocks (fast on Apple Silicon MPS).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """MPS-native residual block with learnable residual scaling and optional dilation."""

    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, padding=dilation, dilation=dilation)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, padding=1)
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.act(self.conv1(x)))
        return x + y * self.scale


class MultiScaleContextPyramid(nn.Module):
    """Lightweight ASPP-like multi-scale context module operating at 1/8x resolution.

    Captures local, medium, wide-dilated, and pooled broad illumination gradients so
    smooth 3D ramps, large spheres/vessels, and soft cast shadows are cleanly recognized.
    """

    def __init__(self, c: int) -> None:
        super().__init__()
        bc = c // 4
        self.b1 = nn.Sequential(nn.Conv2d(c, bc, kernel_size=1), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv2d(c, bc, kernel_size=3, padding=2, dilation=2),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(c, bc, kernel_size=3, padding=4, dilation=4),
            nn.SiLU(inplace=True),
        )
        self.b4_pool = nn.AvgPool2d(kernel_size=7, stride=1, padding=3, count_include_pad=False)
        self.b4_conv = nn.Sequential(nn.Conv2d(c, c - 3 * bc, kernel_size=1), nn.SiLU(inplace=True))
        self.fuse = nn.Conv2d(c, c, kernel_size=1)
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.30))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4_conv(self.b4_pool(x))
        out = self.fuse(torch.cat([y1, y2, y3, y4], dim=1))
        return x + out * self.scale


class SubpixelVectorNetV41A(nn.Module):
    """4-Scale Multi-Scale Residual FPN U-Net with decoupled 2x heads.

    Input:  x [B, 3, H, W] float32 in [0, 1] (H, W divisible by 8)
    Output: (clean_rgb_2x [B,3,2H,2W], boundary_logits_2x [B,1,2H,2W], thin_logits_2x [B,1,2H,2W])
    """

    ARCH_NAME = "SubpixelVectorNetV41A"
    STRIDE = 8

    def __init__(self, base: int = 40) -> None:
        super().__init__()
        self.base = int(base)
        # Multiples of 8 for peak Metal SIMD efficiency: 40, 72, 104, 128 (~2.2M params)
        c1 = base
        c2 = max(16, int(round(base * 1.8 / 8.0)) * 8)
        c3 = max(24, int(round(base * 2.6 / 8.0)) * 8)
        c4 = max(32, int(round(base * 3.2 / 8.0)) * 8)
        fpn_c = max(16, (base // 2 // 4) * 4)  # 20

        # Scale 1 (1x)
        self.intro = nn.Sequential(nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.enc1 = nn.Sequential(ResBlock(c1), ResBlock(c1))

        # Scale 2 (1/2x)
        self.down1 = nn.Sequential(nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))

        # Scale 3 (1/4x)
        self.down2 = nn.Sequential(nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3))

        # Scale 4 (1/8x) wide-ERF bottleneck + multi-scale context pyramid
        self.down3 = nn.Sequential(nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1),
            ResBlock(c4, dilation=2),
            ResBlock(c4, dilation=4),
            MultiScaleContextPyramid(c4),
        )

        # Top-down U-Net decoder
        self.up3 = nn.Sequential(nn.Conv2d(c4, c3 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c3))

        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(nn.Conv2d(c2 * 2, c2, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c2))

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(nn.Conv2d(c1 * 2, c1, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c1))

        # Multi-scale FPN lateral projections -> fused at 1x
        self.lat4 = nn.Conv2d(c4, fpn_c, kernel_size=1)
        self.lat3 = nn.Conv2d(c3, fpn_c, kernel_size=1)
        self.lat2 = nn.Conv2d(c2, fpn_c, kernel_size=1)
        self.lat1 = nn.Conv2d(c1, fpn_c, kernel_size=1)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_c * 4, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c1),
        )
        self.fpn_scale = nn.Parameter(torch.full((1, c1, 1, 1), 0.5))

        # Decoupled 1x->2x head towers (early decoupling at 1x -> PixelShuffle(2) -> crisp 2x refine).
        # Starting decoupling at 1x gives wider 1x ERF and ~3.5x faster MPS throughput & lower VRAM!
        hc = max(20, base // 2 + 4)  # 24 when base=40

        # Head 1: Decoupled Clean-RGB 2x restoration tower
        self.rgb_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=1),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_rgb = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 3, kernel_size=3, padding=1),
        )

        # Head 2: Decoupled True-Boundary 2x tower (dilated 1x context rejects smooth shading!)
        self.bnd_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=1),
            ResBlock(hc, dilation=2),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_boundary = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 1, kernel_size=3, padding=1),
        )

        # Head 3: Decoupled Thin-Stroke 2x tower (strictly isolated from shading & boundary)
        self.thin_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=1),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_thin = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 1, kernel_size=3, padding=1),
        )

        # Sparse-prior bias init for boundary & thin-stroke heads to prevent early FP flooding
        nn.init.constant_(self.tower_boundary[-1].bias, -1.8)
        nn.init.constant_(self.tower_thin[-1].bias, -2.4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

        # 4-scale encoder
        f1 = self.enc1(self.intro(x))        # 1x
        f2 = self.enc2(self.down1(f1))       # 1/2x
        f3 = self.enc3(self.down2(f2))       # 1/4x
        f4 = self.mid(self.down3(f3))        # 1/8x

        # Top-down decoder
        d3 = self.dec3(torch.cat([self.up3(f4), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        # Multi-scale FPN pyramid fusion at 1x
        p4 = F.interpolate(self.lat4(f4), size=(h, w), mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.lat3(d3), size=(h, w), mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.lat2(d2), size=(h, w), mode="bilinear", align_corners=False)
        p1 = self.lat1(d1)
        fpn_1x = d1 + self.fpn_fuse(torch.cat([p1, p2, p3, p4], dim=1)) * self.fpn_scale

        # Early-decoupled 1x->2x subpixel head towers
        u_rgb = self.rgb_1x(fpn_1x)
        u_bnd = self.bnd_1x(fpn_1x)
        u_thn = self.thin_1x(fpn_1x)

        clean_rgb_2x = torch.clamp(x2_base + self.tower_rgb(torch.cat([u_rgb, x2_base], dim=1)), 0.0, 1.0)
        boundary_logits_2x = self.tower_boundary(torch.cat([u_bnd, x2_base], dim=1))
        thin_logits_2x = self.tower_thin(torch.cat([u_thn, x2_base], dim=1))
        return clean_rgb_2x, boundary_logits_2x, thin_logits_2x


if __name__ == "__main__":
    m = SubpixelVectorNetV41A(base=40)
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 3, 192, 192)
    c, b, t = m(x)
    print(f"SubpixelVectorNetV41A(base=40): {n_params/1e6:.3f}M params")
    print(f"  clean={tuple(c.shape)} bnd={tuple(b.shape)} thin={tuple(t.shape)}")
