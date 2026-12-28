#!/usr/bin/env python3
"""Stage A: Global Object Contour + Pixel-Level 8D Object Instance Embedding Network.

Architecture (`ObjContourEmbedNet`):
  - Input: 1x RGB `[B, 3, H, W]` in `[0, 1]` (H, W divisible by 8)
  - 4-scale MPS-native Residual Encoder (`1x -> 1/2x -> 1/4x -> 1/8x`) with Squeeze-Excitation
  - Wide-ERF `1/8x` Global Context Bottleneck (dilated ResBlocks d=1,2,4 + ASPP-lite pyramid
    + global pooled scene context gating) so the network perceives full 3D object silhouettes
    across specular highlights, smooth illumination ramps, and soft shadows.
  - Top-down PixelShuffle U-Net Decoder + 4-scale FPN lateral fusion at 1x.
  - Decoupled 1x -> 2x subpixel towers:
      1. `clean_rgb_2x`          : `[B, 3, 2H, 2W]` in `[0, 1]`
      2. `object_embed`          : `[B, 8, 2H, 2W]` L2-normalized unit-hypersphere instance embedding
      3. `true_obj_boundary`     : `[B, 1, 2H, 2W]` logits (aided by `object_embed` gradient cue!)
      4. `internal_mat_boundary` : `[B, 1, 2H, 2W]` logits (nuclei, pores, partitions, organelles)
      5. `shading_grad_mask`     : `[B, 1, 2H, 2W]` logits (smooth illumination / soft shadow mask)
      6. `thin_stroke`           : `[B, 1, 2H, 2W]` logits (isolated crisp ink/filament tower)

Strictly translation-equivariant (zero tile-coordinate dependence) so `common.contract.hann_tile_infer`
blends `object_embed` and all 2x heads seamlessly across arbitrary image sizes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel recalibration."""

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
    """Fast Apple Silicon MPS dense 3x3 residual block with learnable scale."""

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


class GlobalContextPyramid(nn.Module):
    """Multi-scale dilated + pooled context pyramid at 1/8x for global contour & object grouping."""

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
        # Lightweight global scene context modulation
        self.glob_fc = nn.Sequential(
            nn.Conv2d(c, c // 2, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c // 2, c, kernel_size=1),
        )
        self.fuse = nn.Conv2d(c, c, kernel_size=1)
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), 0.30))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.b1(x)
        y2 = self.b2(x)
        y3 = self.b3(x)
        y4 = self.b4_conv(self.b4_pool(x))
        g = torch.sigmoid(self.glob_fc(x.mean(dim=(2, 3), keepdim=True)))
        out = self.fuse(torch.cat([y1, y2, y3, y4], dim=1)) * g
        return x + out * self.scale


def compute_embed_boundary_cue(embed: torch.Tensor) -> torch.Tensor:
    """Compute local cosine discontinuity of unit-norm `object_embed` [B, D, H, W] -> [B, 1, H, W].

    Returns values in [0, 1]: near 0 inside a coherent object, near 0.5..1.0 across distinct objects.
    """
    # Right and bottom 1-pixel differences (padded by replicate so boundary pixels stay clean)
    e_pad = F.pad(embed, (0, 1, 0, 1), mode="replicate")
    e_r = e_pad[:, :, :-1, 1:]
    e_d = e_pad[:, :, 1:, :-1]
    cos_r = (embed * e_r).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    cos_d = (embed * e_d).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    # Also 2-pixel jump to bridge subpixel antialiased rims
    e_pad2 = F.pad(embed, (1, 1, 1, 1), mode="replicate")
    cos_h2 = (e_pad2[:, :, 1:-1, :-2] * e_pad2[:, :, 1:-1, 2:]).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    cos_v2 = (e_pad2[:, :, :-2, 1:-1] * e_pad2[:, :, 2:, 1:-1]).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    min_cos = torch.minimum(torch.minimum(cos_r, cos_d), torch.minimum(cos_h2, cos_v2))
    return (0.5 * (1.0 - min_cos)).clamp(0.0, 1.0)


class ObjContourEmbedNet(nn.Module):
    """Lightweight multi-scale network for global object contours + 8D pixel instance embeddings.

    Compact (~1.45M params at base=32) for fast MPS training & low checkpoint disk footprint.
    """

    ARCH_NAME = "ObjContourEmbedNet"
    STRIDE = 8
    EMBED_DIM = 8

    def __init__(self, base: int = 32, embed_dim: int = 8) -> None:
        super().__init__()
        self.base = int(base)
        self.embed_dim = int(embed_dim)

        # Multiples of 8 for peak Metal SIMD efficiency: 32, 56, 80, 112 (~1.5M params)
        c1 = base
        c2 = max(16, int(round(base * 1.75 / 8.0)) * 8)
        c3 = max(24, int(round(base * 2.50 / 8.0)) * 8)
        c4 = max(32, int(round(base * 3.50 / 8.0)) * 8)
        fpn_c = max(16, (base // 2 // 4) * 4)  # 16

        # 4-Scale Encoder
        self.intro = nn.Sequential(nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.enc1 = nn.Sequential(ResBlock(c1), ResBlock(c1))

        self.down1 = nn.Sequential(nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))

        self.down2 = nn.Sequential(nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3, use_se=True))

        self.down3 = nn.Sequential(nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
            GlobalContextPyramid(c4),
        )

        # Top-down Decoder
        self.up3 = nn.Sequential(nn.Conv2d(c4, c3 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(
            nn.Conv2d(c3 * 2, c3, kernel_size=1),
            nn.SiLU(inplace=True),
            ResBlock(c3, use_se=True),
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

        # 4-Scale FPN lateral fusion at 1x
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

        hc = max(16, base // 2)  # 16 at base=32

        # Tower 1: Clean RGB 2x restoration
        self.rgb_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_rgb = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 3, kernel_size=3, padding=1),
        )

        # Tower 2: 8D Object Instance Embedding (wide 1x dilated context -> smooth 2x unit vectors)
        self.emb_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=2, use_se=True),
            ResBlock(hc, dilation=4, use_se=False),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_embed = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, self.embed_dim, kernel_size=3, padding=1),
        )

        # Tower 3: Smooth Shading Gradient Mask (wide context, strictly separated from edges)
        self.shg_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=2, use_se=True),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_shading = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 1, kernel_size=3, padding=1),
        )

        # Tower 4: True Object Boundary + Internal Material Boundary (uses embedding discontinuity cue!)
        self.bnd_1x = nn.Sequential(
            nn.Conv2d(c1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(hc, dilation=1),
            ResBlock(hc, dilation=2),
            nn.Conv2d(hc, hc * 4, kernel_size=1),
            nn.PixelShuffle(2),
        )
        self.tower_true_bnd = nn.Sequential(
            nn.Conv2d(hc + 3 + 1, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 1, kernel_size=3, padding=1),
        )
        self.tower_int_bnd = nn.Sequential(
            nn.Conv2d(hc + 3, hc, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 1, kernel_size=3, padding=1),
        )

        # Tower 5: Thin Stroke (isolated from shading and boundaries)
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

        # Sparse-prior bias init prevents early FP flooding
        nn.init.constant_(self.tower_true_bnd[-1].bias, -2.0)
        nn.init.constant_(self.tower_int_bnd[-1].bias, -2.2)
        nn.init.constant_(self.tower_thin[-1].bias, -2.6)
        nn.init.constant_(self.tower_shading[-1].bias, -1.2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        _, _, h, w = x.shape
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

        f1 = self.enc1(self.intro(x))        # 1x
        f2 = self.enc2(self.down1(f1))       # 1/2x
        f3 = self.enc3(self.down2(f2))       # 1/4x
        f4 = self.mid(self.down3(f3))        # 1/8x

        d3 = self.dec3(torch.cat([self.up3(f4), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        p4 = F.interpolate(self.lat4(f4), size=(h, w), mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.lat3(d3), size=(h, w), mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.lat2(d2), size=(h, w), mode="bilinear", align_corners=False)
        p1 = self.lat1(d1)
        fpn_1x = d1 + self.fpn_fuse(torch.cat([p1, p2, p3, p4], dim=1)) * self.fpn_scale

        # Clean RGB 2x
        u_rgb = self.rgb_1x(fpn_1x)
        clean_rgb_2x = torch.clamp(x2_base + self.tower_rgb(torch.cat([u_rgb, x2_base], dim=1)), 0.0, 1.0)

        # 8D Unit-Normalized Object Instance Embedding
        u_emb = self.emb_1x(fpn_1x)
        raw_emb = self.tower_embed(torch.cat([u_emb, x2_base], dim=1))
        object_embed = F.normalize(raw_emb, p=2, dim=1, eps=1e-6)
        embed_cue = compute_embed_boundary_cue(object_embed)

        # Smooth Shading Mask
        u_shg = self.shg_1x(fpn_1x)
        shading_grad_mask = self.tower_shading(torch.cat([u_shg, x2_base], dim=1))

        # Global Object Contour + Internal Material Boundary
        u_bnd = self.bnd_1x(fpn_1x)
        true_obj_boundary = self.tower_true_bnd(torch.cat([u_bnd, x2_base, embed_cue], dim=1))
        internal_mat_boundary = self.tower_int_bnd(torch.cat([u_bnd, x2_base], dim=1))

        # Thin Stroke
        u_thn = self.thin_1x(fpn_1x)
        thin_stroke = self.tower_thin(torch.cat([u_thn, x2_base], dim=1))

        return {
            "clean_rgb_2x": clean_rgb_2x,
            "true_obj_boundary": true_obj_boundary,
            "internal_mat_boundary": internal_mat_boundary,
            "shading_grad_mask": shading_grad_mask,
            "thin_stroke": thin_stroke,
            "object_embed": object_embed,
            "embed_cue": embed_cue,
        }


if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = ObjContourEmbedNet(base=32, embed_dim=8).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.rand(2, 3, 192, 192, device=dev)
    with torch.no_grad():
        out = m(x)
    print(f"ObjContourEmbedNet(base=32, embed_dim=8): {n_params/1e6:.3f}M params on {dev}")
    for k, v in out.items():
        print(f"  {k:24s} shape={tuple(v.shape)} min={float(v.min()):.3f} max={float(v.max()):.3f}")
