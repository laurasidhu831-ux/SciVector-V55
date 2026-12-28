#!/usr/bin/env python3
"""V41B Material-Boundary Multi-Head Neural Network (Project Artisan IV, Section 5).

MPS-optimized 4-scale U-Net (base=36, stride-8 wide receptive field with dilated
1/8x context bottleneck + multi-scale FPN fusion + 3 decoupled 1x->2x PixelShuffle
branches for restoration / boundary-stroke / material-illumination + calibrated
heteroscedastic & entropy uncertainty head) predicting ALL 9 decoupled 2x outputs:

  1. clean_rgb_2x          (3ch, [0, 1])  — noise/AA-free 2x vector RGB
  2. true_obj_boundary     (1ch, logits)  — true object silhouettes & occluding edges ONLY
  3. internal_mat_boundary (1ch, logits)  — real intra-object structures/nuclei/pores/partitions
  4. shading_grad_mask     (1ch, logits)  — continuous smooth illumination gradient (explicit negative!)
  5. thin_stroke           (1ch, logits)  — genuine thin ink/filaments (zero on 3D tubes/pores)
  6. highlight_mask        (1ch, logits)  — specular + Fresnel rim highlights
  7. shadow_mask           (1ch, logits)  — cast/contact shadows + cavity AO + curved self-shadowing
  8. alpha_mask            (1ch, logits)  — continuous effective opacity (0=bg, mid=translucent, 1=opaque)
  9. uncertainty           (1ch, [0, 1])  — calibrated predictive uncertainty (heteroscedastic + entropy,
                                            plus optional MC-dropout support)
"""
from __future__ import annotations

import math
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
    """Fast MPS-native dense 3x3 residual block with optional dilation and SE."""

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


class DecoupledHead2x(nn.Module):
    """Decoupled 1x task branch -> PixelShuffle 2x -> fused crisp 2x head (MPS-fast)."""

    def __init__(
        self,
        c_in: int,
        out_ch: int,
        c_2x: int = 12,
        dilation: int = 1,
        use_se: bool = False,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.body_1x = nn.Sequential(
            ResBlock(c_in, dilation=1, use_se=use_se),
            ResBlock(c_in, dilation=dilation, use_se=use_se) if dilation > 1 else nn.Identity(),
        )
        self.up2x = nn.Sequential(
            nn.Conv2d(c_in, c_2x * 4, kernel_size=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(c_2x + 3, out_ch, kernel_size=3, padding=1)
        if init_bias != 0.0:
            nn.init.constant_(self.out_conv.bias, init_bias)

    def forward(self, f1x: torch.Tensor, x2_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.body_1x(f1x)
        u2 = self.up2x(h1)
        out = self.out_conv(torch.cat([u2, x2_base], dim=1))
        return h1, out


class MaterialBoundaryUNetV41B(nn.Module):
    """4-scale U-Net (base=36) with 9 decoupled material/boundary/uncertainty outputs."""

    OUTPUT_NAMES = (
        "clean_rgb_2x",
        "true_obj_boundary",
        "internal_mat_boundary",
        "shading_grad_mask",
        "thin_stroke",
        "highlight_mask",
        "shadow_mask",
        "alpha_mask",
        "uncertainty",
    )

    def __init__(self, base: int = 36, c_2x: int = 12, dropout_p: float = 0.08) -> None:
        super().__init__()
        self.base = int(base)
        self.c_2x = int(c_2x)
        self.dropout_p = float(dropout_p)
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4  # 36, 72, 108, 144

        # Encoder: 4 scales (1x, 1/2x, 1/4x, 1/8x)
        self.intro = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.enc1 = ResBlock(c1)
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3, use_se=True))
        self.down3 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )

        # Wide-context 1/8x bottleneck (theoretical RF > 280px, empirical ERF >> 28px at 1x)
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
        )
        self.drop_mid = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Decoder: 1/8x -> 1/4x -> 1/2x -> 1x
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

        # Multi-scale FPN context fusion at 1x
        self.ctx3_proj = nn.Conv2d(c3, c1, kernel_size=1)
        self.ctx2_proj = nn.Conv2d(c2, c1, kernel_size=1)
        self.fuse_1x = nn.Sequential(
            nn.Conv2d(c1 * 3, c1, kernel_size=1),
            nn.SiLU(inplace=True),
        )
        self.drop_dec = nn.Dropout2d(p=dropout_p * 0.5) if dropout_p > 0 else nn.Identity()

        # 3 Decoupled 1x -> 2x Subpixel Branches with calibrated bias initialization
        self.branch_rgb = DecoupledHead2x(c1, out_ch=3, c_2x=c_2x, dilation=1, use_se=False, init_bias=0.0)
        self.branch_bnd = DecoupledHead2x(c1, out_ch=3, c_2x=c_2x, dilation=1, use_se=False, init_bias=-2.2)
        self.branch_mat = DecoupledHead2x(c1, out_ch=4, c_2x=c_2x, dilation=2, use_se=True, init_bias=-1.4)
        # Alpha channel (index 3 in branch_mat) starts near neutral 0.0 (bg vs fg balanced)
        with torch.no_grad():
            self.branch_mat.out_conv.bias[3] = 0.0

        # Head 9: Calibrated Heteroscedastic Uncertainty (1x spatial context -> 2x 1x1 calibration)
        self.unc_ctx_1x = nn.Sequential(
            nn.Conv2d(c1 * 3 + 3, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 12, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.head_log_scale_2x = nn.Sequential(
            nn.Conv2d(12 + 7, 16, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.constant_(self.head_log_scale_2x[-1].bias, -3.5)

    @staticmethod
    def _binary_entropy(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = probs.clamp(eps, 1.0 - eps)
        return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / math.log(2.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

        f1 = self.enc1(self.intro(x))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))
        fm = self.drop_mid(self.mid(self.down3(f3)))

        d3 = self.dec3(torch.cat([self.up3(fm), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        c3_up = F.interpolate(self.ctx3_proj(d3), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        c2_up = F.interpolate(self.ctx2_proj(d2), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        f1x = self.drop_dec(self.fuse_1x(torch.cat([d1, c2_up, c3_up], dim=1)))

        h1_rgb, delta_rgb = self.branch_rgb(f1x, x2_base)
        h1_bnd, bnd_logits = self.branch_bnd(f1x, x2_base)
        h1_mat, mat_logits = self.branch_mat(f1x, x2_base)

        clean_rgb_2x = torch.clamp(x2_base + delta_rgb, 0.0, 1.0)

        obj_logits = bnd_logits[:, 0:1]
        int_logits = bnd_logits[:, 1:2]
        thin_logits = bnd_logits[:, 2:3]

        shg_logits = mat_logits[:, 0:1]
        hi_logits = mat_logits[:, 1:2]
        sh_logits = mat_logits[:, 2:3]
        alpha_logits = mat_logits[:, 3:4]

        # Calibrated Heteroscedastic Uncertainty (detached primary features -> zero interference!)
        p_bnd_det = torch.sigmoid(bnd_logits.detach())
        p_mat_det = torch.sigmoid(mat_logits.detach())
        u_ctx_1x = self.unc_ctx_1x(torch.cat([h1_rgb.detach(), h1_bnd.detach(), h1_mat.detach(), x], dim=1))
        u_ctx_2x = F.interpolate(u_ctx_1x, scale_factor=2.0, mode="bilinear", align_corners=False)
        log_scale = torch.clamp(
            self.head_log_scale_2x(torch.cat([u_ctx_2x, p_bnd_det, p_mat_det], dim=1)),
            -6.5,
            -0.5,
        )
        sigma_het = torch.exp(log_scale)
        u_het = 1.0 - torch.exp(-sigma_het / 0.045)
        u_ent = 0.25 * (
            self._binary_entropy(p_bnd_det[:, 0:1])
            + self._binary_entropy(p_bnd_det[:, 1:2])
            + self._binary_entropy(p_mat_det[:, 0:1])
            + self._binary_entropy(p_bnd_det[:, 2:3])
        )
        uncertainty = torch.clamp(0.65 * u_het + 0.35 * u_ent, 0.0, 1.0)

        return {
            "clean_rgb_2x": clean_rgb_2x,
            "true_obj_boundary_logits": obj_logits,
            "internal_mat_boundary_logits": int_logits,
            "shading_grad_mask_logits": shg_logits,
            "thin_stroke_logits": thin_logits,
            "highlight_mask_logits": hi_logits,
            "shadow_mask_logits": sh_logits,
            "alpha_mask_logits": alpha_logits,
            "log_scale": log_scale,
            "uncertainty": uncertainty,
        }

    def enable_mc_dropout(self) -> None:
        """Enable spatial dropout layers while keeping rest of model in eval mode."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()


if __name__ == "__main__":
    m = MaterialBoundaryUNetV41B(base=36)
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        x = torch.randn(1, 3, 192, 192)
        out = m(x)
    print(f"MaterialBoundaryUNetV41B(base=36): {n_params / 1e6:.3f}M params")
    for k, v in out.items():
        print(f"  {k:32s} shape={tuple(v.shape)} min={float(v.min()):.3f} max={float(v.max()):.3f}")
