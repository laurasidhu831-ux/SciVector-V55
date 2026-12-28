#!/usr/bin/env python3
"""MicroStructureNet — Dual-Branch High-Resolution Microstructure & Calibrated Uncertainty Network.

Designed specifically for `04_microstructure` (micro-lab) to solve the core failure mode of
stride-8 wide-context frontends (swallowing 1-3px micro-pores, thin filaments, delicate glass
highlights, and ultra-faint ΔRGB 5..15 translucent rims) while maintaining < 1.5% false contour
firing inside smooth 3D shading interiors.

Architecture highlights:
  1. Physics-grounded differentiable front-end features at 1x (zero extra params):
       - Multi-scale high-pass DoG residuals (`hp3`, `hp7`)
       - Local Contrast Normalization (`lcn`) amplifying ΔRGB 5..15 step rims ~20x while staying ~0
         on flat colored backgrounds and smooth linear 3D shading ramps
       - Raw 1x gradient magnitude (`grad1x`)
  2. Branch A (Zero-Stride Full-Resolution High-Frequency Branch):
       - Never downsamples! Preserves exact 1-3px spatial detail for micro-pores, filaments & faint rims.
  3. Branch B (4-Scale Wide-Context U-Net, 1x -> 1/8x dilated bottleneck -> bilinear+conv decoder):
       - Wide RF (> 250px at 1x) separates smooth 3D shading domes from closed low-contrast rims
         and recessed micro-cavities, with bilinear+conv upsampling (zero 2x2 PixelShuffle checkerboard!).
  4. Cross-Branch FiLM Modulation + Dedicated 2x Subpixel Residual Refinement Blocks:
       - Real 2x ResBlock refinement concatenated with `x2_base` and `hp2x`.
  5. 7 Standardized 2x Outputs:
       - `clean_rgb_2x`             (3ch, [0, 1])
       - `micro_pore_logits`        (1ch -> `micro_pore_prob`)
       - `faint_rim_logits`         (1ch -> `faint_rim_prob`)
       - `thin_filament_logits`     (1ch -> `thin_filament_prob`)
       - `true_obj_boundary_logits` (1ch -> `true_obj_boundary`)
       - `shading_grad_mask_logits` (1ch -> `shading_grad_mask`)
       - `uncertainty`              (1ch calibrated probability in [0, 1], plus `log_scale`,
                                     `err_prob_logits`, `sigma_het`, `pred_entropy`)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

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
    """MPS-native dense 3x3 residual block with optional dilation and SE."""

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


class BilinearUpBlock(nn.Module):
    """Checkerboard-free 2x upsampling + skip fusion for smooth context decoding."""

    def __init__(self, c_in: int, c_skip: int, c_out: int, use_se: bool = False) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_out, dilation=1, use_se=use_se),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([up, skip], dim=1))


def compute_multiscale_hf_features(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable zero-parameter local contrast & high-pass feature extractor at 1x.

    Returns:
      - `feats`: (B, 13, H, W) = [x(3), hp3(3), hp7(3), lcn(3), grad_mag(1)]
      - `lcn`:   (B, 3, H, W) local contrast normalized residual in [-1, 1]
    """
    # Use reflect padding via F.pad to avoid dark/bright border artifacts on tile edges
    mu3 = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    mu7 = F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
    mu9 = F.avg_pool2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)

    hp3 = x - mu3
    hp7 = x - mu7
    diff9 = x - mu9
    var9 = F.avg_pool2d(F.pad(diff9 * diff9, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1).clamp(min=0.0)
    std9 = torch.sqrt(var9 + 1e-5)
    # 0.015 (~3.8/255) floor suppresses sensor noise while amplifying ΔRGB 5..15 rims ~15-20x!
    lcn = (diff9 / (std9 + 0.015)).clamp(-4.0, 4.0) * 0.25

    # Symmetric 1x gradient magnitude (1ch)
    xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
    gx = 0.5 * (xp[:, :, 1:-1, 2:] - xp[:, :, 1:-1, :-2])
    gy = 0.5 * (xp[:, :, 2:, 1:-1] - xp[:, :, :-2, 1:-1])
    grad_mag = torch.sqrt((gx * gx + gy * gy).mean(dim=1, keepdim=True) + 1e-6)

    feats = torch.cat([x, hp3 * 4.0, hp7 * 3.0, lcn, grad_mag * 2.0], dim=1)
    return feats, lcn


class MicroStructureNet(nn.Module):
    """Dual-branch full-resolution HF + wide-context U-Net with calibrated uncertainty."""

    ARCH_NAME = "MicroStructureNet_v1"

    def __init__(
        self,
        base: int = 32,
        c_hf: int = 32,
        c_2x_micro: int = 24,
        c_2x_rest: int = 20,
        dropout_p: float = 0.08,
    ) -> None:
        super().__init__()
        self.base = int(base)
        self.c_hf = int(c_hf)
        self.c_2x_micro = int(c_2x_micro)
        self.c_2x_rest = int(c_2x_rest)
        self.dropout_p = float(dropout_p)

        in_ch = 13
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4  # 32, 64, 96, 128

        # ------------------------------------------------------------------
        # Branch A: Shallow Full-Resolution High-Frequency Branch (ZERO Stride!)
        # ------------------------------------------------------------------
        self.hf_stem = nn.Sequential(
            nn.Conv2d(in_ch, c_hf, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_hf, dilation=1, use_se=False),
            ResBlock(c_hf, dilation=1, use_se=True),
            ResBlock(c_hf, dilation=2, use_se=True),
        )

        # ------------------------------------------------------------------
        # Branch B: 4-Scale Wide-Context U-Net (1x -> 1/2x -> 1/4x -> 1/8x)
        # ------------------------------------------------------------------
        self.ctx_intro = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c1),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c2),
            ResBlock(c2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c3),
            ResBlock(c3, use_se=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
        )
        self.drop_mid = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

        # Checkerboard-free bilinear+conv decoder
        self.up3 = BilinearUpBlock(c4, c3, c3, use_se=True)
        self.up2 = BilinearUpBlock(c3, c2, c2, use_se=False)
        self.up1 = BilinearUpBlock(c2, c1, c1, use_se=False)

        self.ctx3_proj = nn.Conv2d(c3, c1, kernel_size=1)
        self.ctx2_proj = nn.Conv2d(c2, c1, kernel_size=1)
        self.ctx_fpn = nn.Sequential(
            nn.Conv2d(c1 * 3, c1, kernel_size=1),
            nn.SiLU(inplace=True),
        )
        self.drop_dec = nn.Dropout2d(p=dropout_p * 0.5) if dropout_p > 0 else nn.Identity()

        # ------------------------------------------------------------------
        # Cross-Branch FiLM Modulation (Context gates High-Frequency!)
        # ------------------------------------------------------------------
        self.film = nn.Conv2d(c1, c_hf * 2, kernel_size=1)
        c_fuse = 40
        self.fuse_1x = nn.Sequential(
            nn.Conv2d(c_hf + c1, c_fuse, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_fuse, dilation=1, use_se=True),
        )

        # ------------------------------------------------------------------
        # 2x Subpixel Stream 1: Microstructure & Boundary (with direct HF skip + real 2x ResBlock!)
        # ------------------------------------------------------------------
        self.up2x_micro = nn.Sequential(
            nn.Conv2d(c_fuse + c_hf, c_2x_micro * 4, kernel_size=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
        )
        self.ref2x_micro = nn.Sequential(
            nn.Conv2d(c_2x_micro + 6, c_2x_micro, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_2x_micro, dilation=1, use_se=False),
        )
        self.head_micro = nn.Conv2d(c_2x_micro, 4, kernel_size=3, padding=1)
        with torch.no_grad():
            self.head_micro.bias[0] = -2.6  # micro_pore_logits
            self.head_micro.bias[1] = -2.6  # faint_rim_logits
            self.head_micro.bias[2] = -2.6  # thin_filament_logits
            self.head_micro.bias[3] = -2.2  # true_obj_boundary_logits

        # ------------------------------------------------------------------
        # 2x Subpixel Stream 2: Restoration & Smooth Shading Context
        # ------------------------------------------------------------------
        self.up2x_rest = nn.Sequential(
            nn.Conv2d(c_fuse, c_2x_rest * 4, kernel_size=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
        )
        self.ref2x_rest = nn.Sequential(
            nn.Conv2d(c_2x_rest + 3, c_2x_rest, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_2x_rest, dilation=1, use_se=False),
        )
        self.head_rgb = nn.Conv2d(c_2x_rest, 3, kernel_size=3, padding=1)
        self.head_shg = nn.Conv2d(c_2x_rest, 1, kernel_size=3, padding=1)
        nn.init.constant_(self.head_shg.bias, -1.5)

        # ------------------------------------------------------------------
        # Head 7: Calibrated Heteroscedastic & Boundary-Error Uncertainty
        # (Detached primary features -> zero gradient interference!)
        # ------------------------------------------------------------------
        self.unc_ctx_1x = nn.Sequential(
            nn.Conv2d(c_fuse + c_hf + 6, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        # Takes 16 ctx + 5 detached probs + 1 predictive entropy = 22 ch at 2x
        self.unc_head_2x = nn.Sequential(
            nn.Conv2d(22, 20, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(20, 2, kernel_size=1),  # [0]=log_scale (Laplace), [1]=err_prob_logits (Brier/ECE)
        )
        with torch.no_grad():
            self.unc_head_2x[-1].bias[0] = -3.5
            self.unc_head_2x[-1].bias[1] = -2.0

        # Post-hoc temperature scaling buffers fitted on synthetic val split for exact ECE calibration
        self.register_buffer("calib_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("calib_bias", torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def _binary_entropy(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = probs.clamp(eps, 1.0 - eps)
        return -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)) / math.log(2.0)

    def get_config(self) -> dict[str, float | int]:
        return {
            "base": self.base,
            "c_hf": self.c_hf,
            "c_2x_micro": self.c_2x_micro,
            "c_2x_rest": self.c_2x_rest,
            "dropout_p": self.dropout_p,
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        mu2_3 = F.avg_pool2d(F.pad(x2_base, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hp2x = (x2_base - mu2_3) * 4.0

        feats_1x, lcn_1x = compute_multiscale_hf_features(x)

        # Branch A: Full-res high-frequency features (zero downsampling!)
        hf_1x = self.hf_stem(feats_1x)

        # Branch B: Wide-context 4-scale U-Net
        e1 = self.ctx_intro(feats_1x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        em = self.drop_mid(self.mid(self.down3(e3)))

        d3 = self.up3(em, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)

        c3_up = F.interpolate(self.ctx3_proj(d3), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        c2_up = F.interpolate(self.ctx2_proj(d2), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        ctx_1x = self.drop_dec(self.ctx_fpn(torch.cat([d1, c2_up, c3_up], dim=1)))

        # Cross-branch FiLM modulation
        gb = self.film(ctx_1x)
        gamma, beta = torch.chunk(gb, 2, dim=1)
        hf_mod = hf_1x * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta
        f1x = self.fuse_1x(torch.cat([hf_mod, ctx_1x], dim=1))

        # Stream 1: 2x Microstructure & Boundary
        u2_m = self.up2x_micro(torch.cat([f1x, hf_1x], dim=1))
        h2_m = self.ref2x_micro(torch.cat([u2_m, x2_base, hp2x], dim=1))
        micro_logits = self.head_micro(h2_m)

        micro_pore_logits = micro_logits[:, 0:1]
        faint_rim_logits = micro_logits[:, 1:2]
        thin_filament_logits = micro_logits[:, 2:3]
        true_obj_boundary_logits = micro_logits[:, 3:4]

        # Stream 2: 2x Restoration & Shading
        u2_r = self.up2x_rest(f1x)
        h2_r = self.ref2x_rest(torch.cat([u2_r, x2_base], dim=1))
        clean_rgb_2x = torch.clamp(x2_base + self.head_rgb(h2_r), 0.0, 1.0)
        shading_grad_mask_logits = self.head_shg(h2_r)

        # Head 7: Calibrated Uncertainty (detached primary features!)
        p_micro_det = torch.sigmoid(micro_logits.detach())
        p_shg_det = torch.sigmoid(shading_grad_mask_logits.detach())
        pred_entropy = 0.25 * (
            self._binary_entropy(p_micro_det[:, 0:1])
            + self._binary_entropy(p_micro_det[:, 1:2])
            + self._binary_entropy(p_micro_det[:, 2:3])
            + self._binary_entropy(p_micro_det[:, 3:4])
        )
        u_ctx_1x = self.unc_ctx_1x(torch.cat([f1x.detach(), hf_1x.detach(), x, lcn_1x], dim=1))
        u_ctx_2x = F.interpolate(u_ctx_1x, scale_factor=2.0, mode="bilinear", align_corners=False)
        unc_raw = self.unc_head_2x(torch.cat([u_ctx_2x, p_micro_det, p_shg_det, pred_entropy], dim=1))

        log_scale = torch.clamp(unc_raw[:, 0:1], -6.5, -0.5)
        err_prob_logits = unc_raw[:, 1:2]
        sigma_het = torch.exp(log_scale)
        # Calibrated error probability using post-hoc val-fitted temperature & bias
        temp = self.calib_temp.clamp(min=0.2, max=5.0)
        uncertainty = torch.sigmoid((err_prob_logits + self.calib_bias) / temp)

        return {
            "clean_rgb_2x": clean_rgb_2x,
            "micro_pore_logits": micro_pore_logits,
            "faint_rim_logits": faint_rim_logits,
            "thin_filament_logits": thin_filament_logits,
            "true_obj_boundary_logits": true_obj_boundary_logits,
            "shading_grad_mask_logits": shading_grad_mask_logits,
            "log_scale": log_scale,
            "err_prob_logits": err_prob_logits,
            "sigma_het": sigma_het,
            "pred_entropy": pred_entropy,
            "uncertainty": uncertainty,
        }

    def enable_mc_dropout(self) -> None:
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()


if __name__ == "__main__":
    m = MicroStructureNet(base=32, c_hf=32, c_2x_micro=24, c_2x_rest=20)
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        x = torch.rand(1, 3, 192, 192)
        out = m(x)
    print(f"MicroStructureNet: {n_params / 1e6:.3f}M params (~{n_params * 4 / 1e6:.2f} MB fp32)")
    for k, v in out.items():
        print(f"  {k:28s} shape={tuple(v.shape)} min={float(v.min()):.3f} max={float(v.max()):.3f}")
