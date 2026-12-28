#!/usr/bin/env python3
"""V52GeneralFrontendNet: Unified Physics-Intrinsic + Zero-Stride LCN Microstructure Network.

Warm-starts 100% strictly from proven `ShadingIntrinsicNetV2(base=32)` (`2.15M` params,
read-only `Neural_Redraw_Lab/03_shading/checkpoints/shading_v5_best.pt`) and adds a lean
zero-stride Local Contrast Normalization (LCN) High-Frequency Microstructure & Contact-Valley
residual branch (`~0.28M` params) with checkerboard-free bilinear+conv 2x decoding.

Total parameters: ~2.43M (~9.7 MB fp32 state_dict <= 12 MB budget!).
Zero external 156 MB SAM2 dependency; runs natively on Apple Silicon MPS.

Outputs ALL 13 canonical `shared_interface.py` (`INTERFACE_SPEC.md`) frontend signals
in ONE forward pass (plus auxiliary specialist maps):
  - Core restoration & structure (2x):
      `clean_rgb_2x`, `true_obj_boundary_logits`, `internal_mat_boundary_logits`,
      `thin_stroke_logits`, `shading_grad_logits` (`shading_grad_mask`)
  - Physics-grounded intrinsic shading (2x, RGB ≈ A*S + Spec):
      `albedo_2x`, `shading_2x`, `normal_2x` (||n||=1), `depth_2x`,
      `highlight_logits` (`highlight_mask`), `spec_residual_2x`,
      `shadow_logits` (`shadow_mask`), `alpha_logits` (`alpha_mask`),
      `material_logits` (7 classes, incl. cavity_ao=6), `diffuse_rgb_2x`, `recon_rgb_2x`
  - V52 Hard-Counterexample Specialists & Uncertainty (2x):
      `faint_rim_logits`, `micro_pore_logits`, `contact_valley_logits`,
      `uncertainty_logits`, `uncertainty` (calibrated [0, 1])
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_NAME = "V52GeneralFrontendNet_v1"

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
    dx = F.pad(t[:, :, :, 1:] - t[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(t[:, :, 1:, :] - t[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
    return torch.sqrt((dx * dx + dy * dy).mean(dim=1, keepdim=True) + 1e-6)


def compute_multiscale_lcn_features(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable zero-parameter local contrast & high-pass feature extractor at 1x.

    Returns:
      - feats_1x: (B, 13, H, W) = [x(3), hp3*4(3), hp7*3(3), lcn(3), grad_mag*2(1)]
      - lcn:      (B, 3, H, W) in [-1, 1]; amplifies dRGB 5..12 rims ~15-20x while ~0 on flat/smooth!
    """
    mu3 = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
    mu7 = F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode="reflect"), kernel_size=7, stride=1)
    mu9 = F.avg_pool2d(F.pad(x, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1)

    hp3 = x - mu3
    hp7 = x - mu7
    diff9 = x - mu9
    var9 = F.avg_pool2d(F.pad(diff9 * diff9, (4, 4, 4, 4), mode="reflect"), kernel_size=9, stride=1).clamp(min=0.0)
    std9 = torch.sqrt(var9 + 1e-5)
    lcn = (diff9 / (std9 + 0.015)).clamp(-4.0, 4.0) * 0.25

    xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
    gx = 0.5 * (xp[:, :, 1:-1, 2:] - xp[:, :, 1:-1, :-2])
    gy = 0.5 * (xp[:, :, 2:, 1:-1] - xp[:, :, :-2, 1:-1])
    grad_mag = torch.sqrt((gx * gx + gy * gy).mean(dim=1, keepdim=True) + 1e-6)

    feats = torch.cat([x, hp3 * 4.0, hp7 * 3.0, lcn, grad_mag * 2.0], dim=1)
    return feats, lcn


class ShadingBackboneV2(nn.Module):
    """Exact state-dict-compatible ShadingIntrinsicNetV2(base=32) backbone with exposed 1x FPN feature."""

    def __init__(self, base: int = 32, num_materials: int = 7) -> None:
        super().__init__()
        self.base = int(base)
        self.num_materials = int(num_materials)
        c1, c2, c3, c4 = base, base * 2, base * 3, base * 4
        c2x = max(18, base // 2 + 4)

        self.intro = nn.Sequential(nn.Conv2d(3, c1, kernel_size=3, padding=1), nn.SiLU(inplace=True))
        self.enc1 = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.down1 = nn.Sequential(nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))

        self.enc2 = nn.Sequential(ResBlock(c2), ResBlock(c2))
        self.down2 = nn.Sequential(nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))

        self.enc3 = nn.Sequential(ResBlock(c3), ResBlock(c3))
        self.down3 = nn.Sequential(nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1), nn.SiLU(inplace=True))

        self.mid = nn.Sequential(
            ResBlock(c4, dilation=1, use_se=True),
            ResBlock(c4, dilation=2, use_se=True),
            ResBlock(c4, dilation=4, use_se=True),
            GlobalLightingContext(c4),
        )

        self.up3 = nn.Sequential(nn.Conv2d(c4, c3 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec3 = nn.Sequential(nn.Conv2d(c3 * 2, c3, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c3))

        self.up2 = nn.Sequential(nn.Conv2d(c3, c2 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec2 = nn.Sequential(nn.Conv2d(c2 * 2, c2, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c2))

        self.up1 = nn.Sequential(nn.Conv2d(c2, c1 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.dec1 = nn.Sequential(nn.Conv2d(c1 * 2, c1, kernel_size=1), nn.SiLU(inplace=True), ResBlock(c1))

        fpn_c = max(16, c1 // 2)
        self.fpn3 = nn.Conv2d(c3, fpn_c, kernel_size=1)
        self.fpn2 = nn.Conv2d(c2, fpn_c, kernel_size=1)
        self.fuse_1x = nn.Sequential(nn.Conv2d(c1 + fpn_c * 2, c1, kernel_size=3, padding=1), nn.SiLU(inplace=True))

        self.intr_1x = nn.Sequential(ResBlock(c1, use_se=True), ResBlock(c1, use_se=True))
        self.up2x_intr = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))
        self.intr_2x = nn.Sequential(
            nn.Conv2d(c2x + 3, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )

        self.struct_1x = nn.Sequential(ResBlock(c1), ResBlock(c1))
        self.up2x_struct = nn.Sequential(nn.Conv2d(c1, c2x * 4, kernel_size=1), nn.PixelShuffle(2))

        self._intr_splits = [3, 1, 3, 1, 1, 3, 1, 1, 1, self.num_materials]
        self.head_intr_fused = nn.Conv2d(c2x, sum(self._intr_splits), kernel_size=3, padding=1)

        self.rgb_2x = nn.Sequential(
            nn.Conv2d(c2x + 15, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )
        self.struct_2x = nn.Sequential(
            nn.Conv2d(c2x + 20, c2x, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2x, 3, kernel_size=3, padding=1),
        )

    def forward_with_features(self, x: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        h1, w1 = x.shape[2], x.shape[3]
        x2_base = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

        f1 = self.enc1(self.intro(x))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))
        fm = self.mid(self.down3(f3))

        d3 = self.dec3(torch.cat([self.up3(fm), f3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))

        p3 = F.interpolate(self.fpn3(d3), size=(h1, w1), mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.fpn2(d2), size=(h1, w1), mode="bilinear", align_corners=False)
        f1_fused = self.fuse_1x(torch.cat([d1, p2, p3], dim=1))

        h_intr_2x = self.intr_2x(torch.cat([self.up2x_intr(self.intr_1x(f1_fused)), x2_base], dim=1))
        u_struct_2x = self.up2x_struct(self.struct_1x(f1_fused))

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

        spec_color = 0.90 * torch.sigmoid(spec_raw)
        spec_residual_2x = highlight_mask * spec_color
        diffuse_rgb_2x = torch.clamp(albedo_2x * shading_2x, 0.0, 1.0)
        recon_rgb_2x = torch.clamp(albedo_2x * shading_2x + spec_residual_2x, 0.0, 1.0)

        rgb_in = torch.cat(
            [h_intr_2x, x2_base, albedo_2x, shading_2x, spec_residual_2x, recon_rgb_2x, highlight_mask, shadow_mask],
            dim=1,
        )
        clean_rgb_2x = torch.clamp(x2_base + self.rgb_2x(rgb_in), 0.0, 1.0)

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
                alb_d, _spatial_grad_mag(alb_d),
                sh_d, _spatial_grad_mag(sh_d),
                nrm_d, _spatial_grad_mag(nrm_d),
                dep_d, _spatial_grad_mag(dep_d),
                hl_d, shd_d, shg_d, alp_d, _spatial_grad_mag(alp_d),
            ],
            dim=1,
        )
        struct_raw = self.struct_2x(struct_in)
        obj_bnd_logits, int_bnd_logits, thin_logits = torch.split(struct_raw, [1, 1, 1], dim=1)

        out = {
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
        return out, f1_fused, x2_base


class V52GeneralFrontendNet(nn.Module):
    """Unified V52 Generalization Frontend: ShadingIntrinsicNetV2 + Zero-Stride LCN HF Branch."""

    ARCH_NAME = ARCH_NAME

    def __init__(
        self,
        base_ch: int = 32,
        c_hf: int = 40,
        c2x_hf: int = 32,
        num_materials: int = 7,
    ) -> None:
        super().__init__()
        self.base_ch = int(base_ch)
        self.c_hf = int(c_hf)
        self.c2x_hf = int(c2x_hf)
        self.num_materials = int(num_materials)

        # 1. Pretrained 4-scale physics-intrinsic backbone
        self.shading_net = ShadingBackboneV2(base=self.base_ch, num_materials=self.num_materials)

        # 2. Zero-stride 1x High-Frequency LCN Branch (amplifies dRGB 5..12 rims, micro-dots, clefts, contact valleys!)
        self.hf_stem = nn.Sequential(
            nn.Conv2d(13, c_hf, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c_hf, dilation=1, use_se=False),
            ResBlock(c_hf, dilation=1, use_se=True),
            ResBlock(c_hf, dilation=2, use_se=True),
        )
        # Context FiLM modulation from 4-scale FPN (separates smooth 3D domes from faint rims/pores!)
        self.ctx_film = nn.Conv2d(base_ch, c_hf * 2, kernel_size=1)
        nn.init.zeros_(self.ctx_film.weight)
        nn.init.zeros_(self.ctx_film.bias)

        # Checkerboard-free bilinear 2x upsampling + 2x residual refinement
        # Input at 2x: hf_mod_2x(c_hf) + f1_fused_2x(base_ch) + x2_base(3) + hp2x(3) + base_probs(4)
        self.hf_fuse_2x = nn.Sequential(
            nn.Conv2d(c_hf + base_ch + 10, c2x_hf, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(c2x_hf, dilation=1, use_se=True),
            ResBlock(c2x_hf, dilation=1, use_se=False),
        )

        # Zero-init residual adapters (identity at step 0 -> lossless warm-start from shading_v5_best.pt!)
        self.delta_rgb = nn.Conv2d(c2x_hf, 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.delta_rgb.weight)
        nn.init.zeros_(self.delta_rgb.bias)

        # Residual logits for [true_obj, internal_mat, thin_stroke, shading_grad]
        self.delta_struct = nn.Conv2d(c2x_hf, 4, kernel_size=3, padding=1)
        nn.init.zeros_(self.delta_struct.weight)
        nn.init.zeros_(self.delta_struct.bias)

        # V52 Specialist heads: [faint_rim, micro_pore, contact_valley]
        self.head_specialists = nn.Conv2d(c2x_hf, 3, kernel_size=3, padding=1)
        nn.init.constant_(self.head_specialists.bias, -2.6)

        # Calibrated uncertainty head (strictly detached features -> zero interference with primary heads!)
        # Input: hf_2x(c2x_hf) + 7 detached probs + 1 boundary entropy = c2x_hf + 8
        self.head_uncertainty = nn.Sequential(
            nn.Conv2d(c2x_hf + 8, 16, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.constant_(self.head_uncertainty[-1].bias, -2.2)

        # Post-hoc temperature scaling buffers for calibrated uncertainty
        self.register_buffer("calib_temp", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("calib_bias", torch.tensor(0.0, dtype=torch.float32))

    def load_shading_v5_warmstart(self, ckpt_path: Path | str) -> dict[str, Any]:
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        self.shading_net.load_state_dict(sd, strict=True)
        return {
            "warmstart_ckpt": str(ckpt_path),
            "warmstart_epoch": ckpt.get("epoch"),
            "warmstart_arch": ckpt.get("arch"),
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "arch": self.ARCH_NAME,
            "base_ch": self.base_ch,
            "c_hf": self.c_hf,
            "c2x_hf": self.c2x_hf,
            "num_materials": self.num_materials,
            "material_names": list(MATERIAL_NAMES),
        }

    @staticmethod
    def _binary_entropy(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        pc = p.clamp(eps, 1.0 - eps)
        return -(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc)) / math.log(2.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        base_out, f1_fused, x2_base = self.shading_net.forward_with_features(x)

        # Zero-stride LCN high-frequency features at 1x
        feats_1x, _lcn = compute_multiscale_lcn_features(x)
        hf_1x = self.hf_stem(feats_1x)

        # Context FiLM modulation (detached/weak gradient into backbone preserves intrinsic stability)
        gamma, beta = self.ctx_film(f1_fused).chunk(2, dim=1)
        hf_mod = hf_1x * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        # Checkerboard-free bilinear 2x upsampling + 2x high-pass cue
        mu2_3 = F.avg_pool2d(F.pad(x2_base, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hp2x = (x2_base - mu2_3) * 4.0

        hf_up = F.interpolate(hf_mod, scale_factor=2.0, mode="bilinear", align_corners=False)
        ctx_up = F.interpolate(f1_fused.detach(), scale_factor=2.0, mode="bilinear", align_corners=False)
        base_probs = torch.cat(
            [
                torch.sigmoid(base_out["true_obj_boundary_logits"].detach()),
                torch.sigmoid(base_out["internal_mat_boundary_logits"].detach()),
                torch.sigmoid(base_out["thin_stroke_logits"].detach()),
                base_out["shading_grad_mask"].detach(),
            ],
            dim=1,
        )
        hf_2x = self.hf_fuse_2x(torch.cat([hf_up, ctx_up, x2_base, hp2x, base_probs], dim=1))

        # Residual upgrades (exact identity at init!)
        rgb_res = 0.5 * torch.tanh(self.delta_rgb(hf_2x))
        clean_rgb_2x = torch.clamp(base_out["clean_rgb_2x"] + rgb_res, 0.0, 1.0)

        d_obj, d_int, d_thin, d_shg = torch.split(self.delta_struct(hf_2x), [1, 1, 1, 1], dim=1)
        obj_logits = base_out["true_obj_boundary_logits"] + d_obj
        int_logits = base_out["internal_mat_boundary_logits"] + d_int
        thin_logits = base_out["thin_stroke_logits"] + d_thin
        shg_logits = base_out["shading_grad_logits"] + d_shg
        shg_mask = torch.sigmoid(shg_logits)

        # V52 specialist heads
        frim_logits, pore_logits, valley_logits = torch.split(self.head_specialists(hf_2x), [1, 1, 1], dim=1)

        # Calibrated uncertainty (fully detached from main heads)
        p_obj_d = torch.sigmoid(obj_logits.detach())
        p_int_d = torch.sigmoid(int_logits.detach())
        p_thin_d = torch.sigmoid(thin_logits.detach())
        p_shg_d = shg_mask.detach()
        p_frim_d = torch.sigmoid(frim_logits.detach())
        p_pore_d = torch.sigmoid(pore_logits.detach())
        p_val_d = torch.sigmoid(valley_logits.detach())
        ent_d = self._binary_entropy(p_obj_d)

        unc_in = torch.cat(
            [hf_2x.detach(), p_obj_d, p_int_d, p_thin_d, p_shg_d, p_frim_d, p_pore_d, p_val_d, ent_d],
            dim=1,
        )
        unc_logits = self.head_uncertainty(unc_in)
        uncertainty = torch.sigmoid(unc_logits * self.calib_temp + self.calib_bias)

        out = dict(base_out)
        out.update(
            {
                "clean_rgb_2x": clean_rgb_2x,
                "true_obj_boundary_logits": obj_logits,
                "internal_mat_boundary_logits": int_logits,
                "thin_stroke_logits": thin_logits,
                "shading_grad_logits": shg_logits,
                "shading_grad_mask": shg_mask,
                "faint_rim_logits": frim_logits,
                "micro_pore_logits": pore_logits,
                "contact_valley_logits": valley_logits,
                "uncertainty_logits": unc_logits,
                "uncertainty": uncertainty,
            }
        )
        return out


def build_v52_model(cfg: dict[str, Any] | None = None) -> V52GeneralFrontendNet:
    cfg = cfg or {}
    return V52GeneralFrontendNet(
        base_ch=int(cfg.get("base_ch", 32)),
        c_hf=int(cfg.get("c_hf", 40)),
        c2x_hf=int(cfg.get("c2x_hf", 32)),
        num_materials=int(cfg.get("num_materials", 7)),
    )


if __name__ == "__main__":
    import time

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m = V52GeneralFrontendNet(base_ch=32, c_hf=32, c2x_hf=24)
    ws = Path("SciVector_Labs/Neural_Redraw_Lab/03_shading/checkpoints/shading_v5_best.pt")
    if ws.exists():
        info = m.load_shading_v5_warmstart(ws)
        print("Warm-start strict=True OK:", info)
    n_tot = sum(p.numel() for p in m.parameters())
    n_base = sum(p.numel() for p in m.shading_net.parameters())
    n_new = n_tot - n_base
    fp32_mb = n_tot * 4.0 / (1024 * 1024)
    print(f"Params: total={n_tot:,} (base={n_base:,}, hf_new={n_new:,}) | fp32_state_dict={fp32_mb:.2f} MB (<=12 MB)")
    assert fp32_mb <= 11.5, f"Too large: {fp32_mb:.2f} MB"

    m = m.to(dev)
    for crop1 in (128, 192):
        x = torch.rand(4, 3, crop1, crop1, device=dev)
        out = m(x)
        loss = sum(v.mean() for v in out.values())
        loss.backward()
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            out = m(x)
            loss = sum(v.mean() for v in out.values())
            loss.backward()
        if dev.type == "mps":
            torch.mps.synchronize()
        dt = (time.perf_counter() - t0) / 3.0
        mem_mb = torch.mps.current_allocated_memory() / (1024 * 1024) if dev.type == "mps" else 0.0
        print(f"B=4, crop_1x={crop1} (-> {crop1*2}x{crop1*2} 2x): {dt*1000:.1f} ms/batch | MPS alloc={mem_mb:.1f} MB")
        del x, out, loss
        if dev.type == "mps":
            torch.mps.empty_cache()
