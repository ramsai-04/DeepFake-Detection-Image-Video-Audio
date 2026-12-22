"""Image V2 (`HybridForensicV2`): 3-Clue Calibrated DeepFake & Synthetic Image Detector.

Designed specifically from our V1 OOD + Compression Stress findings and 18 reference papers:
1. Clue 1 — Semantic & Geometric Spine (`DINOv2 ViT-L/14-Reg` + Scheduled `Effort SVD`):
   Uses `rank=2` on early blocks (`0..11`) and `rank=4` on deep blocks (`12..23`) so multiple
   forgery families fit cleanly without forgetting general real-world appearance (`~0.59M` weights).
2. Clue 2 — Native-Resolution (`448x448`) Noise + Spectral Wave Stem (`TruFor` + `SPAI` ideas):
   Extracts 30 forensic `SRM` high-pass camera-noise maps plus `2D FFT` mid/high radial frequency
   bands and radial log-energy stats BEFORE shrinking to `336x336`, running in `float32` so
   Turing/T4 `fp16` never breaks non-power-of-two `448x448` `cuFFT`.
3. Clue 3 — Confidence-Weighted Pooling + Domain Tag Router + Temperature Calibration:
   Predicts spatial `(Anomaly Map a, Trust/Confidence Map c)` and pools summary statistics via
   normalized trust weights (`TruFor` Eqs. 4-5) alongside a 3-class `Domain Head` (`0=Real`,
   `1=Face/Local Edit`, `2=Full Synthetic AI`) and learnable post-hoc `log_temperature`.
   Zero `BatchNorm` layers (100% deterministic across single-GPU and Dual-T4 DDP microbatches).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # Allow CPU unit tests and helpers before timm install
    timm = None  # type: ignore[assignment]

from image_deepfake_model import (
    CLASS_NAMES,
    EffortFusedQKV,
    EffortSVDLinear,
    FAKE_INDEX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
    _gradcam_from_activation_and_grad,
    configure_local_safety,
    overlay_heatmap_on_pil,
)

DOMAIN_NAMES: Tuple[str, ...] = ("REAL", "LOCAL_FACE_EDIT", "FULL_SYNTHETIC")
DOMAIN_REAL = 0
DOMAIN_FACE_EDIT = 1
DOMAIN_FULL_SYNTH = 2


def pil_to_unit_tensor(image: Image.Image, target_size: int = 448) -> torch.Tensor:
    """Convert PIL RGB image to `(3, target_size, target_size)` float tensor in `[0.0, 1.0]`."""
    rgb = image.convert("RGB")
    resized = (
        rgb
        if rgb.size == (target_size, target_size)
        else rgb.resize((target_size, target_size), Image.Resampling.BICUBIC)
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).clamp(0.0, 1.0)


def apply_scheduled_effort_to_dinov2(
    backbone: nn.Module,
    early_rank: int = 2,
    late_rank: int = 4,
    split_block: int = 12,
) -> int:
    """Freeze all base DINOv2 weights and install `Effort` SVD layers with block-depth ranks."""
    for param in backbone.parameters():
        param.requires_grad = False

    replaced = 0
    for idx, block in enumerate(backbone.blocks):
        rank = int(early_rank if idx < split_block else late_rank)
        attn = block.attn
        if hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear):
            attn.qkv = EffortFusedQKV(attn.qkv, residual_rank=rank)
            replaced += 3
        if hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
            attn.proj = EffortSVDLinear(attn.proj, residual_rank=rank)
            replaced += 1
    return replaced


def _build_srm_5x5_bank() -> torch.Tensor:
    """Build 30 classic 5x5 SRM pixel-residual kernels (`(30, 1, 5, 5)`) for noise & grid cues.

    Uses zero-sum neighbor predictors (first, second, third order, 3x3 edge/square, 5x5 square)
    rotated across directions so smooth scene color cancels out and invisible sensor/JPEG traces remain.
    """
    kernels: List[np.ndarray] = []

    def _pad5(k: np.ndarray) -> np.ndarray:
        kh, kw = k.shape
        out = np.zeros((5, 5), dtype=np.float32)
        y0 = (5 - kh) // 2
        x0 = (5 - kw) // 2
        out[y0 : y0 + kh, x0 : x0 + kw] = k
        return out

    # 8 radial 1st-order high-pass filters (`[-1, +1]`)
    for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)):
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -1.0
        k[2 + dy, 2 + dx] = 1.0
        kernels.append(k)

    # 4 symmetric 2nd-order filters (`[1, -2, 1]` horizontal, vertical, and diagonals)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -2.0
        k[2 + dy, 2 + dx] = 1.0
        k[2 - dy, 2 - dx] = 1.0
        kernels.append(k / 2.0)

    # 8 directional 3rd-order predictors (`[-1, +3, -3, +1]` along cardinal & diagonal axes)
    coeffs_3rd = (-1.0 / 3.0, 1.0, -1.0, 1.0 / 3.0)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)):
        k = np.zeros((5, 5), dtype=np.float32)
        # Step offsets [-1, 0, +1, +2] centered around (2, 2)
        for step, coeff in zip((-1, 0, 1, 2), coeffs_3rd):
            k[2 + step * dy, 2 + step * dx] = coeff
        kernels.append(k)

    # 4 directional 3x3 edge predictors
    edge_3x3 = (
        np.array([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32) / 4.0
    )
    for rot in range(4):
        kernels.append(_pad5(np.rot90(edge_3x3, rot)))

    # 3x3 symmetric square predictor + 4 directional 5x5 edge + 5x5 square (total = 30)
    sq_3x3 = (
        np.array([[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]], dtype=np.float32) / 4.0
    )
    kernels.append(_pad5(sq_3x3))

    edge_5x5 = (
        np.array(
            [
                [-1.0, 2.0, -2.0, 2.0, -1.0],
                [2.0, -6.0, 8.0, -6.0, 2.0],
                [-2.0, 8.0, -12.0, 8.0, -2.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        / 12.0
    )
    for rot in range(4):
        kernels.append(np.rot90(edge_5x5, rot))

    sq_5x5 = (
        np.array(
            [
                [-1.0, 2.0, -2.0, 2.0, -1.0],
                [2.0, -6.0, 8.0, -6.0, 2.0],
                [-2.0, 8.0, -12.0, 8.0, -2.0],
                [2.0, -6.0, 8.0, -6.0, 2.0],
                [-1.0, 2.0, -2.0, 2.0, -1.0],
            ],
            dtype=np.float32,
        )
        / 12.0
    )
    kernels.append(sq_5x5)

    assert len(kernels) == 30
    return torch.from_numpy(np.stack(kernels, axis=0)).unsqueeze(1)  # (30, 1, 5, 5)


class _SEConvBlock(nn.Module):
    """Residual conv block with GroupNorm and Squeeze-and-Excitation (DDP batch-size invariant)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        hidden = max(8, out_ch // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, out_ch, kernel_size=1),
            nn.Sigmoid(),
        )
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = out * self.se(out)
        return self.act(out + self.skip(x))


class NativeForensicStem(nn.Module):
    """Extracts 448x448 SRM camera noise + 2D FFT band ripples before ViT patchification."""

    def __init__(
        self,
        native_size: int = 448,
        grid_size: int = 24,
        out_channels: int = 256,
        fft_r_low: float = 24.0,
        fft_r_mid: float = 72.0,
    ) -> None:
        super().__init__()
        self.native_size = int(native_size)
        self.grid_size = int(grid_size)
        self.out_channels = int(out_channels)

        self.register_buffer("srm_kernels", _build_srm_5x5_bank())  # (30, 1, 5, 5)
        self.register_buffer("rgb_to_luma", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

        # Precompute normalized circular frequency masks on native grid (float32)
        yy = torch.arange(native_size, dtype=torch.float32) - (native_size / 2.0)
        xx = torch.arange(native_size, dtype=torch.float32) - (native_size / 2.0)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        radius = torch.sqrt(gy.pow(2) + gx.pow(2))
        low_mask = (radius < fft_r_low).float().view(1, 1, native_size, native_size)
        mid_mask = ((radius >= fft_r_low) & (radius < fft_r_mid)).float().view(1, 1, native_size, native_size)
        high_mask = (radius >= fft_r_mid).float().view(1, 1, native_size, native_size)
        self.register_buffer("low_mask", low_mask)
        self.register_buffer("mid_mask", mid_mask)
        self.register_buffer("high_mask", high_mask)

        # Input channels: 30 SRM (luma) + 3 FFT mid + 3 FFT high + 3 centered RGB = 39 ch
        self.stem = nn.Sequential(
            _SEConvBlock(39, 48, stride=2),          # 448 -> 224
            _SEConvBlock(48, 96, stride=2),          # 224 -> 112
            _SEConvBlock(96, 160, stride=2),         # 112 -> 56
            _SEConvBlock(160, out_channels, stride=2),  # 56 -> 28
            _SEConvBlock(out_channels, out_channels, stride=1),
        )
        self.spectral_stats_dim = 6  # mean + std of log1p(|FFT|) across low, mid, high rings

    def _masked_band_stats(self, log_mag: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and std of log FFT magnitude inside a frequency ring."""
        b = log_mag.shape[0]
        # Average across RGB first -> (B, 1, H, W)
        mag_gray = log_mag.mean(dim=1, keepdim=True)
        mask_sum = mask.sum().clamp(min=1.0)
        vals = mag_gray * mask
        mean = vals.sum(dim=(2, 3)) / mask_sum
        diff_sq = ((mag_gray - mean.view(b, 1, 1, 1)) * mask).pow(2)
        std = torch.sqrt(diff_sq.sum(dim=(2, 3)) / mask_sum + 1e-6)
        return mean.squeeze(1), std.squeeze(1)

    def forward(self, unit_rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(forensic_grid (B, 256, 24, 24), spectral_stats (B, 6))`."""
        # Non-power-of-two 448x448 cuFFT requires float32 on Turing/T4 CUDA under AMP
        with torch.amp.autocast(device_type=unit_rgb.device.type, enabled=False):
            x_f32 = unit_rgb.float()
            luma = (x_f32 * self.rgb_to_luma.float()).sum(dim=1, keepdim=True)
            srm_raw = F.conv2d(luma, self.srm_kernels.float(), padding=2)
            srm_feats = torch.clamp(srm_raw, min=-3.0, max=3.0)

            fft_c = torch.fft.fftshift(torch.fft.fft2(x_f32, norm="ortho"), dim=(-2, -1))
            mid_spatial = torch.fft.ifft2(
                torch.fft.ifftshift(fft_c * self.mid_mask.float(), dim=(-2, -1)), norm="ortho"
            ).real
            high_spatial = torch.fft.ifft2(
                torch.fft.ifftshift(fft_c * self.high_mask.float(), dim=(-2, -1)), norm="ortho"
            ).real

            # Safe magnitude avoids d/dx sqrt(0)=NaN when an empty/flat view appears in mixed batches
            mag = torch.sqrt(fft_c.real.pow(2) + fft_c.imag.pow(2) + 1e-8)
            log_mag = torch.log1p(mag)
            low_m, low_s = self._masked_band_stats(log_mag, self.low_mask.float())
            mid_m, mid_s = self._masked_band_stats(log_mag, self.mid_mask.float())
            high_m, high_s = self._masked_band_stats(log_mag, self.high_mask.float())
            spec_stats = torch.stack([low_m, low_s, mid_m, mid_s, high_m, high_s], dim=1)

            centered_rgb = (x_f32 - 0.5) * 2.0
            fused_in = torch.cat(
                [
                    srm_feats,
                    torch.clamp(mid_spatial * 4.0, -3.0, 3.0),
                    torch.clamp(high_spatial * 4.0, -3.0, 3.0),
                    centered_rgb,
                ],
                dim=1,
            )

        feat_28 = self.stem(fused_in.to(dtype=unit_rgb.dtype))
        feat_grid = F.adaptive_avg_pool2d(feat_28, (self.grid_size, self.grid_size))
        return feat_grid, spec_stats.to(dtype=unit_rgb.dtype)


class ConfidenceSpatialHead(nn.Module):
    """Fuses DINOv2 + Native Forensic features into `(Anomaly Map, Confidence Map, Pooled Vector)`."""

    def __init__(
        self,
        dino_dim: int = 1024,
        forensic_dim: int = 256,
        out_dim: int = 256,
        enable_spectral_noise: bool = True,
        enable_conf_pooling: bool = True,
    ) -> None:
        super().__init__()
        self.enable_spectral_noise = bool(enable_spectral_noise)
        self.enable_conf_pooling = bool(enable_conf_pooling)

        self.final_proj = nn.Sequential(
            nn.Conv2d(dino_dim, 192, kernel_size=1, bias=False),
            nn.GroupNorm(16, 192),
            nn.GELU(),
        )
        self.mid_proj = nn.Sequential(
            nn.Conv2d(dino_dim, 128, kernel_size=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
        )
        fuse_in = 192 + 128 + (forensic_dim if self.enable_spectral_noise else 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, out_dim),
            nn.GELU(),
        )
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(out_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
        )
        self.conf_head = nn.Sequential(
            nn.Conv2d(out_dim, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1, bias=True),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(out_dim + 8, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    @staticmethod
    def confidence_weighted_stats(anom: torch.Tensor, conf: torch.Tensor, tau: float = 4.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute TruFor Eqs. 4-5 `(8D stats, normalized weights (B, 1, H, W))` cleanly in fp32."""
        b = anom.shape[0]
        a_flat = anom.float().view(b, -1)
        c_flat = conf.float().view(b, -1).clamp(min=1e-4)
        c_norm = c_flat / c_flat.sum(dim=1, keepdim=True).clamp(min=1e-6)

        a_avg = (c_norm * a_flat).sum(dim=1)
        a_msq = (c_norm * a_flat.pow(2)).sum(dim=1)
        a_max = (torch.log((c_norm * torch.exp(tau * a_flat)).sum(dim=1).clamp(min=1e-6))) / tau
        a_min = (-torch.log((c_norm * torch.exp(-tau * a_flat)).sum(dim=1).clamp(min=1e-6))) / tau

        c_mean = c_flat.mean(dim=1)
        c_msq = c_flat.pow(2).mean(dim=1)
        c_lse_max = torch.log(torch.exp(tau * c_flat).mean(dim=1).clamp(min=1e-6)) / tau
        c_lse_min = -torch.log(torch.exp(-tau * c_flat).mean(dim=1).clamp(min=1e-6)) / tau

        stats8 = torch.stack([a_avg, a_msq, a_max, a_min, c_mean, c_msq, c_lse_max, c_lse_min], dim=1)
        return stats8, c_norm.view_as(anom)

    def forward(
        self,
        mid_map: torch.Tensor,
        final_map: torch.Tensor,
        forensic_map: Optional[torch.Tensor],
        retain_grid_grad: bool = False,
    ) -> Dict[str, torch.Tensor]:
        pieces = [self.final_proj(final_map), self.mid_proj(mid_map)]
        if self.enable_spectral_noise and forensic_map is not None:
            pieces.append(forensic_map)
        fused = self.fuse(torch.cat(pieces, dim=1))
        if retain_grid_grad and fused.requires_grad:
            fused.retain_grad()

        anom_logits = self.anomaly_head(fused)
        anom_map = torch.sigmoid(anom_logits.float()).to(dtype=fused.dtype)
        if self.enable_conf_pooling:
            conf_map = torch.sigmoid(self.conf_head(fused).float()).to(dtype=fused.dtype)
        else:
            # Uniform trust fallback (Checkpoint 1 clean ablation check!)
            conf_map = torch.ones_like(anom_map)

        stats8, c_norm = self.confidence_weighted_stats(anom_map, conf_map)
        pooled_feat = (fused * c_norm.to(dtype=fused.dtype)).sum(dim=(2, 3))
        vec = self.out_proj(torch.cat([pooled_feat, stats8.to(dtype=fused.dtype)], dim=1))

        return {
            "fused_grid": fused,
            "anomaly_logits": anom_logits,
            "anomaly_map": anom_map,
            "confidence_map": conf_map,
            "stats8": stats8.to(dtype=fused.dtype),
            "view_vec": vec,
        }


class HybridForensicV2(nn.Module):
    """3-Clue Calibrated Detector: `DINOv2 + Scheduled Effort` + `448x448 SRM/FFT` + `Confidence Pooling`."""

    def __init__(
        self,
        backbone_name: str = "vit_large_patch14_reg4_dinov2.lvd142m",
        pretrained_backbone: bool = True,
        dino_img_size: int = 336,
        native_img_size: int = 448,
        early_effort_rank: int = 2,
        late_effort_rank: int = 4,
        effort_split_block: int = 12,
        texture_block_index: int = 11,
        enable_spectral_noise: bool = True,
        enable_conf_pooling: bool = True,
        enable_domain_head: bool = True,
        use_grad_checkpointing: bool = False,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if timm is None:
            raise ImportError("timm is required for HybridForensicV2. Install with: pip install timm")

        self.backbone_name = backbone_name
        self.dino_img_size = int(dino_img_size)
        self.native_img_size = int(native_img_size)
        self.early_effort_rank = int(early_effort_rank)
        self.late_effort_rank = int(late_effort_rank)
        self.effort_split_block = int(effort_split_block)
        self.texture_block_index = int(texture_block_index)
        self.enable_spectral_noise = bool(enable_spectral_noise)
        self.enable_conf_pooling = bool(enable_conf_pooling)
        self.enable_domain_head = bool(enable_domain_head)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained_backbone,
            img_size=self.dino_img_size,
            num_classes=0,
        )
        self.embed_dim = int(self.backbone.num_features)
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 5))
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        self.grid_size = self.dino_img_size // self.patch_size

        self.effort_layer_count = apply_scheduled_effort_to_dinov2(
            self.backbone,
            early_rank=self.early_effort_rank,
            late_rank=self.late_effort_rank,
            split_block=self.effort_split_block,
        )
        if use_grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        self._mid_tokens_cache: Optional[torch.Tensor] = None
        self._capturing_mid: bool = False
        self.backbone.blocks[self.texture_block_index].register_forward_hook(self._save_mid_tokens)

        self.register_buffer(
            "imagenet_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imagenet_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

        # Clue 2: Shared Native-Resolution SRM + 2D FFT Forensic Stem (448x448 -> 24x24)
        self.forensic_stem: Optional[NativeForensicStem] = (
            NativeForensicStem(
                native_size=self.native_img_size,
                grid_size=self.grid_size,
                out_channels=256,
            )
            if self.enable_spectral_noise
            else None
        )

        # Clue 3: Confidence-Weighted Spatial Heads for Full Scene & Face ROI
        self.full_head = ConfidenceSpatialHead(
            dino_dim=self.embed_dim,
            forensic_dim=256,
            out_dim=256,
            enable_spectral_noise=self.enable_spectral_noise,
            enable_conf_pooling=self.enable_conf_pooling,
        )
        self.face_head = ConfidenceSpatialHead(
            dino_dim=self.embed_dim,
            forensic_dim=256,
            out_dim=256,
            enable_spectral_noise=self.enable_spectral_noise,
            enable_conf_pooling=self.enable_conf_pooling,
        )

        self.cls_proj = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        spec_dim = 12 if self.enable_spectral_noise else 0  # 6 full + 6 gated face
        # Combined vector: cls_full(256) + full_vec(256) + face_vec(256) + full_stats8(8) + face_stats8(8) + spec + has_face(1)
        fusion_in_dim = 256 + 256 + 256 + 8 + 8 + spec_dim + 1
        self.domain_head = (
            nn.Sequential(
                nn.Linear(fusion_in_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 3),
            )
            if self.enable_domain_head
            else None
        )
        cls_in_dim = fusion_in_dim + (3 if self.enable_domain_head else 0)
        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )
        # Learnable post-training calibration temperature T = exp(log_temperature)
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _save_mid_tokens(
        self, _module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        if self._capturing_mid:
            self._mid_tokens_cache = output

    def _tokens_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        patch_tokens = tokens[:, self.num_prefix_tokens :, :]
        b, n_patches, c = patch_tokens.shape
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches:
            raise ValueError(f"Expected square patch grid, got {n_patches} patches.")
        return patch_tokens.transpose(1, 2).reshape(b, c, side, side)

    def _to_dino_normalized(self, unit_rgb: torch.Tensor) -> torch.Tensor:
        if unit_rgb.shape[-2:] != (self.dino_img_size, self.dino_img_size):
            resized = F.interpolate(
                unit_rgb,
                size=(self.dino_img_size, self.dino_img_size),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)
        else:
            resized = unit_rgb
        mean = self.imagenet_mean.to(dtype=resized.dtype, device=resized.device)
        std = self.imagenet_std.to(dtype=resized.dtype, device=resized.device)
        return (resized - mean) / std

    def _extract_dino_maps(
        self, unit_images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normed = self._to_dino_normalized(unit_images)
        self._mid_tokens_cache = None
        self._capturing_mid = True
        try:
            final_tokens = self.backbone.forward_features(normed)
        finally:
            self._capturing_mid = False
        if self._mid_tokens_cache is None:
            raise RuntimeError("Forward hook failed to capture mid-layer DINOv2 tokens.")
        mid_map = self._tokens_to_grid(self._mid_tokens_cache)
        final_map = self._tokens_to_grid(final_tokens)
        cls_token = final_tokens[:, 0, :]
        self._mid_tokens_cache = None
        return mid_map, final_map, cls_token

    def forward_from_backbone_grids(
        self,
        full_mid: torch.Tensor,
        full_final: torch.Tensor,
        full_cls: torch.Tensor,
        full_forensic: Optional[torch.Tensor],
        full_spec: Optional[torch.Tensor],
        face_mid: Optional[torch.Tensor],
        face_final: Optional[torch.Tensor],
        face_forensic: Optional[torch.Tensor],
        face_spec: Optional[torch.Tensor],
        has_face: torch.Tensor,
        retain_grid_grad: bool = False,
    ) -> Dict[str, object]:
        """Run spatial heads, confidence pooling, domain router, and calibrated classifier."""
        full_out = self.full_head(
            full_mid, full_final, full_forensic, retain_grid_grad=retain_grid_grad
        )
        full_vec = full_out["view_vec"]
        full_stats8 = full_out["stats8"]
        gate = has_face.view(-1, 1).to(dtype=full_vec.dtype, device=full_vec.device)

        if face_mid is not None and face_final is not None:
            face_out = self.face_head(
                face_mid, face_final, face_forensic, retain_grid_grad=retain_grid_grad
            )
            gated_face_vec = face_out["view_vec"] * gate
            gated_face_stats8 = face_out["stats8"] * gate
            face_anom_logits: Optional[torch.Tensor] = face_out["anomaly_logits"]
            face_anom: Optional[torch.Tensor] = face_out["anomaly_map"]
            face_conf: Optional[torch.Tensor] = face_out["confidence_map"]
            face_fused_grid: Optional[torch.Tensor] = face_out["fused_grid"]
            gated_face_spec = (face_spec * gate) if (self.enable_spectral_noise and face_spec is not None) else None
        else:
            gated_face_vec = torch.zeros_like(full_vec)
            gated_face_stats8 = torch.zeros_like(full_stats8)
            if self.training:
                # Keep `face_head` parameters in the DDP autograd graph on non-face batches
                zero_touch = sum(p.float().sum() for p in self.face_head.parameters() if p.requires_grad)
                if isinstance(zero_touch, torch.Tensor):
                    gated_face_vec = gated_face_vec + (zero_touch * 0.0).to(dtype=full_vec.dtype)
            face_anom_logits = None
            face_anom = None
            face_conf = None
            face_fused_grid = None
            gated_face_spec = (
                torch.zeros_like(full_spec) if (self.enable_spectral_noise and full_spec is not None) else None
            )

        cls_feat = self.cls_proj(full_cls)
        parts = [cls_feat, full_vec, gated_face_vec, full_stats8, gated_face_stats8]
        if self.enable_spectral_noise and full_spec is not None and gated_face_spec is not None:
            parts.extend([full_spec, gated_face_spec])
        parts.append(gate)
        fusion_vec = torch.cat(parts, dim=1)

        if self.domain_head is not None:
            domain_logits = self.domain_head(fusion_vec)
            domain_probs = torch.softmax(domain_logits, dim=1)
            cls_input = torch.cat([fusion_vec, domain_probs], dim=1)
        else:
            domain_logits = None
            domain_probs = None
            cls_input = fusion_vec

        logits = self.classifier(cls_input)
        temp = torch.exp(self.log_temperature.float()).clamp(min=0.05, max=20.0).to(dtype=logits.dtype)
        calibrated_logits = logits / temp
        probs = torch.softmax(calibrated_logits, dim=1)

        return {
            "logits": logits,
            "calibrated_logits": calibrated_logits,
            "temperature": temp,
            "probs": probs,
            "fake_prob": probs[:, FAKE_INDEX],
            "real_prob": probs[:, REAL_INDEX],
            "domain_logits": domain_logits,
            "domain_probs": domain_probs,
            "full_anomaly_logits": full_out["anomaly_logits"],
            "full_anomaly_map": full_out["anomaly_map"],
            "full_confidence_map": full_out["confidence_map"],
            "full_fused_grid": full_out["fused_grid"],
            "face_anomaly_logits": face_anom_logits,
            "face_anomaly_map": face_anom,
            "face_confidence_map": face_conf,
            "face_fused_grid": face_fused_grid,
        }

    def forward(
        self,
        full_unit: torch.Tensor,
        face_unit: torch.Tensor,
        has_face: torch.Tensor,
        retain_grid_grad: bool = False,
    ) -> Dict[str, object]:
        """Forward pass expecting `(B, 3, 448, 448)` unit `[0, 1]` tensors for Full & Face ROI."""
        b = full_unit.shape[0]
        has_any_face = bool((has_face > 0.5).any().item())

        if has_any_face:
            combined = torch.cat([full_unit, face_unit], dim=0)
            mid_all, final_all, cls_all = self._extract_dino_maps(combined)
            full_mid, full_final, full_cls = mid_all[:b], final_all[:b], cls_all[:b]
            face_mid, face_final = mid_all[b:], final_all[b:]
            if self.forensic_stem is not None:
                for_all, spec_all = self.forensic_stem(combined)
                full_forensic, full_spec = for_all[:b], spec_all[:b]
                face_forensic, face_spec = for_all[b:], spec_all[b:]
            else:
                full_forensic = full_spec = face_forensic = face_spec = None
        else:
            full_mid, full_final, full_cls = self._extract_dino_maps(full_unit)
            face_mid = face_final = face_forensic = face_spec = None
            if self.forensic_stem is not None:
                full_forensic, full_spec = self.forensic_stem(full_unit)
            else:
                full_forensic = full_spec = None

        return self.forward_from_backbone_grids(
            full_mid=full_mid,
            full_final=full_final,
            full_cls=full_cls,
            full_forensic=full_forensic,
            full_spec=full_spec,
            face_mid=face_mid,
            face_final=face_final,
            face_forensic=face_forensic,
            face_spec=face_spec,
            has_face=has_face,
            retain_grid_grad=retain_grid_grad,
        )

    def compute_effort_regularization(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Average `(L_orth, L_ksv)` across every scheduled Effort SVD linear layer."""
        orth_terms: List[torch.Tensor] = []
        ksv_terms: List[torch.Tensor] = []
        for module in self.backbone.modules():
            if isinstance(module, EffortSVDLinear):
                lo, lk = module.compute_effort_losses()
                orth_terms.append(lo)
                ksv_terms.append(lk)
        if not orth_terms:
            zero = next(self.parameters()).new_zeros(())
            return zero, zero
        return torch.stack(orth_terms).mean(), torch.stack(ksv_terms).mean()


@dataclass
class V2ExplanationReport:
    """User-facing verdict + forensic clue breakdown + spatial anomaly/trust heatmaps."""

    label: str
    fake_probability: float
    real_probability: float
    confidence_score: float
    domain_tag: str
    domain_probabilities: Dict[str, float]
    temperature: float
    has_face: bool
    num_faces_checked: int
    selected_face_index: Optional[int]
    selected_face_box: Optional[Tuple[int, int, int, int]]
    full_gradcam: np.ndarray
    full_anomaly_map: np.ndarray
    full_confidence_map: np.ndarray
    face_gradcam: Optional[np.ndarray] = None
    face_anomaly_map: Optional[np.ndarray] = None
    face_confidence_map: Optional[np.ndarray] = None
    selected_face_image: Optional[Image.Image] = None
    face_scores: List[Dict[str, object]] = field(default_factory=list)


class ForensicV2Explainer:
    """Calibrated multi-face inference & spatial anomaly/Grad-CAM explainer for HybridForensicV2."""

    def __init__(
        self,
        model: HybridForensicV2,
        device: torch.device,
        face_extractor: Optional[PortraitSafeFaceExtractor] = None,
        fake_threshold: float = 0.50,
    ) -> None:
        self.model = model
        self.device = device
        self.face_extractor = face_extractor or PortraitSafeFaceExtractor(device=device)
        self.fake_threshold = float(fake_threshold)

    def _prepare_unit_views(
        self, rgb: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[object]]:
        sz = self.model.native_img_size
        full_u = pil_to_unit_tensor(rgb, target_size=sz)
        faces = self.face_extractor.extract_valid_faces(rgb)
        if not faces:
            empty = torch.zeros((1, 3, sz, sz), dtype=torch.float32)
            return full_u.unsqueeze(0), empty, torch.tensor([0.0], dtype=torch.float32), []
        n_f = len(faces)
        full_b = full_u.unsqueeze(0).repeat(n_f, 1, 1, 1)
        face_b = torch.stack([pil_to_unit_tensor(f.crop_image, target_size=sz) for f in faces])
        has_f = torch.ones((n_f,), dtype=torch.float32)
        return full_b, face_b, has_f, list(faces)

    def explain_image(self, image: Image.Image, target_class: Optional[int] = None) -> V2ExplanationReport:
        self.model.eval()
        rgb = image.convert("RGB")
        full_b, face_b, has_f, faces = self._prepare_unit_views(rgb)
        full_b = full_b.to(self.device)
        face_b = face_b.to(self.device)
        has_f = has_f.to(self.device)

        with torch.no_grad():
            full_mid, full_final, full_cls = self.model._extract_dino_maps(full_b[:1])
            if self.model.forensic_stem is not None:
                full_for, full_spec = self.model.forensic_stem(full_b[:1])
            else:
                full_for = full_spec = None

            if faces:
                face_mid_all, face_final_all, _ = self.model._extract_dino_maps(face_b)
                if self.model.forensic_stem is not None:
                    face_for_all, face_spec_all = self.model.forensic_stem(face_b)
                else:
                    face_for_all = face_spec_all = None

                n_f = len(faces)
                probe = self.model.forward_from_backbone_grids(
                    full_mid=full_mid.repeat(n_f, 1, 1, 1),
                    full_final=full_final.repeat(n_f, 1, 1, 1),
                    full_cls=full_cls.repeat(n_f, 1),
                    full_forensic=full_for.repeat(n_f, 1, 1, 1) if full_for is not None else None,
                    full_spec=full_spec.repeat(n_f, 1) if full_spec is not None else None,
                    face_mid=face_mid_all,
                    face_final=face_final_all,
                    face_forensic=face_for_all,
                    face_spec=face_spec_all,
                    has_face=has_f,
                )
                probe_fp = probe["fake_prob"].detach().cpu().tolist()  # type: ignore[union-attr]
                best_idx = int(torch.argmax(probe["fake_prob"]).item())  # type: ignore[arg-type]
                face_scores = [
                    {
                        "face_index": i,
                        "fake_probability": round(float(fp_val), 4),
                        "box": list(faces[i].box),  # type: ignore[attr-defined]
                    }
                    for i, fp_val in enumerate(probe_fp)
                ]
            else:
                best_idx = 0
                face_scores = []
                face_mid_all = face_final_all = face_for_all = face_spec_all = None

        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            f_mid = full_mid.detach().requires_grad_(True)
            f_final = full_final.detach().requires_grad_(True)
            f_for = full_for.detach().requires_grad_(True) if full_for is not None else None
            f_spec = full_spec.detach() if full_spec is not None else None

            if faces and face_mid_all is not None and face_final_all is not None:
                c_mid = face_mid_all[best_idx : best_idx + 1].detach().requires_grad_(True)
                c_final = face_final_all[best_idx : best_idx + 1].detach().requires_grad_(True)
                c_for = face_for_all[best_idx : best_idx + 1].detach().requires_grad_(True) if face_for_all is not None else None
                c_spec = face_spec_all[best_idx : best_idx + 1].detach() if face_spec_all is not None else None
                gate = has_f[best_idx : best_idx + 1]
            else:
                c_mid = c_final = c_for = c_spec = None
                gate = has_f[:1]

            out = self.model.forward_from_backbone_grids(
                full_mid=f_mid,
                full_final=f_final,
                full_cls=full_cls.detach(),
                full_forensic=f_for,
                full_spec=f_spec,
                face_mid=c_mid,
                face_final=c_final,
                face_forensic=c_for,
                face_spec=c_spec,
                has_face=gate,
                retain_grid_grad=True,
            )
            cal_logits = out["calibrated_logits"]
            probs = out["probs"]
            assert isinstance(cal_logits, torch.Tensor) and isinstance(probs, torch.Tensor)

            fake_prob = float(probs[0, FAKE_INDEX].item())
            real_prob = float(probs[0, REAL_INDEX].item())
            pred_idx = FAKE_INDEX if fake_prob >= self.fake_threshold else REAL_INDEX
            explain_idx = pred_idx if target_class is None else int(target_class)
            cal_logits[0, explain_idx].backward()

            full_grid = out["full_fused_grid"]
            assert isinstance(full_grid, torch.Tensor) and full_grid.grad is not None
            img_hw = (rgb.height, rgb.width)
            full_cam = _gradcam_from_activation_and_grad(full_grid, full_grid.grad, img_hw)

            f_anom = F.interpolate(out["full_anomaly_map"], size=img_hw, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()  # type: ignore[arg-type]
            f_conf = F.interpolate(out["full_confidence_map"], size=img_hw, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()  # type: ignore[arg-type]

            face_cam = face_anom = face_conf = None
            sel_crop: Optional[Image.Image] = None
            if faces and out["face_fused_grid"] is not None:
                sel_crop = faces[best_idx].crop_image  # type: ignore[attr-defined]
                assert sel_crop is not None
                f_hw = (sel_crop.height, sel_crop.width)
                c_grid = out["face_fused_grid"]
                assert isinstance(c_grid, torch.Tensor) and c_grid.grad is not None
                face_cam = _gradcam_from_activation_and_grad(c_grid, c_grid.grad, f_hw)
                face_anom = F.interpolate(out["face_anomaly_map"], size=f_hw, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()  # type: ignore[arg-type]
                face_conf = F.interpolate(out["face_confidence_map"], size=f_hw, mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()  # type: ignore[arg-type]

            dom_probs_t = out["domain_probs"]
            if isinstance(dom_probs_t, torch.Tensor):
                dp = dom_probs_t[0].detach().cpu().tolist()
                dom_dict = {name: round(float(val), 4) for name, val in zip(DOMAIN_NAMES, dp)}
                dom_tag = DOMAIN_NAMES[int(np.argmax(dp))]
            else:
                dom_dict = {}
                dom_tag = "BINARY_ONLY"

            conf_score = float(out["full_confidence_map"].mean().item())  # type: ignore[union-attr]
            temp_val = float(out["temperature"].item())  # type: ignore[union-attr]

        return V2ExplanationReport(
            label=CLASS_NAMES[pred_idx],
            fake_probability=fake_prob,
            real_probability=real_prob,
            confidence_score=conf_score,
            domain_tag=dom_tag,
            domain_probabilities=dom_dict,
            temperature=temp_val,
            has_face=len(faces) > 0,
            num_faces_checked=len(faces),
            selected_face_index=best_idx if faces else None,
            selected_face_box=faces[best_idx].box if faces else None,  # type: ignore[attr-defined]
            full_gradcam=full_cam,
            full_anomaly_map=f_anom,
            full_confidence_map=f_conf,
            face_gradcam=face_cam,
            face_anomaly_map=face_anom,
            face_confidence_map=face_conf,
            selected_face_image=sel_crop,
            face_scores=face_scores,
        )
