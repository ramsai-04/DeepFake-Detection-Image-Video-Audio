"""Modular Image Deepfake Detection Model (`DINOv2 ViT-L/14-Reg` + `Effort` + `Multi-Spot` + `Grad-CAM`).

This file contains ONLY the model, face preprocessing helper, loss functions, and
Grad-CAM explainability tools. No dataset paths or training loops are hardcoded here,
so you can upload this single file to Kaggle and reuse it across every dataset category.

Design decisions implemented here:
1. Shared Siamese `DINOv2 ViT-L/14-Reg` backbone (`~304M` params, `336x336` default).
2. `Effort` SVD orthogonal decomposition inside every self-attention `Q, K, V, Proj` matrix.
3. Separate `(full_image, face_image, has_face)` model inputs with a `0/1` gate.
4. `MTCNN` (`facenet-pytorch`) face cropper with a portrait-mode small/blurry face filter,
   plus multi-face `max` fake-risk scoring during inference (up to 5 faces).
5. Mid-layer (Block 12) texture enhancement + top-layer (Block 24) `M=4` Multi-Spot
   Attention with Regional Independence Loss (`RIL`) and `AGDA` training helper.
6. Dual-view (`Full Image` + `Face Crop`) and per-spot (`Spot 1..4`) `Grad-CAM` heatmaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # Allow importing helper utilities cleanly before timm install
    timm = None  # type: ignore[assignment]

try:
    from facenet_pytorch import MTCNN
except ImportError:
    MTCNN = None  # type: ignore[assignment]


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FAKE_INDEX = 0
REAL_INDEX = 1
CLASS_NAMES = ("FAKE", "REAL")  # Canonical dataset convention: 0 = FAKE, 1 = REAL


def configure_local_safety(num_threads: int = 2) -> None:
    """Limit CPU threads so local inference stays cool and responsive."""
    safe_threads = max(1, min(int(num_threads), 4))
    torch.set_num_threads(safe_threads)


def pil_to_normalized_tensor(image: Image.Image, img_size: int) -> torch.Tensor:
    """Convert PIL RGB image to `(3, img_size, img_size)` tensor, skipping redundant resize."""
    rgb = image.convert("RGB")
    resized = (
        rgb
        if rgb.size == (img_size, img_size)
        else rgb.resize((img_size, img_size), Image.Resampling.BICUBIC)
    )
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _compute_laplacian_sharpness(pil_crop: Image.Image) -> float:
    """Measure edge sharpness in plain gray pixels (higher = sharper, lower = blurred)."""
    gray = np.asarray(pil_crop.convert("L"), dtype=np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    # 4-neighbor discrete Laplacian kernel highlights sharp edges vs smooth bokeh blur
    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


@dataclass
class FaceCandidate:
    """Stores one detected face crop alongside its box and sharpness metadata."""

    box: Tuple[int, int, int, int]
    confidence: float
    area: int
    sharpness: float
    crop_image: Image.Image


class PortraitSafeFaceExtractor:
    """Detects faces with MTCNN and filters out tiny blurred portrait-mode bystanders."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        min_face_size: int = 48,
        min_confidence: float = 0.90,
        crop_margin_ratio: float = 0.20,
        max_faces_inference: int = 5,
        portrait_area_ratio: float = 0.25,
        portrait_sharpness_ratio: float = 0.30,
        min_secondary_sharpness: float = 12.0,
    ) -> None:
        if MTCNN is None:
            raise ImportError(
                "facenet-pytorch is required for PortraitSafeFaceExtractor. "
                "Install it with: pip install facenet-pytorch"
            )
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.min_face_size = min_face_size
        self.min_confidence = min_confidence
        self.crop_margin_ratio = crop_margin_ratio
        self.max_faces_inference = max_faces_inference
        self.portrait_area_ratio = portrait_area_ratio
        self.portrait_sharpness_ratio = portrait_sharpness_ratio
        self.min_secondary_sharpness = min_secondary_sharpness

        # keep_all=True lets MTCNN return every face in group photos, not just one
        self.mtcnn = MTCNN(
            keep_all=True,
            min_face_size=min_face_size,
            thresholds=[0.6, 0.7, 0.7],
            device=self.device,
        )

    def _crop_with_margin(
        self, image: Image.Image, box: Tuple[float, float, float, float]
    ) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """Expand the tight face box slightly so jawline and forehead seams stay visible."""
        img_w, img_h = image.size
        x1, y1, x2, y2 = [float(v) for v in box]
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        pad_x = box_w * self.crop_margin_ratio
        pad_y = box_h * self.crop_margin_ratio

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(img_w, int(round(x2 + pad_x)))
        cy2 = min(img_h, int(round(y2 + pad_y)))
        return image.crop((cx1, cy1, cx2, cy2)), (cx1, cy1, cx2, cy2)

    def extract_valid_faces(self, image: Image.Image) -> List[FaceCandidate]:
        """Return valid foreground/clear faces sorted largest-first, ignoring portrait bokeh."""
        rgb = image.convert("RGB")
        if min(rgb.size) < self.min_face_size:
            return []

        boxes, probs = self.mtcnn.detect(rgb)
        if boxes is None or probs is None:
            return []

        raw_candidates: List[FaceCandidate] = []
        for box, prob in zip(boxes, probs):
            if box is None or prob is None or float(prob) < self.min_confidence:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if (x2 - x1) < self.min_face_size or (y2 - y1) < self.min_face_size:
                continue

            crop, clamped_box = self._crop_with_margin(rgb, (x1, y1, x2, y2))
            area = max(1, (clamped_box[2] - clamped_box[0]) * (clamped_box[3] - clamped_box[1]))
            sharpness = _compute_laplacian_sharpness(crop)
            raw_candidates.append(
                FaceCandidate(
                    box=clamped_box,
                    confidence=float(prob),
                    area=area,
                    sharpness=sharpness,
                    crop_image=crop,
                )
            )

        if not raw_candidates:
            return []

        # Sort largest-first so the primary subject defines the foreground reference
        raw_candidates.sort(key=lambda c: c.area, reverse=True)
        max_area = raw_candidates[0].area
        max_sharpness = max(c.sharpness for c in raw_candidates)

        filtered: List[FaceCandidate] = [raw_candidates[0]]
        for candidate in raw_candidates[1:]:
            is_small = candidate.area < (self.portrait_area_ratio * max_area)
            is_much_blurrier = (
                candidate.sharpness < (self.portrait_sharpness_ratio * max_sharpness)
                and candidate.sharpness < self.min_secondary_sharpness
            )
            # Skip only secondary faces that are BOTH small AND heavily out-of-focus
            if is_small and is_much_blurrier:
                continue
            filtered.append(candidate)

        return filtered[: self.max_faces_inference]

    def prepare_training_pair(
        self, image: Image.Image, img_size: int = 336
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare `(full_tensor, primary_face_tensor, has_face)` for a training sample."""
        rgb = image.convert("RGB")
        full_tensor = pil_to_normalized_tensor(rgb, img_size)
        faces = self.extract_valid_faces(rgb)
        if not faces:
            empty_face = torch.zeros((3, img_size, img_size), dtype=torch.float32)
            return full_tensor, empty_face, torch.tensor(0.0, dtype=torch.float32)

        face_tensor = pil_to_normalized_tensor(faces[0].crop_image, img_size)
        return full_tensor, face_tensor, torch.tensor(1.0, dtype=torch.float32)

    def prepare_inference_views(
        self, image: Image.Image, img_size: int = 336
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[FaceCandidate]]:
        """Prepare batched views `(N, 3, H, W)` for Full Image + all valid faces at test time."""
        rgb = image.convert("RGB")
        full_tensor = pil_to_normalized_tensor(rgb, img_size)
        faces = self.extract_valid_faces(rgb)

        if not faces:
            empty_face = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32)
            return (
                full_tensor.unsqueeze(0),
                empty_face,
                torch.tensor([0.0], dtype=torch.float32),
                [],
            )

        n_faces = len(faces)
        full_batch = full_tensor.unsqueeze(0).repeat(n_faces, 1, 1, 1)
        face_batch = torch.stack([pil_to_normalized_tensor(f.crop_image, img_size) for f in faces])
        has_face = torch.ones((n_faces,), dtype=torch.float32)
        return full_batch, face_batch, has_face, faces


class EffortSVDLinear(nn.Module):
    """Replaces a pre-trained Linear layer using Effort's SVD orthogonal decomposition.

    Splits weight matrix W = U @ diag(S) @ V^T into:
    - Frozen main shelf `W_r` (top `r` directions holding real-world visual knowledge)
    - Trainable orthogonal residual drawer `Delta_W` (bottom `residual_rank` directions)
    """

    def __init__(self, base_linear: nn.Linear, residual_rank: int = 1) -> None:
        super().__init__()
        if residual_rank < 1:
            raise ValueError("residual_rank must be >= 1.")

        in_features = base_linear.in_features
        out_features = base_linear.out_features
        min_dim = min(in_features, out_features)
        if residual_rank >= min_dim:
            raise ValueError(f"residual_rank ({residual_rank}) must be < min({in_features}, {out_features}).")

        self.in_features = in_features
        self.out_features = out_features
        self.residual_rank = residual_rank
        main_rank = min_dim - residual_rank

        # Decompose pre-trained weights in float32 for clean singular vectors
        with torch.no_grad():
            w_float = base_linear.weight.detach().float().cpu()
            u, s, vh = torch.linalg.svd(w_float, full_matrices=False)

            u_main = u[:, :main_rank].contiguous()
            s_main = s[:main_rank].contiguous()
            vh_main = vh[:main_rank, :].contiguous()
            weight_main = (u_main * s_main.unsqueeze(0)) @ vh_main

            u_res = u[:, main_rank:].contiguous()
            s_res = s[main_rank:].contiguous()
            vh_res = vh[main_rank:, :].contiguous()
            orig_frob_sq = s.pow(2).sum()

        # Frozen pre-trained subspace (never updated during training)
        self.weight_main = nn.Parameter(weight_main, requires_grad=False)
        self.register_buffer("U_main", u_main)
        self.register_buffer("V_main_t", vh_main)
        self.register_buffer("orig_frobenius_sq", orig_frob_sq)

        if base_linear.bias is not None:
            self.bias = nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

        # Trainable residual subspace (learns forgery clues orthogonally)
        self.U_res = nn.Parameter(u_res)
        self.S_res = nn.Parameter(s_res)
        self.V_res_t = nn.Parameter(vh_res)

    def _residual_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        u_r = self.U_res if dtype is None else self.U_res.to(dtype=dtype)
        s_r = self.S_res if dtype is None else self.S_res.to(dtype=dtype)
        v_r = self.V_res_t if dtype is None else self.V_res_t.to(dtype=dtype)
        return (u_r * s_r.unsqueeze(0)) @ v_r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_res = self._residual_weight(dtype=x.dtype)
        combined_weight = self.weight_main.to(dtype=x.dtype) + w_res
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, combined_weight, bias)

    def compute_effort_losses(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact `(L_orth, L_ksv)` losses in float32 (Effort Eqs. 4 and 6).

        Because `U_main` already satisfies `U_main^T @ U_main = I`, computing cross-terms
        `2 * ||U_main^T @ U_res||_F^2 + ||U_res^T @ U_res - I||_F^2` equals the full
        `||U_hat^T @ U_hat - I||_F^2` matrix check at a tiny fraction of the memory.
        """
        u_res_f = self.U_res.float()
        v_res_f = self.V_res_t.float()
        eye = torch.eye(self.residual_rank, device=u_res_f.device, dtype=torch.float32)

        u_cross = self.U_main.float().T @ u_res_f
        u_self = u_res_f.T @ u_res_f
        loss_u = 2.0 * u_cross.pow(2).sum() + (u_self - eye).pow(2).sum()

        v_cross = self.V_main_t.float() @ v_res_f.T
        v_self = v_res_f @ v_res_f.T
        loss_v = 2.0 * v_cross.pow(2).sum() + (v_self - eye).pow(2).sum()
        l_orth = loss_u + loss_v

        w_res_f = self._residual_weight(dtype=torch.float32)
        w_hat_frob_sq = (self.weight_main.float() + w_res_f).pow(2).sum()
        l_ksv = torch.abs(w_hat_frob_sq - self.orig_frobenius_sq.float())
        return l_orth, l_ksv


class EffortFusedQKV(nn.Module):
    """Splits timm's fused `(3*D, D)` `qkv` linear layer into separate Q, K, V SVD layers."""

    def __init__(self, qkv_linear: nn.Linear, residual_rank: int = 1) -> None:
        super().__init__()
        if qkv_linear.out_features % 3 != 0:
            raise ValueError("Expected qkv out_features to be divisible by 3.")
        dim = qkv_linear.in_features
        part_out = qkv_linear.out_features // 3
        has_bias = qkv_linear.bias is not None

        chunks = []
        for idx in range(3):
            sub_linear = nn.Linear(dim, part_out, bias=has_bias)
            with torch.no_grad():
                start = idx * part_out
                end = (idx + 1) * part_out
                sub_linear.weight.copy_(qkv_linear.weight[start:end])
                if has_bias and qkv_linear.bias is not None and sub_linear.bias is not None:
                    sub_linear.bias.copy_(qkv_linear.bias[start:end])
            chunks.append(EffortSVDLinear(sub_linear, residual_rank=residual_rank))

        self.q_proj, self.k_proj, self.v_proj = nn.ModuleList(chunks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], dim=-1)


def apply_effort_to_dinov2(backbone: nn.Module, residual_rank: int = 1) -> int:
    """Freeze `DINOv2` backbone weights and inject `Effort` SVD layers into Q, K, V, Proj."""
    for param in backbone.parameters():
        param.requires_grad = False

    if not hasattr(backbone, "blocks"):
        raise AttributeError("Expected DINOv2 backbone to expose `.blocks`.")

    replaced_count = 0
    for block in backbone.blocks:
        attn = block.attn
        if hasattr(attn, "qkv") and isinstance(attn.qkv, nn.Linear):
            attn.qkv = EffortFusedQKV(attn.qkv, residual_rank=residual_rank)
            replaced_count += 3
        if hasattr(attn, "proj") and isinstance(attn.proj, nn.Linear):
            attn.proj = EffortSVDLinear(attn.proj, residual_rank=residual_rank)
            replaced_count += 1
    return replaced_count


class DenseTextureBlock(nn.Module):
    """3-layer densely connected texture enhancer (`Multi-Attention-DD`, Sec. 3.2)."""

    def __init__(self, channels: int = 256, growth: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, growth, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, growth),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels + growth, growth, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, growth),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(channels + 2 * growth, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat([x, x1], dim=1))
        return self.conv3(torch.cat([x, x1, x2], dim=1))


class MultiSpotAttentionHead(nn.Module):
    """Multi-Spot Attention pooling combining mid-layer textures and top-layer semantics."""

    def __init__(
        self,
        embed_dim: int = 1024,
        head_dim: int = 256,
        num_spots: int = 4,
    ) -> None:
        super().__init__()
        self.num_spots = num_spots
        self.head_dim = head_dim

        # Compress 1024 DINOv2 channels down to 256 for clean lightweight spatial maps
        self.mid_proj = nn.Sequential(
            nn.Conv2d(embed_dim, head_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, head_dim),
            nn.ReLU(inplace=True),
        )
        self.final_proj = nn.Sequential(
            nn.Conv2d(embed_dim, head_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, head_dim),
            nn.ReLU(inplace=True),
        )

        # Generates M distinct spatial spotlights from final semantic grid
        self.attention_generator = nn.Sequential(
            nn.Conv2d(head_dim, head_dim // 2, kernel_size=1, bias=False),
            nn.GroupNorm(8, head_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_dim // 2, num_spots, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.texture_enhancer = DenseTextureBlock(channels=head_dim, growth=64)

        # Combines: M texture spot vectors + 1 global attention-pooled deep vector + [CLS]
        total_dim = (num_spots * head_dim) + head_dim + embed_dim
        self.view_proj = nn.Sequential(
            nn.Linear(total_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )

    def forward(
        self,
        mid_map: torch.Tensor,
        final_map: torch.Tensor,
        cls_token: torch.Tensor,
        retain_spot_grads: bool = False,
    ) -> Dict[str, object]:
        """Extract spot maps, texture vectors, semantic spot vectors (for RIL), and view vector."""
        mid_feat = self.mid_proj(mid_map)
        final_feat = self.final_proj(final_map)

        # Sharp - Smooth texture residual (Multi-Attention-DD Eq. 1)
        smooth_mid = F.avg_pool2d(mid_feat, kernel_size=3, stride=1, padding=1)
        texture_residual = mid_feat - smooth_mid
        texture_map = self.texture_enhancer(texture_residual)

        # Generate M attention maps in (0, 1): shape (B, M, H, W)
        spot_maps = self.attention_generator(final_feat)

        spot_texture_vectors: List[torch.Tensor] = []
        spot_semantic_vectors: List[torch.Tensor] = []
        spot_spatial_tensors: List[torch.Tensor] = []

        for spot_idx in range(self.num_spots):
            a_k = spot_maps[:, spot_idx : spot_idx + 1, :, :]

            # Shallow texture pooling per spot (normalized average pooling, Eq. 2)
            tex_k = texture_map * a_k
            if retain_spot_grads and tex_k.requires_grad:
                tex_k.retain_grad()
            spot_spatial_tensors.append(tex_k)
            tex_vec = F.normalize(tex_k.sum(dim=(2, 3)), p=2, dim=1, eps=1e-6)
            spot_texture_vectors.append(tex_vec)

            # Deep semantic pooling per spot (used by Regional Independence Loss)
            sem_k = smooth_mid * a_k
            sem_vec = F.normalize(sem_k.sum(dim=(2, 3)), p=2, dim=1, eps=1e-6)
            spot_semantic_vectors.append(sem_vec)

        # Global deep feature pooled across union of all spotlights
        a_sum = spot_maps.sum(dim=1, keepdim=True).clamp(max=1.0)
        global_deep = F.normalize((final_feat * a_sum).sum(dim=(2, 3)), p=2, dim=1, eps=1e-6)

        stacked_tex = torch.cat(spot_texture_vectors, dim=1)  # (B, M * head_dim)
        combined = torch.cat([stacked_tex, global_deep, cls_token], dim=1)
        view_vector = self.view_proj(combined)

        return {
            "view_vector": view_vector,
            "spot_maps": spot_maps,
            "spot_semantic_matrix": torch.stack(spot_semantic_vectors, dim=1),  # (B, M, D)
            "spot_spatial_tensors": spot_spatial_tensors,
            "mid_feat": mid_feat,
            "final_feat": final_feat,
        }


class RegionalIndependenceLoss(nn.Module):
    """Pushes the M spotlights onto distinct, consistent regions (`Multi-Attention-DD` Eq. 3-4)."""

    def __init__(
        self,
        num_spots: int = 4,
        spot_dim: int = 256,
        alpha: float = 0.05,
        margin_in_real: float = 0.05,
        margin_in_fake: float = 0.10,
        margin_out: float = 0.20,
    ) -> None:
        super().__init__()
        self.num_spots = num_spots
        self.alpha = alpha
        self.margin_in_real = margin_in_real
        self.margin_in_fake = margin_in_fake
        self.margin_out = margin_out

        # Initialize well-separated unit vectors as initial spotlight habit centers
        init_centers = F.normalize(torch.randn(num_spots, spot_dim), p=2, dim=1)
        self.register_buffer("centers", init_centers)

    def forward(
        self,
        spot_matrix: Optional[torch.Tensor],
        labels: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute intra-spot pull + inter-spot repel loss on `(B, M, D)` spot vectors.

        Accepts `spot_matrix=None` (when a rank receives zero faces in a batch) and still
        runs `dist.all_reduce` across all DDP ranks so no process stalls or diverges.
        """
        centers = self.centers.float()
        if spot_matrix is None:
            active_spot_f = centers.new_zeros((0, self.num_spots, centers.shape[1]))
            active_labels = labels[:0]
            spot_f: Optional[torch.Tensor] = None
        else:
            spot_f = spot_matrix.float()
            if valid_mask is not None:
                active = valid_mask.bool()
                active_spot_f = spot_f[active]
                active_labels = labels[active]
            else:
                active_spot_f = spot_f
                active_labels = labels

        # Sync spotlight centers unconditionally across all DDP ranks before any early return
        # so ranks with 0 valid faces never hang waiting on ranks with >0 faces.
        if self.training:
            with torch.no_grad():
                local_count = float(active_spot_f.shape[0])
                local_sum = (
                    active_spot_f.sum(dim=0)
                    if local_count > 0.0
                    else torch.zeros_like(centers)
                )
                if dist.is_available() and dist.is_initialized():
                    count_tensor = torch.tensor(
                        [local_count], device=centers.device, dtype=torch.float32
                    )
                    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
                    dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
                    global_count = float(count_tensor.item())
                    if global_count > 0.0:
                        global_mean = local_sum / global_count
                        updated = centers - self.alpha * (centers - global_mean)
                        self.centers.copy_(F.normalize(updated, p=2, dim=1))
                elif local_count > 0.0:
                    global_mean = local_sum / local_count
                    updated = centers - self.alpha * (centers - global_mean)
                    self.centers.copy_(F.normalize(updated, p=2, dim=1))
                centers = self.centers.float()

        if active_spot_f.shape[0] == 0:
            return spot_f.sum() * 0.0 if spot_f is not None else centers.new_zeros(())

        # Intra-spot pull: each spot stays close to its own center within class margin
        # Note: canonical dataset convention uses FAKE = 0 (wider diversity margin), REAL = 1
        diff = active_spot_f - centers.unsqueeze(0)  # (B_active, M, D)
        sq_dist = diff.pow(2).sum(dim=-1)  # (B_active, M)
        margins = torch.where(
            active_labels.view(-1, 1) == FAKE_INDEX,
            torch.full_like(sq_dist, self.margin_in_fake),
            torch.full_like(sq_dist, self.margin_in_real),
        )
        intra_loss = F.relu(sq_dist - margins).mean()

        # Inter-spot push: keep different spotlight centers separated by margin_out
        inter_loss = spot_f.new_zeros(())
        pair_count = 0
        for i in range(self.num_spots):
            for j in range(i + 1, self.num_spots):
                center_dist_sq = (centers[i] - centers[j]).pow(2).sum()
                inter_loss = inter_loss + F.relu(self.margin_out - center_dist_sq)
                pair_count += 1
        if pair_count > 0:
            inter_loss = inter_loss / pair_count

        return intra_loss + inter_loss


def apply_agda(
    images: torch.Tensor,
    spot_maps: torch.Tensor,
    blur_kernel_size: int = 15,
    blur_sigma: float = 7.0,
) -> torch.Tensor:
    """Attention-Guided Data Augmentation (`Multi-Attention-DD` Eq. 6) for training only.

    Picks one spotlight per image at random and gently blurs that brightest spot so the
    detector cannot rely on just one lazy shortcut clue.
    """
    b, _, h_img, w_img = images.shape
    num_spots = spot_maps.shape[1]

    # Build normalized 2D Gaussian kernel in pure PyTorch (works on CPU or GPU)
    half = blur_kernel_size // 2
    coords = torch.arange(-half, half + 1, device=images.device, dtype=images.dtype)
    kernel_1d = torch.exp(-(coords.pow(2)) / (2.0 * (blur_sigma ** 2)))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d).view(1, 1, blur_kernel_size, blur_kernel_size)
    kernel_2d = kernel_2d.repeat(3, 1, 1, 1)

    blurred = F.conv2d(images, kernel_2d, padding=half, groups=3)

    # Pick one random spotlight per sample in the batch
    chosen_idx = torch.randint(0, num_spots, (b,), device=images.device)
    chosen_maps = spot_maps[torch.arange(b, device=images.device), chosen_idx].unsqueeze(1)
    upsampled = F.interpolate(chosen_maps, size=(h_img, w_img), mode="bilinear", align_corners=False)

    # Normalize each sample's map to [0, 1] before blending
    flat_min = upsampled.flatten(2).min(dim=2)[0].view(b, 1, 1, 1)
    flat_max = upsampled.flatten(2).max(dim=2)[0].view(b, 1, 1, 1)
    norm_mask = (upsampled - flat_min) / (flat_max - flat_min + 1e-6)
    return images * (1.0 - norm_mask) + blurred * norm_mask


class DualViewDeepfakeDetector(nn.Module):
    """Shared Siamese `DINOv2 ViT-L/14-Reg` + `Effort` + `Multi-Spot` Dual-View Detector."""

    def __init__(
        self,
        backbone_name: str = "vit_large_patch14_reg4_dinov2.lvd142m",
        pretrained_backbone: bool = True,
        img_size: int = 336,
        effort_residual_rank: int = 1,
        texture_block_index: int = 11,  # 0-indexed -> 12th block out of 24
        num_spots: int = 4,
        head_dim: int = 256,
        dropout: float = 0.2,
        use_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if timm is None:
            raise ImportError("timm is required. Install it with: pip install timm")

        self.img_size = img_size
        self.texture_block_index = texture_block_index
        self.num_spots = num_spots
        self.effort_residual_rank = effort_residual_rank

        # Load ONE shared DINOv2 ViT-L/14-Reg backbone (Siamese weight sharing)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained_backbone,
            num_classes=0,
            img_size=img_size,
        )
        self.embed_dim = int(getattr(self.backbone, "embed_dim", 1024))
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 5))
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        self.grid_size = img_size // self.patch_size

        # Inject Effort SVD orthogonal adapters into all 24 blocks' Q, K, V, Proj
        self.effort_layer_count = apply_effort_to_dinov2(
            self.backbone, residual_rank=effort_residual_rank
        )
        if use_grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        # Hook captures Block 12 output during forward pass only (not backward recompute)
        self._mid_tokens_cache: Optional[torch.Tensor] = None
        self._capturing_mid: bool = False
        self.backbone.blocks[self.texture_block_index].register_forward_hook(self._save_mid_tokens)

        # Separate lightweight Multi-Spot heads so Full Image focuses on scene/background
        # while Face Crop focuses on facial landmarks & blending borders
        self.full_spot_head = MultiSpotAttentionHead(
            embed_dim=self.embed_dim, head_dim=head_dim, num_spots=num_spots
        )
        self.face_spot_head = MultiSpotAttentionHead(
            embed_dim=self.embed_dim, head_dim=head_dim, num_spots=num_spots
        )

        # Fusion Classifier takes: full_vec (512) + gated face_vec (512) + has_face flag (1)
        self.classifier = nn.Sequential(
            nn.Linear(512 + 512 + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),  # [FAKE_logit (idx 0), REAL_logit (idx 1)]
        )

    def _save_mid_tokens(
        self, _module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        if self._capturing_mid:
            self._mid_tokens_cache = output

    def _tokens_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        """Drop prefix tokens (`[CLS]` + 4 registers) and reshape patches into `(B, C, H, W)`."""
        patch_tokens = tokens[:, self.num_prefix_tokens :, :]
        b, n_patches, c = patch_tokens.shape
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches:
            raise ValueError(f"Expected square patch grid, got {n_patches} patches.")
        return patch_tokens.transpose(1, 2).reshape(b, c, side, side)

    def extract_backbone_maps(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run shared `DINOv2 + Effort` once and return `(mid_map, final_map, cls_token)`."""
        self._mid_tokens_cache = None
        self._capturing_mid = True
        try:
            final_tokens = self.backbone.forward_features(images)
        finally:
            self._capturing_mid = False
        if self._mid_tokens_cache is None:
            raise RuntimeError("Forward hook failed to capture mid-layer tokens.")

        mid_map = self._tokens_to_grid(self._mid_tokens_cache)
        final_map = self._tokens_to_grid(final_tokens)
        cls_token = final_tokens[:, 0, :]
        self._mid_tokens_cache = None
        return mid_map, final_map, cls_token

    def forward_from_backbone_maps(
        self,
        full_maps: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        face_maps: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        has_face: torch.Tensor,
        retain_spot_grads: bool = False,
    ) -> Dict[str, object]:
        """Run Multi-Spot heads + has_face gate + Classifier on extracted backbone grids."""
        full_mid, full_final, full_cls = full_maps
        full_out = self.full_spot_head(
            full_mid, full_final, full_cls, retain_spot_grads=retain_spot_grads
        )
        full_vec = full_out["view_vector"]
        assert isinstance(full_vec, torch.Tensor)

        gate = has_face.view(-1, 1).to(dtype=full_vec.dtype, device=full_vec.device)
        if face_maps is not None:
            face_mid, face_final, face_cls = face_maps
            face_out = self.face_spot_head(
                face_mid, face_final, face_cls, retain_spot_grads=retain_spot_grads
            )
            face_vec = face_out["view_vector"]
            assert isinstance(face_vec, torch.Tensor)
            gated_face_vec = face_vec * gate
            face_spot_maps = face_out["spot_maps"]
            face_spot_matrix = face_out["spot_semantic_matrix"]
            face_spatial_tensors = face_out["spot_spatial_tensors"]
        else:
            gated_face_vec = torch.zeros_like(full_vec)
            if self.training:
                # Keep `face_spot_head` inside the DDP autograd graph with exact 0.0 gradient
                # so batches with no faces never stall `find_unused_parameters=False`.
                unused_face_zero = sum(
                    p.float().sum() for p in self.face_spot_head.parameters() if p.requires_grad
                )
                if isinstance(unused_face_zero, torch.Tensor):
                    gated_face_vec = gated_face_vec + (unused_face_zero * 0.0).to(
                        dtype=full_vec.dtype
                    )
            face_spot_maps = None
            face_spot_matrix = None
            face_spatial_tensors = []

        fused = torch.cat([full_vec, gated_face_vec, gate], dim=1)
        logits = self.classifier(fused)
        probs = torch.softmax(logits, dim=1)

        return {
            "logits": logits,
            "probs": probs,
            "fake_prob": probs[:, FAKE_INDEX],
            "real_prob": probs[:, REAL_INDEX],
            "full_spot_maps": full_out["spot_maps"],
            "full_spot_semantic_matrix": full_out["spot_semantic_matrix"],
            "full_spot_spatial_tensors": full_out["spot_spatial_tensors"],
            "face_spot_maps": face_spot_maps,
            "face_spot_semantic_matrix": face_spot_matrix,
            "face_spot_spatial_tensors": face_spatial_tensors,
        }

    def forward(
        self,
        full_image: torch.Tensor,
        face_image: torch.Tensor,
        has_face: torch.Tensor,
        retain_spot_grads: bool = False,
    ) -> Dict[str, object]:
        """Forward pass on `(full_image, face_image, has_face)` tensors.

        Batches `[full_image, face_image]` through the shared `DINOv2` backbone in ONE call
        when faces exist. Because ViT layers use per-image LayerNorm (no cross-sample mixing),
        features stay mathematically identical while preventing `timm` `use_reentrant=False`
        gradient checkpointing from triggering DDP's "mark a variable ready only once" error.
        """
        batch_size = full_image.shape[0]
        has_any_face = bool((has_face > 0.5).any().item())
        if has_any_face:
            combined_images = torch.cat([full_image, face_image], dim=0)
            mid_both, final_both, cls_both = self.extract_backbone_maps(combined_images)
            full_maps = (mid_both[:batch_size], final_both[:batch_size], cls_both[:batch_size])
            face_maps: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
                mid_both[batch_size:],
                final_both[batch_size:],
                cls_both[batch_size:],
            )
        else:
            full_maps = self.extract_backbone_maps(full_image)
            face_maps = None
        return self.forward_from_backbone_maps(
            full_maps=full_maps,
            face_maps=face_maps,
            has_face=has_face,
            retain_spot_grads=retain_spot_grads,
        )

    def compute_effort_regularization(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Average `(L_orth, L_ksv)` across every Effort-adapted linear matrix."""
        orth_losses: List[torch.Tensor] = []
        ksv_losses: List[torch.Tensor] = []
        for module in self.backbone.modules():
            if isinstance(module, EffortSVDLinear):
                l_orth, l_ksv = module.compute_effort_losses()
                orth_losses.append(l_orth)
                ksv_losses.append(l_ksv)
        if not orth_losses:
            zero = next(self.parameters()).new_zeros(())
            return zero, zero
        return torch.stack(orth_losses).mean(), torch.stack(ksv_losses).mean()


def _gradcam_from_activation_and_grad(
    activation: torch.Tensor, gradient: torch.Tensor, out_size: Tuple[int, int]
) -> np.ndarray:
    """Compute standard ReLU-weighted Grad-CAM heatmap normalized into `[0.0, 1.0]`."""
    # Global average pooling of gradients across height & width gives channel weights
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
    cam_np = cam.squeeze(0).squeeze(0).detach().cpu().numpy()
    max_val = float(cam_np.max())
    min_val = float(cam_np.min())
    if max_val - min_val > 1e-8:
        cam_np = (cam_np - min_val) / (max_val - min_val)
    else:
        cam_np = np.zeros_like(cam_np, dtype=np.float32)
    return cam_np.astype(np.float32)


def overlay_heatmap_on_pil(
    image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45
) -> Image.Image:
    """Blend a `[0, 1]` 2D heatmap over a PIL image (blue=low, yellow/red=high attention)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if heatmap.shape != (h, w):
        heat_tensor = torch.from_numpy(heatmap).float().unsqueeze(0).unsqueeze(0)
        heat_tensor = F.interpolate(heat_tensor, size=(h, w), mode="bilinear", align_corners=False)
        heatmap = heat_tensor.squeeze(0).squeeze(0).numpy()

    v = np.clip(heatmap, 0.0, 1.0)
    # Clean jet-like RGB ramp in pure NumPy (avoids extra matplotlib/cv2 dependency)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    color_map = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.float32)
    base_arr = np.asarray(rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * color_map, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


@dataclass
class ExplanationReport:
    """User-facing prediction + explainable Grad-CAM heatmaps for one image."""

    label: str
    fake_probability: float
    real_probability: float
    has_face: bool
    num_faces_checked: int
    selected_face_index: Optional[int]
    selected_face_box: Optional[Tuple[int, int, int, int]]
    full_gradcam: np.ndarray
    full_spot_gradcams: List[np.ndarray] = field(default_factory=list)
    face_gradcam: Optional[np.ndarray] = None
    face_spot_gradcams: List[np.ndarray] = field(default_factory=list)
    selected_face_image: Optional[Image.Image] = None


class DualViewGradCAMExplainer:
    """Predicts and explains an image with Full-Image, Face-Crop, and Per-Spot Grad-CAM.

    Runs the `304M` backbone inside `torch.no_grad()` first so gradient tracking ONLY runs
    over the lightweight Multi-Spot heads — safe and memory-light on both CPU and GPU.
    """

    def __init__(
        self,
        model: DualViewDeepfakeDetector,
        face_extractor: Optional[PortraitSafeFaceExtractor] = None,
        device: Optional[torch.device] = None,
        fake_threshold: float = 0.50,
    ) -> None:
        self.model = model
        self.device = device or next(model.parameters()).device
        self.model.to(self.device)
        self.model.eval()
        self.face_extractor = face_extractor or PortraitSafeFaceExtractor(device=self.device)
        self.fake_threshold = fake_threshold

    @torch.no_grad()
    def predict_image(self, image: Image.Image) -> Dict[str, object]:
        """Fast inference without Grad-CAM (uses `max` fake score across valid faces)."""
        full_b, face_b, has_face, faces = self.face_extractor.prepare_inference_views(
            image, img_size=self.model.img_size
        )
        full_b = full_b.to(self.device)
        face_b = face_b.to(self.device)
        has_face = has_face.to(self.device)

        outputs = self.model(full_b, face_b, has_face)
        fake_probs = outputs["fake_prob"]
        assert isinstance(fake_probs, torch.Tensor)
        best_idx = int(torch.argmax(fake_probs).item())
        fake_prob = float(fake_probs[best_idx].item())
        real_prob = 1.0 - fake_prob
        pred_idx = FAKE_INDEX if fake_prob >= self.fake_threshold else REAL_INDEX
        label = CLASS_NAMES[pred_idx]

        return {
            "label": label,
            "fake_probability": fake_prob,
            "real_probability": real_prob,
            "has_face": len(faces) > 0,
            "num_faces_checked": len(faces),
            "selected_face_index": best_idx if faces else None,
            "selected_face_box": faces[best_idx].box if faces else None,
        }

    def explain_image(
        self, image: Image.Image, target_class: Optional[int] = None
    ) -> ExplanationReport:
        """Predict Real/Fake and compute Full-Image, Face-Crop, and Per-Spot Grad-CAMs."""
        rgb = image.convert("RGB")
        full_b, face_b, has_face, faces = self.face_extractor.prepare_inference_views(
            rgb, img_size=self.model.img_size
        )
        full_b = full_b.to(self.device)
        face_b = face_b.to(self.device)
        has_face = has_face.to(self.device)

        # Step 1: Run backbone with no_grad() to pick the highest-risk face cheaply
        with torch.no_grad():
            full_mid, full_final, full_cls = self.model.extract_backbone_maps(full_b[:1])
            if faces:
                full_mid_rep = full_mid.repeat(len(faces), 1, 1, 1)
                full_final_rep = full_final.repeat(len(faces), 1, 1, 1)
                full_cls_rep = full_cls.repeat(len(faces), 1)
                face_mid_all, face_final_all, face_cls_all = self.model.extract_backbone_maps(face_b)
                probe_out = self.model.forward_from_backbone_maps(
                    (full_mid_rep, full_final_rep, full_cls_rep),
                    (face_mid_all, face_final_all, face_cls_all),
                    has_face,
                )
                fake_probs = probe_out["fake_prob"]
                assert isinstance(fake_probs, torch.Tensor)
                best_idx = int(torch.argmax(fake_probs).item())
                sel_face_mid = face_mid_all[best_idx : best_idx + 1]
                sel_face_final = face_final_all[best_idx : best_idx + 1]
                sel_face_cls = face_cls_all[best_idx : best_idx + 1]
            else:
                best_idx = 0
                sel_face_mid = sel_face_final = sel_face_cls = None

        # Step 2: Enable gradients ONLY over the detached spatial grids + lightweight head
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            f_mid = full_mid.detach().requires_grad_(True)
            f_final = full_final.detach().requires_grad_(True)
            f_cls = full_cls.detach()

            if faces and sel_face_mid is not None and sel_face_final is not None and sel_face_cls is not None:
                c_mid = sel_face_mid.detach().requires_grad_(True)
                c_final = sel_face_final.detach().requires_grad_(True)
                c_cls = sel_face_cls.detach()
                face_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (
                    c_mid,
                    c_final,
                    c_cls,
                )
                gate = has_face[best_idx : best_idx + 1]
            else:
                c_mid = c_final = None
                face_tuple = None
                gate = has_face[:1]

            out = self.model.forward_from_backbone_maps(
                (f_mid, f_final, f_cls),
                face_tuple,
                gate,
                retain_spot_grads=True,
            )
            logits = out["logits"]
            probs = out["probs"]
            assert isinstance(logits, torch.Tensor) and isinstance(probs, torch.Tensor)

            fake_prob = float(probs[0, FAKE_INDEX].item())
            real_prob = float(probs[0, REAL_INDEX].item())
            pred_idx = FAKE_INDEX if fake_prob >= self.fake_threshold else REAL_INDEX
            explain_idx = pred_idx if target_class is None else int(target_class)

            logits[0, explain_idx].backward()

            img_hw = (rgb.height, rgb.width)
            assert f_final.grad is not None and f_mid.grad is not None
            full_gradcam = 0.5 * (
                _gradcam_from_activation_and_grad(f_final, f_final.grad, img_hw)
                + _gradcam_from_activation_and_grad(f_mid, f_mid.grad, img_hw)
            )

            full_spot_tensors = out["full_spot_spatial_tensors"]
            assert isinstance(full_spot_tensors, list)
            full_spot_cams = [
                _gradcam_from_activation_and_grad(t, t.grad, img_hw)
                for t in full_spot_tensors
                if t.grad is not None
            ]

            face_cam: Optional[np.ndarray] = None
            face_spot_cams: List[np.ndarray] = []
            selected_crop: Optional[Image.Image] = None
            if faces and c_final is not None and c_mid is not None:
                selected_crop = faces[best_idx].crop_image
                face_hw = (selected_crop.height, selected_crop.width)
                assert c_final.grad is not None and c_mid.grad is not None
                face_cam = 0.5 * (
                    _gradcam_from_activation_and_grad(c_final, c_final.grad, face_hw)
                    + _gradcam_from_activation_and_grad(c_mid, c_mid.grad, face_hw)
                )
                face_spot_tensors = out["face_spot_spatial_tensors"]
                assert isinstance(face_spot_tensors, list)
                face_spot_cams = [
                    _gradcam_from_activation_and_grad(t, t.grad, face_hw)
                    for t in face_spot_tensors
                    if t.grad is not None
                ]

        return ExplanationReport(
            label=CLASS_NAMES[pred_idx],
            fake_probability=fake_prob,
            real_probability=real_prob,
            has_face=len(faces) > 0,
            num_faces_checked=len(faces),
            selected_face_index=best_idx if faces else None,
            selected_face_box=faces[best_idx].box if faces else None,
            full_gradcam=full_gradcam,
            full_spot_gradcams=full_spot_cams,
            face_gradcam=face_cam,
            face_spot_gradcams=face_spot_cams,
            selected_face_image=selected_crop,
        )
