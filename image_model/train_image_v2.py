"""Dual-GPU DDP training pipeline for Image V2 (`HybridForensicV2`).

Trains the 3-Clue Calibrated Detector cleanly across:
- Phase 1 (Mixed Multi-Source): FF++ Mixed (`c0 + c23 + c40`) + Debiased ForgeryNet (`train`) + On-the-Fly SBI
- Phase 2 (Series Extension): Full-Synthetic AI (`GenImage` / `SDXL` / `Flux`) + Phase-1 Replay (`strict=True`)

Key features:
- Zero `BatchNorm`, fp16 AMP with float32 `448x448` `SRM + 2D FFT` safety guard
- Focal + Label-Smoothed CE + Spatial Pixel `BCE + Dice` + TruFor Confidence Loss + 3-Way Domain Loss + Effort SVD Reg
- Separate Effort vs Stem/Head learning rates + Linear Warmup + Cosine Decay
- Dual validation (`val_clean` + `val_laundered`) checkpoint selection + Post-hoc `LBFGS` Temperature Scaling
- Deterministic mid-epoch crash recovery and `8.5h` Kaggle thermal/time guard
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from ffpp_kaggle_trainer import (
    DistributedContext,
    _all_gather_json_obj,
    _barrier,
    _bcast_int_pair,
    _is_main,
    _resolve_dataloader_workers,
    atomic_json_save,
    atomic_torch_save,
    cleanup_distributed,
    compute_binary_metrics,
    setup_distributed,
)
from image_deepfake_model import FAKE_INDEX, PortraitSafeFaceExtractor, REAL_INDEX, configure_local_safety
from image_v2_model import DOMAIN_REAL, HybridForensicV2
from v2_data_pipeline import (
    MultiSourceV2Dataset,
    MultiSourceV2Sampler,
    V2SampleRecord,
    _stratified_balance_records,
    ensure_face_box_cache,
    load_ffpp_v2_records,
    load_forgerynet_v2_records,
    load_full_synthetic_v2_records,
    prepare_full_synth_splits,
)


V2_DEFAULT_CONFIG: Dict[str, object] = {
    "dino_img_size": 336,
    "native_img_size": 448,
    "early_effort_rank": 2,
    "late_effort_rank": 4,
    "effort_split_block": 12,
    "texture_block_index": 11,
    "enable_spectral_noise": True,
    "enable_conf_pooling": True,
    "enable_domain_head": True,
    "use_grad_checkpointing": True,
    "dropout": 0.25,
    "batch_size_per_gpu": 8,
    "target_global_batch": 16,
    "epoch_batches": 600,
    "epochs": 12,
    "lr_effort": 1e-4,
    "lr_heads": 3e-4,
    "weight_decay": 1e-4,
    "warmup_ratio": 0.05,
    "min_lr_ratio": 0.05,
    "focal_gamma": 1.5,
    "label_smoothing": 0.05,
    "lambda_spatial": 0.35,
    "lambda_conf": 0.15,
    "lambda_domain": 0.25,
    "lambda_orth": 0.10,
    "lambda_ksv": 0.01,
    "sbi_ratio": 0.20,
    "forgerynet_ratio": 0.35,
    "full_synth_ratio": 0.0,
    "launder_prob": 0.65,
    "val_batch_size": 24,
    "max_fnet_train_per_class": 8000,
    "max_val_ffpp_per_tier": 450,
    "max_val_fnet_holdout": 400,
    "log_every": 25,
    "save_every_steps": 100,
    "max_session_hours": 8.5,
    "ddp_timeout_minutes": 180,
    "seed": 42,
}


def compute_ece(labels: np.ndarray, real_probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error across confidence bins."""
    if len(labels) == 0:
        return 0.0
    conf = np.where(real_probs >= 0.5, real_probs, 1.0 - real_probs)
    preds = np.where(real_probs >= 0.5, REAL_INDEX, FAKE_INDEX)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(in_bin):
            ece += (float(in_bin.sum()) / n) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
    return float(ece)


class ForensicV2Loss(nn.Module):
    """Unified multi-task loss for `HybridForensicV2`: Focal+LS CE, Spatial BCE+Dice, Confidence, Domain, Effort."""

    def __init__(
        self,
        focal_gamma: float = 1.5,
        label_smoothing: float = 0.05,
        lambda_spatial: float = 0.35,
        lambda_conf: float = 0.15,
        lambda_domain: float = 0.25,
        lambda_orth: float = 0.10,
        lambda_ksv: float = 0.01,
    ) -> None:
        super().__init__()
        self.focal_gamma = float(focal_gamma)
        self.label_smoothing = float(label_smoothing)
        self.lambda_spatial = float(lambda_spatial)
        self.lambda_conf = float(lambda_conf)
        self.lambda_domain = float(lambda_domain)
        self.lambda_orth = float(lambda_orth)
        self.lambda_ksv = float(lambda_ksv)

    def _masked_spatial_and_conf_loss(
        self,
        anom_logits: Optional[torch.Tensor],
        anom_prob: Optional[torch.Tensor],
        conf_map: Optional[torch.Tensor],
        target_mask: torch.Tensor,
        sample_active: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ref = target_mask
        zero = ref.new_zeros((), dtype=torch.float32)
        if anom_logits is None or anom_prob is None or conf_map is None:
            return zero, zero

        valid = target_mask >= -0.5
        if sample_active is not None:
            valid = valid & (sample_active.view(-1, 1, 1, 1) > 0.5)
        if not bool(valid.any().item()):
            return zero, 0.1 * F.relu(0.30 - conf_map.float().mean())

        t_valid = target_mask[valid].float().clamp(0.0, 1.0)
        l_valid = anom_logits[valid].float()
        bce = F.binary_cross_entropy_with_logits(l_valid, t_valid)

        p_valid = anom_prob[valid].float()
        inter = (p_valid * t_valid).sum()
        dice = 1.0 - (2.0 * inter + 1.0) / (p_valid.sum() + t_valid.sum() + 1.0)
        spatial_loss = 0.65 * bce + 0.35 * dice

        conf_target = (1.0 - (p_valid.detach() - t_valid).abs()).clamp(0.0, 1.0)
        conf_mse = F.mse_loss(conf_map[valid].float(), conf_target)
        conf_floor = 0.1 * F.relu(0.30 - conf_map.float().mean())
        return spatial_loss, conf_mse + conf_floor

    def forward(
        self,
        outputs: Dict[str, object],
        labels: torch.Tensor,
        domain_labels: torch.Tensor,
        full_mask: torch.Tensor,
        face_mask: torch.Tensor,
        has_face: torch.Tensor,
        effort_orth: torch.Tensor,
        effort_ksv: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        assert isinstance(logits, torch.Tensor)
        logits_f = logits.float()
        ce = F.cross_entropy(logits_f, labels, reduction="none", label_smoothing=self.label_smoothing)
        with torch.no_grad():
            pt = torch.softmax(logits_f, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-4, 1.0)
        focal_cls = ((1.0 - pt).pow(self.focal_gamma) * ce).mean()

        full_sp, full_cf = self._masked_spatial_and_conf_loss(
            outputs.get("full_anomaly_logits"),  # type: ignore[arg-type]
            outputs.get("full_anomaly_map"),  # type: ignore[arg-type]
            outputs.get("full_confidence_map"),  # type: ignore[arg-type]
            full_mask,
        )
        face_sp, face_cf = self._masked_spatial_and_conf_loss(
            outputs.get("face_anomaly_logits"),  # type: ignore[arg-type]
            outputs.get("face_anomaly_map"),  # type: ignore[arg-type]
            outputs.get("face_confidence_map"),  # type: ignore[arg-type]
            face_mask,
            sample_active=has_face,
        )
        has_face_mask = (face_mask >= -0.5) & (has_face.view(-1, 1, 1, 1) > 0.5)
        if bool(has_face_mask.any().item()):
            spatial_loss = 0.5 * (full_sp + face_sp)
            conf_loss = 0.5 * (full_cf + face_cf)
        else:
            spatial_loss = full_sp
            conf_loss = full_cf

        domain_logits = outputs.get("domain_logits")
        if isinstance(domain_logits, torch.Tensor):
            domain_loss = F.cross_entropy(domain_logits.float(), domain_labels, label_smoothing=0.03)
        else:
            domain_loss = focal_cls.new_zeros(())

        orth_f = effort_orth.float()
        ksv_f = effort_ksv.float()
        total = (
            focal_cls
            + self.lambda_spatial * spatial_loss
            + self.lambda_conf * conf_loss
            + self.lambda_domain * domain_loss
            + self.lambda_orth * orth_f
            + self.lambda_ksv * ksv_f
        )
        stats = {
            "total": float(total.detach().item()),
            "cls": float(focal_cls.detach().item()),
            "spatial": float(spatial_loss.detach().item()),
            "conf": float(conf_loss.detach().item()),
            "domain": float(domain_loss.detach().item()),
            "orth": float(orth_f.detach().item()),
        }
        return total, stats


def build_v2_optimizer_and_scheduler(
    model: HybridForensicV2,
    total_optimizer_steps: int,
    lr_effort: float = 1e-4,
    lr_heads: float = 3e-4,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Create AdamW with separate Effort SVD vs Stem/Head parameter groups + Cosine Warmup."""
    effort_params: List[nn.Parameter] = []
    head_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            effort_params.append(param)
        else:
            head_params.append(param)

    param_groups: List[Dict[str, object]] = []
    if effort_params:
        param_groups.append({"params": effort_params, "lr": lr_effort, "weight_decay": weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr_heads, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups)
    total_steps = max(1, int(total_optimizer_steps))
    warmup_steps = max(1, min(total_steps // 4, int(round(total_steps * warmup_ratio))))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return optimizer, scheduler


def _unwrap_v2(model: nn.Module) -> HybridForensicV2:
    return model.module if isinstance(model, DDP) else model  # type: ignore[return-value]


def calibrate_temperature_on_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    max_iter: int = 60,
    lr: float = 0.05,
) -> Dict[str, float]:
    """Fit scalar temperature `T = exp(log_temp)` via LBFGS NLL minimization on validation logits."""
    logits_f = logits.detach().float().cpu()
    labels_l = labels.detach().long().cpu()
    if len(labels_l) == 0:
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0, "ece_before": 0.0, "ece_after": 0.0}

    with torch.no_grad():
        nll_before = float(F.cross_entropy(logits_f, labels_l).item())
        probs_before = torch.softmax(logits_f, dim=1)[:, REAL_INDEX].numpy()
        ece_before = compute_ece(labels_l.numpy(), probs_before)

    log_t = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")
    min_lt, max_lt = math.log(0.25), math.log(5.0)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t.clamp(min=min_lt, max=max_lt))
        loss = F.cross_entropy(logits_f / temp, labels_l)
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        best_temp = float(torch.exp(log_t.clamp(min=min_lt, max=max_lt)).item())
        scaled_logits = logits_f / best_temp
        nll_after = float(F.cross_entropy(scaled_logits, labels_l).item())
        probs_after = torch.softmax(scaled_logits, dim=1)[:, REAL_INDEX].numpy()
        ece_after = compute_ece(labels_l.numpy(), probs_after)

    return {
        "temperature": best_temp,
        "log_temperature": float(math.log(best_temp)),
        "nll_before": nll_before,
        "nll_after": nll_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
    }


def _metrics_from_rows(rows: Sequence[Tuple[int, float, float, float, str]]) -> Dict[str, float]:
    if not rows:
        return {"accuracy": 0.0, "real_recall": 0.0, "fake_recall": 0.0, "roc_auc": 0.0, "eer": 1.0, "ece": 0.0}
    labels_np = np.array([r[0] for r in rows], dtype=np.int64)
    real_probs_np = np.array([r[3] for r in rows], dtype=np.float64)
    metrics = compute_binary_metrics(labels_np, real_probs_np, threshold=0.5)
    metrics["ece"] = compute_ece(labels_np, real_probs_np)
    return metrics


@torch.no_grad()
def evaluate_v2_dataset_grouped(
    model: nn.Module,
    dataset: MultiSourceV2Dataset,
    device: torch.device,
    batch_size: int = 24,
    dctx: Optional[DistributedContext] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], torch.Tensor, torch.Tensor]:
    """Run sharded validation returning overall metrics, domain-grouped metrics, logits, and labels."""
    ctx = dctx or DistributedContext()
    model.eval()
    if ctx.is_distributed:
        local_indices = list(range(ctx.rank, len(dataset), ctx.world_size))
        eval_ds: torch.utils.data.Dataset[object] = Subset(dataset, local_indices)
    else:
        eval_ds = dataset

    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    local_rows: List[Tuple[int, float, float, float, str]] = []
    use_amp = device.type == "cuda"
    for batch in loader:
        full_t, face_t, has_face_t, labels_t, _dom_t, _fm, _cm, srcs = batch
        full_t = full_t.to(device, non_blocking=True)
        face_t = face_t.to(device, non_blocking=True)
        has_face_t = has_face_t.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(full_t, face_t, has_face_t)
        logits_cpu = out["logits"].detach().float().cpu()  # type: ignore[union-attr]
        probs_cpu = out["real_prob"].detach().float().cpu()  # type: ignore[union-attr]
        for l_val, l0, l1, rp, src_val in zip(
            labels_t.tolist(),
            logits_cpu[:, 0].tolist(),
            logits_cpu[:, 1].tolist(),
            probs_cpu.tolist(),
            srcs,
        ):
            local_rows.append((int(l_val), float(l0), float(l1), float(rp), str(src_val)))

    gathered = _all_gather_json_obj(local_rows, device, ctx)
    merged: List[Tuple[int, float, float, float, str]] = []
    for part in gathered:
        merged.extend(part)  # type: ignore[arg-type]

    if not merged:
        empty_m = {"accuracy": 0.0, "real_recall": 0.0, "fake_recall": 0.0, "roc_auc": 0.0, "eer": 1.0, "ece": 0.0}
        return empty_m, {}, torch.zeros((0, 2), dtype=torch.float32), torch.zeros((0,), dtype=torch.long)

    labels_np = np.array([r[0] for r in merged], dtype=np.int64)
    logits_t = torch.tensor([[r[1], r[2]] for r in merged], dtype=torch.float32)
    metrics = _metrics_from_rows(merged)

    face_rows = [r for r in merged if not r[4].startswith("full_synth")]
    synth_rows = [r for r in merged if r[4].startswith("full_synth")]
    groups: Dict[str, Dict[str, float]] = {}
    if face_rows:
        groups["face_domain"] = _metrics_from_rows(face_rows)
    if synth_rows:
        groups["full_synth"] = _metrics_from_rows(synth_rows)

    return metrics, groups, logits_t, torch.from_numpy(labels_np)


@torch.no_grad()
def evaluate_v2_dataset(
    model: nn.Module,
    dataset: MultiSourceV2Dataset,
    device: torch.device,
    batch_size: int = 24,
    dctx: Optional[DistributedContext] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """Run sharded validation across 1 or N GPUs and return `(metrics, all_logits_cpu, all_labels_cpu)`."""
    metrics, _groups, logits_t, labels_t = evaluate_v2_dataset_grouped(
        model,
        dataset,
        device=device,
        batch_size=batch_size,
        dctx=dctx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return metrics, logits_t, labels_t


def _split_forgerynet_train_vs_holdout(
    fnet_train: List[V2SampleRecord],
    max_val_holdout: int = 400,
    seed: int = 42,
) -> Tuple[List[V2SampleRecord], List[V2SampleRecord]]:
    """Split ~10% of ForgeryNet training identities out for validation so official OOD `val/test` stays untouched."""
    if not fnet_train:
        return [], []
    groups = sorted({r.group_id for r in fnet_train})
    rng = random.Random(seed)
    rng.shuffle(groups)
    holdout_n = max(1, len(groups) // 10)
    holdout_groups = set(groups[:holdout_n])

    tr: List[V2SampleRecord] = []
    va: List[V2SampleRecord] = []
    for rec in fnet_train:
        if rec.group_id in holdout_groups:
            va.append(rec)
        else:
            tr.append(rec)

    if len(va) > max_val_holdout:
        rng.shuffle(va)
        reals = [r for r in va if r.label == REAL_INDEX][: max_val_holdout // 2]
        fakes = [r for r in va if r.label == FAKE_INDEX][: max_val_holdout // 2]
        va = reals + fakes
    return tr, va


def _subsample_balanced(records: Sequence[V2SampleRecord], max_total: int, seed: int = 42) -> List[V2SampleRecord]:
    if len(records) <= max_total:
        return list(records)
    rng = random.Random(seed)
    reals = [r for r in records if r.label == REAL_INDEX]
    fakes = [r for r in records if r.label == FAKE_INDEX]
    rng.shuffle(reals)
    rng.shuffle(fakes)
    half = max_total // 2
    return reals[: min(len(reals), half)] + fakes[: min(len(fakes), half)]


def build_v2_model_from_config(cfg: Dict[str, object], pretrained_backbone: bool = True) -> HybridForensicV2:
    """Instantiate `HybridForensicV2` from a config dictionary (shared with evaluator)."""
    return HybridForensicV2(
        dino_img_size=int(cfg.get("dino_img_size", 336)),
        native_img_size=int(cfg.get("native_img_size", 448)),
        early_effort_rank=int(cfg.get("early_effort_rank", 2)),
        late_effort_rank=int(cfg.get("late_effort_rank", 4)),
        effort_split_block=int(cfg.get("effort_split_block", 12)),
        texture_block_index=int(cfg.get("texture_block_index", 11)),
        enable_spectral_noise=bool(cfg.get("enable_spectral_noise", True)),
        enable_conf_pooling=bool(cfg.get("enable_conf_pooling", True)),
        enable_domain_head=bool(cfg.get("enable_domain_head", True)),
        use_grad_checkpointing=bool(cfg.get("use_grad_checkpointing", True)),
        dropout=float(cfg.get("dropout", 0.25)),
        pretrained_backbone=pretrained_backbone,
    )


def save_v2_checkpoint(
    path: str,
    model: HybridForensicV2,
    cfg: Dict[str, object],
    epoch: int,
    global_steps_done: int,
    best_robust_score: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> None:
    payload: Dict[str, object] = {
        "arch": "HybridForensicV2",
        "model_state": model.state_dict(),
        "config": dict(cfg),
        "epoch": int(epoch),
        "global_steps_done": int(global_steps_done),
        "best_robust_score": float(best_robust_score),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state"] = scaler.state_dict()
    atomic_torch_save(path, payload)


def train_v2_pipeline(args: argparse.Namespace) -> None:
    configure_local_safety(2)
    cfg = dict(V2_DEFAULT_CONFIG)
    cfg["epochs"] = int(args.epochs)
    cfg["epoch_batches"] = int(args.epoch_batches)
    cfg["batch_size_per_gpu"] = int(args.batch_size)
    cfg["sbi_ratio"] = float(args.sbi_ratio)
    cfg["forgerynet_ratio"] = float(args.forgerynet_ratio)
    cfg["full_synth_ratio"] = float(args.full_synth_ratio)
    cfg["lr_effort"] = float(args.lr_effort)
    cfg["lr_heads"] = float(args.lr_heads)
    cfg["max_session_hours"] = float(args.max_session_hours)
    cfg["enable_spectral_noise"] = not bool(args.disable_spectral_noise)
    cfg["enable_conf_pooling"] = not bool(args.disable_conf_pooling)
    cfg["enable_domain_head"] = not bool(args.disable_domain_head)
    cfg["use_grad_checkpointing"] = not bool(args.disable_grad_checkpointing)

    dctx = setup_distributed(timeout_minutes=int(cfg["ddp_timeout_minutes"]))
    device = (
        torch.device(f"cuda:{dctx.local_rank}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    seed = int(cfg["seed"])
    random.seed(seed + dctx.rank)
    np.random.seed(seed + dctx.rank)
    torch.manual_seed(seed + dctx.rank)

    session_start = time.time()
    max_seconds = float(cfg["max_session_hours"]) * 3600.0
    working_dir = args.working_dir
    if _is_main(dctx):
        os.makedirs(working_dir, exist_ok=True)
    _barrier(dctx)

    # 1. Load Zero-Leakage FF++ Caches (`c0+c23+c40`); Rank 0 unpacks any `.tar` first to prevent race
    if _is_main(dctx):
        ffpp_splits = load_ffpp_v2_records(
            data_root=args.ffpp_data_root,
            cache_root=args.cache_root,
            search_dirs=args.cache_search_dirs,
            splits=("train", "val"),
        )
    _barrier(dctx)
    if not _is_main(dctx):
        ffpp_splits = load_ffpp_v2_records(
            data_root=args.ffpp_data_root,
            cache_root=args.cache_root,
            search_dirs=args.cache_search_dirs,
            splits=("train", "val"),
        )
    _barrier(dctx)
    ff_train = ffpp_splits.get("train", [])
    ff_val_all = ffpp_splits.get("val", [])
    ff_val: List[V2SampleRecord] = []
    for tier_name in ("c0", "c23", "c40"):
        tier_rows = [r for r in ff_val_all if r.tier == tier_name]
        ff_val.extend(_subsample_balanced(tier_rows, int(cfg["max_val_ffpp_per_tier"]), seed=seed))

    # 2. Load Split-Isolated ForgeryNet (`train` only -> never touches official OOD `val/test`)
    fnet_train: List[V2SampleRecord] = []
    fnet_holdout_val: List[V2SampleRecord] = []
    if args.forgerynet_root and os.path.isdir(args.forgerynet_root):
        raw_fnet_tr = load_forgerynet_v2_records(
            root=args.forgerynet_root,
            allowed_splits=("train",),
            max_per_class=int(cfg["max_fnet_train_per_class"]),
            seed=seed,
        )
        fnet_train, fnet_holdout_val = _split_forgerynet_train_vs_holdout(
            raw_fnet_tr, max_val_holdout=int(cfg["max_val_fnet_holdout"]), seed=seed
        )

    # 3. Optional Phase-2 Full-Synthetic AI Datasets (`DeepDetect-2025 / AI-vs-Human / AIGCTrace-Mix / GenImage`)
    synth_roots: List[str] = []
    for cand_r in [args.full_synth_root] + list(getattr(args, "full_synth_roots", []) or []):
        if cand_r and os.path.isdir(cand_r) and os.path.abspath(cand_r) not in {os.path.abspath(x) for x in synth_roots}:
            synth_roots.append(cand_r)

    z_mode = str(getattr(args, "full_synth_zero_is_real", "auto")).lower()
    zero_is_real_opt: Optional[bool] = True if z_mode == "true" else (False if z_mode == "false" else None)

    synth_train: List[V2SampleRecord] = []
    synth_val: List[V2SampleRecord] = []
    if synth_roots:
        synth_train, synth_val = prepare_full_synth_splits(
            synth_roots,
            max_train_per_root=int(args.max_synth_train_per_root),
            max_val_total=int(args.max_synth_val),
            seed=seed,
            numeric_zero_is_real=zero_is_real_opt,
        )

    # 4. Build/Reuse Lightweight Writable Face Box Cache in `working_dir` (never write to read-only `/kaggle/input`)
    box_cache_path = os.path.join(working_dir, "v2_face_boxes_cache.json")
    seed_box_cache: Optional[str] = None
    if args.face_box_cache and os.path.isfile(args.face_box_cache):
        seed_box_cache = args.face_box_cache
    elif args.resume_from and os.path.isfile(args.resume_from):
        cand_boxes = os.path.join(os.path.dirname(args.resume_from), "v2_face_boxes_cache.json")
        if os.path.isfile(cand_boxes):
            seed_box_cache = cand_boxes
    elif args.init_weights_from and os.path.isfile(args.init_weights_from):
        cand_boxes = os.path.join(os.path.dirname(args.init_weights_from), "v2_face_boxes_cache.json")
        if os.path.isfile(cand_boxes):
            seed_box_cache = cand_boxes

    if (
        _is_main(dctx)
        and seed_box_cache is not None
        and not os.path.isfile(box_cache_path)
        and os.path.abspath(seed_box_cache) != os.path.abspath(box_cache_path)
    ):
        shutil.copy2(seed_box_cache, box_cache_path)
        print(f"[FaceBoxCache] Seeded writable box cache from {seed_box_cache}", flush=True)
    _barrier(dctx)

    c0_real_train = [r for r in ff_train if r.tier == "c0" and r.label == REAL_INDEX]
    synth_scan_list: List[V2SampleRecord] = []
    if args.scan_synth_face_boxes and (synth_train or synth_val):
        synth_scan_list = list(synth_val) + _stratified_balance_records(
            synth_train, max_total=int(args.max_synth_face_scan), seed=seed + 55
        )
    need_box_records = fnet_train + fnet_holdout_val + c0_real_train + synth_scan_list
    if need_box_records and not args.skip_face_box_scan:
        ext = PortraitSafeFaceExtractor(device=device)
        ensure_face_box_cache(
            need_box_records,
            cache_json_path=box_cache_path,
            device=device,
            extractor=ext,
            rank=dctx.rank,
            world_size=dctx.world_size,
        )
        del ext
    elif need_box_records and os.path.isfile(box_cache_path):
        # Populate existing boxes silently without running MTCNN when `--skip-face-box-scan` is passed
        ensure_face_box_cache(
            need_box_records,
            cache_json_path=box_cache_path,
            device=None,
            extractor=None,
            rank=dctx.rank,
            world_size=dctx.world_size,
        )

    # Give FF++ cached Real/Fake pairs `has_face=True` and keep SBI strictly on records with verified boxes
    all_train = ff_train + fnet_train + synth_train
    all_val = ff_val + fnet_holdout_val + synth_val
    if not all_train or not all_val:
        raise RuntimeError(f"Insufficient V2 dataset records: train={len(all_train)}, val={len(all_val)}")

    if _is_main(dctx):
        print(
            f"[V2 Data] train={len(all_train)} (ffpp={len(ff_train)}, fnet={len(fnet_train)}, synth={len(synth_train)}) "
            f"| val={len(all_val)} (ffpp={len(ff_val)}, fnet_holdout={len(fnet_holdout_val)}, synth={len(synth_val)})",
            flush=True,
        )

    # 5. Build Model (Rank 0 populates HF Hub cache first to avoid DDP download collisions) & Wrap in DDP
    if not _is_main(dctx):
        _barrier(dctx)
    base_model = build_v2_model_from_config(cfg, pretrained_backbone=not args.no_pretrained).to(device)
    if _is_main(dctx):
        _barrier(dctx)
    _barrier(dctx)
    if args.init_weights_from and os.path.isfile(args.init_weights_from):
        ckpt_init = torch.load(args.init_weights_from, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ckpt_init["model_state"], strict=True)
        with torch.no_grad():
            base_model.log_temperature.zero_()
        if _is_main(dctx):
            print(f"[V2 Series Init] Loaded weights (strict=True) from {args.init_weights_from}", flush=True)

    if _is_main(dctx):
        tot_p = sum(p.numel() for p in base_model.parameters())
        tr_p = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
        print(f"[V2 Model] HybridForensicV2 ready | total={tot_p:,} | trainable={tr_p:,}", flush=True)

    model: nn.Module = (
        DDP(
            base_model,
            device_ids=[dctx.local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        if dctx.is_distributed
        else base_model
    )

    grad_accum = max(1, int(math.ceil(int(cfg["target_global_batch"]) / max(1, int(cfg["batch_size_per_gpu"]) * dctx.world_size))))
    epoch_batches = int(cfg["epoch_batches"])
    steps_per_epoch = max(1, epoch_batches // (dctx.world_size * grad_accum))
    total_opt_steps = int(cfg["epochs"]) * steps_per_epoch

    optimizer, scheduler = build_v2_optimizer_and_scheduler(
        _unwrap_v2(model),
        total_optimizer_steps=total_opt_steps,
        lr_effort=float(cfg["lr_effort"]),
        lr_heads=float(cfg["lr_heads"]),
        weight_decay=float(cfg["weight_decay"]),
        warmup_ratio=float(cfg["warmup_ratio"]),
        min_lr_ratio=float(cfg["min_lr_ratio"]),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = ForensicV2Loss(
        focal_gamma=float(cfg["focal_gamma"]),
        label_smoothing=float(cfg["label_smoothing"]),
        lambda_spatial=float(cfg["lambda_spatial"]),
        lambda_conf=float(cfg["lambda_conf"]),
        lambda_domain=float(cfg["lambda_domain"]),
        lambda_orth=float(cfg["lambda_orth"]),
        lambda_ksv=float(cfg["lambda_ksv"]),
    )

    start_epoch = 0
    resume_global_step = 0
    best_robust_score = -1.0
    history: List[Dict[str, object]] = []

    if args.resume_from and os.path.isfile(args.resume_from):
        snap = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        _unwrap_v2(model).load_state_dict(snap["model_state"], strict=True)
        if "optimizer_state" in snap:
            optimizer.load_state_dict(snap["optimizer_state"])
        if "scheduler_state" in snap:
            scheduler.load_state_dict(snap["scheduler_state"])
        if "scaler_state" in snap:
            scaler.load_state_dict(snap["scaler_state"])
        start_epoch = int(snap.get("epoch", 0))
        resume_global_step = int(snap.get("global_steps_done", 0))
        best_robust_score = float(snap.get("best_robust_score", -1.0))
        hist_path = os.path.join(os.path.dirname(args.resume_from), "history_v2.json")
        if os.path.isfile(hist_path):
            with open(hist_path, "r", encoding="utf-8") as hf:
                history = json.load(hf)
        if _is_main(dctx):
            print(
                f"[V2 Resume] Loaded {args.resume_from} -> epoch={start_epoch}, global_steps_done={resume_global_step}, best={best_robust_score:.4f}",
                flush=True,
            )

    num_workers, pin_mem = _resolve_dataloader_workers(args.num_workers, dctx, device)
    train_ds = MultiSourceV2Dataset(
        all_train,
        native_size=int(cfg["native_img_size"]),
        training=True,
        launder_prob=float(cfg["launder_prob"]),
        seed=seed,
    )
    val_clean_ds = MultiSourceV2Dataset(
        all_val,
        native_size=int(cfg["native_img_size"]),
        training=False,
        fixed_val_launder=False,
        seed=seed,
    )
    val_launder_ds = MultiSourceV2Dataset(
        all_val,
        native_size=int(cfg["native_img_size"]),
        training=False,
        fixed_val_launder=True,
        seed=seed,
    )

    sampler = MultiSourceV2Sampler(
        all_train,
        batch_size=int(cfg["batch_size_per_gpu"]),
        epoch_batches=epoch_batches,
        sbi_ratio=float(cfg["sbi_ratio"]),
        forgerynet_ratio=float(cfg["forgerynet_ratio"]),
        full_synth_ratio=float(cfg["full_synth_ratio"]),
        seed=seed,
        epoch=start_epoch,
        start_step=resume_global_step,
        world_size=dctx.world_size,
        rank=dctx.rank,
    )

    best_ckpt_path = os.path.join(working_dir, "best_v2_robust.pth")
    recovery_path = os.path.join(working_dir, "latest_recovery_v2.pth")
    history_path = os.path.join(working_dir, "history_v2.json")

    for epoch in range(start_epoch, int(cfg["epochs"])):
        ep_start_step = resume_global_step if epoch == start_epoch else 0
        train_ds.set_epoch(epoch)
        sampler.set_epoch_and_step(epoch, start_step=ep_start_step)
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        local_batches = len(loader)
        running_stats: Dict[str, float] = {}
        stat_count = 0
        should_stop = False

        if _is_main(dctx):
            print(
                f"[V2 Train] Epoch {epoch + 1}/{cfg['epochs']} | local_steps={local_batches} | start_global_step={ep_start_step} | workers={num_workers}",
                flush=True,
            )

        for local_i, batch in enumerate(loader, start=1):
            full_t, face_t, has_face_t, labels_t, dom_t, full_m, face_m, _srcs = batch
            full_t = full_t.to(device, non_blocking=True)
            face_t = face_t.to(device, non_blocking=True)
            has_face_t = has_face_t.to(device, non_blocking=True)
            labels_t = labels_t.to(device, non_blocking=True)
            dom_t = dom_t.to(device, non_blocking=True)
            full_m = full_m.to(device, non_blocking=True)
            face_m = face_m.to(device, non_blocking=True)

            is_accum_step = (local_i % grad_accum == 0) or (local_i == local_batches)
            sync_ctx = (
                model.no_sync()
                if (isinstance(model, DDP) and not is_accum_step)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    out = model(full_t, face_t, has_face_t)
                    l_orth, l_ksv = _unwrap_v2(model).compute_effort_regularization()
                    loss, step_stats = criterion(
                        out, labels_t, dom_t, full_m, face_m, has_face_t, l_orth, l_ksv
                    )
                    scaled_loss = loss / float(grad_accum)
                scaler.scale(scaled_loss).backward()

            if is_accum_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=2.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            for k, v in step_stats.items():
                running_stats[k] = running_stats.get(k, 0.0) + v
            stat_count += 1
            global_done = ep_start_step + local_i * dctx.world_size

            if _is_main(dctx) and (local_i % int(cfg["log_every"]) == 0 or local_i == local_batches):
                avg_s = {k: v / max(1, stat_count) for k, v in running_stats.items()}
                elapsed_m = (time.time() - session_start) / 60.0
                print(
                    f"[Ep {epoch + 1}/{cfg['epochs']} | gstep {global_done}] "
                    f"tot={avg_s['total']:.4f} cls={avg_s['cls']:.4f} sp={avg_s['spatial']:.4f} "
                    f"cf={avg_s['conf']:.4f} dom={avg_s['domain']:.4f} | t={elapsed_m:.1f}m",
                    flush=True,
                )

            if (local_i % max(1, int(cfg["save_every_steps"]) // max(1, dctx.world_size))) == 0:
                if _is_main(dctx):
                    save_v2_checkpoint(
                        recovery_path,
                        _unwrap_v2(model),
                        cfg,
                        epoch=epoch,
                        global_steps_done=global_done,
                        best_robust_score=best_robust_score,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                    )
                _barrier(dctx)

            # Time-limit check agreed across DDP ranks
            near_limit = 1 if (time.time() - session_start) >= max_seconds else 0
            agreed_stop, _ = _bcast_int_pair(near_limit, 0, device, dctx)
            if agreed_stop == 1:
                if _is_main(dctx):
                    save_v2_checkpoint(
                        recovery_path,
                        _unwrap_v2(model),
                        cfg,
                        epoch=epoch,
                        global_steps_done=global_done,
                        best_robust_score=best_robust_score,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                    )
                    print(f"[V2 Safety Stop] Reached max_session_hours at epoch={epoch+1} gstep={global_done}.", flush=True)
                _barrier(dctx)
                should_stop = True
                break

        if should_stop:
            break

        # End-of-Epoch Dual Validation (`clean` [broken down by Face vs Full-AI] + `laundered`)
        val_clean_m, val_clean_groups, val_clean_logits, val_clean_labels = evaluate_v2_dataset_grouped(
            model, val_clean_ds, device, batch_size=int(cfg["val_batch_size"]), dctx=dctx, num_workers=num_workers, pin_memory=pin_mem
        )
        val_laun_m, _val_laun_groups, val_laun_logits, val_laun_labels = evaluate_v2_dataset_grouped(
            model, val_launder_ds, device, batch_size=int(cfg["val_batch_size"]), dctx=dctx, num_workers=num_workers, pin_memory=pin_mem
        )
        if "face_domain" in val_clean_groups and "full_synth" in val_clean_groups:
            fc_auc = val_clean_groups["face_domain"]["roc_auc"]
            sy_auc = val_clean_groups["full_synth"]["roc_auc"]
            robust_score = 0.35 * fc_auc + 0.35 * sy_auc + 0.30 * val_laun_m["roc_auc"]
        else:
            robust_score = 0.5 * val_clean_m["roc_auc"] + 0.5 * val_laun_m["roc_auc"]

        if _is_main(dctx):
            row_hist = {
                "epoch": epoch + 1,
                "robust_score": robust_score,
                "val_clean": val_clean_m,
                "val_clean_groups": val_clean_groups,
                "val_laundered": val_laun_m,
            }
            history.append(row_hist)
            atomic_json_save(history_path, history)
            group_msg = ""
            if "face_domain" in val_clean_groups and "full_synth" in val_clean_groups:
                fm = val_clean_groups["face_domain"]
                sm = val_clean_groups["full_synth"]
                group_msg = (
                    f" [face={fm['roc_auc']:.4f}/acc={fm['accuracy']:.4f}, "
                    f"synth={sm['roc_auc']:.4f}/acc={sm['accuracy']:.4f}]"
                )
            print(
                f"[Val Ep {epoch + 1}] clean(AUC={val_clean_m['roc_auc']:.4f}, Acc@0.5={val_clean_m['accuracy']:.4f}, ECE={val_clean_m['ece']:.4f}){group_msg} "
                f"| launder(AUC={val_laun_m['roc_auc']:.4f}, Acc@0.5={val_laun_m['accuracy']:.4f}) | robust={robust_score:.4f}",
                flush=True,
            )
            if robust_score > best_robust_score:
                best_robust_score = robust_score
                save_v2_checkpoint(
                    best_ckpt_path,
                    _unwrap_v2(model),
                    cfg,
                    epoch=epoch + 1,
                    global_steps_done=0,
                    best_robust_score=best_robust_score,
                )
                print(f"[Checkpoint] New best_v2_robust.pth saved (score={best_robust_score:.4f})", flush=True)

            # Fit Temperature Calibration after epoch on validation logits for immediate inspection
            pooled_logits = torch.cat([val_clean_logits, val_laun_logits], dim=0)
            pooled_labels = torch.cat([val_clean_labels, val_laun_labels], dim=0)
            cal_info = calibrate_temperature_on_logits(pooled_logits, pooled_labels)
            if abs(robust_score - best_robust_score) < 1e-8:
                # Store calibrated temperature inside best_v2_robust.pth!
                raw_m = _unwrap_v2(model)
                with torch.no_grad():
                    raw_m.log_temperature.fill_(cal_info["log_temperature"])
                save_v2_checkpoint(
                    best_ckpt_path,
                    raw_m,
                    cfg,
                    epoch=epoch + 1,
                    global_steps_done=0,
                    best_robust_score=best_robust_score,
                )
                atomic_json_save(os.path.join(working_dir, "temperature_calibration.json"), cal_info)
                print(
                    f"[Calibration] Best ckpt T={cal_info['temperature']:.4f} | NLL {cal_info['nll_before']:.4f}->{cal_info['nll_after']:.4f} | ECE {cal_info['ece_before']:.4f}->{cal_info['ece_after']:.4f}",
                    flush=True,
                )
            with torch.no_grad():
                _unwrap_v2(model).log_temperature.zero_()
            save_v2_checkpoint(
                recovery_path,
                _unwrap_v2(model),
                cfg,
                epoch=epoch + 1,
                global_steps_done=0,
                best_robust_score=best_robust_score,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )

        with torch.no_grad():
            _unwrap_v2(model).log_temperature.zero_()
        _barrier(dctx)
        resume_global_step = 0

    cleanup_distributed(dctx)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HybridForensicV2 on Dual-GPU DDP.")
    p.add_argument("--ffpp-data-root", default="/kaggle/input/datasets/ramsaikoravi/ffpp-c0-gold-standard-benchmark")
    p.add_argument("--forgerynet-root", default="/kaggle/input/datasets/ramsaikoravi/forgerynet-gold-standard-benchmark")
    p.add_argument("--full-synth-root", default="")
    p.add_argument("--full-synth-roots", nargs="*", default=[])
    p.add_argument("--max-synth-train-per-root", type=int, default=16000)
    p.add_argument("--max-synth-val", type=int, default=800)
    p.add_argument("--scan-synth-face-boxes", action="store_true")
    p.add_argument("--max-synth-face-scan", type=int, default=14000)
    p.add_argument("--full-synth-zero-is-real", choices=("auto", "true", "false"), default="auto")
    p.add_argument("--cache-root", default="/kaggle/tmp/ffpp_cache")
    p.add_argument("--cache-search-dirs", nargs="+", default=["/kaggle/input"])
    p.add_argument("--face-box-cache", default="")
    p.add_argument("--skip-face-box-scan", action="store_true")
    p.add_argument("--working-dir", default="/kaggle/working/v2_run")
    p.add_argument("--resume-from", default="")
    p.add_argument("--init-weights-from", default="")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--epoch-batches", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--sbi-ratio", type=float, default=0.20)
    p.add_argument("--forgerynet-ratio", type=float, default=0.35)
    p.add_argument("--full-synth-ratio", type=float, default=0.0)
    p.add_argument("--lr-effort", type=float, default=1e-4)
    p.add_argument("--lr-heads", type=float, default=3e-4)
    p.add_argument("--max-session-hours", type=float, default=8.5)
    p.add_argument("--num-workers", default="auto")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--disable-spectral-noise", action="store_true")
    p.add_argument("--disable-conf-pooling", action="store_true")
    p.add_argument("--disable-domain-head", action="store_true")
    p.add_argument("--disable-grad-checkpointing", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    train_v2_pipeline(parse_args())
