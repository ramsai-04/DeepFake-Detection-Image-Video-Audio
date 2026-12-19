"""Crash-Proof Sequential (`c0 -> c23 -> c40`) Kaggle Trainer for FF++.

Features built for multi-day high-accuracy Kaggle runs:
1. Canonical `FAKE = 0`, `REAL = 1` labels verified against `manifest.csv`.
2. Leakage Audit Gate verifying 0% actor overlap before extracting or training.
3. `1:5` Actor-Matched Balanced Batches (`c0` -> `c23` + 15% replay -> `c40` + 15% replay).
4. Gradient checkpointing option on `DINOv2` + `Effort` SVD + `Multi-Spot` (`M=4`, `RIL`, `AGDA`).
5. 4-Layer Crash Protection:
   - Run via Kaggle `Save & Run All (Commit)` (immune to local power/internet cuts).
   - Atomic step-level checkpoints (`.tmp -> os.replace()`) every `save_every_n_steps` batches.
   - Safe JSON recovery bookmark (`latest_recovery_meta.json`) + `weights_only=True` tensor file
     so mid-epoch resume skips already-completed steps with deterministic batch order.
   - Built-in `8.5`-hour auto-stop timer cleanly exits before Kaggle's 9-12h hard kill.
   - Optional private Kaggle Dataset version backup via Kaggle Secrets.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import datetime
import json
import os
import random
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from ffpp_stream_builder import (
    ActorMatched1to5BatchSampler,
    FAKE_METHODS,
    FFPPStreamDataset,
    TIERS,
    audit_zero_actor_leakage,
    build_lossless_tier_cache,
)
from image_deepfake_model import (
    DualViewDeepfakeDetector,
    DualViewGradCAMExplainer,
    FAKE_INDEX,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
    RegionalIndependenceLoss,
    apply_agda,
    configure_local_safety,
    overlay_heatmap_on_pil,
)


TRAIN_CONFIG: Dict[str, object] = {
    "data_root": "/kaggle/input/ffpp-c0-gold-standard-benchmark",
    "cache_root": "/kaggle/tmp/ffpp_cache",  # Keeps tens of thousands of PNGs out of /kaggle/working
    "cache_search_dirs": ["/kaggle/input", "/kaggle/working/ffpp_cache"],
    "working_dir": "/kaggle/working/ffpp_run",
    "resume_from_dir": None,  # Point to prior Kaggle Commit input dir when chaining runs
    "tiers": ["c0", "c23", "c40"],
    "frames_per_tier": {
        "c0": (25, 5),   # 25 Real : 5 Fake per method (50% / 50% balance)
        "c23": (15, 3),  # 15 Real : 3 Fake per method
        "c40": (15, 3),  # 15 Real : 3 Fake per method
    },
    "replay_ratio": 0.15,
    "epochs_per_tier": {"c0": 15, "c23": 12, "c40": 12},
    "slots_per_batch": 1,  # 1 actor slot per GPU = 5 Real + 5 Fake = 10 items
    "target_effective_slots": 2,  # 2 slots total per optimizer update (= 20 items: 10*2 on 1 GPU, 2*10 on 2 GPUs)
    "grad_accum_steps": "auto",  # Resolves to 2 on 1 GPU, 1 on 2 GPUs for identical update math
    "val_batch_size": 32,
    "num_workers": "auto",  # Safe /dev/shm guard: 1 worker/rank if /dev/shm >= 1.5 GiB, else 0
    "png_compress_level": 3,
    "img_size": 336,
    "effort_residual_rank": 1,
    "num_spots": 4,
    "use_grad_checkpointing": True,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "lambda_orth": 0.1,
    "lambda_ksv": 0.01,
    "lambda_ril": 0.5,
    "use_agda": True,
    "agda_probability": 0.5,
    "seed": 42,
    "log_every_n_steps": 25,
    "save_every_n_steps": 100,  # Global slots cadence (every 100 slots regardless of world_size)
    "max_session_hours": 8.5,  # Clean auto-stop before Kaggle's 9-12h hard cutoff
    "ddp_timeout_minutes": 180,  # 3h timeout so Rank 1 waits safely during Rank 0 cache/tar work
    "backup_dataset_slug": None,  # Optional private Kaggle dataset e.g. "user/ffpp-ckpt-private"
    "gradcam_samples_per_tier": 6,
}


@dataclass
class DistributedContext:
    """Holds DDP rank metadata for both single-process and `torchrun` multi-GPU runs."""

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False
    owns_process_group: bool = False


def setup_distributed(timeout_minutes: int = 180) -> DistributedContext:
    """Initialize DDP cleanly when launched via `torchrun`, else return single-GPU context."""
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world <= 1 or "RANK" not in os.environ:
        return DistributedContext(
            rank=0, local_rank=0, world_size=1, is_distributed=False, owns_process_group=False
        )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    # Set Kaggle virtualized dual-T4 NCCL guards before `init_process_group`
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")

    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_cuda = visible_gpus > 0
    if use_cuda:
        if local_rank >= visible_gpus:
            raise RuntimeError(
                f"DDP requested WORLD_SIZE={env_world} (local_rank={local_rank}), "
                f"but only {visible_gpus} CUDA GPU(s) detected. Use Kaggle GPU T4 x2 or 1-GPU mode."
            )
        torch.cuda.set_device(local_rank)

    owns_pg = False
    if not dist.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=max(10, int(timeout_minutes))),
        )
        owns_pg = True

    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        is_distributed=True,
        owns_process_group=owns_pg,
    )


def cleanup_distributed(dctx: DistributedContext) -> None:
    if dctx.owns_process_group and dist.is_initialized():
        dist.destroy_process_group()


def _is_main(dctx: DistributedContext) -> bool:
    return dctx.rank == 0


def _barrier(dctx: DistributedContext) -> None:
    if dctx.is_distributed:
        dist.barrier()


def _unwrap_model(model: nn.Module) -> DualViewDeepfakeDetector:
    raw = model.module if isinstance(model, DDP) else model
    return raw  # type: ignore[return-value]


def _bcast_int_pair(
    val1: int, val2: int, device: torch.device, dctx: DistributedContext
) -> Tuple[int, int]:
    if not dctx.is_distributed:
        return val1, val2
    tensor = torch.tensor([val1, val2], dtype=torch.long, device=device)
    dist.broadcast(tensor, src=0)
    return int(tensor[0].item()), int(tensor[1].item())


def _broadcast_json_obj(
    obj: object, device: torch.device, dctx: DistributedContext
) -> object:
    if not dctx.is_distributed:
        return obj
    raw_bytes = json.dumps(obj).encode("utf-8") if dctx.rank == 0 else b""
    len_t = torch.tensor([len(raw_bytes)], dtype=torch.long, device=device)
    dist.broadcast(len_t, src=0)
    n = int(len_t.item())
    if n == 0:
        return None
    if dctx.rank == 0:
        buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(device)
    else:
        buf = torch.empty(n, dtype=torch.uint8, device=device)
    dist.broadcast(buf, src=0)
    return json.loads(buf.cpu().numpy().tobytes().decode("utf-8"))


def _all_gather_json_obj(
    local_obj: object, device: torch.device, dctx: DistributedContext
) -> List[object]:
    if not dctx.is_distributed:
        return [local_obj]
    raw_bytes = json.dumps(local_obj).encode("utf-8")
    local_len = len(raw_bytes)
    len_t = torch.tensor([local_len], dtype=torch.long, device=device)
    all_lens_t = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(dctx.world_size)]
    dist.all_gather(all_lens_t, len_t)
    lengths = [int(t.item()) for t in all_lens_t]
    max_len = max(1, max(lengths))

    send_buf = torch.zeros(max_len, dtype=torch.uint8, device=device)
    if local_len > 0:
        send_buf[:local_len] = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).to(device)
    recv_bufs = [torch.zeros(max_len, dtype=torch.uint8, device=device) for _ in range(dctx.world_size)]
    dist.all_gather(recv_bufs, send_buf)

    gathered: List[object] = []
    for r_idx, r_len in enumerate(lengths):
        if r_len <= 0:
            continue
        raw = recv_bufs[r_idx][:r_len].cpu().numpy().tobytes().decode("utf-8")
        gathered.append(json.loads(raw))
    return gathered


def _resolve_dataloader_workers(
    cfg_workers: object, dctx: DistributedContext, device: torch.device
) -> Tuple[int, bool]:
    """Choose safe `(num_workers, pin_memory)` respecting `/dev/shm` container limits."""
    use_pin = device.type == "cuda"
    if isinstance(cfg_workers, int):
        return max(0, int(cfg_workers)), use_pin
    if isinstance(cfg_workers, str) and cfg_workers.strip().isdigit():
        return max(0, int(cfg_workers.strip())), use_pin

    # "auto": prevent SIGBUS Bus errors inside low-/dev/shm containers (e.g. Docker 64 MB)
    if sys.platform.startswith("linux") and os.path.isdir("/dev/shm"):
        try:
            free_bytes = shutil.disk_usage("/dev/shm").free
            min_required = int(1.5 * (1024 ** 3))
            if free_bytes >= min_required:
                # 1 worker per GPU rank keeps total workers within Kaggle's 4 vCPU ceiling
                return 1, use_pin
        except OSError:
            pass
    return 0, False


def _resolve_grad_accum(cfg: Dict[str, object], dctx: DistributedContext) -> int:
    raw = cfg.get("grad_accum_steps", "auto")
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        target_slots = max(1, int(cfg.get("target_effective_slots", 2)))
        slots_per_batch = max(1, int(cfg["slots_per_batch"]))
        global_slots_per_step = slots_per_batch * dctx.world_size
        return max(1, (target_slots + global_slots_per_step - 1) // global_slots_per_step)
    return max(1, int(raw))  # type: ignore[arg-type]


def atomic_json_save(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def atomic_torch_save(path: str, state_dict: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(state_dict, tmp_path)
    os.replace(tmp_path, path)


def _compute_roc_arrays(
    labels: np.ndarray, real_probs: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute sorted scores alongside ROC `tpr`, `fpr`, `fnr` arrays (`FAKE=0, REAL=1`)."""
    real_mask = labels == REAL_INDEX
    fake_mask = labels == FAKE_INDEX
    n_pos = int(real_mask.sum())
    n_neg = int(fake_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return np.array([], dtype=np.float64), np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])

    order = np.argsort(-real_probs)
    sorted_scores = real_probs[order].astype(np.float64)
    sorted_labels = labels[order]
    tps = np.cumsum(sorted_labels == REAL_INDEX).astype(np.float64)
    fps = np.cumsum(sorted_labels == FAKE_INDEX).astype(np.float64)

    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    fnr = 1.0 - tpr
    return sorted_scores, tpr, fpr, fnr


def find_eer_threshold(labels: np.ndarray, real_probs: np.ndarray) -> float:
    """Return validation probability cutoff where False Positive Rate meets False Negative Rate."""
    if len(labels) == 0:
        return 0.5
    sorted_scores, _tpr, fpr, fnr = _compute_roc_arrays(labels, real_probs)
    if len(sorted_scores) == 0:
        return 0.5
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    if eer_idx <= 0:
        return min(1.0, float(sorted_scores[0]) + 1e-6)
    if eer_idx >= len(sorted_scores):
        return float(sorted_scores[-1])
    return float(sorted_scores[eer_idx - 1])


def compute_binary_metrics(
    labels: np.ndarray, real_probs: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Compute Accuracy, Real/Fake Recall, ROC-AUC, and EER (`FAKE=0, REAL=1`)."""
    if len(labels) == 0:
        return {"accuracy": 0.0, "real_recall": 0.0, "fake_recall": 0.0, "roc_auc": 0.0, "eer": 1.0}

    preds = (real_probs >= threshold).astype(np.int64)
    acc = float((preds == labels).mean())

    real_mask = labels == REAL_INDEX
    fake_mask = labels == FAKE_INDEX
    real_rec = float((preds[real_mask] == REAL_INDEX).mean()) if real_mask.any() else 0.0
    fake_rec = float((preds[fake_mask] == FAKE_INDEX).mean()) if fake_mask.any() else 0.0

    n_pos = int(real_mask.sum())
    n_neg = int(fake_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return {"accuracy": acc, "real_recall": real_rec, "fake_recall": fake_rec, "roc_auc": 0.5, "eer": 0.5}

    _sorted_scores, tpr, fpr, fnr = _compute_roc_arrays(labels, real_probs)
    trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auc = float(trap_fn(tpr, fpr))
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))

    return {
        "accuracy": acc,
        "real_recall": real_rec,
        "fake_recall": fake_rec,
        "roc_auc": auc,
        "eer": eer,
    }


def score_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    all_methods: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute overall + per-manipulation-method metrics at the given probability threshold."""
    overall = compute_binary_metrics(y_true, y_score, threshold=threshold)
    per_method: Dict[str, Dict[str, float]] = {}
    methods_arr = np.asarray(all_methods)
    real_mask = y_true == REAL_INDEX
    for method in FAKE_METHODS:
        m_mask = (methods_arr == method) | real_mask
        if m_mask.sum() > 0:
            per_method[method] = compute_binary_metrics(
                y_true[m_mask], y_score[m_mask], threshold=threshold
            )
    return {"overall": overall, "per_method": per_method}


@torch.no_grad()
def collect_tier_predictions(
    model: nn.Module,
    cache_csv: str,
    img_size: int,
    device: torch.device,
    batch_size: int = 32,
    dctx: Optional[DistributedContext] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Run sharded inference across 1 or N GPUs and gather `(y_true, y_score, methods)`."""
    ctx = dctx or DistributedContext()
    ds = FFPPStreamDataset([cache_csv], img_size=img_size, return_metadata=True)
    model.eval()
    use_amp = device.type == "cuda"

    if ctx.is_distributed:
        local_indices = list(range(ctx.rank, len(ds), ctx.world_size))
        eval_ds: torch.utils.data.Dataset[object] = Subset(ds, local_indices)
    else:
        local_indices = list(range(len(ds)))
        eval_ds = ds

    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    local_labels: List[int] = []
    local_real_probs: List[float] = []
    local_methods: List[str] = []

    for full_img, face_img, has_face, labels, _tiers, methods in loader:
        full_img = full_img.to(device, non_blocking=True)
        face_img = face_img.to(device, non_blocking=True)
        has_face = has_face.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(full_img, face_img, has_face)
            real_p = out["real_prob"]
            assert isinstance(real_p, torch.Tensor)

        local_labels.extend(labels.cpu().tolist())
        local_real_probs.extend(real_p.float().cpu().tolist())
        local_methods.extend(list(methods))

    if ctx.is_distributed:
        gathered = _all_gather_json_obj(
            {
                "indices": local_indices,
                "labels": local_labels,
                "probs": local_real_probs,
                "methods": local_methods,
            },
            device=device,
            dctx=ctx,
        )
        ordered: List[Tuple[int, int, float, str]] = []
        for chunk in gathered:
            if not isinstance(chunk, dict):
                continue
            for idx, lbl, prob, m_name in zip(
                chunk["indices"], chunk["labels"], chunk["probs"], chunk["methods"]
            ):
                ordered.append((int(idx), int(lbl), float(prob), str(m_name)))
        ordered.sort(key=lambda item: item[0])
        all_labels = [item[1] for item in ordered]
        all_real_probs = [item[2] for item in ordered]
        all_methods = [item[3] for item in ordered]
    else:
        all_labels = local_labels
        all_real_probs = local_real_probs
        all_methods = local_methods

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_score = np.asarray(all_real_probs, dtype=np.float64)
    return y_true, y_score, all_methods


@torch.no_grad()
def evaluate_tier_split(
    model: nn.Module,
    cache_csv: str,
    img_size: int,
    device: torch.device,
    batch_size: int = 32,
    dctx: Optional[DistributedContext] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, object]:
    """Evaluate overall metrics + per-manipulation-method breakdown across 1 or N GPUs."""
    y_true, y_score, all_methods = collect_tier_predictions(
        model=model,
        cache_csv=cache_csv,
        img_size=img_size,
        device=device,
        batch_size=batch_size,
        dctx=dctx,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return score_predictions(y_true, y_score, all_methods, threshold=0.5)


def maybe_push_private_kaggle_backup(working_dir: str, backup_slug: Optional[str]) -> None:
    """Optionally push checkpoints privately to Kaggle Datasets if Kaggle Secrets exist."""
    if not backup_slug:
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secrets = UserSecretsClient()
        os.environ["KAGGLE_USERNAME"] = secrets.get_secret("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = secrets.get_secret("KAGGLE_KEY")
    except Exception:
        pass

    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) and not os.path.isfile(
        os.path.expanduser("~/.kaggle/kaggle.json")
    ):
        return

    backup_stage = os.path.join(working_dir, "_kaggle_backup_stage")
    os.makedirs(backup_stage, exist_ok=True)
    for fname in ("latest_recovery.pth", "latest_recovery_meta.json", "history.json"):
        src = os.path.join(working_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(backup_stage, fname))
    for tier in TIERS:
        best_src = os.path.join(working_dir, f"best_{tier}.pth")
        if os.path.isfile(best_src):
            shutil.copy2(best_src, os.path.join(backup_stage, f"best_{tier}.pth"))

    meta_file = os.path.join(backup_stage, "dataset-metadata.json")
    atomic_json_save(
        meta_file,
        {
            "title": backup_slug.split("/")[-1],
            "id": backup_slug,
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        },
    )
    subprocess.run(
        ["kaggle", "datasets", "version", "-p", backup_stage, "-m", "Auto recovery snapshot", "-q"],
        check=False,
    )


def save_recovery_snapshot(
    working_dir: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    ril_full: RegionalIndependenceLoss,
    ril_face: RegionalIndependenceLoss,
    meta: Dict[str, object],
    backup_slug: Optional[str] = None,
) -> None:
    """Save recovery tensors (`weights_only=True` safe) + JSON bookmark atomically."""
    raw_model = _unwrap_model(model)
    tensor_path = os.path.join(working_dir, "latest_recovery.pth")
    meta_path = os.path.join(working_dir, "latest_recovery_meta.json")
    atomic_torch_save(
        tensor_path,
        {
            "img_size": raw_model.img_size,
            "effort_residual_rank": raw_model.effort_residual_rank,
            "num_spots": raw_model.num_spots,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "ril_full_state_dict": ril_full.state_dict(),
            "ril_face_state_dict": ril_face.state_dict(),
        },
    )
    atomic_json_save(meta_path, meta)
    maybe_push_private_kaggle_backup(working_dir, backup_slug)


def export_tier_gradcams(
    model: nn.Module,
    cache_csv: str,
    out_dir: str,
    device: torch.device,
    max_samples: int = 6,
) -> None:
    """Export Full-Image, Face-Crop, and Per-Spot Grad-CAM overlays across Real + Fake."""
    import csv as _csv

    raw_model = _unwrap_model(model)
    with open(cache_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(_csv.DictReader(f))

    picks: List[Dict[str, str]] = []
    for target_type in ("Authentic_YouTube",) + FAKE_METHODS:
        match = next((r for r in rows if r["manipulation_type"] == target_type), None)
        if match is not None:
            picks.append(match)
        if len(picks) >= max_samples:
            break

    cache_dir = os.path.dirname(os.path.abspath(cache_csv))
    os.makedirs(out_dir, exist_ok=True)
    explainer = DualViewGradCAMExplainer(model=raw_model, device=device)

    for idx, row in enumerate(picks):
        raw_full = row["full_png"]
        full_path = raw_full if (os.path.isabs(raw_full) or os.path.isfile(raw_full)) else os.path.join(cache_dir, raw_full)
        pil_img = Image.open(full_path).convert("RGB")
        report = explainer.explain_image(pil_img)
        sample_dir = os.path.join(out_dir, f"{idx:02d}_{row['manipulation_type']}_pred_{report.label}")
        os.makedirs(sample_dir, exist_ok=True)

        overlay_heatmap_on_pil(pil_img, report.full_gradcam).save(
            os.path.join(sample_dir, "full_gradcam.png")
        )
        for s_i, cam in enumerate(report.full_spot_gradcams, start=1):
            overlay_heatmap_on_pil(pil_img, cam).save(
                os.path.join(sample_dir, f"full_spot_{s_i}.png")
            )
        if report.has_face and report.selected_face_image is not None and report.face_gradcam is not None:
            overlay_heatmap_on_pil(report.selected_face_image, report.face_gradcam).save(
                os.path.join(sample_dir, "face_gradcam.png")
            )
            for s_i, cam in enumerate(report.face_spot_gradcams, start=1):
                overlay_heatmap_on_pil(report.selected_face_image, cam).save(
                    os.path.join(sample_dir, f"face_spot_{s_i}.png")
                )
        atomic_json_save(
            os.path.join(sample_dir, "summary.json"),
            {
                "sample_uid": row["sample_uid"],
                "true_class": row["class_name"],
                "true_label": int(row["label"]),
                "manipulation_type": row["manipulation_type"],
                "pred_label": report.label,
                "real_probability": round(report.real_probability, 4),
                "fake_probability": round(report.fake_probability, 4),
            },
        )


def run_curriculum_training(config: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Run leakage-audited, crash-resumable `c0 -> c23 -> c40` training on Kaggle (1 or 2 GPUs)."""
    cfg = dict(TRAIN_CONFIG)
    if config:
        cfg.update(config)

    dctx = setup_distributed(timeout_minutes=int(cfg.get("ddp_timeout_minutes", 180)))
    session_start = time.time()
    try:
        return _run_curriculum_training_impl(cfg=cfg, dctx=dctx, session_start=session_start)
    finally:
        cleanup_distributed(dctx)


def _run_curriculum_training_impl(
    cfg: Dict[str, object],
    dctx: DistributedContext,
    session_start: float,
) -> Dict[str, object]:
    max_seconds = float(cfg["max_session_hours"]) * 3600.0
    data_root = str(cfg["data_root"])
    cache_root = str(cfg["cache_root"])
    cache_search_dirs = [str(p) for p in (cfg.get("cache_search_dirs") or [])]  # type: ignore[union-attr]
    working_dir = str(cfg["working_dir"])
    if _is_main(dctx):
        os.makedirs(working_dir, exist_ok=True)
    _barrier(dctx)

    tiers = list(cfg["tiers"])  # type: ignore[arg-type]
    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible_gpus > dctx.local_rank:
        device = torch.device(f"cuda:{dctx.local_rank}")
    else:
        device = torch.device("cpu")
        if not dctx.is_distributed:
            configure_local_safety(num_threads=2)
        else:
            configure_local_safety(num_threads=1)

    seed = int(cfg["seed"])
    random.seed(seed + dctx.rank)
    np.random.seed(seed + dctx.rank)
    torch.manual_seed(seed + dctx.rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + dctx.rank)

    # 1. Fail loudly if any actor crosses train/val/test (Rank 0 writes audit file)
    if _is_main(dctx):
        leakage_report = audit_zero_actor_leakage(data_root, tiers=tiers)
        atomic_json_save(os.path.join(working_dir, "leakage_audit.json"), leakage_report)
        print(
            f"Leakage audit passed: {leakage_report['status']} | "
            f"world_size={dctx.world_size} device={device}",
            flush=True,
        )
    _barrier(dctx)

    # 2. Lazy tier-by-tier cache helper (Rank 0 restores/builds cache, broadcasts paths)
    img_size = int(cfg["img_size"])
    png_compress_level = int(cfg.get("png_compress_level", 3))
    frames_per_tier: Dict[str, Tuple[int, int]] = cfg["frames_per_tier"]  # type: ignore[assignment]
    face_extractor = (
        PortraitSafeFaceExtractor(device=device) if _is_main(dctx) else None
    )
    tier_caches: Dict[str, Dict[str, str]] = {t: {} for t in tiers}

    def ensure_tier_splits(target_tier: str, splits_needed: Sequence[str]) -> None:
        missing = [s for s in splits_needed if s not in tier_caches[target_tier]]
        if not missing:
            return
        if _is_main(dctx):
            r_cnt, f_cnt = frames_per_tier[target_tier]
            built = build_lossless_tier_cache(
                data_root=data_root,
                cache_root=cache_root,
                tier=target_tier,
                real_frames_per_clip=r_cnt,
                fake_frames_per_method=f_cnt,
                img_size=img_size,
                splits=missing,
                face_extractor=face_extractor,
                cache_search_dirs=cache_search_dirs,
                png_compress_level=png_compress_level,
            )
        else:
            built = {}
        _barrier(dctx)
        synced_built = _broadcast_json_obj(built, device=device, dctx=dctx)
        assert isinstance(synced_built, dict)
        tier_caches[target_tier].update({str(k): str(v) for k, v in synced_built.items()})

    # 3. Initialize unwrapped model + Effort + RIL + Optimizer BEFORE loading checkpoint & wrapping DDP
    if _is_main(dctx):
        print("[Model] Loading DINOv2 ViT-L/14-Reg + Effort + Multi-Spot...", flush=True)
    num_spots = int(cfg["num_spots"])
    raw_model = DualViewDeepfakeDetector(
        pretrained_backbone=True,
        img_size=img_size,
        effort_residual_rank=int(cfg["effort_residual_rank"]),
        num_spots=num_spots,
        use_grad_checkpointing=bool(cfg["use_grad_checkpointing"]),
    ).to(device)
    if _is_main(dctx):
        total_params = sum(p.numel() for p in raw_model.parameters())
        train_params_count = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(
            f"[Model] Ready | total={total_params:,} | trainable={train_params_count:,}",
            flush=True,
        )

    ril_full = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    ril_face = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ce_loss_fn = nn.CrossEntropyLoss()

    # 4. Check for prior recovery state cleanly on every rank before DDP wrap
    work_ckpt = os.path.join(working_dir, "latest_recovery.pth")
    work_meta = os.path.join(working_dir, "latest_recovery_meta.json")
    if os.path.isfile(work_ckpt) and os.path.isfile(work_meta):
        resume_dir = working_dir
    elif cfg.get("resume_from_dir"):
        resume_dir = str(cfg["resume_from_dir"])
    else:
        resume_dir = working_dir

    meta_path = os.path.join(resume_dir, "latest_recovery_meta.json")
    ckpt_path = os.path.join(resume_dir, "latest_recovery.pth")

    start_tier_idx = 0
    start_epoch = 0
    start_global_slots = 0
    best_tier_auc: Dict[str, float] = {t: -1.0 for t in tiers}
    history: List[Dict[str, object]] = []

    if os.path.isfile(meta_path) and os.path.isfile(ckpt_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        ril_full.load_state_dict(ckpt["ril_full_state_dict"])
        ril_face.load_state_dict(ckpt["ril_face_state_dict"])

        start_tier_idx = int(meta["tier_idx"])
        start_epoch = int(meta["epoch"])
        start_global_slots = int(meta["step_in_epoch"])
        best_tier_auc.update(meta.get("best_tier_auc", {}))
        history = list(meta.get("history", []))
        if _is_main(dctx) and resume_dir != working_dir:
            for t in tiers:
                prev_best = os.path.join(resume_dir, f"best_{t}.pth")
                if os.path.isfile(prev_best):
                    shutil.copy2(prev_best, os.path.join(working_dir, f"best_{t}.pth"))
        tier_label = tiers[start_tier_idx] if start_tier_idx < len(tiers) else "DONE"
        if _is_main(dctx):
            print(
                f"[Resume] Loaded checkpoint from {resume_dir} -> "
                f"tier={tier_label}, epoch={start_epoch}, global_slots_done={start_global_slots}",
                flush=True,
            )
    _barrier(dctx)

    # Wrap with DDP AFTER weights load (`broadcast_buffers=False` keeps synced RIL intact)
    if dctx.is_distributed:
        ddp_kwargs: Dict[str, object] = {
            "find_unused_parameters": False,
            "broadcast_buffers": False,
        }
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [dctx.local_rank]
            ddp_kwargs["output_device"] = dctx.local_rank
        train_model: nn.Module = DDP(raw_model, **ddp_kwargs)  # type: ignore[arg-type]
    else:
        train_model = raw_model

    # Free MTCNN extractor before heavy training since cached PNGs already exist on val/train
    safe_workers, safe_pin = _resolve_dataloader_workers(cfg.get("num_workers", "auto"), dctx, device)
    grad_accum = _resolve_grad_accum(cfg, dctx)
    val_batch_size = int(cfg.get("val_batch_size", 32))
    save_every_slots = max(1, int(cfg["save_every_n_steps"]))
    save_every_ddp_steps = max(1, save_every_slots // dctx.world_size)
    log_every = max(1, int(cfg.get("log_every_n_steps", 25)))

    if _is_main(dctx):
        print(
            f"[Runtime] world_size={dctx.world_size} | grad_accum={grad_accum} | "
            f"val_batch_size={val_batch_size} | num_workers={safe_workers} | pin_memory={safe_pin}",
            flush=True,
        )

    # Prepare validation caches across all tiers once so cross-tier val runs every epoch
    for t in tiers:
        ensure_tier_splits(t, ("val",))

    epochs_per_tier: Dict[str, int] = cfg["epochs_per_tier"]  # type: ignore[assignment]
    w_orth = float(cfg["lambda_orth"])
    w_ksv = float(cfg["lambda_ksv"])
    w_ril = float(cfg["lambda_ril"])
    use_agda = bool(cfg["use_agda"])
    agda_prob = float(cfg["agda_probability"])
    backup_slug = cfg.get("backup_dataset_slug")
    backup_slug_str = str(backup_slug) if backup_slug else None

    # 5. Sequential c0 -> c23 -> c40 curriculum loop
    for tier_idx in range(start_tier_idx, len(tiers)):
        tier = tiers[tier_idx]
        for needed_tier in tiers[: tier_idx + 1]:
            ensure_tier_splits(needed_tier, ("train",))

        replay_tiers = tiers[:tier_idx]
        train_csvs = [tier_caches[t]["train"] for t in tiers[: tier_idx + 1]]
        train_ds = FFPPStreamDataset(train_csvs, img_size=img_size)
        max_epochs = int(epochs_per_tier[tier])

        epoch_begin = start_epoch if tier_idx == start_tier_idx else 0
        for epoch in range(epoch_begin, max_epochs):
            global_slots_begin = (
                start_global_slots if (tier_idx == start_tier_idx and epoch == epoch_begin) else 0
            )
            step_begin_rank = global_slots_begin // dctx.world_size
            sampler = ActorMatched1to5BatchSampler(
                rows=train_ds.rows,
                primary_tier=tier,
                replay_tiers=replay_tiers,
                replay_ratio=float(cfg["replay_ratio"]),
                slots_per_batch=int(cfg["slots_per_batch"]),
                seed=seed + (tier_idx * 1000),
                epoch=epoch,
                start_step=step_begin_rank,
                world_size=dctx.world_size,
                rank=dctx.rank,
            )
            loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=safe_workers,
                pin_memory=safe_pin,
            )
            rank_total_steps = len(sampler)
            global_total_slots = sampler.global_num_batches
            if _is_main(dctx):
                print(
                    f"[Train] Starting tier={tier} epoch={epoch + 1}/{max_epochs} "
                    f"(ddp_step={step_begin_rank}/{rank_total_steps}, "
                    f"global_slots={global_slots_begin}/{global_total_slots})",
                    flush=True,
                )

            train_model.train()
            ril_full.train()
            ril_face.train()
            optimizer.zero_grad(set_to_none=True)

            use_amp = device.type == "cuda"
            for offset, (full_img, face_img, has_face, labels) in enumerate(loader):
                step = step_begin_rank + offset
                global_slots_done = (step + 1) * dctx.world_size
                did_step = (offset + 1) % grad_accum == 0 or (step + 1) == rank_total_steps

                full_img = full_img.to(device, non_blocking=True)
                face_img = face_img.to(device, non_blocking=True)
                has_face = has_face.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Share AGDA coin flip from Rank 0 so both GPUs run identical pass counts together
                local_agda = 1 if (use_agda and float(torch.rand(1).item()) < agda_prob) else 0
                run_agda_int, _ = _bcast_int_pair(local_agda, 0, device, dctx)
                run_agda = run_agda_int == 1

                if run_agda:
                    # Pass 1 (`no_sync`): frees full Pass-1 DINOv2 graph before AGDA runs,
                    # halving peak VRAM while mathematically matching combined gradients.
                    ctx1 = train_model.no_sync() if dctx.is_distributed else nullcontext()  # type: ignore[attr-defined]
                    with ctx1:
                        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                            out = train_model(full_img, face_img, has_face)
                            logits = out["logits"]
                            assert isinstance(logits, torch.Tensor)
                            l_ce_main = ce_loss_fn(logits, labels)

                            full_mat = out["full_spot_semantic_matrix"]
                            assert isinstance(full_mat, torch.Tensor)
                            face_mat_opt = out["face_spot_semantic_matrix"]
                            l_ril = ril_full(full_mat, labels) + ril_face(
                                face_mat_opt, labels, valid_mask=has_face > 0.5  # type: ignore[arg-type]
                            )

                            l_orth, l_ksv = raw_model.compute_effort_regularization()
                            loss_pass1 = (
                                0.5 * l_ce_main
                                + w_orth * l_orth
                                + w_ksv * l_ksv
                                + w_ril * l_ril
                            )
                            f_maps_t = out["full_spot_maps"]
                            assert isinstance(f_maps_t, torch.Tensor)
                            f_maps_det = f_maps_t.detach()
                            c_maps_raw = out["face_spot_maps"]
                            c_maps_det = (
                                c_maps_raw.detach() if isinstance(c_maps_raw, torch.Tensor) else None
                            )
                        scaler.scale(loss_pass1 / grad_accum).backward()

                    # Pass 2: AGDA blurred forward+backward; syncs accumulated Pass 1 + Pass 2 grads
                    ctx2 = (
                        nullcontext()
                        if (not dctx.is_distributed or did_step)
                        else train_model.no_sync()  # type: ignore[attr-defined]
                    )
                    with ctx2:
                        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                            aug_full = apply_agda(full_img, f_maps_det)
                            aug_face = (
                                apply_agda(face_img, c_maps_det)
                                if c_maps_det is not None
                                else face_img
                            )
                            agda_out = train_model(aug_full, aug_face, has_face)
                            agda_logits = agda_out["logits"]
                            assert isinstance(agda_logits, torch.Tensor)
                            l_ce_agda = ce_loss_fn(agda_logits, labels)
                            loss_pass2 = 0.5 * l_ce_agda
                        scaler.scale(loss_pass2 / grad_accum).backward()

                    l_ce = 0.5 * (l_ce_main.detach() + l_ce_agda.detach())
                    total_loss = loss_pass1.detach() + loss_pass2.detach()
                else:
                    ctx_single = (
                        nullcontext()
                        if (not dctx.is_distributed or did_step)
                        else train_model.no_sync()  # type: ignore[attr-defined]
                    )
                    with ctx_single:
                        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                            out = train_model(full_img, face_img, has_face)
                            logits = out["logits"]
                            assert isinstance(logits, torch.Tensor)
                            l_ce = ce_loss_fn(logits, labels)

                            full_mat = out["full_spot_semantic_matrix"]
                            assert isinstance(full_mat, torch.Tensor)
                            face_mat_opt = out["face_spot_semantic_matrix"]
                            l_ril = ril_full(full_mat, labels) + ril_face(
                                face_mat_opt, labels, valid_mask=has_face > 0.5  # type: ignore[arg-type]
                            )

                            l_orth, l_ksv = raw_model.compute_effort_regularization()
                            total_loss = (
                                l_ce
                                + w_orth * l_orth
                                + w_ksv * l_ksv
                                + w_ril * l_ril
                            )
                        scaler.scale(total_loss / grad_accum).backward()

                if did_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if _is_main(dctx) and (
                    offset == 0 or (step + 1) % log_every == 0 or (step + 1) == rank_total_steps
                ):
                    elapsed_min = (time.time() - session_start) / 60.0
                    print(
                        f"[{tier} | Ep {epoch + 1}/{max_epochs} | Step {step + 1}/{rank_total_steps} "
                        f"(slots {global_slots_done}/{global_total_slots})] "
                        f"loss={float(total_loss.item()):.4f} ce={float(l_ce.item()):.4f} "
                        f"ril={float(l_ril.item()):.4f} orth={float(l_orth.item()):.4f} | "
                        f"elapsed={elapsed_min:.1f}m",
                        flush=True,
                    )

                if did_step:
                    # Rank 0 decides save/auto-stop timing & broadcasts to prevent rank skew hangs
                    if _is_main(dctx):
                        hit_save = 1 if (step + 1) % save_every_ddp_steps == 0 else 0
                        hit_stop = 1 if (time.time() - session_start) >= max_seconds else 0
                    else:
                        hit_save, hit_stop = 0, 0
                    hit_save_int, hit_stop_int = _bcast_int_pair(
                        hit_save, hit_stop, device=device, dctx=dctx
                    )
                    if hit_save_int or hit_stop_int:
                        if _is_main(dctx):
                            save_recovery_snapshot(
                                working_dir=working_dir,
                                model=raw_model,
                                optimizer=optimizer,
                                scaler=scaler,
                                ril_full=ril_full,
                                ril_face=ril_face,
                                meta={
                                    "tier_idx": tier_idx,
                                    "tier_name": tier,
                                    "epoch": epoch,
                                    "step_in_epoch": global_slots_done,
                                    "saved_world_size": dctx.world_size,
                                    "best_tier_auc": best_tier_auc,
                                    "history": history,
                                    "completed": False,
                                },
                                backup_slug=backup_slug_str,
                            )
                            print(
                                f"[Checkpoint] Saved recovery snapshot at "
                                f"tier={tier} epoch={epoch + 1} ddp_step={step + 1} "
                                f"(global_slots={global_slots_done})",
                                flush=True,
                            )
                        _barrier(dctx)
                        if hit_stop_int:
                            if _is_main(dctx):
                                print(
                                    f"Safe {cfg['max_session_hours']}h auto-stop reached at "
                                    f"tier={tier}, epoch={epoch}, global_slots={global_slots_done}. "
                                    f"Commit & resume next run.",
                                    flush=True,
                                )
                            return {"status": "AUTO_STOPPED_SAFE_RESUME", "history": history}

            # End of epoch: sharded 0-duplicate evaluation across ALL GPUs & all 3 tiers
            val_report = {
                t: evaluate_tier_split(
                    train_model,
                    tier_caches[t]["val"],
                    img_size,
                    device,
                    batch_size=val_batch_size,
                    dctx=dctx,
                    num_workers=safe_workers,
                    pin_memory=safe_pin,
                )
                for t in tiers
            }
            cur_auc = float(val_report[tier]["overall"]["roc_auc"])  # type: ignore[index]
            cur_acc = float(val_report[tier]["overall"]["accuracy"])  # type: ignore[index]
            cur_eer = float(val_report[tier]["overall"]["eer"])  # type: ignore[index]

            if _is_main(dctx):
                val_summary = " | ".join(
                    f"{t}_auc={float(val_report[t]['overall']['roc_auc']):.4f}"  # type: ignore[index]
                    for t in tiers
                )
                print(
                    f"[Val] {tier} Ep {epoch + 1}/{max_epochs} -> "
                    f"acc={cur_acc:.4f} auc={cur_auc:.4f} eer={cur_eer:.4f} | {val_summary}",
                    flush=True,
                )

                history.append({"tier": tier, "epoch": epoch, "val": val_report})
                atomic_json_save(os.path.join(working_dir, "history.json"), history)

                if cur_auc > best_tier_auc[tier]:
                    best_tier_auc[tier] = cur_auc
                    atomic_torch_save(
                        os.path.join(working_dir, f"best_{tier}.pth"),
                        {
                            "tier": tier,
                            "epoch": epoch,
                            "img_size": img_size,
                            "effort_residual_rank": raw_model.effort_residual_rank,
                            "num_spots": num_spots,
                            "model_state_dict": raw_model.state_dict(),
                            "val_metrics": val_report,
                        },
                    )
                    print(f"[Best] Saved best_{tier}.pth (AUC={cur_auc:.4f})", flush=True)

                save_recovery_snapshot(
                    working_dir=working_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    ril_full=ril_full,
                    ril_face=ril_face,
                    meta={
                        "tier_idx": tier_idx,
                        "tier_name": tier,
                        "epoch": epoch + 1,
                        "step_in_epoch": 0,
                        "saved_world_size": dctx.world_size,
                        "best_tier_auc": best_tier_auc,
                        "history": history,
                        "completed": False,
                    },
                    backup_slug=backup_slug_str,
                )
            elif cur_auc > best_tier_auc[tier]:
                best_tier_auc[tier] = cur_auc
            _barrier(dctx)

        # Reset start_epoch/start_global_slots once the resumed tier finishes
        start_epoch = 0
        start_global_slots = 0

    # 6. Final test evaluation + Grad-CAM exports across all 3 tiers
    if _is_main(dctx):
        print("[Test] Preparing test caches and running final evaluation...", flush=True)
    for t in tiers:
        ensure_tier_splits(t, ("test",))
    final_test_report = {
        t: evaluate_tier_split(
            train_model,
            tier_caches[t]["test"],
            img_size,
            device,
            batch_size=val_batch_size,
            dctx=dctx,
            num_workers=safe_workers,
            pin_memory=safe_pin,
        )
        for t in tiers
    }
    if _is_main(dctx):
        atomic_json_save(os.path.join(working_dir, "final_test_report.json"), final_test_report)
        for t in tiers:
            ov = final_test_report[t]["overall"]  # type: ignore[index]
            print(
                f"[Final Test] {t}: acc={float(ov['accuracy']):.4f} "
                f"auc={float(ov['roc_auc']):.4f} eer={float(ov['eer']):.4f}",
                flush=True,
            )

        for t in tiers:
            export_tier_gradcams(
                model=raw_model,
                cache_csv=tier_caches[t]["test"],
                out_dir=os.path.join(working_dir, "gradcam_samples", t),
                device=device,
                max_samples=int(cfg["gradcam_samples_per_tier"]),
            )

        atomic_json_save(
            os.path.join(working_dir, "latest_recovery_meta.json"),
            {
                "tier_idx": len(tiers),
                "tier_name": "DONE",
                "epoch": 0,
                "step_in_epoch": 0,
                "saved_world_size": dctx.world_size,
                "best_tier_auc": best_tier_auc,
                "history": history,
                "completed": True,
            },
        )
        maybe_push_private_kaggle_backup(working_dir, backup_slug_str)
    _barrier(dctx)
    return {"status": "COMPLETED", "final_test_report": final_test_report}


def _parse_cli_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FF++ Dual-GPU DDP Curriculum Trainer")
    parser.add_argument("--data-root", default=None, help="Path to FF++ Gold Standard dataset")
    parser.add_argument("--cache-root", default=None, help="Path to writable PNG cache dir")
    parser.add_argument(
        "--cache-search-dirs",
        nargs="*",
        default=None,
        help="Directories to scan for prebuilt caches or .tar archives",
    )
    parser.add_argument("--working-dir", default=None, help="Output directory for checkpoints/logs")
    parser.add_argument(
        "--resume-from-dir", default=None, help="Prior Kaggle notebook ffpp_run directory"
    )
    parser.add_argument(
        "--max-session-hours", type=float, default=None, help="Safe auto-stop duration in hours"
    )
    parser.add_argument("--backup-dataset-slug", default=None, help="Optional private dataset slug")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_cli_args()
    overrides: Dict[str, object] = {}
    if args.data_root is not None:
        overrides["data_root"] = args.data_root
    if args.cache_root is not None:
        overrides["cache_root"] = args.cache_root
    if args.cache_search_dirs is not None:
        overrides["cache_search_dirs"] = args.cache_search_dirs
    if args.working_dir is not None:
        overrides["working_dir"] = args.working_dir
    if args.resume_from_dir is not None:
        overrides["resume_from_dir"] = args.resume_from_dir
    if args.max_session_hours is not None:
        overrides["max_session_hours"] = args.max_session_hours
    if args.backup_dataset_slug is not None:
        overrides["backup_dataset_slug"] = args.backup_dataset_slug

    result = run_curriculum_training(overrides or None)
    if int(os.environ.get("RANK", "0")) == 0:
        print("Run status:", result["status"], flush=True)
