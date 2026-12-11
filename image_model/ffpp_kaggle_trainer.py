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

import json
import os
import shutil
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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
    "cache_root": "/kaggle/working/ffpp_cache",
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
    "slots_per_batch": 1,  # 1 actor slot = 5 Real + 5 Fake = 10 items per step
    "grad_accum_steps": 2,  # Effective batch = 20 balanced actor-matched samples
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
    "save_every_n_steps": 100,
    "max_session_hours": 8.5,  # Clean auto-stop before Kaggle's 9-12h hard cutoff
    "backup_dataset_slug": None,  # Optional private Kaggle dataset e.g. "user/ffpp-ckpt-private"
    "gradcam_samples_per_tier": 6,
}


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

    # Exact ROC curve & trapezoidal AUC + EER without external sklearn dependency
    order = np.argsort(-real_probs)
    sorted_labels = labels[order]
    tps = np.cumsum(sorted_labels == REAL_INDEX).astype(np.float64)
    fps = np.cumsum(sorted_labels == FAKE_INDEX).astype(np.float64)

    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    fnr = 1.0 - tpr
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


@torch.no_grad()
def evaluate_tier_split(
    model: DualViewDeepfakeDetector,
    cache_csv: str,
    img_size: int,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, object]:
    """Evaluate overall metrics + per-manipulation-method breakdown for one tier split."""
    ds = FFPPStreamDataset([cache_csv], img_size=img_size, return_metadata=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()

    all_labels: List[int] = []
    all_real_probs: List[float] = []
    all_methods: List[str] = []

    for full_img, face_img, has_face, labels, _tiers, methods in loader:
        full_img = full_img.to(device, non_blocking=True)
        face_img = face_img.to(device, non_blocking=True)
        has_face = has_face.to(device, non_blocking=True)

        use_amp = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(full_img, face_img, has_face)
            real_p = out["real_prob"]
            assert isinstance(real_p, torch.Tensor)

        all_labels.extend(labels.cpu().tolist())
        all_real_probs.extend(real_p.float().cpu().tolist())
        all_methods.extend(list(methods))

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_score = np.asarray(all_real_probs, dtype=np.float64)
    overall = compute_binary_metrics(y_true, y_score)

    per_method: Dict[str, Dict[str, float]] = {}
    methods_arr = np.asarray(all_methods)
    real_mask = y_true == REAL_INDEX
    for method in FAKE_METHODS:
        m_mask = (methods_arr == method) | real_mask
        if m_mask.sum() > 0:
            per_method[method] = compute_binary_metrics(y_true[m_mask], y_score[m_mask])

    return {"overall": overall, "per_method": per_method}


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
    model: DualViewDeepfakeDetector,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    ril_full: RegionalIndependenceLoss,
    ril_face: RegionalIndependenceLoss,
    meta: Dict[str, object],
    backup_slug: Optional[str] = None,
) -> None:
    """Save recovery tensors (`weights_only=True` safe) + JSON bookmark atomically."""
    tensor_path = os.path.join(working_dir, "latest_recovery.pth")
    meta_path = os.path.join(working_dir, "latest_recovery_meta.json")
    atomic_torch_save(
        tensor_path,
        {
            "img_size": model.img_size,
            "effort_residual_rank": model.effort_residual_rank,
            "num_spots": model.num_spots,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "ril_full_state_dict": ril_full.state_dict(),
            "ril_face_state_dict": ril_face.state_dict(),
        },
    )
    atomic_json_save(meta_path, meta)
    maybe_push_private_kaggle_backup(working_dir, backup_slug)


def export_tier_gradcams(
    model: DualViewDeepfakeDetector,
    cache_csv: str,
    out_dir: str,
    device: torch.device,
    max_samples: int = 6,
) -> None:
    """Export Full-Image, Face-Crop, and Per-Spot Grad-CAM overlays across Real + Fake."""
    import csv as _csv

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
    explainer = DualViewGradCAMExplainer(model=model, device=device)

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
    """Run leakage-audited, crash-resumable `c0 -> c23 -> c40` training on Kaggle."""
    cfg = dict(TRAIN_CONFIG)
    if config:
        cfg.update(config)

    session_start = time.time()
    max_seconds = float(cfg["max_session_hours"]) * 3600.0
    data_root = str(cfg["data_root"])
    cache_root = str(cfg["cache_root"])
    working_dir = str(cfg["working_dir"])
    os.makedirs(working_dir, exist_ok=True)

    tiers = list(cfg["tiers"])  # type: ignore[arg-type]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Fail loudly if any actor crosses train/val/test
    leakage_report = audit_zero_actor_leakage(data_root, tiers=tiers)
    atomic_json_save(os.path.join(working_dir, "leakage_audit.json"), leakage_report)
    print("Leakage audit passed:", leakage_report["status"], flush=True)

    # 2. Lazy tier-by-tier cache helper (avoids caching c23/c40 train before c0 starts)
    img_size = int(cfg["img_size"])
    frames_per_tier: Dict[str, Tuple[int, int]] = cfg["frames_per_tier"]  # type: ignore[assignment]
    face_extractor = PortraitSafeFaceExtractor(device=device)
    tier_caches: Dict[str, Dict[str, str]] = {t: {} for t in tiers}

    def ensure_tier_splits(target_tier: str, splits_needed: Sequence[str]) -> None:
        missing = [s for s in splits_needed if s not in tier_caches[target_tier]]
        if not missing:
            return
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
        )
        tier_caches[target_tier].update(built)

    # 3. Initialize model + Effort + RIL + Optimizer
    print("[Model] Loading DINOv2 ViT-L/14-Reg + Effort + Multi-Spot...", flush=True)
    num_spots = int(cfg["num_spots"])
    model = DualViewDeepfakeDetector(
        pretrained_backbone=True,
        img_size=img_size,
        effort_residual_rank=int(cfg["effort_residual_rank"]),
        num_spots=num_spots,
        use_grad_checkpointing=bool(cfg["use_grad_checkpointing"]),
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    train_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Ready | total={total_params:,} | trainable={train_params_count:,}", flush=True)

    ril_full = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    ril_face = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ce_loss_fn = nn.CrossEntropyLoss()

    # 4. Check for prior recovery state (prefer working_dir if present, else resume_from_dir)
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
    start_step = 0
    best_tier_auc: Dict[str, float] = {t: -1.0 for t in tiers}
    history: List[Dict[str, object]] = []

    if os.path.isfile(meta_path) and os.path.isfile(ckpt_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        ril_full.load_state_dict(ckpt["ril_full_state_dict"])
        ril_face.load_state_dict(ckpt["ril_face_state_dict"])

        start_tier_idx = int(meta["tier_idx"])
        start_epoch = int(meta["epoch"])
        start_step = int(meta["step_in_epoch"])
        best_tier_auc.update(meta.get("best_tier_auc", {}))
        history = list(meta.get("history", []))
        if resume_dir != working_dir:
            for t in tiers:
                prev_best = os.path.join(resume_dir, f"best_{t}.pth")
                if os.path.isfile(prev_best):
                    shutil.copy2(prev_best, os.path.join(working_dir, f"best_{t}.pth"))
        tier_label = tiers[start_tier_idx] if start_tier_idx < len(tiers) else "DONE"
        print(
            f"[Resume] Loaded checkpoint from {resume_dir} -> "
            f"tier={tier_label}, epoch={start_epoch}, step={start_step}",
            flush=True,
        )

    # Prepare validation caches across all tiers once so cross-tier val runs every epoch
    for t in tiers:
        ensure_tier_splits(t, ("val",))

    epochs_per_tier: Dict[str, int] = cfg["epochs_per_tier"]  # type: ignore[assignment]
    grad_accum = int(cfg["grad_accum_steps"])
    log_every = max(1, int(cfg.get("log_every_n_steps", 25)))
    save_every = int(cfg["save_every_n_steps"])
    seed = int(cfg["seed"])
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
            step_begin = start_step if (tier_idx == start_tier_idx and epoch == epoch_begin) else 0
            sampler = ActorMatched1to5BatchSampler(
                rows=train_ds.rows,
                primary_tier=tier,
                replay_tiers=replay_tiers,
                replay_ratio=float(cfg["replay_ratio"]),
                slots_per_batch=int(cfg["slots_per_batch"]),
                seed=seed + (tier_idx * 1000),
                epoch=epoch,
                start_step=step_begin,
            )
            loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=0)
            total_steps = len(sampler)
            print(
                f"[Train] Starting tier={tier} epoch={epoch + 1}/{max_epochs} "
                f"(step={step_begin}/{total_steps})",
                flush=True,
            )

            model.train()
            ril_full.train()
            ril_face.train()
            optimizer.zero_grad(set_to_none=True)

            for offset, (full_img, face_img, has_face, labels) in enumerate(loader):
                step = step_begin + offset
                full_img = full_img.to(device, non_blocking=True)
                face_img = face_img.to(device, non_blocking=True)
                has_face = has_face.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                use_amp = device.type == "cuda"
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    out = model(full_img, face_img, has_face)
                    logits = out["logits"]
                    assert isinstance(logits, torch.Tensor)
                    l_ce = ce_loss_fn(logits, labels)

                    full_mat = out["full_spot_semantic_matrix"]
                    assert isinstance(full_mat, torch.Tensor)
                    l_ril = ril_full(full_mat, labels)
                    if out["face_spot_semantic_matrix"] is not None:
                        face_mat = out["face_spot_semantic_matrix"]
                        assert isinstance(face_mat, torch.Tensor)
                        l_ril = l_ril + ril_face(face_mat, labels, valid_mask=has_face > 0.5)

                    if bool(cfg["use_agda"]) and float(torch.rand(1).item()) < float(cfg["agda_probability"]):
                        f_maps = out["full_spot_maps"]
                        assert isinstance(f_maps, torch.Tensor)
                        aug_full = apply_agda(full_img, f_maps.detach())
                        aug_face = face_img
                        if out["face_spot_maps"] is not None:
                            c_maps = out["face_spot_maps"]
                            assert isinstance(c_maps, torch.Tensor)
                            aug_face = apply_agda(face_img, c_maps.detach())
                        agda_out = model(aug_full, aug_face, has_face)
                        agda_logits = agda_out["logits"]
                        assert isinstance(agda_logits, torch.Tensor)
                        l_ce = 0.5 * (l_ce + ce_loss_fn(agda_logits, labels))

                    l_orth, l_ksv = model.compute_effort_regularization()
                    total_loss = (
                        l_ce
                        + float(cfg["lambda_orth"]) * l_orth
                        + float(cfg["lambda_ksv"]) * l_ksv
                        + float(cfg["lambda_ril"]) * l_ril
                    )

                scaler.scale(total_loss / grad_accum).backward()
                did_step = (offset + 1) % grad_accum == 0 or (step + 1) == total_steps
                if did_step:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                if offset == 0 or (step + 1) % log_every == 0 or (step + 1) == total_steps:
                    elapsed_min = (time.time() - session_start) / 60.0
                    print(
                        f"[{tier} | Ep {epoch + 1}/{max_epochs} | Step {step + 1}/{total_steps}] "
                        f"loss={float(total_loss.item()):.4f} ce={float(l_ce.item()):.4f} "
                        f"ril={float(l_ril.item()):.4f} orth={float(l_orth.item()):.4f} | "
                        f"elapsed={elapsed_min:.1f}m",
                        flush=True,
                    )

                if did_step:
                    # Atomic step-level recovery + wall-clock session limit check on clean step boundary
                    hit_save_interval = (step + 1) % save_every == 0
                    hit_time_limit = (time.time() - session_start) >= max_seconds
                    if hit_save_interval or hit_time_limit:
                        save_recovery_snapshot(
                            working_dir=working_dir,
                            model=model,
                            optimizer=optimizer,
                            scaler=scaler,
                            ril_full=ril_full,
                            ril_face=ril_face,
                            meta={
                                "tier_idx": tier_idx,
                                "tier_name": tier,
                                "epoch": epoch,
                                "step_in_epoch": step + 1,
                                "best_tier_auc": best_tier_auc,
                                "history": history,
                                "completed": False,
                            },
                            backup_slug=backup_slug_str,
                        )
                        print(
                            f"[Checkpoint] Saved recovery snapshot at "
                            f"tier={tier} epoch={epoch + 1} step={step + 1}",
                            flush=True,
                        )
                        if hit_time_limit:
                            print(
                                f"Safe {cfg['max_session_hours']}h auto-stop reached at "
                                f"tier={tier}, epoch={epoch}, step={step + 1}. Commit & resume next run.",
                                flush=True,
                            )
                            return {"status": "AUTO_STOPPED_SAFE_RESUME", "history": history}

            # End of epoch: evaluate on ALL 3 tiers' validation splits
            val_report = {
                t: evaluate_tier_split(model, tier_caches[t]["val"], img_size, device)
                for t in tiers
            }
            cur_auc = float(val_report[tier]["overall"]["roc_auc"])  # type: ignore[index]
            cur_acc = float(val_report[tier]["overall"]["accuracy"])  # type: ignore[index]
            cur_eer = float(val_report[tier]["overall"]["eer"])  # type: ignore[index]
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
                        "effort_residual_rank": model.effort_residual_rank,
                        "num_spots": num_spots,
                        "model_state_dict": model.state_dict(),
                        "val_metrics": val_report,
                    },
                )
                print(f"[Best] Saved best_{tier}.pth (AUC={cur_auc:.4f})", flush=True)

            save_recovery_snapshot(
                working_dir=working_dir,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                ril_full=ril_full,
                ril_face=ril_face,
                meta={
                    "tier_idx": tier_idx,
                    "tier_name": tier,
                    "epoch": epoch + 1,
                    "step_in_epoch": 0,
                    "best_tier_auc": best_tier_auc,
                    "history": history,
                    "completed": False,
                },
                backup_slug=backup_slug_str,
            )

        # Reset start_epoch/start_step once the resumed tier finishes
        start_epoch = 0
        start_step = 0

    # 6. Final test evaluation + Grad-CAM exports across all 3 tiers
    print("[Test] Preparing test caches and running final evaluation...", flush=True)
    for t in tiers:
        ensure_tier_splits(t, ("test",))
    final_test_report = {
        t: evaluate_tier_split(model, tier_caches[t]["test"], img_size, device)
        for t in tiers
    }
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
            model=model,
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
            "best_tier_auc": best_tier_auc,
            "history": history,
            "completed": True,
        },
    )
    maybe_push_private_kaggle_backup(working_dir, backup_slug_str)
    return {"status": "COMPLETED", "final_test_report": final_test_report}


if __name__ == "__main__":
    configure_local_safety(num_threads=2)
    print(
        "FF++ Kaggle trainer ready. On Kaggle Commit mode, call `run_curriculum_training()` "
        "after verifying `TRAIN_CONFIG['data_root']`."
    )
