"""Reusable Kaggle Training & Evaluation Template for Sequential Datasets.

Upload `image_deepfake_model.py` alongside this template to Kaggle (Dual T4 GPUs).
For each dataset category in your sequential pipeline:
1. Customize `DatasetCategoryAdapter` to read that dataset's folder/CSV layout and rules.
2. Point `CONFIG['resume_checkpoint']` to the previous dataset's saved `.pth` checkpoint
   (leave `None` for the very first dataset).
3. Run training on Kaggle, then download the saved checkpoint + `outputs/` back to your
   local `image_model/checkpoints/` and `image_model/outputs/` folders.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from image_deepfake_model import (
    DualViewDeepfakeDetector,
    DualViewGradCAMExplainer,
    PortraitSafeFaceExtractor,
    RegionalIndependenceLoss,
    apply_agda,
    configure_local_safety,
    overlay_heatmap_on_pil,
    pil_to_normalized_tensor,
)


# ---------------------------------------------------------------------------
# Central Config — adjust per Kaggle dataset category without rewriting model
# ---------------------------------------------------------------------------
CONFIG: Dict[str, object] = {
    "dataset_name": "dataset_01_placeholder",
    "img_size": 336,
    "effort_residual_rank": 1,
    "num_spots": 4,
    "epochs": 10,
    "batch_size": 8,  # Safe for 336x336 on Kaggle T4 (16 GB VRAM); combine with grad_accum
    "grad_accum_steps": 4,  # Effective batch size = 8 * 4 = 32
    "learning_rate": 2e-4,  # Matches Effort paper Sec. 4.1
    "weight_decay": 1e-4,
    "lambda_orth": 0.1,
    "lambda_ksv": 0.01,
    "lambda_ril": 0.5,
    "use_agda": True,
    "agda_probability": 0.5,
    "resume_checkpoint": None,  # Set to previous dataset .pth path for series training
    "output_dir": "/kaggle/working/outputs",
    "checkpoint_dir": "/kaggle/working/checkpoints",
}


class DatasetCategoryAdapter(Dataset):
    """Generic PyTorch Dataset wrapper you can adapt for any Kaggle image category.

    Args:
        samples: List of `(image_path, label)` where `label` is `0` (FAKE) or `1` (REAL).
        img_size: Target side length (`336` default).
        face_extractor: Optional `PortraitSafeFaceExtractor`. If you pre-cropped faces onto
            Kaggle disk for speed, pass `custom_face_loader` instead.
        custom_face_loader: Optional callable `(image_path) -> Optional[Image.Image]` for
            datasets that already provide separate face crops or have no faces at all.
        is_non_face_category: Set `True` for purely synthetic non-face datasets (e.g. landscapes)
            to skip running MTCNN and immediately pass `has_face = 0.0`.
    """

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        img_size: int = 336,
        face_extractor: Optional[PortraitSafeFaceExtractor] = None,
        custom_face_loader: Optional[Callable[[str], Optional[Image.Image]]] = None,
        is_non_face_category: bool = False,
    ) -> None:
        self.samples = samples
        self.img_size = img_size
        self.face_extractor = face_extractor
        self.custom_face_loader = custom_face_loader
        self.is_non_face_category = is_non_face_category

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        img_path, label = self.samples[index]
        rgb = Image.open(img_path).convert("RGB")
        full_tensor = pil_to_normalized_tensor(rgb, self.img_size)
        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.is_non_face_category:
            empty_face = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)
            return full_tensor, empty_face, torch.tensor(0.0, dtype=torch.float32), label_tensor

        if self.custom_face_loader is not None:
            face_img = self.custom_face_loader(img_path)
            if face_img is None:
                empty_face = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)
                return full_tensor, empty_face, torch.tensor(0.0, dtype=torch.float32), label_tensor
            return (
                full_tensor,
                pil_to_normalized_tensor(face_img, self.img_size),
                torch.tensor(1.0, dtype=torch.float32),
                label_tensor,
            )

        if self.face_extractor is not None:
            full_t, face_t, has_face_t = self.face_extractor.prepare_training_pair(
                rgb, img_size=self.img_size
            )
            return full_t, face_t, has_face_t, label_tensor

        empty_face = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)
        return full_tensor, empty_face, torch.tensor(0.0, dtype=torch.float32), label_tensor


def save_training_checkpoint(
    path: str,
    model: DualViewDeepfakeDetector,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    dataset_name: str,
    ril_full: Optional[RegionalIndependenceLoss] = None,
    ril_face: Optional[RegionalIndependenceLoss] = None,
) -> None:
    """Save clean checkpoint for resuming sequential datasets or local inference."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "dataset_name": dataset_name,
            "img_size": model.img_size,
            "effort_residual_rank": model.effort_residual_rank,
            "num_spots": model.num_spots,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "ril_full_state_dict": ril_full.state_dict() if ril_full is not None else None,
            "ril_face_state_dict": ril_face.state_dict() if ril_face is not None else None,
            "metrics": metrics,
        },
        path,
    )


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    pretrained_backbone: bool = False,
) -> DualViewDeepfakeDetector:
    """Load saved checkpoint safely (`weights_only=True` for security)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = DualViewDeepfakeDetector(
        pretrained_backbone=pretrained_backbone,
        img_size=int(ckpt.get("img_size", 336)),
        effort_residual_rank=int(ckpt.get("effort_residual_rank", 1)),
        num_spots=int(ckpt.get("num_spots", 4)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


def train_one_epoch(
    model: DualViewDeepfakeDetector,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    ril_full: RegionalIndependenceLoss,
    ril_face: RegionalIndependenceLoss,
    device: torch.device,
    config: Dict[str, object],
) -> Dict[str, float]:
    """Run one epoch with FP16 mixed precision, Effort losses, RIL, and optional AGDA."""
    model.train()
    ril_full.train()
    ril_face.train()
    ce_loss_fn = nn.CrossEntropyLoss()

    grad_accum = int(config["grad_accum_steps"])
    lambda_orth = float(config["lambda_orth"])
    lambda_ksv = float(config["lambda_ksv"])
    lambda_ril = float(config["lambda_ril"])
    use_agda = bool(config["use_agda"])
    agda_prob = float(config["agda_probability"])

    running_loss = 0.0
    correct = 0
    total = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (full_img, face_img, has_face, labels) in enumerate(loader):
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

            # Regional Independence Loss keeps the 4 spotlights separated on both views
            full_spot_mat = out["full_spot_semantic_matrix"]
            assert isinstance(full_spot_mat, torch.Tensor)
            l_ril = ril_full(full_spot_mat, labels)
            if out["face_spot_semantic_matrix"] is not None:
                face_spot_mat = out["face_spot_semantic_matrix"]
                assert isinstance(face_spot_mat, torch.Tensor)
                l_ril = l_ril + ril_face(face_spot_mat, labels, valid_mask=has_face > 0.5)

            # Optional AGDA: blur the brightest spotlight region on a second pass
            if use_agda and float(torch.rand(1).item()) < agda_prob:
                full_maps = out["full_spot_maps"]
                assert isinstance(full_maps, torch.Tensor)
                aug_full = apply_agda(full_img, full_maps.detach())
                aug_face = face_img
                if out["face_spot_maps"] is not None:
                    face_maps = out["face_spot_maps"]
                    assert isinstance(face_maps, torch.Tensor)
                    aug_face = apply_agda(face_img, face_maps.detach())
                out_agda = model(aug_full, aug_face, has_face)
                agda_logits = out_agda["logits"]
                assert isinstance(agda_logits, torch.Tensor)
                l_ce = 0.5 * (l_ce + ce_loss_fn(agda_logits, labels))

            l_orth, l_ksv = model.compute_effort_regularization()
            total_loss = l_ce + (lambda_orth * l_orth) + (lambda_ksv * l_ksv) + (lambda_ril * l_ril)

        scaled_loss = total_loss / grad_accum
        scaler.scale(scaled_loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += float(total_loss.item()) * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

    return {
        "loss": running_loss / max(1, total),
        "accuracy": correct / max(1, total),
    }


@torch.no_grad()
def evaluate_dataset(
    model: DualViewDeepfakeDetector, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """Compute validation/test accuracy and average cross-entropy loss."""
    model.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for full_img, face_img, has_face, labels in loader:
        full_img = full_img.to(device, non_blocking=True)
        face_img = face_img.to(device, non_blocking=True)
        has_face = has_face.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        out = model(full_img, face_img, has_face)
        logits = out["logits"]
        assert isinstance(logits, torch.Tensor)
        total_loss += float(ce_loss_fn(logits, labels).item()) * labels.size(0)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += labels.size(0)

    return {
        "val_loss": total_loss / max(1, total),
        "val_accuracy": correct / max(1, total),
    }


def export_gradcam_samples(
    model: DualViewDeepfakeDetector,
    image_paths: List[str],
    output_dir: str,
    device: torch.device,
) -> None:
    """Save Full-Image, Face-Crop, and Per-Spot Grad-CAM overlays to bring back locally."""
    os.makedirs(output_dir, exist_ok=True)
    explainer = DualViewGradCAMExplainer(model=model, device=device)

    for idx, img_path in enumerate(image_paths):
        pil_img = Image.open(img_path).convert("RGB")
        report = explainer.explain_image(pil_img)

        sample_dir = os.path.join(output_dir, f"sample_{idx:03d}_{report.label}")
        os.makedirs(sample_dir, exist_ok=True)

        overlay_heatmap_on_pil(pil_img, report.full_gradcam).save(
            os.path.join(sample_dir, "full_gradcam.png")
        )
        for spot_i, cam in enumerate(report.full_spot_gradcams, start=1):
            overlay_heatmap_on_pil(pil_img, cam).save(
                os.path.join(sample_dir, f"full_spot_{spot_i}.png")
            )

        if report.has_face and report.selected_face_image is not None and report.face_gradcam is not None:
            overlay_heatmap_on_pil(report.selected_face_image, report.face_gradcam).save(
                os.path.join(sample_dir, "face_gradcam.png")
            )
            for spot_i, cam in enumerate(report.face_spot_gradcams, start=1):
                overlay_heatmap_on_pil(report.selected_face_image, cam).save(
                    os.path.join(sample_dir, f"face_spot_{spot_i}.png")
                )

        summary = {
            "source_image": img_path,
            "prediction": report.label,
            "fake_probability": round(report.fake_probability, 4),
            "real_probability": round(report.real_probability, 4),
            "has_face": report.has_face,
            "num_faces_checked": report.num_faces_checked,
            "selected_face_box": report.selected_face_box,
        }
        with open(os.path.join(sample_dir, "prediction_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


def run_kaggle_training(
    train_samples: List[Tuple[str, int]],
    val_samples: List[Tuple[str, int]],
    sample_explain_paths: Optional[List[str]] = None,
    is_non_face_category: bool = False,
    custom_face_loader: Optional[Callable[[str], Optional[Image.Image]]] = None,
    config: Optional[Dict[str, object]] = None,
) -> DualViewDeepfakeDetector:
    """End-to-end Kaggle training runner for one dataset category in your sequence."""
    cfg = dict(CONFIG)
    if config:
        cfg.update(config)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    img_size = int(cfg["img_size"])
    num_spots = int(cfg["num_spots"])
    rank = int(cfg["effort_residual_rank"])

    resume_path = cfg.get("resume_checkpoint")
    if isinstance(resume_path, str) and os.path.isfile(resume_path):
        print(f"Resuming sequentially from checkpoint: {resume_path}")
        model = load_model_from_checkpoint(resume_path, device=device, pretrained_backbone=False)
    else:
        print("Starting fresh from ImageNet/LVD-142M pretrained DINOv2 ViT-L/14-Reg + Effort...")
        model = DualViewDeepfakeDetector(
            pretrained_backbone=True,
            img_size=img_size,
            effort_residual_rank=rank,
            num_spots=num_spots,
        ).to(device)

    face_extractor = None if (is_non_face_category or custom_face_loader) else PortraitSafeFaceExtractor(device=device)
    train_ds = DatasetCategoryAdapter(
        samples=train_samples,
        img_size=img_size,
        face_extractor=face_extractor,
        custom_face_loader=custom_face_loader,
        is_non_face_category=is_non_face_category,
    )
    val_ds = DatasetCategoryAdapter(
        samples=val_samples,
        img_size=img_size,
        face_extractor=face_extractor,
        custom_face_loader=custom_face_loader,
        is_non_face_category=is_non_face_category,
    )

    batch_size = int(cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ril_full = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    ril_face = RegionalIndependenceLoss(num_spots=num_spots, spot_dim=256).to(device)
    if isinstance(resume_path, str) and os.path.isfile(resume_path):
        prev_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        if prev_ckpt.get("ril_full_state_dict") is not None:
            ril_full.load_state_dict(prev_ckpt["ril_full_state_dict"])
        if prev_ckpt.get("ril_face_state_dict") is not None:
            ril_face.load_state_dict(prev_ckpt["ril_face_state_dict"])

    # Optimize ONLY trainable parameters (Effort residual slices + Multi-Spot heads + Classifier)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = -1.0
    dataset_name = str(cfg["dataset_name"])
    ckpt_dir = str(cfg["checkpoint_dir"])
    out_dir = str(cfg["output_dir"])
    best_ckpt_path = os.path.join(ckpt_dir, f"{dataset_name}_best.pth")

    for epoch in range(1, int(cfg["epochs"]) + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scaler, ril_full, ril_face, device, cfg
        )
        val_metrics = evaluate_dataset(model, val_loader, device)
        print(
            f"[{dataset_name}] Epoch {epoch}/{cfg['epochs']} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} val_acc={val_metrics['val_accuracy']:.4f}"
        )

        if val_metrics["val_accuracy"] > best_val_acc:
            best_val_acc = val_metrics["val_accuracy"]
            save_training_checkpoint(
                best_ckpt_path,
                model,
                optimizer,
                epoch,
                {**train_metrics, **val_metrics},
                dataset_name,
                ril_full=ril_full,
                ril_face=ril_face,
            )

    if sample_explain_paths:
        export_gradcam_samples(
            model, sample_explain_paths, os.path.join(out_dir, dataset_name), device
        )
    return model


if __name__ == "__main__":
    # When running locally on your laptop, keep CPU threads bounded for thermal safety
    configure_local_safety(num_threads=2)
    print(
        "Kaggle training template ready. Connect your dataset paths inside "
        "`run_kaggle_training` on Kaggle and download saved checkpoints back here."
    )
