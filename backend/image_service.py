"""Local inference & Grad-CAM service for the DINOv2 + EFFORT + Multi-Spot Image model."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

from PIL import Image
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_MODEL_DIR = PROJECT_ROOT / "image_model"
CHECKPOINTS_DIR = IMAGE_MODEL_DIR / "checkpoints"

if str(IMAGE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_MODEL_DIR))

from image_deepfake_model import (  # noqa: E402
    CLASS_NAMES,
    DualViewDeepfakeDetector,
    DualViewGradCAMExplainer,
    FAKE_INDEX,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
    configure_local_safety,
    overlay_heatmap_on_pil,
)


CHECKPOINT_PRIORITY: Tuple[str, ...] = (
    "best_c40.pth",
    "best_c23.pth",
    "best_c0.pth",
    "latest_recovery.pth",
)


@dataclass(frozen=True)
class ThresholdProfile:
    """Calibrated decision cutoff profile (`fake_probability >= fake_threshold` -> FAKE)."""

    id: str
    label: str
    fake_threshold: float
    description: str


THRESHOLD_PROFILES: Dict[str, ThresholdProfile] = {
    "pooled": ThresholdProfile(
        id="pooled",
        label="Calibrated Balanced (Recommended)",
        fake_threshold=0.5881,
        description="Pooled validation EER threshold from best_c40.pth (1 - 0.4119) for mixed/unknown image quality.",
    ),
    "c40": ThresholdProfile(
        id="c40",
        label="Heavy Compression (Social Media / c40)",
        fake_threshold=0.5980,
        description="Validation EER threshold tuned for heavily compressed images (1 - 0.402).",
    ),
    "c23": ThresholdProfile(
        id="c23",
        label="Light Compression (c23)",
        fake_threshold=0.4520,
        description="Validation EER threshold tuned for lightly compressed video/frames (1 - 0.548).",
    ),
    "c0": ThresholdProfile(
        id="c0",
        label="Raw / Uncompressed (c0)",
        fake_threshold=0.9600,
        description="High-precision uncompressed cutoff (1 - 0.040) that minimizes false alarms on crisp photos.",
    ),
    "standard": ThresholdProfile(
        id="standard",
        label="Unbiased 0.50 Cutoff",
        fake_threshold=0.5000,
        description="Raw symmetric 50% probability cutoff without validation calibration.",
    ),
}


def _resize_preview_if_needed(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale display-only previews without touching the full-resolution inference image."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    return rgb.resize(
        (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
        Image.Resampling.BILINEAR,
    )


def _pil_to_png_data_url(image: Image.Image, max_side: int = 640, quality: int = 75) -> str:
    """Encode a lightweight WebP preview data URL so Grad-CAM responses transfer quickly."""
    preview = _resize_preview_if_needed(image, max_side=max_side)
    buf = BytesIO()
    preview.save(buf, format="WEBP", quality=quality, method=4)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/webp;base64,{encoded}"


def _resize_for_safe_inference(image: Image.Image, max_side: int = 1280) -> Image.Image:
    """Downscale giant camera photos cleanly to protect local VRAM while keeping facial detail."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)


def resolve_checkpoint_path(explicit_path: Optional[str] = None) -> Optional[Path]:
    """Find a local trained `.pth` checkpoint in explicit env path or `image_model/checkpoints/`."""
    candidate = explicit_path or os.getenv("IMAGE_CHECKPOINT_PATH")
    if candidate:
        p = Path(candidate)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p if p.is_file() else None

    for name in CHECKPOINT_PRIORITY:
        p = CHECKPOINTS_DIR / name
        if p.is_file():
            return p
    return None


def resolve_inference_device(requested: Optional[str] = None) -> torch.device:
    """Pick RTX GPU when requested/available, else safe CPU."""
    pref = (requested or os.getenv("DEEPFAKE_DEVICE", "auto")).strip().lower()
    if pref == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if pref == "auto":
        return torch.device("cuda:0")
    return torch.device(pref)


class ImageModelService:
    """Thread-safe holder around `DualViewDeepfakeDetector` and `DualViewGradCAMExplainer`."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device_preference: Optional[str] = None,
        num_cpu_threads: int = 2,
    ) -> None:
        configure_local_safety(num_threads=num_cpu_threads)
        self.device = resolve_inference_device(device_preference)
        self._explicit_ckpt = checkpoint_path
        self._lock = threading.Lock()
        self.checkpoint_path: Optional[Path] = None
        self.checkpoint_tier: Optional[str] = None
        self.checkpoint_epoch: Optional[int] = None
        self.model_loaded: bool = False
        self.load_error: Optional[str] = None
        self.model: Optional[DualViewDeepfakeDetector] = None
        self.explainer: Optional[DualViewGradCAMExplainer] = None
        self.try_load()

    def try_load(self) -> bool:
        """Attempt to load the trained model checkpoint safely without crashing startup."""
        with self._lock:
            if self.model_loaded and self.explainer is not None:
                return True

            self.checkpoint_path = resolve_checkpoint_path(self._explicit_ckpt)
            if self.checkpoint_path is None:
                self.load_error = (
                    f"No trained checkpoint found in {CHECKPOINTS_DIR}. "
                    "Place best_c40.pth (or best_c23.pth / best_c0.pth) there to enable live inference."
                )
                return False

            if importlib.util.find_spec("timm") is None:
                self.load_error = "Python package 'timm' is not installed in the active environment."
                return False
            if importlib.util.find_spec("facenet_pytorch") is None:
                self.load_error = "Python package 'facenet-pytorch' is not installed in the active environment."
                return False

            try:
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
                img_size = int(ckpt.get("img_size", 336))
                effort_rank = int(ckpt.get("effort_residual_rank", 1))
                num_spots = int(ckpt.get("num_spots", 4))
                self.checkpoint_tier = str(ckpt.get("tier")) if ckpt.get("tier") is not None else None
                self.checkpoint_epoch = int(ckpt["epoch"]) + 1 if ckpt.get("epoch") is not None else None

                detector = DualViewDeepfakeDetector(
                    pretrained_backbone=False,
                    img_size=img_size,
                    effort_residual_rank=effort_rank,
                    num_spots=num_spots,
                    use_grad_checkpointing=False,
                )
                detector.load_state_dict(ckpt["model_state_dict"], strict=True)
                del ckpt
                detector = detector.to(self.device)
                detector.eval()

                extractor = PortraitSafeFaceExtractor(device=self.device)
                self.model = detector
                self.explainer = DualViewGradCAMExplainer(
                    model=detector,
                    face_extractor=extractor,
                    device=self.device,
                    fake_threshold=THRESHOLD_PROFILES["pooled"].fake_threshold,
                )
                self.model_loaded = True
                self.load_error = None
                return True
            except Exception as exc:  # pragma: no cover - defensive runtime report
                self.model_loaded = False
                self.model = None
                self.explainer = None
                self.load_error = f"Failed to load checkpoint {self.checkpoint_path.name}: {exc}"
                return False

    def status_dict(self) -> Dict[str, object]:
        """Return lightweight readiness & environment summary for `/health`."""
        has_timm = importlib.util.find_spec("timm") is not None
        has_facenet = importlib.util.find_spec("facenet_pytorch") is not None
        return {
            "status": "ok" if self.model_loaded else "waiting_for_model",
            "model_loaded": self.model_loaded,
            "checkpoint_name": self.checkpoint_path.name if self.checkpoint_path else None,
            "checkpoint_tier": self.checkpoint_tier,
            "checkpoint_epoch": self.checkpoint_epoch,
            "expected_checkpoints_dir": str(CHECKPOINTS_DIR),
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "architecture": "DINOv2 ViT-L/14-Reg + EFFORT (SVD rank=1) + Multi-Spot (M=4)",
            "default_profile": "pooled",
            "default_fake_threshold": THRESHOLD_PROFILES["pooled"].fake_threshold,
            "dependencies": {
                "timm": has_timm,
                "facenet_pytorch": has_facenet,
            },
            "message": (
                "Image forensic engine loaded and ready."
                if self.model_loaded
                else (self.load_error or "Model not loaded.")
            ),
        }

    def analyze_image(
        self,
        image: Image.Image,
        threshold_profile: str = "pooled",
        include_gradcam: bool = True,
    ) -> Dict[str, object]:
        """Run face extraction, calibrated scoring, and optional Dual-View Grad-CAM overlays."""
        if not self.model_loaded or self.explainer is None:
            if not self.try_load() or self.explainer is None:
                raise RuntimeError(self.load_error or "Image model is not loaded yet.")

        profile = THRESHOLD_PROFILES.get(threshold_profile)
        if profile is None:
            raise ValueError(f"Unknown threshold_profile '{threshold_profile}'. Valid: {list(THRESHOLD_PROFILES)}")

        work_img = _resize_for_safe_inference(image, max_side=1280)
        t0 = time.perf_counter()
        use_amp = self.device.type == "cuda"

        with self._lock:
            self.explainer.fake_threshold = profile.fake_threshold
            with torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
                if include_gradcam:
                    report = self.explainer.explain_image(work_img)
                    fake_prob = float(report.fake_probability)
                    real_prob = float(report.real_probability)
                    has_face = bool(report.has_face)
                    num_faces = int(report.num_faces_checked)
                    sel_idx = report.selected_face_index
                    sel_box = list(report.selected_face_box) if report.selected_face_box else None

                    preview_full = _resize_preview_if_needed(work_img, max_side=640)
                    preview_spot = _resize_preview_if_needed(work_img, max_side=448)

                    original_png = _pil_to_png_data_url(preview_full, max_side=640, quality=75)
                    full_cam_png = _pil_to_png_data_url(
                        overlay_heatmap_on_pil(preview_full, report.full_gradcam),
                        max_side=640,
                        quality=75,
                    )
                    full_spots = [
                        _pil_to_png_data_url(
                            overlay_heatmap_on_pil(preview_spot, cam),
                            max_side=448,
                            quality=72,
                        )
                        for cam in report.full_spot_gradcams
                    ]

                    face_crop_png: Optional[str] = None
                    face_cam_png: Optional[str] = None
                    face_spots: List[str] = []
                    if report.has_face and report.selected_face_image is not None:
                        preview_face = _resize_preview_if_needed(report.selected_face_image, max_side=640)
                        preview_face_spot = _resize_preview_if_needed(report.selected_face_image, max_side=448)
                        face_crop_png = _pil_to_png_data_url(preview_face, max_side=640, quality=75)
                        if report.face_gradcam is not None:
                            face_cam_png = _pil_to_png_data_url(
                                overlay_heatmap_on_pil(preview_face, report.face_gradcam),
                                max_side=640,
                                quality=75,
                            )
                        face_spots = [
                            _pil_to_png_data_url(
                                overlay_heatmap_on_pil(preview_face_spot, cam),
                                max_side=448,
                                quality=72,
                            )
                            for cam in report.face_spot_gradcams
                        ]
                else:
                    pred = self.explainer.predict_image(work_img)
                    fake_prob = float(pred["fake_probability"])  # type: ignore[arg-type]
                    real_prob = float(pred["real_probability"])  # type: ignore[arg-type]
                    has_face = bool(pred["has_face"])
                    num_faces = int(pred["num_faces_checked"])  # type: ignore[arg-type]
                    sel_idx = pred["selected_face_index"]  # type: ignore[assignment]
                    sel_box = list(pred["selected_face_box"]) if pred["selected_face_box"] else None  # type: ignore[arg-type]
                    original_png = _pil_to_png_data_url(work_img, max_side=640, quality=75)
                    full_cam_png = None
                    face_crop_png = None
                    face_cam_png = None
                    full_spots = []
                    face_spots = []

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        label = CLASS_NAMES[FAKE_INDEX if fake_prob >= profile.fake_threshold else REAL_INDEX]

        return {
            "label": label,
            "fake_probability": round(fake_prob, 6),
            "real_probability": round(real_prob, 6),
            "decision_threshold": profile.fake_threshold,
            "threshold_profile": profile.id,
            "threshold_label": profile.label,
            "has_face": has_face,
            "num_faces_checked": num_faces,
            "selected_face_index": sel_idx,
            "selected_face_box": sel_box,
            "image_width": work_img.width,
            "image_height": work_img.height,
            "checkpoint_name": self.checkpoint_path.name if self.checkpoint_path else None,
            "latency_ms": latency_ms,
            "gradcam_enabled": include_gradcam,
            "visuals": {
                "original_png": original_png,
                "full_gradcam_png": full_cam_png,
                "face_crop_png": face_crop_png,
                "face_gradcam_png": face_cam_png,
                "full_spot_gradcams": full_spots,
                "face_spot_gradcams": face_spots,
            },
        }
