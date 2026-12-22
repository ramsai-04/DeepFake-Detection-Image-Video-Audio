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
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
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
from image_v2_model import (  # noqa: E402
    DOMAIN_NAMES,
    ForensicV2Explainer,
    HybridForensicV2,
)


CHECKPOINT_PRIORITY: Tuple[str, ...] = (
    "best_v2_robust.pth",
    "best_c40.pth",
    "best_c23.pth",
    "best_c0.pth",
    "latest_recovery_v2.pth",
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
    """Thread-safe holder around V2 (`HybridForensicV2`) and V1 (`DualViewDeepfakeDetector`) explainers."""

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
        self.model_version: str = "v1"
        self.architecture_label: str = "DINOv2 ViT-L/14-Reg + EFFORT + Multi-Spot (V1)"
        self.temperature: Optional[float] = None
        self.model_loaded: bool = False
        self.load_error: Optional[str] = None
        self.model: Optional[Union[DualViewDeepfakeDetector, HybridForensicV2]] = None
        self.explainer: Optional[Union[DualViewGradCAMExplainer, ForensicV2Explainer]] = None
        self.try_load()

    @property
    def default_profile(self) -> str:
        # Both V1 and V2 achieve strong Real/Fake balance near τ=0.5881 (V2 Celeb-DF Oracle = 0.589)
        return "pooled"

    def try_load(self) -> bool:
        """Attempt to load the trained V2 or V1 model checkpoint safely without crashing startup."""
        with self._lock:
            if self.model_loaded and self.explainer is not None:
                return True

            self.checkpoint_path = resolve_checkpoint_path(self._explicit_ckpt)
            if self.checkpoint_path is None:
                self.load_error = (
                    f"No trained checkpoint found in {CHECKPOINTS_DIR}. "
                    "Place best_v2_robust.pth (or best_c40.pth) there to enable live inference."
                )
                return False

            if importlib.util.find_spec("timm") is None:
                self.load_error = "Python package 'timm' is not installed in the active environment."
                return False
            if importlib.util.find_spec("facenet_pytorch") is None:
                self.load_error = "Python package 'facenet-pytorch' is not installed in the active environment."
                return False

            try:
                ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                is_v2 = (
                    ckpt.get("arch") == "HybridForensicV2"
                    or ("model_state" in ckpt and "model_state_dict" not in ckpt)
                )

                if is_v2:
                    cfg = dict(ckpt.get("config", {})) if isinstance(ckpt.get("config"), dict) else {}
                    detector_v2 = HybridForensicV2(
                        pretrained_backbone=False,
                        dino_img_size=int(cfg.get("dino_img_size", 336)),
                        native_img_size=int(cfg.get("native_img_size", 448)),
                        early_effort_rank=int(cfg.get("early_effort_rank", 2)),
                        late_effort_rank=int(cfg.get("late_effort_rank", 4)),
                        effort_split_block=int(cfg.get("effort_split_block", 12)),
                        texture_block_index=int(cfg.get("texture_block_index", 11)),
                        enable_spectral_noise=bool(cfg.get("enable_spectral_noise", True)),
                        enable_conf_pooling=bool(cfg.get("enable_conf_pooling", True)),
                        enable_domain_head=bool(cfg.get("enable_domain_head", True)),
                        use_grad_checkpointing=False,
                        dropout=float(cfg.get("dropout", 0.25)),
                    )
                    detector_v2.load_state_dict(ckpt["model_state"], strict=True)
                    best_score = ckpt.get("best_robust_score")
                    ep_raw = ckpt.get("epoch")
                    self.checkpoint_epoch = int(ep_raw) if ep_raw is not None else None
                    self.checkpoint_tier = (
                        f"v2_phase1 (robust={float(best_score):.4f})"
                        if best_score is not None
                        else "v2_phase1"
                    )
                    del ckpt
                    detector_v2 = detector_v2.to(self.device)
                    detector_v2.eval()

                    extractor = PortraitSafeFaceExtractor(device=self.device)
                    self.model = detector_v2
                    self.model_version = "v2"
                    self.temperature = round(float(torch.exp(detector_v2.log_temperature).item()), 4)
                    self.architecture_label = (
                        f"V2 3-Clue Hybrid: DINOv2 + Effort ({cfg.get('early_effort_rank', 2)}->{cfg.get('late_effort_rank', 4)}) "
                        f"+ {cfg.get('native_img_size', 448)}px SRM/FFT + ConfPool"
                    )
                    self.explainer = ForensicV2Explainer(
                        model=detector_v2,
                        face_extractor=extractor,
                        device=self.device,
                        fake_threshold=THRESHOLD_PROFILES["pooled"].fake_threshold,
                    )
                else:
                    img_size = int(ckpt.get("img_size", 336))
                    effort_rank = int(ckpt.get("effort_residual_rank", 1))
                    num_spots = int(ckpt.get("num_spots", 4))
                    self.checkpoint_tier = str(ckpt.get("tier")) if ckpt.get("tier") is not None else None
                    self.checkpoint_epoch = int(ckpt["epoch"]) + 1 if ckpt.get("epoch") is not None else None

                    detector_v1 = DualViewDeepfakeDetector(
                        pretrained_backbone=False,
                        img_size=img_size,
                        effort_residual_rank=effort_rank,
                        num_spots=num_spots,
                        use_grad_checkpointing=False,
                    )
                    detector_v1.load_state_dict(ckpt["model_state_dict"], strict=True)
                    del ckpt
                    detector_v1 = detector_v1.to(self.device)
                    detector_v1.eval()

                    extractor = PortraitSafeFaceExtractor(device=self.device)
                    self.model = detector_v1
                    self.model_version = "v1"
                    self.temperature = None
                    self.architecture_label = (
                        f"DINOv2 ViT-L/14-Reg + EFFORT (SVD rank={effort_rank}) + Multi-Spot (M={num_spots})"
                    )
                    self.explainer = DualViewGradCAMExplainer(
                        model=detector_v1,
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
        def_prof = self.default_profile
        return {
            "status": "ok" if self.model_loaded else "waiting_for_model",
            "model_loaded": self.model_loaded,
            "model_version": self.model_version,
            "checkpoint_name": self.checkpoint_path.name if self.checkpoint_path else None,
            "checkpoint_tier": self.checkpoint_tier,
            "checkpoint_epoch": self.checkpoint_epoch,
            "temperature": self.temperature,
            "expected_checkpoints_dir": str(CHECKPOINTS_DIR),
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "architecture": self.architecture_label,
            "default_profile": def_prof,
            "default_fake_threshold": THRESHOLD_PROFILES[def_prof].fake_threshold,
            "dependencies": {
                "timm": has_timm,
                "facenet_pytorch": has_facenet,
            },
            "message": (
                f"Image {self.model_version.upper()} forensic engine loaded and ready."
                if self.model_loaded
                else (self.load_error or "Model not loaded.")
            ),
        }

    def _predict_v2_no_grad(self, explainer: ForensicV2Explainer, work_img: Image.Image) -> Dict[str, object]:
        """Fast forward-only V2 scoring when heatmap overlays are disabled."""
        with torch.no_grad():
            full_b, face_b, has_f, faces = explainer._prepare_unit_views(work_img)
            out = explainer.model(
                full_b.to(explainer.device),
                face_b.to(explainer.device),
                has_f.to(explainer.device),
            )
            fake_probs = out["fake_prob"]
            assert isinstance(fake_probs, torch.Tensor)
            best_idx = int(torch.argmax(fake_probs).item())
            fake_prob = float(fake_probs[best_idx].item())
            real_prob = float(out["real_prob"][best_idx].item())  # type: ignore[index]
            conf_score = float(out["full_confidence_map"][best_idx].mean().item())  # type: ignore[index]
            temp_val = float(out["temperature"].item())  # type: ignore[union-attr]

            dom_probs_t = out.get("domain_probs")
            if isinstance(dom_probs_t, torch.Tensor):
                dp = dom_probs_t[best_idx].detach().float().cpu().tolist()
                dom_dict = {name: round(float(val), 4) for name, val in zip(DOMAIN_NAMES, dp)}
                dom_tag = DOMAIN_NAMES[int(np.argmax(dp))]
            else:
                dom_dict = {}
                dom_tag = None

            return {
                "fake_probability": fake_prob,
                "real_probability": real_prob,
                "confidence_score": conf_score,
                "domain_tag": dom_tag,
                "domain_probabilities": dom_dict,
                "temperature": temp_val,
                "has_face": len(faces) > 0,
                "num_faces_checked": len(faces),
                "selected_face_index": best_idx if faces else None,
                "selected_face_box": list(faces[best_idx].box) if faces else None,
                "face_scores": [
                    {
                        "face_index": i,
                        "fake_probability": round(float(fp_val), 4),
                        "box": list(faces[i].box),
                    }
                    for i, fp_val in enumerate(fake_probs.detach().cpu().tolist())
                ]
                if faces
                else [],
            }

    def analyze_image(
        self,
        image: Image.Image,
        threshold_profile: Optional[str] = None,
        include_gradcam: bool = True,
    ) -> Dict[str, object]:
        """Run face extraction, calibrated scoring, and optional Grad-CAM / V2 forensic overlays."""
        if not self.model_loaded or self.explainer is None:
            if not self.try_load() or self.explainer is None:
                raise RuntimeError(self.load_error or "Image model is not loaded yet.")

        resolved_profile = (
            self.default_profile
            if (not threshold_profile or threshold_profile == "auto")
            else threshold_profile
        )
        profile = THRESHOLD_PROFILES.get(resolved_profile)
        if profile is None:
            raise ValueError(f"Unknown threshold_profile '{resolved_profile}'. Valid: {list(THRESHOLD_PROFILES)}")

        work_img = _resize_for_safe_inference(image, max_side=1280)
        t0 = time.perf_counter()
        use_amp = self.device.type == "cuda"
        is_v2_explainer = isinstance(self.explainer, ForensicV2Explainer)

        full_anom_png: Optional[str] = None
        full_conf_png: Optional[str] = None
        face_anom_png: Optional[str] = None
        face_conf_png: Optional[str] = None
        confidence_score: Optional[float] = None
        domain_tag: Optional[str] = None
        domain_probabilities: Dict[str, float] = {}
        temperature_val: Optional[float] = self.temperature
        face_scores: List[Dict[str, object]] = []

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
                    original_png = _pil_to_png_data_url(preview_full, max_side=640, quality=75)
                    full_cam_png = _pil_to_png_data_url(
                        overlay_heatmap_on_pil(preview_full, report.full_gradcam),
                        max_side=640,
                        quality=75,
                    )

                    face_crop_png: Optional[str] = None
                    face_cam_png: Optional[str] = None
                    if report.has_face and report.selected_face_image is not None:
                        preview_face = _resize_preview_if_needed(report.selected_face_image, max_side=640)
                        face_crop_png = _pil_to_png_data_url(preview_face, max_side=640, quality=75)
                        if report.face_gradcam is not None:
                            face_cam_png = _pil_to_png_data_url(
                                overlay_heatmap_on_pil(preview_face, report.face_gradcam),
                                max_side=640,
                                quality=75,
                            )

                    if is_v2_explainer:
                        confidence_score = round(float(report.confidence_score), 4)  # type: ignore[attr-defined]
                        domain_tag = str(report.domain_tag)  # type: ignore[attr-defined]
                        domain_probabilities = dict(report.domain_probabilities)  # type: ignore[attr-defined]
                        temperature_val = round(float(report.temperature), 4)  # type: ignore[attr-defined]
                        face_scores = list(getattr(report, "face_scores", []))
                        full_anom_png = _pil_to_png_data_url(
                            overlay_heatmap_on_pil(preview_full, report.full_anomaly_map),  # type: ignore[attr-defined]
                            max_side=640,
                            quality=75,
                        )
                        full_conf_png = _pil_to_png_data_url(
                            overlay_heatmap_on_pil(preview_full, report.full_confidence_map),  # type: ignore[attr-defined]
                            max_side=640,
                            quality=75,
                        )
                        if report.has_face and report.selected_face_image is not None:
                            preview_face = _resize_preview_if_needed(report.selected_face_image, max_side=640)
                            if report.face_anomaly_map is not None:  # type: ignore[attr-defined]
                                face_anom_png = _pil_to_png_data_url(
                                    overlay_heatmap_on_pil(preview_face, report.face_anomaly_map),  # type: ignore[attr-defined]
                                    max_side=640,
                                    quality=75,
                                )
                            if report.face_confidence_map is not None:  # type: ignore[attr-defined]
                                face_conf_png = _pil_to_png_data_url(
                                    overlay_heatmap_on_pil(preview_face, report.face_confidence_map),  # type: ignore[attr-defined]
                                    max_side=640,
                                    quality=75,
                                )
                        full_spots: List[str] = []
                        face_spots: List[str] = []
                    else:
                        preview_spot = _resize_preview_if_needed(work_img, max_side=448)
                        full_spots = [
                            _pil_to_png_data_url(
                                overlay_heatmap_on_pil(preview_spot, cam),
                                max_side=448,
                                quality=72,
                            )
                            for cam in report.full_spot_gradcams  # type: ignore[attr-defined]
                        ]
                        face_spots = []
                        if report.has_face and report.selected_face_image is not None:
                            preview_face_spot = _resize_preview_if_needed(report.selected_face_image, max_side=448)
                            face_spots = [
                                _pil_to_png_data_url(
                                    overlay_heatmap_on_pil(preview_face_spot, cam),
                                    max_side=448,
                                    quality=72,
                                )
                                for cam in report.face_spot_gradcams  # type: ignore[attr-defined]
                            ]
                else:
                    if is_v2_explainer:
                        pred = self._predict_v2_no_grad(self.explainer, work_img)  # type: ignore[arg-type]
                        confidence_score = round(float(pred["confidence_score"]), 4)  # type: ignore[arg-type]
                        domain_tag = pred["domain_tag"]  # type: ignore[assignment]
                        domain_probabilities = dict(pred["domain_probabilities"])  # type: ignore[arg-type]
                        temperature_val = round(float(pred["temperature"]), 4)  # type: ignore[arg-type]
                        face_scores = list(pred.get("face_scores", []))  # type: ignore[arg-type]
                    else:
                        pred = self.explainer.predict_image(work_img)  # type: ignore[union-attr]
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
        active_ver = "v2" if is_v2_explainer else "v1"

        return {
            "label": label,
            "fake_probability": round(fake_prob, 6),
            "real_probability": round(real_prob, 6),
            "decision_threshold": profile.fake_threshold,
            "threshold_profile": profile.id,
            "threshold_label": profile.label,
            "model_version": active_ver,
            "architecture": self.architecture_label,
            "confidence_score": confidence_score,
            "domain_tag": domain_tag,
            "domain_probabilities": domain_probabilities,
            "temperature": temperature_val,
            "has_face": has_face,
            "num_faces_checked": num_faces,
            "selected_face_index": sel_idx,
            "selected_face_box": sel_box,
            "face_scores": face_scores,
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
                "full_anomaly_png": full_anom_png,
                "full_confidence_png": full_conf_png,
                "face_anomaly_png": face_anom_png,
                "face_confidence_png": face_conf_png,
                "full_spot_gradcams": full_spots,
                "face_spot_gradcams": face_spots,
            },
        }
