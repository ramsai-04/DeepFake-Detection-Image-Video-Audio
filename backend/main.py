"""FastAPI server for the DeepFake-Detection web workstation (Image live; Video/Audio next)."""

from __future__ import annotations

import asyncio
from io import BytesIO
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional
import warnings

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from .image_service import ImageModelService, THRESHOLD_PROFILES


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", "20000000"))
MAX_CONCURRENT_INFERENCES = int(os.getenv("MAX_CONCURRENT_INFERENCES", "1"))
ALLOWED_MEDIA_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
DEFAULT_ORIGINS = (
    "http://127.0.0.1:8000,http://localhost:8000,"
    "http://127.0.0.1:5500,http://localhost:5500"
)
ALLOW_ORIGINS = [o.strip() for o in os.getenv("ALLOW_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]

if MAX_UPLOAD_BYTES <= 0 or MAX_IMAGE_PIXELS <= 0 or MAX_CONCURRENT_INFERENCES <= 0:
    raise RuntimeError("Upload, pixel, and concurrency limits must be positive.")

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
warnings.simplefilter("error", Image.DecompressionBombWarning)
inference_semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)


class ImageVisuals(BaseModel):
    original_png: str
    full_gradcam_png: Optional[str] = None
    face_crop_png: Optional[str] = None
    face_gradcam_png: Optional[str] = None
    full_anomaly_png: Optional[str] = None
    full_confidence_png: Optional[str] = None
    face_anomaly_png: Optional[str] = None
    face_confidence_png: Optional[str] = None
    full_spot_gradcams: List[str] = Field(default_factory=list)
    face_spot_gradcams: List[str] = Field(default_factory=list)


class ImagePredictionResponse(BaseModel):
    label: str
    fake_probability: float = Field(ge=0.0, le=1.0)
    real_probability: float = Field(ge=0.0, le=1.0)
    decision_threshold: float = Field(ge=0.0, le=1.0)
    threshold_profile: str
    threshold_label: str
    model_version: str = "v1"
    architecture: Optional[str] = None
    confidence_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    domain_tag: Optional[str] = None
    domain_probabilities: Dict[str, float] = Field(default_factory=dict)
    temperature: Optional[float] = None
    has_face: bool
    num_faces_checked: int
    selected_face_index: Optional[int] = None
    selected_face_box: Optional[List[int]] = None
    face_scores: List[Dict[str, object]] = Field(default_factory=list)
    image_width: int
    image_height: int
    checkpoint_name: Optional[str] = None
    latency_ms: float
    gradcam_enabled: bool
    visuals: ImageVisuals


def create_app(model_service: Optional[ImageModelService] = None) -> FastAPI:
    """Construct the FastAPI application cleanly for both serving and unit testing."""
    service = model_service or ImageModelService()

    app = FastAPI(
        title="DeepFake Detection Workstation API",
        description=(
            "Multimodal DeepFake Forensics (Image V2 3-Clue Hybrid + V1 fallback live). "
            "Predictions are forensic estimates, not definitive proof."
        ),
        version="2.1.0",
    )
    app.state.image_service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOW_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health() -> Dict[str, object]:
        return app.state.image_service.status_dict()

    @app.get("/api/image/profiles")
    def image_profiles() -> List[Dict[str, object]]:
        return [
            {
                "id": p.id,
                "label": p.label,
                "fake_threshold": p.fake_threshold,
                "description": p.description,
            }
            for p in THRESHOLD_PROFILES.values()
        ]

    @app.post("/api/image/predict", response_model=ImagePredictionResponse)
    async def predict_image(
        file: UploadFile = File(...),
        threshold_profile: Optional[str] = Form(None),
        include_gradcam: bool = Form(True),
    ):
        try:
            image = _decode_image(await _read_limited_upload(file))
            svc: ImageModelService = app.state.image_service
            if not svc.model_loaded and not svc.try_load():
                raise HTTPException(
                    status_code=503,
                    detail=svc.load_error or "Trained image checkpoint is not loaded yet.",
                )
            try:
                async with inference_semaphore:
                    result = await run_in_threadpool(
                        svc.analyze_image,
                        image,
                        threshold_profile,
                        include_gradcam,
                    )
            except ValueError as err:
                raise HTTPException(status_code=422, detail=str(err)) from err
            except RuntimeError as err:
                raise HTTPException(status_code=503, detail=str(err)) from err
            return result
        except HTTPException:
            raise
        except Exception:
            logger.exception("Unexpected image inference failure")
            raise HTTPException(status_code=500, detail="Unable to analyze the image.") from None
        finally:
            await file.close()

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers={"Cache-Control": "no-store"},
        )

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


async def _read_limited_upload(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_MEDIA_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image.")

    content = bytearray()
    while chunk := await file.read(1024 * 1024):
        content.extend(chunk)
        if len(content) > MAX_UPLOAD_BYTES:
            limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            raise HTTPException(status_code=413, detail=f"Image must be {limit_mb} MB or smaller.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    return bytes(content)


def _decode_image(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(image_bytes)) as src:
            if src.format not in ALLOWED_FORMATS:
                raise ValueError("Unsupported image format")
            src.verify()
        with Image.open(BytesIO(image_bytes)) as src:
            img = ImageOps.exif_transpose(src)
            img.load()
            return img.copy()
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        OSError,
        ValueError,
    ) as err:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid JPEG, PNG, or WebP image.") from err


app = create_app()
