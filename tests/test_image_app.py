"""Bounded CPU verification tests for the DeepFake Forensics backend & frontend."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from fastapi.testclient import TestClient  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_MODEL_DIR = REPO_ROOT / "image_model"
for p in (str(REPO_ROOT), str(IMAGE_MODEL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import image_deepfake_model as idm  # noqa: E402
import image_v2_model as iv2  # noqa: E402
from backend.image_service import ImageModelService, THRESHOLD_PROFILES  # noqa: E402
from backend.main import create_app  # noqa: E402


class _TinyAttn(nn.Module):
    def __init__(self, dim: int = 48) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5), dim=-1)
        return self.proj(attn @ v)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 48) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _TinyAttn(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _TinyViT(nn.Module):
    def __init__(self, img_size: int = 28, patch_size: int = 14, embed_dim: int = 48) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 5
        grid = img_size // patch_size
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_embed.patch_size = (patch_size, patch_size)
        self.prefix_tokens = nn.Parameter(torch.zeros(1, 5, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid, embed_dim))
        self.blocks = nn.ModuleList([_TinyBlock(embed_dim), _TinyBlock(embed_dim)])
        self.norm = nn.LayerNorm(embed_dim)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        return None

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        p = self.patch_embed.proj(images).flatten(2).transpose(1, 2) + self.pos_embed
        pref = self.prefix_tokens.expand(images.shape[0], -1, -1)
        x = torch.cat([pref, p], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class _DummyMTCNN:
    def __init__(self, **_kwargs) -> None:
        pass

    def detect(self, rgb: Image.Image):
        w, h = rgb.size
        return np.array([[10.0, 10.0, float(w - 10), float(h - 10)]]), np.array([0.99])


def _make_png_bytes(width: int = 160, height: int = 160) -> bytes:
    arr = np.full((height, width, 3), fill_value=140, dtype=np.uint8)
    arr[40:120, 40:120, 0] = 210
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestImageApp(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_timm = idm.timm
        self._orig_mtcnn = idm.MTCNN

    def tearDown(self) -> None:
        idm.timm = self._orig_timm
        idm.MTCNN = self._orig_mtcnn

    def test_frontend_static_and_waiting_health(self) -> None:
        svc = ImageModelService(checkpoint_path="image_model/checkpoints/__missing__.pth", device_preference="cpu")
        app = create_app(model_service=svc)
        client = TestClient(app)

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("DEEPFAKE FORENSICS", home.text)
        self.assertIn("app.js", home.text)

        css = client.get("/style.css")
        self.assertEqual(css.status_code, 200)
        js = client.get("/app.js")
        self.assertEqual(js.status_code, 200)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        h_json = health.json()
        self.assertEqual(h_json["status"], "waiting_for_model")
        self.assertFalse(h_json["model_loaded"])

        profiles = client.get("/api/image/profiles")
        self.assertEqual(profiles.status_code, 200)
        ids = [p["id"] for p in profiles.json()]
        self.assertEqual(ids, list(THRESHOLD_PROFILES.keys()))

        # Returns 503 cleanly when checkpoint is missing
        resp = client.post(
            "/api/image/predict",
            files={"file": ("face.png", _make_png_bytes(), "image/png")},
        )
        self.assertEqual(resp.status_code, 503)

    def test_upload_validation_and_live_gradcam_pipeline(self) -> None:
        idm.timm = SimpleNamespace(
            create_model=lambda *_args, **_kw: _TinyViT(img_size=28, patch_size=14, embed_dim=48)
        )
        idm.MTCNN = _DummyMTCNN

        svc = ImageModelService(checkpoint_path="image_model/checkpoints/__missing__.pth", device_preference="cpu")
        detector = idm.DualViewDeepfakeDetector(
            pretrained_backbone=True,
            img_size=28,
            effort_residual_rank=1,
            texture_block_index=1,
            num_spots=4,
            head_dim=64,
        )
        detector.eval()
        svc.model = detector
        svc.explainer = idm.DualViewGradCAMExplainer(
            model=detector,
            face_extractor=idm.PortraitSafeFaceExtractor(device=torch.device("cpu")),
            device=torch.device("cpu"),
        )
        svc.model_loaded = True
        svc.load_error = None

        app = create_app(model_service=svc)
        client = TestClient(app)

        # Reject invalid mime & corrupt bytes
        bad_mime = client.post("/api/image/predict", files={"file": ("bad.txt", b"hello", "text/plain")})
        self.assertEqual(bad_mime.status_code, 415)
        bad_img = client.post("/api/image/predict", files={"file": ("bad.png", b"not-a-png", "image/png")})
        self.assertEqual(bad_img.status_code, 400)
        bad_prof = client.post(
            "/api/image/predict",
            files={"file": ("face.png", _make_png_bytes(), "image/png")},
            data={"threshold_profile": "invalid_name", "include_gradcam": "true"},
        )
        self.assertEqual(bad_prof.status_code, 422)

        # Valid prediction + Grad-CAM + 4-Spot response
        ok = client.post(
            "/api/image/predict",
            files={"file": ("face.png", _make_png_bytes(), "image/png")},
            data={"threshold_profile": "pooled", "include_gradcam": "true"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.headers.get("cache-control"), "no-store")
        body = ok.json()
        self.assertIn(body["label"], ("REAL", "FAKE"))
        self.assertEqual(body["decision_threshold"], 0.5881)
        self.assertTrue(body["has_face"])
        self.assertEqual(body["num_faces_checked"], 1)
        self.assertEqual(len(body["selected_face_box"]), 4)
        self.assertTrue(body["visuals"]["full_gradcam_png"].startswith(("data:image/webp;base64,", "data:image/png;base64,")))
        self.assertTrue(body["visuals"]["face_gradcam_png"].startswith(("data:image/webp;base64,", "data:image/png;base64,")))
        self.assertEqual(len(body["visuals"]["full_spot_gradcams"]), 4)
        self.assertEqual(len(body["visuals"]["face_spot_gradcams"]), 4)

        # Verify threshold profile comparison changes decision cleanly on fixed score (`0.55`)
        orig_explain = svc.explainer.explain_image
        fake_report = orig_explain(Image.open(BytesIO(_make_png_bytes())))
        fake_report.fake_probability = 0.55
        fake_report.real_probability = 0.45
        svc.explainer.explain_image = lambda _img: fake_report

        std_resp = client.post(
            "/api/image/predict",
            files={"file": ("face.png", _make_png_bytes(), "image/png")},
            data={"threshold_profile": "standard", "include_gradcam": "true"},
        )
        pooled_resp = client.post(
            "/api/image/predict",
            files={"file": ("face.png", _make_png_bytes(), "image/png")},
            data={"threshold_profile": "pooled", "include_gradcam": "true"},
        )
        self.assertEqual(std_resp.json()["label"], "FAKE")
        self.assertEqual(pooled_resp.json()["label"], "REAL")

    def test_v2_checkpoint_autoload_and_forensic_endpoints(self) -> None:
        class _V2MockBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_features = 64
                self.num_prefix_tokens = 5
                self.patch_embed = nn.Module()
                self.patch_embed.patch_size = (14, 14)
                self.proj = nn.Conv2d(3, 64, kernel_size=14, stride=14)
                self.prefix = nn.Parameter(torch.zeros(1, 5, 64))
                self.blocks = nn.ModuleList([_TinyBlock(64), _TinyBlock(64)])

            def forward_features(self, images: torch.Tensor) -> torch.Tensor:
                p = self.proj(images).flatten(2).transpose(1, 2)
                pref = self.prefix.expand(images.shape[0], -1, -1)
                x = torch.cat([pref, p], dim=1)
                for blk in self.blocks:
                    x = blk(x)
                return x

        idm.MTCNN = _DummyMTCNN
        with patch.object(iv2.timm, "create_model", side_effect=lambda *_a, **_kw: _V2MockBackbone()):
            det_v2 = iv2.HybridForensicV2(
                pretrained_backbone=False,
                dino_img_size=336,
                native_img_size=448,
                early_effort_rank=2,
                late_effort_rank=4,
                effort_split_block=1,
                texture_block_index=1,
            )
            with torch.no_grad():
                det_v2.log_temperature.fill_(float(np.log(0.6095)))

            with tempfile.TemporaryDirectory() as tmp:
                ckpt_p = Path(tmp) / "best_v2_robust.pth"
                torch.save(
                    {
                        "arch": "HybridForensicV2",
                        "model_state": det_v2.state_dict(),
                        "epoch": 12,
                        "best_robust_score": 0.9012,
                        "config": {
                            "dino_img_size": 336,
                            "native_img_size": 448,
                            "early_effort_rank": 2,
                            "late_effort_rank": 4,
                            "effort_split_block": 1,
                            "texture_block_index": 1,
                        },
                    },
                    ckpt_p,
                )

                svc = ImageModelService(checkpoint_path=str(ckpt_p), device_preference="cpu")
                app = create_app(model_service=svc)
                client = TestClient(app)

                health = client.get("/health").json()
                self.assertTrue(health["model_loaded"])
                self.assertEqual(health["model_version"], "v2")
                self.assertEqual(health["default_profile"], "pooled")
                self.assertAlmostEqual(health["temperature"], 0.6095, places=3)

                # With Grad-CAM + V2 Anomaly & Trust overlays
                r_cam = client.post(
                    "/api/image/predict",
                    files={"file": ("face.png", _make_png_bytes(224, 224), "image/png")},
                    data={"include_gradcam": "true"},
                )
                self.assertEqual(r_cam.status_code, 200)
                body = r_cam.json()
                self.assertEqual(body["model_version"], "v2")
                self.assertEqual(body["threshold_profile"], "pooled")
                self.assertEqual(body["decision_threshold"], 0.5881)
                self.assertIn(body["domain_tag"], iv2.DOMAIN_NAMES)
                self.assertEqual(set(body["domain_probabilities"].keys()), set(iv2.DOMAIN_NAMES))
                self.assertIsNotNone(body["confidence_score"])
                self.assertTrue(body["visuals"]["full_anomaly_png"].startswith("data:image/webp;base64,"))
                self.assertTrue(body["visuals"]["full_confidence_png"].startswith("data:image/webp;base64,"))
                self.assertTrue(body["visuals"]["face_anomaly_png"].startswith("data:image/webp;base64,"))
                self.assertTrue(body["visuals"]["face_confidence_png"].startswith("data:image/webp;base64,"))

                # Without Grad-CAM (fast forward path)
                r_fast = client.post(
                    "/api/image/predict",
                    files={"file": ("face.png", _make_png_bytes(224, 224), "image/png")},
                    data={"include_gradcam": "false"},
                )
                self.assertEqual(r_fast.status_code, 200)
                fast_body = r_fast.json()
                self.assertEqual(fast_body["model_version"], "v2")
                self.assertIsNone(fast_body["visuals"]["full_anomaly_png"])
                self.assertIn(fast_body["domain_tag"], iv2.DOMAIN_NAMES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
