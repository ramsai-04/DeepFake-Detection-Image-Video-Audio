"""Fast CPU unit tests for `image_model/evaluate_ood.py` (no model weights downloaded)."""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

torch.set_num_threads(2)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "image_model"))

from evaluate_ood import (  # noqa: E402
    _jpeg_roundtrip,
    _parse_args,
    _score_pil_batch,
    _standardize_mean_luminance,
    _summarize_predictions,
    _whatsapp_launder,
    load_celebdf_test_records,
    load_dfdc_records,
    load_forgerynet_sample,
    run_ood_evaluation,
)
from image_deepfake_model import FAKE_INDEX, REAL_INDEX  # noqa: E402


class _DummyDetector(nn.Module):
    """Lightweight mock returning deterministic `real_prob` based on image mean."""

    def forward(self, full_img: torch.Tensor, face_img: torch.Tensor, has_face: torch.Tensor):
        score = torch.sigmoid(full_img.mean(dim=(1, 2, 3)) + 0.1 * has_face)
        return {"real_prob": score}


class TestEvaluateOOD(unittest.TestCase):
    def _make_dummy_image(self, path: Path, rgb: tuple[int, int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=rgb).save(path, format="PNG")

    def test_celebdf_txt_fallback_and_canonical_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_p = root / "Celeb-real" / "id0_0001.mp4"
            fake_p = root / "Celeb-synthesis" / "id0_id1_0001.mp4"
            real_p.parent.mkdir(parents=True, exist_ok=True)
            fake_p.parent.mkdir(parents=True, exist_ok=True)
            real_p.write_bytes(b"")
            fake_p.write_bytes(b"")
            (root / "List_of_testing_videos.txt").write_text(
                "1 Celeb-real/id0_0001.mp4\n0 Celeb-synthesis/id0_id1_0001.mp4\n",
                encoding="utf-8",
            )
            recs = load_celebdf_test_records(str(root))
            self.assertEqual(len(recs), 2)
            by_method = {r.method: r.label for r in recs}
            self.assertEqual(by_method["Celeb-real"], REAL_INDEX)
            self.assertEqual(by_method["Celeb-synthesis"], FAKE_INDEX)

    def test_inverted_numeric_manifest_resolves_canonically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_real = root / "imgs" / "r1.png"
            img_fake = root / "imgs" / "f1.png"
            self._make_dummy_image(img_real, (200, 200, 200))
            self._make_dummy_image(img_fake, (50, 50, 50))
            with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f, fieldnames=["rel_path", "class_name", "binary_label", "split", "method"]
                )
                w.writeheader()
                # Intentionally use inverted numeric convention (0=real, 1=fake)
                w.writerow(
                    {
                        "rel_path": "imgs/r1.png",
                        "class_name": "real",
                        "binary_label": "0",
                        "split": "test",
                        "method": "Real",
                    }
                )
                w.writerow(
                    {
                        "rel_path": "imgs/f1.png",
                        "class_name": "fake",
                        "binary_label": "1",
                        "split": "test",
                        "method": "StyleGAN2",
                    }
                )
            recs = load_dfdc_records(str(root), include_val=False)
            self.assertEqual(len(recs), 2)
            labels = {os.path.basename(r.abs_path): r.label for r in recs}
            self.assertEqual(labels["r1.png"], REAL_INDEX)
            self.assertEqual(labels["f1.png"], FAKE_INDEX)

    def test_forgerynet_stratified_and_luminance_transforms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f, fieldnames=["dataset_path", "class_name", "label", "split", "manipulation_type"]
                )
                w.writeheader()
                for i in range(4):
                    p = root / "real" / f"r_{i}.png"
                    self._make_dummy_image(p, (200, 200, 200))
                    w.writerow(
                        {
                            "dataset_path": f"real/r_{i}.png",
                            "class_name": "real",
                            "label": "1",
                            "split": "val",
                            "manipulation_type": "Real",
                        }
                    )
                for m_idx, method in enumerate(("StarGAN2", "BlendFace")):
                    for i in range(2):
                        p = root / "fake" / f"{method}_{i}.png"
                        self._make_dummy_image(p, (40, 40, 40))
                        w.writerow(
                            {
                                "dataset_path": f"fake/{method}_{i}.png",
                                "class_name": "fake",
                                "label": "0",
                                "split": "val",
                                "manipulation_type": method,
                            }
                        )
            sample = load_forgerynet_sample(str(root), max_per_class=4, seed=42)
            self.assertEqual(len(sample), 8)
            fakes = [r for r in sample if r.label == FAKE_INDEX]
            self.assertEqual({r.method for r in fakes}, {"StarGAN2", "BlendFace"})

        bright = Image.new("RGB", (64, 64), color=(220, 220, 220))
        normed = _standardize_mean_luminance(bright, target_mean=120.0)
        self.assertAlmostEqual(float(np.asarray(normed, dtype=np.float32).mean()), 120.0, delta=1.5)
        self.assertEqual(_jpeg_roundtrip(bright, quality=35).size, (64, 64))
        self.assertEqual(_whatsapp_launder(bright, scale=0.5, quality=40).size, (64, 64))

    def test_dummy_scoring_and_video_aggregation(self) -> None:
        model = _DummyDetector().eval()
        items = [
            (Image.new("RGB", (64, 64), color=(220, 220, 220)), None),
            (Image.new("RGB", (64, 64), color=(210, 210, 210)), None),
            (Image.new("RGB", (64, 64), color=(30, 30, 30)), None),
            (Image.new("RGB", (64, 64), color=(40, 40, 40)), None),
        ]
        probs = _score_pil_batch(model, None, items, img_size=32, device=torch.device("cpu"))  # type: ignore[arg-type]
        self.assertEqual(len(probs), 4)
        self.assertGreater(probs[0], probs[2])

        labels = np.array([REAL_INDEX, REAL_INDEX, FAKE_INDEX, FAKE_INDEX], dtype=np.int64)
        methods = ["Real", "Real", "Celeb-synthesis", "Celeb-synthesis"]
        gids = ["clip_real", "clip_real", "clip_fake", "clip_fake"]
        summary = _summarize_predictions(
            labels,
            np.array(probs, dtype=np.float64),
            methods,
            pooled_ffpp_tau=0.4119,
            c40_tau=0.4020,
            extra_group_ids=gids,
        )
        self.assertEqual(summary["video_level_mean"]["count"], 2)  # type: ignore[index]
        self.assertGreater(summary["video_level_mean"]["at_05"]["roc_auc"], 0.9)  # type: ignore[index]

    def test_run_ood_evaluation_with_full_synth_val_root(self) -> None:
        class _EmptyExt:
            def extract_valid_faces(self, _rgb):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            synth_dir = root / "synth_ds"
            for i in range(4):
                self._make_dummy_image(synth_dir / "val" / "real" / f"r_{i}.jpg", (210, 210, 210))
                self._make_dummy_image(synth_dir / "val" / "GPT" / f"f_{i}.png", (45, 45, 45))

            ckpt_path = root / "mock_v2.pth"
            torch.save({"arch": "HybridForensicV2", "config": {"native_img_size": 448}}, ckpt_path)
            out_dir = root / "ood_out"

            args = _parse_args(
                [
                    "--ckpt",
                    str(ckpt_path),
                    "--arch",
                    "v2",
                    "--no-pretrained-init",
                    "--full-synth-val-root",
                    str(synth_dir),
                    "--full-synth-max-per-class",
                    "4",
                    "--batch-size",
                    "2",
                    "--out-dir",
                    str(out_dir),
                ]
            )
            with (
                patch("evaluate_ood._build_and_load_model", return_value=(_DummyDetector().eval(), True, 112)),
                patch("evaluate_ood.PortraitSafeFaceExtractor", return_value=_EmptyExt()),
            ):
                payload = run_ood_evaluation(args)

            results = payload["results"]  # type: ignore[index]
            self.assertIn("full_synth_raw", results)
            self.assertIn("full_synth_jpeg_q85", results)
            self.assertEqual(results["full_synth_raw"]["skipped"], 0)  # type: ignore[index]
            self.assertTrue((out_dir / "ood_eval_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
