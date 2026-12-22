"""Unit tests for the VS Code interactive DeepFake tester helpers and notebook."""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from PIL import Image

from backend.image_service import THRESHOLD_PROFILES
from tools.notebook_tester_helpers import (
    build_tester_widget,
    discover_local_test_images,
    filter_entries_by_category,
    format_forensic_html_card,
    infer_expected_label,
    list_categories,
    render_visual_montage,
    resolve_input_image_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_data_url(color: tuple[int, int, int], size: tuple[int, int] = (48, 48)) -> str:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class _MockImageService:
    """Minimal in-memory stand-in so UI callbacks run fast without touching GPU weights."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def status_dict(self) -> dict[str, object]:
        return {
            "model_loaded": True,
            "model_version": "v2",
            "checkpoint_name": "mock_v2.pth",
            "device": "cpu",
        }

    def analyze_image(
        self,
        image: Image.Image,
        threshold_profile: str = "pooled",
        include_gradcam: bool = True,
    ) -> dict[str, object]:
        self.calls.append(
            {
                "size": image.size,
                "threshold_profile": threshold_profile,
                "include_gradcam": include_gradcam,
            }
        )
        prof = THRESHOLD_PROFILES.get(threshold_profile, THRESHOLD_PROFILES["pooled"])
        return {
            "label": "Fake",
            "fake_probability": 0.87,
            "real_probability": 0.13,
            "decision_threshold": float(prof.fake_threshold),
            "threshold_profile": prof.id,
            "threshold_label": prof.label,
            "model_version": "v2",
            "architecture": "MockNet",
            "confidence_score": 0.94,
            "domain_tag": "FULL_SYNTHETIC",
            "domain_probabilities": {
                "REAL": 0.08,
                "LOCAL_FACE_EDIT": 0.05,
                "FULL_SYNTHETIC": 0.87,
            },
            "temperature": 0.5214,
            "has_face": True,
            "num_faces_checked": 2,
            "selected_face_index": 0,
            "selected_face_box": [10, 10, 40, 40],
            "face_scores": [
                {"face_index": 0, "fake_probability": 0.87, "box": [10, 10, 40, 40]},
                {"face_index": 1, "fake_probability": 0.12, "box": [50, 10, 80, 40]},
            ],
            "image_width": image.width,
            "image_height": image.height,
            "checkpoint_name": "mock_v2.pth",
            "latency_ms": 42.5,
            "gradcam_enabled": include_gradcam,
            "visuals": {
                "original_png": _make_data_url((40, 90, 140)),
                "full_gradcam_png": _make_data_url((200, 60, 40)) if include_gradcam else None,
                "full_anomaly_png": _make_data_url((210, 160, 40)) if include_gradcam else None,
                "full_confidence_png": _make_data_url((50, 180, 90)) if include_gradcam else None,
                "face_crop_png": _make_data_url((120, 120, 120)) if include_gradcam else None,
                "face_gradcam_png": _make_data_url((220, 80, 80)) if include_gradcam else None,
            },
        }


class NotebookTesterTests(unittest.TestCase):
    """Verify local test suite discovery, forensic visuals, widget wiring, and notebook JSON."""

    def test_discovery_filtering_and_label_inference(self) -> None:
        self.assertEqual(infer_expected_label("real/01_webcam_and_phone"), "Real")
        self.assertEqual(infer_expected_label("fake_local_edit"), "Fake")
        self.assertEqual(infer_expected_label("fake_nano_banana_hard"), "Fake")
        self.assertIsNone(infer_expected_label("misc_uploads"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real" / "cam").mkdir(parents=True)
            (root / "fake_ai").mkdir(parents=True)
            Image.new("RGB", (32, 32), (10, 20, 30)).save(root / "real" / "cam" / "r1.jpg")
            Image.new("RGB", (32, 32), (90, 20, 30)).save(root / "fake_ai" / "f1.png")
            (root / "fake_ai" / "ignore.txt").write_text("not an image", encoding="utf-8")

            entries = discover_local_test_images(root)
            self.assertEqual(len(entries), 2)
            cats = list_categories(entries)
            self.assertEqual(cats, ["All", "fake_ai", "real/cam"])
            self.assertEqual(len(filter_entries_by_category(entries, "fake_ai")), 1)
            self.assertEqual(filter_entries_by_category(entries, "fake_ai")[0].expected_label, "Fake")

    def test_real_local_test_suite_contents(self) -> None:
        suite_dir = REPO_ROOT / "local_test_suite"
        self.assertTrue(suite_dir.is_dir(), f"Missing suite folder: {suite_dir}")
        entries = discover_local_test_images(suite_dir)
        self.assertGreaterEqual(len(entries), 25)
        cats = set(list_categories(entries))
        self.assertIn("real/01_webcam_and_phone", cats)
        self.assertIn("real/02_dslr_and_pro_graded", cats)
        self.assertIn("real/03_social_recompressed", cats)
        self.assertIn("fake_local_edit", cats)
        self.assertIn("fake_internet_ai", cats)
        self.assertIn("fake_nano_banana_hard", cats)

        # Spot-check every category has at least 2 readable images
        for cat in cats - {"All"}:
            cat_entries = filter_entries_by_category(entries, cat)
            self.assertGreaterEqual(len(cat_entries), 2, f"Category {cat} too small")
            with Image.open(cat_entries[0].path) as img:
                self.assertGreater(img.width, 0)

    def test_montage_and_html_card_rendering(self) -> None:
        mock = _MockImageService()
        sample_res = mock.analyze_image(Image.new("RGB", (120, 80)), "c40", True)
        montage = render_visual_montage(sample_res, cols=3, tile_w=120, tile_h=90)
        self.assertIsNotNone(montage)
        self.assertGreater(montage.width, 300)
        self.assertGreater(montage.height, 150)

        card = format_forensic_html_card(sample_res, "C:/tmp/test_fake.png", expected_label="Fake")
        self.assertIn("LIKELY FAKE", card)
        self.assertIn("MATCH (Expected Fake)", card)
        self.assertIn("FULL_SYNTHETIC", card)
        self.assertIn("Face #1: 87.0%", card)
        self.assertIn("class=\"df-card\"", card)
        self.assertIn("var(--df-card-fg", card)
        self.assertNotIn("#0f172a", card)

    def test_resolve_input_image_path_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sub = root / "samples"
            sub.mkdir()
            img_p = (sub / "cam pic.jpg").resolve()
            Image.new("RGB", (32, 32), (10, 20, 30)).save(img_p)

            # Quoted + Windows invisible directional char
            self.assertEqual(resolve_input_image_path(f'\u202a "{img_p}" '), img_p)
            # file:/// URI with space
            self.assertEqual(resolve_input_image_path(img_p.as_uri()), img_p)
            # Relative path resolved via repo_root even when cwd differs
            self.assertEqual(resolve_input_image_path("samples/cam pic.jpg", repo_root=root), img_p)
            with self.assertRaises(IsADirectoryError):
                resolve_input_image_path(str(sub))

    def test_widget_menu_bar_and_run_callback(self) -> None:
        mock = _MockImageService()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real" / "cam").mkdir(parents=True)
            (root / "fake_ai").mkdir(parents=True)
            img_r = root / "real" / "cam" / "a_real.jpg"
            img_f = root / "fake_ai" / "b_fake.jpg"
            Image.new("RGB", (64, 64), (30, 60, 90)).save(img_r)
            Image.new("RGB", (80, 60), (200, 30, 30)).save(img_f)

            ui = build_tester_widget(mock, suite_root=root)
            self.assertIn("fake_ai", ui.category_dropdown.options)
            self.assertIn(".cell-output-ipywidget-background", ui.theme_style.value)
            self.assertIn("var(--vscode-editor-foreground", ui.theme_style.value)

            # Returning None from display() prevents Jupyter from rendering a duplicate widget below
            with patch("IPython.display.display") as mock_display:
                ret = ui.display()
                self.assertIsNone(ret)
                self.assertEqual(mock_display.call_count, 2)
                self.assertIs(mock_display.call_args_list[-1].args[0], ui.container)

            # Switch folder filter to fake_ai and click Run Test
            ui.category_dropdown.value = "fake_ai"
            self.assertEqual(ui.image_dropdown.value, str(img_f.resolve()))

            ui.cutoff_dropdown.value = "c40"
            ui.run_button.click()
            self.assertEqual(len(mock.calls), 1)
            self.assertEqual(mock.calls[0]["threshold_profile"], "c40")
            self.assertIn("LIKELY FAKE", ui.result_html.value)
            self.assertTrue(len(ui.montage_image.value) > 50)

            # Test custom path override with quotes and Grad-CAM disabled
            ui.gradcam_checkbox.value = False
            ui.custom_path_input.value = f'"{img_r}"'
            ui.run_button.click()
            self.assertEqual(len(mock.calls), 2)
            self.assertFalse(mock.calls[1]["include_gradcam"])
            self.assertEqual(mock.calls[1]["size"], (64, 64))

            # Test native FileUpload button auto-triggers inference immediately
            buf = io.BytesIO()
            Image.new("RGB", (96, 48), (10, 200, 30)).save(buf, format="PNG")
            raw_png = buf.getvalue()
            ui.upload_button.value = (
                {
                    "name": "webcam_test.png",
                    "type": "image/png",
                    "size": len(raw_png),
                    "last_modified": dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
                    "content": raw_png,
                },
            )
            self.assertEqual(len(mock.calls), 3)
            self.assertEqual(mock.calls[2]["size"], (96, 48))
            self.assertIn("webcam_test.png", ui.result_html.value)

            # Clear button returns cleanly to dropdown selection
            ui.clear_custom_button.click()
            self.assertEqual(ui.custom_path_input.value, "")
            self.assertIsNone(ui._uploaded_file)

    def test_notebook_schema_and_code_syntax(self) -> None:
        nb_path = REPO_ROOT / "tools" / "local_tester.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells") or []
        self.assertGreaterEqual(len(cells), 3)
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertEqual(len(code_cells), 2)

        combined_code = "\n".join("".join(c.get("source") or []) for c in code_cells)
        self.assertIn("OMP_NUM_THREADS", combined_code)
        self.assertIn("ImageModelService", combined_code)
        self.assertIn("build_tester_widget", combined_code)

        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source") or [])
            compile(src, f"local_tester_cell_{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
