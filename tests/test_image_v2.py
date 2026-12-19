"""Fast 2-thread CPU unit tests for Image V2 model, SBI/laundering pipeline, trainer losses, and OOD V2 adapter."""

from __future__ import annotations

import csv
import os
import random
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
    _build_and_load_model,
    _score_pil_batch,
    load_forgerynet_sample,
)
from ffpp_kaggle_trainer import atomic_torch_save  # noqa: E402
from image_deepfake_model import FAKE_INDEX, REAL_INDEX  # noqa: E402
from image_v2_model import (  # noqa: E402
    ConfidenceSpatialHead,
    DOMAIN_FACE_EDIT,
    DOMAIN_FULL_SYNTH,
    DOMAIN_REAL,
    HybridForensicV2,
    NativeForensicStem,
    pil_to_unit_tensor,
)
from train_image_v2 import (  # noqa: E402
    ForensicV2Loss,
    build_v2_optimizer_and_scheduler,
    calibrate_temperature_on_logits,
    compute_ece,
    save_v2_checkpoint,
)
from v2_data_pipeline import (  # noqa: E402
    MultiSourceV2Dataset,
    MultiSourceV2Sampler,
    V2SampleRecord,
    apply_paired_train_augmentations,
    ensure_face_box_cache,
    generate_sbi_pair,
    load_ffpp_v2_records,
    load_forgerynet_v2_records,
    load_full_synthetic_v2_records,
)


class _TinyAttn(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        q = qkv[..., : x.shape[-1]]
        return x + self.proj(q)


class _TinyBlock(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.attn = _TinyAttn(dim=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x)


class _TinyPatchEmbed:
    patch_size = (14, 14)


class _TinyMockDINOv2(nn.Module):
    """Lightweight offline ViT mock exposing `.blocks`, `.num_prefix_tokens`, and `.forward_features`."""

    def __init__(self, dim: int = 64, num_blocks: int = 4, grid: int = 24) -> None:
        super().__init__()
        self.num_features = dim
        self.num_prefix_tokens = 5
        self.patch_embed = _TinyPatchEmbed()
        self.grid = grid
        self.stem = nn.Conv2d(3, dim, kernel_size=14, stride=14)
        self.prefix = nn.Parameter(torch.zeros(1, 5, dim))
        self.blocks = nn.ModuleList([_TinyBlock(dim=dim) for _ in range(num_blocks)])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x).flatten(2).transpose(1, 2)  # (B, 24*24, D)
        prefix = self.prefix.expand(x.shape[0], -1, -1)
        tokens = torch.cat([prefix, feat], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens)
        return tokens


def _make_mock_v2(pretrained: bool = False, **kwargs) -> HybridForensicV2:
    mock_backbone = _TinyMockDINOv2(dim=64, num_blocks=4, grid=24)
    with patch("image_v2_model.timm.create_model", return_value=mock_backbone):
        return HybridForensicV2(
            pretrained_backbone=pretrained,
            dino_img_size=336,
            native_img_size=448,
            early_effort_rank=2,
            late_effort_rank=4,
            effort_split_block=2,
            texture_block_index=1,
            **kwargs,
        )


class TestImageV2Core(unittest.TestCase):
    def test_native_forensic_stem_srm_zero_sum_and_blank_image_finite_grad(self) -> None:
        stem = NativeForensicStem(native_size=448, grid_size=24, out_channels=256)
        self.assertEqual(tuple(stem.srm_kernels.shape), (30, 1, 5, 5))
        sums = stem.srm_kernels.sum(dim=(1, 2, 3)).abs().max().item()
        self.assertLess(sums, 1e-5)

        # Verify both textured and completely blank all-zero images give finite gradients (no sqrt(0) NaN)
        x_tex = torch.rand(1, 3, 448, 448, requires_grad=True)
        x_zero = torch.zeros(1, 3, 448, 448, requires_grad=True)
        fg1, sp1 = stem(x_tex)
        fg2, sp2 = stem(x_zero)
        self.assertEqual(tuple(fg1.shape), (1, 256, 24, 24))
        self.assertEqual(tuple(sp1.shape), (1, 6))
        (fg1.mean() + sp1.mean() + fg2.mean() + sp2.mean()).backward()
        self.assertTrue(torch.isfinite(x_tex.grad).all())
        self.assertTrue(torch.isfinite(x_zero.grad).all())

    def test_confidence_head_and_uniform_ablation(self) -> None:
        head_on = ConfidenceSpatialHead(dino_dim=64, forensic_dim=256, out_dim=256, enable_conf_pooling=True)
        head_off = ConfidenceSpatialHead(dino_dim=64, forensic_dim=256, out_dim=256, enable_conf_pooling=False)
        mid = torch.randn(2, 64, 24, 24)
        fin = torch.randn(2, 64, 24, 24)
        fgrid = torch.randn(2, 256, 24, 24)
        out_on = head_on(mid, fin, fgrid)
        out_off = head_off(mid, fin, fgrid)
        self.assertEqual(tuple(out_on["anomaly_logits"].shape), (2, 1, 24, 24))
        self.assertEqual(tuple(out_on["stats8"].shape), (2, 8))
        self.assertTrue(torch.allclose(out_off["confidence_map"], torch.ones_like(out_off["confidence_map"])))

    def test_hybrid_v2_all_params_receive_grad_and_phase2_strict_reload(self) -> None:
        model = _make_mock_v2()
        model.train()
        criterion = ForensicV2Loss()

        # Case A: Mixed face + no-face batch
        full_u = torch.rand(2, 3, 448, 448)
        face_u = torch.rand(2, 3, 448, 448)
        has_face = torch.tensor([1.0, 0.0], dtype=torch.float32)
        labels = torch.tensor([REAL_INDEX, FAKE_INDEX], dtype=torch.long)
        dom = torch.tensor([DOMAIN_REAL, DOMAIN_FULL_SYNTH], dtype=torch.long)
        fmask = torch.cat([torch.zeros(1, 1, 24, 24), torch.ones(1, 1, 24, 24)], dim=0)
        cmask = torch.cat([torch.zeros(1, 1, 24, 24), torch.full((1, 1, 24, 24), -1.0)], dim=0)

        out = model(full_u, face_u, has_face)
        lo, lk = model.compute_effort_regularization()
        loss, stats = criterion(out, labels, dom, fmask, cmask, has_face, lo, lk)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats["total"], 0.0)
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, msg=f"Missing grad on {name} (DDP risk)")
                self.assertTrue(torch.isfinite(param.grad).all(), msg=f"Non-finite grad on {name}")

        # Case B: Pure non-face Phase-2 batch (has_face = [0, 0]) must STILL keep face_head in DDP graph
        model.zero_grad(set_to_none=True)
        has_none = torch.zeros(2, dtype=torch.float32)
        out2 = model(full_u, face_u, has_none)
        lo2, lk2 = model.compute_effort_regularization()
        loss2, _ = criterion(out2, labels, dom, fmask, cmask, has_none, lo2, lk2)
        loss2.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, msg=f"Missing grad on non-face batch for {name}")

        # Case C: Strict Phase-1 -> Phase-2 checkpoint save/load + OOD auto-detection
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = os.path.join(tmp, "best_v2_robust.pth")
            cfg = {
                "dino_img_size": 336,
                "native_img_size": 448,
                "early_effort_rank": 2,
                "late_effort_rank": 4,
                "effort_split_block": 2,
                "texture_block_index": 1,
            }
            save_v2_checkpoint(ckpt_p, model, cfg, epoch=3, global_steps_done=0, best_robust_score=0.91)
            loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            with patch("image_v2_model.timm.create_model", return_value=_TinyMockDINOv2(dim=64, num_blocks=4)):
                m2, is_v2, in_sz = _build_and_load_model(loaded, torch.device("cpu"), pretrained_backbone=False)
                self.assertTrue(is_v2)
                self.assertEqual(in_sz, 448)
                probs = _score_pil_batch(
                    m2, None, [(Image.new("RGB", (64, 64), (120, 130, 140)), None)], in_sz, torch.device("cpu"), is_v2=True
                )
                self.assertEqual(len(probs), 1)
                self.assertTrue(0.0 <= probs[0] <= 1.0)


class TestV2DataAndTrainingHelpers(unittest.TestCase):
    def _save_png(self, path: Path, color: tuple[int, int, int], size: int = 128) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.full((size, size, 3), color, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(path, format="PNG")

    def test_sbi_geometry_and_paired_augmentations(self) -> None:
        # Texture background so warp creates measurable local blending differences inside box
        rng_np = np.random.default_rng(7)
        base_arr = rng_np.integers(40, 210, size=(200, 200, 3), dtype=np.uint8)
        base_pil = Image.fromarray(base_arr, mode="RGB")
        box = (40, 40, 160, 160)
        sbi_full, sbi_face, fmask, cmask = generate_sbi_pair(
            base_pil, box, random.Random(42), grid_size=24, native_size=448
        )
        self.assertEqual(sbi_full.size, (200, 200))
        self.assertEqual(tuple(fmask.shape), (1, 24, 24))
        self.assertEqual(tuple(cmask.shape), (1, 24, 24))
        self.assertGreater(float(fmask.max().item()), 0.5)
        # Corner cells outside box [40..160] on a 200x200 image map to cell 0 (< 20%) and stay 0.0
        self.assertEqual(float(fmask[0, 0, 0].item()), 0.0)
        self.assertGreater(float(cmask.mean().item()), 0.1)

        # Outside box pixels in sbi_full must stay untouched
        sbi_np = np.asarray(sbi_full)
        self.assertTrue(np.array_equal(sbi_np[:35, :35], base_arr[:35, :35]))

        # Paired augmentations preserve `-1.0` unmasked indicator and valid range [0, 1]
        neg_mask = torch.full((1, 24, 24), -1.0)
        f_aug, c_aug, fm_aug, cm_aug = apply_paired_train_augmentations(
            sbi_full, sbi_face, fmask, neg_mask, source="forgerynet", rng=random.Random(123)
        )
        self.assertIsNotNone(c_aug)
        self.assertEqual(tuple(fm_aug.shape), (1, 24, 24))
        self.assertGreaterEqual(float(fm_aug.min().item()), 0.0)
        self.assertEqual(float(cm_aug.min().item()), -1.0)
        self.assertEqual(tuple(pil_to_unit_tensor(f_aug, 448).shape), (3, 448, 448))

    def test_forgerynet_split_isolation_ffpp_cache_genimage_and_ddp_sampler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Mock FF++ c0 & c23 prebuilt cache
            cache_root = root / "cache"
            for tier in ("c0", "c23"):
                sp_dir = cache_root / tier / "train"
                rows = []
                for idx, (lbl, m) in enumerate([(REAL_INDEX, "Authentic_YouTube"), (FAKE_INDEX, "Deepfakes")]):
                    fn = f"frames/{idx}.png"
                    cf = f"faces/{idx}.png"
                    self._save_png(sp_dir / fn, (120 + idx * 10, 130, 140), size=96)
                    self._save_png(sp_dir / cf, (120 + idx * 10, 130, 140), size=96)
                    rows.append(
                        {
                            "sample_uid": f"{tier}_tr_{idx}",
                            "tier": tier,
                            "split": "train",
                            "actor_id": f"actor_{idx}",
                            "slot_idx": "0",
                            "label": str(lbl),
                            "manipulation_type": m,
                            "has_face": "1",
                            "full_png": fn,
                            "face_png": cf,
                        }
                    )
                with open(sp_dir / "cache_index.csv", "w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

            ff_by_split = load_ffpp_v2_records(
                data_root=None, cache_root=str(cache_root), search_dirs=[str(cache_root)], tiers=("c0", "c23"), splits=("train",)
            )
            self.assertEqual(len(ff_by_split["train"]), 4)

            # 2. Mock ForgeryNet with explicit train vs val split + method_name column
            fnet_dir = root / "forgerynet"
            fnet_rows = []
            for sp in ("train", "val"):
                for i in range(2):
                    rp = f"img/{sp}_r{i}.png"
                    fp = f"img/{sp}_f{i}.png"
                    self._save_png(fnet_dir / rp, (150, 140, 130), size=128)
                    self._save_png(fnet_dir / fp, (100, 110, 120), size=128)
                    fnet_rows.append({"dataset_path": rp, "class_name": "real", "label": "1", "split": sp, "method_name": "Real", "identity_id": f"id_{sp}_{i}"})
                    fnet_rows.append({"dataset_path": fp, "class_name": "fake", "label": "0", "split": sp, "method_name": f"BlendMeth_{i}", "identity_id": f"id_{sp}_{i}"})
            with open(fnet_dir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(fnet_rows[0].keys()))
                w.writeheader()
                w.writerows(fnet_rows)

            fn_train = load_forgerynet_v2_records(str(fnet_dir), allowed_splits=("train",))
            self.assertEqual(len(fn_train), 4)
            self.assertTrue(all(r.split == "train" for r in fn_train))
            # Verify OOD load_forgerynet_sample also picks up `method_name`
            fn_ood = load_forgerynet_sample(str(fnet_dir), max_per_class=2)
            self.assertTrue(any(r.method.startswith("BlendMeth_") for r in fn_ood))

            # Assign face boxes for SBI candidate activation & test MultiSourceV2Sampler DDP sharding + Phase-2
            for rec in ff_by_split["train"] + fn_train:
                if rec.label == REAL_INDEX:
                    rec.face_box = (16, 16, 80, 80)

            gen_dir = root / "genimage"
            self._save_png(gen_dir / "train" / "nature" / "n1.png", (120, 120, 120), size=128)
            self._save_png(gen_dir / "train" / "ai" / "a1.png", (130, 130, 130), size=128)
            synth_recs = load_full_synthetic_v2_records(str(gen_dir), allowed_splits=("train",))
            self.assertEqual(len(synth_recs), 2)
            self.assertTrue(any(r.domain_label == DOMAIN_FULL_SYNTH and not r.has_face for r in synth_recs))

            all_recs = ff_by_split["train"] + fn_train + synth_recs
            ds = MultiSourceV2Dataset(all_recs, native_size=112, training=True)
            s_rank0 = MultiSourceV2Sampler(
                all_recs, batch_size=4, epoch_batches=6, sbi_ratio=0.25, forgerynet_ratio=0.25, full_synth_ratio=0.35, world_size=2, rank=0
            )
            s_rank1 = MultiSourceV2Sampler(
                all_recs, batch_size=4, epoch_batches=6, sbi_ratio=0.25, forgerynet_ratio=0.25, full_synth_ratio=0.35, world_size=2, rank=1
            )
            b0 = list(s_rank0)
            b1 = list(s_rank1)
            self.assertEqual(len(b0), 3)
            self.assertEqual(len(b1), 3)
            item = ds[b0[0][0]]
            self.assertEqual(tuple(item[0].shape), (3, 112, 112))
            self.assertEqual(tuple(item[5].shape), (1, 24, 24))

    def test_optimizer_scheduler_and_temperature_calibration(self) -> None:
        model = _make_mock_v2()
        opt, sched = build_v2_optimizer_and_scheduler(model, total_optimizer_steps=20, lr_effort=1e-4, lr_heads=3e-4)
        self.assertEqual(len(opt.param_groups), 2)
        lr_start = opt.param_groups[0]["lr"]
        for _ in range(10):
            opt.step()
            sched.step()
        lr_mid = opt.param_groups[0]["lr"]
        self.assertNotEqual(lr_start, lr_mid)

        # Simulated ~85% accurate yet wildly overconfident predictions (high confidence on errors -> T > 1.5)
        rng = torch.Generator().manual_seed(0)
        labels = torch.tensor([0, 1] * 100, dtype=torch.long)
        base = torch.where((labels == 1).unsqueeze(1), torch.tensor([-1.0, 1.0]), torch.tensor([1.0, -1.0]))
        noisy_overconfident = (base + 1.4 * torch.randn(200, 2, generator=rng)) * 3.5
        cal = calibrate_temperature_on_logits(noisy_overconfident, labels)
        self.assertGreater(cal["temperature"], 1.2)
        self.assertLessEqual(cal["nll_after"], cal["nll_before"] + 1e-5)
        self.assertLessEqual(cal["ece_after"], cal["ece_before"] + 0.02)

        ece_perfect = compute_ece(np.array([0, 1]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(ece_perfect, 0.0, places=5)

    def test_ensure_face_box_cache_and_frozen_backbone_invariant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_p = Path(tmp) / "p1.png"
            self._save_png(img_p, (140, 140, 140), size=128)
            rec = V2SampleRecord(
                sample_uid="u1",
                source="forgerynet",
                split="train",
                label=REAL_INDEX,
                domain_label=DOMAIN_REAL,
                method="Real",
                group_id="g1",
                full_path=str(img_p),
            )

            class _FakeFace:
                box = (10, 12, 90, 96)

            class _FakeExt:
                def extract_valid_faces(self, _rgb):
                    return [_FakeFace()]

            cache_json = os.path.join(tmp, "boxes.json")
            boxes = ensure_face_box_cache([rec], cache_json, extractor=_FakeExt())  # type: ignore[arg-type]
            self.assertEqual(boxes["u1"], (10, 12, 90, 96))
            self.assertEqual(rec.face_box, (10, 12, 90, 96))
            self.assertTrue(os.path.isfile(cache_json))

        # Verify Effort keeps frozen `weight_main` & `bias` untouched across an optimizer step
        model = _make_mock_v2()
        model.train()
        opt, _ = build_v2_optimizer_and_scheduler(model, total_optimizer_steps=4)
        frozen_before = {
            n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad
        }
        trainable_before = {
            n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad
        }
        out = model(torch.rand(1, 3, 448, 448), torch.rand(1, 3, 448, 448), torch.tensor([1.0]))
        lo, lk = model.compute_effort_regularization()
        loss, _ = ForensicV2Loss()(
            out,
            torch.tensor([REAL_INDEX]),
            torch.tensor([DOMAIN_REAL]),
            torch.zeros(1, 1, 24, 24),
            torch.zeros(1, 1, 24, 24),
            torch.tensor([1.0]),
            lo,
            lk,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        for n, p in model.named_parameters():
            if not p.requires_grad:
                self.assertTrue(torch.equal(p.detach(), frozen_before[n]), msg=f"Frozen param {n} changed!")
        changed_cnt = sum(
            1 for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(), trainable_before[n])
        )
        self.assertGreater(changed_cnt, 10)


if __name__ == "__main__":
    unittest.main()
