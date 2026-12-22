"""Cross-Dataset Out-of-Distribution (OOD) & Compression Stress Evaluator (Image V1).

Tests saved Image V1 checkpoints (for example `best_c40.pth`) without touching training weights
across four real-world generalization probes:
1. Unseen `Celeb-DF(V2)` official CVPR test split (frame-level + video-level aggregation).
2. Unseen `DFDC` disjoint actor test split (multi-camera, multi-lighting real-world swaps).
3. Unseen `ForgeryNet` stratified image subset, tested BOTH raw AND mean-luminance matched to
   detect whether V1 relies on ForgeryNet's 7.52% real-vs-fake brightness gap.
4. `FF++ c0` real-world compression laundering probe (`clean`, `JPEG Q=50`, `JPEG Q=30`, and
   `0.5x Resize + JPEG Q=40` WhatsApp simulation) directly on cached lossless test PNGs.

Designed for Kaggle `2x T4` GPUs (`torch.distributed.run --nproc_per_node=2`) as well as
single-GPU or hardware-guarded local CPU verification (`torch.set_num_threads(2)`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from ffpp_kaggle_trainer import (
    DistributedContext,
    TRAIN_CONFIG,
    _all_gather_json_obj,
    _barrier,
    _is_main,
    atomic_json_save,
    cleanup_distributed,
    compute_binary_metrics,
    find_eer_threshold,
    setup_distributed,
)
from ffpp_stream_builder import (
    _candidate_roots_from_search_dirs,
    _evenly_spaced_progress,
    _is_valid_split_cache,
    _sample_video_frames_by_progress,
    unpack_tier_cache_tar,
)
from image_deepfake_model import (
    DualViewDeepfakeDetector,
    FAKE_INDEX,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
    configure_local_safety,
    pil_to_normalized_tensor,
)
from image_v2_model import HybridForensicV2, pil_to_unit_tensor


VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

REAL_TEXT_TOKENS = frozenset({"real", "authentic", "pristine", "original", "bonafide", "bona_fide"})
FAKE_TEXT_TOKENS = frozenset({"fake", "manipulated", "forged", "spoof", "synthetic", "synthesis", "deepfake"})


@dataclass(frozen=True)
class MediaRecord:
    """Normalized metadata for one image or video clip to evaluate."""

    sample_uid: str
    abs_path: str
    label: int  # Canonical convention: FAKE = 0, REAL = 1
    method: str
    split: str
    is_video: bool
    face_png_path: str = ""


def _pick_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lower_map = {col.strip().lower(): col for col in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _resolve_existing_path(root: str, rel_or_abs: str) -> Optional[str]:
    raw = (rel_or_abs or "").strip()
    if not raw:
        return None
    if os.path.isfile(raw):
        return raw
    norm = raw.replace("\\", "/")
    joined = os.path.join(root, norm)
    if os.path.isfile(joined):
        return joined
    # Fallback when manifest includes a duplicate top folder name
    parts = [p for p in norm.split("/") if p]
    if len(parts) > 1:
        trimmed = os.path.join(root, *parts[1:])
        if os.path.isfile(trimmed):
            return trimmed
    return None


def _text_to_label(txt: str) -> Optional[int]:
    """Map descriptive string label text to canonical `FAKE=0, REAL=1`."""
    clean = txt.strip().lower()
    if not clean:
        return None
    parts = set(clean.replace("-", "_").split("_")) | {clean}
    if parts & REAL_TEXT_TOKENS:
        return REAL_INDEX
    if parts & FAKE_TEXT_TOKENS:
        return FAKE_INDEX
    return None


def _infer_label_from_row(
    row: Dict[str, str],
    cls_col: Optional[str],
    label_col: Optional[str],
    path_str: str,
    zero_is_real: Optional[bool],
) -> int:
    """Convert dataset-specific labels strictly to canonical `FAKE=0, REAL=1`."""
    if cls_col:
        parsed = _text_to_label(row.get(cls_col) or "")
        if parsed is not None:
            return parsed

    lower_path = path_str.replace("\\", "/").lower()
    if "celeb-real/" in lower_path or "youtube-real/" in lower_path or "/real/" in lower_path:
        return REAL_INDEX
    if "celeb-synthesis/" in lower_path or "/fake/" in lower_path:
        return FAKE_INDEX

    if label_col and (row.get(label_col) or "").strip() != "":
        val = int(float(row[label_col]))
        if zero_is_real is None:
            raise ValueError(
                f"Ambiguous integer label={val} without class_name or folder hint for path '{path_str}'."
            )
        if zero_is_real:
            return REAL_INDEX if val == 0 else FAKE_INDEX
        return REAL_INDEX if val == 1 else FAKE_INDEX

    raise ValueError(f"Unable to determine Real/Fake label safely for row: {row}")


def _detect_numeric_label_convention(
    rows: Sequence[Dict[str, str]], cls_col: Optional[str], label_col: Optional[str]
) -> Optional[bool]:
    """Return `True` if numeric `0==REAL`, `False` if `1==REAL`, or `None` if unknown."""
    if cls_col and label_col:
        for row in rows:
            parsed = _text_to_label(row.get(cls_col) or "")
            raw_num = (row.get(label_col) or "").strip()
            if parsed is None or not raw_num:
                continue
            val = int(float(raw_num))
            return (val == 0) if parsed == REAL_INDEX else (val == 1)

    for row in rows:
        raw_num = (row.get(label_col) or "").strip() if label_col else ""
        if not raw_num:
            continue
        val = int(float(raw_num))
        path_val = " ".join(str(v).lower() for v in row.values())
        if "celeb-real" in path_val or "youtube-real" in path_val:
            return val == 0
        if "celeb-synthesis" in path_val:
            return val == 1
    return None


def _find_file_in_root(root: str, filename: str) -> Tuple[str, str]:
    """Locate `filename` directly in `root` or one nested subfolder."""
    direct = os.path.join(root, filename)
    if os.path.isfile(direct):
        return root, direct
    try:
        for entry in sorted(os.listdir(root)):
            sub = os.path.join(root, entry)
            cand = os.path.join(sub, filename)
            if os.path.isdir(sub) and os.path.isfile(cand):
                return sub, cand
    except OSError:
        pass
    raise FileNotFoundError(f"{filename} not found inside {root}")


def _load_manifest_records(
    root: str,
    benchmark_name: str,
    allowed_splits: Optional[Sequence[str]] = None,
    prefer_images_only: bool = False,
) -> List[MediaRecord]:
    """Load and validate a Kaggle Gold Standard benchmark `manifest.csv`."""
    try:
        effective_root, manifest_path = _find_file_in_root(root, "manifest.csv")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{benchmark_name} {exc}") from exc

    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {manifest_path}")
        fields = list(reader.fieldnames)
        rows = list(reader)

    path_col = _pick_column(
        fields, ("dataset_path", "rel_path", "relative_path", "file_path", "filepath", "video_path", "image_path", "path")
    )
    cls_col = _pick_column(fields, ("class_name", "label_name", "cls", "target_name", "authenticity"))
    label_col = _pick_column(fields, ("label", "binary_label", "target", "is_fake"))
    split_col = _pick_column(fields, ("split", "partition", "subset", "set"))
    method_col = _pick_column(
        fields,
        (
            "manipulation_type",
            "method",
            "method_name",
            "forgery_method",
            "attack_type",
            "approach",
            "operation",
            "manipulation",
            "category",
            "subcategory",
            "method_id",
        ),
    )
    media_col = _pick_column(fields, ("media_type", "modality", "file_type", "type"))
    uid_col = _pick_column(fields, ("sample_id", "sample_uid", "id", "clip_id", "video_id"))

    if path_col is None:
        raise ValueError(f"Cannot identify path column in {manifest_path}; found {fields}")

    zero_is_real = _detect_numeric_label_convention(rows, cls_col, label_col)
    allowed_set = {s.lower() for s in allowed_splits} if allowed_splits else None

    records: List[MediaRecord] = []
    for idx, row in enumerate(rows):
        split_val = (row.get(split_col) or "unspecified").strip().lower() if split_col else "unspecified"
        if allowed_set is not None and split_val not in allowed_set:
            continue

        rel_p = (row.get(path_col) or "").strip()
        ext = os.path.splitext(rel_p)[1].lower()
        media_hint = (row.get(media_col) or "").strip().lower() if media_col else ""
        is_video = (ext in VIDEO_EXTS) or ("video" in media_hint and ext not in IMAGE_EXTS)
        if prefer_images_only and is_video:
            continue

        abs_p = _resolve_existing_path(effective_root, rel_p)
        if abs_p is None:
            continue

        label = _infer_label_from_row(row, cls_col, label_col, rel_p, zero_is_real)
        method = (row.get(method_col) or ("Real" if label == REAL_INDEX else benchmark_name)).strip() if method_col else (
            "Real" if label == REAL_INDEX else benchmark_name
        )
        uid = (row.get(uid_col) or "").strip() if uid_col else ""
        if not uid:
            uid = f"{benchmark_name}_{idx}_{os.path.basename(rel_p)}"

        records.append(
            MediaRecord(
                sample_uid=uid,
                abs_path=abs_p,
                label=label,
                method=method,
                split=split_val,
                is_video=is_video,
            )
        )
    return records


def load_celebdf_test_records(root: str) -> List[MediaRecord]:
    """Load the official Celeb-DF(V2) CVPR test list (518 videos: 178 Real / 340 Fake)."""
    try:
        records = _load_manifest_records(root, "Celeb-DF-v2", allowed_splits=("test",))
        if records:
            return records
    except FileNotFoundError:
        pass

    try:
        effective_root, list_txt = _find_file_in_root(root, "List_of_testing_videos.txt")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Neither manifest test split nor List_of_testing_videos.txt found under {root}"
        ) from exc

    parsed: List[MediaRecord] = []
    with open(list_txt, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            # Celeb-DF txt: `1 <path>` means Real, `0 <path>` means Fake (matches Celeb-real vs synthesis)
            raw_flag, rel_path = int(parts[0]), parts[1]
            abs_p = _resolve_existing_path(effective_root, rel_path)
            if abs_p is None:
                continue
            lower_p = rel_path.lower()
            if "real" in lower_p:
                label = REAL_INDEX
                method = "YouTube-real" if "youtube" in lower_p else "Celeb-real"
            else:
                label = FAKE_INDEX
                method = "Celeb-synthesis"
            # Verify txt flag consistency against folder name
            expected_txt = 1 if label == REAL_INDEX else 0
            if raw_flag != expected_txt:
                label = REAL_INDEX if raw_flag == 1 else FAKE_INDEX
            parsed.append(
                MediaRecord(
                    sample_uid=f"celebdf_test_{idx}",
                    abs_path=abs_p,
                    label=label,
                    method=method,
                    split="test",
                    is_video=True,
                )
            )
    return parsed


def load_dfdc_records(root: str, include_val: bool = False) -> List[MediaRecord]:
    """Load disjoint-actor DFDC test clips (`test` = 67 clips, or `val+test` = 126 clips)."""
    splits: Tuple[str, ...] = ("val", "test") if include_val else ("test",)
    records = _load_manifest_records(root, "DFDC", allowed_splits=splits)
    if not records:
        # Fallback if manifest uses different naming
        all_rows = _load_manifest_records(root, "DFDC", allowed_splits=None)
        records = [r for r in all_rows if r.split in splits]
    return records


def load_forgerynet_sample(
    root: str,
    max_per_class: int = 1000,
    seed: int = 42,
) -> List[MediaRecord]:
    """Load a balanced stratified image sample from ForgeryNet (preferring val/test splits)."""
    all_imgs = _load_manifest_records(root, "ForgeryNet", allowed_splits=None, prefer_images_only=True)
    if not all_imgs:
        return []

    eval_imgs = [r for r in all_imgs if r.split in ("val", "test", "validation")]
    pool = eval_imgs if len(eval_imgs) >= min(400, max_per_class) else all_imgs

    rng = random.Random(seed)
    reals = [r for r in pool if r.label == REAL_INDEX]
    fakes = [r for r in pool if r.label == FAKE_INDEX]
    rng.shuffle(reals)
    rng.shuffle(fakes)

    # Stratify fake images evenly across manipulation methods
    by_method: Dict[str, List[MediaRecord]] = {}
    for rec in fakes:
        by_method.setdefault(rec.method, []).append(rec)

    selected_fakes: List[MediaRecord] = []
    methods = sorted(by_method.keys())
    if methods:
        cursor = 0
        while len(selected_fakes) < max_per_class:
            progressed = False
            for m in methods:
                if cursor < len(by_method[m]) and len(selected_fakes) < max_per_class:
                    selected_fakes.append(by_method[m][cursor])
                    progressed = True
            if not progressed:
                break
            cursor += 1

    target_real = min(len(reals), max_per_class, len(selected_fakes) if selected_fakes else max_per_class)
    selected_reals = reals[:target_real]
    combined = selected_reals + selected_fakes
    rng.shuffle(combined)
    return combined


def _standardize_mean_luminance(pil_img: Image.Image, target_mean: float = 120.0) -> Image.Image:
    """Shift global image brightness to a neutral target so brightness shortcuts cannot fire."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    cur_mean = float(arr.mean())
    shifted = np.clip(arr + (target_mean - cur_mean), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(shifted, mode="RGB")


def _jpeg_roundtrip(pil_img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _whatsapp_launder(pil_img: Image.Image, scale: float = 0.5, quality: int = 40) -> Image.Image:
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    down_w = max(32, int(round(w * scale)))
    down_h = max(32, int(round(h * scale)))
    shrunk = rgb.resize((down_w, down_h), Image.Resampling.BILINEAR)
    compressed = _jpeg_roundtrip(shrunk, quality=quality)
    return compressed.resize((w, h), Image.Resampling.BILINEAR)


@torch.no_grad()
def _score_pil_batch(
    model: torch.nn.Module,
    extractor: Optional[PortraitSafeFaceExtractor],
    pil_items: Sequence[Tuple[Image.Image, Optional[Image.Image]]],
    img_size: int,
    device: torch.device,
    multi_face: bool = True,
    is_v2: bool = False,
) -> List[float]:
    """Run batched Dual-View V1 or V2 inference on PIL items and return canonical `real_prob`."""
    if not pil_items:
        return []

    tensor_fn = pil_to_unit_tensor if is_v2 else pil_to_normalized_tensor
    full_views: List[torch.Tensor] = []
    face_views: List[torch.Tensor] = []
    has_face_flags: List[torch.Tensor] = []
    counts: List[int] = []

    for full_pil, pre_face_pil in pil_items:
        if pre_face_pil is not None:
            full_views.append(tensor_fn(full_pil, img_size).unsqueeze(0))
            face_views.append(tensor_fn(pre_face_pil, img_size).unsqueeze(0))
            has_face_flags.append(torch.tensor([1.0], dtype=torch.float32))
            counts.append(1)
        elif extractor is not None:
            rgb = full_pil.convert("RGB")
            faces = extractor.extract_valid_faces(rgb)
            if not faces:
                full_views.append(tensor_fn(rgb, img_size).unsqueeze(0))
                face_views.append(torch.zeros((1, 3, img_size, img_size), dtype=torch.float32))
                has_face_flags.append(torch.tensor([0.0], dtype=torch.float32))
                counts.append(1)
            else:
                sel_faces = faces if multi_face else faces[:1]
                n_f = len(sel_faces)
                full_views.append(tensor_fn(rgb, img_size).unsqueeze(0).repeat(n_f, 1, 1, 1))
                face_views.append(torch.stack([tensor_fn(f.crop_image, img_size) for f in sel_faces]))
                has_face_flags.append(torch.ones((n_f,), dtype=torch.float32))
                counts.append(n_f)
        else:
            full_views.append(tensor_fn(full_pil, img_size).unsqueeze(0))
            face_views.append(torch.zeros((1, 3, img_size, img_size), dtype=torch.float32))
            has_face_flags.append(torch.tensor([0.0], dtype=torch.float32))
            counts.append(1)

    full_tensor = torch.cat(full_views, dim=0).to(device, non_blocking=True)
    face_tensor = torch.cat(face_views, dim=0).to(device, non_blocking=True)
    has_tensor = torch.cat(has_face_flags, dim=0).to(device, non_blocking=True)

    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        out = model(full_tensor, face_tensor, has_tensor)
        real_probs_t = out["real_prob"]
        assert isinstance(real_probs_t, torch.Tensor)
    all_view_probs = real_probs_t.float().cpu().tolist()

    item_probs: List[float] = []
    cursor = 0
    for cnt in counts:
        slice_probs = all_view_probs[cursor : cursor + cnt]
        # Minimum real_prob across faces == maximum fake risk across detected faces
        item_probs.append(float(min(slice_probs)))
        cursor += cnt
    return item_probs


def _summarize_predictions(
    labels: np.ndarray,
    real_probs: np.ndarray,
    methods: Sequence[str],
    pooled_ffpp_tau: float,
    c40_tau: float,
    extra_group_ids: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute ROC-AUC, EER, accuracy at multiple thresholds, and per-method breakdown."""
    tau_oracle = find_eer_threshold(labels, real_probs)
    out: Dict[str, object] = {
        "count": int(len(labels)),
        "real_count": int((labels == REAL_INDEX).sum()),
        "fake_count": int((labels == FAKE_INDEX).sum()),
        "mean_real_prob_on_real": float(real_probs[labels == REAL_INDEX].mean()) if (labels == REAL_INDEX).any() else 0.0,
        "mean_real_prob_on_fake": float(real_probs[labels == FAKE_INDEX].mean()) if (labels == FAKE_INDEX).any() else 0.0,
        "oracle_eer_threshold": float(tau_oracle),
        "at_05": compute_binary_metrics(labels, real_probs, threshold=0.5),
        "at_ffpp_pooled": compute_binary_metrics(labels, real_probs, threshold=pooled_ffpp_tau),
        "at_ffpp_c40": compute_binary_metrics(labels, real_probs, threshold=c40_tau),
        "at_oracle_eer": compute_binary_metrics(labels, real_probs, threshold=tau_oracle),
    }

    methods_arr = np.asarray(methods)
    real_mask = labels == REAL_INDEX
    fake_methods = sorted({m for m, y in zip(methods, labels.tolist()) if y == FAKE_INDEX})
    per_method: Dict[str, Dict[str, float]] = {}
    for m in fake_methods:
        m_mask = (methods_arr == m) | real_mask
        if int((labels[m_mask] == FAKE_INDEX).sum()) > 0 and int((labels[m_mask] == REAL_INDEX).sum()) > 0:
            per_method[m] = compute_binary_metrics(labels[m_mask], real_probs[m_mask], threshold=0.5)
    out["per_fake_method_at_05"] = per_method

    if extra_group_ids is not None:
        clip_map: Dict[str, Tuple[int, str, List[float]]] = {}
        for gid, y, m, p in zip(extra_group_ids, labels.tolist(), methods, real_probs.tolist()):
            if gid not in clip_map:
                clip_map[gid] = (y, m, [p])
            else:
                clip_map[gid][2].append(p)
        clip_labels = np.asarray([v[0] for v in clip_map.values()], dtype=np.int64)
        clip_methods = [v[1] for v in clip_map.values()]
        clip_mean_probs = np.asarray([float(np.mean(v[2])) for v in clip_map.values()], dtype=np.float64)
        clip_min_probs = np.asarray([float(np.min(v[2])) for v in clip_map.values()], dtype=np.float64)
        out["video_level_mean"] = _summarize_predictions(
            clip_labels, clip_mean_probs, clip_methods, pooled_ffpp_tau, c40_tau, extra_group_ids=None
        )
        out["video_level_max_risk"] = _summarize_predictions(
            clip_labels, clip_min_probs, clip_methods, pooled_ffpp_tau, c40_tau, extra_group_ids=None
        )
    return out


def _evaluate_record_list(
    records: Sequence[MediaRecord],
    model: torch.nn.Module,
    extractor: Optional[PortraitSafeFaceExtractor],
    img_size: int,
    device: torch.device,
    dctx: DistributedContext,
    frames_per_video: int,
    batch_size: int,
    transform_fn: Optional[Callable[[Image.Image], Image.Image]] = None,
    multi_face: bool = True,
    log_prefix: str = "OOD",
    is_v2: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], int]:
    """Evaluate distributed sharded records cleanly across 1 or N GPUs."""
    local_slice = records[dctx.rank :: dctx.world_size]
    progress_points = _evenly_spaced_progress(frames_per_video)

    local_labels: List[int] = []
    local_probs: List[float] = []
    local_methods: List[str] = []
    local_gids: List[str] = []
    local_skipped = 0

    pending_pils: List[Tuple[Image.Image, Optional[Image.Image]]] = []
    pending_meta: List[Tuple[int, str, str]] = []

    def _flush() -> None:
        if not pending_pils:
            return
        probs = _score_pil_batch(
            model=model,
            extractor=extractor,
            pil_items=pending_pils,
            img_size=img_size,
            device=device,
            multi_face=multi_face,
            is_v2=is_v2,
        )
        for (lbl, meth, gid), pr in zip(pending_meta, probs):
            local_labels.append(lbl)
            local_probs.append(pr)
            local_methods.append(meth)
            local_gids.append(gid)
        pending_pils.clear()
        pending_meta.clear()

    t0 = time.time()
    for idx, rec in enumerate(local_slice, start=1):
        try:
            if rec.is_video:
                sampled = _sample_video_frames_by_progress(rec.abs_path, progress_points)
                for _f_idx, frame_pil in sampled:
                    img_to_score = transform_fn(frame_pil) if transform_fn is not None else frame_pil
                    pending_pils.append((img_to_score, None))
                    pending_meta.append((rec.label, rec.method, rec.sample_uid))
                    if len(pending_pils) >= batch_size:
                        _flush()
            else:
                with Image.open(rec.abs_path) as raw_im:
                    full_pil = raw_im.convert("RGB")
                face_pil: Optional[Image.Image] = None
                if rec.face_png_path and os.path.isfile(rec.face_png_path):
                    with Image.open(rec.face_png_path) as f_im:
                        face_pil = f_im.convert("RGB")
                if transform_fn is not None:
                    full_pil = transform_fn(full_pil)
                    if face_pil is not None:
                        face_pil = transform_fn(face_pil)
                pending_pils.append((full_pil, face_pil))
                pending_meta.append((rec.label, rec.method, rec.sample_uid))
                if len(pending_pils) >= batch_size:
                    _flush()
        except Exception as exc:
            local_skipped += 1
            if local_skipped <= 3:
                print(
                    f"[{log_prefix}] rank{dctx.rank} warning skipping '{rec.abs_path}': {exc}",
                    flush=True,
                )

        if _is_main(dctx) and (idx % 50 == 0 or idx == len(local_slice)):
            print(
                f"[{log_prefix}] rank0 {idx}/{len(local_slice)} items | elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    _flush()

    gathered = _all_gather_json_obj(
        {
            "labels": local_labels,
            "probs": local_probs,
            "methods": local_methods,
            "gids": local_gids,
            "skipped": local_skipped,
        },
        device=device,
        dctx=dctx,
    )

    all_labels: List[int] = []
    all_probs: List[float] = []
    all_methods: List[str] = []
    all_gids: List[str] = []
    total_skipped = 0
    for chunk in gathered:
        assert isinstance(chunk, dict)
        all_labels.extend(int(x) for x in chunk["labels"])
        all_probs.extend(float(x) for x in chunk["probs"])
        all_methods.extend(str(x) for x in chunk["methods"])
        all_gids.extend(str(x) for x in chunk["gids"])
        total_skipped += int(chunk["skipped"])

    return (
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_probs, dtype=np.float64),
        all_methods,
        all_gids,
        total_skipped,
    )


def _find_ffpp_c0_test_records(
    cache_root: str,
    cache_search_dirs: Sequence[str],
    img_size: int,
    max_items: Optional[int] = None,
) -> List[MediaRecord]:
    """Locate pre-built lossless FF++ c0 test PNG pairs without decoding videos."""
    r_cnt, f_cnt = TRAIN_CONFIG["frames_per_tier"]["c0"]  # type: ignore[index]
    cand_roots = _candidate_roots_from_search_dirs(cache_search_dirs)
    csv_path: Optional[str] = None

    for root in cand_roots:
        c0_test = os.path.join(root, "c0", "test")
        if _is_valid_split_cache(c0_test, "c0", "test", img_size, r_cnt, f_cnt):
            csv_path = os.path.join(c0_test, "cache_index.csv")
            break
    if csv_path is None:
        for root in cand_roots:
            tar_p = os.path.join(root, "ffpp_cache_c0.tar")
            if os.path.isfile(tar_p):
                unpack_tier_cache_tar(tar_p, cache_root)
                c0_test = os.path.join(cache_root, "c0", "test")
                if _is_valid_split_cache(c0_test, "c0", "test", img_size, r_cnt, f_cnt):
                    csv_path = os.path.join(c0_test, "cache_index.csv")
                    break
    if csv_path is None:
        return []

    base_dir = os.path.dirname(os.path.abspath(csv_path))
    records: List[MediaRecord] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            full_raw = row.get("full_png", "")
            face_raw = row.get("face_png", "")
            full_p = full_raw if os.path.isabs(full_raw) else os.path.join(base_dir, full_raw)
            face_p = face_raw if (not face_raw or os.path.isabs(face_raw)) else os.path.join(base_dir, face_raw)
            if not os.path.isfile(full_p):
                continue
            records.append(
                MediaRecord(
                    sample_uid=str(row.get("sample_uid", len(records))),
                    abs_path=full_p,
                    label=int(row["label"]),
                    method=str(row.get("manipulation_type", "FF++")),
                    split="test",
                    is_video=False,
                    face_png_path=face_p if (float(row.get("has_face", 0.0)) > 0.5) else "",
                )
            )
            if max_items is not None and len(records) >= max_items:
                break
    return records


def _format_suite_summary(suite_name: str, summary: Dict[str, object], skipped: int) -> List[str]:
    lines = [
        f"=== {suite_name} (n={summary['count']} | R={summary['real_count']} F={summary['fake_count']} | skipped={skipped}) ==="
    ]
    m05 = summary["at_05"]  # type: ignore[index]
    mp = summary["at_ffpp_pooled"]  # type: ignore[index]
    mo = summary["at_oracle_eer"]  # type: ignore[index]
    lines.append(
        f"  Frame/Image: AUC={m05['roc_auc']:.4f} EER={m05['eer']:.4f} | "
        f"Acc@0.5={m05['accuracy']:.4f} (R:{m05['real_recall']:.3f}/F:{m05['fake_recall']:.3f}) | "
        f"Acc@Pooled={mp['accuracy']:.4f} (R:{mp['real_recall']:.3f}/F:{mp['fake_recall']:.3f}) | "
        f"Oracle@{summary['oracle_eer_threshold']:.3f}={mo['accuracy']:.4f}"
    )
    lines.append(
        f"  Mean RealProb -> On Real: {summary['mean_real_prob_on_real']:.4f} | On Fake: {summary['mean_real_prob_on_fake']:.4f}"
    )
    if "video_level_mean" in summary:
        vm = summary["video_level_mean"]  # type: ignore[index]
        vm05 = vm["at_05"]
        vmp = vm["at_ffpp_pooled"]
        lines.append(
            f"  Video-Level (mean frames, n={vm['count']}): AUC={vm05['roc_auc']:.4f} EER={vm05['eer']:.4f} | "
            f"Acc@0.5={vm05['accuracy']:.4f} (R:{vm05['real_recall']:.3f}/F:{vm05['fake_recall']:.3f}) | "
            f"Acc@Pooled={vmp['accuracy']:.4f}"
        )
    pm = summary.get("per_fake_method_at_05", {})
    if isinstance(pm, dict) and pm:
        parts = [
            f"{k}: auc={v['roc_auc']:.3f}/rec={v['fake_recall']:.3f}"
            for k, v in sorted(pm.items())
        ]
        lines.append("  Per-Method (@0.5): " + ", ".join(parts))
    return lines


def _build_and_load_model(
    ckpt: Dict[str, object],
    device: torch.device,
    pretrained_backbone: bool,
    arch_hint: str = "auto",
) -> Tuple[torch.nn.Module, bool, int]:
    """Load either V1 (`DualViewDeepfakeDetector`) or V2 (`HybridForensicV2`) checkpoint cleanly."""
    is_v2 = (
        (arch_hint == "v2")
        or (ckpt.get("arch") == "HybridForensicV2")
        or ("model_state" in ckpt and "model_state_dict" not in ckpt)
    )
    if is_v2:
        cfg = dict(ckpt.get("config", {})) if isinstance(ckpt.get("config"), dict) else {}
        native_size = int(cfg.get("native_img_size", 448))
        model = HybridForensicV2(
            dino_img_size=int(cfg.get("dino_img_size", 336)),
            native_img_size=native_size,
            early_effort_rank=int(cfg.get("early_effort_rank", 2)),
            late_effort_rank=int(cfg.get("late_effort_rank", 4)),
            effort_split_block=int(cfg.get("effort_split_block", 12)),
            texture_block_index=int(cfg.get("texture_block_index", 11)),
            enable_spectral_noise=bool(cfg.get("enable_spectral_noise", True)),
            enable_conf_pooling=bool(cfg.get("enable_conf_pooling", True)),
            enable_domain_head=bool(cfg.get("enable_domain_head", True)),
            use_grad_checkpointing=False,
            dropout=float(cfg.get("dropout", 0.25)),
            pretrained_backbone=pretrained_backbone,
        ).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)  # type: ignore[arg-type]
        model.eval()
        return model, True, native_size

    img_size = int(ckpt.get("img_size", 336))
    model_v1 = DualViewDeepfakeDetector(
        pretrained_backbone=pretrained_backbone,
        img_size=img_size,
        effort_residual_rank=int(ckpt.get("effort_residual_rank", 1)),
        num_spots=int(ckpt.get("num_spots", 4)),
        use_grad_checkpointing=False,
    ).to(device)
    model_v1.load_state_dict(ckpt["model_state_dict"], strict=True)  # type: ignore[arg-type]
    model_v1.eval()
    return model_v1, False, img_size


def run_ood_evaluation(args: argparse.Namespace) -> Dict[str, object]:
    """Run complete OOD + compression stress baseline across all mounted datasets."""
    dctx = setup_distributed(timeout_minutes=120)
    t_start = time.time()
    try:
        visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if visible_gpus > dctx.local_rank:
            device = torch.device(f"cuda:{dctx.local_rank}")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
            configure_local_safety(num_threads=2 if not dctx.is_distributed else 1)

        if _is_main(dctx):
            os.makedirs(args.out_dir, exist_ok=True)
        _barrier(dctx)

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

        # Rank 0 initializes first so HF Hub weights cache once before Rank 1 reads them
        if not _is_main(dctx):
            _barrier(dctx)
        model, is_v2, img_size = _build_and_load_model(
            ckpt=ckpt,
            device=device,
            pretrained_backbone=not args.no_pretrained_init,
            arch_hint=getattr(args, "arch", "auto"),
        )
        if _is_main(dctx):
            _barrier(dctx)
        del ckpt
        _barrier(dctx)

        extractor = PortraitSafeFaceExtractor(device=device)
        multi_face = not args.single_face
        temp_note = (
            f" arch=V2 temp={float(torch.exp(model.log_temperature).item()):.4f}"
            if is_v2 and hasattr(model, "log_temperature")
            else " arch=V1"
        )

        results: Dict[str, object] = {}
        summary_lines: List[str] = [
            f"OOD Baseline Evaluation | ckpt={os.path.basename(args.ckpt)}{temp_note} | input_size={img_size} | world_size={dctx.world_size} | multi_face={multi_face}",
            "",
        ]

        # 1. Celeb-DF(V2) Official Test
        if args.celebdf_root and os.path.isdir(args.celebdf_root):
            recs = load_celebdf_test_records(args.celebdf_root)
            y_t, y_p, meths, gids, skipped = _evaluate_record_list(
                recs,
                model,
                extractor,
                img_size,
                device,
                dctx,
                frames_per_video=args.frames_per_video,
                batch_size=args.batch_size,
                multi_face=multi_face,
                log_prefix="Celeb-DF-v2",
                is_v2=is_v2,
            )
            if _is_main(dctx):
                s = _summarize_predictions(
                    y_t, y_p, meths, args.pooled_tau, args.c40_tau, extra_group_ids=gids
                )
                results["celeb_df_v2_test"] = {"skipped": skipped, "metrics": s}
                summary_lines.extend(_format_suite_summary("Celeb-DF(V2) Official Test", s, skipped))
                summary_lines.append("")

        # 2. DFDC Disjoint Test (and optional Val+Test)
        if args.dfdc_root and os.path.isdir(args.dfdc_root):
            recs = load_dfdc_records(args.dfdc_root, include_val=args.dfdc_include_val)
            y_t, y_p, meths, gids, skipped = _evaluate_record_list(
                recs,
                model,
                extractor,
                img_size,
                device,
                dctx,
                frames_per_video=args.frames_per_video,
                batch_size=args.batch_size,
                multi_face=multi_face,
                log_prefix="DFDC",
                is_v2=is_v2,
            )
            if _is_main(dctx):
                s = _summarize_predictions(
                    y_t, y_p, meths, args.pooled_tau, args.c40_tau, extra_group_ids=gids
                )
                title = "DFDC Val+Test" if args.dfdc_include_val else "DFDC Official Test"
                results["dfdc"] = {"skipped": skipped, "metrics": s}
                summary_lines.extend(_format_suite_summary(title, s, skipped))
                summary_lines.append("")

        # 3. ForgeryNet Raw vs Mean-Luminance Normalized Shortcut Audit
        if args.forgerynet_root and os.path.isdir(args.forgerynet_root):
            fn_recs = load_forgerynet_sample(
                args.forgerynet_root, max_per_class=args.forgerynet_max_per_class
            )
            for tag, tfm in (
                ("forgerynet_raw", None),
                ("forgerynet_luma_matched", _standardize_mean_luminance),
            ):
                y_t, y_p, meths, _gids, skipped = _evaluate_record_list(
                    fn_recs,
                    model,
                    extractor,
                    img_size,
                    device,
                    dctx,
                    frames_per_video=1,
                    batch_size=args.batch_size,
                    transform_fn=tfm,
                    multi_face=multi_face,
                    log_prefix=tag,
                    is_v2=is_v2,
                )
                if _is_main(dctx):
                    s = _summarize_predictions(y_t, y_p, meths, args.pooled_tau, args.c40_tau)
                    results[tag] = {"skipped": skipped, "metrics": s}
                    summary_lines.extend(_format_suite_summary(tag, s, skipped))
                    summary_lines.append("")

        # 4. FF++ c0 Test Social-Media Laundering Stress Probe (cache is 336 PNGs, upscaled to input_size cleanly)
        if args.run_compression_stress:
            if _is_main(dctx):
                ffpp_recs = _find_ffpp_c0_test_records(
                    cache_root=args.cache_root,
                    cache_search_dirs=args.cache_search_dirs,
                    img_size=336,
                )
            else:
                ffpp_recs = []
            _barrier(dctx)
            if not _is_main(dctx):
                ffpp_recs = _find_ffpp_c0_test_records(
                    cache_root=args.cache_root,
                    cache_search_dirs=args.cache_search_dirs,
                    img_size=336,
                )
            if ffpp_recs:
                stress_cases: List[Tuple[str, Optional[Callable[[Image.Image], Image.Image]]]] = [
                    ("ffpp_c0_clean", None),
                    ("ffpp_c0_jpeg_q50", lambda im: _jpeg_roundtrip(im, 50)),
                    ("ffpp_c0_jpeg_q30", lambda im: _jpeg_roundtrip(im, 30)),
                    ("ffpp_c0_whatsapp_sim", lambda im: _whatsapp_launder(im, scale=0.5, quality=40)),
                ]
                for tag, tfm in stress_cases:
                    y_t, y_p, meths, _gids, skipped = _evaluate_record_list(
                        ffpp_recs,
                        model,
                        None,  # Already uses paired pre-cropped PNG faces
                        img_size,
                        device,
                        dctx,
                        frames_per_video=1,
                        batch_size=args.batch_size * 2,
                        transform_fn=tfm,
                        multi_face=False,
                        log_prefix=tag,
                        is_v2=is_v2,
                    )
                    if _is_main(dctx):
                        s = _summarize_predictions(y_t, y_p, meths, args.pooled_tau, args.c40_tau)
                        results[tag] = {"skipped": skipped, "metrics": s}
                        summary_lines.extend(_format_suite_summary(tag, s, skipped))
                        summary_lines.append("")

        # 5. Optional Phase-2 Full-Synthetic AI OOD Suite (Raw vs JPEG-Q85 Shortcut Audit)
        synth_roots = [r for r in (getattr(args, "full_synth_val_root", None) or []) if r and os.path.isdir(r)]
        if synth_roots:
            from v2_data_pipeline import prepare_full_synth_splits

            if _is_main(dctx):
                z_mode = str(getattr(args, "full_synth_zero_is_real", "auto")).lower()
                zero_opt: Optional[bool] = True if z_mode == "true" else (False if z_mode == "false" else None)
                _tr, synth_val_recs = prepare_full_synth_splits(
                    synth_roots,
                    max_train_per_root=100,
                    max_val_total=int(args.full_synth_max_per_class) * 2,
                    seed=42,
                    numeric_zero_is_real=zero_opt,
                    eval_only=True,
                )
                local_meta = [
                    [r.sample_uid, r.full_path, r.label, r.method, r.split]
                    for r in synth_val_recs
                ]
            else:
                local_meta = []
            gathered_meta = _all_gather_json_obj(local_meta, device, dctx)
            media_recs = [
                MediaRecord(
                    sample_uid=str(row[0]),
                    abs_path=str(row[1]),
                    label=int(row[2]),
                    method=str(row[3]),
                    split=str(row[4]),
                    is_video=False,
                )
                for part in gathered_meta
                for row in part  # type: ignore[attr-defined]
            ]
            if media_recs:
                for tag, tfm in (
                    ("full_synth_raw", None),
                    ("full_synth_jpeg_q85", lambda im: _jpeg_roundtrip(im, 85)),
                ):
                    y_t, y_p, meths, _gids, skipped = _evaluate_record_list(
                        media_recs,
                        model,
                        extractor,
                        img_size,
                        device,
                        dctx,
                        frames_per_video=1,
                        batch_size=args.batch_size,
                        transform_fn=tfm,
                        multi_face=multi_face,
                        log_prefix=tag,
                        is_v2=is_v2,
                    )
                    if _is_main(dctx):
                        s = _summarize_predictions(y_t, y_p, meths, args.pooled_tau, args.c40_tau)
                        results[tag] = {"skipped": skipped, "metrics": s}
                        summary_lines.extend(_format_suite_summary(tag, s, skipped))
                        summary_lines.append("")

        payload = {
            "checkpoint": args.ckpt,
            "elapsed_seconds": round(time.time() - t_start, 2),
            "results": results,
        }
        if _is_main(dctx):
            atomic_json_save(os.path.join(args.out_dir, "ood_eval_report.json"), payload)
            txt = "\n".join(summary_lines).rstrip() + "\n"
            with open(os.path.join(args.out_dir, "ood_eval_summary.txt"), "w", encoding="utf-8") as f:
                f.write(txt)
            print("\n" + txt, flush=True)
        _barrier(dctx)
        return payload
    finally:
        cleanup_distributed(dctx)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-dataset OOD + Compression Stress Evaluator.")
    parser.add_argument("--ckpt", required=True, help="Path to V1 or V2 checkpoint (e.g. best_c40.pth or best_v2_robust.pth)")
    parser.add_argument("--arch", choices=("auto", "v1", "v2"), default="auto")
    parser.add_argument("--celebdf-root", default=None)
    parser.add_argument("--dfdc-root", default=None)
    parser.add_argument("--forgerynet-root", default=None)
    parser.add_argument("--full-synth-val-root", nargs="*", default=[])
    parser.add_argument("--full-synth-max-per-class", type=int, default=1000)
    parser.add_argument("--full-synth-zero-is-real", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--dfdc-include-val", action="store_true")
    parser.add_argument("--frames-per-video", type=int, default=8)
    parser.add_argument("--forgerynet-max-per-class", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pooled-tau", type=float, default=0.4119)
    parser.add_argument("--c40-tau", type=float, default=0.4020)
    parser.add_argument("--cache-root", default=str(TRAIN_CONFIG["cache_root"]))
    parser.add_argument(
        "--cache-search-dirs", nargs="*", default=list(TRAIN_CONFIG["cache_search_dirs"])  # type: ignore[arg-type]
    )
    parser.add_argument("--run-compression-stress", action="store_true")
    parser.add_argument("--single-face", action="store_true")
    parser.add_argument("--no-pretrained-init", action="store_true")
    parser.add_argument("--out-dir", default="/kaggle/working/ood_baseline_eval")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_ood_evaluation(_parse_args())
