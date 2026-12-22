"""Zero-leakage multi-source dataset, on-the-fly SBI generator, and laundering pipeline for Image V2.

Phase 1 mixes:
- FaceForensics++ Mixed (`c0 + c23 + c40`) reusing cached PNG pairs & strict 0-actor-leakage splits
- Debiased ForgeryNet (`train` split only, method-balanced + paired brightness/contrast jitter)
- On-the-fly Self-Blended Images (`SBI`) pasted onto cached real face boxes with exact 24x24 masks

Phase 2 (Series Training) adds:
- Full-Synthetic AI generators (`GenImage` / `SDXL` / `Flux`, `domain_label = DOMAIN_FULL_SYNTH`)
  with replay from Phase 1 so the detector learns full-scene AI generation without forgetting faces.

Every sample yields:
`(full_unit, face_unit, has_face, label, domain_label, full_mask_24, face_mask_24, source_tag)`
where mask target `-1.0` means "unmasked / ignore spatial loss" and `[0.0, 1.0]` means
"exact ground-truth anomaly supervision" (0 everywhere on Real, soft oval on SBI, 1 on Full-AI).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
import os
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset, Sampler

from evaluate_ood import (
    IMAGE_EXTS,
    _detect_numeric_label_convention,
    _find_file_in_root,
    _infer_label_from_row,
    _pick_column,
    _resolve_existing_path,
)
from ffpp_stream_builder import (
    TIERS,
    _candidate_roots_from_search_dirs,
    _find_prebuilt_split_or_tar,
    audit_zero_actor_leakage,
    unpack_tier_cache_tar,
)
from image_deepfake_model import (
    FAKE_INDEX,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
)
from image_v2_model import (
    DOMAIN_FACE_EDIT,
    DOMAIN_FULL_SYNTH,
    DOMAIN_REAL,
    pil_to_unit_tensor,
)


@dataclass
class V2SampleRecord:
    """Metadata for one training or validation item in Image V2."""

    sample_uid: str
    source: str
    split: str
    label: int  # FAKE_INDEX=0, REAL_INDEX=1
    domain_label: int  # DOMAIN_REAL=0, DOMAIN_FACE_EDIT=1, DOMAIN_FULL_SYNTH=2
    method: str
    group_id: str
    full_path: str
    face_path: str = ""
    face_box: Optional[Tuple[int, int, int, int]] = None
    has_face: bool = True
    tier: str = ""
    slot_idx: int = -1


def resolve_ffpp_cache_dirs(
    cache_root: str = "/kaggle/tmp/ffpp_cache",
    search_dirs: Sequence[str] = ("/kaggle/input",),
    tiers: Sequence[str] = TIERS,
) -> Dict[str, Dict[str, str]]:
    """Locate existing FF++ folder caches or unpack `.tar` archives once without re-extracting videos."""
    frames_per_tier = {"c0": (25, 5), "c23": (15, 3), "c40": (15, 3)}
    resolved: Dict[str, Dict[str, str]] = {}
    splits = ("train", "val", "test")
    cand_roots = [cache_root] + [r for r in _candidate_roots_from_search_dirs(search_dirs) if os.path.abspath(r) != os.path.abspath(cache_root)]

    for tier in tiers:
        resolved[tier] = {}
        r_cnt, f_cnt = frames_per_tier.get(tier, (15, 3))
        for sp in splits:
            # 1. Direct unzipped folder lookup (mounted caches, unpacked tmp caches, or test dirs)
            for root_dir in cand_roots:
                sp_dir = os.path.join(root_dir, tier, sp)
                if os.path.isfile(os.path.join(sp_dir, "cache_index.csv")):
                    resolved[tier][sp] = sp_dir
                    break
            if sp in resolved[tier]:
                continue

            # 2. Fall back to standard FF++ `.tar` unpacking (`ffpp_cache_{tier}.tar`)
            found_csv = _find_prebuilt_split_or_tar(
                search_dirs=search_dirs,
                cache_root=cache_root,
                tier=tier,
                split=sp,
                img_size=336,
                real_frames_per_clip=r_cnt,
                fake_frames_per_method=f_cnt,
            )
            if found_csv is not None:
                resolved[tier][sp] = os.path.dirname(found_csv)
            else:
                for root_dir in cand_roots:
                    tar_p = os.path.join(root_dir, f"ffpp_cache_{tier}.tar")
                    if os.path.isfile(tar_p):
                        unpack_tier_cache_tar(tar_p, cache_root)
                        sp_dir = os.path.join(cache_root, tier, sp)
                        if os.path.isfile(os.path.join(sp_dir, "cache_index.csv")):
                            resolved[tier][sp] = sp_dir
                            break

    return resolved


def _verify_ffpp_cache_zero_leakage(tier_dirs: Dict[str, Dict[str, str]]) -> None:
    """Verify actor IDs across cached `train`, `val`, and `test` splits never overlap even when raw FF++ is omitted."""
    split_actors: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for split_map in tier_dirs.values():
        for sp in ("train", "val", "test"):
            sp_dir = split_map.get(sp)
            if not sp_dir:
                continue
            csv_path = os.path.join(sp_dir, "cache_index.csv")
            if not os.path.isfile(csv_path):
                continue
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    aid = (row.get("actor_id") or "").strip()
                    if aid:
                        split_actors[sp].add(aid)
    tr_va = split_actors["train"] & split_actors["val"]
    tr_te = split_actors["train"] & split_actors["test"]
    va_te = split_actors["val"] & split_actors["test"]
    if tr_va or tr_te or va_te:
        raise RuntimeError(
            f"FF++ cache actor leakage detected: train&val={len(tr_va)}, train&test={len(tr_te)}, val&test={len(va_te)}"
        )


def load_ffpp_v2_records(
    data_root: Optional[str],
    cache_root: str = "/kaggle/tmp/ffpp_cache",
    search_dirs: Sequence[str] = ("/kaggle/input",),
    tiers: Sequence[str] = TIERS,
    splits: Sequence[str] = ("train", "val"),
) -> Dict[str, List[V2SampleRecord]]:
    """Load zero-leakage FF++ records from prebuilt lossless caches across `c0, c23, c40`."""
    has_raw_root = bool(data_root and os.path.isdir(data_root))
    if has_raw_root:
        audit = audit_zero_actor_leakage(data_root, tiers=tiers)
        if audit.get("status") != "PASSED_ZERO_LEAKAGE":
            raise RuntimeError(f"FF++ leakage audit failed: {audit}")

    tier_dirs = resolve_ffpp_cache_dirs(cache_root=cache_root, search_dirs=search_dirs, tiers=tiers)
    if not has_raw_root:
        _verify_ffpp_cache_zero_leakage(tier_dirs)
    by_split: Dict[str, List[V2SampleRecord]] = {sp: [] for sp in splits}

    for tier in tiers:
        split_map = tier_dirs.get(tier, {})
        for sp in splits:
            split_dir = split_map.get(sp)
            if not split_dir:
                continue
            csv_path = os.path.join(split_dir, "cache_index.csv")
            if not os.path.isfile(csv_path):
                continue
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    rel_full = (row.get("full_png") or "").strip()
                    rel_face = (row.get("face_png") or "").strip()
                    full_abs = (
                        rel_full
                        if os.path.isabs(rel_full)
                        else os.path.join(split_dir, rel_full.replace("\\", "/"))
                    )
                    if not os.path.isfile(full_abs):
                        continue
                    face_abs = ""
                    if rel_face:
                        cand_face = (
                            rel_face
                            if os.path.isabs(rel_face)
                            else os.path.join(split_dir, rel_face.replace("\\", "/"))
                        )
                        if os.path.isfile(cand_face):
                            face_abs = cand_face

                    label = int(row["label"])
                    has_face = (float(row.get("has_face", "0")) > 0.5) and bool(face_abs)
                    domain = DOMAIN_REAL if label == REAL_INDEX else DOMAIN_FACE_EDIT
                    by_split[sp].append(
                        V2SampleRecord(
                            sample_uid=row.get("sample_uid", f"ffpp_{tier}_{sp}_{len(by_split[sp])}"),
                            source=f"ffpp_{tier}",
                            split=sp,
                            label=label,
                            domain_label=domain,
                            method=(row.get("manipulation_type") or ("Real" if label == REAL_INDEX else "FF++")).strip(),
                            group_id=f"ffpp_{row.get('actor_id', 'unknown')}",
                            full_path=full_abs,
                            face_path=face_abs,
                            face_box=None,
                            has_face=has_face,
                            tier=tier,
                            slot_idx=int(row.get("slot_idx", -1)),
                        )
                    )
    return by_split


def _infer_method_from_row_and_path(
    row: Dict[str, str],
    method_col: Optional[str],
    rel_path: str,
    label: int,
    fallback_name: str,
) -> str:
    if method_col:
        raw = (row.get(method_col) or "").strip()
        if raw and raw.lower() not in ("unknown", "none", "na", "nan"):
            return raw
    if label == REAL_INDEX:
        return "Real"
    # Check meaningful path folder tags if CSV method column wasn't populated
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    for part in parts[:-1]:
        low = part.lower()
        if low not in ("images", "image", "train", "val", "test", "fake", "manipulated", "data"):
            if not low.isdigit() or len(low) <= 2:
                return part
    return fallback_name


def load_forgerynet_v2_records(
    root: str,
    allowed_splits: Sequence[str] = ("train",),
    max_per_class: Optional[int] = None,
    seed: int = 42,
    exclude_group_ids: Optional[Iterable[str]] = None,
) -> List[V2SampleRecord]:
    """Load strictly split-isolated ForgeryNet image records for V2 training or validation.

    Important: Training MUST pass `allowed_splits=("train",)` so OOD validation/test images
    never leak into training even if an identity overlaps across splits.
    """
    effective_root, manifest_path = _find_file_in_root(root, "manifest.csv")
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {manifest_path}")
        fields = list(reader.fieldnames)
        rows = list(reader)

    path_col = _pick_column(
        fields, ("dataset_path", "rel_path", "relative_path", "file_path", "filepath", "image_path", "path")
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
    group_col = _pick_column(
        fields, ("identity_id", "actor_id", "person_id", "subject_id", "video_id", "source_id", "id")
    )
    uid_col = _pick_column(fields, ("sample_id", "sample_uid", "id", "clip_id"))

    if path_col is None:
        raise ValueError(f"Missing path column in {manifest_path}: {fields}")

    zero_is_real = _detect_numeric_label_convention(rows, cls_col, label_col)
    allowed_set = {s.lower() for s in allowed_splits}
    excluded_groups = set(exclude_group_ids) if exclude_group_ids else set()

    split_counts: Dict[str, int] = {}
    for row in rows:
        sp = (row.get(split_col) or "unspecified").strip().lower() if split_col else "unspecified"
        sp = "val" if sp == "validation" else sp
        split_counts[sp] = split_counts.get(sp, 0) + 1

    # Guard: if caller asked for `train` and manifest has only `unspecified` (no train/val tags), use `unspecified`
    effective_allowed = set(allowed_set)
    if "train" in allowed_set and split_counts.get("train", 0) == 0 and split_counts.get("unspecified", 0) > 0:
        effective_allowed.add("unspecified")

    all_parsed: List[V2SampleRecord] = []
    for idx, row in enumerate(rows):
        sp_val = (row.get(split_col) or "unspecified").strip().lower() if split_col else "unspecified"
        if sp_val == "validation":
            sp_val = "val"
        if effective_allowed and sp_val not in effective_allowed:
            continue

        rel_p = (row.get(path_col) or "").strip()
        if os.path.splitext(rel_p)[1].lower() not in IMAGE_EXTS:
            continue
        abs_p = _resolve_existing_path(effective_root, rel_p)
        if abs_p is None:
            continue

        label = _infer_label_from_row(row, cls_col, label_col, rel_p, zero_is_real)
        method = _infer_method_from_row_and_path(row, method_col, rel_p, label, "ForgeryNet")
        raw_gid = (row.get(group_col) or "").strip() if group_col else ""
        if not raw_gid:
            raw_gid = os.path.splitext(os.path.basename(rel_p))[0]
        group_id = f"fnet_{raw_gid}"
        if group_id in excluded_groups:
            continue

        uid = (row.get(uid_col) or "").strip() if uid_col else ""
        if not uid:
            uid = f"fnet_{sp_val}_{idx}_{os.path.basename(rel_p)}"

        domain = DOMAIN_REAL if label == REAL_INDEX else DOMAIN_FACE_EDIT
        all_parsed.append(
            V2SampleRecord(
                sample_uid=uid,
                source="forgerynet",
                split=sp_val,
                label=label,
                domain_label=domain,
                method=method,
                group_id=group_id,
                full_path=abs_p,
                face_path="",
                face_box=None,
                has_face=True,
                tier="",
                slot_idx=-1,
            )
        )

    if max_per_class is None:
        return all_parsed

    rng = random.Random(seed)
    reals = [r for r in all_parsed if r.label == REAL_INDEX]
    fakes = [r for r in all_parsed if r.label == FAKE_INDEX]
    rng.shuffle(reals)
    rng.shuffle(fakes)

    by_method: Dict[str, List[V2SampleRecord]] = {}
    for rec in fakes:
        by_method.setdefault(rec.method, []).append(rec)

    sel_fakes: List[V2SampleRecord] = []
    methods = sorted(by_method.keys())
    cursor = 0
    while methods and len(sel_fakes) < max_per_class:
        progressed = False
        for m in methods:
            if cursor < len(by_method[m]) and len(sel_fakes) < max_per_class:
                sel_fakes.append(by_method[m][cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1

    sel_reals = reals[: min(len(reals), max_per_class)]
    combined = sel_reals + sel_fakes
    rng.shuffle(combined)
    return combined


_REAL_DIR_TOKENS = {
    "real",
    "nature",
    "authentic",
    "pristine",
    "human",
    "original",
    "coco",
    "imagenet",
    "unsplash",
    "ffhq",
}

_FAKE_EXACT_TOKENS = {
    "fake",
    "ai",
    "synthetic",
    "generated",
    "genimage",
    "sdxl",
    "flux",
    "flux2",
    "midjourney",
    "gpt",
    "dalle",
    "dall_e",
    "sd35",
    "sd3",
    "pixart",
    "gemini",
    "nano_banana",
    "ideogram",
    "recraft",
    "imagen",
    "firefly",
    "stylegan",
    "stylegan3",
    "biggan",
    "adm",
    "vqdm",
    "wukong",
    "glide",
    "deepmedia",
}

_FAKE_SUBSTR_HINTS = (
    "flux",
    "sdxl",
    "sd3",
    "pixart",
    "nano_banana",
    "midjourney",
    "dalle",
    "dall_e",
    "stylegan",
    "biggan",
    "ideogram",
    "recraft",
)

_IGNORED_UNLABELED_DIRS = {"i2i"}


def _canonical_split_name(raw_split: str) -> str:
    sp = (raw_split or "train").strip().lower()
    if sp in ("validation", "eval", "valid"):
        return "val"
    return sp


def _classify_folder_parts(rel_dir: str) -> Optional[int]:
    """Infer Real vs AI label from normalized relative path components, returning `None` if ambiguous."""
    parts_list = [p for p in rel_dir.replace("\\", "/").lower().split("/") if p and p != "."]
    parts = set(parts_list)
    if parts & _IGNORED_UNLABELED_DIRS and not (parts & {"real", "fake"}):
        return None
    if parts & _REAL_DIR_TOKENS:
        return REAL_INDEX
    if parts & _FAKE_EXACT_TOKENS:
        return FAKE_INDEX
    for p in parts_list:
        if any(hint in p for hint in _FAKE_SUBSTR_HINTS):
            return FAKE_INDEX
    return None


def _infer_method_from_rel_dir(root: str, dirpath: str, label: int, source_name: str) -> str:
    """Pick the most informative generator/dataset folder name instead of generic split labels."""
    skip = {"", ".", "train", "val", "validation", "eval", "test", "ddata", "data", "images", "fake", "ai", "real"}
    rel_parts = [p for p in os.path.relpath(dirpath, root).replace("\\", "/").split("/") if p and p != "."]
    for p in reversed(rel_parts):
        if p.lower() not in skip:
            return p
    root_name = os.path.basename(os.path.abspath(root)) or source_name
    return f"{root_name}_Real" if label == REAL_INDEX else f"{root_name}_AI"


def load_full_synthetic_v2_records(
    root: str,
    allowed_splits: Optional[Sequence[str]] = ("train",),
    source_name: str = "full_synthetic",
    numeric_zero_is_real: Optional[bool] = None,
) -> List[V2SampleRecord]:
    """Load Phase-2 full-scene AI generator datasets (DeepDetect-2025, AI-vs-Human, AIGCTrace-Mix, GenImage).

    Accepts CSV indexes (`manifest.csv`, `train.csv`, `val.csv`, `metadata.csv`, `labels.csv`) or
    folder trees (`ddata/train/real`, `ddata/train/fake`, `nature/`, `ai/`, `GPT/`, `flux2/`, `nano_banana_.../`).
    Sets `domain_label = DOMAIN_FULL_SYNTH` on generated photos and `has_face = False` by default
    (unless `ensure_face_box_cache` detects an actual face inside the image).
    """
    records: List[V2SampleRecord] = []
    allowed_set = {_canonical_split_name(s) for s in allowed_splits} if allowed_splits is not None else None
    dir_cache: Dict[str, Optional[set]] = {}

    def _fast_resolve(eff_root: str, rel_str: str) -> Optional[str]:
        norm = (rel_str or "").strip().replace("\\", "/")
        if not norm:
            return None
        cand = os.path.normpath(os.path.join(eff_root, norm))
        parent = os.path.dirname(cand)
        fname = os.path.basename(cand)
        if parent not in dir_cache:
            try:
                dir_cache[parent] = set(os.listdir(parent))
            except OSError:
                dir_cache[parent] = None
        cached_names = dir_cache[parent]
        if cached_names is not None and fname in cached_names:
            return cand
        return _resolve_existing_path(eff_root, rel_str)

    csv_candidates: List[Tuple[str, str, str]] = []
    for fname, default_split in (
        ("manifest.csv", "train"),
        ("train.csv", "train"),
        ("val.csv", "val"),
        ("validation.csv", "val"),
        ("metadata.csv", "train"),
        ("labels.csv", "train"),
    ):
        try:
            eff_root, c_path = _find_file_in_root(root, fname)
            csv_candidates.append((eff_root, c_path, default_split))
        except FileNotFoundError:
            continue

    if csv_candidates:
        root_tag = os.path.basename(os.path.abspath(root)) or source_name
        for effective_root, manifest_path, default_split in csv_candidates:
            with open(manifest_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                fields = list(reader.fieldnames)
                rows = list(reader)
                path_col = _pick_column(
                    fields,
                    (
                        "dataset_path",
                        "rel_path",
                        "relative_path",
                        "file_path",
                        "filepath",
                        "image_path",
                        "file_name",
                        "filename",
                        "path",
                    ),
                )
                cls_col = _pick_column(fields, ("class_name", "label_name", "cls", "target_name", "authenticity"))
                label_col = _pick_column(fields, ("label", "binary_label", "target", "is_fake"))
                split_col = _pick_column(fields, ("split", "partition", "subset", "set"))
                method_col = _pick_column(fields, ("generator", "model", "manipulation_type", "method", "category"))
                if not path_col:
                    continue

                zero_is_real = _detect_numeric_label_convention(rows, cls_col, label_col)
                if numeric_zero_is_real is not None:
                    zero_is_real = bool(numeric_zero_is_real)
                elif zero_is_real is None and rows and path_col:
                    # Detect standard Women-in-AI `train.csv` (`file_name,label` with `train_data/*.jpg`, 0=Human, 1=AI)
                    sample_paths = [str(r.get(path_col) or "").replace("\\", "/").lower() for r in rows[:20]]
                    if path_col.lower() in ("file_name", "filename") and any("train_data/" in p for p in sample_paths):
                        zero_is_real = True

                for idx, row in enumerate(rows):
                    sp = _canonical_split_name((row.get(split_col) or default_split) if split_col else default_split)
                    if allowed_set and sp not in allowed_set:
                        continue
                    # Skip unannotated competition test rows cleanly
                    raw_lbl = (row.get(label_col) or "").strip() if label_col else ""
                    raw_cls = (row.get(cls_col) or "").strip() if cls_col else ""
                    rel_p = (row.get(path_col) or "").strip()
                    if os.path.splitext(rel_p)[1].lower() not in IMAGE_EXTS:
                        continue
                    abs_p = _fast_resolve(effective_root, rel_p)
                    if abs_p is None:
                        continue
                    if not raw_cls and not raw_lbl and _classify_folder_parts(rel_p) is None:
                        continue

                    label = _infer_label_from_row(row, cls_col, label_col, rel_p, zero_is_real)
                    fallback_method = f"{root_tag}_Real" if label == REAL_INDEX else f"{root_tag}_AI"
                    method = (row.get(method_col) or fallback_method).strip() if method_col else fallback_method
                    records.append(
                        V2SampleRecord(
                            sample_uid=f"{source_name}_{sp}_{len(records)}_{os.path.basename(rel_p)}",
                            source=source_name,
                            split=sp,
                            label=label,
                            domain_label=DOMAIN_REAL if label == REAL_INDEX else DOMAIN_FULL_SYNTH,
                            method=method,
                            group_id=f"{source_name}_{len(records)}",
                            full_path=abs_p,
                            face_path="",
                            face_box=None,
                            has_face=False,
                        )
                    )
        if records:
            return records

    # Folder-tree fallback (supports DeepDetect-2025, GenImage, and multi-generator AIGCTrace-Mix folders)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if (
                allowed_set is None
                or _canonical_split_name(d) not in {"train", "val", "test"}
                or _canonical_split_name(d) in allowed_set
            )
        )
        rel_dir = os.path.relpath(dirpath, root).replace("\\", "/").lower()
        parts = set(rel_dir.split("/"))
        matched_split = "train"
        for sp_cand in ("train", "val", "validation", "eval", "test"):
            if sp_cand in parts:
                matched_split = _canonical_split_name(sp_cand)
                break
        if allowed_set and matched_split not in allowed_set:
            continue

        inferred_label = _classify_folder_parts(rel_dir)
        if inferred_label is None:
            continue
        label = inferred_label
        method = _infer_method_from_rel_dir(root, dirpath, label, source_name)

        for fn in sorted(filenames):
            if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                continue
            abs_p = os.path.join(dirpath, fn)
            records.append(
                V2SampleRecord(
                    sample_uid=f"{source_name}_{matched_split}_{len(records)}_{fn}",
                    source=source_name,
                    split=matched_split,
                    label=label,
                    domain_label=DOMAIN_REAL if label == REAL_INDEX else DOMAIN_FULL_SYNTH,
                    method=method,
                    group_id=f"{source_name}_{len(records)}",
                    full_path=abs_p,
                    face_path="",
                    face_box=None,
                    has_face=False,
                )
            )
    return records


def _stratified_balance_records(
    records: Sequence[V2SampleRecord],
    max_total: int,
    seed: int = 42,
    equal_classes: bool = False,
) -> List[V2SampleRecord]:
    """Balance records evenly across Real vs Fake and round-robin across generator methods."""
    if not records:
        return []
    rng = random.Random(seed)
    reals = [r for r in records if r.label == REAL_INDEX]
    fakes = [r for r in records if r.label == FAKE_INDEX]
    rng.shuffle(reals)
    rng.shuffle(fakes)

    def _round_robin(pool: List[V2SampleRecord], cap: int) -> List[V2SampleRecord]:
        if len(pool) <= cap:
            return pool
        by_m: Dict[str, List[V2SampleRecord]] = {}
        for r in pool:
            by_m.setdefault(r.method, []).append(r)
        methods = sorted(by_m.keys())
        out: List[V2SampleRecord] = []
        cursor = 0
        while len(out) < cap and methods:
            progressed = False
            for m in methods:
                if cursor < len(by_m[m]) and len(out) < cap:
                    out.append(by_m[m][cursor])
                    progressed = True
            if not progressed:
                break
            cursor += 1
        return out

    if equal_classes and reals and fakes:
        cap_half = min(len(reals), len(fakes))
        if max_total > 0:
            cap_half = min(cap_half, max(1, max_total // 2))
        sel = _round_robin(reals, cap_half) + _round_robin(fakes, cap_half)
        rng.shuffle(sel)
        return sel

    if max_total <= 0 or len(records) <= max_total:
        out_all = reals + fakes
        rng.shuffle(out_all)
        return out_all

    if reals and fakes:
        half = max_total // 2
        sel = _round_robin(reals, min(len(reals), half)) + _round_robin(fakes, min(len(fakes), max_total - half))
    elif fakes:
        sel = _round_robin(fakes, max_total)
    else:
        sel = _round_robin(reals, max_total)
    rng.shuffle(sel)
    return sel


def prepare_full_synth_splits(
    roots: Sequence[str],
    max_train_per_root: int = 16000,
    max_val_total: int = 800,
    seed: int = 42,
    numeric_zero_is_real: Optional[bool] = None,
    eval_only: bool = False,
) -> Tuple[List[V2SampleRecord], List[V2SampleRecord]]:
    """Load multiple Full-Synthetic datasets safely with zero train/val leakage and per-generator balance."""
    all_train: List[V2SampleRecord] = []
    all_val: List[V2SampleRecord] = []
    val_cap_per_root = max(120, max_val_total // max(1, len(roots)))

    for r_idx, root in enumerate(roots):
        if not root or not os.path.isdir(root):
            continue
        root_tag = os.path.basename(os.path.abspath(root)) or f"root{r_idx}"
        src_name = f"full_synth_{r_idx}_{root_tag}"
        if eval_only:
            ev_recs = load_full_synthetic_v2_records(
                root,
                allowed_splits=("val", "validation", "eval", "test"),
                source_name=src_name,
                numeric_zero_is_real=numeric_zero_is_real,
            )
            va = [r for r in ev_recs if r.split == "val"] or [r for r in ev_recs if r.split == "test"]
            tr: List[V2SampleRecord] = []
            if not va:
                tr = load_full_synthetic_v2_records(
                    root, allowed_splits=("train",), source_name=src_name, numeric_zero_is_real=numeric_zero_is_real
                )
        else:
            all_recs = load_full_synthetic_v2_records(
                root, allowed_splits=None, source_name=src_name, numeric_zero_is_real=numeric_zero_is_real
            )
            tr = [r for r in all_recs if r.split == "train"]
            va = [r for r in all_recs if r.split == "val"]
            if not va:
                va = [r for r in all_recs if r.split == "test"]
        if not va and len(tr) >= 10:
            # Deterministic 90/10 per-(label, method) holdout when dataset only provides `train/`
            by_key: Dict[Tuple[int, str], List[V2SampleRecord]] = {}
            for rec in tr:
                by_key.setdefault((rec.label, rec.method), []).append(rec)
            new_tr: List[V2SampleRecord] = []
            new_va: List[V2SampleRecord] = []
            local_rng = random.Random(seed + r_idx * 31)
            for key in sorted(by_key.keys()):
                items = by_key[key]
                local_rng.shuffle(items)
                n_val = max(1, len(items) // 10)
                for rec in items[:n_val]:
                    rec.split = "val"
                    new_va.append(rec)
                for rec in items[n_val:]:
                    new_tr.append(rec)
            tr, va = new_tr, new_va

        if max_train_per_root > 0:
            tr = _stratified_balance_records(tr, max_total=max_train_per_root, seed=seed + r_idx)
        if va:
            va = _stratified_balance_records(va, max_total=val_cap_per_root, seed=seed + 100 + r_idx)

        all_train.extend(tr)
        all_val.extend(va)

    if all_val:
        all_val = _stratified_balance_records(all_val, max_total=max_val_total, seed=seed + 777, equal_classes=True)
    return all_train, all_val


def ensure_face_box_cache(
    records: Sequence[V2SampleRecord],
    cache_json_path: str,
    device: Optional[torch.device] = None,
    extractor: Optional[PortraitSafeFaceExtractor] = None,
    rank: int = 0,
    world_size: int = 1,
    log_every: int = 500,
) -> Dict[str, Optional[Tuple[int, int, int, int]]]:
    """Build or load lightweight JSON cache mapping `sample_uid -> [x1, y1, x2, y2]` face boxes.

    Saving a tiny 2 MB box file instead of duplicating thousands of PNGs keeps native image
    resolution intact while making epoch loading ~0.01ms per crop and enabling geometrically exact
    on-the-fly Self-Blended Images (SBI) on full scenes.
    """
    existing: Dict[str, Optional[List[int]]] = {}
    if os.path.isfile(cache_json_path):
        try:
            with open(cache_json_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    missing = [r for r in records if r.sample_uid not in existing]
    if missing and (extractor is not None or device is not None):
        local_ext = extractor or PortraitSafeFaceExtractor(device=device or torch.device("cpu"))
        my_slice = [r for i, r in enumerate(missing) if (i % max(1, world_size)) == rank]
        shard_results: Dict[str, Optional[List[int]]] = {}
        for idx, rec in enumerate(my_slice, start=1):
            try:
                with Image.open(rec.full_path) as img:
                    rgb = img.convert("RGB")
                    faces = local_ext.extract_valid_faces(rgb)
                    shard_results[rec.sample_uid] = list(faces[0].box) if faces else None
            except Exception:
                shard_results[rec.sample_uid] = None
            if rank == 0 and log_every > 0 and idx % log_every == 0:
                print(f"[FaceBoxCache] rank0 processed {idx}/{len(my_slice)} missing items...", flush=True)

        if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered: List[Optional[Dict[str, Optional[List[int]]]]] = [None] * world_size
            torch.distributed.all_gather_object(gathered, shard_results)
            for item in gathered:
                if item:
                    existing.update(item)
            torch.distributed.barrier()
        else:
            existing.update(shard_results)

        if rank == 0:
            os.makedirs(os.path.dirname(os.path.abspath(cache_json_path)), exist_ok=True)
            tmp_path = f"{cache_json_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(existing, f)
            os.replace(tmp_path, cache_json_path)

        if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

    out: Dict[str, Optional[Tuple[int, int, int, int]]] = {}
    for rec in records:
        val = existing.get(rec.sample_uid)
        if val is not None and len(val) == 4:
            box = (int(val[0]), int(val[1]), int(val[2]), int(val[3]))
            rec.face_box = box
            rec.has_face = True
            out[rec.sample_uid] = box
        else:
            out[rec.sample_uid] = rec.face_box
            if rec.face_path:
                rec.has_face = True
            elif rec.sample_uid in existing:
                rec.has_face = False
    return out


# ---------------------------------------------------------------------------
# On-the-Fly Self-Blended Images (SBI) + Laundering Augmentations
# ---------------------------------------------------------------------------


def _build_irregular_face_mask(height: int, width: int, rng: random.Random) -> np.ndarray:
    """Create a feathered irregular inner-face oval mask `(H, W)` in `[0.0, 1.0]`."""
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    cx = width * (0.5 + rng.uniform(-0.04, 0.04))
    cy = height * (0.5 + rng.uniform(-0.04, 0.04))
    rx = width * rng.uniform(0.24, 0.36)
    ry = height * rng.uniform(0.28, 0.40)

    num_pts = 16
    pts: List[Tuple[float, float]] = []
    for i in range(num_pts):
        ang = (2.0 * math.pi * i) / num_pts
        jitter = rng.uniform(0.86, 1.12)
        px = cx + rx * jitter * math.cos(ang)
        py = cy + ry * jitter * math.sin(ang)
        pts.append((px, py))
    draw.polygon(pts, fill=255)

    blur_r = max(2.0, min(width, height) * rng.uniform(0.035, 0.08))
    feathered = mask_img.filter(ImageFilter.GaussianBlur(radius=blur_r))
    arr = np.asarray(feathered, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _apply_local_source_shift(face_rgb: Image.Image, rng: random.Random) -> Image.Image:
    """Create a slightly shifted, color/sharpness-mismatched self-source face for SBI blending."""
    w, h = face_rgb.size
    # Small affine misalignment simulating face-swap landmark/warp mismatch
    scale = rng.uniform(0.95, 1.05)
    angle = math.radians(rng.uniform(-3.5, 3.5))
    tx = rng.uniform(-0.035, 0.035) * w
    ty = rng.uniform(-0.035, 0.035) * h

    cos_a = math.cos(angle) / scale
    sin_a = math.sin(angle) / scale
    cx, cy = w * 0.5, h * 0.5
    c_val = cx - cos_a * cx - sin_a * cy + tx
    f_val = cy + sin_a * cx - cos_a * cy + ty
    warped = face_rgb.transform(
        (w, h),
        Image.Transform.AFFINE,
        (cos_a, sin_a, c_val, -sin_a, cos_a, f_val),
        resample=Image.Resampling.BICUBIC,
    )

    # Mild color/tone/sharpness divergence between inner swapped face and outer frame
    warped = ImageEnhance.Brightness(warped).enhance(rng.uniform(0.90, 1.10))
    warped = ImageEnhance.Contrast(warped).enhance(rng.uniform(0.90, 1.12))
    if rng.random() < 0.5:
        warped = ImageEnhance.Color(warped).enhance(rng.uniform(0.90, 1.12))
    op = rng.random()
    if op < 0.45:
        warped = warped.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.1)))
    elif op < 0.80:
        warped = ImageEnhance.Sharpness(warped).enhance(rng.uniform(1.15, 1.65))
    return warped


def generate_sbi_pair(
    full_pil: Image.Image,
    face_box: Tuple[int, int, int, int],
    rng: random.Random,
    grid_size: int = 24,
    native_size: int = 448,
) -> Tuple[Image.Image, Image.Image, torch.Tensor, torch.Tensor]:
    """Generate a geometrically matched Self-Blended Image pair `(sbi_full, sbi_face, full_mask, face_mask)`."""
    rgb = full_pil.convert("RGB")
    fw, fh = rgb.size
    x1, y1, x2, y2 = face_box
    x1 = max(0, min(fw - 8, int(x1)))
    y1 = max(0, min(fh - 8, int(y1)))
    x2 = max(x1 + 8, min(fw, int(x2)))
    y2 = max(y1 + 8, min(fh, int(y2)))

    orig_crop = rgb.crop((x1, y1, x2, y2))
    cw, ch = orig_crop.size
    source_crop = _apply_local_source_shift(orig_crop, rng)

    mask_crop = _build_irregular_face_mask(ch, cw, rng)
    mask_3d = mask_crop[:, :, None]
    orig_arr = np.asarray(orig_crop, dtype=np.float32)
    src_arr = np.asarray(source_crop, dtype=np.float32)
    blended_arr = np.clip(mask_3d * src_arr + (1.0 - mask_3d) * orig_arr, 0.0, 255.0).astype(np.uint8)
    sbi_face = Image.fromarray(blended_arr, mode="RGB")

    # Paste blended face back onto full scene so Full View and Face ROI share identical splice geometry
    sbi_full = rgb.copy()
    sbi_full.paste(sbi_face, (x1, y1))

    full_mask_canvas = np.zeros((fh, fw), dtype=np.float32)
    full_mask_canvas[y1:y2, x1:x2] = mask_crop

    full_mask_pil = Image.fromarray((np.clip(full_mask_canvas, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    face_mask_pil = Image.fromarray((np.clip(mask_crop, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")

    full_mask_24 = torch.from_numpy(
        np.asarray(full_mask_pil.resize((grid_size, grid_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ).unsqueeze(0)
    face_mask_24 = torch.from_numpy(
        np.asarray(face_mask_pil.resize((grid_size, grid_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ).unsqueeze(0)

    # Also resize images consistently to native_size only on tensor conversion later
    _ = native_size
    return sbi_full, sbi_face, full_mask_24.clamp(0.0, 1.0), face_mask_24.clamp(0.0, 1.0)


def _jpeg_roundtrip(pil_img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _downsample_upsample(pil_img: Image.Image, scale: float, mode: Image.Resampling) -> Image.Image:
    w, h = pil_img.size
    dw = max(32, int(round(w * scale)))
    dh = max(32, int(round(h * scale)))
    return pil_img.resize((dw, dh), mode).resize((w, h), mode)


def _crop_pil_and_optional_mask(
    pil_img: Image.Image,
    mask_grid: Optional[torch.Tensor],
    crop_ratio: float,
    rx: float,
    ry: float,
) -> Tuple[Image.Image, Optional[torch.Tensor]]:
    w, h = pil_img.size
    nw = max(32, int(round(w * crop_ratio)))
    nh = max(32, int(round(h * crop_ratio)))
    x0 = int(round((w - nw) * rx))
    y0 = int(round((h - nh) * ry))
    cropped = pil_img.crop((x0, y0, x0 + nw, y0 + nh))

    if mask_grid is None or float(mask_grid.min().item()) < -0.5:
        return cropped, mask_grid

    # Transform supervised mask identically via PIL bilinear resize -> exact alignment at 24x24
    gh, gw = int(mask_grid.shape[-2]), int(mask_grid.shape[-1])
    m_np = np.clip(mask_grid[0].numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    m_full = Image.fromarray(m_np, mode="L").resize((w, h), Image.Resampling.BILINEAR)
    m_crop = m_full.crop((x0, y0, x0 + nw, y0 + nh)).resize((gw, gh), Image.Resampling.BILINEAR)
    m_tensor = torch.from_numpy(np.asarray(m_crop, dtype=np.float32) / 255.0).unsqueeze(0).clamp(0.0, 1.0)
    return cropped, m_tensor


def _apply_gamma(pil_img: Image.Image, gamma: float) -> Image.Image:
    """Apply smooth power-law lighting curve simulating bright vs dim/backlit cameras."""
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    corrected = np.clip(np.power(np.clip(arr, 1e-4, 1.0), 1.0 / gamma) * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(corrected, mode="RGB")


def apply_paired_train_augmentations(
    full_pil: Image.Image,
    face_pil: Optional[Image.Image],
    full_mask: torch.Tensor,
    face_mask: torch.Tensor,
    source: str,
    rng: random.Random,
    launder_prob: float = 0.65,
) -> Tuple[Image.Image, Optional[Image.Image], torch.Tensor, torch.Tensor]:
    """Apply real-world social-media laundering, small-face scaling, webcam tone, and luma debiasing."""
    f_img = full_pil.convert("RGB")
    c_img = face_pil.convert("RGB") if face_pil is not None else None
    f_mask = full_mask
    c_mask = face_mask
    is_full_synth_src = source.startswith("full_synth")

    # 1. Paired horizontal flip (`p=0.5`)
    if rng.random() < 0.5:
        f_img = f_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if float(f_mask.min().item()) >= -0.5:
            f_mask = torch.flip(f_mask, dims=[-1])
        if c_img is not None:
            c_img = c_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if float(c_mask.min().item()) >= -0.5:
            c_mask = torch.flip(c_mask, dims=[-1])

    # 2. Debiased paired brightness/contrast jitter (strong on ForgeryNet per 7.52% brightness audit; NO hue jitter!)
    bright_prob = 0.90 if source == "forgerynet" else 0.40
    if rng.random() < bright_prob:
        b_fac = rng.uniform(0.84, 1.16)
        c_fac = rng.uniform(0.86, 1.14)
        f_img = ImageEnhance.Contrast(ImageEnhance.Brightness(f_img).enhance(b_fac)).enhance(c_fac)
        if c_img is not None:
            c_img = ImageEnhance.Contrast(ImageEnhance.Brightness(c_img).enhance(b_fac)).enhance(c_fac)

    # 2b. Dim/backlit webcam exposure curve simulation (`p=0.25`, symmetric across Real & Fake)
    if rng.random() < 0.25:
        gamma = rng.uniform(0.76, 1.32)
        f_img = _apply_gamma(f_img, gamma)
        if c_img is not None:
            c_img = _apply_gamma(c_img, gamma)

    # 3. Random mild spatial crop (`0.80..0.98x`, higher on full_synth to break prior JPEG block grid alignment)
    crop_prob = 0.75 if is_full_synth_src else 0.45
    if rng.random() < crop_prob:
        f_img, f_mask_new = _crop_pil_and_optional_mask(
            f_img, f_mask, rng.uniform(0.80, 0.98), rng.random(), rng.random()
        )
        assert f_mask_new is not None
        f_mask = f_mask_new
        if c_img is not None:
            c_img, c_mask_new = _crop_pil_and_optional_mask(
                c_img, c_mask, rng.uniform(0.85, 0.98), rng.random(), rng.random()
            )
            assert c_mask_new is not None
            c_mask = c_mask_new

    # 4. Small distant background-face simulation (`0.22..0.45x` on face crop only, symmetric across Real & Fake)
    # Prevents false alarms when a crisp foreground scene contains a ~100px distant person's face.
    if c_img is not None and rng.random() < 0.22:
        small_scale = rng.uniform(0.22, 0.45)
        small_interp = Image.Resampling.BILINEAR if rng.random() < 0.6 else Image.Resampling.BICUBIC
        c_img = _downsample_upsample(c_img, small_scale, small_interp)
        if rng.random() < 0.65:
            c_img = _jpeg_roundtrip(c_img, rng.randint(42, 88))

    # 5. Online real-world social-media laundering (`p=0.65`)
    jpeg_applied = False
    if rng.random() < launder_prob:
        if rng.random() < 0.40:
            scale = rng.uniform(0.45, 0.90)
            interp = Image.Resampling.BILINEAR if rng.random() < 0.6 else Image.Resampling.BICUBIC
            f_img = _downsample_upsample(f_img, scale, interp)
            if c_img is not None:
                c_img = _downsample_upsample(c_img, scale, interp)

        if rng.random() < 0.30:
            radius = rng.uniform(0.3, 1.1)
            f_img = f_img.filter(ImageFilter.GaussianBlur(radius=radius))
            if c_img is not None:
                c_img = c_img.filter(ImageFilter.GaussianBlur(radius=radius))

        if rng.random() < 0.70:
            q = rng.randint(30, 95)
            f_img = _jpeg_roundtrip(f_img, q)
            if c_img is not None:
                c_img = _jpeg_roundtrip(c_img, q)
            jpeg_applied = True

        if rng.random() < 0.30:
            sigma = rng.uniform(1.5, 5.5)
            seed_np = np.random.default_rng(rng.randrange(1 << 30))
            arr = np.asarray(f_img, dtype=np.float32)
            arr = np.clip(arr + seed_np.normal(0.0, sigma, size=arr.shape), 0.0, 255.0).astype(np.uint8)
            f_img = Image.fromarray(arr, mode="RGB")
            if c_img is not None:
                carr = np.asarray(c_img, dtype=np.float32)
                carr = np.clip(carr + seed_np.normal(0.0, sigma, size=carr.shape), 0.0, 255.0).astype(np.uint8)
                c_img = Image.fromarray(carr, mode="RGB")

    # 6. Anti-shortcut format normalization on Full-Synthetic datasets (eliminates `.png` vs `.jpg` leak!)
    if is_full_synth_src and not jpeg_applied and rng.random() < 0.90:
        q_norm = rng.randint(52, 96)
        f_img = _jpeg_roundtrip(f_img, q_norm)
        if c_img is not None:
            c_img = _jpeg_roundtrip(c_img, q_norm)

    return f_img, c_img, f_mask, c_mask


def apply_fixed_launder(
    full_pil: Image.Image,
    face_pil: Optional[Image.Image],
    scale: float = 0.55,
    jpeg_quality: int = 40,
) -> Tuple[Image.Image, Optional[Image.Image]]:
    """Deterministic WhatsApp-like validation laundering (`0.55x + JPEG Q40`)."""
    f_out = _jpeg_roundtrip(_downsample_upsample(full_pil.convert("RGB"), scale, Image.Resampling.BILINEAR), jpeg_quality)
    c_out = (
        _jpeg_roundtrip(_downsample_upsample(face_pil.convert("RGB"), scale, Image.Resampling.BILINEAR), jpeg_quality)
        if face_pil is not None
        else None
    )
    return f_out, c_out


# ---------------------------------------------------------------------------
# Multi-Source Dataset & DDP Balanced Batch Sampler
# ---------------------------------------------------------------------------


class MultiSourceV2Dataset(Dataset):
    """Loads multi-source V2 pairs (`448x448` unit tensors) with online SBI & laundering."""

    def __init__(
        self,
        records: Sequence[V2SampleRecord],
        native_size: int = 448,
        grid_size: int = 24,
        training: bool = True,
        launder_prob: float = 0.65,
        fixed_val_launder: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.native_size = int(native_size)
        self.grid_size = int(grid_size)
        self.training = bool(training)
        self.launder_prob = float(launder_prob)
        self.fixed_val_launder = bool(fixed_val_launder)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def _open_full_and_face(self, rec: V2SampleRecord) -> Tuple[Image.Image, Optional[Image.Image], bool]:
        with Image.open(rec.full_path) as f_handle:
            full_pil = f_handle.convert("RGB")
        if rec.face_path and os.path.isfile(rec.face_path):
            with Image.open(rec.face_path) as c_handle:
                face_pil = c_handle.convert("RGB")
            return full_pil, face_pil, True
        if rec.has_face and rec.face_box is not None:
            fw, fh = full_pil.size
            x1, y1, x2, y2 = rec.face_box
            cx1 = max(0, min(fw - 8, x1))
            cy1 = max(0, min(fh - 8, y1))
            cx2 = max(cx1 + 8, min(fw, x2))
            cy2 = max(cy1 + 8, min(fh, y2))
            return full_pil, full_pil.crop((cx1, cy1, cx2, cy2)), True
        return full_pil, None, False

    def __getitem__(
        self, index_spec: object
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        # Sampler can pass either `int` or `(idx, make_sbi_bool)`!
        if isinstance(index_spec, (tuple, list)):
            idx = int(index_spec[0])
            make_sbi = bool(index_spec[1])
        else:
            idx = int(index_spec)  # type: ignore[arg-type]
            make_sbi = False

        rec = self.records[idx]
        full_pil, face_pil, has_face = self._open_full_and_face(rec)
        g = self.grid_size
        rng = random.Random(self.seed + self.epoch * 1_000_003 + idx * 97 + (7 if make_sbi else 0))

        if make_sbi and rec.label == REAL_INDEX and rec.face_box is not None:
            full_pil, face_pil, full_mask, face_mask = generate_sbi_pair(
                full_pil, rec.face_box, rng, grid_size=g, native_size=self.native_size
            )
            label = FAKE_INDEX
            domain_label = DOMAIN_FACE_EDIT
            source_tag = f"{rec.source}_sbi"
            has_face = True
        else:
            label = rec.label
            domain_label = rec.domain_label
            source_tag = rec.source
            if label == REAL_INDEX:
                full_mask = torch.zeros((1, g, g), dtype=torch.float32)
                face_mask = torch.zeros((1, g, g), dtype=torch.float32) if has_face else torch.full((1, g, g), -1.0)
            elif domain_label == DOMAIN_FULL_SYNTH:
                full_mask = torch.ones((1, g, g), dtype=torch.float32)
                face_mask = torch.ones((1, g, g), dtype=torch.float32) if has_face else torch.full((1, g, g), -1.0)
            else:
                full_mask = torch.full((1, g, g), -1.0, dtype=torch.float32)
                face_mask = torch.full((1, g, g), -1.0, dtype=torch.float32)

        if self.training:
            full_pil, face_pil, full_mask, face_mask = apply_paired_train_augmentations(
                full_pil,
                face_pil if has_face else None,
                full_mask,
                face_mask,
                source=rec.source,
                rng=rng,
                launder_prob=self.launder_prob,
            )
        elif self.fixed_val_launder:
            full_pil, face_pil = apply_fixed_launder(full_pil, face_pil if has_face else None)

        full_t = pil_to_unit_tensor(full_pil, target_size=self.native_size)
        if has_face and face_pil is not None:
            face_t = pil_to_unit_tensor(face_pil, target_size=self.native_size)
            has_face_t = torch.tensor(1.0, dtype=torch.float32)
        else:
            face_t = torch.zeros((3, self.native_size, self.native_size), dtype=torch.float32)
            has_face_t = torch.tensor(0.0, dtype=torch.float32)

        return (
            full_t,
            face_t,
            has_face_t,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(domain_label, dtype=torch.long),
            full_mask,
            face_mask,
            source_tag,
        )


class MultiSourceV2Sampler(Sampler[List[object]]):
    """DDP-safe balanced multi-source batch sampler supporting FF++, ForgeryNet, SBI, and Phase-2 AI.

    Guarantees:
    - Real vs Fake class balance inside every epoch & microbatch
    - Equal compression-tier coverage (`c0 + c23 + c40`) per epoch so sequential forgetting never recurs
    - Uniform ForegeryNet method coverage so rare forgery families stay sharp
    - Optional Phase-2 (`full_synthetic`) mixing with Phase-1 replay
    - Deterministic `start_step` crash recovery across `world_size` DDP ranks
    """

    def __init__(
        self,
        records: Sequence[V2SampleRecord],
        batch_size: int = 8,
        epoch_batches: Optional[int] = None,
        sbi_ratio: float = 0.20,
        forgerynet_ratio: float = 0.35,
        full_synth_ratio: float = 0.0,
        seed: int = 42,
        epoch: int = 0,
        start_step: int = 0,
        world_size: int = 1,
        rank: int = 0,
    ) -> None:
        self.records = list(records)
        self.batch_size = max(2, int(batch_size))
        self.sbi_ratio = float(sbi_ratio)
        self.forgerynet_ratio = float(forgerynet_ratio)
        self.full_synth_ratio = float(full_synth_ratio)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_step = max(0, int(start_step))
        self.world_size = max(1, int(world_size))
        self.rank = int(rank)

        self.ffpp_real_by_tier: Dict[str, List[int]] = {}
        self.ffpp_fake_by_tier: Dict[str, List[int]] = {}
        self.fnet_real: List[int] = []
        self.fnet_fake_by_method: Dict[str, List[int]] = {}
        self.sbi_candidates: List[int] = []
        self.synth_real: List[int] = []
        self.synth_fake: List[int] = []
        self.synth_real_by_method: Dict[str, List[int]] = {}
        self.synth_fake_by_method: Dict[str, List[int]] = {}

        for idx, rec in enumerate(self.records):
            if rec.source.startswith("ffpp"):
                t_key = rec.tier or rec.source
                if rec.label == REAL_INDEX:
                    self.ffpp_real_by_tier.setdefault(t_key, []).append(idx)
                else:
                    self.ffpp_fake_by_tier.setdefault(t_key, []).append(idx)
            elif rec.source == "forgerynet":
                if rec.label == REAL_INDEX:
                    self.fnet_real.append(idx)
                else:
                    self.fnet_fake_by_method.setdefault(rec.method, []).append(idx)
            elif rec.domain_label == DOMAIN_FULL_SYNTH or rec.source.startswith("full_synth"):
                if rec.label == REAL_INDEX:
                    self.synth_real.append(idx)
                    self.synth_real_by_method.setdefault(rec.method, []).append(idx)
                else:
                    self.synth_fake.append(idx)
                    self.synth_fake_by_method.setdefault(rec.method, []).append(idx)

            if rec.label == REAL_INDEX and rec.face_box is not None and rec.has_face:
                self.sbi_candidates.append(idx)

        self.ffpp_tiers = sorted(set(self.ffpp_real_by_tier.keys()) & set(self.ffpp_fake_by_tier.keys()))
        self.fnet_methods = sorted(self.fnet_fake_by_method.keys())
        self.synth_real_methods = sorted(self.synth_real_by_method.keys())
        self.synth_methods = sorted(self.synth_fake_by_method.keys())
        self._explicit_epoch_batches = epoch_batches
        self._cached_epoch = -1
        self._cached_batches: List[List[object]] = []
        self._cached_global_steps: int = 0

    def set_epoch_and_step(self, epoch: int, start_step: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_step = max(0, int(start_step))

    def _estimate_global_batches(self) -> int:
        if self._explicit_epoch_batches is not None:
            base = max(1, int(self._explicit_epoch_batches))
        else:
            ff_total = sum(len(v) for v in self.ffpp_real_by_tier.values()) + sum(
                len(v) for v in self.ffpp_fake_by_tier.values()
            )
            active_total = ff_total + len(self.fnet_real) * 2 + len(self.synth_fake) * 2
            base = max(1, active_total // self.batch_size)
        # Round up cleanly so all `world_size` DDP ranks always execute identical batch counts
        rem = base % self.world_size
        return base if rem == 0 else base + (self.world_size - rem)

    def global_step_count(self) -> int:
        self._ensure_epoch_schedule()
        return self._cached_global_steps

    def _cycle_draw(self, pool: Sequence[int], cursor_map: Dict[str, int], key: str, rng: random.Random) -> int:
        pos = cursor_map.get(key, 0)
        val = pool[pos % len(pool)]
        cursor_map[key] = pos + 1
        return val

    def _ensure_epoch_schedule(self) -> None:
        if self._cached_epoch == self.epoch and self._cached_batches:
            return

        rng = random.Random(self.seed + self.epoch * 997)
        ff_r_by_t = {t: list(self.ffpp_real_by_tier[t]) for t in self.ffpp_tiers}
        ff_f_by_t = {t: list(self.ffpp_fake_by_tier[t]) for t in self.ffpp_tiers}
        fn_r = list(self.fnet_real)
        fn_methods = {m: list(v) for m, v in self.fnet_fake_by_method.items()}
        sbi_p = list(self.sbi_candidates)
        sy_r = list(self.synth_real)
        sy_f = list(self.synth_fake)
        sy_r_methods = {m: list(v) for m, v in self.synth_real_by_method.items()}
        sy_f_methods = {m: list(v) for m, v in self.synth_fake_by_method.items()}

        for seq in (fn_r, sbi_p, sy_r, sy_f):
            rng.shuffle(seq)
        for seq in (
            list(ff_r_by_t.values())
            + list(ff_f_by_t.values())
            + list(fn_methods.values())
            + list(sy_r_methods.values())
            + list(sy_f_methods.values())
        ):
            rng.shuffle(seq)

        cursors: Dict[str, int] = {}
        method_idx = 0
        tier_idx = 0
        sy_fake_m_idx = 0
        sy_real_m_idx = 0
        any_real_pool = [i for r_list in ff_r_by_t.values() for i in r_list] or fn_r

        has_ff = bool(self.ffpp_tiers)
        has_fn = bool(fn_r and self.fnet_methods)
        has_sbi = bool(sbi_p) and self.sbi_ratio > 0.0
        has_sy = bool(self.synth_methods and (self.synth_real_methods or any_real_pool)) and self.full_synth_ratio > 0.0

        p_sy = self.full_synth_ratio if has_sy else 0.0
        rem = max(0.0, 1.0 - p_sy)
        w_sbi = self.sbi_ratio if has_sbi else 0.0
        w_fn = self.forgerynet_ratio if has_fn else 0.0
        w_ff = max(0.0, 1.0 - w_sbi - w_fn) if has_ff else 0.0
        w_sum = w_sbi + w_fn + w_ff
        if w_sum <= 1e-6:
            p_sbi = p_fn = p_ff = 0.0
        else:
            p_sbi = rem * (w_sbi / w_sum)
            p_fn = rem * (w_fn / w_sum)
            p_ff = rem * (w_ff / w_sum)

        global_steps = self._estimate_global_batches()
        all_batches: List[List[object]] = []

        for _ in range(global_steps):
            batch: List[object] = []
            # Draw balanced real-or-source slots and matching-source fake slots
            for slot_i in range(self.batch_size):
                want_fake = (slot_i % 2 == 1)
                u = rng.random()
                if u < p_sy and has_sy:
                    if want_fake:
                        m = self.synth_methods[sy_fake_m_idx % len(self.synth_methods)]
                        sy_fake_m_idx += 1
                        idx = self._cycle_draw(sy_f_methods[m], cursors, f"sy_f_{m}", rng)
                    else:
                        if self.synth_real_methods and (not any_real_pool or rng.random() < 0.90):
                            rm = self.synth_real_methods[sy_real_m_idx % len(self.synth_real_methods)]
                            sy_real_m_idx += 1
                            idx = self._cycle_draw(sy_r_methods[rm], cursors, f"sy_r_{rm}", rng)
                        else:
                            idx = self._cycle_draw(any_real_pool, cursors, "sy_r_replay", rng)
                    batch.append((idx, False))
                elif u < p_sy + p_sbi and has_sbi:
                    idx = self._cycle_draw(sbi_p, cursors, "sbi", rng)
                    # Alternate clean Real + SBI Fake on exact same identity/source pool!
                    batch.append((idx, bool(want_fake)))
                elif u < p_sy + p_sbi + p_fn and has_fn:
                    if want_fake:
                        m = self.fnet_methods[method_idx % len(self.fnet_methods)]
                        method_idx += 1
                        idx = self._cycle_draw(fn_methods[m], cursors, f"fn_f_{m}", rng)
                    else:
                        idx = self._cycle_draw(fn_r, cursors, "fn_r", rng)
                    batch.append((idx, False))
                else:
                    if has_ff:
                        t_name = self.ffpp_tiers[tier_idx % len(self.ffpp_tiers)]
                        if want_fake:
                            tier_idx += 1
                            idx = self._cycle_draw(ff_f_by_t[t_name], cursors, f"ff_f_{t_name}", rng)
                        else:
                            idx = self._cycle_draw(ff_r_by_t[t_name], cursors, f"ff_r_{t_name}", rng)
                        batch.append((idx, False))
                    elif has_fn:
                        if want_fake:
                            m = self.fnet_methods[method_idx % len(self.fnet_methods)]
                            method_idx += 1
                            idx = self._cycle_draw(fn_methods[m], cursors, f"fn_f_{m}", rng)
                        else:
                            idx = self._cycle_draw(fn_r, cursors, "fn_r", rng)
                        batch.append((idx, False))
                    else:
                        pool = sy_f if (want_fake and sy_f) else (sy_r if sy_r else list(range(len(self.records))))
                        idx = self._cycle_draw(pool, cursors, "fallback", rng)
                        batch.append((idx, False))
            all_batches.append(batch)

        self._cached_global_steps = len(all_batches)
        rank_batches = all_batches[self.rank :: self.world_size]
        start_local = self.start_step // self.world_size
        self._cached_batches = rank_batches[start_local:]
        self._cached_epoch = self.epoch

    def __iter__(self):
        self._ensure_epoch_schedule()
        return iter(self._cached_batches)

    def __len__(self) -> int:
        self._ensure_epoch_schedule()
        return len(self._cached_batches)
