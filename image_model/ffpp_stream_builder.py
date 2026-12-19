"""FaceForensics++ (`c0 -> c23 -> c40`) Leakage-Free `1:5` Actor-Matched Stream Builder.

Built specifically for `ramsaikoravi/ffpp-c0-gold-standard-benchmark`:
- Canonical labels: `FAKE = 0`, `REAL = 1` (matches `manifest.csv`).
- Strict Zero-Leakage Audit: verifies BOTH primary and donor actor IDs (`X_Y.mp4`)
  never overlap across `train`, `val`, and `test` across `c0`, `c23`, and `c40`.
- Resumable Lossless `.png` Cache: extracts evenly spaced frames once per video and
  detects faces once with `PortraitSafeFaceExtractor`, preserving raw `c0` quality
  without JPEG compression artifacts.
- `ActorMatched1to5BatchSampler`: pairs `5` REAL frames from actor `X` with `1` FAKE
  frame from each of `X`'s 5 manipulation methods (`Deepfakes`, `Face2Face`, `FaceSwap`,
  `NeuralTextures`, `FaceShifter`) inside the exact same mini-batch so brightness,
  sharpness, noise, and contrast stay matched between Real and Fake.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
import random
import shutil
import tarfile
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

from image_deepfake_model import (
    FAKE_INDEX,
    PortraitSafeFaceExtractor,
    REAL_INDEX,
    pil_to_normalized_tensor,
)


TIERS: Tuple[str, ...] = ("c0", "c23", "c40")
FAKE_METHODS: Tuple[str, ...] = (
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "FaceShifter",
)


def _extract_actor_ids(row: Dict[str, str]) -> Set[str]:
    """Extract both primary and donor numeric/string IDs from filename and source column."""
    ids: Set[str] = set()
    stem = os.path.splitext(row["filename"])[0]
    for part in stem.split("_"):
        if part:
            ids.add(part)
    donor = (row.get("source_donor_video") or "").strip()
    if donor and donor.upper() != "NAN":
        for part in os.path.splitext(donor)[0].split("_"):
            if part:
                ids.add(part)
    return ids


def _canonical_label_from_row(row: Dict[str, str]) -> int:
    """Enforce `FAKE = 0`, `REAL = 1` from `class_name` and verify `label` matches."""
    cls_name = row["class_name"].strip().lower()
    expected = REAL_INDEX if cls_name == "real" else FAKE_INDEX if cls_name == "fake" else -1
    if expected == -1:
        raise ValueError(f"Unknown class_name '{row['class_name']}' in manifest row {row}.")
    raw_label = int(row["label"])
    if raw_label != expected:
        raise ValueError(
            f"Label mismatch in manifest row {row.get('sample_id')}: "
            f"class_name={cls_name} had label={raw_label}, expected {expected}."
        )
    return expected


def load_manifest_rows(manifest_path: str) -> List[Dict[str, str]]:
    """Read a tier's `manifest.csv` and validate canonical `FAKE=0, REAL=1` labels."""
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        _canonical_label_from_row(row)
    return rows


def audit_zero_actor_leakage(
    data_root: str, tiers: Sequence[str] = TIERS
) -> Dict[str, object]:
    """Fail loudly if ANY actor ID (`X` or `Y` in `X_Y.mp4`) crosses `train/val/test`."""
    split_actors: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
    tier_counts: Dict[str, Dict[str, int]] = {}

    for tier in tiers:
        manifest_path = os.path.join(data_root, tier, "manifest.csv")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Missing manifest for tier '{tier}': {manifest_path}")
        rows = load_manifest_rows(manifest_path)
        counts = {"train": 0, "val": 0, "test": 0}
        for row in rows:
            split = row["split"].strip().lower()
            if split not in split_actors:
                raise ValueError(f"Unexpected split '{split}' in {manifest_path}")
            counts[split] += 1
            split_actors[split].update(_extract_actor_ids(row))
        tier_counts[tier] = counts

    tv = split_actors["train"] & split_actors["val"]
    tt = split_actors["train"] & split_actors["test"]
    vt = split_actors["val"] & split_actors["test"]
    if tv or tt or vt:
        raise ValueError(
            f"Actor leakage detected across partitions! "
            f"train&val={sorted(tv)}, train&test={sorted(tt)}, val&test={sorted(vt)}"
        )

    return {
        "status": "PASSED_ZERO_LEAKAGE",
        "tiers_audited": list(tiers),
        "tier_clip_counts": tier_counts,
        "unique_actors": {k: len(v) for k, v in split_actors.items()},
    }


@dataclass
class ActorFamily:
    """Groups 1 authentic Real video with all 5 manipulated Fake versions of that actor."""

    tier: str
    split: str
    actor_id: str
    real_row: Dict[str, str]
    fake_rows: Dict[str, Dict[str, str]]  # keyed by manipulation_type


def group_actor_families(rows: Sequence[Dict[str, str]], tier: str) -> List[ActorFamily]:
    """Pair each Real video with its 5 Fake siblings (`Deepfakes..FaceShifter`)."""
    grouped: Dict[Tuple[str, str], Dict[str, object]] = {}

    for row in rows:
        split = row["split"].strip().lower()
        cls_name = row["class_name"].strip().lower()
        if cls_name == "real":
            actor_id = os.path.splitext(row["filename"])[0]
            bucket = grouped.setdefault((split, actor_id), {"real": None, "fakes": {}})
            bucket["real"] = row
        else:
            donor = os.path.splitext((row.get("source_donor_video") or "").strip())[0]
            if not donor:
                donor = os.path.splitext(row["filename"])[0].split("_")[0]
            bucket = grouped.setdefault((split, donor), {"real": None, "fakes": {}})
            fakes = bucket["fakes"]
            assert isinstance(fakes, dict)
            fakes[row["manipulation_type"].strip()] = row

    families: List[ActorFamily] = []
    for (split, actor_id), bucket in sorted(grouped.items()):
        real_row = bucket["real"]
        fakes = bucket["fakes"]
        assert isinstance(fakes, dict)
        if real_row is None:
            continue
        if not all(m in fakes for m in FAKE_METHODS):
            continue
        assert isinstance(real_row, dict)
        families.append(
            ActorFamily(
                tier=tier,
                split=split,
                actor_id=actor_id,
                real_row=real_row,
                fake_rows={m: fakes[m] for m in FAKE_METHODS},
            )
        )
    return families


def _sample_video_frames_by_progress(
    video_path: str, progress_points: Sequence[float]
) -> List[Tuple[int, Image.Image]]:
    """Decode frames at normalized `[0.08 .. 0.92]` timestamps safely using OpenCV.

    Uses a single fast sequential `grab()/retrieve()` pass for normal clips (`max_idx <= 3000`),
    avoiding repeated H.264 backward keyframe seeks, with `CAP_PROP_POS_FRAMES` fallback.
    """
    if cv2 is None:
        raise ImportError("opencv-python is required on Kaggle to decode .mp4 videos.")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f"Video reports 0 frames: {video_path}")

        targets = [
            max(0, min(total_frames - 1, int(round(p * (total_frames - 1)))))
            for p in progress_points
        ]
        needed_sorted = sorted(set(targets))
        decoded: Dict[int, Tuple[int, Image.Image]] = {}

        if needed_sorted and needed_sorted[-1] <= 3000:
            needed_set = set(needed_sorted)
            max_idx = needed_sorted[-1]
            frame_pos = 0
            while frame_pos <= max_idx:
                ok_grab = cap.grab()
                if not ok_grab:
                    break
                if frame_pos in needed_set:
                    ok_ret, frame_bgr = cap.retrieve()
                    if ok_ret and frame_bgr is not None:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        decoded[frame_pos] = (frame_pos, Image.fromarray(frame_rgb))
                frame_pos += 1

        results: List[Tuple[int, Image.Image]] = []
        for target_idx in targets:
            if target_idx in decoded:
                results.append(decoded[target_idx])
                continue

            frame_bgr = None
            chosen_idx = target_idx
            # Step back slightly if container metadata overestimates the final frames
            for offset in (0, -1, -2, -4, -8):
                probe = max(0, target_idx + offset)
                cap.set(cv2.CAP_PROP_POS_FRAMES, probe)
                ok, img = cap.read()
                if ok and img is not None:
                    frame_bgr = img
                    chosen_idx = probe
                    break
            if frame_bgr is None:
                raise RuntimeError(f"Could not read frame {target_idx} in {video_path}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            entry = (chosen_idx, Image.fromarray(frame_rgb))
            decoded[target_idx] = entry
            results.append(entry)
        return results
    finally:
        cap.release()


def _evenly_spaced_progress(count: int, start: float = 0.08, end: float = 0.92) -> List[float]:
    if count <= 1:
        return [0.5]
    step = (end - start) / float(count - 1)
    return [start + i * step for i in range(count)]


def _save_lossless_pair(
    pil_frame: Image.Image,
    face_extractor: PortraitSafeFaceExtractor,
    full_out_path: str,
    face_out_path: str,
    img_size: int,
    png_compress_level: int = 3,
) -> Tuple[float, str]:
    """Save lossless `336x336` full PNG and primary portrait-safe face crop PNG."""
    os.makedirs(os.path.dirname(full_out_path), exist_ok=True)
    full_resized = pil_frame.convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC)
    full_tmp = full_out_path + ".tmp.png"
    full_resized.save(full_tmp, format="PNG", compress_level=png_compress_level)
    os.replace(full_tmp, full_out_path)

    faces = face_extractor.extract_valid_faces(pil_frame)
    if not faces:
        return 0.0, ""

    face_resized = faces[0].crop_image.convert("RGB").resize(
        (img_size, img_size), Image.Resampling.BICUBIC
    )
    os.makedirs(os.path.dirname(face_out_path), exist_ok=True)
    face_tmp = face_out_path + ".tmp.png"
    face_resized.save(face_tmp, format="PNG", compress_level=png_compress_level)
    os.replace(face_tmp, face_out_path)
    return 1.0, face_out_path


def _write_csv_atomic(csv_path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    os.replace(tmp_path, csv_path)


CACHE_COLUMNS: Tuple[str, ...] = (
    "sample_uid",
    "tier",
    "split",
    "actor_id",
    "slot_idx",
    "class_name",
    "label",
    "manipulation_type",
    "frame_idx",
    "has_face",
    "full_png",
    "face_png",
)


def _write_json_atomic(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _is_valid_split_cache(
    split_dir: str,
    tier: str,
    split: str,
    img_size: int,
    real_frames_per_clip: int,
    fake_frames_per_method: int,
) -> bool:
    """Verify `cache_index.csv` (and `cache_meta.json` if present) and spot-check PNGs."""
    index_csv = os.path.join(split_dir, "cache_index.csv")
    if not os.path.isfile(index_csv):
        return False

    meta_json = os.path.join(split_dir, "cache_meta.json")
    if os.path.isfile(meta_json):
        try:
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (
                meta.get("tier") != tier
                or meta.get("split") != split
                or int(meta.get("img_size", -1)) != img_size
                or int(meta.get("real_frames_per_clip", -1)) != real_frames_per_clip
                or int(meta.get("fake_frames_per_method", -1)) != fake_frames_per_method
                or int(meta.get("row_count", 0)) <= 0
            ):
                return False
        except Exception:
            return False

    try:
        with open(index_csv, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return False
        probes = [rows[0], rows[-1]]
        first_face = next((r for r in rows if float(r.get("has_face", 0.0)) > 0.5), None)
        if first_face is not None:
            probes.append(first_face)

        for r in probes:
            raw_full = r["full_png"]
            full_path = raw_full if os.path.isabs(raw_full) else os.path.join(split_dir, raw_full)
            if not os.path.isfile(full_path):
                return False
            with Image.open(full_path) as im:
                if im.size != (img_size, img_size):
                    return False
            if float(r.get("has_face", 0.0)) > 0.5 and r.get("face_png"):
                raw_face = r["face_png"]
                face_path = (
                    raw_face if os.path.isabs(raw_face) else os.path.join(split_dir, raw_face)
                )
                if not os.path.isfile(face_path):
                    return False
    except Exception:
        return False

    return True


def _candidate_roots_from_search_dirs(search_dirs: Sequence[str]) -> List[str]:
    """Expand search roots (supports `/kaggle/input/<slug>/` and nested `ffpp_cache*`)."""
    roots: List[str] = []
    seen: Set[str] = set()

    def _add(p: str) -> None:
        norm = os.path.abspath(p)
        if os.path.isdir(norm) and norm not in seen:
            seen.add(norm)
            roots.append(norm)

    def _add_with_cache_children(folder: str) -> None:
        _add(folder)
        if not os.path.isdir(folder):
            return
        try:
            for child in sorted(os.listdir(folder)):
                if child == "ffpp_cache" or child.startswith("ffpp_cache_"):
                    _add(os.path.join(folder, child))
        except OSError:
            pass

    for base in search_dirs:
        if not base or not os.path.isdir(base):
            continue
        _add_with_cache_children(base)
        try:
            for entry in sorted(os.listdir(base)):
                sub = os.path.join(base, entry)
                if os.path.isdir(sub):
                    # Handle `/kaggle/input/datasets/<user>/<slug>/` layout too
                    if entry in ("datasets", "notebooks"):
                        for sub_entry in sorted(os.listdir(sub)):
                            nested = os.path.join(sub, sub_entry)
                            if os.path.isdir(nested):
                                _add(nested)
                                for leaf in sorted(os.listdir(nested)):
                                    leaf_dir = os.path.join(nested, leaf)
                                    if os.path.isdir(leaf_dir):
                                        _add_with_cache_children(leaf_dir)
                    else:
                        _add_with_cache_children(sub)
        except OSError:
            continue
    return roots


def unpack_tier_cache_tar(tar_path: str, cache_root: str) -> None:
    """Safely extract a tier or unified `.tar` cache archive into `cache_root`."""
    os.makedirs(cache_root, exist_ok=True)
    abs_root = os.path.abspath(cache_root)
    print(f"[Cache] Unpacking archive {tar_path} -> {cache_root}...", flush=True)
    t0 = time.time()
    with tarfile.open(tar_path, "r:*") as tf:
        safe_members = []
        for member in tf.getmembers():
            norm_name = os.path.normpath(member.name)
            if os.path.isabs(norm_name) or norm_name.startswith("..") or "/.." in member.name:
                raise ValueError(f"Unsafe path inside cache tar archive: {member.name}")
            target = os.path.abspath(os.path.join(abs_root, norm_name))
            if not (target == abs_root or target.startswith(abs_root + os.sep)):
                raise ValueError(f"Tar path escapes cache_root: {member.name}")
            safe_members.append(member)
        tf.extractall(path=abs_root, members=safe_members)
    print(f"[Cache] Unpacked {tar_path} in {time.time() - t0:.1f}s.", flush=True)


def pack_tier_cache_tar(
    cache_root: str,
    tier: str,
    out_tar_path: str,
    splits: Sequence[str] = ("train", "val", "test"),
) -> Optional[str]:
    """Pack cached splits of one tier into an uncompressed single `.tar` archive.

    Using uncompressed `.tar` avoids wasting CPU time re-compressing PNGs AND bypasses
    Kaggle's 500-file `/kaggle/working` / Dataset upload limit (counts as 1 file).
    """
    existing_splits = [
        s for s in splits if os.path.isfile(os.path.join(cache_root, tier, s, "cache_index.csv"))
    ]
    if not existing_splits:
        return None

    os.makedirs(os.path.dirname(os.path.abspath(out_tar_path)), exist_ok=True)
    tmp_tar = out_tar_path + ".tmp.tar"
    t0 = time.time()
    with tarfile.open(tmp_tar, "w") as tf:
        for split in existing_splits:
            split_dir = os.path.join(cache_root, tier, split)
            tf.add(split_dir, arcname=os.path.join(tier, split))
    os.replace(tmp_tar, out_tar_path)
    size_gb = os.path.getsize(out_tar_path) / (1024.0 ** 3)
    print(
        f"[Cache] Packed {out_tar_path} ({size_gb:.2f} GiB, splits={existing_splits}) "
        f"in {time.time() - t0:.1f}s.",
        flush=True,
    )
    return out_tar_path


_UNPACKED_ARCHIVE_PATHS: Set[Tuple[str, str]] = set()


def _find_prebuilt_split_or_tar(
    search_dirs: Optional[Sequence[str]],
    cache_root: str,
    tier: str,
    split: str,
    img_size: int,
    real_frames_per_clip: int,
    fake_frames_per_method: int,
) -> Optional[str]:
    """Find a valid pre-built cache folder or unpack a persistent `.tar` into `cache_root`."""
    if not search_dirs:
        return None
    candidate_roots = _candidate_roots_from_search_dirs(search_dirs)

    # 1. Prefer directly mounted unzipped folder (0s copy, 0 extra disk used)
    for root in candidate_roots:
        cand_dir = os.path.join(root, tier, split)
        if _is_valid_split_cache(
            cand_dir, tier, split, img_size, real_frames_per_clip, fake_frames_per_method
        ):
            print(f"[Cache] Reusing persistent folder cache: {cand_dir}", flush=True)
            return os.path.join(cand_dir, "cache_index.csv")

    # 2. Otherwise inspect `.tar` archives (`ffpp_cache_{tier}.tar` or `ffpp_cache.tar`)
    tar_names = (f"ffpp_cache_{tier}.tar", "ffpp_cache.tar")
    abs_cache_root = os.path.abspath(cache_root)
    for root in candidate_roots:
        for tar_name in tar_names:
            tar_path = os.path.join(root, tar_name)
            archive_key = (os.path.abspath(tar_path), abs_cache_root)
            if os.path.isfile(tar_path) and archive_key not in _UNPACKED_ARCHIVE_PATHS:
                unpack_tier_cache_tar(tar_path, cache_root)
                _UNPACKED_ARCHIVE_PATHS.add(archive_key)
                unpacked_dir = os.path.join(cache_root, tier, split)
                if _is_valid_split_cache(
                    unpacked_dir, tier, split, img_size, real_frames_per_clip, fake_frames_per_method
                ):
                    return os.path.join(unpacked_dir, "cache_index.csv")
    return None


def build_lossless_tier_cache(
    data_root: str,
    cache_root: str,
    tier: str,
    real_frames_per_clip: int = 25,
    fake_frames_per_method: int = 5,
    img_size: int = 336,
    splits: Sequence[str] = ("train", "val", "test"),
    face_extractor: Optional[PortraitSafeFaceExtractor] = None,
    log_every_n_actors: int = 10,
    cache_search_dirs: Optional[Sequence[str]] = None,
    png_compress_level: int = 3,
) -> Dict[str, str]:
    """One-time resumable lossless `.png` + `MTCNN` box cache builder for one FF++ tier.

    Checks `cache_root` first, then `cache_search_dirs` (unzipped folder OR `.tar` archives)
    so pre-built persistent Kaggle caches reuse cleanly without re-decoding videos.
    Enforces `real_frames_per_clip == 5 * fake_frames_per_method` so every actor slot
    pairs `5` REAL frames cleanly with `1` FAKE frame from each of the 5 methods.
    """
    if real_frames_per_clip != len(FAKE_METHODS) * fake_frames_per_method:
        raise ValueError(
            f"real_frames_per_clip ({real_frames_per_clip}) must equal "
            f"5 * fake_frames_per_method ({5 * fake_frames_per_method}) for 1:5 pairing."
        )

    index_paths: Dict[str, str] = {}
    missing_splits: List[str] = []
    for split in splits:
        split_dir = os.path.join(cache_root, tier, split)
        if _is_valid_split_cache(
            split_dir, tier, split, img_size, real_frames_per_clip, fake_frames_per_method
        ):
            print(f"[Cache] Reusing existing cache: tier={tier} split={split}", flush=True)
            index_paths[split] = os.path.join(split_dir, "cache_index.csv")
            continue

        found_csv = _find_prebuilt_split_or_tar(
            search_dirs=cache_search_dirs,
            cache_root=cache_root,
            tier=tier,
            split=split,
            img_size=img_size,
            real_frames_per_clip=real_frames_per_clip,
            fake_frames_per_method=fake_frames_per_method,
        )
        if found_csv is not None:
            index_paths[split] = found_csv
            continue
        missing_splits.append(split)

    if not missing_splits:
        return index_paths

    manifest_path = os.path.join(data_root, tier, "manifest.csv")
    all_rows = load_manifest_rows(manifest_path)
    families = group_actor_families(all_rows, tier=tier)
    extractor = face_extractor or PortraitSafeFaceExtractor()

    real_progress = _evenly_spaced_progress(real_frames_per_clip)
    fake_progress = _evenly_spaced_progress(fake_frames_per_method)
    num_slots = fake_frames_per_method  # 5 Real + 5 Fake (1 per method) per slot

    for split in missing_splits:
        split_dir = os.path.join(cache_root, tier, split)
        final_csv = os.path.join(split_dir, "cache_index.csv")

        os.makedirs(split_dir, exist_ok=True)
        partial_jsonl = os.path.join(split_dir, "partial_actors.jsonl")
        done_actors: Set[str] = set()
        cached_rows: List[Dict[str, object]] = []

        if os.path.isfile(partial_jsonl):
            with open(partial_jsonl, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    done_actors.add(record["actor_id"])
                    cached_rows.extend(record["rows"])

        split_families = [fam for fam in families if fam.split == split]
        total_actors = len(split_families)
        split_start = time.time()
        print(
            f"[Cache] Starting tier={tier} split={split} "
            f"(actors={total_actors}, already_done={len(done_actors)})",
            flush=True,
        )
        for actor_idx, fam in enumerate(split_families, start=1):
            if fam.actor_id in done_actors:
                continue

            actor_rows: List[Dict[str, object]] = []
            real_vid = os.path.join(data_root, fam.real_row["dataset_path"])
            real_samples = _sample_video_frames_by_progress(real_vid, real_progress)

            for r_i, (frame_idx, pil_img) in enumerate(real_samples):
                slot_idx = r_i // len(FAKE_METHODS)
                sub_idx = r_i % len(FAKE_METHODS)
                rel_full = os.path.join("frames", f"{fam.actor_id}_real_s{slot_idx}_{sub_idx}.png")
                rel_face = os.path.join("faces", f"{fam.actor_id}_real_s{slot_idx}_{sub_idx}.png")
                full_png = os.path.join(split_dir, rel_full)
                face_png = os.path.join(split_dir, rel_face)
                has_face, saved_face = _save_lossless_pair(
                    pil_img,
                    extractor,
                    full_png,
                    face_png,
                    img_size,
                    png_compress_level=png_compress_level,
                )
                actor_rows.append(
                    {
                        "sample_uid": f"{tier}_{split}_{fam.actor_id}_real_{r_i}",
                        "tier": tier,
                        "split": split,
                        "actor_id": fam.actor_id,
                        "slot_idx": slot_idx,
                        "class_name": "real",
                        "label": REAL_INDEX,
                        "manipulation_type": "Authentic_YouTube",
                        "frame_idx": frame_idx,
                        "has_face": has_face,
                        "full_png": rel_full.replace("\\", "/"),
                        "face_png": rel_face.replace("\\", "/") if saved_face else "",
                    }
                )

            for method in FAKE_METHODS:
                f_row = fam.fake_rows[method]
                fake_vid = os.path.join(data_root, f_row["dataset_path"])
                fake_samples = _sample_video_frames_by_progress(fake_vid, fake_progress)
                for slot_idx, (frame_idx, pil_img) in enumerate(fake_samples):
                    if slot_idx >= num_slots:
                        continue
                    rel_full = os.path.join("frames", f"{fam.actor_id}_{method}_s{slot_idx}.png")
                    rel_face = os.path.join("faces", f"{fam.actor_id}_{method}_s{slot_idx}.png")
                    full_png = os.path.join(split_dir, rel_full)
                    face_png = os.path.join(split_dir, rel_face)
                    has_face, saved_face = _save_lossless_pair(
                        pil_img,
                        extractor,
                        full_png,
                        face_png,
                        img_size,
                        png_compress_level=png_compress_level,
                    )
                    actor_rows.append(
                        {
                            "sample_uid": f"{tier}_{split}_{fam.actor_id}_{method}_{slot_idx}",
                            "tier": tier,
                            "split": split,
                            "actor_id": fam.actor_id,
                            "slot_idx": slot_idx,
                            "class_name": "fake",
                            "label": FAKE_INDEX,
                            "manipulation_type": method,
                            "frame_idx": frame_idx,
                            "has_face": has_face,
                            "full_png": rel_full.replace("\\", "/"),
                            "face_png": rel_face.replace("\\", "/") if saved_face else "",
                        }
                    )

            # Flush actor progress immediately so even caching survives power/session drops
            with open(partial_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps({"actor_id": fam.actor_id, "rows": actor_rows}) + "\n")
            cached_rows.extend(actor_rows)
            if log_every_n_actors > 0 and (actor_idx % log_every_n_actors == 0 or actor_idx == total_actors):
                elapsed_s = time.time() - split_start
                print(
                    f"[Cache] tier={tier} split={split} | "
                    f"{actor_idx}/{total_actors} actors ({len(cached_rows)} frames) | "
                    f"elapsed={elapsed_s:.1f}s",
                    flush=True,
                )

        _write_csv_atomic(final_csv, CACHE_COLUMNS, cached_rows)
        _write_json_atomic(
            os.path.join(split_dir, "cache_meta.json"),
            {
                "tier": tier,
                "split": split,
                "img_size": img_size,
                "real_frames_per_clip": real_frames_per_clip,
                "fake_frames_per_method": fake_frames_per_method,
                "row_count": len(cached_rows),
                "created_unix": time.time(),
            },
        )
        print(
            f"[Cache] Finished tier={tier} split={split}: {len(cached_rows)} frames indexed.",
            flush=True,
        )
        index_paths[split] = final_csv

    return index_paths


class FFPPStreamDataset(Dataset):
    """Reads cached lossless PNG pairs `(full_image, face_image, has_face, label)`."""

    def __init__(
        self,
        cache_csv_paths: Sequence[str],
        img_size: int = 336,
        return_metadata: bool = False,
    ) -> None:
        self.img_size = img_size
        self.return_metadata = return_metadata
        self.rows: List[Dict[str, str]] = []

        for path in cache_csv_paths:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Cache index CSV missing: {path}")
            base_dir = os.path.dirname(os.path.abspath(path))
            with open(path, "r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    row["_cache_dir"] = base_dir
                    self.rows.append(row)

    @staticmethod
    def resolve_cached_path(row: Dict[str, str], field: str) -> str:
        raw = row.get(field, "")
        if not raw:
            return ""
        if os.path.isabs(raw) or os.path.isfile(raw):
            return raw
        return os.path.join(row["_cache_dir"], raw)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[object, ...]:
        row = self.rows[idx]
        full_path = self.resolve_cached_path(row, "full_png")
        full_img = Image.open(full_path).convert("RGB")
        full_t = pil_to_normalized_tensor(full_img, self.img_size)

        has_face_val = float(row["has_face"])
        face_path = self.resolve_cached_path(row, "face_png")
        if has_face_val > 0.5 and face_path and os.path.isfile(face_path):
            face_img = Image.open(face_path).convert("RGB")
            face_t = pil_to_normalized_tensor(face_img, self.img_size)
            has_face_t = torch.tensor(1.0, dtype=torch.float32)
        else:
            face_t = torch.zeros((3, self.img_size, self.img_size), dtype=torch.float32)
            has_face_t = torch.tensor(0.0, dtype=torch.float32)

        label_t = torch.tensor(int(row["label"]), dtype=torch.long)
        if self.return_metadata:
            return full_t, face_t, has_face_t, label_t, row["tier"], row["manipulation_type"]
        return full_t, face_t, has_face_t, label_t


class ActorMatched1to5BatchSampler(Sampler[List[int]]):
    """Builds exact 5-Real : 5-Fake actor-matched batches with optional 15% tier replay.

    Every slot pairs 5 REAL frames of actor X with 1 FAKE frame from each of X's
    5 manipulation methods so lighting, sharpness, and noise never leak shortcuts.
    Supports deterministic `start_step` skipping for mid-epoch crash recovery AND exact
    `world_size` / `rank` DDP sharding (padding odd lengths cleanly with training replay slots,
    never validation or test data).
    """

    def __init__(
        self,
        rows: Sequence[Dict[str, str]],
        primary_tier: str,
        replay_tiers: Sequence[str] = (),
        replay_ratio: float = 0.15,
        slots_per_batch: int = 1,
        seed: int = 42,
        epoch: int = 0,
        start_step: int = 0,
        world_size: int = 1,
        rank: int = 0,
    ) -> None:
        self.primary_tier = primary_tier
        self.replay_tiers = tuple(replay_tiers)
        self.replay_ratio = float(replay_ratio)
        self.slots_per_batch = max(1, int(slots_per_batch))
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_step = max(0, int(start_step))
        self.world_size = max(1, int(world_size))
        self.rank = int(rank)

        self.primary_slots: List[List[int]] = []
        self.replay_slots: List[List[int]] = []
        self._group_slots(rows)
        if not self.primary_slots:
            raise ValueError(f"No complete 1:5 actor slots found for primary tier '{primary_tier}'.")

        self._cached_epoch = -1
        self._cached_rank_batches: List[List[int]] = []
        self._cached_global_count: int = 0

    def _group_slots(self, rows: Sequence[Dict[str, str]]) -> None:
        buckets: Dict[Tuple[str, str, int], Dict[str, List[int]]] = {}
        for idx, row in enumerate(rows):
            key = (row["tier"], row["actor_id"], int(row["slot_idx"]))
            slot = buckets.setdefault(key, {"real": [], "fake": []})
            if int(row["label"]) == REAL_INDEX:
                slot["real"].append(idx)
            else:
                slot["fake"].append(idx)

        for (tier, _actor, _slot), parts in sorted(buckets.items()):
            # Expect balanced slot (e.g. 5 Real + 5 Fake = 10 items)
            if not parts["real"] or not parts["fake"]:
                continue
            combined = parts["real"] + parts["fake"]
            if tier == self.primary_tier:
                self.primary_slots.append(combined)
            elif tier in self.replay_tiers:
                self.replay_slots.append(combined)

    def set_epoch_and_step(self, epoch: int, start_step: int = 0) -> None:
        self.epoch = int(epoch)
        self.start_step = max(0, int(start_step))

    def _build_epoch_batches(self) -> List[List[int]]:
        if self._cached_epoch == self.epoch and self._cached_rank_batches:
            return self._cached_rank_batches

        rng = random.Random(self.seed + self.epoch)
        prim = list(self.primary_slots)
        rng.shuffle(prim)

        selected_slots = list(prim)
        rep_pool = list(self.replay_slots)
        if rep_pool and self.replay_ratio > 0.0:
            # Keep 15% replay slots of prior tiers alongside 85% current-tier slots
            num_replay = max(1, int(round(len(prim) * self.replay_ratio / (1.0 - self.replay_ratio))))
            chosen_replay = [rep_pool[rng.randrange(len(rep_pool))] for _ in range(num_replay)]
            selected_slots.extend(chosen_replay)
            # Keep identical order for slots [0..N-1] vs single-GPU resume before any DDP pad
            rng.shuffle(selected_slots)

        batches: List[List[int]] = []
        for i in range(0, len(selected_slots), self.slots_per_batch):
            chunk = selected_slots[i : i + self.slots_per_batch]
            flat = [idx for slot in chunk for idx in slot]
            batches.append(flat)

        # Make total batch count cleanly divisible across DDP ranks without val/test leakage:
        # append training-only replay slots (or training batches) at the tail so pre-resume
        # batch order stays 100% intact for single-GPU -> DDP transitions.
        if self.world_size > 1 and (len(batches) % self.world_size) != 0:
            rem = self.world_size - (len(batches) % self.world_size)
            if rep_pool and self.slots_per_batch == 1:
                for _ in range(rem):
                    batches.append(rep_pool[rng.randrange(len(rep_pool))])
            else:
                for idx in range(rem):
                    batches.append(batches[idx % len(batches)])

        self._cached_global_count = len(batches)
        rank_batches = (
            batches[self.rank :: self.world_size] if self.world_size > 1 else batches
        )
        self._cached_epoch = self.epoch
        self._cached_rank_batches = rank_batches
        return rank_batches

    @property
    def global_num_batches(self) -> int:
        self._build_epoch_batches()
        return self._cached_global_count

    def __len__(self) -> int:
        return len(self._build_epoch_batches())

    def __iter__(self) -> Iterable[List[int]]:
        rank_batches = self._build_epoch_batches()
        for batch in rank_batches[self.start_step :]:
            yield batch
