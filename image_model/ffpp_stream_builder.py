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
    """Decode frames at normalized `[0.08 .. 0.92]` timestamps safely using OpenCV."""
    if cv2 is None:
        raise ImportError("opencv-python is required on Kaggle to decode .mp4 videos.")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            raise RuntimeError(f"Video reports 0 frames: {video_path}")

        results: List[Tuple[int, Image.Image]] = []
        for p in progress_points:
            target_idx = max(0, min(total_frames - 1, int(round(p * (total_frames - 1)))))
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
            results.append((chosen_idx, Image.fromarray(frame_rgb)))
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
) -> Tuple[float, str]:
    """Save lossless `336x336` full PNG and primary portrait-safe face crop PNG."""
    os.makedirs(os.path.dirname(full_out_path), exist_ok=True)
    full_resized = pil_frame.convert("RGB").resize((img_size, img_size), Image.Resampling.BICUBIC)
    full_tmp = full_out_path + ".tmp.png"
    full_resized.save(full_tmp, format="PNG", compress_level=1)
    os.replace(full_tmp, full_out_path)

    faces = face_extractor.extract_valid_faces(pil_frame)
    if not faces:
        return 0.0, ""

    face_resized = faces[0].crop_image.convert("RGB").resize(
        (img_size, img_size), Image.Resampling.BICUBIC
    )
    os.makedirs(os.path.dirname(face_out_path), exist_ok=True)
    face_tmp = face_out_path + ".tmp.png"
    face_resized.save(face_tmp, format="PNG", compress_level=1)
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
) -> Dict[str, str]:
    """One-time resumable lossless `.png` + `MTCNN` box cache builder for one FF++ tier.

    Enforces `real_frames_per_clip == 5 * fake_frames_per_method` so every actor slot
    pairs `5` REAL frames cleanly with `1` FAKE frame from each of the 5 methods.
    """
    if real_frames_per_clip != len(FAKE_METHODS) * fake_frames_per_method:
        raise ValueError(
            f"real_frames_per_clip ({real_frames_per_clip}) must equal "
            f"5 * fake_frames_per_method ({5 * fake_frames_per_method}) for 1:5 pairing."
        )

    manifest_path = os.path.join(data_root, tier, "manifest.csv")
    all_rows = load_manifest_rows(manifest_path)
    families = group_actor_families(all_rows, tier=tier)
    extractor = face_extractor or PortraitSafeFaceExtractor()

    real_progress = _evenly_spaced_progress(real_frames_per_clip)
    fake_progress = _evenly_spaced_progress(fake_frames_per_method)
    num_slots = fake_frames_per_method  # 5 Real + 5 Fake (1 per method) per slot

    index_paths: Dict[str, str] = {}
    for split in splits:
        split_dir = os.path.join(cache_root, tier, split)
        final_csv = os.path.join(split_dir, "cache_index.csv")
        if os.path.isfile(final_csv):
            print(f"[Cache] Reusing existing cache: tier={tier} split={split}", flush=True)
            index_paths[split] = final_csv
            continue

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
                    pil_img, extractor, full_png, face_png, img_size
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
                        pil_img, extractor, full_png, face_png, img_size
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
    Supports deterministic `start_step` skipping for mid-epoch crash recovery.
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
    ) -> None:
        self.primary_tier = primary_tier
        self.replay_tiers = tuple(replay_tiers)
        self.replay_ratio = float(replay_ratio)
        self.slots_per_batch = max(1, int(slots_per_batch))
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_step = max(0, int(start_step))

        self.primary_slots: List[List[int]] = []
        self.replay_slots: List[List[int]] = []
        self._group_slots(rows)
        if not self.primary_slots:
            raise ValueError(f"No complete 1:5 actor slots found for primary tier '{primary_tier}'.")

        self._cached_epoch = -1
        self._cached_batches: List[List[int]] = []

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
        if self._cached_epoch == self.epoch and self._cached_batches:
            return self._cached_batches

        rng = random.Random(self.seed + self.epoch)
        prim = list(self.primary_slots)
        rng.shuffle(prim)

        selected_slots = list(prim)
        if self.replay_slots and self.replay_ratio > 0.0:
            # Keep 15% replay slots of prior tiers alongside 85% current-tier slots
            num_replay = max(1, int(round(len(prim) * self.replay_ratio / (1.0 - self.replay_ratio))))
            rep_pool = list(self.replay_slots)
            chosen_replay = [rep_pool[rng.randrange(len(rep_pool))] for _ in range(num_replay)]
            selected_slots.extend(chosen_replay)
            rng.shuffle(selected_slots)

        batches: List[List[int]] = []
        for i in range(0, len(selected_slots), self.slots_per_batch):
            chunk = selected_slots[i : i + self.slots_per_batch]
            flat = [idx for slot in chunk for idx in slot]
            batches.append(flat)

        self._cached_epoch = self.epoch
        self._cached_batches = batches
        return batches

    def __len__(self) -> int:
        return len(self._build_epoch_batches())

    def __iter__(self) -> Iterable[List[int]]:
        batches = self._build_epoch_batches()
        for batch in batches[self.start_step :]:
            yield batch
