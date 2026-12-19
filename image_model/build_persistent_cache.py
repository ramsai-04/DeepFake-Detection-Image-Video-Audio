"""One-Time Lossless Cache Builder & `.tar` Exporter for Kaggle FF++ Runs.

Builds lossless `336x336` full-frame and portrait-safe `MTCNN` face-crop PNG caches in
`/kaggle/tmp/ffpp_cache` (away from `/kaggle/working/`'s 500-file limit) and packs each
completed tier into a single uncompressed archive (`ffpp_cache_c0.tar`, `ffpp_cache_c23.tar`,
`ffpp_cache_c40.tar`).

How this saves ~2.4 hours per Kaggle training run:
1. Attach your Kaggle Dataset output (`ffpp-lossless-cache`, set Private) to `Image_Model`.
2. `ffpp_kaggle_trainer.py` automatically detects those `.tar` files under `/kaggle/input`,
   unpacks them into `/kaggle/tmp/ffpp_cache` in ~30-60 seconds, and starts training immediately
   instead of re-decoding `.mp4` videos and running `MTCNN` for 2+ hours every session.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ffpp_stream_builder import (
    TIERS,
    audit_zero_actor_leakage,
    build_lossless_tier_cache,
    pack_tier_cache_tar,
)
from image_deepfake_model import PortraitSafeFaceExtractor, configure_local_safety


DEFAULT_FRAMES_PER_TIER: Dict[str, Tuple[int, int]] = {
    "c0": (25, 5),
    "c23": (15, 3),
    "c40": (15, 3),
}


def _upload_private_dataset(tar_dir: str, dataset_slug: str, message: str) -> None:
    """Create or update a Private Kaggle Dataset containing only `.tar` cache archives."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secrets = UserSecretsClient()
        os.environ["KAGGLE_USERNAME"] = secrets.get_secret("KAGGLE_USERNAME")
        os.environ["KAGGLE_KEY"] = secrets.get_secret("KAGGLE_KEY")
    except Exception:
        pass

    if not (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) and not os.path.isfile(
        os.path.expanduser("~/.kaggle/kaggle.json")
    ):
        print("[CacheBuilder] No Kaggle credentials found; skipping API upload.", flush=True)
        return

    meta_path = os.path.join(tar_dir, "dataset-metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "title": dataset_slug.split("/")[-1],
                "id": dataset_slug,
                "licenses": [{"name": "CC0-1.0"}],
                "isPrivate": True,
            },
            f,
            indent=2,
        )

    ver_proc = subprocess.run(
        ["kaggle", "datasets", "version", "-p", tar_dir, "-m", message, "-q"],
        check=False,
    )
    if ver_proc.returncode != 0:
        subprocess.run(["kaggle", "datasets", "create", "-p", tar_dir, "-q"], check=False)


def build_and_pack_caches(
    data_root: str,
    cache_root: str,
    tar_out_dir: str,
    tiers: Sequence[str] = TIERS,
    splits: Sequence[str] = ("train", "val", "test"),
    img_size: int = 336,
    png_compress_level: int = 3,
    upload_dataset_slug: Optional[str] = None,
) -> List[str]:
    """Build verified lossless caches in `cache_root` and pack one `.tar` per tier."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        configure_local_safety(num_threads=2)

    leakage = audit_zero_actor_leakage(data_root, tiers=tiers)
    print(f"[CacheBuilder] Leakage check: {leakage['status']} | device={device}", flush=True)

    extractor = PortraitSafeFaceExtractor(device=device)
    os.makedirs(tar_out_dir, exist_ok=True)
    created_tars: List[str] = []

    for tier in tiers:
        real_cnt, fake_cnt = DEFAULT_FRAMES_PER_TIER[tier]
        build_lossless_tier_cache(
            data_root=data_root,
            cache_root=cache_root,
            tier=tier,
            real_frames_per_clip=real_cnt,
            fake_frames_per_method=fake_cnt,
            img_size=img_size,
            splits=splits,
            face_extractor=extractor,
            png_compress_level=png_compress_level,
        )
        tar_path = os.path.join(tar_out_dir, f"ffpp_cache_{tier}.tar")
        try:
            free_gb = shutil.disk_usage(tar_out_dir).free / (1024.0 ** 3)
            if free_gb < 2.5:
                print(
                    f"[CacheBuilder] Skipping {tar_path}: only {free_gb:.2f} GiB free in {tar_out_dir}.",
                    flush=True,
                )
                continue
        except OSError:
            pass
        packed = pack_tier_cache_tar(
            cache_root=cache_root,
            tier=tier,
            out_tar_path=tar_path,
            splits=splits,
        )
        if packed:
            created_tars.append(packed)

    if upload_dataset_slug and created_tars:
        _upload_private_dataset(
            tar_dir=tar_out_dir,
            dataset_slug=upload_dataset_slug,
            message="Update lossless FF++ PNG cache archives",
        )
    return created_tars


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build persistent `.tar` FF++ image caches")
    parser.add_argument(
        "--data-root",
        default="/kaggle/input/ffpp-c0-gold-standard-benchmark",
        help="Path to FF++ Gold Standard dataset",
    )
    parser.add_argument(
        "--cache-root",
        default="/kaggle/tmp/ffpp_cache",
        help="Scratch folder holding raw PNGs (outside /kaggle/working)",
    )
    parser.add_argument(
        "--tar-out-dir",
        default="/kaggle/working",
        help="Output folder for single-file `.tar` archives (3 files total <= 500-file limit)",
    )
    parser.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--img-size", type=int, default=336)
    parser.add_argument("--png-compress-level", type=int, default=3)
    parser.add_argument("--upload-dataset-slug", default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    tars = build_and_pack_caches(
        data_root=args.data_root,
        cache_root=args.cache_root,
        tar_out_dir=args.tar_out_dir,
        tiers=args.tiers,
        splits=args.splits,
        img_size=args.img_size,
        png_compress_level=args.png_compress_level,
        upload_dataset_slug=args.upload_dataset_slug,
    )
    print(f"[CacheBuilder] Done. Archives ready: {tars}", flush=True)
