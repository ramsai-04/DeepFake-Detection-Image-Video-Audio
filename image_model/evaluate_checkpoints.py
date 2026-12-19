"""Calibrated Checkpoint Evaluation & Lightweight Report Bundler for FF++.

Evaluates saved curriculum checkpoints (`best_c0.pth`, `best_c23.pth`,
`best_c40.pth`, `latest_recovery.pth`) across `c0`, `c23`, and `c40` with:
1. Fixed `0.5` cutoff metrics (baseline).
2. Leak-free Per-Tier Validation EER threshold (`tau_eer`, Ref paper 2 Section 3.1).
3. Leak-free Pooled Validation EER threshold (`tau_pooled` across all 3 tiers).
4. Per-manipulation-method breakdown (`Deepfakes`, `Face2Face`, `FaceSwap`,
   `NeuralTextures`, `FaceShifter`).
5. Lightweight `report_bundle.zip` containing only JSON reports, summary table,
   and Grad-CAM visualizations (excluding large `.pth` weights).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ffpp_kaggle_trainer import (
    DistributedContext,
    TRAIN_CONFIG,
    _barrier,
    _broadcast_json_obj,
    _is_main,
    _resolve_dataloader_workers,
    atomic_json_save,
    cleanup_distributed,
    collect_tier_predictions,
    export_tier_gradcams,
    find_eer_threshold,
    score_predictions,
    setup_distributed,
)
from ffpp_stream_builder import audit_zero_actor_leakage, build_lossless_tier_cache
from image_deepfake_model import DualViewDeepfakeDetector, configure_local_safety


DEFAULT_CHECKPOINTS: Tuple[str, ...] = (
    "best_c0.pth",
    "best_c23.pth",
    "best_c40.pth",
    "latest_recovery.pth",
)


def _format_history_peaks(history: Sequence[Dict[str, object]], tiers: Sequence[str]) -> List[str]:
    """Summarize best validation epoch observed per tier from `history.json`."""
    lines = ["=== Peak Validation Epochs (from history.json) ==="]
    for tier in tiers:
        best_auc = -1.0
        best_rec: Optional[Dict[str, object]] = None
        for entry in history:
            if entry.get("tier") != tier:
                continue
            val = entry.get("val", {})
            if not isinstance(val, dict) or tier not in val:
                continue
            overall = val[tier].get("overall", {})  # type: ignore[union-attr]
            auc = float(overall.get("roc_auc", -1.0))
            if auc > best_auc:
                best_auc = auc
                best_rec = entry
        if best_rec is None:
            lines.append(f"  {tier}: no validation entries recorded")
            continue
        ep_num = int(best_rec.get("epoch", 0)) + 1
        ov = best_rec["val"][tier]["overall"]  # type: ignore[index]
        lines.append(
            f"  {tier} (best Ep {ep_num}): acc={float(ov['accuracy']):.4f} "
            f"auc={float(ov['roc_auc']):.4f} eer={float(ov['eer']):.4f}"
        )
    return lines


def _format_eval_summary(
    report: Dict[str, object],
    tiers: Sequence[str],
) -> str:
    """Build a human-readable comparison table across all evaluated checkpoints."""
    lines: List[str] = []
    history = report.get("training_history_summary", [])
    if isinstance(history, list) and history:
        lines.extend(str(x) for x in history)
        lines.append("")

    checkpoints: Dict[str, Dict[str, object]] = report.get("checkpoints", {})  # type: ignore[assignment]
    for ckpt_name, c_data in checkpoints.items():
        tau_pooled = float(c_data["pooled_val_eer_threshold"])  # type: ignore[arg-type]
        lines.append(f"=== Checkpoint: {ckpt_name} (pooled Val-EER tau = {tau_pooled:.4f}) ===")
        per_tier: Dict[str, Dict[str, object]] = c_data["tiers"]  # type: ignore[assignment]
        for t in tiers:
            if t not in per_tier:
                continue
            td = per_tier[t]
            tau_t = float(td["val_eer_threshold"])  # type: ignore[arg-type]
            m05 = td["test_at_05"]["overall"]  # type: ignore[index]
            mt = td["test_at_val_tier_eer"]["overall"]  # type: ignore[index]
            mp = td["test_at_val_pooled_eer"]["overall"]  # type: ignore[index]
            lines.append(
                f"  [{t}] AUC={float(m05['roc_auc']):.4f} EER={float(m05['eer']):.4f} | "
                f"Acc@0.5={float(m05['accuracy']):.4f} (R:{float(m05['real_recall']):.3f}/F:{float(m05['fake_recall']):.3f}) | "
                f"Acc@ValTier({tau_t:.3f})={float(mt['accuracy']):.4f} (R:{float(mt['real_recall']):.3f}/F:{float(mt['fake_recall']):.3f}) | "
                f"Acc@Pooled({tau_pooled:.3f})={float(mp['accuracy']):.4f}"
            )
            pm = td["test_at_val_tier_eer"].get("per_method", {})  # type: ignore[attr-defined]
            if isinstance(pm, dict) and pm:
                method_str = ", ".join(
                    f"{m}: auc={float(pm[m]['roc_auc']):.3f} acc={float(pm[m]['accuracy']):.3f}"
                    for m in pm
                )
                lines.append(f"       Per-method (@ValTier): {method_str}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _copy_if_exists(src: str, dst: str) -> bool:
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _pack_report_bundle(run_dir: str, out_dir: str, bundle_zip_path: str) -> None:
    """Package JSON reports, summaries, and Grad-CAM images into a small downloadable `.zip`."""
    stage_dir = os.path.join(out_dir, "report_bundle")
    if os.path.isdir(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)

    for fname in (
        "calibrated_eval_report.json",
        "eval_summary.txt",
    ):
        _copy_if_exists(os.path.join(out_dir, fname), os.path.join(stage_dir, fname))

    for fname in (
        "final_test_report.json",
        "history.json",
        "leakage_audit.json",
        "latest_recovery_meta.json",
    ):
        _copy_if_exists(os.path.join(run_dir, fname), os.path.join(stage_dir, fname))

    for cam_folder_src, cam_folder_name in (
        (os.path.join(run_dir, "gradcam_samples"), "gradcam_samples_run5_final"),
        (os.path.join(out_dir, "best_c40_gradcam_samples"), "best_c40_gradcam_samples"),
    ):
        if os.path.isdir(cam_folder_src):
            shutil.copytree(
                cam_folder_src,
                os.path.join(stage_dir, cam_folder_name),
                dirs_exist_ok=True,
            )

    with zipfile.ZipFile(bundle_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(stage_dir):
            for fname in sorted(files):
                abs_p = os.path.join(root, fname)
                rel_p = os.path.relpath(abs_p, stage_dir)
                zf.write(abs_p, arcname=rel_p)


def evaluate_saved_checkpoints(
    run_dir: str,
    data_root: str,
    cache_root: str = str(TRAIN_CONFIG["cache_root"]),
    cache_search_dirs: Optional[Sequence[str]] = None,
    out_dir: str = "/kaggle/working/eval_output",
    checkpoint_names: Sequence[str] = DEFAULT_CHECKPOINTS,
    tiers: Sequence[str] = ("c0", "c23", "c40"),
    frames_per_tier: Optional[Dict[str, Tuple[int, int]]] = None,
    batch_size: int = 32,
    export_best_c40_gradcam: bool = False,
    gradcam_samples_per_tier: int = 6,
    pack_bundle: bool = True,
    pretrained_backbone: bool = True,
    ddp_timeout_minutes: int = 180,
) -> Dict[str, object]:
    """Evaluate & calibrate saved checkpoints across all tiers using 1 or N GPUs."""
    dctx = setup_distributed(timeout_minutes=ddp_timeout_minutes)
    try:
        return _evaluate_saved_checkpoints_impl(
            run_dir=run_dir,
            data_root=data_root,
            cache_root=cache_root,
            cache_search_dirs=list(cache_search_dirs or TRAIN_CONFIG["cache_search_dirs"]),  # type: ignore[arg-type]
            out_dir=out_dir,
            checkpoint_names=checkpoint_names,
            tiers=list(tiers),
            frames_per_tier=frames_per_tier or dict(TRAIN_CONFIG["frames_per_tier"]),  # type: ignore[arg-type]
            batch_size=batch_size,
            export_best_c40_gradcam=export_best_c40_gradcam,
            gradcam_samples_per_tier=gradcam_samples_per_tier,
            pack_bundle=pack_bundle,
            pretrained_backbone=pretrained_backbone,
            dctx=dctx,
        )
    finally:
        cleanup_distributed(dctx)


def _evaluate_saved_checkpoints_impl(
    run_dir: str,
    data_root: str,
    cache_root: str,
    cache_search_dirs: Sequence[str],
    out_dir: str,
    checkpoint_names: Sequence[str],
    tiers: List[str],
    frames_per_tier: Dict[str, Tuple[int, int]],
    batch_size: int,
    export_best_c40_gradcam: bool,
    gradcam_samples_per_tier: int,
    pack_bundle: bool,
    pretrained_backbone: bool,
    dctx: DistributedContext,
) -> Dict[str, object]:
    t_start = time.time()
    if _is_main(dctx):
        os.makedirs(out_dir, exist_ok=True)
    _barrier(dctx)

    visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible_gpus > dctx.local_rank:
        device = torch.device(f"cuda:{dctx.local_rank}")
    else:
        device = torch.device("cpu")
        configure_local_safety(num_threads=2 if not dctx.is_distributed else 1)

    if _is_main(dctx):
        leakage = audit_zero_actor_leakage(data_root, tiers=tiers)
        print(f"[Eval] Leakage audit: {leakage['status']} | world_size={dctx.world_size}", flush=True)
    _barrier(dctx)

    # Resolve existing checkpoints cleanly in deterministic order
    existing_ckpts: List[Tuple[str, str]] = []
    for name in checkpoint_names:
        p = name if os.path.isabs(name) else os.path.join(run_dir, name)
        if os.path.isfile(p):
            existing_ckpts.append((os.path.basename(p), p))
        elif _is_main(dctx):
            print(f"[Eval] Skipping missing checkpoint: {p}", flush=True)

    if not existing_ckpts:
        raise FileNotFoundError(f"No checkpoints found in {run_dir} matching {list(checkpoint_names)}")

    # Read checkpoint geometry before resolving/validating image caches
    first_meta_ckpt = torch.load(existing_ckpts[0][1], map_location="cpu", weights_only=True)
    img_size = int(first_meta_ckpt.get("img_size", TRAIN_CONFIG["img_size"]))
    effort_rank = int(first_meta_ckpt.get("effort_residual_rank", TRAIN_CONFIG["effort_residual_rank"]))
    num_spots = int(first_meta_ckpt.get("num_spots", TRAIN_CONFIG["num_spots"]))
    del first_meta_ckpt

    # Prepare val & test caches once on Rank 0, then share CSV paths
    tier_caches: Dict[str, Dict[str, str]] = {t: {} for t in tiers}
    for t in tiers:
        if _is_main(dctx):
            r_cnt, f_cnt = frames_per_tier[t]
            built = build_lossless_tier_cache(
                data_root=data_root,
                cache_root=cache_root,
                tier=t,
                real_frames_per_clip=r_cnt,
                fake_frames_per_method=f_cnt,
                img_size=img_size,
                splits=("val", "test"),
                face_extractor=None,
                cache_search_dirs=list(cache_search_dirs),
                png_compress_level=int(TRAIN_CONFIG["png_compress_level"]),
            )
        else:
            built = {}
        _barrier(dctx)
        synced = _broadcast_json_obj(built, device=device, dctx=dctx)
        assert isinstance(synced, dict)
        tier_caches[t].update({str(k): str(v) for k, v in synced.items()})

    if _is_main(dctx):
        print(
            f"[Eval] Initializing DualViewDeepfakeDetector (img_size={img_size}, "
            f"effort_rank={effort_rank}, num_spots={num_spots})",
            flush=True,
        )
    model = DualViewDeepfakeDetector(
        pretrained_backbone=pretrained_backbone,
        img_size=img_size,
        effort_residual_rank=effort_rank,
        num_spots=num_spots,
        use_grad_checkpointing=False,
    ).to(device)
    model.eval()

    safe_workers, safe_pin = _resolve_dataloader_workers("auto", dctx, device)

    history_summary: List[str] = []
    hist_path = os.path.join(run_dir, "history.json")
    if _is_main(dctx) and os.path.isfile(hist_path):
        with open(hist_path, "r", encoding="utf-8") as f:
            hist_data = json.load(f)
        if isinstance(hist_data, list):
            history_summary = _format_history_peaks(hist_data, tiers=tiers)

    ckpt_reports: Dict[str, object] = {}
    for ckpt_name, ckpt_path in existing_ckpts:
        ckpt_data = torch.load(ckpt_path, map_location=device, weights_only=True)
        ckpt_epoch = ckpt_data.get("epoch")
        ckpt_tier = ckpt_data.get("tier")
        model.load_state_dict(ckpt_data["model_state_dict"], strict=True)
        del ckpt_data
        model.eval()
        _barrier(dctx)

        if _is_main(dctx):
            print(f"[Eval] Running val calibration + test eval for {ckpt_name}...", flush=True)

        pooled_val_true: List[np.ndarray] = []
        pooled_val_probs: List[np.ndarray] = []
        cached_test: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
        tier_entries: Dict[str, Dict[str, object]] = {}

        for t in tiers:
            val_true, val_probs, val_methods = collect_tier_predictions(
                model=model,
                cache_csv=tier_caches[t]["val"],
                img_size=img_size,
                device=device,
                batch_size=batch_size,
                dctx=dctx,
                num_workers=safe_workers,
                pin_memory=safe_pin,
            )
            test_true, test_probs, test_methods = collect_tier_predictions(
                model=model,
                cache_csv=tier_caches[t]["test"],
                img_size=img_size,
                device=device,
                batch_size=batch_size,
                dctx=dctx,
                num_workers=safe_workers,
                pin_memory=safe_pin,
            )

            if _is_main(dctx):
                tau_tier = find_eer_threshold(val_true, val_probs)
                pooled_val_true.append(val_true)
                pooled_val_probs.append(val_probs)
                cached_test[t] = (test_true, test_probs, test_methods)
                tier_entries[t] = {
                    "val_eer_threshold": tau_tier,
                    "val_at_05": score_predictions(val_true, val_probs, val_methods, threshold=0.5),
                    "val_at_eer": score_predictions(val_true, val_probs, val_methods, threshold=tau_tier),
                    "test_at_05": score_predictions(test_true, test_probs, test_methods, threshold=0.5),
                    "test_at_val_tier_eer": score_predictions(
                        test_true, test_probs, test_methods, threshold=tau_tier
                    ),
                }

        if _is_main(dctx):
            all_val_true = np.concatenate(pooled_val_true)
            all_val_probs = np.concatenate(pooled_val_probs)
            tau_pooled = find_eer_threshold(all_val_true, all_val_probs)
            for t in tiers:
                test_true, test_probs, test_methods = cached_test[t]
                tier_entries[t]["test_at_val_pooled_eer"] = score_predictions(
                    test_true, test_probs, test_methods, threshold=tau_pooled
                )
            ckpt_reports[ckpt_name] = {
                "checkpoint_epoch": ckpt_epoch,
                "checkpoint_tier": ckpt_tier,
                "pooled_val_eer_threshold": tau_pooled,
                "tiers": tier_entries,
            }

            if export_best_c40_gradcam and ckpt_name == "best_c40.pth":
                print("[Eval] Exporting Grad-CAM samples for best_c40.pth...", flush=True)
                for t in tiers:
                    export_tier_gradcams(
                        model=model,
                        cache_csv=tier_caches[t]["test"],
                        out_dir=os.path.join(out_dir, "best_c40_gradcam_samples", t),
                        device=device,
                        max_samples=gradcam_samples_per_tier,
                    )
        _barrier(dctx)

    final_payload: Dict[str, object] = {
        "run_dir": run_dir,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "training_history_summary": history_summary,
        "checkpoints": ckpt_reports,
    }

    if _is_main(dctx):
        atomic_json_save(os.path.join(out_dir, "calibrated_eval_report.json"), final_payload)
        summary_text = _format_eval_summary(final_payload, tiers=tiers)
        summary_path = os.path.join(out_dir, "eval_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(summary_text)
        print("\n" + summary_text, flush=True)

        if pack_bundle:
            bundle_zip = os.path.join(out_dir, "report_bundle.zip")
            _pack_report_bundle(run_dir=run_dir, out_dir=out_dir, bundle_zip_path=bundle_zip)
            size_mb = os.path.getsize(bundle_zip) / (1024.0 ** 2)
            print(f"[Eval] Packed lightweight bundle: {bundle_zip} ({size_mb:.2f} MiB)", flush=True)
    _barrier(dctx)
    return final_payload


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate and evaluate saved FF++ checkpoints.")
    parser.add_argument("--run-dir", required=True, help="Run 5 ffpp_run folder containing .pth files")
    parser.add_argument("--data-root", required=True, help="Path to FF++ Gold Standard dataset")
    parser.add_argument("--cache-root", default=str(TRAIN_CONFIG["cache_root"]))
    parser.add_argument(
        "--cache-search-dirs", nargs="*", default=list(TRAIN_CONFIG["cache_search_dirs"])  # type: ignore[arg-type]
    )
    parser.add_argument("--out-dir", default="/kaggle/working/eval_output")
    parser.add_argument("--checkpoints", nargs="*", default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--tiers", nargs="*", default=["c0", "c23", "c40"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--export-best-c40-gradcam", action="store_true")
    parser.add_argument("--gradcam-samples", type=int, default=6)
    parser.add_argument("--no-pack-bundle", action="store_true")
    parser.add_argument("--no-pretrained-init", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    evaluate_saved_checkpoints(
        run_dir=args.run_dir,
        data_root=args.data_root,
        cache_root=args.cache_root,
        cache_search_dirs=args.cache_search_dirs,
        out_dir=args.out_dir,
        checkpoint_names=args.checkpoints,
        tiers=args.tiers,
        batch_size=args.batch_size,
        export_best_c40_gradcam=args.export_best_c40_gradcam,
        gradcam_samples_per_tier=args.gradcam_samples,
        pack_bundle=not args.no_pack_bundle,
        pretrained_backbone=not args.no_pretrained_init,
    )
