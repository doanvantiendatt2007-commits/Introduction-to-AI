import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.config import PLAYER_FAR, PLAYER_NEAR
from badminton_bev.dataset_schema import FrameAnnotation, MatchAnnotationFile
from badminton_bev.heatmap import (
    accumulate_activity_heatmap,
    extract_peak_meter,
    render_heatmap_on_court,
)
from badminton_bev.losses import BEVHeatmapLoss
from badminton_bev.metrics import EvaluationReport, GroupMetrics, evaluate_predictions
from badminton_bev.models.bev_net import BadmintonBEVNetV3
from badminton_bev.plotting import (
    plot_model_comparison_bars,
    plot_qualitative_grid,
    plot_training_curves,
)
from badminton_bev.torch_dataset import BadmintonBEVDatasetV1, IMAGENET_MEAN, IMAGENET_STD


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_v3_model(variant: str, pretrained: bool, dropout: float) -> BadmintonBEVNetV3:
    if variant == "v3a":
        return BadmintonBEVNetV3(
            pretrained=pretrained, use_coordconv=True, use_cross_attn=False, dropout=dropout
        )
    if variant == "v3b":
        return BadmintonBEVNetV3(
            pretrained=pretrained, use_coordconv=True, use_cross_attn=True, dropout=dropout
        )
    raise ValueError(f"Unknown variant: {variant}")


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    dataset: BadmintonBEVDatasetV1,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[int, np.ndarray], float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    prob_map: Dict[int, np.ndarray] = {}
    total_sec = 0.0
    n_frames = 0

    for batch in loader:
        imgs = batch["image"].to(device)
        t0 = time.perf_counter()
        probs = torch.sigmoid(model(imgs)).cpu().numpy()
        total_sec += time.perf_counter() - t0
        n_frames += imgs.shape[0]
        f_idxs = batch["frame_idx"].numpy()
        for i in range(imgs.shape[0]):
            prob_map[int(f_idxs[i])] = probs[i]

    fps = n_frames / max(1e-6, total_sec)
    return prob_map, fps


def evaluate_from_probs(
    prob_map: Dict[int, np.ndarray],
    gt_frames: List[FrameAnnotation],
    model_name: str,
    fps: float,
    peak_threshold: float,
) -> Tuple[EvaluationReport, List[Tuple[float, float]], List[Tuple[float, float]]]:
    preds: Dict[int, Dict[str, Optional[Tuple[float, float]]]] = {}
    near_pts, far_pts = [], []
    for f_idx, prob in prob_map.items():
        nm, _ = extract_peak_meter(prob[0], threshold=peak_threshold)
        fm, _ = extract_peak_meter(prob[1], threshold=peak_threshold)
        preds[f_idx] = {PLAYER_NEAR: nm, PLAYER_FAR: fm}
        if nm is not None:
            near_pts.append(nm)
        if fm is not None:
            far_pts.append(fm)

    rep = evaluate_predictions(gt_frames, preds, model_name=model_name, fps=fps)
    return rep, near_pts, far_pts


def select_best_threshold_on_val(
    prob_map: Dict[int, np.ndarray],
    val_gt_frames: List[FrameAnnotation],
    fps: float,
) -> Tuple[float, EvaluationReport]:
    best_th = 0.15
    best_rep: Optional[EvaluationReport] = None
    best_key = (-1.0, -9999.0)

    for th in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        rep, _, _ = evaluate_from_probs(prob_map, val_gt_frames, "Val-Calib", fps, th)
        mpe = rep.overall.mpe_cm if rep.overall.mpe_cm is not None else 999.0
        key = (rep.overall.pck_05m_pct, -mpe)
        if key > best_key:
            best_key = key
            best_th = th
            best_rep = rep
    assert best_rep is not None
    return best_th, best_rep


def collect_visual_samples(
    dataset: BadmintonBEVDatasetV1,
    prob_map: Dict[int, np.ndarray],
    peak_threshold: float,
    n_samples: int = 6,
) -> List[dict]:
    visuals = []
    if len(dataset) == 0:
        return visuals
    pick_idxs = np.linspace(0, len(dataset) - 1, num=min(n_samples, len(dataset)), dtype=int)
    for idx in pick_idxs:
        it = dataset[int(idx)]
        fr_ann = dataset.items[int(idx)].frame_ann
        prob = prob_map[fr_ann.frame_idx]
        nm, _ = extract_peak_meter(prob[0], threshold=peak_threshold)
        fm, _ = extract_peak_meter(prob[1], threshold=peak_threshold)
        gt_n = fr_ann.near.bev_m if (fr_ann.near and fr_ann.near.bev_m) else None
        gt_f = fr_ann.far.bev_m if (fr_ann.far and fr_ann.far.bev_m) else None

        errs = []
        for g, p, lbl in ((gt_n, nm, "N"), (gt_f, fm, "F")):
            if g is not None and p is not None:
                errs.append(f"{lbl}:{np.hypot(g[0]-p[0], g[1]-p[1])*100.0:.0f}cm")
            elif g is not None:
                errs.append(f"{lbl}:MISS")

        img_np = it["image"].numpy().transpose(1, 2, 0)
        img_rgb = np.clip((img_np * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
        tags = {p.action_tag for p in (fr_ann.near, fr_ann.far) if p is not None}
        visuals.append({
            "frame_idx": fr_ann.frame_idx,
            "img_rgb": img_rgb,
            "pred_hm": prob,
            "gt_m": (gt_n, gt_f),
            "pred_m": (nm, fm),
            "tag_str": "/".join(sorted(tags)),
            "err_str": " | ".join(errs),
        })
    return visuals


def run_sanity_check(args, device: torch.device) -> None:
    print(f"=== OVERFIT SANITY CHECK {args.variant.upper()} (32 images) ===")
    train_jsons = [
        p for p in sorted(Path(args.processed_dir).glob("*.json"))
        if MatchAnnotationFile.load(p).split == "train"
    ]
    full_manual = BadmintonBEVDatasetV1(
        train_jsons, cache_dir=args.cache_dir, augment=False, manual_only=True
    )
    n_sub = min(32, len(full_manual))
    sub_indices = list(range(n_sub))
    sub_ds = Subset(full_manual, sub_indices)
    sub_gt = [full_manual.items[i].frame_ann for i in sub_indices]

    model = build_v3_model(args.variant, pretrained=not args.no_pretrained, dropout=0.0).to(device)
    criterion = BEVHeatmapLoss(coord_weight=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.0)
    loader = DataLoader(sub_ds, batch_size=16, shuffle=True, num_workers=0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.sanity_epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            optimizer.zero_grad()
            logits = model(batch["image"].to(device))
            loss, _ = criterion(
                logits, batch["heatmap"].to(device), batch["xy_px"].to(device), batch["weights"].to(device)
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        avg_loss = float(np.mean(losses))
        if epoch % 5 == 0 or epoch == args.sanity_epochs:
            model.eval()
            preds = {}
            with torch.no_grad():
                for i in sub_indices:
                    it = full_manual[i]
                    prob = torch.sigmoid(model(it["image"].unsqueeze(0).to(device)))[0].cpu().numpy()
                    nm, _ = extract_peak_meter(prob[0], threshold=0.15)
                    fm, _ = extract_peak_meter(prob[1], threshold=0.15)
                    preds[full_manual.items[i].frame_idx] = {PLAYER_NEAR: nm, PLAYER_FAR: fm}
            rep = evaluate_predictions(sub_gt, preds, model_name=f"{args.variant.upper()}-Sanity", fps=1.0)
            mpe = rep.overall.mpe_cm
            mpe_s = f"{mpe:.2f} cm" if mpe is not None else "N/A"
            print(
                f"Epoch {epoch:02d}/{args.sanity_epochs} | Loss={avg_loss:.4f} | "
                f"MPE={mpe_s} | PCK@0.5m={rep.overall.pck_05m_pct:.1f}% | Miss={rep.overall.missing_rate_pct:.1f}%"
            )
            history.append({
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_mpe_cm": mpe,
                "val_pck_05m_pct": rep.overall.pck_05m_pct,
                "val_missing_rate_pct": rep.overall.missing_rate_pct,
            })

    plot_training_curves(
        history,
        out_dir / f"sanity_overfit_curves_{args.variant}.png",
        model_title=f"{args.variant.upper()} Overfit Sanity Check (32 ảnh)",
        baseline_mpe_cm=15.0,
        baseline_pck_pct=95.0,
    )


def run_full_training(args, device: torch.device) -> None:
    processed_files = sorted(Path(args.processed_dir).glob("*.json"))
    train_jsons, val_jsons, test_jsons = [], [], []
    val_gt_frames, test_gt_frames = [], []

    for fp in processed_files:
        m = MatchAnnotationFile.load(fp)
        if m.split == "train":
            train_jsons.append(fp)
        elif m.split == "val":
            val_jsons.append(fp)
            val_gt_frames.extend(m.frames)
        elif m.split == "test":
            test_jsons.append(fp)
            test_gt_frames.extend(m.frames)

    train_ds = BadmintonBEVDatasetV1(
        train_jsons, cache_dir=args.cache_dir, augment=True, camera_shift_aug=True
    )
    val_ds = BadmintonBEVDatasetV1(val_jsons, cache_dir=args.cache_dir, augment=False)
    test_ds = BadmintonBEVDatasetV1(test_jsons, cache_dir=args.cache_dir, augment=False)

    print(
        f"Dataset {args.variant.upper()}: Train={len(train_ds)} ({train_ds.match_counts}) | "
        f"Val={len(val_ds)} | Test={len(test_ds)}"
    )

    sample_weights = train_ds.get_balanced_sample_weights(rare_action_boost=args.rare_boost)
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=args.steps_per_epoch * args.batch_size, replacement=True
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)

    model = build_v3_model(args.variant, pretrained=not args.no_pretrained, dropout=0.15).to(device)
    if args.resume:
        ckpt_init = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_init["model_state"])
        print(f"[RESUME] Loaded weights from {args.resume} (epoch={ckpt_init.get('epoch')})")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    criterion = BEVHeatmapLoss(coord_weight=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = float("inf")
    patience_counter = 0
    history = []

    default_title = (
        "V3a (CoordConv + MLP + CamAug)"
        if args.variant == "v3a"
        else "V3b (CoordConv + CrossAttn + CamAug)"
    )
    label_title = args.run_label if args.run_label else default_title
    print(f"=== TRAIN {label_title} ({n_params:.2f}M params, {args.epochs} epochs x {args.steps_per_epoch} steps, device={device}) ===")

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        batch_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["image"].to(device))
            loss, _ = criterion(
                logits, batch["heatmap"].to(device), batch["xy_px"].to(device), batch["weights"].to(device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        scheduler.step()
        train_loss = float(np.mean(batch_losses))

        val_probs, val_fps = predict_probs(model, val_ds, device)
        val_th, val_rep = select_best_threshold_on_val(val_probs, val_gt_frames, val_fps)
        val_mpe = val_rep.overall.mpe_cm
        val_pck = val_rep.overall.pck_05m_pct
        val_miss = val_rep.overall.missing_rate_pct
        ep_sec = time.perf_counter() - t0

        mpe_s = f"{val_mpe:.2f} cm" if val_mpe is not None else "N/A"
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | TrainLoss={train_loss:.4f} | "
            f"Val(th={val_th:.2f}) MPE={mpe_s} | PCK@0.5m={val_pck:.2f}% | Miss={val_miss:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mpe_cm": val_mpe,
            "val_pck_05m_pct": val_pck,
            "val_missing_rate_pct": val_miss,
            "val_best_th": val_th,
        })

        score = (val_mpe if val_mpe is not None else 999.0) + val_miss * 2.0
        if score < best_score:
            best_score = score
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "variant": args.variant,
                    "val_best_th": val_th,
                    "val_mpe_cm": val_mpe,
                    "val_pck": val_pck,
                    "model_state": model.state_dict(),
                },
                out_dir / f"best_{args.variant}.pt",
            )
        elif val_mpe is not None:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[EarlyStopping] Stopped at epoch {epoch}.")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_curves(
        history,
        out_dir / f"training_curves_{args.variant}.png",
        model_title=f"BadmintonBEV-Net {label_title}",
    )

    ckpt = torch.load(out_dir / f"best_{args.variant}.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    best_th = float(ckpt["val_best_th"])
    print(f"\n=== TEST EVALUATION {label_title} (best epoch={ckpt['epoch']}, val_th={best_th:.2f}) ===")

    test_probs, test_fps = predict_probs(model, test_ds, device)
    test_rep, near_pts, far_pts = evaluate_from_probs(
        test_probs, test_gt_frames, label_title, test_fps, best_th
    )

    md = test_rep.to_markdown_table()
    print("\n" + md)
    (out_dir / f"report_{args.variant}_test.md").write_text(md, encoding="utf-8")
    (out_dir / f"metrics_{args.variant}_test.json").write_text(
        json.dumps(
            {
                "model_name": label_title,
                "best_epoch": int(ckpt["epoch"]),
                "val_best_th": best_th,
                "val_mpe_cm": ckpt["val_mpe_cm"],
                "val_pck_05m_pct": ckpt["val_pck"],
                "fps": test_fps,
                "overall": test_rep.overall.__dict__,
                "by_action": {k: v.__dict__ for k, v in test_rep.by_action.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    visuals = collect_visual_samples(test_ds, test_probs, best_th, n_samples=6)
    plot_qualitative_grid(
        visuals,
        out_dir / f"qualitative_test_{args.variant}.png",
        title=f"Trực quan hóa dự đoán {label_title} trên Test (match_05)",
    )

    for name, pts in (("near", near_pts), ("far", far_pts), ("all", near_pts + far_pts)):
        density = accumulate_activity_heatmap(pts)
        cv2.imwrite(str(out_dir / f"heatmap_{args.variant}_test_{name}.png"), render_heatmap_on_court(density))

    baseline_ref = EvaluationReport(
        model_name="Baseline",
        fps=30.69,
        n_uncertain_skipped=0,
        overall=GroupMetrics(300, 295, 5, 1.67, 69.52, 21.33),
        by_action={
            "normal": GroupMetrics(288, 283, 5, 1.74, 69.64, 21.18),
            "jump": GroupMetrics(12, 12, 0, 0.0, 66.77, 25.00),
            "occluded": GroupMetrics(0, 0, 0, 0.0, None, 0.0),
        },
    )
    v1_ref = EvaluationReport(
        model_name="V1",
        fps=26.43,
        n_uncertain_skipped=0,
        overall=GroupMetrics(300, 241, 59, 19.67, 101.59, 10.67),
        by_action={
            "normal": GroupMetrics(288, 229, 59, 20.49, 98.43, 11.11),
            "jump": GroupMetrics(12, 12, 0, 0.0, 161.98, 0.00),
            "occluded": GroupMetrics(0, 0, 0, 0.0, None, 0.0),
        },
    )
    v2_ref = EvaluationReport(
        model_name="V2 (3F)",
        fps=11.29,
        n_uncertain_skipped=0,
        overall=GroupMetrics(300, 300, 0, 0.0, 111.41, 21.33),
        by_action={
            "normal": GroupMetrics(288, 288, 0, 0.0, 105.41, 22.22),
            "jump": GroupMetrics(12, 12, 0, 0.0, 255.17, 0.00),
            "occluded": GroupMetrics(0, 0, 0, 0.0, None, 0.0),
        },
    )
    plot_model_comparison_bars(
        [baseline_ref, v1_ref, v2_ref, test_rep],
        out_dir / f"compare_baseline_v1_v2_{args.variant}.png",
    )
    print(f"[OK] Saved all {args.variant.upper()} outputs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BadmintonBEV-Net V3 (V3a/V3b).")
    parser.add_argument("--variant", choices=("v3a", "v3b"), default="v3b")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cache-dir", default="data/frames_cache")
    parser.add_argument("--out-dir", default="outputs/v3b_full")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--sanity-epochs", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--steps-per-epoch", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", default="", help="Path to checkpoint to fine-tune from.")
    parser.add_argument("--rare-boost", type=float, default=4.0)
    parser.add_argument("--run-label", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.sanity_check:
        run_sanity_check(args, device)
    else:
        run_full_training(args, device)


if __name__ == "__main__":
    main()
