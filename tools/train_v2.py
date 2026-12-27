\
\
\
\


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
from badminton_bev.models.bev_net import BadmintonBEVNetV2
from badminton_bev.plotting import (
    plot_model_comparison_bars,
    plot_qualitative_grid,
    plot_training_curves,
)
from badminton_bev.torch_dataset import BadmintonBEVDatasetV2, IMAGENET_MEAN, IMAGENET_STD


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_dataset_v2(
    model: torch.nn.Module,
    dataset: BadmintonBEVDatasetV2,
    gt_frames: List[FrameAnnotation],
    device: torch.device,
    model_name: str,
    peak_threshold: float = 0.15,
    batch_size: int = 8,
    collect_visuals: int = 0,
) -> Tuple[EvaluationReport, List[Tuple[float, float]], List[Tuple[float, float]], List[dict]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    predictions: Dict[int, Dict[str, Optional[Tuple[float, float]]]] = {}
    near_pts: List[Tuple[float, float]] = []
    far_pts: List[Tuple[float, float]] = []
    visual_samples: List[dict] = []

    total_infer_sec = 0.0
    n_frames = 0

    for batch in loader:
        imgs = batch["image"].to(device)
        t0 = time.perf_counter()
        logits = model(imgs)
        probs = torch.sigmoid(logits).cpu().numpy()
        total_infer_sec += time.perf_counter() - t0
        n_frames += imgs.shape[0]

        frame_idxs = batch["frame_idx"].numpy()
        for i in range(imgs.shape[0]):
            f_idx = int(frame_idxs[i])
            near_m, _ = extract_peak_meter(probs[i, 0], threshold=peak_threshold)
            far_m, _ = extract_peak_meter(probs[i, 1], threshold=peak_threshold)
            predictions[f_idx] = {PLAYER_NEAR: near_m, PLAYER_FAR: far_m}
            if near_m is not None:
                near_pts.append(near_m)
            if far_m is not None:
                far_pts.append(far_m)

    fps = n_frames / max(1e-6, total_infer_sec)
    report = evaluate_predictions(
        gt_frames=gt_frames,
        predictions=predictions,
        model_name=model_name,
        fps=fps,
    )

    if collect_visuals > 0 and len(dataset) > 0:
        pick_idxs = np.linspace(0, len(dataset) - 1, num=min(collect_visuals, len(dataset)), dtype=int)
        for idx in pick_idxs:
            item = dataset[int(idx)]
            seq_t = item["image"].unsqueeze(0).to(device)
            prob = torch.sigmoid(model(seq_t))[0].cpu().numpy()
            near_m, _ = extract_peak_meter(prob[0], threshold=peak_threshold)
            far_m, _ = extract_peak_meter(prob[1], threshold=peak_threshold)

            fr_ann = dataset.items[int(idx)].frame_ann
            gt_near = fr_ann.near.bev_m if (fr_ann.near and fr_ann.near.bev_m) else None
            gt_far = fr_ann.far.bev_m if (fr_ann.far and fr_ann.far.bev_m) else None

            errs = []
            for gt_p, pr_p, lbl in ((gt_near, near_m, "N"), (gt_far, far_m, "F")):
                if gt_p is not None and pr_p is not None:
                    e_cm = float(np.hypot(gt_p[0] - pr_p[0], gt_p[1] - pr_p[1]) * 100.0)
                    errs.append(f"{lbl}:{e_cm:.0f}cm")
                elif gt_p is not None:
                    errs.append(f"{lbl}:MISS")


            img_np = item["image"][1].numpy().transpose(1, 2, 0)
            img_rgb = np.clip((img_np * IMAGENET_STD + IMAGENET_MEAN) * 255.0, 0, 255).astype(np.uint8)
            tags = {p.action_tag for p in (fr_ann.near, fr_ann.far) if p is not None}
            visual_samples.append({
                "frame_idx": fr_ann.frame_idx,
                "img_rgb": img_rgb,
                "pred_hm": prob,
                "gt_m": (gt_near, gt_far),
                "pred_m": (near_m, far_m),
                "tag_str": "/".join(sorted(tags)),
                "err_str": " | ".join(errs),
            })

    return report, near_pts, far_pts, visual_samples


def run_sanity_check(args, device: torch.device) -> None:
    print("=== CHẠY OVERFIT SANITY CHECK V2 (32 ẢNH THỦ CÔNG, 3-FRAME) ===")
    train_jsons = [
        p for p in sorted(Path(args.processed_dir).glob("*.json"))
        if MatchAnnotationFile.load(p).split == "train"
    ]
    full_manual = BadmintonBEVDatasetV2(
        train_jsons, cache_dir=args.cache_dir, augment=False, manual_only=True
    )
    n_sub = min(32, len(full_manual))
    sub_indices = list(range(n_sub))
    sub_ds = Subset(full_manual, sub_indices)
    sub_gt = [full_manual.items[i].frame_ann for i in sub_indices]

    model = BadmintonBEVNetV2(pretrained=not args.no_pretrained, dropout=0.0).to(device)
    criterion = BEVHeatmapLoss(coord_weight=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.0)

    loader = DataLoader(sub_ds, batch_size=8, shuffle=True, num_workers=0)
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
                logits,
                batch["heatmap"].to(device),
                batch["xy_px"].to(device),
                batch["weights"].to(device),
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
                    near_m, _ = extract_peak_meter(prob[0], threshold=0.20)
                    far_m, _ = extract_peak_meter(prob[1], threshold=0.20)
                    preds[full_manual.items[i].frame_idx] = {PLAYER_NEAR: near_m, PLAYER_FAR: far_m}
            rep = evaluate_predictions(sub_gt, preds, model_name="V2-Sanity", fps=1.0)
            mpe = rep.overall.mpe_cm
            print(
                f"Epoch {epoch:02d}/{args.sanity_epochs} | Loss={avg_loss:.4f} | "
                f"MPE={mpe:.2f} cm | PCK@0.5m={rep.overall.pck_05m_pct:.1f}% | Miss={rep.overall.missing_rate_pct:.1f}%"
                if mpe is not None
                else f"Epoch {epoch:02d}/{args.sanity_epochs} | Loss={avg_loss:.4f} | MPE=N/A | Miss={rep.overall.missing_rate_pct:.1f}%"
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
        out_dir / "sanity_overfit_curves_v2.png",
        model_title="V2 Overfit Sanity Check (32 ảnh, 3-Frame Shared ResNet18)",
        baseline_mpe_cm=15.0,
        baseline_pck_pct=95.0,
    )
    print(f"[OK] Đã lưu đồ thị Sanity Check V2 tại: {out_dir / 'sanity_overfit_curves_v2.png'}")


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

    train_ds = BadmintonBEVDatasetV2(train_jsons, cache_dir=args.cache_dir, augment=True)
    val_ds = BadmintonBEVDatasetV2(val_jsons, cache_dir=args.cache_dir, augment=False)
    test_ds = BadmintonBEVDatasetV2(test_jsons, cache_dir=args.cache_dir, augment=False)

    print(f"Dataset V2 (3-Frame): Train={len(train_ds)} ({train_ds.match_counts}) | Val={len(val_ds)} | Test={len(test_ds)}")

    sample_weights = train_ds.get_balanced_sample_weights()
    num_samples_epoch = args.steps_per_epoch * args.batch_size
    sampler = WeightedRandomSampler(sample_weights, num_samples=num_samples_epoch, replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)

    model = BadmintonBEVNetV2(pretrained=not args.no_pretrained, dropout=0.15).to(device)
    criterion = BEVHeatmapLoss(coord_weight=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_score = float("inf")
    patience_counter = 0
    history = []

    print(f"=== BẮT ĐẦU HUẤN LUYỆN V2 ({args.epochs} epochs, {args.steps_per_epoch} steps/epoch, batch={args.batch_size}, device={device}) ===")
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        batch_losses = []
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["image"].to(device))
            loss, _ = criterion(
                logits,
                batch["heatmap"].to(device),
                batch["xy_px"].to(device),
                batch["weights"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        scheduler.step()
        train_loss = float(np.mean(batch_losses))

        val_rep, _, _, _ = evaluate_dataset_v2(
            model, val_ds, val_gt_frames, device, model_name="V2-Val", peak_threshold=args.peak_thresh
        )
        val_mpe = val_rep.overall.mpe_cm
        val_pck = val_rep.overall.pck_05m_pct
        val_miss = val_rep.overall.missing_rate_pct
        ep_sec = time.perf_counter() - t0

        mpe_str = f"{val_mpe:.2f} cm" if val_mpe is not None else "N/A"
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:.1f}s) | TrainLoss={train_loss:.4f} | "
            f"Val MPE={mpe_str} | Val PCK@0.5m={val_pck:.2f}% | Val Miss={val_miss:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mpe_cm": val_mpe,
            "val_pck_05m_pct": val_pck,
            "val_missing_rate_pct": val_miss,
        })

        score = (val_mpe if val_mpe is not None else 999.0) + val_miss * 2.0
        if score < best_score or (best_score >= 1190.0 and epoch == args.epochs):
            best_score = score
            patience_counter = 0
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "val_mpe_cm": val_mpe, "val_pck": val_pck},
                out_dir / "best_v2.pt",
            )
        elif val_mpe is not None:

            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[EarlyStopping] Dừng sớm tại epoch {epoch}.")
                break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_curves(
        history,
        out_dir / "training_curves_v2.png",
        model_title="BadmintonBEV-Net V2 (3-Frame Shared ResNet18 + Spatial MLP)",
    )

    ckpt = torch.load(out_dir / "best_v2.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"\n=== ĐÁNH GIÁ CHÍNH THỨC V2 (best epoch={ckpt['epoch']}) TRÊN TẬP TEST ĐỘC LẬP ===")
    test_rep, near_pts, far_pts, visuals = evaluate_dataset_v2(
        model,
        test_ds,
        test_gt_frames,
        device,
        model_name="V2 (3-Frame + MLP)",
        peak_threshold=args.peak_thresh,
        collect_visuals=6,
    )

    md = test_rep.to_markdown_table()
    print("\n" + md)
    (out_dir / "report_v2_test.md").write_text(md, encoding="utf-8")

    plot_qualitative_grid(
        visuals,
        out_dir / "qualitative_test_v2.png",
        title="Trực quan hóa dự đoán V2 (3-Frame) trên tập Test (match_05)",
    )


    baseline_ref = EvaluationReport(
        model_name="Baseline-MEDIAN",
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
        model_name="V1 (1-Frame)",
        fps=26.43,
        n_uncertain_skipped=0,
        overall=GroupMetrics(300, 241, 59, 19.67, 101.59, 10.67),
        by_action={
            "normal": GroupMetrics(288, 229, 59, 20.49, 98.43, 11.11),
            "jump": GroupMetrics(12, 12, 0, 0.0, 161.98, 0.00),
            "occluded": GroupMetrics(0, 0, 0, 0.0, None, 0.0),
        },
    )
    plot_model_comparison_bars(
        [baseline_ref, v1_ref, test_rep], out_dir / "compare_baseline_v1_v2.png"
    )

    for name, pts in (("near", near_pts), ("far", far_pts), ("all", near_pts + far_pts)):
        density = accumulate_activity_heatmap(pts)
        cv2.imwrite(str(out_dir / f"heatmap_v2_test_{name}.png"), render_heatmap_on_court(density))

    print(f"\n[OK] Đã lưu checkpoint, báo cáo và toàn bộ đồ thị V2 vào: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện BadmintonBEV-Net V2 (3-Frame).")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cache-dir", default="data/frames_cache")
    parser.add_argument("--out-dir", default="outputs/v2_full")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--sanity-epochs", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--peak-thresh", type=float, default=0.15)
    parser.add_argument("--no-pretrained", action="store_true")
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
