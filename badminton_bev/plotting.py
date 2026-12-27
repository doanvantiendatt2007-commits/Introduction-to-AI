from pathlib import Path
from typing import Dict, List, Optional
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DEFAULT_CONFIG
from .geometry import draw_bev_court_canvas, meter_to_px
from .metrics import EvaluationReport


def plot_training_curves(
    history: List[dict],
    out_path: str | Path,
    model_title: str = "BadmintonBEV-Net V1",
    baseline_mpe_cm: Optional[float] = 69.52,
    baseline_pck_pct: Optional[float] = 21.33,
) -> None:

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_mpe = [h["val_mpe_cm"] if h["val_mpe_cm"] is not None else np.nan for h in history]
    val_pck = [h["val_pck_05m_pct"] for h in history]
    val_miss = [h["val_missing_rate_pct"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), dpi=150)
    fig.suptitle(f"Quá trình huấn luyện — {model_title}", fontsize=13, fontweight="bold")


    axes[0].plot(epochs, train_loss, "-o", color="#1f77b4", markersize=4, linewidth=2, label="Train Total Loss")
    axes[0].set_title("Hàm mất mát huấn luyện (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()


    axes[1].plot(epochs, val_mpe, "-s", color="#d62728", markersize=4, linewidth=2, label="Val MPE (cm)")
    if baseline_mpe_cm is not None:
        axes[1].axhline(baseline_mpe_cm, color="gray", linestyle="--", linewidth=1.5, label=f"Baseline Test ({baseline_mpe_cm:.1f} cm)")
    axes[1].set_title("Sai số vị trí trung bình — Val MPE (thấp hơn là tốt)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MPE (cm)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()


    axes[2].plot(epochs, val_pck, "-^", color="#2ca02c", markersize=4, linewidth=2, label="Val PCK@0.5m (%)")
    axes[2].plot(epochs, val_miss, "--x", color="#ff7f0e", markersize=4, linewidth=1.5, label="Val Missing Rate (%)")
    if baseline_pck_pct is not None:
        axes[2].axhline(baseline_pck_pct, color="gray", linestyle=":", linewidth=1.5, label=f"Baseline PCK ({baseline_pck_pct:.1f}%)")
    axes[2].set_title("Độ chính xác PCK@0.5m & Tỷ lệ mất dấu (Val)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Tỷ lệ (%)")
    axes[2].set_ylim(-2, 105)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_bars(
    reports: List[EvaluationReport],
    out_path: str | Path,
) -> None:

    names = [r.model_name for r in reports]
    mpe_overall = [r.overall.mpe_cm or 0.0 for r in reports]
    mpe_jump = [r.by_action["jump"].mpe_cm or 0.0 for r in reports]
    pck_overall = [r.overall.pck_05m_pct for r in reports]
    miss_overall = [r.overall.missing_rate_pct for r in reports]

    x = np.arange(len(names))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    fig.suptitle("So sánh định lượng trên tập Test độc lập (match_05)", fontsize=13, fontweight="bold")


    b1 = axes[0].bar(x - w / 2, mpe_overall, width=w, label="MPE Overall (cm)", color="#1f77b4")
    b2 = axes[0].bar(x + w / 2, mpe_jump, width=w, label="MPE Jump (cm)", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=12)
    axes[0].set_ylabel("Sai số MPE (cm) — thấp hơn là tốt")
    axes[0].set_title("Sai số vị trí (Overall vs. Nhảy đập cầu)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}", ha="center", va="bottom", fontsize=8)


    b3 = axes[1].bar(x - w / 2, pck_overall, width=w, label="PCK@0.5m (%) ↑", color="#2ca02c")
    b4 = axes[1].bar(x + w / 2, miss_overall, width=w, label="Missing Rate (%) ↓", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=12)
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].set_ylim(0, 108)
    axes[1].set_title("PCK@0.5m (tính cả mất dấu = 0) & Missing Rate")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()
    for bars in (b3, b4):
        for bar in bars:
            hv = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, hv + 1.2, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_grid(
    samples: List[dict],
    out_path: str | Path,
    title: str = "Trực quan hóa dự đoán V1 trên tập Test (match_05)",
) -> None:

    n = len(samples)
    if n == 0:
        return
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 5.2, rows * 3.4), dpi=140)
    axes = np.atleast_2d(axes)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax_img = axes[r, c * 2]
        ax_bev = axes[r, c * 2 + 1]
        if i >= n:
            ax_img.axis("off")
            ax_bev.axis("off")
            continue

        s = samples[i]
        ax_img.imshow(s["img_rgb"])
        ax_img.set_title(f"Frame {s['frame_idx']} ({s['tag_str']})", fontsize=9)
        ax_img.axis("off")

        bev = cv2.cvtColor(draw_bev_court_canvas(scale=3, cfg=DEFAULT_CONFIG), cv2.COLOR_BGR2RGB)

        hm_vis = np.clip(s["pred_hm"][0] + s["pred_hm"][1], 0.0, 1.0)
        hm_up = cv2.resize(hm_vis, (bev.shape[1], bev.shape[0]), interpolation=cv2.INTER_CUBIC)
        cmap = cv2.cvtColor(cv2.applyColorMap((hm_up * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        mask = hm_up > 0.15
        bev[mask] = (0.45 * bev[mask] + 0.55 * cmap[mask]).astype(np.uint8)

        ax_bev.imshow(bev)
        for p_idx, col_gt in ((0, "white"), (1, "cyan")):
            gt_m = s["gt_m"][p_idx]
            pr_m = s["pred_m"][p_idx]
            if gt_m is not None:
                gx, gy = meter_to_px(gt_m[0], gt_m[1])
                ax_bev.scatter([(gx + 0.5) * 3], [(gy + 0.5) * 3], c=col_gt, edgecolors="black", s=55, marker="o", label="GT" if (i == 0 and p_idx == 0) else None)
            if pr_m is not None:
                px, py = meter_to_px(pr_m[0], pr_m[1])
                ax_bev.scatter([(px + 0.5) * 3], [(py + 0.5) * 3], c="yellow", edgecolors="red", s=65, marker="X", label="Pred" if (i == 0 and p_idx == 0) else None)

        ax_bev.set_title(s["err_str"], fontsize=8.5)
        ax_bev.axis("off")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
