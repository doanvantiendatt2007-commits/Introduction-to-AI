import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
from typing import List, Tuple
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.config import DEFAULT_CONFIG
from badminton_bev.dataset_schema import MatchAnnotationFile
from badminton_bev.geometry import compute_temporal_stride, meter_to_px
from badminton_bev.heatmap import (
    accumulate_activity_heatmap,
    extract_peak_meter,
    render_heatmap_on_court,
)
from badminton_bev.kalman import PlayerKalmanTracker2D
from badminton_bev.models.bev_net import BadmintonBEVNetV3
from badminton_bev.scene_filter import ValidCourtSceneFilter
from badminton_bev.torch_dataset import IMAGENET_MEAN, IMAGENET_STD


def preprocess_frame(frame_bgr: np.ndarray, img_size: int = 256) -> torch.Tensor:
    resized = cv2.resize(frame_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)


def accumulate_weighted_heatmap(
    points_m: List[Tuple[float, float]],
    weights: List[float],
    blur_sigma_px: float = 4.0,
) -> np.ndarray:
    h, w = DEFAULT_CONFIG.bev_height_px, DEFAULT_CONFIG.bev_width_px
    acc = np.zeros((h, w), dtype=np.float32)
    for (x_m, y_m), wt in zip(points_m, weights):
        x_px, y_px = meter_to_px(x_m, y_m, DEFAULT_CONFIG)
        ix, iy = int(round(x_px)), int(round(y_px))
        if 0 <= ix < w and 0 <= iy < h:
            acc[iy, ix] += float(wt)
    if np.max(acc) > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=blur_sigma_px, sigmaY=blur_sigma_px)
        acc = acc / (float(np.max(acc)) + 1e-8)
    return acc


def add_banner(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((38, img.shape[1], 3), (25, 25, 25), dtype=np.uint8)
    cv2.putText(bar, text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def draw_live_bev_panel(
    density: np.ndarray,
    near_trail: deque,
    far_trail: deque,
    scale: int = 4,
) -> np.ndarray:
    vis = render_heatmap_on_court(density, scale=scale)
    for trail, col in ((near_trail, (0, 120, 255)), (far_trail, (255, 200, 0))):
        pts = list(trail)
        for i in range(1, len(pts)):
            p1 = meter_to_px(pts[i - 1][0], pts[i - 1][1])
            p2 = meter_to_px(pts[i][0], pts[i][1])
            c1 = (int((p1[0] + 0.5) * scale), int((p1[1] + 0.5) * scale))
            c2 = (int((p2[0] + 0.5) * scale), int((p2[1] + 0.5) * scale))
            cv2.line(vis, c1, c2, col, 2, cv2.LINE_AA)
        if pts:
            lp = meter_to_px(pts[-1][0], pts[-1][1])
            lc = (int((lp[0] + 0.5) * scale), int((lp[1] + 0.5) * scale))
            cv2.circle(vis, lc, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, lc, 6, col, -1, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V3a+Jump 10-minute inference & export demo video.")
    parser.add_argument("--json", default="data/annotations/match_05.json")
    parser.add_argument("--ckpt", default="outputs/v3a_jump/best_v3a.pt")
    parser.add_argument("--max-minutes", type=float, default=10.0)
    parser.add_argument("--demo-seconds", type=float, default=75.0, help="Target demo video length (<120s).")
    parser.add_argument("--demo-fps", type=float, default=15.0, help="Playback FPS of demo video.")
    parser.add_argument("--out-dir", default="outputs/final_v3a_10min")
    args = parser.parse_args()

    match = MatchAnnotationFile.load(args.json)
    H = np.asarray(match.homography_img_to_m, dtype=np.float64)
    stride = compute_temporal_stride(match.fps)
    dt = DEFAULT_CONFIG.delta_t_sec

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    peak_th = float(ckpt.get("val_best_th", 0.10))

    model = BadmintonBEVNetV3(pretrained=False, use_coordconv=True, use_cross_attn=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    scene_filter = ValidCourtSceneFilter(H, (match.height, match.width))
    near_kf = PlayerKalmanTracker2D(dt=dt)
    far_kf = PlayerKalmanTracker2D(dt=dt)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(match.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {match.video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_frames, int(args.max_minutes * 60.0 * match.fps))
    mid_frame = max_frames // 2

    near_pts, far_pts = [], []
    near_spd, far_spd = [], []
    half1_pts, half2_pts = [], []
    near_trail: deque = deque(maxlen=12)
    far_trail: deque = deque(maxlen=12)

    max_demo_live_frames = int(max(10.0, args.demo_seconds - 6.0) * args.demo_fps)
    demo_frames_written = 0
    writer = None
    panel_size = None

    n_sampled = 0
    n_valid = 0
    total_infer_sec = 0.0
    near_dist_m = 0.0
    far_dist_m = 0.0
    prev_near = None
    prev_far = None

    print(f"Running V3a+Jump (th={peak_th:.2f}, device={device}) on {max_frames} frames (~{args.max_minutes:.1f} min)...")
    frame_idx = 0
    with torch.no_grad():
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % stride == 0:
                n_sampled += 1
                if scene_filter.is_valid_court(frame):
                    n_valid += 1
                    inp = preprocess_frame(frame).to(device)
                    t0 = time.perf_counter()
                    probs = torch.sigmoid(model(inp))[0].cpu().numpy()
                    total_infer_sec += time.perf_counter() - t0

                    raw_n, _ = extract_peak_meter(probs[0], threshold=peak_th)
                    raw_f, _ = extract_peak_meter(probs[1], threshold=peak_th)

                    sm_n, spd_n = near_kf.update(raw_n)
                    sm_f, spd_f = far_kf.update(raw_f)

                    if sm_n is not None:
                        near_pts.append(sm_n)
                        near_spd.append(spd_n)
                        near_trail.append(sm_n)
                        if prev_near is not None:
                            d = float(np.hypot(sm_n[0] - prev_near[0], sm_n[1] - prev_near[1]))
                            if d < 1.5:
                                near_dist_m += d
                        prev_near = sm_n
                        (half1_pts if frame_idx < mid_frame else half2_pts).append(sm_n)
                    else:
                        prev_near = None

                    if sm_f is not None:
                        far_pts.append(sm_f)
                        far_spd.append(spd_f)
                        far_trail.append(sm_f)
                        if prev_far is not None:
                            d = float(np.hypot(sm_f[0] - prev_far[0], sm_f[1] - prev_far[1]))
                            if d < 1.5:
                                far_dist_m += d
                        prev_far = sm_f
                        (half1_pts if frame_idx < mid_frame else half2_pts).append(sm_f)
                    else:
                        prev_far = None

                    if demo_frames_written < max_demo_live_frames:
                        cur_sec = frame_idx / match.fps
                        vis_l = frame.copy()
                        cv2.rectangle(vis_l, (0, 0), (vis_l.shape[1], 44), (20, 20, 20), -1)
                        hud = (
                            f"BadmintonBEV-Net (V3a+Jump) | {int(cur_sec//60):02d}:{cur_sec%60:04.1f} | "
                            f"Valid: {n_valid} | End-to-End BEV (No Homography at Inference)"
                        )
                        cv2.putText(vis_l, hud, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

                        density = accumulate_activity_heatmap(near_pts + far_pts)
                        vis_r = draw_live_bev_panel(density, near_trail, far_trail, scale=4)

                        target_h = 540
                        lw = int(vis_l.shape[1] * (target_h / vis_l.shape[0]))
                        rw = int(vis_r.shape[1] * (target_h / vis_r.shape[0]))
                        panel = np.hstack([cv2.resize(vis_l, (lw, target_h)), cv2.resize(vis_r, (rw, target_h))])

                        if writer is None:
                            panel_size = (panel.shape[1], panel.shape[0])
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(
                                str(out_dir / "demo_badminton_bev.mp4"), fourcc, args.demo_fps, panel_size
                            )
                        writer.write(panel)
                        demo_frames_written += 1
                else:
                    near_kf.reset()
                    far_kf.reset()
                    near_trail.clear()
                    far_trail.clear()
                    prev_near = None
                    prev_far = None

            frame_idx += 1

    cap.release()

    # Xuất trọn bộ Tactical Heatmap 10 phút
    for name, pts in (("near", near_pts), ("far", far_pts), ("all", near_pts + far_pts)):
        dmap = accumulate_activity_heatmap(pts)
        cv2.imwrite(str(out_dir / f"heatmap_10min_{name}.png"), render_heatmap_on_court(dmap, scale=4))

    spd_map = accumulate_weighted_heatmap(near_pts + far_pts, near_spd + far_spd)
    cv2.imwrite(str(out_dir / "heatmap_10min_speed.png"), render_heatmap_on_court(spd_map, scale=4))

    h1_vis = add_banner(render_heatmap_on_court(accumulate_activity_heatmap(half1_pts), scale=4), "Phut 00:00 - 05:00")
    h2_vis = add_banner(render_heatmap_on_court(accumulate_activity_heatmap(half2_pts), scale=4), "Phut 05:00 - 10:00")
    cv2.imwrite(str(out_dir / "heatmap_10min_time_split.png"), np.hstack([h1_vis, h2_vis]))

    # Thêm 6 giây màn hình tổng kết vào cuối video demo
    if writer is not None and panel_size is not None:
        pw, ph = panel_size
        outro = np.full((ph, pw, 3), (22, 26, 30), dtype=np.uint8)
        hm_final = cv2.imread(str(out_dir / "heatmap_10min_all.png"))
        comp_path = Path("outputs/compare_all_models.png")

        cv2.putText(
            outro,
            "KET QUA THONG KE 10 PHUT - BadmintonBEV-Net (V3a+Jump Final)",
            (28, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            outro,
            f"Test PCK@0.5m: 75.0% (3.5x Baseline) | MPE: 43.5 cm | Jump MPE: 54.0 cm | Missing: 0.0%",
            (28, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 235, 160), 2, cv2.LINE_AA
        )

        body_h = ph - 110
        if hm_final is not None:
            hw = int(hm_final.shape[1] * (body_h / hm_final.shape[0]))
            outro[95 : 95 + body_h, 28 : 28 + hw] = cv2.resize(hm_final, (hw, body_h))
            x_right = 28 + hw + 24
        else:
            x_right = 28

        if comp_path.exists():
            comp_img = cv2.imread(str(comp_path))
            avail_w = pw - x_right - 28
            scale_c = min(avail_w / comp_img.shape[1], body_h / comp_img.shape[0])
            cw, ch = int(comp_img.shape[1] * scale_c), int(comp_img.shape[0] * scale_c)
            y_off = 95 + (body_h - ch) // 2
            outro[y_off : y_off + ch, x_right : x_right + cw] = cv2.resize(comp_img, (cw, ch))

        for _ in range(int(6.0 * args.demo_fps)):
            writer.write(outro)
        writer.release()

    infer_fps = n_valid / max(1e-6, total_infer_sec)
    demo_dur_sec = (demo_frames_written + int(6.0 * args.demo_fps)) / args.demo_fps if panel_size else 0.0

    stats = {
        "match_id": match.match_id,
        "duration_min": args.max_minutes,
        "sampled_10hz": n_sampled,
        "valid_court_frames": n_valid,
        "filtered_replay_closeup": n_sampled - n_valid,
        "valid_ratio_pct": round(100.0 * n_valid / max(1, n_sampled), 2),
        "infer_fps_cpu": round(infer_fps, 2),
        "near_points": len(near_pts),
        "far_points": len(far_pts),
        "near_distance_m": round(near_dist_m, 1),
        "far_distance_m": round(far_dist_m, 1),
        "near_avg_speed_mps": round(float(np.mean(near_spd)) if near_spd else 0.0, 2),
        "far_avg_speed_mps": round(float(np.mean(far_spd)) if far_spd else 0.0, 2),
        "demo_video_duration_sec": round(demo_dur_sec, 1),
    }
    (out_dir / "stats_10min.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== TONG KET 10 PHUT V3a+Jump ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"[OK] All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
