\
\
\
\
\


import argparse
from pathlib import Path
import sys
import time
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.baseline import BaselineConfig, ClassicalCourtBaseline
from badminton_bev.config import PLAYER_FAR, PLAYER_NEAR
from badminton_bev.dataset_schema import MatchAnnotationFile
from badminton_bev.geometry import compute_temporal_stride, meter_to_px
from badminton_bev.heatmap import accumulate_activity_heatmap, render_heatmap_on_court
from badminton_bev.scene_filter import ValidCourtSceneFilter


def sample_valid_frames_for_median(
    video_path: str,
    scene_filter: ValidCourtSceneFilter,
    n_samples: int = 80,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    probe_n = min(max(n_samples * 3, 180), max(1, total))
    idxs = np.linspace(0, max(0, total - 1), num=probe_n, dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok and scene_filter.is_valid_court(fr):
            frames.append(fr)
            if len(frames) >= n_samples:
                break
    cap.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Baseline 10 phút + xuất Heatmap & Video.")
    parser.add_argument("--json", required=True, help="File JSON đã calibrate.")
    parser.add_argument("--method", choices=("median", "mog2"), default="median")
    parser.add_argument("--max-minutes", type=float, default=10.0, help="Số phút tối đa xử lý.")
    parser.add_argument("--save-video", action="store_true", help="Xuất thêm video demo song song (mp4).")
    parser.add_argument("--out-dir", default="outputs/demo_baseline_10min")
    args = parser.parse_args()

    match = MatchAnnotationFile.load(args.json)
    H = np.asarray(match.homography_img_to_m, dtype=np.float64)
    stride = compute_temporal_stride(match.fps)

    scene_filter = ValidCourtSceneFilter(H, (match.height, match.width))
    baseline = ClassicalCourtBaseline(
        H_img_to_m=H,
        frame_shape=(match.height, match.width),
        base_cfg=BaselineConfig(method=args.method),
    )

    if args.method == "median":
        print("1. Đang lấy mẫu cảnh toàn sân sạch để tính Median Background...")
        samples = sample_valid_frames_for_median(match.video_path, scene_filter, n_samples=80)
        if not samples:
            raise RuntimeError("Không tìm thấy frame toàn sân hợp lệ.")
        print(f"   -> Đã thu được {len(samples)} frame sạch.")
        baseline.fit_median_background(samples)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(match.video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_frames, int(args.max_minutes * 60 * match.fps))

    writer = None
    near_pts, far_pts = [], []
    n_sampled = 0
    n_valid_court = 0
    total_infer_sec = 0.0

    print(f"2. Đang quét {max_frames} frame (~{max_frames/match.fps/60:.1f} phút) ở 10Hz (stride={stride})...")
    frame_idx = 0
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride == 0:
            n_sampled += 1
            if scene_filter.is_valid_court(frame):
                n_valid_court += 1
                t0 = time.perf_counter()
                dets = baseline.predict_frame(frame)
                total_infer_sec += time.perf_counter() - t0

                near_det = dets[PLAYER_NEAR]
                far_det = dets[PLAYER_FAR]
                if near_det.bev_m is not None:
                    near_pts.append(near_det.bev_m)
                if far_det.bev_m is not None:
                    far_pts.append(far_det.bev_m)

                if args.save_video:
                    vis_left = frame.copy()
                    for det, col, lbl in (
                        (near_det, (0, 80, 255), "NEAR"),
                        (far_det, (255, 180, 0), "FAR"),
                    ):
                        if det.bbox_xywh is not None:
                            x, y, w, h = det.bbox_xywh
                            cv2.rectangle(vis_left, (x, y), (x + w, y + h), col, 2)
                        if det.foot_image_xy is not None:
                            cv2.circle(
                                vis_left,
                                (int(det.foot_image_xy[0]), int(det.foot_image_xy[1])),
                                6,
                                col,
                                -1,
                            )
                            cv2.putText(
                                vis_left,
                                lbl,
                                (int(det.foot_image_xy[0]) + 6, int(det.foot_image_xy[1]) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                col,
                                2,
                            )

                    density = accumulate_activity_heatmap(near_pts + far_pts)
                    bev_vis = render_heatmap_on_court(density, scale=4)
                    for det, col in ((near_det, (0, 80, 255)), (far_det, (255, 180, 0))):
                        if det.bev_m is not None:
                            bx, by = meter_to_px(det.bev_m[0], det.bev_m[1])
                            cv2.circle(
                                bev_vis,
                                (int((bx + 0.5) * 4), int((by + 0.5) * 4)),
                                7,
                                (255, 255, 255),
                                -1,
                            )
                            cv2.circle(
                                bev_vis,
                                (int((bx + 0.5) * 4), int((by + 0.5) * 4)),
                                5,
                                col,
                                -1,
                            )


                    target_h = 540
                    lw = int(vis_left.shape[1] * (target_h / vis_left.shape[0]))
                    rw = int(bev_vis.shape[1] * (target_h / bev_vis.shape[0]))
                    panel = np.hstack(
                        [
                            cv2.resize(vis_left, (lw, target_h)),
                            cv2.resize(bev_vis, (rw, target_h)),
                        ]
                    )
                    if writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(out_dir / "demo_side_by_side.mp4"),
                            fourcc,
                            10.0,
                            (panel.shape[1], panel.shape[0]),
                        )
                    writer.write(panel)

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    infer_fps = n_valid_court / max(1e-6, total_infer_sec)
    print(f"\n=== KẾT QUẢ QUÉT {args.max_minutes:.1f} PHÚT ===")
    print(f"- Tổng thời điểm lấy mẫu (10Hz): {n_sampled}")
    print(f"- Cảnh toàn sân hợp lệ giữ lại : {n_valid_court} ({100.0*n_valid_court/max(1,n_sampled):.1f}%)")
    print(f"- Cảnh cận mặt/replay bị loại  : {n_sampled - n_valid_court}")
    print(f"- Số điểm phát hiện NEAR / FAR : {len(near_pts)} / {len(far_pts)}")
    print(f"- Tốc độ suy luận thuần (FPS)  : {infer_fps:.2f} FPS")

    for name, pts in (("near", near_pts), ("far", far_pts), ("all", near_pts + far_pts)):
        density = accumulate_activity_heatmap(pts)
        vis = render_heatmap_on_court(density, scale=4)
        cv2.imwrite(str(out_dir / f"heatmap_10min_{name}.png"), vis)

    print(f"[OK] Đã xuất heatmap 10 phút vào: {out_dir}")
    if args.save_video:
        print(f"[OK] Đã xuất video demo: {out_dir / 'demo_side_by_side.mp4'}")


if __name__ == "__main__":
    main()
