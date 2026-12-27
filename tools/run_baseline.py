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
from badminton_bev.heatmap import accumulate_activity_heatmap, render_heatmap_on_court
from badminton_bev.metrics import evaluate_predictions
from badminton_bev.scene_filter import ValidCourtSceneFilter


def sample_frames_for_median(
    video_path: str,
    scene_filter: ValidCourtSceneFilter,
    n_samples: int = 80,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    probe_n = min(max(n_samples * 3, 120), max(1, total))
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
    parser = argparse.ArgumentParser(description="Chạy & đánh giá Baseline trên tập Test.")
    parser.add_argument("--json", required=True, help="File JSON tập Test/Val.")
    parser.add_argument("--method", choices=("median", "mog2"), default="median")
    parser.add_argument("--out-dir", default="outputs/baseline")
    args = parser.parse_args()

    match = MatchAnnotationFile.load(args.json)
    H = np.asarray(match.homography_img_to_m, dtype=np.float64)

    base_cfg = BaselineConfig(method=args.method)
    baseline = ClassicalCourtBaseline(
        H_img_to_m=H,
        frame_shape=(match.height, match.width),
        base_cfg=base_cfg,
    )

    scene_filter = ValidCourtSceneFilter(H, (match.height, match.width))
    if args.method == "median":
        print("Đang lọc cảnh toàn sân & tính ảnh nền trung vị (Median Background)...")
        samples = sample_frames_for_median(match.video_path, scene_filter, n_samples=80)
        if not samples:
            raise RuntimeError("Không tìm thấy frame toàn sân hợp lệ nào để tính Median Background.")
        print(f"Đã chọn {len(samples)} frame toàn sân sạch cho Median Background.")
        baseline.fit_median_background(samples)

    cap = cv2.VideoCapture(match.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {match.video_path}")

    target_frames = sorted(match.frames, key=lambda x: x.frame_idx)
    predictions = {}
    near_pts, far_pts = [], []

    total_infer_sec = 0.0
    n_processed = 0
    for fr in target_frames:
        if not fr.is_valid_scene:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr.frame_idx)
        ok, img = cap.read()
        if not ok:
            continue

        t0 = time.perf_counter()
        dets = baseline.predict_frame(img)
        total_infer_sec += time.perf_counter() - t0
        n_processed += 1

        near_xy = dets[PLAYER_NEAR].bev_m
        far_xy = dets[PLAYER_FAR].bev_m
        predictions[fr.frame_idx] = {PLAYER_NEAR: near_xy, PLAYER_FAR: far_xy}

        if near_xy is not None:
            near_pts.append(near_xy)
        if far_xy is not None:
            far_pts.append(far_xy)

    elapsed = max(1e-6, total_infer_sec)
    fps = n_processed / elapsed
    cap.release()

    report = evaluate_predictions(
        gt_frames=target_frames,
        predictions=predictions,
        model_name=f"Baseline-{args.method.upper()}",
        fps=fps,
    )

    md = report.to_markdown_table()
    print("\n" + md)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"report_{args.method}.md").write_text(md, encoding="utf-8")


    for name, pts in (("near", near_pts), ("far", far_pts), ("all", near_pts + far_pts)):
        density = accumulate_activity_heatmap(pts)
        vis = render_heatmap_on_court(density)
        cv2.imwrite(str(out_dir / f"heatmap_{args.method}_{name}.png"), vis)

    print(f"\n[OK] Đã lưu báo cáo và heatmap vào: {out_dir}")


if __name__ == "__main__":
    main()
