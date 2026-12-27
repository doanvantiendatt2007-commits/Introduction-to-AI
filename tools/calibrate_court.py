\
\
\
\


import argparse
from pathlib import Path
import sys
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.config import VALID_SPLITS
from badminton_bev.dataset_schema import MatchAnnotationFile
from badminton_bev.geometry import (
    compute_homography_from_court_corners,
    draw_court_overlay_on_image,
)

CORNER_NAMES = [
    "1. Top-Left (Goc trai cuoi san XA)",
    "2. Top-Right (Goc phai cuoi san XA)",
    "3. Bottom-Right (Goc phai cuoi san GAN)",
    "4. Bottom-Left (Goc trai cuoi san GAN)",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration 4 góc sân cầu lông BWF.")
    parser.add_argument("--video", required=True, help="Đường dẫn file video.")
    parser.add_argument("--match-id", required=True, help="Mã trận đấu duy nhất (vd: match_01).")
    parser.add_argument("--split", required=True, choices=VALID_SPLITS, help="train | val | test")
    parser.add_argument("--frame-idx", type=int, default=0, help="Frame mẫu để bấm 4 góc sân.")
    parser.add_argument("--out", required=True, help="File JSON đầu ra.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cur_idx = max(0, min(args.frame_idx, max(0, total_frames - 1)))

    def read_frame(idx: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok_read, fr = cap.read()
        if not ok_read:
            raise RuntimeError(f"Không đọc được frame {idx} từ {args.video}")
        return fr

    frame = read_frame(cur_idx)
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    win = "Court Calibration (D/A: +/-5s | F/B: +/-1s | R: Reset | S: Save | Q: Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    H = None
    step_big = max(1, int(round(fps * 5)))
    step_small = max(1, int(round(fps * 1)))
    show_hud = True

    while True:
        vis = frame.copy()
        if len(points) < 4:
            prompt = f"Frame {cur_idx}/{total_frames-1} ({cur_idx/fps:.1f}s) | Click: {CORNER_NAMES[len(points)]}"
        else:
            prompt = f"Frame {cur_idx} | Du 4 goc! Kiem tra vach vang -> Nhan S de luu, R de bam lai."
            H = compute_homography_from_court_corners(points)
            vis = draw_court_overlay_on_image(vis, H)

        for idx, (px, py) in enumerate(points):
            cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)
            if show_hud:
                cv2.putText(
                    vis, str(idx + 1), (int(px) + 8, int(py) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )

        if show_hud:
            cv2.putText(vis, prompt, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(
                vis, "Phim tua: D (+5s) | A (-5s) | F (+1s) | B (-1s) | P (An/Hien text) | R (Reset) | S (Save)",
                (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2
            )
        cv2.imshow(win, vis)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("p"), ord("P")):
            show_hud = not show_hud
        elif key in (ord("d"), ord("D")):
            cur_idx = min(total_frames - 1, cur_idx + step_big)
            frame = read_frame(cur_idx)
        elif key in (ord("a"), ord("A")):
            cur_idx = max(0, cur_idx - step_big)
            frame = read_frame(cur_idx)
        elif key in (ord("f"), ord("F")):
            cur_idx = min(total_frames - 1, cur_idx + step_small)
            frame = read_frame(cur_idx)
        elif key in (ord("b"), ord("B")):
            cur_idx = max(0, cur_idx - step_small)
            frame = read_frame(cur_idx)
        elif key in (ord("r"), ord("R")):
            points.clear()
            H = None
        elif key in (ord("s"), ord("S")) and len(points) == 4 and H is not None:
            match = MatchAnnotationFile(
                match_id=args.match_id,
                video_path=str(Path(args.video).resolve()),
                split=args.split,
                fps=fps,
                width=width,
                height=height,
                court_corners_px=points,
                homography_img_to_m=H.tolist(),
                frames=[],
            )
            match.save(args.out)

            verify_path = Path(args.out).with_suffix(".verify.jpg")
            cv2.imwrite(str(verify_path), draw_court_overlay_on_image(frame, H))
            print(f"[OK] Đã lưu calibration tại frame {cur_idx}: {args.out}")
            print(f"[OK] Ảnh kiểm chứng chiếu ngược vạch sân: {verify_path}")
            break
        elif key in (ord("q"), ord("Q"), 27):
            print("Đã hủy calibration.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
