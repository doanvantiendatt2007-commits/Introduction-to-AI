\
\
\
\
\
\
\
\
\
\
\
\
\
\
\


import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.config import PLAYER_FAR, PLAYER_NEAR
from badminton_bev.dataset_schema import (
    FrameAnnotation,
    MatchAnnotationFile,
    PlayerAnnotation,
)
from badminton_bev.geometry import (
    draw_bev_court_canvas,
    draw_court_overlay_on_image,
    meter_to_px,
    project_image_to_bev_m,
)
from badminton_bev.scene_filter import ValidCourtSceneFilter


def main() -> None:
    parser = argparse.ArgumentParser(description="Tool gán nhãn vị trí chân VĐV cầu lông.")
    parser.add_argument("--json", required=True, help="File JSON đã calibrate.")
    parser.add_argument("--step", type=int, default=15, help="Bước nhảy frame (phím D/A).")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame bắt đầu.")
    args = parser.parse_args()

    match = MatchAnnotationFile.load(args.json)
    H = np.asarray(match.homography_img_to_m, dtype=np.float64)

    cap = cv2.VideoCapture(match.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {match.video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_map = {fr.frame_idx: fr for fr in match.frames}
    scene_filter = ValidCourtSceneFilter(H, (match.height, match.width))
    cur_idx = max(0, min(args.start_frame, total_frames - 1))
    step_fast = max(1, int(round(match.fps * 5)))
    active_player = PLAYER_NEAR
    cur_action = "normal"
    cur_certainty = "certain"
    show_hud = True

    def jump_to_next_valid_scene(start_idx: int) -> int:
        probe_step = max(1, int(round(match.fps * 0.5)))
        idx = start_idx
        while idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok_p, fr_p = cap.read()
            if not ok_p:
                break
            if scene_filter.is_valid_court(fr_p):
                return idx
            idx += probe_step
        return start_idx


    cur_idx = jump_to_next_valid_scene(cur_idx)

    def ensure_frame(idx: int) -> FrameAnnotation:
        if idx not in frame_map:
            frame_map[idx] = FrameAnnotation(
                frame_idx=idx,
                timestamp_sec=idx / match.fps,
                is_valid_scene=True,
            )
        return frame_map[idx]

    def on_mouse(event, x, y, flags, param):
        nonlocal active_player
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        fr = ensure_frame(cur_idx)
        fr.is_valid_scene = True
        x_m, y_m = project_image_to_bev_m(H, float(x), float(y))
        ann = PlayerAnnotation(
            image_xy=(float(x), float(y)),
            bev_m=(float(x_m), float(y_m)),
            action_tag=cur_action,
            certainty_tag=cur_certainty,
            is_manual=True,
            loss_weight=0.0 if cur_certainty == "uncertain" else 1.0,
        )
        if active_player == PLAYER_NEAR:
            fr.near = ann
            active_player = PLAYER_FAR
        else:
            fr.far = ann
            active_player = PLAYER_NEAR

    win = "BadmintonBEV Annotator"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cur_idx)
        ok, frame = cap.read()
        if not ok:
            break

        vis = draw_court_overlay_on_image(frame, H, color=(80, 200, 200), thickness=1)
        fr = frame_map.get(cur_idx)


        bev = draw_bev_court_canvas(scale=3)
        if fr is not None:
            for pkey, col in ((PLAYER_NEAR, (0, 80, 255)), (PLAYER_FAR, (255, 180, 0))):
                p = fr.get_player(pkey)
                if p is not None and p.image_xy is not None and p.bev_m is not None:
                    u, v = int(round(p.image_xy[0])), int(round(p.image_xy[1]))
                    cv2.circle(vis, (u, v), 7, col, -1)
                    label = f"{pkey}:{p.action_tag}{'*' if p.certainty_tag=='uncertain' else ''}"
                    cv2.putText(vis, label, (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

                    bx, by = meter_to_px(p.bev_m[0], p.bev_m[1])
                    cv2.circle(bev, (int((bx + 0.5) * 3), int((by + 0.5) * 3)), 6, col, -1)


        bh = vis.shape[0]
        bw = int(bev.shape[1] * (bh / bev.shape[0]))
        bev_resized = cv2.resize(bev, (bw, bh))
        combined = np.hstack([vis, bev_resized])

        if show_hud:
            line_score, _ = scene_filter.score_frame(frame)
            auto_ok = line_score >= scene_filter.cfg.min_line_score
            valid_str = "VALID" if (fr is None or fr.is_valid_scene) else "INVALID(REPLAY)"
            hud = (
                f"Frame {cur_idx}/{total_frames-1} ({cur_idx/match.fps:.1f}s) | {valid_str} "
                f"(Court:{line_score:.2f}{' OK' if auto_ok else ' LOW'}) | "
                f"Player:[{active_player.upper()}] | {cur_action}/{cur_certainty} | Labeled:{len(frame_map)}"
            )
            cv2.rectangle(combined, (0, 0), (combined.shape[1], 56), (20, 20, 20), -1)
            cv2.putText(combined, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
            cv2.putText(
                combined,
                "N: Nhay canh | E/W: +/-5s | D/A: +/-step | F/B: +/-1f | P: An/Hien text | 1/2/3: Tag | U: Uncertain | S/Q: Save",
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 255), 1,
            )

        cv2.imshow(win, combined)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord("p"), ord("P")):
            show_hud = not show_hud
        elif key in (9, 32):
            active_player = PLAYER_FAR if active_player == PLAYER_NEAR else PLAYER_NEAR
        elif key == ord("1"):
            cur_action = "normal"
        elif key == ord("2"):
            cur_action = "jump"
        elif key == ord("3"):
            cur_action = "occluded"
        elif key in (ord("u"), ord("U")):
            cur_certainty = "uncertain" if cur_certainty == "certain" else "certain"
        elif key in (ord("r"), ord("R")):
            fr_cur = ensure_frame(cur_idx)
            fr_cur.is_valid_scene = not fr_cur.is_valid_scene
        elif key in (ord("x"), ord("X")):
            if cur_idx in frame_map:
                if active_player == PLAYER_NEAR:
                    frame_map[cur_idx].near = None
                else:
                    frame_map[cur_idx].far = None
        elif key in (ord("d"), ord("D")):
            cur_idx = min(total_frames - 1, cur_idx + args.step)
        elif key in (ord("a"), ord("A")):
            cur_idx = max(0, cur_idx - args.step)
        elif key in (ord("e"), ord("E")):
            cur_idx = min(total_frames - 1, cur_idx + step_fast)
        elif key in (ord("w"), ord("W")):
            cur_idx = max(0, cur_idx - step_fast)
        elif key in (ord("n"), ord("N")):
            cur_idx = jump_to_next_valid_scene(min(total_frames - 1, cur_idx + args.step))
        elif key in (ord("f"), ord("F")):
            cur_idx = min(total_frames - 1, cur_idx + 1)
        elif key in (ord("b"), ord("B")):
            cur_idx = max(0, cur_idx - 1)
        elif key in (ord("s"), ord("S")):
            match.frames = sorted(frame_map.values(), key=lambda x: x.frame_idx)
            match.save(args.json)
            print(f"[SAVED] {len(match.frames)} frames -> {args.json}")
        elif key in (ord("q"), ord("Q"), 27):
            match.frames = sorted(frame_map.values(), key=lambda x: x.frame_idx)
            match.save(args.json)
            print(f"[SAVED & EXIT] {len(match.frames)} frames -> {args.json}")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
