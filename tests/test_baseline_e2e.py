"""Kiểm thử nghiệm thu End-to-End cho Baseline (Median & MOG2) trên sân tổng hợp."""

import unittest
import cv2
import numpy as np

from badminton_bev.baseline import BaselineConfig, ClassicalCourtBaseline
from badminton_bev.config import PLAYER_FAR, PLAYER_NEAR
from badminton_bev.dataset_schema import FrameAnnotation, PlayerAnnotation
from badminton_bev.geometry import (
    compute_homography_from_court_corners,
    draw_court_overlay_on_image,
    project_bev_m_to_image,
)
from badminton_bev.heatmap import accumulate_activity_heatmap, render_heatmap_on_court
from badminton_bev.metrics import evaluate_predictions


def _render_synthetic_court_bg(H: np.ndarray, h: int = 480, w: int = 640) -> np.ndarray:
    bg = np.full((h, w, 3), (60, 110, 50), dtype=np.uint8)
    bg = draw_court_overlay_on_image(bg, H, color=(230, 230, 230), thickness=2)
    return bg


def _draw_player_rect(
    img: np.ndarray,
    H: np.ndarray,
    foot_m: tuple[float, float],
    body_h_px: int,
    body_w_px: int,
    jump_lift_px: int = 0,
    color: tuple[int, int, int] = (30, 40, 220),
) -> None:
    u, v = project_bev_m_to_image(H, foot_m[0], foot_m[1])
    v_bottom = int(round(v - jump_lift_px))
    x1 = int(round(u - body_w_px / 2))
    y1 = int(round(v_bottom - body_h_px))
    x2 = int(round(u + body_w_px / 2))
    y2 = v_bottom
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=-1)


class TestBaselineE2E(unittest.TestCase):
    def test_baseline_median_end_to_end_normal_jump_occluded(self):
        corners = [(190.0, 130.0), (450.0, 130.0), (560.0, 420.0), (80.0, 420.0)]
        H = compute_homography_from_court_corners(corners)
        bg = _render_synthetic_court_bg(H)

        frames = []
        gt_frames = []
        for i in range(15):
            fr = bg.copy()
            near_m = (2.5 + 0.22 * i, 10.5 + 0.12 * (i % 5))
            far_m = (5.5 - 0.20 * i, 3.0 + 0.15 * (i % 4))
            _draw_player_rect(fr, H, near_m, body_h_px=75, body_w_px=28, color=(30, 40, 220))
            _draw_player_rect(fr, H, far_m, body_h_px=45, body_w_px=18, color=(220, 160, 20))
            frames.append(fr)
            gt_frames.append(
                FrameAnnotation(
                    frame_idx=i,
                    timestamp_sec=i / 10.0,
                    near=PlayerAnnotation(bev_m=near_m, action_tag="normal"),
                    far=PlayerAnnotation(bev_m=far_m, action_tag="normal"),
                )
            )

        fr_jump = bg.copy()
        _draw_player_rect(fr_jump, H, (4.0, 12.0), body_h_px=75, body_w_px=28, jump_lift_px=45)
        _draw_player_rect(fr_jump, H, (4.0, 3.5), body_h_px=45, body_w_px=18, color=(220, 160, 20))
        frames.append(fr_jump)
        gt_frames.append(
            FrameAnnotation(
                frame_idx=15,
                timestamp_sec=1.5,
                near=PlayerAnnotation(bev_m=(4.0, 12.0), action_tag="jump"),
                far=PlayerAnnotation(bev_m=(4.0, 3.5), action_tag="normal"),
            )
        )

        fr_occ = bg.copy()
        _draw_player_rect(fr_occ, H, (3.5, 11.0), body_h_px=75, body_w_px=28)
        frames.append(fr_occ)
        gt_frames.append(
            FrameAnnotation(
                frame_idx=16,
                timestamp_sec=1.6,
                near=PlayerAnnotation(bev_m=(3.5, 11.0), action_tag="normal"),
                far=PlayerAnnotation(bev_m=(4.2, 4.0), action_tag="occluded"),
            )
        )

        baseline = ClassicalCourtBaseline(
            H_img_to_m=H,
            frame_shape=(480, 640),
            base_cfg=BaselineConfig(method="median"),
        )
        baseline.fit_median_background(frames)

        preds = {}
        pts_all = []
        for idx, img in enumerate(frames):
            dets = baseline.predict_frame(img)
            near_xy = dets[PLAYER_NEAR].bev_m
            far_xy = dets[PLAYER_FAR].bev_m
            preds[idx] = {PLAYER_NEAR: near_xy, PLAYER_FAR: far_xy}
            if near_xy is not None:
                pts_all.append(near_xy)
            if far_xy is not None:
                pts_all.append(far_xy)

        report = evaluate_predictions(gt_frames, preds, model_name="Baseline-MEDIAN", fps=100.0)
        self.assertEqual(report.by_action["normal"].missing_rate_pct, 0.0)
        self.assertGreaterEqual(report.by_action["normal"].pck_05m_pct, 95.0)
        self.assertIsNotNone(report.by_action["normal"].mpe_cm)
        self.assertLess(report.by_action["normal"].mpe_cm, 15.0)

        self.assertIsNotNone(report.by_action["jump"].mpe_cm)
        self.assertGreater(report.by_action["jump"].mpe_cm, 50.0)

        self.assertEqual(report.by_action["occluded"].missing_rate_pct, 100.0)
        self.assertEqual(report.by_action["occluded"].pck_05m_pct, 0.0)

        md = report.to_markdown_table()
        self.assertIn("Missing Rate (%)", md)
        density = accumulate_activity_heatmap(pts_all)
        vis = render_heatmap_on_court(density)
        self.assertEqual(vis.shape, (160 * 4, 80 * 4, 3))


if __name__ == "__main__":
    unittest.main()
