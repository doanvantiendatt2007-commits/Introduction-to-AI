"""Unit tests cho schema dữ liệu, nội suy có kiểm soát và bộ chỉ số đánh giá."""

import unittest

from badminton_bev.dataset_schema import (
    FrameAnnotation,
    MatchAnnotationFile,
    PlayerAnnotation,
)
from badminton_bev.geometry import compute_homography_from_court_corners
from badminton_bev.interpolation import interpolate_train_match
from badminton_bev.metrics import evaluate_predictions


def _make_dummy_match(split: str) -> MatchAnnotationFile:
    corners = [(190.0, 130.0), (450.0, 130.0), (560.0, 420.0), (80.0, 420.0)]
    H = compute_homography_from_court_corners(corners)
    return MatchAnnotationFile(
        match_id=f"match_{split}",
        video_path="dummy.mp4",
        split=split,
        fps=30.0,
        width=640,
        height=480,
        court_corners_px=corners,
        homography_img_to_m=H.tolist(),
        frames=[],
    )


class TestMetricsAndSchema(unittest.TestCase):
    def test_val_and_test_reject_interpolated_labels(self):
        for split in ("val", "test"):
            m = _make_dummy_match(split)
            m.frames.append(
                FrameAnnotation(
                    frame_idx=1,
                    timestamp_sec=1 / 30.0,
                    near=PlayerAnnotation(
                        image_xy=(320.0, 350.0),
                        bev_m=(4.0, 11.0),
                        is_manual=False,
                        loss_weight=0.5,
                    ),
                )
            )
            with self.assertRaises(ValueError):
                m.validate()

    def test_interpolation_only_on_train_and_skips_jump(self):
        m_test = _make_dummy_match("test")
        with self.assertRaises(ValueError):
            interpolate_train_match(m_test)

        m_train = _make_dummy_match("train")
        m_train.frames = [
            FrameAnnotation(
                frame_idx=0,
                timestamp_sec=0.0,
                near=PlayerAnnotation(image_xy=(300.0, 360.0), bev_m=(3.8, 11.5), action_tag="normal"),
            ),
            FrameAnnotation(
                frame_idx=6,
                timestamp_sec=0.2,
                near=PlayerAnnotation(image_xy=(320.0, 360.0), bev_m=(4.0, 11.5), action_tag="normal"),
            ),
            FrameAnnotation(
                frame_idx=12,
                timestamp_sec=0.4,
                near=PlayerAnnotation(image_xy=(340.0, 340.0), bev_m=(4.2, 11.0), action_tag="jump"),
            ),
        ]

        out = interpolate_train_match(m_train, max_gap_sec=0.5, interp_loss_weight=0.5)
        idxs = [fr.frame_idx for fr in out.frames]
        self.assertEqual(idxs, [0, 1, 2, 3, 4, 5, 6, 12])
        for fr in out.frames:
            if 1 <= fr.frame_idx <= 5:
                self.assertIsNotNone(fr.near)
                self.assertFalse(fr.near.is_manual)
                self.assertEqual(fr.near.loss_weight, 0.5)

    def test_metrics_pck_penalizes_missing_and_skips_uncertain(self):
        gt = [
            FrameAnnotation(
                frame_idx=0,
                timestamp_sec=0.0,
                near=PlayerAnnotation(bev_m=(4.0, 11.0), action_tag="normal", certainty_tag="certain"),
                far=PlayerAnnotation(bev_m=(4.0, 4.0), action_tag="normal", certainty_tag="certain"),
            ),
            FrameAnnotation(
                frame_idx=3,
                timestamp_sec=0.1,
                near=PlayerAnnotation(bev_m=(3.0, 12.0), action_tag="jump", certainty_tag="certain"),
                far=PlayerAnnotation(bev_m=(5.0, 3.0), action_tag="occluded", certainty_tag="certain"),
            ),
            FrameAnnotation(
                frame_idx=6,
                timestamp_sec=0.2,
                near=PlayerAnnotation(
                    bev_m=(3.5, 10.0),
                    action_tag="occluded",
                    certainty_tag="uncertain",
                    loss_weight=0.0,
                ),
            ),
        ]

        preds = {
            0: {"near": (4.2, 11.0), "far": None},
            3: {"near": (3.0, 12.3), "far": (5.8, 3.0)},
            6: {"near": (0.0, 0.0), "far": None},
        }

        rep = evaluate_predictions(gt, preds, model_name="TestModel", fps=30.0)
        self.assertEqual(rep.n_uncertain_skipped, 1)
        self.assertEqual(rep.overall.n_valid, 4)
        self.assertEqual(rep.overall.n_detected, 3)
        self.assertEqual(rep.overall.n_missed, 1)
        self.assertAlmostEqual(rep.overall.missing_rate_pct, 25.0)
        self.assertAlmostEqual(rep.overall.mpe_cm, (20.0 + 30.0 + 80.0) / 3.0, places=2)
        # PCK@0.5m tính trên TỔNG 4 mẫu hợp lệ (mất dấu = 0 điểm): 2 / 4 = 50.0%
        self.assertAlmostEqual(rep.overall.pck_05m_pct, 50.0)
        self.assertAlmostEqual(rep.by_action["normal"].missing_rate_pct, 50.0)
        self.assertAlmostEqual(rep.by_action["normal"].pck_05m_pct, 50.0)
        self.assertAlmostEqual(rep.by_action["jump"].pck_05m_pct, 100.0)
        self.assertAlmostEqual(rep.by_action["occluded"].pck_05m_pct, 0.0)


if __name__ == "__main__":
    unittest.main()
