"""Unit tests cho hệ tọa độ BEV, Homography và Gaussian Heatmap (Giai đoạn 0)."""

import unittest
import numpy as np

from badminton_bev.config import DEFAULT_CONFIG
from badminton_bev.geometry import (
    compute_homography_from_court_corners,
    compute_temporal_stride,
    meter_to_px,
    project_bev_m_to_image,
    project_image_to_bev_m,
    px_to_meter,
)
from badminton_bev.heatmap import extract_peak_meter, generate_gaussian_heatmap


class TestGeometry(unittest.TestCase):
    def test_bev_grid_dimensions_and_isotropy(self):
        cfg = DEFAULT_CONFIG
        self.assertEqual(cfg.bev_height_px, 160)
        self.assertEqual(cfg.bev_width_px, 80)
        self.assertEqual(cfg.bev_height_px % 16, 0)
        self.assertEqual(cfg.bev_width_px % 16, 0)
        self.assertAlmostEqual(cfg.bev_length_m / cfg.bev_height_px, cfg.meters_per_pixel)
        self.assertAlmostEqual(cfg.bev_width_m / cfg.bev_width_px, cfg.meters_per_pixel)

    def test_px_meter_roundtrip_zero_error(self):
        test_points_px = [(0.0, 0.0), (12.3, 45.7), (79.0, 159.0), (39.5, 79.5)]
        for x_px, y_px in test_points_px:
            x_m, y_m = px_to_meter(x_px, y_px)
            rx_px, ry_px = meter_to_px(x_m, y_m)
            self.assertLess(abs(rx_px - x_px), 1e-12)
            self.assertLess(abs(ry_px - y_px), 1e-12)

    def test_temporal_stride_consistency(self):
        self.assertEqual(compute_temporal_stride(30.0), 3)
        self.assertEqual(compute_temporal_stride(60.0), 6)
        self.assertEqual(compute_temporal_stride(25.0), 2)
        self.assertEqual(compute_temporal_stride(10.0), 1)
        with self.assertRaises(ValueError):
            compute_temporal_stride(0.0)

    def test_homography_roundtrip_corners(self):
        img_corners = [
            (190.0, 130.0),  # TL (far-left)
            (450.0, 130.0),  # TR (far-right)
            (560.0, 420.0),  # BR (near-right)
            (80.0, 420.0),   # BL (near-left)
        ]
        H = compute_homography_from_court_corners(img_corners)
        for (u, v), (exp_xm, exp_ym) in zip(img_corners, DEFAULT_CONFIG.court_corners_m):
            xm, ym = project_image_to_bev_m(H, u, v)
            self.assertLess(abs(xm - exp_xm), 1e-6)
            self.assertLess(abs(ym - exp_ym), 1e-6)

            ru, rv = project_bev_m_to_image(H, xm, ym)
            self.assertLess(abs(ru - u), 1e-6)
            self.assertLess(abs(rv - v), 1e-6)

    def test_gaussian_heatmap_peak_recovery(self):
        target_m = (4.05, 11.25)  # Đúng tâm pixel (40, 112)
        hm = generate_gaussian_heatmap(target_m)
        self.assertEqual(hm.shape, (160, 80))
        pred_m, conf = extract_peak_meter(hm, threshold=0.5)
        self.assertIsNotNone(pred_m)
        self.assertGreater(conf, 0.99)
        err_m = float(np.hypot(pred_m[0] - target_m[0], pred_m[1] - target_m[1]))
        self.assertLess(err_m, 1e-5)


if __name__ == "__main__":
    unittest.main()
