\
\
\
\
\
\
\


from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from .config import CourtBEVConfig, DEFAULT_CONFIG
from .geometry import _get_bwf_court_lines_m, project_bev_m_to_image


@dataclass
class SceneFilterConfig:
    line_thickness_px: int = 5
    white_v_min: int = 165
    white_s_max: int = 95
    min_line_score: float = 0.28
    min_hist_corr: float = 0.65


class ValidCourtSceneFilter:


    def __init__(
        self,
        H_img_to_m: np.ndarray,
        frame_shape: Tuple[int, int],
        filter_cfg: SceneFilterConfig = SceneFilterConfig(),
        court_cfg: CourtBEVConfig = DEFAULT_CONFIG,
        ref_frame_bgr: Optional[np.ndarray] = None,
    ) -> None:
        self.H_img_to_m = np.asarray(H_img_to_m, dtype=np.float64)
        self.frame_h, self.frame_w = int(frame_shape[0]), int(frame_shape[1])
        self.cfg = filter_cfg
        self.court_cfg = court_cfg

        self.line_mask = self._build_court_line_mask()
        self.court_poly_mask = self._build_court_interior_mask()
        self._line_pixel_count = max(1, int(np.count_nonzero(self.line_mask)))

        self._ref_hist: Optional[np.ndarray] = None
        if ref_frame_bgr is not None:
            self.set_reference_frame(ref_frame_bgr)

    def set_reference_frame(self, ref_frame_bgr: np.ndarray) -> None:

        self._ref_hist = self._compute_court_hsv_hist(ref_frame_bgr)

    def score_frame(self, frame_bgr: np.ndarray) -> Tuple[float, Optional[float]]:

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]

        white_mask = (v_ch >= self.cfg.white_v_min) & (s_ch <= self.cfg.white_s_max)
        matched = np.count_nonzero(white_mask & (self.line_mask > 0))
        line_score = float(matched) / self._line_pixel_count

        hist_corr = None
        if self._ref_hist is not None:
            cur_hist = self._compute_court_hsv_hist(frame_bgr)
            hist_corr = float(
                cv2.compareHist(self._ref_hist, cur_hist, cv2.HISTCMP_CORREL)
            )
        return line_score, hist_corr

    def is_valid_court(self, frame_bgr: np.ndarray) -> bool:

        line_score, hist_corr = self.score_frame(frame_bgr)
        if line_score < self.cfg.min_line_score:
            return False
        if hist_corr is not None and hist_corr < self.cfg.min_hist_corr:
            return False
        return True

    def _build_court_line_mask(self) -> np.ndarray:
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)

        lines = _get_bwf_court_lines_m(self.court_cfg)[:-1]
        for (x1_m, y1_m), (x2_m, y2_m) in lines:
            u1, v1 = project_bev_m_to_image(self.H_img_to_m, x1_m, y1_m)
            u2, v2 = project_bev_m_to_image(self.H_img_to_m, x2_m, y2_m)
            cv2.line(
                mask,
                (int(round(u1)), int(round(v1))),
                (int(round(u2)), int(round(v2))),
                255,
                thickness=self.cfg.line_thickness_px,
            )
        return mask

    def _build_court_interior_mask(self) -> np.ndarray:
        pts = [
            project_bev_m_to_image(self.H_img_to_m, xm, ym)
            for xm, ym in self.court_cfg.court_corners_m
        ]
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(pts, dtype=np.int32), 255)
        return mask

    def _compute_court_hsv_hist(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], self.court_poly_mask, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist
