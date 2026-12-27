\
\
\
\
\


from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from .config import CourtBEVConfig, DEFAULT_CONFIG, PLAYER_FAR, PLAYER_NEAR
from .geometry import is_inside_bev, project_bev_m_to_image, project_image_to_bev_m


@dataclass
class BaselineConfig:


    method: str = "median"
    diff_threshold: int = 28
    mog2_history: int = 300
    mog2_var_threshold: float = 36.0
    morph_open_ksize: int = 3
    morph_close_ksize: int = 9
    min_contour_area_near: int = 250
    min_contour_area_far: int = 100


@dataclass
class BaselineDetection:


    bbox_xywh: Optional[Tuple[int, int, int, int]] = None
    foot_image_xy: Optional[Tuple[float, float]] = None
    bev_m: Optional[Tuple[float, float]] = None


class ClassicalCourtBaseline:


    def __init__(
        self,
        H_img_to_m: np.ndarray,
        frame_shape: Tuple[int, int],
        base_cfg: BaselineConfig = BaselineConfig(),
        court_cfg: CourtBEVConfig = DEFAULT_CONFIG,
    ) -> None:
        self.H_img_to_m = np.asarray(H_img_to_m, dtype=np.float64)
        self.frame_h, self.frame_w = int(frame_shape[0]), int(frame_shape[1])
        self.base_cfg = base_cfg
        self.court_cfg = court_cfg

        self._median_bg_bgr: Optional[np.ndarray] = None
        self._mog2: Optional[cv2.BackgroundSubtractorMOG2] = None

        if base_cfg.method == "mog2":
            self._mog2 = cv2.createBackgroundSubtractorMOG2(
                history=base_cfg.mog2_history,
                varThreshold=base_cfg.mog2_var_threshold,
                detectShadows=True,
            )
        elif base_cfg.method != "median":
            raise ValueError(f"method phải là 'median' hoặc 'mog2', nhận: {base_cfg.method}")


        self.court_roi_mask = self._build_full_court_mask()

    def fit_median_background(self, sample_frames_bgr: list[np.ndarray]) -> None:

        if not sample_frames_bgr:
            raise ValueError("Cần ít nhất 1 frame để tính ảnh nền trung vị.")
        self._median_bg_bgr = np.median(
            np.stack(sample_frames_bgr, axis=0), axis=0
        ).astype(np.uint8)

    def predict_frame(
        self, frame_bgr: np.ndarray
    ) -> Dict[str, BaselineDetection]:

        fg_mask = self._extract_foreground_mask(frame_bgr)
        masked = cv2.bitwise_and(fg_mask, self.court_roi_mask)
        contours, _ = cv2.findContours(
            masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best_near: Tuple[float, BaselineDetection] = (0.0, BaselineDetection())
        best_far: Tuple[float, BaselineDetection] = (0.0, BaselineDetection())

        for c in contours:
            area = float(cv2.contourArea(c))
            x, y, w, h = cv2.boundingRect(c)
            foot_u = x + w / 2.0
            foot_v = float(y + h)
            x_m, y_m = project_image_to_bev_m(self.H_img_to_m, foot_u, foot_v)
            if not is_inside_bev(x_m, y_m, self.court_cfg):
                continue

            det = BaselineDetection(
                bbox_xywh=(int(x), int(y), int(w), int(h)),
                foot_image_xy=(foot_u, foot_v),
                bev_m=(x_m, y_m),
            )
            if y_m >= self.court_cfg.net_y_m:
                if area >= self.base_cfg.min_contour_area_near and area > best_near[0]:
                    best_near = (area, det)
            else:
                if area >= self.base_cfg.min_contour_area_far and area > best_far[0]:
                    best_far = (area, det)

        return {PLAYER_NEAR: best_near[1], PLAYER_FAR: best_far[1]}

    def _extract_foreground_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.base_cfg.method == "median":
            if self._median_bg_bgr is None:
                raise RuntimeError(
                    "Chưa gọi fit_median_background() trước khi chạy chế độ 'median'."
                )
            diff_bgr = cv2.absdiff(frame_bgr, self._median_bg_bgr)
            diff_max = np.max(diff_bgr, axis=2)
            _, mask = cv2.threshold(
                diff_max, self.base_cfg.diff_threshold, 255, cv2.THRESH_BINARY
            )
        else:
            assert self._mog2 is not None
            raw = self._mog2.apply(frame_bgr)

            mask = np.where(raw == 255, 255, 0).astype(np.uint8)

        k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.base_cfg.morph_open_ksize, self.base_cfg.morph_open_ksize),
        )
        k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.base_cfg.morph_close_ksize, self.base_cfg.morph_close_ksize),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        return mask

    def _build_full_court_mask(self) -> np.ndarray:

        c = self.court_cfg
        full_poly_m = [
            (0.0, 0.0),
            (c.bev_width_m, 0.0),
            (c.bev_width_m, c.bev_length_m),
            (0.0, c.bev_length_m),
        ]
        return self._poly_m_to_mask(full_poly_m, top_expand_px=int(self.frame_h * 0.16))

    def _poly_m_to_mask(
        self, poly_m: list[Tuple[float, float]], top_expand_px: int
    ) -> np.ndarray:
        pts_img = []
        for idx, (xm, ym) in enumerate(poly_m):
            u, v = project_bev_m_to_image(self.H_img_to_m, xm, ym)

            if idx in (0, 1):
                v = max(0.0, v - top_expand_px)
            pts_img.append([int(round(u)), int(round(v))])
        mask = np.zeros((self.frame_h, self.frame_w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(pts_img, dtype=np.int32), 255)
        return mask
