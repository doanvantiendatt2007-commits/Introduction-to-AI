from typing import Iterable, Optional, Tuple
import cv2
import numpy as np

from .config import CourtBEVConfig, DEFAULT_CONFIG
from .geometry import draw_bev_court_canvas, meter_to_px, px_to_meter


def generate_gaussian_heatmap(
    center_m: Optional[Tuple[float, float]],
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
    sigma_px: Optional[float] = None,
) -> np.ndarray:

    h, w = cfg.bev_height_px, cfg.bev_width_px
    heatmap = np.zeros((h, w), dtype=np.float32)
    if center_m is None:
        return heatmap

    cx, cy = meter_to_px(center_m[0], center_m[1], cfg)
    if cx < -3 * cfg.gaussian_sigma_px or cx > w + 3 * cfg.gaussian_sigma_px:
        return heatmap
    if cy < -3 * cfg.gaussian_sigma_px or cy > h + 3 * cfg.gaussian_sigma_px:
        return heatmap

    sigma = cfg.gaussian_sigma_px if sigma_px is None else float(sigma_px)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
    heatmap = np.exp(-dist_sq / (2.0 * sigma * sigma)).astype(np.float32)
    return heatmap


def extract_peak_meter(
    heatmap: np.ndarray,
    threshold: float = 0.35,
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
) -> Tuple[Optional[Tuple[float, float]], float]:

    peak_val = float(np.max(heatmap))
    if peak_val < threshold:
        return None, peak_val
    flat_idx = int(np.argmax(heatmap))
    y_px, x_px = divmod(flat_idx, heatmap.shape[1])
    return px_to_meter(x_px, y_px, cfg), peak_val


def accumulate_activity_heatmap(
    points_m: Iterable[Tuple[float, float]],
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
    blur_sigma_px: float = 4.0,
) -> np.ndarray:

    h, w = cfg.bev_height_px, cfg.bev_width_px
    acc = np.zeros((h, w), dtype=np.float32)
    for x_m, y_m in points_m:
        x_px, y_px = meter_to_px(x_m, y_m, cfg)
        ix, iy = int(round(x_px)), int(round(y_px))
        if 0 <= ix < w and 0 <= iy < h:
            acc[iy, ix] += 1.0

    if np.max(acc) > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=blur_sigma_px, sigmaY=blur_sigma_px)
        acc = acc / (float(np.max(acc)) + 1e-8)
    return acc


def render_heatmap_on_court(
    density_map: np.ndarray,
    scale: int = 4,
    alpha: float = 0.65,
    min_display_thresh: float = 0.05,
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
) -> np.ndarray:

    canvas = draw_bev_court_canvas(scale=scale, cfg=cfg)
    h, w = canvas.shape[:2]

    resized = cv2.resize(density_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized = np.clip(resized, 0.0, 1.0)

    colored = cv2.applyColorMap((resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = resized >= min_display_thresh

    blended = canvas.copy()
    blended[mask] = (
        (1.0 - alpha) * canvas[mask].astype(np.float32)
        + alpha * colored[mask].astype(np.float32)
    ).astype(np.uint8)
    return blended
