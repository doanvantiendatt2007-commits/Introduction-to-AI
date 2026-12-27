from typing import Iterable, Tuple
import cv2
import numpy as np

from .config import CourtBEVConfig, DEFAULT_CONFIG


def px_to_meter(
    x_px: float, y_px: float, cfg: CourtBEVConfig = DEFAULT_CONFIG
) -> Tuple[float, float]:
\
\
\
\
\

    x_m = (float(x_px) + 0.5) * cfg.meters_per_pixel
    y_m = (float(y_px) + 0.5) * cfg.meters_per_pixel
    return x_m, y_m


def meter_to_px(
    x_m: float, y_m: float, cfg: CourtBEVConfig = DEFAULT_CONFIG
) -> Tuple[float, float]:
\
\
\
\
\

    x_px = (float(x_m) / cfg.meters_per_pixel) - 0.5
    y_px = (float(y_m) / cfg.meters_per_pixel) - 0.5
    return x_px, y_px


def compute_temporal_stride(fps: float, cfg: CourtBEVConfig = DEFAULT_CONFIG) -> int:

    if fps <= 0:
        raise ValueError(f"FPS phải dương, nhận được: {fps}")
    return max(1, int(round(cfg.delta_t_sec * fps)))


def compute_homography_from_court_corners(
    image_corners_px: Iterable[Tuple[float, float]],
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
) -> np.ndarray:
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

    src = np.asarray(list(image_corners_px), dtype=np.float64)
    if src.shape != (4, 2):
        raise ValueError(f"Cần đúng 4 góc sân dạng (4, 2), nhận được {src.shape}")

    dst = np.asarray(cfg.court_corners_m, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        raise RuntimeError("Không thể tính ma trận Homography từ 4 điểm đã chọn.")
    return H


def project_image_to_bev_m(
    H_img_to_m: np.ndarray, u_px: float, v_px: float
) -> Tuple[float, float]:

    pt = np.array([[[float(u_px), float(v_px)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, np.asarray(H_img_to_m, dtype=np.float64))
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def project_bev_m_to_image(
    H_img_to_m: np.ndarray, x_m: float, y_m: float
) -> Tuple[float, float]:

    H_inv = np.linalg.inv(np.asarray(H_img_to_m, dtype=np.float64))
    pt = np.array([[[float(x_m), float(y_m)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, H_inv)
    return float(out[0, 0, 0]), float(out[0, 0, 1])


def is_inside_bev(
    x_m: float, y_m: float, cfg: CourtBEVConfig = DEFAULT_CONFIG
) -> bool:

    return 0.0 <= x_m <= cfg.bev_width_m and 0.0 <= y_m <= cfg.bev_length_m


def draw_court_overlay_on_image(
    image_bgr: np.ndarray,
    H_img_to_m: np.ndarray,
    cfg: CourtBEVConfig = DEFAULT_CONFIG,
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> np.ndarray:

    vis = image_bgr.copy()
    for (x1_m, y1_m), (x2_m, y2_m) in _get_bwf_court_lines_m(cfg):
        u1, v1 = project_bev_m_to_image(H_img_to_m, x1_m, y1_m)
        u2, v2 = project_bev_m_to_image(H_img_to_m, x2_m, y2_m)
        cv2.line(vis, (int(round(u1)), int(round(v1))), (int(round(u2)), int(round(v2))), color, thickness, cv2.LINE_AA)
    return vis


def draw_bev_court_canvas(
    scale: int = 4, cfg: CourtBEVConfig = DEFAULT_CONFIG
) -> np.ndarray:
\
\
\
\

    h = cfg.bev_height_px * scale
    w = cfg.bev_width_px * scale
    canvas = np.full((h, w, 3), (75, 115, 55), dtype=np.uint8)

    def to_canvas(x_m: float, y_m: float) -> Tuple[int, int]:
        x_px, y_px = meter_to_px(x_m, y_m, cfg)
        return int(round((x_px + 0.5) * scale)), int(round((y_px + 0.5) * scale))


    tl = to_canvas(*cfg.court_corners_m[0])
    br = to_canvas(*cfg.court_corners_m[2])
    cv2.rectangle(canvas, tl, br, (95, 145, 70), thickness=-1)


    for (x1_m, y1_m), (x2_m, y2_m) in _get_bwf_court_lines_m(cfg):
        p1 = to_canvas(x1_m, y1_m)
        p2 = to_canvas(x2_m, y2_m)
        cv2.line(canvas, p1, p2, (245, 245, 245), thickness=max(1, scale // 2), lineType=cv2.LINE_AA)


    net_l = to_canvas(cfg.margin_x_m, cfg.net_y_m)
    net_r = to_canvas(cfg.margin_x_m + cfg.court_width_doubles_m, cfg.net_y_m)
    cv2.line(canvas, net_l, net_r, (200, 230, 255), thickness=max(2, scale // 2 + 1), lineType=cv2.LINE_AA)

    return canvas


def _get_bwf_court_lines_m(
    cfg: CourtBEVConfig,
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...]:

    x0 = cfg.margin_x_m
    x1 = x0 + cfg.court_width_doubles_m
    y0 = cfg.margin_y_m
    y1 = y0 + cfg.court_length_m


    s_off = (cfg.court_width_doubles_m - cfg.court_width_singles_m) / 2.0
    xs0 = x0 + s_off
    xs1 = x1 - s_off
    xm = (x0 + x1) / 2.0


    y_net = cfg.net_y_m
    y_short_far = y_net - 1.98
    y_short_near = y_net + 1.98
    y_long_far = y0 + 0.76
    y_long_near = y1 - 0.76

    return (

        ((x0, y0), (x1, y0)),
        ((x0, y1), (x1, y1)),
        ((x0, y0), (x0, y1)),
        ((x1, y0), (x1, y1)),

        ((xs0, y0), (xs0, y1)),
        ((xs1, y0), (xs1, y1)),

        ((x0, y_long_far), (x1, y_long_far)),
        ((x0, y_long_near), (x1, y_long_near)),

        ((x0, y_short_far), (x1, y_short_far)),
        ((x0, y_short_near), (x1, y_short_near)),

        ((xm, y0), (xm, y_short_far)),
        ((xm, y_short_near), (xm, y1)),

        ((x0, y_net), (x1, y_net)),
    )
