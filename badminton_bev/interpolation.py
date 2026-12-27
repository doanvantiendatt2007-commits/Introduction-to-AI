from copy import deepcopy
from typing import Dict, List, Optional
import numpy as np

from .config import PLAYER_CHANNELS
from .dataset_schema import FrameAnnotation, MatchAnnotationFile, PlayerAnnotation
from .geometry import project_image_to_bev_m


def interpolate_train_match(
    match: MatchAnnotationFile,
    max_gap_sec: float = 0.50,
    max_speed_mps: float = 8.0,
    interp_loss_weight: float = 0.5,
) -> MatchAnnotationFile:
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

    if match.split != "train":
        raise ValueError(
            f"Chỉ được phép nội suy trên tập 'train', không được phép trên '{match.split}'!"
        )

    H = np.asarray(match.homography_img_to_m, dtype=np.float64)
    manual_frames = sorted(match.frames, key=lambda fr: fr.frame_idx)
    frame_map: Dict[int, FrameAnnotation] = {
        fr.frame_idx: deepcopy(fr) for fr in manual_frames
    }

    for i in range(len(manual_frames) - 1):
        f1 = manual_frames[i]
        f2 = manual_frames[i + 1]
        if not (f1.is_valid_scene and f2.is_valid_scene):
            continue

        dt = (f2.frame_idx - f1.frame_idx) / match.fps
        if dt <= 0.0 or dt > max_gap_sec or (f2.frame_idx - f1.frame_idx) <= 1:
            continue

        for pkey in PLAYER_CHANNELS:
            p1 = f1.get_player(pkey)
            p2 = f2.get_player(pkey)
            if not _is_interpolatable_pair(p1, p2, dt, max_speed_mps):
                continue

            assert p1 is not None and p2 is not None
            assert p1.image_xy is not None and p2.image_xy is not None

            for f_idx in range(f1.frame_idx + 1, f2.frame_idx):
                alpha = (f_idx - f1.frame_idx) / float(f2.frame_idx - f1.frame_idx)
                u = (1.0 - alpha) * p1.image_xy[0] + alpha * p2.image_xy[0]
                v = (1.0 - alpha) * p1.image_xy[1] + alpha * p2.image_xy[1]
                x_m, y_m = project_image_to_bev_m(H, u, v)

                interp_p = PlayerAnnotation(
                    image_xy=(float(u), float(v)),
                    bev_m=(float(x_m), float(y_m)),
                    action_tag="normal",
                    certainty_tag="certain",
                    is_manual=False,
                    loss_weight=interp_loss_weight,
                )

                if f_idx not in frame_map:
                    frame_map[f_idx] = FrameAnnotation(
                        frame_idx=f_idx,
                        timestamp_sec=f_idx / match.fps,
                        is_valid_scene=True,
                    )
                if pkey == "near" and frame_map[f_idx].near is None:
                    frame_map[f_idx].near = interp_p
                elif pkey == "far" and frame_map[f_idx].far is None:
                    frame_map[f_idx].far = interp_p

    out = deepcopy(match)
    out.frames = sorted(frame_map.values(), key=lambda fr: fr.frame_idx)
    out.validate()
    return out


def _is_interpolatable_pair(
    p1: Optional[PlayerAnnotation],
    p2: Optional[PlayerAnnotation],
    dt: float,
    max_speed_mps: float,
) -> bool:
    if p1 is None or p2 is None:
        return False
    if not (p1.is_manual and p2.is_manual):
        return False
    if p1.action_tag != "normal" or p2.action_tag != "normal":
        return False
    if p1.certainty_tag != "certain" or p2.certainty_tag != "certain":
        return False
    if p1.image_xy is None or p2.image_xy is None:
        return False
    if p1.bev_m is None or p2.bev_m is None:
        return False

    dist_m = float(np.hypot(p2.bev_m[0] - p1.bev_m[0], p2.bev_m[1] - p1.bev_m[1]))
    return (dist_m / dt) <= max_speed_mps
