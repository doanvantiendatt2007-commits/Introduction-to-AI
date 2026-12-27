from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import (
    PLAYER_FAR,
    PLAYER_NEAR,
    VALID_ACTION_TAGS,
    VALID_CERTAINTY_TAGS,
    VALID_SPLITS,
)


@dataclass
class PlayerAnnotation:


    image_xy: Optional[Tuple[float, float]] = None

    bev_m: Optional[Tuple[float, float]] = None

    action_tag: str = "normal"

    certainty_tag: str = "certain"

    is_manual: bool = True

    loss_weight: float = 1.0

    def validate(self) -> None:
        if self.action_tag not in VALID_ACTION_TAGS:
            raise ValueError(f"action_tag không hợp lệ: {self.action_tag}")
        if self.certainty_tag not in VALID_CERTAINTY_TAGS:
            raise ValueError(f"certainty_tag không hợp lệ: {self.certainty_tag}")
        if self.certainty_tag == "uncertain" and self.loss_weight != 0.0:
            raise ValueError("Nhãn 'uncertain' bắt buộc có loss_weight = 0.0")


@dataclass
class FrameAnnotation:


    frame_idx: int
    timestamp_sec: float
    is_valid_scene: bool = True
    near: Optional[PlayerAnnotation] = None
    far: Optional[PlayerAnnotation] = None

    def get_player(self, player_key: str) -> Optional[PlayerAnnotation]:
        if player_key == PLAYER_NEAR:
            return self.near
        if player_key == PLAYER_FAR:
            return self.far
        raise ValueError(f"player_key không hợp lệ: {player_key}")


@dataclass
class MatchAnnotationFile:


    match_id: str
    video_path: str
    split: str
    fps: float
    width: int
    height: int
    court_corners_px: List[Tuple[float, float]]
    homography_img_to_m: List[List[float]]
    frames: List[FrameAnnotation] = field(default_factory=list)

    def validate(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split không hợp lệ: {self.split}")
        if len(self.court_corners_px) != 4:
            raise ValueError("Phải có đúng 4 góc sân.")
        for fr in self.frames:
            for p in (fr.near, fr.far):
                if p is not None:
                    p.validate()
                    if self.split in ("val", "test") and not p.is_manual:
                        raise ValueError(
                            f"Tập '{self.split}' không được phép chứa nhãn nội suy "
                            f"(frame {fr.frame_idx})!"
                        )

    def save(self, path: str | Path) -> None:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "MatchAnnotationFile":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)

        frames: List[FrameAnnotation] = []
        for fr in raw.get("frames", []):
            near = _parse_player(fr.get("near"))
            far = _parse_player(fr.get("far"))
            frames.append(
                FrameAnnotation(
                    frame_idx=int(fr["frame_idx"]),
                    timestamp_sec=float(fr["timestamp_sec"]),
                    is_valid_scene=bool(fr.get("is_valid_scene", True)),
                    near=near,
                    far=far,
                )
            )

        obj = cls(
            match_id=raw["match_id"],
            video_path=raw["video_path"],
            split=raw["split"],
            fps=float(raw["fps"]),
            width=int(raw["width"]),
            height=int(raw["height"]),
            court_corners_px=[tuple(pt) for pt in raw["court_corners_px"]],
            homography_img_to_m=raw["homography_img_to_m"],
            frames=frames,
        )
        obj.validate()
        return obj


def _parse_player(data: Optional[Dict]) -> Optional[PlayerAnnotation]:
    if data is None:
        return None
    return PlayerAnnotation(
        image_xy=tuple(data["image_xy"]) if data.get("image_xy") is not None else None,
        bev_m=tuple(data["bev_m"]) if data.get("bev_m") is not None else None,
        action_tag=data.get("action_tag", "normal"),
        certainty_tag=data.get("certainty_tag", "certain"),
        is_manual=bool(data.get("is_manual", True)),
        loss_weight=float(data.get("loss_weight", 1.0)),
    )
