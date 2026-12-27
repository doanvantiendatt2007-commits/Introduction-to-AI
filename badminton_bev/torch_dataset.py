from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CourtBEVConfig, DEFAULT_CONFIG, PLAYER_FAR, PLAYER_NEAR
from .dataset_schema import FrameAnnotation, MatchAnnotationFile
from .geometry import compute_temporal_stride, meter_to_px
from .heatmap import generate_gaussian_heatmap

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class SampleItem:
    match_id: str
    frame_idx: int
    img_path: Path
    frame_ann: FrameAnnotation


class BadmintonBEVDatasetV1(Dataset):


    def __init__(
        self,
        json_paths: List[str | Path],
        cache_dir: str | Path = "data/frames_cache",
        augment: bool = False,
        camera_shift_aug: bool = False,
        manual_only: bool = False,
        cfg: CourtBEVConfig = DEFAULT_CONFIG,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.augment = augment
        self.camera_shift_aug = camera_shift_aug
        self.cfg = cfg
        self.items: List[SampleItem] = []
        self.match_counts: Dict[str, int] = {}

        for jp in json_paths:
            match = MatchAnnotationFile.load(jp)
            m_dir = self.cache_dir / match.match_id
            count = 0
            for fr in match.frames:
                if not fr.is_valid_scene:
                    continue
                if manual_only:
                    has_manual = any(
                        p is not None and p.is_manual and p.bev_m is not None
                        for p in (fr.near, fr.far)
                    )
                    if not has_manual:
                        continue
                img_path = m_dir / f"{fr.frame_idx:06d}.jpg"
                if not img_path.exists():
                    continue
                self.items.append(
                    SampleItem(
                        match_id=match.match_id,
                        frame_idx=fr.frame_idx,
                        img_path=img_path,
                        frame_ann=fr,
                    )
                )
                count += 1
            self.match_counts[match.match_id] = count

    def __len__(self) -> int:
        return len(self.items)

    def get_balanced_sample_weights(self, rare_action_boost: float = 1.0) -> List[float]:
        weights = []
        for it in self.items:
            n_m = max(1, self.match_counts[it.match_id])
            w = 1.0 / float(n_m)
            if rare_action_boost > 1.0:
                has_rare = any(
                    p is not None and p.action_tag in ("jump", "occluded")
                    for p in (it.frame_ann.near, it.frame_ann.far)
                )
                if has_rare:
                    w *= rare_action_boost
            weights.append(w)
        return weights

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        img_bgr = cv2.imread(str(it.img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh cache: {it.img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


        coords_m: List[Optional[Tuple[float, float]]] = [None, None]
        weights = np.zeros((2,), dtype=np.float32)

        for ch, p_ann in enumerate((it.frame_ann.near, it.frame_ann.far)):
            if p_ann is not None and p_ann.bev_m is not None:
                coords_m[ch] = (float(p_ann.bev_m[0]), float(p_ann.bev_m[1]))
                weights[ch] = float(p_ann.loss_weight)

        if self.augment:
            img_rgb, coords_m = self._apply_augmentations(img_rgb, coords_m)


        hms = np.zeros((2, self.cfg.bev_height_px, self.cfg.bev_width_px), dtype=np.float32)
        xy_px = np.zeros((2, 2), dtype=np.float32)

        for ch, pt_m in enumerate(coords_m):
            if pt_m is not None:
                hms[ch] = generate_gaussian_heatmap(pt_m, self.cfg)
                x_px, y_px = meter_to_px(pt_m[0], pt_m[1], self.cfg)
                xy_px[ch, 0] = x_px
                xy_px[ch, 1] = y_px


        img_f = img_rgb.astype(np.float32) / 255.0
        img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(img_f.transpose(2, 0, 1))

        return {
            "image": img_tensor,
            "heatmap": torch.from_numpy(hms),
            "xy_px": torch.from_numpy(xy_px),
            "weights": torch.from_numpy(weights),
            "match_id": it.match_id,
            "frame_idx": it.frame_idx,
        }

    def _apply_augmentations(
        self,
        img_rgb: np.ndarray,
        coords_m: List[Optional[Tuple[float, float]]],
    ) -> Tuple[np.ndarray, List[Optional[Tuple[float, float]]]]:

        if np.random.rand() < 0.5:
            img_rgb = np.ascontiguousarray(img_rgb[:, ::-1, :])
            new_coords: List[Optional[Tuple[float, float]]] = []
            for pt in coords_m:
                if pt is None:
                    new_coords.append(None)
                else:
                    new_coords.append((self.cfg.bev_width_m - pt[0], pt[1]))
            coords_m = new_coords


        if np.random.rand() < 0.8:
            hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.int32)

            dh = int(np.random.randint(-45, 46))
            ds = float(np.random.uniform(0.65, 1.35))
            dv = float(np.random.uniform(0.75, 1.25))
            hsv[:, :, 0] = (hsv[:, :, 0] + dh) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * ds, 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * dv, 0, 255)
            img_rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


        if np.random.rand() < 0.15:
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            img_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        if self.camera_shift_aug and np.random.rand() < 0.85:
            img_rgb = self._apply_camera_geometry_jitter(img_rgb)

        return img_rgb, coords_m

    def _apply_camera_geometry_jitter(self, img_rgb: np.ndarray) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        scale = float(np.random.uniform(0.84, 1.16))
        angle = float(np.random.uniform(-2.5, 2.5))
        tx = float(np.random.uniform(-0.06, 0.06)) * w
        ty = float(np.random.uniform(-0.16, 0.16)) * h

        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        warped = cv2.warpAffine(
            img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 18, 18)
        )

        if np.random.rand() < 0.5:
            margin = 0.045
            src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            jitter = np.random.uniform(-margin, margin, size=(4, 2)).astype(np.float32)
            dst = src + jitter * np.array([w, h], dtype=np.float32)
            P = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(
                warped, P, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 18, 18)
            )
        return warped


class BadmintonBEVDatasetV2(BadmintonBEVDatasetV1):


    def __init__(
        self,
        json_paths: List[str | Path],
        cache_dir: str | Path = "data/frames_cache",
        augment: bool = False,
        manual_only: bool = False,
        cfg: CourtBEVConfig = DEFAULT_CONFIG,
    ) -> None:
        super().__init__(
            json_paths=json_paths,
            cache_dir=cache_dir,
            augment=augment,
            manual_only=manual_only,
            cfg=cfg,
        )
        self.match_strides: Dict[str, int] = {}
        for jp in json_paths:
            match = MatchAnnotationFile.load(jp)
            self.match_strides[match.match_id] = compute_temporal_stride(match.fps, cfg)

    def _load_rgb_with_fallback(self, match_id: str, target_idx: int, fallback_path: Path) -> np.ndarray:
        p = self.cache_dir / match_id / f"{max(0, target_idx):06d}.jpg"
        if not p.exists():
            p = fallback_path
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh cache: {p}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        stride = self.match_strides[it.match_id]

        imgs_rgb = [
            self._load_rgb_with_fallback(it.match_id, it.frame_idx - stride, it.img_path),
            self._load_rgb_with_fallback(it.match_id, it.frame_idx, it.img_path),
            self._load_rgb_with_fallback(it.match_id, it.frame_idx + stride, it.img_path),
        ]

        coords_m: List[Optional[Tuple[float, float]]] = [None, None]
        weights = np.zeros((2,), dtype=np.float32)
        for ch, p_ann in enumerate((it.frame_ann.near, it.frame_ann.far)):
            if p_ann is not None and p_ann.bev_m is not None:
                coords_m[ch] = (float(p_ann.bev_m[0]), float(p_ann.bev_m[1]))
                weights[ch] = float(p_ann.loss_weight)

        if self.augment:
            imgs_rgb, coords_m = self._apply_seq_augmentations(imgs_rgb, coords_m)

        hms = np.zeros((2, self.cfg.bev_height_px, self.cfg.bev_width_px), dtype=np.float32)
        xy_px = np.zeros((2, 2), dtype=np.float32)
        for ch, pt_m in enumerate(coords_m):
            if pt_m is not None:
                hms[ch] = generate_gaussian_heatmap(pt_m, self.cfg)
                x_px, y_px = meter_to_px(pt_m[0], pt_m[1], self.cfg)
                xy_px[ch, 0] = x_px
                xy_px[ch, 1] = y_px

        tensors = []
        for img in imgs_rgb:
            img_f = img.astype(np.float32) / 255.0
            img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
            tensors.append(torch.from_numpy(img_f.transpose(2, 0, 1)))
        seq_tensor = torch.stack(tensors, dim=0)

        return {
            "image": seq_tensor,
            "heatmap": torch.from_numpy(hms),
            "xy_px": torch.from_numpy(xy_px),
            "weights": torch.from_numpy(weights),
            "match_id": it.match_id,
            "frame_idx": it.frame_idx,
        }

    def _apply_seq_augmentations(
        self,
        imgs_rgb: List[np.ndarray],
        coords_m: List[Optional[Tuple[float, float]]],
    ) -> Tuple[List[np.ndarray], List[Optional[Tuple[float, float]]]]:
        if np.random.rand() < 0.5:
            imgs_rgb = [np.ascontiguousarray(im[:, ::-1, :]) for im in imgs_rgb]
            coords_m = [
                None if pt is None else (self.cfg.bev_width_m - pt[0], pt[1])
                for pt in coords_m
            ]

        if np.random.rand() < 0.8:
            dh = int(np.random.randint(-45, 46))
            ds = float(np.random.uniform(0.65, 1.35))
            dv = float(np.random.uniform(0.75, 1.25))
            out_imgs = []
            for im in imgs_rgb:
                hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV).astype(np.int32)
                hsv[:, :, 0] = (hsv[:, :, 0] + dh) % 180
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * ds, 0, 255)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * dv, 0, 255)
                out_imgs.append(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB))
            imgs_rgb = out_imgs

        if np.random.rand() < 0.15:
            out_imgs = []
            for im in imgs_rgb:
                g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
                out_imgs.append(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
            imgs_rgb = out_imgs

        return imgs_rgb, coords_m
