\
\
\
\
\
\
\
\


from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import DEFAULT_CONFIG, PLAYER_CHANNELS, VALID_ACTION_TAGS
from .dataset_schema import FrameAnnotation


@dataclass
class GroupMetrics:


    n_valid: int
    n_detected: int
    n_missed: int
    missing_rate_pct: float
    mpe_cm: Optional[float]
    pck_05m_pct: float


@dataclass
class EvaluationReport:


    model_name: str
    fps: float
    n_uncertain_skipped: int
    overall: GroupMetrics
    by_action: Dict[str, GroupMetrics]

    def to_markdown_table(self) -> str:
        lines = [
            f"### Kết quả đánh giá: `{self.model_name}` (FPS: **{self.fps:.2f}**, nhãn `uncertain` bỏ qua: {self.n_uncertain_skipped})",
            "",
            "| Nhóm tình huống | Số mẫu hợp lệ | Phát hiện | Mất dấu | Missing Rate (%) | MPE (cm) | PCK@0.5m (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rows = [("overall", self.overall)] + [
            (tag, self.by_action[tag]) for tag in VALID_ACTION_TAGS
        ]
        for name, gm in rows:
            mpe_str = f"{gm.mpe_cm:.2f}" if gm.mpe_cm is not None else "N/A"
            lines.append(
                f"| `{name}` | {gm.n_valid} | {gm.n_detected} | {gm.n_missed} "
                f"| {gm.missing_rate_pct:.2f}% | {mpe_str} | {gm.pck_05m_pct:.2f}% |"
            )
        return "\n".join(lines)


def evaluate_predictions(
    gt_frames: List[FrameAnnotation],
    predictions: Dict[int, Dict[str, Optional[Tuple[float, float]]]],
    model_name: str,
    fps: float,
    pck_threshold_m: float = DEFAULT_CONFIG.pck_threshold_m,
) -> EvaluationReport:
\
\
\
\
\
\
\
\


    records_by_action: Dict[str, List[Tuple[bool, Optional[float]]]] = {
        tag: [] for tag in VALID_ACTION_TAGS
    }
    all_records: List[Tuple[bool, Optional[float]]] = []
    n_uncertain_skipped = 0

    for fr in gt_frames:
        if not fr.is_valid_scene:
            continue
        pred_frame = predictions.get(fr.frame_idx, {})

        for pkey in PLAYER_CHANNELS:
            gt_p = fr.get_player(pkey)
            if gt_p is None or gt_p.bev_m is None:
                continue
            if gt_p.certainty_tag != "certain":
                n_uncertain_skipped += 1
                continue

            pred_xy = pred_frame.get(pkey, None)
            if pred_xy is None:
                rec = (False, None)
            else:
                err_m = float(
                    np.hypot(pred_xy[0] - gt_p.bev_m[0], pred_xy[1] - gt_p.bev_m[1])
                )
                rec = (True, err_m)

            all_records.append(rec)
            records_by_action[gt_p.action_tag].append(rec)

    overall = _summarize_group(all_records, pck_threshold_m)
    by_action = {
        tag: _summarize_group(records_by_action[tag], pck_threshold_m)
        for tag in VALID_ACTION_TAGS
    }
    return EvaluationReport(
        model_name=model_name,
        fps=fps,
        n_uncertain_skipped=n_uncertain_skipped,
        overall=overall,
        by_action=by_action,
    )


def _summarize_group(
    records: List[Tuple[bool, Optional[float]]],
    pck_threshold_m: float,
) -> GroupMetrics:
    n_valid = len(records)
    if n_valid == 0:
        return GroupMetrics(
            n_valid=0,
            n_detected=0,
            n_missed=0,
            missing_rate_pct=0.0,
            mpe_cm=None,
            pck_05m_pct=0.0,
        )

    detected_errors_m = [err for det, err in records if det and err is not None]
    n_detected = len(detected_errors_m)
    n_missed = n_valid - n_detected

    missing_rate_pct = 100.0 * n_missed / n_valid
    mpe_cm = (
        float(np.mean(detected_errors_m) * 100.0) if n_detected > 0 else None
    )

    n_correct = sum(1 for err in detected_errors_m if err <= pck_threshold_m)
    pck_05m_pct = 100.0 * n_correct / n_valid

    return GroupMetrics(
        n_valid=n_valid,
        n_detected=n_detected,
        n_missed=n_missed,
        missing_rate_pct=missing_rate_pct,
        mpe_cm=mpe_cm,
        pck_05m_pct=pck_05m_pct,
    )
