\
\
\
\


import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.config import PLAYER_CHANNELS
from badminton_bev.dataset_schema import MatchAnnotationFile
from badminton_bev.interpolation import interpolate_train_match


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm duyệt & xây dựng dataset chuẩn.")
    parser.add_argument("--ann-dir", required=True, help="Thư mục chứa các file JSON gán nhãn.")
    parser.add_argument("--out-dir", required=True, help="Thư mục xuất JSON đã xử lý.")
    parser.add_argument("--no-interp", action="store_true", help="Tắt nội suy trên tập Train.")
    args = parser.parse_args()

    ann_files = sorted(Path(args.ann_dir).glob("*.json"))
    if not ann_files:
        raise FileNotFoundError(f"Không tìm thấy file JSON nào trong {args.ann_dir}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_matches = {}
    stats = {s: Counter() for s in ("train", "val", "test")}

    for fp in ann_files:
        match = MatchAnnotationFile.load(fp)
        if match.match_id in seen_matches:
            raise ValueError(
                f"Trùng match_id '{match.match_id}' giữa {seen_matches[match.match_id]} và {fp}! "
                "Vi phạm quy tắc chia tập theo trận đấu."
            )
        seen_matches[match.match_id] = fp

        if match.split == "train" and not args.no_interp:
            match = interpolate_train_match(match)

        out_path = out_dir / fp.name
        match.save(out_path)

        c = stats[match.split]
        c["matches"] += 1
        c["frames"] += len(match.frames)
        for fr in match.frames:
            if not fr.is_valid_scene:
                c["invalid_scenes"] += 1
                continue
            for pkey in PLAYER_CHANNELS:
                p = fr.get_player(pkey)
                if p is None or p.bev_m is None:
                    continue
                c["samples_total"] += 1
                c[f"tag_{p.action_tag}"] += 1
                c[f"cert_{p.certainty_tag}"] += 1
                c["manual" if p.is_manual else "interpolated"] += 1

    print("=== THỐNG KÊ DATASET ĐÃ KIỂM DUYỆT ===")
    for split in ("train", "val", "test"):
        c = stats[split]
        print(
            f"[{split.upper():5s}] matches={c['matches']} | frames={c['frames']} | "
            f"samples={c['samples_total']} (manual={c['manual']}, interp={c['interpolated']}) | "
            f"normal={c['tag_normal']}, jump={c['tag_jump']}, occluded={c['tag_occluded']} | "
            f"certain={c['cert_certain']}, uncertain={c['cert_uncertain']}"
        )


if __name__ == "__main__":
    main()
