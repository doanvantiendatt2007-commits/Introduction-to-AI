\
\
\
\


import argparse
from pathlib import Path
import sys
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from badminton_bev.dataset_schema import MatchAnnotationFile
from badminton_bev.geometry import compute_temporal_stride


def extract_match_frames(
    match: MatchAnnotationFile, cache_root: Path, img_size: int = 256
) -> int:
    stride = compute_temporal_stride(match.fps)
    needed = set()
    for fr in match.frames:
        if not fr.is_valid_scene:
            continue

        needed.add(max(0, fr.frame_idx - stride))
        needed.add(fr.frame_idx)
        needed.add(fr.frame_idx + stride)

    out_dir = cache_root / match.match_id
    out_dir.mkdir(parents=True, exist_ok=True)

    missing = {idx for idx in needed if not (out_dir / f"{idx:06d}.jpg").exists()}
    if not missing:
        print(f"[SKIP] {match.match_id}: đã cache đủ {len(needed)} ảnh.")
        return len(needed)

    max_needed = max(missing)
    cap = cv2.VideoCapture(match.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {match.video_path}")

    saved = 0
    cur_idx = 0
    while cur_idx <= max_needed:
        ok, frame = cap.read()
        if not ok:
            break
        if cur_idx in missing:
            resized = cv2.resize(
                frame, (img_size, img_size), interpolation=cv2.INTER_AREA
            )
            cv2.imwrite(
                str(out_dir / f"{cur_idx:06d}.jpg"),
                resized,
                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
            )
            saved += 1
        cur_idx += 1

    cap.release()
    print(f"[OK] {match.match_id} ({match.split}): đã trích mới {saved} ảnh (tổng cần {len(needed)}).")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích xuất cache frame 256x256 cho huấn luyện.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--cache-dir", default="data/frames_cache")
    parser.add_argument("--img-size", type=int, default=256)
    args = parser.parse_args()

    cache_root = Path(args.cache_dir)
    json_files = sorted(Path(args.processed_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"Không có file JSON nào trong {args.processed_dir}")

    for fp in json_files:
        match = MatchAnnotationFile.load(fp)
        extract_match_frames(match, cache_root, img_size=args.img_size)


if __name__ == "__main__":
    main()
