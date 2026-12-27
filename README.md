# BadmintonBEV-Net — Giai đoạn 0 (Dataset) & Baseline

Triển khai theo **Kế hoạch v2.1 (đã duyệt)**: hoàn thiện và nghiệm thu **Dataset + Baseline** trước khi chuyển sang **V1**.

## 1. Cấu trúc thư mục
- `badminton_bev/config.py`: Hằng số chuẩn sân BWF và lưới BEV `160 × 80` (`16.0m × 8.0m`, đẳng hướng **10cm/pixel**), bước thời gian cố định $\Delta t = 0.10\text{s}$.
- `badminton_bev/geometry.py`: Quy đổi `px_to_meter` / `meter_to_px`, Homography 4 góc sân, chiếu ngược kiểm chứng vạch sân và vẽ sân 2D chuẩn BWF.
- `badminton_bev/dataset_schema.py`: Schema JSON chuẩn (bắt buộc kiểm tra Val/Test không chứa nhãn nội suy, nhãn `uncertain` có `loss_weight = 0.0`).
- `badminton_bev/interpolation.py`: Nội suy có kiểm soát **chỉ cho tập Train** (`action_tag == 'normal'`, `certainty_tag == 'certain'`, `dt <= 0.5s`, `loss_weight = 0.5`).
- `badminton_bev/baseline.py`: Baseline 100% thuần xử lý ảnh (`Median` / `MOG2` + Morphology + Contour BBox + Homography) giới hạn cho cảnh camera cố định.
- `badminton_bev/metrics.py`: Bộ đánh giá chuẩn gồm **Missing Rate (%)**, **MPE (cm)**, **PCK@0.5m (%)** (tính trên toàn bộ nhãn hợp lệ `certain`, mất dấu = 0 điểm) và **FPS**, tách riêng 4 nhóm `overall / normal / jump / occluded`.
- `tools/`: Bộ CLI `calibrate_court.py`, `annotate_video.py`, `build_dataset.py`, `run_baseline.py`.
- `tests/`: Bộ kiểm thử nghiệm thu Giai đoạn 0 và Baseline.

## 2. Quy trình sử dụng nhanh

### Bước 1: Calibration 4 góc sân (1 lần/video)
```bash
python tools/calibrate_court.py --video data/raw/match1.mp4 --match-id match1 --split train --out data/annotations/match1.json
```
Kiểm tra file `match1.verify.jpg` để chắc chắn vạch sân chiếu ngược khớp với vạch trắng trên video.

### Bước 2: Gán nhãn keyframe
```bash
python tools/annotate_video.py --json data/annotations/match1.json --step 15
```

### Bước 3: Kiểm duyệt Dataset & chạy nội suy có kiểm soát (chỉ cho Train)
```bash
python tools/build_dataset.py --ann-dir data/annotations --out-dir data/processed
```

### Bước 4: Chạy đánh giá Baseline trên tập Test
```bash
python tools/run_baseline.py --json data/processed/match_test.json --method median --out-dir outputs/baseline
```

### Chạy bộ kiểm thử nghiệm thu
```bash
python -m pytest -v
```
