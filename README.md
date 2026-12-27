# BadmintonBEV-Net

Hệ thống tạo heatmap vùng hoạt động vận động viên cầu lông (10 phút) từ góc quay camera truyền hình nghiêng sang mặt phẳng sân 2D (Bird's-Eye-View — `160 × 80`, tỷ lệ đẳng hướng `10 cm/pixel`) mà không sử dụng thư viện nhận diện tư thế có sẵn.

## Cấu trúc dự án
- `badminton_bev/`:
  - `config.py`, `geometry.py`, `heatmap.py`: Hệ tọa độ sân BWF, quy đổi `pixel ↔ meter`, Homography và vẽ sân 2D.
  - `dataset_schema.py`, `interpolation.py`, `scene_filter.py`: Quản lý dữ liệu theo trận đấu, nội suy có kiểm soát (chỉ cho tập `train`), lọc cảnh quay cận mặt/replay.
  - `baseline.py`, `metrics.py`: Baseline tách nền cổ điển (`Median` 3 kênh BGR / `MOG2` + Contour BBox + Homography) và bộ đánh giá (`Missing Rate`, `MPE`, `PCK@0.5m`, `FPS`).
  - `models/bev_net.py`, `losses.py`, `torch_dataset.py`, `plotting.py`: Kiến trúc `BadmintonBEVNetV1`, `BadmintonBEVNetV2`, hàm mất mát Focal + Soft-Argmax và module vẽ đồ thị đánh giá.
- `tools/`: Các công cụ dòng lệnh (`calibrate_court.py`, `annotate_video.py`, `build_dataset.py`, `extract_frames.py`, `run_baseline.py`, `demo_baseline_10min.py`, `train_v1.py`, `train_v2.py`).
- `tests/`: Kiểm thử tự động hệ tọa độ, schema dữ liệu, chỉ số đánh giá và pipeline Baseline.

## Hướng dẫn chạy

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### 2. Kiểm thử đơn vị
```bash
python -m unittest discover -s tests -v
```

### 3. Quy trình dữ liệu & Baseline
```bash
# Hiệu chuẩn 4 góc sân (1 lần/trận)
python tools/calibrate_court.py --video data/raw/match_01/clip_00.mp4 --match-id match_01 --split train --out data/annotations/match_01.json

# Gán nhãn vị trí bàn chân
python tools/annotate_video.py --json data/annotations/match_01.json --step 15

# Kiểm duyệt dữ liệu & trích xuất cache ảnh 256x256
python tools/build_dataset.py --ann-dir data/annotations --out-dir data/processed
python tools/extract_frames.py --processed-dir data/processed --cache-dir data/frames_cache

# Chạy Baseline trên tập Test độc lập
python tools/run_baseline.py --json data/annotations/match_05.json --method median --out-dir outputs/baseline_test_match05
```

### 4. Huấn luyện mô hình
```bash
# V1: 1-Frame ResNet18 + Spatial MLP
python tools/train_v1.py --epochs 15 --steps-per-epoch 30 --batch-size 16 --out-dir outputs/v1_full

# V2: 3-Frame Shared ResNet18 + Spatial MLP
python tools/train_v2.py --epochs 16 --steps-per-epoch 25 --batch-size 8 --out-dir outputs/v2_full
```
