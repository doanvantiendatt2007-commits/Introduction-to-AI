# BadmintonBEV-Net

Hệ thống tạo heatmap vùng hoạt động vận động viên cầu lông (10 phút) từ góc quay camera truyền hình nghiêng sang mặt phẳng sân 2D (Bird's-Eye-View — `160 × 80`, tỷ lệ đẳng hướng `10 cm/pixel`) mà không sử dụng thư viện nhận diện tư thế có sẵn.

## Cấu trúc dự án
- `badminton_bev/`:
  - `config.py`, `geometry.py`, `heatmap.py`: Hệ tọa độ sân BWF, quy đổi `pixel ↔ meter`, Homography và vẽ sân 2D.
  - `dataset_schema.py`, `interpolation.py`, `scene_filter.py`: Quản lý dữ liệu theo trận đấu, nội suy có kiểm soát (chỉ cho tập `train`), lọc cảnh quay cận mặt/replay.
  - `baseline.py`, `metrics.py`: Baseline tách nền cổ điển (`Median` 3 kênh BGR / `MOG2` + Contour BBox + Homography) và bộ đánh giá (`Missing Rate`, `MPE`, `PCK@0.5m`, `FPS`).
  - `models/bev_net.py`, `losses.py`, `torch_dataset.py`, `plotting.py`: Kiến trúc `BadmintonBEVNetV1`, `BadmintonBEVNetV2`, `BadmintonBEVNetV3` (`CoordConv`, `CrossAttentionBEVBridge`), hàm mất mát Focal + Soft-Argmax và module vẽ đồ thị đánh giá.
- `tools/`: Các công cụ dòng lệnh (`calibrate_court.py`, `annotate_video.py`, `build_dataset.py`, `extract_frames.py`, `run_baseline.py`, `demo_baseline_10min.py`, `train_v1.py`, `train_v2.py`, `train_v3.py`).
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

# V3a (Final Model): 1-Frame ResNet18 + CoordConv + Spatial MLP + Camera-Shift Augmentation
python tools/train_v3.py --variant v3a --epochs 15 --steps-per-epoch 35 --batch-size 16 --out-dir outputs/v3a_full

# V3b (Ablation): 1-Frame ResNet18 + CoordConv + 2D SinCos Cross-Attention + Camera-Shift Augmentation
python tools/train_v3.py --variant v3b --epochs 15 --steps-per-epoch 35 --batch-size 16 --out-dir outputs/v3b_full
```

## Kết quả tổng hợp trên tập Test độc lập (`match_05` — 300 mẫu gán tay)

| Phiên bản | Missing Rate (%) | MPE Overall (cm) | MPE Normal (cm) | MPE Jump (cm) | PCK@0.5m (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Baseline (Median + BBox + H)` | 1.67% | 69.52 | 69.64 | **66.77** | 21.33% |
| `V1 (1-Frame + SpatialMLP)` | 19.67% | 101.59 | 98.43 | 161.98 | 10.67% |
| `V2 (3-Frame + SpatialMLP)` | 0.00% | 111.41 | 105.41 | 255.17 | 21.33% |
| `V3b (CoordConv + CrossAttn + CamAug)` | 2.33% | 65.18 | 63.66 | 100.89 | 47.00% |
| `V3a (CoordConv + MLP + CamAug)` | 0.33% | 49.19 | 47.40 | 92.12 | 69.00% |
| **`V3a+Jump (Final: Fine-tuned w/ Jump Data)`** | **0.00%** | **43.54** | **43.10** | **54.03** | **75.00%** |

Checkpoint mô hình tốt nhất (`V3a+Jump`): `outputs/v3a_jump/best_v3a.pt`.

### 5. Giao diện trực quan Desktop (Tkinter GUI — Khuyên dùng để demo)
Chạy trực tiếp ứng dụng có giao diện (chọn clip `.mp4`, chọn model `V3a+Jump / V3a / V3b / V1 / V2`, xem video chạy song song sân 2D & heatmap tích lũy thời gian thực và lưu ảnh kết quả):
```bash
python app_gui.py
```
- **Box bên trái:** Phát video góc camera gốc.
- **Box bên phải:** Hiển thị bản đồ sân cầu lông 2D, đuôi quỹ đạo và Heatmap cập nhật trực tiếp (hỗ trợ 4 chế độ: *Cả 2 VĐV / VĐV gần / VĐV xa / Tốc độ ép sân*).
- **Chạy End-to-End không cần bấm 4 góc sân:** Chỉ cần chọn file `.mp4` bất kỳ từ góc quay broadcast và nhấn **▶ Chạy**.

### 6. Suy luận 10 phút & xuất Video Demo (`< 2 phút`) bằng dòng lệnh
```bash
python tools/run_v3a_10min_demo.py --json data/annotations/match_05.json --ckpt outputs/v3a_jump/best_v3a.pt --max-minutes 10 --demo-seconds 75 --out-dir outputs/final_v3a_10min
```
Sản phẩm đầu ra trong `outputs/final_v3a_10min/`:
- `demo_badminton_bev.mp4` (Video demo 75 giây song song camera gốc & sân 2D BEV thời gian thực)
- `heatmap_10min_all.png`, `heatmap_10min_near.png`, `heatmap_10min_far.png`
- `heatmap_10min_speed.png` (heatmap vùng di chuyển tốc độ cao) và `heatmap_10min_time_split.png` (so sánh phút 0–5 vs 5–10)
