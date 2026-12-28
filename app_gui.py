from collections import deque
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageTk
import torch

from badminton_bev.config import DEFAULT_CONFIG
from badminton_bev.geometry import compute_temporal_stride, draw_bev_court_canvas, meter_to_px
from badminton_bev.heatmap import (
    accumulate_activity_heatmap,
    extract_peak_meter,
    render_heatmap_on_court,
)
from badminton_bev.kalman import PlayerKalmanTracker2D
from badminton_bev.models.bev_net import BadmintonBEVNetV1, BadmintonBEVNetV2, BadmintonBEVNetV3
from badminton_bev.torch_dataset import IMAGENET_MEAN, IMAGENET_STD


MODEL_PRESETS = [
    ("V3a+Jump (Final)", "v3a", "outputs/v3a_jump/best_v3a.pt", 0.15),
    ("V3a (CoordConv + MLP)", "v3a", "outputs/v3a_full/best_v3a.pt", 0.15),
    ("V3b (Cross-Attention)", "v3b", "outputs/v3b_full/best_v3b.pt", 0.12),
    ("V1 (1-Frame + MLP)", "v1", "outputs/v1_full/best_v1.pt", 0.15),
    ("V2 (3-Frame Shared)", "v2", "outputs/v2_full/best_v2.pt", 0.08),
]


def preprocess_bgr(frame_bgr: np.ndarray, img_size: int = 256) -> torch.Tensor:
    resized = cv2.resize(frame_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1))


def accumulate_speed_map(
    points_m: List[Tuple[float, float]], weights: List[float], blur_sigma: float = 4.0
) -> np.ndarray:
    h, w = DEFAULT_CONFIG.bev_height_px, DEFAULT_CONFIG.bev_width_px
    acc = np.zeros((h, w), dtype=np.float32)
    for (xm, ym), wt in zip(points_m, weights):
        xp, yp = meter_to_px(xm, ym, DEFAULT_CONFIG)
        ix, iy = int(round(xp)), int(round(yp))
        if 0 <= ix < w and 0 <= iy < h:
            acc[iy, ix] += float(wt)
    if np.max(acc) > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        acc = acc / (float(np.max(acc)) + 1e-8)
    return acc


def load_model_from_preset(arch: str, ckpt_path: str, device: torch.device) -> Tuple[torch.nn.Module, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if arch == "v3a":
        model = BadmintonBEVNetV3(pretrained=False, use_coordconv=True, use_cross_attn=False)
    elif arch == "v3b":
        model = BadmintonBEVNetV3(pretrained=False, use_coordconv=True, use_cross_attn=True)
    elif arch == "v1":
        model = BadmintonBEVNetV1(pretrained=False)
    elif arch == "v2":
        model = BadmintonBEVNetV2(pretrained=False)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    th = float(ckpt.get("val_best_th", 0.15))
    return model, th


class BadmintonBEVApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("BadmintonBEV-Net — Live Court Activity Heatmap")
        self.root.geometry("1260x720")
        self.root.minsize(1040, 620)
        self.root.configure(bg="#181a1f")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.video_path: Optional[str] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.last_bev_bgr: Optional[np.ndarray] = None
        self._left_photo = None
        self._right_photo = None

        self.available_models: Dict[str, Tuple[str, str, float]] = {}
        for label, arch, rel_path, default_th in MODEL_PRESETS:
            if Path(rel_path).exists():
                self.available_models[label] = (arch, rel_path, default_th)

        self._build_ui()
        self._render_empty_court()

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#181a1f")
        style.configure("TLabel", background="#181a1f", foreground="#e6e9ef", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#181a1f", foreground="#ffffff", font=("Segoe UI", 11, "bold"))
        style.configure("TButton", font=("Segoe UI", 10))

        top = tk.Frame(self.root, bg="#21252b", padx=12, pady=10)
        top.pack(fill=tk.X)

        tk.Button(
            top, text="📂 Chọn Video (.mp4)", command=self.select_video,
            bg="#3b82f6", fg="white", relief=tk.FLAT, padx=10, pady=5, font=("Segoe UI", 10, "bold")
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(top, text="Model:", bg="#21252b", fg="#d1d5db", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        model_names = list(self.available_models.keys()) or ["Chưa có checkpoint (.pt)"]
        self.model_var = tk.StringVar(value=model_names[0])
        self.model_combo = ttk.Combobox(top, textvariable=self.model_var, values=model_names, state="readonly", width=24)
        self.model_combo.pack(side=tk.LEFT, padx=(4, 12))

        tk.Label(top, text="Heatmap:", bg="#21252b", fg="#d1d5db", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="Cả 2 VĐV")
        self.mode_combo = ttk.Combobox(
            top, textvariable=self.mode_var,
            values=["Cả 2 VĐV", "VĐV gần (NEAR)", "VĐV xa (FAR)", "Tốc độ (Ép sân)"],
            state="readonly", width=16
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(4, 12))

        tk.Label(top, text="Phút:", bg="#21252b", fg="#d1d5db", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.max_min_var = tk.StringVar(value="10")
        tk.Entry(top, textvariable=self.max_min_var, width=5, bg="#2c313a", fg="white", insertbackground="white", relief=tk.FLAT).pack(side=tk.LEFT, padx=(4, 12))

        self.btn_run = tk.Button(
            top, text="▶ Chạy", command=self.start_processing,
            bg="#22c55e", fg="white", relief=tk.FLAT, padx=12, pady=5, font=("Segoe UI", 10, "bold")
        )
        self.btn_run.pack(side=tk.LEFT, padx=3)

        self.btn_pause = tk.Button(
            top, text="⏸ Tạm dừng", command=self.toggle_pause, state=tk.DISABLED,
            bg="#eab308", fg="#111827", relief=tk.FLAT, padx=10, pady=5, font=("Segoe UI", 10, "bold")
        )
        self.btn_pause.pack(side=tk.LEFT, padx=3)

        self.btn_stop = tk.Button(
            top, text="⏹ Dừng", command=self.stop_processing, state=tk.DISABLED,
            bg="#ef4444", fg="white", relief=tk.FLAT, padx=10, pady=5, font=("Segoe UI", 10, "bold")
        )
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        self.btn_save = tk.Button(
            top, text="💾 Lưu Heatmap", command=self.save_heatmap,
            bg="#6366f1", fg="white", relief=tk.FLAT, padx=10, pady=5, font=("Segoe UI", 10, "bold")
        )
        self.btn_save.pack(side=tk.RIGHT)

        self.file_label = tk.Label(
            self.root, text="Chưa chọn video — Nhấn 'Chọn Video (.mp4)' để bắt đầu",
            bg="#181a1f", fg="#9ca3af", anchor="w", padx=14, pady=4, font=("Segoe UI", 9)
        )
        self.file_label.pack(fill=tk.X)

        main = tk.Frame(self.root, bg="#181a1f", padx=12, pady=6)
        main.pack(fill=tk.BOTH, expand=True)
        main.columnconfigure(0, weight=7)
        main.columnconfigure(1, weight=3)
        main.rowconfigure(0, weight=1)

        left_box = tk.Frame(main, bg="#111317", highlightbackground="#30363d", highlightthickness=1)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(left_box, text="VIDEO ĐẦU VÀO (CAMERA GỐC)", bg="#21252b", fg="#e5e7eb", pady=5, font=("Segoe UI", 9, "bold")).pack(fill=tk.X)
        self.left_canvas = tk.Label(left_box, bg="#111317", text="Khu vực phát video", fg="#6b7280", font=("Segoe UI", 12))
        self.left_canvas.pack(fill=tk.BOTH, expand=True)

        right_box = tk.Frame(main, bg="#111317", highlightbackground="#30363d", highlightthickness=1)
        right_box.grid(row=0, column=1, sticky="nsew")
        tk.Label(right_box, text="SÂN CẦU LÔNG 2D & HEATMAP LIVE", bg="#21252b", fg="#e5e7eb", pady=5, font=("Segoe UI", 9, "bold")).pack(fill=tk.X)
        self.right_canvas = tk.Label(right_box, bg="#111317")
        self.right_canvas.pack(fill=tk.BOTH, expand=True)

        bottom = tk.Frame(self.root, bg="#21252b", padx=12, pady=8)
        bottom.pack(fill=tk.X)

        self.progress = ttk.Progressbar(bottom, mode="determinate")
        self.progress.pack(fill=tk.X, pady=(0, 6))

        self.status_var = tk.StringVar(
            value=f"Sẵn sàng | Thiết bị: {str(self.device).upper()} | Chọn video và nhấn Chạy"
        )
        tk.Label(bottom, textvariable=self.status_var, bg="#21252b", fg="#a7f3d0", anchor="w", font=("Segoe UI", 9, "bold")).pack(fill=tk.X)

    def _render_empty_court(self) -> None:
        canvas = draw_bev_court_canvas(scale=4)
        self.last_bev_bgr = canvas
        self._update_right_image(canvas)

    def select_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn video cầu lông",
            initialdir="data/raw" if Path("data/raw").exists() else ".",
            filetypes=[("Video files", "*.mp4 *.mkv *.avi *.mov"), ("All files", "*.*")],
        )
        if not path:
            return
        self.video_path = path
        self.file_label.config(text=f"Video: {path}", fg="#93c5fd")

        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok:
            self._update_left_image(frame)

    def start_processing(self) -> None:
        if not self.video_path or not Path(self.video_path).exists():
            messagebox.showwarning("Thiếu video", "Vui lòng chọn một file video (.mp4) trước.")
            return
        model_key = self.model_var.get()
        if model_key not in self.available_models:
            messagebox.showerror("Thiếu model", "Không tìm thấy file checkpoint (.pt) cho model đã chọn.")
            return

        try:
            max_minutes = max(0.1, float(self.max_min_var.get()))
        except ValueError:
            messagebox.showerror("Sai định dạng", "Số phút tối đa phải là số hợp lệ (vd: 10).")
            return

        self.stop_event.clear()
        self.pause_event.clear()
        self.btn_run.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL, text="⏸ Tạm dừng")
        self.btn_stop.config(state=tk.NORMAL)

        arch, ckpt_path, default_th = self.available_models[model_key]
        self.worker_thread = threading.Thread(
            target=self._run_worker,
            args=(self.video_path, model_key, arch, ckpt_path, default_th, max_minutes),
            daemon=True,
        )
        self.worker_thread.start()

    def toggle_pause(self) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.btn_pause.config(text="⏸ Tạm dừng")
        else:
            self.pause_event.set()
            self.btn_pause.config(text="▶ Tiếp tục")

    def stop_processing(self) -> None:
        self.stop_event.set()
        self.pause_event.clear()

    def save_heatmap(self) -> None:
        if self.last_bev_bgr is None:
            messagebox.showinfo("Thông báo", "Chưa có ảnh heatmap để lưu.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh Heatmap",
            defaultextension=".png",
            initialfile="badminton_heatmap.png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")],
        )
        if save_path:
            cv2.imwrite(save_path, self.last_bev_bgr)
            messagebox.showinfo("Đã lưu", f"Đã lưu ảnh heatmap tại:\n{save_path}")

    def _run_worker(
        self,
        video_path: str,
        model_label: str,
        arch: str,
        ckpt_path: str,
        default_th: float,
        max_minutes: float,
    ) -> None:
        try:
            self._set_status(f"Đang nạp model {model_label}...")
            model, ckpt_th = load_model_from_preset(arch, ckpt_path, self.device)
            peak_th = max(default_th, ckpt_th)

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Không mở được video: {video_path}")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            max_frames = min(total_frames, int(max_minutes * 60.0 * fps)) if total_frames > 0 else int(max_minutes * 60.0 * fps)
            stride = compute_temporal_stride(fps)

            near_kf = PlayerKalmanTracker2D(dt=DEFAULT_CONFIG.delta_t_sec)
            far_kf = PlayerKalmanTracker2D(dt=DEFAULT_CONFIG.delta_t_sec)

            near_pts, far_pts = [], []
            near_spd, far_spd = [], []
            near_trail: deque = deque(maxlen=12)
            far_trail: deque = deque(maxlen=12)
            seq_buf: deque = deque(maxlen=3)

            near_dist, far_dist = 0.0, 0.0
            prev_n, prev_f = None, None
            valid_count = 0
            sampled_count = 0
            total_infer_sec = 0.0

            frame_idx = 0
            with torch.no_grad():
                while frame_idx < max_frames and not self.stop_event.is_set():
                    while self.pause_event.is_set() and not self.stop_event.is_set():
                        time.sleep(0.05)

                    ok, frame = cap.read()
                    if not ok:
                        break

                    if frame_idx % stride == 0:
                        sampled_count += 1
                        tensor_1 = preprocess_bgr(frame)
                        if arch == "v2":
                            seq_buf.append(tensor_1)
                            while len(seq_buf) < 3:
                                seq_buf.append(tensor_1)
                            inp = torch.stack(list(seq_buf), dim=0).unsqueeze(0).to(self.device)
                        else:
                            inp = tensor_1.unsqueeze(0).to(self.device)

                        t0 = time.perf_counter()
                        probs = torch.sigmoid(model(inp))[0].cpu().numpy()
                        total_infer_sec += time.perf_counter() - t0

                        raw_n, conf_n = extract_peak_meter(probs[0], threshold=peak_th)
                        raw_f, conf_f = extract_peak_meter(probs[1], threshold=peak_th)

                        # Tự lọc cảnh cận mặt / replay khi cả 2 kênh đều dưới ngưỡng tự tin
                        if raw_n is None and raw_f is None:
                            near_kf.reset()
                            far_kf.reset()
                            near_trail.clear()
                            far_trail.clear()
                            prev_n, prev_f = None, None
                        else:
                            valid_count += 1
                            sm_n, sp_n = near_kf.update(raw_n)
                            sm_f, sp_f = far_kf.update(raw_f)

                            if sm_n is not None:
                                near_pts.append(sm_n)
                                near_spd.append(sp_n)
                                near_trail.append(sm_n)
                                if prev_n is not None:
                                    d = float(np.hypot(sm_n[0] - prev_n[0], sm_n[1] - prev_n[1]))
                                    if d < 1.5:
                                        near_dist += d
                                prev_n = sm_n
                            else:
                                prev_n = None

                            if sm_f is not None:
                                far_pts.append(sm_f)
                                far_spd.append(sp_f)
                                far_trail.append(sm_f)
                                if prev_f is not None:
                                    d = float(np.hypot(sm_f[0] - prev_f[0], sm_f[1] - prev_f[1]))
                                    if d < 1.5:
                                        far_dist += d
                                prev_f = sm_f
                            else:
                                prev_f = None

                        bev_vis = self._render_live_bev(near_pts, far_pts, near_spd, far_spd, near_trail, far_trail)
                        self.last_bev_bgr = bev_vis

                        cur_sec = frame_idx / fps
                        pct = 100.0 * frame_idx / max(1, max_frames)
                        cur_fps = sampled_count / max(1e-6, total_infer_sec)
                        status_msg = (
                            f"{model_label} | {int(cur_sec//60):02d}:{cur_sec%60:04.1f} / {max_minutes:.1f}p | "
                            f"Hợp lệ: {valid_count}/{sampled_count} | "
                            f"Quãng đường NEAR: {near_dist:.1f}m • FAR: {far_dist:.1f}m | {cur_fps:.1f} FPS"
                        )
                        self.root.after(0, self._update_frame_ui, frame.copy(), bev_vis.copy(), pct, status_msg)

                    frame_idx += 1

            cap.release()
            final_msg = (
                f"Hoàn tất! Đã xử lý {sampled_count} mốc (hợp lệ: {valid_count}) | "
                f"NEAR: {near_dist:.1f}m • FAR: {far_dist:.1f}m — Nhấn 'Lưu Heatmap' để xuất ảnh."
            )
            self._set_status(final_msg)
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("Lỗi khi chạy", str(exc)))
            self._set_status(f"Lỗi: {exc}")
        finally:
            self.root.after(0, self._on_worker_done)

    def _render_live_bev(
        self,
        near_pts: List[Tuple[float, float]],
        far_pts: List[Tuple[float, float]],
        near_spd: List[float],
        far_spd: List[float],
        near_trail: deque,
        far_trail: deque,
    ) -> np.ndarray:
        mode = self.mode_var.get()
        if mode == "VĐV gần (NEAR)":
            density = accumulate_activity_heatmap(near_pts)
        elif mode == "VĐV xa (FAR)":
            density = accumulate_activity_heatmap(far_pts)
        elif mode == "Tốc độ (Ép sân)":
            density = accumulate_speed_map(near_pts + far_pts, near_spd + far_spd)
        else:
            density = accumulate_activity_heatmap(near_pts + far_pts)

        scale = 4
        vis = render_heatmap_on_court(density, scale=scale)
        for trail, col in ((near_trail, (0, 120, 255)), (far_trail, (255, 200, 0))):
            pts = list(trail)
            for i in range(1, len(pts)):
                p1 = meter_to_px(pts[i - 1][0], pts[i - 1][1])
                p2 = meter_to_px(pts[i][0], pts[i][1])
                cv2.line(
                    vis,
                    (int((p1[0] + 0.5) * scale), int((p1[1] + 0.5) * scale)),
                    (int((p2[0] + 0.5) * scale), int((p2[1] + 0.5) * scale)),
                    col, 2, cv2.LINE_AA,
                )
            if pts:
                lp = meter_to_px(pts[-1][0], pts[-1][1])
                c = (int((lp[0] + 0.5) * scale), int((lp[1] + 0.5) * scale))
                cv2.circle(vis, c, 8, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, c, 6, col, -1, cv2.LINE_AA)
        return vis

    def _update_frame_ui(self, left_bgr: np.ndarray, right_bgr: np.ndarray, pct: float, status: str) -> None:
        self._update_left_image(left_bgr)
        self._update_right_image(right_bgr)
        self.progress["value"] = pct
        self.status_var.set(status)

    def _fit_photo(self, bgr: np.ndarray, widget: tk.Label, fallback_w: int, fallback_h: int) -> ImageTk.PhotoImage:
        w = max(widget.winfo_width(), fallback_w)
        h = max(widget.winfo_height(), fallback_h)
        ih, iw = bgr.shape[:2]
        scale = min((w - 8) / max(1, iw), (h - 8) / max(1, ih))
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _update_left_image(self, bgr: np.ndarray) -> None:
        self._left_photo = self._fit_photo(bgr, self.left_canvas, 760, 500)
        self.left_canvas.config(image=self._left_photo, text="")

    def _update_right_image(self, bgr: np.ndarray) -> None:
        self._right_photo = self._fit_photo(bgr, self.right_canvas, 320, 500)
        self.right_canvas.config(image=self._right_photo, text="")

    def _set_status(self, msg: str) -> None:
        self.root.after(0, lambda: self.status_var.set(msg))

    def _on_worker_done(self) -> None:
        self.btn_run.config(state=tk.NORMAL)
        self.btn_pause.config(state=tk.DISABLED, text="⏸ Tạm dừng")
        self.btn_stop.config(state=tk.DISABLED)


def main() -> None:
    root = tk.Tk()
    app = BadmintonBEVApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
