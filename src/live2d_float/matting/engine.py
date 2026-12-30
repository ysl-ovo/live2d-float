"""OpenVINO 多后端实时抠图引擎（支持大上下文 ISNet / BiRefNet-Lite / 零残影固定背景混合模式）。"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from openvino.preprocess import ColorFormat, PrePostProcessor

from ..config import OV_CACHE_DIR, MattingSettings, RoiBox
from .bg_builder import StaticBgBuildResult, build_static_background_offline
from .cuda_matanyone2_runner import CudaAsyncBufferedRunner, CudaMatAnyone2Runner
from .dual_runner import DualLookaheadRunner
from .models import MODEL_SPECS, ensure_model_file
from .npu_static_runner import MAX_WORK_EDGE, NpuStaticBgRunner
from .postprocess import (
    anchor_connected_filter,
    build_aligned_custom_bg,
    chroma_and_bg_matting,
    color_decontamination,
    extract_context_crop,
    fast_guided_filter,
    hysteresis_deghost,
    make_premultiplied_bgra,
    motion_aware_temporal_smooth,
    refine_alpha_contrast,
)

# 工作分辨率上限统一与 NpuStaticBgRunner 保持一致（由 npu_static_runner.MAX_WORK_EDGE 导入，杜绝尺寸失配！）


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class MattingMetrics:
    infer_ms: float = 0.0
    total_ms: float = 0.0
    effective_fps: float = 0.0
    skipped: bool = False
    device_in_use: str = ""
    model_in_use: str = ""


@dataclass
class MattingResult:
    bgra: np.ndarray  # HxWx4 uint8 (premultiplied alpha)
    alpha: np.ndarray  # HxW float32 [0, 1]
    metrics: MattingMetrics


class MattingEngine:
    """统一封装：
    1) DualLookaheadRunner（GPU+NPU 真全帧大上下文 ISNet-Anime / BiRefNet-Lite）
    2) hybrid_bg（3x3 抗错位 YCrCb 差分 + 后台异步 ISNet 撞色填洞 + 像素变化否决零残影）
    3) 单帧同步模式（ISNet / BiRefNet-Lite / RVM / 纯色绿幕）
    """

    def __init__(self, settings: MattingSettings | None = None) -> None:
        self._core = ov.Core()
        self._avail_devices = set(self._core.available_devices)
        self._lock = threading.RLock()
        self._settings = settings or MattingSettings()

        self._compiled = None
        self._infer_req = None
        self._ort_sess = None
        self._ort_in_name: str = "img"
        self._ort_isnet_f32 = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
        self._loaded_key: tuple[str, str, int] | None = None
        self._loaded_in_name: str = "img"
        self._active_device: str = ""
        self._active_model: str = ""
        self._status_msg: str = "未加载模型"

        self.dual_runner = DualLookaheadRunner(self._core)
        self.npu_static_runner = NpuStaticBgRunner(self._core)
        self.cuda_matanyone2_runner = CudaMatAnyone2Runner(max_size=720)
        self.cuda_async_runner = CudaAsyncBufferedRunner(self.cuda_matanyone2_runner)
        self._static_tol_roi: np.ndarray | None = None
        self._static_prop_roi: np.ndarray | None = None

        self._isnet_canvas_u8 = np.zeros((1, 1024, 1024, 3), dtype=np.uint8)
        self._isnet_last_geom: tuple[int, int] | None = None
        self._biref_canvas_u8 = np.zeros((1, 512, 512, 3), dtype=np.uint8)

        self._rvm_rec: list[np.ndarray] | None = None
        self._rvm_shape_key: tuple[int, int, float] | None = None

        self._prev_gray_u8: np.ndarray | None = None
        self._prev_alpha: np.ndarray | None = None
        self._prev_infer_roi_small: np.ndarray | None = None
        self._skip_streak: int = 0
        self._last_output_time: float = time.perf_counter()
        self._ema_fps: float = 0.0

        # 固定空背景图 + YCrCb 3x3 邻域包围盒缓存 + 异步填洞线程
        self._raw_custom_bg_full: np.ndarray | None = None
        self._static_bg_bgr: np.ndarray | None = None
        self._static_bg_ycrcb_min: np.ndarray | None = None
        self._static_bg_ycrcb_max: np.ndarray | None = None
        self._hybrid_frame_counter: int = 0
        self._hybrid_mask_lock = threading.Lock()
        self._hybrid_cached_core: np.ndarray | None = None
        self._hybrid_cached_ref_ycc: np.ndarray | None = None
        self._hybrid_bg_job: tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]] | None = None
        self._hybrid_bg_event = threading.Event()
        self._hybrid_stop_event = threading.Event()
        self._hybrid_thread: threading.Thread | None = None

    @property
    def status_message(self) -> str:
        return self._status_msg

    @property
    def has_static_background(self) -> bool:
        return self._static_bg_bgr is not None

    def update_settings(self, settings: MattingSettings) -> None:
        with self._lock:
            self._settings = settings

    def shutdown(self) -> None:
        self._hybrid_stop_event.set()
        self._hybrid_bg_event.set()
        if self._hybrid_thread and self._hybrid_thread.is_alive():
            self._hybrid_thread.join(timeout=2.0)
        self._hybrid_thread = None
        self.dual_runner.stop()
        self.npu_static_runner.stop()
        self.cuda_async_runner.stop()
        self.cuda_matanyone2_runner.shutdown()

    def reset_temporal_state(self) -> None:
        with self._lock:
            self._rvm_rec = None
            self._rvm_shape_key = None
            self._prev_gray_u8 = None
            self._prev_alpha = None
            self._prev_infer_roi_small = None
            self._skip_streak = 0
            self._hybrid_frame_counter = 0
            with self._hybrid_mask_lock:
                self._hybrid_cached_core = None
                self._hybrid_cached_ref_ycc = None
            self.dual_runner.reset()
            self.npu_static_runner.reset()
            self.cuda_async_runner.reset()
            self.cuda_matanyone2_runner.reset()

    def _ensure_hybrid_worker_started(self) -> None:
        if self._hybrid_thread is not None and self._hybrid_thread.is_alive():
            return
        self._hybrid_stop_event.clear()
        self._hybrid_thread = threading.Thread(target=self._hybrid_fill_worker, name="HybridFillWorker", daemon=True)
        self._hybrid_thread.start()

    def _hybrid_fill_worker(self) -> None:
        """后台异步低频运行大上下文 ISNet 更新撞色填洞核心掩码，前台 60fps 零阻塞。"""
        while not self._hybrid_stop_event.is_set():
            self._hybrid_bg_event.wait(0.2)
            self._hybrid_bg_event.clear()
            if self._hybrid_stop_event.is_set():
                return
            with self._hybrid_mask_lock:
                job = self._hybrid_bg_job
                self._hybrid_bg_job = None
            if job is None:
                continue
            roi_bgr, ctx_bgr, rel_norm = job
            try:
                with self._lock:
                    self._ensure_isnet_loaded_locked()
                    isnet_alpha = self._infer_isnet_anime(ctx_bgr, roi_bgr.shape[:2], rel_norm)
                self._update_hybrid_masks(isnet_alpha, roi_bgr)
            except Exception:
                pass

    def _cache_static_bg_ycrcb_locked(self) -> None:
        if self._static_bg_bgr is None:
            self._static_bg_ycrcb_min = None
            self._static_bg_ycrcb_max = None
            return
        h, w = self._static_bg_bgr.shape[:2]
        bg_s = cv2.resize(self._static_bg_bgr, (max(32, w // 2), max(32, h // 2)), interpolation=cv2.INTER_AREA)
        bg_ycc = cv2.cvtColor(bg_s, cv2.COLOR_BGR2YCrCb)
        k3 = np.ones((3, 3), dtype=np.uint8)
        self._static_bg_ycrcb_min = cv2.erode(bg_ycc, k3).astype(np.int16)
        self._static_bg_ycrcb_max = cv2.dilate(bg_ycc, k3).astype(np.int16)

    def _update_hybrid_masks(self, isnet_alpha: np.ndarray | None, ref_bgr: np.ndarray | None = None) -> None:
        if isnet_alpha is None or ref_bgr is None:
            with self._hybrid_mask_lock:
                self._hybrid_cached_core = None
                self._hybrid_cached_ref_ycc = None
            return
        h, w = isnet_alpha.shape
        sh, sw = max(32, h // 2), max(32, w // 2)
        is_s = cv2.resize(isnet_alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        # 收紧核心腐蚀半径为 3x3：既不向外污染边缘，又能严密护住睫毛/眼线等精细撞色部位不发虚！
        core_bin = (is_s > 0.72).astype(np.uint8)
        core_eroded = cv2.erode(core_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        core_soft = cv2.GaussianBlur(core_eroded.astype(np.float32), (3, 3), 0)
        core = np.minimum(isnet_alpha, cv2.resize(core_soft, (w, h), interpolation=cv2.INTER_LINEAR))

        ref_s = cv2.resize(ref_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        ref_ycc = cv2.cvtColor(ref_s, cv2.COLOR_BGR2YCrCb).astype(np.int16)
        with self._hybrid_mask_lock:
            self._hybrid_cached_core = core
            self._hybrid_cached_ref_ycc = ref_ycc

    def set_static_background(
        self,
        roi_bgr: np.ndarray | None,
        tolerance_roi_f32: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            if roi_bgr is None:
                self._static_bg_bgr = None
                self._static_bg_ycrcb_min = None
                self._static_bg_ycrcb_max = None
                self._raw_custom_bg_full = None
                self._static_tol_roi = None
                self._static_prop_roi = None
                self.npu_static_runner.set_background(None, None, None)
            else:
                self._static_bg_bgr = self._limit_work_size(roi_bgr).copy()
                self._static_tol_roi = None if tolerance_roi_f32 is None else tolerance_roi_f32.copy()
                self._cache_static_bg_ycrcb_locked()
                self.npu_static_runner.set_background(self._static_bg_bgr, self._static_tol_roi, self._static_prop_roi)

    def build_and_apply_local_static_bg(
        self,
        frames_bgr: list[np.ndarray],
        roi: RoiBox,
        save_path: str | Path | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> StaticBgBuildResult:
        """纯本地离线一键重建固定空背景图（运动方差 ∩ NPU 语义 + 多帧中位数 + LaMa + 自适应容差图）并立即应用。"""
        self.npu_static_runner.ensure_started("NPU")
        s = self._settings
        result = build_static_background_offline(
            frames_bgr=frames_bgr,
            roi=roi,
            infer_isnet_fn=self.npu_static_runner.infer_single_sync,
            core=self._core,
            anchor_norm_xy=(s.anchor_x, s.anchor_y),
            enable_anchor=s.enable_anchor_filter,
            progress_cb=progress_cb,
        )
        if save_path is not None:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", result.bg_full_bgr)
            if ok:
                buf.tofile(str(p))

        with self._lock:
            self._raw_custom_bg_full = result.bg_full_bgr.copy()
            self._static_bg_bgr = self._limit_work_size(result.bg_roi_bgr).copy()
            self._static_tol_roi = result.tolerance_roi_f32.copy()
            self._static_prop_roi = result.static_prop_roi_u8.copy()
            self._cache_static_bg_ycrcb_locked()
            self.npu_static_runner.set_background(self._static_bg_bgr, self._static_tol_roi, self._static_prop_roi)
            self._hybrid_frame_counter = 0
        return result

    def load_custom_background_image(
        self,
        img_path: str | Path,
        full_frame_bgr: np.ndarray | None,
        roi: RoiBox,
    ) -> str:
        p = Path(img_path)
        if not p.exists():
            raise FileNotFoundError(f"找不到空背景图: {p}")
        data = np.fromfile(str(p), dtype=np.uint8)
        bg_img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bg_img is None:
            raise ValueError(f"无法解码图像文件: {p}")

        with self._lock:
            self._raw_custom_bg_full = bg_img
            self._static_tol_roi = None
            self._static_prop_roi = None
            if full_frame_bgr is not None:
                self._align_custom_bg_locked(full_frame_bgr, roi)
                return f"已导入并像素级对齐空背景图: {p.name}"
            else:
                self._static_bg_bgr = self._limit_work_size(bg_img)
                self._cache_static_bg_ycrcb_locked()
                self.npu_static_runner.set_background(self._static_bg_bgr, None, None)
                return f"已导入空背景图（待画面接入后自动对齐）: {p.name}"

    def align_loaded_custom_bg_if_needed(self, full_frame_bgr: np.ndarray, roi: RoiBox) -> None:
        with self._lock:
            if self._raw_custom_bg_full is not None:
                self._align_custom_bg_locked(full_frame_bgr, roi)

    def _align_custom_bg_locked(self, full_frame_bgr: np.ndarray, roi: RoiBox) -> None:
        assert self._raw_custom_bg_full is not None
        fh, fw = full_frame_bgr.shape[:2]
        bh, bw = self._raw_custom_bg_full.shape[:2]
        x1, y1, x2, y2 = roi.to_pixels(fw, fh)
        roi_w, roi_h = x2 - x1, y2 - y1

        full_ratio = fw / max(1.0, float(fh))
        roi_ratio = roi_w / max(1.0, float(roi_h))
        bg_ratio = bw / max(1.0, float(bh))

        if abs(bg_ratio - full_ratio) <= abs(bg_ratio - roi_ratio) and bw >= 640:
            bg_full = cv2.resize(self._raw_custom_bg_full, (fw, fh), interpolation=cv2.INTER_AREA)
            bg_roi = bg_full[y1:y2, x1:x2]
        else:
            bg_roi = cv2.resize(self._raw_custom_bg_full, (roi_w, roi_h), interpolation=cv2.INTER_AREA)

        work_cur = self._limit_work_size(full_frame_bgr[y1:y2, x1:x2])
        work_bg = self._limit_work_size(bg_roi)

        isnet_alpha = None
        try:
            ctx_bgr, (rx1, ry1, rx2, ry2) = extract_context_crop(full_frame_bgr, (x1, y1, x2, y2), True)
            ch, cw = ctx_bgr.shape[:2]
            rel_norm = (
                rx1 / max(1.0, float(cw)),
                ry1 / max(1.0, float(ch)),
                rx2 / max(1.0, float(cw)),
                ry2 / max(1.0, float(ch)),
            )
            self._ensure_isnet_loaded_locked()
            isnet_alpha = self._infer_isnet_anime(ctx_bgr, work_cur.shape[:2], rel_norm)
            isnet_alpha = hysteresis_deghost(isnet_alpha, core_thresh=0.72, edge_low=0.25, edge_band_px=4)
        except Exception:
            isnet_alpha = None

        self._static_bg_bgr = build_aligned_custom_bg(work_cur, work_bg, isnet_alpha)
        self._cache_static_bg_ycrcb_locked()
        self.npu_static_runner.set_background(self._static_bg_bgr, self._static_tol_roi, self._static_prop_roi)
        self._update_hybrid_masks(isnet_alpha, work_cur)
        self._hybrid_frame_counter = 0

    @staticmethod
    def _limit_work_size(roi_bgr: np.ndarray) -> np.ndarray:
        h, w = roi_bgr.shape[:2]
        m = max(h, w)
        if m <= MAX_WORK_EDGE:
            return roi_bgr
        scale = MAX_WORK_EDGE / float(m)
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        return cv2.resize(roi_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    def _ensure_isnet_loaded_locked(self) -> None:
        s = self._settings
        avail = self._avail_devices
        dev = s.device
        if dev == "DIRECTML":
            key = ("isnet_anime", "DIRECTML", 1024)
            if self._loaded_key == key and self._ort_sess is not None:
                return
            import onnxruntime as ort

            model_path = ensure_model_file("isnet_anime")
            assert model_path is not None
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.enable_mem_pattern = False  # DirectML 官方建议关闭 mem_pattern 防显存异常
            providers = (
                ["DmlExecutionProvider", "CPUExecutionProvider"]
                if "DmlExecutionProvider" in ort.get_available_providers()
                else ["CPUExecutionProvider"]
            )
            self._ort_sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
            self._ort_in_name = self._ort_sess.get_inputs()[0].name
            self._compiled = None
            self._infer_req = None
            self._loaded_key = key
            self._active_model = "isnet_anime"
            self._active_device = "DIRECTML" if "DmlExecutionProvider" in self._ort_sess.get_providers() else "CPU(ORT)"
            return

        if s.model_id == "hybrid_bg" and dev in ("GPU+NPU", "AUTO") and "NPU" in avail:
            dev = "NPU"
        elif dev == "GPU+NPU":
            dev = "GPU" if "GPU" in avail else "CPU"
        if dev not in avail:
            dev = "NPU" if (s.model_id == "hybrid_bg" and "NPU" in avail) else ("GPU" if "GPU" in avail else "CPU")
        key = ("isnet_anime", dev, 1024)
        if self._loaded_key == key and self._infer_req is not None:
            return
        self._ort_sess = None

        model_path = ensure_model_file("isnet_anime")
        assert model_path is not None
        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ov_model = self._core.read_model(str(model_path))
        in_name = ov_model.inputs[0].any_name
        ppp = PrePostProcessor(ov_model)
        ppp.input(in_name).tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
            ColorFormat.BGR
        )
        ppp.input(in_name).model().set_layout(ov.Layout("NCHW"))
        ppp.input(in_name).preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
        ov_model = ppp.build()

        cfg = {"CACHE_DIR": str(OV_CACHE_DIR)}
        if dev == "GPU":
            cfg["PERFORMANCE_HINT"] = "LATENCY"
        compiled = self._core.compile_model(ov_model, dev, cfg)
        self._compiled = compiled
        self._infer_req = compiled.create_infer_request()
        self._loaded_key = key
        self._loaded_in_name = in_name
        self._active_model = "isnet_anime"
        self._active_device = dev

    def _ensure_birefnet_loaded_locked(self) -> None:
        s = self._settings
        avail = self._avail_devices
        dev = s.device
        if dev in ("GPU+NPU", "NPU") or dev not in avail:
            dev = "GPU" if "GPU" in avail else "CPU"
        key = ("birefnet_lite", dev, 512)
        if self._loaded_key == key and self._infer_req is not None:
            return

        self._status_msg = f"正在编译 BiRefNet-Lite (512) @ {dev}..."
        model_path = ensure_model_file("birefnet_lite")
        assert model_path is not None
        OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ov_model = self._core.read_model(str(model_path))
        in_name = ov_model.inputs[0].any_name
        ppp = PrePostProcessor(ov_model)
        ppp.input(in_name).tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(
            ColorFormat.BGR
        )
        ppp.input(in_name).model().set_layout(ov.Layout("NCHW"))
        ppp.input(in_name).preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).mean(
            [123.675, 116.28, 103.53]
        ).scale([58.395, 57.12, 57.375])
        ov_model = ppp.build()

        cfg = {"CACHE_DIR": str(OV_CACHE_DIR)}
        if dev == "GPU":
            cfg["PERFORMANCE_HINT"] = "LATENCY"
        compiled = self._core.compile_model(ov_model, dev, cfg)
        self._compiled = compiled
        self._infer_req = compiled.create_infer_request()
        self._loaded_key = key
        self._loaded_in_name = in_name
        self._active_model = "birefnet_lite"
        self._active_device = dev

    def ensure_loaded(self) -> None:
        with self._lock:
            s = self._settings
            if s.model_id == "chroma_bg":
                self._loaded_key = ("chroma_bg", "CPU", 0)
                self._active_model = "chroma_bg"
                self._active_device = "CPU"
                self._status_msg = "已就绪: 纯色/空背景零延迟模式"
                return

            if s.model_id == "hybrid_bg":
                self._ensure_hybrid_worker_started()
                bg_hint = (
                    "极速YCrCb抗错位 + 后台异步ISNet填洞" if self._static_bg_bgr is not None else "待导入/截取空背景"
                )
                self._status_msg = f"已就绪: 固定背景混合模式 ({bg_hint})"
                if self._static_bg_bgr is None:
                    self._ensure_isnet_loaded_locked()
                return

            if s.model_id == "isnet_anime":
                self._ensure_isnet_loaded_locked()
                self._status_msg = f"已就绪: ISNet-Anime (大上下文) @ {self._active_device}"
                return

            if s.model_id == "birefnet_lite":
                self._ensure_birefnet_loaded_locked()
                self._status_msg = f"已就绪: BiRefNet-Lite (512 超净) @ {self._active_device}"
                return

            spec = MODEL_SPECS.get(s.model_id)
            if spec is None:
                raise ValueError(f"未知模型: {s.model_id}")

            device = s.device
            avail = self._avail_devices
            if device == "GPU+NPU" or (device == "NPU" and not spec.supports_npu) or device not in avail:
                device = "GPU" if "GPU" in avail else "CPU"

            eff_size = spec.fixed_size or s.input_size
            key = (s.model_id, device, eff_size)
            if self._loaded_key == key and self._infer_req is not None:
                return

            self._status_msg = f"正在加载/编译 {spec.display_name} @ {device}..."
            model_path = ensure_model_file(s.model_id)
            assert model_path is not None
            OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            ov_model = self._core.read_model(str(model_path))
            config = {"CACHE_DIR": str(OV_CACHE_DIR)}
            if device == "GPU":
                config["PERFORMANCE_HINT"] = "LATENCY"

            compiled = self._core.compile_model(ov_model, device, config)
            self._compiled = compiled
            self._infer_req = compiled.create_infer_request()
            self._loaded_key = key
            self._loaded_in_name = ov_model.inputs[0].any_name
            self._active_model = s.model_id
            self._active_device = device
            self.reset_temporal_state()
            self._status_msg = f"已就绪: {spec.display_name} @ {device}"

    def process_roi(self, raw_roi_bgr: np.ndarray) -> MattingResult:
        """向下兼容的纯 ROI 入口。"""
        h, w = raw_roi_bgr.shape[:2]
        return self.process_frame(raw_roi_bgr, (0, 0, w, h))

    def process_frame(
        self,
        full_bgr: np.ndarray,
        roi_px: tuple[int, int, int, int],
    ) -> MattingResult:
        """同步模式 / 无阻塞 60fps 固定背景混合模式入口（支持大上下文视野推理）。"""
        t_start = time.perf_counter()
        s = self._settings
        x1, y1, x2, y2 = roi_px

        # ---- 独显满血通道：MatAnyone2 (720p CUDAGraph) + BiRefNet-matting 首帧锁定 + 全 GPU 后处理 ----
        if s.model_id == "matanyone2_cuda":
            fh, fw = full_bgr.shape[:2]
            roi_box = RoiBox(
                x=x1 / max(1.0, float(fw)),
                y=y1 / max(1.0, float(fh)),
                w=(x2 - x1) / max(1.0, float(fw)),
                h=(y2 - y1) / max(1.0, float(fh)),
            )
            bgra, final_alpha, infer_ms = self.cuda_matanyone2_runner.process_frame_bgra(
                full_bgr=full_bgr,
                roi_box=roi_box,
                expand_context=s.enable_expand_context,
                despill_strength=s.despill_strength,
                enable_drift_calib=True,
                calib_interval_sec=4.0,
            )
            self._status_msg = self.cuda_matanyone2_runner.status_message
            now = time.perf_counter()
            dt = max(1e-4, now - self._last_output_time)
            self._last_output_time = now
            inst_fps = min(120.0, 1.0 / dt)
            self._ema_fps = inst_fps if self._ema_fps <= 0.1 else (self._ema_fps * 0.85 + inst_fps * 0.15)
            total_ms = (now - t_start) * 1000.0
            return MattingResult(
                bgra=bgra,
                alpha=final_alpha,
                metrics=MattingMetrics(
                    infer_ms=infer_ms,
                    total_ms=total_ms,
                    effective_fps=self._ema_fps,
                    skipped=False,
                    device_in_use=self.cuda_matanyone2_runner.device_label,
                    model_in_use="matanyone2_cuda",
                ),
            )

        raw_roi_bgr = np.ascontiguousarray(full_bgr[y1:y2, x1:x2])

        # 大上下文区域（供 ISNet / BiRefNet / hybrid 后台填洞使用）
        ctx_bgr, (rx1, ry1, rx2, ry2) = extract_context_crop(full_bgr, roi_px, expand_context=s.enable_expand_context)
        ch, cw = ctx_bgr.shape[:2]
        rel_norm = (
            rx1 / max(1.0, float(cw)),
            ry1 / max(1.0, float(ch)),
            rx2 / max(1.0, float(cw)),
            ry2 / max(1.0, float(ch)),
        )

        # ---- 极速无锁通道：hybrid_bg（3x3抗1px错位 + 像素变化否决零残影 + 精细防睫毛穿孔） ----
        if s.model_id == "hybrid_bg" and self._static_bg_bgr is not None:
            roi_bgr = self._limit_work_size(raw_roi_bgr)
            h, w = roi_bgr.shape[:2]
            if self._static_bg_bgr.shape == roi_bgr.shape:
                self._ensure_hybrid_worker_started()
                if self._static_bg_ycrcb_min is None or self._static_bg_ycrcb_max is None:
                    with self._lock:
                        self._cache_static_bg_ycrcb_locked()
                bg_min = self._static_bg_ycrcb_min
                bg_max = self._static_bg_ycrcb_max
                assert bg_min is not None and bg_max is not None

                sh, sw = bg_min.shape[:2]
                cur_s = cv2.cvtColor(
                    cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA),
                    cv2.COLOR_BGR2YCrCb,
                ).astype(np.int16)

                d_lo = np.maximum(0, bg_min - cur_s)
                d_hi = np.maximum(0, cur_s - bg_max)
                d = d_lo + d_hi
                dist = d[:, :, 0] + d[:, :, 1] * 2 + d[:, :, 2] * 2
                thr = max(10.0, s.bg_diff_threshold * 0.9)
                lo = max(4.0, thr * 0.45)
                hi = max(lo + 12.0, thr * 1.35)
                a_s = np.clip((dist.astype(np.float32) - lo) * (1.0 / (hi - lo)), 0.0, 1.0)

                # 轻量开运算去噪 + 封闭内部区域填实（护住睫毛/瞳孔/深色线条不穿孔！）
                diff_bin = (a_s > 0.25).astype(np.uint8)
                diff_clean = cv2.morphologyEx(
                    diff_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                )
                solid_bin = (a_s > 0.58).astype(np.uint8)
                closed_for_fill = cv2.morphologyEx(
                    solid_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                )
                inv = (closed_for_fill == 0).astype(np.uint8)
                ff_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
                for sx in range(0, sw, 4):
                    if inv[0, sx] == 1:
                        cv2.floodFill(inv, ff_mask, (sx, 0), 2)
                for sy in range(0, sh, 4):
                    if inv[sy, 0] == 1:
                        cv2.floodFill(inv, ff_mask, (0, sy), 2)
                    if inv[sy, sw - 1] == 1:
                        cv2.floodFill(inv, ff_mask, (sw - 1, sy), 2)
                holes = (inv == 1).astype(np.float32)
                holes_full = cv2.resize(holes, (w, h), interpolation=cv2.INTER_LINEAR)

                near_diff = cv2.dilate(diff_clean, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(
                    np.float32
                )
                near_diff_full = cv2.resize(near_diff, (w, h), interpolation=cv2.INTER_LINEAR)
                diff_alpha = np.maximum(
                    cv2.resize(a_s, (w, h), interpolation=cv2.INTER_LINEAR),
                    holes_full,
                )

                interval = max(2, int(s.hybrid_isnet_interval))
                self._hybrid_frame_counter += 1
                with self._hybrid_mask_lock:
                    core = self._hybrid_cached_core
                    ref_ycc = self._hybrid_cached_ref_ycc
                    if (
                        core is None or core.shape != (h, w) or (self._hybrid_frame_counter % interval == 0)
                    ) and self._hybrid_bg_job is None:
                        self._hybrid_bg_job = (roi_bgr.copy(), ctx_bgr.copy(), rel_norm)
                        self._hybrid_bg_event.set()

                if core is not None and ref_ycc is not None and core.shape == (h, w) and ref_ycc.shape == cur_s.shape:
                    dm = np.abs(cur_s - ref_ycc)
                    m_dist = (dm[:, :, 0] + dm[:, :, 1] * 2 + dm[:, :, 2] * 2).astype(np.float32)
                    still_s = np.clip(1.0 - (m_dist - 12.0) * (1.0 / 26.0), 0.0, 1.0)
                    still_full = cv2.resize(still_s, (w, h), interpolation=cv2.INTER_LINEAR)
                    valid_core = core * still_full * near_diff_full
                    alpha = np.maximum(diff_alpha, valid_core)
                else:
                    alpha = diff_alpha

                alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
                if s.enable_anchor_filter:
                    alpha = anchor_connected_filter(alpha, (s.anchor_x, s.anchor_y))
                alpha = refine_alpha_contrast(alpha, min(0.18, s.alpha_threshold_low), s.alpha_threshold_high)
                final_alpha = alpha

                fgr_bgr = roi_bgr
                if s.despill_strength > 0.01:
                    fgr_bgr = color_decontamination(fgr_bgr, final_alpha, s.despill_strength)

                bgra = make_premultiplied_bgra(fgr_bgr, final_alpha)

                now = time.perf_counter()
                dt = max(1e-4, now - self._last_output_time)
                self._last_output_time = now
                inst_fps = min(120.0, 1.0 / dt)
                self._ema_fps = inst_fps if self._ema_fps <= 0.1 else (self._ema_fps * 0.85 + inst_fps * 0.15)
                total_ms = (now - t_start) * 1000.0
                return MattingResult(
                    bgra=bgra,
                    alpha=final_alpha,
                    metrics=MattingMetrics(
                        infer_ms=total_ms,
                        total_ms=total_ms,
                        effective_fps=self._ema_fps,
                        skipped=False,
                        device_in_use="极速抗错位+零残影",
                        model_in_use="hybrid_bg",
                    ),
                )

        # ---- 常规同步推理通道 ----
        with self._lock:
            self.ensure_loaded()
            s = self._settings
            roi_bgr = self._limit_work_size(raw_roi_bgr)
            h, w = roi_bgr.shape[:2]

            roi_small = cv2.resize(roi_bgr, (64, 64), interpolation=cv2.INTER_AREA)
            skipped = False
            infer_ms = 0.0
            fgr_bgr = roi_bgr
            device_label = self._active_device

            can_skip = (
                s.enable_motion_adaptive
                and s.model_id != "chroma_bg"
                and self._prev_alpha is not None
                and self._prev_alpha.shape == (h, w)
                and self._prev_infer_roi_small is not None
                and self._skip_streak < 4
            )
            if can_skip:
                motion_val = float(cv2.absdiff(roi_small, self._prev_infer_roi_small).mean())
                if motion_val < s.motion_threshold:
                    skipped = True
                    self._skip_streak += 1
                    alpha = self._prev_alpha.copy()

            if not skipped:
                self._skip_streak = 0
                self._prev_infer_roi_small = roi_small
                cur_gray_u8 = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
                t_inf = time.perf_counter()

                if s.model_id == "chroma_bg":
                    alpha = chroma_and_bg_matting(
                        roi_bgr=roi_bgr,
                        static_bg_bgr=self._static_bg_bgr,
                        chroma_bgr=(int(s.chroma_bgr[0]), int(s.chroma_bgr[1]), int(s.chroma_bgr[2])),
                        chroma_tolerance=s.chroma_tolerance,
                        bg_diff_threshold=s.bg_diff_threshold,
                    )
                elif s.model_id in ("isnet_anime", "hybrid_bg"):
                    alpha = self._infer_isnet_anime(ctx_bgr, (h, w), rel_norm)
                    if s.model_id == "hybrid_bg":
                        device_label = f"{self._active_device}(待导入空背景)"
                elif s.model_id == "birefnet_lite":
                    alpha = self._infer_birefnet_lite(ctx_bgr, (h, w), rel_norm)
                elif s.model_id == "rvm_mobilenetv3":
                    fgr_bgr, alpha = self._infer_rvm(roi_bgr, s.input_size, s.rvm_downsample_ratio)
                else:
                    alpha = np.ones((h, w), dtype=np.float32)

                infer_ms = (time.perf_counter() - t_inf) * 1000.0

                if s.enable_anchor_filter:
                    alpha = anchor_connected_filter(alpha, (s.anchor_x, s.anchor_y))

                if s.enable_guided_filter and s.model_id not in ("isnet_anime", "birefnet_lite", "hybrid_bg"):
                    alpha = fast_guided_filter(cur_gray_u8, alpha, radius=4, eps=8e-4)

                if s.model_id != "rvm_mobilenetv3":
                    alpha = motion_aware_temporal_smooth(
                        alpha=alpha,
                        prev_alpha=self._prev_alpha,
                        cur_gray_u8=cur_gray_u8,
                        prev_gray_u8=self._prev_gray_u8,
                        strength=s.temporal_smooth,
                    )

                if s.enable_hysteresis_clean and s.model_id in ("isnet_anime", "birefnet_lite", "hybrid_bg"):
                    alpha = hysteresis_deghost(
                        alpha,
                        core_thresh=0.72,
                        edge_low=max(0.18, s.alpha_threshold_low),
                        edge_band_px=4,
                    )
                else:
                    alpha = refine_alpha_contrast(alpha, s.alpha_threshold_low, s.alpha_threshold_high)

                self._prev_alpha = alpha.copy()
                self._prev_gray_u8 = cur_gray_u8

            if s.model_id != "rvm_mobilenetv3" and s.despill_strength > 0.01:
                fgr_bgr = color_decontamination(fgr_bgr, alpha, s.despill_strength)

            final_alpha = alpha
            bgra = make_premultiplied_bgra(fgr_bgr, final_alpha)

            now = time.perf_counter()
            dt = max(1e-4, now - self._last_output_time)
            self._last_output_time = now
            inst_fps = min(120.0, 1.0 / dt)
            self._ema_fps = inst_fps if self._ema_fps <= 0.1 else (self._ema_fps * 0.85 + inst_fps * 0.15)
            total_ms = (now - t_start) * 1000.0

            return MattingResult(
                bgra=bgra,
                alpha=final_alpha,
                metrics=MattingMetrics(
                    infer_ms=infer_ms,
                    total_ms=total_ms,
                    effective_fps=self._ema_fps,
                    skipped=skipped,
                    device_in_use=device_label,
                    model_in_use=s.model_id,
                ),
            )

    def _infer_isnet_anime(
        self,
        ctx_bgr: np.ndarray,
        out_hw: tuple[int, int] | None = None,
        rel_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> np.ndarray:
        ch, cw = ctx_bgr.shape[:2]
        out_h, out_w = out_hw if out_hw is not None else (ch, cw)
        s = 1024
        if ch >= cw:
            new_h = s
            new_w = max(1, int(round(cw * (s / ch))))
        else:
            new_w = s
            new_h = max(1, int(round(ch * (s / cw))))

        pad_y = (s - new_h) // 2
        pad_x = (s - new_w) // 2

        if self._isnet_last_geom != (new_w, new_h):
            self._isnet_canvas_u8.fill(0)
            self._isnet_last_geom = (new_w, new_h)

        resized = cv2.resize(ctx_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if self._ort_sess is not None:
            if self._isnet_last_geom != (new_w, new_h):
                self._ort_isnet_f32.fill(0.0)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            self._ort_isnet_f32[0, :, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = np.transpose(rgb, (2, 0, 1))
            out_arr = self._ort_sess.run(None, {self._ort_in_name: self._ort_isnet_f32})[0]
            mask_1024 = out_arr[0, 0]
        else:
            self._isnet_canvas_u8[0, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
            assert self._infer_req is not None
            out = self._infer_req.infer({self._loaded_in_name: self._isnet_canvas_u8})
            mask_1024 = next(iter(out.values()))[0, 0]

        crop_ctx = mask_1024[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
        mh, mw = crop_ctx.shape
        rx1_n, ry1_n, rx2_n, ry2_n = rel_norm
        mx1 = max(0, min(mw - 2, int(round(rx1_n * mw))))
        my1 = max(0, min(mh - 2, int(round(ry1_n * mh))))
        mx2 = max(mx1 + 2, min(mw, int(round(rx2_n * mw))))
        my2 = max(my1 + 2, min(mh, int(round(ry2_n * mh))))
        alpha = cv2.resize(crop_ctx[my1:my2, mx1:mx2], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)

    def _infer_birefnet_lite(
        self,
        ctx_bgr: np.ndarray,
        out_hw: tuple[int, int] | None = None,
        rel_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> np.ndarray:
        ch, cw = ctx_bgr.shape[:2]
        out_h, out_w = out_hw if out_hw is not None else (ch, cw)
        self._biref_canvas_u8[0] = cv2.resize(ctx_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        assert self._infer_req is not None
        out = self._infer_req.infer({self._loaded_in_name: self._biref_canvas_u8})
        raw = next(iter(out.values()))[0, 0].astype(np.float32)
        mask_ctx = _sigmoid(raw) if (raw.min() < -0.05 or raw.max() > 1.05) else np.clip(raw, 0.0, 1.0)
        mh, mw = mask_ctx.shape
        rx1_n, ry1_n, rx2_n, ry2_n = rel_norm
        mx1 = max(0, min(mw - 2, int(round(rx1_n * mw))))
        my1 = max(0, min(mh - 2, int(round(ry1_n * mh))))
        mx2 = max(mx1 + 2, min(mw, int(round(rx2_n * mw))))
        my2 = max(my1 + 2, min(mh, int(round(ry2_n * mh))))
        alpha = cv2.resize(mask_ctx[my1:my2, mx1:mx2], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)

    def _infer_rvm(
        self,
        roi_bgr: np.ndarray,
        target_size: int,
        downsample_ratio: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = roi_bgr.shape[:2]
        scale = target_size / max(h, w)
        in_w = max(64, int(round(w * scale / 32.0)) * 32)
        in_h = max(64, int(round(h * scale / 32.0)) * 32)
        dr = float(np.clip(downsample_ratio, 0.25, 1.0))

        resized = cv2.resize(roi_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        src = cv2.dnn.blobFromImage(resized, scalefactor=1.0 / 255.0, swapRB=True, crop=False)

        shape_key = (in_h, in_w, round(dr, 3))
        if self._rvm_rec is None or self._rvm_shape_key != shape_key:
            ds_h = max(16, int(round(in_h * dr)))
            ds_w = max(16, int(round(in_w * dr)))
            self._rvm_rec = [
                np.zeros((1, 16, max(1, ds_h // 2), max(1, ds_w // 2)), dtype=np.float32),
                np.zeros((1, 20, max(1, ds_h // 4), max(1, ds_w // 4)), dtype=np.float32),
                np.zeros((1, 40, max(1, ds_h // 8), max(1, ds_w // 8)), dtype=np.float32),
                np.zeros((1, 64, max(1, ds_h // 16), max(1, ds_w // 16)), dtype=np.float32),
            ]
            self._rvm_shape_key = shape_key

        inputs = {
            "src": src,
            "r1i": self._rvm_rec[0],
            "r2i": self._rvm_rec[1],
            "r3i": self._rvm_rec[2],
            "r4i": self._rvm_rec[3],
            "downsample_ratio": np.array([dr], dtype=np.float32),
        }
        assert self._infer_req is not None
        out = self._infer_req.infer(inputs)

        out_map = {k.get_any_name(): v for k, v in out.items()}
        fgr = out_map["fgr"][0]
        pha = out_map["pha"][0, 0]
        self._rvm_rec = [out_map["r1o"], out_map["r2o"], out_map["r3o"], out_map["r4o"]]

        alpha = cv2.resize(pha, (w, h), interpolation=cv2.INTER_LINEAR)
        fgr_rgb_u8 = np.clip(np.transpose(fgr, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        fgr_bgr = cv2.resize(cv2.cvtColor(fgr_rgb_u8, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_LINEAR)
        return fgr_bgr, np.clip(alpha, 0.0, 1.0).astype(np.float32)
