"""后台视频采集与实时抠图推理调度工作线程。"""

from __future__ import annotations

import collections
import copy
import ctypes
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from ..config import MattingSettings, RoiBox
from ..matting import AutoRoiTracker, MattingEngine, MattingMetrics
from ..sources import BilibiliStreamSource, VideoSource


class PipelineWorker(QThread):
    """后台管线线程：自动路由到独显稳帧缓冲、GPU+NPU 双擎 Lookahead 或 60fps 固定背景模式。"""

    preview_frame_ready = Signal(object)  # raw bgr
    cutout_ready = Signal(object, object)  # bgra, MattingMetrics
    cutout_cleared = Signal(str)  # 清空桌宠画面原因（无人物/断流/下播）
    engine_status = Signal(str)
    auto_roi_updated = Signal(float, float, float, float)  # x, y, w, h

    def __init__(self, engine: MattingEngine, roi: RoiBox, settings: MattingSettings) -> None:
        super().__init__()
        self._engine = engine
        self._lock = threading.Lock()
        self._source: VideoSource | None = None
        self._roi = copy.deepcopy(roi)
        self._settings = copy.deepcopy(settings)
        self._stop_flag = threading.Event()
        self._capture_bg_req = False
        self._align_custom_bg_req = False
        self._pending_reset = False
        self._pending_settings: MattingSettings | None = None
        self._last_frame_idx = -1
        self._last_new_frame_ts = 0.0
        self._last_preview_ts = 0.0
        self._last_submit_ts = 0.0
        self._latest_full_bgr: np.ndarray | None = None
        self._recent_frames: collections.deque[np.ndarray] = collections.deque(maxlen=24)
        self._last_recent_sample_ts = 0.0
        self._using_dual = False
        self._using_npu_static = False
        self._using_cuda_async = False
        self._preview_active = True
        self._subject_absent = False
        self._cleared_for_absence = False
        self._cleared_for_offline = False
        self._awaiting_initial_roi = bool(settings.auto_track_roi)
        self._initial_roi_attempts = 0
        self._auto_tracker = AutoRoiTracker(
            self._engine._core,
            on_roi_changed=self._on_auto_roi_detected,
            on_presence_changed=self._on_auto_presence_changed,
            external_mask_fn=self._cuda_fast_detect_mask,
            external_ready_fn=self._cuda_fast_detect_ready,
        )
        self._auto_tracker.set_enabled(bool(settings.auto_track_roi), current_roi=None)

    def _cuda_fast_detect_ready(self) -> bool:
        with self._lock:
            is_cuda = self._settings.model_id == "matanyone2_cuda"
        return bool(is_cuda and self._engine.cuda_matanyone2_runner.can_fast_detect)

    def _cuda_fast_detect_mask(self, full_bgr: np.ndarray) -> np.ndarray | None:
        with self._lock:
            is_cuda = self._settings.model_id == "matanyone2_cuda"
            urgent = bool(self._awaiting_initial_roi or self._subject_absent)
            using_async = self._using_cuda_async
        if not is_cuda:
            return None
        # 稳态非紧急巡检仅在输出缓冲池水位充裕时执行，避免和主抠图抢 GPU 锁导致 1% Low 掉帧
        if (not urgent) and using_async and (not self._engine.cuda_async_runner.has_headroom_for_bg_work(0.50)):
            return None
        return self._engine.cuda_matanyone2_runner.infer_birefnet_full_mask(full_bgr, infer_size=384, wait_timeout=0.06)

    def _on_auto_roi_detected(self, roi: RoiBox) -> None:
        with self._lock:
            if not self._settings.auto_track_roi:
                return
            self._roi = RoiBox(roi.x, roi.y, roi.w, roi.h)
            self._awaiting_initial_roi = False
            self._initial_roi_attempts = 0
            self._subject_absent = False
            self._cleared_for_absence = False
            self._pending_reset = True
            self._align_custom_bg_req = True
        self.auto_roi_updated.emit(roi.x, roi.y, roi.w, roi.h)

    def _on_auto_presence_changed(self, present: bool) -> None:
        with self._lock:
            if not self._settings.auto_track_roi:
                return
            self._subject_absent = not present
            if not present:
                self._awaiting_initial_roi = False
                self._pending_reset = True
            self._cleared_for_absence = False
        if present:
            self.engine_status.emit("已重新检测到 Live2D 主播，恢复实时抠图")

    def set_source(self, source: VideoSource | None) -> None:
        with self._lock:
            self._source = source
            self._last_frame_idx = -1
            self._last_new_frame_ts = time.perf_counter()
            self._latest_full_bgr = None
            self._recent_frames.clear()
            self._align_custom_bg_req = True
            self._pending_reset = True
            self._subject_absent = False
            self._cleared_for_absence = False
            self._cleared_for_offline = False
            auto_on = bool(self._settings.auto_track_roi)
            self._awaiting_initial_roi = bool(auto_on and source is not None)
            self._initial_roi_attempts = 0
        # 切换新直播间/视频时重置自动追踪，立刻定位新主播位置（绝不在主线程抢引擎锁）
        self._auto_tracker.reset()
        self._auto_tracker.set_enabled(auto_on, current_roi=None)

    def set_roi(self, roi: RoiBox) -> None:
        with self._lock:
            self._roi = copy.deepcopy(roi)
            self._awaiting_initial_roi = False
            self._subject_absent = False
            self._cleared_for_absence = False
            self._align_custom_bg_req = True
            self._pending_reset = True

    def update_settings(self, settings: MattingSettings) -> None:
        sc = copy.deepcopy(settings)
        with self._lock:
            old_auto = bool(self._settings.auto_track_roi)
            self._settings = sc
            self._pending_settings = sc
            if not sc.auto_track_roi:
                self._awaiting_initial_roi = False
                self._subject_absent = False
                self._cleared_for_absence = False
            elif not old_auto and self._source is not None:
                self._awaiting_initial_roi = True
                self._initial_roi_attempts = 0
            cur_roi = copy.deepcopy(self._roi)
        if bool(sc.auto_track_roi) != old_auto:
            self._auto_tracker.set_enabled(bool(sc.auto_track_roi), current_roi=None if sc.auto_track_roi else cur_roi)

    def request_capture_static_bg(self) -> None:
        with self._lock:
            self._capture_bg_req = True

    def get_latest_full_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_full_bgr is None else self._latest_full_bgr.copy()

    def get_recent_full_frames(self) -> list[np.ndarray]:
        with self._lock:
            return [f.copy() for f in self._recent_frames]

    def stop_worker(self) -> None:
        self._stop_flag.set()

    def set_preview_active(self, active: bool) -> None:
        with self._lock:
            self._preview_active = bool(active)

    @staticmethod
    def _make_preview_bgr(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w > 960:
            scale = 960.0 / w
            return cv2.resize(bgr, (960, max(1, int(round(h * scale)))), interpolation=cv2.INTER_LINEAR)
        return bgr if bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr)

    def _emit_preview_throttled(self, bgr: np.ndarray, now: float, min_interval: float = 0.015) -> None:
        # 控制台源画面预览支持满 60fps（0.015s），隐藏到托盘时跳过缩放与信号发送
        if not self._preview_active:
            return
        if now - self._last_preview_ts < min_interval:
            return
        self._last_preview_ts = now
        self.preview_frame_ready.emit(self._make_preview_bgr(bgr))

    def _should_use_dual(self, s: MattingSettings) -> bool:
        if s.device == "DIRECTML":
            return False
        if s.model_id in ("isnet_anime", "birefnet_lite") and (s.enable_lookahead or s.device == "GPU+NPU"):
            return True
        # 一档固定背景在尚未采集/导入空背景时，自动无缝回退到二档 ISNet 双擎过渡
        return bool(s.model_id == "hybrid_bg" and not self._engine.has_static_background)

    def _should_use_npu_static(self, s: MattingSettings) -> bool:
        return s.model_id == "hybrid_bg" and s.enable_npu_zero_lag and self._engine.has_static_background

    def _preload_cuda_background(self) -> None:
        """独立低优先级后台线程预加载独显模型，完全不阻塞预览画面渲染与自动追踪！"""
        self._stop_flag.wait(0.15)
        if self._stop_flag.is_set():
            return
        self.engine_status.emit("正在后台预加载独显模型 (不影响画面预览与自动追踪)...")
        _h_thr = None
        try:
            _h_thr = ctypes.windll.kernel32.GetCurrentThread()
            ctypes.windll.kernel32.SetThreadPriority(_h_thr, -1)  # THREAD_PRIORITY_BELOW_NORMAL
        except Exception:
            _h_thr = None
        try:
            self._engine.cuda_matanyone2_runner.ensure_loaded()
            self.engine_status.emit(self._engine.cuda_matanyone2_runner.status_message)
        except Exception as exc:
            self.engine_status.emit(f"后台预加载独显模型失败: {exc}")
        finally:
            if _h_thr is not None:
                try:
                    ctypes.windll.kernel32.SetThreadPriority(_h_thr, 0)  # THREAD_PRIORITY_NORMAL
                except Exception:
                    pass

    def run(self) -> None:
        last_status = ""
        next_deadline = time.perf_counter()
        # 开启 Windows 1ms 高精度定时器，消除默认 15.6ms 休眠粒度造成的掉帧
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
        try:
            # 异步后台预加载独显模型：主循环零等待立即启动，打开软件瞬间即可看画面并自动追踪
            with self._lock:
                init_model = self._settings.model_id
            if init_model == "matanyone2_cuda":
                threading.Thread(
                    target=self._preload_cuda_background,
                    name="CudaPreloadWorker",
                    daemon=True,
                ).start()

            while not self._stop_flag.is_set():
                with self._lock:
                    src = self._source
                    roi = copy.deepcopy(self._roi)
                    s = copy.deepcopy(self._settings)
                    cap_bg = self._capture_bg_req
                    self._capture_bg_req = False
                    align_bg = self._align_custom_bg_req
                    do_reset = self._pending_reset
                    self._pending_reset = False
                    pend_s = self._pending_settings
                    self._pending_settings = None
                    awaiting_init_roi = bool(s.auto_track_roi and self._awaiting_initial_roi)

                if pend_s is not None:
                    self._engine.update_settings(pend_s)
                if do_reset:
                    self._engine.reset_temporal_state()

                if src is None:
                    if self._using_dual:
                        self._engine.dual_runner.reset()
                    if self._using_npu_static:
                        self._engine.npu_static_runner.reset()
                    if self._using_cuda_async:
                        self._engine.cuda_async_runner.reset()
                    self._stop_flag.wait(0.05)
                    continue

                with self._lock:
                    absent = bool(s.auto_track_roi and self._subject_absent)
                    # 若视频源内置了独立原画 YUV 播放器预览通道（如 B 站直连流），PipelineWorker 彻底跳过预览缩放与发帧
                    preview_active = self._preview_active and (not src.has_independent_preview)

                use_cuda_async = s.model_id == "matanyone2_cuda" and s.enable_lookahead
                # 仅在真正进入独显异步稳帧缓冲通道时走无二次节拍 pop_raw_frame()，
                # 后台预加载 / 切房寻框 / 主播暂离期间继续走 pop_next_frame() 保证预览始终匀速 60fps！
                cuda_async_active = (
                    use_cuda_async
                    and self._engine.cuda_matanyone2_runner.is_loaded
                    and (not awaiting_init_roi)
                    and (not absent)
                )
                pkt = src.pop_raw_frame() if cuda_async_active else src.pop_next_frame()
                has_new = pkt is not None and pkt.frame_index != self._last_frame_idx
                if has_new and pkt is not None:
                    self._last_frame_idx = pkt.frame_index
                    now = time.perf_counter()
                    self._last_new_frame_ts = now
                    self._cleared_for_offline = False
                    with self._lock:
                        self._latest_full_bgr = pkt.bgr
                        if s.model_id != "matanyone2_cuda" and now - self._last_recent_sample_ts >= 0.18:
                            self._last_recent_sample_ts = now
                            self._recent_frames.append(pkt.bgr.copy())
                    if preview_active:
                        if not cuda_async_active:
                            self._emit_preview_throttled(pkt.bgr, now)
                        elif not self._engine.cuda_async_runner.is_playing:
                            self._emit_preview_throttled(pkt.bgr, now, min_interval=0.12)

                    # 切直播间首帧优先快速定框：独显 BiRefNet 就绪时 ~0.18s 一步锁定新主播，
                    # 避免旧 ROI 抢跑霸占 GPU 锁导致追踪跌回 3.9s CPU 路径并触发二次重置！
                    if awaiting_init_roi:
                        if self._cuda_fast_detect_ready():
                            det_roi = self._auto_tracker.detect_initial_sync(pkt.bgr)
                            if det_roi is not None:
                                roi = copy.deepcopy(det_roi)
                                awaiting_init_roi = False
                                with self._lock:
                                    self._pending_reset = False
                                self._engine.reset_temporal_state()
                            else:
                                with self._lock:
                                    self._initial_roi_attempts += 1
                                    if self._initial_roi_attempts >= 2:
                                        # 连续 2 帧切房均未检测到人物：直接置为暂离态（不拿旧房 ROI 乱抠），交后台低频巡检
                                        self._awaiting_initial_roi = False
                                        self._subject_absent = True
                                        self._cleared_for_absence = False
                                        awaiting_init_roi = False
                                self._auto_tracker.submit_frame(pkt.bgr)
                        else:
                            self._auto_tracker.submit_frame(pkt.bgr)
                    elif s.auto_track_roi:
                        self._auto_tracker.submit_frame(pkt.bgr)

                    if align_bg:
                        try:
                            self._engine.align_loaded_custom_bg_if_needed(pkt.bgr, roi)
                            with self._lock:
                                self._align_custom_bg_req = False
                        except Exception as exc:
                            self.engine_status.emit(f"空背景自动对齐失败: {exc}")
                else:
                    # 直播流中断/下播检测：若 B 站流已非活跃且超过 1.2s 无新帧，立刻清空悬浮窗避免残影定格
                    stream_dead = isinstance(src, BilibiliStreamSource) and (not src.is_stream_active)
                    if stream_dead and (time.perf_counter() - self._last_new_frame_ts >= 1.2):
                        if not self._cleared_for_offline:
                            self._cleared_for_offline = True
                            self._engine.reset_temporal_state()
                            self.cutout_cleared.emit("直播流中断或已下播，已隐藏桌宠（等待重新开播...）")
                        self._stop_flag.wait(0.08)
                        continue

                # 刚启动时独显模型仍在后台预加载：保持 60fps 源预览与自动追踪秒锁，暂不阻塞去争锁
                if s.model_id == "matanyone2_cuda" and not self._engine.cuda_matanyone2_runner.is_loaded:
                    if not has_new:
                        self._stop_flag.wait(0.002)
                    continue

                # 首次自动追踪尚未完成时（比如切房首帧刚好黑屏），最多等一帧避免旧房 ROI 闪现乱抠
                if awaiting_init_roi and s.model_id == "matanyone2_cuda":
                    if not has_new:
                        self._stop_flag.wait(0.002)
                    continue

                # 自动追踪模式下未检测到 Live2D 主播：暂停推理并清空桌宠
                if absent:
                    if not self._cleared_for_absence:
                        self._cleared_for_absence = True
                        self._engine.reset_temporal_state()
                        self.cutout_cleared.emit("未检测到 Live2D 主播（可能已关闭立绘），已暂停抠图等待主播出现...")
                    if not has_new:
                        self._stop_flag.wait(0.003)
                    continue

                # ---- 独显异步延迟缓冲通道（单层权威 PTS 稳帧缓冲 + 源预览与桌宠同步匀速 60fps） ----
                if use_cuda_async:
                    if self._using_dual:
                        self._engine.dual_runner.stop()
                        self._using_dual = False
                    if self._using_npu_static:
                        self._engine.npu_static_runner.reset()
                        self._using_npu_static = False
                    if not self._using_cuda_async:
                        self._using_cuda_async = True
                        self._engine.cuda_async_runner.ensure_started()
                        self.engine_status.emit(f"已启用独显稳帧缓冲 ({s.lookahead_delay_ms}ms · 防绿发/撞色漂移校准)")

                    # 先弹出到点帧，再分批提交最多 2 帧输入：彻底消除网络 burst 时连续缩放 30 帧阻塞 50~120ms 导致的掉 Low 帧！
                    popped = self._engine.cuda_async_runner.pop_ready_with_preview(s.lookahead_delay_ms)
                    if popped is not None:
                        bgra, prev_bgr, inf_ms, eff_fps, dev_lbl = popped
                        if preview_active and prev_bgr is not None:
                            self.preview_frame_ready.emit(prev_bgr)
                        cur_sz = self._engine.cuda_matanyone2_runner.max_size
                        metrics = MattingMetrics(
                            infer_ms=inf_ms,
                            total_ms=inf_ms,
                            effective_fps=eff_fps,
                            skipped=False,
                            device_in_use=dev_lbl,
                            model_in_use=f"matanyone2_{cur_sz}p({s.lookahead_delay_ms}ms)",
                        )
                        self.cutout_ready.emit(bgra, metrics)
                        msg = self._engine.cuda_matanyone2_runner.status_message
                        if msg != last_status:
                            last_status = msg
                            self.engine_status.emit(msg)

                    submitted = 0
                    if has_new and pkt is not None:
                        for _ in range(2):
                            prev_bgr = self._make_preview_bgr(pkt.bgr) if preview_active else None
                            self._engine.cuda_async_runner.submit(
                                full_bgr=pkt.bgr,
                                roi_box=roi,
                                capture_ts=time.perf_counter(),
                                expand_context=s.enable_expand_context,
                                despill_strength=s.despill_strength,
                                pts_sec=pkt.pts_sec,
                                preview_bgr=prev_bgr,
                            )
                            submitted += 1
                            if submitted >= 2:
                                break
                            nxt = src.pop_raw_frame()
                            if nxt is not None and nxt.frame_index != self._last_frame_idx:
                                pkt = nxt
                                self._last_frame_idx = pkt.frame_index
                                with self._lock:
                                    self._latest_full_bgr = pkt.bgr
                            else:
                                break

                    if popped is None and submitted < 2:
                        self._stop_flag.wait(0.001)
                    continue

                if self._using_cuda_async:
                    self._engine.cuda_async_runner.stop()
                    self._using_cuda_async = False

                use_npu_static = self._should_use_npu_static(s)
                if use_npu_static:
                    if self._using_dual:
                        self._engine.dual_runner.stop()
                        self._using_dual = False
                    if not self._using_npu_static:
                        self._using_npu_static = True
                        self.engine_status.emit(f"正在启动 Intel NPU 固定背景零滞后引擎 ({s.device})...")
                    try:
                        self._engine.npu_static_runner.ensure_started(s.device)
                        msg = self._engine.npu_static_runner.status_message
                        if msg != last_status:
                            last_status = msg
                            self.engine_status.emit(msg)

                        while has_new and pkt is not None:
                            h, w = pkt.bgr.shape[:2]
                            x1, y1, x2, y2 = roi.to_pixels(w, h)
                            self._engine.npu_static_runner.submit(
                                pkt.bgr,
                                (x1, y1, x2, y2),
                                time.perf_counter(),
                                s,
                            )
                            nxt = src.pop_next_frame()
                            if nxt is not None and nxt.frame_index != self._last_frame_idx:
                                pkt = nxt
                                self._last_frame_idx = pkt.frame_index
                                now_i = time.perf_counter()
                                with self._lock:
                                    self._latest_full_bgr = pkt.bgr
                                    if now_i - self._last_recent_sample_ts >= 0.18:
                                        self._last_recent_sample_ts = now_i
                                        self._recent_frames.append(pkt.bgr.copy())
                                self._emit_preview_throttled(pkt.bgr, now_i)
                            else:
                                break

                        emitted_any = False
                        for _ in range(4):
                            popped = self._engine.npu_static_runner.pop_ready(s)
                            if popped is None:
                                break
                            emitted_any = True
                            bgra, _alpha, fg_ms, eff_fps, dev_lbl = popped
                            metrics = MattingMetrics(
                                infer_ms=fg_ms,
                                total_ms=fg_ms,
                                effective_fps=eff_fps,
                                skipped=False,
                                device_in_use=dev_lbl,
                                model_in_use=f"NPU固定背景({s.npu_static_delay_ms}ms)",
                            )
                            self.cutout_ready.emit(bgra, metrics)
                        if not emitted_any:
                            self._stop_flag.wait(0.002)
                    except Exception as exc:
                        self.engine_status.emit(f"NPU固定背景引擎异常: {exc}")
                        self._stop_flag.wait(0.3)
                    continue

                if self._using_npu_static:
                    self._engine.npu_static_runner.reset()
                    self._using_npu_static = False

                use_dual = self._should_use_dual(s)
                if use_dual:
                    dual_model_id = "isnet_anime" if s.model_id == "hybrid_bg" else s.model_id
                    dual_device = "GPU+NPU" if s.model_id == "hybrid_bg" else s.device
                    if not self._using_dual:
                        self._using_dual = True
                        if s.model_id == "hybrid_bg":
                            self.engine_status.emit(
                                "固定背景尚未就绪，已自动回退二档 ISNet 双擎过渡（采背景/导入背景后自动切回 GL720p）"
                            )
                        else:
                            self.engine_status.emit(f"正在启动异步去残影引擎 ({dual_model_id} @ {dual_device})...")
                    try:
                        self._engine.dual_runner.ensure_started(dual_device, dual_model_id)
                        msg = self._engine.dual_runner.status_message
                        if msg != last_status:
                            last_status = msg
                            self.engine_status.emit(msg)

                        while has_new and pkt is not None:
                            h, w = pkt.bgr.shape[:2]
                            x1, y1, x2, y2 = roi.to_pixels(w, h)
                            self._engine.dual_runner.submit(
                                pkt.bgr,
                                (x1, y1, x2, y2),
                                pkt.timestamp,
                                expand_context=s.enable_expand_context,
                            )
                            self._last_submit_ts = time.perf_counter()
                            nxt = src.pop_next_frame()
                            if nxt is not None and nxt.frame_index != self._last_frame_idx:
                                pkt = nxt
                                self._last_frame_idx = pkt.frame_index
                                with self._lock:
                                    self._latest_full_bgr = pkt.bgr
                                self._emit_preview_throttled(pkt.bgr, time.perf_counter())
                            else:
                                break

                        emitted_any = False
                        for _ in range(4):
                            popped = self._engine.dual_runner.pop_ready(s)
                            if popped is None:
                                break
                            emitted_any = True
                            bgra, _alpha, inf_ms, eff_fps, dev_lbl = popped
                            m_tag = "BiRefLite" if s.model_id == "birefnet_lite" else "ISNet全帧"
                            metrics = MattingMetrics(
                                infer_ms=inf_ms,
                                total_ms=inf_ms,
                                effective_fps=eff_fps,
                                skipped=False,
                                device_in_use=dev_lbl,
                                model_in_use=f"{m_tag}({s.lookahead_delay_ms}ms)",
                            )
                            self.cutout_ready.emit(bgra, metrics)
                        if not emitted_any:
                            self._stop_flag.wait(0.002)
                    except Exception as exc:
                        self.engine_status.emit(f"异步引擎异常: {exc}")
                        self._stop_flag.wait(0.3)
                    continue

                # 切换回单帧同步 / 独显满血实时通道
                if self._using_dual:
                    self._engine.dual_runner.stop()
                    self._using_dual = False

                if not has_new or pkt is None:
                    self._stop_flag.wait(0.002)
                    continue

                for _ in range(4):
                    nxt = src.pop_next_frame()
                    if nxt is not None and nxt.frame_index != self._last_frame_idx:
                        pkt = nxt
                        self._last_frame_idx = pkt.frame_index
                        with self._lock:
                            self._latest_full_bgr = pkt.bgr
                    else:
                        break

                bgr = pkt.bgr
                h, w = bgr.shape[:2]
                x1, y1, x2, y2 = roi.to_pixels(w, h)

                if cap_bg:
                    roi_bgr = np.ascontiguousarray(bgr[y1:y2, x1:x2])
                    self._engine.set_static_background(roi_bgr)
                    self.engine_status.emit("已截取当前 ROI 静态空背景图")

                try:
                    res = self._engine.process_frame(bgr, (x1, y1, x2, y2))
                    self.cutout_ready.emit(res.bgra, res.metrics)
                    msg = self._engine.status_message
                    if msg != last_status:
                        last_status = msg
                        self.engine_status.emit(msg)
                except Exception as exc:
                    self.engine_status.emit(f"推理异常: {exc}")
                    self._stop_flag.wait(0.4)
                    next_deadline = time.perf_counter()
                    continue

                # 无漂移固定步长帧步进节拍器（Frame Pacing）
                interval = 1.0 / max(5, s.target_fps)
                now_done = time.perf_counter()
                next_deadline += interval
                if next_deadline < now_done:
                    next_deadline = now_done
                else:
                    sleep_s = next_deadline - now_done
                    if sleep_s > 0.0015:
                        self._stop_flag.wait(sleep_s)
        finally:
            self._auto_tracker.stop()
            self._engine.shutdown()
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass
