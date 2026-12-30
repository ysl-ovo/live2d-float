"""零显存占用的轻量级 Live2D 主播自动追踪器（ISNet-Anime @ OpenVINO CPU 后台异步巡检）。

设计目标：
1. 免手动框选：开播/切场景时自动定位画面中的 Live2D 主播区域（居中杂谈大窗 / 角落游戏小窗皆可）；
2. 0 显存 / 0 GPU 争抢：运行在独立低线程数 OpenVINO CPU 后台线程，完全不影响 CUDA 50 FPS 抠图；
3. 死区防抖（Deadzone Hysteresis）：只要主播仍在当前 ROI 安全区内，ROI 纹丝不动，避免频繁重录 CUDAGraph；
4. 换位秒跟：当主播切场景或大幅换位/缩放时，自动将 ROI 切换至新位置并通知主引擎重新锁定。
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

import cv2
import numpy as np
import openvino as ov

from ..config import OV_CACHE_DIR, RoiBox
from .models import ensure_model_file


class AutoRoiTracker:
    """后台异步全图 Live2D 位置检测与死区防抖追踪器。"""

    def __init__(
        self,
        core: ov.Core,
        on_roi_changed: Callable[[RoiBox], None] | None = None,
        on_presence_changed: Callable[[bool], None] | None = None,
        external_mask_fn: Callable[[np.ndarray], np.ndarray | None] | None = None,
        external_ready_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._core = core
        self._on_roi_changed = on_roi_changed
        self._on_presence_changed = on_presence_changed
        self._external_mask_fn = external_mask_fn
        self._external_ready_fn = external_ready_fn

        self._lock = threading.Lock()
        self._enabled = False
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_processed_seq = -1
        self._last_detect_ts = 0.0
        self._prev_scene_thumb: np.ndarray | None = None

        self._current_roi: RoiBox | None = None
        self._pending_candidate: RoiBox | None = None
        self._pending_hits = 0
        self._scene_jump_flag = False
        self._miss_streak = 0
        self._subject_present = True
        self._subject_hist: np.ndarray | None = None  # 主播 HSV 外观颜色指纹，抗游戏立绘/别的角色抢框
        self._last_detect_skipped = False

        self._compiled = None
        self._infer_req = None
        self._in_name = "img"
        self._canvas: np.ndarray | None = None

        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="AutoRoiTracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def set_enabled(self, enabled: bool, current_roi: RoiBox | None = None) -> None:
        with self._lock:
            changed = self._enabled != enabled
            self._enabled = enabled
            if current_roi is not None:
                self._current_roi = RoiBox(current_roi.x, current_roi.y, current_roi.w, current_roi.h)
            if enabled and changed:
                self._pending_candidate = None
                self._pending_hits = 0
                self._last_detect_ts = 0.0
                self._wake_event.set()
        if enabled:
            self.start()

    def reset(self) -> None:
        with self._lock:
            self._current_roi = None
            self._pending_candidate = None
            self._pending_hits = 0
            self._miss_streak = 0
            self._subject_present = True
            self._subject_hist = None
            self._last_detect_ts = 0.0
            self._prev_scene_thumb = None
            self._latest_frame = None
            self._frame_seq = 0
            self._last_processed_seq = -1

    def submit_frame(self, full_bgr: np.ndarray) -> None:
        """非阻塞提交最新全图（跨步抽样做场景突变判断，耗时 <0.02ms，避免每帧 1080p 缩放）。"""
        with self._lock:
            if not self._enabled:
                return
            now = time.perf_counter()
            h, w = full_bgr.shape[:2]
            thumb = full_bgr[:: max(1, h // 18), :: max(1, w // 32)]
            scene_jump = False
            if (
                self._prev_scene_thumb is not None
                and self._prev_scene_thumb.shape == thumb.shape
                and float(cv2.absdiff(thumb, self._prev_scene_thumb).mean()) > 32.0
            ):
                scene_jump = True
            self._prev_scene_thumb = thumb.copy()

            # 首次未锁定 / 主播暂离时加速巡检（0.12s~0.45s）；稳态无切场时放宽到 12s（切场 scene_jump 仍 0ms 瞬时响应），
            # 大幅减少稳态 BiRefNet 抢锁，保住 60fps 直播间 1% Low 帧！
            if self._current_roi is None:
                interval = 0.12 if self._subject_present else 0.45
            else:
                interval = 12.0
            if scene_jump or (now - self._last_detect_ts >= interval):
                self._latest_frame = full_bgr.copy()
                self._frame_seq += 1
                if scene_jump:
                    self._scene_jump_flag = True
                self._wake_event.set()

    def detect_initial_sync(self, full_bgr: np.ndarray) -> RoiBox | None:
        """切直播间/首次接入时在首帧直接同步快速定位 ROI（独显 BiRefNet 下仅 ~0.2s 一步到位）。"""
        det, det_hist = self._detect_raw_box(full_bgr, None)
        if det is None:
            return None
        with self._lock:
            if not self._enabled:
                return None
            self._current_roi = det
            if det_hist is not None:
                self._subject_hist = det_hist
            self._miss_streak = 0
            self._subject_present = True
            self._pending_candidate = None
            self._pending_hits = 0
            self._last_detect_ts = time.perf_counter()
        if self._on_roi_changed is not None:
            self._on_roi_changed(det)
        return det

    def _ensure_model(self) -> bool:
        if self._infer_req is not None:
            return True
        try:
            model_path = ensure_model_file("isnet_anime")
            if model_path is None:
                return False
            OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            ov_model = self._core.read_model(str(model_path))
            self._in_name = ov_model.inputs[0].any_name
            cfg = {
                "CACHE_DIR": str(OV_CACHE_DIR),
                "INFERENCE_NUM_THREADS": str(min(6, max(2, (os.cpu_count() or 4) // 2))),
                "PERFORMANCE_HINT": "LATENCY",
            }
            self._compiled = self._core.compile_model(ov_model, "CPU", cfg)
            self._infer_req = self._compiled.create_infer_request()
            return True
        except Exception:
            return False

    @staticmethod
    def _compute_hsv_hist(bgr_patch: np.ndarray, mask_u8: np.ndarray | None = None) -> np.ndarray | None:
        if bgr_patch.size == 0 or bgr_patch.shape[0] < 8 or bgr_patch.shape[1] < 8:
            return None
        hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], mask_u8, [18, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        return hist

    def _detect_raw_box(self, full_bgr: np.ndarray, prev_roi: RoiBox | None) -> tuple[RoiBox | None, np.ndarray | None]:
        """检测主体 ROI 与外观指纹，锁忙/水位偏低跳过时置位 self._last_detect_skipped。"""
        self._last_detect_skipped = False
        h, w = full_bgr.shape[:2]
        out: np.ndarray | None = None
        rz: np.ndarray | None = None
        ext_ready = bool(self._external_ready_fn is not None and self._external_ready_fn())
        if self._external_mask_fn is not None:
            ext = self._external_mask_fn(full_bgr)
            if ext is not None and ext.ndim == 2 and ext.shape[0] >= 32:
                out = ext
                nh, nw = out.shape[:2]
                rz = cv2.resize(full_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            elif ext_ready:
                # 独显快检已就绪但本次因锁忙或缓冲水位偏低跳过：不误计为“无人”
                self._last_detect_skipped = True
                return None, None

        if out is None:
            if not self._ensure_model() or self._infer_req is None or self._compiled is None:
                self._last_detect_skipped = True
                return None, None
            if self._canvas is None:
                self._canvas = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
            s = 1024
            scale = min(s / float(h), s / float(w))
            nh = max(16, int(round(h * scale)))
            nw = max(16, int(round(w * scale)))
            rz = cv2.resize(full_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(rz, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
            self._canvas.fill(0.0)
            self._canvas[0, :, :nh, :nw] = np.transpose(rgb, (2, 0, 1))
            out = self._infer_req.infer({self._in_name: self._canvas})[self._compiled.output(0)][0, 0][:nh, :nw]

        assert rz is not None
        nh, nw = out.shape[:2]
        # 0.55 阈值 + 轻度开运算先切断与背景公告牌/游戏角色的细桥粘连，再轻度闭运算合并飘散发丝
        bin_m = (out > 0.55).astype(np.uint8)
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n_lbl, labels, stats, _centroids = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        if n_lbl <= 1:
            return None, None

        total_area = float(nw * nh)
        ref_hist = self._subject_hist
        best_score = -1.0
        best_box: tuple[float, float, float, float] | None = None
        best_hist: np.ndarray | None = None
        best_mask: np.ndarray | None = None

        for lbl in range(1, n_lbl):
            x, y, bw, bh, area = stats[lbl]
            area_ratio = float(area) / total_area
            if area_ratio < 0.008 or area_ratio > 0.88:
                continue
            nx1, ny1 = x / float(nw), y / float(nh)
            nx2, ny2 = (x + bw) / float(nw), (y + bh) / float(nh)
            cx, cy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5

            # 计算当前候选人物的 HSV 颜色指纹（发色+服饰主色，有效区分主播与游戏立绘/连麦角色）
            cand_mask = ((labels[y : y + bh, x : x + bw] == lbl).astype(np.uint8)) * 255
            cand_hist = self._compute_hsv_hist(rz[y : y + bh, x : x + bw], cand_mask)

            # 面积取平方根阻尼，避免画面突然冒出巨大游戏立绘凭面积碾压小窗主播
            score = area_ratio**0.55
            # 主播 Live2D 绝大多数贴近画面底边，给予明显优先权（抗游戏内上方/中部角色干扰）
            if ny2 > 0.88:
                score *= 1.85
            elif ny2 > 0.78:
                score *= 1.30

            # 外观指纹匹配加权：优先认准已锁定的主播本人
            if ref_hist is not None and cand_hist is not None:
                sim = max(0.0, float(cv2.compareHist(ref_hist, cand_hist, cv2.HISTCMP_CORREL)))
                score *= 0.45 + 1.85 * sim

            # 位置连续性与已锁定保护：如果该候选就在当前已锁定的 ROI 内，给予极高稳定权重防别的角色抢框
            if prev_roi is not None:
                pcx = prev_roi.x + prev_roi.w * 0.5
                pcy = prev_roi.y + prev_roi.h * 0.5
                dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
                if dist < 0.18:
                    score *= 2.40
                elif dist < 0.30:
                    score *= 1.45

            if score > best_score:
                best_score = score
                best_box = (nx1, ny1, nx2, ny2)
                best_hist = cand_hist
                best_mask = cand_mask

        if best_box is None:
            return None, None

        nx1, ny1, nx2, ny2 = best_box
        # 仅对顶部做极细 UI 边框拖尾裁剪（< 2.5% 宽度），绝不裁剪左右以防切掉马尾/发丝/手臂尖端
        if best_mask is not None and best_mask.shape[0] >= 16 and best_mask.shape[1] >= 16:
            mh = best_mask.shape[0]
            row_frac = (best_mask > 0).mean(axis=1)
            valid_rows = np.where(row_frac >= 0.025)[0]
            if valid_rows.size >= 8:
                ry_top = int(valid_rows[0])
                bh_old = ny2 - ny1
                ny1_t = ny1 + (ry_top / float(mh)) * bh_old
                if (ny2 - ny1_t) >= 0.08:
                    ny1 = ny1_t

        bw = nx2 - nx1
        bh = ny2 - ny1
        # 给四周留出充足活动余量（容纳主播晃头/抬手/飘发而不触发改框，同时保证边缘背景参照防闪烁）
        pad_x = min(0.055, max(0.030, bw * 0.11))
        pad_top = min(0.055, max(0.028, bh * 0.08))
        pad_bot = 0.0 if ny2 > 0.93 else min(0.028, max(0.014, bh * 0.045))

        rx1 = max(0.0, nx1 - pad_x)
        ry1 = max(0.0, ny1 - pad_top)
        rx2 = min(1.0, nx2 + pad_x)
        ry2 = 1.0 if ny2 > 0.93 else min(1.0, ny2 + pad_bot)
        if rx1 < 0.04:
            rx1 = 0.0
        if rx2 > 0.95:
            rx2 = 1.0

        # 按 0.01 步长量化，消除细微抖动的同时避免过度外扩
        q = 0.01
        rx1 = max(0.0, round(rx1 / q) * q)
        ry1 = max(0.0, round(ry1 / q) * q)
        rx2 = min(1.0, round(rx2 / q) * q)
        ry2 = min(1.0, round(ry2 / q) * q)
        rw = max(0.10, rx2 - rx1)
        rh = max(0.14, ry2 - ry1)
        if rx1 + rw > 1.0:
            rx1 = max(0.0, 1.0 - rw)
        if ry1 + rh > 1.0:
            ry1 = max(0.0, 1.0 - rh)
        return RoiBox(x=rx1, y=ry1, w=rw, h=rh), best_hist

    @staticmethod
    def _is_within_deadzone(cur: RoiBox, det: RoiBox) -> bool:
        """强防抖死区：主播日常晃动/抬手/换表情时 ROI 纹丝不动，仅真正切窗或大幅换位时才切换。"""
        c_cx, c_cy = cur.x + cur.w * 0.5, cur.y + cur.h * 0.5
        d_cx, d_cy = det.x + det.w * 0.5, det.y + det.h * 0.5
        center_dist = ((c_cx - d_cx) ** 2 + (c_cy - d_cy) ** 2) ** 0.5

        w_ratio = det.w / max(0.01, cur.w)
        h_ratio = det.h / max(0.01, cur.h)
        # 1. 中心接近且尺寸变化在日常动作幅度内 -> 严锁不动
        if center_dist < 0.095 and 0.68 <= w_ratio <= 1.38 and 0.68 <= h_ratio <= 1.38:
            return True

        # 2. 主体大部分仍在当前 ROI 安全区内，且当前框没有荒谬地过大 -> 严锁不动，杜绝忽大忽小
        ix1 = max(cur.x, det.x)
        iy1 = max(cur.y, det.y)
        ix2 = min(cur.x + cur.w, det.x + det.w)
        iy2 = min(cur.y + cur.h, det.y + det.h)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        det_area = max(1e-5, det.w * det.h)
        cur_area = max(1e-5, cur.w * cur.h)
        return (inter / det_area) > 0.85 and (det_area / cur_area) > 0.45 and w_ratio >= 0.62 and h_ratio >= 0.62

    @staticmethod
    def _boxes_close(a: RoiBox, b: RoiBox) -> bool:
        acx, acy = a.x + a.w * 0.5, a.y + a.h * 0.5
        bcx, bcy = b.x + b.w * 0.5, b.y + b.h * 0.5
        return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 < 0.10

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(0.3)
            self._wake_event.clear()
            if self._stop_event.is_set():
                return

            with self._lock:
                if not self._enabled or self._latest_frame is None or self._frame_seq == self._last_processed_seq:
                    continue
                frame = self._latest_frame
                self._last_processed_seq = self._frame_seq
                self._last_detect_ts = time.perf_counter()
                cur_roi = self._current_roi
                was_scene_jump = self._scene_jump_flag
                self._scene_jump_flag = False

            det, det_hist = self._detect_raw_box(frame, cur_roi)
            if self._last_detect_skipped:
                continue
            if det is None:
                emit_absent = False
                with self._lock:
                    if not self._enabled:
                        continue
                    self._miss_streak += 1
                    self._pending_candidate = None
                    self._pending_hits = 0
                    # 连续 3 次全图均未检测到有效 Live2D 人物，才判定主播关闭 Live2D，避免切场闪黑误隐藏
                    if self._miss_streak >= 3 and self._subject_present:
                        self._subject_present = False
                        self._current_roi = None
                        emit_absent = True
                if emit_absent and self._on_presence_changed is not None:
                    self._on_presence_changed(False)
                continue

            emit_roi: RoiBox | None = None
            emit_present = False
            with self._lock:
                if not self._enabled:
                    continue
                self._miss_streak = 0
                if not self._subject_present:
                    self._subject_present = True
                    emit_present = True
                if self._current_roi is None:
                    # 首次自动锁定或主播重新开启 Live2D，立刻生效并记录外观指纹！
                    self._current_roi = det
                    if det_hist is not None:
                        self._subject_hist = det_hist
                    self._pending_candidate = None
                    self._pending_hits = 0
                    emit_roi = det
                elif self._is_within_deadzone(self._current_roi, det):
                    # 稳态内温和更新外观指纹（适应灯光/表情微变）
                    if det_hist is not None:
                        if self._subject_hist is None:
                            self._subject_hist = det_hist
                        else:
                            self._subject_hist = self._subject_hist * 0.85 + det_hist * 0.15
                    self._pending_candidate = None
                    self._pending_hits = 0
                else:
                    # 位置/尺寸明显变化：场景突变时连续 2 次一致即跟进，普通稳态需连续 3 次一致才切框
                    req_hits = 2 if was_scene_jump else 3
                    if self._pending_candidate is not None and self._boxes_close(self._pending_candidate, det):
                        self._pending_hits += 1
                    else:
                        self._pending_candidate = det
                        self._pending_hits = 1

                    if self._pending_hits >= req_hits:
                        self._current_roi = det
                        if det_hist is not None and self._subject_hist is None:
                            self._subject_hist = det_hist
                        self._pending_candidate = None
                        self._pending_hits = 0
                        emit_roi = det

            if emit_roi is not None and self._on_roi_changed is not None:
                self._on_roi_changed(emit_roi)
            if emit_present and self._on_presence_changed is not None:
                self._on_presence_changed(True)
