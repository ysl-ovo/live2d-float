"""Windows 后台窗口捕获源（支持遮挡时抓取浏览器画面）与窗口枚举。"""

from __future__ import annotations

import ctypes
import threading
import time

import mss
import numpy as np
import win32gui
import win32ui

from .base import FramePacket, VideoSource

PW_RENDERFULLCONTENT = 2


def list_capturable_windows(exclude_keywords: tuple[str, ...] = ("Live2D Float",)) -> list[tuple[int, str]]:
    """枚举当前系统所有可见窗口，返回 [(hwnd, title), ...]。"""
    results: list[tuple[int, str]] = []

    def _enum_cb(hwnd: int, _extra) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd).strip()
        if not title:
            return True
        if any(k in title for k in exclude_keywords):
            return True
        try:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
            if (right - left) < 120 or (bottom - top) < 90:
                return True
        except Exception:
            return True
        results.append((hwnd, title))
        return True

    win32gui.EnumWindows(_enum_cb, None)
    results.sort(key=lambda x: x[1].lower())
    return results


class WindowCaptureSource(VideoSource):
    """优先使用 PrintWindow(PW_RENDERFULLCONTENT) 后台抓窗，失败时自动兜底 mss 截屏。"""

    def __init__(self, hwnd: int, window_title: str = "", target_fps: int = 30) -> None:
        self.hwnd = hwnd
        self.window_title = window_title
        self.target_fps = max(5, min(60, target_fps))

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_frame: FramePacket | None = None
        self._frame_index = 0
        self._status = "未启动"

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._status = f"窗口捕获: {self.window_title or self.hwnd}"
        self._thread = threading.Thread(target=self._run_loop, name="WindowCaptureWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._status = "已停止"

    def get_latest_frame(self) -> FramePacket | None:
        with self._frame_lock:
            return self._latest_frame

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    @property
    def status_text(self) -> str:
        return self._status

    def _capture_print_window(self) -> np.ndarray | None:
        if not win32gui.IsWindow(self.hwnd):
            return None
        if win32gui.IsIconic(self.hwnd):
            self._status = "提示：目标窗口已最小化，请还原窗口（可放后台遮挡）"
            return None

        left, top, right, bottom = win32gui.GetWindowRect(self.hwnd)
        w = right - left
        h = bottom - top
        if w <= 16 or h <= 16:
            return None

        hwnd_dc = win32gui.GetWindowDC(self.hwnd)
        mfc_dc = None
        save_dc = None
        bitmap = None
        try:
            mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
            save_dc = mfc_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
            save_dc.SelectObject(bitmap)
            ok = ctypes.windll.user32.PrintWindow(self.hwnd, save_dc.GetSafeHdc(), PW_RENDERFULLCONTENT)
            if not ok:
                return None
            bmp_bits = bitmap.GetBitmapBits(True)
            img = np.frombuffer(bmp_bits, dtype=np.uint8).reshape((h, w, 4))
            return np.ascontiguousarray(img[:, :, :3])
        finally:
            if bitmap is not None:
                win32gui.DeleteObject(bitmap.GetHandle())
            if save_dc is not None:
                save_dc.DeleteDC()
            if mfc_dc is not None:
                mfc_dc.DeleteDC()
            win32gui.ReleaseDC(self.hwnd, hwnd_dc)

    def _run_loop(self) -> None:
        interval = 1.0 / self.target_fps
        sct = mss.mss()
        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                bgr = None
                try:
                    bgr = self._capture_print_window()
                    if bgr is not None and bgr.mean() < 0.5:
                        # 极少数硬件加速窗 PrintWindow 全黑时回退到 mss 屏幕区域
                        bgr = None
                except Exception:
                    bgr = None

                if bgr is None and win32gui.IsWindow(self.hwnd) and not win32gui.IsIconic(self.hwnd):
                    try:
                        left, top, right, bottom = win32gui.GetWindowRect(self.hwnd)
                        if right > left + 16 and bottom > top + 16:
                            raw = sct.grab({"left": left, "top": top, "width": right - left, "height": bottom - top})
                            bgr = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])
                    except Exception:
                        bgr = None

                if bgr is not None:
                    self._frame_index += 1
                    self._status = f"窗口捕获中 ({bgr.shape[1]}x{bgr.shape[0]}): {self.window_title}"
                    pkt = FramePacket(bgr=bgr, timestamp=time.perf_counter(), frame_index=self._frame_index)
                    with self._frame_lock:
                        self._latest_frame = pkt

                elapsed = time.perf_counter() - t0
                sleep_s = interval - elapsed
                if sleep_s > 0.001:
                    self._stop_event.wait(sleep_s)
        finally:
            sct.close()
