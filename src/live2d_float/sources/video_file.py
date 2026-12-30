"""本地视频文件循环播放源（用于离线测试录屏效果与演示）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import av

from .base import FramePacket, VideoSource


class FileVideoSource(VideoSource):
    """基于 PyAV 的本地视频循环播放源。"""

    def __init__(self, file_path: str | Path, loop: bool = True) -> None:
        self.file_path = Path(file_path)
        self.loop = loop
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
        self._status = f"播放本地视频: {self.file_path.name}"
        self._thread = threading.Thread(target=self._run_loop, name="FileVideoWorker", daemon=True)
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

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            container = None
            try:
                container = av.open(str(self.file_path))
                v_stream = next((s for s in container.streams if s.type == "video"), None)
                if v_stream is None:
                    self._status = "错误：文件中无视频轨道"
                    return
                fps = float(v_stream.average_rate) if v_stream.average_rate else 30.0
                fps = max(10.0, min(60.0, fps))
                interval = 1.0 / fps
                self._status = f"本地视频 ({v_stream.width}x{v_stream.height} @{fps:.0f}fps): {self.file_path.name}"

                for frame in container.decode(video=0):
                    if self._stop_event.is_set():
                        return
                    t0 = time.perf_counter()
                    bgr = frame.to_ndarray(format="bgr24")
                    self._frame_index += 1
                    pkt = FramePacket(bgr=bgr, timestamp=t0, frame_index=self._frame_index)
                    with self._frame_lock:
                        self._latest_frame = pkt
                    sleep_s = interval - (time.perf_counter() - t0)
                    if sleep_s > 0.001:
                        self._stop_event.wait(sleep_s)
                if not self.loop:
                    break
            except Exception as exc:
                self._status = f"本地视频错误: {exc}"
                return
            finally:
                if container is not None:
                    try:
                        container.close()
                    except Exception:
                        pass
