"""视频画面源抽象基类与数据包。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class FramePacket:
    """单帧图像数据包（BGR uint8）。"""

    bgr: np.ndarray
    timestamp: float
    frame_index: int
    pts_sec: float = -1.0
    decode_ts: float = 0.0


@dataclass
class PreviewFrame:
    """独立高帧率原画预览帧（支持原生 YUV420P 零转换直传 OpenGL 纹理，也兼容 BGR）。"""

    width: int
    height: int
    pts_sec: float
    yuv420p: np.ndarray | None = None
    bgr: np.ndarray | None = None
    full_range: bool = False
    bt709: bool = True


class VideoSource(ABC):
    """统一的视频源接口：B站直播流、后台窗口捕获、本地视频文件。"""

    @abstractmethod
    def start(self) -> None:
        """启动拉流/采集线程。"""

    @abstractmethod
    def stop(self) -> None:
        """停止并释放资源。"""

    @abstractmethod
    def get_latest_frame(self) -> FramePacket | None:
        """非阻塞获取最新一帧。"""

    def pop_next_frame(self) -> FramePacket | None:
        """按播放节拍取出下一帧（流媒体源带抖动缓冲匀速出帧，防止 TCP burst 丢帧）。"""
        return self.get_latest_frame()

    def pop_raw_frame(self) -> FramePacket | None:
        """无二次节拍直接 FIFO 取出解码帧（供下游自带 PTS 大缓冲的管线使用，避免双层节拍打架）。"""
        return self.pop_next_frame()

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """是否处于运行状态。"""

    @property
    @abstractmethod
    def status_text(self) -> str:
        """当前状态描述。"""

    def set_audio_options(self, enabled: bool, volume: float, delay_ms: int) -> None:
        """动态更新音频播放参数（仅支持音频的源生效）。"""

    @property
    def has_independent_preview(self) -> bool:
        """是否内置独立于 AI 推理链路的原画 PTS 预览缓冲（如 B 站直连直播流）。"""
        return False

    def set_preview_enabled(self, enabled: bool) -> None:
        """控制台可见性变化时动态开关独立预览缓冲，最小化到托盘时零内存占用。"""

    def pop_preview_frame(self) -> PreviewFrame | None:
        """按独立纯媒体 PTS 时钟非阻塞弹出当前到点的原画预览帧。"""
        return None
