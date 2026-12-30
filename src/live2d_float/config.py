"""应用配置与按房间号持久化的预设管理。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.json"
MODELS_DIR = PROJECT_ROOT / "models"
OV_CACHE_DIR = MODELS_DIR / ".ov_cache"


@dataclass
class RoiBox:
    """归一化 ROI 裁剪区域 [0.0, 1.0]，避免分辨率变化后框选错位。"""

    x: float = 0.55
    y: float = 0.25
    w: float = 0.42
    h: float = 0.75

    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        x1 = max(0, min(frame_w - 16, int(round(self.x * frame_w))))
        y1 = max(0, min(frame_h - 16, int(round(self.y * frame_h))))
        x2 = max(x1 + 16, min(frame_w, int(round((self.x + self.w) * frame_w))))
        y2 = max(y1 + 16, min(frame_h, int(round((self.y + self.h) * frame_h))))
        return x1, y1, x2, y2


@dataclass
class MattingSettings:
    """抠图引擎与后处理参数。"""

    model_id: str = "isnet_anime"  # isnet_anime | birefnet_lite | hybrid_bg | rvm_mobilenetv3 | chroma_bg
    device: str = "GPU+NPU"  # GPU | NPU | GPU+NPU | CPU | AUTO
    input_size: int = 512  # 320 | 384 | 512 | 1024
    cuda_max_size: int = 0  # 0=自动(按桌宠尺寸与显卡自适应), 384=极速, 512=均衡, 720=超清
    rvm_downsample_ratio: float = 0.5
    target_fps: int = 30
    # 1~2 秒缓冲 Lookahead（双向去闪烁 + GPU/NPU 异步双擎并发）
    enable_lookahead: bool = True
    lookahead_delay_ms: int = 900  # 300~2200ms，同步对齐音频延迟
    lookahead_window: int = 3  # 3 或 5 帧双向零相位滤波
    # 固定背景 + Intel NPU 零滞后协同模式参数（0% GPU 占用）
    custom_bg_path: str = ""
    hybrid_isnet_interval: int = 2  # 每 N 帧跑一次 NPU 语义关键帧（NPU 15.5Hz 下每 2 帧即可零滞后）
    enable_npu_zero_lag: bool = True  # 开启 ~110ms 短缓冲实现 NPU 语义与当前帧零滞后对齐
    npu_static_delay_ms: int = 110  # 固定背景 NPU 对齐缓冲 (60~300ms)，自动对齐音频
    # Live2D 专属后处理与去残影开关
    auto_track_roi: bool = True  # 自动追踪主播位置（免手动框选，支持切场景/换位自动跟随）
    enable_expand_context: bool = True  # 推理时自动扩大背景视野再裁回 ROI，消除紧裁导致的角落灰雾
    enable_hysteresis_clean: bool = True  # 磁滞双阈值去游离灰雾，仅保留主体紧邻抗锯齿窄边
    enable_motion_adaptive: bool = True
    motion_threshold: float = 1.6  # ROI 平均像素差阈值，低于此值降低推理频率
    enable_anchor_filter: bool = False
    anchor_x: float = 0.5  # ROI 内归一化锚点坐标
    anchor_y: float = 0.5
    enable_guided_filter: bool = True
    temporal_smooth: float = 0.45  # 0~0.85，运动自适应时序平滑强度
    despill_strength: float = 0.65  # 0~1.0，前景去黑边/去背景色污染
    alpha_threshold_low: float = 0.22  # 低于此 alpha 清零去噪（Live2D 锐利轮廓防灰雾）
    alpha_threshold_high: float = 0.90  # 高于此 alpha 置 1 增强不透明度
    # 纯色/背景差分模式参数
    chroma_bgr: list[int] = field(default_factory=lambda: [0, 255, 0])
    chroma_tolerance: float = 42.0
    bg_diff_threshold: float = 28.0


@dataclass
class OverlaySettings:
    """Live2D 透明桌宠悬浮窗状态。"""

    x: int = 1280
    y: int = 480
    width: int = 380
    height: int = 440
    opacity: float = 1.0
    mirror_x: bool = False
    click_through: bool = False
    visible: bool = True


@dataclass
class DanmakuSettings:
    """配套透明弹幕悬浮窗状态（少遮挡高可读性原生像素透明渲染）。"""

    enabled: bool = True
    mode: str = "native"  # native
    theme: str = "laplace_transparent"  # laplace_transparent | classic_bubble | laplace_dark
    x: int = 860
    y: int = 560
    width: int = 360
    height: int = 340
    font_size: int = 13
    item_spacing: int = 3
    border_radius: int = 8
    bg_alpha: int = 0  # 0~220，默认 0 完全透明少遮挡
    max_items: int = 50
    show_medal: bool = True
    show_timestamp: bool = False
    show_gift: bool = True
    show_system: bool = True
    text_shadow: bool = True
    show_input_bar: bool = True
    click_through: bool = False


@dataclass
class RoomPreset:
    """按房间号保存的专属配置。"""

    room_id: str = ""
    roi: RoiBox = field(default_factory=RoiBox)
    matting: MattingSettings = field(default_factory=MattingSettings)
    overlay: OverlaySettings = field(default_factory=OverlaySettings)


@dataclass
class AppConfig:
    """全局应用配置。"""

    source_type: str = "bilibili"  # bilibili | window | file
    last_room_id: str = ""
    bili_cookie: str = ""
    bili_qn: int = 10000  # 10000=原画, 400=蓝光, 250=超清, 150=高清
    enable_audio: bool = True
    audio_volume: float = 0.8
    audio_sync_delay_ms: int = 60  # 自动/手动补偿 AI 推理延迟
    last_window_title: str = ""
    last_video_file: str = ""
    global_hotkey_lock: str = "Ctrl+Shift+L"
    danmaku: DanmakuSettings = field(default_factory=DanmakuSettings)
    current_roi: RoiBox = field(default_factory=RoiBox)
    matting: MattingSettings = field(default_factory=MattingSettings)
    overlay: OverlaySettings = field(default_factory=OverlaySettings)
    room_presets: dict[str, dict] = field(default_factory=dict)
    recent_rooms: list[dict] = field(default_factory=list)

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> AppConfig:
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            cfg = cls(
                source_type=raw.get("source_type", "bilibili"),
                last_room_id=str(raw.get("last_room_id", "")),
                bili_cookie=str(raw.get("bili_cookie", "")),
                bili_qn=int(raw.get("bili_qn", 10000)),
                enable_audio=bool(raw.get("enable_audio", True)),
                audio_volume=float(raw.get("audio_volume", 0.8)),
                audio_sync_delay_ms=int(raw.get("audio_sync_delay_ms", 60)),
                last_window_title=str(raw.get("last_window_title", "")),
                last_video_file=str(raw.get("last_video_file", "")),
                global_hotkey_lock=str(raw.get("global_hotkey_lock", "Ctrl+Shift+L")),
                danmaku=_load_dc(DanmakuSettings, raw.get("danmaku", {})),
                current_roi=_load_dc(RoiBox, raw.get("current_roi", {})),
                matting=_load_dc(MattingSettings, raw.get("matting", {})),
                overlay=_load_dc(OverlaySettings, raw.get("overlay", {})),
                room_presets=dict(raw.get("room_presets", {})),
                recent_rooms=list(raw.get("recent_rooms", []))[:20],
            )
            return cfg
        except Exception:
            return cls()

    def save_room_preset(self, room_id: str) -> None:
        if not room_id:
            return
        self.room_presets[str(room_id)] = {
            "roi": asdict(self.current_roi),
            "matting": asdict(self.matting),
            "overlay": asdict(self.overlay),
        }

    def load_room_preset(self, room_id: str) -> bool:
        data = self.room_presets.get(str(room_id))
        if not data:
            return False
        self.current_roi = _load_dc(RoiBox, data.get("roi", {}))
        self.matting = _load_dc(MattingSettings, data.get("matting", {}))
        self.overlay = _load_dc(OverlaySettings, data.get("overlay", {}))
        return True

    def record_recent_room(self, room_id: str, uname: str = "", title: str = "", face: str = "") -> None:
        rid = str(room_id).strip()
        if not rid:
            return
        import time

        existing_uname = uname
        existing_title = title
        existing_face = face
        filtered: list[dict] = []
        for item in self.recent_rooms:
            if str(item.get("room_id", "")) == rid:
                if not existing_uname:
                    existing_uname = str(item.get("uname", ""))
                if not existing_title:
                    existing_title = str(item.get("title", ""))
                if not existing_face:
                    existing_face = str(item.get("face", ""))
            else:
                filtered.append(item)
        filtered.insert(
            0,
            {
                "room_id": rid,
                "uname": existing_uname or f"房间 {rid}",
                "title": existing_title,
                "face": existing_face,
                "last_ts": int(time.time()),
            },
        )
        self.recent_rooms = filtered[:12]


def _load_dc(dc_cls, data: dict):
    if not isinstance(data, dict):
        return dc_cls()
    valid = {f.name for f in dc_cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid}
    return dc_cls(**filtered)
