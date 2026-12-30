"""Live2D Float 主控制台窗口。"""

from __future__ import annotations

import copy
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import PROJECT_ROOT, AppConfig, RoiBox
from ..danmaku import BiliDanmakuClient, DanmakuEvent, send_bilibili_danmaku
from ..matting import MODEL_SPECS, MattingEngine, MattingMetrics, get_available_devices
from ..sources import (
    BilibiliStreamSource,
    FileVideoSource,
    VideoSource,
    WindowCaptureSource,
    list_capturable_windows,
)
from .bili_dialogs import BiliQrLoginDialog
from .danmaku_window import DanmakuOverlayWindow
from .overlay_window import Live2DOverlayWindow
from .pipeline_worker import PipelineWorker
from .roi_selector import RoiSelectorWidget
from .room_widgets import AvatarCache, FollowingBar, RoomSearchPopup
from .widgets import CheckerPreviewWidget, JumpSlider
from .win32_utils import GlobalHotkeyManager, enable_dark_titlebar

SAMPLES_DIR = PROJECT_ROOT / "samples"


class MainWindow(QMainWindow):
    """Live2D Float 主控制台窗口。"""

    danmaku_received = Signal(object)
    danmaku_send_result = Signal(bool, str)
    local_bg_build_progress = Signal(str)
    local_bg_build_done = Signal(bool, str, str)  # ok, saved_path, message

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.cfg = config
        self._devices = get_available_devices()
        from ..config import CONFIG_PATH

        if not CONFIG_PATH.exists():
            if any(d == "CUDA" for d, _ in self._devices):
                self.cfg.matting.model_id = "matanyone2_cuda"
                self.cfg.matting.device = "CUDA"
                self.cfg.matting.target_fps = 60
                self.cfg.matting.enable_lookahead = True
                self.cfg.matting.lookahead_delay_ms = 350
                self.cfg.matting.despill_strength = 0.25
                self.cfg.audio_sync_delay_ms = 350
            elif any(d == "DIRECTML" for d, _ in self._devices):
                self.cfg.matting.model_id = "isnet_anime"
                self.cfg.matting.device = "DIRECTML"
                self.cfg.matting.target_fps = 30
                self.cfg.matting.enable_lookahead = False
                self.cfg.audio_sync_delay_ms = 80
        self._source: VideoSource | None = None
        self._danmaku_client: BiliDanmakuClient | None = None
        self._last_infer_ms: float = 45.0
        self._connected_real_room_id: int | None = None
        self._active_source_sig: tuple | None = None
        self._bg_building = False

        self.local_bg_build_progress.connect(self._on_engine_status)
        self.local_bg_build_done.connect(self._on_local_bg_build_done)

        self.setWindowTitle("Live2D Float")
        self.resize(1180, 740)
        self.setMinimumSize(980, 640)
        enable_dark_titlebar(int(self.winId()))

        self.engine = MattingEngine(copy.deepcopy(self.cfg.matting))
        if self.cfg.matting.custom_bg_path and Path(self.cfg.matting.custom_bg_path).exists():
            try:
                self.engine.load_custom_background_image(self.cfg.matting.custom_bg_path, None, self.cfg.current_roi)
            except Exception:
                pass

        self.worker = PipelineWorker(self.engine, self.cfg.current_roi, self.cfg.matting)
        self.worker.preview_frame_ready.connect(self._on_preview_frame)
        self.worker.cutout_ready.connect(self._on_cutout_ready)
        self.worker.cutout_cleared.connect(self._on_cutout_cleared)
        self.worker.engine_status.connect(self._on_engine_status)
        self.worker.auto_roi_updated.connect(self._on_auto_roi_updated)

        self.overlay_win = Live2DOverlayWindow(self.cfg.overlay)
        self.overlay_win.lock_requested.connect(self._set_all_click_through)
        self.overlay_win.show_console_requested.connect(self._restore_console)
        self.overlay_win.close_requested.connect(self._on_overlay_closed_by_user)
        self.overlay_win.geometry_changed.connect(self._on_overlay_geometry_changed)

        self._cuda_size_timer = QTimer(self)
        self._cuda_size_timer.setSingleShot(True)
        self._cuda_size_timer.setInterval(600)
        self._cuda_size_timer.timeout.connect(self._apply_effective_cuda_max_size)

        self.danmaku_win = DanmakuOverlayWindow(self.cfg.danmaku)
        self.danmaku_win.send_danmaku_requested.connect(self._on_send_danmaku_requested)
        self.danmaku_win.close_requested.connect(self._on_danmaku_closed_by_user)
        self.danmaku_win.lock_requested.connect(self._set_all_click_through)
        self.danmaku_received.connect(self._on_danmaku_event)
        self.danmaku_send_result.connect(self.danmaku_win.set_send_feedback)

        self._avatars = AvatarCache(self)

        self._build_ui()
        self._sync_ui_from_config()
        self.following_bar.set_cookie(self.cfg.bili_cookie, trigger_refresh=True)
        self._setup_tray()
        self._setup_hotkey()

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(500)
        self._status_timer.timeout.connect(self._poll_source_status)
        self._status_timer.start()

        # 独立原画 OpenGL VSync 预览驱动器（纯媒体 PTS 时钟，彻底解耦 AI 抠图波动）
        self._preview_timer = QTimer(self)
        self._preview_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._preview_timer.setInterval(4)
        self._preview_timer.timeout.connect(self._poll_independent_preview)

        if self.cfg.overlay.visible:
            self.overlay_win.show()
        if self.cfg.danmaku.enabled:
            self.danmaku_win.show()
        self.worker.start()

    # -------------------- UI 构建 --------------------

    @staticmethod
    def _make_card(title: str = "") -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("SectionCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(9)
        if title:
            lbl = QLabel(title)
            lbl.setObjectName("SectionTitle")
            lay.addWidget(lbl)
        return card, lay

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 14)
        root.setSpacing(12)

        # 1. 顶部精简连接栏
        top_bar = QFrame()
        top_bar.setObjectName("CardFrame")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 9, 12, 9)
        top_layout.setSpacing(8)

        self.cmb_source_type = QComboBox()
        self.cmb_source_type.setFixedWidth(116)
        self.cmb_source_type.addItem("B站直播间", "bilibili")
        self.cmb_source_type.addItem("窗口捕获", "window")
        self.cmb_source_type.addItem("本地视频", "file")
        self.cmb_source_type.currentIndexChanged.connect(self._on_source_type_changed)
        top_layout.addWidget(self.cmb_source_type)

        self.source_stack = QStackedWidget()
        self.source_stack.setMaximumHeight(36)

        p_bili = QWidget()
        l_bili = QHBoxLayout(p_bili)
        l_bili.setContentsMargins(0, 0, 0, 0)
        l_bili.setSpacing(6)
        self.edit_room_id = QLineEdit()
        self.edit_room_id.setPlaceholderText("输入 B 站房间号直连，或输入主播名实时搜索")
        self.edit_room_id.setClearButtonEnabled(True)
        self.edit_room_id.returnPressed.connect(self._on_room_input_enter)
        self.edit_room_id.textChanged.connect(self._on_room_text_changed)
        self.edit_room_id.installEventFilter(self)
        l_bili.addWidget(self.edit_room_id, 2)

        self.cmb_qn = QComboBox()
        self.cmb_qn.setFixedWidth(82)
        self.cmb_qn.addItem("原画", 10000)
        self.cmb_qn.addItem("蓝光", 400)
        self.cmb_qn.addItem("超清", 250)
        self.cmb_qn.addItem("高清", 150)
        self.cmb_qn.currentIndexChanged.connect(self._update_connect_button_state)
        l_bili.addWidget(self.cmb_qn)
        self.source_stack.addWidget(p_bili)

        p_win = QWidget()
        l_win = QHBoxLayout(p_win)
        l_win.setContentsMargins(0, 0, 0, 0)
        l_win.setSpacing(6)
        self.cmb_windows = QComboBox()
        self.cmb_windows.currentIndexChanged.connect(self._update_connect_button_state)
        l_win.addWidget(self.cmb_windows, 3)
        btn_refresh_win = QPushButton("刷新窗口")
        btn_refresh_win.clicked.connect(self._refresh_window_list)
        l_win.addWidget(btn_refresh_win)
        self.source_stack.addWidget(p_win)

        p_file = QWidget()
        l_file = QHBoxLayout(p_file)
        l_file.setContentsMargins(0, 0, 0, 0)
        l_file.setSpacing(6)
        self.edit_video_file = QLineEdit()
        self.edit_video_file.setPlaceholderText("选择本地 MP4 / FLV / MKV 主播录屏文件")
        self.edit_video_file.textChanged.connect(self._update_connect_button_state)
        l_file.addWidget(self.edit_video_file, 3)
        btn_browse = QPushButton("浏览...")
        btn_browse.clicked.connect(self._browse_video_file)
        l_file.addWidget(btn_browse)
        self.source_stack.addWidget(p_file)

        top_layout.addWidget(self.source_stack, 1)

        sep = QFrame()
        sep.setFixedSize(1, 22)
        sep.setStyleSheet("background-color: #243044;")
        top_layout.addWidget(sep)

        self.btn_connect = QPushButton("连接")
        self.btn_connect.setObjectName("PrimaryBtn")
        self.btn_connect.setMinimumWidth(82)
        self.btn_connect.clicked.connect(self._start_current_source)
        top_layout.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("断开")
        self.btn_disconnect.setObjectName("DangerBtn")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._stop_current_source)
        top_layout.addWidget(self.btn_disconnect)

        self.btn_lock_all = QPushButton("穿透锁")
        self.btn_lock_all.setObjectName("ToggleChip")
        self.btn_lock_all.setCheckable(True)
        self.btn_lock_all.setToolTip("锁定桌宠与弹幕鼠标穿透，全局快捷键 Ctrl+Shift+L 随时切换")
        self.btn_lock_all.clicked.connect(lambda checked: self._set_all_click_through(checked))
        top_layout.addWidget(self.btn_lock_all)

        root.addWidget(top_bar)

        # 2. 中部主内容区
        body = QHBoxLayout()
        body.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)

        # 账号关注的主播快捷栏（圆形头像 + 昵称 + 开播状态，单击直连）
        self.following_bar = FollowingBar(self._avatars)
        self.following_bar.room_selected.connect(self._connect_room_id)
        self.following_bar.login_requested.connect(self._open_qr_login_dialog)
        left_col.addWidget(self.following_bar)

        canvas_wrap = QFrame()
        canvas_wrap.setObjectName("CanvasCard")
        cw_lay = QVBoxLayout(canvas_wrap)
        cw_lay.setContentsMargins(6, 6, 6, 6)
        self.roi_selector = RoiSelectorWidget(self.cfg.current_roi)
        self.roi_selector.roi_changed.connect(self._on_roi_changed)
        self.roi_selector.anchor_changed.connect(self._on_anchor_changed)
        self.roi_selector.chroma_picked.connect(self._on_chroma_picked)
        cw_lay.addWidget(self.roi_selector, 1)
        left_col.addWidget(canvas_wrap, 1)

        # 底部监控与快捷控制条
        bottom_preview = QFrame()
        bottom_preview.setObjectName("CardFrame")
        bp_layout = QHBoxLayout(bottom_preview)
        bp_layout.setContentsMargins(12, 10, 12, 10)
        bp_layout.setSpacing(14)

        self.checker_preview = CheckerPreviewWidget()
        bp_layout.addWidget(self.checker_preview)

        info_col = QVBoxLayout()
        info_col.setSpacing(8)

        # 顶行：精致状态徽章
        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        self.lbl_perf = QLabel("-- FPS · -- ms")
        self.lbl_perf.setObjectName("PillAccent")
        self.lbl_dev_badge = QLabel("待机")
        self.lbl_dev_badge.setObjectName("PillBadge")
        badge_row.addWidget(self.lbl_perf)
        badge_row.addWidget(self.lbl_dev_badge)
        badge_row.addStretch(1)
        info_col.addLayout(badge_row)

        self.lbl_source_status = QLabel("未连接直播源")
        self.lbl_source_status.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        self.lbl_source_status.setWordWrap(True)
        self.lbl_engine_status = QLabel("引擎就绪，等待连接画面")
        self.lbl_engine_status.setObjectName("MutedText")
        self.lbl_engine_status.setWordWrap(True)
        info_col.addWidget(self.lbl_source_status)
        info_col.addWidget(self.lbl_engine_status)
        info_col.addStretch(1)

        # 底行：高频开关胶囊
        quick_row = QHBoxLayout()
        quick_row.setSpacing(6)

        self.btn_quick_overlay = QPushButton("桌宠")
        self.btn_quick_overlay.setObjectName("ToggleChip")
        self.btn_quick_overlay.setCheckable(True)
        self.btn_quick_overlay.setToolTip("显示 / 隐藏 Live2D 透明桌宠窗")
        self.btn_quick_overlay.toggled.connect(self._on_quick_overlay_toggled)
        quick_row.addWidget(self.btn_quick_overlay)

        self.btn_quick_danmaku = QPushButton("弹幕")
        self.btn_quick_danmaku.setObjectName("ToggleChip")
        self.btn_quick_danmaku.setCheckable(True)
        self.btn_quick_danmaku.setToolTip("显示 / 隐藏透明弹幕悬浮窗")
        self.btn_quick_danmaku.toggled.connect(self._on_quick_danmaku_toggled)
        quick_row.addWidget(self.btn_quick_danmaku)

        self.btn_quick_audio = QPushButton("声音")
        self.btn_quick_audio.setObjectName("ToggleChip")
        self.btn_quick_audio.setCheckable(True)
        self.btn_quick_audio.setToolTip("开启 / 静音直播间声音（自动音画对齐）")
        self.btn_quick_audio.toggled.connect(self._on_quick_audio_toggled)
        quick_row.addWidget(self.btn_quick_audio)

        self.sld_vol = JumpSlider(Qt.Orientation.Horizontal, step=2)
        self.sld_vol.setRange(0, 120)
        self.sld_vol.setValue(80)
        self.sld_vol.setFixedWidth(92)
        self.sld_vol.setToolTip("调节直播间音量大小")
        self.sld_vol.valueChanged.connect(self._on_volume_slider_changed)
        quick_row.addWidget(self.sld_vol)

        self.lbl_vol = QLabel("80%")
        self.lbl_vol.setObjectName("MutedText")
        self.lbl_vol.setFixedWidth(34)
        self.lbl_vol.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        quick_row.addWidget(self.lbl_vol)

        self.chk_auto_track = QPushButton("自动追踪")
        self.chk_auto_track.setObjectName("ToggleChip")
        self.chk_auto_track.setCheckable(True)
        self.chk_auto_track.setToolTip("自动追踪主播位置，关立绘自动暂停；手动拉框可随时接管")
        self.chk_auto_track.toggled.connect(self._on_auto_track_toggled)
        quick_row.addWidget(self.chk_auto_track)

        quick_row.addStretch(1)
        btn_tray = QPushButton("托盘")
        btn_tray.setToolTip("最小化主控制台到系统托盘后台挂机")
        btn_tray.clicked.connect(self._hide_to_tray)
        quick_row.addWidget(btn_tray)
        info_col.addLayout(quick_row)

        bp_layout.addLayout(info_col, 1)
        left_col.addWidget(bottom_preview)

        body.addLayout(left_col, 3)

        # 3. 右侧精致现代分栏
        right_panel = QFrame()
        right_panel.setObjectName("CardFrame")
        right_panel.setFixedWidth(392)
        rp_lay = QVBoxLayout(right_panel)
        rp_lay.setContentsMargins(10, 8, 10, 10)
        rp_lay.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_matting(), "抠图设置")
        self.tabs.addTab(self._build_tab_overlay_audio(), "桌宠设置")
        self.tabs.addTab(self._build_tab_danmaku_account(), "弹幕与账号")
        rp_lay.addWidget(self.tabs, 1)

        body.addWidget(right_panel)
        root.addLayout(body, 1)

        # 内联实时搜索 / 最近看过下拉浮层（锚定在顶部房间号输入框下方）
        self.search_popup = RoomSearchPopup(self, self.edit_room_id, self._avatars)
        self.search_popup.room_chosen.connect(self._on_search_room_chosen)
        self.search_popup.clear_recent_requested.connect(self._clear_recent_rooms)

        self._refresh_window_list()

    def _build_tab_matting(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 4, 6, 4)
        layout.setSpacing(10)

        # 1) 横向紧凑模式预设
        preset_card, p_lay = self._make_card("场景模式")
        p_row = QHBoxLayout()
        p_row.setSpacing(6)
        has_cuda = any(d == "CUDA" for d, _ in self._devices)
        self.btn_p_cuda = QPushButton("独显满血")
        self.btn_p_cuda.setToolTip("RTX 独显全速模式：单图 CUDAGraph 60+ FPS + 防漂移校准，无需空背景")
        self.btn_p_cuda.clicked.connect(self._preset_cuda_matanyone2)
        self.btn_p_cuda.setVisible(has_cuda)
        self.btn_p_hybrid = QPushButton("固定背景")
        self.btn_p_hybrid.setToolTip("适合核显或固定背景房间，需先采集空背景图")
        self.btn_p_hybrid.clicked.connect(self._preset_hybrid_bg)
        self.btn_p_dual = QPushButton("核显盲抠")
        self.btn_p_dual.setToolTip("核显免空背景动态抠图方案")
        self.btn_p_dual.clicked.connect(self._preset_dual_lookahead)
        self._preset_buttons = (self.btn_p_cuda, self.btn_p_hybrid, self.btn_p_dual)
        for b in self._preset_buttons:
            p_row.addWidget(b, 1)
        p_lay.addLayout(p_row)
        layout.addWidget(preset_card)

        # 2) 核心推理与缓冲
        eng_card, eng_lay = self._make_card("推理与稳帧")
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.cmb_model = QComboBox()
        self.cmb_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_model.setMinimumContentsLength(10)
        for mid, spec in MODEL_SPECS.items():
            self.cmb_model.addItem(spec.display_name, mid)
        self.cmb_model.currentIndexChanged.connect(self._on_matting_param_changed)
        form.addRow("抠图模型", self.cmb_model)

        self.cmb_device = QComboBox()
        self.cmb_device.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_device.setMinimumContentsLength(10)
        for dev_id, full_name in self._devices:
            tag = " (零GPU)" if dev_id == "NPU" else ""
            short_name = full_name[:20] + ("…" if len(full_name) > 20 else "")
            self.cmb_device.addItem(f"{dev_id} · {short_name}{tag}", dev_id)
        self.cmb_device.currentIndexChanged.connect(self._on_matting_param_changed)
        form.addRow("硬件加速", self.cmb_device)

        self.lbl_cuda_size = QLabel("推理精度")
        self.cmb_cuda_size = QComboBox()
        self.cmb_cuda_size.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_cuda_size.setMinimumContentsLength(10)
        self.cmb_cuda_size.addItem("自动", 0)
        self.cmb_cuda_size.addItem("极速 384p", 384)
        self.cmb_cuda_size.addItem("均衡 512p", 512)
        self.cmb_cuda_size.addItem("超清 720p", 720)
        self.cmb_cuda_size.currentIndexChanged.connect(self._on_matting_param_changed)
        form.addRow(self.lbl_cuda_size, self.cmb_cuda_size)

        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(8, 60)
        self.spin_fps.setSuffix(" FPS")
        self.spin_fps.valueChanged.connect(self._on_matting_param_changed)
        form.addRow("目标帧率", self.spin_fps)
        eng_lay.addLayout(form)

        self.chk_lookahead = QCheckBox("开启延迟缓冲")
        self.chk_lookahead.setToolTip("平滑帧间隔并周期校准防漂移，自动同步音频延迟")
        self.chk_lookahead.toggled.connect(self._on_lookahead_toggled)
        eng_lay.addWidget(self.chk_lookahead)

        row_la = QHBoxLayout()
        row_la.setSpacing(8)
        lbl_buf = QLabel("缓冲时长")
        lbl_buf.setObjectName("MutedText")
        self.sld_la_ms = JumpSlider(Qt.Orientation.Horizontal, step=50)
        self.sld_la_ms.setRange(150, 2000)
        self.sld_la_ms.setSingleStep(50)
        self.sld_la_ms.setPageStep(100)
        self.lbl_la_ms = QLabel("350ms")
        self.lbl_la_ms.setFixedWidth(48)
        self.lbl_la_ms.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.sld_la_ms.valueChanged.connect(self._on_lookahead_delay_preview)
        self.sld_la_ms.sliderReleased.connect(self._commit_lookahead_delay)
        self.cmb_la_win = QComboBox()
        self.cmb_la_win.addItem("3帧双向", 3)
        self.cmb_la_win.addItem("5帧双向", 5)
        self.cmb_la_win.currentIndexChanged.connect(self._on_matting_param_changed)
        row_la.addWidget(lbl_buf)
        row_la.addWidget(self.sld_la_ms, 1)
        row_la.addWidget(self.lbl_la_ms)
        row_la.addWidget(self.cmb_la_win)
        eng_lay.addLayout(row_la)
        layout.addWidget(eng_card)

        # 3) 边缘画质与房间预设
        edge_card, edge_lay = self._make_card("边缘与画质")
        self.chk_expand_ctx = QCheckBox("大上下文视野推理（防角落误抠）")
        self.chk_expand_ctx.setToolTip("推理时自动向外扩展背景视野再裁回 ROI，消除紧裁引发的角落灰雾")
        self.chk_expand_ctx.toggled.connect(self._on_matting_param_changed)
        edge_lay.addWidget(self.chk_expand_ctx)

        self.sld_despill, r2 = self._make_slider(0, 100, 25, "去色污染", suffix="%")
        self.sld_despill.valueChanged.connect(self._on_matting_param_changed)
        edge_lay.addLayout(r2)

        self.lbl_cuda_refine_tip = QLabel("独显模式已内置抗闪烁与双向漂移校准，无需手动调阈值。")
        self.lbl_cuda_refine_tip.setObjectName("MutedText")
        self.lbl_cuda_refine_tip.setWordWrap(True)
        edge_lay.addWidget(self.lbl_cuda_refine_tip)

        btn_save_preset = QPushButton("保存当前房间专属预设")
        btn_save_preset.setToolTip("记住当前房间的框选区域、模型与桌宠位置，下次进入自动恢复")
        btn_save_preset.clicked.connect(self._save_current_room_preset)
        edge_lay.addWidget(btn_save_preset)
        layout.addWidget(edge_card)

        # 4) 固定背景工具（仅固定背景/纯色模式显示）
        self.bg_box, bg_lay = self._make_card("固定背景 / 采空背景")
        self.btn_auto_bg = QPushButton("一键本地自动采空背景")
        self.btn_auto_bg.setObjectName("PrimaryBtn")
        self.btn_auto_bg.setToolTip("利用最近画面离线重建纯净空背景与抗噪容差图，无需联网")
        self.btn_auto_bg.clicked.connect(self._build_local_static_bg)
        bg_lay.addWidget(self.btn_auto_bg)

        row_ai_bg = QHBoxLayout()
        btn_export = QPushButton("导出当前帧")
        btn_export.clicked.connect(self._export_current_frame)
        btn_import = QPushButton("导入空背景图")
        btn_import.clicked.connect(self._import_custom_bg)
        row_ai_bg.addWidget(btn_export)
        row_ai_bg.addWidget(btn_import)
        bg_lay.addLayout(row_ai_bg)

        row_bg2 = QHBoxLayout()
        btn_cap_bg = QPushButton("截空背景")
        btn_cap_bg.clicked.connect(self._capture_static_bg)
        btn_pick = QPushButton("吸色")
        btn_pick.clicked.connect(lambda: self.roi_selector.set_pick_chroma_mode(True))
        btn_clr_bg = QPushButton("清空")
        btn_clr_bg.clicked.connect(self._clear_static_bg)
        self.spin_hybrid_int = QSpinBox()
        self.spin_hybrid_int.setRange(1, 12)
        self.spin_hybrid_int.setPrefix("每")
        self.spin_hybrid_int.setSuffix("帧")
        self.spin_hybrid_int.valueChanged.connect(self._on_matting_param_changed)
        row_bg2.addWidget(btn_cap_bg)
        row_bg2.addWidget(btn_pick)
        row_bg2.addWidget(btn_clr_bg)
        row_bg2.addWidget(self.spin_hybrid_int)
        bg_lay.addLayout(row_bg2)

        row_npu_lag = QHBoxLayout()
        self.chk_npu_zero_lag = QCheckBox("零滞后对齐")
        self.chk_npu_zero_lag.toggled.connect(self._on_matting_param_changed)
        self.spin_npu_delay = QSpinBox()
        self.spin_npu_delay.setRange(60, 300)
        self.spin_npu_delay.setSingleStep(10)
        self.spin_npu_delay.setSuffix(" ms")
        self.spin_npu_delay.valueChanged.connect(self._on_matting_param_changed)
        row_npu_lag.addWidget(self.chk_npu_zero_lag)
        row_npu_lag.addWidget(QLabel("缓冲:"))
        row_npu_lag.addWidget(self.spin_npu_delay)
        bg_lay.addLayout(row_npu_lag)

        self.lbl_bg_file = QLabel("当前空背景：未导入")
        self.lbl_bg_file.setObjectName("MutedText")
        self.lbl_bg_file.setWordWrap(True)
        bg_lay.addWidget(self.lbl_bg_file)

        self.sld_chroma_tol, lbl_ct = self._make_slider(10, 100, 24, "差分灵敏度")
        self.sld_chroma_tol.valueChanged.connect(self._on_matting_param_changed)
        bg_lay.addLayout(lbl_ct)
        layout.addWidget(self.bg_box)

        # 5) 核显 / 固定背景专属后处理（独显模式自动隐藏）
        self.ov_refine_box, ov_v = self._make_card("核显 / 固定背景后处理")
        self.chk_hysteresis = QCheckBox("磁滞双阈值去游离灰雾")
        self.chk_hysteresis.toggled.connect(self._on_matting_param_changed)
        ov_v.addWidget(self.chk_hysteresis)

        self.chk_motion_adapt = QCheckBox("静止自适应节能（单帧模式）")
        self.chk_motion_adapt.toggled.connect(self._on_matting_param_changed)
        ov_v.addWidget(self.chk_motion_adapt)

        self.chk_anchor = QCheckBox("锚点连通域锁定（右键设点）")
        self.chk_anchor.toggled.connect(self._on_matting_param_changed)
        ov_v.addWidget(self.chk_anchor)

        self.chk_guided = QCheckBox("引导滤波发丝锐化")
        self.chk_guided.toggled.connect(self._on_matting_param_changed)
        ov_v.addWidget(self.chk_guided)

        self.sld_temporal, r1 = self._make_slider(0, 90, 45, "时序抗闪烁", suffix="%")
        self.sld_temporal.valueChanged.connect(self._on_matting_param_changed)
        ov_v.addLayout(r1)

        self.sld_alpha_lo, r4 = self._make_slider(0, 45, 22, "背景去噪低阈", suffix="%")
        self.sld_alpha_lo.valueChanged.connect(self._on_matting_param_changed)
        ov_v.addLayout(r4)

        self.sld_alpha_hi, r5 = self._make_slider(60, 100, 92, "主体压实高阈", suffix="%")
        self.sld_alpha_hi.valueChanged.connect(self._on_matting_param_changed)
        ov_v.addLayout(r5)
        layout.addWidget(self.ov_refine_box)

        layout.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _build_tab_overlay_audio(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 4, 6, 4)
        layout.setSpacing(10)

        ov_card, ov_l = self._make_card("Live2D 透明桌宠窗")
        r_ov = QHBoxLayout()
        self.chk_overlay_vis = QCheckBox("显示桌宠")
        self.chk_overlay_vis.toggled.connect(self._on_overlay_param_changed)
        self.chk_mirror = QCheckBox("水平镜像")
        self.chk_mirror.toggled.connect(self._on_overlay_param_changed)
        r_ov.addWidget(self.chk_overlay_vis)
        r_ov.addWidget(self.chk_mirror)
        r_ov.addStretch(1)
        ov_l.addLayout(r_ov)

        self.sld_opacity, r_op = self._make_slider(20, 100, 100, "不透明度", suffix="%")
        self.sld_opacity.valueChanged.connect(self._on_overlay_param_changed)
        ov_l.addLayout(r_op)

        btn_center = QPushButton("重置桌宠到屏幕右下角")
        btn_center.clicked.connect(self._reset_overlay_position)
        ov_l.addWidget(btn_center)
        layout.addWidget(ov_card)

        tip_card, tip_l = self._make_card("操作与快捷键")
        tips = QLabel(
            "Ctrl + Shift + L   全局切换鼠标穿透锁定\n"
            "鼠标滚轮（桌宠上）   自由缩放桌宠尺寸\n"
            "左键拖动（预览图）   手动框选 Live2D 区域\n"
            "右键桌宠窗口         打开快捷操作菜单"
        )
        tips.setObjectName("MutedText")
        tips.setStyleSheet("color: #94A3B8; font-size: 12px; line-height: 1.6;")
        tip_l.addWidget(tips)
        layout.addWidget(tip_card)

        layout.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _build_tab_danmaku_account(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 4, 6, 4)
        layout.setSpacing(10)

        # 1) B 站账号卡片置顶
        acc_card, acc_l = self._make_card("B 站账号与原画权限")
        acc_top = QHBoxLayout()
        self.lbl_login_badge = QLabel("未登录")
        self.lbl_login_badge.setObjectName("PillWarn")
        btn_qr_login = QPushButton("手机 B 站扫码登录")
        btn_qr_login.setObjectName("PrimaryBtn")
        btn_qr_login.setToolTip("扫码自动获取 Cookie，解锁原画画质与发送弹幕")
        btn_qr_login.clicked.connect(self._open_qr_login_dialog)
        acc_top.addWidget(self.lbl_login_badge)
        acc_top.addStretch(1)
        acc_top.addWidget(btn_qr_login)
        acc_l.addLayout(acc_top)

        self.edit_cookie = QLineEdit()
        self.edit_cookie.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_cookie.setPlaceholderText("扫码后自动填充，或手动粘贴 Cookie")
        self.edit_cookie.editingFinished.connect(self._on_cookie_edited)
        acc_l.addWidget(self.edit_cookie)
        layout.addWidget(acc_card)

        # 2) 透明弹幕悬浮窗设置
        dm_card, dm_l = self._make_card("透明弹幕悬浮窗")
        row_theme = QHBoxLayout()
        row_theme.setSpacing(8)
        self.chk_danmaku = QCheckBox("显示弹幕")
        self.chk_danmaku.toggled.connect(self._on_danmaku_param_changed)
        self.cmb_dm_theme = QComboBox()
        self.cmb_dm_theme.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_dm_theme.setMinimumContentsLength(10)
        self.cmb_dm_theme.addItem("纯净透明描边（少遮挡）", "laplace_transparent")
        self.cmb_dm_theme.addItem("贴字轻胶囊（半透明底）", "classic_bubble")
        self.cmb_dm_theme.addItem("暗色玻璃卡片", "laplace_dark")
        self.cmb_dm_theme.currentIndexChanged.connect(self._on_danmaku_param_changed)
        row_theme.addWidget(self.chk_danmaku)
        row_theme.addWidget(self.cmb_dm_theme, 1)
        dm_l.addLayout(row_theme)

        self.sld_dm_font, r_df = self._make_slider(11, 26, 14, "字号", suffix="px")
        self.sld_dm_font.valueChanged.connect(self._on_danmaku_param_changed)
        dm_l.addLayout(r_df)

        self.sld_dm_spacing, r_ds = self._make_slider(2, 14, 6, "消息间距", suffix="px")
        self.sld_dm_spacing.valueChanged.connect(self._on_danmaku_param_changed)
        dm_l.addLayout(r_ds)

        self.sld_dm_radius, r_dr = self._make_slider(0, 16, 10, "卡片圆角", suffix="px")
        self.sld_dm_radius.valueChanged.connect(self._on_danmaku_param_changed)
        dm_l.addLayout(r_dr)

        self.sld_dm_bg, r_db = self._make_slider(0, 200, 90, "底色透明")
        self.sld_dm_bg.valueChanged.connect(self._on_danmaku_param_changed)
        dm_l.addLayout(r_db)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.chk_dm_medal = QCheckBox("粉丝牌")
        self.chk_dm_medal.toggled.connect(self._on_danmaku_param_changed)
        self.chk_dm_time = QCheckBox("时间戳")
        self.chk_dm_time.toggled.connect(self._on_danmaku_param_changed)
        self.chk_dm_gift = QCheckBox("礼物提示")
        self.chk_dm_gift.toggled.connect(self._on_danmaku_param_changed)
        self.chk_dm_shadow = QCheckBox("文字阴影")
        self.chk_dm_shadow.toggled.connect(self._on_danmaku_param_changed)
        self.chk_dm_system = QCheckBox("系统通知")
        self.chk_dm_system.toggled.connect(self._on_danmaku_param_changed)
        self.chk_dm_input = QCheckBox("发弹幕框")
        self.chk_dm_input.toggled.connect(self._on_danmaku_param_changed)
        grid.addWidget(self.chk_dm_medal, 0, 0)
        grid.addWidget(self.chk_dm_time, 0, 1)
        grid.addWidget(self.chk_dm_gift, 0, 2)
        grid.addWidget(self.chk_dm_shadow, 1, 0)
        grid.addWidget(self.chk_dm_system, 1, 1)
        grid.addWidget(self.chk_dm_input, 1, 2)
        dm_l.addLayout(grid)

        layout.addWidget(dm_card)
        layout.addStretch(1)
        scroll.setWidget(w)
        return scroll

    def _make_slider(
        self, lo: int, hi: int, val: int, label_text: str, suffix: str = ""
    ) -> tuple[QSlider, QHBoxLayout]:
        row = QHBoxLayout()
        row.setSpacing(8)
        lbl = QLabel(label_text)
        lbl.setFixedWidth(74)
        lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        val_lbl = QLabel(f"{val}{suffix}")
        val_lbl.setFixedWidth(42)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        val_lbl.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        sld = JumpSlider(Qt.Orientation.Horizontal, step=1)
        sld.setRange(lo, hi)
        sld.setValue(val)
        sld.valueChanged.connect(lambda v: val_lbl.setText(f"{v}{suffix}"))
        row.addWidget(lbl)
        row.addWidget(sld, 1)
        row.addWidget(val_lbl)
        return sld, row

    # -------------------- 托盘与全局热键 --------------------

    def _setup_tray(self) -> None:
        self.tray = QSystemTrayIcon(self)
        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_DesktopIcon)
        self.tray.setIcon(icon)
        self.tray.setToolTip("Live2D Float — 双击打开控制台")
        menu = QMenu()
        a_show = QAction("打开主控制台", self)
        a_show.triggered.connect(self._restore_console)
        a_lock = QAction("切换锁定鼠标穿透 (Ctrl+Shift+L)", self)
        a_lock.triggered.connect(lambda: self._set_all_click_through(not self.cfg.overlay.click_through))
        a_quit = QAction("退出程序", self)
        a_quit.triggered.connect(self._quit_all)
        menu.addAction(a_show)
        menu.addAction(a_lock)
        menu.addSeparator()
        menu.addAction(a_quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self._restore_console() if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None
        )
        self.tray.show()

    def _setup_hotkey(self) -> None:
        from PySide6.QtWidgets import QApplication

        self.hotkey_mgr = GlobalHotkeyManager(self)
        self.hotkey_mgr.lock_toggle_triggered.connect(
            lambda: self._set_all_click_through(not self.cfg.overlay.click_through)
        )
        app = QApplication.instance()
        if app is not None:
            app.installNativeEventFilter(self.hotkey_mgr)
        self.hotkey_mgr.register_default()

    # -------------------- 配置同步与预设 --------------------

    def _sync_ui_from_config(self) -> None:
        self._block_sync = True
        try:
            idx = self.cmb_source_type.findData(self.cfg.source_type)
            if idx >= 0:
                self.cmb_source_type.setCurrentIndex(idx)
                self.source_stack.setCurrentIndex(idx)

            self.edit_room_id.setText(self.cfg.last_room_id)
            qidx = self.cmb_qn.findData(self.cfg.bili_qn)
            if qidx >= 0:
                self.cmb_qn.setCurrentIndex(qidx)
            self.edit_video_file.setText(self.cfg.last_video_file)
            self.edit_cookie.setText(self.cfg.bili_cookie)

            m = self.cfg.matting
            midx = self.cmb_model.findData(m.model_id)
            if midx >= 0:
                self.cmb_model.setCurrentIndex(midx)
            didx = self.cmb_device.findData(m.device)
            if didx >= 0:
                self.cmb_device.setCurrentIndex(didx)
            self.spin_fps.setValue(m.target_fps)
            cidx = self.cmb_cuda_size.findData(int(m.cuda_max_size))
            if cidx >= 0:
                self.cmb_cuda_size.setCurrentIndex(cidx)

            self.chk_lookahead.setChecked(m.enable_lookahead)
            self.sld_la_ms.setValue(max(150, min(2000, m.lookahead_delay_ms)))
            self.lbl_la_ms.setText(f"{self.sld_la_ms.value()}ms")
            widx = self.cmb_la_win.findData(m.lookahead_window)
            if widx >= 0:
                self.cmb_la_win.setCurrentIndex(widx)

            self.spin_hybrid_int.setValue(max(1, min(12, m.hybrid_isnet_interval)))
            self.chk_npu_zero_lag.setChecked(m.enable_npu_zero_lag)
            self.spin_npu_delay.setValue(max(60, min(300, m.npu_static_delay_ms)))
            self.sld_chroma_tol.setValue(int(m.bg_diff_threshold))
            if m.custom_bg_path:
                self.lbl_bg_file.setText(f"当前空背景：{Path(m.custom_bg_path).name}")
            else:
                self.lbl_bg_file.setText("当前空背景：未导入（可点上方导入 samples 内示例图）")

            self.chk_auto_track.setChecked(m.auto_track_roi)
            self.chk_expand_ctx.setChecked(m.enable_expand_context)
            self.chk_hysteresis.setChecked(m.enable_hysteresis_clean)
            self.chk_motion_adapt.setChecked(m.enable_motion_adaptive)
            self.chk_anchor.setChecked(m.enable_anchor_filter)
            self.chk_guided.setChecked(m.enable_guided_filter)
            self.sld_temporal.setValue(int(round(m.temporal_smooth * 100)))
            self.sld_despill.setValue(int(round(m.despill_strength * 100)))
            self.sld_alpha_lo.setValue(int(round(m.alpha_threshold_low * 100)))
            self.sld_alpha_hi.setValue(int(round(m.alpha_threshold_high * 100)))

            self.roi_selector.set_roi(self.cfg.current_roi)
            self.roi_selector.set_anchor(m.anchor_x, m.anchor_y, m.enable_anchor_filter)

            ov = self.cfg.overlay
            self.chk_overlay_vis.setChecked(ov.visible)
            self.chk_mirror.setChecked(ov.mirror_x)
            self.sld_opacity.setValue(int(round(ov.opacity * 100)))
            self.btn_lock_all.setChecked(ov.click_through)
            self._update_lock_button_text(ov.click_through)

            vol_pct = int(round(self.cfg.audio_volume * 100))
            self.sld_vol.setValue(vol_pct)
            self.lbl_vol.setText(f"{vol_pct}%")
            self.sld_vol.setEnabled(self.cfg.enable_audio)

            dm = self.cfg.danmaku
            self.chk_danmaku.setChecked(dm.enabled)
            tidx = self.cmb_dm_theme.findData(dm.theme)
            if tidx >= 0:
                self.cmb_dm_theme.setCurrentIndex(tidx)
            self.sld_dm_font.setValue(max(11, min(26, dm.font_size)))
            self.sld_dm_spacing.setValue(max(2, min(14, dm.item_spacing)))
            self.sld_dm_radius.setValue(max(0, min(16, dm.border_radius)))
            self.sld_dm_bg.setValue(max(0, min(200, dm.bg_alpha)))
            self.chk_dm_medal.setChecked(dm.show_medal)
            self.chk_dm_time.setChecked(dm.show_timestamp)
            self.chk_dm_gift.setChecked(dm.show_gift)
            self.chk_dm_shadow.setChecked(dm.text_shadow)
            self.chk_dm_system.setChecked(dm.show_system)
            self.chk_dm_input.setChecked(dm.show_input_bar)

            # 同步主界面前置高频快捷开关
            self.btn_quick_danmaku.setChecked(dm.enabled)
            self.btn_quick_overlay.setChecked(ov.visible)
            self.btn_quick_audio.setChecked(self.cfg.enable_audio)
            self.btn_quick_audio.setText("声音" if self.cfg.enable_audio else "静音")
            self._update_login_badge()
            self.following_bar.setVisible(self.cfg.source_type == "bilibili")
        finally:
            self._block_sync = False
        self._update_preset_highlights()
        self._update_mode_specific_panels()
        self._apply_effective_cuda_max_size()

    def _on_overlay_geometry_changed(self, _x: int, _y: int, _w: int, _h: int) -> None:
        if self.cfg.matting.model_id == "matanyone2_cuda" and int(self.cfg.matting.cuda_max_size) == 0:
            self._cuda_size_timer.start()

    def _apply_effective_cuda_max_size(self) -> None:
        """根据手动档位或「桌宠物理尺寸 + 显存容量」动态决定最优 CUDA 推理分辨率。"""
        if self.cfg.matting.model_id != "matanyone2_cuda":
            return
        pref = int(self.cfg.matting.cuda_max_size)
        if pref in (384, 512, 720):
            eff = pref
        else:
            dpr = max(1.0, float(self.overlay_win.devicePixelRatioF()))
            ov_px = max(self.cfg.overlay.width, self.cfg.overlay.height) * dpr
            vram = self.engine.cuda_matanyone2_runner.total_vram_gb
            if vram < 10.0:
                # 中低端 6~8GB 独显（3060/4060/2060/4050）：小窗 384p，大窗封顶 512p，保证流畅不爆显存
                eff = 384 if ov_px <= 460 else 512
            else:
                # >=10GB 高端独显：小/中桌宠窗用 512p 稳满 60 FPS 且 GPU 占用砍半，拉大窗自动升 720p 超清
                eff = 512 if ov_px <= 620 else 720
        self.engine.cuda_matanyone2_runner.set_max_size(eff)

    def _update_mode_specific_panels(self) -> None:
        """根据当前模型自动折叠无关面板，保持界面极简清爽。"""
        mid = self.cfg.matting.model_id
        is_cuda = mid == "matanyone2_cuda"
        is_bg_mode = mid in ("hybrid_bg", "chroma_bg")
        anchor_supported = mid not in ("matanyone2_cuda", "chroma_bg")
        if hasattr(self, "bg_box"):
            self.bg_box.setVisible(is_bg_mode)
        if hasattr(self, "cmb_la_win"):
            self.cmb_la_win.setVisible(not is_cuda)
        if hasattr(self, "lbl_cuda_size"):
            self.lbl_cuda_size.setVisible(is_cuda)
            self.cmb_cuda_size.setVisible(is_cuda)
        if hasattr(self, "ov_refine_box"):
            self.ov_refine_box.setVisible(not is_cuda)
        if hasattr(self, "lbl_cuda_refine_tip"):
            self.lbl_cuda_refine_tip.setVisible(is_cuda)
        if hasattr(self, "roi_selector"):
            self.roi_selector.set_anchor_supported(anchor_supported)

    def _update_preset_highlights(self) -> None:
        """根据当前生效的模型/设备配置，实时同步预设按钮的选中高亮颜色。"""
        if not hasattr(self, "_preset_buttons"):
            return
        m = self.cfg.matting
        active_btn: QPushButton | None = None
        if m.model_id == "matanyone2_cuda":
            active_btn = self.btn_p_cuda
        elif m.model_id == "hybrid_bg":
            active_btn = self.btn_p_hybrid
        elif m.model_id == "isnet_anime":
            active_btn = self.btn_p_dual

        for btn in self._preset_buttons:
            want_name = "PresetBtnActive" if btn is active_btn else "PresetBtn"
            if btn.objectName() != want_name:
                btn.setObjectName(want_name)
                st = btn.style()
                st.unpolish(btn)
                st.polish(btn)
                btn.update()

    def _update_login_badge(self) -> None:
        if not hasattr(self, "lbl_login_badge"):
            return
        ck = (self.cfg.bili_cookie or "").strip()
        logged = "SESSDATA=" in ck or len(ck) > 40
        self.lbl_login_badge.setText("已登录 B 站账号" if logged else "未登录（可扫码解锁原画/发弹幕）")
        want = "PillSuccess" if logged else "PillWarn"
        if self.lbl_login_badge.objectName() != want:
            self.lbl_login_badge.setObjectName(want)
            st = self.lbl_login_badge.style()
            st.unpolish(self.lbl_login_badge)
            st.polish(self.lbl_login_badge)
            self.lbl_login_badge.update()

    def _preset_cuda_matanyone2(self) -> None:
        self.cfg.matting.despill_strength = 0.25
        self.cfg.matting.enable_expand_context = True
        self.cfg.matting.enable_anchor_filter = False
        self._apply_quick_profile("matanyone2_cuda", "CUDA", 60, True, 350)

    def _preset_dual_lookahead(self) -> None:
        dev = "GPU+NPU" if any(d == "GPU+NPU" for d, _ in self._devices) else "GPU"
        self._apply_quick_profile("isnet_anime", dev, 30, True, 900)

    def _preset_hybrid_bg(self) -> None:
        dev = "NPU" if any(d == "NPU" for d, _ in self._devices) else "GPU"
        self.cfg.matting.enable_npu_zero_lag = True
        self.cfg.matting.hybrid_isnet_interval = 2
        self.cfg.matting.npu_static_delay_ms = 110
        # 恢复最佳固定背景灵敏度与去色污染默认值，避免旧脏配置 (如 46.0) 砍光浅肤色差分！
        self.cfg.matting.bg_diff_threshold = 24.0
        self.cfg.matting.despill_strength = 0.25
        self.cfg.matting.alpha_threshold_low = 0.16
        self.cfg.matting.enable_anchor_filter = True
        self._apply_quick_profile("hybrid_bg", dev, 60, False, 110)
        if not self.engine.has_static_background:
            if len(self.worker.get_recent_full_frames()) >= 4:
                self._build_local_static_bg()
            else:
                self.lbl_engine_status.setText(
                    "已切至 NPU 固定背景模式：连接画面 3 秒后点「一键本地自动采空背景」或导入空背景图"
                )

    def _apply_quick_profile(
        self,
        model_id: str,
        device: str,
        fps: int,
        enable_lookahead: bool,
        audio_delay_ms: int,
    ) -> None:
        self.cfg.matting.model_id = model_id
        self.cfg.matting.device = device
        self.cfg.matting.target_fps = fps
        self.cfg.matting.enable_lookahead = enable_lookahead
        if enable_lookahead:
            self.cfg.matting.lookahead_delay_ms = audio_delay_ms
        self.cfg.audio_sync_delay_ms = audio_delay_ms
        self._sync_ui_from_config()
        self._on_matting_param_changed()
        self._on_audio_param_changed()

    def _on_lookahead_toggled(self, checked: bool) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.cfg.matting.enable_lookahead = checked
        self._on_matting_param_changed()
        self._sync_audio_options()

    def _on_lookahead_delay_preview(self, val: int) -> None:
        self.lbl_la_ms.setText(f"{val}ms")
        if getattr(self, "_block_sync", False):
            return
        # 拖动中仅实时更新数值，松手后再提交给管线与音频，杜绝拖动卡顿与回弹
        if not self.sld_la_ms.isSliderDown():
            self._commit_lookahead_delay()

    def _commit_lookahead_delay(self) -> None:
        if getattr(self, "_block_sync", False):
            return
        val = int(self.sld_la_ms.value())
        self.cfg.matting.lookahead_delay_ms = val
        self._on_matting_param_changed()
        self._sync_audio_options()

    # -------------------- 本地离线自动采空背景 / 云端导出导入 --------------------

    def _build_local_static_bg(self) -> None:
        if self._bg_building:
            return
        if self._source is None or not self._source.is_running:
            QMessageBox.information(self, "提示", "请先连接直播间或打开本地视频，再一键采集空背景。")
            return
        self._bg_building = True
        self.btn_auto_bg.setEnabled(False)
        self.btn_auto_bg.setText("正在采样并由 NPU+LaMa 重建空背景...")
        roi_snap = copy.deepcopy(self.cfg.current_roi)
        rid = self.edit_room_id.text().strip() or "local"
        save_path = SAMPLES_DIR / f"{rid}_npu_bg_{int(time.time())}.png"

        def _job() -> None:
            try:
                frames = self.worker.get_recent_full_frames()
                # 若刚连上画面帧数不足，静默再采集约 2.5 秒覆盖自然动作
                t_wait = time.perf_counter()
                while len(frames) < 12 and (time.perf_counter() - t_wait) < 3.0:
                    self.local_bg_build_progress.emit(f"正在采集多帧动作画面 ({len(frames)}/12)...")
                    time.sleep(0.22)
                    frames = self.worker.get_recent_full_frames()
                if not frames:
                    last = self.worker.get_latest_full_frame()
                    if last is not None:
                        frames = [last]
                if not frames:
                    self.local_bg_build_done.emit(False, "", "未收到视频帧，请稍后再试")
                    return
                res = self.engine.build_and_apply_local_static_bg(
                    frames_bgr=frames,
                    roi=roi_snap,
                    save_path=save_path,
                    progress_cb=lambda s: self.local_bg_build_progress.emit(s),
                )
                msg = f"离线重建完成 ({res.elapsed_sec:.1f}s) · 真实背景覆盖 {res.real_bg_ratio * 100:.1f}%"
                self.local_bg_build_done.emit(True, str(save_path), msg)
            except Exception as exc:
                self.local_bg_build_done.emit(False, "", f"重建失败: {exc}")

        threading.Thread(target=_job, name="LocalBgBuildThread", daemon=True).start()

    def _on_local_bg_build_done(self, ok: bool, saved_path: str, msg: str) -> None:
        self._bg_building = False
        self.btn_auto_bg.setEnabled(True)
        self.btn_auto_bg.setText("一键本地自动采空背景（离线高精度去人 + 自适应抗微动）")
        if not ok:
            self.lbl_engine_status.setText(f"抠图引擎：{msg}")
            QMessageBox.warning(self, "采背景失败", msg)
            return
        dev = "NPU" if any(d == "NPU" for d, _ in self._devices) else "GPU"
        self.cfg.matting.custom_bg_path = saved_path
        self.cfg.matting.model_id = "hybrid_bg"
        self.cfg.matting.device = dev
        self.cfg.matting.enable_lookahead = False
        self.cfg.matting.enable_npu_zero_lag = True
        self.cfg.matting.hybrid_isnet_interval = 2
        self.cfg.matting.target_fps = 60
        if self.cfg.matting.bg_diff_threshold > 32.0 or self.cfg.matting.bg_diff_threshold < 14.0:
            self.cfg.matting.bg_diff_threshold = 24.0
        self.cfg.audio_sync_delay_ms = self.cfg.matting.npu_static_delay_ms
        self._sync_ui_from_config()
        self._on_matting_param_changed()
        self._on_audio_param_changed()
        self.lbl_bg_file.setText(f"当前空背景：{Path(saved_path).name}（含自适应抗微动容差图）")
        self.lbl_engine_status.setText(f"抠图引擎：{msg}")

    def _export_current_frame(self) -> None:
        full_bgr = self.worker.get_latest_full_frame()
        if full_bgr is None:
            QMessageBox.information(self, "提示", "尚未收到直播画面，请先连接直播间或打开视频。")
            return
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        rid = self.edit_room_id.text().strip() or "capture"
        out_path = SAMPLES_DIR / f"{rid}_raw_{int(time.time())}.png"
        ok, buf = cv2.imencode(".png", full_bgr)
        if ok:
            buf.tofile(str(out_path))
            self.lbl_bg_file.setText(f"已导出原画：{out_path.name}（丢给AI去人后再点导入）")
            QMessageBox.information(
                self,
                "导出成功",
                f"已导出当前直播原画帧到：\n{out_path}\n\n"
                "把它发给生图/修图 AI 去除主播人物后，点「导入空背景图」即可开启 60fps 固定背景混合模式！",
            )

    def _import_custom_bg(self) -> None:
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        start_dir = str(SAMPLES_DIR) if SAMPLES_DIR.exists() else str(PROJECT_ROOT)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择外部 AI 去人生成的纯净空背景图（支持 16:9 整图或 ROI 局部图）",
            start_dir,
            "图像文件 (*.png *.jpg *.jpeg *.webp);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            full_bgr = self.worker.get_latest_full_frame()
            msg = self.engine.load_custom_background_image(path, full_bgr, self.cfg.current_roi)
            dev = "NPU" if any(d == "NPU" for d, _ in self._devices) else "GPU"
            self.cfg.matting.custom_bg_path = path
            self.cfg.matting.model_id = "hybrid_bg"
            self.cfg.matting.device = dev
            self.cfg.matting.enable_lookahead = False
            self.cfg.matting.enable_npu_zero_lag = True
            self.cfg.matting.hybrid_isnet_interval = 2
            self.cfg.matting.target_fps = 60
            if self.cfg.matting.bg_diff_threshold > 32.0 or self.cfg.matting.bg_diff_threshold < 14.0:
                self.cfg.matting.bg_diff_threshold = 24.0
            self.cfg.audio_sync_delay_ms = self.cfg.matting.npu_static_delay_ms
            self._sync_ui_from_config()
            self._on_matting_param_changed()
            self._on_audio_param_changed()
            self.lbl_engine_status.setText(f"抠图引擎：{msg}")
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))

    # -------------------- 视频源与弹幕控制 --------------------

    def _on_source_type_changed(self, idx: int) -> None:
        self.source_stack.setCurrentIndex(idx)
        self.cfg.source_type = str(self.cmb_source_type.currentData())
        self.following_bar.setVisible(self.cfg.source_type == "bilibili")
        if self.cfg.source_type != "bilibili":
            self.search_popup.hide()
        if self.cfg.source_type == "window":
            self._refresh_window_list()
        self._update_connect_button_state()

    def _current_source_sig(self) -> tuple:
        stype = str(self.cmb_source_type.currentData())
        if stype == "bilibili":
            return ("bilibili", self.edit_room_id.text().strip(), int(self.cmb_qn.currentData() or 10000))
        if stype == "window":
            return ("window", self.cmb_windows.currentData())
        return ("file", self.edit_video_file.text().strip())

    def _update_connect_button_state(self) -> None:
        running = self._source is not None and self._source.is_running
        self.btn_disconnect.setEnabled(running)
        if not running:
            self.btn_connect.setText("连接")
        elif self._active_source_sig != self._current_source_sig():
            self.btn_connect.setText("切换")
        else:
            self.btn_connect.setText("重连")

    def _refresh_window_list(self) -> None:
        prev = self.cmb_windows.currentText() or self.cfg.last_window_title
        self.cmb_windows.clear()
        for hwnd, title in list_capturable_windows():
            self.cmb_windows.addItem(title, hwnd)
        if prev:
            idx = self.cmb_windows.findText(prev)
            if idx >= 0:
                self.cmb_windows.setCurrentIndex(idx)

    def _browse_video_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择本地直播录屏文件",
            "",
            "视频文件 (*.mp4 *.flv *.mkv *.webm *.mov);;所有文件 (*.*)",
        )
        if path:
            self.edit_video_file.setText(path)
            self.cfg.last_video_file = path

    def _stop_current_source(self) -> None:
        self._preview_timer.stop()
        self.worker.set_source(None)
        if self._source is not None:
            self._source.stop()
            self._source = None
        if self._danmaku_client is not None:
            self._danmaku_client.stop()
            self._danmaku_client = None
        self._connected_real_room_id = None
        self._active_source_sig = None
        self.following_bar.set_active_room("")
        self.roi_selector.clear_frame()
        self.overlay_win.clear_frame()
        self.checker_preview.clear_frame()
        self._update_connect_button_state()
        self.lbl_source_status.setText("已断开连接")
        self.lbl_perf.setText("-- FPS · -- ms")
        self.lbl_dev_badge.setText("待机")

    def _start_current_source(self) -> None:
        self._stop_current_source()
        stype = str(self.cmb_source_type.currentData())
        self.cfg.source_type = stype

        if stype == "bilibili":
            room_id = self.edit_room_id.text().strip()
            if not room_id.isdigit():
                if room_id:
                    self.search_popup.schedule_search(room_id, self.cfg.bili_cookie, immediate=True)
                else:
                    self.search_popup.show_recent(self.cfg.recent_rooms)
                return
            self.search_popup.hide()
            prev_room = self.cfg.last_room_id
            self.cfg.last_room_id = room_id
            self.cfg.bili_qn = int(self.cmb_qn.currentData())
            if self.cfg.load_room_preset(room_id):
                self._sync_ui_from_config()
                self.worker.set_roi(self.cfg.current_roi)
                self.worker.update_settings(self.cfg.matting)
                if self.cfg.matting.custom_bg_path and Path(self.cfg.matting.custom_bg_path).exists():
                    try:
                        self.engine.load_custom_background_image(
                            self.cfg.matting.custom_bg_path, None, self.cfg.current_roi
                        )
                    except Exception:
                        pass
                else:
                    self.engine.set_static_background(None)
                self.overlay_win.apply_settings(self.cfg.overlay)
            elif prev_room and prev_room != room_id:
                # 切换到未保存预设的新直播间时，自动清空上一房间的残留空背景，防止错位差分！
                self.cfg.matting.custom_bg_path = ""
                self.engine.set_static_background(None)
                self.lbl_bg_file.setText("当前空背景：已切新房间（请点上方一键采背景或导入空背景图）")

            # 启动时始终自动按当前视频缓冲/推理延迟对齐音频
            self.cfg.audio_sync_delay_ms = self._compute_auto_audio_delay_ms()

            src = BilibiliStreamSource(
                room_id=room_id,
                qn=self.cfg.bili_qn,
                cookie=self.cfg.bili_cookie,
                enable_audio=self.cfg.enable_audio,
                audio_volume=self.cfg.audio_volume,
                audio_delay_ms=self.cfg.audio_sync_delay_ms,
            )
            self.danmaku_win.clear_messages()
            self.danmaku_win.set_room_id(room_id)
        elif stype == "window":
            hwnd = self.cmb_windows.currentData()
            title = self.cmb_windows.currentText()
            if not hwnd:
                QMessageBox.warning(self, "提示", "请先刷新并选择一个可见窗口。")
                return
            self.cfg.last_window_title = title
            src = WindowCaptureSource(int(hwnd), title, target_fps=max(24, self.cfg.matting.target_fps))
        else:
            fpath = self.edit_video_file.text().strip()
            if not fpath:
                QMessageBox.warning(self, "提示", "请先选择一个本地视频文件。")
                return
            if self.cfg.last_video_file and Path(self.cfg.last_video_file) != Path(fpath):
                # 切换不同测试视频时自动清空旧空背景，防止拿上一段视频的背景减新视频！
                self.cfg.matting.custom_bg_path = ""
                self.engine.set_static_background(None)
                self.lbl_bg_file.setText("当前空背景：已切换视频（请点上方一键采背景或导入对应空背景图）")
            self.cfg.last_video_file = fpath
            src = FileVideoSource(fpath, loop=True)

        self._source = src
        self._active_source_sig = self._current_source_sig()
        src.set_preview_enabled(self.isVisible())
        src.start()
        self.worker.set_source(src)
        if src.has_independent_preview and self.isVisible():
            self._preview_timer.start()
        self._update_connect_button_state()
        self.cfg.save()

    def _poll_independent_preview(self) -> None:
        src = self._source
        if src is None or not src.has_independent_preview or not self.isVisible():
            return
        pf = src.pop_preview_frame()
        if pf is not None:
            self.roi_selector.update_preview_frame(pf)

    def _poll_source_status(self) -> None:
        if self._source is None:
            return
        self.lbl_source_status.setText(f"画面源：{self._source.status_text}")
        if isinstance(self._source, BilibiliStreamSource) and self._source.room_info is not None:
            info = self._source.room_info
            real_id = info.real_room_id
            if real_id != self._connected_real_room_id:
                self._connected_real_room_id = real_id
                self.cfg.record_recent_room(str(real_id), uname=info.uname, title=info.title, face=info.face)
                self.cfg.save()
                self.following_bar.set_active_room(str(real_id))
                self.danmaku_win.set_room_id(str(real_id))
                if self.cfg.danmaku.enabled and self.cfg.danmaku.mode == "native":
                    self._start_native_danmaku(real_id)

    def _start_native_danmaku(self, real_room_id: int) -> None:
        if self._danmaku_client is not None:
            self._danmaku_client.stop()
        self._danmaku_client = BiliDanmakuClient(
            real_room_id=real_room_id,
            cookie=self.cfg.bili_cookie,
            on_event=lambda ev: self.danmaku_received.emit(ev),
        )
        self._danmaku_client.start()

    def _save_current_room_preset(self) -> None:
        rid = self.edit_room_id.text().strip()
        if not rid:
            QMessageBox.information(self, "提示", "请先输入 B 站房间号。")
            return
        self.cfg.save_room_preset(rid)
        self.cfg.save()
        self.lbl_engine_status.setText(f"已保存房间 {rid} 的专属 ROI、锚点、模型、空背景图和桌宠位置预设！")

    def _on_matting_param_changed(self) -> None:
        if getattr(self, "_block_sync", False):
            return
        m = self.cfg.matting
        m.model_id = str(self.cmb_model.currentData())
        m.device = str(self.cmb_device.currentData())
        m.target_fps = int(self.spin_fps.value())
        m.cuda_max_size = int(self.cmb_cuda_size.currentData() or 0)
        m.enable_lookahead = self.chk_lookahead.isChecked()
        m.lookahead_delay_ms = int(self.sld_la_ms.value())
        m.lookahead_window = int(self.cmb_la_win.currentData())
        m.hybrid_isnet_interval = int(self.spin_hybrid_int.value())
        m.enable_npu_zero_lag = self.chk_npu_zero_lag.isChecked()
        m.npu_static_delay_ms = int(self.spin_npu_delay.value())

        m.bg_diff_threshold = float(self.sld_chroma_tol.value())
        m.chroma_tolerance = max(12.0, float(self.sld_chroma_tol.value()) * 1.4)

        m.enable_expand_context = self.chk_expand_ctx.isChecked()
        m.enable_hysteresis_clean = self.chk_hysteresis.isChecked()
        m.enable_motion_adaptive = self.chk_motion_adapt.isChecked()
        m.enable_anchor_filter = self.chk_anchor.isChecked()
        m.enable_guided_filter = self.chk_guided.isChecked()
        m.temporal_smooth = self.sld_temporal.value() / 100.0
        m.despill_strength = self.sld_despill.value() / 100.0
        m.alpha_threshold_low = self.sld_alpha_lo.value() / 100.0
        m.alpha_threshold_high = self.sld_alpha_hi.value() / 100.0

        self.roi_selector.set_anchor(m.anchor_x, m.anchor_y, m.enable_anchor_filter)
        self.worker.update_settings(m)
        self._update_preset_highlights()
        self._update_mode_specific_panels()
        self._apply_effective_cuda_max_size()

    def _on_quick_danmaku_toggled(self, checked: bool) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.chk_danmaku.setChecked(checked)

    def _on_quick_overlay_toggled(self, checked: bool) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.chk_overlay_vis.setChecked(checked)

    def _on_quick_audio_toggled(self, checked: bool) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.cfg.enable_audio = checked
        self._block_sync = True
        self.btn_quick_audio.setText("声音" if checked else "静音")
        self.sld_vol.setEnabled(checked)
        self._block_sync = False
        self._sync_audio_options()

    def _on_volume_slider_changed(self, value: int) -> None:
        self.lbl_vol.setText(f"{value}%")
        if getattr(self, "_block_sync", False):
            return
        self.cfg.audio_volume = value / 100.0
        if value > 0 and not self.cfg.enable_audio:
            self.cfg.enable_audio = True
            self._block_sync = True
            self.btn_quick_audio.setChecked(True)
            self.btn_quick_audio.setText("声音")
            self._block_sync = False
        self._sync_audio_options()

    def _on_danmaku_closed_by_user(self) -> None:
        self.cfg.danmaku.enabled = False
        self._block_sync = True
        self.chk_danmaku.setChecked(False)
        self.btn_quick_danmaku.setChecked(False)
        self._block_sync = False
        self.cfg.save()

    def _on_overlay_closed_by_user(self) -> None:
        self.cfg.overlay.visible = False
        self._block_sync = True
        self.chk_overlay_vis.setChecked(False)
        self.btn_quick_overlay.setChecked(False)
        self._block_sync = False
        self.cfg.save()

    def _on_auto_track_toggled(self, checked: bool) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.cfg.matting.auto_track_roi = checked
        self.worker.update_settings(self.cfg.matting)
        if checked:
            self.lbl_engine_status.setText("抠图引擎：已开启自动追踪主播（免手动框选，换位自动跟随）")
        else:
            self.lbl_engine_status.setText("抠图引擎：已切换为手动框选模式（可在预览图拖拽调整 ROI）")

    def _on_auto_roi_updated(self, x: float, y: float, w: float, h: float) -> None:
        self.cfg.current_roi = RoiBox(x, y, w, h)
        self.roi_selector.set_roi(self.cfg.current_roi)

    def _on_roi_changed(self, x: float, y: float, w: float, h: float) -> None:
        self.cfg.current_roi = RoiBox(x, y, w, h)
        if self.cfg.matting.auto_track_roi:
            self._block_sync = True
            self.cfg.matting.auto_track_roi = False
            self.chk_auto_track.setChecked(False)
            self._block_sync = False
            self.worker.update_settings(self.cfg.matting)
            self.lbl_engine_status.setText("抠图引擎：检测到手动框选，已切为手动模式（勾选「自动追踪」可恢复）")
        self.worker.set_roi(self.cfg.current_roi)

    def _on_anchor_changed(self, ax: float, ay: float) -> None:
        self.cfg.matting.anchor_x = ax
        self.cfg.matting.anchor_y = ay
        self.cfg.matting.enable_anchor_filter = True
        self.chk_anchor.setChecked(True)
        self.worker.update_settings(self.cfg.matting)

    def _on_chroma_picked(self, b: int, g: int, r: int) -> None:
        self.cfg.matting.chroma_bgr = [b, g, r]
        self.cfg.matting.model_id = "chroma_bg"
        self.cfg.matting.custom_bg_path = ""
        self.engine.set_static_background(None)
        self._sync_ui_from_config()
        self._on_matting_param_changed()
        self.lbl_engine_status.setText(f"已吸取背景色 RGB({r},{g},{b}) 并切换到纯色零开销模式")

    def _capture_static_bg(self) -> None:
        self.cfg.matting.model_id = "hybrid_bg"
        self.cfg.matting.enable_lookahead = False
        self._sync_ui_from_config()
        self._on_matting_param_changed()
        self.worker.request_capture_static_bg()

    def _clear_static_bg(self) -> None:
        self.cfg.matting.custom_bg_path = ""
        self.engine.set_static_background(None)
        self.lbl_bg_file.setText("当前空背景：已清空")
        self.lbl_engine_status.setText("已清除静态空背景图")

    def _on_overlay_param_changed(self) -> None:
        if getattr(self, "_block_sync", False):
            return
        ov = self.cfg.overlay
        ov.visible = self.chk_overlay_vis.isChecked()
        ov.mirror_x = self.chk_mirror.isChecked()
        ov.opacity = self.sld_opacity.value() / 100.0
        self.overlay_win.apply_settings(ov)
        if ov.visible:
            self.overlay_win.show()
        else:
            self.overlay_win.hide()
        self._block_sync = True
        self.btn_quick_overlay.setChecked(ov.visible)
        self._block_sync = False

    def _reset_overlay_position(self) -> None:
        screen = self.screen().availableGeometry()
        self.cfg.overlay.width = 380
        self.cfg.overlay.height = 440
        self.cfg.overlay.x = screen.right() - 400
        self.cfg.overlay.y = screen.bottom() - 460
        self.overlay_win.apply_settings(self.cfg.overlay)
        self.overlay_win.show()

    def _compute_auto_audio_delay_ms(self) -> int:
        m = self.cfg.matting
        if m.model_id == "matanyone2_cuda":
            return (
                int(m.lookahead_delay_ms)
                if m.enable_lookahead
                else max(25, min(200, int(round(self._last_infer_ms + 20))))
            )
        if m.model_id == "hybrid_bg" and m.enable_npu_zero_lag:
            return int(m.npu_static_delay_ms)
        if m.model_id in ("isnet_anime", "birefnet_lite") and (m.enable_lookahead or m.device == "GPU+NPU"):
            return int(m.lookahead_delay_ms)
        return max(25, min(400, int(round(self._last_infer_ms + 20))))

    def _sync_audio_options(self) -> None:
        self.cfg.audio_sync_delay_ms = self._compute_auto_audio_delay_ms()
        if self._source is not None:
            self._source.set_audio_options(self.cfg.enable_audio, self.cfg.audio_volume, self.cfg.audio_sync_delay_ms)

    def _on_audio_param_changed(self) -> None:
        if getattr(self, "_block_sync", False):
            return
        self.cfg.enable_audio = self.btn_quick_audio.isChecked()
        self.cfg.audio_volume = self.sld_vol.value() / 100.0
        self._sync_audio_options()
        self._block_sync = True
        self.btn_quick_audio.setText("声音" if self.cfg.enable_audio else "静音")
        self.sld_vol.setEnabled(self.cfg.enable_audio)
        self._block_sync = False

    def _on_danmaku_param_changed(self) -> None:
        if getattr(self, "_block_sync", False):
            return
        dm = self.cfg.danmaku
        dm.enabled = self.chk_danmaku.isChecked()
        dm.mode = "native"
        dm.theme = str(self.cmb_dm_theme.currentData() or "laplace_transparent")
        dm.font_size = int(self.sld_dm_font.value())
        dm.item_spacing = int(self.sld_dm_spacing.value())
        dm.border_radius = int(self.sld_dm_radius.value())
        dm.bg_alpha = int(self.sld_dm_bg.value())
        dm.show_medal = self.chk_dm_medal.isChecked()
        dm.show_timestamp = self.chk_dm_time.isChecked()
        dm.show_gift = self.chk_dm_gift.isChecked()
        dm.text_shadow = self.chk_dm_shadow.isChecked()
        dm.show_system = self.chk_dm_system.isChecked()
        dm.show_input_bar = self.chk_dm_input.isChecked()
        self.danmaku_win.apply_settings(dm)
        if dm.enabled:
            self.danmaku_win.show()
            if self._connected_real_room_id:
                self._start_native_danmaku(self._connected_real_room_id)
        else:
            self.danmaku_win.hide()
        self._block_sync = True
        self.btn_quick_danmaku.setChecked(dm.enabled)
        self._block_sync = False

    def _on_danmaku_event(self, ev: DanmakuEvent) -> None:
        self.danmaku_win.append_event(ev)
        if ev.kind == "offline":
            self.overlay_win.clear_frame()
            self.checker_preview.clear_frame()
            self.lbl_engine_status.setText("抠图引擎：主播已下播，已自动隐藏桌宠")

    def _on_send_danmaku_requested(self, text: str) -> None:
        room_id = self._connected_real_room_id
        if not room_id:
            raw = self.edit_room_id.text().strip()
            room_id = int(raw) if raw.isdigit() else 0
        cookie = self.cfg.bili_cookie

        def _send_job() -> None:
            ok, msg = send_bilibili_danmaku(room_id or 0, text, cookie)
            self.danmaku_send_result.emit(ok, msg)

        threading.Thread(target=_send_job, name="BiliSendDanmaku", daemon=True).start()

    def _on_cookie_edited(self) -> None:
        self.cfg.bili_cookie = self.edit_cookie.text().strip()
        self.cfg.save()
        self._update_login_badge()
        self.following_bar.set_cookie(self.cfg.bili_cookie, trigger_refresh=True)

    def _open_qr_login_dialog(self) -> None:
        dlg = BiliQrLoginDialog(self)
        if dlg.exec() == BiliQrLoginDialog.DialogCode.Accepted and dlg.cookie_result:
            self.cfg.bili_cookie = dlg.cookie_result
            self.edit_cookie.setText(dlg.cookie_result)
            self.cfg.save()
            self._update_login_badge()
            self.following_bar.set_cookie(self.cfg.bili_cookie, trigger_refresh=True)
            self.lbl_engine_status.setText("扫码登录成功，已同步 B 站关注列表并解锁原画与发弹幕")

    def eventFilter(self, obj, event) -> bool:  # type: ignore[override]
        if obj is getattr(self, "edit_room_id", None):
            et = event.type()
            if et == QEvent.Type.FocusIn and self.cfg.source_type == "bilibili":
                txt = self.edit_room_id.text().strip()
                if not txt:
                    self.search_popup.show_recent(self.cfg.recent_rooms)
                elif not txt.isdigit():
                    self.search_popup.schedule_search(txt, self.cfg.bili_cookie, immediate=False)
            elif et == QEvent.Type.KeyPress:
                key = event.key()
                if key == Qt.Key.Key_Down and self.search_popup.move_selection(1):
                    return True
                if key == Qt.Key.Key_Up and self.search_popup.move_selection(-1):
                    return True
                if key == Qt.Key.Key_Escape and self.search_popup.isVisible():
                    self.search_popup.hide()
                    return True
        return super().eventFilter(obj, event)

    def _on_room_text_changed(self) -> None:
        self._update_connect_button_state()
        if getattr(self, "_block_sync", False) or not hasattr(self, "search_popup"):
            return
        if self.cfg.source_type != "bilibili" or not self.edit_room_id.hasFocus():
            return
        txt = self.edit_room_id.text().strip()
        if not txt:
            self.search_popup.show_recent(self.cfg.recent_rooms)
        elif txt.isdigit():
            self.search_popup.hide()
        else:
            self.search_popup.schedule_search(txt, self.cfg.bili_cookie, immediate=False)

    def _on_room_input_enter(self) -> None:
        if self.search_popup.isVisible() and self.search_popup.activate_selected():
            return
        txt = self.edit_room_id.text().strip()
        if not txt:
            self.search_popup.show_recent(self.cfg.recent_rooms)
            return
        if txt.isdigit():
            self.search_popup.hide()
            self._start_current_source()
        else:
            self.search_popup.schedule_search(txt, self.cfg.bili_cookie, immediate=True)

    def _on_search_room_chosen(self, item: dict) -> None:
        rid = str(item.get("room_id", "")).strip()
        if rid:
            self._connect_room_id(rid)

    def _connect_room_id(self, room_id: str) -> None:
        rid = str(room_id or "").strip()
        if not rid:
            return
        self.search_popup.hide()
        idx = self.cmb_source_type.findData("bilibili")
        if idx >= 0 and self.cmb_source_type.currentIndex() != idx:
            self.cmb_source_type.setCurrentIndex(idx)
        self._block_sync = True
        self.edit_room_id.setText(rid)
        self._block_sync = False
        self.following_bar.set_active_room(rid)
        self._start_current_source()

    def _clear_recent_rooms(self) -> None:
        self.cfg.recent_rooms.clear()
        self.cfg.save()
        self.lbl_engine_status.setText("已清空最近看过的直播间记录")

    def _set_all_click_through(self, locked: bool) -> None:
        self.cfg.overlay.click_through = locked
        self.cfg.danmaku.click_through = locked
        self.overlay_win.set_click_through(locked)
        self.danmaku_win.set_click_through(locked)
        self.btn_lock_all.setChecked(locked)
        self._update_lock_button_text(locked)

    def _update_lock_button_text(self, locked: bool) -> None:
        self.btn_lock_all.setText("穿透已锁" if locked else "穿透锁")

    # -------------------- 信号回调 --------------------

    def _on_preview_frame(self, bgr: np.ndarray) -> None:
        if self.isVisible():
            self.roi_selector.update_frame(bgr)

    def _on_cutout_ready(self, bgra: np.ndarray, metrics: MattingMetrics) -> None:
        self.overlay_win.update_bgra_frame(bgra)
        if self.isVisible():
            now = time.perf_counter()
            if now - getattr(self, "_last_checker_ts", 0.0) >= 0.032:
                self._last_checker_ts = now
                self.checker_preview.update_bgra(bgra)
            if not metrics.skipped and metrics.infer_ms > 0.1:
                self._last_infer_ms = self._last_infer_ms * 0.8 + metrics.infer_ms * 0.2
            skip_tag = " · 节能" if metrics.skipped else ""
            self.lbl_perf.setText(f"{metrics.effective_fps:4.1f} FPS · {self._last_infer_ms:4.1f} ms{skip_tag}")
            self.lbl_dev_badge.setText(f"{metrics.device_in_use} · {metrics.model_in_use}")

    def _on_cutout_cleared(self, reason: str) -> None:
        self.overlay_win.clear_frame()
        self.checker_preview.clear_frame()
        self.lbl_engine_status.setText(f"抠图引擎：{reason}")

    def _on_engine_status(self, text: str) -> None:
        self.lbl_engine_status.setText(f"抠图引擎：{text}")

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self.worker.set_preview_active(True)
        if self._source is not None:
            self._source.set_preview_enabled(True)
            if self._source.has_independent_preview:
                self._preview_timer.start()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        super().hideEvent(event)
        self.worker.set_preview_active(False)
        self._preview_timer.stop()
        if self._source is not None:
            self._source.set_preview_enabled(False)

    def _hide_to_tray(self) -> None:
        self.hide()
        self.tray.showMessage(
            "Live2D Float",
            "控制台已最小化到系统托盘，按 Ctrl+Shift+L 可随时锁定/解锁鼠标穿透。",
            QSystemTrayIcon.MessageIcon.Information,
            2500,
        )

    def _restore_console(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _quit_all(self) -> None:
        self.close()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._status_timer.stop()
        self._preview_timer.stop()
        self.hotkey_mgr.unregister()
        self.worker.stop_worker()
        self._stop_current_source()
        self.worker.wait(2500)
        self._avatars.shutdown()
        self.engine.shutdown()
        self.cfg.save()
        self.overlay_win.close()
        self.danmaku_win.close()
        self.tray.hide()
        event.accept()
