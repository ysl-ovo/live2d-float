"""Live2D 像素级透明置顶悬浮窗（支持拖拽、滚轮缩放、镜像、一键鼠标穿透）。"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMenu, QPushButton, QWidget

from ..config import OverlaySettings
from .win32_utils import raise_window_topmost, set_window_click_through


class Live2DOverlayWindow(QWidget):
    """独立无边框、像素级 Alpha 透明、全局置顶的 Live2D 悬浮桌宠窗。"""

    lock_requested = Signal(bool)
    show_console_requested = Signal()
    close_requested = Signal()
    geometry_changed = Signal(int, int, int, int)

    def __init__(self, settings: OverlaySettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._raw_bgra: np.ndarray | None = None
        self._scaled_buf: np.ndarray | None = None  # 防止 QImage 底层 numpy 缓冲被 GC
        self._image: QImage | None = None
        self._cached_key: tuple[int, int, int, int, float] | None = None
        self._frame_seq: int = 0
        self._dragging = False
        self._drag_offset = QPoint()
        self._hovered = False
        self._standby_hidden = False

        self.setWindowTitle("Live2D Float - 桌宠窗")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setMouseTracking(True)

        # 右上角悬浮快捷条（仅鼠标移入且未锁穿透时显示：穿透 / 关闭隐藏）
        self._hover_bar = QFrame(self)
        self._hover_bar.setStyleSheet(
            """
            QFrame {
                background-color: rgba(15, 23, 42, 200);
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 7px;
            }
            QPushButton {
                background: transparent;
                border: none;
                border-radius: 5px;
                color: #E2E8F0;
                font-size: 12px;
                padding: 2px 6px;
            }
            QPushButton:hover {
                background-color: rgba(148, 163, 184, 75);
            }
            QPushButton#CloseBtn:hover {
                background-color: rgba(239, 68, 68, 215);
            }
            """
        )
        hb = QHBoxLayout(self._hover_bar)
        hb.setContentsMargins(4, 2, 4, 2)
        hb.setSpacing(2)
        btn_lock = QPushButton("穿透", self._hover_bar)
        btn_lock.setToolTip("锁定鼠标穿透 (Ctrl+Shift+L 解锁)")
        btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_lock.clicked.connect(lambda: self.lock_requested.emit(True))
        hb.addWidget(btn_lock)
        btn_close = QPushButton("关闭", self._hover_bar)
        btn_close.setObjectName("CloseBtn")
        btn_close.setToolTip("隐藏桌宠窗")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self._on_close_clicked)
        hb.addWidget(btn_close)
        self._hover_bar.adjustSize()
        self._hover_bar.hide()

        # 定时无焦点保活 HWND_TOPMOST，防止点击 Windows 任务栏或开始菜单后被任务栏压在下面
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(1000)
        self._topmost_timer.timeout.connect(self._keep_above_taskbar)
        self._topmost_timer.start()

        self.apply_settings(settings)

    def _keep_above_taskbar(self) -> None:
        if self.isVisible() and not self._dragging:
            raise_window_topmost(int(self.winId()))

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        raise_window_topmost(int(self.winId()))

    def _on_close_clicked(self) -> None:
        self.hide()
        self.close_requested.emit()

    def _reposition_hover_bar(self) -> None:
        self._hover_bar.adjustSize()
        self._hover_bar.move(max(6, self.width() - self._hover_bar.width() - 8), 8)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._reposition_hover_bar()

    def apply_settings(self, settings: OverlaySettings) -> None:
        self._settings = settings
        self.setWindowOpacity(max(0.15, min(1.0, settings.opacity)))
        self.setGeometry(settings.x, settings.y, max(120, settings.width), max(120, settings.height))
        self.set_click_through(settings.click_through)
        self.update()

    def set_click_through(self, enabled: bool) -> None:
        self._settings.click_through = enabled
        if enabled:
            self._hovered = False
            self._dragging = False
            self._hover_bar.hide()
        hwnd = int(self.winId())
        set_window_click_through(hwnd, enabled)
        self.update()

    def update_bgra_frame(self, bgra: np.ndarray) -> None:
        """接收预乘 Alpha BGRA uint8 图像，按物理像素高质量缩放后 1:1 绘制（彻底消除高 DPI 模糊）。"""
        if bgra is None or bgra.size == 0:
            return
        if self._settings.mirror_x:
            bgra = np.ascontiguousarray(bgra[:, ::-1, :])
        elif not bgra.flags["C_CONTIGUOUS"]:
            bgra = np.ascontiguousarray(bgra)
        self._standby_hidden = False
        self._raw_bgra = bgra
        self._frame_seq += 1
        self._cached_key = None
        self.update()

    def clear_frame(self, standby_hidden: bool = True) -> None:
        """清空当前抠图画面（流中断、下播或主播关闭 Live2D 时立即全透明，不留占位灰框）。"""
        self._standby_hidden = standby_hidden
        if self._raw_bgra is None and self._image is None:
            self.update()
            return
        self._raw_bgra = None
        self._scaled_buf = None
        self._image = None
        self._cached_key = None
        self.update()

    def _get_hidpi_image(self) -> tuple[QImage | None, float, float]:
        """按当前窗口物理像素尺寸使用 Lanczos4/Area 高质量缩放并轻度保真锐化，避免 Qt 双线性发糊。"""
        raw = self._raw_bgra
        if raw is None or raw.size == 0:
            return None, 0.0, 0.0

        dpr = max(1.0, float(self.devicePixelRatioF()))
        lw, lh = max(1, self.width()), max(1, self.height())
        ih, iw = raw.shape[:2]
        scale = min(lw / max(1, iw), lh / max(1, ih))
        dw_log = lw if abs(iw * scale - lw) < 0.5 else iw * scale
        dh_log = lh if abs(ih * scale - lh) < 0.5 else ih * scale
        dw_px = max(1, int(round(dw_log * dpr)))
        dh_px = max(1, int(round(dh_log * dpr)))
        x_log = (lw - dw_px / dpr) * 0.5
        y_log = lh - dh_px / dpr

        key = (self._frame_seq, dw_px, dh_px, iw, dpr)
        if self._cached_key == key and self._image is not None:
            return self._image, x_log, y_log

        if dw_px == iw and dh_px == ih:
            scaled = raw
        elif dw_px > iw or dh_px > ih:
            # INTER_CUBIC 比 INTER_LANCZOS4 快 3~4 倍且清晰度几乎无损，避免 Qt 主线程绘制拖低 1% Low 帧
            scaled = cv2.resize(raw, (dw_px, dh_px), interpolation=cv2.INTER_CUBIC)
        else:
            scaled = cv2.resize(raw, (dw_px, dh_px), interpolation=cv2.INTER_AREA)

        scaled = np.ascontiguousarray(scaled)
        self._scaled_buf = scaled
        img = QImage(scaled.data, dw_px, dh_px, dw_px * 4, QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        self._image = img
        self._cached_key = key
        return img, x_log, y_log

    def _sync_geometry(self) -> None:
        g = self.geometry()
        self._settings.x = g.x()
        self._settings.y = g.y()
        self._settings.width = g.width()
        self._settings.height = g.height()
        self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())

    def enterEvent(self, event) -> None:  # type: ignore[override]
        if not self._settings.click_through:
            self._hovered = True
            self._reposition_hover_bar()
            self._hover_bar.show()
            self._hover_bar.raise_()
            self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hovered = False
        self._hover_bar.hide()
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._settings.click_through:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging and not self._settings.click_through:
            target = event.globalPosition().toPoint() - self._drag_offset
            self.move(target)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging:
            self._dragging = False
            self._sync_geometry()
            event.accept()

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        if self._settings.click_through:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.07 if delta > 0 else 1.0 / 1.07
        center = self.geometry().center()
        new_w = max(120, min(1400, int(round(self.width() * factor))))
        new_h = max(120, min(1400, int(round(self.height() * factor))))
        new_rect = QRect(0, 0, new_w, new_h)
        new_rect.moveCenter(center)
        self.setGeometry(new_rect)
        self._sync_geometry()
        event.accept()

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        act_lock = QAction("锁定鼠标穿透 (Ctrl+Shift+L)", self)
        act_lock.triggered.connect(lambda: self.lock_requested.emit(True))
        menu.addAction(act_lock)

        act_mirror = QAction("水平镜像翻转", self)
        act_mirror.setCheckable(True)
        act_mirror.setChecked(self._settings.mirror_x)
        act_mirror.triggered.connect(self._toggle_mirror)
        menu.addAction(act_mirror)

        menu.addSeparator()
        act_console = QAction("打开主控制台", self)
        act_console.triggered.connect(self.show_console_requested.emit)
        menu.addAction(act_console)

        menu.exec(global_pos)

    def _toggle_mirror(self, checked: bool) -> None:
        self._settings.mirror_x = checked
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        # 显式清空为全透明，100% 杜绝分层窗口旧帧残留
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        img, x_log, y_log = self._get_hidpi_image()
        if img is not None and not img.isNull():
            painter.drawImage(QPointF(x_log, y_log), img)
        elif not self._settings.click_through and not self._standby_hidden:
            # 仅首次未连接时显示温和占位提示；下播/断流/主播关立绘时完全透明不挡桌面
            painter.fillRect(self.rect(), QColor(20, 24, 34, 115))
            painter.setPen(QColor(210, 225, 255))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Live2D 桌宠窗\n\n连接直播间后自动显示\n左键拖拽 · 滚轮缩放 · 右键菜单",
            )

        # 未锁定且鼠标悬停时显示极轻的辅助虚线框，移开即完全隐形
        if self._hovered and not self._settings.click_through:
            pen = QPen(QColor(0, 220, 255, 170), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 8, 8)
            tip_rect = QRect(6, self.height() - 26, self.width() - 12, 20)
            painter.fillRect(tip_rect, QColor(12, 16, 24, 150))
            painter.setPen(QColor(220, 240, 255))
            painter.drawText(tip_rect, Qt.AlignmentFlag.AlignCenter, "拖拽移动 · 滚轮缩放 · Ctrl+Shift+L 锁定穿透")
        painter.end()
