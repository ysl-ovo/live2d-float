"""主控制台通用自定义小控件（顺滑步进滑块、棋盘格抠图小预览）。"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QSlider, QWidget


class JumpSlider(QSlider):
    """支持点击轨道任意位置直接跳转并按步长对齐的顺滑滑块，彻底解决 Qt 默认滑块难拖难点的痛点。"""

    def __init__(self, orientation: Qt.Orientation, step: int = 50, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self._step = max(1, step)

    def _pos_to_value(self, x: float) -> int:
        w = max(1, self.width() - 14)
        ratio = max(0.0, min(1.0, (x - 7.0) / float(w)))
        raw = self.minimum() + ratio * (self.maximum() - self.minimum())
        snapped = int(round(raw / self._step) * self._step)
        return max(self.minimum(), min(self.maximum(), snapped))

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.setValue(self._pos_to_value(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.setValue(self._pos_to_value(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self._pos_to_value(event.position().x()))
            self.setSliderDown(False)
            self.sliderReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class CheckerPreviewWidget(QWidget):
    """带圆角与透明棋盘格底纹的实时抠图效果小预览。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._buf: np.ndarray | None = None
        self.setFixedSize(128, 128)
        self._bg_pix = QPixmap(128, 128)
        p = QPainter(self._bg_pix)
        tile = 8
        c1, c2 = QColor(24, 30, 42), QColor(34, 42, 58)
        for y in range(0, 128, tile):
            for x in range(0, 128, tile):
                p.fillRect(x, y, tile, tile, c1 if ((x // tile + y // tile) % 2 == 0) else c2)
        p.end()

    def update_bgra(self, bgra: np.ndarray) -> None:
        if bgra is None or bgra.size == 0:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        ih, iw = bgra.shape[:2]
        scale = min(self.width() / max(1, iw), self.height() / max(1, ih))
        dw_px = max(1, int(round(iw * scale * dpr)))
        dh_px = max(1, int(round(ih * scale * dpr)))
        buf = np.ascontiguousarray(cv2.resize(bgra, (dw_px, dh_px), interpolation=cv2.INTER_LINEAR))
        self._buf = buf
        img = QImage(buf.data, dw_px, dh_px, dw_px * 4, QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        self._image = img
        self.update()

    def clear_frame(self) -> None:
        self._buf = None
        self._image = None
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(0.5, 0.5, self.width() - 1.0, self.height() - 1.0, 10.0, 10.0)
        p.setClipPath(path)
        p.drawPixmap(0, 0, self._bg_pix)
        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            dpr = max(1.0, float(self._image.devicePixelRatio()))
            dw = self._image.width() / dpr
            dh = self._image.height() / dpr
            p.drawImage(int(round((self.width() - dw) * 0.5)), int(round(self.height() - dh)), self._image)
        else:
            p.setPen(QColor(100, 116, 139))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "实时抠图")
        p.setClipping(False)
        p.setPen(QColor(38, 50, 68))
        p.drawPath(path)
        p.end()
