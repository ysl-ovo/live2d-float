"""B站扫码登录对话框。"""

from __future__ import annotations

import io
import threading

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..sources import generate_bilibili_qr_login, poll_bilibili_qr_login
from .win32_utils import enable_dark_titlebar


class BiliQrLoginDialog(QDialog):
    """使用 B 站官方 Web 扫码接口优雅获取完整 Cookie（无需手动抓包或读取浏览器数据库）。"""

    qr_ready = Signal(str, str)  # url, qrcode_key
    qr_error = Signal(str)
    poll_result = Signal(int, str, str)  # code, msg, cookie

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("B站扫码登录")
        self.setFixedSize(360, 440)
        enable_dark_titlebar(int(self.winId()))
        self._qrcode_key = ""
        self._cookie_result = ""
        self._polling_busy = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        tip = QLabel("请使用手机 B 站 App 扫描下方二维码登录，\n登录成功后将自动同步关注主播并解锁原画与发弹幕。")
        tip.setWordWrap(True)
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(tip)

        self.lbl_qr = QLabel("正在生成二维码...")
        self.lbl_qr.setFixedSize(230, 230)
        self.lbl_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_qr.setStyleSheet(
            "background-color: #FFFFFF; color: #334155; border-radius: 8px; border: 1px solid #334155;"
        )
        qr_row = QHBoxLayout()
        qr_row.addStretch(1)
        qr_row.addWidget(self.lbl_qr)
        qr_row.addStretch(1)
        lay.addLayout(qr_row)

        self.lbl_status = QLabel("正在向 B 站请求登录二维码...")
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        self.btn_refresh = QPushButton("刷新二维码")
        self.btn_refresh.clicked.connect(self._request_new_qr)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_refresh)
        btn_row.addWidget(btn_cancel)
        lay.addLayout(btn_row)

        self.qr_ready.connect(self._on_qr_ready)
        self.qr_error.connect(self._on_qr_error)
        self.poll_result.connect(self._on_poll_result)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1500)
        self._poll_timer.timeout.connect(self._poll_once)

        self._request_new_qr()

    @property
    def cookie_result(self) -> str:
        return self._cookie_result

    def _request_new_qr(self) -> None:
        self._poll_timer.stop()
        self._qrcode_key = ""
        self.lbl_qr.setPixmap(QPixmap())
        self.lbl_qr.setText("正在生成二维码...")
        self.lbl_status.setText("正在向 B 站请求登录二维码...")
        self.btn_refresh.setEnabled(False)

        def _job() -> None:
            try:
                url, key = generate_bilibili_qr_login()
                self.qr_ready.emit(url, key)
            except Exception as exc:
                self.qr_error.emit(str(exc))

        threading.Thread(target=_job, name="BiliQrGen", daemon=True).start()

    def _on_qr_ready(self, url: str, key: str) -> None:
        self._qrcode_key = key
        self.btn_refresh.setEnabled(True)
        try:
            import segno

            qr = segno.make(url, error="m")
            buf = io.BytesIO()
            qr.save(buf, kind="png", scale=6, border=2, dark="#0F172A", light="#FFFFFF")
            img = QImage.fromData(buf.getvalue())
            pix = QPixmap.fromImage(img).scaled(
                220, 220, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation
            )
            self.lbl_qr.setPixmap(pix)
            self.lbl_status.setText("等待手机 B 站扫码...")
            self._poll_timer.start()
        except Exception as exc:
            self.lbl_qr.setText("二维码渲染失败")
            self.lbl_status.setText(f"渲染错误: {exc}")

    def _on_qr_error(self, err: str) -> None:
        self.btn_refresh.setEnabled(True)
        self.lbl_qr.setText("获取失败")
        self.lbl_status.setText(f"请求二维码失败: {err}")

    def _poll_once(self) -> None:
        if not self._qrcode_key or self._polling_busy:
            return
        self._polling_busy = True
        key = self._qrcode_key

        def _job() -> None:
            try:
                code, msg, ck = poll_bilibili_qr_login(key)
                self.poll_result.emit(code, msg, ck)
            except Exception as exc:
                self.poll_result.emit(-1, str(exc), "")

        threading.Thread(target=_job, name="BiliQrPoll", daemon=True).start()

    def _on_poll_result(self, code: int, msg: str, cookie: str) -> None:
        self._polling_busy = False
        if code == 0 and cookie:
            self._poll_timer.stop()
            self._cookie_result = cookie
            self.lbl_status.setText("登录成功，已自动获取 Cookie。")
            self.accept()
        elif code == 86101:
            self.lbl_status.setText("等待手机 B 站扫码...")
        elif code == 86090:
            self.lbl_status.setText("已扫码，请在手机端点击确认登录...")
        elif code == 86038:
            self._poll_timer.stop()
            self.lbl_status.setText("二维码已过期，请点击「刷新二维码」重试。")
        else:
            self.lbl_status.setText(f"状态提示: {msg}")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._poll_timer.stop()
        super().closeEvent(event)
