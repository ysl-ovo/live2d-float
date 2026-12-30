"""Live2D Float 应用程序主入口与现代暗色设计系统。"""

from __future__ import annotations

import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .config import AppConfig
from .ui import MainWindow

DARK_QSS = """
/* ===== 基础全局 ===== */
QMainWindow, QDialog {
    background-color: #0B0F17;
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget {
    color: #E2E8F0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
}
QToolTip {
    background-color: #161E2E;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
}

/* ===== 现代卡片与分区标题 ===== */
#CardFrame, #SectionCard {
    background-color: #121824;
    border: 1px solid #1E293B;
    border-radius: 12px;
}
#SubCard {
    background-color: #0E1420;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
#CanvasCard {
    background-color: #0A0E15;
    border: 1px solid #1E293B;
    border-radius: 12px;
}
#SectionTitle {
    color: #94A3B8;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.5px;
    padding-bottom: 2px;
}
#MutedText {
    color: #64748B;
    font-size: 12px;
}

/* ===== 徽章胶囊 ===== */
#PillBadge {
    background-color: #182234;
    border: 1px solid #253349;
    border-radius: 10px;
    padding: 2px 9px;
    color: #CBD5E1;
    font-size: 12px;
}
#PillAccent {
    background-color: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 10px;
    padding: 2px 9px;
    color: #7DD3FC;
    font-size: 12px;
    font-weight: 600;
}
#PillSuccess {
    background-color: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.35);
    border-radius: 10px;
    padding: 2px 9px;
    color: #86EFAC;
    font-size: 12px;
    font-weight: 600;
}
#PillWarn {
    background-color: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 10px;
    padding: 2px 9px;
    color: #FCD34D;
    font-size: 12px;
}

/* ===== 输入控件 ===== */
QLineEdit, QComboBox, QSpinBox {
    background-color: #0D121B;
    border: 1px solid #263244;
    border-radius: 8px;
    padding: 6px 10px;
    color: #F8FAFC;
    min-height: 20px;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover {
    border-color: #3B4C66;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {
    border-color: #3B82F6;
    background-color: #0F1724;
}
QLineEdit::placeholder {
    color: #64748B;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border: none;
}
QComboBox::down-arrow {
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #94A3B8;
    margin-right: 8px;
}
QComboBox QAbstractItemView {
    background-color: #141C2B;
    border: 1px solid #2D3B50;
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: rgba(59, 130, 246, 0.25);
    selection-color: #F8FAFC;
}
QSpinBox::up-button, QSpinBox::down-button {
    width: 18px;
    background: transparent;
    border: none;
}

/* ===== 按钮体系 ===== */
QPushButton {
    background-color: #1A2333;
    border: 1px solid #2A374C;
    border-radius: 8px;
    padding: 6px 12px;
    color: #E2E8F0;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #233046;
    border-color: #3B4E6B;
}
QPushButton:pressed {
    background-color: #162030;
}
QPushButton:checked {
    background-color: rgba(59, 130, 246, 0.20);
    border-color: #3B82F6;
    color: #93C5FD;
}
QPushButton:disabled {
    background-color: #111622;
    border-color: #1C2536;
    color: #475569;
}
#PrimaryBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
}
#PrimaryBtn:hover {
    background-color: #3B82F6;
    border-color: #60A5FA;
}
#PrimaryBtn:pressed {
    background-color: #1D4ED8;
}
#DangerBtn {
    background-color: #1A2333;
    border: 1px solid #2A374C;
    color: #CBD5E1;
}
#DangerBtn:hover {
    background-color: rgba(239, 68, 68, 0.16);
    border-color: rgba(239, 68, 68, 0.45);
    color: #FCA5A5;
}
#ToggleChip {
    background-color: #141C2B;
    border: 1px solid #243044;
    border-radius: 15px;
    padding: 5px 12px;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 500;
}
#ToggleChip:hover {
    background-color: #1B2639;
    color: #E2E8F0;
}
#ToggleChip:checked {
    background-color: rgba(59, 130, 246, 0.18);
    border-color: rgba(96, 165, 250, 0.65);
    color: #93C5FD;
    font-weight: 600;
}
#PresetBtn {
    background-color: #0E1420;
    border: 1px solid #232F42;
    border-radius: 8px;
    padding: 7px 8px;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 500;
}
#PresetBtn:hover {
    background-color: #172033;
    color: #E2E8F0;
}
#PresetBtnActive {
    background-color: rgba(59, 130, 246, 0.18);
    border: 1px solid #3B82F6;
    border-radius: 8px;
    padding: 7px 8px;
    color: #93C5FD;
    font-size: 12px;
    font-weight: 600;
}
#GhostBtn {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px 9px;
    color: #94A3B8;
    font-size: 12px;
}
#GhostBtn:hover {
    background-color: #1A2333;
    border-color: #2A374C;
    color: #E2E8F0;
}

/* ===== 关注主播卡片与内联搜索浮层 ===== */
#FollowCard {
    background-color: #0E1420;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
#FollowCard:hover {
    background-color: #162033;
    border-color: #334155;
}
#FollowCardActive {
    background-color: rgba(59, 130, 246, 0.16);
    border: 1px solid #3B82F6;
    border-radius: 10px;
}
#SearchPopup {
    background-color: #121A29;
    border: 1px solid #2D3D56;
    border-radius: 12px;
}
#SearchRow {
    background-color: transparent;
    border-radius: 8px;
}
#SearchRow:hover {
    background-color: #192438;
}
#SearchRowSelected {
    background-color: rgba(59, 130, 246, 0.22);
    border-radius: 8px;
}

/* ===== 复选框 ===== */
QCheckBox {
    spacing: 8px;
    color: #CBD5E1;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3B4C66;
    background-color: #0D121B;
}
QCheckBox::indicator:hover {
    border-color: #60A5FA;
}
QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
}

/* ===== 现代底线导航 Tab ===== */
QTabWidget::pane {
    border: none;
    background-color: transparent;
    padding-top: 8px;
}
QTabBar {
    background: transparent;
    qproperty-drawBase: 0;
}
QTabBar::tab {
    background-color: transparent;
    color: #64748B;
    padding: 8px 14px;
    margin-right: 4px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:hover {
    color: #CBD5E1;
}
QTabBar::tab:selected {
    color: #F8FAFC;
    border-bottom: 2px solid #3B82F6;
    font-weight: 600;
}

/* ===== 滑块（带已填充进度条） ===== */
QSlider::groove:horizontal {
    height: 4px;
    background: #233046;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #F8FAFC;
    border: 2px solid #3B82F6;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #FFFFFF;
    border-color: #60A5FA;
}

/* ===== 列表与滚动条 ===== */
QListWidget {
    background-color: #0D121B;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 4px;
    outline: none;
}
QListWidget::item {
    padding: 8px 10px;
    border-radius: 6px;
    color: #CBD5E1;
}
QListWidget::item:hover {
    background-color: #162032;
}
QListWidget::item:selected {
    background-color: rgba(59, 130, 246, 0.22);
    color: #F8FAFC;
}
QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {
    background-color: transparent;
    border: none;
}
QStackedWidget, QStackedWidget > QWidget {
    background-color: transparent;
}
QScrollBar:vertical {
    background: transparent;
    width: 6px;
    margin: 2px 0;
}
QScrollBar::handle:vertical {
    background: #2A374C;
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #3E506D;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QMenu {
    background-color: #141C2B;
    border: 1px solid #2A374C;
    border-radius: 8px;
    padding: 4px;
}
QMenu::item {
    padding: 6px 18px;
    border-radius: 5px;
    color: #E2E8F0;
}
QMenu::item:selected {
    background-color: rgba(59, 130, 246, 0.22);
}
"""


def main() -> int:
    # 全局开启 OpenGL 硬件垂直同步 (VSync)，使控制台原画预览与显示器刷新率精准锁拍
    gl_fmt = QSurfaceFormat()
    gl_fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    gl_fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(gl_fmt)

    app = QApplication(sys.argv)
    app.setApplicationName("Live2D Float")
    app.setQuitOnLastWindowClosed(True)
    app.setStyleSheet(DARK_QSS)

    config = AppConfig.load()
    win = MainWindow(config)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
