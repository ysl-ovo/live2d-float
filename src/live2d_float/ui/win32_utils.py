"""Windows 原生鼠标穿透（WS_EX_TRANSPARENT）与全局热键（RegisterHotKey）封装。"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080

HWND_TOPMOST = ctypes.c_void_p(-1)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000

_user32 = ctypes.windll.user32
_user32.SetWindowPos.argtypes = [
    wintypes.HWND,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
]
_user32.SetWindowPos.restype = wintypes.BOOL


def enable_dark_titlebar(hwnd: int) -> None:
    """在 Windows 10/11 上启用 DWM 沉浸式暗色标题栏，消除深色窗口顶部的刺眼白条。"""
    if not hwnd:
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        val = ctypes.c_int(1)
        # Win11 / Win10 20H1+ 使用 20，旧版 Win10 使用 19
        for attr in (20, 19):
            res = dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
            if res == 0:
                break
    except Exception:
        pass


def raise_window_topmost(hwnd: int) -> None:
    """将窗口稳稳置于 HWND_TOPMOST 最顶层（高于 Windows 任务栏，且绝不抢占当前窗口焦点）。"""
    if not hwnd:
        return
    try:
        _user32.SetWindowPos(
            wintypes.HWND(hwnd),
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    except Exception:
        pass


def set_window_click_through(hwnd: int, enabled: bool) -> None:
    """在不重建窗口的情况下动态开启/关闭 Windows 像素级鼠标穿透。"""
    if not hwnd:
        return
    style = _user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    if enabled:
        new_style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT
    else:
        new_style = (style | WS_EX_LAYERED) & (~WS_EX_TRANSPARENT)
    _user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
    raise_window_topmost(hwnd)


class GlobalHotkeyManager(QObject, QAbstractNativeEventFilter):
    """基于 Win32 RegisterHotKey 的全局热键监听器（默认 Ctrl+Shift+L）。"""

    lock_toggle_triggered = Signal()

    HOTKEY_ID_LOCK = 1001

    def __init__(self, parent: QObject | None = None) -> None:
        QObject.__init__(self, parent)
        QAbstractNativeEventFilter.__init__(self)
        self._registered = False

    def register_default(self) -> bool:
        """注册全局快捷键 Ctrl+Shift+L。"""
        if self._registered:
            return True
        vk_l = ord("L")
        ok = bool(
            _user32.RegisterHotKey(
                None,
                self.HOTKEY_ID_LOCK,
                MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
                vk_l,
            )
        )
        self._registered = ok
        return ok

    def unregister(self) -> None:
        if self._registered:
            try:
                _user32.UnregisterHotKey(None, self.HOTKEY_ID_LOCK)
            except Exception:
                pass
            self._registered = False

    def nativeEventFilter(self, event_type, message):  # type: ignore[override]
        try:
            if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam == self.HOTKEY_ID_LOCK:
                    self.lock_toggle_triggered.emit()
                    return True, 0
        except Exception:
            pass
        return False, 0
