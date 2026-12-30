"""配套透明弹幕悬浮窗（100% 像素级真透明 · 少遮挡电影字幕级外描边 · B站大小表情渲染 · 原生发弹幕）。"""

from __future__ import annotations

import collections
import datetime
import re
import threading

import httpx
from PySide6.QtCore import QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..config import DanmakuSettings
from ..danmaku import DanmakuEvent
from .win32_utils import raise_window_topmost, set_window_click_through

_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)


class _EmoteCache(QObject):
    """后台异步下载并 LRU 缓存 B 站大/小表情图，加载完成后通知对应弹幕项重绘。"""

    image_loaded = Signal(str)

    def __init__(self, max_items: int = 256) -> None:
        super().__init__()
        self._max = max_items
        self._lock = threading.Lock()
        self._cache: collections.OrderedDict[str, QPixmap] = collections.OrderedDict()
        self._inflight: set[str] = set()

    def get(self, url: str) -> QPixmap | None:
        if not url:
            return None
        with self._lock:
            pix = self._cache.get(url)
            if pix is not None:
                self._cache.move_to_end(url)
                return pix
            if url in self._inflight:
                return None
            self._inflight.add(url)
        threading.Thread(target=self._fetch, args=(url,), name="EmoteFetch", daemon=True).start()
        return None

    def _fetch(self, url: str) -> None:
        try:
            headers = {"User-Agent": _DEFAULT_UA, "Referer": "https://live.bilibili.com/"}
            with httpx.Client(headers=headers, timeout=6.0, follow_redirects=True, trust_env=False) as client:
                r = client.get(url)
                r.raise_for_status()
                img = QImage.fromData(r.content)
                if not img.isNull():
                    pix = QPixmap.fromImage(img)
                    with self._lock:
                        self._cache[url] = pix
                        while len(self._cache) > self._max:
                            self._cache.popitem(last=False)
                    self.image_loaded.emit(url)
        except Exception:
            pass
        finally:
            with self._lock:
                self._inflight.discard(url)


_EMOTE_CACHE = _EmoteCache()


def _medal_color(level: int, custom_hex: str = "") -> QColor:
    if custom_hex and len(custom_hex) == 7 and custom_hex.startswith("#"):
        return QColor(custom_hex)
    if level >= 21:
        return QColor("#9333EA")
    if level >= 17:
        return QColor("#DB2777")
    if level >= 13:
        return QColor("#EA580C")
    if level >= 9:
        return QColor("#D97706")
    if level >= 5:
        return QColor("#0284C7")
    return QColor("#3B82F6")


def _sc_colors(price: float) -> tuple[QColor, QColor]:
    if price >= 1000:
        return QColor(171, 26, 50, 232), QColor(218, 45, 67, 220)
    if price >= 500:
        return QColor(202, 82, 22, 232), QColor(230, 108, 36, 220)
    if price >= 100:
        return QColor(180, 123, 14, 232), QColor(217, 155, 22, 220)
    if price >= 50:
        return QColor(22, 126, 126, 232), QColor(33, 158, 158, 220)
    return QColor(37, 88, 158, 232), QColor(53, 116, 200, 220)


def _uname_color(ev: DanmakuEvent) -> QColor:
    if ev.is_admin:
        return QColor("#FDE047")
    if ev.guard_level == 1:
        return QColor("#FDA4AF")
    if ev.guard_level == 2:
        return QColor("#D8B4FE")
    if ev.guard_level == 3:
        return QColor("#7DD3FC")
    return QColor("#93C5FD")


def _split_text_and_emots(text: str, emots: dict[str, str]) -> list[tuple[str, str]]:
    """拆分为 [('text', '哈哈'), ('emot', 'https://...'), ...] 序列。"""
    if not emots:
        return [("text", text)]
    keys = sorted(emots.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(k) for k in keys))
    out: list[tuple[str, str]] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.append(("text", text[pos : m.start()]))
        out.append(("emot", emots[m.group(0)]))
        pos = m.end()
    if pos < len(text):
        out.append(("text", text[pos:]))
    return out or [("text", text)]


def _draw_outlined_text(
    p: QPainter,
    x: float,
    baseline_y: float,
    text: str,
    color: QColor,
    outline: bool,
) -> None:
    """绘制柔和抗锯齿外描边文字：小字秀气锐利，在纯白网页与深色窗口上均清晰易读。"""
    if not text:
        return
    ix, iy = int(round(x)), int(round(baseline_y))
    if outline:
        p.setPen(QColor(0, 0, 0, 105))
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            p.drawText(QPoint(ix + dx, iy + dy), text)
        p.setPen(QColor(0, 0, 0, 190))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p.drawText(QPoint(ix + dx, iy + dy), text)
    p.setPen(color)
    p.drawText(QPoint(ix, iy), text)


class _DanmakuItemWidget(QWidget):
    """自绘像素级透明单条弹幕：支持 8 向外描边、贴字轻胶囊、大小表情图文混排、粉丝牌与 SC 卡片。"""

    def __init__(self, ev: DanmakuEvent, settings: DanmakuSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ev = ev
        self.settings = settings
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setStyleSheet("background: transparent;")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._layout_cache_w = -1
        self._computed_h = 26
        self._content_max_w = 100
        self._tokens: list[tuple[str, str, QColor | None]] = []

        # 提前触发所需表情图异步下载
        if ev.emoticon_url:
            _EMOTE_CACHE.get(ev.emoticon_url)
        for u in (ev.emots or {}).values():
            _EMOTE_CACHE.get(u)

        self._rebuild_layout(max(180, settings.width - 28))

    def on_emote_loaded(self, url: str) -> None:
        if url == self.ev.emoticon_url or url in (self.ev.emots or {}).values():
            self._layout_cache_w = -1
            self._rebuild_layout(max(180, self.width() or (self.settings.width - 28)))
            self.update()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        w = max(160, self.width())
        if abs(w - self._layout_cache_w) >= 2:
            self._rebuild_layout(w)

    def sizeHint(self):  # type: ignore[override]
        from PySide6.QtCore import QSize

        return QSize(max(180, self._layout_cache_w), self._computed_h)

    def _font_base(self, bold: bool = False, delta: int = 0) -> QFont:
        # 严格使用 setPixelSize（而非 pointSize），避免在 Windows 高 DPI 下 14pt 放大成 24px 巨字！
        f = QFont("Microsoft YaHei UI")
        f.setPixelSize(max(9, min(26, self.settings.font_size + delta)))
        f.setBold(bold)
        f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        return f

    def _rebuild_layout(self, avail_w: int) -> None:
        self._layout_cache_w = avail_w
        s = self.settings
        ev = self.ev
        fs = max(11, min(26, s.font_size))
        pad_x = 9 if s.theme != "laplace_transparent" else 4
        pad_y = 5 if s.theme != "laplace_transparent" else 2
        inner_w = max(120, avail_w - pad_x * 2)

        if ev.kind == "sc":
            fm = QFontMetrics(self._font_base())
            body_rect = fm.boundingRect(QRect(0, 0, inner_w - 8, 2000), Qt.TextFlag.TextWordWrap, ev.content)
            self._computed_h = 28 + max(24, body_rect.height() + 14)
            self._content_max_w = avail_w
            self.setFixedHeight(self._computed_h)
            return

        if ev.kind in ("guard", "gift", "system", "offline"):
            fm = QFontMetrics(self._font_base(delta=-1 if ev.kind != "guard" else 0))
            txt = f"{ev.user} {ev.content}" if ev.kind in ("guard", "gift") else f"• {ev.content}"
            r = fm.boundingRect(QRect(0, 0, inner_w - 8, 1000), Qt.TextFlag.TextWordWrap, txt)
            self._computed_h = max(22, r.height() + pad_y * 2 + 4)
            self._content_max_w = min(avail_w, r.width() + pad_x * 2 + 24)
            self.setFixedHeight(self._computed_h)
            return

        # 普通弹幕：紧凑单行流式排版（时间 / 舰长 / 房管 / 粉丝牌 / 用户名 / 文本+行内小表情 / 大表情）
        fm_txt = QFontMetrics(self._font_base())
        fm_bold = QFontMetrics(self._font_base(bold=True))
        fm_badge = QFontMetrics(self._font_base(bold=True, delta=-3))
        line_h = max(int(fs * 1.48), fm_txt.height() + 4)
        emot_sz = int(fs * 1.45)

        cur_x = float(pad_x)
        cur_y = float(pad_y)
        max_x = cur_x

        def advance(w: float) -> tuple[float, float]:
            nonlocal cur_x, cur_y, max_x
            if cur_x > pad_x and cur_x + w > avail_w - pad_x:
                cur_x = float(pad_x)
                cur_y += line_h
            px, py = cur_x, cur_y
            cur_x += w
            max_x = max(max_x, cur_x)
            return px, py

        # 仅估算高度与最大行宽（与 paintEvent 完全一致）
        if s.show_timestamp and ev.timestamp > 0:
            t_str = datetime.datetime.fromtimestamp(ev.timestamp).strftime("%H:%M")
            advance(fm_badge.horizontalAdvance(t_str) + 5)

        if ev.guard_level in (1, 2, 3):
            advance(fm_badge.horizontalAdvance("舰长") + 11)
        if ev.is_admin:
            advance(fm_badge.horizontalAdvance("房") + 9)
        if s.show_medal and ev.medal_name:
            mw = fm_badge.horizontalAdvance(ev.medal_name) + fm_badge.horizontalAdvance(str(ev.medal_level)) + 15
            advance(mw)

        uname_str = f"{ev.user}: "
        advance(fm_bold.horizontalAdvance(uname_str))

        if ev.emoticon_url:
            # 大表情紧跟用户名同行居中显示（34px 紧凑高，仅当剩余宽度不足时才换行），少遮挡且重心对齐！
            big_h = max(30, min(40, int(fs * 2.5)))
            pix = _EMOTE_CACHE.get(ev.emoticon_url)
            if pix is not None and not pix.isNull() and pix.height() > 0:
                big_w = min(110, max(big_h, int(round(pix.width() * (big_h / float(pix.height()))))))
            else:
                big_w = big_h
            if cur_x + big_w + 4 <= avail_w - pad_x:
                cur_x += big_w + 4
                max_x = max(max_x, cur_x)
                self._computed_h = int(cur_y + max(line_h, big_h) + pad_y * 2)
            else:
                cur_x = float(pad_x)
                cur_y += line_h + 2
                max_x = max(max_x, cur_x + big_w)
                self._computed_h = int(cur_y + big_h + pad_y * 2)
        else:
            for kind, val in _split_text_and_emots(ev.content, ev.emots):
                if kind == "emot":
                    pix = _EMOTE_CACHE.get(val)
                    if pix is not None and not pix.isNull() and pix.height() > 0:
                        ew = min(emot_sz * 2, max(emot_sz, int(round(pix.width() * (emot_sz / float(pix.height()))))))
                    else:
                        ew = emot_sz
                    advance(ew + 3)
                else:
                    for ch in val:
                        advance(fm_txt.horizontalAdvance(ch))
            self._computed_h = int(cur_y + line_h + pad_y)

        self._content_max_w = min(avail_w, int(max_x + pad_x + 2))
        self.setFixedHeight(max(24, self._computed_h))

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        s = self.settings
        ev = self.ev
        fs = max(11, min(26, s.font_size))
        rad = max(0, min(16, s.border_radius))
        pad_x = 9 if s.theme != "laplace_transparent" else 4
        pad_y = 5 if s.theme != "laplace_transparent" else 2
        outline = bool(s.text_shadow)
        w = self.width()
        h = self.height()

        # 1. SC 卡片
        if ev.kind == "sc":
            hc, bc = _sc_colors(ev.price)
            path = QPainterPath()
            path.addRoundedRect(0, 0, w, h, rad, rad)
            p.setClipPath(path)
            p.fillRect(0, 0, w, 28, hc)
            p.fillRect(0, 28, w, h - 28, bc)
            p.setClipping(False)
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            p.drawRoundedRect(0, 0, w - 1, h - 1, rad, rad)

            p.setFont(self._font_base(bold=True, delta=-1))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRect(10, 0, w - 85, 28), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, ev.user)
            p.drawText(
                QRect(w - 82, 0, 72, 28),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                f"¥{ev.price:.0f}",
            )
            p.setFont(self._font_base())
            p.drawText(QRect(10, 32, w - 20, h - 36), Qt.TextFlag.TextWordWrap, ev.content)
            p.end()
            return

        # 2. 大航海 / 礼物 / 系统
        if ev.kind in ("guard", "gift", "system", "offline"):
            bg_w = self._content_max_w if s.theme != "laplace_dark" else w
            if ev.kind == "guard":
                bg = QColor(2, 132, 199, 205)
                fg = QColor("#F0F9FF")
                txt = f"[舰长] {ev.user} {ev.content}"
            elif ev.kind == "gift":
                bg = QColor(180, 83, 9, 185)
                fg = QColor("#FEF08A")
                txt = f"[礼物] {ev.user} {ev.content}"
            elif ev.kind == "offline":
                bg = QColor(153, 27, 27, 200)
                fg = QColor("#FECACA")
                txt = f"• {ev.content}"
            else:
                bg = QColor(15, 23, 42, 125)
                fg = QColor("#CBD5E1")
                txt = f"• {ev.content}"
            p.setBrush(bg)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(0, 0, min(w, bg_w), h, max(4, rad - 2), max(4, rad - 2))
            p.setFont(self._font_base(delta=-1 if ev.kind != "guard" else 0))
            p.setPen(fg)
            p.drawText(
                QRect(pad_x, pad_y, min(w, bg_w) - pad_x * 2, h - pad_y * 2),
                Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                txt,
            )
            p.end()
            return

        # 3. 普通弹幕底色（纯净透明描边=无底色；轻胶囊=只包文字宽；暗色卡片=整行）
        if s.theme == "classic_bubble":
            a = max(105, min(225, s.bg_alpha + 125))
            p.setBrush(QColor(12, 17, 28, a))
            p.setPen(QPen(QColor(255, 255, 255, 28), 1))
            p.drawRoundedRect(0, 0, min(w, self._content_max_w), h, rad + 2, rad + 2)
        elif s.theme == "laplace_dark":
            a = max(130, min(235, s.bg_alpha + 145))
            p.setBrush(QColor(15, 23, 42, a))
            bc = QColor(56, 189, 248, 95) if ev.guard_level > 0 else QColor(148, 163, 184, 42)
            p.setPen(QPen(bc, 1))
            p.drawRoundedRect(0, 0, w - 1, h - 1, rad, rad)

        # 流式绘制徽章、用户名、文本与大小表情
        f_txt = self._font_base()
        f_bold = self._font_base(bold=True)
        f_badge = self._font_base(bold=True, delta=-3)
        fm_txt = QFontMetrics(f_txt)
        fm_bold = QFontMetrics(f_bold)
        fm_badge = QFontMetrics(f_badge)
        line_h = max(int(fs * 1.48), fm_txt.height() + 4)
        ascent = fm_txt.ascent()
        emot_sz = int(fs * 1.45)

        # 若为大表情且同行放得下，整行文字相对于大表情垂直居中，视觉重心极度舒适
        big_h = max(30, min(40, int(fs * 2.5)))
        big_inline = False
        big_w = big_h
        if ev.emoticon_url:
            pix_tmp = _EMOTE_CACHE.get(ev.emoticon_url)
            if pix_tmp is not None and not pix_tmp.isNull() and pix_tmp.height() > 0:
                big_w = min(110, max(big_h, int(round(pix_tmp.width() * (big_h / float(pix_tmp.height()))))))
            # 预估前置宽度是否够同行放下大表情
            est_x = float(pad_x)
            if s.show_timestamp and ev.timestamp > 0:
                est_x += fm_badge.horizontalAdvance("00:00") + 5
            if ev.guard_level in (1, 2, 3):
                est_x += fm_badge.horizontalAdvance("舰长") + 11
            if ev.is_admin:
                est_x += fm_badge.horizontalAdvance("房") + 9
            if s.show_medal and ev.medal_name:
                est_x += (
                    fm_badge.horizontalAdvance(ev.medal_name) + fm_badge.horizontalAdvance(str(ev.medal_level)) + 15
                )
            est_x += fm_bold.horizontalAdvance(f"{ev.user}: ")
            if est_x + big_w + 4 <= w - pad_x:
                big_inline = True

        cur_x = float(pad_x)
        cur_y = float(pad_y + (max(0.0, (big_h - line_h) * 0.5) if big_inline else 0.0))

        def place(item_w: float) -> tuple[float, float]:
            nonlocal cur_x, cur_y
            if cur_x > pad_x and cur_x + item_w > w - pad_x:
                cur_x = float(pad_x)
                cur_y += line_h
            px, py = cur_x, cur_y
            cur_x += item_w
            return px, py

        # 时间戳
        if s.show_timestamp and ev.timestamp > 0:
            t_str = datetime.datetime.fromtimestamp(ev.timestamp).strftime("%H:%M")
            tw = fm_badge.horizontalAdvance(t_str)
            px, py = place(tw + 5)
            p.setFont(f_badge)
            _draw_outlined_text(p, px, py + ascent, t_str, QColor("#94A3B8"), outline)

        # 舰长徽章
        if ev.guard_level in (1, 2, 3):
            g_txt = {1: "总督", 2: "提督", 3: "舰长"}[ev.guard_level]
            g_col = {1: QColor("#E11D48"), 2: QColor("#9333EA"), 3: QColor("#0284C7")}[ev.guard_level]
            bw = fm_badge.horizontalAdvance(g_txt) + 8
            bh = fm_badge.height() + 2
            px, py = place(bw + 3)
            by = py + (line_h - bh) * 0.5 - 1
            p.setBrush(g_col)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(int(px), int(by), bw, bh, 4, 4)
            p.setFont(f_badge)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRect(int(px), int(by), bw, bh), Qt.AlignmentFlag.AlignCenter, g_txt)

        # 房管徽章
        if ev.is_admin:
            bw = fm_badge.horizontalAdvance("房") + 6
            bh = fm_badge.height() + 2
            px, py = place(bw + 3)
            by = py + (line_h - bh) * 0.5 - 1
            p.setBrush(QColor("#CA8A04"))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(int(px), int(by), bw, bh, 4, 4)
            p.setFont(f_badge)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRect(int(px), int(by), bw, bh), Qt.AlignmentFlag.AlignCenter, "房")

        # 双段粉丝牌
        if s.show_medal and ev.medal_name:
            mc = _medal_color(ev.medal_level, ev.medal_color)
            nw = fm_badge.horizontalAdvance(ev.medal_name) + 7
            lw = fm_badge.horizontalAdvance(str(ev.medal_level)) + 5
            bh = fm_badge.height() + 2
            px, py = place(nw + lw + 4)
            by = py + (line_h - bh) * 0.5 - 1
            path = QPainterPath()
            path.addRoundedRect(px, by, nw + lw, bh, 4, 4)
            p.save()
            p.setClipPath(path)
            p.fillRect(int(px), int(by), nw, bh, mc)
            p.fillRect(int(px + nw), int(by), lw, bh, QColor(15, 23, 42, 210))
            p.restore()
            p.setFont(f_badge)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(QRect(int(px), int(by), nw, bh), Qt.AlignmentFlag.AlignCenter, ev.medal_name)
            p.drawText(QRect(int(px + nw), int(by), lw, bh), Qt.AlignmentFlag.AlignCenter, str(ev.medal_level))

        # 用户名
        uname_str = f"{ev.user}: "
        uw = fm_bold.horizontalAdvance(uname_str)
        px, py = place(uw)
        p.setFont(f_bold)
        _draw_outlined_text(p, px, py + ascent, uname_str, _uname_color(ev), outline)

        # 大表情 or 文本 + 行内小表情
        if ev.emoticon_url:
            pix = _EMOTE_CACHE.get(ev.emoticon_url)
            if big_inline:
                ex = int(cur_x + 2)
                ey = int(pad_y)
            else:
                ex = int(pad_x)
                ey = int(cur_y + line_h + 2)
            if pix is not None and not pix.isNull():
                scaled = pix.scaled(
                    big_w,
                    big_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                p.drawPixmap(ex, ey + max(0, (big_h - scaled.height()) // 2), scaled)
            else:
                p.setFont(f_txt)
                _draw_outlined_text(p, ex, cur_y + ascent, f"[{ev.content}]", QColor("#E2E8F0"), outline)
        else:
            p.setFont(f_txt)
            text_mid_offset = ascent - fm_txt.capHeight() * 0.5
            for kind, val in _split_text_and_emots(ev.content, ev.emots):
                if kind == "emot":
                    pix = _EMOTE_CACHE.get(val)
                    if pix is not None and not pix.isNull() and pix.height() > 0:
                        ew = min(emot_sz * 2, max(emot_sz, int(round(pix.width() * (emot_sz / float(pix.height()))))))
                    else:
                        ew = emot_sz
                    px, py = place(ew + 3)
                    if pix is not None and not pix.isNull():
                        scaled = pix.scaled(
                            ew,
                            emot_sz,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        ey = py + text_mid_offset - scaled.height() * 0.5
                        p.drawPixmap(int(px + 1), int(round(ey)), scaled)
                else:
                    for ch in val:
                        cw = fm_txt.horizontalAdvance(ch)
                        px, py = place(cw)
                        _draw_outlined_text(p, px, py + ascent, ch, QColor("#FFFFFF"), outline)

        p.end()


class DanmakuOverlayWindow(QWidget):
    """独立置顶 100% 像素级透明弹幕悬浮窗（少遮挡外描边 + B站大小表情 + 悬停关闭栏 + 底部发弹幕）。"""

    geometry_changed = Signal(int, int, int, int)
    send_danmaku_requested = Signal(str)
    close_requested = Signal()
    lock_requested = Signal(bool)

    def __init__(self, settings: DanmakuSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._dragging = False
        self._resizing = False
        self._drag_offset = QPoint()
        self._hovered = False
        self._current_room_id = ""
        self._events: list[DanmakuEvent] = []
        self._item_widgets: list[_DanmakuItemWidget] = []

        self.setWindowTitle("Live2D Float - 透明弹幕窗")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setStyleSheet("DanmakuOverlayWindow { background: transparent; }")
        self.setMouseTracking(True)

        _EMOTE_CACHE.image_loaded.connect(self._on_emote_loaded)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(8, 8, 8, 8)
        self._root_layout.setSpacing(5)

        # 顶部悬浮工具条（改为独立悬浮浮层，不放进 QVBoxLayout，彻底消除显示/隐藏时的布局上下跳动！）
        self._top_bar = QFrame(self)
        self._top_bar.setObjectName("DanmakuTopBar")
        self._top_bar.setFixedHeight(24)
        self._top_bar.setStyleSheet(
            """
            #DanmakuTopBar {
                background-color: rgba(15, 23, 42, 215);
                border: 1px solid rgba(148, 163, 184, 75);
                border-radius: 7px;
            }
            QLabel { background: transparent; color: #CBD5E1; font-size: 11px; font-weight: bold; }
            QPushButton {
                background: transparent; border: none; border-radius: 5px;
                color: #CBD5E1; font-size: 11px; padding: 1px 6px;
            }
            QPushButton:hover { background-color: rgba(148, 163, 184, 65); color: #FFFFFF; }
            QPushButton#CloseBtn:hover { background-color: rgba(239, 68, 68, 215); color: #FFFFFF; }
            """
        )
        tb_lay = QHBoxLayout(self._top_bar)
        tb_lay.setContentsMargins(8, 1, 4, 1)
        tb_lay.setSpacing(4)
        tb_lay.addWidget(QLabel("弹幕", self._top_bar))
        tb_lay.addStretch(1)

        btn_pin = QPushButton("穿透", self._top_bar)
        btn_pin.setToolTip("锁定鼠标穿透 (Ctrl+Shift+L 解锁)")
        btn_pin.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_pin.clicked.connect(lambda: self.lock_requested.emit(True))
        tb_lay.addWidget(btn_pin)

        btn_close = QPushButton("关闭", self._top_bar)
        btn_close.setObjectName("CloseBtn")
        btn_close.setToolTip("关闭弹幕窗")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self._on_close_clicked)
        tb_lay.addWidget(btn_close)
        self._top_bar.hide()

        # 防抖定时器：鼠标在子控件与窗口边缘间移动时不闪烁
        self._leave_timer = QTimer(self)
        self._leave_timer.setSingleShot(True)
        self._leave_timer.setInterval(120)
        self._leave_timer.timeout.connect(self._apply_leave_hover)

        # 定时无焦点保活 HWND_TOPMOST，防止被 Windows 任务栏遮挡
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(1000)
        self._topmost_timer.timeout.connect(self._keep_above_taskbar)
        self._topmost_timer.start()

        # 真透明弹幕滚动列表
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._scroll.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._scroll.setStyleSheet("background: transparent; border: none;")
        self._scroll.viewport().setStyleSheet("background: transparent; border: none;")

        self._list_host = QWidget()
        self._list_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._list_host.setStyleSheet("background: transparent;")
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(2, 2, 2, 2)
        self._list_layout.setSpacing(max(2, settings.item_spacing))
        self._list_layout.addStretch(1)
        self._scroll.setWidget(self._list_host)
        self._root_layout.addWidget(self._scroll, 1)

        # 底部轻量发弹幕输入框
        self._input_bar = QFrame(self)
        self._input_bar.setObjectName("DanmakuInputBar")
        self._input_bar.setStyleSheet(
            """
            #DanmakuInputBar {
                background-color: rgba(15, 23, 42, 185);
                border: 1px solid rgba(148, 163, 184, 60);
                border-radius: 8px;
            }
            QLineEdit {
                background: transparent; border: none; color: #F8FAFC;
                font-size: 12px; padding: 3px 6px;
            }
            QPushButton {
                background-color: rgba(14, 165, 233, 210); color: #FFFFFF;
                border: none; border-radius: 6px; padding: 3px 9px;
                font-size: 11px; font-weight: bold;
            }
            QPushButton:hover { background-color: rgba(56, 189, 248, 235); }
            QPushButton:disabled { background-color: rgba(71, 85, 105, 160); color: #94A3B8; }
            """
        )
        in_lay = QHBoxLayout(self._input_bar)
        in_lay.setContentsMargins(5, 3, 4, 3)
        in_lay.setSpacing(5)
        self._edit_send = QLineEdit(self._input_bar)
        self._edit_send.setPlaceholderText("发弹幕...（回车发送）")
        self._edit_send.setMaxLength(40)
        self._edit_send.returnPressed.connect(self._on_send_clicked)
        in_lay.addWidget(self._edit_send, 1)

        self._btn_send = QPushButton("发送", self._input_bar)
        self._btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_send.clicked.connect(self._on_send_clicked)
        in_lay.addWidget(self._btn_send)
        self._root_layout.addWidget(self._input_bar)

        self.apply_settings(settings)

    def _keep_above_taskbar(self) -> None:
        if self.isVisible() and not self._dragging and not self._resizing:
            raise_window_topmost(int(self.winId()))

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        raise_window_topmost(int(self.winId()))

    def apply_settings(self, settings: DanmakuSettings) -> None:
        self._settings = settings
        self.setGeometry(settings.x, settings.y, max(220, settings.width), max(140, settings.height))
        self._list_layout.setSpacing(max(2, min(14, settings.item_spacing)))
        self._update_input_bar_visibility()
        self.set_click_through(settings.click_through)
        self._rebuild_visible_items()
        self.update()

    def _on_close_clicked(self) -> None:
        self.hide()
        self.close_requested.emit()

    def _update_input_bar_visibility(self) -> None:
        show_bar = self._settings.show_input_bar and not self._settings.click_through
        self._input_bar.setVisible(show_bar)
        if self._settings.click_through:
            self._top_bar.hide()

    def set_room_id(self, room_id: str) -> None:
        self._current_room_id = room_id.strip()

    def reload_web(self) -> None:
        pass

    def set_click_through(self, enabled: bool) -> None:
        self._settings.click_through = enabled
        if enabled:
            self._hovered = False
            self._dragging = False
            self._resizing = False
        self._update_input_bar_visibility()
        set_window_click_through(int(self.winId()), enabled)
        self.update()

    def set_send_feedback(self, ok: bool, tip: str) -> None:
        self._btn_send.setEnabled(True)
        self._btn_send.setText("发送")
        if ok:
            self._edit_send.clear()
            self._edit_send.setPlaceholderText("弹幕已发送")
        else:
            self._edit_send.setPlaceholderText(tip[:26])
        QTimer.singleShot(2200, lambda: self._edit_send.setPlaceholderText("发弹幕...（回车发送）"))

    def _on_send_clicked(self) -> None:
        text = self._edit_send.text().strip()
        if not text:
            return
        self._btn_send.setEnabled(False)
        self._btn_send.setText("...")
        self.send_danmaku_requested.emit(text)

    def _on_emote_loaded(self, url: str) -> None:
        for w in self._item_widgets:
            w.on_emote_loaded(url)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def clear_messages(self) -> None:
        self._events.clear()
        for w in self._item_widgets:
            self._list_layout.removeWidget(w)
            w.deleteLater()
        self._item_widgets.clear()

    def _should_display(self, ev: DanmakuEvent) -> bool:
        if ev.kind == "gift" and not self._settings.show_gift:
            return False
        return not (ev.kind in ("system", "offline") and not self._settings.show_system)

    def append_event(self, ev: DanmakuEvent) -> None:
        self._events.append(ev)
        max_keep = max(15, self._settings.max_items)
        if len(self._events) > max_keep:
            self._events = self._events[-max_keep:]
        if not self._should_display(ev):
            return
        item = _DanmakuItemWidget(ev, self._settings, self._list_host)
        self._list_layout.addWidget(item)
        self._item_widgets.append(item)
        while len(self._item_widgets) > max_keep:
            old = self._item_widgets.pop(0)
            self._list_layout.removeWidget(old)
            old.deleteLater()
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _rebuild_visible_items(self) -> None:
        for w in self._item_widgets:
            self._list_layout.removeWidget(w)
            w.deleteLater()
        self._item_widgets.clear()
        for ev in self._events:
            if self._should_display(ev):
                item = _DanmakuItemWidget(ev, self._settings, self._list_host)
                self._list_layout.addWidget(item)
                self._item_widgets.append(item)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        sb = self._scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _in_resize_corner(self, pos: QPoint) -> bool:
        return pos.x() >= self.width() - 22 and pos.y() >= self.height() - 22

    def _reposition_top_bar(self) -> None:
        self._top_bar.setGeometry(8, 6, max(120, self.width() - 16), 24)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._reposition_top_bar()

    def _apply_leave_hover(self) -> None:
        if self.underMouse() or self._dragging or self._resizing:
            return
        if self._hovered:
            self._hovered = False
            self._top_bar.hide()
            self.update()

    def enterEvent(self, event) -> None:  # type: ignore[override]
        if not self._settings.click_through:
            self._leave_timer.stop()
            if not self._hovered:
                self._hovered = True
                self._reposition_top_bar()
                self._top_bar.show()
                self._top_bar.raise_()
                self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if not self._dragging and not self._resizing:
            self._leave_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        if self._settings.click_through:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            local = event.position().toPoint()
            if self._in_resize_corner(local):
                self._resizing = True
            else:
                self._dragging = True
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._settings.click_through:
            return
        local = event.position().toPoint()
        if not self._dragging and not self._resizing:
            self.setCursor(
                Qt.CursorShape.SizeFDiagCursor if self._in_resize_corner(local) else Qt.CursorShape.SizeAllCursor
            )
        if self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
        elif self._resizing:
            new_w = max(220, min(1000, local.x() + 6))
            new_h = max(140, min(1000, local.y() + 6))
            self.resize(new_w, new_h)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging or self._resizing:
            self._dragging = False
            self._resizing = False
            g = self.geometry()
            self._settings.x = g.x()
            self._settings.y = g.y()
            self._settings.width = g.width()
            self._settings.height = g.height()
            self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())
            event.accept()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        # 显式清屏为全透明，100% 杜绝白底/黑底残影
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        bg_alpha = 0 if self._settings.theme == "laplace_transparent" else self._settings.bg_alpha
        if bg_alpha > 0:
            rad = max(6, min(18, self._settings.border_radius + 2))
            painter.setBrush(QColor(8, 12, 22, min(200, bg_alpha)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(self.rect(), rad, rad)
        elif not self._settings.click_through:
            # 关键：未锁穿透时铺一层肉眼不可见的 alpha=1 命中层，防止 Windows 将文字空隙视为穿透洞引发边框疯狂抖动与抢焦点！
            painter.fillRect(self.rect(), QColor(0, 0, 0, 1))

        if self._hovered and not self._settings.click_through:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(56, 189, 248, 190), 1.5, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 10, 10)
            painter.setPen(QPen(QColor(56, 189, 248, 220), 2.0))
            painter.drawLine(self.width() - 16, self.height() - 5, self.width() - 5, self.height() - 16)
            painter.drawLine(self.width() - 10, self.height() - 5, self.width() - 5, self.height() - 10)
        painter.end()
