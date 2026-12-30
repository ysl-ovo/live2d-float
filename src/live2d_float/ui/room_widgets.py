"""关注主播横向卡片栏、异步圆形头像缓存与内联搜索下拉浮层。"""

from __future__ import annotations

import concurrent.futures
import threading

import httpx
from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..sources import fetch_following_live_users, search_bilibili_live_users

_AVATAR_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
    ),
    "Referer": "https://live.bilibili.com/",
}


def make_circle_avatar(src: QPixmap, size: int, dpr: float = 2.0, dimmed: bool = False) -> QPixmap:
    """将方图抗锯齿裁切为高清圆形头像。"""
    px = max(16, int(round(size * dpr)))
    out = QPixmap(px, px)
    out.fill(Qt.GlobalColor.transparent)
    scaled = src.scaled(
        px,
        px,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    sx = max(0, (scaled.width() - px) // 2)
    sy = max(0, (scaled.height() - px) // 2)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    path = QPainterPath()
    path.addEllipse(QRectF(0.0, 0.0, float(px), float(px)))
    p.setClipPath(path)
    if dimmed:
        p.setOpacity(0.58)
    p.drawPixmap(0, 0, scaled, sx, sy, px, px)
    p.end()
    out.setDevicePixelRatio(dpr)
    return out


def make_fallback_avatar(name: str, size: int, dpr: float = 2.0) -> QPixmap:
    """头像下载完成前的简洁首字圆形占位图。"""
    px = max(16, int(round(size * dpr)))
    out = QPixmap(px, px)
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    palette = (
        QColor("#1E3A5F"),
        QColor("#1E3A4C"),
        QColor("#2D2A54"),
        QColor("#1F3E3A"),
        QColor("#3D2B4C"),
    )
    ch = (name.strip()[:1] or "B").upper()
    bg = palette[ord(ch) % len(palette)]
    p.setBrush(bg)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QRectF(0.0, 0.0, float(px), float(px)))
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(int(px * 0.44))
    font.setWeight(QFont.Weight.DemiBold)
    p.setFont(font)
    p.setPen(QColor("#CBD5E1"))
    p.drawText(QRectF(0.0, 0.0, float(px), float(px)), Qt.AlignmentFlag.AlignCenter, ch)
    p.end()
    out.setDevicePixelRatio(dpr)
    return out


class AvatarCache(QObject):
    """线程安全的 B 站头像异步加载与内存缓存。"""

    avatar_ready = Signal(str)  # normalized url

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._raw_images: dict[str, QImage] = {}
        self._inflight: set[str] = set()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="AvatarFetch")

    def get_pixmap(self, url: str) -> QPixmap | None:
        u = (url or "").strip()
        if not u:
            return None
        with self._lock:
            img = self._raw_images.get(u)
            if img is not None:
                return QPixmap.fromImage(img)
            if u in self._inflight:
                return None
            self._inflight.add(u)
        self._pool.submit(self._download, u)
        return None

    def _download(self, url: str) -> None:
        # 优先拉取 B 站 96x96 轻量缩略图，失败回退原图
        candidates = [f"{url}@96w_96h_1c.webp", url] if "hdslb.com" in url and "@" not in url else [url]
        loaded: QImage | None = None
        try:
            with httpx.Client(headers=_AVATAR_HEADERS, timeout=6.0, follow_redirects=True, trust_env=False) as client:
                for cand in candidates:
                    try:
                        r = client.get(cand)
                        if r.status_code == 200 and r.content:
                            img = QImage.fromData(r.content)
                            if not img.isNull():
                                loaded = img
                                break
                    except Exception:
                        continue
        except Exception:
            loaded = None
        with self._lock:
            self._inflight.discard(url)
            if loaded is not None:
                self._raw_images[url] = loaded
        if loaded is not None:
            self.avatar_ready.emit(url)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class AvatarBadgeWidget(QWidget):
    """带开播状态小圆点的圆形头像控件。"""

    def __init__(
        self,
        size: int = 32,
        live_status: int = 0,
        fallback_name: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._size = size
        self._live_status = live_status
        self._fallback_name = fallback_name
        self._raw_pix: QPixmap | None = None
        self._circle_pix: QPixmap | None = None
        self.setFixedSize(size + 2, size + 2)

    def set_raw_pixmap(self, pix: QPixmap | None) -> None:
        self._raw_pix = pix
        self._circle_pix = None
        self.update()

    def set_live_status(self, status: int) -> None:
        if self._live_status != status:
            self._live_status = status
            self._circle_pix = None
            self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._circle_pix is None:
            if self._raw_pix is not None and not self._raw_pix.isNull():
                self._circle_pix = make_circle_avatar(
                    self._raw_pix, self._size, dpr=dpr, dimmed=(self._live_status == 0)
                )
            else:
                self._circle_pix = make_fallback_avatar(self._fallback_name, self._size, dpr=dpr)

        p.drawPixmap(1, 1, self._circle_pix)

        # 直播中描边 + 状态小圆点
        if self._live_status == 1:
            p.setPen(QPen(QColor("#22C55E"), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(1.0, 1.0, float(self._size), float(self._size)))
            dot_r = 4.2
            cx = self._size - 2.2
            cy = self._size - 2.2
            p.setPen(QPen(QColor("#121824"), 1.8))
            p.setBrush(QColor("#22C55E"))
            p.drawEllipse(QPoint(int(round(cx)), int(round(cy))), int(round(dot_r)), int(round(dot_r)))
        elif self._live_status == 2:
            dot_r = 3.8
            cx = self._size - 2.2
            cy = self._size - 2.2
            p.setPen(QPen(QColor("#121824"), 1.6))
            p.setBrush(QColor("#F59E0B"))
            p.drawEllipse(QPoint(int(round(cx)), int(round(cy))), int(round(dot_r)), int(round(dot_r)))
        p.end()


class _FollowingCard(QFrame):
    """单个关注主播紧凑卡片：圆形头像 + 主播名 + 状态，单击直连。"""

    clicked = Signal(str)

    def __init__(self, item: dict, avatars: AvatarCache, active: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.room_id = str(item.get("room_id", ""))
        self.face_url = str(item.get("face", ""))
        self._live_status = int(item.get("live_status", 0))
        uname = str(item.get("uname", f"房间 {self.room_id}"))
        title = str(item.get("title", ""))
        area = str(item.get("area_name", ""))

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(46)
        self.setMinimumWidth(116)
        self.setMaximumWidth(176)
        self.set_active(active)

        status_txt = "直播中" if self._live_status == 1 else ("轮播中" if self._live_status == 2 else "未开播")
        tip_lines = [f"{uname} · {status_txt}"]
        if title:
            tip_lines.append(title)
        tip_lines.append(f"房间 {self.room_id}" + (f" · {area}" if area else ""))
        self.setToolTip("\n".join(tip_lines))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 5, 10, 5)
        lay.setSpacing(8)

        self.avatar = AvatarBadgeWidget(size=32, live_status=self._live_status, fallback_name=uname)
        pix = avatars.get_pixmap(self.face_url)
        if pix is not None:
            self.avatar.set_raw_pixmap(pix)
        lay.addWidget(self.avatar)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)

        lbl_name = QLabel()
        name_color = "#F1F5F9" if self._live_status == 1 else "#94A3B8"
        lbl_name.setStyleSheet(f"color: {name_color}; font-size: 12px; font-weight: 600;")
        lbl_name.setFixedWidth(96)
        name_font = QFont("Microsoft YaHei UI")
        name_font.setPixelSize(12)
        name_font.setWeight(QFont.Weight.DemiBold)
        lbl_name.setFont(name_font)
        lbl_name.setText(lbl_name.fontMetrics().elidedText(uname, Qt.TextElideMode.ElideRight, 94))
        text_col.addWidget(lbl_name)

        sub_txt = title if (self._live_status == 1 and title) else status_txt
        sub_color = "#4ADE80" if self._live_status == 1 else ("#FBBF24" if self._live_status == 2 else "#64748B")
        lbl_sub = QLabel()
        lbl_sub.setStyleSheet(f"color: {sub_color}; font-size: 11px;")
        lbl_sub.setFixedWidth(96)
        sub_font = QFont("Microsoft YaHei UI")
        sub_font.setPixelSize(11)
        lbl_sub.setFont(sub_font)
        lbl_sub.setText(lbl_sub.fontMetrics().elidedText(sub_txt, Qt.TextElideMode.ElideRight, 94))
        text_col.addWidget(lbl_sub)

        lay.addLayout(text_col, 1)

    def set_active(self, active: bool) -> None:
        self.setObjectName("FollowCardActive" if active else "FollowCard")
        self.style().unpolish(self)
        self.style().polish(self)

    def update_avatar(self, pix: QPixmap) -> None:
        self.avatar.set_raw_pixmap(pix)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.room_id)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _HWheelScrollArea(QScrollArea):
    """支持鼠标滚轮直接横向滚动的轻量滚动容器。"""

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        delta = event.angleDelta().y() or event.angleDelta().x()
        bar = self.horizontalScrollBar()
        if bar is not None and bar.maximum() > 0:
            bar.setValue(bar.value() - int(delta * 0.7))
            event.accept()
            return
        super().wheelEvent(event)


class FollowingBar(QFrame):
    """主界面内置「关注的主播」横向卡片栏：显示账号关注主播头像、昵称与开播状态，单击直连。"""

    room_selected = Signal(str)
    login_requested = Signal()
    _loaded = Signal(list, str)

    def __init__(self, avatars: AvatarCache, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CardFrame")
        self.setFixedHeight(64)
        self._avatars = avatars
        self._cookie = ""
        self._active_room_id = ""
        self._items: list[dict] = []
        self._cards: list[_FollowingCard] = []
        self._loading = False

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 8, 10, 8)
        root.setSpacing(10)

        # 左侧紧凑标签区
        left_box = QVBoxLayout()
        left_box.setContentsMargins(0, 0, 0, 0)
        left_box.setSpacing(2)
        lbl_title = QLabel("关注主播")
        lbl_title.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600;")
        self.lbl_count = QLabel("未登录")
        self.lbl_count.setStyleSheet("color: #64748B; font-size: 11px;")
        left_box.addWidget(lbl_title)
        left_box.addWidget(self.lbl_count)
        left_box.addStretch(1)
        root.addLayout(left_box)

        sep = QFrame()
        sep.setFixedSize(1, 32)
        sep.setStyleSheet("background-color: #1E293B;")
        root.addWidget(sep)

        # 中间横向滚动卡片区
        self._scroll = _HWheelScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._container = QWidget()
        self._row = QHBoxLayout(self._container)
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(8)
        self._row.addStretch(1)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, 1)

        # 右侧刷新 / 登录操作
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.setObjectName("GhostBtn")
        self.btn_refresh.setFixedHeight(28)
        self.btn_refresh.setToolTip("刷新 B 站关注主播开播状态")
        self.btn_refresh.clicked.connect(self.refresh)
        root.addWidget(self.btn_refresh)

        self._loaded.connect(self._on_loaded)
        self._avatars.avatar_ready.connect(self._on_avatar_ready)

        # 每 90 秒静默刷新开播状态
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(90_000)
        self._auto_timer.timeout.connect(self.refresh)
        self._auto_timer.start()

        self._render_empty_state()

    def set_cookie(self, cookie: str, trigger_refresh: bool = True) -> None:
        self._cookie = (cookie or "").strip()
        if trigger_refresh:
            self.refresh()

    def set_active_room(self, room_id: str) -> None:
        self._active_room_id = str(room_id or "").strip()
        for card in self._cards:
            card.set_active(bool(self._active_room_id and card.room_id == self._active_room_id))

    def refresh(self) -> None:
        if not self._cookie:
            self._items = []
            self._render_empty_state()
            return
        if self._loading:
            return
        self._loading = True
        self.btn_refresh.setEnabled(False)
        if not self._items:
            self.lbl_count.setText("同步中…")
        cookie = self._cookie

        def _job() -> None:
            try:
                rows = fetch_following_live_users(cookie, max_pages=3)
                self._loaded.emit(rows, "")
            except Exception as exc:
                self._loaded.emit([], str(exc))

        threading.Thread(target=_job, name="BiliFetchFollowing", daemon=True).start()

    def _clear_row(self) -> None:
        self._cards.clear()
        while self._row.count():
            item = self._row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _render_empty_state(self, err: str = "") -> None:
        self._clear_row()
        if not self._cookie:
            self.lbl_count.setText("未登录")
            self.btn_refresh.setVisible(False)
            tip = QLabel("扫码登录 B 站账号后，自动在此显示你关注的主播与开播状态")
            tip.setStyleSheet("color: #64748B; font-size: 12px;")
            btn_login = QPushButton("扫码登录")
            btn_login.setObjectName("PrimaryBtn")
            btn_login.setFixedHeight(28)
            btn_login.clicked.connect(self.login_requested.emit)
            self._row.addWidget(tip)
            self._row.addSpacing(8)
            self._row.addWidget(btn_login)
            self._row.addStretch(1)
            return

        self.btn_refresh.setVisible(True)
        if err:
            self.lbl_count.setText("同步失败")
            msg = QLabel(f"获取关注列表失败（{err[:40]}），请检查 Cookie 或重新扫码登录")
            msg.setStyleSheet("color: #F59E0B; font-size: 12px;")
            self._row.addWidget(msg)
            self._row.addStretch(1)
        else:
            self.lbl_count.setText("0 位关注")
            msg = QLabel("当前账号暂无关注的直播间主播")
            msg.setStyleSheet("color: #64748B; font-size: 12px;")
            self._row.addWidget(msg)
            self._row.addStretch(1)

    def _on_loaded(self, rows: list, err: str) -> None:
        self._loading = False
        self.btn_refresh.setEnabled(True)
        if err and not self._items:
            self._render_empty_state(err)
            return
        if not err:
            self._items = rows
        if not self._items:
            self._render_empty_state()
            return

        self.btn_refresh.setVisible(True)
        live_cnt = sum(1 for x in self._items if x.get("is_live"))
        if live_cnt > 0:
            self.lbl_count.setText(f"{live_cnt} 直播中")
            self.lbl_count.setStyleSheet("color: #4ADE80; font-size: 11px; font-weight: 600;")
        else:
            self.lbl_count.setText(f"共 {len(self._items)} 位")
            self.lbl_count.setStyleSheet("color: #64748B; font-size: 11px;")

        self._clear_row()
        for item in self._items:
            rid = str(item.get("room_id", ""))
            card = _FollowingCard(item, self._avatars, active=(rid == self._active_room_id))
            card.clicked.connect(self.room_selected.emit)
            self._cards.append(card)
            self._row.addWidget(card)
        self._row.addStretch(1)

    def _on_avatar_ready(self, url: str) -> None:
        pix = self._avatars.get_pixmap(url)
        if pix is None:
            return
        for card in self._cards:
            if card.face_url == url:
                card.update_avatar(pix)


class _SearchResultRow(QFrame):
    """下拉浮层单条结果行（圆形头像 + 主播名 + 状态徽章 + 房间号）。"""

    clicked = Signal(dict)

    def __init__(self, item: dict, avatars: AvatarCache, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.item_data = item
        self.face_url = str(item.get("face", ""))
        self.setObjectName("SearchRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(48)

        rid = str(item.get("room_id", ""))
        uname = str(item.get("uname", f"房间 {rid}"))
        is_live = bool(item.get("is_live"))
        area = str(item.get("area_name", ""))
        title = str(item.get("title", ""))
        live_status = 1 if is_live else 0

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)

        self.avatar = AvatarBadgeWidget(size=30, live_status=live_status, fallback_name=uname)
        pix = avatars.get_pixmap(self.face_url)
        if pix is not None:
            self.avatar.set_raw_pixmap(pix)
        lay.addWidget(self.avatar)

        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(1)
        top_r = QHBoxLayout()
        top_r.setContentsMargins(0, 0, 0, 0)
        top_r.setSpacing(6)
        lbl_name = QLabel(uname)
        lbl_name.setStyleSheet("color: #F8FAFC; font-size: 13px; font-weight: 600;")
        top_r.addWidget(lbl_name)
        if is_live:
            badge = QLabel("直播中")
            badge.setStyleSheet(
                "background-color: rgba(34, 197, 94, 0.16); color: #4ADE80; "
                "border: 1px solid rgba(34, 197, 94, 0.35); border-radius: 6px; "
                "padding: 0px 6px; font-size: 10px; font-weight: 600;"
            )
            top_r.addWidget(badge)
        top_r.addStretch(1)
        col.addLayout(top_r)

        meta_parts = [f"房间 {rid}"]
        if area:
            meta_parts.append(area)
        if title:
            meta_parts.append(title[:24] + ("…" if len(title) > 24 else ""))
        lbl_meta = QLabel(" · ".join(meta_parts))
        lbl_meta.setStyleSheet("color: #64748B; font-size: 11px;")
        col.addWidget(lbl_meta)
        lay.addLayout(col, 1)

    def set_selected(self, selected: bool) -> None:
        self.setObjectName("SearchRowSelected" if selected else "SearchRow")
        self.style().unpolish(self)
        self.style().polish(self)

    def update_avatar(self, pix: QPixmap) -> None:
        self.avatar.set_raw_pixmap(pix)

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self.item_data)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class RoomSearchPopup(QFrame):
    """锚定在顶部输入框正下方的内联实时搜索 / 最近看过下拉浮层（不抢占输入焦点）。"""

    room_chosen = Signal(dict)  # {'room_id', 'uname', 'title', 'face', ...}
    clear_recent_requested = Signal()
    _search_done = Signal(int, list, str)

    def __init__(self, parent: QWidget, anchor: QWidget, avatars: AvatarCache) -> None:
        super().__init__(parent)
        self.setObjectName("SearchPopup")
        self._anchor = anchor
        self._avatars = avatars
        self._rows: list[_SearchResultRow] = []
        self._selected_idx = -1
        self._req_seq = 0

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(0, 0, 0, 150))
        self.setGraphicsEffect(shadow)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(4, 0, 4, 0)
        self.lbl_header = QLabel("搜索主播")
        self.lbl_header.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        self.btn_clear_recent = QPushButton("清空")
        self.btn_clear_recent.setObjectName("GhostBtn")
        self.btn_clear_recent.setFixedHeight(22)
        self.btn_clear_recent.setVisible(False)
        self.btn_clear_recent.clicked.connect(self._on_clear_recent)
        hdr.addWidget(self.lbl_header)
        hdr.addStretch(1)
        hdr.addWidget(self.btn_clear_recent)
        root.addLayout(hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_host = QWidget()
        self._list_lay = QVBoxLayout(self._list_host)
        self._list_lay.setContentsMargins(0, 0, 0, 0)
        self._list_lay.setSpacing(2)
        self._scroll.setWidget(self._list_host)
        root.addWidget(self._scroll, 1)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(320)
        self._debounce.timeout.connect(self._fire_pending_search)
        self._pending_kw = ""
        self._pending_cookie = ""

        self._search_done.connect(self._on_search_done)
        self._avatars.avatar_ready.connect(self._on_avatar_ready)
        self.hide()

        parent.installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # type: ignore[override]
        if self.isVisible():
            if event.type() == QEvent.Type.Resize:
                self.reposition()
            elif event.type() == QEvent.Type.MouseButtonPress:
                gp = event.globalPosition().toPoint()  # type: ignore[attr-defined]
                in_popup = self.rect().contains(self.mapFromGlobal(gp))
                in_anchor = self._anchor.rect().contains(self._anchor.mapFromGlobal(gp))
                if not in_popup and not in_anchor:
                    self.hide()
        return super().eventFilter(obj, event)

    def reposition(self) -> None:
        p = self.parentWidget()
        if p is None or not self._anchor.isVisible():
            return
        pos = self._anchor.mapTo(p, QPoint(0, self._anchor.height() + 5))
        w = max(360, self._anchor.width())
        max_w = max(260, p.width() - pos.x() - 14)
        w = min(w, max_w)
        n = len(self._rows)
        h = 44 if n == 0 else min(340, 42 + n * 50)
        self.setGeometry(pos.x(), pos.y(), w, h)
        self.raise_()

    def show_recent(self, recent_rooms: list[dict]) -> None:
        self._debounce.stop()
        if not recent_rooms:
            self.hide()
            return
        self.lbl_header.setText("最近看过")
        self.btn_clear_recent.setVisible(True)
        self._populate(recent_rooms[:6])
        self.reposition()
        self.show()

    def schedule_search(self, keyword: str, cookie: str, immediate: bool = False) -> None:
        kw = keyword.strip()
        if not kw or kw.isdigit():
            self._debounce.stop()
            self.hide()
            return
        self._pending_kw = kw
        self._pending_cookie = cookie
        self.btn_clear_recent.setVisible(False)
        if immediate:
            self._debounce.stop()
            self._fire_pending_search()
        else:
            self._debounce.start()

    def _fire_pending_search(self) -> None:
        kw = self._pending_kw
        cookie = self._pending_cookie
        if not kw:
            return
        self._req_seq += 1
        seq = self._req_seq
        self.lbl_header.setText(f"正在搜索「{kw}」…")
        self.btn_clear_recent.setVisible(False)
        if not self.isVisible():
            self._populate([])
            self.reposition()
            self.show()

        def _job() -> None:
            try:
                res = search_bilibili_live_users(kw, cookie=cookie, limit=12)
                self._search_done.emit(seq, res, "")
            except Exception as exc:
                self._search_done.emit(seq, [], str(exc))

        threading.Thread(target=_job, name="BiliInlineSearch", daemon=True).start()

    def _on_search_done(self, seq: int, results: list, err: str) -> None:
        if seq != self._req_seq:
            return
        if err:
            self.lbl_header.setText(f"搜索失败：{err[:36]}")
            self._populate([])
            self.reposition()
            return
        if not results:
            self.lbl_header.setText(f"未找到「{self._pending_kw}」相关直播间")
            self._populate([])
            self.reposition()
            return
        self.lbl_header.setText(f"找到 {len(results)} 位主播 · 点击或回车直连")
        self._populate(results)
        self.reposition()

    def _populate(self, items: list[dict]) -> None:
        self._rows.clear()
        self._selected_idx = -1
        while self._list_lay.count():
            it = self._list_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.deleteLater()
        for row_data in items:
            row = _SearchResultRow(row_data, self._avatars)
            row.clicked.connect(self._on_row_clicked)
            self._rows.append(row)
            self._list_lay.addWidget(row)
        self._list_lay.addStretch(1)
        if self._rows:
            self.set_selected_index(0)

    def set_selected_index(self, idx: int) -> None:
        if not self._rows:
            self._selected_idx = -1
            return
        self._selected_idx = idx % len(self._rows)
        for i, row in enumerate(self._rows):
            row.set_selected(i == self._selected_idx)
        self._scroll.ensureWidgetVisible(self._rows[self._selected_idx], 0, 12)

    def move_selection(self, delta: int) -> bool:
        if not self.isVisible() or not self._rows:
            return False
        self.set_selected_index(self._selected_idx + delta)
        return True

    def activate_selected(self) -> bool:
        if not self.isVisible() or not (0 <= self._selected_idx < len(self._rows)):
            return False
        self._on_row_clicked(self._rows[self._selected_idx].item_data)
        return True

    def _on_row_clicked(self, item: dict) -> None:
        self.hide()
        self.room_chosen.emit(item)

    def _on_clear_recent(self) -> None:
        self.clear_recent_requested.emit()
        self.hide()

    def _on_avatar_ready(self, url: str) -> None:
        pix = self._avatars.get_pixmap(url)
        if pix is None:
            return
        for row in self._rows:
            if row.face_url == url:
                row.update_avatar(pix)
