"""B站直播间信息解析、直连拉流（PyAV）与音画同步音频输出。"""

from __future__ import annotations

import collections
import re
import threading
import time
from dataclasses import dataclass

import av
import httpx
import numpy as np

from .base import FramePacket, PreviewFrame, VideoSource

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)


@dataclass
class BiliRoomInfo:
    input_room_id: str
    real_room_id: int
    uid: int
    live_status: int  # 0未开播 1直播中 2轮播中
    title: str
    uname: str
    area_name: str = ""
    face: str = ""

    @property
    def is_live(self) -> bool:
        return self.live_status == 1


def _normalize_image_url(url: str) -> str:
    u = str(url or "").strip()
    if u.startswith("//"):
        return f"https:{u}"
    if u.startswith("http://"):
        return "https://" + u[len("http://") :]
    return u


def _make_headers(cookie: str = "") -> dict[str, str]:
    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": "https://live.bilibili.com/",
        "Origin": "https://live.bilibili.com",
    }
    if cookie.strip():
        headers["Cookie"] = cookie.strip()
    return headers


def fetch_room_info(room_id: str | int, cookie: str = "") -> BiliRoomInfo:
    """获取 B 站直播间真实房间号、开播状态、标题与主播名。"""
    rid = str(room_id).strip()
    if not rid.isdigit():
        raise ValueError(f"无效的 B 站房间号: {room_id}")

    headers = _make_headers(cookie)
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        r1 = client.get(f"https://api.live.bilibili.com/room/v1/Room/room_init?id={rid}")
        r1.raise_for_status()
        j1 = r1.json()
        if j1.get("code") != 0:
            raise RuntimeError(f"获取房间初始化信息失败: {j1.get('message', j1)}")
        d1 = j1["data"]
        real_id = int(d1["room_id"])
        uid = int(d1["uid"])
        live_status = int(d1.get("live_status", 0))

        title = f"房间 {real_id}"
        area_name = ""
        try:
            r2 = client.get(f"https://api.live.bilibili.com/room/v1/Room/get_info?room_id={real_id}")
            j2 = r2.json()
            if j2.get("code") == 0 and j2.get("data"):
                title = str(j2["data"].get("title") or title)
                area_name = str(j2["data"].get("area_name") or "")
                live_status = int(j2["data"].get("live_status", live_status))
        except Exception:
            pass

        uname = f"UID:{uid}"
        face = ""
        try:
            r3 = client.get(f"https://api.live.bilibili.com/live_user/v1/Master/info?uid={uid}")
            j3 = r3.json()
            if j3.get("code") == 0 and j3.get("data", {}).get("info"):
                info3 = j3["data"]["info"]
                uname = str(info3.get("uname") or uname)
                face = _normalize_image_url(str(info3.get("face") or ""))
        except Exception:
            pass

        return BiliRoomInfo(
            input_room_id=rid,
            real_room_id=real_id,
            uid=uid,
            live_status=live_status,
            title=title,
            uname=uname,
            area_name=area_name,
            face=face,
        )


def fetch_stream_urls(real_room_id: int, qn: int = 10000, cookie: str = "") -> list[tuple[str, str]]:
    """获取 B 站直播流候选列表，返回 [(描述, url), ...]，优先低延迟 FLV。"""
    headers = _make_headers(cookie)
    params = {
        "room_id": real_room_id,
        "protocol": "0,1",
        "format": "0,1,2",
        "codec": "0,1",
        "qn": qn,
        "platform": "web",
        "ptype": 8,
        "dolby": 5,
        "panorama": 1,
    }
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        resp = client.get(
            "https://api.live.bilibili.com/xlive/web-room/v2/index/getRoomPlayInfo",
            params=params,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != 0:
            raise RuntimeError(f"获取直播流地址失败: {data.get('message', data)}")

        playurl_info = (data.get("data") or {}).get("playurl_info") or {}
        playurl = playurl_info.get("playurl") or {}
        streams = playurl.get("stream") or []

        candidates: list[tuple[int, str, str]] = []
        for s in streams:
            proto = s.get("protocol_name", "")
            for fmt in s.get("format") or []:
                fmt_name = fmt.get("format_name", "")
                for codec in fmt.get("codec") or []:
                    codec_name = codec.get("codec_name", "")
                    base_url = codec.get("base_url", "")
                    cur_qn = codec.get("current_qn", qn)
                    # 优先级：http_stream flv avc > http_hls fmp4/ts > hevc
                    prio = 100
                    if proto == "http_stream" and fmt_name == "flv":
                        prio = 10
                    elif proto == "http_hls" and fmt_name == "fmp4":
                        prio = 20
                    elif proto == "http_hls" and fmt_name == "ts":
                        prio = 30
                    if codec_name == "hevc":
                        prio += 5
                    for idx, info in enumerate(codec.get("url_info") or []):
                        host = info.get("host", "")
                        extra = info.get("extra", "")
                        if host and base_url:
                            full_url = f"{host}{base_url}{extra}"
                            desc = f"{proto}/{fmt_name}/{codec_name} qn={cur_qn} #{idx + 1}"
                            candidates.append((prio + idx, desc, full_url))

        candidates.sort(key=lambda x: x[0])
        return [(desc, url) for _, desc, url in candidates]


_HTML_TAG_RE = re.compile(r"<[^>]+>")


def generate_bilibili_qr_login() -> tuple[str, str]:
    """申请 B 站官方 Web 扫码登录二维码，返回 (qr_url, qrcode_key)。"""
    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": "https://www.bilibili.com/",
    }
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        r = client.get("https://passport.bilibili.com/x/passport-login/web/qrcode/generate")
        r.raise_for_status()
        j = r.json()
        if j.get("code") != 0:
            raise RuntimeError(f"生成二维码失败: {j.get('message', j)}")
        d = j.get("data") or {}
        url = str(d.get("url") or "")
        key = str(d.get("qrcode_key") or "")
        if not url or not key:
            raise RuntimeError("B 站返回了空的二维码数据")
        return url, key


def poll_bilibili_qr_login(qrcode_key: str) -> tuple[int, str, str]:
    """轮询 B 站扫码登录状态，返回 (code, message, cookie_str)。

    常见 code:
      0     - 登录成功（此时返回完整 Cookie 字符串）
      86101 - 等待扫码
      86090 - 已扫码，等待手机端确认
      86038 - 二维码已失效
    """
    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": "https://www.bilibili.com/",
    }
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        r = client.get(
            "https://passport.bilibili.com/x/passport-login/web/qrcode/poll",
            params={"qrcode_key": qrcode_key},
        )
        r.raise_for_status()
        j = r.json()
        if j.get("code") != 0:
            return -1, str(j.get("message") or "轮询失败"), ""
        d = j.get("data") or {}
        st_code = int(d.get("code", -1))
        st_msg = str(d.get("message") or "")
        if st_code != 0:
            return st_code, st_msg, ""

        # 提取所有登录态 Cookie，并额外访问一次 live.bilibili.com 补全 buvid3 等风控 Cookie
        cookies_map: dict[str, str] = {}
        for k, v in client.cookies.items():
            cookies_map[str(k)] = str(v)
        try:
            client.get("https://api.bilibili.com/x/frontend/finger/spi")
            for k, v in client.cookies.items():
                cookies_map[str(k)] = str(v)
        except Exception:
            pass
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies_map.items() if k and v)
        return 0, "登录成功", cookie_str


_CACHED_BUVID: tuple[str, str] | None = None


def _ensure_buvid_cookie(client: httpx.Client, cookie: str) -> str:
    """确保请求 Cookie 包含 buvid3/buvid4，避免 B 站搜索接口触发 412 风控。"""
    global _CACHED_BUVID
    cookie_str = (cookie or "").strip()
    if "buvid3=" in cookie_str:
        return cookie_str
    if _CACHED_BUVID is None:
        try:
            r = client.get("https://api.bilibili.com/x/frontend/finger/spi")
            d = (r.json() or {}).get("data") or {}
            b3 = str(d.get("b_3") or "")
            b4 = str(d.get("b_4") or "")
            if b3:
                _CACHED_BUVID = (b3, b4)
        except Exception:
            pass
    if _CACHED_BUVID is not None:
        b3, b4 = _CACHED_BUVID
        extra = [f"buvid3={b3}"]
        if b4:
            extra.append(f"buvid4={b4}")
        return "; ".join(x for x in (cookie_str, *extra) if x)
    return cookie_str


def search_bilibili_live_users(keyword: str, cookie: str = "", limit: int = 20) -> list[dict]:
    """按主播名搜索 B 站直播间，返回 [{'room_id', 'uname', 'is_live', 'area_name', 'uid', 'face'}, ...]。"""
    kw = keyword.strip()
    if not kw:
        return []
    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": "https://search.bilibili.com/",
    }
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        merged_cookie = _ensure_buvid_cookie(client, cookie)
        req_headers = {"Cookie": merged_cookie} if merged_cookie else {}
        r = client.get(
            "https://api.bilibili.com/x/web-interface/search/type",
            params={"search_type": "live_user", "keyword": kw, "page": 1},
            headers=req_headers,
        )
        r.raise_for_status()
        j = r.json()
        if j.get("code") != 0:
            raise RuntimeError(f"搜索失败: {j.get('message', j)}")
        raw_list = (j.get("data") or {}).get("result") or []
        results: list[dict] = []
        for item in raw_list[: max(1, limit)]:
            rid = str(item.get("roomid") or "").strip()
            if not rid or rid == "0":
                continue
            uname = _HTML_TAG_RE.sub("", str(item.get("uname") or "")).strip()
            is_live = bool(item.get("is_live")) or int(item.get("live_status") or 0) == 1
            results.append(
                {
                    "room_id": rid,
                    "uname": uname or f"房间 {rid}",
                    "uid": int(item.get("uid") or 0),
                    "is_live": is_live,
                    "area_name": str(item.get("cate_name") or item.get("area_name") or ""),
                    "title": _HTML_TAG_RE.sub("", str(item.get("title") or "")).strip(),
                    "face": _normalize_image_url(str(item.get("uface") or item.get("face") or "")),
                }
            )
        # 正在开播的排在前面
        results.sort(key=lambda x: 0 if x["is_live"] else 1)
        return results


def fetch_following_live_users(cookie: str, max_pages: int = 3) -> list[dict]:
    """获取当前已登录 B 站账号关注的主播列表（带头像、昵称、开播状态与标题）。"""
    if not cookie.strip():
        return []
    headers = _make_headers(cookie)
    results: list[dict] = []
    seen: set[str] = set()
    with httpx.Client(headers=headers, timeout=10.0, follow_redirects=True, trust_env=False) as client:
        for page in range(1, max(1, max_pages) + 1):
            r = client.get(
                "https://api.live.bilibili.com/xlive/web-ucenter/user/following",
                params={"page": page, "page_size": 29},
            )
            r.raise_for_status()
            j = r.json()
            if j.get("code") != 0:
                raise RuntimeError(str(j.get("message") or f"code={j.get('code')}"))
            d = j.get("data") or {}
            items = d.get("list") or []
            for item in items:
                rid = str(item.get("roomid") or "").strip()
                if not rid or rid == "0" or rid in seen:
                    continue
                seen.add(rid)
                live_status = int(item.get("live_status") or 0)
                results.append(
                    {
                        "room_id": rid,
                        "uid": int(item.get("uid") or 0),
                        "uname": str(item.get("uname") or f"房间 {rid}").strip(),
                        "title": str(item.get("title") or "").strip(),
                        "area_name": str(item.get("area_name_v2") or item.get("area_name") or "").strip(),
                        "face": _normalize_image_url(str(item.get("face") or "")),
                        "live_status": live_status,
                        "is_live": live_status == 1,
                    }
                )
            total_page = int(d.get("totalPage") or 1)
            if page >= total_page or not items:
                break
    # 直播中优先，其次轮播，其次未开播
    results.sort(key=lambda x: 0 if x["live_status"] == 1 else (1 if x["live_status"] == 2 else 2))
    return results


class _DelayedAudioPlayer:
    """基于连续采样水位的平滑延迟音频播放器：彻底消除 TCP burst 与 GIL 波动导致的爆音/卡顿。"""

    def __init__(self, sample_rate: int = 48000, channels: int = 2) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.enabled = True
        self.volume = 0.8
        self.delay_ms = 60
        self._lock = threading.Lock()
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._head_offset: int = 0
        self._buffered_samples: int = 0
        self._primed: bool = False
        self._underrun_count: int = 0
        self._drop_count: int = 0
        self._stream = None

    def start(self) -> None:
        try:
            import sounddevice as sd

            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                blocksize=2048,
                latency="high",
                callback=self._callback,
            )
            self._stream.start()
        except Exception:
            self._stream = None

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            self._chunks.clear()
            self._head_offset = 0
            self._buffered_samples = 0
            self._primed = False

    def push(self, pcm_stereo_f32: np.ndarray) -> None:
        if self._stream is None or not self.enabled:
            return
        if pcm_stereo_f32.size == 0:
            return
        n_samples = int(pcm_stereo_f32.shape[0])
        if n_samples <= 0:
            return
        with self._lock:
            # 极端异常保护：仅当缓冲超过 6 秒时丢弃最老整块，正常波动绝不暴力截断
            max_cap = int(self.sample_rate * 6.0)
            while self._chunks and (self._buffered_samples + n_samples) > max_cap:
                old = self._chunks.popleft()
                removed = int(old.shape[0]) - self._head_offset
                self._head_offset = 0
                self._buffered_samples = max(0, self._buffered_samples - removed)
                self._drop_count += 1
            self._chunks.append(np.ascontiguousarray(pcm_stereo_f32, dtype=np.float32))
            self._buffered_samples += n_samples

    def _consume_samples_locked(self, count: int) -> None:
        """从队列头部丢弃指定数量的采样（用于极温和微速追齐水位）。"""
        rem = min(count, self._buffered_samples)
        while rem > 0 and self._chunks:
            head = self._chunks[0]
            avail = int(head.shape[0]) - self._head_offset
            if rem >= avail:
                self._chunks.popleft()
                self._head_offset = 0
                self._buffered_samples -= avail
                rem -= avail
            else:
                self._head_offset += rem
                self._buffered_samples -= rem
                rem = 0

    def _callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        outdata.fill(0)
        if not self.enabled:
            return
        target_samples = int(self.sample_rate * max(0.12, min(3.2, self.delay_ms / 1000.0)))
        with self._lock:
            # 起播蓄水阶段：攒够与视频缓冲一致的目标延迟水位后再无缝开播；
            # 若 B 站建连瞬间一次性涌入 3~4 秒初始 GOP 音频包，在静音开播前直接修剪至目标水位，避免开播后再跳帧
            if not self._primed:
                if self._buffered_samples < target_samples:
                    return
                if self._buffered_samples > target_samples + int(self.sample_rate * 0.25):
                    self._consume_samples_locked(self._buffered_samples - target_samples)
                self._primed = True

            # 极端超滞后（> 目标 + 2.2s，如网络卡死后瞬间涌包）才整块追齐并做极短淡入
            if self._buffered_samples > target_samples + int(self.sample_rate * 2.2):
                excess = self._buffered_samples - target_samples
                self._consume_samples_locked(excess)
                self._drop_count += 1
            # 轻度偏高（> 目标 + 0.55s）：每次回调仅微速多消耗 16 采样（~0.8%），听感完全无痕
            elif self._buffered_samples > target_samples + int(self.sample_rate * 0.55):
                self._consume_samples_locked(16)

            if self._buffered_samples == 0:
                self._underrun_count += 1
                self._primed = False
                return

            vol = float(self.volume)
            written = 0
            while written < frames and self._chunks:
                head = self._chunks[0]
                avail = int(head.shape[0]) - self._head_offset
                take = min(frames - written, avail)
                outdata[written : written + take] = head[self._head_offset : self._head_offset + take] * vol
                written += take
                self._head_offset += take
                self._buffered_samples -= take
                if self._head_offset >= int(head.shape[0]):
                    self._chunks.popleft()
                    self._head_offset = 0


class BilibiliStreamSource(VideoSource):
    """B站直播间直连拉流视频源（含自动重连与可选同步音频）。"""

    def __init__(
        self,
        room_id: str,
        qn: int = 10000,
        cookie: str = "",
        enable_audio: bool = True,
        audio_volume: float = 0.8,
        audio_delay_ms: int = 60,
    ) -> None:
        self.room_id = room_id.strip()
        self.qn = qn
        self.cookie = cookie.strip()
        self.room_info: BiliRoomInfo | None = None

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_frame: FramePacket | None = None
        # PTS 自适应匀速抖动缓冲（彻底吸收 B 站 FLV 400~800ms TCP burst，欠载自动重建水位不狂吐）
        self._jitter_buf: collections.deque[tuple[float, FramePacket]] = collections.deque()
        self._pacer_base_pts: float | None = None
        self._pacer_base_wall: float | None = None
        self._pacer_last_pts: float = 0.0
        self._target_buf_sec: float = 0.62
        self._underrun_flag: bool = False
        self._video_jitter_ema_s: float = 0.62  # 实时测量视频在抖动缓冲内的真实停留时长，用于闭环对齐音频
        self._matting_delay_ms: int = max(0, min(2500, audio_delay_ms))
        self._frame_index = 0
        self._status = "未连接"
        self._stream_active = False

        self._audio = _DelayedAudioPlayer(sample_rate=48000, channels=2)
        self._audio.enabled = enable_audio
        self._audio.volume = audio_volume
        self._audio.delay_ms = int(round(self._video_jitter_ema_s * 1000.0)) + self._matting_delay_ms

        # 独立原画 YUV420P 播放器预览缓冲（完全与 AI 抠图解耦，纯媒体 PTS 恒定墙钟直驱 OpenGL VSync）
        self._preview_lock = threading.Lock()
        self._preview_enabled = True
        self._preview_buf: collections.deque[tuple[float, PreviewFrame]] = collections.deque()
        self._preview_base_pts: float | None = None
        self._preview_base_wall: float | None = None
        self._preview_first_push_ts: float | None = None
        self._preview_first_shown = False
        self._preview_underrun = False

    @property
    def has_independent_preview(self) -> bool:
        return True

    def set_preview_enabled(self, enabled: bool) -> None:
        with self._preview_lock:
            self._preview_enabled = bool(enabled)
            if not self._preview_enabled:
                self._preview_buf.clear()
                self._preview_base_pts = None
                self._preview_base_wall = None
                self._preview_first_push_ts = None
                self._preview_first_shown = False
                self._preview_underrun = False

    def pop_preview_frame(self) -> PreviewFrame | None:
        """按独立纯媒体 PTS 恒定墙钟非阻塞弹出 1080p 原画帧，与音频延迟对齐且完全不受 AI 校准波动干扰。"""
        now = time.perf_counter()
        target_delay_s = max(0.45, min(2.2, self._audio.delay_ms / 1000.0))
        with self._preview_lock:
            if not self._preview_buf:
                if self._preview_base_pts is not None:
                    self._preview_underrun = True
                return None

            buf_span = (self._preview_buf[-1][0] - self._preview_buf[0][0]) if len(self._preview_buf) >= 2 else 0.0
            first_age = (now - self._preview_first_push_ts) if self._preview_first_push_ts is not None else 0.0

            # 首次起播：第 1 帧先立刻返回显示（避免切房黑屏等待），再攒够目标水位后按精确 PTS 丝滑起播
            if self._preview_base_pts is None:
                if not self._preview_first_shown:
                    self._preview_first_shown = True
                    return self._preview_buf[0][1]
                need_span = target_delay_s * 0.88
                min_frames = max(6, int(need_span * 18))
                if (buf_span < need_span or len(self._preview_buf) < min_frames) and first_age < (
                    target_delay_s + 0.55
                ):
                    return None
                first_pts, first_pf = self._preview_buf.popleft()
                self._preview_base_pts = first_pts
                self._preview_base_wall = now
                self._preview_underrun = False
                return first_pf

            if self._preview_underrun:
                next_pts, next_pf = self._preview_buf.popleft()
                self._preview_base_pts = next_pts
                self._preview_base_wall = now
                self._preview_underrun = False
                return next_pf

            assert self._preview_base_wall is not None
            # 仅当网络抖动造成缓冲比目标高出 0.7s 以上时平滑裁剪旧帧
            if buf_span > target_delay_s + 0.70:
                keep_from = self._preview_buf[-1][0] - target_delay_s
                while len(self._preview_buf) > 2 and self._preview_buf[0][0] < keep_from:
                    drop_pts, _ = self._preview_buf.popleft()
                    self._preview_base_pts = drop_pts
                    self._preview_base_wall = now

            # 弹出所有已到点帧中的最新一帧，避免极罕见阻塞后慢放追赶
            chosen: PreviewFrame | None = None
            while self._preview_buf:
                next_pts, next_pf = self._preview_buf[0]
                pts_delta = next_pts - self._preview_base_pts
                if pts_delta < -0.5 or pts_delta > 2.5:
                    self._preview_base_pts = next_pts
                    self._preview_base_wall = now
                    pts_delta = 0.0
                due_wall = self._preview_base_wall + pts_delta
                # 极温和无感漂移校正（仅当水位偏离目标 >0.35s 时每帧 ±0.5ms，人眼零感知且不破坏 VSync 节拍）
                if buf_span > target_delay_s + 0.35:
                    bias = 0.0005
                elif buf_span < max(0.20, target_delay_s - 0.35):
                    bias = -0.0005
                else:
                    bias = 0.0
                if now + bias >= due_wall:
                    self._preview_buf.popleft()
                    self._preview_base_wall -= bias
                    chosen = next_pf
                else:
                    break
            return chosen

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._status = f"正在解析直播间 {self.room_id}..."
        self._audio.start()
        self._thread = threading.Thread(target=self._run_loop, name="BiliStreamWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._stream_active = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._audio.stop()
        with self._frame_lock:
            self._jitter_buf.clear()
            self._latest_frame = None
        with self._preview_lock:
            self._preview_buf.clear()
            self._preview_base_pts = None
            self._preview_base_wall = None
            self._preview_first_push_ts = None
            self._preview_first_shown = False
            self._preview_underrun = False
        self._status = "已停止"

    def get_latest_frame(self) -> FramePacket | None:
        with self._frame_lock:
            return self._latest_frame

    def pop_raw_frame(self) -> FramePacket | None:
        """无二次节拍直接 FIFO 弹出解码帧，交由下游单一权威 PTS 缓冲池统一匀速出帧。"""
        now = time.perf_counter()
        with self._frame_lock:
            if not self._jitter_buf:
                return None
            _pts, pkt = self._jitter_buf.popleft()
            self._pacer_base_pts = None
            self._pacer_base_wall = None
            self._underrun_flag = False
            pkt.timestamp = now
            self._update_audio_sync_from_pkt(now, pkt)
            self._latest_frame = pkt
            return pkt

    def pop_next_frame(self) -> FramePacket | None:
        """按原始媒体 PTS 匀速弹出下一帧，自适应吸收 B 站 400~800ms TCP burst，杜绝欠载恶性循环。"""
        now = time.perf_counter()
        with self._frame_lock:
            if not self._jitter_buf:
                if self._pacer_base_pts is not None:
                    self._underrun_flag = True
                return None

            buf_span = (self._jitter_buf[-1][0] - self._jitter_buf[0][0]) if len(self._jitter_buf) >= 2 else 0.0

            # 首次启动或网络剧烈波动欠载后：先攒够安全水位再匀速放出，绝不瞬间吐光导致再次断档！
            if self._pacer_base_pts is None:
                if buf_span < self._target_buf_sec and (now - self._jitter_buf[0][1].timestamp) < (
                    self._target_buf_sec + 0.35
                ):
                    return None
                first_pts, first_pkt = self._jitter_buf.popleft()
                self._pacer_base_pts = first_pts
                self._pacer_base_wall = now
                self._underrun_flag = False
                first_pkt.timestamp = now
                self._update_audio_sync_from_pkt(now, first_pkt)
                self._latest_frame = first_pkt
                return first_pkt

            if self._underrun_flag:
                # 欠载恢复：不强行冻结画面，立刻放出新帧并温和抬升目标水位，靠下方微慢放无感蓄回缓冲！
                self._target_buf_sec = min(1.05, self._target_buf_sec + 0.12)
                next_pts, next_pkt = self._jitter_buf.popleft()
                self._pacer_base_pts = next_pts
                self._pacer_base_wall = now
                self._underrun_flag = False
                next_pkt.timestamp = now
                self._update_audio_sync_from_pkt(now, next_pkt)
                self._latest_frame = next_pkt
                return next_pkt

            assert self._pacer_base_wall is not None
            # 仅当缓冲时长明显超过安全上限（目标水位 + 0.9s）时，平滑丢弃最旧帧并保留完整安全水位
            max_span = max(1.4, self._target_buf_sec + 0.9)
            if buf_span > max_span:
                target_pts = self._jitter_buf[-1][0] - self._target_buf_sec
                while len(self._jitter_buf) > 2 and self._jitter_buf[0][0] < target_pts:
                    drop_pts, _ = self._jitter_buf.popleft()
                    self._pacer_base_pts = drop_pts
                    self._pacer_base_wall = now

            next_pts, next_pkt = self._jitter_buf[0]
            # 防止异常 PTS 跳变
            pts_delta = next_pts - self._pacer_base_pts
            if pts_delta < -0.5 or pts_delta > 2.5:
                self._pacer_base_pts = next_pts
                self._pacer_base_wall = now
                pts_delta = 0.0

            due_wall = self._pacer_base_wall + pts_delta
            # 水位偏高时极温和追帧 (+3ms)，水位偏低时极温和慢放 (-3ms) 无感蓄水！
            if buf_span > self._target_buf_sec + 0.30:
                bias = 0.003
            elif buf_span < self._target_buf_sec * 0.70:
                bias = -0.003
            else:
                bias = 0.0
            if now + bias >= due_wall:
                self._jitter_buf.popleft()
                self._pacer_base_wall -= bias
                next_pkt.timestamp = now
                self._update_audio_sync_from_pkt(now, next_pkt)
                self._latest_frame = next_pkt
                return next_pkt
            return None

    def _update_audio_sync_from_pkt(self, now: float, pkt: FramePacket) -> None:
        """闭环测量视频在抖动缓冲内的真实延迟，自动叠加到音频延迟，确保音画真正严丝合缝！"""
        if pkt.decode_ts > 0.0:
            jitter_s = max(0.0, min(2.0, now - pkt.decode_ts))
            self._video_jitter_ema_s = self._video_jitter_ema_s * 0.92 + jitter_s * 0.08
            self._audio.delay_ms = max(
                0, min(3500, int(round(self._video_jitter_ema_s * 1000.0)) + self._matting_delay_ms)
            )

    @property
    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    @property
    def is_stream_active(self) -> bool:
        return self._stream_active and self.is_running

    @property
    def status_text(self) -> str:
        return self._status

    def set_audio_options(self, enabled: bool, volume: float, delay_ms: int) -> None:
        self._audio.enabled = enabled
        self._audio.volume = max(0.0, min(1.5, volume))
        self._matting_delay_ms = max(0, min(2500, delay_ms))
        self._audio.delay_ms = max(0, min(3500, int(round(self._video_jitter_ema_s * 1000.0)) + self._matting_delay_ms))

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                info = fetch_room_info(self.room_id, self.cookie)
                self.room_info = info
                if not info.is_live:
                    self._status = f"[{info.uname}] 当前未开播 (状态={info.live_status})，5秒后重试..."
                    self._stop_event.wait(5.0)
                    continue

                urls = fetch_stream_urls(info.real_room_id, self.qn, self.cookie)
                if not urls:
                    self._status = f"[{info.uname}] 未获取到可用直播流，5秒后重试..."
                    self._stop_event.wait(5.0)
                    continue

                connected = False
                for desc, url in urls[:4]:
                    if self._stop_event.is_set():
                        return
                    self._status = f"连接 [{info.uname}] {desc}..."
                    if self._decode_stream(info, desc, url):
                        connected = True
                        break

                if not connected and not self._stop_event.is_set():
                    self._status = "所有流节点连接失败，3秒后重试..."
                    self._stop_event.wait(3.0)
            except Exception as exc:
                self._status = f"拉流异常: {exc}，4秒后重试..."
                self._stop_event.wait(4.0)

    def _decode_stream(self, info: BiliRoomInfo, desc: str, url: str) -> bool:
        hdr_lines = [
            f"User-Agent: {DEFAULT_UA}",
            "Referer: https://live.bilibili.com/",
        ]
        if self.cookie:
            hdr_lines.append(f"Cookie: {self.cookie}")
        options = {
            "headers": "\r\n".join(hdr_lines) + "\r\n",
            "rw_timeout": "8000000",
            "fflags": "nobuffer",
            "flags": "low_delay",
            "probesize": "524288",
            "analyzeduration": "500000",
        }
        container = None
        try:
            container = av.open(url, options=options, timeout=10.0)
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            a_stream = next((s for s in container.streams if s.type == "audio"), None)
            if v_stream is None:
                return False
            v_stream.codec_context.thread_type = "AUTO"
            resampler = av.AudioResampler(format="flt", layout="stereo", rate=48000) if a_stream else None

            self._status = f"直播中 [{info.uname}] {info.title} ({desc})"
            self._stream_active = True
            streams_to_demux = [s for s in (v_stream, a_stream) if s is not None]
            v_tb = float(v_stream.time_base) if v_stream.time_base else (1.0 / 1000.0)
            est_fps = float(v_stream.average_rate) if v_stream.average_rate else 30.0
            est_fps = max(15.0, min(60.0, est_fps))
            with self._frame_lock:
                self._jitter_buf.clear()
                self._pacer_base_pts = None
                self._pacer_base_wall = None
                self._pacer_last_pts = 0.0
                self._target_buf_sec = 0.62
                self._underrun_flag = False
            with self._preview_lock:
                self._preview_buf.clear()
                self._preview_base_pts = None
                self._preview_base_wall = None
                self._preview_first_push_ts = None
                self._preview_first_shown = False
                self._preview_underrun = False

            for packet in container.demux(streams_to_demux):
                if self._stop_event.is_set():
                    return True
                if packet.dts is None:
                    continue
                if packet.stream.type == "video":
                    for frame in packet.decode():
                        bgr = frame.to_ndarray(format="bgr24")
                        self._frame_index += 1
                        if frame.pts is not None:
                            pts_sec = float(frame.pts) * v_tb
                        else:
                            pts_sec = self._pacer_last_pts + (1.0 / est_fps)
                        self._pacer_last_pts = pts_sec
                        dec_now = time.perf_counter()

                        # 独立原画 YUV420P 预览帧入队（仅在控制台可见时抓取，零 swscale 开销，~0.1ms/帧）
                        if self._preview_enabled:
                            fw, fh = int(frame.width), int(frame.height)
                            full_range = int(getattr(frame, "color_range", 0) or 0) == 2
                            cs = int(getattr(frame, "colorspace", 2) or 2)
                            bt709 = (cs == 1) or (cs == 2 and fh >= 720)
                            if fw > 0 and fh > 0 and (fw % 2 == 0) and (fh % 2 == 0):
                                yuv = frame.to_ndarray(format="yuv420p")
                                pf = PreviewFrame(
                                    width=fw,
                                    height=fh,
                                    pts_sec=pts_sec,
                                    yuv420p=yuv,
                                    full_range=full_range,
                                    bt709=bt709,
                                )
                            else:
                                pf = PreviewFrame(width=fw, height=fh, pts_sec=pts_sec, bgr=bgr)
                            with self._preview_lock:
                                if self._preview_enabled:
                                    if len(self._preview_buf) >= 170:
                                        self._preview_buf.popleft()
                                    if self._preview_first_push_ts is None:
                                        self._preview_first_push_ts = dec_now
                                    self._preview_buf.append((pts_sec, pf))

                        pkt = FramePacket(
                            bgr=bgr,
                            timestamp=dec_now,
                            frame_index=self._frame_index,
                            pts_sec=pts_sec,
                            decode_ts=dec_now,
                        )
                        with self._frame_lock:
                            self._latest_frame = pkt
                            # 收紧抖动缓冲上限至 75 帧（1.25s@60fps / 2.5s@30fps），节省 ~650MB 1080p 内存
                            if len(self._jitter_buf) >= 75:
                                self._jitter_buf.popleft()
                            self._jitter_buf.append((pts_sec, pkt))
                elif packet.stream.type == "audio" and resampler is not None and self._audio.enabled:
                    for aframe in packet.decode():
                        for rframe in resampler.resample(aframe):
                            arr = rframe.to_ndarray()
                            # interleaved float32 -> (N, 2)
                            if arr.ndim == 2 and arr.shape[0] == 1:
                                pcm = arr.reshape(-1, 2).astype(np.float32, copy=False)
                            elif arr.ndim == 2 and arr.shape[0] == 2:
                                pcm = arr.T.astype(np.float32, copy=False)
                            else:
                                pcm = arr.reshape(-1, 2).astype(np.float32, copy=False)
                            self._audio.push(pcm)
            return True
        except Exception as exc:
            self._status = f"流中断 ({desc}): {exc}"
            return False
        finally:
            self._stream_active = False
            with self._frame_lock:
                self._jitter_buf.clear()
                self._latest_frame = None
                self._pacer_base_pts = None
                self._pacer_base_wall = None
            with self._preview_lock:
                self._preview_buf.clear()
                self._preview_base_pts = None
                self._preview_base_wall = None
                self._preview_first_push_ts = None
                self._preview_first_shown = False
                self._preview_underrun = False
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
