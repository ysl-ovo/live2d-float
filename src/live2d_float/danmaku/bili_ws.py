"""B站直播间原生 WebSocket 弹幕客户端（支持弹幕、SC、礼物、大航海）。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import struct
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import brotli
import httpx
import websockets

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36"
)

MIXIN_KEY_ENC_TAB = [
    46,
    47,
    18,
    2,
    53,
    8,
    23,
    32,
    15,
    50,
    10,
    31,
    58,
    3,
    45,
    35,
    27,
    43,
    5,
    49,
    33,
    9,
    42,
    19,
    29,
    28,
    14,
    39,
    12,
    38,
    41,
    13,
    37,
    48,
    7,
    16,
    24,
    55,
    40,
    61,
    26,
    17,
    0,
    1,
    60,
    51,
    30,
    4,
    22,
    25,
    54,
    21,
    56,
    59,
    6,
    63,
    57,
    62,
    11,
    36,
    20,
    34,
    44,
    52,
]


@dataclass
class DanmakuEvent:
    kind: str  # chat | sc | gift | guard | system | offline
    user: str
    content: str
    medal_name: str = ""
    medal_level: int = 0
    medal_color: str = ""
    guard_level: int = 0  # 0=无 1=总督 2=提督 3=舰长
    is_admin: bool = False
    price: float = 0.0
    color: str = "#FFFFFF"
    avatar_url: str = ""
    emoticon_url: str = ""  # 直播间大表情图 URL
    emots: dict[str, str] = field(default_factory=dict)  # 行内表情 { "[dog]": "https://..." }
    timestamp: float = 0.0


def _to_https(url: str) -> str:
    u = str(url or "").strip()
    if u.startswith("http://"):
        return "https://" + u[7:]
    if u.startswith("//"):
        return "https:" + u
    return u


def _pack(body: bytes, op: int, proto_ver: int = 1) -> bytes:
    header = struct.pack(">IHHII", 16 + len(body), 16, proto_ver, op, 1)
    return header + body


def _unpack(data: bytes) -> list[dict]:
    results: list[dict] = []
    offset = 0
    total = len(data)
    while offset + 16 <= total:
        pkt_len, header_len, proto_ver, op, _seq = struct.unpack_from(">IHHII", data, offset)
        if pkt_len < header_len or offset + pkt_len > total:
            break
        body = data[offset + header_len : offset + pkt_len]
        offset += pkt_len

        if op == 5:
            if proto_ver == 2:
                try:
                    results.extend(_unpack(zlib.decompress(body)))
                except Exception:
                    pass
            elif proto_ver == 3:
                try:
                    results.extend(_unpack(brotli.decompress(body)))
                except Exception:
                    pass
            else:
                try:
                    results.append(json.loads(body.decode("utf-8", errors="ignore")))
                except Exception:
                    pass
    return results


def _parse_cookie(cookie: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in cookie.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def send_bilibili_danmaku(real_room_id: int, message: str, cookie: str) -> tuple[bool, str]:
    """使用当前登录 Cookie 向 B 站直播间发送弹幕，返回 (是否成功, 提示信息)。"""
    text = message.strip()
    if not text:
        return False, "弹幕内容不能为空"
    if not real_room_id or real_room_id <= 0:
        return False, "请先连接一个有效的 B 站直播间"
    ck = _parse_cookie(cookie)
    csrf = ck.get("bili_jct", "")
    if not csrf or not ck.get("SESSDATA"):
        return False, "未检测到有效登录 Cookie（缺少 SESSDATA / bili_jct），无法发送弹幕"

    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": f"https://live.bilibili.com/{real_room_id}",
        "Origin": "https://live.bilibili.com",
        "Cookie": cookie.strip(),
    }
    payload = {
        "bubble": "0",
        "msg": text,
        "color": "16777215",
        "mode": "1",
        "fontsize": "25",
        "rnd": str(int(time.time())),
        "roomid": str(int(real_room_id)),
        "csrf": csrf,
        "csrf_token": csrf,
    }
    try:
        with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True, trust_env=False) as client:
            resp = client.post("https://api.live.bilibili.com/msg/send", data=payload)
            resp.raise_for_status()
            data = resp.json()
            code = int(data.get("code", -1))
            msg_ret = str(data.get("message") or data.get("msg") or "")
            if code == 0 and not msg_ret:
                return True, "发送成功"
            if code == 0 and msg_ret:
                # B 站风控或刷屏拦截有时 code=0 但 msg 非空（如 "f" / "k" / "msg repeat"）
                return False, f"弹幕未发出（{msg_ret}）"
            return False, f"发送失败 ({code}): {msg_ret or '未知错误'}"
    except Exception as exc:
        return False, f"网络异常: {exc}"


def _sign_wbi(params: dict[str, str | int], img_key: str, sub_key: str) -> dict[str, str | int]:
    orig = img_key + sub_key
    mixin = "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]
    signed = dict(params)
    signed["wts"] = int(time.time())
    signed = dict(sorted(signed.items()))
    cleaned = {k: re.sub(r"[!'()*]", "", str(v)) for k, v in signed.items()}
    query = urllib.parse.urlencode(cleaned)
    signed["w_rid"] = hashlib.md5((query + mixin).encode("utf-8")).hexdigest()
    return signed


def _fetch_danmu_server(real_room_id: int, cookie: str) -> tuple[str, str]:
    """获取 B 站弹幕 WS 地址与鉴权 token，失败则降级到公开节点。"""
    headers = {
        "User-Agent": DEFAULT_UA,
        "Referer": f"https://live.bilibili.com/{real_room_id}",
    }
    if cookie:
        headers["Cookie"] = cookie

    default_url = "wss://broadcastlv.chat.bilibili.com/sub"
    try:
        with httpx.Client(headers=headers, timeout=8.0, follow_redirects=True, trust_env=False) as client:
            nav = client.get("https://api.bilibili.com/x/web-interface/nav").json()
            wbi_img = (nav.get("data") or {}).get("wbi_img") or {}
            img_url = wbi_img.get("img_url", "")
            sub_url = wbi_img.get("sub_url", "")
            params: dict[str, str | int] = {"id": real_room_id, "type": 0}
            if img_url and sub_url:
                img_key = img_url.rsplit("/", 1)[-1].split(".")[0]
                sub_key = sub_url.rsplit("/", 1)[-1].split(".")[0]
                params = _sign_wbi(params, img_key, sub_key)

            r = client.get(
                "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo",
                params=params,
            )
            j = r.json()
            if j.get("code") == 0 and j.get("data"):
                token = str(j["data"].get("token") or "")
                hosts = j["data"].get("host_list") or []
                if hosts:
                    h = hosts[0]
                    url = f"wss://{h['host']}:{h.get('wss_port', 443)}/sub"
                    return url, token
    except Exception:
        pass
    return default_url, ""


class BiliDanmakuClient:
    """后台线程运行异步 WebSocket，通过回调向 UI 推送弹幕事件。"""

    def __init__(
        self,
        real_room_id: int,
        cookie: str = "",
        on_event: Callable[[DanmakuEvent], None] | None = None,
    ) -> None:
        self.real_room_id = int(real_room_id)
        self.cookie = cookie.strip()
        self.on_event = on_event
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._thread_main, name="BiliDanmakuWS", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None

    def _emit(self, ev: DanmakuEvent) -> None:
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    def _thread_main(self) -> None:
        asyncio.run(self._async_loop())

    async def _async_loop(self) -> None:
        ck = _parse_cookie(self.cookie)
        uid = int(ck["DedeUserID"]) if ck.get("DedeUserID", "").isdigit() else 0
        buvid = ck.get("buvid3", "")

        while not self._stop_event.is_set():
            try:
                ws_url, token = _fetch_danmu_server(self.real_room_id, self.cookie)
                self._emit(
                    DanmakuEvent("system", "系统", f"正在连接房间 {self.real_room_id} 弹幕...", timestamp=time.time())
                )

                auth_payload = {
                    "uid": uid,
                    "roomid": self.real_room_id,
                    "protover": 3,
                    "buvid": buvid,
                    "platform": "web",
                    "type": 2,
                    "key": token,
                }
                headers = {"User-Agent": DEFAULT_UA}
                async with websockets.connect(
                    ws_url,
                    additional_headers=headers,
                    open_timeout=10,
                    close_timeout=3,
                    ping_interval=None,
                ) as ws:
                    await ws.send(_pack(json.dumps(auth_payload).encode("utf-8"), op=7))
                    self._emit(DanmakuEvent("system", "系统", "弹幕已连接", timestamp=time.time()))

                    last_hb = time.monotonic()
                    while not self._stop_event.is_set():
                        now = time.monotonic()
                        if now - last_hb >= 28.0:
                            await ws.send(_pack(b"[object Object]", op=2))
                            last_hb = now
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except TimeoutError:
                            continue
                        if isinstance(raw, bytes):
                            for msg in _unpack(raw):
                                self._handle_cmd(msg)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._emit(DanmakuEvent("system", "系统", f"弹幕断开 ({exc})，4秒后重连...", timestamp=time.time()))
                    await asyncio.sleep(4.0)

    def _handle_cmd(self, msg: dict) -> None:
        cmd = str(msg.get("cmd") or "")
        now = time.time()
        if cmd.startswith("DANMU_MSG"):
            info = msg.get("info") or []
            if len(info) >= 3:
                text = str(info[1])
                user = str(info[2][1]) if isinstance(info[2], list) and len(info[2]) > 1 else "匿名"
                is_admin = bool(info[2][2]) if isinstance(info[2], list) and len(info[2]) > 2 else False
                medal_name = ""
                medal_level = 0
                medal_color = ""
                if len(info) > 3 and isinstance(info[3], list) and len(info[3]) >= 2:
                    medal_level = int(info[3][0])
                    medal_name = str(info[3][1])
                    if len(info[3]) > 4 and isinstance(info[3][4], int):
                        medal_color = f"#{info[3][4]:06X}"
                guard_level = int(info[7]) if len(info) > 7 and isinstance(info[7], int) else 0

                # 解析直播间大表情、行内小表情与用户头像
                avatar_url = ""
                emoticon_url = ""
                emots_map: dict[str, str] = {}
                i0 = info[0] if isinstance(info[0], list) else []
                if len(i0) > 13 and isinstance(i0[13], dict) and i0[13].get("url"):
                    emoticon_url = _to_https(str(i0[13]["url"]))
                if len(i0) > 15 and isinstance(i0[15], dict):
                    u_base = (i0[15].get("user") or {}).get("base") or {}
                    if isinstance(u_base, dict) and u_base.get("face"):
                        avatar_url = _to_https(str(u_base["face"]))
                    raw_extra = i0[15].get("extra")
                    if isinstance(raw_extra, str) and raw_extra.startswith("{"):
                        try:
                            ex_obj = json.loads(raw_extra)
                            raw_emots = ex_obj.get("emots")
                            if isinstance(raw_emots, dict):
                                for k, v in raw_emots.items():
                                    if isinstance(v, dict) and v.get("url"):
                                        emots_map[str(k)] = _to_https(str(v["url"]))
                        except Exception:
                            pass

                self._emit(
                    DanmakuEvent(
                        kind="chat",
                        user=user,
                        content=text,
                        medal_name=medal_name,
                        medal_level=medal_level,
                        medal_color=medal_color,
                        guard_level=guard_level,
                        is_admin=is_admin,
                        avatar_url=avatar_url,
                        emoticon_url=emoticon_url,
                        emots=emots_map,
                        timestamp=now,
                    )
                )
        elif cmd == "PREPARING":
            self._emit(
                DanmakuEvent(
                    kind="offline",
                    user="系统",
                    content="主播已下播",
                    timestamp=now,
                )
            )
        elif cmd == "SUPER_CHAT_MESSAGE":
            d = msg.get("data") or {}
            uinfo = d.get("user_info") or {}
            user = str(uinfo.get("uname") or "老板")
            face = _to_https(str(uinfo.get("face") or ""))
            text = str(d.get("message") or "")
            price = float(d.get("price") or 0)
            color = str(d.get("background_bottom_color") or "#E54D42")
            self._emit(
                DanmakuEvent(
                    kind="sc",
                    user=user,
                    content=text,
                    price=price,
                    color=color,
                    avatar_url=face,
                    timestamp=now,
                )
            )
        elif cmd == "SEND_GIFT":
            d = msg.get("data") or {}
            user = str(d.get("uname") or "")
            gift = str(d.get("giftName") or "礼物")
            num = int(d.get("num") or 1)
            coin_type = str(d.get("coin_type") or "")
            # 过滤掉极高频的免费小心心/辣条刷屏，只展示电池礼物或大额礼物
            if coin_type == "gold":
                self._emit(
                    DanmakuEvent(
                        kind="gift",
                        user=user,
                        content=f"赠送 {gift} ×{num}",
                        color="#F6B93B",
                        timestamp=now,
                    )
                )
        elif cmd == "GUARD_BUY":
            d = msg.get("data") or {}
            user = str(d.get("username") or "老板")
            gift_name = str(d.get("gift_name") or "舰长")
            self._emit(
                DanmakuEvent(
                    kind="guard",
                    user=user,
                    content=f"开通了 {gift_name}",
                    color="#4BCFFA",
                    timestamp=now,
                )
            )
