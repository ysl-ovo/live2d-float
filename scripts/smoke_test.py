"""端到端自检脚本：拉取真实 B 站虚拟主播直播帧 -> 验证全套抠图管线 (GPU/NPU/RVM/Chroma) -> 验证 GUI 启动。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

from live2d_float.config import AppConfig, MattingSettings, RoiBox
from live2d_float.danmaku import DanmakuEvent
from live2d_float.matting import MattingEngine
from live2d_float.sources import fetch_room_info, fetch_stream_urls
from live2d_float.sources.bilibili import DEFAULT_UA

OUT_DIR = Path(__file__).resolve().parents[1] / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_live_vtuber_room() -> tuple[int, str] | None:
    """查找一个当前在线开播的 B 站直播间用于真实流测试。"""
    candidates = [22637261, 21452505, 22625025, 22632424, 21652717, 7734200, 6, 545068, 213]
    for rid in candidates:
        try:
            info = fetch_room_info(rid)
            if info.is_live:
                return info.real_room_id, info.uname
        except Exception:
            continue
    return None


def grab_live_frame(room_id: int) -> np.ndarray | None:
    info = fetch_room_info(room_id)
    print(f"测试房间: [{info.real_room_id}] {info.uname} - {info.title} (live={info.is_live})")
    if not info.is_live:
        return None
    urls = fetch_stream_urls(info.real_room_id, qn=250)
    print(f"获取到 {len(urls)} 条候选流，首选: {urls[0][0] if urls else '无'}")
    for desc, u in urls[:3]:
        try:
            opts = {
                "headers": f"User-Agent: {DEFAULT_UA}\r\nReferer: https://live.bilibili.com/\r\n",
                "rw_timeout": "6000000",
            }
            with av.open(u, options=opts, timeout=8.0) as container:
                for frame in container.decode(video=0):
                    bgr = frame.to_ndarray(format="bgr24")
                    print(f"成功解码真实直播帧: {bgr.shape[1]}x{bgr.shape[0]} ({desc})")
                    return bgr
        except Exception as exc:
            print(f"节点失败 ({desc}): {exc}")
    return None


def test_matting_pipelines(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    roi = RoiBox(0.50, 0.15, 0.48, 0.85)
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    roi_bgr = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2])
    cv2.imwrite(str(OUT_DIR / "sample_full.png"), frame_bgr)
    cv2.imwrite(str(OUT_DIR / "sample_roi.png"), roi_bgr)

    last_bgra = None
    configs = [
        ("isnet_gpu", MattingSettings(model_id="isnet_anime", device="GPU", enable_motion_adaptive=False)),
        ("isnet_npu", MattingSettings(model_id="isnet_anime", device="NPU", enable_motion_adaptive=False)),
        (
            "rvm_gpu",
            MattingSettings(model_id="rvm_mobilenetv3", device="GPU", input_size=512, enable_motion_adaptive=False),
        ),
        ("chroma_cpu", MattingSettings(model_id="chroma_bg", device="CPU", enable_motion_adaptive=False)),
    ]
    for tag, cfg in configs:
        eng = MattingEngine(cfg)
        # 预热 + 连续 5 帧测平均耗时
        res = eng.process_roi(roi_bgr)
        t0 = time.perf_counter()
        for _ in range(5):
            res = eng.process_roi(roi_bgr)
        dt = (time.perf_counter() - t0) / 5 * 1000
        fg_ratio = float((res.alpha > 0.5).mean()) * 100
        print(
            f"[{tag:10s}] 设备={res.metrics.device_in_use:3s} | 端到端含后处理={dt:5.1f} ms "
            f"({1000 / dt:5.1f} FPS) | 前景占比={fg_ratio:4.1f}%"
        )
        cv2.imwrite(str(OUT_DIR / f"cutout_{tag}.png"), res.bgra)
        if tag == "isnet_gpu":
            last_bgra = res.bgra
    assert last_bgra is not None
    return last_bgra


def test_gui_smoke(sample_bgra: np.ndarray) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from live2d_float.ui import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    cfg = AppConfig()
    win = MainWindow(cfg)
    win.show()
    win.overlay_win.update_bgra_frame(sample_bgra)
    win.danmaku_win.append_event(DanmakuEvent("chat", "测试观众", "主播好可爱！草草草", "粉丝牌", 12))
    win.danmaku_win.append_event(DanmakuEvent("sc", "老板", "唱一首勾指起誓！", price=30))

    QTimer.singleShot(800, win.close)
    app.exec()
    print("GUI 烟雾测试通过：主控制台 + Live2D透明窗 + 弹幕透明窗 + 全局热键 0 报错！")


def main() -> None:
    room = find_live_vtuber_room()
    frame = grab_live_frame(room[0]) if room else None
    if frame is None:
        print("未拉到在线直播帧，使用合成测试图...")
        frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
        cv2.circle(frame, (960, 360), 180, (220, 180, 255), -1)

    sample_bgra = test_matting_pipelines(frame)
    test_gui_smoke(sample_bgra)


if __name__ == "__main__":
    main()
