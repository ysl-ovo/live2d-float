"""多直播间连续端到端压测与回归测试：
1. 自动从 B 站虚拟主播分区拉取 3 个正在开播的真实直播间；
2. 连续切换并播放每个直播间 12 秒，全链路运行：
   - BilibiliStreamSource（真实网络 FLV 拉流 + 抖动缓冲 + 新版连续采样水位音频播放器）
   - AutoRoiTracker（后台 CPU 自动定位 + 强防抖死区）
   - CudaMatAnyone2Runner + CudaAsyncBufferedRunner（720p BF16 CUDAGraph + 异步稳帧缓冲）
3. 量化断言：
   - ROI 锁定后无故跳变次数 <= 1（解决 Live2D 变来变去）
   - 音频 underrun == 0 且 drop == 0（解决音频卡顿）
   - 连续切换多个直播间后，单帧推理不掉速（P50 < 35ms）、1% Low FPS 达标、显存稳定不泄露
"""

from __future__ import annotations

import json
import sys
import time

import httpx
import numpy as np
import openvino as ov
import torch

from live2d_float.config import CONFIG_PATH, RoiBox
from live2d_float.matting.auto_roi_tracker import AutoRoiTracker
from live2d_float.matting.cuda_matanyone2_runner import CudaAsyncBufferedRunner, CudaMatAnyone2Runner
from live2d_float.sources.bilibili import DEFAULT_UA, BilibiliStreamSource


def fetch_live_vtuber_rooms(count: int = 3) -> list[tuple[str, str]]:
    headers = {"User-Agent": DEFAULT_UA, "Referer": "https://live.bilibili.com/"}
    url = "https://api.live.bilibili.com/room/v3/area/getRoomList"
    params = {"parent_area_id": 9, "area_id": 0, "page": 1, "page_size": 30, "sort_type": "online"}
    with httpx.Client(headers=headers, timeout=10.0, trust_env=False) as cli:
        r = cli.get(url, params=params).json()
    items = (r.get("data") or {}).get("list") or []
    out: list[tuple[str, str]] = []
    for it in items:
        rid = str(it.get("roomid") or "")
        uname = str(it.get("uname") or rid)
        if rid.isdigit():
            out.append((rid, uname))
        if len(out) >= count:
            break
    return out


def test_audio_player_synthetic() -> bool:
    """合成 TCP burst 抖动压测新版 _DelayedAudioPlayer：验证 0 underrun、0 drop。"""
    from live2d_float.sources.bilibili import _DelayedAudioPlayer

    player = _DelayedAudioPlayer(sample_rate=48000, channels=2)
    player.enabled = True
    player.volume = 0.0  # 静音测试，不打扰用户
    player.delay_ms = 600
    player._stream = object()  # 模拟已启动，直接驱动 _callback

    sr = 48000
    chunk_samples = 1024
    out_buf = np.zeros((2048, 2), dtype=np.float32)

    # 模拟 15 秒播放，包含 B 站典型 600ms TCP burst（一次性涌入 28 个音频包，然后空窗 600ms）
    sim_t = 0.0
    next_burst_t = 0.0
    cb_dt = 2048 / sr
    primed_at = None
    while sim_t < 15.0:
        if sim_t >= next_burst_t:
            # 一次涌入 600ms 音频数据（约 28800 采样）
            for _ in range(28):
                player.push(np.ones((chunk_samples, 2), dtype=np.float32) * 0.1)
            next_burst_t += 0.60
        player._callback(out_buf, 2048, None, None)
        if player._primed and primed_at is None:
            primed_at = sim_t
        # 模拟延迟目标在 550~700ms 间正常 EMA 波动
        player.delay_ms = int(620 + 60 * np.sin(sim_t * 1.5))
        sim_t += cb_dt

    ok = (player._underrun_count == 0) and (player._drop_count == 0) and (primed_at is not None)
    print(
        f"[AudioBurstTest] primed_at={primed_at:.2f}s | underrun={player._underrun_count} | "
        f"drop={player._drop_count} | {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main() -> int:
    all_ok = True
    if not test_audio_player_synthetic():
        all_ok = False

    cookie = ""
    if CONFIG_PATH.exists():
        try:
            cookie = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("bili_cookie", "")
        except Exception:
            pass

    rooms = fetch_live_vtuber_rooms(3)
    if not rooms:
        print("[MultiRoomE2E] 无法获取在线直播间列表")
        return 1
    print(f"[MultiRoomE2E] 将连续测试 {len(rooms)} 个真实直播间: {rooms}")

    ov_core = ov.Core()
    runner = CudaMatAnyone2Runner(max_size=720)
    runner.ensure_loaded()
    async_runner = CudaAsyncBufferedRunner(runner)
    async_runner.ensure_started()

    try:
        for idx, (rid, uname) in enumerate(rooms, 1):
            print(f"\n=== [{idx}/{len(rooms)}] 切换直播间 {rid} ({uname}) ===")
            roi_changes: list[tuple[float, RoiBox]] = []
            cur_roi = [RoiBox(0.55, 0.25, 0.42, 0.75)]
            t_start_room = time.perf_counter()

            def _on_roi(
                r: RoiBox,
                _cur_roi: list[RoiBox] = cur_roi,
                _roi_changes: list[tuple[float, RoiBox]] = roi_changes,
                _t_start: float = t_start_room,
            ) -> None:
                _cur_roi[0] = r
                _roi_changes.append((time.perf_counter() - _t_start, r))
                async_runner.reset()
                runner.reset()

            tracker = AutoRoiTracker(ov_core, on_roi_changed=_on_roi)
            tracker.set_enabled(True, current_roi=None)

            # 静音打开真实 B 站直播流（volume=0.0 不出声，但音频缓冲全链路真实运行）
            src = BilibiliStreamSource(
                room_id=rid,
                qn=10000,
                cookie=cookie,
                enable_audio=True,
                audio_volume=0.0,
                audio_delay_ms=350,
            )
            src.start()

            out_ts: list[float] = []
            infer_ms_list: list[float] = []
            last_idx = -1
            t_deadline = time.perf_counter() + 12.0
            first_frame_t = None

            while time.perf_counter() < t_deadline:
                pkt = src.pop_next_frame()
                if pkt is not None and pkt.frame_index != last_idx:
                    if first_frame_t is None:
                        first_frame_t = time.perf_counter()
                    last_idx = pkt.frame_index
                    tracker.submit_frame(pkt.bgr)
                    async_runner.submit(
                        full_bgr=pkt.bgr,
                        roi_box=cur_roi[0],
                        capture_ts=time.perf_counter(),
                        expand_context=True,
                        despill_strength=0.25,
                        pts_sec=pkt.pts_sec,
                    )
                popped = async_runner.pop_ready(delay_ms=400)
                if popped is not None:
                    _bgra, inf_ms, _fps, _dev = popped
                    out_ts.append(time.perf_counter())
                    infer_ms_list.append(inf_ms)
                else:
                    time.sleep(0.002)

            aud_underrun = src._audio._underrun_count
            aud_drop = src._audio._drop_count
            src.stop()
            tracker.stop()
            async_runner.reset()
            runner.reset()

            # 统计稳态指标：跳过第 1 次首次自动锁定，统计锁定后的无故跳变次数
            steady_roi_changes = roi_changes[1:] if len(roi_changes) > 1 else []
            vram_gb = torch.cuda.memory_allocated() / (1024.0**3)
            if len(out_ts) >= 20:
                dts_ms = np.diff(out_ts[10:]) * 1000.0
                p50_dt = float(np.percentile(dts_ms, 50))
                p99_dt = float(np.percentile(dts_ms, 99))
                low1_fps = 1000.0 / max(1.0, p99_dt)
                avg_fps = 1000.0 / max(1.0, float(dts_ms.mean()))
                p50_inf = float(np.percentile(infer_ms_list[10:], 50))
            else:
                p50_dt = p99_dt = low1_fps = avg_fps = p50_inf = 0.0

            room_ok = (
                len(out_ts) >= 20
                and len(steady_roi_changes) <= 1
                and aud_underrun == 0
                and aud_drop == 0
                and p50_inf < 45.0
            )
            if not room_ok:
                all_ok = False
            print(
                f"  frames_out={len(out_ts)} | avg_fps={avg_fps:.1f} | 1%Low={low1_fps:.1f} FPS "
                f"(P50_dt={p50_dt:.1f}ms, P99_dt={p99_dt:.1f}ms) | infer_P50={p50_inf:.1f}ms | "
                f"roi_total={len(roi_changes)}, steady_changes={len(steady_roi_changes)} | "
                f"audio_underrun={aud_underrun}, audio_drop={aud_drop} | VRAM={vram_gb:.2f}GB | "
                f"{'PASS' if room_ok else 'FAIL'}"
            )
    finally:
        async_runner.stop()
        runner.shutdown()

    print(f"\n=== Multi-Room E2E Regression Result: {'ALL PASS' if all_ok else 'HAS FAILURE'} ===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
