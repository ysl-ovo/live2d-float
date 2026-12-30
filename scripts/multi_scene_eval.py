"""多场景真实 B 站虚拟主播直播采集 + 固定背景零残影/抗错位严苛测试 + 批量抠图验收脚本。"""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import httpx
import numpy as np

from live2d_float.config import MattingSettings, RoiBox
from live2d_float.matting import MattingEngine
from live2d_float.sources.bilibili import DEFAULT_UA, fetch_room_info, fetch_stream_urls

ROOT = Path(__file__).resolve().parents[1]
SCENES_DIR = ROOT / "test_scenes"
SCENES_DIR.mkdir(parents=True, exist_ok=True)


def comp_checker(bgra: np.ndarray) -> np.ndarray:
    h, w = bgra.shape[:2]
    ys, xs = np.indices((h, w))
    ck = (((xs // 14) + (ys // 14)) % 2 == 0).astype(np.uint8)
    bg = np.repeat(np.where(ck[:, :, None] == 1, 238, 192).astype(np.float32), 3, axis=2)
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(bgra[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)


def test_fixed_bg_fixes() -> None:
    """严苛测试 1727071052 固定背景修复：1) 顶部底部波浪边零残留；2) 大幅度偏移60px零残影。"""
    print("\n=== 1. 严苛验收：1727071052 顶部/底部抗错位 + 大幅度移动零残影 ===", flush=True)
    f0 = cv2.imread(str(ROOT / "test_1727071052/frame_00.png"))
    f5 = cv2.imread(str(ROOT / "test_1727071052/frame_05.png"))
    if f0 is None or f5 is None:
        print("跳过：缺少 test_1727071052 样本")
        return

    roi = RoiBox(0.36, 0.0, 0.54, 1.0)
    x1, y1, x2, y2 = roi.to_pixels(f0.shape[1], f0.shape[0])
    r5 = f5[y1:y2, x1:x2]

    cfg = MattingSettings(
        model_id="hybrid_bg",
        device="GPU",
        hybrid_isnet_interval=20,
        enable_motion_adaptive=False,
        bottom_fade_ratio=0.0,
        bg_diff_threshold=24.0,
    )
    eng = MattingEngine(cfg)
    eng.load_custom_background_image(ROOT / "samples/1727071052_cloud_bg.jpg", f0, roi)

    # 正常帧（验收顶部/底部波浪边是否干净）
    res_norm = eng.process_roi(r5)
    cv2.imwrite(str(SCENES_DIR / "verify_1727071052_fixed_normal.png"), comp_checker(res_norm.bgra))

    # 构造极端大动作测试帧：用空背景底图 + 把抠出来的主播向右瞬间剧烈平移 55px！
    # （此时缓存的旧 core 还停留在原位置，若无像素变化否决就会在左侧留下巨大残影！）
    work_bg = eng._static_bg_bgr.copy()
    work_fg = eng._limit_work_size(r5)
    h, w = work_bg.shape[:2]
    # 用 ISNet 真实前景合成“向右瞬移 55px”的测试帧
    alpha_gt = res_norm.alpha
    shifted_frame = work_bg.copy()
    dx = 55
    a_shift = np.zeros_like(alpha_gt)
    a_shift[:, dx:] = alpha_gt[:, : w - dx]
    fg_shift = np.zeros_like(work_fg)
    fg_shift[:, dx:] = work_fg[:, : w - dx]
    shifted_frame = np.clip(
        fg_shift.astype(np.float32) * a_shift[:, :, None] + work_bg.astype(np.float32) * (1.0 - a_shift[:, :, None]),
        0,
        255,
    ).astype(np.uint8)

    # 在旧 core 尚未更新的情况下直接送入瞬移 55px 的帧！
    eng._hybrid_frame_counter = 1  # 确保不触发新 ISNet，强制考验旧 core 否决门控！
    res_shift = eng.process_roi(shifted_frame)
    # 统计原位置（左侧被暴露的纯背景区，新前景为0且旧core为1的区域）的残留像素均值
    old_core = eng._hybrid_cached_core
    exposed = (old_core > 0.5) & (a_shift < 0.05)
    ghost_mean = float(res_shift.alpha[exposed].mean()) if exposed.any() else 0.0
    print(f"极端瞬移 55px 残影检测：暴露旧位置平均 Alpha = {ghost_mean:.4f} (越接近 0 越无残影)", flush=True)

    pair = np.hstack([shifted_frame, comp_checker(res_shift.bgra)])
    cv2.imwrite(str(SCENES_DIR / "verify_1727071052_shift55px_zero_ghost.png"), pair)
    eng.shutdown()


def discover_live_vtuber_rooms(target_count: int = 5) -> list[tuple[int, str, str]]:
    """发现多个不同分区/风格的当前在线虚拟主播直播间。"""
    found: list[tuple[int, str, str]] = []
    seen: set[int] = set()

    # 1. 先尝试虚拟主播分区推荐列表（parent_area_id=9：虚拟主播，含虚拟日常、虚拟Singer、虚拟Gamer等）
    headers = {"User-Agent": DEFAULT_UA, "Referer": "https://live.bilibili.com/"}
    for area_id in (371, 372, 373, 0):  # 371虚拟日常/杂谈, 372虚拟Singer/歌回, 373虚拟Gamer/游戏
        try:
            with httpx.Client(headers=headers, timeout=8.0, trust_env=False) as client:
                r = client.get(
                    "https://api.live.bilibili.com/xlive/web-interface/v1/second/getList",
                    params={"platform": "web", "parent_area_id": 9, "area_id": area_id, "page": 1, "page_size": 10},
                )
                j = r.json()
                for item in (j.get("data") or {}).get("list") or []:
                    rid = int(item.get("roomid", 0))
                    if rid and rid not in seen and rid != 1727071052:
                        seen.add(rid)
                        found.append(
                            (rid, str(item.get("uname", "")), f"{item.get('area_name', '')}:{item.get('title', '')}")
                        )
                        break
        except Exception:
            continue

    # 2. 补充一批知名虚拟主播房间池
    pool = [
        22637261,
        21452505,
        22625025,
        22632424,
        21652717,
        22634198,
        22384516,
        21672023,
        24393,
        21919321,
        22603245,
        23260932,
    ]
    for rid in pool:
        if len(found) >= target_count:
            break
        if rid in seen:
            continue
        try:
            info = fetch_room_info(rid)
            if info.is_live:
                seen.add(rid)
                found.append((info.real_room_id, info.uname, f"{info.area_name}:{info.title}"))
        except Exception:
            continue

    return found[:target_count]


def record_and_eval_rooms(rooms: list[tuple[int, str, str]]) -> None:
    print(f"\n=== 2. 采集并批量评测 {len(rooms)} 个真实在线不同场景直播间 ===", flush=True)
    eng = MattingEngine(
        MattingSettings(
            model_id="isnet_anime",
            device="GPU",
            enable_motion_adaptive=False,
            bottom_fade_ratio=0.05,
        )
    )
    tiles: list[np.ndarray] = []

    for idx, (rid, uname, desc) in enumerate(rooms):
        print(f"\n[{idx + 1}/{len(rooms)}] 房间 {rid} ({uname}) | {desc}", flush=True)
        try:
            urls = fetch_stream_urls(rid, qn=250)
            if not urls:
                print("  无可用流，跳过")
                continue
            opts = {
                "headers": f"User-Agent: {DEFAULT_UA}\r\nReferer: https://live.bilibili.com/\r\n",
                "rw_timeout": "6000000",
            }
            frames_bgr: list[np.ndarray] = []
            with av.open(urls[0][1], options=opts, timeout=8.0) as c:
                for frame in c.decode(video=0):
                    frames_bgr.append(frame.to_ndarray(format="bgr24"))
                    if len(frames_bgr) >= 60:  # 约 2 秒录播
                        break

            if not frames_bgr:
                continue

            # 保存 2 秒 MP4 录播供后续离线反复测试使用！
            mp4_path = SCENES_DIR / f"scene_{idx + 1}_{rid}.mp4"
            h, w = frames_bgr[0].shape[:2]
            out_c = av.open(str(mp4_path), mode="w")
            stream = out_c.add_stream("h264", rate=30)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            for bgr in frames_bgr:
                vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
                for pkt in stream.encode(vf):
                    out_c.mux(pkt)
            for pkt in stream.encode():
                out_c.mux(pkt)
            out_c.close()

            # 对中间帧整图跑 ISNet-Anime 自动检测人物区域并生成对比卡片
            sample = frames_bgr[len(frames_bgr) // 2]
            res_full = eng.process_roi(sample)
            cut_full = comp_checker(res_full.bgra)

            # 缩放成统一 480x270 并排原图+抠图卡片
            orig_s = cv2.resize(sample, (480, 270), interpolation=cv2.INTER_AREA)
            cut_s = cv2.resize(cut_full, (480, 270), interpolation=cv2.INTER_AREA)
            fg_pct = float((res_full.alpha > 0.5).mean()) * 100
            cv2.putText(
                orig_s, f"Room {rid} | fg={fg_pct:.1f}%", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
            )
            row = np.hstack([orig_s, cut_s])
            tiles.append(row)
            print(f"  录制完成: {mp4_path.name} ({w}x{h}, {len(frames_bgr)}帧) | 前景占比={fg_pct:.1f}%", flush=True)
        except Exception as exc:
            print(f"  采集失败: {exc}", flush=True)

    if tiles:
        board = np.vstack(tiles)
        out_board = SCENES_DIR / "multi_scene_eval_board.png"
        cv2.imwrite(str(out_board), board)
        print(f"\n多场景对比总览图已保存: {out_board}", flush=True)
    eng.shutdown()


def main() -> None:
    test_fixed_bg_fixes()
    rooms = discover_live_vtuber_rooms(target_count=5)
    record_and_eval_rooms(rooms)


if __name__ == "__main__":
    main()
