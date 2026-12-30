"""构建多场景真实 Live2D 评测集（eval_dataset/）。

自动从多个正在开播的 B 站虚拟主播直播间录制 90 帧（3 秒）真实动态片段，
覆盖不同布局（右下中窗、左下小窗、杂谈大窗、绿发/灰发撞色、背后绿植、游戏立绘干扰、粉色装饰弹幕栏等），
并自动构造「无人物负样本」以及缓存 BiRefNet-matting 1024px 高精度参考真值 GT。

用法:
    uv run --no-sync python scripts/build_eval_dataset.py [--max-rooms 7] [--frames 90]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from live2d_float.config import PROJECT_ROOT
from live2d_float.matting.auto_roi_tracker import AutoRoiTracker
from live2d_float.matting.cuda_matanyone2_runner import CudaMatAnyone2Runner
from live2d_float.sources.bilibili import BilibiliStreamSource

EVAL_DIR = PROJECT_ROOT / "eval_dataset"

# 涵盖不同布局、画风、发色、背景复杂度的 B 站 VUP 房间候选池
CANDIDATE_ROOMS = [
    ("1713546334", "右下中窗_绿植盆栽_绿挑染马尾_游戏立绘"),
    ("41682", "右下小窗_竖直粉色弹幕栏_影视画面"),
    ("1727071052", "右下中窗_绿发帽子_左侧多二次元样例"),
    ("22259479", "左下极小小窗_暗色网页_右上广告立绘"),
    ("22426817", "杂谈或游戏场景A"),
    ("22637261", "杂谈或游戏场景B"),
    ("21452505", "杂谈或游戏场景C"),
    ("22625025", "杂谈或游戏场景D"),
    ("22632424", "杂谈或游戏场景E"),
    ("22634198", "杂谈或游戏场景F"),
    ("1962720", "杂谈或游戏场景G"),
    ("21652717", "杂谈或游戏场景H"),
    ("23260932", "杂谈或游戏场景I"),
    ("22384516", "杂谈或游戏场景J"),
    ("25788785", "杂谈或游戏场景K"),
    ("22746343", "杂谈或游戏场景L"),
    ("21919321", "杂谈或游戏场景M"),
    ("3044248", "杂谈或游戏场景N"),
    ("14917277", "杂谈或游戏场景O"),
    ("21304638", "杂谈或游戏场景P"),
    ("24779526", "杂谈或游戏场景Q"),
    ("22989525", "杂谈或游戏场景R"),
    ("23819749", "杂谈或游戏场景S"),
    ("21672023", "杂谈或游戏场景T"),
    ("22603245", "杂谈或游戏场景U"),
    ("25500264", "杂谈或游戏场景V"),
    ("26966466", "杂谈或游戏场景W"),
    ("30858592", "杂谈或游戏场景X"),
    ("21547895", "杂谈或游戏场景Y"),
    ("22603245", "杂谈或游戏场景Z"),
    ("21396545", "其他虚拟主播1"),
    ("22625027", "其他虚拟主播2"),
    ("23770996", "其他虚拟主播3"),
    ("25788784", "其他虚拟主播4"),
    ("22889484", "其他虚拟主播5"),
    ("24393", "其他虚拟主播6"),
    ("21756924", "其他虚拟主播7"),
    ("22571958", "其他虚拟主播8"),
    ("23058", "其他虚拟主播9"),
    ("21402309", "其他虚拟主播10"),
    ("510", "盲测池1"),
    ("21618138", "盲测池2"),
    ("22719002", "盲测池3"),
    ("21420932", "盲测池4"),
    ("22508251", "盲测池5"),
    ("22450533", "盲测池6"),
    ("21320551", "盲测池7"),
    ("22894559", "盲测池8"),
    ("21919320", "盲测池9"),
    ("23073790", "盲测池10"),
    ("22347054", "盲测池11"),
    ("22259478", "盲测池12"),
    ("21852", "盲测池13"),
    ("21144080", "盲测池14"),
    ("21449083", "盲测池15"),
    ("22389206", "盲测池16"),
    ("22696954", "盲测池17"),
    ("22816111", "盲测池18"),
    ("23105590", "盲测池19"),
    ("24227688", "盲测池20"),
    ("25525060", "盲测池21"),
    ("26067536", "盲测池22"),
    ("27354807", "盲测池23"),
    ("30141796", "盲测池24"),
    ("1944843", "盲测池25"),
    ("47867", "盲测池26"),
    ("12235923", "盲测池27"),
    ("14327465", "盲测池28"),
    ("21013446", "盲测池29"),
    ("21583736", "盲测池30"),
    ("21641569", "盲测池31"),
    ("21756921", "盲测池32"),
    ("21908209", "盲测池33"),
    ("22129083", "盲测池34"),
    ("22476444", "盲测池35"),
    ("22544798", "盲测池36"),
    ("22642754", "盲测池37"),
    ("22725017", "盲测池38"),
    ("23015014", "盲测池39"),
    ("23244058", "盲测池40"),
    ("23600001", "盲测池41"),
    ("24092801", "盲测池42"),
    ("24735015", "盲测池43"),
    ("25461487", "盲测池44"),
    ("26397574", "盲测池45"),
    ("27762964", "盲测池46"),
    ("30392344", "盲测池47"),
    ("31214957", "盲测池48"),
    ("1752809822", "盲测池49"),
    ("1816299443", "盲测池50"),
    ("1934692710", "盲测池51"),
    ("1884245020", "盲测池52"),
    ("22384516", "盲测池53"),
    ("21452505", "盲测池54"),
    ("22637261", "盲测池55"),
    ("22625025", "盲测池56"),
    ("22632424", "盲测池57"),
    ("22634198", "盲测池58"),
]


def _query_live_rooms(max_rooms: int, exclude_rooms: set[str] | None = None) -> list[tuple[str, str, str]]:
    seen: set[str] = set(exclude_rooms or ())
    live: list[tuple[str, str, str]] = []

    # 优先实时拉取 B 站虚拟主播分区 (parent_area_id=9) 在线榜单，保证任意时段都能采到全新盲测房间
    try:
        url = (
            "https://api.live.bilibili.com/room/v3/area/getRoomList"
            "?parent_area_id=9&area_id=0&page=1&page_size=40&sort_type=online"
        )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://live.bilibili.com/"},
        )
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for it in (data.get("data") or {}).get("list") or []:
            real_id = str(it.get("roomid", "")).strip()
            if not real_id or real_id in seen:
                continue
            seen.add(real_id)
            uname = str(it.get("uname", "")).strip()
            title = str(it.get("title", "")).strip()
            live.append((real_id, uname or "虚拟主播", title))
            print(f"  [LIVE] {real_id} | {uname} | {title}")
            if len(live) >= max_rooms:
                return live
    except Exception:
        pass

    for rid, tag in CANDIDATE_ROOMS:
        if rid in seen:
            continue
        seen.add(rid)
        try:
            req = urllib.request.Request(
                f"https://api.live.bilibili.com/room/v1/Room/get_info?room_id={rid}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            info = data.get("data") or {}
            if info.get("live_status") == 1:
                real_id = str(info.get("room_id", rid))
                if real_id in seen or real_id in {x[0] for x in live}:
                    continue
                seen.add(real_id)
                title = str(info.get("title", "")).strip()
                live.append((real_id, tag, title))
                print(f"  [LIVE] {real_id} | {tag} | {title}")
                if len(live) >= max_rooms:
                    break
        except Exception:
            continue
    return live


def _record_room_clip(room_id: str, cookie: str, num_frames: int) -> list[np.ndarray]:
    src = BilibiliStreamSource(room_id=room_id, qn=10000, cookie=cookie, enable_audio=False)
    src.start()
    frames: list[np.ndarray] = []
    t0 = time.perf_counter()
    # 先跳过前 15 帧暖机稳定
    warm = 0
    while len(frames) < num_frames and (time.perf_counter() - t0) < 12.0:
        pkt = src.pop_next_frame()
        if pkt is not None:
            if warm < 10:
                warm += 1
            else:
                frames.append(pkt.bgr.copy())
        else:
            time.sleep(0.008)
    src.stop()
    return frames


def main() -> int:
    parser = argparse.ArgumentParser(description="构建多场景真实 Live2D 评测集")
    parser.add_argument("--max-rooms", type=int, default=7, help="最多采集多少个在线直播间")
    parser.add_argument("--frames", type=int, default=90, help="每个场景录制帧数（默认 90 帧 ≈ 3 秒）")
    parser.add_argument("--eval-dir", type=str, default=str(EVAL_DIR), help="评测集输出目录")
    parser.add_argument("--exclude-rooms", type=str, default="", help="逗号分隔的排除房间号（用于构建零重叠盲测集）")
    args = parser.parse_args()

    out_eval_dir = Path(args.eval_dir)
    exclude_set = {x.strip() for x in args.exclude_rooms.split(",") if x.strip()}

    cfg_path = PROJECT_ROOT / "config.json"
    cookie = ""
    if cfg_path.exists():
        cookie = json.loads(cfg_path.read_text(encoding="utf-8")).get("bili_cookie", "")

    out_eval_dir.mkdir(parents=True, exist_ok=True)
    print(f"正在检索在线虚拟主播直播间 (目标 {args.max_rooms} 个，排除 {len(exclude_set)} 个已有房间)...")
    live_rooms = _query_live_rooms(args.max_rooms, exclude_rooms=exclude_set)
    if not live_rooms:
        print("未检索到任何在线直播间。")
        return 1

    tracker = AutoRoiTracker(ov.Core())
    gt_runner = CudaMatAnyone2Runner(max_size=720)
    gt_runner.ensure_loaded()

    manifest_scenes: list[dict] = []
    neg_source_frame: np.ndarray | None = None

    for idx, (rid, tag, title) in enumerate(live_rooms, start=1):
        print(f"\n[{idx}/{len(live_rooms)}] 录制房间 {rid} ({title})...")
        frames = _record_room_clip(rid, cookie, args.frames)
        if len(frames) < 40:
            print(f"  [SKIP] 录制帧数不足 ({len(frames)})")
            continue

        tracker.reset()
        roi, _ = tracker._detect_raw_box(frames[0], None)
        if roi is None:
            # 尝试中间帧
            roi, _ = tracker._detect_raw_box(frames[len(frames) // 2], None)
        if roi is None:
            print(f"  [SKIP] 房间 {rid} 未检测到 Live2D 主播（可能为纯画面/电台）")
            if neg_source_frame is None:
                neg_source_frame = frames[0].copy()
            continue

        scene_id = f"scene_{idx:02d}_room_{rid}"
        sdir = out_eval_dir / scene_id
        sdir.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]

        clip_path = sdir / "clip.mp4"
        vw = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()

        # 缓存 5 个均匀关键帧的 BiRefNet-matting 1024px 高精度参考真值 GT（供后续所有模型离线对比）
        gt_indices = sorted(set([0, len(frames) // 4, len(frames) // 2, (3 * len(frames)) // 4, len(frames) - 1]))
        gt_dir = sdir / "gt_1024"
        gt_dir.mkdir(parents=True, exist_ok=True)
        for gi in gt_indices:
            gt_alpha = gt_runner._infer_birefnet_init_mask(frames[gi], roi, expand_context=True, infer_size=1024)
            gt_u8 = np.clip(np.round(gt_alpha * 255.0), 0, 255).astype(np.uint8)
            cv2.imwrite(str(gt_dir / f"gt_{gi:04d}.png"), gt_u8)

        # 保存首帧带 ROI 框的预览图
        prev = cv2.resize(frames[0], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(
            prev,
            (int(roi.x * 640), int(roi.y * 360)),
            (int((roi.x + roi.w) * 640), int((roi.y + roi.h) * 360)),
            (0, 230, 210),
            2,
        )
        cv2.imwrite(str(sdir / "preview.jpg"), prev)

        meta = {
            "scene_id": scene_id,
            "kind": "positive",
            "room_id": rid,
            "tag": tag,
            "title": title,
            "width": w,
            "height": h,
            "num_frames": len(frames),
            "roi": {"x": roi.x, "y": roi.y, "w": roi.w, "h": roi.h},
            "gt_indices": gt_indices,
        }
        (sdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_scenes.append(meta)
        print(
            f"  [OK] {scene_id}: {len(frames)} 帧, ROI=({roi.x:.2f}, {roi.y:.2f}, {roi.w:.2f}, {roi.h:.2f}), GT={len(gt_indices)} 帧"
        )

        # 顺便从第一个含左侧纯背景的区域构造负样本素材备用
        if neg_source_frame is None and roi.x >= 0.55:
            # 截取左侧无主播区域并放大成 1920x1080 纯背景负样本
            crop = frames[0][:, : int(w * 0.45)]
            neg_source_frame = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    # 构造 1 个无 Live2D 负样本场景（测试 AutoRoiTracker 不会在无主播时误锁）
    if neg_source_frame is not None:
        neg_id = "scene_neg_no_subject"
        ndir = out_eval_dir / neg_id
        ndir.mkdir(parents=True, exist_ok=True)
        nh, nw = neg_source_frame.shape[:2]
        vw = cv2.VideoWriter(str(ndir / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (nw, nh))
        for _ in range(15):
            vw.write(neg_source_frame)
        vw.release()
        cv2.imwrite(str(ndir / "preview.jpg"), cv2.resize(neg_source_frame, (640, 360)))
        neg_meta = {
            "scene_id": neg_id,
            "kind": "negative_no_subject",
            "room_id": "none",
            "tag": "无Live2D纯背景负样本",
            "title": "无人物测试画面",
            "width": nw,
            "height": nh,
            "num_frames": 15,
            "roi": None,
            "gt_indices": [],
        }
        (ndir / "meta.json").write_text(json.dumps(neg_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_scenes.append(neg_meta)
        print(f"\n[OK] 已构造无人物负样本: {neg_id}")

    gt_runner.shutdown()

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_scenes": len(manifest_scenes),
        "scenes": manifest_scenes,
    }
    (out_eval_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n评测集构建完成！共 {len(manifest_scenes)} 个场景 -> {out_eval_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
