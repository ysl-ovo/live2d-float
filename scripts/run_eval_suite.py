"""多场景 × 多模型自动化评测套件（基于 eval_dataset/）。

评测维度：
1. AutoRoiTracker 追踪评测：
   - 正样本场景定位成功率、IoU / 边界贴合度、防旧大框卡死（shrink）、帧间稳定性；
   - 无人物负样本拒检率（不误锁背景）。
2. 多模型横向对比评测（可按需 --models 指定子集）：
   - matanyone2_512       : MatAnyone2 CUDA 512p（无周期校准）
   - matanyone2_720       : MatAnyone2 CUDA 720p（无周期校准）
   - matanyone2_720_calib : MatAnyone2 CUDA 720p + 768px 双向清记忆校准（当前线上）
   - birefnet_768_cuda    : BiRefNet-matting CUDA 768px 逐帧上限参考
   - isnet_anime_ov       : OpenVINO ISNet-Anime（核显/CPU 通用基线）
   - birefnet_lite_ov     : OpenVINO BiRefNet-Lite（若本地有模型）
3. 输出：
   - 终端打印 Markdown 汇总表 + 各场景明细表；
   - 保存 JSON 详细指标至 eval_dataset/reports/latest_report.json；
   - 生成多场景 × 多模型并排视觉对比图 eval_dataset/reports/latest_grid.png。

用法:
    uv run --no-sync python scripts/run_eval_suite.py
    uv run --no-sync python scripts/run_eval_suite.py --models matanyone2_512,matanyone2_720,matanyone2_720_calib,isnet_anime_ov,birefnet_768_cuda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from live2d_float.config import PROJECT_ROOT, MattingSettings, RoiBox
from live2d_float.matting.auto_roi_tracker import AutoRoiTracker
from live2d_float.matting.cuda_matanyone2_runner import CudaMatAnyone2Runner
from live2d_float.matting.engine import MattingEngine

EVAL_DIR = PROJECT_ROOT / "eval_dataset"
REPORT_DIR = EVAL_DIR / "reports"

DEFAULT_MODELS = [
    "matanyone2_512",
    "matanyone2_720",
    "matanyone2_720_calib",
    "birefnet_768_cuda",
    "isnet_anime_ov",
]


def _load_clip_frames(clip_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    frames: list[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def _load_gts(scene_dir: Path, gt_indices: list[int]) -> dict[int, np.ndarray]:
    gts: dict[int, np.ndarray] = {}
    for gi in gt_indices:
        p = scene_dir / "gt_1024" / f"gt_{gi:04d}.png"
        if p.exists():
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                gts[gi] = m.astype(np.float32) / 255.0
    return gts


def _box_iou(a: RoiBox, b: RoiBox) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x + a.w, b.x + b.w)
    iy2 = min(a.y + a.h, b.y + b.h)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-6, a.w * a.h + b.w * b.h - inter)
    return inter / union


def _eval_tracker(scenes: list[dict]) -> dict:
    tracker = AutoRoiTracker(ov.Core())
    pos_total = 0
    pos_hit = 0
    pos_ious: list[float] = []
    shrink_ok_cnt = 0
    neg_total = 0
    neg_reject = 0
    details: list[dict] = []

    for sc in scenes:
        sdir = EVAL_DIR / sc["scene_id"]
        frames = _load_clip_frames(sdir / "clip.mp4")
        if not frames:
            continue
        tracker.reset()
        det, _ = tracker._detect_raw_box(frames[0], None)
        if sc["kind"] == "negative_no_subject":
            neg_total += 1
            ok = det is None
            if ok:
                neg_reject += 1
            details.append(
                {
                    "scene_id": sc["scene_id"],
                    "kind": "neg",
                    "rejected": ok,
                    "det": None if det is None else det.__dict__,
                }
            )
        else:
            pos_total += 1
            ref_roi = RoiBox(**sc["roi"])
            if det is not None:
                pos_hit += 1
                iou = _box_iou(det, ref_roi)
                pos_ious.append(iou)
                old_big = RoiBox(max(0.0, ref_roi.x - 0.05), 0.0, min(1.0, ref_roi.w + 0.05), 1.0)
                shrank = not tracker._is_within_deadzone(old_big, det) if ref_roi.h < 0.78 else True
                if shrank:
                    shrink_ok_cnt += 1
            else:
                iou = 0.0
                shrank = False
            details.append(
                {
                    "scene_id": sc["scene_id"],
                    "kind": "pos",
                    "detected": det is not None,
                    "iou": round(iou, 4),
                    "shrink_ok": shrank,
                }
            )

    return {
        "pos_hit_rate": pos_hit / max(1, pos_total),
        "pos_mean_iou": float(np.mean(pos_ious)) if pos_ious else 0.0,
        "shrink_rate": shrink_ok_cnt / max(1, pos_total),
        "neg_reject_rate": neg_reject / max(1, neg_total) if neg_total else 1.0,
        "details": details,
    }


def _compute_metrics(alphas: list[np.ndarray], gts: dict[int, np.ndarray], inf_ms: list[float]) -> dict:
    maes, missed_l, extra_l = [], [], []
    for gi, gt in gts.items():
        if gi >= len(alphas):
            continue
        pr = alphas[gi]
        if pr.shape != gt.shape:
            pr = cv2.resize(pr, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
        maes.append(float(np.abs(gt - pr).mean()))
        missed_l.append(float(((gt > 0.75) & (pr < 0.25)).mean()))
        extra_l.append(float(((gt < 0.15) & (pr > 0.45)).mean()))

    # 全 ROI 帧间边缘抖动（关注半透明过渡与细发区域）
    diffs = []
    for i in range(1, len(alphas)):
        diffs.append(float(np.abs(alphas[i] - alphas[i - 1]).mean()))
    p50_ms = float(np.median(inf_ms)) if inf_ms else 0.0
    p95_ms = float(np.percentile(inf_ms, 95)) if inf_ms else 0.0
    return {
        "mae": float(np.mean(maes)) if maes else 0.0,
        "missed_fg": float(np.mean(missed_l)) if missed_l else 0.0,
        "missed_fg_max": float(np.max(missed_l)) if missed_l else 0.0,
        "extra_bg": float(np.mean(extra_l)) if extra_l else 0.0,
        "extra_bg_max": float(np.max(extra_l)) if extra_l else 0.0,
        "flicker_mean": float(np.mean(diffs)) if diffs else 0.0,
        "flicker_p95": float(np.percentile(diffs, 95)) if diffs else 0.0,
        "inf_p50_ms": p50_ms,
        "inf_p95_ms": p95_ms,
        "est_fps": 1000.0 / max(0.5, p50_ms),
    }


def _eval_model_on_scene(
    model_name: str,
    frames: list[np.ndarray],
    roi: RoiBox,
    gts: dict[int, np.ndarray],
    runners: dict,
) -> tuple[dict, np.ndarray]:
    """在单个场景的完整动态片段上评测指定模型，返回 (指标字典, 中间关键帧 alpha)。"""
    h, w = frames[0].shape[:2]
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    oh, ow = y2 - y1, x2 - x1

    alphas: list[np.ndarray] = []
    inf_ms: list[float] = []

    if model_name in ("matanyone2_512", "matanyone2_720", "matanyone2_720_calib"):
        max_sz = 512 if model_name == "matanyone2_512" else 720
        key = f"m2_{max_sz}"
        if key not in runners:
            r = CudaMatAnyone2Runner(max_size=max_sz)
            r.ensure_loaded()
            runners[key] = r
        r: CudaMatAnyone2Runner = runners[key]
        r.reset()
        use_calib = model_name == "matanyone2_720_calib"
        for i, f in enumerate(frames):
            if use_calib and i > 0 and i % 45 == 0:
                r._last_calib_ts = 0.0  # 在 90 帧短片中模拟每 1.5s 触发一次核查
            bgra, _, ms = r.process_frame_bgra(
                f,
                roi,
                expand_context=True,
                despill_strength=0.25,
                enable_drift_calib=use_calib,
                calib_interval_sec=1.5,
            )
            alphas.append(bgra[:, :, 3].astype(np.float32) / 255.0)
            inf_ms.append(ms)

    elif model_name == "birefnet_768_cuda":
        key = "m2_720"
        if key not in runners:
            r = CudaMatAnyone2Runner(max_size=720)
            r.ensure_loaded()
            runners[key] = r
        r = runners[key]
        # 为加速离线评测，对关键帧 + 连续 15 帧测抖动与耗时
        sample_set = set(gts.keys()) | set(range(min(15, len(frames))))
        last_a = np.zeros((oh, ow), dtype=np.float32)
        for i, f in enumerate(frames):
            if i in sample_set:
                t0 = time.perf_counter()
                a = r._infer_birefnet_init_mask(f, roi, expand_context=True, infer_size=768)
                inf_ms.append((time.perf_counter() - t0) * 1000.0)
                last_a = a
            alphas.append(last_a)

    elif model_name in ("isnet_anime_ov", "birefnet_lite_ov"):
        mid = "isnet_anime" if model_name == "isnet_anime_ov" else "birefnet_lite"
        if model_name not in runners:
            s = MattingSettings(
                model_id=mid,
                device="CPU",
                enable_expand_context=True,
                enable_anchor_filter=False,
                enable_motion_adaptive=False,
                temporal_smooth=0.35,
            )
            runners[model_name] = MattingEngine(s)
        eng: MattingEngine = runners[model_name]
        eng.reset_temporal_state()
        # OpenVINO CPU 较慢，评测关键帧 + 前 12 帧测连续抖动与速度
        sample_set = set(gts.keys()) | set(range(min(12, len(frames))))
        last_a = np.zeros((oh, ow), dtype=np.float32)
        for i, f in enumerate(frames):
            if i in sample_set:
                res = eng.process_frame(f, (x1, y1, x2, y2))
                last_a = res.bgra[:, :, 3].astype(np.float32) / 255.0
                inf_ms.append(res.metrics.infer_ms)
            alphas.append(last_a)
    else:
        raise ValueError(f"未知模型: {model_name}")

    metrics = _compute_metrics(alphas, gts, inf_ms)
    mid_idx = sorted(gts.keys())[len(gts) // 2] if gts else (len(frames) // 2)
    return metrics, alphas[mid_idx]


def _render_comp(bgr: np.ndarray, alpha: np.ndarray, title: str, target_w: int = 240) -> np.ndarray:
    h, w = bgr.shape[:2]
    if alpha.shape != (h, w):
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    chk = np.full((h, w, 3), (45, 50, 60), dtype=np.uint8)
    chk[::16, :] = (65, 70, 82)
    comp = (bgr.astype(np.float32) * alpha[:, :, None] + chk.astype(np.float32) * (1.0 - alpha[:, :, None])).astype(
        np.uint8
    )
    th = max(120, int(round(target_w * h / max(1, w))))
    out = cv2.resize(comp, (target_w, th), interpolation=cv2.INTER_AREA)
    # 统一画布高度 280，底边对齐方便拼整张网格
    canvas = np.full((280, target_w, 3), (28, 32, 40), dtype=np.uint8)
    if th > 252:
        scale = 252.0 / th
        nw = max(16, int(round(target_w * scale)))
        out = cv2.resize(out, (nw, 252), interpolation=cv2.INTER_AREA)
        x0 = (target_w - nw) // 2
        canvas[28 : 28 + 252, x0 : x0 + nw] = out
    else:
        canvas[280 - th : 280, 0:target_w] = out
    cv2.rectangle(canvas, (0, 0), (target_w, 24), (15, 20, 28), -1)
    cv2.putText(canvas, title[:28], (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 235, 220), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    global EVAL_DIR, REPORT_DIR
    parser = argparse.ArgumentParser(description="多场景 × 多模型自动化评测套件")
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS), help="逗号分隔的评测模型列表")
    parser.add_argument("--eval-dir", type=str, default=str(EVAL_DIR), help="评测集目录（默认 eval_dataset）")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    EVAL_DIR = Path(args.eval_dir)
    REPORT_DIR = EVAL_DIR / "reports"

    manifest_path = EVAL_DIR / "manifest.json"
    if not manifest_path.exists():
        print(f"未找到评测集清单 {manifest_path}，请先运行 scripts/build_eval_dataset.py")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes: list[dict] = manifest.get("scenes", [])
    pos_scenes = [s for s in scenes if s.get("kind") == "positive"]
    if not pos_scenes:
        print("评测集中没有正样本场景。")
        return 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== 1. AutoRoiTracker 多场景评测 ==========")
    tracker_res = _eval_tracker(scenes)
    print(
        f"正样本检出率: {tracker_res['pos_hit_rate'] * 100:.1f}% | "
        f"平均 IoU: {tracker_res['pos_mean_iou']:.3f} | "
        f"旧大框收缩率: {tracker_res['shrink_rate'] * 100:.1f}% | "
        f"负样本拒检率: {tracker_res['neg_reject_rate'] * 100:.1f}%"
    )

    print("\n========== 2. 多场景 × 多模型横向评测 ==========")
    runners: dict = {}
    per_model_agg: dict[str, list[dict]] = {m: [] for m in models}
    per_scene_results: dict[str, dict[str, dict]] = {}
    grid_rows: list[np.ndarray] = []

    for sc in pos_scenes:
        sid = sc["scene_id"]
        sdir = EVAL_DIR / sid
        frames = _load_clip_frames(sdir / "clip.mp4")
        roi = RoiBox(**sc["roi"])
        gts = _load_gts(sdir, sc["gt_indices"])
        if not frames or not gts:
            continue
        h, w = frames[0].shape[:2]
        x1, y1, x2, y2 = roi.to_pixels(w, h)
        mid_idx = sorted(gts.keys())[len(gts) // 2]
        mid_bgr = frames[mid_idx][y1:y2, x1:x2]

        print(f"\n--- 场景 {sid} ({sc['tag']}) ---")
        per_scene_results[sid] = {}
        row_tiles = [_render_comp(mid_bgr, gts[mid_idx], f"{sid[-10:]} GT1024")]

        for m in models:
            try:
                met, mid_alpha = _eval_model_on_scene(m, frames, roi, gts, runners)
                per_model_agg[m].append(met)
                per_scene_results[sid][m] = met
                print(
                    f"  {m:22s} | MAE={met['mae']:.4f} | MissedFG={met['missed_fg']:.4f} | "
                    f"ExtraBG={met['extra_bg']:.4f} | Flicker={met['flicker_mean']:.5f} | "
                    f"P50={met['inf_p50_ms']:5.1f}ms ({met['est_fps']:5.1f} FPS)"
                )
                row_tiles.append(_render_comp(mid_bgr, mid_alpha, f"{m} ({met['inf_p50_ms']:.0f}ms)"))
            except Exception as exc:
                print(f"  {m:22s} | [ERROR] {exc}")
                row_tiles.append(_render_comp(mid_bgr, np.zeros(mid_bgr.shape[:2], dtype=np.float32), f"{m} ERR"))

        grid_rows.append(np.hstack(row_tiles))

    # 释放显存与后台线程
    for r in runners.values():
        if hasattr(r, "shutdown"):
            r.shutdown()

    # 汇总表
    summary: dict[str, dict] = {}
    md_lines = [
        "# Live2D Float 多场景 × 多模型评测报告",
        "",
        f"- 评测时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 正样本场景数：{len(pos_scenes)}，总场景数：{len(scenes)}",
        f"- AutoRoiTracker：正样本检出 `{tracker_res['pos_hit_rate'] * 100:.1f}%`，平均 IoU `{tracker_res['pos_mean_iou']:.3f}`，旧大框收缩 `{tracker_res['shrink_rate'] * 100:.1f}%`，负样本拒检 `{tracker_res['neg_reject_rate'] * 100:.1f}%`",
        "",
        "## 模型综合横向对比（跨场景均值）",
        "",
        "| 模型 | MAE ↓ | 漏抠前景 MissedFG ↓ | 多抠背景 ExtraBG ↓ | 帧间抖动 Flicker ↓ | 推理 P50 (ms) ↓ | 理论 FPS ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    print("\n========== 3. 综合汇总表 ==========")
    for m in models:
        lst = per_model_agg[m]
        if not lst:
            continue
        agg = {
            k: float(np.mean([x[k] for x in lst]))
            for k in ("mae", "missed_fg", "extra_bg", "flicker_mean", "inf_p50_ms", "est_fps")
        }
        summary[m] = agg
        line = (
            f"| `{m}` | {agg['mae']:.4f} | {agg['missed_fg']:.4f} | {agg['extra_bg']:.4f} | "
            f"{agg['flicker_mean']:.5f} | {agg['inf_p50_ms']:.1f} | {agg['est_fps']:.1f} |"
        )
        md_lines.append(line)
        print(line)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tracker": tracker_res,
        "summary": summary,
        "per_scene": per_scene_results,
    }
    (REPORT_DIR / "latest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPORT_DIR / "latest_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if grid_rows:
        cv2.imwrite(str(REPORT_DIR / "latest_grid.png"), np.vstack(grid_rows))
        print(f"\n已保存可视化对比图: {REPORT_DIR / 'latest_grid.png'}")
    print(f"已保存评测报告: {REPORT_DIR / 'latest_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
