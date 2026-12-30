"""Live2D Float 抠图与自动追踪端到端回归测试套件。

用法:
    uv run --no-sync python scripts/regression_matting.py <video_path> [out_png_path]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
import torch

from live2d_float.config import RoiBox
from live2d_float.matting.auto_roi_tracker import AutoRoiTracker
from live2d_float.matting.cuda_matanyone2_runner import CudaAsyncBufferedRunner, CudaMatAnyone2Runner


def run_regression(video_path: Path, out_png: Path | None = None) -> int:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) < 60:
        print(f"[FAIL] 视频帧数不足: {len(frames)}")
        return 1

    h, w = frames[0].shape[:2]
    print(f"=== 1. AutoRoiTracker 回归 ({len(frames)} 帧, {w}x{h}) ===")
    tracker = AutoRoiTracker(ov.Core())
    roi, _ = tracker._detect_raw_box(frames[0], None)
    assert roi is not None, "未能检测到主播 ROI"
    x2 = round(roi.x + roi.w, 3)
    y2 = round(roi.y + roi.h, 3)
    old_big = RoiBox(0.70, 0.0, 0.30, 1.0)
    shrink_ok = not tracker._is_within_deadzone(old_big, roi)
    print(f"  detected ROI: {roi} (x2={x2}, y2={y2}), shrink_from_old_big={shrink_ok}")
    assert x2 >= 0.99, f"右侧未吸附贴边可能切马尾: x2={x2}"
    assert roi.y >= 0.30, f"顶部被上方 UI 粘连拉高: y={roi.y}"
    assert shrink_ok, "旧大框未退出死区，无法收缩"

    print("=== 2. 240 帧动态视频端到端抠图 + 双向校准 + 马尾抖动回归 ===")
    runner = CudaMatAnyone2Runner(max_size=720)
    runner.ensure_loaded()
    runner.reset()

    x1, y1, x2_px, y2_px = roi.to_pixels(w, h)
    alphas: list[np.ndarray] = []
    inf_ms: list[float] = []
    for i, f in enumerate(frames):
        # 模拟每 2.5s (75 帧 @ 30fps) 触发一次双向校准检查
        if i > 0 and i % 75 == 0:
            runner._last_calib_ts = 0.0
        bgra, _, ms = runner.process_frame_bgra(
            f,
            roi,
            expand_context=True,
            despill_strength=0.25,
            enable_drift_calib=True,
            calib_interval_sec=2.5,
        )
        alphas.append(bgra[:, :, 3].astype(np.float32) / 255.0)
        inf_ms.append(ms)

    gt_indices = [0, len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4, len(frames) - 1]
    maes, missed_list, extra_list = [], [], []
    tiles = []
    for idx in gt_indices:
        gt = runner._infer_birefnet_init_mask(frames[idx], roi, expand_context=True, infer_size=1024)
        pred = alphas[idx]
        mae = float(np.abs(gt - pred).mean())
        missed = float(((gt > 0.75) & (pred < 0.25)).mean())
        extra = float(((gt < 0.15) & (pred > 0.45)).mean())
        maes.append(mae)
        missed_list.append(missed)
        extra_list.append(extra)
        print(f"  frame {idx:3d}: MAE={mae:.4f} | missed_fg={missed:.4f} | extra_bg={extra:.4f}")

        if out_png is not None:
            bgr = frames[idx][y1:y2_px, x1:x2_px]
            rh, rw = bgr.shape[:2]
            chk = np.full((rh, rw, 3), (45, 50, 60), dtype=np.uint8)
            chk[::16, :] = (65, 70, 82)
            c_pred = (bgr * pred[:, :, None] + chk * (1 - pred[:, :, None])).astype(np.uint8)
            c_gt = (bgr * gt[:, :, None] + chk * (1 - gt[:, :, None])).astype(np.uint8)
            diff = bgr.copy()
            diff[(gt < 0.15) & (pred > 0.45)] = (0, 0, 255)
            diff[(gt > 0.75) & (pred < 0.25)] = (255, 100, 0)
            row = np.hstack(
                [
                    cv2.resize(c_pred, (280, int(280 * rh / rw))),
                    cv2.resize(c_gt, (280, int(280 * rh / rw))),
                    cv2.resize(diff, (280, int(280 * rh / rw))),
                ]
            )
            cv2.rectangle(row, (0, 0), (840, 24), (0, 0, 0), -1)
            cv2.putText(
                row,
                f"f={idx} [PRED | GT1024 | RED=extraBG BLUE=missedFG] missed={missed:.4f} extra={extra:.4f}",
                (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 240, 220),
                1,
                cv2.LINE_AA,
            )
            tiles.append(row)

    tail_diffs = [
        float(
            np.abs(
                alphas[i][int(alphas[i].shape[0] * 0.45) :, int(alphas[i].shape[1] * 0.65) :]
                - alphas[i - 1][int(alphas[i - 1].shape[0] * 0.45) :, int(alphas[i - 1].shape[1] * 0.65) :]
            ).mean()
        )
        for i in range(1, len(alphas))
    ]
    p50_ms = float(np.median(inf_ms))
    tail_mean = float(np.mean(tail_diffs))
    tail_p95 = float(np.percentile(tail_diffs, 95))
    print(
        f"  summary: calibs={runner._calib_count} | inf_p50={p50_ms:.1f}ms | "
        f"MAE_max={max(maes):.4f} | missed_max={max(missed_list):.4f} | extra_max={max(extra_list):.4f} | "
        f"tail_flicker mean={tail_mean:.5f} p95={tail_p95:.5f}"
    )

    if out_png is not None and tiles:
        cv2.imwrite(str(out_png), np.vstack(tiles))
        print(f"  saved visual report: {out_png}")

    assert max(maes) < 0.015, f"MAE 超标: {max(maes)}"
    assert max(missed_list) < 0.005, f"漏抠前景超标: {max(missed_list)}"
    assert max(extra_list) < 0.008, f"多抠背景草超标: {max(extra_list)}"
    assert tail_mean < 0.0012 and tail_p95 < 0.0025, f"马尾抖动超标: mean={tail_mean}, p95={tail_p95}"
    assert p50_ms < 28.0, f"单帧推理过慢: {p50_ms}ms"

    print("=== 3. 人工注入「背景草误入 + 缺手」脏记忆自动恢复回归 ===")
    runner.reset()
    gt_mid = runner._infer_birefnet_init_mask(frames[100], roi, expand_context=True, infer_size=1024)
    dirty = gt_mid.copy()
    rh, rw = dirty.shape
    dirty[int(rh * 0.55) : int(rh * 0.95), int(rw * 0.02) : int(rw * 0.22)] = 1.0  # 注入草
    dirty[int(rh * 0.75) : int(rh * 0.98), int(rw * 0.25) : int(rw * 0.48)] = 0.0  # 注入缺手
    roi_bgr0 = np.ascontiguousarray(frames[90][y1:y2_px, x1:x2_px])
    oh, ow = roi_bgr0.shape[:2]
    scale = min(1.0, runner.max_size / max(oh, ow))
    wh = max(64, int(round(oh * scale / 16.0)) * 16)
    ww = max(64, int(round(ow * scale / 16.0)) * 16)
    work_rgb0 = (
        torch.from_numpy(cv2.cvtColor(cv2.resize(roi_bgr0, (ww, wh)), cv2.COLOR_BGR2RGB))
        .to("cuda")
        .permute(2, 0, 1)
        .float()
        / 255.0
    )
    m_dirty = torch.from_numpy((cv2.resize(dirty, (ww, wh)) > 0.5).astype(np.float32) * 255.0).to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=runner._amp_dtype):
        runner._processor.step(work_rgb0, m_dirty, objects=[1])
        for _ in range(4):
            runner._processor.step(work_rgb0, first_frame_pred=True)
    runner._initialized = True
    runner._last_work_hw = (wh, ww)
    runner._last_calib_ts = 0.0  # 下一帧即触发真实 process_frame_bgra 双向校准
    bgra_rec = None
    for k in range(1, 21):
        bgra_rec, _, _ = runner.process_frame_bgra(
            frames[90 + k],
            roi,
            expand_context=True,
            despill_strength=0.25,
            enable_drift_calib=True,
            calib_interval_sec=2.5,
        )
    a_rec = bgra_rec[:, :, 3].astype(np.float32) / 255.0
    gt_rec = runner._infer_birefnet_init_mask(frames[110], roi, expand_context=True, infer_size=1024)
    rec_missed = float(((gt_rec > 0.75) & (a_rec < 0.25)).mean())
    rec_extra = float(((gt_rec < 0.15) & (a_rec > 0.45)).mean())
    print(f"  recovered after 20f: missed_fg={rec_missed:.4f} | extra_bg={rec_extra:.4f}")
    assert rec_missed < 0.002, f"缺手未恢复: {rec_missed}"
    assert rec_extra < 0.008, f"背景草未清除: {rec_extra}"

    print("=== 4. 异步缓冲输出 1% Low 帧率回归 (30fps 输入 + 450ms 缓冲 + 2.5s 校准) ===")
    async_runner = CudaAsyncBufferedRunner(runner)
    runner.reset()
    async_runner.reset()
    async_runner.ensure_started()
    emit_ts: list[float] = []
    t_start = time.perf_counter()
    for i in range(150):
        target_t = t_start + i / 30.0
        while time.perf_counter() < target_t:
            popped = async_runner.pop_ready(450)
            if popped is not None:
                emit_ts.append(time.perf_counter())
            else:
                time.sleep(0.002)
        async_runner.submit(frames[i], roi, time.perf_counter(), True, 0.25, pts_sec=i / 30.0)
    # 排空最后缓冲
    t_end = time.perf_counter() + 0.6
    while time.perf_counter() < t_end:
        popped = async_runner.pop_ready(450)
        if popped is not None:
            emit_ts.append(time.perf_counter())
        else:
            time.sleep(0.002)
    async_runner.stop()
    gaps = np.diff(emit_ts) * 1000.0 if len(emit_ts) > 10 else np.array([999.0])
    avg_fps = 1000.0 / float(np.mean(gaps))
    p99_ms = float(np.percentile(gaps, 99))
    low1_fps = 1000.0 / max(1.0, p99_ms)
    print(f"  emitted={len(emit_ts)} frames | Avg={avg_fps:.1f} FPS | p99={p99_ms:.1f}ms (1% Low={low1_fps:.1f} FPS)")
    assert low1_fps >= 18.0, f"1% Low 帧率偏低: {low1_fps:.1f} FPS"

    runner.shutdown()
    print("\nALL REGRESSION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/regression_matting.py <video_path> [out_png_path]")
        raise SystemExit(2)
    vp = Path(sys.argv[1])
    op = Path(sys.argv[2]) if len(sys.argv) >= 3 else None
    raise SystemExit(run_regression(vp, op))
