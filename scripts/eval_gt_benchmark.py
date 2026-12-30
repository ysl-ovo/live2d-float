"""Live2D Float 像素级真值（GT Alpha）自动化防回归评测套件。

基于免费官方 Live2D 模型 + 真实 B 站直播背景 + H.264 4500kbps YUV420 压缩合成的 6 场景真值集，
对连续 60 帧计算严格学术/工业级真值指标，杜绝伪真值偏差，防止算法改动出现「修这边崩那边」：

核心指标（全部对照精确亚像素 GT_Alpha）：
  - MAD           : Mean Absolute Difference (全图平均绝对误差，越小越好)
  - SAD           : Sum of Absolute Differences (/1000，学术标准尺度)
  - hair_edge_mad : 发丝与半透明轮廓带 (0.02<=GT<=0.95 膨胀3px) 局部 MAD
  - dtSSD_rms     : 动态时间导数误差 RMS( (P_t - P_{t-1}) - (G_t - G_{t-1}) )，剔除正常运动、专杀闪烁与拖影！
  - true_hole_pct : 真实内部穿孔率 (GT>0.95 且 Pred<0.85 的占比)
  - true_leak_pct : 真实背景泄露/虚影率 (GT<0.02 且 Pred>0.05 的占比)
  - fg_p50_ms     : 前台单帧中位耗时 (ms)

可视化输出：
  - 5列诊断总图: 输入 | 精确 GT_Alpha | 预测合成(高对比绿灰底) | 方向性误差图(红=穿孔/青=泄露) | 60帧真值剔除闪烁图
  - 30fps 对比审片视频 (可选 --no-video 跳过)

用法示例：
  uv run python scripts/eval_gt_benchmark.py --bg-mode clean --save-baseline benchmarks/gt_baseline_clean.json
  uv run python scripts/eval_gt_benchmark.py --bg-mode clean --compare benchmarks/gt_baseline_clean.json
  uv run python scripts/eval_gt_benchmark.py --bg-mode offline --no-video
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from live2d_float.config import MattingSettings, RoiBox
from live2d_float.matting.engine import MattingEngine


def _load_video_frames(mp4_path: Path, max_frames: int = 100) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"无法读取测试视频: {mp4_path}")
    return frames


def _make_checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    mask = (((yy // tile) + (xx // tile)) % 2) == 0
    bg = np.empty((h, w, 3), dtype=np.uint8)
    # 柔和深绿/灰绿棋盘格，浅色虚影与暗色穿孔都能一眼看清
    bg[mask] = (64, 152, 82)
    bg[~mask] = (46, 118, 62)
    return bg


def _write_review_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        cctx = stream.codec_context
        cctx.width = w
        cctx.height = h
        cctx.pix_fmt = "yuv420p"
        cctx.bit_rate = 3_500_000
        cctx.options = {"preset": "fast", "g": "30"}
        for fr in frames_bgr:
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()


def _signed_error_vis(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """方向性误差可视化（放大 4x 便于肉眼诊断细微误差）：
    - 红色通道: 真实穿孔 / 漏抠 (gt - pred > 0)
    - 青色通道 (B+G): 真实背景泄露 / 虚影 / 拖影 (pred - gt > 0)
    """
    diff = pred - gt
    hole = np.clip(-diff * 4.0, 0.0, 1.0)
    leak = np.clip(diff * 4.0, 0.0, 1.0)
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    vis[:, :, 2] = (hole * 255.0).astype(np.uint8)  # R = hole (missing fg)
    vis[:, :, 1] = (leak * 255.0).astype(np.uint8)  # G = leak (extra bg/halo)
    vis[:, :, 0] = (leak * 235.0).astype(np.uint8)  # B = leak (cyan)
    return vis


def run_gt_benchmark(
    suite_path: Path,
    bg_mode: str,
    out_dir: Path,
    compare_path: Path | None,
    save_baseline_path: Path | None,
    export_videos: bool,
) -> int:
    if not suite_path.exists():
        raise FileNotFoundError(
            f"未找到真值套件配置: {suite_path}\n"
            "请先运行: uv run --with live2d-py --with glfw --with PyOpenGL python scripts/build_gt_dataset.py"
        )

    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    win_s, win_e = suite.get("default_eval_window", [15, 75])
    thresholds = suite.get("default_thresholds", {})
    tolerances = suite.get("regression_tolerance", {})

    baseline_map: dict[str, dict] = {}
    if compare_path is not None and compare_path.exists():
        base_data = json.loads(compare_path.read_text(encoding="utf-8"))
        for sc in base_data.get("results", []):
            baseline_map[sc["id"]] = sc

    settings = MattingSettings(
        model_id="hybrid_bg",
        device="NPU",
        enable_npu_zero_lag=True,
        npu_static_delay_ms=110,
        hybrid_isnet_interval=2,
        enable_expand_context=True,
        enable_hysteresis_clean=True,
        enable_anchor_filter=True,
        bg_diff_threshold=24.0,
        despill_strength=0.25,
        bottom_fade_ratio=0.0,
    )
    engine = MattingEngine(settings)
    engine.npu_static_runner.ensure_started("NPU")
    print(
        f"[GT Benchmark] Suite={suite['suite_name']} | bg_mode={bg_mode} | Engine={engine.npu_static_runner.status_message}"
    )

    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    results: list[dict] = []
    vis_rows: list[np.ndarray] = []
    any_fail = False

    for sc in suite["scenes"]:
        sid = sc["id"]
        mp4_path = PROJECT_ROOT / sc["video"]
        gt_path = PROJECT_ROOT / sc["gt_alpha"]
        if not mp4_path.exists() or not gt_path.exists():
            print(f"[FAIL] 缺少真值素材: {mp4_path} / {gt_path}")
            any_fail = True
            continue

        frames = _load_video_frames(mp4_path, max_frames=win_e + 15)
        gt_npz = np.load(gt_path)
        gt_alpha_seq = gt_npz["gt_alpha"]  # (N, roi_h, roi_w) uint8

        fh, fw = frames[0].shape[:2]
        rx, ry, rw, rh = sc["roi"]
        roi_box = RoiBox(rx, ry, rw, rh)
        roi_px = roi_box.to_pixels(fw, fh)
        x1, y1, x2, y2 = roi_px

        settings.anchor_x, settings.anchor_y = sc["anchor"]
        engine.update_settings(settings)
        engine.reset_temporal_state()

        if bg_mode == "clean":
            clean_bg_path = PROJECT_ROOT / sc["clean_bg"]
            engine.load_custom_background_image(clean_bg_path, frames[0], roi_box)
            bg_used_label = clean_bg_path.name
        else:
            samp = [frames[i] for i in np.linspace(0, min(len(frames) - 1, 75), 18, dtype=int)]
            bres = engine.build_and_apply_local_static_bg(samp, roi_box)
            bg_used_label = f"offline({bres.elapsed_sec:.1f}s)"

        # 按真实 30fps 节拍流式送入 NpuStaticBgRunner（与真实直播零滞后管线 100% 一致）
        eval_preds: list[np.ndarray] = []
        eval_gts: list[np.ndarray] = []
        eval_bgras: list[np.ndarray] = []
        eval_rois: list[np.ndarray] = []
        fg_times_ms: list[float] = []
        last_device = ""
        emitted = 0

        def _collect_pop(
            bgra: np.ndarray,
            alpha: np.ndarray,
            fms: float,
            dlbl: str,
            _fg_times_ms: list[float] = fg_times_ms,
            _frames: list[np.ndarray] = frames,
            _gt_alpha_seq: list[np.ndarray] = gt_alpha_seq,
            _eval_preds: list[np.ndarray] = eval_preds,
            _eval_gts: list[np.ndarray] = eval_gts,
            _eval_bgras: list[np.ndarray] = eval_bgras,
            _eval_rois: list[np.ndarray] = eval_rois,
            _roi_box: tuple[int, int, int, int] = (x1, y1, x2, y2),
        ) -> None:
            nonlocal last_device, emitted
            last_device = dlbl
            _fg_times_ms.append(fms)
            if win_s <= emitted < win_e and emitted < len(_frames) and emitted < len(_gt_alpha_seq):
                ph, pw = alpha.shape
                gt_u8 = _gt_alpha_seq[emitted]
                if gt_u8.shape != (ph, pw):
                    gt_a = cv2.resize(gt_u8, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                else:
                    gt_a = gt_u8.astype(np.float32) / 255.0
                _eval_preds.append(alpha.copy())
                _eval_gts.append(gt_a)
                _eval_bgras.append(bgra.copy())
                rx1, ry1, rx2, ry2 = _roi_box
                _eval_rois.append(
                    cv2.resize(_frames[emitted][ry1:ry2, rx1:rx2], (pw, ph), interpolation=cv2.INTER_AREA)
                )
            emitted += 1

        n_submit = min(len(frames), len(gt_alpha_seq), win_e + 12)
        for idx in range(n_submit):
            ts = time.perf_counter()
            engine.npu_static_runner.submit(frames[idx], roi_px, ts, settings)
            while True:
                pop = engine.npu_static_runner.pop_ready(settings)
                if pop is None:
                    break
                bgra, alpha, fms, _, dlbl = pop
                _collect_pop(bgra, alpha, fms, dlbl)
            sl = 0.0333 - (time.perf_counter() - ts)
            if sl > 0.001:
                time.sleep(sl)

        # Flush 尾帧凑满 60 帧
        t_fl = time.perf_counter()
        while len(eval_preds) < (win_e - win_s) and (time.perf_counter() - t_fl) < 1.5:
            pop = engine.npu_static_runner.pop_ready(settings, force_flush=True)
            if pop is None:
                time.sleep(0.01)
                continue
            bgra, alpha, fms, _, dlbl = pop
            _collect_pop(bgra, alpha, fms, dlbl)

        # 计算精确像素级真值指标
        mads: list[float] = []
        sads: list[float] = []
        edge_mads: list[float] = []
        true_holes: list[float] = []
        true_leaks: list[float] = []
        dt_sq_means: list[float] = []
        dt_paper_vals: list[float] = []

        ph, pw = eval_preds[0].shape
        dt_err_accum = np.zeros((ph, pw), dtype=np.float32)

        for k in range(len(eval_preds)):
            p = eval_preds[k]
            g = eval_gts[k]
            abs_err = np.abs(p - g)

            mads.append(float(abs_err.mean()))
            sads.append(float(abs_err.sum() / 1000.0))

            # 发丝与半透明轮廓带误差
            edge_raw = ((g >= 0.02) & (g <= 0.95)).astype(np.uint8)
            edge_band = cv2.dilate(edge_raw, k_edge) > 0
            if edge_band.any():
                edge_mads.append(float(abs_err[edge_band].mean()))

            # 真实穿孔（仅在真值绝对实心区 GT > 0.95 计算）
            solid = g > 0.95
            if solid.any():
                true_holes.append(float((p[solid] < 0.85).mean()) * 100.0)
            else:
                true_holes.append(0.0)

            # 真实背景泄露/虚影（仅在真值纯背景区 GT < 0.02 计算）
            pure_bg = g < 0.02
            if pure_bg.any():
                true_leaks.append(float((p[pure_bg] > 0.05).mean()) * 100.0)
            else:
                true_leaks.append(0.0)

            # 动态闪烁与拖影 dtSSD（剔除人物真实运动 dG！）
            if k > 0:
                dp = p - eval_preds[k - 1]
                dg = g - eval_gts[k - 1]
                d_err = dp - dg
                dt_sq_means.append(float((d_err * d_err).mean()))
                dt_paper_vals.append(float((d_err * d_err).sum() / 100.0))
                dt_err_accum += np.abs(d_err)

        mad_mean = float(np.mean(mads))
        sad_mean = float(np.mean(sads))
        edge_mad_mean = float(np.mean(edge_mads)) if edge_mads else 0.0
        dtssd_rms = float(np.sqrt(np.mean(dt_sq_means))) if dt_sq_means else 0.0
        dtssd_paper = float(np.mean(dt_paper_vals)) if dt_paper_vals else 0.0
        hole_mean = float(np.mean(true_holes))
        hole_max = float(np.max(true_holes))
        leak_mean = float(np.mean(true_leaks))
        leak_max = float(np.max(true_leaks))
        fg_p50 = float(np.percentile(fg_times_ms[5:], 50)) if len(fg_times_ms) > 5 else 0.0
        fg_p95 = float(np.percentile(fg_times_ms[5:], 95)) if len(fg_times_ms) > 5 else 0.0

        # 绝对阈值 + 基线防回归判定
        reasons: list[str] = []
        if mad_mean > thresholds.get("mad_max", 0.015):
            reasons.append(f"MAD={mad_mean:.4f}>{thresholds.get('mad_max', 0.015)}")
        if dtssd_rms > thresholds.get("dtssd_max", 0.008):
            reasons.append(f"dtSSD={dtssd_rms:.4f}>{thresholds.get('dtssd_max', 0.008)}")
        if hole_mean > thresholds.get("true_hole_pct_max", 1.2):
            reasons.append(f"hole={hole_mean:.2f}%>{thresholds.get('true_hole_pct_max', 1.2)}%")
        if leak_mean > thresholds.get("true_leak_pct_max", 1.0):
            reasons.append(f"leak={leak_mean:.2f}%>{thresholds.get('true_leak_pct_max', 1.0)}%")
        if fg_p50 > thresholds.get("fg_p50_ms_max", 24.0):
            reasons.append(f"fg_p50={fg_p50:.1f}ms>{thresholds.get('fg_p50_ms_max', 24.0)}ms")

        if sid in baseline_map:
            b = baseline_map[sid]
            for metric_key, tol_key, label in [
                ("mad", "mad_delta", "MAD"),
                ("dtssd_rms", "dtssd_delta", "dtSSD"),
                ("true_hole_pct", "true_hole_pct_delta", "hole"),
                ("true_leak_pct", "true_leak_pct_delta", "leak"),
                ("fg_p50_ms", "fg_p50_ms_delta", "fg_p50"),
            ]:
                cur_v = {
                    "mad": mad_mean,
                    "dtssd_rms": dtssd_rms,
                    "true_hole_pct": hole_mean,
                    "true_leak_pct": leak_mean,
                    "fg_p50_ms": fg_p50,
                }[metric_key]
                base_v = float(b.get(metric_key, cur_v))
                tol = float(tolerances.get(tol_key, 999.0))
                if cur_v - base_v > tol:
                    reasons.append(f"REG:{label} {base_v:.4f}->{cur_v:.4f}(+{cur_v - base_v:.4f})")

        status = "PASS" if not reasons else "FAIL"
        if status == "FAIL":
            any_fail = True

        rec = {
            "id": sid,
            "name": sc["name"],
            "model": sc.get("model", ""),
            "bg_used": bg_used_label,
            "status": status,
            "reasons": reasons,
            "mad": round(mad_mean, 5),
            "sad": round(sad_mean, 3),
            "hair_edge_mad": round(edge_mad_mean, 5),
            "dtssd_rms": round(dtssd_rms, 5),
            "dtssd_paper": round(dtssd_paper, 4),
            "true_hole_pct": round(hole_mean, 3),
            "max_true_hole_pct": round(hole_max, 3),
            "true_leak_pct": round(leak_mean, 3),
            "max_true_leak_pct": round(leak_max, 3),
            "fg_p50_ms": round(fg_p50, 2),
            "fg_p95_ms": round(fg_p95, 2),
            "device": last_device,
        }
        results.append(rec)

        print(
            f"[{status}] {sid:<17} | MAD={mad_mean:.4f} SAD={sad_mean:5.2f} edgeMAD={edge_mad_mean:.4f} "
            f"| dtSSD={dtssd_rms:.4f} | hole={hole_mean:4.2f}% leak={leak_mean:4.2f}% | fg={fg_p50:4.1f}ms ({last_device})"
        )
        if reasons:
            print(f"       -> {', '.join(reasons)}")

        # 构建 5 列高清可视化诊断行（取中间帧展示静态，第 5 列为 60 帧真值剔除闪烁累积热力图）
        mid = len(eval_preds) // 2
        tw, th = 280, 280
        checker = _make_checkerboard(ph, pw)

        # Col 1: 输入帧
        p_in = cv2.resize(eval_rois[mid], (tw, th), interpolation=cv2.INTER_AREA)
        # Col 2: 精确 GT_Alpha
        gt_u8_mid = (eval_gts[mid] * 255.0 + 0.5).astype(np.uint8)
        p_gt = cv2.resize(cv2.cvtColor(gt_u8_mid, cv2.COLOR_GRAY2BGR), (tw, th), interpolation=cv2.INTER_AREA)
        # Col 3: 预测结果叠加高对比棋盘格 (bgra 为 BGR + Alpha)
        bgra_m = eval_bgras[mid]
        a_m = bgra_m[:, :, 3:4].astype(np.float32) / 255.0
        fg_bgr = bgra_m[:, :, :3].astype(np.float32)
        comp_m = np.clip(fg_bgr * a_m + checker.astype(np.float32) * (1.0 - a_m), 0, 255).astype(np.uint8)
        p_pred = cv2.resize(comp_m, (tw, th), interpolation=cv2.INTER_AREA)
        # Col 4: 方向性误差图 (红=穿孔 / 青=泄露或虚影)
        err_vis = _signed_error_vis(eval_preds[mid], eval_gts[mid])
        p_err = cv2.resize(err_vis, (tw, th), interpolation=cv2.INTER_AREA)
        # Col 5: 60帧真值剔除闪烁热力图 (放大 16x，只对非真实运动误差发亮)
        dt_mean = dt_err_accum / max(1, len(eval_preds) - 1)
        dt_u8 = np.clip(dt_mean * 255.0 * 16.0, 0, 255).astype(np.uint8)
        dt_heat = cv2.applyColorMap(dt_u8, cv2.COLORMAP_INFERNO)
        p_flk = cv2.resize(dt_heat, (tw, th), interpolation=cv2.INTER_AREA)

        hdr_color = (90, 235, 130) if status == "PASS" else (90, 110, 255)
        for panel, lbl, col in [
            (p_in, f"{sid} [{status}]", hdr_color),
            (p_gt, f"Exact GT ({sc.get('model', '')})", (235, 245, 255)),
            (p_pred, f"Pred fg={fg_p50:.1f}ms", (235, 245, 255)),
            (p_err, f"Err(R:H{hole_mean:.1f}% C:L{leak_mean:.1f}%)", (235, 245, 255)),
            (p_flk, f"dtSSD={dtssd_rms:.4f} MAD={mad_mean:.4f}", (235, 245, 255)),
        ]:
            cv2.rectangle(panel, (0, 0), (tw, 24), (16, 16, 20), -1)
            cv2.putText(panel, lbl, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

        vis_rows.append(np.hstack([p_in, p_gt, p_pred, p_err, p_flk]))

        # 可选导出 30fps 动态审片视频（左: 输入 | 中: 预测棋盘格 | 右: 实时方向性误差）
        if export_videos:
            vw, vh = 320, 320
            vid_frames: list[np.ndarray] = []
            for k in range(len(eval_preds)):
                r_in = cv2.resize(eval_rois[k], (vw, vh), interpolation=cv2.INTER_AREA)
                bg = eval_bgras[k]
                ak = bg[:, :, 3:4].astype(np.float32) / 255.0
                fb = bg[:, :, :3].astype(np.float32)
                cp = np.clip(fb * ak + checker.astype(np.float32) * (1.0 - ak), 0, 255).astype(np.uint8)
                r_pr = cv2.resize(cp, (vw, vh), interpolation=cv2.INTER_AREA)
                r_er = cv2.resize(_signed_error_vis(eval_preds[k], eval_gts[k]), (vw, vh), interpolation=cv2.INTER_AREA)
                strip = np.hstack([r_in, r_pr, r_er])
                cv2.rectangle(strip, (0, 0), (vw * 3, 24), (14, 14, 18), -1)
                cv2.putText(
                    strip,
                    f"{sid} f={win_s + k:02d} | Input | Pred | Err(Red=Hole, Cyan=Leak)",
                    (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (240, 248, 255),
                    1,
                    cv2.LINE_AA,
                )
                vid_frames.append(strip)
            _write_review_mp4(vid_frames, out_dir / f"gt_review_{bg_mode}_{sid}.mp4", fps=30)

    engine.npu_static_runner.stop()

    # 汇总报告与保存
    summary_img_path = out_dir / f"gt_summary_{bg_mode}.jpg"
    if vis_rows:
        cv2.imwrite(str(summary_img_path), np.vstack(vis_rows), [cv2.IMWRITE_JPEG_QUALITY, 93])

    avg_mad = float(np.mean([r["mad"] for r in results])) if results else 0.0
    avg_dtssd = float(np.mean([r["dtssd_rms"] for r in results])) if results else 0.0
    avg_hole = float(np.mean([r["true_hole_pct"] for r in results])) if results else 0.0
    avg_leak = float(np.mean([r["true_leak_pct"] for r in results])) if results else 0.0

    report = {
        "suite_name": suite["suite_name"],
        "bg_mode": bg_mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": not any_fail,
        "aggregate": {
            "avg_mad": round(avg_mad, 5),
            "avg_dtssd_rms": round(avg_dtssd, 5),
            "avg_true_hole_pct": round(avg_hole, 3),
            "avg_true_leak_pct": round(avg_leak, 3),
        },
        "results": results,
    }
    report_path = out_dir / f"gt_report_{bg_mode}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if save_baseline_path is not None:
        save_baseline_path.parent.mkdir(parents=True, exist_ok=True)
        save_baseline_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[GT Benchmark] Baseline saved -> {save_baseline_path}")

    print(
        f"[GT Benchmark] Aggregate: avg_MAD={avg_mad:.4f} | avg_dtSSD={avg_dtssd:.4f} "
        f"| avg_hole={avg_hole:.2f}% | avg_leak={avg_leak:.2f}%"
    )
    print(f"[GT Benchmark] Summary image -> {summary_img_path}")
    print(f"[GT Benchmark] Overall: {'PASSED' if not any_fail else 'FAILED (THRESHOLD / REGRESSION)'}")
    return 0 if not any_fail else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Live2D Float 像素级真值防回归评测脚本")
    parser.add_argument("--suite", type=Path, default=PROJECT_ROOT / "benchmarks" / "gt_suite.json")
    parser.add_argument("--bg-mode", choices=["clean", "offline"], default="clean")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "benchmarks" / "out")
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--save-baseline", type=Path, default=None)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    rc = run_gt_benchmark(
        suite_path=args.suite,
        bg_mode=args.bg_mode,
        out_dir=args.out_dir,
        compare_path=args.compare,
        save_baseline_path=args.save_baseline,
        export_videos=not args.no_video,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
