"""Live2D Float NPU 固定背景自动化防回归评测套件（60帧全维质检 + Baseline 回归拦截）。

用法示例：
  # 使用精修空背景图跑完整 5 场景 60 帧评测并保存基线
  uv run python scripts/eval_benchmark.py --bg-mode clean --save-baseline benchmarks/baseline_clean.json

  # 改动算法后对比基线，只要任意场景任意指标出现回归即标红 FAIL（退出码 1）
  uv run python scripts/eval_benchmark.py --bg-mode clean --compare benchmarks/baseline_clean.json

  # 同步测试一键本地离线采空背景模式
  uv run python scripts/eval_benchmark.py --bg-mode offline --save-baseline benchmarks/baseline_offline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from live2d_float.config import MattingSettings, RoiBox
from live2d_float.matting.engine import MattingEngine
from live2d_float.matting.postprocess import extract_context_crop


def _load_video_frames(mp4_path: Path, max_frames: int = 90) -> list[np.ndarray]:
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


def _build_reference_zones(
    engine: MattingEngine,
    frames: list[np.ndarray],
    roi_px: tuple[int, int, int, int],
    work_hw: tuple[int, int],
    eval_indices: list[int],
    bg_roi_bgr: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """利用 NPU 大上下文 ISNet + 真实空背景差分构造精准核验区：
    - core_zone: (ISNet > 0.92 且确实与空背景有颜色差异，或位于中心强语义区) 向内腐蚀 ->
      绝不被 ISNet 误判的静止椅背黄毯误导，又能 100% 抓出 T2 缺衣/T4 秃头！
    - bg_zone:   ISNet > 0.12 向外膨胀 18px 之外 -> 100% 抓出飘字、微动窗框漏出、游离虚影！
    """
    x1, y1, x2, y2 = roi_px
    h, w = work_hw
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    bg_work = cv2.resize(bg_roi_bgr, (w, h), interpolation=cv2.INTER_AREA) if bg_roi_bgr is not None else None

    core_zones: list[np.ndarray] = []
    bg_zones: list[np.ndarray] = []
    for idx in eval_indices:
        fr = frames[idx]
        ctx_bgr, (rx1, ry1, rx2, ry2) = extract_context_crop(fr, roi_px, True)
        ch, cw = ctx_bgr.shape[:2]
        rel = (
            rx1 / max(1.0, float(cw)),
            ry1 / max(1.0, float(ch)),
            rx2 / max(1.0, float(cw)),
            ry2 / max(1.0, float(ch)),
        )
        sem = engine.npu_static_runner.infer_single_sync(ctx_bgr, (h, w), rel)
        core_raw = (sem > 0.92).astype(np.uint8)
        if bg_work is not None:
            cur_w = cv2.resize(fr[y1:y2, x1:x2], (w, h), interpolation=cv2.INTER_AREA)
            # 若某区域与精修空背景完全一致 (max diff < 6)，说明它属于空背景中保留的静物（如 T2 椅背黄毯），排除出人物核心真值
            same_as_bg = cv2.absdiff(cur_w, bg_work).max(axis=2) < 6
            core_raw[same_as_bg] = 0
        core = cv2.erode(core_raw, k_erode) > 0
        bg = cv2.dilate((sem > 0.12).astype(np.uint8), k_dilate) == 0
        core_zones.append(core)
        bg_zones.append(bg)
    return core_zones, bg_zones


def run_benchmark(
    suite_path: Path,
    bg_mode: str,
    out_dir: Path,
    compare_path: Path | None,
    save_baseline_path: Path | None,
    export_videos: bool,
) -> int:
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
        f"[Benchmark] Suite={suite['suite_name']} | bg_mode={bg_mode} | Engine={engine.npu_static_runner.status_message}"
    )

    results: list[dict] = []
    vis_rows: list[np.ndarray] = []
    any_fail = False

    for sc in suite["scenes"]:
        sid = sc["id"]
        mp4_path = PROJECT_ROOT / sc["video"]
        if not mp4_path.exists():
            print(f"[SKIP] Missing video: {mp4_path}")
            continue

        frames = _load_video_frames(mp4_path, max_frames=win_e + 15)
        fh, fw = frames[0].shape[:2]
        rx, ry, rw, rh = sc["roi"]
        roi_box = RoiBox(rx, ry, rw, rh)
        roi_px = roi_box.to_pixels(fw, fh)
        x1, y1, x2, y2 = roi_px

        settings.anchor_x, settings.anchor_y = sc["anchor"]
        engine.update_settings(settings)
        engine.reset_temporal_state()

        bg_used_label = ""
        bg_preview_roi = None
        if bg_mode == "clean":
            clean_bg_path = PROJECT_ROOT / sc["clean_bg"]
            if not clean_bg_path.exists():
                print(f"[FAIL] Missing clean_bg for {sid}: {clean_bg_path}")
                any_fail = True
                continue
            engine.load_custom_background_image(clean_bg_path, frames[0], roi_box)
            bg_used_label = clean_bg_path.name
            bg_preview_roi = (
                engine._static_bg_bgr.copy() if engine._static_bg_bgr is not None else frames[0][y1:y2, x1:x2]
            )
        else:
            samp = [frames[i] for i in np.linspace(0, min(len(frames) - 1, 75), 18, dtype=int)]
            bres = engine.build_and_apply_local_static_bg(samp, roi_box)
            bg_used_label = f"offline({bres.elapsed_sec:.1f}s)"
            bg_preview_roi = bres.bg_roi_bgr.copy()

        # 按真实 30fps 节拍流式送入 NpuStaticBgRunner
        alphas: list[np.ndarray] = []
        bgras: list[np.ndarray] = []
        rois_work: list[np.ndarray] = []
        frame_ids: list[int] = []
        fg_ms_list: list[float] = []
        dev_label = ""
        emitted = 0

        for idx in range(min(len(frames), win_e + 10)):
            ts = time.perf_counter()
            engine.npu_static_runner.submit(frames[idx], roi_px, ts, settings)
            while True:
                pop = engine.npu_static_runner.pop_ready(settings)
                if pop is None:
                    break
                bgra, alpha, fms, _, dlbl = pop
                dev_label = dlbl
                fg_ms_list.append(fms)
                if win_s <= emitted < win_e:
                    alphas.append(alpha.copy())
                    bgras.append(bgra.copy())
                    rois_work.append(
                        cv2.resize(
                            frames[emitted][y1:y2, x1:x2],
                            (alpha.shape[1], alpha.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                    )
                    frame_ids.append(emitted)
                emitted += 1
            sl = 0.0333 - (time.perf_counter() - ts)
            if sl > 0.001:
                time.sleep(sl)

        # Flush 尾帧凑满 60 帧
        t_fl = time.perf_counter()
        while len(alphas) < (win_e - win_s) and (time.perf_counter() - t_fl) < 1.5:
            pop = engine.npu_static_runner.pop_ready(settings, force_flush=True)
            if pop is None:
                time.sleep(0.01)
                continue
            bgra, alpha, fms, _, dlbl = pop
            dev_label = dlbl
            fg_ms_list.append(fms)
            if win_s <= emitted < win_e and emitted < len(frames):
                alphas.append(alpha.copy())
                bgras.append(bgra.copy())
                rois_work.append(
                    cv2.resize(
                        frames[emitted][y1:y2, x1:x2], (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_AREA
                    )
                )
                frame_ids.append(emitted)
            emitted += 1

        h, w = alphas[0].shape
        # 1) 核心穿孔与背景泄露检查（抽 10 帧核验）
        probe_local = list(range(0, len(alphas), max(1, len(alphas) // 10)))[:10]
        probe_global = [frame_ids[i] for i in probe_local]
        core_zones, bg_zones = _build_reference_zones(engine, frames, roi_px, (h, w), probe_global, bg_preview_roi)
        core_holes = []
        bg_leaks = []
        for loc_i, cz, bz in zip(probe_local, core_zones, bg_zones, strict=False):
            a = alphas[loc_i]
            if cz.any():
                core_holes.append(float((a[cz] < 0.85).mean()) * 100.0)
            if bz.any():
                bg_leaks.append(float((a[bz] > 0.05).mean()) * 100.0)
        core_hole_pct = float(np.mean(core_holes)) if core_holes else 0.0
        max_core_hole_pct = float(np.max(core_holes)) if core_holes else 0.0
        bg_leak_pct = float(np.mean(bg_leaks)) if bg_leaks else 0.0

        # 2) 静止边缘闪烁率 + 发丝/边缘高频往复锯齿闪烁率 (edge_osc_pct)
        flicker_acc = np.zeros((h, w), dtype=np.float32)
        osc_acc = np.zeros((h, w), dtype=np.float32)
        static_fl_list = []
        edge_osc_list = []

        for i in range(1, len(alphas)):
            img_diff = cv2.absdiff(rois_work[i], rois_work[i - 1]).max(axis=2)
            da = alphas[i] - alphas[i - 1]
            abs_da = np.abs(da)
            sf = np.where(img_diff < 5, abs_da, 0.0)
            flicker_acc += sf
            static_fl_list.append(float((sf > 0.04).mean()) * 100.0)

            if i >= 2:
                da_prev = alphas[i - 1] - alphas[i - 2]
                # 连续两帧一正一负反向跳变（典型发丝缝隙/边缘 15Hz~30Hz 往复闪烁！）
                osc = ((da * da_prev) < -0.0025) & (img_diff < 12)
                osc_acc += osc.astype(np.float32)
                edge_osc_list.append(float(osc.mean()) * 100.0)

        static_flicker_pct = float(np.mean(static_fl_list))
        edge_osc_pct = float(np.mean(edge_osc_list)) if edge_osc_list else 0.0

        # 3) Halo / 淡虚影（取 60 帧均值避免单帧偶然）
        halo_vals = [float(((a > 0.03) & (a < 0.65)).mean()) * 100.0 for a in alphas]
        faint_vals = [float(((a > 0.02) & (a < 0.30)).mean()) * 100.0 for a in alphas]
        halo_pct = float(np.mean(halo_vals))
        faint_pct = float(np.mean(faint_vals))
        fg_p50_ms = float(np.percentile(fg_ms_list[5:], 50)) if len(fg_ms_list) > 5 else 0.0
        fg_p95_ms = float(np.percentile(fg_ms_list[5:], 95)) if len(fg_ms_list) > 5 else 0.0

        # 4) 回归与硬门槛判定
        reasons: list[str] = []
        if core_hole_pct > thresholds.get("max_core_hole_pct", 1.5):
            reasons.append(f"core_hole={core_hole_pct:.2f}%>{thresholds['max_core_hole_pct']}%")
        if bg_leak_pct > thresholds.get("max_bg_leak_pct", 1.5):
            reasons.append(f"bg_leak={bg_leak_pct:.2f}%>{thresholds['max_bg_leak_pct']}%")
        if static_flicker_pct > thresholds.get("max_static_flicker_pct", 0.5):
            reasons.append(f"flicker={static_flicker_pct:.2f}%>{thresholds['max_static_flicker_pct']}%")
        if edge_osc_pct > thresholds.get("max_edge_osc_pct", 0.4):
            reasons.append(f"edge_osc={edge_osc_pct:.2f}%>{thresholds['max_edge_osc_pct']}%")
        if halo_pct > thresholds.get("max_halo_pct", 1.8):
            reasons.append(f"halo={halo_pct:.2f}%>{thresholds['max_halo_pct']}%")
        if fg_p50_ms > thresholds.get("max_fg_p50_ms", 25.0):
            reasons.append(f"fg_p50={fg_p50_ms:.1f}ms>{thresholds['max_fg_p50_ms']}ms")

        delta_str = ""
        if sid in baseline_map:
            b = baseline_map[sid]
            diffs = []
            for key, tol in tolerances.items():
                cur_v = locals()[key]
                base_v = float(b.get(key, cur_v))
                dv = cur_v - base_v
                if dv > tol:
                    reasons.append(f"REGR:{key} {base_v:.2f}->{cur_v:.2f}(+{dv:.2f})")
                diffs.append(f"{key[:4]}:{dv:+.2f}")
            delta_str = " | Δ(" + ",".join(diffs) + ")"

        status = "PASS" if not reasons else "FAIL"
        if status == "FAIL":
            any_fail = True

        rec = {
            "id": sid,
            "name": sc["name"],
            "bg_used": bg_used_label,
            "status": status,
            "reasons": reasons,
            "core_hole_pct": round(core_hole_pct, 3),
            "max_core_hole_pct": round(max_core_hole_pct, 3),
            "bg_leak_pct": round(bg_leak_pct, 3),
            "static_flicker_pct": round(static_flicker_pct, 3),
            "edge_osc_pct": round(edge_osc_pct, 3),
            "halo_pct": round(halo_pct, 3),
            "faint_pct": round(faint_pct, 3),
            "fg_p50_ms": round(fg_p50_ms, 2),
            "fg_p95_ms": round(fg_p95_ms, 2),
            "device": dev_label,
        }
        results.append(rec)
        print(
            f"[{status}] {sid:18s} | hole={core_hole_pct:.2f}% leak={bg_leak_pct:.2f}% "
            f"flk={static_flicker_pct:.2f}% osc={edge_osc_pct:.2f}% halo={halo_pct:.2f}% "
            f"fg={fg_p50_ms:.1f}ms ({dev_label}){delta_str}"
        )
        if reasons:
            print("       -> " + "; ".join(reasons))

        # 导出 30fps 动态审片视频
        if export_videos and bgras:
            bh, bw = bgras[0].shape[:2]
            mp4_out = out_dir / f"bench_{bg_mode}_{sid}.mp4"
            wr = cv2.VideoWriter(str(mp4_out), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (bw, bh))
            bg_c = np.full((bh, bw, 3), 48 if sc.get("is_light_bg") else 160, dtype=np.uint8)
            for bgra in bgras:
                a3 = bgra[:, :, 3:4].astype(np.float32) / 255.0
                comp = np.clip(bgra[:, :, :3].astype(np.float32) + bg_c * (1.0 - a3), 0, 255).astype(np.uint8)
                wr.write(comp)
            wr.release()

        # 4列可视化行：空背景 | 合成图 | Flicker+发丝往复闪烁热力图 | Halo 虚影图
        sz = (280, 280)
        c1 = cv2.resize(bg_preview_roi, sz)
        mid_i = len(bgras) // 2
        mid_bgra = bgras[mid_i]
        mid_a = alphas[mid_i]
        bg_c = np.full((h, w, 3), 48, dtype=np.uint8)
        a3 = mid_bgra[:, :, 3:4].astype(np.float32) / 255.0
        comp = np.clip(mid_bgra[:, :, :3].astype(np.float32) + bg_c * (1.0 - a3), 0, 255).astype(np.uint8)
        c2 = cv2.resize(comp, sz)

        # 把静止闪烁(红橙)与发丝往复锯齿闪烁(刺眼亮青)叠加在一张热力图上！
        fl_u8 = np.clip((flicker_acc / max(1, len(alphas) - 1)) * 255.0 * 14.0, 0, 255).astype(np.uint8)
        c3_raw = cv2.applyColorMap(fl_u8, cv2.COLORMAP_INFERNO)
        osc_hot = (osc_acc / max(1, len(alphas) - 2)) > 0.08
        c3_raw[osc_hot] = (255, 255, 0)  # 亮青 = 往复锯齿闪烁点（如发丝间隙！）
        c3 = cv2.resize(c3_raw, sz, interpolation=cv2.INTER_NEAREST)

        hvis = np.zeros((h, w, 3), dtype=np.uint8)
        hvis[mid_a >= 0.65] = (235, 235, 235)
        hvis[(mid_a > 0.03) & (mid_a < 0.65)] = (255, 0, 255)
        hvis[(mid_a > 0.02) & (mid_a < 0.30)] = (0, 255, 255)
        c4 = cv2.resize(hvis, sz, interpolation=cv2.INTER_NEAREST)

        row = np.hstack([c1, c2, c3, c4])
        cv2.rectangle(row, (0, 0), (1120, 24), (0, 0, 0), -1)
        col_txt = (80, 255, 120) if status == "PASS" else (80, 120, 255)
        cv2.putText(
            row,
            f"[{status}] {sid} | hole={core_hole_pct:.2f}% leak={bg_leak_pct:.2f}% flk={static_flicker_pct:.2f}% osc={edge_osc_pct:.2f}% halo={halo_pct:.2f}% fg={fg_p50_ms:.1f}ms",
            (6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            col_txt,
            1,
            cv2.LINE_AA,
        )
        vis_rows.append(row)

    engine.shutdown()

    summary_img = out_dir / f"bench_summary_{bg_mode}.jpg"
    if vis_rows:
        cv2.imwrite(str(summary_img), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    payload = {
        "suite_name": suite["suite_name"],
        "bg_mode": bg_mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed": not any_fail,
        "results": results,
    }
    report_path = out_dir / f"bench_report_{bg_mode}.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if save_baseline_path is not None:
        save_baseline_path.parent.mkdir(parents=True, exist_ok=True)
        save_baseline_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Benchmark] Baseline saved -> {save_baseline_path}")

    print(f"[Benchmark] Summary image -> {summary_img}")
    print(f"[Benchmark] Overall: {'ALL PASS' if not any_fail else 'FAILED (REGRESSION / THRESHOLD EXCEEDED)'}")
    return 0 if not any_fail else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Live2D Float NPU 固定背景自动化防回归评测套件")
    ap.add_argument("--suite", type=Path, default=PROJECT_ROOT / "benchmarks" / "static_suite.json")
    ap.add_argument("--bg-mode", choices=["clean", "offline"], default="clean")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "benchmarks" / "out")
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--save-baseline", type=Path, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    return run_benchmark(
        suite_path=args.suite,
        bg_mode=args.bg_mode,
        out_dir=args.out_dir,
        compare_path=args.compare,
        save_baseline_path=args.save_baseline,
        export_videos=not args.no_video,
    )


if __name__ == "__main__":
    raise SystemExit(main())
