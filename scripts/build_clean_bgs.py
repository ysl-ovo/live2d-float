"""高质量本地离线精修空背景生成器（用于 benchmarks/static_suite.json 黄金测试集）：
结合 NPU ISNet-Anime（二次元躯干/脸部零漏检）与 BiRefNet-Lite（精准剔除背景静物如椅背黄毯/云朵条），
仅抹除真正属于主播的紧凑区域，外围 100% 保留多帧真实像素中位数，中心洞用本地 LaMa 补全。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from live2d_float.config import MODELS_DIR, OV_CACHE_DIR, RoiBox
from live2d_float.matting.bg_builder import _get_lama_request, _inpaint_lama_or_cv2
from live2d_float.matting.npu_static_runner import NpuStaticBgRunner
from live2d_float.matting.postprocess import extract_context_crop


def _load_biref(core: ov.Core):
    p = MODELS_DIR / "birefnet_lite_512_fp16.onnx"
    if not p.exists():
        return None
    dev = "GPU" if "GPU" in core.available_devices else "CPU"
    m = core.read_model(str(p))
    in_name = m.inputs[0].any_name
    req = core.compile_model(m, dev, {"CACHE_DIR": str(OV_CACHE_DIR)}).create_infer_request()
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

    def _infer(ctx_bgr: np.ndarray, out_hw: tuple[int, int], rel_norm: tuple[float, float, float, float]) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(ctx_bgr, (512, 512)), cv2.COLOR_BGR2RGB).astype(np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]
        raw = next(iter(req.infer({in_name: inp}).values()))[0, 0].astype(np.float32)
        mask = (
            1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
            if (raw.min() < -0.05 or raw.max() > 1.05)
            else np.clip(raw, 0, 1)
        )
        mh, mw = mask.shape
        rx1, ry1, rx2, ry2 = rel_norm
        crop = mask[
            int(ry1 * mh) : max(int(ry1 * mh) + 2, int(ry2 * mh)), int(rx1 * mw) : max(int(rx1 * mw) + 2, int(rx2 * mw))
        ]
        return np.clip(cv2.resize(crop, (out_hw[1], out_hw[0])), 0.0, 1.0).astype(np.float32)

    return _infer


def main() -> int:
    suite = json.loads((PROJECT_ROOT / "benchmarks" / "static_suite.json").read_text(encoding="utf-8"))
    core = ov.Core()
    runner = NpuStaticBgRunner(core)
    runner.ensure_started("NPU")
    biref_fn = _load_biref(core)
    lama_req = _get_lama_request(core)

    preview_rows = []
    for sc in suite["scenes"]:
        t0 = time.perf_counter()
        sid = sc["id"]
        mp4 = PROJECT_ROOT / sc["video"]
        out_path = PROJECT_ROOT / sc["clean_bg"]
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(mp4))
        frames = []
        while len(frames) < 120:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()

        fh, fw = frames[0].shape[:2]
        rx, ry, rw, rh = sc["roi"]
        x1, y1, x2, y2 = RoiBox(rx, ry, rw, rh).to_pixels(fw, fh)
        roi_h, roi_w = y2 - y1, x2 - x1

        # 均匀抽 10 帧，分别用 ISNet(NPU) 和 BiRefNet(GPU) 标定
        idxs = np.linspace(0, len(frames) - 1, 10, dtype=int)
        obs = []
        is_masks = []
        bi_masks = []
        for idx in idxs:
            fr = frames[idx]
            ctx, (rx1, ry1, rx2, ry2) = extract_context_crop(fr, (x1, y1, x2, y2), True)
            ch, cw = ctx.shape[:2]
            rel = (
                rx1 / max(1.0, float(cw)),
                ry1 / max(1.0, float(ch)),
                rx2 / max(1.0, float(cw)),
                ry2 / max(1.0, float(ch)),
            )
            m_is = runner.infer_single_sync(ctx, (roi_h, roi_w), rel)
            is_masks.append(m_is)
            if biref_fn is not None:
                m_bi = biref_fn(ctx, (roi_h, roi_w), rel)
                # 只采信未发生漏检的 BiRefNet 帧（面积 >= ISNet 面积的 60%）
                if float((m_bi > 0.35).mean()) >= 0.60 * max(0.05, float((m_is > 0.35).mean())):
                    bi_masks.append(m_bi)
            obs.append(fr[y1:y2, x1:x2])

        # 计算像素跨帧动态范围，用于判断外缘静物（比如 T2 椅背黄毯：BiRefNet 认为是背景 且 跨帧动态极小）
        obs_stack = np.stack(obs, axis=0).astype(np.float32)
        dyn = (np.percentile(obs_stack, 90, axis=0) - np.percentile(obs_stack, 10, axis=0)).max(axis=2)

        # 如果 BiRefNet 有效帧足够，算出其平均置信度，识别出“ISNet 误当成人的外缘静物”
        bi_mean = np.mean(np.stack(bi_masks, axis=0), axis=0) if len(bi_masks) >= 3 else None

        # 构造逐帧紧凑去人掩码（膨胀仅 7x7，绝不侵占 T1 左上角白条！）
        bg_val_list = []
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        for m_is in is_masks:
            if bi_mean is not None:
                # 若某像素 BiRefNet 明确认为不是人 (<0.18) 且它在 10 帧里完全静止 (dyn < 5.5) -> 判定为静物道具（如 T2 椅背黄毯 / T1 白条），予以保留！
                static_bg_prop = (bi_mean < 0.18) & (dyn < 5.5)
                fg = ((m_is > 0.16) & (~static_bg_prop)).astype(np.uint8)
            else:
                fg = (m_is > 0.16).astype(np.uint8)
            fg_dil = cv2.dilate(fg, k_dil)
            if bi_mean is not None:
                fg_dil[(bi_mean < 0.12) & (dyn < 4.5)] = 0
            bg_val_list.append(fg_dil == 0)

        st_v = np.stack(bg_val_list, axis=0)
        valid_cnt = st_v.sum(axis=0)
        masked = obs_stack.copy()
        masked[~st_v] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(masked, axis=0)

        ok_m = (valid_cnt >= 2) & (~np.isnan(med[:, :, 0]))
        base = obs[0].copy()
        base[ok_m] = np.clip(med[ok_m], 0, 255).astype(np.uint8)

        hole = ((~ok_m).astype(np.uint8)) * 255
        hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if bi_mean is not None:
            hole[(bi_mean < 0.10) & (dyn < 4.5)] = 0

        clean_roi = _inpaint_lama_or_cv2(base, hole, lama_req)
        clean_full = frames[0].copy()
        clean_full[y1:y2, x1:x2] = clean_roi
        cv2.imwrite(str(out_path), clean_full, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        print(
            f"{sid:18s} | bi_ok={len(bi_masks)}/10 | real_bg={ok_m.mean() * 100:.1f}% | {time.perf_counter() - t0:.1f}s -> {out_path.name}"
        )
        p1 = cv2.resize(obs[0], (280, 280))
        p2 = cv2.resize(clean_roi, (280, 280))
        row = np.hstack([p1, p2])
        cv2.rectangle(row, (0, 0), (560, 22), (0, 0, 0), -1)
        cv2.putText(
            row,
            f"{sid} | real_bg={ok_m.mean() * 100:.1f}% (bi={len(bi_masks)}/10)",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        preview_rows.append(row)

    runner.stop()
    prev_path = PROJECT_ROOT / "benchmarks" / "out" / "clean_bgs_preview.jpg"
    prev_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(prev_path), np.vstack(preview_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print("Preview saved:", prev_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
