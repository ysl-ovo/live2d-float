"""在 1727071052 真实杂谈画面上对比：ISNet-Anime vs LaMa去人补全背景 + BackgroundMattingV2 / Lab差分。"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from huggingface_hub import hf_hub_download

from live2d_float.config import MODELS_DIR, OV_CACHE_DIR, MattingSettings, RoiBox
from live2d_float.matting import MattingEngine
from live2d_float.matting.postprocess import chroma_and_bg_matting, color_decontamination, fast_guided_filter

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "test_1727071052"
OUT_DIR = IMG_DIR / "exp_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def download_exp_models() -> tuple[Path, Path]:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. LaMa Inpainting ONNX
    lama_path = MODELS_DIR / "lama_fp32.onnx"
    if not lama_path.exists():
        print("下载 lama_fp32.onnx (Carve/LaMa-ONNX)...")
        dl = hf_hub_download(repo_id="Carve/LaMa-ONNX", filename="lama_fp32.onnx", local_dir=str(MODELS_DIR))
        lama_path = Path(dl)

    # 2. BackgroundMattingV2 MobileNetV2 ONNX
    bgm_path = MODELS_DIR / "bgm_v2_mobilenetv2_hd.onnx"
    if not bgm_path.exists():
        print("下载 BackgroundMattingV2 MobileNetV2 ONNX...")
        try:
            url = "https://github.com/PeterL1n/BackgroundMattingV2/releases/download/v1.0.0/onnx_mobilenetv2_hd.onnx"
            urllib.request.urlretrieve(url, bgm_path)
        except Exception as exc:
            print(f"GitHub 下载失败 ({exc})，尝试 HuggingFace...")
            dl = hf_hub_download(
                repo_id="onnx-community/BackgroundMattingV2-hd",
                filename="onnx/model.onnx",
                local_dir=str(MODELS_DIR / "bgmv2_hf"),
            )
            bgm_path = Path(dl)

    return lama_path, bgm_path


def run_lama_inpaint(core: ov.Core, lama_path: Path, roi_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    """使用 LaMa ONNX 仅在膨胀 Mask 内补全空背景，Mask 外 100% 保留原像素。"""
    h, w = roi_bgr.shape[:2]
    t0 = time.perf_counter()
    model = core.read_model(str(lama_path))
    compiled = core.compile_model(model, "GPU", {"CACHE_DIR": str(OV_CACHE_DIR)})
    req = compiled.create_infer_request()

    # 膨胀掩码彻底覆盖发丝外沿
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    dilated = cv2.dilate(mask_u8, kernel, iterations=1)

    rgb_512 = cv2.resize(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA)
    m_512 = cv2.resize(dilated, (512, 512), interpolation=cv2.INTER_NEAREST)

    img_in = np.transpose(rgb_512.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    mask_in = (m_512 > 127).astype(np.float32)[None, None, ...]

    inp_names = [i.get_any_name() for i in model.inputs]
    out = req.infer({inp_names[0]: img_in, inp_names[1]: mask_in})
    pred = next(iter(out.values()))[0]  # 3x512x512
    # LaMa 输出可能是 [0, 255] 或 [0, 1]，自适应归一化
    if pred.max() <= 1.5:
        pred = pred * 255.0
    pred_rgb = np.clip(np.transpose(pred, (1, 2, 0)), 0, 255).astype(np.uint8)
    pred_bgr = cv2.resize(cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_CUBIC)

    # 羽化融合边界，Mask 外 100% 保留原图像素！
    soft_m = cv2.GaussianBlur((dilated > 127).astype(np.float32), (9, 9), 0)[:, :, None]
    clean_bg = (roi_bgr.astype(np.float32) * (1.0 - soft_m) + pred_bgr.astype(np.float32) * soft_m).astype(np.uint8)
    print(f"LaMa AI 去人补全背景完成，耗时 {(time.perf_counter() - t0):.2f}s")
    return clean_bg


def test_bgmv2(
    core: ov.Core, bgm_path: Path, roi_bgr: np.ndarray, clean_bg_bgr: np.ndarray
) -> tuple[np.ndarray, float]:
    model = core.read_model(str(bgm_path))
    print("BGMv2 inputs:", [(i.get_any_name(), i.partial_shape) for i in model.inputs])
    print("BGMv2 outputs:", [(o.get_any_name(), o.partial_shape) for o in model.outputs])

    # 对齐到 4 的倍数
    h, w = roi_bgr.shape[:2]
    in_h = max(64, (h // 16) * 16)
    in_w = max(64, (w // 16) * 16)
    src_r = cv2.resize(roi_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)
    bgr_r = cv2.resize(clean_bg_bgr, (in_w, in_h), interpolation=cv2.INTER_AREA)

    src_in = cv2.dnn.blobFromImage(src_r, 1.0 / 255.0, swapRB=True, crop=False)
    bg_in = cv2.dnn.blobFromImage(bgr_r, 1.0 / 255.0, swapRB=True, crop=False)

    compiled = core.compile_model(model, "GPU", {"CACHE_DIR": str(OV_CACHE_DIR), "PERFORMANCE_HINT": "LATENCY"})
    req = compiled.create_infer_request()
    inp_names = [i.get_any_name() for i in model.inputs]
    feed = {inp_names[0]: src_in, inp_names[1]: bg_in}

    # warmup
    for _ in range(5):
        out = req.infer(feed)
    t0 = time.perf_counter()
    for _ in range(30):
        out = req.infer(feed)
    ms = (time.perf_counter() - t0) / 30 * 1000.0

    out_map = {k.get_any_name(): v for k, v in out.items()}
    pha = out_map.get("pha", list(out.values())[0])[0, 0]
    fgr = out_map.get("fgr", list(out.values())[1])[0]

    alpha = np.clip(cv2.resize(pha, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    fgr_rgb = np.clip(np.transpose(fgr, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    fgr_bgr = cv2.resize(cv2.cvtColor(fgr_rgb, cv2.COLOR_RGB2BGR), (w, h), interpolation=cv2.INTER_LINEAR)

    bgra = np.empty((h, w, 4), dtype=np.uint8)
    bgra[:, :, :3] = fgr_bgr
    bgra[:, :, 3] = (alpha * 255.0).astype(np.uint8)
    return bgra, ms


def composite_on_checker(bgra: np.ndarray) -> np.ndarray:
    """叠到浅灰棋盘格上，方便肉眼清晰检查白边/黑边/半透明漏洞。"""
    h, w = bgra.shape[:2]
    ys, xs = np.indices((h, w))
    checker = (((xs // 16) + (ys // 16)) % 2 == 0).astype(np.uint8)
    bg = np.where(checker[:, :, None] == 1, 235, 195).astype(np.float32)
    bg = np.repeat(bg, 3, axis=2)
    a = bgra[:, :, 3:4].astype(np.float32) / 255.0
    comp = bgra[:, :, :3].astype(np.float32) * a + bg * (1.0 - a)
    return np.clip(comp, 0, 255).astype(np.uint8)


def main() -> None:
    lama_path, bgm_path = download_exp_models()
    core = ov.Core()

    frame0 = cv2.imread(str(IMG_DIR / "frame_00.png"))
    frame5 = cv2.imread(str(IMG_DIR / "frame_05.png"))
    h, w = frame0.shape[:2]
    # 框选小松绿人物区（避开左侧弹幕框和右上角时钟）
    roi = RoiBox(0.36, 0.0, 0.54, 1.0)
    x1, y1, x2, y2 = roi.to_pixels(w, h)
    roi0 = np.ascontiguousarray(frame0[y1:y2, x1:x2])
    roi5 = np.ascontiguousarray(frame5[y1:y2, x1:x2])

    # 1. 用 ISNet-Anime 对 frame0 生成参考抠图与 Mask
    isnet = MattingEngine(
        MattingSettings(model_id="isnet_anime", device="GPU", enable_motion_adaptive=False, bottom_fade_ratio=0.0)
    )
    res0 = isnet.process_roi(roi0)
    res5 = isnet.process_roi(roi5)
    # 统一到工作分辨率
    work0 = isnet._limit_work_size(roi0)
    work5 = isnet._limit_work_size(roi5)
    mask0_u8 = (res0.alpha > 0.15).astype(np.uint8) * 255

    # 2. 用 LaMa 在 frame0 上擦除人物补全空背景
    clean_bg = run_lama_inpaint(core, lama_path, work0, mask0_u8)
    cv2.imwrite(str(OUT_DIR / "01_work_frame5.png"), work5)
    cv2.imwrite(str(OUT_DIR / "02_lama_clean_bg.png"), clean_bg)

    # 3. 对比组 A：ISNet-Anime 直接抠 frame5
    cv2.imwrite(str(OUT_DIR / "03_isnet_frame5.png"), composite_on_checker(res5.bgra))

    # 4. 对比组 B：LaMa 空背景 + BackgroundMattingV2 抠 frame5
    bgmv2_bgra, bgmv2_ms = test_bgmv2(core, bgm_path, work5, clean_bg)
    print(f"[BGMv2 MobileNetV2 @ GPU] 纯推理={bgmv2_ms:.2f} ms ({1000 / bgmv2_ms:.1f} FPS)")
    cv2.imwrite(str(OUT_DIR / "04_lama_bgmv2_frame5.png"), composite_on_checker(bgmv2_bgra))

    # 5. 对比组 C：LaMa 空背景 + 增强 Lab 差分 + 引导滤波 抠 frame5
    t0 = time.perf_counter()
    alpha_diff = chroma_and_bg_matting(work5, clean_bg, (0, 255, 0), 42.0, 18.0)
    gray5 = cv2.cvtColor(work5, cv2.COLOR_BGR2GRAY)
    alpha_diff = fast_guided_filter(gray5, alpha_diff, radius=3, eps=5e-4)
    fgr_diff = color_decontamination(work5, alpha_diff, 0.7)
    diff_ms = (time.perf_counter() - t0) * 1000.0
    diff_bgra = np.dstack([fgr_diff, np.clip(alpha_diff * 255, 0, 255).astype(np.uint8)])
    print(f"[LaMa + Lab差分 @ CPU] 总耗时={diff_ms:.2f} ms ({1000 / diff_ms:.1f} FPS)")
    cv2.imwrite(str(OUT_DIR / "05_lama_labdiff_frame5.png"), composite_on_checker(diff_bgra))


if __name__ == "__main__":
    main()
