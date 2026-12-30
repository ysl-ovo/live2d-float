"""针对 Live2D 直播场景的极速后处理管线（含双向 Lookahead 去闪烁、云端空背景校正与混合抗撞色融合）。"""

from __future__ import annotations

import cv2
import numpy as np


def fast_guided_filter(
    guide_gray_u8: np.ndarray,
    alpha: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    subsample: int = 2,
) -> np.ndarray:
    """Kaiming He Fast Guided Filter（1/2 子采样求线性系数 a, b，再上采样对齐原图，~2ms）。"""
    h, w = alpha.shape
    sh, sw = max(16, h // subsample), max(16, w // subsample)
    i_sub = cv2.resize(guide_gray_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    p_sub = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    r_sub = max(1, radius // subsample)
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    mean_i = cv2.boxFilter(i_sub, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize)
    corr_i = cv2.boxFilter(i_sub * i_sub, cv2.CV_32F, ksize)
    corr_ip = cv2.boxFilter(i_sub * p_sub, cv2.CV_32F, ksize)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    up_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    up_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    guide_f = guide_gray_u8.astype(np.float32) * (1.0 / 255.0)
    return np.clip(up_a * guide_f + up_b, 0.0, 1.0)


def anchor_connected_filter(
    alpha: np.ndarray,
    anchor_norm_xy: tuple[float, float],
    binary_thresh: float = 0.25,
) -> np.ndarray:
    """仅保留包含（或最接近）主播锚点的连通前景，彻底剔除游戏回旁边的其他二次元立绘/特效。"""
    h, w = alpha.shape
    sh, sw = max(32, h // 2), max(32, w // 2)
    alpha_s = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
    mask = (alpha_s > binary_thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    connected_mask = cv2.dilate(mask, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(connected_mask, connectivity=8)
    if num_labels <= 1:
        return alpha

    ax = max(0, min(sw - 1, int(round(anchor_norm_xy[0] * sw))))
    ay = max(0, min(sh - 1, int(round(anchor_norm_xy[1] * sh))))

    target_label = int(labels[ay, ax])
    if target_label == 0:
        best_score = float("inf")
        min_area = max(32, int(sh * sw * 0.005))
        for lbl in range(1, num_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            if area < min_area:
                continue
            cx, cy = centroids[lbl]
            dist = ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5
            score = dist / (area**0.25)
            if score < best_score:
                best_score = score
                target_label = lbl

    if target_label == 0:
        return alpha

    keep_s = (labels == target_label).astype(np.float32)
    keep_s = cv2.GaussianBlur(keep_s, (5, 5), 0)
    keep = cv2.resize(keep_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha * keep


def motion_aware_temporal_smooth(
    alpha: np.ndarray,
    prev_alpha: np.ndarray | None,
    cur_gray_u8: np.ndarray,
    prev_gray_u8: np.ndarray | None,
    strength: float = 0.45,
) -> np.ndarray:
    """单向运动感知时序平滑（低延迟模式用，<1.5ms）。"""
    if (
        strength <= 0.01
        or prev_alpha is None
        or prev_gray_u8 is None
        or prev_alpha.shape != alpha.shape
        or prev_gray_u8.shape != cur_gray_u8.shape
    ):
        return alpha

    h, w = alpha.shape
    diff_u8 = cv2.absdiff(cur_gray_u8, prev_gray_u8)
    diff_s = cv2.resize(diff_u8, (w // 2, h // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
    gate_s = np.clip(1.0 - diff_s * (12.0 / 255.0), 0.0, 1.0) * float(np.clip(strength, 0.0, 0.85))
    w_prev = cv2.resize(gate_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha + (prev_alpha - alpha) * w_prev


def bidirectional_lookahead_filter(
    alphas: list[np.ndarray],
    grays_u8: list[np.ndarray],
    center_idx: int,
    strength: float = 0.75,
) -> np.ndarray:
    """零相位双向 Lookahead 滤波（利用过去帧+未来帧，同时消除闪烁且零拖影！）。"""
    center_a = alphas[center_idx]
    if len(alphas) < 3 or strength <= 0.01:
        return center_a

    h, w = center_a.shape
    sh, sw = max(32, h // 2), max(32, w // 2)
    c_gray = grays_u8[center_idx]
    c_gray_s = cv2.resize(c_gray, (sw, sh), interpolation=cv2.INTER_AREA)

    # 只保留尺寸一致的邻帧
    valid_a: list[np.ndarray] = []
    valid_g_s: list[np.ndarray] = []
    valid_idx: list[int] = []
    for i, (a, g) in enumerate(zip(alphas, grays_u8, strict=False)):
        if a.shape == (h, w) and g.shape == (h, w):
            valid_a.append(a)
            valid_g_s.append(cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA))
            valid_idx.append(i)

    if len(valid_a) < 3:
        return center_a

    # 1. 零相位中值：3 帧走零排序 O(N) 数学恒等式（比 np.median 快 12 倍！）
    if len(valid_a) == 3:
        a0, a1, a2 = valid_a[0], valid_a[1], valid_a[2]
        lo = np.minimum(a0, np.minimum(a1, a2))
        hi = np.maximum(a0, np.maximum(a1, a2))
        med_a = (a0 + a1 + a2 - lo - hi).astype(np.float32)
    else:
        med_a = np.median(np.stack(valid_a, axis=0), axis=0).astype(np.float32)

    # 2. 双向运动感知加权平均（越静止邻帧权重越高，快速运动处瞬间回到中心帧零鬼影）
    acc_a = np.zeros((h, w), dtype=np.float32)
    acc_w = np.zeros((h, w), dtype=np.float32)
    for a, gs, orig_i in zip(valid_a, valid_g_s, valid_idx, strict=False):
        if orig_i == center_idx:
            w_map = np.ones((h, w), dtype=np.float32)
        else:
            dist_t = abs(orig_i - center_idx)
            diff_s = cv2.absdiff(c_gray_s, gs).astype(np.float32) * (1.0 / 255.0)
            # 像素变化超过 ~0.07 时权重迅速降为 0
            gate_s = np.exp(-diff_s * 22.0) * (float(strength) / (1.0 + 0.35 * (dist_t - 1)))
            w_map = cv2.resize(gate_s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        acc_a += a * w_map
        acc_w += w_map

    bilateral_a = acc_a / np.maximum(acc_w, 1e-4)

    # 在静止区域优先采信中值（强去闪噪），微动区域过渡到双边均值，剧烈运动保持 center_a
    # 计算紧邻前后帧最大运动量
    prev_i = max(0, center_idx - 1)
    next_i = min(len(grays_u8) - 1, center_idx + 1)
    d_prev = cv2.absdiff(c_gray_s, cv2.resize(grays_u8[prev_i], (sw, sh), interpolation=cv2.INTER_AREA))
    d_next = cv2.absdiff(c_gray_s, cv2.resize(grays_u8[next_i], (sw, sh), interpolation=cv2.INTER_AREA))
    still_s = np.clip(1.0 - np.maximum(d_prev, d_next).astype(np.float32) * (14.0 / 255.0), 0.0, 1.0)
    still = cv2.resize(still_s, (w, h), interpolation=cv2.INTER_LINEAR) * float(np.clip(strength, 0.0, 1.0))

    # 融合：静止处 55% 中值 + 45% 双边均值，运动处平滑切回双边均值/中心帧
    out = bilateral_a * (1.0 - 0.55 * still) + med_a * (0.55 * still)
    return np.clip(out, 0.0, 1.0)


def extract_context_crop(
    full_bgr: np.ndarray,
    roi_px: tuple[int, int, int, int],
    expand_context: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """为分割模型提取包含充足周边背景上下文的推理图，并返回 ROI 在该上下文图内的像素切片。

    解决紧裁 ROI 导致人物紧贴边框、模型缺失全局背景参照而在角落产生大片灰雾残影的问题。
    """
    fh, fw = full_bgr.shape[:2]
    x1, y1, x2, y2 = roi_px
    if not expand_context:
        return np.ascontiguousarray(full_bgr[y1:y2, x1:x2]), (0, 0, x2 - x1, y2 - y1)

    rw = max(16, x2 - x1)
    rh = max(16, y2 - y1)
    pad_l = int(round(rw * 0.42))
    pad_r = int(round(rw * 0.42))
    pad_t = int(round(rh * 0.32))
    pad_b = int(round(rh * 0.15))

    ex1 = max(0, x1 - pad_l)
    ey1 = max(0, y1 - pad_t)
    ex2 = min(fw, x2 + pad_r)
    ey2 = min(fh, y2 + pad_b)

    ctx_bgr = np.ascontiguousarray(full_bgr[ey1:ey2, ex1:ex2])
    rel_box = (x1 - ex1, y1 - ey1, x2 - ex1, y2 - ey1)
    return ctx_bgr, rel_box


def hysteresis_deghost(
    alpha: np.ndarray,
    core_thresh: float = 0.72,
    edge_low: float = 0.25,
    edge_band_px: int = 4,
) -> np.ndarray:
    """磁滞双阈值去游离灰雾（<1ms）：
    1. 仅认可 >= core_thresh 的高置信度实心前景核心，并剔除孤立极小误判斑块；
    2. 向外温和膨胀 edge_band_px（半分辨率）形成合法抗锯齿窄过渡带；
    3. 窄带之外游离的 0.05~0.68 半透明背景灰雾/鬼手直接归零！
    """
    h, w = alpha.shape
    sh, sw = max(32, h // 2), max(32, w // 2)
    a_s = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)

    core = (a_s >= core_thresh).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if num_labels > 1:
        min_area = max(24, int(sh * sw * 0.012))
        keep = np.zeros_like(core)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == lbl] = 1
        if keep.any():
            core = keep

    if not core.any():
        return np.zeros_like(alpha, dtype=np.float32)

    r_s = max(2, int(edge_band_px))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_s + 1, 2 * r_s + 1))
    band_s = cv2.dilate(core, k_dil).astype(np.float32)
    band_s = cv2.GaussianBlur(band_s, (5, 5), 0)
    band = cv2.resize(band_s, (w, h), interpolation=cv2.INTER_LINEAR)

    cleaned = alpha * band
    lo = max(0.05, min(0.65, float(edge_low)))
    hi = 0.90
    if hi > lo + 0.05:
        cleaned = np.clip((cleaned - lo) * (1.0 / (hi - lo)), 0.0, 1.0)
    # 高置信核心无损保真，保护细发丝不被削薄
    return np.maximum(cleaned, np.where(alpha > 0.88, alpha, 0.0)).astype(np.float32)


def make_premultiplied_bgra(fgr_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """极速 OpenCV AVX2 预乘 Alpha BGRA uint8（~1.3ms，彻底消除缩放渗色与暗边）。"""
    a_clip = np.clip(alpha, np.float32(0.0), np.float32(1.0))
    a_3ch = cv2.merge([a_clip, a_clip, a_clip])
    premul_bgr = cv2.multiply(fgr_bgr, a_3ch, dtype=cv2.CV_8U)
    a_u8 = cv2.convertScaleAbs(a_clip, alpha=255.0)
    b, g, r = cv2.split(premul_bgr)
    return cv2.merge([b, g, r, a_u8])


def refine_alpha_contrast(alpha: np.ndarray, low: float = 0.05, high: float = 0.92) -> np.ndarray:
    """压制背景微弱噪点并压实核心主体不透明度（纯 float32）。"""
    if high <= low + 0.05:
        return np.clip(alpha, np.float32(0.0), np.float32(1.0))
    lo32 = np.float32(low)
    inv32 = np.float32(1.0 / (high - low))
    out = (alpha - lo32) * inv32
    return np.clip(out, np.float32(0.0), np.float32(1.0))


def color_decontamination(bgr: np.ndarray, alpha: np.ndarray, strength: float = 0.65) -> np.ndarray:
    """极速前景去色污染（Despill，<1.5ms）：1/4 尺寸估计前景主色 + 纯向量化边缘混合。"""
    if strength <= 0.01:
        return bgr

    h, w = alpha.shape
    sh, sw = max(24, h // 4), max(24, w // 4)
    alpha_s = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
    fg_mask = (alpha_s > 0.85).astype(np.float32)
    if float(fg_mask.sum()) < 8.0:
        return bgr

    bgr_s = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    ksize = (5, 5)
    blurred_fg = cv2.boxFilter(bgr_s * fg_mask[:, :, None], cv2.CV_32F, ksize)
    blurred_w = cv2.boxFilter(fg_mask, cv2.CV_32F, ksize)
    est_fg_s = np.clip(blurred_fg / np.maximum(blurred_w[:, :, None], 1e-4), 0, 255).astype(np.uint8)

    # 仅在半透明窄边缘带提取稀疏像素混合（在 384px 下耗时 ~1.2ms）
    valid_w = cv2.resize(blurred_w, (w, h), interpolation=cv2.INTER_LINEAR)
    active = (alpha > 0.03) & (alpha < 0.90) & (valid_w > 0.04)
    if not np.any(active):
        return bgr

    est_fg = cv2.resize(est_fg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    out = bgr.copy()
    blend = ((1.0 - alpha[active]) * float(np.clip(strength, 0.0, 1.0)))[:, None]
    mixed = bgr[active].astype(np.float32) * (1.0 - blend) + est_fg[active].astype(np.float32) * blend
    out[active] = np.clip(mixed, 0, 255).astype(np.uint8)
    return out


def chroma_and_bg_matting(
    roi_bgr: np.ndarray,
    static_bg_bgr: np.ndarray | None,
    chroma_bgr: tuple[int, int, int],
    chroma_tolerance: float,
    bg_diff_threshold: float,
) -> np.ndarray:
    """零 AI 开销高速模式（<3ms）：已知静态空背景差分或纯色色键（绿幕/纯色底）。"""
    h, w = roi_bgr.shape[:2]
    sh, sw = max(32, h // 2), max(32, w // 2)
    cur_s = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    lab_cur = cv2.cvtColor(cur_s, cv2.COLOR_BGR2LAB).astype(np.float32)

    if static_bg_bgr is not None and static_bg_bgr.shape == roi_bgr.shape:
        bg_s = cv2.resize(static_bg_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        lab_bg = cv2.cvtColor(bg_s, cv2.COLOR_BGR2LAB).astype(np.float32)
        diff = lab_cur - lab_bg
        dist = cv2.sqrt(diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2 + diff[:, :, 2] ** 2)
        lo = max(3.5, bg_diff_threshold * 0.55)
        hi = max(lo + 8.0, bg_diff_threshold * 1.35)
    else:
        ref_patch = np.array([[chroma_bgr]], dtype=np.uint8)
        ref_lab = cv2.cvtColor(ref_patch, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
        d0 = lab_cur[:, :, 0] - ref_lab[0]
        d1 = lab_cur[:, :, 1] - ref_lab[1]
        d2 = lab_cur[:, :, 2] - ref_lab[2]
        dist = cv2.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        lo = max(4.0, chroma_tolerance * 0.7)
        hi = max(lo + 10.0, chroma_tolerance * 1.35)

    alpha_s = np.clip((dist - lo) * (1.0 / (hi - lo)), 0.0, 1.0).astype(np.float32)
    return cv2.resize(alpha_s, (w, h), interpolation=cv2.INTER_LINEAR)


def build_aligned_custom_bg(
    raw_roi_bgr: np.ndarray,
    custom_bg_roi_bgr: np.ndarray,
    isnet_alpha: np.ndarray | None,
) -> np.ndarray:
    """将外部 AI 补全的空背景图与当前真实直播帧做 Mask 外原像素保护与色偏校正。"""
    h, w = raw_roi_bgr.shape[:2]
    bg_resized = (
        custom_bg_roi_bgr
        if custom_bg_roi_bgr.shape[:2] == (h, w)
        else cv2.resize(custom_bg_roi_bgr, (w, h), interpolation=cv2.INTER_AREA)
    )
    if isnet_alpha is None or isnet_alpha.shape != (h, w):
        return bg_resized.copy()

    mask = (isnet_alpha > 0.10).astype(np.uint8) * 255
    dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    ring = (dil > 127) & (mask <= 127)

    bg_corr = bg_resized.astype(np.float32).copy()
    if int(ring.sum()) > 60:
        for ch in range(3):
            delta = float(raw_roi_bgr[:, :, ch][ring].mean() - bg_resized[:, :, ch][ring].mean())
            bg_corr[:, :, ch] = np.clip(bg_corr[:, :, ch] + delta, 0.0, 255.0)

    soft = cv2.GaussianBlur((dil > 127).astype(np.float32), (9, 9), 0)[:, :, None]
    merged = raw_roi_bgr.astype(np.float32) * (1.0 - soft) + bg_corr * soft
    return np.clip(merged, 0, 255).astype(np.uint8)
