"""NVIDIA CUDA 独显满血实时抠图引擎：MatAnyone2 (720p BF16 + Zero-Sync CUDAGraph) + BiRefNet-matting 首帧引导。

架构优势：
1. 首帧 / 场景切换时用 BiRefNet-matting (1024 FP16) 生成高精度初始掩码，自动锁定 Live2D 主体；
2. 后续逐帧由 MatAnyone2 长时记忆视频抠图流式传播，彻底消除单帧模型的边缘闪烁与动态遮挡抖动；
3. 消除上游 QueryTransformer._get_aux_mask 中 torch.where 引发的隐式 CPU-GPU 同步，
   并将 6 大核心子模块封装进原生 torch.cuda.CUDAGraph，在 RTX 4070 Ti SUPER 上将 720p ROI 耗时
   从 117ms (8.6 FPS) 压榨至 ~15-20ms (50-67 FPS)，且无需任何空背景图或 Lookahead 缓冲。
"""

from __future__ import annotations

import collections
import gc
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ..config import MODELS_DIR, PROJECT_ROOT, RoiBox
from .postprocess import extract_context_crop

MATANYONE2_DIR = MODELS_DIR / "gpu_bench" / "matanyone2"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def is_cuda_available() -> bool:
    """轻量检测当前环境是否可用 NVIDIA CUDA PyTorch 运行时（不提前 import torch，避免拖慢 GUI 启动 6 秒）。"""
    import ctypes
    import importlib.util

    if "torch" in sys.modules:
        try:
            return bool(sys.modules["torch"].cuda.is_available())
        except Exception:
            return False
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        ctypes.WinDLL("nvcuda.dll")
        return True
    except Exception:
        return False


def get_cuda_device_name() -> str:
    if "torch" in sys.modules:
        try:
            t = sys.modules["torch"]
            if t.cuda.is_available():
                return str(t.cuda.get_device_name(0))
        except Exception:
            pass
    return "NVIDIA CUDA GPU"


def _ensure_matanyone2_importable() -> None:
    cand = PROJECT_ROOT / "third_party" / "MatAnyone2"
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


def _ensure_matanyone2_weights() -> Path:
    """确保 MatAnyone2 权重已下载到本地目录（优先使用直连下载，避免 hf-xet 卡顿）。"""
    MATANYONE2_DIR.mkdir(parents=True, exist_ok=True)
    cfg_p = MATANYONE2_DIR / "config.json"
    w_p = MATANYONE2_DIR / "model.safetensors"
    if cfg_p.exists() and w_p.exists() and w_p.stat().st_size > 10_000_000:
        return MATANYONE2_DIR

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    base = f"{hf_endpoint}/PeiqingYang/MatAnyone2/resolve/main"
    if not cfg_p.exists():
        urllib.request.urlretrieve(f"{base}/config.json", cfg_p)
    if not w_p.exists() or w_p.stat().st_size <= 10_000_000:
        tmp = w_p.with_suffix(".safetensors.tmp")
        urllib.request.urlretrieve(f"{base}/model.safetensors", tmp)
        tmp.replace(w_p)
    return MATANYONE2_DIR


class _FullStepGraph:
    """将单对象稳态下的整帧 MatAnyone2 推理 + GPU 后处理融合为单个 CUDAGraph（零 Python 调度、零中间分配、Pinned I/O）。"""

    def __init__(
        self,
        m2,
        processor,
        amp_dtype,
        oh: int,
        ow: int,
        wh: int,
        ww: int,
    ) -> None:
        import torch
        import torch.nn.functional as F
        from matanyone2.model.utils.memory_utils import do_softmax, get_similarity

        self.oh = oh
        self.ow = ow
        self.wh = wh
        self.ww = ww
        self.h16 = wh // 16
        self.w16 = ww // 16
        self.hw = self.h16 * self.w16
        self.top_k = int(processor.memory.top_k)
        self.mem_every = int(processor.mem_every)
        self.amp_dtype = amp_dtype
        self.m2 = m2

        mem = processor.memory
        self.max_work_slots = max(1, int(mem.max_mem_frames))
        self.n_tokens = (1 + self.max_work_slots) * self.hw
        self.cv = int(mem.CV)
        self.ck = int(mem.CK)

        # 预分配锁页 CPU 缓冲区（零 pageable staging copy）
        self.pin_in = torch.empty((oh, ow, 3), dtype=torch.uint8, pin_memory=True)
        self.pin_in_np = self.pin_in.numpy()
        self.pin_out = torch.empty((oh, ow, 4), dtype=torch.uint8, pin_memory=True)
        self.pin_out_np = self.pin_out.numpy()

        # 静态输入/状态/输出显存缓冲区（支持从第 1 帧直接满速运行，未填充槽位由 s_mem_bias=-1e4 屏蔽）
        self.s_roi_bgr = torch.empty((oh, ow, 3), dtype=torch.uint8, device="cuda")
        self.s_despill = torch.tensor(0.25, dtype=torch.float32, device="cuda")
        self.s_bgra_out = torch.empty((oh, ow, 4), dtype=torch.uint8, device="cuda")
        self.s_alpha_work = torch.empty((wh, ww), dtype=torch.float32, device="cuda")

        k0 = mem.work_mem.key[0]
        s0 = mem.work_mem.shrinkage[0]
        v0 = mem.work_mem.value[1]
        self.s_mem_key = torch.zeros((1, self.ck, self.n_tokens), dtype=k0.dtype, device="cuda")
        self.s_mem_shrinkage = torch.ones((1, 1, self.n_tokens), dtype=s0.dtype, device="cuda")
        self.s_mem_value = torch.zeros((1, 1, self.cv, self.n_tokens), dtype=v0.dtype, device="cuda")
        self.s_mem_bias = torch.full((1, self.n_tokens, 1), -1e4, dtype=k0.dtype, device="cuda")

        self.s_obj_v = mem.obj_v[1].unsqueeze(1).unsqueeze(2).detach().clone()
        self.s_sensory = mem.get_sensory([1]).detach().clone()
        self.s_last_mask = processor.last_mask.detach().clone()
        self.s_last_pix_feat = processor.last_pix_feat.detach().clone()
        self.s_last_msk_value = processor.last_msk_value.detach().clone()

        self.s_cur_key = torch.empty((1, self.ck, self.hw), dtype=k0.dtype, device="cuda")
        self.s_cur_shrinkage = torch.empty((1, 1, self.hw), dtype=s0.dtype, device="cuda")

        self._step_cnt = 0
        self._mem_write_idx = 0
        self.sync_from_processor(processor)

        # 备份当前真实时序状态，避免 warmup/capture 污染状态
        bak_sensory = self.s_sensory.clone()
        bak_last_mask = self.s_last_mask.clone()
        bak_last_pix_feat = self.s_last_pix_feat.clone()
        bak_last_msk_value = self.s_last_msk_value.clone()
        bak_obj_v = self.s_obj_v.clone()

        def _forward_full_step() -> None:
            roi_f = self.s_roi_bgr.permute(2, 0, 1).unsqueeze(0).float() * (1.0 / 255.0)
            rgb_f = roi_f.flip(1)
            if (oh, ow) != (wh, ww):
                work_rgb = F.interpolate(rgb_f, size=(wh, ww), mode="bilinear", align_corners=False)
            else:
                work_rgb = rgb_f

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                img_norm = (work_rgb - m2.pixel_mean) / m2.pixel_std
                ms_feat = m2.pixel_encoder(img_norm, None)
                pix_feat = m2.pix_feat_proj(ms_feat[0])
                key, shrinkage, selection = m2.key_proj(ms_feat[0], need_s=True, need_e=True)

                sim = get_similarity(self.s_mem_key, self.s_mem_shrinkage, key.flatten(2), selection.flatten(2))
                sim = sim + self.s_mem_bias
                aff = do_softmax(sim, top_k=self.top_k, inplace=True)
                vis_readout = (self.s_mem_value.view(1, self.cv, self.n_tokens) @ aff).view(
                    1, 1, self.cv, self.h16, self.w16
                )
                uncert_logits = m2.temp_sparity(
                    last_frame_feat=self.s_last_pix_feat,
                    cur_frame_feat=pix_feat,
                    last_mask=self.s_last_mask,
                    mem_val_diff=vis_readout[:, 0] - self.s_last_msk_value[:, 0],
                )
                uncert_prob = torch.sigmoid(uncert_logits).unsqueeze(1)
                vis_readout = vis_readout * uncert_prob + self.s_last_msk_value * (1.0 - uncert_prob)

                pixel_readout = m2.pixel_fusion(pix_feat, vis_readout, self.s_sensory, self.s_last_mask)
                readout_mem, _ = m2.readout_query(pixel_readout, self.s_obj_v)
                new_sensory, _logits, pred_prob_with_bg = m2.segment(
                    ms_feat, readout_mem, self.s_sensory, chunk_size=-1, update_sensory=True
                )
                new_last_mask = pred_prob_with_bg[:, 1:]
                alpha_work = new_last_mask[0, 0]
                others = m2._get_others(new_last_mask)
                msk_value, _ = m2.mask_encoder(
                    img_norm,
                    pix_feat,
                    new_sensory,
                    new_last_mask,
                    others,
                    deep_update=False,
                    chunk_size=-1,
                )

                self.s_sensory.copy_(new_sensory)
                self.s_last_mask.copy_(new_last_mask)
                self.s_last_pix_feat.copy_(pix_feat)
                self.s_last_msk_value.copy_(msk_value)
                self.s_cur_key.copy_(key.flatten(2))
                self.s_cur_shrinkage.copy_(shrinkage.flatten(2))

            a_f = alpha_work.float().clamp_(0.0, 1.0)
            self.s_alpha_work.copy_(a_f)
            if (wh, ww) != (oh, ow):
                a_full = F.interpolate(
                    a_f.unsqueeze(0).unsqueeze(0), size=(oh, ow), mode="bilinear", align_corners=False
                )[0, 0]
            else:
                a_full = a_f

            fgr_bgr = roi_f[0]
            bg_dilated = F.max_pool2d(
                (a_full < 0.08).float().unsqueeze(0).unsqueeze(0), kernel_size=7, stride=1, padding=3
            )[0, 0]
            is_interior = bg_dilated < 0.5
            a_full = torch.where(
                is_interior & (a_full > 0.25),
                ((a_full - 0.25) * 4.0).clamp_(0.0, 1.0),
                a_full,
            )

            sh, sw = max(24, oh // 4), max(24, ow // 4)
            a_s = F.interpolate(a_full.unsqueeze(0).unsqueeze(0), size=(sh, sw), mode="area")
            fg_m = (a_s > 0.85).float()
            bgr_s = F.interpolate(roi_f, size=(sh, sw), mode="area")
            w_blur = F.avg_pool2d(fg_m, kernel_size=5, stride=1, padding=2)
            c_blur = F.avg_pool2d(bgr_s * fg_m, kernel_size=5, stride=1, padding=2)
            est_s = (c_blur / w_blur.clamp_min(1e-4)).clamp_(0.0, 1.0)
            est_full = F.interpolate(est_s, size=(oh, ow), mode="bilinear", align_corners=False)[0]
            valid_w = F.interpolate(w_blur, size=(oh, ow), mode="bilinear", align_corners=False)[0, 0]
            edge_m = ((~is_interior) & (a_full > 0.03) & (a_full < 0.90) & (valid_w > 0.04)).float()
            blend = edge_m * (1.0 - a_full) * self.s_despill
            fgr_bgr = fgr_bgr * (1.0 - blend.unsqueeze(0)) + est_full * blend.unsqueeze(0)

            premul = (fgr_bgr * a_full.unsqueeze(0) * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
            a_u8 = (a_full * 255.0).clamp_(0.0, 255.0).to(torch.uint8).unsqueeze(0)
            bgra_t = torch.cat([premul, a_u8], dim=0).permute(1, 2, 0).contiguous()
            self.s_bgra_out.copy_(bgra_t)

        def _forward_mem_update() -> None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                new_sensory = m2.mask_encoder.sensory_update(self.s_last_msk_value, self.s_sensory)
                self.s_sensory.copy_(new_sensory)
                obj_val, _ = m2.object_summarizer(self.s_last_mask, self.s_last_msk_value, False)
                self.s_obj_v[:, 0, 0, :, :-1].add_(obj_val[:, 0, :, :-1])
                self.s_obj_v[:, 0, 0, :, -1].add_(obj_val[:, 0, :, -1])

        # 在独立 CUDA Stream 上暖机并捕获两个静态图
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(2):
                _forward_full_step()
                _forward_mem_update()
        torch.cuda.current_stream().wait_stream(stream)

        self.step_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.step_graph), torch.inference_mode():
            _forward_full_step()
        torch.cuda.synchronize()
        time.sleep(0.004)

        self.mem_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.mem_graph), torch.inference_mode():
            _forward_mem_update()
        torch.cuda.synchronize()
        time.sleep(0.004)

        # 恢复捕获前的真实时序状态
        self.s_sensory.copy_(bak_sensory)
        self.s_last_mask.copy_(bak_last_mask)
        self.s_last_pix_feat.copy_(bak_last_pix_feat)
        self.s_last_msk_value.copy_(bak_last_msk_value)
        self.s_obj_v.copy_(bak_obj_v)

    def sync_from_processor(self, processor) -> None:
        mem = processor.memory
        k = mem.work_mem.key[0]
        s = mem.work_mem.shrinkage[0]
        v = mem.work_mem.value[1].unsqueeze(1)
        filled = min(self.n_tokens, int(k.shape[-1]))
        self.s_mem_key.zero_()
        self.s_mem_shrinkage.fill_(1.0)
        self.s_mem_value.zero_()
        self.s_mem_bias.fill_(-1e4)
        self.s_mem_key[:, :, :filled].copy_(k[:, :, :filled])
        self.s_mem_shrinkage[:, :, :filled].copy_(s[:, :, :filled])
        self.s_mem_value[:, :, :, :filled].copy_(v[:, :, :, :filled])
        self.s_mem_bias[:, :filled, :].zero_()
        self.s_obj_v.copy_(mem.obj_v[1].unsqueeze(1).unsqueeze(2))
        self.s_sensory.copy_(mem.get_sensory([1]))
        self.s_last_mask.copy_(processor.last_mask)
        self.s_last_pix_feat.copy_(processor.last_pix_feat)
        self.s_last_msk_value.copy_(processor.last_msk_value)
        self._step_cnt = 0
        self._mem_write_idx = max(0, (filled // self.hw) - 1)

    def run_frame(self, roi_bgr: np.ndarray, despill_strength: float) -> np.ndarray:
        import torch

        np.copyto(self.pin_in_np, roi_bgr)
        self.s_roi_bgr.copy_(self.pin_in, non_blocking=True)
        self.s_despill.fill_(float(min(1.0, max(0.0, despill_strength))) if despill_strength > 0.01 else 0.0)
        self.step_graph.replay()

        self._step_cnt += 1
        if self._step_cnt >= self.mem_every:
            self._step_cnt = 0
            self.mem_graph.replay()
            slot = 1 + (self._mem_write_idx % self.max_work_slots)
            off = slot * self.hw
            end = off + self.hw
            self.s_mem_key[:, :, off:end].copy_(self.s_cur_key)
            self.s_mem_shrinkage[:, :, off:end].copy_(self.s_cur_shrinkage)
            self.s_mem_value[:, :, :, off:end].copy_(self.s_last_msk_value.flatten(3))
            self.s_mem_bias[:, off:end, :].zero_()
            self._mem_write_idx += 1

        self.pin_out.copy_(self.s_bgra_out, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return self.pin_out_np.copy()


def _keep_primary_subject(mask_f32: np.ndarray, prev_alpha: np.ndarray | None = None) -> np.ndarray:
    """保留主播主连通域，滤除 ROI 左右外边缘孤立闯入的游戏角色/杂物（不伤飘散发丝与分离手掌）。"""
    h, w = mask_f32.shape[:2]
    if h < 16 or w < 16:
        return mask_f32
    bin_m = (mask_f32 > 0.35).astype(np.uint8)
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if n_lbl <= 2:
        return mask_f32

    prev_fg = (prev_alpha > 0.5) if (prev_alpha is not None and prev_alpha.shape == (h, w)) else None
    best_lbl = 1
    best_score = -1.0
    for lbl in range(1, n_lbl):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 16.0:
            continue
        score = area
        if prev_fg is not None:
            overlap = float((prev_fg & (labels == lbl)).sum())
            score = area * 0.35 + overlap * 2.5
        if score > best_score:
            best_score = score
            best_lbl = lbl

    best_area = float(stats[best_lbl, cv2.CC_STAT_AREA])
    keep = np.zeros((h, w), dtype=np.uint8)
    keep[labels == best_lbl] = 1

    # 仅保留非边缘孤立的合理部件（如分离的发饰/举起的手），剔除贴着最左/最右外边缘的孤立游戏角色残肢
    bx, bw_b = (
        int(stats[best_lbl, cv2.CC_STAT_LEFT]),
        int(stats[best_lbl, cv2.CC_STAT_WIDTH]),
    )
    for lbl in range(1, n_lbl):
        if lbl == best_lbl:
            continue
        x, y, cw, ch, area = stats[lbl]
        if area < max(16.0, best_area * 0.008):
            continue
        # 紧贴最左或最右边缘且与主体在水平方向明显隔离的窄条，判定为旁边闯入的游戏角色/UI 杂物
        touches_left = x <= 2 and (x + cw) < bx - max(4, int(w * 0.03))
        touches_right = (x + cw) >= (w - 2) and x > (bx + bw_b) + max(4, int(w * 0.03))
        if touches_left or touches_right:
            continue
        keep[labels == lbl] = 1

    # 轻度膨胀 3px 保护主连通域外的抗锯齿软边
    keep_soft = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return (mask_f32 * keep_soft.astype(np.float32)).astype(np.float32)


def _patch_matanyone2_zero_sync() -> None:
    """用零同步的 masked_fill 替换 QueryTransformer._get_aux_mask 中的 torch.where，释放 CUDAGraph 加速。"""
    import torch
    from matanyone2.model.transformer.object_transformer import QueryTransformer, aggregate

    if getattr(QueryTransformer._get_aux_mask, "_zero_sync_patched", False):
        return

    def _fast_get_aux_mask(self, logits, selector, seg_pass=False):
        prob = logits.sigmoid() if selector is None else logits.sigmoid() * selector
        logits = aggregate(prob, dim=1)
        is_foreground = logits[:, 1:] >= logits.max(dim=1, keepdim=True)[0]
        foreground_mask = is_foreground.bool().flatten(start_dim=2)
        inv_foreground_mask = ~foreground_mask
        inv_background_mask = foreground_mask
        aux_foreground_mask = (
            inv_foreground_mask.unsqueeze(2)
            .unsqueeze(2)
            .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
            .flatten(start_dim=0, end_dim=2)
        )
        aux_background_mask = (
            inv_background_mask.unsqueeze(2)
            .unsqueeze(2)
            .repeat(1, 1, self.num_heads, self.num_queries // 2, 1)
            .flatten(start_dim=0, end_dim=2)
        )
        aux_mask = torch.cat([aux_foreground_mask, aux_background_mask], dim=1)
        return aux_mask.masked_fill(aux_mask.sum(-1, keepdim=True) == aux_mask.shape[-1], False)

    _fast_get_aux_mask._zero_sync_patched = True  # type: ignore[attr-defined]
    QueryTransformer._get_aux_mask = _fast_get_aux_mask  # type: ignore[method-assign]


class CudaMatAnyone2Runner:
    """RTX 独显实时流式抠图器（BiRefNet-matting 首帧锁定 + MatAnyone2 720p CUDAGraph 逐帧传播）。"""

    def __init__(self, max_size: int = 512) -> None:
        self.max_size = max_size
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._loaded = False
        self._biref_ready = False
        self._status = "未加载 CUDA MatAnyone2"
        self._device_label = "CUDA"
        self._total_vram_gb: float = 16.0

        self._biref = None
        self._biref_mean = None
        self._biref_std = None
        self._m2_model = None
        self._processor = None
        self._amp_dtype = None

        self._initialized = False
        self._last_work_hw: tuple[int, int] | None = None
        self._prev_thumb: np.ndarray | None = None
        self._empty_streak: int = 0
        self._keep_biref_on_gpu: bool = False
        self._last_calib_ts: float = 0.0
        self._calib_count: int = 0
        self._full_graph: _FullStepGraph | None = None
        self._full_graph_key: tuple[int, int, int, int] | None = None
        self._full_graph_synced: bool = False

    @property
    def status_message(self) -> str:
        return self._status

    @property
    def device_label(self) -> str:
        return self._device_label

    @property
    def total_vram_gb(self) -> float:
        return self._total_vram_gb

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def can_fast_detect(self) -> bool:
        return bool(self._biref_ready and self._biref is not None and self._keep_biref_on_gpu)

    def set_max_size(self, max_size: int) -> None:
        """动态更新推理分辨率上限（384/512/720），不相同才在下一帧平滑切换并释放旧 CUDAGraph。"""
        val = max(320, min(768, int(max_size)))
        with self._lock:
            self.max_size = val

    def infer_birefnet_full_mask(
        self,
        full_bgr: np.ndarray,
        infer_size: int = 384,
        wait_timeout: float = 0.08,
    ) -> np.ndarray | None:
        """供 AutoRoiTracker 复用的轻量全图 BiRefNet 检测（零额外 RAM，省掉慢速 OpenVINO CPU 回退）。"""
        import torch

        if not self.can_fast_detect:
            return None
        # 短超时等锁（稳态每帧 GPU 推理仅 10~15ms，80ms 内几乎必能拿到，彻底避免误跌回 3.9s CPU ISNet）
        if not self._lock.acquire(timeout=max(0.0, float(wait_timeout))):
            return None
        try:
            if not self.can_fast_detect:
                return None
            sq = cv2.resize(full_bgr, (infer_size, infer_size), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
            inp = torch.from_numpy(rgb).to("cuda", non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(torch.float16)
            inp = (inp / 255.0 - self._biref_mean) / self._biref_std
            with torch.inference_mode():
                preds = self._biref(inp)[-1].sigmoid()
            mask = preds[0, 0].float().cpu().numpy()
            del inp, preds
            return np.clip(mask.astype(np.float32), 0.0, 1.0)
        except Exception:
            return None
        finally:
            self._lock.release()

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            if not is_cuda_available():
                raise RuntimeError("当前环境未检测到可用的 NVIDIA CUDA GPU")

            import torch
            from transformers import AutoModelForImageSegmentation

            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            # 限制 PyTorch CPU 线程数并关闭 cuDNN benchmark 暴力寻优，防止 Windows 启动与首次推理卡死整个桌面/WDDM！
            try:
                torch.set_num_threads(min(4, max(2, (os.cpu_count() or 4) // 4)))
            except Exception:
                pass
            torch.backends.cudnn.benchmark = False

            gpu_name = get_cuda_device_name()
            short_gpu = gpu_name.replace("NVIDIA GeForce ", "") if gpu_name else "CUDA"
            major, _ = torch.cuda.get_device_capability(0)
            total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
            self._total_vram_gb = float(total_vram_gb)
            # >=12GB 大显存常驻 BiRefNet 于 GPU，使防漂移校准仅需 ~35ms；<12GB 显存用完卸回 CPU 省显存
            keep_biref = total_vram_gb >= 11.5
            self._keep_biref_on_gpu = keep_biref
            if major >= 8 and torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
                amp_tag = "BF16"
            else:
                amp_dtype = torch.float16
                amp_tag = "FP16"
            self._amp_dtype = amp_dtype
            self._device_label = f"{short_gpu} · {amp_tag} CUDAGraph"

            self._status = "正在加载 BiRefNet-matting 首帧高精度引导..."
            device = torch.device("cuda")
            try:
                biref = AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet-matting",
                    trust_remote_code=True,
                    local_files_only=True,
                )
            except Exception:
                biref = AutoModelForImageSegmentation.from_pretrained(
                    "ZhengPeng7/BiRefNet-matting",
                    trust_remote_code=True,
                )
            biref_ready_mod = (
                biref.to(device, dtype=torch.float16).eval() if keep_biref else biref.to(dtype=torch.float16).eval()
            )
            biref_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float16).view(1, 3, 1, 1)
            biref_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float16).view(1, 3, 1, 1)
            # BiRefNet 加载完即立刻向自动追踪开放，无需苦等 MatAnyone2 加载完成
            with self._lock:
                self._biref = biref_ready_mod
                self._biref_mean = biref_mean
                self._biref_std = biref_std
                self._biref_ready = True

            self._status = "正在加载 MatAnyone2 (720p Zero-Sync CUDAGraph)..."
            _ensure_matanyone2_importable()
            _patch_matanyone2_zero_sync()
            weights_dir = _ensure_matanyone2_weights()

            from matanyone2 import InferenceCore, MatAnyone2

            m2 = MatAnyone2.from_pretrained(str(weights_dir)).to(device).eval()
            processor = InferenceCore(m2, device=device)

            with self._lock:
                self._m2_model = m2
                self._processor = processor
                self._loaded = True
                self._initialized = False
                self._full_graph = None
                self._full_graph_key = None
                self._full_graph_synced = False
                self._status = f"就绪: MatAnyone2+BiRefNet ({self._device_label})"

    def reset(self) -> None:
        with self._lock:
            self._initialized = False
            self._last_work_hw = None
            self._prev_thumb = None
            self._empty_streak = 0
            self._full_graph_synced = False
            if self._processor is not None:
                try:
                    self._processor.clear_memory()
                except Exception:
                    pass

    def shutdown(self) -> None:
        with self._lock:
            self.reset()
            self._biref_ready = False
            self._full_graph = None
            self._full_graph_key = None
            self._processor = None
            self._m2_model = None
            self._biref = None
            self._loaded = False
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _infer_birefnet_init_mask(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        expand_context: bool = True,
        infer_size: int = 1024,
    ) -> np.ndarray:
        import torch

        fh, fw = full_bgr.shape[:2]
        roi_px = roi_box.to_pixels(fw, fh)
        x1, y1, x2, y2 = roi_px
        out_h, out_w = y2 - y1, x2 - x1

        ctx_bgr, rel_box = extract_context_crop(full_bgr, roi_px, expand_context=expand_context)
        ch, cw = ctx_bgr.shape[:2]
        rel_norm = (rel_box[0] / cw, rel_box[1] / ch, rel_box[2] / cw, rel_box[3] / ch)

        sq_bgr = cv2.resize(ctx_bgr, (infer_size, infer_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB)
        inp = torch.from_numpy(rgb).to("cuda", non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(torch.float16)
        inp = (inp / 255.0 - self._biref_mean) / self._biref_std
        if not self._keep_biref_on_gpu:
            self._biref.to("cuda", non_blocking=True)
        try:
            with torch.inference_mode():
                preds = self._biref(inp)[-1].sigmoid()
            mask = preds[0, 0].float().cpu().numpy()
        finally:
            del inp
            if not self._keep_biref_on_gpu:
                self._biref.to("cpu")
                torch.cuda.empty_cache()

        mh, mw = mask.shape
        rx1_n, ry1_n, rx2_n, ry2_n = rel_norm
        mx1 = max(0, min(mw - 2, int(round(rx1_n * mw))))
        my1 = max(0, min(mh - 2, int(round(ry1_n * mh))))
        mx2 = max(mx1 + 2, min(mw, int(round(rx2_n * mw))))
        my2 = max(my1 + 2, min(mh, int(round(ry2_n * mh))))
        roi_mask = mask[my1:my2, mx1:mx2]
        if roi_mask.shape != (out_h, out_w):
            roi_mask = cv2.resize(roi_mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(roi_mask.astype(np.float32), 0.0, 1.0)

    def process_frame(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        expand_context: bool = True,
    ) -> tuple[np.ndarray, float]:
        """处理一帧完整画面，返回 (roi_alpha_f32 [H, W], infer_ms)。"""
        import torch

        with self._lock:
            self.ensure_loaded()
            fh, fw = full_bgr.shape[:2]
            x1, y1, x2, y2 = roi_box.to_pixels(fw, fh)
            roi_bgr = np.ascontiguousarray(full_bgr[y1:y2, x1:x2])
            oh, ow = roi_bgr.shape[:2]

            scale = min(1.0, self.max_size / max(oh, ow))
            wh = max(64, int(round(oh * scale / 16.0)) * 16)
            ww = max(64, int(round(ow * scale / 16.0)) * 16)

            # 场景剧烈切换或 ROI 尺寸变更时自动重新锁定主体
            thumb = cv2.resize(roi_bgr, (48, 48), interpolation=cv2.INTER_AREA)
            need_reinit = (not self._initialized) or (self._last_work_hw != (wh, ww))
            if not need_reinit and self._prev_thumb is not None:
                scene_diff = float(cv2.absdiff(thumb, self._prev_thumb).mean())
                if scene_diff > 72.0:
                    need_reinit = True
            self._prev_thumb = thumb

            work_rgb = cv2.cvtColor(
                cv2.resize(roi_bgr, (ww, wh), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2RGB,
            )
            img_t = torch.from_numpy(work_rgb).to("cuda", non_blocking=True).permute(2, 0, 1).float() / 255.0

            t0 = time.perf_counter()
            if need_reinit:
                self._processor.clear_memory()
                init_alpha = self._infer_birefnet_init_mask(full_bgr, roi_box, expand_context=expand_context)
                init_mask = cv2.resize((init_alpha * 255.0).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_LINEAR)
                mask_t = torch.from_numpy((init_mask > 127).astype(np.float32) * 255.0).to("cuda")
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    out_prob = self._processor.step(img_t, mask_t, objects=[1])
                    for _ in range(8):
                        out_prob = self._processor.step(img_t, first_frame_pred=True)
                    alpha_t = self._processor.output_prob_to_mask(out_prob)
                    torch.cuda.synchronize()
                self._initialized = True
                self._last_work_hw = (wh, ww)
                self._empty_streak = 0
            else:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    out_prob = self._processor.step(img_t)
                    alpha_t = self._processor.output_prob_to_mask(out_prob)
                    torch.cuda.synchronize()

            alpha = alpha_t.float().cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            # 如果连续多帧丢失主体（主播短暂离开后回来），自动触发下次重锁
            if float((alpha > 0.5).mean()) < 0.005:
                self._empty_streak += 1
                if self._empty_streak >= 35:
                    self._initialized = False
                    self._empty_streak = 0
            else:
                self._empty_streak = 0

            if alpha.shape != (oh, ow):
                alpha = cv2.resize(alpha, (ow, oh), interpolation=cv2.INTER_LINEAR)
            return np.clip(alpha.astype(np.float32), 0.0, 1.0), infer_ms

    def process_frame_bgra(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        expand_context: bool = True,
        despill_strength: float = 0.25,
        enable_drift_calib: bool = False,
        calib_interval_sec: float = 3.5,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """端到端 GPU 加速输出 (premultiplied_bgra_u8, alpha_f32, infer_ms)，支持周期性 BiRefNet 防绿发/撞色漂移校准。"""
        import torch
        import torch.nn.functional as F

        with self._lock:
            self.ensure_loaded()
            fh, fw = full_bgr.shape[:2]
            x1, y1, x2, y2 = roi_box.to_pixels(fw, fh)
            roi_bgr = np.ascontiguousarray(full_bgr[y1:y2, x1:x2])
            oh, ow = roi_bgr.shape[:2]

            scale = min(1.0, self.max_size / max(oh, ow))
            wh = max(64, int(round(oh * scale / 16.0)) * 16)
            ww = max(64, int(round(ow * scale / 16.0)) * 16)

            # 跨步抽样替代全图 INTER_AREA 缩放，耗时从 ~6ms 降至 <0.02ms
            step_h = max(1, oh // 32)
            step_w = max(1, ow // 32)
            thumb = roi_bgr[::step_h, ::step_w]
            need_reinit = (not self._initialized) or (self._last_work_hw != (wh, ww))
            if (
                not need_reinit
                and self._prev_thumb is not None
                and self._prev_thumb.shape == thumb.shape
                and float(cv2.absdiff(thumb, self._prev_thumb).mean()) > 72.0
            ):
                need_reinit = True
            self._prev_thumb = thumb.copy()

            t0 = time.perf_counter()
            graph_key = (oh, ow, wh, ww)

            # 稳态零同步单图快路径：work_mem 满 5 帧后，整帧 MatAnyone2 + GPU 后处理单次 CUDAGraph.replay() 完成！
            if (
                not need_reinit
                and self._full_graph_synced
                and self._full_graph is not None
                and self._full_graph_key == graph_key
            ):
                bgra_np = self._full_graph.run_frame(roi_bgr, despill_strength)

                # 周期性 BiRefNet 双向漂移校准（与常规路径保持完全一致）
                now_c = time.perf_counter()
                if enable_drift_calib and (now_c - self._last_calib_ts >= calib_interval_sec):
                    self._last_calib_ts = now_c
                    ref_alpha = self._infer_birefnet_init_mask(
                        full_bgr, roi_box, expand_context=expand_context, infer_size=768
                    )
                    ref_work = cv2.resize(ref_alpha, (ww, wh), interpolation=cv2.INTER_LINEAR)
                    m2_work = self._full_graph.s_alpha_work.cpu().numpy()
                    ref_work = _keep_primary_subject(ref_work, m2_work)
                    missed = (ref_work > 0.72) & (m2_work < 0.28)
                    extra_bg = (ref_work < 0.15) & (m2_work > 0.45)
                    if float(missed.mean()) > 0.006 or float(extra_bg.mean()) > 0.006:
                        roi_t = torch.from_numpy(roi_bgr).to("cuda", non_blocking=True)
                        roi_f = roi_t.permute(2, 0, 1).unsqueeze(0).float() * (1.0 / 255.0)
                        rgb_f = roi_f[:, [2, 1, 0], :, :]
                        work_rgb = (
                            F.interpolate(rgb_f, size=(wh, ww), mode="bilinear", align_corners=False)[0]
                            if (oh, ow) != (wh, ww)
                            else rgb_f[0]
                        )
                        mask_t = torch.from_numpy((ref_work > 0.5).astype(np.float32) * 255.0).to("cuda")
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                            self._processor.clear_memory()
                            out_prob = self._processor.step(work_rgb, mask_t, objects=[1])
                            out_prob = self._processor.step(work_rgb, first_frame_pred=True)
                            alpha_work = self._processor.output_prob_to_mask(out_prob)
                        self._calib_count += 1
                        # 直接将重锚定后的首帧永久记忆同步回已捕获的 FullStepGraph（零重新捕获、下一帧继续满速！）
                        self._full_graph.sync_from_processor(self._processor)
                        # 用重锚定后的 alpha 重算当前帧 BGRA
                        with torch.inference_mode():
                            a_f = alpha_work.float().clamp_(0.0, 1.0)
                            a_full = (
                                F.interpolate(
                                    a_f.unsqueeze(0).unsqueeze(0), size=(oh, ow), mode="bilinear", align_corners=False
                                )[0, 0]
                                if (wh, ww) != (oh, ow)
                                else a_f
                            )
                            bg_dilated = F.max_pool2d(
                                (a_full < 0.08).float().unsqueeze(0).unsqueeze(0), kernel_size=7, stride=1, padding=3
                            )[0, 0]
                            is_interior = bg_dilated < 0.5
                            a_full = torch.where(
                                is_interior & (a_full > 0.25),
                                ((a_full - 0.25) * 4.0).clamp_(0.0, 1.0),
                                a_full,
                            )
                            premul = (roi_f[0] * a_full.unsqueeze(0) * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
                            a_u8 = (a_full * 255.0).clamp_(0.0, 255.0).to(torch.uint8).unsqueeze(0)
                            bgra_np = torch.cat([premul, a_u8], dim=0).permute(1, 2, 0).contiguous().cpu().numpy()

                fg_ratio = float((bgra_np[::4, ::4, 3] > 127).mean())
                infer_ms = (time.perf_counter() - t0) * 1000.0
                if fg_ratio < 0.005:
                    self._empty_streak += 1
                    if self._empty_streak >= 35:
                        self._initialized = False
                        self._full_graph_synced = False
                        self._empty_streak = 0
                else:
                    self._empty_streak = 0
                return bgra_np, np.empty((0, 0), dtype=np.float32), infer_ms

            # 常规 / 暖机路径（首帧初始化或 work_mem 未满 5 帧期间）
            roi_t = torch.from_numpy(roi_bgr).to("cuda", non_blocking=True)  # (oh, ow, 3) uint8 BGR
            roi_f = roi_t.permute(2, 0, 1).unsqueeze(0).float() * (1.0 / 255.0)  # (1, 3, oh, ow) BGR
            rgb_f = roi_f[:, [2, 1, 0], :, :]
            if (oh, ow) != (wh, ww):
                work_rgb = F.interpolate(rgb_f, size=(wh, ww), mode="bilinear", align_corners=False)[0]
            else:
                work_rgb = rgb_f[0]

            if need_reinit:
                if self._full_graph_key is not None and self._full_graph_key != graph_key:
                    self._full_graph = None
                    self._full_graph_key = None
                    torch.cuda.empty_cache()
                self._full_graph_synced = False
                self._processor.clear_memory()
                init_alpha = self._infer_birefnet_init_mask(full_bgr, roi_box, expand_context=expand_context)
                init_alpha = _keep_primary_subject(init_alpha, None)
                init_mask = cv2.resize((init_alpha * 255.0).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_LINEAR)
                mask_t = torch.from_numpy((init_mask > 127).astype(np.float32) * 255.0).to("cuda")
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    out_prob = self._processor.step(work_rgb, mask_t, objects=[1])
                    for _ in range(8):
                        out_prob = self._processor.step(work_rgb, first_frame_pred=True)
                    alpha_work = self._processor.output_prob_to_mask(out_prob)
                self._initialized = True
                self._last_work_hw = (wh, ww)
                self._empty_streak = 0
                self._last_calib_ts = time.perf_counter()
                # 首帧初始化完成即同步/捕获整帧单图，从第 1 帧起全程满速（彻底消灭前 20 帧 eager 慢速暖机期）
                mem = self._processor.memory
                if not mem.use_long_term and 0 in mem.work_mem.key:
                    if self._full_graph is None or self._full_graph_key != graph_key:
                        self._full_graph = None
                        self._full_graph_key = None
                        torch.cuda.empty_cache()
                        self._full_graph = _FullStepGraph(
                            self._m2_model, self._processor, self._amp_dtype, oh, ow, wh, ww
                        )
                        self._full_graph_key = graph_key
                    else:
                        self._full_graph.sync_from_processor(self._processor)
                    self._full_graph_synced = True
            else:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                    out_prob = self._processor.step(work_rgb)
                    alpha_work = self._processor.output_prob_to_mask(out_prob)

                # 防绿发穿孔/缺手 & 防背景杂物（如背后盆栽）混入的双向漂移校准：
                # 使用 768px 高精度 BiRefNet + 主连通域过滤（防边缘闯入游戏角色），触发时清记忆重锚定！
                now_c = time.perf_counter()
                if enable_drift_calib and (now_c - self._last_calib_ts >= calib_interval_sec):
                    self._last_calib_ts = now_c
                    ref_alpha = self._infer_birefnet_init_mask(
                        full_bgr, roi_box, expand_context=expand_context, infer_size=768
                    )
                    ref_work = cv2.resize(ref_alpha, (ww, wh), interpolation=cv2.INTER_LINEAR)
                    m2_work = alpha_work.float().cpu().numpy()
                    ref_work = _keep_primary_subject(ref_work, m2_work)
                    # 双向检测：1) 主体局部漏抠（举手/绿发/马尾缺失） 2) 背景杂物误入（背后盆栽/家具粘连）
                    missed = (ref_work > 0.72) & (m2_work < 0.28)
                    extra_bg = (ref_work < 0.15) & (m2_work > 0.45)
                    if float(missed.mean()) > 0.006 or float(extra_bg.mean()) > 0.006:
                        mask_t = torch.from_numpy((ref_work > 0.5).astype(np.float32) * 255.0).to("cuda")
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=self._amp_dtype):
                            self._processor.clear_memory()
                            out_prob = self._processor.step(work_rgb, mask_t, objects=[1])
                            out_prob = self._processor.step(work_rgb, first_frame_pred=True)
                            alpha_work = self._processor.output_prob_to_mask(out_prob)
                        self._calib_count += 1

            with torch.inference_mode():
                a_f = alpha_work.float().clamp_(0.0, 1.0)
                if (wh, ww) != (oh, ow):
                    a_full = F.interpolate(
                        a_f.unsqueeze(0).unsqueeze(0), size=(oh, ow), mode="bilinear", align_corners=False
                    )[0, 0]
                else:
                    a_full = a_f

                fgr_bgr = roi_f[0]  # (3, oh, ow) [0, 1]
                # Live2D 内部实心压实：区分「真正外轮廓边缘 (距背景 <=3px)」与「主体内部」
                # 防止灰发/白发与灰白背景撞色时，头发内部掉成半透明导致透出桌面底色（发暗变色 + 内部闪烁）
                bg_dilated = F.max_pool2d(
                    (a_full < 0.08).float().unsqueeze(0).unsqueeze(0), kernel_size=7, stride=1, padding=3
                )[0, 0]
                is_interior = bg_dilated < 0.5
                # 主体内部凡非背景像素直接平滑压实到 1.0，保留最外圈 3px 完整发丝抗锯齿软边
                a_full = torch.where(
                    is_interior & (a_full > 0.25),
                    ((a_full - 0.25) * 4.0).clamp_(0.0, 1.0),
                    a_full,
                )

                # GPU 快速边缘去色污染 (Despill, <0.2ms)：严格仅作用于外轮廓软边，绝不染偏头发内部原色！
                if despill_strength > 0.01:
                    sh, sw = max(24, oh // 4), max(24, ow // 4)
                    a_s = F.interpolate(a_full.unsqueeze(0).unsqueeze(0), size=(sh, sw), mode="area")
                    fg_m = (a_s > 0.85).float()
                    bgr_s = F.interpolate(roi_f, size=(sh, sw), mode="area")
                    w_blur = F.avg_pool2d(fg_m, kernel_size=5, stride=1, padding=2)
                    c_blur = F.avg_pool2d(bgr_s * fg_m, kernel_size=5, stride=1, padding=2)
                    est_s = (c_blur / w_blur.clamp_min(1e-4)).clamp_(0.0, 1.0)
                    est_full = F.interpolate(est_s, size=(oh, ow), mode="bilinear", align_corners=False)[0]
                    valid_w = F.interpolate(w_blur, size=(oh, ow), mode="bilinear", align_corners=False)[0, 0]
                    edge_m = ((~is_interior) & (a_full > 0.03) & (a_full < 0.90) & (valid_w > 0.04)).float()
                    blend = edge_m * (1.0 - a_full) * float(min(1.0, max(0.0, despill_strength)))
                    fgr_bgr = fgr_bgr * (1.0 - blend.unsqueeze(0)) + est_full * blend.unsqueeze(0)

                # GPU 预乘 Alpha BGRA uint8（跳过无用的 float32 alpha GPU->CPU 回传，省一半 PCIe 带宽）
                premul = (fgr_bgr * a_full.unsqueeze(0) * 255.0).clamp_(0.0, 255.0).to(torch.uint8)
                a_u8 = (a_full * 255.0).clamp_(0.0, 255.0).to(torch.uint8).unsqueeze(0)
                bgra_t = torch.cat([premul, a_u8], dim=0).permute(1, 2, 0).contiguous()
                bgra_np = bgra_t.cpu().numpy()
                fg_ratio = float((bgra_np[::4, ::4, 3] > 127).mean())
                alpha_np = np.empty((0, 0), dtype=np.float32)

            infer_ms = (time.perf_counter() - t0) * 1000.0
            if fg_ratio < 0.005:
                self._empty_streak += 1
                if self._empty_streak >= 35:
                    self._initialized = False
                    self._empty_streak = 0
            else:
                self._empty_streak = 0

            return bgra_np, alpha_np, infer_ms

    def force_relock(self) -> None:
        """强制下一帧用 BiRefNet 重新锁定主体并重置 MatAnyone2 记忆。"""
        with self._lock:
            self._initialized = False
            self._full_graph_synced = False
            self._empty_streak = 0
            self._last_calib_ts = 0.0
            if self._processor is not None:
                try:
                    self._processor.clear_memory()
                except Exception:
                    pass


class CudaAsyncBufferedRunner:
    """独显异步延迟缓冲管线：用足容队列 + PTS 恒定墙钟节拍器彻底吞掉网络抖动与 BiRefNet 校准毛刺，稳住 1% Low 帧。"""

    def __init__(self, core_runner: CudaMatAnyone2Runner) -> None:
        self._runner = core_runner
        self._lock = threading.Lock()
        self._in_queue: collections.deque[tuple[np.ndarray, RoiBox, float, float, bool, float, np.ndarray | None]] = (
            collections.deque()
        )
        self._out_queue: collections.deque[tuple[float, float, np.ndarray, float, np.ndarray | None]] = (
            collections.deque()
        )
        self._in_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_emit_ts = time.perf_counter()
        self._ema_fps = 0.0
        self._gen = 0
        # 输出端 PTS 恒定墙钟节拍器（彻底消除上游毛刺与 1% Low 暴跌）
        self._out_base_pts: float | None = None
        self._out_base_wall: float | None = None
        self._out_first_push_ts: float | None = None
        self._out_underrun: bool = False
        self._target_delay_s: float = 0.60

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._out_base_pts is not None

    @property
    def out_buffer_span_sec(self) -> float:
        with self._lock:
            if len(self._out_queue) < 2:
                return 0.0
            return max(0.0, self._out_queue[-1][1] - self._out_queue[0][1])

    def has_headroom_for_bg_work(self, min_sec: float = 0.45) -> bool:
        """检查输出缓冲水位与输入积压是否充裕，避免非紧急 BiRefNet 巡检/校准把水位抽干掉 Low 帧。"""
        with self._lock:
            if len(self._in_queue) > 4:
                return False
            if len(self._out_queue) < 2:
                return False
            span = self._out_queue[-1][1] - self._out_queue[0][1]
            need = min(min_sec, max(0.22, self._target_delay_s * 0.60))
            return span >= need

    def ensure_started(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._infer_loop, name="CudaAsyncMattingWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._in_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._gen += 1
            self._in_queue.clear()
            self._out_queue.clear()
            self._out_base_pts = None
            self._out_base_wall = None
            self._out_first_push_ts = None
            self._out_underrun = False

    def submit(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        capture_ts: float,
        expand_context: bool = True,
        despill_strength: float = 0.25,
        pts_sec: float = -1.0,
        preview_bgr: np.ndarray | None = None,
    ) -> None:
        self.ensure_started()
        media_ts = pts_sec if pts_sec >= 0.0 else capture_ts
        with self._lock:
            # 90 帧输入队列（覆盖 1.5s @ 60fps），彻底吸收校准/网络突发，绝不因队列过短丢帧制造 200ms PTS 空洞！
            while len(self._in_queue) >= 90:
                self._in_queue.popleft()
            self._in_queue.append(
                (full_bgr, roi_box, capture_ts, media_ts, expand_context, despill_strength, preview_bgr)
            )
            self._in_event.set()

    def _infer_loop(self) -> None:
        while not self._stop_event.is_set():
            self._in_event.wait(0.02)
            self._in_event.clear()
            while not self._stop_event.is_set():
                with self._lock:
                    if not self._in_queue:
                        break
                    in_depth = len(self._in_queue)
                    # 首帧尚未初始化时若已积压多帧，直接对齐到最新 2 帧起跑，避免起播后触发跳帧锯齿
                    if (not self._runner._initialized) and in_depth > 2:
                        while len(self._in_queue) > 2:
                            self._in_queue.popleft()
                        in_depth = len(self._in_queue)
                    # 仅在 GPU 严重持续追不上（积压 > 80 帧 ≈ >1.3 秒）时才保护性跳过最旧帧，日常 0 丢帧
                    if in_depth > 80:
                        self._in_queue.popleft()
                    item = self._in_queue.popleft()
                    gen = self._gen
                    out_span = (self._out_queue[-1][1] - self._out_queue[0][1]) if len(self._out_queue) >= 2 else 0.0
                    need_headroom = min(0.85, max(0.35, self._target_delay_s * 0.72))
                full_bgr, roi_box, cap_ts, media_ts, expand_ctx, despill, preview_bgr = item
                was_uninit = not self._runner._initialized
                # 水位门控：仅在输入无积压且输出缓冲池足够厚时才跑周期性 BiRefNet 漂移校准，确保 0 欠载 0 掉 Low 帧
                allow_calib = (in_depth <= 3) and (out_span >= need_headroom)
                try:
                    bgra, _alpha, inf_ms = self._runner.process_frame_bgra(
                        full_bgr=full_bgr,
                        roi_box=roi_box,
                        expand_context=expand_ctx,
                        despill_strength=despill,
                        enable_drift_calib=allow_calib,
                        calib_interval_sec=6.0,
                    )
                except Exception:
                    time.sleep(0.05)
                    continue
                with self._lock:
                    if gen != self._gen:
                        continue
                    # 刚完成首帧冷初始化（~1s 捕获 CUDAGraph）：清理过期旧帧且不把跨越 1s 断层的第 0 帧塞进 _out_queue，
                    # 防止首尾 PTS 假跨度骗过起播蓄水检查导致空水池起播！
                    if was_uninit and len(self._in_queue) > 4:
                        while len(self._in_queue) > 4:
                            self._in_queue.popleft()
                        continue
                    # 上限 180 帧（覆盖 3.0s @ 60fps），完整承载最高 2000ms 缓冲 + 1 秒安全余量，绝不顶爆丢帧
                    while len(self._out_queue) >= 180:
                        self._out_queue.popleft()
                    if self._out_first_push_ts is None:
                        self._out_first_push_ts = time.perf_counter()
                    self._out_queue.append((cap_ts, media_ts, bgra, inf_ms, preview_bgr))

    def pop_ready(self, delay_ms: int) -> tuple[np.ndarray, float, float, str] | None:
        """按原始媒体 PTS 恒定墙钟节拍弹出已推理帧，用 delay_ms 缓冲池彻底熨平 1% Low 帧抖动。"""
        res = self.pop_ready_with_preview(delay_ms)
        if res is None:
            return None
        bgra, _prev, inf_ms, ema_fps, dev_lbl = res
        return bgra, inf_ms, ema_fps, dev_lbl

    def pop_ready_with_preview(self, delay_ms: int) -> tuple[np.ndarray, np.ndarray | None, float, float, str] | None:
        """同步按原始媒体 PTS 弹出已推理帧与对应源预览帧，使源预览、桌宠与声音共享同一匀速 60fps 节拍。"""
        now = time.perf_counter()
        target_delay_s = max(0.10, min(2.0, delay_ms / 1000.0))
        chosen: tuple[np.ndarray, np.ndarray | None, float] | None = None
        with self._lock:
            self._target_delay_s = target_delay_s
            if not self._out_queue:
                if self._out_base_pts is not None:
                    self._out_underrun = True
                return None

            buf_span = (self._out_queue[-1][1] - self._out_queue[0][1]) if len(self._out_queue) >= 2 else 0.0
            first_push_age = (now - self._out_first_push_ts) if self._out_first_push_ts is not None else 0.0

            # 首次起播必须真正攒够缓冲水位（同时校验时间跨度与真实帧数，绝不被 PTS 断层骗过导致空水池起播！）
            if self._out_base_pts is None:
                need_span = target_delay_s * 0.85
                min_frames = max(6, int(need_span * 20))
                if (buf_span < need_span or len(self._out_queue) < min_frames) and first_push_age < (
                    target_delay_s + 0.65
                ):
                    return None
                _cap, m_ts, bgra, inf_ms, prev_bgr = self._out_queue.popleft()
                self._out_base_pts = m_ts
                self._out_base_wall = now
                self._out_underrun = False
                chosen = (bgra, prev_bgr, inf_ms)
            elif self._out_underrun:
                _cap, m_ts, bgra, inf_ms, prev_bgr = self._out_queue.popleft()
                self._out_base_pts = m_ts
                self._out_base_wall = now
                self._out_underrun = False
                chosen = (bgra, prev_bgr, inf_ms)
            else:
                assert self._out_base_wall is not None
                # 仅当输出队列比目标缓冲多出 0.65s 以上时平滑裁剪最旧帧，绝不把缓冲清空
                if buf_span > target_delay_s + 0.65:
                    keep_from = self._out_queue[-1][1] - target_delay_s
                    while len(self._out_queue) > 2 and self._out_queue[0][1] < keep_from:
                        _c, drop_pts, _b, _i, _p = self._out_queue.popleft()
                        self._out_base_pts = drop_pts
                        self._out_base_wall = now

                _cap, next_pts, bgra, inf_ms, prev_bgr = self._out_queue[0]
                pts_delta = next_pts - self._out_base_pts
                if pts_delta < -0.5 or pts_delta > 2.5:
                    self._out_base_pts = next_pts
                    self._out_base_wall = now
                    pts_delta = 0.0

                due_wall = self._out_base_wall + pts_delta
                # 根据当前实际缓冲深度做极温和动态蓄水/追帧（±2ms/帧，人眼完全无感且保持帧间隔极稳）
                if buf_span > target_delay_s + 0.22:
                    bias = 0.002
                elif buf_span < target_delay_s * 0.75:
                    bias = -0.002
                else:
                    bias = 0.0

                if now + bias >= due_wall:
                    self._out_queue.popleft()
                    # 把微调偏移累进回基准墙钟，防止下一帧补偿抵消掉蓄水效果
                    self._out_base_wall -= bias
                    chosen = (bgra, prev_bgr, inf_ms)

        if chosen is None:
            return None
        bgra, prev_bgr, inf_ms = chosen
        dt = max(1e-4, now - self._last_emit_ts)
        self._last_emit_ts = now
        inst_fps = min(120.0, 1.0 / dt)
        self._ema_fps = inst_fps if self._ema_fps <= 0.1 else (self._ema_fps * 0.88 + inst_fps * 0.12)
        return bgra, prev_bgr, inf_ms, self._ema_fps, f"{self._runner.device_label} · 稳帧缓冲"
