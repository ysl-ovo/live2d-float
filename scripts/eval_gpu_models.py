"""RTX 独显多模型像素级真值（GT Alpha）统一对比评测脚本。

在 6 个官方 Live2D 像素级真值场景（完全不提供空背景，纯动态盲抠）上，
对比多款独显 SOTA 抠图/分割模型（单帧高精 + 视频长时记忆）的真实精度与速度：
  - isnet_anime      : skytnt/anime-seg (ONNX CUDA, 1024x1024) —— 二次元专用基线
  - birefnet_lite    : onnx-community/BiRefNet_lite-ONNX (ONNX CUDA FP16, 1024x1024)
  - birefnet_general : onnx-community/BiRefNet-ONNX (ONNX CUDA FP16, 1024x1024)
  - ben2             : onnx-community/BEN2-ONNX (ONNX CUDA FP16, 1024x1024)
  - birefnet_matting : ZhengPeng7/BiRefNet-matting (PyTorch CUDA FP16, 1024x1024)
  - matanyone2       : PeiqingYang/MatAnyone2 (PyTorch CUDA BF16 视频长时记忆流式抠图)

用法示例：
  uv run python scripts/eval_gpu_models.py --models isnet_anime,birefnet_lite,birefnet_general,ben2
  uv run python scripts/eval_gpu_models.py --models birefnet_matting,matanyone2
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from live2d_float.config import MODELS_DIR, RoiBox
from live2d_float.matting.postprocess import extract_context_crop

SUITE_PATH = PROJECT_ROOT / "benchmarks" / "gt_suite.json"
OUT_DIR = PROJECT_ROOT / "benchmarks" / "out" / "gpu_eval"
BENCH_MODELS_DIR = MODELS_DIR / "gpu_bench"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _ensure_cuda_dlls() -> None:
    """在 Windows 上优先让 PyTorch 初始化自带的 CUDA/cuDNN DLL，避免与 nvidia-* 包版本冲突。"""
    if sys.platform != "win32":
        return
    try:
        import torch  # noqa: F401
    except Exception:
        pass
    site_pkgs = Path(sys.executable).resolve().parents[1] / "Lib" / "site-packages"
    torch_lib = site_pkgs / "torch" / "lib"
    if torch_lib.exists():
        try:
            os.add_dll_directory(str(torch_lib))
        except Exception:
            pass
        os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")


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
        raise RuntimeError(f"无法读取视频: {mp4_path}")
    return frames


def _make_checkerboard(h: int, w: int, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    mask = (((yy // tile) + (xx // tile)) % 2) == 0
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[mask] = (64, 152, 82)
    bg[~mask] = (46, 118, 62)
    return bg


def _signed_error_vis(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    diff = pred - gt
    hole = np.clip(-diff * 4.0, 0.0, 1.0)
    leak = np.clip(diff * 4.0, 0.0, 1.0)
    vis = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    vis[:, :, 2] = (hole * 255.0).astype(np.uint8)
    vis[:, :, 1] = (leak * 255.0).astype(np.uint8)
    vis[:, :, 0] = (leak * 235.0).astype(np.uint8)
    return vis


def _letterbox_pad(img_bgr: np.ndarray, target: int) -> tuple[np.ndarray, int, int, int, int]:
    h, w = img_bgr.shape[:2]
    if h >= w:
        nh = target
        nw = max(1, int(round(w * (target / h))))
    else:
        nw = target
        nh = max(1, int(round(h * (target / w))))
    py = (target - nh) // 2
    px = (target - nw) // 2
    canvas = np.zeros((target, target, 3), dtype=np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, px, py, nw, nh


def _unletterbox_and_crop(
    mask_sq: np.ndarray,
    px: int,
    py: int,
    nw: int,
    nh: int,
    rel_norm: tuple[float, float, float, float],
    out_hw: tuple[int, int],
) -> np.ndarray:
    crop_ctx = mask_sq[py : py + nh, px : px + nw]
    mh, mw = crop_ctx.shape
    rx1_n, ry1_n, rx2_n, ry2_n = rel_norm
    mx1 = max(0, min(mw - 2, int(round(rx1_n * mw))))
    my1 = max(0, min(mh - 2, int(round(ry1_n * mh))))
    mx2 = max(mx1 + 2, min(mw, int(round(rx2_n * mw))))
    my2 = max(my1 + 2, min(mh, int(round(ry2_n * mh))))
    roi_mask = crop_ctx[my1:my2, mx1:mx2]
    out_h, out_w = out_hw
    if roi_mask.shape != (out_h, out_w):
        roi_mask = cv2.resize(roi_mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(roi_mask.astype(np.float32), 0.0, 1.0)


def _crop_rel_norm(
    mask_ctx: np.ndarray,
    rel_norm: tuple[float, float, float, float],
    out_hw: tuple[int, int],
) -> np.ndarray:
    mh, mw = mask_ctx.shape
    rx1_n, ry1_n, rx2_n, ry2_n = rel_norm
    mx1 = max(0, min(mw - 2, int(round(rx1_n * mw))))
    my1 = max(0, min(mh - 2, int(round(ry1_n * mh))))
    mx2 = max(mx1 + 2, min(mw, int(round(rx2_n * mw))))
    my2 = max(my1 + 2, min(mh, int(round(ry2_n * mh))))
    roi_mask = mask_ctx[my1:my2, mx1:mx2]
    out_h, out_w = out_hw
    if roi_mask.shape != (out_h, out_w):
        roi_mask = cv2.resize(roi_mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(roi_mask.astype(np.float32), 0.0, 1.0)


class BaseGpuModel(ABC):
    name: str = ""
    backend_desc: str = ""

    def reset_scene(self) -> None:
        pass

    @abstractmethod
    def infer_frame(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        use_context: bool = True,
    ) -> tuple[np.ndarray, float]:
        """返回 (roi_alpha_f32 [H, W], infer_ms)。"""

    def close(self) -> None:
        pass


class OnnxGpuModel(BaseGpuModel):
    def __init__(
        self,
        name: str,
        repo_id: str,
        filename: str,
        input_size: int = 1024,
        norm_mode: str = "imagenet",  # "imagenet" | "zero_one"
        letterbox: bool = False,
        apply_sigmoid: bool | None = None,  # None = auto detect
    ) -> None:
        import onnxruntime as ort

        self.name = name
        self.input_size = input_size
        self.norm_mode = norm_mode
        self.letterbox = letterbox
        self.apply_sigmoid = apply_sigmoid

        BENCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        local_dir = MODELS_DIR if repo_id == "skytnt/anime-seg" else (BENCH_MODELS_DIR / name)
        local_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        local_file = local_dir / filename
        if local_file.exists() and local_file.stat().st_size > 1024 * 1024:
            model_path = local_file
        else:
            model_path = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir)))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [
            ("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}),
            "CPUExecutionProvider",
        ]
        self.sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
        active = self.sess.get_providers()[0]
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_is_fp16 = "float16" in str(inp.type).lower()
        self.out_name = self.sess.get_outputs()[0].name
        self.backend_desc = f"ORT:{active}({'FP16' if self.in_is_fp16 else 'FP32'}, {input_size})"

        # Warmup
        dtype = np.float16 if self.in_is_fp16 else np.float32
        dummy = np.zeros((1, 3, input_size, input_size), dtype=dtype)
        for _ in range(3):
            out = self.sess.run([self.out_name], {self.in_name: dummy})[0]
        if self.apply_sigmoid is None:
            omin, omax = float(out.min()), float(out.max())
            self.apply_sigmoid = (omin < -0.05) or (omax > 1.05)
        print(f"  [Load] {self.name}: {self.backend_desc} | sigmoid={self.apply_sigmoid}")

    def infer_frame(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        use_context: bool = True,
    ) -> tuple[np.ndarray, float]:
        fh, fw = full_bgr.shape[:2]
        roi_px = roi_box.to_pixels(fw, fh)
        x1, y1, x2, y2 = roi_px
        out_hw = (y2 - y1, x2 - x1)
        ctx_bgr, rel_box = extract_context_crop(full_bgr, roi_px, expand_context=use_context)
        ch, cw = ctx_bgr.shape[:2]
        rel_norm = (rel_box[0] / cw, rel_box[1] / ch, rel_box[2] / cw, rel_box[3] / ch)

        t0 = time.perf_counter()
        if self.letterbox:
            sq_bgr, px, py, nw, nh = _letterbox_pad(ctx_bgr, self.input_size)
        else:
            sq_bgr = cv2.resize(ctx_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            px = py = nw = nh = 0

        rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.norm_mode == "imagenet":
            rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(rgb, (2, 0, 1))[None, ...]
        if self.in_is_fp16:
            chw = chw.astype(np.float16)

        raw = self.sess.run([self.out_name], {self.in_name: chw})[0]
        mask = np.squeeze(raw).astype(np.float32)
        if self.apply_sigmoid:
            mask = _sigmoid(mask)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if self.letterbox:
            alpha = _unletterbox_and_crop(mask, px, py, nw, nh, rel_norm, out_hw)
        else:
            alpha = _crop_rel_norm(mask, rel_norm, out_hw)
        return alpha, infer_ms

    def close(self) -> None:
        del self.sess
        gc.collect()


class BiRefNetMattingTorchModel(BaseGpuModel):
    """ZhengPeng7/BiRefNet 系列 (PyTorch CUDA FP16)。"""

    def __init__(
        self, repo_id: str = "ZhengPeng7/BiRefNet-matting", input_size: int = 1024, name: str = "birefnet_matting"
    ) -> None:
        import torch
        from transformers import AutoModelForImageSegmentation

        self.name = name
        self.input_size = input_size
        self.device = torch.device("cuda")
        self.dtype = torch.float16
        self.model = AutoModelForImageSegmentation.from_pretrained(repo_id, trust_remote_code=True)
        self.model.to(self.device, dtype=self.dtype).eval()
        self.backend_desc = f"Torch:CUDA(FP16, {input_size}, {repo_id})"

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device, dtype=self.dtype).view(1, 3, 1, 1)

        with torch.inference_mode():
            dummy = torch.zeros((1, 3, input_size, input_size), device=self.device, dtype=self.dtype)
            for _ in range(3):
                _ = self.model(dummy)
            torch.cuda.synchronize()
        print(f"  [Load] {self.name}: {self.backend_desc}")

    def infer_frame(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        use_context: bool = True,
    ) -> tuple[np.ndarray, float]:
        import torch

        fh, fw = full_bgr.shape[:2]
        roi_px = roi_box.to_pixels(fw, fh)
        x1, y1, x2, y2 = roi_px
        out_hw = (y2 - y1, x2 - x1)
        ctx_bgr, rel_box = extract_context_crop(full_bgr, roi_px, expand_context=use_context)
        ch, cw = ctx_bgr.shape[:2]
        rel_norm = (rel_box[0] / cw, rel_box[1] / ch, rel_box[2] / cw, rel_box[3] / ch)

        t0 = time.perf_counter()
        sq_bgr = cv2.resize(ctx_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(sq_bgr, cv2.COLOR_BGR2RGB)
        inp = torch.from_numpy(rgb).to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).to(self.dtype)
        inp = (inp / 255.0 - self._mean) / self._std
        with torch.inference_mode():
            preds = self.model(inp)[-1].sigmoid()
            torch.cuda.synchronize()
        mask = preds[0, 0].float().cpu().numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        alpha = _crop_rel_norm(mask, rel_norm, out_hw)
        return alpha, infer_ms

    def close(self) -> None:
        import torch

        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def _clone_tree(obj):
    import torch

    if torch.is_tensor(obj):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _copy_tree(dst, src):
    import torch

    if torch.is_tensor(dst):
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src, strict=False):
            _copy_tree(d, s)
    elif isinstance(dst, dict):
        for k in dst:
            _copy_tree(dst[k], src[k])


def _shape_key(args, kwargs):
    import torch

    def _k(x):
        if torch.is_tensor(x):
            return (tuple(x.shape), x.dtype)
        if isinstance(x, (tuple, list)):
            return tuple(_k(i) for i in x)
        if isinstance(x, dict):
            return tuple(sorted((k, _k(v)) for k, v in x.items()))
        return x

    return (_k(args), tuple(sorted((k, _k(v)) for k, v in kwargs.items())))


def _make_cudagraph_module(mod):
    import torch

    class _CUDAGraphModule(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.mod = inner
            self._graphs: dict = {}

        def forward(self, *args, **kwargs):
            key = _shape_key(args, kwargs)
            if key not in self._graphs:
                s_args = _clone_tree(args)
                s_kwargs = {k: _clone_tree(v) for k, v in kwargs.items()}
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _ = self.mod(*s_args, **s_kwargs)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_out = self.mod(*s_args, **s_kwargs)
                self._graphs[key] = (g, s_args, s_kwargs, s_out)
            g, s_args, s_kwargs, s_out = self._graphs[key]
            _copy_tree(s_args, args)
            for k, v in kwargs.items():
                if torch.is_tensor(v):
                    s_kwargs[k].copy_(v)
            g.replay()
            return _clone_tree(s_out)

    return _CUDAGraphModule(mod)


class MatAnyone2TorchModel(BaseGpuModel):
    """PeiqingYang/MatAnyone2 流式视频记忆抠图（首帧用 BiRefNet 自动生成 mask，后续零同步 Full CUDAGraph 逐帧传播）。"""

    def __init__(self, init_model: BaseGpuModel, max_size: int = 720, use_cudagraph: bool = False) -> None:
        import torch

        for cand in [
            PROJECT_ROOT / "third_party" / "MatAnyone2",
        ]:
            if cand.exists() and str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
        from matanyone2 import InferenceCore, MatAnyone2
        from matanyone2.model.transformer.object_transformer import QueryTransformer, aggregate

        def _fast_get_aux_mask(qt_self, logits, selector, seg_pass=False):
            prob = logits.sigmoid() if selector is None else logits.sigmoid() * selector
            logits = aggregate(prob, dim=1)
            is_foreground = logits[:, 1:] >= logits.max(dim=1, keepdim=True)[0]
            foreground_mask = is_foreground.bool().flatten(start_dim=2)
            inv_foreground_mask = ~foreground_mask
            inv_background_mask = foreground_mask
            aux_foreground_mask = (
                inv_foreground_mask.unsqueeze(2)
                .unsqueeze(2)
                .repeat(1, 1, qt_self.num_heads, qt_self.num_queries // 2, 1)
                .flatten(start_dim=0, end_dim=2)
            )
            aux_background_mask = (
                inv_background_mask.unsqueeze(2)
                .unsqueeze(2)
                .repeat(1, 1, qt_self.num_heads, qt_self.num_queries // 2, 1)
                .flatten(start_dim=0, end_dim=2)
            )
            aux_mask = torch.cat([aux_foreground_mask, aux_background_mask], dim=1)
            return aux_mask.masked_fill(aux_mask.sum(-1, keepdim=True) == aux_mask.shape[-1], False)

        QueryTransformer._get_aux_mask = _fast_get_aux_mask

        self.name = f"matanyone2_{max_size}p{'_cg' if use_cudagraph else ''}"
        self.init_model = init_model
        self.max_size = max_size
        self.device = torch.device("cuda")
        local_m2 = BENCH_MODELS_DIR / "matanyone2"
        src_m2 = str(local_m2) if (local_m2 / "model.safetensors").exists() else "PeiqingYang/MatAnyone2"
        self.model = MatAnyone2.from_pretrained(src_m2).to(self.device).eval()
        if use_cudagraph:
            self.model.pixel_encoder = _make_cudagraph_module(self.model.pixel_encoder)
            self.model.pixel_fuser = _make_cudagraph_module(self.model.pixel_fuser)
            self.model.mask_decoder = _make_cudagraph_module(self.model.mask_decoder)
            self.model.mask_encoder = _make_cudagraph_module(self.model.mask_encoder)
            self.model.key_proj = _make_cudagraph_module(self.model.key_proj)
            self.model.object_transformer = _make_cudagraph_module(self.model.object_transformer)
        self.processor = InferenceCore(self.model, device=self.device)
        self.processor.max_mem_frames = 5
        self.backend_desc = (
            f"Torch:CUDA(BF16, MatAnyone2@{max_size}p{'+CUDAGraph' if use_cudagraph else ''}, init={init_model.name})"
        )
        self._initialized = False
        print(f"  [Load] {self.name}: {self.backend_desc}")

    def reset_scene(self) -> None:
        self.processor.clear_memory()
        self._initialized = False

    def infer_frame(
        self,
        full_bgr: np.ndarray,
        roi_box: RoiBox,
        use_context: bool = True,
    ) -> tuple[np.ndarray, float]:
        import torch

        fh, fw = full_bgr.shape[:2]
        x1, y1, x2, y2 = roi_box.to_pixels(fw, fh)
        roi_bgr = full_bgr[y1:y2, x1:x2]
        oh, ow = roi_bgr.shape[:2]

        # 缩放到 max_size 以内且对齐 16 的倍数
        scale = min(1.0, self.max_size / max(oh, ow))
        wh = max(64, int(round(oh * scale / 16.0)) * 16)
        ww = max(64, int(round(ow * scale / 16.0)) * 16)
        work_rgb = cv2.cvtColor(cv2.resize(roi_bgr, (ww, wh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(work_rgb).to(self.device).permute(2, 0, 1).float() / 255.0

        t0 = time.perf_counter()
        if not self._initialized:
            init_alpha, _ = self.init_model.infer_frame(full_bgr, roi_box, use_context=use_context)
            init_mask = cv2.resize((init_alpha * 255.0).astype(np.uint8), (ww, wh), interpolation=cv2.INTER_LINEAR)
            mask_t = torch.from_numpy((init_mask > 127).astype(np.float32) * 255.0).to(self.device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # 官方推荐首帧预热 10 次稳定记忆
                out_prob = self.processor.step(img_t, mask_t, objects=[1])
                for _ in range(10):
                    out_prob = self.processor.step(img_t, first_frame_pred=True)
                alpha_t = self.processor.output_prob_to_mask(out_prob)
                torch.cuda.synchronize()
            self._initialized = True
        else:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_prob = self.processor.step(img_t)
                alpha_t = self.processor.output_prob_to_mask(out_prob)
                torch.cuda.synchronize()
        alpha = alpha_t.float().cpu().numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if alpha.shape != (oh, ow):
            alpha = cv2.resize(alpha, (ow, oh), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha.astype(np.float32), 0.0, 1.0), infer_ms

    def close(self) -> None:
        import torch

        self.processor.clear_memory()
        del self.processor
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def evaluate_model(model: BaseGpuModel, suite: dict, use_context: bool = True) -> dict:
    win_s, win_e = suite.get("default_eval_window", [15, 75])
    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    scene_results: list[dict] = []
    vis_rows: list[np.ndarray] = []

    print(f"\n================ 评测模型: {model.name} ({model.backend_desc}) ================")
    for sc in suite["scenes"]:
        sid = sc["id"]
        mp4_path = PROJECT_ROOT / sc["video"]
        gt_path = PROJECT_ROOT / sc["gt_alpha"]
        frames = _load_video_frames(mp4_path, max_frames=win_e + 5)
        gt_alpha_seq = np.load(gt_path)["gt_alpha"]

        fh, fw = frames[0].shape[:2]
        roi_box = RoiBox(*sc["roi"])
        x1, y1, x2, y2 = roi_box.to_pixels(fw, fh)

        model.reset_scene()
        eval_preds: list[np.ndarray] = []
        eval_gts: list[np.ndarray] = []
        eval_rois: list[np.ndarray] = []
        times_ms: list[float] = []

        n_frames = min(len(frames), len(gt_alpha_seq), win_e)
        for idx in range(n_frames):
            alpha, ims = model.infer_frame(frames[idx], roi_box, use_context=use_context)
            if idx >= win_s:
                gt_u8 = gt_alpha_seq[idx]
                ph, pw = alpha.shape
                if gt_u8.shape != (ph, pw):
                    gt_a = cv2.resize(gt_u8, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                else:
                    gt_a = gt_u8.astype(np.float32) / 255.0
                eval_preds.append(alpha)
                eval_gts.append(gt_a)
                eval_rois.append(frames[idx][y1:y2, x1:x2])
                times_ms.append(ims)

        mads, edge_mads, true_holes, true_leaks, dt_sq = [], [], [], [], []
        for k in range(len(eval_preds)):
            p, g = eval_preds[k], eval_gts[k]
            abs_err = np.abs(p - g)
            mads.append(float(abs_err.mean()))
            edge_raw = ((g >= 0.02) & (g <= 0.95)).astype(np.uint8)
            edge_band = cv2.dilate(edge_raw, k_edge) > 0
            if edge_band.any():
                edge_mads.append(float(abs_err[edge_band].mean()))
            solid = g > 0.95
            true_holes.append(float((p[solid] < 0.85).mean()) * 100.0 if solid.any() else 0.0)
            pure_bg = g < 0.02
            true_leaks.append(float((p[pure_bg] > 0.05).mean()) * 100.0 if pure_bg.any() else 0.0)
            if k > 0:
                d_err = (p - eval_preds[k - 1]) - (g - eval_gts[k - 1])
                dt_sq.append(float((d_err * d_err).mean()))

        res = {
            "id": sid,
            "mad": round(float(np.mean(mads)), 5),
            "hair_edge_mad": round(float(np.mean(edge_mads)), 5) if edge_mads else 0.0,
            "dtssd_rms": round(float(np.sqrt(np.mean(dt_sq))), 5) if dt_sq else 0.0,
            "true_hole_pct": round(float(np.mean(true_holes)), 3),
            "true_leak_pct": round(float(np.mean(true_leaks)), 3),
            "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
        }
        scene_results.append(res)
        print(
            f"  {sid:17s} | MAD={res['mad']:.5f} | edge={res['hair_edge_mad']:.4f} | "
            f"dtSSD={res['dtssd_rms']:.5f} | hole={res['true_hole_pct']:5.2f}% | "
            f"leak={res['true_leak_pct']:5.2f}% | p50={res['p50_ms']:5.1f}ms ({1000.0 / max(0.1, res['p50_ms']):5.1f} FPS)"
        )

        # 生成中位帧可视化诊断行 (输入 | GT | 预测合成 | 4x误差)
        mid = len(eval_preds) // 2
        roi_m = eval_rois[mid]
        pred_m = eval_preds[mid]
        gt_m = eval_gts[mid]
        th = 240
        tw = max(120, int(round(roi_m.shape[1] * (th / roi_m.shape[0]))))
        c_in = cv2.resize(roi_m, (tw, th))
        c_gt = cv2.cvtColor(cv2.resize((gt_m * 255).astype(np.uint8), (tw, th)), cv2.COLOR_GRAY2BGR)
        cb = _make_checkerboard(th, tw)
        a_rs = cv2.resize(pred_m, (tw, th))[:, :, None]
        c_comp = np.clip(c_in.astype(np.float32) * a_rs + cb.astype(np.float32) * (1.0 - a_rs), 0, 255).astype(np.uint8)
        c_err = cv2.resize(_signed_error_vis(pred_m, gt_m), (tw, th))
        row = np.hstack([c_in, c_gt, c_comp, c_err])
        cv2.putText(
            row,
            f"{sid} | MAD={res['mad']:.4f} dtSSD={res['dtssd_rms']:.4f} hole={res['true_hole_pct']:.2f}% leak={res['true_leak_pct']:.2f}% {res['p50_ms']:.1f}ms",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        vis_rows.append(row)

    agg = {
        "model": model.name,
        "backend": model.backend_desc,
        "use_context": use_context,
        "avg_mad": round(float(np.mean([r["mad"] for r in scene_results])), 5),
        "avg_hair_edge_mad": round(float(np.mean([r["hair_edge_mad"] for r in scene_results])), 5),
        "avg_dtssd_rms": round(float(np.mean([r["dtssd_rms"] for r in scene_results])), 5),
        "avg_true_hole_pct": round(float(np.mean([r["true_hole_pct"] for r in scene_results])), 3),
        "avg_true_leak_pct": round(float(np.mean([r["true_leak_pct"] for r in scene_results])), 3),
        "avg_p50_ms": round(float(np.mean([r["p50_ms"] for r in scene_results])), 2),
        "est_fps": round(1000.0 / max(0.1, float(np.mean([r["p50_ms"] for r in scene_results]))), 1),
        "scenes": scene_results,
    }
    print(
        f"  >>> [汇总] {model.name:18s} | MAD={agg['avg_mad']:.5f} | edge={agg['avg_hair_edge_mad']:.4f} | "
        f"dtSSD={agg['avg_dtssd_rms']:.5f} | hole={agg['avg_true_hole_pct']:5.2f}% | "
        f"leak={agg['avg_true_leak_pct']:5.2f}% | p50={agg['avg_p50_ms']:5.1f}ms ({agg['est_fps']:5.1f} FPS)"
    )

    if vis_rows:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        max_w = max(r.shape[1] for r in vis_rows)
        padded = []
        for r in vis_rows:
            if r.shape[1] < max_w:
                pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8)
                r = np.hstack([r, pad])
            padded.append(r)
        grid = np.vstack(padded)
        cv2.imwrite(str(OUT_DIR / f"vis_{model.name}.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    return agg


def build_model(model_key: str) -> BaseGpuModel:
    if model_key == "isnet_anime":
        return OnnxGpuModel(
            name="isnet_anime",
            repo_id="skytnt/anime-seg",
            filename="isnetis.onnx",
            input_size=1024,
            norm_mode="zero_one",
            letterbox=True,
        )
    if model_key == "birefnet_lite":
        return OnnxGpuModel(
            name="birefnet_lite",
            repo_id="onnx-community/BiRefNet_lite-ONNX",
            filename="onnx/model_fp16.onnx",
            input_size=1024,
            norm_mode="imagenet",
            letterbox=False,
        )
    if model_key == "birefnet_general":
        return OnnxGpuModel(
            name="birefnet_general",
            repo_id="onnx-community/BiRefNet-ONNX",
            filename="onnx/model_fp16.onnx",
            input_size=1024,
            norm_mode="imagenet",
            letterbox=False,
        )
    if model_key == "ben2":
        return OnnxGpuModel(
            name="ben2",
            repo_id="onnx-community/BEN2-ONNX",
            filename="onnx/model_fp16.onnx",
            input_size=1024,
            norm_mode="imagenet",
            letterbox=False,
        )
    if model_key == "birefnet_matting":
        return BiRefNetMattingTorchModel(
            repo_id="ZhengPeng7/BiRefNet-matting", input_size=1024, name="birefnet_matting"
        )
    if model_key == "birefnet_matting_768":
        return BiRefNetMattingTorchModel(
            repo_id="ZhengPeng7/BiRefNet-matting", input_size=768, name="birefnet_matting_768"
        )
    if model_key == "birefnet_lite_pt":
        return BiRefNetMattingTorchModel(repo_id="ZhengPeng7/BiRefNet_lite", input_size=1024, name="birefnet_lite_pt")
    if model_key == "birefnet_general_pt":
        return BiRefNetMattingTorchModel(repo_id="ZhengPeng7/BiRefNet", input_size=1024, name="birefnet_general_pt")
    if model_key == "matanyone2_cg":
        init_m = build_model("birefnet_matting")
        return MatAnyone2TorchModel(init_model=init_m, max_size=720, use_cudagraph=True)
    if model_key == "matanyone2":
        init_m = build_model("birefnet_matting")
        return MatAnyone2TorchModel(init_model=init_m, max_size=720)
    if model_key == "matanyone2_540":
        init_m = build_model("birefnet_matting")
        return MatAnyone2TorchModel(init_model=init_m, max_size=540)
    if model_key == "matanyone2_448":
        init_m = build_model("birefnet_matting")
        return MatAnyone2TorchModel(init_model=init_m, max_size=448)
    raise ValueError(f"未知模型: {model_key}")


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 独显多模型 GT 真值对比评测")
    parser.add_argument(
        "--models",
        default="isnet_anime,birefnet_lite,birefnet_general,ben2",
        help="逗号分隔的模型列表",
    )
    parser.add_argument("--no-context", action="store_true", help="关闭扩大上下文裁剪，直接推理紧裁 ROI")
    parser.add_argument("--out-json", default=str(OUT_DIR / "gpu_model_comparison.json"))
    args = parser.parse_args()

    _ensure_cuda_dlls()
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]

    out_path = Path(args.out_json)
    existing: dict[str, dict] = {}
    if out_path.exists():
        try:
            for item in json.loads(out_path.read_text(encoding="utf-8")):
                existing[item["model"]] = item
        except Exception:
            pass

    for mk in model_keys:
        try:
            m = build_model(mk)
            res = evaluate_model(m, suite, use_context=not args.no_context)
            existing[res["model"]] = res
            m.close()
        except Exception as exc:
            print(f"[ERROR] 模型 {mk} 评测失败: {exc}")
            import traceback

            traceback.print_exc()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_list = list(existing.values())
    out_path.write_text(json.dumps(summary_list, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n======================== 总榜对比（按 MAD 从低到高） ========================")
    for r in sorted(summary_list, key=lambda x: x["avg_mad"]):
        print(
            f"{r['model']:20s} | MAD={r['avg_mad']:.5f} | edge={r['avg_hair_edge_mad']:.4f} | "
            f"dtSSD={r['avg_dtssd_rms']:.5f} | hole={r['avg_true_hole_pct']:5.2f}% | "
            f"leak={r['avg_true_leak_pct']:5.2f}% | {r['avg_p50_ms']:5.1f}ms ({r['est_fps']:5.1f} FPS)"
        )
    print(f"详细结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
