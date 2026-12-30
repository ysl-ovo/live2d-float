"""抠图模型注册表、自动下载与 OpenVINO 硬件设备检测（支持 GPU+NPU 异构双擎并发）。"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import openvino as ov
from huggingface_hub import hf_hub_download

from ..config import MODELS_DIR, OV_CACHE_DIR


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    description: str
    filename: str
    hf_repo: str
    fallback_url: str = ""
    default_device: str = "GPU"
    supports_npu: bool = False
    supports_dual: bool = False
    fixed_size: int | None = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "matanyone2_cuda": ModelSpec(
        model_id="matanyone2_cuda",
        display_name="MatAnyone2 + BiRefNet 独显满血版 (720p · CUDAGraph 50fps · 独显推荐)",
        description="NVIDIA RTX 独显主力：BiRefNet-matting 首帧锁定 + MatAnyone2 720p 长时记忆流式抠图，无需空背景",
        filename="",
        hf_repo="PeiqingYang/MatAnyone2",
        default_device="CUDA",
        supports_npu=False,
        supports_dual=False,
        fixed_size=720,
    ),
    "hybrid_bg": ModelSpec(
        model_id="hybrid_bg",
        display_name="固定背景协同模式 (NPU语义 + GL720p光流精修 · 核显推荐)",
        description="核显/NPU主力：一键本地采空背景或导入AI空背景，NPU异步语义 + 核显OpenGL 720p光流精修",
        filename="isnetis.onnx",
        hf_repo="skytnt/anime-seg",
        default_device="NPU",
        supports_npu=True,
        supports_dual=False,
        fixed_size=1024,
    ),
    "isnet_anime": ModelSpec(
        model_id="isnet_anime",
        display_name="ISNet-Anime 动态盲抠 (1024 · 双擎真30fps)",
        description="无需空背景，大上下文防角落灰雾 + GPU+NPU并发，适合游戏回/动态画面",
        filename="isnetis.onnx",
        hf_repo="skytnt/anime-seg",
        default_device="GPU+NPU",
        supports_npu=True,
        supports_dual=True,
        fixed_size=1024,
    ),
    "chroma_bg": ModelSpec(
        model_id="chroma_bg",
        display_name="纯色绿幕 / 静态空背景差分 (零AI功耗)",
        description="纯像素差分或绿幕色键，耗时 <5ms，零核显占用",
        filename="",
        hf_repo="",
        default_device="CPU",
        supports_npu=False,
        supports_dual=False,
        fixed_size=None,
    ),
}


def is_directml_available() -> bool:
    """检测当前环境是否安装并可用 ONNX Runtime DirectML（支持 AMD / Intel / 任意 Windows DX12 显卡）。"""
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def get_available_devices() -> list[tuple[str, str]]:
    """返回本机可用加速设备列表 [(id, 描述), ...]，自动置顶 NVIDIA CUDA 独显、DirectML 通用独显或 Intel GPU+NPU 双擎。"""
    out: list[tuple[str, str]] = []
    try:
        from .cuda_matanyone2_runner import get_cuda_device_name, is_cuda_available

        if is_cuda_available():
            gpu_name = get_cuda_device_name() or "NVIDIA CUDA GPU"
            out.append(("CUDA", f"{gpu_name} (CUDAGraph 50+ FPS)"))
    except Exception:
        pass

    if is_directml_available():
        out.append(("DIRECTML", "DirectML 通用显卡加速 (AMD / Intel / DX12)"))

    core = ov.Core()
    avail = list(core.available_devices)
    if "GPU" in avail and "NPU" in avail:
        out.append(("GPU+NPU", "双擎异构并发 (Arc GPU + Intel NPU · ~30fps)"))
    for dev in avail:
        try:
            full = str(core.get_property(dev, "FULL_DEVICE_NAME"))
        except Exception:
            full = dev
        out.append((dev, full))
    return out


def ensure_model_file(model_id: str) -> Path | None:
    """确保指定模型权重已下载到本地，返回路径。"""
    spec = MODEL_SPECS.get(model_id)
    if spec is None or not spec.filename:
        return None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_path = MODELS_DIR / spec.filename
    if local_path.exists() and local_path.stat().st_size > 1024:
        return local_path

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    try:
        dl = hf_hub_download(
            repo_id=spec.hf_repo,
            filename=spec.filename,
            local_dir=str(MODELS_DIR),
        )
        return Path(dl)
    except Exception:
        if spec.fallback_url:
            urllib.request.urlretrieve(spec.fallback_url, local_path)
            return local_path
        raise
