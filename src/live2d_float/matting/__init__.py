"""Live2D 实时抠图引擎与后处理模块导出。"""

from .auto_roi_tracker import AutoRoiTracker
from .bg_builder import StaticBgBuildResult, build_static_background_offline
from .cuda_matanyone2_runner import CudaAsyncBufferedRunner, CudaMatAnyone2Runner, is_cuda_available
from .engine import MattingEngine, MattingMetrics, MattingResult
from .models import MODEL_SPECS, ModelSpec, ensure_model_file, get_available_devices
from .npu_static_runner import NpuStaticBgRunner

__all__ = [
    "AutoRoiTracker",
    "CudaAsyncBufferedRunner",
    "CudaMatAnyone2Runner",
    "MODEL_SPECS",
    "MattingEngine",
    "MattingMetrics",
    "MattingResult",
    "ModelSpec",
    "NpuStaticBgRunner",
    "StaticBgBuildResult",
    "build_static_background_offline",
    "ensure_model_file",
    "get_available_devices",
    "is_cuda_available",
]
