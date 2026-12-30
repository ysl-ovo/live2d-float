"""下载抠图 ONNX 模型并在本机 CPU / Arc GPU / NPU 上运行 OpenVINO 性能基准测试。"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import openvino as ov
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CACHE_DIR = MODELS_DIR / ".ov_cache"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def download_models() -> dict[str, Path]:
    paths: dict[str, Path] = {}

    # 1. isnet-anime (skytnt/anime-seg)
    isnet_path = MODELS_DIR / "isnetis.onnx"
    if not isnet_path.exists():
        print("下载 isnetis.onnx (skytnt/anime-seg)...")
        dl = hf_hub_download(
            repo_id="skytnt/anime-seg",
            filename="isnetis.onnx",
            local_dir=str(MODELS_DIR),
        )
        isnet_path = Path(dl)
    paths["isnet_anime"] = isnet_path

    # 2. RVM MobileNetV3 (PeterL1n/RobustVideoMatting)
    rvm_path = MODELS_DIR / "rvm_mobilenetv3_fp32.onnx"
    if not rvm_path.exists():
        print("下载 rvm_mobilenetv3_fp32.onnx...")
        try:
            dl = hf_hub_download(
                repo_id="LPDoctor/video_matting",
                filename="rvm_mobilenetv3_fp32.onnx",
                local_dir=str(MODELS_DIR),
            )
            rvm_path = Path(dl)
        except Exception as exc:
            print(f"HF 下载失败 ({exc})，改用 GitHub Releases...")
            url = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"
            urllib.request.urlretrieve(url, rvm_path)
    paths["rvm_mobilenetv3"] = rvm_path

    return paths


def inspect_model(core: ov.Core, name: str, path: Path) -> ov.Model:
    model = core.read_model(str(path))
    print(f"\n=== 模型: {name} ({path.stat().st_size / 1024 / 1024:.1f} MB) ===")
    for inp in model.inputs:
        print(f"  Input : {inp.get_any_name()} shape={inp.partial_shape} type={inp.element_type}")
    for out in model.outputs:
        print(f"  Output: {out.get_any_name()} shape={out.partial_shape} type={out.element_type}")
    return model


def bench_isnet(core: ov.Core, path: Path, size: int, device: str, runs: int = 20) -> None:
    try:
        model = core.read_model(str(path))
        inp = model.inputs[0]
        inp_name = inp.get_any_name()
        model.reshape({inp_name: [1, 3, size, size]})
        t0 = time.perf_counter()
        config = {"CACHE_DIR": str(CACHE_DIR)}
        if device == "GPU":
            config["PERFORMANCE_HINT"] = "LATENCY"
        compiled = core.compile_model(model, device, config)
        compile_s = time.perf_counter() - t0

        dummy = np.random.rand(1, 3, size, size).astype(np.float32)
        req = compiled.create_infer_request()
        # warmup
        for _ in range(3):
            req.infer({inp_name: dummy})

        t1 = time.perf_counter()
        for _ in range(runs):
            req.infer({inp_name: dummy})
        elapsed = time.perf_counter() - t1
        ms = elapsed / runs * 1000
        fps = runs / elapsed
        print(f"  [isnet_anime {size}x{size} @ {device:3s}] 编译={compile_s:.2f}s | {ms:6.2f} ms/帧 | {fps:6.1f} FPS")
    except Exception as exc:
        print(f"  [isnet_anime {size}x{size} @ {device:3s}] 失败: {exc}")


def bench_rvm(core: ov.Core, path: Path, size: int, device: str, runs: int = 30) -> None:
    try:
        model = core.read_model(str(path))
        # RVM inputs: src, r1i, r2i, r3i, r4i, downsample_ratio
        # MobileNetV3 recurrent feature shapes for size H=W=S:
        # r1: [1, 16, S/2, S/2], r2: [1, 20, S/4, S/4], r3: [1, 40, S/8, S/8], r4: [1, 64, S/16, S/16]
        # (with downsample_ratio=1.0 for 384/512 ROI)
        shapes = {
            "src": [1, 3, size, size],
            "r1i": [1, 16, size // 2, size // 2],
            "r2i": [1, 20, size // 4, size // 4],
            "r3i": [1, 40, size // 8, size // 8],
            "r4i": [1, 64, size // 16, size // 16],
            "downsample_ratio": [1],
        }
        # Only reshape if static required (NPU) or fixed benchmark
        if device == "NPU":
            model.reshape(shapes)
        t0 = time.perf_counter()
        config = {"CACHE_DIR": str(CACHE_DIR)}
        if device == "GPU":
            config["PERFORMANCE_HINT"] = "LATENCY"
        compiled = core.compile_model(model, device, config)
        compile_s = time.perf_counter() - t0

        inputs = {
            "src": np.random.rand(1, 3, size, size).astype(np.float32),
            "r1i": np.zeros((1, 16, size // 2, size // 2), dtype=np.float32),
            "r2i": np.zeros((1, 20, size // 4, size // 4), dtype=np.float32),
            "r3i": np.zeros((1, 40, size // 8, size // 8), dtype=np.float32),
            "r4i": np.zeros((1, 64, size // 16, size // 16), dtype=np.float32),
            "downsample_ratio": np.array([1.0], dtype=np.float32),
        }
        req = compiled.create_infer_request()
        for _ in range(3):
            req.infer(inputs)

        t1 = time.perf_counter()
        for _ in range(runs):
            req.infer(inputs)
        elapsed = time.perf_counter() - t1
        ms = elapsed / runs * 1000
        fps = runs / elapsed
        print(f"  [rvm_mnv3    {size}x{size} @ {device:3s}] 编译={compile_s:.2f}s | {ms:6.2f} ms/帧 | {fps:6.1f} FPS")
    except Exception as exc:
        print(f"  [rvm_mnv3    {size}x{size} @ {device:3s}] 失败: {exc}")


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    paths = download_models()
    core = ov.Core()
    print("可用设备:", core.available_devices)

    for name, path in paths.items():
        inspect_model(core, name, path)

    print("\n=== 推理速度基准测试 ===")
    for size in (384, 512):
        for dev in ("GPU", "NPU", "CPU"):
            if dev in core.available_devices:
                bench_isnet(core, paths["isnet_anime"], size, dev)
    for size in (384, 512):
        for dev in ("GPU", "NPU", "CPU"):
            if dev in core.available_devices:
                bench_rvm(core, paths["rvm_mobilenetv3"], size, dev)


if __name__ == "__main__":
    main()
