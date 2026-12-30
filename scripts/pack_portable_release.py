"""一键构建 GitHub Releases 便携分发包 (dist/live2d-float-win64-portable.zip)。

打包内容（~15MB）：
- 项目源码 (src/, third_party/MatAnyone2/, pyproject.toml, .python-version)
- 启动.bat / README.md / LICENSE
- 自动内嵌本机 uv.exe 到 tools/uv.exe（若本机可找到），普通用户解压后双击「启动.bat」即可零门槛运行

自动排除：
- .venv/, .git/, config.json (防泄露 Cookie), models/, samples/, eval_dataset*/, __pycache__/
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"
OUT_ZIP = DIST_DIR / "live2d-float-win64-portable.zip"

INCLUDE_FILES = [
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "README.md",
    "LICENSE",
    "启动.bat",
    "scripts/launch.ps1",
]

INCLUDE_DIRS = [
    "src",
    "third_party/MatAnyone2",
]

EXCLUDE_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".git",
    ".venv",
}

EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".mp4",
    ".flv",
    ".mkv",
    ".safetensors",
    ".onnx",
}


def _should_skip(p: Path) -> bool:
    if any(part in EXCLUDE_PARTS for part in p.parts):
        return True
    if p.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    return p.name == "config.json" and p.parent == ROOT


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    prefix = "live2d-float"
    file_count = 0

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in INCLUDE_FILES:
            fp = ROOT / rel
            if fp.exists():
                zf.write(fp, f"{prefix}/{rel}")
                file_count += 1

        for rel_dir in INCLUDE_DIRS:
            d = ROOT / rel_dir
            if not d.exists():
                continue
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and not _should_skip(fp):
                    arc = f"{prefix}/{fp.relative_to(ROOT).as_posix()}"
                    zf.write(fp, arc)
                    file_count += 1

        uv_exe = shutil.which("uv")
        if uv_exe:
            uv_real = Path(uv_exe).resolve()
            if uv_real.exists() and uv_real.stat().st_size > 1_000_000:
                zf.write(uv_real, f"{prefix}/tools/uv.exe")
                file_count += 1
                print(f"[Pack] 已内嵌便携 uv.exe: {uv_real}")
        else:
            print("[Pack] 未找到本机 uv.exe，启动脚本将在目标机首次运行时自动安装 uv")

    size_mb = OUT_ZIP.stat().st_size / (1024.0 * 1024.0)
    print(f"[Pack] 打包完成: {OUT_ZIP} ({file_count} files, {size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
