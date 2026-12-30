# Live2D Float

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Windows 10/11](https://img.shields.io/badge/Windows-10%2F11-0078D6?logo=windows&logoColor=white)](#硬件支持)
[![MIT License](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

把 B 站虚拟主播直播中的 Live2D 实时抠出来，直接浮在桌面上当桌宠用。

窗口透明无边框、置顶在任务栏上方，可以随便拖位置和缩放，也能一键鼠标穿透不挡操作。配了一个透明弹幕窗，看直播、写代码或者打游戏的时候挂在旁边。

![Live2D Float 运行界面](docs/assets/preview.webp)

---

## 主要功能

- **实时抠图**：
  - **NVIDIA 独显**：用 `MatAnyone2` 做视频连续抠图，配合 `BiRefNet` 定时校准防漂移。不需要提前截空背景，主播玩游戏或者背景一直在动也能稳住，最高能跑 60 帧；内置自动 / 384p / 512p / 720p 几档精度，按桌宠大小和显卡情况调就行。
  - **AMD 独显 / 其他 DX12 显卡**：走 ONNX Runtime DirectML 跑 `ISNet-Anime`，不用装 CUDA。
  - **Intel 核显 / NPU**：保留了固定背景方案（NPU + OpenGL 光流，不占独显也能 60 帧）和核显直接抠图。
  - **纯色绿幕**：绿幕房间可以直接切色键模式，几乎不占资源。
- **自动追踪主播**：换直播间后会自动找画面里的 Live2D（中间大窗或角落小窗都行），带防抖，主播关立绘或下播时桌宠会自动隐藏。想自己定范围的话，在预览画面上用鼠标左键直接框选。
- **流畅的原画预览**：控制台里的直播预览走 OpenGL 硬件直出，和 AI 抠图拆开跑，看 1080p60 不会跟着抠图掉帧；缩到系统托盘后会自动停掉预览省资源。
- **直连 B 站直播间**：支持输入房间号直连、搜主播名字、显示「最近看过」，扫码登录后还能直接看到账号关注的主播和开播状态，点一下就能切过去；声音会自动对齐视频延迟。另外也支持捕获本地窗口或播放本地视频文件。
- **透明弹幕窗**：外描边半透明样式，尽量少遮挡桌面，支持 B 站大小表情、粉丝牌、舰长、礼物、SC，也能直接发弹幕。

---

## 硬件支持

| 显卡 | 推荐方案 | 源码安装 |
|---|---|---|
| **NVIDIA RTX 独显**（建议 6GB 显存以上） | CUDA · `MatAnyone2 + BiRefNet` | `uv sync --extra cuda` |
| **AMD 独显 / 普通 DX12 显卡** | DirectML · `ISNet-Anime` | `uv sync --extra directml` |
| **Intel 核显 / NPU** | OpenVINO · 固定背景 / ISNet | `uv sync` |

---

## 安装和运行

### 直接用（推荐，不用自己装 Python）

1. 去 [Releases](https://github.com/ysl-ovo/live2d-float/releases) 下载最新的 `live2d-float-win64-portable.zip`，解压到任意目录；
2. 双击 **`启动.bat`**；
3. 第一次打开会自动判断本机显卡，装好依赖并下载模型权重，等它跑完就会自动启动。

### 让 Agent 装

```text
部署并启动 https://github.com/ysl-ovo/live2d-float，克隆到本地合适的位置，检查 GPU 类型，使用 uv 管理虚拟环境
```

### 手动从源码运行

需要 Windows 10 / 11 和 [uv](https://docs.astral.sh/uv/)：

```powershell
git clone https://github.com/ysl-ovo/live2d-float.git
cd live2d-float

# 按自己的显卡选一条装依赖
uv sync --extra cuda      # NVIDIA 独显
# uv sync --extra directml  # AMD 独显 / 其他 DX12 显卡
# uv sync                   # Intel 核显 / NPU / CPU

# 国内网络建议加个 HuggingFace 镜像，首次下模型会快很多
$env:HF_ENDPOINT = "https://hf-mirror.com"

# 启动（加上 --no-sync，避免 uv 把刚装好的 CUDA / DirectML 依赖冲掉）
uv run --no-sync live2d-float
```

首次启动会自动把模型权重下到项目里的 `models/` 目录。

---

## 日常使用

- **扫码登录**：切到右侧 **「弹幕与账号」** 标签页，点 **「扫码登录」**，用手机 B 站扫一下就能解锁原画画质、同步关注列表和发弹幕。Cookie 只存在本地 `config.json` 里，不会上传。
- **切直播间**：上方关注栏点头像直接进；顶部输入框输房间号回车直连，输主播名搜人，点空白输入框能看到最近看过。
- **鼠标穿透**：按全局快捷键 **`Ctrl+Shift+L`** 随时锁定或解锁桌宠和弹幕窗的鼠标穿透。
- **后台挂机**：点底部 **「托盘」** 按钮可以把主窗口收到右下角托盘，只留桌宠和弹幕。

---

## 开发与打包

```powershell
# 代码检查和格式化
uv run --no-sync ruff check src scripts
uv run --no-sync ruff format --check src scripts

# 抠图回归测试
uv run --no-sync python scripts/regression_matting.py <本地视频路径>

# 打包便携版压缩包（生成在 dist/live2d-float-win64-portable.zip）
uv run --no-sync python scripts/pack_portable_release.py
```

---

## 后续计划

- [ ] 持续做性能优化，进一步降低显存和 CPU 占用，改善低端独显和核显下的流畅度
- [ ] 支持更多直播平台（如 YouTube、Twitch、抖音等）以及多平台弹幕接入
- [ ] 持续优化复杂发饰、半透明饰品和动态背景下的抠图效果
- [ ] 探索更轻量的打包和分发方式

---

## 反馈与贡献

遇到 Bug、某个直播间抠图效果不理想，或者有想要的功能，都欢迎直接提 [Issue](https://github.com/ysl-ovo/live2d-float/issues)。也欢迎直接提 PR 一起完善这个项目。

---

## 致谢与协议

本项目采用 [MIT License](LICENSE) 开源。

感谢以下开源项目：
- [MatAnyone2](https://github.com/pq-yang/MatAnyone2)（`third_party/MatAnyone2` 包含其推理代码，遵循原项目协议）
- [BiRefNet](https://github.com/ZhengPeng7/BiRefNet)
- [anime-segmentation (ISNet-Anime)](https://github.com/SkyTNT/anime-segmentation)
- [PySide6](https://doc.qt.io/qtforpython-6/)、[PyAV](https://github.com/PyAV-Org/PyAV)、[OpenVINO](https://github.com/openvinotoolkit/openvino)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)
