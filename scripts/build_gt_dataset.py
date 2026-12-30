"""构建「免费官方 Live2D 模型 + 真实 B 站直播背景」像素级真值（GT Alpha）评测数据集。

特点：
1. 自动从 Live2D 官方 CubismWebSamples 仓库下载 4 个风格互补的免费高质量模型（Hiyori / Mao / Natori / Haru）；
2. 使用 live2d-py (Cubism SDK 5) + OpenGL 离屏 FBO 逐帧确定性 30fps 渲染真实骨骼、口型、眨眼、摆头与头发物理；
3. 采用「真实背景 FBO 直接合成 + 黑底/白底双次解析」保证：
   - 合成画面与 OBS 真实 Live2D 叠加渲染 100% 一致（含半透明发丝、腮红、阴影抗锯齿）；
   - GT_Alpha 为数学精确的亚像素级真值；
4. 使用 PyAV 以真实 B 站直播参数（libx264, yuv420p, 4500kbps, keyint=60）编码 MP4，完整保留色度子采样与块效应；
5. 自动生成 6 大黄金压力测试场景 + `benchmarks/gt_suite.json` + 人工目检预览图。

运行方式（不污染主环境依赖）：
  uv run --with live2d-py --with glfw --with PyOpenGL python scripts/build_gt_dataset.py
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import glfw
import httpx
import live2d
import numpy as np
import OpenGL.GL as gl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GT_DATA_DIR = PROJECT_ROOT / "benchmarks" / "gt_data"
MODELS_DIR = GT_DATA_DIR / "models"
SCENES_DIR = GT_DATA_DIR / "scenes"
SUITE_PATH = PROJECT_ROOT / "benchmarks" / "gt_suite.json"
PREVIEW_PATH = PROJECT_ROOT / "benchmarks" / "out" / "gt_dataset_preview.jpg"

GITHUB_REPO = "Live2D/CubismWebSamples"
GITHUB_BRANCH = "develop"
RAW_BASE = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}"

TARGET_MODELS = ["Hiyori", "Mao", "Natori", "Haru"]
FRAME_W, FRAME_H = 1280, 720
FPS = 30
NUM_FRAMES = 100  # 3.33s @ 30fps (前15帧供预热，[15, 75] 连续60帧核心评测)


@dataclass(frozen=True)
class SceneSpec:
    id: str
    name: str
    model: str
    clean_bg: str
    roi: tuple[float, float, float, float]  # x, y, w, h normalized
    anchor: tuple[float, float]
    scale: float
    offset_x: float  # OpenGL NDC [-1, 1]
    offset_y: float  # OpenGL NDC [-1, 1]
    motion_mode: str  # talk | lively | calm | fast_shake | talk_dark | sing
    micro_shake_px: float = 0.0
    add_overlay: bool = False
    seed: int = 42


SCENE_SPECS: list[SceneSpec] = [
    SceneSpec(
        id="GT1_light_clash",
        name="GT1: 浅粉极简 + Hiyori(白衣细发丝) 极限浅色撞色",
        model="Hiyori",
        clean_bg="samples/clean_bgs/T1_light_22748536_bg.jpg",
        roi=(0.06, 0.06, 0.50, 0.94),
        anchor=(0.50, 0.58),
        scale=1.95,
        offset_x=-0.38,
        offset_y=-1.04,
        motion_mode="talk",
        seed=101,
    ),
    SceneSpec(
        id="GT2_anime_room",
        name="GT2: 精细二次元室内 + Mao(大帽亮发丝缎带)",
        model="Mao",
        clean_bg="samples/clean_bgs/T2_room_30655190_bg.jpg",
        roi=(0.22, 0.04, 0.64, 0.96),
        anchor=(0.50, 0.58),
        scale=1.80,
        offset_x=0.14,
        offset_y=-0.94,
        motion_mode="lively",
        seed=202,
    ),
    SceneSpec(
        id="GT3_dark_clash",
        name="GT3: 暗室深墙 + Natori(纯黑发深西装) 极限暗色撞色",
        model="Natori",
        clean_bg="samples/clean_bgs/T5_dark_1684998_bg.jpg",
        roi=(0.30, 0.06, 0.52, 0.94),
        anchor=(0.50, 0.58),
        scale=2.00,
        offset_x=0.12,
        offset_y=-1.08,
        motion_mode="calm",
        seed=303,
    ),
    SceneSpec(
        id="GT4_fast_motion",
        name="GT4: 深蓝星空 + Haru(长发大幅快速摆头) 零滞后压力",
        model="Haru",
        clean_bg="samples/clean_bgs/T3_star_21752762_bg.jpg",
        roi=(0.30, 0.04, 0.64, 0.96),
        anchor=(0.50, 0.58),
        scale=1.85,
        offset_x=0.24,
        offset_y=-0.98,
        motion_mode="fast_shake",
        seed=404,
    ),
    SceneSpec(
        id="GT5_micro_shake",
        name="GT5: 暗室1.5px镜头呼吸微动 + Hiyori 抗微动压力",
        model="Hiyori",
        clean_bg="samples/clean_bgs/T5_dark_1684998_bg.jpg",
        roi=(0.30, 0.06, 0.52, 0.94),
        anchor=(0.50, 0.58),
        scale=1.95,
        offset_x=0.12,
        offset_y=-1.04,
        motion_mode="talk_dark",
        micro_shake_px=1.5,
        seed=505,
    ),
    SceneSpec(
        id="GT6_overlay_text",
        name="GT6: 暗木歌回 + Haru + 飘尘光粒与滚动歌词干扰",
        model="Haru",
        clean_bg="samples/clean_bgs/T4_cafe_31368705_bg.jpg",
        roi=(0.26, 0.04, 0.60, 0.96),
        anchor=(0.50, 0.58),
        scale=1.85,
        offset_x=0.12,
        offset_y=-0.98,
        motion_mode="sing",
        add_overlay=True,
        seed=606,
    ),
]


def _resolve_default_branch(client: httpx.Client) -> str:
    r = client.get(f"https://api.github.com/repos/{GITHUB_REPO}")
    r.raise_for_status()
    return r.json().get("default_branch", "develop")


def download_official_models(models: list[str]) -> dict[str, Path]:
    """通过 GitHub Git Tree API 一次性检索并按需下载官方免费 Live2D 模型核心资产（跳过音频等无用文件）。"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}

    missing = [m for m in models if not (MODELS_DIR / m / f"{m}.model3.json").exists()]
    if not missing:
        for m in models:
            result[m] = MODELS_DIR / m / f"{m}.model3.json"
        print(f"[Download] 所有 {len(models)} 个官方 Live2D 模型已就绪，跳过下载。")
        return result

    with httpx.Client(trust_env=False, timeout=30.0, follow_redirects=True) as client:
        branch = _resolve_default_branch(client)
        raw_base = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{branch}"
        print(f"[Download] 获取仓库 {GITHUB_REPO}@{branch} 文件树...")
        tree_resp = client.get(f"https://api.github.com/repos/{GITHUB_REPO}/git/trees/{branch}?recursive=1")
        tree_resp.raise_for_status()
        tree = tree_resp.json().get("tree", [])

        for m in missing:
            prefix = f"Samples/Resources/{m}/"
            files = [
                item["path"]
                for item in tree
                if item.get("type") == "blob"
                and item["path"].startswith(prefix)
                and not item["path"].lower().endswith((".wav", ".mp3", ".ogg"))
            ]
            if not files:
                raise RuntimeError(f"在 {GITHUB_REPO}@{branch} 中未找到模型 {m}")
            print(f"[Download] 下载模型 {m}（共 {len(files)} 个文件）...")
            for rel_repo_path in files:
                rel_local = rel_repo_path[len("Samples/Resources/") :]
                dst = MODELS_DIR / rel_local
                if dst.exists() and dst.stat().st_size > 0:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                url = f"{raw_base}/{rel_repo_path}"
                resp = client.get(url)
                resp.raise_for_status()
                dst.write_bytes(resp.content)
            model_json = MODELS_DIR / m / f"{m}.model3.json"
            if not model_json.exists():
                raise RuntimeError(f"模型 {m} 缺少入口文件: {model_json}")
            print(f"[Download] 完成模型 {m} -> {model_json}")

    for m in models:
        result[m] = MODELS_DIR / m / f"{m}.model3.json"
    return result


class OffscreenFBO:
    """1280x720 RGBA8 + Depth/Stencil 离屏渲染缓冲（带背景纹理绘制能力，确保 Alpha 精度与 Live2D Mask 正常）。"""

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.fbo = gl.glGenFramebuffers(1)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)

        self.color_tex = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.color_tex)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, width, height, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.color_tex, 0)

        self.rbo = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, self.rbo)
        gl.glRenderbufferStorage(gl.GL_RENDERBUFFER, gl.GL_DEPTH24_STENCIL8, width, height)
        gl.glFramebufferRenderbuffer(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_STENCIL_ATTACHMENT, gl.GL_RENDERBUFFER, self.rbo)

        status = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER)
        if status != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"Offscreen FBO incomplete: {hex(status)}")
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)

    def bind(self) -> None:
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glViewport(0, 0, self.w, self.h)

    def read_rgba(self) -> np.ndarray:
        """读取当前 FBO 为 top-down uint8 RGBA (H, W, 4)。"""
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        raw = gl.glReadPixels(0, 0, self.w, self.h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.h, self.w, 4)
        return np.flipud(arr).copy()

    def release(self) -> None:
        gl.glDeleteRenderbuffers(1, [self.rbo])
        gl.glDeleteTextures(1, [self.color_tex])
        gl.glDeleteFramebuffers(1, [self.fbo])


def _apply_procedural_pose(model: live2d.Model, mode: str, t: float, dt: float) -> None:
    """确定性编排自然逼真的虚拟主播 Live2D 动作（口型、眨眼、呼吸、摇头、倾斜）并驱动真实物理。"""
    # 1. 基础周期推进（自动眨眼与呼吸）
    model.Update(dt)

    # 2. 按场景模式叠加自然头部/身体/口型参数（覆盖在模型参数上，再跑一次物理让头发/缎带真实跟随！）
    if mode == "talk":
        ang_x = 14.0 * math.sin(2.0 * math.pi * 0.35 * t) + 6.0 * math.sin(2.0 * math.pi * 0.82 * t)
        ang_y = 8.0 * math.sin(2.0 * math.pi * 0.52 * t + 0.4)
        ang_z = 9.0 * math.sin(2.0 * math.pi * 0.28 * t + 0.7)
        body_x = 5.0 * math.sin(2.0 * math.pi * 0.35 * t - 0.3)
        body_z = 3.0 * math.sin(2.0 * math.pi * 0.28 * t)
        mouth = 0.45 + 0.45 * max(0.0, math.sin(2.0 * math.pi * 2.6 * t) * math.cos(2.0 * math.pi * 0.75 * t))
    elif mode == "lively":
        ang_x = 22.0 * math.sin(2.0 * math.pi * 0.48 * t)
        ang_y = 14.0 * math.sin(2.0 * math.pi * 0.72 * t + 0.2)
        ang_z = 16.0 * math.sin(2.0 * math.pi * 0.41 * t + 1.0)
        body_x = 8.0 * math.sin(2.0 * math.pi * 0.48 * t - 0.25)
        body_z = 6.0 * math.sin(2.0 * math.pi * 0.41 * t)
        mouth = 0.55 * max(0.0, math.sin(2.0 * math.pi * 3.1 * t)) + 0.25 * max(0.0, math.sin(2.0 * math.pi * 1.3 * t))
    elif mode == "calm":
        ang_x = 12.0 * math.sin(2.0 * math.pi * 0.26 * t)
        ang_y = 7.0 * math.sin(2.0 * math.pi * 0.37 * t + 0.5)
        ang_z = 6.0 * math.sin(2.0 * math.pi * 0.22 * t)
        body_x = 3.5 * math.sin(2.0 * math.pi * 0.26 * t - 0.2)
        body_z = 2.0 * math.sin(2.0 * math.pi * 0.22 * t)
        mouth = 0.35 + 0.40 * max(0.0, math.sin(2.0 * math.pi * 2.1 * t))
    elif mode == "fast_shake":
        # 高频大幅度摆头 + 身体横摆（强物理甩发，零滞后压力测试！）
        ang_x = 30.0 * math.sin(2.0 * math.pi * 0.95 * t)
        ang_y = 18.0 * math.sin(2.0 * math.pi * 1.25 * t + 0.3)
        ang_z = 24.0 * math.sin(2.0 * math.pi * 0.85 * t + 0.8)
        body_x = 10.0 * math.sin(2.0 * math.pi * 0.95 * t - 0.2)
        body_z = 8.0 * math.sin(2.0 * math.pi * 0.85 * t)
        mouth = 0.65 * max(0.0, math.sin(2.0 * math.pi * 3.8 * t))
    elif mode == "talk_dark":
        ang_x = 16.0 * math.sin(2.0 * math.pi * 0.40 * t + 0.5)
        ang_y = 9.0 * math.sin(2.0 * math.pi * 0.55 * t)
        ang_z = 11.0 * math.sin(2.0 * math.pi * 0.33 * t + 0.3)
        body_x = 5.5 * math.sin(2.0 * math.pi * 0.40 * t)
        body_z = 3.5 * math.sin(2.0 * math.pi * 0.33 * t)
        mouth = 0.50 * max(0.0, math.sin(2.0 * math.pi * 2.8 * t))
    else:  # sing
        ang_x = 18.0 * math.sin(2.0 * math.pi * 0.42 * t)
        ang_y = 12.0 * math.sin(2.0 * math.pi * 0.63 * t)
        ang_z = 15.0 * math.sin(2.0 * math.pi * 0.42 * t + 1.2)
        body_x = 7.0 * math.sin(2.0 * math.pi * 0.42 * t - 0.3)
        body_z = 5.0 * math.sin(2.0 * math.pi * 0.42 * t)
        mouth = 0.30 + 0.65 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 1.6 * t))

    # 规律自然眨眼
    blink_phase = t % 2.7
    eye_open = 0.05 if 2.48 <= blink_phase <= 2.60 else 1.0

    # 设置标准 Cubism 3/4/5 参数
    model.SetParamById("ParamAngleX", ang_x, 1.0)
    model.SetParamById("ParamAngleY", ang_y, 1.0)
    model.SetParamById("ParamAngleZ", ang_z, 1.0)
    model.SetParamById("ParamBodyAngleX", body_x, 1.0)
    model.SetParamById("ParamBodyAngleZ", body_z, 1.0)
    model.SetParamById("ParamMouthOpenY", float(np.clip(mouth, 0.0, 1.0)), 1.0)
    model.SetParamById("ParamEyeLOpen", eye_open, 1.0)
    model.SetParamById("ParamEyeROpen", eye_open, 1.0)
    model.SetParamById("ParamBreath", 0.5 + 0.5 * math.sin(2.0 * math.pi * 0.30 * t), 1.0)

    # 物理跟随，让发丝、衣摆、缎带随动作真实惯性摆动
    model.UpdatePhysics(dt)


def _apply_micro_shake(bg_bgr: np.ndarray, t: float, amp_px: float) -> np.ndarray:
    """模拟真实暗室直播间 1.5px 缓慢呼吸镜头微动（亚像素仿射平移）。"""
    if amp_px <= 0.0:
        return bg_bgr
    dx = amp_px * math.sin(2.0 * math.pi * 0.45 * t)
    dy = (amp_px * 0.68) * math.cos(2.0 * math.pi * 0.31 * t + 0.4)
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        bg_bgr,
        M,
        (bg_bgr.shape[1], bg_bgr.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _apply_sing_overlay(
    bg_bgr: np.ndarray,
    frame_idx: int,
    t: float,
    particles: list[tuple[float, float, float, float, float]],
) -> np.ndarray:
    """在歌回背景层叠加真实感飘尘光粒、顶部漂浮弹幕与底部滚动歌词（仅在背景层/周边区域，不改变人物真值）。"""
    out = bg_bgr.copy()
    h, w = out.shape[:2]

    # 1. 柔和漂浮光尘粒子
    overlay = out.copy()
    for x0, y0, vx, vy, rad in particles:
        px = int((x0 + vx * t) % w)
        py = int((y0 + vy * t) % h)
        r = max(2, int(rad))
        cv2.circle(overlay, (px, py), r + 3, (175, 225, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (px, py), r, (235, 248, 255), -1, cv2.LINE_AA)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0.0)

    # 2. 顶部与两侧飘过弹幕/歌回进度条（真实 B 站白色带描边字幕质感）
    dm_texts = [
        (78, 190, "88888888888888888", 0.72),
        (128, 150, "好听!! Sing with Live2D ~~~", 0.65),
        (178, 225, "WWWWW  BGM + VOCAL PERFECT!", 0.62),
    ]
    for y_pos, speed, txt, scale in dm_texts:
        x_pos = int(w - ((frame_idx * speed / FPS + y_pos * 3) % (w + 520)))
        cv2.putText(out, txt, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (18, 18, 24), 4, cv2.LINE_AA)
        cv2.putText(out, txt, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 250), 2, cv2.LINE_AA)

    # 3. 左下与右下滚动歌词装饰条（落入 ROI 左右下边角背景区，实测是否泄露进前景！）
    lyric = f"  NOW PLAYING: Starlight Acoustic  [{int(t // 60):02d}:{int(t % 60):02d}]  ~~~  La La La ~~~  "
    lx = int(w * 0.20 + 260 - ((frame_idx * 4.5) % 520))
    ly = h - 38
    cv2.putText(out, lyric, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (12, 12, 16), 4, cv2.LINE_AA)
    cv2.putText(out, lyric, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 238, 195), 2, cv2.LINE_AA)
    return out


def _encode_h264_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 30, bitrate: int = 4_500_000) -> None:
    """使用 PyAV 按真实 B 站直播码率参数编码 H.264 YUV420 MP4。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        cctx = stream.codec_context
        cctx.width = w
        cctx.height = h
        cctx.pix_fmt = "yuv420p"
        cctx.bit_rate = bitrate
        cctx.options = {
            "preset": "medium",
            "profile": "high",
            "g": str(fps * 2),  # keyint = 60 (2s GOP, B站标准)
            "bf": "2",
        }
        for fr in frames_bgr:
            vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()


def _composite_exact_and_gt_alpha(
    rgba_black: np.ndarray,
    rgba_white: np.ndarray,
    bg_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """黑底 + 白底双次 Draw 数学精确解析：
    对于任意 SRC_OVER / Premultiplied 渲染管线：
      I_black = C_premul
      I_white = C_premul + (1 - alpha_exact) * 1.0
      => alpha_exact = 1.0 - (I_white - I_black)
      => I_comp(BG)  = I_black + (1 - alpha_exact) * BG
    返回：(comp_bgr_uint8, gt_alpha_uint8, max_fbo_alpha_diff)
    """
    b_rgb = rgba_black[:, :, :3].astype(np.float32) / 255.0
    w_rgb = rgba_white[:, :, :3].astype(np.float32) / 255.0
    fbo_a = rgba_black[:, :, 3].astype(np.float32) / 255.0

    # 逐通道精确透射率 T = clip(I_white - I_black, 0, 1)，标量 GT Alpha = 1 - mean(T)
    trans = np.clip(w_rgb - b_rgb, 0.0, 1.0)
    alpha_exact = np.clip(1.0 - trans.mean(axis=2), 0.0, 1.0)

    # 精确合成（与真实 OBS/OpenGL 绘制在 BG 上一致，无黑边无色差）
    bg_rgb = bg_bgr[:, :, ::-1].astype(np.float32) / 255.0
    comp_rgb = np.clip(b_rgb + trans * bg_rgb, 0.0, 1.0)
    comp_bgr = (comp_rgb[:, :, ::-1] * 255.0 + 0.5).astype(np.uint8)
    gt_alpha_u8 = (alpha_exact * 255.0 + 0.5).astype(np.uint8)

    diff = float(np.max(np.abs(alpha_exact - fbo_a)))
    return comp_bgr, gt_alpha_u8, diff


def main() -> None:
    t0 = time.perf_counter()
    model_paths = download_official_models(TARGET_MODELS)
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 初始化隐藏 OpenGL 窗口 + 离屏 FBO
    if not glfw.init():
        raise RuntimeError("glfw.init() failed")
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    glfw.window_hint(glfw.ALPHA_BITS, 8)
    glfw.window_hint(glfw.STENCIL_BITS, 8)
    win = glfw.create_window(FRAME_W, FRAME_H, "live2d_gt_offscreen", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("glfw.create_window() failed")
    glfw.make_context_current(win)

    live2d.init()
    live2d.glInit()
    fbo = OffscreenFBO(FRAME_W, FRAME_H)

    suite_scenes: list[dict] = []
    preview_rows: list[np.ndarray] = []

    try:
        for spec in SCENE_SPECS:
            st = time.perf_counter()
            bg_path = PROJECT_ROOT / spec.clean_bg
            bg_raw = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
            if bg_raw is None:
                raise RuntimeError(f"无法读取背景图: {bg_path}")
            if bg_raw.shape[:2] != (FRAME_H, FRAME_W):
                bg_raw = cv2.resize(bg_raw, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)

            # 加载独立 Live2D 模型实例
            model = live2d.Model()
            model.LoadModelJson(str(model_paths[spec.model]), True)
            model.Resize(FRAME_W, FRAME_H)
            model.SetScale(spec.scale)
            model.SetOffset(spec.offset_x, spec.offset_y)
            model.SetAutoBlink(False)
            model.SetAutoBreath(False)

            # 预热 15 步让物理弹簧进入自然平衡态
            dt = 1.0 / float(FPS)
            for warm_i in range(15):
                _apply_procedural_pose(model, spec.motion_mode, -0.5 + warm_i * dt, dt)

            # 计算 ROI 像素框
            rx, ry, rw, rh = spec.roi
            x1 = int(round(rx * FRAME_W))
            y1 = int(round(ry * FRAME_H))
            x2 = int(round((rx + rw) * FRAME_W))
            y2 = int(round((ry + rh) * FRAME_H))

            # 若为歌回场景，生成确定性飘尘粒子
            rng = np.random.default_rng(spec.seed)
            particles = [
                (
                    float(rng.uniform(0, FRAME_W)),
                    float(rng.uniform(0, FRAME_H)),
                    float(rng.uniform(-22, 22)),
                    float(rng.uniform(-45, -14)),
                    float(rng.uniform(2.0, 5.5)),
                )
                for _ in range(36)
            ]

            frames_bgr: list[np.ndarray] = []
            gt_alphas_roi: list[np.ndarray] = []
            max_fbo_diff = 0.0

            for fi in range(NUM_FRAMES):
                t = fi * dt
                _apply_procedural_pose(model, spec.motion_mode, t, dt)

                # 1) 黑底渲染
                fbo.bind()
                live2d.clearBuffer(0.0, 0.0, 0.0, 0.0)
                model.Draw()
                rgba_black = fbo.read_rgba()

                # 2) 白底渲染（同一姿态，精确解析真值 Alpha）
                fbo.bind()
                live2d.clearBuffer(1.0, 1.0, 1.0, 1.0)
                model.Draw()
                rgba_white = fbo.read_rgba()

                # 3) 生成本帧背景（含可选 1.5px 微动 / 飘尘歌词）
                bg_frame = _apply_micro_shake(bg_raw, t, spec.micro_shake_px)
                if spec.add_overlay:
                    bg_frame = _apply_sing_overlay(bg_frame, fi, t, particles)

                comp_bgr, gt_alpha_u8, fbo_diff = _composite_exact_and_gt_alpha(rgba_black, rgba_white, bg_frame)
                max_fbo_diff = max(max_fbo_diff, fbo_diff)

                frames_bgr.append(comp_bgr)
                gt_alphas_roi.append(gt_alpha_u8[y1:y2, x1:x2].copy())

            # 校验人物在 ROI 中的面积占比与边缘完整性
            mid = NUM_FRAMES // 2
            mid_gt = gt_alphas_roi[mid]
            fg_ratio = float((mid_gt > 128).mean()) * 100.0
            top_touch = float((mid_gt[0, :] > 128).mean()) * 100.0
            left_touch = float((mid_gt[:, 0] > 128).mean()) * 100.0
            right_touch = float((mid_gt[:, -1] > 128).mean()) * 100.0

            # 导出真实 H.264 压缩 MP4 与精确 GT_Alpha NPZ
            video_rel = f"benchmarks/gt_data/scenes/{spec.id}.mp4"
            gt_rel = f"benchmarks/gt_data/scenes/{spec.id}_gt_alpha.npz"
            _encode_h264_mp4(frames_bgr, PROJECT_ROOT / video_rel, fps=FPS)
            np.savez_compressed(
                PROJECT_ROOT / gt_rel,
                gt_alpha=np.stack(gt_alphas_roi, axis=0),
                roi_px=np.array([x1, y1, x2, y2], dtype=np.int32),
            )

            suite_scenes.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "model": spec.model,
                    "video": video_rel,
                    "gt_alpha": gt_rel,
                    "clean_bg": spec.clean_bg,
                    "roi": list(spec.roi),
                    "anchor": list(spec.anchor),
                    "micro_shake_px": spec.micro_shake_px,
                    "has_overlay": spec.add_overlay,
                }
            )

            # 拼装人工目检预览行（全图带ROI框 | ROI合成图 | 精确GT_Alpha | 绿幕真值合成）
            tw, th = 320, 240
            full_vis = frames_bgr[mid].copy()
            cv2.rectangle(full_vis, (x1, y1), (x2, y2), (0, 255, 120), 3)
            p_full = cv2.resize(full_vis, (tw, th), interpolation=cv2.INTER_AREA)

            roi_comp = frames_bgr[mid][y1:y2, x1:x2]
            p_roi = cv2.resize(roi_comp, (tw, th), interpolation=cv2.INTER_AREA)

            p_alpha = cv2.resize(cv2.cvtColor(mid_gt, cv2.COLOR_GRAY2BGR), (tw, th), interpolation=cv2.INTER_AREA)

            # 真值抠在棋盘格/深绿幕上验发丝边缘是否干净无黑边
            a_f = mid_gt.astype(np.float32)[:, :, None] / 255.0
            green = np.full_like(roi_comp, (60, 210, 80), dtype=np.uint8)
            gt_on_green = np.clip(
                roi_comp.astype(np.float32) * a_f + green.astype(np.float32) * (1.0 - a_f), 0, 255
            ).astype(np.uint8)
            p_green = cv2.resize(gt_on_green, (tw, th), interpolation=cv2.INTER_AREA)

            for panel, lbl in [
                (p_full, f"{spec.id} ({spec.model})"),
                (p_roi, f"ROI Comp fg={fg_ratio:.1f}%"),
                (p_alpha, f"Exact GT_Alpha (diff={max_fbo_diff:.3f})"),
                (p_green, f"GT Cutout Check (T:{top_touch:.0f}% L:{left_touch:.0f}% R:{right_touch:.0f}%)"),
            ]:
                cv2.rectangle(panel, (0, 0), (tw, 24), (16, 16, 20), -1)
                cv2.putText(panel, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 248, 255), 1, cv2.LINE_AA)
            preview_rows.append(np.hstack([p_full, p_roi, p_alpha, p_green]))

            del model
            print(
                f"[GT Build] {spec.id:<18} | model={spec.model:<6} | fg={fg_ratio:4.1f}% "
                f"| edge_touch(T/L/R)={top_touch:.0f}/{left_touch:.0f}/{right_touch:.0f}% "
                f"| fbo_diff={max_fbo_diff:.4f} | {time.perf_counter() - st:.1f}s"
            )
    finally:
        fbo.release()
        live2d.dispose()
        glfw.terminate()

    # 保存套件配置 JSON（轻量化入库）
    suite_obj = {
        "suite_name": "live2d-float-gt-synthetic-v1",
        "description": "免费官方 Live2D 模型 (Hiyori/Mao/Natori/Haru) + 真实 B 站直播背景 + H.264 4500kbps YUV420 压缩像素级真值评测集",
        "fps": FPS,
        "num_frames": NUM_FRAMES,
        "default_eval_window": [15, 75],
        "default_thresholds": {
            "mad_max": 0.015,
            "dtssd_max": 0.008,
            "true_hole_pct_max": 1.2,
            "true_leak_pct_max": 1.0,
            "fg_p50_ms_max": 24.0,
        },
        "regression_tolerance": {
            "mad_delta": 0.002,
            "dtssd_delta": 0.0015,
            "true_hole_pct_delta": 0.35,
            "true_leak_pct_delta": 0.35,
            "fg_p50_ms_delta": 3.0,
        },
        "scenes": suite_scenes,
    }
    SUITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUITE_PATH.write_text(json.dumps(suite_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 导出 6 场景预览总图
    grid = np.vstack(preview_rows)
    cv2.imwrite(str(PREVIEW_PATH), grid, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"\n[GT Build] 全部 6 场景真值数据集构建完成！总耗时 {time.perf_counter() - t0:.1f}s")
    print(f"[GT Build] 套件配置 -> {SUITE_PATH}")
    print(f"[GT Build] 验图预览 -> {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
