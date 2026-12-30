"""硬件加速可视化 ROI 裁剪框选 + 锚点标定 + 纯色吸色画布（OpenGL 原画 YUV420P/BGR + VSync）。"""

from __future__ import annotations

import numpy as np
import shiboken6
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QVector2D, QVector4D
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLPixelTransferOptions,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..config import RoiBox
from ..sources.base import PreviewFrame

_VERT_SRC = """
#version 120
attribute vec2 aPos;
attribute vec2 aUV;
varying vec2 vUV;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vUV = aUV;
}
"""

_FRAG_SRC = """
#version 120
uniform sampler2D uTexY;
uniform sampler2D uTexU;
uniform sampler2D uTexV;
uniform sampler2D uTexBGR;
uniform int uFormat;       // 0 = YUV420P (3x R8), 1 = BGR (RGB8)
uniform int uFullRange;    // 0 = TV Limited (16..235), 1 = PC Full (0..255)
uniform int uBt709;        // 1 = BT.709 (HD), 0 = BT.601 (SD)
uniform vec2 uWinSize;     // 物理像素宽高
uniform vec4 uImgRect;     // (left, top, width, height) 物理像素
uniform vec4 uRoiRect;     // (x1, y1, x2, y2) 归一化 [0, 1]
uniform float uDpr;
varying vec2 vUV;

void main() {
    vec3 bg = vec3(10.0, 14.0, 21.0) / 255.0;
    vec2 px = vUV * uWinSize;
    vec2 imgUV = (px - uImgRect.xy) / max(uImgRect.zw, vec2(1.0));
    if (imgUV.x < 0.0 || imgUV.x > 1.0 || imgUV.y < 0.0 || imgUV.y > 1.0) {
        gl_FragColor = vec4(bg, 1.0);
        return;
    }

    vec3 rgb;
    if (uFormat == 0) {
        float y = texture2D(uTexY, imgUV).r;
        float u = texture2D(uTexU, imgUV).r;
        float v = texture2D(uTexV, imgUV).r;
        if (uFullRange == 0) {
            y = (y - 0.0627451) * 1.1643836;
            u = (u - 0.5019608) * 1.1383929;
            v = (v - 0.5019608) * 1.1383929;
        } else {
            u = u - 0.5019608;
            v = v - 0.5019608;
        }
        if (uBt709 != 0) {
            rgb = vec3(
                y + 1.574800 * v,
                y - 0.187324 * u - 0.468124 * v,
                y + 1.855600 * u
            );
        } else {
            rgb = vec3(
                y + 1.402000 * v,
                y - 0.344136 * u - 0.714136 * v,
                y + 1.772000 * u
            );
        }
        rgb = clamp(rgb, 0.0, 1.0);
    } else {
        rgb = texture2D(uTexBGR, imgUV).rgb;
    }

    // ROI 外部半透明暗遮罩 + 科技蓝边框 + 四角高亮 L 型角标
    vec2 rMin = uImgRect.xy + uRoiRect.xy * uImgRect.zw;
    vec2 rMax = uImgRect.xy + uRoiRect.zw * uImgRect.zw;
    vec2 rSize = max(rMax - rMin, vec2(1.0));

    bool inside = (px.x >= rMin.x && px.x <= rMax.x && px.y >= rMin.y && px.y <= rMax.y);
    if (!inside) {
        rgb = mix(rgb, vec3(0.0), 115.0 / 255.0);
    }

    float bw = max(1.0, 1.8 * uDpr);
    float hb = bw * 0.5;
    bool inOuter = (px.x >= rMin.x - hb && px.x <= rMax.x + hb && px.y >= rMin.y - hb && px.y <= rMax.y + hb);
    bool inInner = (px.x > rMin.x + hb && px.x < rMax.x - hb && px.y > rMin.y + hb && px.y < rMax.y - hb);
    if (inOuter && !inInner) {
        rgb = vec3(56.0, 189.0, 248.0) / 255.0;
    }

    float corner = min(14.0 * uDpr, min(rSize.x, rSize.y) * 0.25);
    if (corner >= 4.0 * uDpr) {
        float cw = max(1.5, 3.0 * uDpr);
        float hc = cw * 0.5;
        bool nearL = abs(px.x - rMin.x) <= hc;
        bool nearR = abs(px.x - rMax.x) <= hc;
        bool nearT = abs(px.y - rMin.y) <= hc;
        bool nearB = abs(px.y - rMax.y) <= hc;
        bool segL = (px.x >= rMin.x - hc && px.x <= rMin.x + corner);
        bool segR = (px.x >= rMax.x - corner && px.x <= rMax.x + hc);
        bool segT = (px.y >= rMin.y - hc && px.y <= rMin.y + corner);
        bool segB = (px.y >= rMax.y - corner && px.y <= rMax.y + hc);
        bool onCorner = (nearT && (segL || segR)) || (nearB && (segL || segR)) ||
                        (nearL && (segT || segB)) || (nearR && (segT || segB));
        if (onCorner) {
            rgb = vec3(125.0, 211.0, 252.0) / 255.0;
        }
    }

    gl_FragColor = vec4(rgb, 1.0);
}
"""


class RoiSelectorWidget(QOpenGLWidget):
    """硬件 OpenGL VSync 实时直播原画预览画布（支持鼠标拉框 ROI、锚点标定、纯色吸色）。"""

    roi_changed = Signal(float, float, float, float)  # x, y, w, h (normalized)
    anchor_changed = Signal(float, float)  # roi内归一化 ax, ay
    chroma_picked = Signal(int, int, int)  # B, G, R

    def __init__(self, roi: RoiBox, parent=None) -> None:
        super().__init__(parent)
        self._roi = roi
        self._anchor = (0.5, 0.5)
        self._anchor_enabled = False
        self._anchor_supported = True
        self._pick_chroma_mode = False

        # 当前待渲染/最新帧（二选一：原生 YUV420P 或 BGR）
        self._frame_w = 0
        self._frame_h = 0
        self._frame_fmt = -1  # 0=YUV420P, 1=BGR
        self._yuv_y: np.ndarray | None = None
        self._yuv_u: np.ndarray | None = None
        self._yuv_v: np.ndarray | None = None
        self._yuv_full_range = False
        self._yuv_bt709 = True
        self._bgr_buf: np.ndarray | None = None
        self._tex_dirty = False

        # OpenGL 对象与预缓存 uniform/attribute location
        self._gl_ready = False
        self._prog: QOpenGLShaderProgram | None = None
        self._vbo: QOpenGLBuffer | None = None
        self._tex_y: QOpenGLTexture | None = None
        self._tex_u: QOpenGLTexture | None = None
        self._tex_v: QOpenGLTexture | None = None
        self._tex_bgr: QOpenGLTexture | None = None
        self._tex_key: tuple[int, int, int] = (0, 0, -1)
        self._locs: dict[str, int] = {}
        self._upload_opts = QOpenGLPixelTransferOptions()
        self._upload_opts.setAlignment(1)

        self._img_rect = QRectF()
        self._dragging_roi = False
        self._drag_start = QPointF()
        self._drag_end = QPointF()

        self.setMinimumSize(460, 270)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip("左键拖动可随时手动框选 Live2D 区域")

    # -------------------- 公共控制接口 --------------------

    def set_roi(self, roi: RoiBox) -> None:
        self._roi = roi
        self.update()

    def set_anchor(self, ax: float, ay: float, enabled: bool) -> None:
        self._anchor = (ax, ay)
        self._anchor_enabled = enabled
        self.update()

    def set_anchor_supported(self, supported: bool) -> None:
        """当前抠图模式不使用锚点时（如独显 MatAnyone2），隐藏锚点标记、提示并禁用右键标定。"""
        if self._anchor_supported != supported:
            self._anchor_supported = supported
            self.setToolTip(
                "左键拖动框选 Live2D 区域 · 右键点击人物设锚点" if supported else "左键拖动可随时手动框选 Live2D 区域"
            )
            self.update()

    def set_pick_chroma_mode(self, enabled: bool) -> None:
        self._pick_chroma_mode = enabled
        self.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.CrossCursor)
        self.update()

    def clear_frame(self) -> None:
        self._frame_w = 0
        self._frame_h = 0
        self._frame_fmt = -1
        self._yuv_y = None
        self._yuv_u = None
        self._yuv_v = None
        self._bgr_buf = None
        self._tex_dirty = False
        self.update()

    def update_preview_frame(self, pf: PreviewFrame) -> None:
        """接收独立高帧率原画 PreviewFrame（优先原生 YUV420P 零转换直传 GPU）。"""
        if pf.yuv420p is not None and pf.width > 0 and pf.height > 0:
            yuv = pf.yuv420p if pf.yuv420p.flags["C_CONTIGUOUS"] else np.ascontiguousarray(pf.yuv420p)
            h, w = pf.height, pf.width
            hh, hw = h // 2, w // 2
            y_size = h * w
            uv_size = hh * hw
            flat = yuv.ravel()
            if flat.size >= y_size + 2 * uv_size:
                self._yuv_y = flat[:y_size].reshape(h, w)
                self._yuv_u = flat[y_size : y_size + uv_size].reshape(hh, hw)
                self._yuv_v = flat[y_size + uv_size : y_size + 2 * uv_size].reshape(hh, hw)
                self._yuv_full_range = pf.full_range
                self._yuv_bt709 = pf.bt709
                self._bgr_buf = None
                self._frame_w = w
                self._frame_h = h
                self._frame_fmt = 0
                self._tex_dirty = True
                self.update()
                return
        if pf.bgr is not None:
            self.update_frame(pf.bgr)

    def update_frame(self, bgr: np.ndarray) -> None:
        """兼容本地视频 / 窗口捕获的 BGR uint8 帧直接上传 GPU 渲染。"""
        if bgr is None or bgr.size == 0:
            return
        disp = bgr if bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr)
        h, w = disp.shape[:2]
        self._bgr_buf = disp
        self._yuv_y = None
        self._yuv_u = None
        self._yuv_v = None
        self._frame_w = w
        self._frame_h = h
        self._frame_fmt = 1
        self._tex_dirty = True
        self.update()

    # -------------------- OpenGL 渲染管线 --------------------

    def initializeGL(self) -> None:  # type: ignore[override]
        ctx = self.context()
        if ctx is not None:
            ctx.aboutToBeDestroyed.connect(self._cleanup_gl)

        prog = QOpenGLShaderProgram(self)
        ok_v = prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERT_SRC)
        ok_f = prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, _FRAG_SRC)
        if not (ok_v and ok_f and prog.link()):
            self._gl_ready = False
            return
        self._prog = prog
        self._locs = {
            "aPos": prog.attributeLocation("aPos"),
            "aUV": prog.attributeLocation("aUV"),
            "uTexY": prog.uniformLocation("uTexY"),
            "uTexU": prog.uniformLocation("uTexU"),
            "uTexV": prog.uniformLocation("uTexV"),
            "uTexBGR": prog.uniformLocation("uTexBGR"),
            "uFormat": prog.uniformLocation("uFormat"),
            "uFullRange": prog.uniformLocation("uFullRange"),
            "uBt709": prog.uniformLocation("uBt709"),
            "uWinSize": prog.uniformLocation("uWinSize"),
            "uImgRect": prog.uniformLocation("uImgRect"),
            "uRoiRect": prog.uniformLocation("uRoiRect"),
            "uDpr": prog.uniformLocation("uDpr"),
        }

        verts = np.array(
            [
                -1.0,
                -1.0,
                0.0,
                1.0,
                1.0,
                -1.0,
                1.0,
                1.0,
                -1.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
            ],
            dtype=np.float32,
        )
        vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        vbo.create()
        vbo.bind()
        vbo.allocate(verts.tobytes(), verts.nbytes)
        vbo.release()
        self._vbo = vbo
        self._gl_ready = True

    def _release_textures(self) -> None:
        for attr in ("_tex_y", "_tex_u", "_tex_v", "_tex_bgr"):
            tex: QOpenGLTexture | None = getattr(self, attr, None)
            if tex is not None:
                if tex.isCreated():
                    tex.destroy()
                setattr(self, attr, None)
        self._tex_key = (0, 0, -1)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._cleanup_gl()
        super().closeEvent(event)

    def _cleanup_gl(self) -> None:
        try:
            self.makeCurrent()
            self._release_textures()
            if self._vbo is not None:
                self._vbo.destroy()
                self._vbo = None
            self._prog = None
            self._gl_ready = False
            self.doneCurrent()
        except Exception:
            pass

    @staticmethod
    def _create_r8_tex(w: int, h: int) -> QOpenGLTexture:
        tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        tex.setFormat(QOpenGLTexture.TextureFormat.R8_UNorm)
        tex.setSize(w, h)
        tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
        tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        tex.allocateStorage(QOpenGLTexture.PixelFormat.Red, QOpenGLTexture.PixelType.UInt8)
        return tex

    @staticmethod
    def _create_bgr_tex(w: int, h: int) -> QOpenGLTexture:
        tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
        tex.setFormat(QOpenGLTexture.TextureFormat.RGB8_UNorm)
        tex.setSize(w, h)
        tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
        tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        tex.allocateStorage(QOpenGLTexture.PixelFormat.BGR, QOpenGLTexture.PixelType.UInt8)
        return tex

    def _ensure_textures(self) -> bool:
        key = (self._frame_w, self._frame_h, self._frame_fmt)
        if key == self._tex_key:
            return True
        self._release_textures()
        w, h, fmt = key
        if w <= 0 or h <= 0 or fmt not in (0, 1):
            return False
        if fmt == 0:
            self._tex_y = self._create_r8_tex(w, h)
            self._tex_u = self._create_r8_tex(w // 2, h // 2)
            self._tex_v = self._create_r8_tex(w // 2, h // 2)
        else:
            self._tex_bgr = self._create_bgr_tex(w, h)
        self._tex_key = key
        return True

    def _compute_image_rect(self) -> QRectF:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return QRectF(self.rect())
        ww, wh = float(self.width()), float(self.height())
        scale = min(ww / float(self._frame_w), wh / float(self._frame_h))
        dw, dh = self._frame_w * scale, self._frame_h * scale
        return QRectF((ww - dw) / 2.0, (wh - dh) / 2.0, dw, dh)

    def _current_roi_norm(self) -> tuple[float, float, float, float]:
        if self._dragging_roi:
            x1, y1 = self._pos_to_norm(self._drag_start)
            x2, y2 = self._pos_to_norm(self._drag_end)
            return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        return self._roi.x, self._roi.y, self._roi.x + self._roi.w, self._roi.y + self._roi.h

    def paintGL(self) -> None:  # type: ignore[override]
        ctx = self.context()
        if ctx is None:
            return
        f = ctx.functions()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        ww_px = max(1, int(round(self.width() * dpr)))
        wh_px = max(1, int(round(self.height() * dpr)))
        f.glViewport(0, 0, ww_px, wh_px)
        f.glClearColor(10.0 / 255.0, 14.0 / 255.0, 21.0 / 255.0, 1.0)
        f.glClear(0x00004000)  # GL_COLOR_BUFFER_BIT

        has_frame = self._gl_ready and self._frame_fmt in (0, 1) and self._frame_w > 0 and self._frame_h > 0
        if has_frame and self._prog is not None and self._vbo is not None and self._ensure_textures():
            self._img_rect = self._compute_image_rect()

            if self._tex_dirty:
                if (
                    self._frame_fmt == 0
                    and self._yuv_y is not None
                    and self._yuv_u is not None
                    and self._yuv_v is not None
                ):
                    assert self._tex_y is not None and self._tex_u is not None and self._tex_v is not None
                    self._tex_y.setData(
                        QOpenGLTexture.PixelFormat.Red,
                        QOpenGLTexture.PixelType.UInt8,
                        shiboken6.VoidPtr(self._yuv_y.ctypes.data),
                        self._upload_opts,
                    )
                    self._tex_u.setData(
                        QOpenGLTexture.PixelFormat.Red,
                        QOpenGLTexture.PixelType.UInt8,
                        shiboken6.VoidPtr(self._yuv_u.ctypes.data),
                        self._upload_opts,
                    )
                    self._tex_v.setData(
                        QOpenGLTexture.PixelFormat.Red,
                        QOpenGLTexture.PixelType.UInt8,
                        shiboken6.VoidPtr(self._yuv_v.ctypes.data),
                        self._upload_opts,
                    )
                elif self._frame_fmt == 1 and self._bgr_buf is not None and self._tex_bgr is not None:
                    self._tex_bgr.setData(
                        QOpenGLTexture.PixelFormat.BGR,
                        QOpenGLTexture.PixelType.UInt8,
                        shiboken6.VoidPtr(self._bgr_buf.ctypes.data),
                        self._upload_opts,
                    )
                self._tex_dirty = False

            rx1, ry1, rx2, ry2 = self._current_roi_norm()
            locs = self._locs
            self._prog.bind()
            self._vbo.bind()
            if self._frame_fmt == 0:
                assert self._tex_y is not None and self._tex_u is not None and self._tex_v is not None
                self._tex_y.bind(0)
                self._tex_u.bind(1)
                self._tex_v.bind(2)
                self._prog.setUniformValue(locs["uTexY"], 0)
                self._prog.setUniformValue(locs["uTexU"], 1)
                self._prog.setUniformValue(locs["uTexV"], 2)
                self._prog.setUniformValue(locs["uFullRange"], 1 if self._yuv_full_range else 0)
                self._prog.setUniformValue(locs["uBt709"], 1 if self._yuv_bt709 else 0)
            else:
                assert self._tex_bgr is not None
                self._tex_bgr.bind(3)
                self._prog.setUniformValue(locs["uTexBGR"], 3)

            self._prog.setUniformValue(locs["uFormat"], self._frame_fmt)
            self._prog.setUniformValue(locs["uWinSize"], QVector2D(float(ww_px), float(wh_px)))
            self._prog.setUniformValue(
                locs["uImgRect"],
                QVector4D(
                    float(self._img_rect.left() * dpr),
                    float(self._img_rect.top() * dpr),
                    float(self._img_rect.width() * dpr),
                    float(self._img_rect.height() * dpr),
                ),
            )
            self._prog.setUniformValue(locs["uRoiRect"], QVector4D(rx1, ry1, rx2, ry2))
            self._prog.setUniformValue(locs["uDpr"], float(dpr))

            pos_loc = locs["aPos"]
            uv_loc = locs["aUV"]
            self._prog.enableAttributeArray(pos_loc)
            self._prog.enableAttributeArray(uv_loc)
            self._prog.setAttributeBuffer(pos_loc, 0x1406, 0, 2, 16)  # GL_FLOAT
            self._prog.setAttributeBuffer(uv_loc, 0x1406, 8, 2, 16)
            f.glDrawArrays(0x0005, 0, 4)  # GL_TRIANGLE_STRIP
            self._prog.disableAttributeArray(pos_loc)
            self._prog.disableAttributeArray(uv_loc)

            if self._frame_fmt == 0:
                self._tex_v.release()
                self._tex_u.release()
                self._tex_y.release()
            else:
                self._tex_bgr.release()
            self._vbo.release()
            self._prog.release()

            # 常规播放帧（无锚点且非吸色模式）直接跳过 QPainter，保持单帧 GPU 渲染 <0.8ms！
            need_overlay_paint = self._pick_chroma_mode or (self._anchor_supported and self._anchor_enabled)
            if not need_overlay_paint:
                return

        # 仅在待机占位、锚点标记或吸色提示时调用轻量 QPainter 绘制文字/矢量
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not has_frame:
            box = QRectF(24, 24, max(40, self.width() - 48), max(40, self.height() - 48))
            dash_pen = QPen(QColor(42, 56, 78), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(dash_pen)
            painter.drawRoundedRect(box, 12, 12)
            painter.setPen(QColor(203, 213, 225))
            tip_line = (
                "左键拖动框选 Live2D 区域 · 右键点击人物设锚点"
                if self._anchor_supported
                else "已开启自动追踪主播 · 也可随时左键拖动手动框选"
            )
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                f"等待接入视频画面\n\n在顶部输入 B 站房间号 / 主播名，或切换窗口捕获、本地视频\n{tip_line}",
            )
            painter.end()
            return

        if self._anchor_supported and self._anchor_enabled:
            rx1, ry1, rx2, ry2 = self._current_roi_norm()
            roi_rect = QRectF(
                self._img_rect.left() + rx1 * self._img_rect.width(),
                self._img_rect.top() + ry1 * self._img_rect.height(),
                (rx2 - rx1) * self._img_rect.width(),
                (ry2 - ry1) * self._img_rect.height(),
            )
            if roi_rect.width() > 10 and roi_rect.height() > 10:
                ax = roi_rect.left() + self._anchor[0] * roi_rect.width()
                ay = roi_rect.top() + self._anchor[1] * roi_rect.height()
                painter.setPen(QPen(QColor(244, 63, 94), 2.2))
                painter.setBrush(QColor(244, 63, 94, 180))
                painter.drawEllipse(QPointF(ax, ay), 6.0, 6.0)
                painter.drawText(QPointF(ax + 9, ay + 4), "锚点")

        if self._pick_chroma_mode:
            bar_w = min(float(self.width() - 24), 260.0)
            bar = QRectF((self.width() - bar_w) * 0.5, 10, bar_w, 24)
            painter.setPen(QPen(QColor(56, 189, 248, 180), 1.0))
            painter.setBrush(QColor(11, 15, 23, 200))
            painter.drawRoundedRect(bar, 12, 12)
            painter.setPen(QColor(224, 242, 254))
            painter.drawText(bar, Qt.AlignmentFlag.AlignCenter, "吸色模式：请在背景处单击取色")
        painter.end()

    # -------------------- 坐标映射与鼠标交互 --------------------

    def _pos_to_norm(self, pos: QPointF) -> tuple[float, float]:
        r = self._img_rect
        if r.width() <= 1 or r.height() <= 1:
            return 0.5, 0.5
        nx = (pos.x() - r.left()) / r.width()
        ny = (pos.y() - r.top()) / r.height()
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def _sample_pixel_bgr(self, nx: float, ny: float) -> tuple[int, int, int] | None:
        if self._frame_w <= 0 or self._frame_h <= 0:
            return None
        px = max(0, min(self._frame_w - 1, int(nx * self._frame_w)))
        py = max(0, min(self._frame_h - 1, int(ny * self._frame_h)))
        if self._frame_fmt == 1 and self._bgr_buf is not None:
            b, g, r = (int(v) for v in self._bgr_buf[py, px])
            return b, g, r
        if self._frame_fmt == 0 and self._yuv_y is not None and self._yuv_u is not None and self._yuv_v is not None:
            y = float(self._yuv_y[py, px]) / 255.0
            u = float(self._yuv_u[py // 2, px // 2]) / 255.0
            v = float(self._yuv_v[py // 2, px // 2]) / 255.0
            if not self._yuv_full_range:
                y = (y - 16.0 / 255.0) * (255.0 / 219.0)
                u = (u - 128.0 / 255.0) * (255.0 / 224.0)
                v = (v - 128.0 / 255.0) * (255.0 / 224.0)
            else:
                u -= 128.0 / 255.0
                v -= 128.0 / 255.0
            if self._yuv_bt709:
                r = y + 1.574800 * v
                g = y - 0.187324 * u - 0.468124 * v
                b = y + 1.855600 * u
            else:
                r = y + 1.402000 * v
                g = y - 0.344136 * u - 0.714136 * v
                b = y + 1.772000 * u
            return (
                int(round(max(0.0, min(1.0, b)) * 255.0)),
                int(round(max(0.0, min(1.0, g)) * 255.0)),
                int(round(max(0.0, min(1.0, r)) * 255.0)),
            )
        return None

    def mousePressEvent(self, event) -> None:  # type: ignore[override]
        pos = event.position()
        if not self._img_rect.contains(pos):
            return

        if self._pick_chroma_mode and event.button() == Qt.MouseButton.LeftButton:
            nx, ny = self._pos_to_norm(pos)
            sampled = self._sample_pixel_bgr(nx, ny)
            if sampled is not None:
                self.chroma_picked.emit(*sampled)
            self.set_pick_chroma_mode(False)
            return

        if event.button() == Qt.MouseButton.RightButton:
            if not self._anchor_supported:
                return
            nx, ny = self._pos_to_norm(pos)
            ax = (nx - self._roi.x) / max(1e-4, self._roi.w)
            ay = (ny - self._roi.y) / max(1e-4, self._roi.h)
            ax = max(0.02, min(0.98, ax))
            ay = max(0.02, min(0.98, ay))
            self._anchor = (ax, ay)
            self._anchor_enabled = True
            self.anchor_changed.emit(ax, ay)
            self.update()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging_roi = True
            self._drag_start = pos
            self._drag_end = pos
            self.update()

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging_roi:
            self._drag_end = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if self._dragging_roi and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_roi = False
            x1, y1 = self._pos_to_norm(self._drag_start)
            x2, y2 = self._pos_to_norm(event.position())
            lx, rx = min(x1, x2), max(x1, x2)
            ty, by = min(y1, y2), max(y1, y2)
            if (rx - lx) >= 0.04 and (by - ty) >= 0.04:
                self._roi = RoiBox(lx, ty, rx - lx, by - ty)
                self.roi_changed.emit(lx, ty, rx - lx, by - ty)
            self.update()
