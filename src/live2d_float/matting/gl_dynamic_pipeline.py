"""Arc 130V / OpenGL 4.3 零拷贝 640p 动态背景抗闪烁精修管线（双向光流+5点颜色对齐中值 + 跨帧滞回锁 + 3通道RGB色彩引导 + GPU去渗色）。"""

from __future__ import annotations

import threading

import cv2
import numpy as np

try:
    import moderngl
except Exception:  # pragma: no cover
    moderngl = None  # type: ignore[assignment]


_CS_DYN_TEMPORAL = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur_frame;
layout(binding = 1) uniform sampler2D u_cur_alpha;
layout(binding = 2) uniform sampler2D u_prev_frame;
layout(binding = 3) uniform sampler2D u_prev_alpha;
layout(binding = 4) uniform sampler2D u_next_frame;
layout(binding = 5) uniform sampler2D u_next_alpha;
layout(binding = 6) uniform sampler2D u_flow_p;      // cur -> prev (in flow grid px)
layout(binding = 7) uniform sampler2D u_flow_n;      // cur -> next (in flow grid px)
layout(binding = 8) uniform sampler2D u_prev_out_a;  // previous stabilized output alpha
layout(binding = 9) uniform sampler2D u_env_mask;    // anchor-connected bridge-protected envelope

layout(r16f, binding = 0) writeonly uniform image2D u_out_fused_a;

uniform ivec2 u_size;
uniform vec2 u_flow_scale;
uniform int u_has_prev;
uniform int u_has_next;
uniform int u_has_prev_out;
uniform float u_strength;   // settings.temporal_smooth (default ~0.55)

// Sample neighbor frame & alpha at optical-flow-warped uv with 5-tap color-aware refinement
void sample_aligned(
    sampler2D frame_tex,
    sampler2D alpha_tex,
    vec2 base_uv,
    vec2 inv_sz,
    vec3 cur_bgr,
    out float best_a,
    out float best_err
) {
    vec2 uv0 = clamp(base_uv, vec2(0.001), vec2(0.999));
    vec3 b0 = texture(frame_tex, uv0).rgb;
    vec3 d0 = abs(cur_bgr - b0) * 255.0;
    best_err = (d0.r + d0.g + d0.b) * 0.333333;
    best_a = texture(alpha_tex, uv0).r;

    if (best_err > 4.0) {
        const vec2 offs[4] = vec2[4](
            vec2(1.5, 0.0), vec2(-1.5, 0.0), vec2(0.0, 1.5), vec2(0.0, -1.5)
        );
        for (int k = 0; k < 4; ++k) {
            vec2 nuv = clamp(uv0 + offs[k] * inv_sz, vec2(0.001), vec2(0.999));
            vec3 nb = texture(frame_tex, nuv).rgb;
            vec3 dn = abs(cur_bgr - nb) * 255.0;
            float err = (dn.r + dn.g + dn.b) * 0.333333;
            if (err < best_err) {
                best_err = err;
                best_a = texture(alpha_tex, nuv).r;
            }
        }
    }
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 inv_sz = 1.0 / vec2(u_size);
    vec2 uv = (vec2(p) + 0.5) * inv_sz;
    vec3 cur_bgr = texture(u_cur_frame, uv).rgb;
    float a_c = texture(u_cur_alpha, uv).r;

    float fused_a = a_c;
    float wp_a = a_c, wp_err = 999.0;
    float wn_a = a_c, wn_err = 999.0;
    vec2 prev_uv = uv;

    if (u_has_prev != 0) {
        vec2 fp = texture(u_flow_p, uv).rg;
        prev_uv = uv + fp * u_flow_scale;
        sample_aligned(u_prev_frame, u_prev_alpha, prev_uv, inv_sz, cur_bgr, wp_a, wp_err);
    }
    if (u_has_next != 0) {
        vec2 fn = texture(u_flow_n, uv).rg;
        vec2 next_uv = uv + fn * u_flow_scale;
        sample_aligned(u_next_frame, u_next_alpha, next_uv, inv_sz, cur_bgr, wn_a, wn_err);
    }

    if (u_strength > 0.02) {
        if (u_has_prev != 0 && u_has_next != 0) {
            // Color-consistency weights for prev & next frames
            float w_p = exp(-max(0.0, wp_err - 2.0) * 0.14) * u_strength;
            float w_n = exp(-max(0.0, wn_err - 2.0) * 0.14) * u_strength;
            float w_avg = (a_c + wp_a * w_p + wn_a * w_n) / (1.0 + w_p + w_n);

            // 3-frame flow-aligned median: kills single-frame weapon/petal flash-in & ear/ornament drop-outs!
            float lo = min(a_c, min(wp_a, wn_a));
            float hi = max(a_c, max(wp_a, wn_a));
            float med_a = a_c + wp_a + wn_a - lo - hi;

            // Trust median strongly when both neighbors match current pixel color (consistent object surface)
            float both_conf = clamp(1.0 - (max(wp_err, wn_err) - 3.0) / 14.0, 0.0, 1.0);
            fused_a = mix(w_avg, med_a, 0.72 * both_conf);
        } else if (u_has_prev != 0) {
            float w_p = exp(-max(0.0, wp_err - 2.0) * 0.14) * u_strength * 0.75;
            fused_a = mix(a_c, wp_a, w_p);
        }

        // Temporal Hysteresis Feedback Lock with previous stabilized output alpha:
        // suppresses 0.25-0.75 probability oscillation on dense hair ornaments/lace without dragging faint BG haze!
        if (u_has_prev_out != 0 && u_has_prev != 0) {
            float prev_out_a = a_c;
            float po_err = 999.0;
            sample_aligned(u_prev_frame, u_prev_out_a, prev_uv, inv_sz, cur_bgr, prev_out_a, po_err);

            float da = abs(fused_a - prev_out_a);
            // Do not let hysteresis drag fading background haze back up when current frame is clearing
            bool is_clearing = (a_c < 0.12 && fused_a < 0.22);
            float w_hyst = clamp(u_strength * 1.10, 0.0, 0.78) * clamp(1.0 - (po_err - 2.5) / 11.0, 0.0, 1.0);
            if (is_clearing) {
                fused_a = mix(fused_a, prev_out_a, w_hyst * 0.25);
            } else if (po_err < 5.5 && da < 0.07) {
                fused_a = prev_out_a;
            } else if (po_err < 7.0 && da < 0.20) {
                fused_a = mix(fused_a, prev_out_a, min(0.86, w_hyst + 0.14));
            } else {
                fused_a = mix(fused_a, prev_out_a, w_hyst * 0.65);
            }
        }
    }

    // Apply anchor-connected bridge-protected envelope (keeps floating hairpins/bubbles, cuts distant UI/props)
    float env = texture(u_env_mask, uv).r;
    fused_a *= env;

    imageStore(u_out_fused_a, p, vec4(clamp(fused_a, 0.0, 1.0), 0.0, 0.0, 0.0));
}
"""


_CS_DYN_COLOR_GUIDE = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur;
layout(binding = 1) uniform sampler2D u_fused_a;

layout(r16f, binding = 0) writeonly uniform image2D u_out_guided_a;

uniform ivec2 u_size;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 inv_sz = 1.0 / vec2(u_size);
    vec2 uv = (vec2(p) + 0.5) * inv_sz;
    float a0 = texture(u_fused_a, uv).r;

    float a_min = a0;
    float a_max = a0;
    for (int dy = -2; dy <= 2; dy += 2) {
        for (int dx = -2; dx <= 2; dx += 2) {
            float v = texture(u_fused_a, uv + vec2(dx, dy) * inv_sz).r;
            a_min = min(a_min, v);
            a_max = max(a_max, v);
        }
    }
    if (a_min > 0.96 || a_max < 0.04) {
        imageStore(u_out_guided_a, p, vec4(a0, 0.0, 0.0, 0.0));
        return;
    }

    // 5x5 3-channel RGB Color Guided Filter: snaps ISNet soft mask cleanly to 640p hair/ornament edges
    vec3 mean_I = vec3(0.0);
    float mean_p = 0.0;
    vec3 mean_Ip = vec3(0.0);
    vec3 mean_II_diag = vec3(0.0);
    vec3 mean_II_off = vec3(0.0);

    const float invN = 1.0 / 25.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            vec2 nuv = uv + vec2(dx, dy) * inv_sz;
            vec3 I = texture(u_cur, nuv).rgb;
            float pv = texture(u_fused_a, nuv).r;
            mean_I += I;
            mean_p += pv;
            mean_Ip += I * pv;
            mean_II_diag += I * I;
            mean_II_off += vec3(I.r * I.g, I.r * I.b, I.g * I.b);
        }
    }
    mean_I *= invN;
    mean_p *= invN;
    mean_Ip *= invN;
    mean_II_diag *= invN;
    mean_II_off *= invN;

    const float eps = 0.0008;
    float rr = max(mean_II_diag.r - mean_I.r * mean_I.r, 0.0) + eps;
    float gg = max(mean_II_diag.g - mean_I.g * mean_I.g, 0.0) + eps;
    float bb = max(mean_II_diag.b - mean_I.b * mean_I.b, 0.0) + eps;
    float rg = mean_II_off.x - mean_I.r * mean_I.g;
    float rb = mean_II_off.y - mean_I.r * mean_I.b;
    float gb = mean_II_off.z - mean_I.g * mean_I.b;

    float c00 = gg * bb - gb * gb;
    float c01 = rb * gb - rg * bb;
    float c02 = rg * gb - rb * gg;
    float c11 = rr * bb - rb * rb;
    float c12 = rg * rb - rr * gb;
    float c22 = rr * gg - rg * rg;
    float det = rr * c00 + rg * c01 + rb * c02;

    vec3 cov_Ip = mean_Ip - mean_I * mean_p;
    vec3 I0 = texture(u_cur, uv).rgb;
    float q = a0;
    if (det > 1e-10) {
        float inv_det = 1.0 / det;
        vec3 ak = vec3(
            (c00 * cov_Ip.r + c01 * cov_Ip.g + c02 * cov_Ip.b) * inv_det,
            (c01 * cov_Ip.r + c11 * cov_Ip.g + c12 * cov_Ip.b) * inv_det,
            (c02 * cov_Ip.r + c12 * cov_Ip.g + c22 * cov_Ip.b) * inv_det
        );
        float bk = mean_p - dot(ak, mean_I);
        q = clamp(dot(ak, I0) + bk, 0.0, 1.0);
    }

    float out_a = mix(a0, q, 0.55);
    imageStore(u_out_guided_a, p, vec4(out_a, 0.0, 0.0, 0.0));
}
"""


_CS_DYN_DESPILL_OUT = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur;
layout(binding = 1) uniform sampler2D u_guided_a;

layout(r16f, binding = 0) writeonly uniform image2D u_out_stable_a;
layout(rgba8, binding = 1) writeonly uniform image2D u_out_bgra;

uniform ivec2 u_size;
uniform float u_alpha_low;
uniform float u_alpha_high;
uniform float u_despill;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 inv_sz = 1.0 / vec2(u_size);
    vec2 uv = (vec2(p) + 0.5) * inv_sz;
    vec3 cur_bgr = texture(u_cur, uv).rgb;
    float raw_a = texture(u_guided_a, uv).r;

    // Store stabilized pre-clip alpha for next frame's hysteresis feedback
    imageStore(u_out_stable_a, p, vec4(raw_a, 0.0, 0.0, 0.0));

    float out_a = clamp((raw_a - u_alpha_low) / max(u_alpha_high - u_alpha_low, 0.05), 0.0, 1.0);
    out_a = out_a * out_a * (3.0 - 2.0 * out_a);
    if (out_a < 0.02) out_a = 0.0;
    if (out_a > 0.985) out_a = 1.0;

    // Local foreground-weighted color decontamination on edge pixels
    vec3 clean_bgr = cur_bgr;
    if (u_despill > 0.01 && out_a > 0.02 && out_a < 0.94) {
        vec3 fg_acc = vec3(0.0);
        float w_acc = 0.0;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                vec2 nuv = uv + vec2(dx * 1.5, dy * 1.5) * inv_sz;
                float na = texture(u_guided_a, nuv).r;
                if (na > 0.78) {
                    float w = na * na;
                    fg_acc += texture(u_cur, nuv).rgb * w;
                    w_acc += w;
                }
            }
        }
        if (w_acc > 0.25) {
            vec3 fg_est = fg_acc / w_acc;
            float mix_w = clamp(u_despill * (1.0 - out_a) * 0.85, 0.0, 0.78);
            clean_bgr = mix(cur_bgr, fg_est, mix_w);
        }
    }

    vec4 out_bgra = vec4(clean_bgr * out_a, out_a);
    imageStore(u_out_bgra, p, out_bgra);
}
"""


class GLDynamicMattingPipeline:
    """OpenGL 4.3 零拷贝 640p 动态盲抠抗闪烁精修管线（双向光流对齐 + 3通道色彩引导 + 滞回防闪锁）。"""

    def __init__(self) -> None:
        self._ctx = None
        self._cs_temp = None
        self._cs_guide = None
        self._cs_out = None
        self._thread_id: int | None = None
        self._w = 0
        self._h = 0

        self._tex_cur_f = None
        self._tex_cur_a = None
        self._tex_prev_f = None
        self._tex_prev_a = None
        self._tex_next_f = None
        self._tex_next_a = None
        self._tex_fused_a = None
        self._tex_guided_a = None
        self._tex_stable_a = []
        self._tex_out_bgra = None

        self._env_w = 256
        self._env_h = 256
        self._tex_env = None

        self._flow_w = 160
        self._flow_h = 160
        self._tex_flow_p = None
        self._tex_flow_n = None

        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._rgba_cur: np.ndarray | None = None
        self._rgba_prev: np.ndarray | None = None
        self._rgba_next: np.ndarray | None = None
        self._out_bgra_buf: np.ndarray | None = None
        self._ping = 0
        self._has_prev_out = False
        self._disabled = False

    @property
    def is_disabled(self) -> bool:
        return self._disabled or moderngl is None

    def reset_temporal(self) -> None:
        self._has_prev_out = False

    def _release_textures(self) -> None:
        for t in (
            self._tex_cur_f,
            self._tex_cur_a,
            self._tex_prev_f,
            self._tex_prev_a,
            self._tex_next_f,
            self._tex_next_a,
            self._tex_fused_a,
            self._tex_guided_a,
            *self._tex_stable_a,
            self._tex_out_bgra,
            self._tex_env,
            self._tex_flow_p,
            self._tex_flow_n,
        ):
            if t is not None:
                try:
                    t.release()
                except Exception:
                    pass
        self._tex_cur_f = None
        self._tex_cur_a = None
        self._tex_prev_f = None
        self._tex_prev_a = None
        self._tex_next_f = None
        self._tex_next_a = None
        self._tex_fused_a = None
        self._tex_guided_a = None
        self._tex_stable_a = []
        self._tex_out_bgra = None
        self._tex_env = None
        self._tex_flow_p = None
        self._tex_flow_n = None
        self._w = 0
        self._h = 0
        self._has_prev_out = False

    def release(self) -> None:
        self._release_textures()
        if self._ctx is not None:
            try:
                self._ctx.release()
            except Exception:
                pass
        self._ctx = None
        self._cs_temp = None
        self._cs_guide = None
        self._cs_out = None
        self._thread_id = None

    def _ensure_context_and_size(self, width: int, height: int) -> bool:
        if self.is_disabled:
            return False
        tid = threading.get_ident()
        if self._ctx is not None and self._thread_id != tid:
            self.release()

        if self._ctx is None:
            try:
                self._ctx = moderngl.create_standalone_context(require=430)
                self._cs_temp = self._ctx.compute_shader(_CS_DYN_TEMPORAL)
                self._cs_guide = self._ctx.compute_shader(_CS_DYN_COLOR_GUIDE)
                self._cs_out = self._ctx.compute_shader(_CS_DYN_DESPILL_OUT)
                self._thread_id = tid
            except Exception:
                self._disabled = True
                return False

        if self._w == width and self._h == height:
            return True

        self._release_textures()
        ctx = self._ctx
        self._w = width
        self._h = height

        self._tex_cur_f = ctx.texture((width, height), 4, dtype="f1")
        self._tex_prev_f = ctx.texture((width, height), 4, dtype="f1")
        self._tex_next_f = ctx.texture((width, height), 4, dtype="f1")

        self._tex_cur_a = ctx.texture((width, height), 1, dtype="f4")
        self._tex_prev_a = ctx.texture((width, height), 1, dtype="f4")
        self._tex_next_a = ctx.texture((width, height), 1, dtype="f4")

        self._tex_fused_a = ctx.texture((width, height), 1, dtype="f2")
        self._tex_guided_a = ctx.texture((width, height), 1, dtype="f2")
        self._tex_stable_a = [
            ctx.texture((width, height), 1, dtype="f2"),
            ctx.texture((width, height), 1, dtype="f2"),
        ]
        self._tex_out_bgra = ctx.texture((width, height), 4, dtype="f1")
        self._tex_env = ctx.texture((self._env_w, self._env_h), 1, dtype="f1")

        self._flow_w = max(64, width // 4)
        self._flow_h = max(64, height // 4)
        self._tex_flow_p = ctx.texture((self._flow_w, self._flow_h), 2, dtype="f4")
        self._tex_flow_n = ctx.texture((self._flow_w, self._flow_h), 2, dtype="f4")

        for t in (
            self._tex_cur_f,
            self._tex_prev_f,
            self._tex_next_f,
            self._tex_cur_a,
            self._tex_prev_a,
            self._tex_next_a,
            self._tex_fused_a,
            self._tex_guided_a,
            *self._tex_stable_a,
            self._tex_out_bgra,
            self._tex_env,
            self._tex_flow_p,
            self._tex_flow_n,
        ):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False

        self._rgba_cur = np.empty((height, width, 4), dtype=np.uint8)
        self._rgba_prev = np.empty((height, width, 4), dtype=np.uint8)
        self._rgba_next = np.empty((height, width, 4), dtype=np.uint8)
        self._rgba_cur[:, :, 3] = 255
        self._rgba_prev[:, :, 3] = 255
        self._rgba_next[:, :, 3] = 255
        self._out_bgra_buf = np.empty((height, width, 4), dtype=np.uint8)
        self._ping = 0
        self._has_prev_out = False
        return True

    def _build_bridge_envelope(
        self,
        cur_alpha: np.ndarray,
        anchor_xy: tuple[float, float] | None,
        enable_hysteresis: bool,
    ) -> np.ndarray:
        """构建带细发饰/悬浮挂坠桥接保护的锚点连通包络（256px）：
        相比旧版 1/2 尺寸 MORPH_OPEN，绝不剁掉 1~2px 细簪子、悬浮圆球/气泡发饰与耳饰，
        同时干净剔除远处游离的游戏 UI / 武器 / 弹幕误判块！
        """
        s_small = cv2.resize(cur_alpha, (self._env_w, self._env_h), interpolation=cv2.INTER_AREA)
        if anchor_xy is None and not enable_hysteresis:
            return np.full((self._env_h, self._env_w), 255, dtype=np.uint8)

        fg_bin = (s_small > 0.20).astype(np.uint8)
        # 适度桥接（7x7 椭圆）让紧贴头部/发际的悬浮气泡发饰、细簪子与主体连成一体
        bridged = cv2.dilate(fg_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)
        if n_lbl <= 1:
            return np.full((self._env_h, self._env_w), 255, dtype=np.uint8)

        chosen = 0
        if anchor_xy is not None:
            ax = int(np.clip(anchor_xy[0] * self._env_w, 0, self._env_w - 1))
            ay = int(np.clip(anchor_xy[1] * self._env_h, 0, self._env_h - 1))
            chosen = int(labels[ay, ax])
            if chosen == 0:
                best_lbl, best_sc = 0, -1.0
                for lbl in range(1, n_lbl):
                    area = float(stats[lbl, cv2.CC_STAT_AREA])
                    if area < 40:
                        continue
                    cx = stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH] * 0.5
                    cy = stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] * 0.5
                    dist = ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5 + 12.0
                    sc = area / dist
                    if sc > best_sc:
                        best_sc = sc
                        best_lbl = lbl
                chosen = best_lbl
        else:
            # 选最大连通主体
            areas = stats[1:, cv2.CC_STAT_AREA]
            chosen = int(np.argmax(areas)) + 1

        if chosen <= 0:
            return np.full((self._env_h, self._env_w), 255, dtype=np.uint8)

        main_mask = ((labels == chosen) & (fg_bin > 0)).astype(np.uint8)
        env = cv2.dilate(main_mask * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        env = cv2.GaussianBlur(env, (5, 5), 1.2)
        return env

    def process_frame(
        self,
        cur_bgr: np.ndarray,
        cur_alpha: np.ndarray,
        prev_bgr: np.ndarray | None,
        prev_alpha: np.ndarray | None,
        next_bgr: np.ndarray | None,
        next_alpha: np.ndarray | None,
        anchor_xy: tuple[float, float] | None,
        enable_hysteresis: bool,
        temporal_smooth: float,
        alpha_low: float,
        alpha_high: float,
        despill_strength: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        h, w = cur_bgr.shape[:2]
        if not self._ensure_context_and_size(w, h) or self._ctx is None:
            return None

        has_prev = (
            prev_bgr is not None
            and prev_alpha is not None
            and prev_bgr.shape == (h, w, 3)
            and prev_alpha.shape == (h, w)
        )
        has_next = (
            next_bgr is not None
            and next_alpha is not None
            and next_bgr.shape == (h, w, 3)
            and next_alpha.shape == (h, w)
        )

        # 1. Compute 1/4-res ultra-fast DIS optical flow (cur -> prev, cur -> next)
        cur_g = cv2.resize(
            cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY), (self._flow_w, self._flow_h), interpolation=cv2.INTER_AREA
        )
        if has_prev:
            assert prev_bgr is not None
            prev_g = cv2.resize(
                cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY), (self._flow_w, self._flow_h), interpolation=cv2.INTER_AREA
            )
            flow_p = self._dis.calc(cur_g, prev_g, None).astype(np.float32, copy=False)
        else:
            flow_p = np.zeros((self._flow_h, self._flow_w, 2), dtype=np.float32)

        if has_next:
            assert next_bgr is not None
            next_g = cv2.resize(
                cv2.cvtColor(next_bgr, cv2.COLOR_BGR2GRAY), (self._flow_w, self._flow_h), interpolation=cv2.INTER_AREA
            )
            flow_n = self._dis.calc(cur_g, next_g, None).astype(np.float32, copy=False)
        else:
            flow_n = np.zeros((self._flow_h, self._flow_w, 2), dtype=np.float32)

        # 2. Upload textures
        assert self._rgba_cur is not None and self._rgba_prev is not None and self._rgba_next is not None
        cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2BGRA, dst=self._rgba_cur)
        self._tex_cur_f.write(self._rgba_cur)
        self._tex_cur_a.write(np.ascontiguousarray(cur_alpha, dtype=np.float32))

        if has_prev:
            assert prev_bgr is not None and prev_alpha is not None
            cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2BGRA, dst=self._rgba_prev)
            self._tex_prev_f.write(self._rgba_prev)
            self._tex_prev_a.write(np.ascontiguousarray(prev_alpha, dtype=np.float32))
        self._tex_flow_p.write(flow_p)

        if has_next:
            assert next_bgr is not None and next_alpha is not None
            cv2.cvtColor(next_bgr, cv2.COLOR_BGR2BGRA, dst=self._rgba_next)
            self._tex_next_f.write(self._rgba_next)
            self._tex_next_a.write(np.ascontiguousarray(next_alpha, dtype=np.float32))
        self._tex_flow_n.write(flow_n)

        env_u8 = self._build_bridge_envelope(cur_alpha, anchor_xy, enable_hysteresis)
        self._tex_env.write(env_u8)

        gx = (w + 15) // 16
        gy = (h + 15) // 16
        cur_idx = self._ping
        prev_idx = 1 - self._ping

        # Pass 1: Bidirectional Flow-Aligned Median + Color-Aware Hysteresis Lock + Envelope
        self._tex_cur_f.use(0)
        self._tex_cur_a.use(1)
        self._tex_prev_f.use(2)
        self._tex_prev_a.use(3)
        self._tex_next_f.use(4)
        self._tex_next_a.use(5)
        self._tex_flow_p.use(6)
        self._tex_flow_n.use(7)
        self._tex_stable_a[prev_idx].use(8)
        self._tex_env.use(9)
        self._tex_fused_a.bind_to_image(0, read=False, write=True)

        self._cs_temp["u_size"].value = (w, h)
        self._cs_temp["u_flow_scale"].value = (1.0 / float(self._flow_w), 1.0 / float(self._flow_h))
        self._cs_temp["u_has_prev"].value = 1 if has_prev else 0
        self._cs_temp["u_has_next"].value = 1 if has_next else 0
        self._cs_temp["u_has_prev_out"].value = 1 if self._has_prev_out else 0
        self._cs_temp["u_strength"].value = float(np.clip(temporal_smooth, 0.0, 0.90))
        self._cs_temp.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_FETCH_BARRIER_BIT)

        # Pass 2: 5x5 3-channel RGB Color Guided Filter
        self._tex_cur_f.use(0)
        self._tex_fused_a.use(1)
        self._tex_guided_a.bind_to_image(0, read=False, write=True)
        self._cs_guide["u_size"].value = (w, h)
        self._cs_guide.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_FETCH_BARRIER_BIT)

        # Pass 3: Contrast Cleanup + Despill + Premultiplied BGRA
        self._tex_cur_f.use(0)
        self._tex_guided_a.use(1)
        self._tex_stable_a[cur_idx].bind_to_image(0, read=False, write=True)
        self._tex_out_bgra.bind_to_image(1, read=False, write=True)
        self._cs_out["u_size"].value = (w, h)
        self._cs_out["u_alpha_low"].value = float(np.clip(max(0.22, alpha_low * 1.25), 0.18, 0.36))
        self._cs_out["u_alpha_high"].value = float(np.clip(alpha_high * 0.92, 0.72, 0.94))
        self._cs_out["u_despill"].value = float(despill_strength)
        self._cs_out.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_UPDATE_BARRIER_BIT)

        assert self._out_bgra_buf is not None
        self._tex_out_bgra.read_into(self._out_bgra_buf)
        bgra = self._out_bgra_buf.copy()
        alpha = bgra[:, :, 3].astype(np.float32) * np.float32(1.0 / 255.0)

        self._has_prev_out = True
        self._ping = prev_idx
        return bgra, alpha
