"""Arc 130V / OpenGL 4.3 零拷贝 720p+ 固定背景协同精修管线（物理差分 + 引导滤波 + 光流时序稳定 + 光学反解）。"""

from __future__ import annotations

import threading

import cv2
import numpy as np

try:
    import moderngl
except Exception:  # pragma: no cover
    moderngl = None  # type: ignore[assignment]


_CS_DIFF_FUSE = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur;
layout(binding = 1) uniform sampler2D u_bg;
layout(binding = 2) uniform sampler2D u_bg_min;
layout(binding = 3) uniform sampler2D u_bg_max;
layout(binding = 4) uniform sampler2D u_bg_meta;   // r=flatness(0..1), g=is_light(0/1), b=online_tol/64
layout(binding = 5) uniform sampler2D u_sem;       // raw interpolated NPU semantic (0..1)
layout(binding = 6) uniform sampler2D u_sem_core;  // eroded high-conf interior core (0..1)
layout(binding = 7) uniform sampler2D u_sem_env;   // anchor-connected tight envelope (0..1)

layout(r16f, binding = 0) writeonly uniform image2D u_out_raw_alpha;

uniform ivec2 u_size;
uniform float u_diff_thr;   // settings.bg_diff_threshold (default 24.0)

vec3 bgr2ycc(vec3 bgr) {
    float b = bgr.r;
    float g = bgr.g;
    float r = bgr.b;
    float y  = 0.299 * r + 0.587 * g + 0.114 * b;
    float cr = (r - y) * 0.713 + 0.5;
    float cb = (b - y) * 0.564 + 0.5;
    return vec3(y, cr, cb) * 255.0;
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 uv = (vec2(p) + 0.5) / vec2(u_size);
    vec3 cur_ycc = bgr2ycc(texture(u_cur, uv).rgb);
    vec3 bg_ycc  = bgr2ycc(texture(u_bg, uv).rgb);
    vec3 bmin    = texture(u_bg_min, uv).rgb * 255.0;
    vec3 bmax    = texture(u_bg_max, uv).rgb * 255.0;
    vec3 meta    = texture(u_bg_meta, uv).rgb;

    float flat_k = mix(1.0, 0.76, meta.r);
    float is_light = meta.g;
    float online_tol = meta.b * 64.0;

    // 1. YUV420-resistant envelope distance & exact pixel distance
    vec3 d_env = max(max(bmin - cur_ycc, cur_ycc - bmax), vec3(0.0));
    vec3 d_ex  = abs(cur_ycc - bg_ycc);

    float env_dist = d_env.x * 0.65 + (d_env.y + d_env.z) * 1.25;
    float ex_dist  = d_ex.x  * 0.65 + (d_ex.y  + d_ex.z)  * 1.25;

    // Subtract online micro-shake tolerance
    float env_net = max(0.0, env_dist - online_tol);
    float ex_net  = max(0.0, ex_dist  - online_tol * 0.75);

    float thr_scale = clamp(u_diff_thr / 24.0, 0.55, 1.80) * flat_k;
    float low_t  = 6.8 * thr_scale;
    float span_t = 11.5 * thr_scale;
    float phys_a = clamp((env_net - low_t) / max(span_t, 3.0), 0.0, 1.0);

    // 2. Semantic prior from async NPU ISNet-1024
    float sem      = texture(u_sem, uv).r;
    float sem_core = texture(u_sem_core, uv).r;
    float sem_env  = texture(u_sem_env, uv).r;

    // Light-bg hair-gap safety lock: never let semantic paint over exact background pixels in hair gaps
    float gap_thr = (is_light > 0.5) ? 5.2 : 3.8;
    float sem_safe = (ex_net < gap_thr) ? 0.0 : sem;

    // Semantic boost only where both semantic and subtle physical diff agree
    float sem_rescue = clamp((sem_safe - 0.55) / 0.34, 0.0, 1.0) * clamp((ex_net - 4.0) / 7.5, 0.0, 1.0);

    // Solid interior core rescue (prevents color-clash holes in skin/clothes, still respects deep hair gaps)
    float core_guard = (is_light > 0.5 && ex_net < 3.4) ? 0.0 : 1.0;
    float core_rescue = smoothstep(0.62, 0.90, sem_core) * core_guard;

    float raw_a = max(phys_a, max(core_rescue, sem_rescue));

    // Tight anchor-connected envelope gate: cuts floating danmaku/lyrics/stray background lines!
    raw_a *= sem_env;

    // Clean faint residual background haze right around the silhouette
    if (raw_a < 0.38 && ex_net < (low_t * 1.25) && sem < 0.50) {
        raw_a *= smoothstep(low_t * 0.65, low_t * 1.25, ex_net);
    }

    imageStore(u_out_raw_alpha, p, vec4(raw_a, 0.0, 0.0, 0.0));
}
"""

_CS_GUIDED_EDGE = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur;
layout(binding = 1) uniform sampler2D u_raw_alpha;

layout(r16f, binding = 0) writeonly uniform image2D u_out_cur_alpha;

uniform ivec2 u_size;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 inv_sz = 1.0 / vec2(u_size);
    vec2 uv = (vec2(p) + 0.5) * inv_sz;
    float a0 = texture(u_raw_alpha, uv).r;

    // Fast skip for solid interior and pure background; only refine transition band
    float a_min = a0;
    float a_max = a0;
    for (int dy = -2; dy <= 2; dy += 2) {
        for (int dx = -2; dx <= 2; dx += 2) {
            float v = texture(u_raw_alpha, uv + vec2(dx, dy) * inv_sz).r;
            a_min = min(a_min, v);
            a_max = max(a_max, v);
        }
    }
    if (a_min > 0.97 || a_max < 0.03) {
        imageStore(u_out_cur_alpha, p, vec4(a0, 0.0, 0.0, 0.0));
        return;
    }

    // 5x5 3-channel RGB Color Guided Filter: preserves chromatic hair ornaments & ribbons
    // even when luminance matches background, while staying sharper on 1-2px tassels!
    vec3 mean_I = vec3(0.0);
    float mean_p = 0.0;
    vec3 mean_Ip = vec3(0.0);
    vec3 mean_II_diag = vec3(0.0);
    vec3 mean_II_off = vec3(0.0); // (rg, rb, gb)

    const float invN = 1.0 / 25.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            vec2 nuv = uv + vec2(dx, dy) * inv_sz;
            vec3 I = texture(u_cur, nuv).rgb;
            float pv = texture(u_raw_alpha, nuv).r;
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

    const float eps = 0.00045;
    float rr = max(mean_II_diag.r - mean_I.r * mean_I.r, 0.0) + eps;
    float gg = max(mean_II_diag.g - mean_I.g * mean_I.g, 0.0) + eps;
    float bb = max(mean_II_diag.b - mean_I.b * mean_I.b, 0.0) + eps;
    float rg = mean_II_off.x - mean_I.r * mean_I.g;
    float rb = mean_II_off.y - mean_I.r * mean_I.b;
    float gb = mean_II_off.z - mean_I.g * mean_I.b;

    // Analytic inverse of 3x3 symmetric covariance matrix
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

    float out_a = mix(a0, q, 0.78);
    imageStore(u_out_cur_alpha, p, vec4(out_a, 0.0, 0.0, 0.0));
}
"""

_CS_TEMPORAL_UNMIX = """
#version 430
layout(local_size_x = 16, local_size_y = 16) in;

layout(binding = 0) uniform sampler2D u_cur;
layout(binding = 1) uniform sampler2D u_bg;
layout(binding = 2) uniform sampler2D u_cur_alpha;
layout(binding = 3) uniform sampler2D u_prev_frame;
layout(binding = 4) uniform sampler2D u_prev_alpha;
layout(binding = 5) uniform sampler2D u_flow;

layout(r16f, binding = 0) writeonly uniform image2D u_out_alpha;
layout(rgba8, binding = 1) writeonly uniform image2D u_out_bgra;

uniform ivec2 u_size;
uniform int u_has_prev;
uniform vec2 u_flow_scale;
uniform float u_temp_max_w;
uniform float u_alpha_low;
uniform float u_alpha_high;
uniform float u_despill;

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= u_size.x || p.y >= u_size.y) return;

    vec2 uv = (vec2(p) + 0.5) / vec2(u_size);
    vec3 cur_bgr = texture(u_cur, uv).rgb;
    vec3 bg_bgr  = texture(u_bg, uv).rgb;
    float cur_a  = texture(u_cur_alpha, uv).r;

    float final_a = cur_a;
    if (u_has_prev != 0 && u_temp_max_w > 0.01) {
        vec2 inv_sz = 1.0 / vec2(u_size);
        vec2 flow_px = texture(u_flow, uv).rg;
        vec2 base_uv = clamp(uv + flow_px * u_flow_scale, vec2(0.001), vec2(0.999));

        // 5-tap Color-Aware Neighborhood Matching around optical-flow warp:
        // recovers 1-2px independent micro-sway of fine hair ornaments / tassels
        // where 1/4-res DIS flow slightly misses, eliminating detail edge flicker with zero ghosting!
        vec3 best_prev_bgr = texture(u_prev_frame, base_uv).rgb;
        float best_prev_a = texture(u_prev_alpha, base_uv).r;
        vec3 d0 = abs(cur_bgr - best_prev_bgr) * 255.0;
        float best_err = (d0.r + d0.g + d0.b) * 0.333333;

        if (best_err > 3.5 && length(flow_px) < 2.2) {
            const vec2 offs[4] = vec2[4](
                vec2(1.5, 0.0), vec2(-1.5, 0.0), vec2(0.0, 1.5), vec2(0.0, -1.5)
            );
            for (int k = 0; k < 4; ++k) {
                vec2 nuv = clamp(base_uv + offs[k] * inv_sz, vec2(0.001), vec2(0.999));
                vec3 nb = texture(u_prev_frame, nuv).rgb;
                vec3 dn = abs(cur_bgr - nb) * 255.0;
                float n_err = (dn.r + dn.g + dn.b) * 0.333333;
                if (n_err < best_err) {
                    best_err = n_err;
                    best_prev_a = texture(u_prev_alpha, nuv).r;
                }
            }
        }

        float photo_err = best_err;
        float prev_a = best_prev_a;

        // Deadzone + smooth photo-consistency temporal lock (zero ghosting on occlusions, rock-solid on fine details)
        float w_temp = u_temp_max_w * clamp(1.0 - (photo_err - 2.6) / 11.5, 0.0, 1.0);
        if (photo_err < 5.0 && abs(cur_a - prev_a) < 0.055) {
            final_a = prev_a;
        } else if (photo_err < 6.5 && abs(cur_a - prev_a) < 0.16) {
            final_a = mix(cur_a, prev_a, min(0.90, w_temp + 0.16));
        } else {
            final_a = mix(cur_a, prev_a, w_temp);
        }
    }

    // Store raw stabilized alpha for next frame's feedback loop (before hard contrast clip)
    imageStore(u_out_alpha, p, vec4(final_a, 0.0, 0.0, 0.0));

    // Output alpha contrast cleanup (removes faint semi-transparent halo)
    float out_a = clamp((final_a - u_alpha_low) / max(u_alpha_high - u_alpha_low, 0.05), 0.0, 1.0);
    out_a = out_a * out_a * (3.0 - 2.0 * out_a);  // smoothstep-like clean curve
    if (out_a < 0.02) out_a = 0.0;
    if (out_a > 0.985) out_a = 1.0;

    // Known-background optical unmixing: F = (I - (1 - a) * B) / max(a, 0.32)
    vec3 clean_bgr = cur_bgr;
    if (u_despill > 0.01 && out_a > 0.01 && out_a < 0.98) {
        vec3 fg_est = clamp((cur_bgr - (1.0 - out_a) * bg_bgr) / max(out_a, 0.32), 0.0, 1.0);
        float unmix_w = clamp(u_despill * 2.2 * (1.0 - out_a * 0.65), 0.0, 0.92);
        clean_bgr = mix(cur_bgr, fg_est, unmix_w);
    }

    // Premultiplied BGRA output
    vec4 out_bgra = vec4(clean_bgr * out_a, out_a);
    imageStore(u_out_bgra, p, out_bgra);
}
"""


def probe_gl43_available() -> bool:
    """探测本机是否支持 OpenGL 4.3 离屏计算着色器。"""
    if moderngl is None:
        return False
    try:
        ctx = moderngl.create_standalone_context(require=430)
        ctx.release()
        return True
    except Exception:
        return False


class GLStaticMattingPipeline:
    """OpenGL 4.3 零拷贝 720p+ 固定背景精修管线（自动绑定调用线程，支持动态 ROI 尺寸切换）。"""

    def __init__(self) -> None:
        self._ctx = None
        self._cs_diff = None
        self._cs_guide = None
        self._cs_temp = None
        self._thread_id: int | None = None
        self._w = 0
        self._h = 0

        self._tex_cur = []
        self._tex_bg = None
        self._tex_bg_min = None
        self._tex_bg_max = None
        self._tex_bg_meta = None
        self._tex_raw_a = None
        self._tex_cur_a = None
        self._tex_final_a = []
        self._tex_out_bgra = None

        self._sem_w = 256
        self._sem_h = 256
        self._tex_sem = None
        self._tex_sem_core = None
        self._tex_sem_env = None

        self._flow_w = 160
        self._flow_h = 160
        self._tex_flow = None

        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self._prev_gray_small: np.ndarray | None = None
        self._rgba_buf: np.ndarray | None = None
        self._out_bgra_buf: np.ndarray | None = None
        self._last_sem_id: int = -1
        self._ping = 0
        self._has_prev = False
        self._bg_uploaded = False
        self._bg_version_uploaded = -1
        self._tol_version_uploaded = -1
        self._disabled = False

    @property
    def is_disabled(self) -> bool:
        return self._disabled or moderngl is None

    def reset_temporal(self) -> None:
        self._has_prev = False
        self._prev_gray_small = None
        self._last_sem_id = -1

    def _release_textures(self) -> None:
        for t in (
            *self._tex_cur,
            self._tex_bg,
            self._tex_bg_min,
            self._tex_bg_max,
            self._tex_bg_meta,
            self._tex_raw_a,
            self._tex_cur_a,
            *self._tex_final_a,
            self._tex_out_bgra,
            self._tex_sem,
            self._tex_sem_core,
            self._tex_sem_env,
            self._tex_flow,
        ):
            if t is not None:
                try:
                    t.release()
                except Exception:
                    pass
        self._tex_cur = []
        self._tex_final_a = []
        self._tex_bg = None
        self._tex_bg_min = None
        self._tex_bg_max = None
        self._tex_bg_meta = None
        self._tex_raw_a = None
        self._tex_cur_a = None
        self._tex_out_bgra = None
        self._tex_sem = None
        self._tex_sem_core = None
        self._tex_sem_env = None
        self._tex_flow = None
        self._w = 0
        self._h = 0
        self._bg_uploaded = False
        self._bg_version_uploaded = -1
        self._tol_version_uploaded = -1
        self._has_prev = False
        self._prev_gray_small = None

    def release(self) -> None:
        self._release_textures()
        if self._ctx is not None:
            try:
                self._ctx.release()
            except Exception:
                pass
        self._ctx = None
        self._cs_diff = None
        self._cs_guide = None
        self._cs_temp = None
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
                self._cs_diff = self._ctx.compute_shader(_CS_DIFF_FUSE)
                self._cs_guide = self._ctx.compute_shader(_CS_GUIDED_EDGE)
                self._cs_temp = self._ctx.compute_shader(_CS_TEMPORAL_UNMIX)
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
        self._tex_cur = [
            ctx.texture((width, height), 4, dtype="f1"),
            ctx.texture((width, height), 4, dtype="f1"),
        ]
        self._tex_bg = ctx.texture((width, height), 4, dtype="f1")
        self._tex_bg_min = ctx.texture((width, height), 4, dtype="f1")
        self._tex_bg_max = ctx.texture((width, height), 4, dtype="f1")
        self._tex_bg_meta = ctx.texture((width, height), 4, dtype="f1")

        self._tex_raw_a = ctx.texture((width, height), 1, dtype="f2")
        self._tex_cur_a = ctx.texture((width, height), 1, dtype="f2")
        self._tex_final_a = [
            ctx.texture((width, height), 1, dtype="f2"),
            ctx.texture((width, height), 1, dtype="f2"),
        ]
        self._tex_out_bgra = ctx.texture((width, height), 4, dtype="f1")

        self._tex_sem = ctx.texture((self._sem_w, self._sem_h), 1, dtype="f1")
        self._tex_sem_core = ctx.texture((self._sem_w, self._sem_h), 1, dtype="f1")
        self._tex_sem_env = ctx.texture((self._sem_w, self._sem_h), 1, dtype="f1")

        self._flow_w = max(64, width // 4)
        self._flow_h = max(64, height // 4)
        self._tex_flow = ctx.texture((self._flow_w, self._flow_h), 2, dtype="f4")

        for t in (
            *self._tex_cur,
            self._tex_bg,
            self._tex_bg_min,
            self._tex_bg_max,
            self._tex_bg_meta,
            self._tex_raw_a,
            self._tex_cur_a,
            *self._tex_final_a,
            self._tex_out_bgra,
            self._tex_sem,
            self._tex_sem_core,
            self._tex_sem_env,
            self._tex_flow,
        ):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False

        self._rgba_buf = np.empty((height, width, 4), dtype=np.uint8)
        self._rgba_buf[:, :, 3] = 255
        self._out_bgra_buf = np.empty((height, width, 4), dtype=np.uint8)
        self._ping = 0
        self._has_prev = False
        self._prev_gray_small = None
        self._last_sem_id = -1
        return True

    def sync_background(
        self,
        bg_bgr: np.ndarray,
        bg_min_ycc: np.ndarray,
        bg_max_ycc: np.ndarray,
        bg_flat_f32: np.ndarray,
        bg_light_mask: np.ndarray,
        tol_full: np.ndarray | None,
        bg_version: int,
        tol_version: int,
    ) -> bool:
        h, w = bg_bgr.shape[:2]
        if not self._ensure_context_and_size(w, h):
            return False

        if self._bg_version_uploaded != bg_version:
            bg_rgba = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2BGRA)
            self._tex_bg.write(bg_rgba)

            ones = np.full((h, w, 1), 255, dtype=np.uint8)
            self._tex_bg_min.write(np.concatenate([bg_min_ycc, ones], axis=2))
            self._tex_bg_max.write(np.concatenate([bg_max_ycc, ones], axis=2))
            self._bg_version_uploaded = bg_version
            self._bg_uploaded = True
            self._tol_version_uploaded = -1
            self.reset_temporal()

        if self._tol_version_uploaded != tol_version:
            # Pack meta RGBA: R=flatness(1=flat,0=busy), G=is_light(0/255), B=online_tol/64*255, A=255
            flat_u8 = np.clip((1.0 - bg_flat_f32) * 255.0, 0.0, 255.0).astype(np.uint8)
            light_u8 = np.where(bg_light_mask, 255, 0).astype(np.uint8)
            if tol_full is not None and tol_full.shape == (h, w):
                tol_u8 = np.clip(tol_full * (255.0 / 64.0), 0.0, 255.0).astype(np.uint8)
            else:
                tol_u8 = np.zeros((h, w), dtype=np.uint8)
            meta = np.stack([flat_u8, light_u8, tol_u8, np.full((h, w), 255, dtype=np.uint8)], axis=2)
            self._tex_bg_meta.write(meta)
            self._tol_version_uploaded = tol_version
        return True

    def process_frame(
        self,
        cur_bgr: np.ndarray,
        sem_f32: np.ndarray,
        anchor_xy: tuple[float, float] | None,
        diff_thr: float,
        temporal_smooth: float,
        alpha_low: float,
        alpha_high: float,
        despill_strength: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        h, w = cur_bgr.shape[:2]
        if not self._bg_uploaded or self._w != w or self._h != h or self._ctx is None:
            return None

        # 1. Build 192px semantic priors + anchor-connected tight envelope (only when sem changes!)
        sem_id = id(sem_f32)
        if sem_id != self._last_sem_id:
            s_small = cv2.resize(sem_f32, (self._sem_w, self._sem_h), interpolation=cv2.INTER_AREA)
            s_u8 = np.clip(s_small * 255.0, 0, 255).astype(np.uint8)

            # Anchor-connected component filter at 256px preserves thin hairpins/tassels while cutting floating danmaku!
            fg_bin = (s_small > 0.18).astype(np.uint8)
            if anchor_xy is not None:
                # Mild 3x3 bridge before CC so 1-2px floating hairpins/ribbons stay attached to main silhouette
                fg_bridge = cv2.dilate(fg_bin, np.ones((3, 3), np.uint8))
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bridge, connectivity=8)
                if n_lbl > 1:
                    ax = int(np.clip(anchor_xy[0] * self._sem_w, 0, self._sem_w - 1))
                    ay = int(np.clip(anchor_xy[1] * self._sem_h, 0, self._sem_h - 1))
                    chosen = int(labels[ay, ax])
                    if chosen == 0:
                        best_lbl, best_score = 0, -1.0
                        for lbl in range(1, n_lbl):
                            area = float(stats[lbl, cv2.CC_STAT_AREA])
                            if area < 35:
                                continue
                            cx = stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH] * 0.5
                            cy = stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT] * 0.5
                            dist = ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5 + 10.0
                            sc = area / dist
                            if sc > best_score:
                                best_score = sc
                                best_lbl = lbl
                        chosen = best_lbl
                    if chosen > 0:
                        fg_bin = ((labels == chosen) & (fg_bin > 0)).astype(np.uint8)

            env_u8 = cv2.dilate(fg_bin * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
            env_u8 = cv2.GaussianBlur(env_u8, (5, 5), 1.2)
            core_u8 = cv2.erode(((s_small > 0.88) & (fg_bin > 0)).astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
            core_u8 = cv2.GaussianBlur(core_u8, (5, 5), 1.0)

            self._tex_sem.write(s_u8)
            self._tex_sem_core.write(core_u8)
            self._tex_sem_env.write(env_u8)
            self._last_sem_id = sem_id

        # 2. Ultra-fast DIS Optical Flow at 1/4 res (~1ms)
        gray_small = cv2.resize(
            cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY),
            (self._flow_w, self._flow_h),
            interpolation=cv2.INTER_AREA,
        )
        if self._prev_gray_small is not None:
            flow_s = self._dis.calc(gray_small, self._prev_gray_small, None)
        else:
            flow_s = np.zeros((self._flow_h, self._flow_w, 2), dtype=np.float32)
        self._prev_gray_small = gray_small

        # 3. Upload current frame + tiny flow
        assert self._rgba_buf is not None
        cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2BGRA, dst=self._rgba_buf)
        cur_idx = self._ping
        prev_idx = 1 - self._ping
        self._tex_cur[cur_idx].write(self._rgba_buf)
        self._tex_flow.write(flow_s.astype(np.float32, copy=False))

        gx = (w + 15) // 16
        gy = (h + 15) // 16

        # Pass 1: Diff + Semantic Fusion
        self._tex_cur[cur_idx].use(0)
        self._tex_bg.use(1)
        self._tex_bg_min.use(2)
        self._tex_bg_max.use(3)
        self._tex_bg_meta.use(4)
        self._tex_sem.use(5)
        self._tex_sem_core.use(6)
        self._tex_sem_env.use(7)
        self._tex_raw_a.bind_to_image(0, read=False, write=True)
        self._cs_diff["u_size"].value = (w, h)
        self._cs_diff["u_diff_thr"].value = float(diff_thr)
        self._cs_diff.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_FETCH_BARRIER_BIT)

        # Pass 2: Local Guided Filter on hair/silhouette pixels
        self._tex_cur[cur_idx].use(0)
        self._tex_raw_a.use(1)
        self._tex_cur_a.bind_to_image(0, read=False, write=True)
        self._cs_guide["u_size"].value = (w, h)
        self._cs_guide.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_FETCH_BARRIER_BIT)

        # Pass 3: Optical Flow Warp Temporal Stabilization + Contrast + Known-BG Optical Unmix + Premul BGRA
        self._tex_cur[cur_idx].use(0)
        self._tex_bg.use(1)
        self._tex_cur_a.use(2)
        self._tex_cur[prev_idx].use(3)
        self._tex_final_a[prev_idx].use(4)
        self._tex_flow.use(5)
        self._tex_final_a[cur_idx].bind_to_image(0, read=False, write=True)
        self._tex_out_bgra.bind_to_image(1, read=False, write=True)
        self._cs_temp["u_size"].value = (w, h)
        self._cs_temp["u_has_prev"].value = 1 if self._has_prev else 0
        self._cs_temp["u_flow_scale"].value = (1.0 / float(self._flow_w), 1.0 / float(self._flow_h))
        self._cs_temp["u_temp_max_w"].value = float(np.clip(temporal_smooth + 0.30, 0.0, 0.82))
        self._cs_temp["u_alpha_low"].value = float(np.clip(alpha_low * 1.05, 0.10, 0.30))
        self._cs_temp["u_alpha_high"].value = float(np.clip(alpha_high * 0.88, 0.68, 0.90))
        self._cs_temp["u_despill"].value = float(despill_strength)
        self._cs_temp.run(gx, gy, 1)
        self._ctx.memory_barrier(moderngl.SHADER_IMAGE_ACCESS_BARRIER_BIT | moderngl.TEXTURE_UPDATE_BARRIER_BIT)

        assert self._out_bgra_buf is not None
        self._tex_out_bgra.read_into(self._out_bgra_buf)
        bgra = self._out_bgra_buf.copy()
        alpha = bgra[:, :, 3].astype(np.float32) * np.float32(1.0 / 255.0)

        self._has_prev = True
        self._ping = prev_idx
        return bgra, alpha
