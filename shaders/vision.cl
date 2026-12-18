// Vision encoder kernels for Qwen3.5-9B / Ornith-1.5-9B on the PS4 GPU (GCN gfx701).
// Compiled by LLVM from OpenCL C 1.2 without standard headers (-target amdgcn-amd-amdhsa -mcpu=bonaire
// -flat-for-global -enable-ds128). Matches pc/vision_ref.py and pc/convert_vision.py (M2 q8i layout).
//
// Kernels:
//   vis_gemm_f16   : [N, cols] fp32 x [rows, cols] fp16^T + bias -> [N, rows] fp32  (patch_embed)
//   vis_pos_add    : x[n, d] += sum_{k=0..3} w4[n, k] * pos_f16[idx4[n, k], d]     (bilinear pos_embed)
//   vis_layernorm  : two-pass LayerNorm over D per patch row (handles |x| ~ 1.3e4 without cancellation)
//   vis_gemm_q8i   : [N, cols] fp32 x q8i [rows, cols]^T + bias -> act(...) + optional residual
//   vis_rope_qkv   : in-place 2D RoPE on Q and K inside qkv[N, 3, H, D] (D = 72, half = 36)
//   vis_attn       : non-causal full self-attention over all N patches via online FlashAttention (0 score RAM)

#include "common.h"

// ---- activations -----------------------------------------------------------------------------------------------

static float gelu_tanh_(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // tanh(u) = (1 - exp(-2u)) / (1 + exp(-2u)) for u >= 0, (exp(2u) - 1) / (exp(2u) + 1) for u < 0
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float t;
    if (u >= 0.0f) {
        float e = exp_(-2.0f * u);
        t = (1.0f - e) / (1.0f + e);
    } else {
        float e = exp_(2.0f * u);
        t = (e - 1.0f) / (e + 1.0f);
    }
    return 0.5f * x * (1.0f + t);
}

static float gelu_erf_(float x) {
    // 0.5 * x * (1 + erf(x / sqrt(2))), Abramowitz & Stegun 7.1.26 (max |err| < 1.5e-7)
    float z = x * 0.7071067811865475f;
    float az = z < 0.0f ? -z : z;
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_az = 1.0f - poly * exp_(-az * az);
    float erf_z = z < 0.0f ? -erf_az : erf_az;
    return 0.5f * x * (1.0f + erf_z);
}

// ---- patch embedding (fp16 weights) ----------------------------------------------------------------------------
// x[N, cols] fp32, w[rows, cols] fp16 row-major, bias[rows] fp32 -> out[N, rows] fp32.
// 1 workgroup of 64 threads = 64 output rows (tile t) x up to 8 input rows (r0..r0+7).
// cols must be a multiple of 32, rows a multiple of 64.
// Dispatch: groups = (rows / 64) * ((N + 7) / 8), threads = 64.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void vis_gemm_f16(global const float* x, global const half_t* w, global const float* bias, global float* out,
                  uint N, uint rows, uint cols) {
    local float xs[8][32];
    uint l = LID;
    uint nt = rows >> 6;
    uint t = GID % nt;
    uint r0 = (GID / nt) * 8;
    uint rn = N - r0;
    if (rn > 8) rn = 8;
    uint row = t * 64 + l;
    global const half_t* wr = w + (ulong)row * cols;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (uint c0 = 0; c0 < cols; c0 += 32) {
        // 64 threads load 8 x 32 = 256 floats (4 per thread)
        uint col = l & 31;
        uint half_id = l >> 5;
        for (uint k = half_id; k < 8; k += 2) {
            xs[k][col] = (k < rn) ? x[(ulong)(r0 + k) * cols + c0 + col] : 0.0f;
        }
        BARRIER();
        global const half_t* wb = wr + c0;
        for (uint j = 0; j < 32; j++) {
            float wv = (float)wb[j];
            acc0 += xs[0][j] * wv;
            acc1 += xs[1][j] * wv;
            acc2 += xs[2][j] * wv;
            acc3 += xs[3][j] * wv;
            acc4 += xs[4][j] * wv;
            acc5 += xs[5][j] * wv;
            acc6 += xs[6][j] * wv;
            acc7 += xs[7][j] * wv;
        }
        BARRIER();
    }
    float b = bias[row];
    if (rn > 0) out[(ulong)(r0 + 0) * rows + row] = acc0 + b;
    if (rn > 1) out[(ulong)(r0 + 1) * rows + row] = acc1 + b;
    if (rn > 2) out[(ulong)(r0 + 2) * rows + row] = acc2 + b;
    if (rn > 3) out[(ulong)(r0 + 3) * rows + row] = acc3 + b;
    if (rn > 4) out[(ulong)(r0 + 4) * rows + row] = acc4 + b;
    if (rn > 5) out[(ulong)(r0 + 5) * rows + row] = acc5 + b;
    if (rn > 6) out[(ulong)(r0 + 6) * rows + row] = acc6 + b;
    if (rn > 7) out[(ulong)(r0 + 7) * rows + row] = acc7 + b;
}

// ---- bilinear position embedding add ---------------------------------------------------------------------------
// x[N, D] += sum_{k=0..3} w4[n*4+k] * pos_f16[idx4[n*4+k], d].
// Dispatch: groups = N, threads = 256.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void vis_pos_add(global float* x, global const half_t* pos_f16, global const uint* idx4, global const float* w4,
                 uint D) {
    uint n = GID;
    uint i0 = idx4[n * 4 + 0], i1 = idx4[n * 4 + 1], i2 = idx4[n * 4 + 2], i3 = idx4[n * 4 + 3];
    float w0 = w4[n * 4 + 0], w1 = w4[n * 4 + 1], w2 = w4[n * 4 + 2], w3 = w4[n * 4 + 3];
    global float* xr = x + (ulong)n * D;
    global const half_t* p0 = pos_f16 + (ulong)i0 * D;
    global const half_t* p1 = pos_f16 + (ulong)i1 * D;
    global const half_t* p2 = pos_f16 + (ulong)i2 * D;
    global const half_t* p3 = pos_f16 + (ulong)i3 * D;
    for (uint d = LID; d < D; d += 256) {
        xr[d] += w0 * (float)p0[d] + w1 * (float)p1[d] + w2 * (float)p2[d] + w3 * (float)p3[d];
    }
}

// ---- two-pass LayerNorm ----------------------------------------------------------------------------------------
// out[n, d] = (x[n, d] - mean(x[n])) / sqrt(var(x[n]) + eps) * w[d] + b[d].
// Dispatch: groups = N, threads = 256.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void vis_layernorm(global const float* x, global const float* w, global const float* b, global float* out,
                   uint D, float eps) {
    local float red[256];
    uint n = GID;
    global const float* xr = x + (ulong)n * D;
    global float* yr = out + (ulong)n * D;

    float s = 0.0f;
    for (uint d = LID; d < D; d += 256) s += xr[d];
    float mu = group_sum(red, s) / (float)D;

    float v = 0.0f;
    for (uint d = LID; d < D; d += 256) {
        float diff = xr[d] - mu;
        v += diff * diff;
    }
    float inv = rsq(group_sum(red, v) / (float)D + eps);
    for (uint d = LID; d < D; d += 256) {
        yr[d] = (xr[d] - mu) * inv * w[d] + b[d];
    }
}

// ---- q8i batched GEMM (with fused bias, activation, and optional residual) -------------------------------------
// q8i layout (pc/convert_vision.py interleave_q8):
//   w : int8  [rows/64][cols/32][64][32]  (32 int8 = 8 uint per lane per block)
//   sc: fp16  [rows/64][cols/32][64]
// act: 0 = identity, 1 = gelu_tanh, 2 = gelu_erf.
// has_res: 0 = ignore res, 1 = add res[n, row] after activation.
// Dispatch: groups = (rows / 64) * ((N + 7) / 8), threads = 64.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void vis_gemm_q8i(global const float* x, global const uint* w, global const half_t* sc, global const float* bias,
                  global const float* res, global float* out, uint N, uint rows, uint cols, uint act, uint has_res) {
    local float xs[8][32];
    uint l = LID;
    uint nt = rows >> 6;
    uint nb = cols >> 5;
    uint t = GID % nt;
    uint r0 = (GID / nt) * 8;
    uint rn = N - r0;
    if (rn > 8) rn = 8;
    uint row = t * 64 + l;

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    float tot4 = 0.0f, tot5 = 0.0f, tot6 = 0.0f, tot7 = 0.0f;

    ulong tile_base = (ulong)t * nb;
    for (uint b = 0; b < nb; b++) {
        uint col = l & 31;
        uint half_id = l >> 5;
        for (uint k = half_id; k < 8; k += 2) {
            xs[k][col] = (k < rn) ? x[(ulong)(r0 + k) * cols + b * 32 + col] : 0.0f;
        }
        BARRIER();

        ulong blk = (tile_base + b) * 64 + l;
        global const uint* wp = w + blk * 8;
        float d = (float)sc[blk];

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        for (uint u = 0; u < 8; u++) {
            uint word = wp[u];
            float q0 = (float)((int)(word << 24) >> 24);
            float q1 = (float)((int)(word << 16) >> 24);
            float q2 = (float)((int)(word << 8) >> 24);
            float q3 = (float)((int)word >> 24);
            uint j = u * 4;
            s0 += xs[0][j] * q0 + xs[0][j + 1] * q1 + xs[0][j + 2] * q2 + xs[0][j + 3] * q3;
            s1 += xs[1][j] * q0 + xs[1][j + 1] * q1 + xs[1][j + 2] * q2 + xs[1][j + 3] * q3;
            s2 += xs[2][j] * q0 + xs[2][j + 1] * q1 + xs[2][j + 2] * q2 + xs[2][j + 3] * q3;
            s3 += xs[3][j] * q0 + xs[3][j + 1] * q1 + xs[3][j + 2] * q2 + xs[3][j + 3] * q3;
            s4 += xs[4][j] * q0 + xs[4][j + 1] * q1 + xs[4][j + 2] * q2 + xs[4][j + 3] * q3;
            s5 += xs[5][j] * q0 + xs[5][j + 1] * q1 + xs[5][j + 2] * q2 + xs[5][j + 3] * q3;
            s6 += xs[6][j] * q0 + xs[6][j + 1] * q1 + xs[6][j + 2] * q2 + xs[6][j + 3] * q3;
            s7 += xs[7][j] * q0 + xs[7][j + 1] * q1 + xs[7][j + 2] * q2 + xs[7][j + 3] * q3;
        }
        tot0 += s0 * d;
        tot1 += s1 * d;
        tot2 += s2 * d;
        tot3 += s3 * d;
        tot4 += s4 * d;
        tot5 += s5 * d;
        tot6 += s6 * d;
        tot7 += s7 * d;
        BARRIER();
    }

    float bv = bias[row];
    float v[8] = {tot0 + bv, tot1 + bv, tot2 + bv, tot3 + bv, tot4 + bv, tot5 + bv, tot6 + bv, tot7 + bv};
    for (uint k = 0; k < rn; k++) {
        float y = v[k];
        if (act == 1) y = gelu_tanh_(y);
        else if (act == 2) y = gelu_erf_(y);
        ulong idx = (ulong)(r0 + k) * rows + row;
        if (has_res) y += res[idx];
        out[idx] = y;
    }
}

// ---- in-place 2D RoPE on Q and K in qkv[N, 3, H, D] ------------------------------------------------------------
// cos_tab, sin_tab: [N, D/2] (half = D/2 = 36).
// rotate_half([x0, x1]) = [-x1, x0] -> y0 = x0 * c - x1 * s, y1 = x1 * c + x0 * s.
// Dispatch: groups = N * H, threads = 64.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void vis_rope_qkv(global float* qkv, global const float* cos_tab, global const float* sin_tab, uint H, uint D) {
    uint hd2 = D >> 1;
    uint j = LID;
    if (j >= hd2) return;
    uint nh = GID;
    uint n = nh / H;
    uint h = nh % H;
    uint HD = H * D;
    float c = cos_tab[(ulong)n * hd2 + j];
    float s = sin_tab[(ulong)n * hd2 + j];

    global float* q = qkv + ((ulong)n * 3 + 0) * HD + h * D;
    float q0 = q[j], q1 = q[j + hd2];
    q[j] = q0 * c - q1 * s;
    q[j + hd2] = q1 * c + q0 * s;

    global float* k = qkv + ((ulong)n * 3 + 1) * HD + h * D;
    float k0 = k[j], k1 = k[j + hd2];
    k[j] = k0 * c - k1 * s;
    k[j + hd2] = k1 * c + k0 * s;
}

// ---- non-causal full self-attention (online FlashAttention, D <= 128, 1 wavefront per (n, h)) ------------------
// qkv: [N, 3, H, D], out: [N, H, D]. Works for any N with zero extra score memory.
// Dispatch: groups = N * H, threads = 64.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void vis_attn(global const float* qkv, global float* out, uint N, uint H, uint D, float scale) {
    local float red[64];
    uint l = LID;
    uint nh = GID;
    uint n = nh / H;
    uint h = nh % H;
    uint HD = H * D;
    uint stride = 3 * HD;
    int has_hi = (l + 64 < D);

    global const float* q = qkv + ((ulong)n * 3 + 0) * HD + h * D;
    float q0 = (l < D) ? q[l] : 0.0f;
    float q1 = has_hi ? q[l + 64] : 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    float m = -1e30f;
    float denom = 0.0f;

    global const float* k_base = qkv + (ulong)HD + h * D;
    global const float* v_base = qkv + (ulong)(2 * HD) + h * D;
    for (uint j = 0; j < N; j++) {
        global const float* kj = k_base + (ulong)j * stride;
        float prod = (l < D ? q0 * kj[l] : 0.0f) + (has_hi ? q1 * kj[l + 64] : 0.0f);
        red[l] = prod;
        BARRIER();
        if (l < 32) red[l] += red[l + 32];
        BARRIER();
        if (l < 16) red[l] += red[l + 16];
        BARRIER();
        if (l < 8) red[l] += red[l + 8];
        BARRIER();
        if (l < 4) red[l] += red[l + 4];
        BARRIER();
        if (l < 2) red[l] += red[l + 2];
        BARRIER();
        float sc = (red[0] + red[1]) * scale;
        BARRIER();

        float m_new = __builtin_fmaxf(m, sc);
        float alpha = exp_(m - m_new);
        float p = exp_(sc - m_new);
        denom = denom * alpha + p;
        global const float* vj = v_base + (ulong)j * stride;
        if (l < D) o0 = o0 * alpha + p * vj[l];
        if (has_hi) o1 = o1 * alpha + p * vj[l + 64];
        m = m_new;
    }

    float inv = 1.0f / denom;
    global float* dst = out + (ulong)n * HD + h * D;
    if (l < D) dst[l] = o0 * inv;
    if (has_hi) dst[l + 64] = o1 * inv;
}
