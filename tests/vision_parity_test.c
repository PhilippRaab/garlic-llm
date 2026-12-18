// Host numerical parity test for M5 vision preprocessing (stb_image + vis_pre.h) and
// the exact kernel math of shaders/vision.cl (vis_gemm_f16, vis_pos_add, vis_layernorm,
// vis_gemm_q8i with gelu_tanh / gelu_erf / residual, vis_rope_qkv, vis_attn online FlashAttention).
//
// Mode 1: ./vision_parity_test pre <image_path> <out_prefix>
//   Decodes image with stb_image, runs vis_smart_resize + vis_resize_bicubic_rgb + vis_patchify_rgb
//   + vis_pos_weights + vis_rope2d, writes <out_prefix>.meta/.patches/.idx4/.w4/.cos/.sin.
// Mode 2: ./vision_parity_test fwd <tower_bin> <out_f32>
//   Runs the exact shaders/vision.cl kernel math on a q8i vision tower binary and writes output [n_tok, out_hidden].

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STBI_NO_STDIO
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "vis_pre.h"

// ---- exact C mirror of shaders/vision.cl math ---------------------------------------------------------------

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            u = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | (255u << 23) | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float gelu_tanh_cl(float x) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float t;
    if (u >= 0.0f) {
        float e = expf(-2.0f * u);
        t = (1.0f - e) / (1.0f + e);
    } else {
        float e = expf(2.0f * u);
        t = (e - 1.0f) / (e + 1.0f);
    }
    return 0.5f * x * (1.0f + t);
}

static float gelu_erf_cl(float x) {
    float z = x * 0.7071067811865475f;
    float az = fabsf(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_az = 1.0f - poly * expf(-az * az);
    float erf_z = z < 0.0f ? -erf_az : erf_az;
    return 0.5f * x * (1.0f + erf_z);
}

static void k_vis_gemm_f16(const float* x, const uint16_t* w, const float* bias, float* out,
                           uint32_t N, uint32_t rows, uint32_t cols) {
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t r = 0; r < rows; r++) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < cols; c++) acc += x[n * cols + c] * f16_to_f32(w[r * cols + c]);
            out[n * rows + r] = acc + bias[r];
        }
    }
}

static void k_vis_pos_add(float* x, const uint16_t* pos_f16, const uint32_t* idx4, const float* w4,
                          uint32_t N, uint32_t D) {
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t d = 0; d < D; d++) {
            float s = 0.0f;
            for (int k = 0; k < 4; k++) s += w4[n * 4 + k] * f16_to_f32(pos_f16[idx4[n * 4 + k] * D + d]);
            x[n * D + d] += s;
        }
    }
}

static void k_vis_layernorm(const float* x, const float* w, const float* b, float* out,
                            uint32_t N, uint32_t D, float eps) {
    for (uint32_t n = 0; n < N; n++) {
        const float* xr = x + n * D;
        float* yr = out + n * D;
        float s = 0.0f;
        for (uint32_t d = 0; d < D; d++) s += xr[d];
        float mu = s / (float)D;
        float v = 0.0f;
        for (uint32_t d = 0; d < D; d++) { float df = xr[d] - mu; v += df * df; }
        float inv = 1.0f / sqrtf(v / (float)D + eps);
        for (uint32_t d = 0; d < D; d++) yr[d] = (xr[d] - mu) * inv * w[d] + b[d];
    }
}

static void k_vis_gemm_q8i(const float* x, const uint32_t* w, const uint16_t* sc, const float* bias,
                           const float* res, float* out, uint32_t N, uint32_t rows, uint32_t cols,
                           uint32_t act, uint32_t has_res) {
    uint32_t nt = rows >> 6, nb = cols >> 5;
    for (uint32_t t = 0; t < nt; t++) {
        for (uint32_t l = 0; l < 64; l++) {
            uint32_t row = t * 64 + l;
            for (uint32_t n = 0; n < N; n++) {
                float tot = 0.0f;
                for (uint32_t b = 0; b < nb; b++) {
                    uint64_t blk = ((uint64_t)t * nb + b) * 64 + l;
                    const uint32_t* wp = w + blk * 8;
                    float d = f16_to_f32(sc[blk]);
                    float s = 0.0f;
                    for (uint32_t u = 0; u < 8; u++) {
                        uint32_t word = wp[u];
                        float q0 = (float)((int32_t)(word << 24) >> 24);
                        float q1 = (float)((int32_t)(word << 16) >> 24);
                        float q2 = (float)((int32_t)(word << 8) >> 24);
                        float q3 = (float)((int32_t)word >> 24);
                        uint32_t j = b * 32 + u * 4;
                        s += x[n * cols + j] * q0 + x[n * cols + j + 1] * q1 +
                             x[n * cols + j + 2] * q2 + x[n * cols + j + 3] * q3;
                    }
                    tot += s * d;
                }
                float y = tot + bias[row];
                if (act == 1) y = gelu_tanh_cl(y);
                else if (act == 2) y = gelu_erf_cl(y);
                if (has_res) y += res[n * rows + row];
                out[n * rows + row] = y;
            }
        }
    }
}

static void k_vis_rope_qkv(float* qkv, const float* cos_tab, const float* sin_tab, uint32_t N, uint32_t H, uint32_t D) {
    uint32_t hd2 = D >> 1, HD = H * D;
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t h = 0; h < H; h++) {
            for (uint32_t j = 0; j < hd2; j++) {
                float c = cos_tab[n * hd2 + j], s = sin_tab[n * hd2 + j];
                float* q = qkv + (n * 3 + 0) * HD + h * D;
                float q0 = q[j], q1 = q[j + hd2];
                q[j] = q0 * c - q1 * s;
                q[j + hd2] = q1 * c + q0 * s;
                float* k = qkv + (n * 3 + 1) * HD + h * D;
                float k0 = k[j], k1 = k[j + hd2];
                k[j] = k0 * c - k1 * s;
                k[j + hd2] = k1 * c + k0 * s;
            }
        }
    }
}

static void k_vis_attn(const float* qkv, float* out, uint32_t N, uint32_t H, uint32_t D, float scale) {
    uint32_t HD = H * D, stride = 3 * HD;
    float o[128];
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t h = 0; h < H; h++) {
            const float* q = qkv + (n * 3 + 0) * HD + h * D;
            memset(o, 0, D * sizeof(float));
            float m = -1e30f, denom = 0.0f;
            for (uint32_t j = 0; j < N; j++) {
                const float* kj = qkv + (j * 3 + 1) * HD + h * D;
                float sc = 0.0f;
                for (uint32_t d = 0; d < D; d++) sc += q[d] * kj[d];
                sc *= scale;
                float m_new = sc > m ? sc : m;
                float alpha = expf(m - m_new), p = expf(sc - m_new);
                denom = denom * alpha + p;
                const float* vj = qkv + (j * 3 + 2) * HD + h * D;
                for (uint32_t d = 0; d < D; d++) o[d] = o[d] * alpha + p * vj[d];
                m = m_new;
            }
            float inv = 1.0f / denom;
            float* dst = out + n * HD + h * D;
            for (uint32_t d = 0; d < D; d++) dst[d] = o[d] * inv;
        }
    }
    (void)stride;
}

static uint8_t* read_all(const char* path, size_t* out_n) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t* b = (uint8_t*)malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); fclose(f); return NULL; }
    fclose(f);
    *out_n = (size_t)n;
    return b;
}

static void write_all(const char* path, const void* buf, size_t n) {
    FILE* f = fopen(path, "wb");
    fwrite(buf, 1, n, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc >= 4 && !strcmp(argv[1], "pre")) {
        size_t sz = 0;
        uint8_t* raw = read_all(argv[2], &sz);
        if (!raw) return 2;
        int sw, sh, sch;
        uint8_t* rgb = stbi_load_from_memory(raw, (int)sz, &sw, &sh, &sch, 3);
        free(raw);
        if (!rgb) return 3;
        int dh, dw;
        if (vis_smart_resize(sh, sw, 32, VIS_MIN_PIXELS, VIS_CAP_PIXELS, &dh, &dw)) return 4;
        uint8_t* res = (uint8_t*)malloc((size_t)dh * dw * 3);
        vis_resize_bicubic_rgb(rgb, sh, sw, res, dh, dw);
        stbi_image_free(rgb);
        int gh = dh / 16, gw = dw / 16, N = gh * gw;
        float* patches = (float*)malloc((size_t)N * 1536 * sizeof(float));
        uint32_t* idx4 = (uint32_t*)malloc((size_t)N * 4 * sizeof(uint32_t));
        float* w4 = (float*)malloc((size_t)N * 4 * sizeof(float));
        float* co = (float*)malloc((size_t)N * 36 * sizeof(float));
        float* si = (float*)malloc((size_t)N * 36 * sizeof(float));
        vis_patchify_rgb(res, dh, dw, 16, 2, 2, patches);
        vis_pos_weights(gh, gw, 2, 48, idx4, w4);
        vis_rope2d(gh, gw, 2, 72, 10000.0f, co, si);
        char p[512];
        int meta[4] = {dh, dw, gh, gw};
        snprintf(p, sizeof(p), "%s.meta", argv[3]); write_all(p, meta, sizeof(meta));
        snprintf(p, sizeof(p), "%s.patches", argv[3]); write_all(p, patches, (size_t)N * 1536 * 4);
        snprintf(p, sizeof(p), "%s.idx4", argv[3]); write_all(p, idx4, (size_t)N * 4 * 4);
        snprintf(p, sizeof(p), "%s.w4", argv[3]); write_all(p, w4, (size_t)N * 4 * 4);
        snprintf(p, sizeof(p), "%s.cos", argv[3]); write_all(p, co, (size_t)N * 36 * 4);
        snprintf(p, sizeof(p), "%s.sin", argv[3]); write_all(p, si, (size_t)N * 36 * 4);
        free(res); free(patches); free(idx4); free(w4); free(co); free(si);
        return 0;
    }
    if (argc >= 4 && !strcmp(argv[1], "fwd")) {
        size_t sz = 0;
        uint8_t* d = read_all(argv[2], &sz);
        if (!d) return 2;
        uint32_t hdr[12];
        memcpy(hdr, d, sizeof(hdr));
        uint32_t gh = hdr[0], gw = hdr[1], depth = hdr[2], D = hdr[3], H = hdr[4], MLP = hdr[5];
        uint32_t in_dim = hdr[6], pos_side = hdr[7], out_dim = hdr[8], merge = hdr[9];
        uint32_t N = gh * gw, HD = D / H, n_tok = N / (merge * merge);
        const uint8_t* p = d + sizeof(hdr);
        const float* patches = (const float*)p; p += (size_t)N * in_dim * 4;
        const uint16_t* pw = (const uint16_t*)p; p += (size_t)D * in_dim * 2;
        const float* pb = (const float*)p; p += (size_t)D * 4;
        const uint16_t* pos_w = (const uint16_t*)p; p += (size_t)pos_side * pos_side * D * 2;

        float* x = (float*)calloc((size_t)N * D, 4);
        float* h = (float*)calloc((size_t)N * D, 4);
        uint32_t bc = MLP > 3 * D ? MLP : 3 * D;
        if (D * merge * merge > bc) bc = D * merge * merge;
        float* buf = (float*)calloc((size_t)N * bc, 4);
        uint32_t* idx4 = (uint32_t*)malloc((size_t)N * 4 * 4);
        float* w4 = (float*)malloc((size_t)N * 4 * 4);
        float* co = (float*)malloc((size_t)N * (HD / 2) * 4);
        float* si = (float*)malloc((size_t)N * (HD / 2) * 4);
        vis_pos_weights((int)gh, (int)gw, (int)merge, (int)pos_side, idx4, w4);
        vis_rope2d((int)gh, (int)gw, (int)merge, (int)HD, 10000.0f, co, si);

        k_vis_gemm_f16(patches, pw, pb, x, N, D, in_dim);
        k_vis_pos_add(x, pos_w, idx4, w4, N, D);

        for (uint32_t i = 0; i < depth; i++) {
            const float* ln1w = (const float*)p; p += D * 4;
            const float* ln1b = (const float*)p; p += D * 4;
            const uint32_t* qkv_w = (const uint32_t*)p; p += (size_t)3 * D * D;
            const uint16_t* qkv_s = (const uint16_t*)p; p += (size_t)3 * D * (D / 32) * 2;
            const float* qkv_b = (const float*)p; p += 3 * D * 4;
            const uint32_t* prj_w = (const uint32_t*)p; p += (size_t)D * D;
            const uint16_t* prj_s = (const uint16_t*)p; p += (size_t)D * (D / 32) * 2;
            const float* prj_b = (const float*)p; p += D * 4;
            const float* ln2w = (const float*)p; p += D * 4;
            const float* ln2b = (const float*)p; p += D * 4;
            const uint32_t* fc1_w = (const uint32_t*)p; p += (size_t)MLP * D;
            const uint16_t* fc1_s = (const uint16_t*)p; p += (size_t)MLP * (D / 32) * 2;
            const float* fc1_b = (const float*)p; p += MLP * 4;
            const uint32_t* fc2_w = (const uint32_t*)p; p += (size_t)D * MLP;
            const uint16_t* fc2_s = (const uint16_t*)p; p += (size_t)D * (MLP / 32) * 2;
            const float* fc2_b = (const float*)p; p += D * 4;

            k_vis_layernorm(x, ln1w, ln1b, h, N, D, 1e-6f);
            k_vis_gemm_q8i(h, qkv_w, qkv_s, qkv_b, x, buf, N, 3 * D, D, 0, 0);
            k_vis_rope_qkv(buf, co, si, N, H, HD);
            k_vis_attn(buf, h, N, H, HD, 1.0f / sqrtf((float)HD));
            k_vis_gemm_q8i(h, prj_w, prj_s, prj_b, x, x, N, D, D, 0, 1);
            k_vis_layernorm(x, ln2w, ln2b, h, N, D, 1e-6f);
            k_vis_gemm_q8i(h, fc1_w, fc1_s, fc1_b, x, buf, N, MLP, D, 1, 0);
            k_vis_gemm_q8i(buf, fc2_w, fc2_s, fc2_b, x, x, N, D, MLP, 0, 1);
        }

        uint32_t m_in = D * merge * merge;
        const float* mlnw = (const float*)p; p += D * 4;
        const float* mlnb = (const float*)p; p += D * 4;
        const uint32_t* m1_w = (const uint32_t*)p; p += (size_t)m_in * m_in;
        const uint16_t* m1_s = (const uint16_t*)p; p += (size_t)m_in * (m_in / 32) * 2;
        const float* m1_b = (const float*)p; p += m_in * 4;
        const uint32_t* m2_w = (const uint32_t*)p; p += (size_t)out_dim * m_in;
        const uint16_t* m2_s = (const uint16_t*)p; p += (size_t)out_dim * (m_in / 32) * 2;
        const float* m2_b = (const float*)p; p += out_dim * 4;

        k_vis_layernorm(x, mlnw, mlnb, h, N, D, 1e-6f);
        k_vis_gemm_q8i(h, m1_w, m1_s, m1_b, x, buf, n_tok, m_in, m_in, 2, 0);
        float* out = (float*)calloc((size_t)n_tok * out_dim, 4);
        k_vis_gemm_q8i(buf, m2_w, m2_s, m2_b, out, out, n_tok, out_dim, m_in, 0, 0);
        write_all(argv[3], out, (size_t)n_tok * out_dim * 4);
        free(d); free(x); free(h); free(buf); free(idx4); free(w4); free(co); free(si); free(out);
        return 0;
    }
    return 1;
}
