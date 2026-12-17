// The 27B mode's kernel set (chat/assets_27b/kernels.bin, pc/export_kernels_27b.py): Ternary Bonsai 2.5 27B, a
// Qwen3.5-shaped decoder of 64 layers (every 4th full attention, GQA 6; the others Gated DeltaNet with 48 value
// heads) whose matrices are ternary (128 weights per fp16 scale) in a rotated basis: W x = Wf (H (D x)), D the signs
// of the input's width and H the normalized Sylvester-Hadamard matrix in blocks of 1024 (chat/engine_t27.inc).
// Everything the 9B's decoder has (qwen35.cl), the ternary products (ternary.h, when it is there) and below: the
// rotation, the small alpha / beta projections, the check of lm_head's rows on the disk, the DeltaNet state in fp16
// and reference ternary products (slow and simple: the engine uses them when ternary.h's are missing, and they are
// the yardstick for those).

#define ATQ_WINDOW_KERNELS   // (the windowed full-attention layers: shaders/attn_long.h *w_* kernels, ring caches)
#ifndef TQ_BLOCKS            // (export_kernels_27b.py --blocks=4: kernels32.bin, 32K with a second block of GPU memory)
#define TQ_BLOCKS 2          // (16K at most: attn_part laid out for 256 blocks, not 512; 6 MiB less)
#endif
#include "qwen35.cl"
#if __has_include("tern.h")
#include "tern.h"   // kernels-27b's: had_q8 and the tl4 products (fmt 16, chat/engine_t27.inc t27_tl4)
#ifndef TERN_SET    // (until tern.h names its own set: the variant engine_t27.inc's T27_TL4_VARIANT names)
TERN_MV(tmv_t7_n1_w8_r1, 7, 81, 1, 8, 1, 0, 1)    // t7: for measuring
TERN_MV(tmv_t7_n2_w8_r1, 7, 81, 2, 8, 1, 0, 1)
TERN_MV(tmv_t7_n3_w8_r1, 7, 81, 3, 8, 1, 0, 1)
TERN_MV(tmv_t13_n1_w8_r1, 13, 81, 1, 8, 1, 0, 1)  // t13: the exact weights
TERN_MV(tmv_t13_n2_w8_r1, 13, 81, 2, 8, 1, 0, 1)
TERN_MV(tmv_t13_n3_w8_r1, 13, 81, 3, 8, 1, 0, 1)
TERN_MVS(tmv_t13_n1_w8_r1_s8, 13, 81, 1, 8, 1, 0, 1, 8)   // t13 with 8-bit scales
TERN_MVS(tmv_t13_n2_w8_r1_s8, 13, 81, 2, 8, 1, 0, 1, 8)
TERN_MVS(tmv_t13_n3_w8_r1_s8, 13, 81, 3, 8, 1, 0, 1, 8)
TERN_MVS(tmv_t13_n1_w8_r1_s4, 13, 81, 1, 8, 1, 0, 1, 4)   // t13 with 4-bit scales and a table
TERN_MVS(tmv_t13_n2_w8_r1_s4, 13, 81, 2, 8, 1, 0, 1, 4)
TERN_MVS(tmv_t13_n3_w8_r1_s4, 13, 81, 3, 8, 1, 0, 1, 4)
// kernels-27b's variants with the loads ahead (9ff445e, timed on the PS4; the same bits as w8_r1_s4 with its split):
// one token, _pg (8 waves) where the split is 1-2 and w4_pg (4 waves) where it is 4 and in qkv; 2-3 tokens, _x
TERN_MVSX(tmv_t13_n1_w8_r1_x_s4, 13, 81, 1, 8, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n2_w8_r1_x_s4, 13, 81, 2, 8, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n3_w8_r1_x_s4, 13, 81, 3, 8, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n1_w4_r1_x_s4, 13, 81, 1, 4, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n2_w4_r1_x_s4, 13, 81, 2, 4, 1, 0, 1, 4)
TERN_MVSX(tmv_t13_n3_w4_r1_x_s4, 13, 81, 3, 4, 1, 0, 1, 4)
TERN_MVP(tmv_t13_n1_w8_r1_pg_s4, 81, 1, 8, 1, 0, 4, 1)
TERN_MVP(tmv_t13_n1_w4_r1_pg_s4, 81, 1, 4, 1, 0, 4, 1)
TERN_MVP(tmv_t13_n2_w8_r1_pg_s4, 81, 2, 8, 1, 0, 4, 1)
TERN_MVP(tmv_t13_n2_w4_r1_pg_s4, 81, 2, 4, 1, 0, 4, 1)
TERN_MVP(tmv_t13_n3_w8_r1_pg_s4, 81, 3, 8, 1, 0, 4, 1)
TERN_MVP(tmv_t13_n3_w4_r1_pg_s4, 81, 3, 4, 1, 0, 4, 1)
#ifdef TERN_MVN   // the prompt's batches, more tokens a dispatch (27b-lotes, timed on the PS4: pc/tern_lotes_ps4.txt):
// 6 tokens with 16 waves where the split is 1-2, 4 tokens with one block a chunk where it is 3-6; the same bits per
// token as the _x kernels of 2 and 3
TERN_MVN(tmv_t13_n6_w16_r1_c2_s4, 81, 6, 16, 1, 2, 4)
TERN_MVN(tmv_t13_n4_w8_r1_c1_s4, 81, 4, 8, 1, 1, 4)
// Neo: 42,048 bytes of LDS with one block a chunk (one group per CU). Two rows per lane for wide products.
TERN_MVN(tmv_t13_n8_w8_r1_c1_s4, 81, 8, 8, 1, 1, 4)
TERN_MVN(tmv_t13_n8_w8_r2_c1_s4, 81, 8, 8, 2, 1, 4)
#endif
#ifdef TERN_MVF   // float activations (had_f32): to compare with int8 at long context (/data/garlic_act.txt)
TERN_MVF(tmv_t13_n1_w8_r1_f, 13, 81, 1, 8, 1, 16)
TERN_MVF(tmv_t13_n2_w8_r1_f, 13, 81, 2, 8, 1, 16)
TERN_MVF(tmv_t13_n3_w8_r1_f, 13, 81, 3, 8, 1, 16)
TERN_MVF(tmv_t13_n1_w8_r1_f_s8, 13, 81, 1, 8, 1, 8)
TERN_MVF(tmv_t13_n2_w8_r1_f_s8, 13, 81, 2, 8, 1, 8)
TERN_MVF(tmv_t13_n3_w8_r1_f_s8, 13, 81, 3, 8, 1, 8)
TERN_MVF(tmv_t13_n1_w8_r1_f_s4, 13, 81, 1, 8, 1, 4)
TERN_MVF(tmv_t13_n2_w8_r1_f_s4, 13, 81, 2, 8, 1, 4)
TERN_MVF(tmv_t13_n3_w8_r1_f_s4, 13, 81, 3, 8, 1, 4)
#endif
#endif
#endif

// ---- the rotation: y = H (D x) per block of 1024, for `rows` rows -----------------------------------------------
// One group per (row, block): 256 threads, 4 values each, the 10 butterfly stages in local memory. H is symmetric and
// H H = I; the 1 / 32 of its normalization is exact.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void hadamard_rows(global const float* x, global const float* signs, global float* y, uint width, uint ldx, uint ldy) {
    local float s[1024];
    uint nb = width >> 10, r = GID / nb, b = GID % nb, t = LID;
    global const float* xr = x + (ulong)r * ldx + (b << 10);
    global const float* sg = signs + (b << 10);
    for (uint k = 0; k < 4; k++) s[t + 256 * k] = xr[t + 256 * k] * sg[t + 256 * k];
    BARRIER();
    for (uint h = 1; h < 1024; h <<= 1) {
        for (uint k = 0; k < 2; k++) {
            uint p = t + 256 * k, i = (p / h) * 2 * h + (p % h);
            float a = s[i], c = s[i + h];
            s[i] = a + c;
            s[i + h] = a - c;
        }
        BARRIER();
    }
    global float* yr = y + (ulong)r * ldy + (b << 10);
    for (uint k = 0; k < 4; k++) yr[t + 256 * k] = s[t + 256 * k] * 0.03125f;
}

// ---- small dense projections (the Gated DeltaNet's alpha | beta: 2 x 48 rows, on the input before the rotation) ----
// Y[t * ldy + r] = sum_c W[r][c] X[t * ldx + c]; one group per (row, token). fp16 rows, or int8 rows with one float
// scale per row after them (sc).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mv_f16_rows(global const half_t* w, global const float* X, global float* Y, uint cols, uint rows, uint ldx,
                 uint ldy) {
    local float red[256];
    uint r = GID % rows, tk = GID / rows;
    global const half_t* wr = w + (ulong)r * cols;
    global const float* xt = X + (ulong)tk * ldx;
    float acc = 0.0f;
    for (uint c = LID; c < cols; c += 256) acc += (float)wr[c] * xt[c];
    acc = group_sum(red, acc);
    if (LID == 0) Y[(ulong)tk * ldy + r] = acc;
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mv_i8_rows(global const schar* w, global const float* sc, global const float* X, global float* Y, uint cols,
                uint rows, uint ldx, uint ldy) {
    local float red[256];
    uint r = GID % rows, tk = GID / rows;
    global const schar* wr = w + (ulong)r * cols;
    global const float* xt = X + (ulong)tk * ldx;
    float acc = 0.0f;
    for (uint c = LID; c < cols; c += 256) acc += (float)wr[c] * xt[c];
    acc = group_sum(red, acc);
    if (LID == 0) Y[(ulong)tk * ldy + r] = acc * sc[r];
}

// ---- lm_head's rows on the disk: which groups must be read (chat/engine_t27.inc t27_rare) -----------------------
// After sample(): logits [0, n_res) are the rows in GPU memory, [n_res, n_res + n_groups) one probe row per group of
// rows on the disk. A group may hold the token to draw when its probe plus its margin (calibrated by
// pc/convert_27b.py) reaches the min-p floor: top - min_gap (greedy: the top). Writes out[0] = how many groups,
// out[1] = top, out[2] = floor, out[3] = the drawn row's value with its Gumbel noise (as sample() compared it),
// out[4..4 + 60) = the groups (thread by thread, so always in the same order; past 60 the CPU checks them all).
// Each thread counts the groups it flags; a prefix sum in local memory gives each its places (no atomics).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void probe_check(global const float* logits, uint n_res, uint n_groups, global const float* margin, float inv_temp,
                 uint seed, float min_gap, global const uint* last, global uint* out) {
    local float red[256];
    local uint pre[256];
    uint t = LID;
    float top = -3.0e38f;
    for (uint i = t; i < n_res; i += 256) top = __builtin_fmaxf(top, logits[i]);
    top = group_max(red, top);
    float floor_ = top - min_gap;
    uint mine = 0;
    for (uint g = t; g < n_groups; g += 256) mine += logits[n_res + g] + margin[g] >= floor_;
    pre[t] = mine;
    BARRIER();
    for (uint s = 1; s < 256; s <<= 1) {   // inclusive prefix sum
        uint v = t >= s ? pre[t - s] : 0;
        BARRIER();
        pre[t] += v;
        BARRIER();
    }
    uint k = pre[t] - mine;
    for (uint g = t; g < n_groups; g += 256)
        if (logits[n_res + g] + margin[g] >= floor_) {
            if (k < 60) out[4 + k] = g;
            k++;
        }
    uint cnt = pre[255];
    if (t == 0) {
        uint row = *last;
        float v = logits[row];
        if (inv_temp > 0.0f) {
            const float LN2 = 0.69314718f;
            uint salt = hash32(seed);   // (sample()'s salt with step 0)
            float u = ((float)(hash32(salt ^ row) >> 8) + 0.5f) * (1.0f / 16777216.0f);
            v = v * inv_temp - __builtin_log2f(-__builtin_log2f(u) * LN2) * LN2;
        }
        union { float f; uint u; } a = {top}, f = {floor_}, c = {v};
        out[0] = cnt;
        out[1] = a.u;
        out[2] = f.u;
        out[3] = c.u;
    }
}

// ---- the Gated DeltaNet state in fp16 (delta_step, delta_rows of qwen35.cl / prefill.h with the state stored in
// half precision: the same arithmetic in fp32, the state rounded once per token (decode) or per batch (prompt)) ----
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_step_h(global const float* x, global const float* A, global const float* dt_bias, global half_t* S_all,
                  global const float* gw, global float* out, uint n_kh, uint n_vh, float eps) {
    local float qs[DK], ks[DK];
    local float red[256];
    uint h = GID, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    global const float* vin = x + 2 * kd + h * DV;
    global const float* z = x + 2 * kd + vd + h * DV;
    float b = x[2 * kd + 2 * vd + h], a = x[2 * kd + 2 * vd + n_vh + h];
    float val = t < DK ? x[kh * DK + t] : x[kd + kh * DK + (t - DK)];
    red[t] = val * val;
    BARRIER();
    for (uint s = 64; s > 0; s >>= 1) {
        if ((t & 127) < s) red[t] += red[t + s];
        BARRIER();
    }
    float nrm = rsq(red[t & 128] + 1e-6f);
    if (t < DK) qs[t] = val * nrm * 0.08838834764831845f;
    else ks[t - DK] = val * nrm;
    BARRIER();
    float beta = 1.0f / (1.0f + exp_(-b));
    float sp = a + dt_bias[h];
    sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;
    float decay = exp_(A[h] * sp);
    uint vi = t & 127, k0 = (t >> 7) * 64;
    global half_t* S = S_all + (ulong)h * DK * DV + (ulong)k0 * DV + vi;
    float st[64];
    float kv = 0.0f;
#pragma unroll
    for (uint i = 0; i < 64; i++) {
        st[i] = (float)S[(ulong)i * DV] * decay;
        kv += st[i] * ks[k0 + i];
    }
    red[t] = kv;
    BARRIER();
    float delta = (vin[vi] - (red[vi] + red[vi + 128])) * beta;
    BARRIER();
    float o = 0.0f;
#pragma unroll
    for (uint i = 0; i < 64; i++) {
        st[i] += ks[k0 + i] * delta;
        S[(ulong)i * DV] = (half_t)st[i];
        o += st[i] * qs[k0 + i];
    }
    red[t] = o;
    BARRIER();
    o = red[vi] + red[vi + 128];
    BARRIER();
    red[t] = t < DV ? o * o : 0.0f;
    BARRIER();
    for (uint s = 64; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        BARRIER();
    }
    if (t < DV) {
        float r = rsq(red[0] / (float)DV + eps), zz = z[t];
        out[h * DV + t] = o * r * gw[t] * (zz / (1.0f + exp_(-zz)));
    }
}

DELTA_FP_ROWS(delta_rows_h, half_t, DV)

#ifdef DELTA_SPLIT_ROWS
DELTA_FP_ROWS(delta_rows_h_split, half_t, DV / 2)
#endif

// ---- the DeltaNet state in int8, a float per 32 values of a row ("g32": KL 0.0038 at 16K, measured in the cloud) --------------
// Per value head: q [DK][DV] signed bytes, then the scales [DK][DV / 32] floats; a value is q * scale. 18 KiB a head
// against 32 in fp16. Rounded as it was measured (STATE8_MODE "g32"): scale = max |x| of
// the 32 / 127, q = round(x / scale) within +-127 (all 0 when the 32 are 0); here x * (127 / max) with the hardware
// reciprocal, so a tie may go the other way. delta_step_q8 rounds the state after its token, delta_rows_q8 after its
// rows (a batch of the prompt): as often as the engine writes it. The store goes through LDS, 32 rows at a time: each
// of 128 threads takes a (row, group of 32), finds its max and writes its 32 bytes and its scale (the groups 33 floats
// apart in LDS, so the threads of a half wave read different banks).
#define S8_HEAD (DK * DV + DK * (DV / 32) * 4)   // bytes of a head's state
#define S8_LD (4 * 33)                           // floats per row of the LDS tile (DV = 128: 4 groups of 32 + 1)

static inline float s8_inv(float m) {
#ifdef __AMDGCN__
    return m > 0.0f ? __builtin_amdgcn_rcpf(m) * 127.0f : 0.0f;
#else
    return m > 0.0f ? 127.0f / m : 0.0f;
#endif
}

// st[64]: rows k0 .. k0 + 63 of this thread's column. vi is relative to the shard.
#define S8_STORE_TILE(S8, st, t, vi, k0, tile, groups, first)                                                     \
    _Pragma("unroll") for (uint p = 0; p < DK / 32; p++) {                                                         \
        if ((k0) == (p / 2) * 64) {                                                                                \
            _Pragma("unroll") for (uint i = 0; i < 32; i++)                                                        \
                (tile)[i * (groups) * 33 + ((vi) >> 5) * 33 + ((vi) & 31)] = (st)[(p % 2) * 32 + i];               \
        }                                                                                                          \
        BARRIER();                                                                                                 \
        if ((t) < 32 * (groups)) {                                                                                \
            uint row_ = (t) / (groups), g_ = (t) % (groups);                                                      \
            local const float* v_ = (tile) + row_ * (groups) * 33 + g_ * 33;                                      \
            g_ += (first);                                                                                       \
            float m_ = 0.0f;                                                                                       \
            for (uint i = 0; i < 32; i++) m_ = __builtin_fmaxf(m_, __builtin_fabsf(v_[i]));                       \
            float inv_ = s8_inv(m_);                                                                               \
            global uint* dst_ = (global uint*)((S8) + (p * 32 + row_) * DV + g_ * 32);                             \
            for (uint w = 0; w < 8; w++) {                                                                         \
                uint word_ = 0;                                                                                    \
                for (uint j = 0; j < 4; j++) {                                                                     \
                    float q_ = __builtin_fminf(__builtin_fmaxf(__builtin_rintf(v_[w * 4 + j] * inv_), -127.0f), 127.0f); \
                    word_ |= ((uint)(int)q_ & 255u) << (8 * j);                                                    \
                }                                                                                                  \
                dst_[w] = word_;                                                                                   \
            }                                                                                                      \
            ((global float*)((S8) + DK * DV))[(p * 32 + row_) * (DV / 32) + g_] = m_ * (1.0f / 127.0f);           \
        }                                                                                                          \
        BARRIER();                                                                                                 \
    }

#define S8_STORE(S8, st, t, vi, k0, tile) S8_STORE_TILE(S8, st, t, vi, k0, tile, DV / 32, 0)

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_step_q8(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,
                   global const float* gw, global float* out, uint n_kh, uint n_vh, float eps) {
    local float qs[DK], ks[DK];
    local float red[256];
    local float tile[32 * S8_LD];
    uint h = GID, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    global const float* vin = x + 2 * kd + h * DV;
    global const float* z = x + 2 * kd + vd + h * DV;
    float b = x[2 * kd + 2 * vd + h], a = x[2 * kd + 2 * vd + n_vh + h];
    float val = t < DK ? x[kh * DK + t] : x[kd + kh * DK + (t - DK)];
    red[t] = val * val;
    BARRIER();
    for (uint s = 64; s > 0; s >>= 1) {
        if ((t & 127) < s) red[t] += red[t + s];
        BARRIER();
    }
    float nrm = rsq(red[t & 128] + 1e-6f);
    if (t < DK) qs[t] = val * nrm * 0.08838834764831845f;
    else ks[t - DK] = val * nrm;
    BARRIER();
    float beta = 1.0f / (1.0f + exp_(-b));
    float sp = a + dt_bias[h];
    sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;
    float decay = exp_(A[h] * sp);
    uint vi = t & 127, k0 = (t >> 7) * 64;
    global char* S8 = S_all + (ulong)h * S8_HEAD;
    global const float* SC = (global const float*)(S8 + DK * DV);
    float st[64];
    float kv = 0.0f;
#pragma unroll
    for (uint i = 0; i < 64; i++) {
        st[i] = (float)S8[(k0 + i) * DV + vi] * SC[(k0 + i) * (DV / 32) + (vi >> 5)] * decay;
        kv += st[i] * ks[k0 + i];
    }
    red[t] = kv;
    BARRIER();
    float delta = (vin[vi] - (red[vi] + red[vi + 128])) * beta;
    BARRIER();
    float o = 0.0f;
#pragma unroll
    for (uint i = 0; i < 64; i++) {
        st[i] += ks[k0 + i] * delta;
        o += st[i] * qs[k0 + i];
    }
    red[t] = o;
    BARRIER();
    o = red[vi] + red[vi + 128];
    BARRIER();
    red[t] = t < DV ? o * o : 0.0f;
    BARRIER();
    for (uint s = 64; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        BARRIER();
    }
    if (t < DV) {
        float r = rsq(red[0] / (float)DV + eps), zz = z[t];
        out[h * DV + t] = o * r * gw[t] * (zz / (1.0f + exp_(-zz)));
    }
    S8_STORE(S8, st, t, vi, k0, tile)
}

#define DELTA_Q8_ROWS(name, cols)                                                                            \
kernel __attribute__((reqd_work_group_size(2 * (cols), 1, 1)))                                                 \
void name(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,       \
          global const float* gw, global float* out, uint n_kh, uint n_vh, float eps, uint ldx, uint rows) {    \
    local float qs[DK], ks[DK], red[2 * DK];                                                                  \
    local float tile[32 * ((cols) / 32) * 33];                                                               \
    uint t = LID, h = GID / (DV / (cols)), kh = h / (n_vh / n_kh);                                             \
    uint kd = n_kh * DK, vd = n_vh * DV;                                                                      \
    uint col0 = (GID % (DV / (cols))) * (cols), vi = col0 + (t % (cols)), k0 = (t / (cols)) * 64;                \
    global char* S8 = S_all + (ulong)h * S8_HEAD;                                                             \
    global const float* SC = (global const float*)(S8 + DK * DV);                                              \
    float st[64];                                                                                            \
    _Pragma("unroll") for (uint i = 0; i < 64; i++)                                                           \
        st[i] = (float)S8[(k0 + i) * DV + vi] * SC[(k0 + i) * (DV / 32) + (vi >> 5)];                          \
    float Ah = A[h], dth = dt_bias[h], gwt = (cols) == DV && t < DV ? gw[vi] : 0.0f;                           \
    for (uint r = 0; r < rows; r++)                                                                           \
        delta_row(x + (ulong)r * ldx, out + (ulong)r * vd + h * DV, st, qs, ks, red,                            \
                  h, kh, kd, vd, n_vh, vi, k0, (cols), Ah, dth, gwt, eps);                                     \
    S8_STORE_TILE(S8, st, t, vi - col0, k0, tile, (cols) / 32, col0 / 32)                                     \
}

DELTA_Q8_ROWS(delta_rows_q8, DV)

#ifdef DELTA_SPLIT_ROWS
DELTA_Q8_ROWS(delta_rows_q8_split, DV / 2)
#endif

// The state in st rounded as S8_STORE stores it and the next kernel loads it back (codes times the group's scale),
// without touching the memory: between the rows of several tokens a pass, so that each row sees the state one token
// a pass would have left. The tile's 33rd float of a group carries its scale.
#define S8_ROUND(st, t, vi, k0, tile)                                                                             \
    _Pragma("unroll") for (uint p = 0; p < DK / 32; p++) {                                                        \
        if ((k0) == (p / 2) * 64) {                                                                               \
            _Pragma("unroll") for (uint i = 0; i < 32; i++)                                                       \
                (tile)[i * S8_LD + ((vi) >> 5) * 33 + ((vi) & 31)] = (st)[(p % 2) * 32 + i];                      \
        }                                                                                                         \
        BARRIER();                                                                                                \
        if ((t) < 32 * (DV / 32)) {                                                                               \
            uint row_ = (t) >> 2, g_ = (t) & 3;                                                                   \
            local float* v_ = (tile) + row_ * S8_LD + g_ * 33;                                                    \
            float m_ = 0.0f;                                                                                      \
            for (uint i = 0; i < 32; i++) m_ = __builtin_fmaxf(m_, __builtin_fabsf(v_[i]));                       \
            float inv_ = s8_inv(m_);                                                                              \
            for (uint i = 0; i < 32; i++)                                                                         \
                v_[i] = (float)(int)__builtin_fminf(__builtin_fmaxf(__builtin_rintf(v_[i] * inv_), -127.0f), 127.0f);\
            v_[32] = m_ * (1.0f / 127.0f);                                                                        \
        }                                                                                                         \
        BARRIER();                                                                                                \
        if ((k0) == (p / 2) * 64) {                                                                               \
            _Pragma("unroll") for (uint i = 0; i < 32; i++)                                                       \
                (st)[(p % 2) * 32 + i] = (tile)[i * S8_LD + ((vi) >> 5) * 33 + ((vi) & 31)] *                     \
                                         (tile)[i * S8_LD + ((vi) >> 5) * 33 + 32];                               \
        }                                                                                                         \
        BARRIER();                                                                                                \
    }

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_wy_rows_h(global const float* x, global const float* A, global const float* dt_bias, global half_t* S_all,
                     global const float* gw, global float* out, uint n_kh, uint n_vh, float eps, uint ldx, uint rows,
                     global float* scratch) {
    WY_LOCAL;
    global half_t* S = S_all + (ulong)GID * DK * DV;
    scratch += (ulong)GID * WY_STRIDE;
    global float* state = scratch + WY_STATE;
    for (uint i = LID; i < DK * DV; i += 256) state[i] = (float)S[i];
    BARRIER();
    WY_RUN;
    for (uint i = LID; i < DK * DV; i += 256) S[i] = (half_t)state[i];
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_wy_rows_q8(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,
                      global const float* gw, global float* out, uint n_kh, uint n_vh, float eps, uint ldx, uint rows,
                      global float* scratch) {
    WY_LOCAL;
    uint t = LID, vi = t & 127, k0 = (t >> 7) * 64;
    global char* S8 = S_all + (ulong)GID * S8_HEAD;
    global const float* SC = (global const float*)(S8 + DK * DV);
    scratch += (ulong)GID * WY_STRIDE;
    global float* state = scratch + WY_STATE;
    for (uint i = t; i < DK * DV; i += 256) state[i] = (float)S8[i] * SC[i / 32];
    BARRIER();
    WY_RUN;
    float st[64];
#pragma unroll
    for (uint i = 0; i < 64; i++) st[i] = state[(k0 + i) * DV + vi];
    S8_STORE(S8, st, t, vi, k0, keys)
}

// ---- several tokens a pass (chat/engine_spec27.inc): the Gated DeltaNet over draft rows --------------------------
// A pass runs the token and its drafts as rows. Row 0 goes through delta_rows_q8 and conv_silu_rows with one row, so
// the state stored is the one after the token, whatever happens to the drafts. The draft rows then run from that
// state without storing it (delta_rows_q8_v with store 0, conv_silu_rows_v, which also keeps their raw inputs), and
// when the first j drafts are kept the next submission commits them: conv_commit_n shifts their j raw inputs into the
// conv state and delta_rows_q8_v runs the delta rule over their j rows again with store 1. Between its rows the kernel
// rounds the state as a store and a load would (S8_ROUND), so the drafts' rows and the commit give what one token a
// pass gives, bit for bit: a reply does not depend on how many drafts were kept.

// delta_rows_q8 over rows that one token a pass would run one by one (the state rounded to int8 between them), with
// `store`: 0 leaves the stored state as it was (the rows' outputs are written all the same)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_rows_q8_v(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,
                   global const float* gw, global float* out, uint n_kh, uint n_vh, float eps, uint ldx, uint rows,
                     uint store) {
    local float qs[DK], ks[DK];
    local float red[256];
    local float tile[32 * S8_LD];
    uint h = GID, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint vi = t & 127, k0 = (t >> 7) * 64;
    global char* S8 = S_all + (ulong)h * S8_HEAD;
    global const float* SC = (global const float*)(S8 + DK * DV);
    float st[64];
#pragma unroll
    for (uint i = 0; i < 64; i++) st[i] = (float)S8[(k0 + i) * DV + vi] * SC[(k0 + i) * (DV / 32) + (vi >> 5)];
    float Ah = A[h], dth = dt_bias[h], gwt = t < DV ? gw[t] : 0.0f;
    for (uint r = 0; r < rows; r++) {
        delta_row(x + (ulong)r * ldx, out + (ulong)r * vd + h * DV, st, qs, ks, red,
                  h, kh, kd, vd, n_vh, vi, k0, DV, Ah, dth, gwt, eps);
        if (r + 1 < rows) {
            S8_ROUND(st, t, vi, k0, tile)
        }
    }
    if (store) {
        S8_STORE(S8, st, t, vi, k0, tile)
    }
}

#define S8_DECODE_COLS 32
#define S8_DECODE_THREADS DK
#define S8_DECODE_SHARDS (DV / S8_DECODE_COLS)
#define S8_DECODE_LOCAL \
    local float qs[DK], ks[DK], red[2 * DK], tile[32 * 33]

static inline __attribute__((always_inline))
void delta_q8_decode(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,
                     global float* out, uint n_kh, uint n_vh, uint ldx, uint rows, uint keep, uint grp,
                     local float* qs, local float* ks, local float* red, local float* tile, int emit) {
    uint h = grp / S8_DECODE_SHARDS, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint col0 = (grp % S8_DECODE_SHARDS) * S8_DECODE_COLS, col = t % S8_DECODE_COLS, vi = col0 + col;
    uint k0 = (t / S8_DECODE_COLS) * 32, col_group = col0 / 32;
    global char* S8 = S_all + (ulong)h * S8_HEAD;
    global const float* SC = (global const float*)(S8 + DK * DV);
    float st[32];
#pragma unroll
    for (uint i = 0; i < 32; i++) st[i] = (float)S8[(k0 + i) * DV + vi] * SC[(k0 + i) * (DV / 32) + col_group];
    float Ah = A[h], dth = dt_bias[h];
    for (uint r = 0; r < rows; r++) {
        global const float* xr = x + (ulong)r * ldx;
        float q = emit ? xr[kh * DK + t] : 0.0f, k = xr[kd + kh * DK + t];
        if (emit) red[t] = q * q;
        red[t + DK] = k * k;
        delta_reduce_ready(emit ? red : red + DK, t, emit ? 2 * DK : DK, S8_DECODE_THREADS);
        if (emit) qs[t] = q * rsq(delta_sum128(red, t) + 1e-6f) * 0.08838834764831845f;
        ks[t] = k * rsq(delta_sum128(red + DK, t) + 1e-6f);
        BARRIER();

        float b = xr[2 * kd + 2 * vd + h], a = xr[2 * kd + 2 * vd + n_vh + h];
        float beta = 1.0f / (1.0f + exp_(-b));
        float sp = a + dth;
        sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;
        float decay = exp_(Ah * sp);
#pragma unroll
        for (uint i = 0; i < 32; i++) st[i] *= decay;

        // Hand off each 64-key dot halfway through, preserving delta_rows_q8_v's accumulation order.
        int second = (t & 32) != 0;
        if (!second) {
            float s = 0.0f;
#pragma unroll
            for (uint i = 0; i < 32; i++) s += st[i] * ks[k0 + i];
            red[t] = s;
        }
        BARRIER();
        if (second) {
            float s = red[t - 32];
#pragma unroll
            for (uint i = 0; i < 32; i++) s += st[i] * ks[k0 + i];
            red[t] = s;
        }
        BARRIER();
        float delta = (xr[2 * kd + h * DV + vi] - (red[col + 32] + red[col + 96])) * beta;
        BARRIER();
#pragma unroll
        for (uint i = 0; i < 32; i++) st[i] += ks[k0 + i] * delta;

        if (emit) {
            if (!second) {
                float s = 0.0f;
#pragma unroll
                for (uint i = 0; i < 32; i++) s += st[i] * qs[k0 + i];
                red[t] = s;
            }
            BARRIER();
            if (second) {
                float s = red[t - 32];
#pragma unroll
                for (uint i = 0; i < 32; i++) s += st[i] * qs[k0 + i];
                red[t] = s;
            }
            BARRIER();
            if (t < 32) out[(ulong)r * vd + h * DV + vi] = red[col + 32] + red[col + 96];
            BARRIER();
        }

        int store = r + 1 == keep, round = r + 1 < rows;
        if (store || round) {
            for (uint p = 0; p < DK; p += 32) {
                if (k0 == p) {
#pragma unroll
                    for (uint i = 0; i < 32; i++) tile[i * 33 + col] = st[i];
                }
                BARRIER();
                if (t < 32) {
                    local float* vals = tile + t * 33;
                    float m = 0.0f;
                    for (uint i = 0; i < 32; i++) m = __builtin_fmaxf(m, __builtin_fabsf(vals[i]));
                    float inv = s8_inv(m), scale = m * (1.0f / 127.0f);
                    global uint* dst = (global uint*)(S8 + (p + t) * DV + col0);
                    for (uint w = 0; w < 8; w++) {
                        uint word = 0;
                        for (uint j = 0; j < 4; j++) {
                            uint i = w * 4 + j;
                            int code = (int)__builtin_fminf(__builtin_fmaxf(__builtin_rintf(vals[i] * inv), -127.0f), 127.0f);
                            word |= ((uint)code & 255u) << (8 * j);
                            if (round) vals[i] = (float)code * scale;
                        }
                        if (store) dst[w] = word;
                    }
                    if (store) ((global float*)(S8 + DK * DV))[(p + t) * (DV / 32) + col_group] = scale;
                }
                BARRIER();
                if (round && k0 == p) {
#pragma unroll
                    for (uint i = 0; i < 32; i++) st[i] = tile[i * 33 + col];
                }
                BARRIER();
            }
        }
    }
}

// One group per 32 output columns; delta_rows_norm finishes each whole head.
// A verify pass stores only its first row but rounds the carried state between all rows.
kernel __attribute__((reqd_work_group_size(S8_DECODE_THREADS, 1, 1)))
void delta_rows_q8_decode(global const float* x, global const float* A, global const float* dt_bias, global char* S_all,
                         global float* out, uint n_kh, uint n_vh, uint ldx, uint rows) {
    S8_DECODE_LOCAL;
    delta_q8_decode(x, A, dt_bias, S_all, out, n_kh, n_vh, ldx, rows, 1, GID, qs, ks, red, tile, 1);
}

// conv_silu_rows (prefill.h) without storing the state; raw [rows][n] keeps each row's input for conv_commit_n
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void conv_silu_rows_v(global float* x, global const float* w, global const float* state, uint n, uint ldx, uint rows,
                      global float* raw) {
    uint c = GID * 256 + LID;
    if (c >= n) return;
    global const float* s = state + 3 * (ulong)c;
    global const float* wc = w + 4 * (ulong)c;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float s0 = s[0], s1 = s[1], s2 = s[2];
    for (uint t = 0; t < rows; t++) {
        global float* xt = x + (ulong)t * ldx + c;
        float v = *xt;
        raw[(ulong)t * n + c] = v;
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * v;
        s0 = s1;
        s1 = s2;
        s2 = v;
        *xt = y / (1.0f + exp_(-y));
    }
}

static inline void conv_commit_channel(global float* state, global const float* raw, uint n, uint count, uint c) {
    if (c >= n) return;
    global float* s = state + 3 * (ulong)c;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    for (uint t = 0; t < count; t++) {
        s0 = s1;
        s1 = s2;
        s2 = raw[(ulong)t * n + c];
    }
    s[0] = s0;
    s[1] = s1;
    s[2] = s2;
}

// The conv state moved forward by the first `count` rows of raw (conv_silu_rows_v's)
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void conv_commit_n(global float* state, global const float* raw, uint n, uint count) {
    conv_commit_channel(state, raw, n, count, GID * 256 + LID);
}

// Each layer's groups also advance disjoint conv channels; neither state update reads the other.
// tab: (conv state, delta state, A, dt_bias) per recurrent layer.
kernel __attribute__((reqd_work_group_size(S8_DECODE_THREADS, 1, 1)))
void recurrent_commit_q8_all(global const ulong* tab, global const float* raw, global const float* xs, uint cn,
                             uint n_kh, uint n_vh, uint ldx, uint capacity, uint count) {
    S8_DECODE_LOCAL;
    uint groups = n_vh * S8_DECODE_SHARDS, li = GID / groups, grp = GID % groups;
    tab += 4 * li;
    delta_q8_decode(xs + (ulong)li * capacity * ldx, (global const float*)tab[2], (global const float*)tab[3],
                    (global char*)tab[1], 0, n_kh, n_vh, ldx, count, count, grp, qs, ks, red, tile, 0);
    global const float* rw = raw + (ulong)li * capacity * cn;
    for (uint c = grp * S8_DECODE_THREADS + LID; c < cn; c += groups * S8_DECODE_THREADS)
        conv_commit_channel((global float*)tab[0], rw, cn, count, c);
}

// ---- reference ternary products on the "t1" layout (pc/convert_27b.py LAYOUT_T1) --------------------------------
// The blocks of 128 weights as the file has them (24 bytes of 5 trits, 2 bytes of 4 trits, fp16 scale: 7 dwords),
// dword k of block b of row r of a tile of 64 rows at ((tile * nb + b) * 7 + k) * 64 + r. Trit n of a byte q (n = 0
// the most significant): ((q * 3^n) & 255) * 3 >> 8, 0 / 1 / 2 = -1 / 0 / +1. Weight order in the block: qs byte m
// (m < 16) holds weights m + 16 n; qs byte 16 + m (m < 8) weights 80 + m + 8 n; qh byte h weights 120 + h + 2 n.
// One group per tile and token: 4 waves split the blocks, lane = row. Y[t * ldy + row] (+)= W X[t * ldx ..].
static float t1_block(global const uint* w, ulong base, uint lane, global const float* x) {
    uint d[7];
    for (uint k = 0; k < 7; k++) d[k] = w[(base + k) * 64 + lane];
    const uint pw[5] = {1, 3, 9, 27, 81};
    float acc = 0.0f;
    for (uint m = 0; m < 16; m++) {
        uint q = (d[m >> 2] >> (8 * (m & 3))) & 255;
        for (uint n = 0; n < 5; n++) acc += (float)((int)((((q * pw[n]) & 255) * 3) >> 8) - 1) * x[m + 16 * n];
    }
    for (uint m = 0; m < 8; m++) {
        uint q = (d[(16 + m) >> 2] >> (8 * ((16 + m) & 3))) & 255;
        for (uint n = 0; n < 5; n++) acc += (float)((int)((((q * pw[n]) & 255) * 3) >> 8) - 1) * x[80 + m + 8 * n];
    }
    for (uint h = 0; h < 2; h++) {
        uint q = (d[6] >> (8 * h)) & 255;
        for (uint n = 0; n < 4; n++) acc += (float)((int)((((q * pw[n]) & 255) * 3) >> 8) - 1) * x[120 + h + 2 * n];
    }
    union { ushort u; half_t h; } hd = {(ushort)(d[6] >> 16)};
    return acc * (float)hd.h;
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void t1_mm_ref(global const uint* w, global const uint* sc, global const float* X, global float* Y, uint cols,
               uint rows, uint n, uint acc, uint ldx, uint ldy) {
    local float red[256];
    uint ntile = rows >> 6, tile = GID % ntile, tk = GID / ntile, lane = LID & 63, part = LID >> 6;
    uint nb = cols >> 7;
    global const float* x = X + (ulong)tk * ldx;
    float s = 0.0f;
    for (uint b = part; b < nb; b += 4) s += t1_block(w, ((ulong)tile * nb + b) * 7, lane, x + (b << 7));
    red[LID] = s;
    BARRIER();
    if (part == 0) {
        float v = red[lane] + red[64 + lane] + red[128 + lane] + red[192 + lane];
        global float* y = Y + (ulong)tk * ldy + (tile << 6) + lane;
        *y = acc ? *y + v : v;
    }
    (void)sc;
    (void)n;
}

// (GQA 6 and the smaller caches: attn_long.h, through attn_tq.h; the engine asks engine_attn.inc attn_long_ok)
