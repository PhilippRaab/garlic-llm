// ---- Long contexts over the TurboQuant cache: one wave per kv head, chunk of positions and rows x q heads --------
// Included at the end of attn_tq.h. attn_part_tq + attn_combine_tq take, per q row, a group of 256 threads per 64
// positions: two groups per compute unit (the LDS they take), 18 barriers each, every 4-bit index looked up again
// for each row, and a merge that reads its blocks one after the other (469 dependent loads at 30K). Here the same
// attention:
//   - one wave (64 threads: BARRIER is only a fence) per kv head, chunk of `tpc` tiles of 64 positions, and group
//     of NR rows x NH q heads of that kv head: each index of K and V becomes its level once for all NR * NH vectors
//     (the rows of a verification or of a prompt batch, the q heads that share the kv head);
//   - scores: lane = position, the 256 dims in order, q from scalar registers (the same in every lane), so a level
//     feeds NR * NH multiply-adds with no LDS read of q; the K words requested four ahead; each block of 64 dims
//     summed on its own as in attn_part_tq (its scores to the bit);
//   - softmax online over the chunk. The running max m (one per vector, in a scalar register) only moves when a
//     score passes it by more than 5.5, so exp(score - m) <= 245 and most tiles need no reduction across lanes.
//     The sum of the weights is kept a quarter per lane: lane 4 j + k adds positions 16 k .. 16 k + 15 of vector j;
//   - values: lane = 4 dims (a 16-bit word of indices, requested four positions ahead), the weights of two
//     positions per 64-bit LDS read;
//   - each wave leaves, per vector, its unnormalised output, m and the sum; attn_merge_tq merges the chunks of a
//     (row, q head) with all their loads in flight together, then rotates back.
// The same quantities as attn_part_tq, summed in another order (and m moved lazily): equal within float rounding.
// part: outputs [slot][256], then m [n_heads * TQ_MAX_BLOCKS], then sums [n_heads * TQ_MAX_BLOCKS], with slot =
// (row * n_heads + q head) * nch + chunk: nrows * nch <= TQ_MAX_BLOCKS and nch <= 256 (the engine picks tpc so).

#define ATTN_TQ_GQA_MAX 6                   // q heads per kv head these kernels take (the 27B's 6; a
                                            // shader file that includes attn_tq.h may test it)
#define ATQ_MAXV 16                         // vectors per wave at most (NR * NH)
#define ATQ_BIG 1.0e30f
#ifdef ATQ_SLACK_OVERRIDE
#define ATQ_SLACK ATQ_SLACK_OVERRIDE
#else
#define ATQ_SLACK 5.5f                      // the max moves when a score passes it by this (e^5.5 = 245)
#endif
typedef float atq_f2 __attribute__((ext_vector_type(2)));
typedef float atq_f4 __attribute__((ext_vector_type(4)));

// a value equal in every lane, to a scalar register
#ifdef __AMDGCN__
#define ATQ_UF(x) __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, (x))))
#define ATQ_UI(x) ((uint)__builtin_amdgcn_readfirstlane((int)(x)))
#else
#define ATQ_UF(x) (x)
#define ATQ_UI(x) (x)
#endif
#ifdef __AMDGCN__
#define ATQ_EXP2(x) __builtin_exp2f(x)       // v_exp_f32, as exp_ in common.h
#else
#define ATQ_EXP2(x) exp2(x)                  // (other OpenCL devices: the full-precision one)
#endif
// bits sh .. sh + 31 of hi:lo (v_alignbit_b32)
#ifdef __AMDGCN__
#define ATQ_ALIGN(hi, lo, sh) __builtin_amdgcn_alignbit((hi), (lo), (sh))
#else
#define ATQ_ALIGN(hi, lo, sh) ((uint)((((ulong)(hi) << 32) | (lo)) >> (sh)))
#endif
// 1, but the compiler cannot know it: `if (ATQ_OPAQUE())` puts code in a block of its own, so that the q loads of
// different groups of dims are not gathered into one wider load (more scalar registers than there are)
#ifdef __AMDGCN__
static inline uint atq_opaque(void) {
    uint o;
    __asm__ volatile("s_mov_b32 %0, 1" : "=s"(o));
    return o;
}
#define ATQ_OPAQUE() atq_opaque()
#else
#define ATQ_OPAQUE() 1u
#endif

// The cache formats (KB, VB bits per index of k, v), per position and kv head:
//   k: KW = 8 * KB words, dim d at bit KB * d of the position's string; layout [n_kv][KW][TQ_SEQ] as attn_tq.h,
//      then the scales [n_kv][TQ_SEQ];
//   v: VBY = 32 * VB bytes, dim d at bit VB * d; layout [TQ_SEQ][n_kv][VBY], then the scales [TQ_SEQ][n_kv].
// 4/4 is attn_tq.h's cache (its 40-word table: v uses the k levels); 3/3 and 2/3 take the 72-word table of
// pc/turboquant.py table_words_kv: [0, 16) k levels, [16, 31) k boundaries, [32, 40) signs, [40, 56) v levels,
// [56, 71) v boundaries.
#define ATQ_KW(kb) (8 * (kb))
#define ATQ_VBY(vb) (32 * (vb))
#define ATQ_VLEV(kb, vb) ((kb) == 4 && (vb) == 4 ? 0 : 40)
#define ATQ_VBND(kb, vb) ((kb) == 4 && (vb) == 4 ? 16 : 56)   // where the v boundaries are
// Windowed layers (kernels *w_*, only with ATQ_WINDOW_KERNELS defined before attn_tq.h): the blocks of the cache hold
// `seq` positions (a runtime argument) instead of TQ_SEQ, position p in block p / seq, `split` bytes apart, at p % seq
// in it; split 0 makes one block a ring (p and p + seq share a place). Row q sees the keys q - win < p <= q (win 0:
// all of them). seq a multiple of 64; a ring needs seq >= win + the rows of a call.
#define ATQ_AT(c, p) ((global void*)((global uchar*)(c) + (ulong)((p) / SQ) * split))

// max of one value per lane over the 64 lanes of a one-wave group
static inline float atq_wmax(local float* red, float x) {
    uint t = LID;
    red[t] = x;
    BARRIER();
    for (uint s = 32; s > 0; s >>= 1) {
        if (t < s) red[t] = __builtin_fmaxf(red[t], red[t + s]);
        BARRIER();
    }
    float r = red[0];
    BARRIER();
    return r;
}

// atq_body (and, with ATQ_WINDOW_KERNELS, atq_body_w): attn_long_body.h
#define ATQ_BODY_WIN 0
#include "attn_long_body.h"
#undef ATQ_BODY_WIN
#ifdef ATQ_WINDOW_KERNELS
#define ATQ_BODY_WIN 1
#include "attn_long_body.h"
#undef ATQ_BODY_WIN
#endif

#define ATQ_KERNEL(NAME, NR, NH, KB, VB)                                                                             \
    kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(                                                \
        global const float* restrict q, uint ldq, global const uint* restrict kcache,                                \
        global const uchar* restrict vcache, global float* restrict part, global const float* restrict tq, uint pos, \
        uint nrows, uint n_heads, uint n_kv, float scale, ulong split, uint tpc, uint nch) {                         \
        local float cb[32 + ATQ_MAXV];      /* k, v levels, then the rescale factors */                              \
        local float wt[ATQ_MAXV * ATT_BLOCK];                                                                        \
        local float red[ATT_BLOCK];                                                                                  \
        local int flag[1];                                                                                           \
        atq_body(NR, NH, KB, VB, cb, wt, red, flag, q, ldq, kcache, vcache, part, tq, pos, nrows, n_heads, n_kv,     \
                 scale, split, tpc, nch);                                                                            \
    }
// 4-bit k and v (attn_tq.h's cache)
ATQ_KERNEL(attn_tq_r1h4, 1, 4, 4, 4)   // Qwen3.5-9B (4 q heads per kv head): one row,
ATQ_KERNEL(attn_tq_r2h4, 2, 4, 4, 4)   // two,
ATQ_KERNEL(attn_tq_r3h4, 3, 4, 4, 4)   // the three rows of a verification
#ifdef ATQ_9B_WIDE
ATQ_KERNEL(attn_tq_r4h4, 4, 4, 4, 4)
#endif
ATQ_KERNEL(attn_tq_r1h6, 1, 6, 4, 4)   // the 27B (6 q heads per kv head): one row,
ATQ_KERNEL(attn_tq_r2h6, 2, 6, 4, 4)   // two,
ATQ_KERNEL(attn_tq_r3h3, 3, 3, 4, 4)   // three rows, half the heads per wave
#ifndef ATQ_NO_SMALL_CACHES
// 3-bit k and v, and 2-bit k with 3-bit v (smaller caches, for the 27B; written by qk_rope_cache_tq33 / _tq23)
ATQ_KERNEL(attn_tq33_r1h4, 1, 4, 3, 3)
ATQ_KERNEL(attn_tq33_r3h4, 3, 4, 3, 3)
ATQ_KERNEL(attn_tq33_r1h6, 1, 6, 3, 3)
ATQ_KERNEL(attn_tq33_r3h3, 3, 3, 3, 3)
ATQ_KERNEL(attn_tq23_r1h4, 1, 4, 2, 3)
ATQ_KERNEL(attn_tq23_r3h4, 3, 4, 2, 3)
ATQ_KERNEL(attn_tq23_r1h6, 1, 6, 2, 3)
ATQ_KERNEL(attn_tq23_r3h3, 3, 3, 2, 3)
#endif
#ifdef ATQ_WINDOW_KERNELS
// windowed layers of the 27B (6 q heads per kv head): blocks of `seq` positions or a ring, a window of `win`
#define ATQ_KERNEL_W(NAME, NR, NH, KB, VB)                                                                           \
    kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(                                                \
        global const float* restrict q, uint ldq, global const uint* restrict kcache,                                \
        global const uchar* restrict vcache, global float* restrict part, global const float* restrict tq, uint pos, \
        uint nrows, uint n_heads, uint n_kv, float scale, ulong split, uint tpc, uint nch, uint seq, uint win) {     \
        local float cb[32 + ATQ_MAXV];                                                                               \
        local float wt[ATQ_MAXV * ATT_BLOCK];                                                                        \
        local float red[ATT_BLOCK];                                                                                  \
        local int flag[1];                                                                                           \
        atq_body_w(NR, NH, KB, VB, cb, wt, red, flag, q, ldq, kcache, vcache, part, tq, pos, nrows, n_heads, n_kv,   \
                   scale, split, tpc, nch, seq, win);                                                                \
    }
ATQ_KERNEL_W(attn_tqw_r1h6, 1, 6, 4, 4)
ATQ_KERNEL_W(attn_tqw_r2h6, 2, 6, 4, 4)
ATQ_KERNEL_W(attn_tqw_r3h3, 3, 3, 4, 4)
ATQ_KERNEL_W(attn_tq33w_r1h6, 1, 6, 3, 3)
ATQ_KERNEL_W(attn_tq33w_r2h6, 2, 6, 3, 3)
ATQ_KERNEL_W(attn_tq33w_r3h3, 3, 3, 3, 3)
ATQ_KERNEL_W(attn_tq23w_r1h6, 1, 6, 2, 3)
ATQ_KERNEL_W(attn_tq23w_r2h6, 2, 6, 2, 3)
ATQ_KERNEL_W(attn_tq23w_r3h3, 3, 3, 2, 3)
#endif

// RoPE without the [positions][ROPE_DIM] table (the windowed writers): f is frequency i's turns per position as a
// 64-bit fraction, round(theta^(-2 i / ROPE_DIM) / (2 pi) * 2^64) (engine_attn.inc attn_long_rope). pos * f in 64-bit
// integers is the angle in turns with the whole turns dropped, exact to ~1e-13 turn as the engine's double; then cos
// and sin by polynomials within an eighth of a turn: within 1-2 ulp of the engine's table ((float)cos of a double).
static inline void atq_rope(ulong f, uint pos, float* c, float* s) {
    ulong t = (ulong)pos * f;            // the angle, in turns (fraction)
    uint quad = (uint)(t >> 62);         // its quarter of the turn
    ulong r = t << 2;                    // where in that quarter, as a fraction
    int refl = (int)(r >> 63);           // past its middle: measured from its end (cos and sin swap)
    ulong d = refl ? 0 - r : r;          // <= 1/2 of the quarter
    float a = (float)(uint)(d >> 32) * 2.3283064365386963e-10f * 1.5707963267948966f;   // radians, <= pi / 4
    float a2 = a * a;
    float sn = a * (1.0f + a2 * (-1.6666667e-1f + a2 * (8.3333333e-3f + a2 * (-1.9841270e-4f + a2 * 2.7557319e-6f))));
    float cs = 1.0f + a2 * (-0.5f + a2 * (4.1666667e-2f + a2 * (-1.3888889e-3f + a2 * (2.4801587e-5f +
                                                                                       a2 * -2.7557319e-7f))));
    if (refl) {
        float x = sn;
        sn = cs, cs = x;
    }
    *c = quad == 0 ? cs : quad == 1 ? -sn : quad == 2 ? -cs : sn;
    *s = quad == 0 ? sn : quad == 1 ? cs : quad == 2 ? -sn : -cs;
}

// ---- the cache of the 3/3 and 2/3 formats -------------------------------------------------------------------
// qk_rope_cache_tq33_rows / _tq23_rows: qk_rope_cache_tq_rows (verify.h) with KB-bit k and VB-bit v indices, the
// same arithmetic up to the indices (norm, RoPE, rotation, |x'|). Group = row * (n_heads + 2 n_kv) + head; row r is
// qkv + r * ld at position pos + r (one row: the decoding step and the prompt). tq: the 72-word table (the 40 of
// attn_tq.h for the windowed 4/4 writer).
static inline __attribute__((always_inline)) void atq_qk_body(const uint KB, const uint VB, const uint WIN,
        local float* red, local float* hv, local uint* cd, uint g, global float* qkv, global const float* q_norm,
        global const float* k_norm, global const float* rope, global uint* kcache, global uchar* vcache,
        global const float* restrict tq, uint pos, uint n_heads, uint n_kv, float eps, ulong split, uint seq) {
    global const uint* restrict sign = (global const uint*)tq + 32;
    const uint SQ = WIN ? seq : TQ_SEQ;   // positions per block of the cache (RoPE takes the position itself)
    uint j = LID, lp = pos % SQ;          // position within its block of the cache
    kcache = (global uint*)ATQ_AT(kcache, pos);
    vcache = (global uchar*)ATQ_AT(vcache, pos);
    float x[4];
    int is_v = g >= n_heads + n_kv;
    global float* h = qkv + g * TQ_D;
    float ss = 0.0f;
    for (uint m = 0; m < 4; m++) {
        x[m] = h[j + 64 * m];
        ss += x[m] * x[m];
    }
    if (!is_v) {   // RMS norm + RoPE (rotate-half on dims [0, ROPE_DIM)), as attn.h
        red[j] = ss;
        BARRIER();
        for (uint s = 32; s > 0; s >>= 1) {
            if (j < s) red[j] += red[j + s];
            BARRIER();
        }
        float r = rsq(red[0] / (float)TQ_D + eps);
        global const float* w = g < n_heads ? q_norm : k_norm;
        for (uint m = 0; m < 4; m++) {
            x[m] *= r * w[j + 64 * m];
            hv[j + 64 * m] = x[m];
        }
        BARRIER();
        const uint rh = ROPE_DIM / 2;
        global const float* rp = rope + (ulong)pos * ROPE_DIM;
        if (WIN) {   // (the windowed writers: cos and sin worked out here, `rope` = the frequencies, see atq_rope)
            if (j < rh) {
                float c, s;
                atq_rope(((global const ulong*)rope)[j], pos, &c, &s);
                red[j] = c, red[rh + j] = s;
            }
            BARRIER();
        }
        for (uint m = 0; m < 4; m++) {
            uint i = j + 64 * m;
            if (i < ROPE_DIM) {
                float c = WIN ? red[i % rh] : rp[i % rh], s = WIN ? red[rh + i % rh] : rp[rh + i % rh];
                x[m] = i < rh ? x[m] * c - hv[i + rh] * s : x[m] * c + hv[i - rh] * s;
            }
        }
        BARRIER();
    }
    tq_rotate64(hv, x, j, sign);
    for (uint m = 0; m < 4; m++) x[m] *= 0.0625f;
    if (g < n_heads) {
        for (uint m = 0; m < 4; m++) h[j + 64 * m] = x[m];
        return;
    }
    // |x'| over the group, then the indices: the number of boundaries below (k's at tq + 16, v's at tq + 56)
    ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    red[j] = ss;
    BARRIER();
    for (uint s = 32; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        BARRIER();
    }
    float norm = __builtin_sqrtf(red[0]);
    float inv = norm > 0.0f ? 16.0f / norm : 0.0f;
    const uint B = is_v ? VB : KB;
    global const float* restrict bnd = tq + (is_v ? ATQ_VBND(KB, VB) : 16);
    for (uint m = 0; m < 4; m++) {
        float t = x[m] * inv;
        uint c = 0;
        for (uint k = 0; k < (1u << B) - 1; k++) c += t > bnd[k] ? 1u : 0u;
        cd[j + 64 * m] = c;
    }
    BARRIER();
    // word j of the position's string: bits 32 j .. 32 j + 31, dim d at bit B * d
    if (j < 8 * B) {
        uint wd = 0;
        for (uint b = 0; b < 32; b++) {
            uint bit = 32 * j + b;
            wd |= (cd[bit / B] >> (bit % B) & 1u) << b;
        }
        if (!is_v) kcache[((ulong)(g - n_heads) * ATQ_KW(KB) + j) * SQ + lp] = wd;
        else ((global uint*)(vcache + ((ulong)lp * n_kv + g - n_heads - n_kv) * ATQ_VBY(VB)))[j] = wd;
    }
    if (j == 0) {
        if (!is_v) ((global float*)(kcache + (ulong)n_kv * ATQ_KW(KB) * SQ))[(ulong)(g - n_heads) * SQ + lp] =
                norm * 0.0625f;
        else ((global float*)(vcache + (ulong)SQ * n_kv * ATQ_VBY(VB)))[(ulong)lp * n_kv + g - n_heads - n_kv] =
                norm * 0.0625f;
    }
}

#define ATQ_QK_KERNEL(NAME, KB, VB)                                                                                   \
    kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(                                                \
        global float* qkv, uint ld, global const float* q_norm, global const float* k_norm, global const float* rope, \
        global uint* kcache, global uchar* vcache, global const float* restrict tq, uint pos, uint n_heads,          \
        uint n_kv, float eps, ulong split) {                                                                         \
        local float red[64];                                                                                         \
        local float hv[TQ_D];                                                                                        \
        local uint cd[TQ_D];                                                                                         \
        uint G = n_heads + 2 * n_kv, r = GID / G;                                                                    \
        atq_qk_body(KB, VB, 0, red, hv, cd, GID % G, qkv + (ulong)r * ld, q_norm, k_norm, rope, kcache, vcache, tq,  \
                    pos + r, n_heads, n_kv, eps, split, 0);                                                          \
    }
#ifndef ATQ_NO_SMALL_CACHES
ATQ_QK_KERNEL(qk_rope_cache_tq33_rows, 3, 3)
ATQ_QK_KERNEL(qk_rope_cache_tq23_rows, 2, 3)
#endif
#ifdef ATQ_WINDOW_KERNELS
// the cache of the windowed layers: blocks of `seq` positions or a ring (split 0); 4/4 takes attn_tq.h's 40 words;
// `rope` is the ROPE_DIM / 2 frequencies of atq_rope (64-bit fractions), not the table
#define ATQ_QK_KERNEL_W(NAME, KB, VB)                                                                                \
    kernel __attribute__((reqd_work_group_size(64, 1, 1))) void NAME(                                                \
        global float* qkv, uint ld, global const float* q_norm, global const float* k_norm, global const float* rope,\
        global uint* kcache, global uchar* vcache, global const float* restrict tq, uint pos, uint n_heads,          \
        uint n_kv, float eps, ulong split, uint seq) {                                                               \
        local float red[64];                                                                                         \
        local float hv[TQ_D];                                                                                        \
        local uint cd[TQ_D];                                                                                         \
        uint G = n_heads + 2 * n_kv, r = GID / G;                                                                    \
        atq_qk_body(KB, VB, 1, red, hv, cd, GID % G, qkv + (ulong)r * ld, q_norm, k_norm, rope, kcache, vcache, tq,  \
                    pos + r, n_heads, n_kv, eps, split, seq);                                                        \
    }
ATQ_QK_KERNEL_W(qk_rope_cache_tqw_rows, 4, 4)
ATQ_QK_KERNEL_W(qk_rope_cache_tq33w_rows, 3, 3)
ATQ_QK_KERNEL_W(qk_rope_cache_tq23w_rows, 2, 3)
#endif

// One group of 256 threads per (row, q head): merge its nch chunks, normalise, rotate back (as attn_combine_tq).
// Output row r at out + r * ldo.
kernel __attribute__((reqd_work_group_size(TQ_D, 1, 1)))
void attn_merge_tq(global const float* restrict part, global float* restrict out, uint ldo,
                   global const float* restrict tq, uint n_heads, uint nch) {
    local float red[TQ_D];
    local float al[TQ_D];
    global const uint* restrict sign = (global const uint*)tq + 32;
    uint r = GID / n_heads, h = GID % n_heads, t = LID;
    ulong base = (ulong)(r * n_heads + h) * nch;
    global const float* pm = part + (ulong)n_heads * TQ_MAX_BLOCKS * TQ_D;
    global const float* ps = pm + n_heads * TQ_MAX_BLOCKS;
    float mc = t < nch ? pm[base + t] : -ATQ_BIG;
    float M = group_max(red, mc);
    float a = t < nch ? ATQ_EXP2((mc - M) * LOG2E) : 0.0f;
    float L = group_sum(red, t < nch ? a * ps[base + t] : 0.0f);
    al[t] = a;
    BARRIER();
    global const float* src = part + base * TQ_D + t;
    float o = 0.0f;
#pragma unroll 8
    for (uint k = 0; k < nch; k++) o += al[k] * src[(ulong)k * TQ_D];
    red[t] = o / L;
    BARRIER();
    for (uint st = 1; st < TQ_D; st <<= 1) {
        if (t < TQ_D / 2) {
            uint i = (t / st) * 2 * st + t % st;
            float x = red[i], y = red[i + st];
            red[i] = x + y;
            red[i + st] = x - y;
        }
        BARRIER();
    }
    float y = red[t] * 0.0625f;
    out[(ulong)r * ldo + h * TQ_D + t] = sign[t >> 5] >> (t & 31) & 1 ? -y : y;
}
