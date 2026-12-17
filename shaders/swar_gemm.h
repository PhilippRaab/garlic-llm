// 2D tiled SWAR GEMM kernels for 9B prefill on PS4 Pro Neo (36 CUs, GCN2 Bonaire).
// - swar_gemm16_{q4s,q3s}: 128 rows x 16 tokens per WG, two wave pairs on alternate K blocks.
// - swar_gemm16_r64_q4s: 64 rows x 16 tokens per WG (2x row WGs, 5 waves/SIMD, 0 scratch/yp).
// - swar_gemm16_{s2,s4}_q4s: 128 rows x 16 tokens per WG with K-split = 2 or 4 (partials -> yp + sum_split).
// - swar_gemm32_{q4s,q3s}: 128 rows x 32 tokens per WG (2x weight reuse, double-buffered LDS, no epilogue reduce).
// Each half wave computes 32 disjoint row-pair x 4-token microtiles with packed int24 MADs.
#ifdef __AMDGCN__
#define GEMM_MAD(a, p, x) __asm__("v_mad_i32_i24 %0, %1, %2, %0" : "+v"(a) : "v"(p), "v"(x))
#define GEMM_WAVES_4 __attribute__((amdgpu_waves_per_eu(4, 6)))
#define GEMM_WAVES_5 __attribute__((amdgpu_waves_per_eu(5, 6)))
#else
#define GEMM_MAD(a, p, x) ((a) = as_int(as_uint(a) + (p) * as_uint(x)))
#define GEMM_WAVES_4
#define GEMM_WAVES_5
#endif

typedef int gemm_int2 __attribute__((ext_vector_type(2)));
typedef float gemm_float2 __attribute__((ext_vector_type(2)));

// Pipelined 4-column microtile: two int4v activation loads in flight overlap v_mad_i32_i24 (4 ds_read2_b64).
static inline void gemm_dot4(local const int4v* xb4, uint i, uint p0_0, uint p1_0, uint p0_1, uint p1_1, uint p0_2,
                             uint p1_2, uint p0_3, uint p1_3, gemm_int2 dot[4]) {
    int4v x0 = xb4[i], x1 = xb4[8 + i];
    GEMM_MAD(dot[0].x, p0_0, x0.x); GEMM_MAD(dot[0].y, p1_0, x0.x);
    GEMM_MAD(dot[0].x, p0_1, x0.y); GEMM_MAD(dot[0].y, p1_1, x0.y);
    GEMM_MAD(dot[0].x, p0_2, x0.z); GEMM_MAD(dot[0].y, p1_2, x0.z);
    GEMM_MAD(dot[0].x, p0_3, x0.w); GEMM_MAD(dot[0].y, p1_3, x0.w);
    int4v x2 = xb4[16 + i];
    GEMM_MAD(dot[1].x, p0_0, x1.x); GEMM_MAD(dot[1].y, p1_0, x1.x);
    GEMM_MAD(dot[1].x, p0_1, x1.y); GEMM_MAD(dot[1].y, p1_1, x1.y);
    GEMM_MAD(dot[1].x, p0_2, x1.z); GEMM_MAD(dot[1].y, p1_2, x1.z);
    GEMM_MAD(dot[1].x, p0_3, x1.w); GEMM_MAD(dot[1].y, p1_3, x1.w);
    int4v x3 = xb4[24 + i];
    GEMM_MAD(dot[2].x, p0_0, x2.x); GEMM_MAD(dot[2].y, p1_0, x2.x);
    GEMM_MAD(dot[2].x, p0_1, x2.y); GEMM_MAD(dot[2].y, p1_1, x2.y);
    GEMM_MAD(dot[2].x, p0_2, x2.z); GEMM_MAD(dot[2].y, p1_2, x2.z);
    GEMM_MAD(dot[2].x, p0_3, x2.w); GEMM_MAD(dot[2].y, p1_3, x2.w);
    GEMM_MAD(dot[3].x, p0_0, x3.x); GEMM_MAD(dot[3].y, p1_0, x3.x);
    GEMM_MAD(dot[3].x, p0_1, x3.y); GEMM_MAD(dot[3].y, p1_1, x3.y);
    GEMM_MAD(dot[3].x, p0_2, x3.z); GEMM_MAD(dot[3].y, p1_2, x3.z);
    GEMM_MAD(dot[3].x, p0_3, x3.w); GEMM_MAD(dot[3].y, p1_3, x3.w);
}

static inline void gemm_dot_q4(local const int4v* xb4, uint i, uint q0, uint q1, gemm_int2 dot[4]) {
    gemm_dot4(xb4, i, q0 & 0x000f000fu, q1 & 0x000f000fu, (q0 >> 4) & 0x000f000fu, (q1 >> 4) & 0x000f000fu,
              (q0 >> 8) & 0x000f000fu, (q1 >> 8) & 0x000f000fu, (q0 >> 12) & 0x000f000fu, (q1 >> 12) & 0x000f000fu, dot);
}

// Pipelined q3s microtile: processes 8 groups of 4 columns via gemm_dot4 (ds_read2_b64 activation loads, matching q4s)
// with a nounroll loop so peak VGPRs stay <= 64 (4 waves/SIMD, 0 scratch).
static inline void gemm_dot_q3_block(local const uint* sw, local const int4v* xb4, uint r, gemm_int2 dot[4]) {
    _Pragma("nounroll") for (uint g = 0; g < 7u; g++) {
        uint c0 = 4u * g;
        uint k = (c0 * 13u) >> 6;   // exact c0 / 5 for c0 <= 24
        uint off = c0 - 5u * k;
        uint a0 = sw[k * 64 + r], b0 = sw[k * 64 + r + 32];
        uint a1 = sw[(k + 1u) * 64 + r], b1 = sw[(k + 1u) * 64 + r + 32];
        uint p0[4], p1[4];
        _Pragma("unroll") for (uint u = 0; u < 4u; u++) {
            uint pos = off + u;
            uint hi = pos >= 5u ? 1u : 0u;
            uint sh = 3u * (hi ? pos - 5u : pos);
            p0[u] = ((hi ? a1 : a0) >> sh) & 0x00070007u;
            p1[u] = ((hi ? b1 : b0) >> sh) & 0x00070007u;
        }
        gemm_dot4(xb4, g, p0[0], p1[0], p0[1], p1[1], p0[2], p1[2], p0[3], p1[3], dot);
    }
    uint a0 = sw[0 * 64 + r], b0 = sw[0 * 64 + r + 32];
    uint a1 = sw[1 * 64 + r], b1 = sw[1 * 64 + r + 32];
    uint a2 = sw[2 * 64 + r], b2 = sw[2 * 64 + r + 32];
    uint t0a = ((a0 >> 15) & 0x00010001u) | ((a1 >> 14) & 0x00020002u) | ((a2 >> 13) & 0x00040004u);
    uint t0b = ((b0 >> 15) & 0x00010001u) | ((b1 >> 14) & 0x00020002u) | ((b2 >> 13) & 0x00040004u);
    uint a3 = sw[3 * 64 + r], b3 = sw[3 * 64 + r + 32];
    uint a4 = sw[4 * 64 + r], b4 = sw[4 * 64 + r + 32];
    uint a5 = sw[5 * 64 + r], b5 = sw[5 * 64 + r + 32];
    uint t1a = ((a3 >> 15) & 0x00010001u) | ((a4 >> 14) & 0x00020002u) | ((a5 >> 13) & 0x00040004u);
    uint t1b = ((b3 >> 15) & 0x00010001u) | ((b4 >> 14) & 0x00020002u) | ((b5 >> 13) & 0x00040004u);
    gemm_dot4(xb4, 7u, (a5 >> 9) & 0x00070007u, (b5 >> 9) & 0x00070007u, (a5 >> 12) & 0x00070007u,
              (b5 >> 12) & 0x00070007u, t0a, t0b, t1a, t1b, dot);
}

typedef struct {
    uint w[8 * 64];
    half2v sc[64];
    int4v x[16 * 8];
    int init[16];
    float dx[16];
} SwarGemmSlab;

typedef union {
    SwarGemmSlab k[2];
    float reduce[16 * 128];
} SwarGemmTile;

typedef struct {
    uint w[8 * 32];
    half2v sc[32];
    int4v x[16 * 8];
    int init[16];
    float dx[16];
} SwarGemmR64Slab;

typedef union {
    SwarGemmR64Slab k[2];
    float reduce[16 * 64];
} SwarGemmR64Tile;

typedef struct {
    uint w[8 * 64];
    half2v sc[64];
    int4v x[32 * 8];
    int init[32];
    float dx[32];
} SwarGemm32Slab;

static inline __attribute__((always_inline))
void swar_gemm16(global const uint* restrict w, global const half2v* restrict sc,
                 global const int* restrict x8, global const float* restrict dx,
                 global const int* restrict init, global float* restrict y,
                 uint cols, uint rows, uint acc_or_count, local SwarGemmTile* lds,
                 uint bits, uint split) {
    uint nb = cols / 32;
    uint split_id = split > 1 ? GID % split : 0;
    uint g = split > 1 ? GID / split : GID;
    uint tile = g % (rows / 128), t0 = g / (rows / 128) * 16;
    uint b_start = split > 1 ? (nb / split) * split_id : 0;
    uint b_end = split > 1 ? b_start + (nb / split) : nb;
    uint kpart = LID >> 7, load = LID & 127;
    uint r = LID & 31, token = (LID >> 5 & 3) * 4;
    local SwarGemmSlab* slab = lds->k + kpart;
    float4v out[4] = {0};
    for (uint b0 = b_start; b0 < b_end; b0 += 2) {
        uint b = b0 + kpart;
        ulong block = (ulong)tile * nb + b;
        // Every lane loads a contiguous activation vector. The weights go into
        // word-major LDS so that each half wave reads a distinct bank per lane.
        uint xt = t0 + load / 8;
        slab->x[load] = ((global const int4v*)(x8 + (ulong)xt * cols + b * 32))[load & 7];
        if (load < 64) {
            slab->sc[load] = sc[block * 64 + load];
            if (load < 16) {
                slab->init[load] = init[(t0 + load) * nb + b];
                slab->dx[load] = dx[(t0 + load) * nb + b];
            }
        }
        global const uint* wb = w + block * (bits == 4 ? 512 : 384);
        if (bits == 4 || load < 64) {
            uint4v q = ((global const uint4v*)wb)[load];
            uint at = (load & 63) + (load >> 6) * 256;
            slab->w[at] = q.x;
            slab->w[at + 64] = q.y;
            slab->w[at + 128] = q.z;
            slab->w[at + 192] = q.w;
        } else {
            uint2v q = ((global const uint2v*)(wb + 256))[load - 64];
            slab->w[256 + load - 64] = q.x;
            slab->w[320 + load - 64] = q.y;
        }
        BARRIER();
        int4v initv = ((local const int4v*)slab->init)[token >> 2];
        gemm_int2 dot[4];
        dot[0] = (gemm_int2)(initv.x >> (4 - bits));
        dot[1] = (gemm_int2)(initv.y >> (4 - bits));
        dot[2] = (gemm_int2)(initv.z >> (4 - bits));
        dot[3] = (gemm_int2)(initv.w >> (4 - bits));
        if (bits == 4) {
            local const int4v* xb4 = slab->x + token * 8;
            _Pragma("nounroll") for (uint i = 0; i < 8u; i++) {
                uint q0 = slab->w[i * 64 + r], q1 = slab->w[i * 64 + r + 32];
                gemm_dot_q4(xb4, i, q0, q1, dot);
            }
        } else {
            gemm_dot_q3_block(slab->w, slab->x + token * 8, r, dot);
        }
        half2v d0 = slab->sc[r], d1 = slab->sc[r + 32];
        float4v scales = (float4v)((float)d0.x, (float)d1.x, (float)d0.y, (float)d1.y);
        float4v dxv = ((local const float4v*)slab->dx)[token >> 2];
        float dx_arr[4] = {dxv.x, dxv.y, dxv.z, dxv.w};
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            gemm_int2 lo = (dot[t] << 16) >> 16, hi = dot[t] - lo;
            float4v p = (float4v)((float)lo.x, (float)lo.y, (float)hi.x, (float)hi.y);
            out[t] += p * (scales * dx_arr[t]);
        }
        BARRIER();
    }
    // Reuse the K slabs for the two partials. kpart 0 reads the other partial
    // and writes the final tile (or split partial); its own partial stays in registers.
    if (kpart) {
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            uint at = (token + t) * 128 + r;
            lds->reduce[at] = out[t].x;
            lds->reduce[at + 32] = out[t].y;
            lds->reduce[at + 64] = out[t].z;
            lds->reduce[at + 96] = out[t].w;
        }
    }
    BARRIER();
    if (kpart == 0) {
        ulong base_off = split > 1 ? (ulong)split_id * acc_or_count : 0;
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            uint at = (token + t) * 128 + r;
            global float* dst = y + base_off + (ulong)(t0 + token + t) * rows + tile * 128 + r;
            float4v part = (float4v)(lds->reduce[at], lds->reduce[at + 32], lds->reduce[at + 64], lds->reduce[at + 96]);
            float4v v = (out[t] + part) * (float4v)(1.0f, 1.0f, 1.0f / 65536.0f, 1.0f / 65536.0f);
            if (split == 1 && acc_or_count) v += (float4v)(dst[0], dst[32], dst[64], dst[96]);
            dst[0] = v.x;
            dst[32] = v.y;
            dst[64] = v.z;
            dst[96] = v.w;
        }
    }
}

static inline __attribute__((always_inline))
void swar_gemm32(global const uint* restrict w, global const half2v* restrict sc,
                 global const int* restrict x8, global const float* restrict dx,
                 global const int* restrict init, global float* restrict y,
                 uint cols, uint rows, uint acc_or_count, local SwarGemm32Slab* lds,
                 uint bits, uint split) {
    uint nb = cols / 32;
    uint split_id = split > 1 ? GID % split : 0;
    uint g = split > 1 ? GID / split : GID;
    uint tile = g % (rows / 128), t0 = g / (rows / 128) * 32;
    uint b_start = split > 1 ? (nb / split) * split_id : 0;
    uint b_end = split > 1 ? b_start + (nb / split) : nb;
    uint r = LID & 31, token = (LID >> 5) * 4;
    float4v out[4] = {0};
    for (uint b = b_start; b < b_end; b++) {
        local SwarGemm32Slab* slab = lds + ((b - b_start) & 1);
        ulong block = (ulong)tile * nb + b;
        uint xt = t0 + (LID >> 3);
        slab->x[LID] = ((global const int4v*)(x8 + (ulong)xt * cols + b * 32))[LID & 7];
        if (LID < 128) {
            global const uint* wb = w + block * (bits == 4 ? 512 : 384);
            if (bits == 4 || LID < 64) {
                uint4v q = ((global const uint4v*)wb)[LID];
                uint at = (LID & 63) + (LID >> 6) * 256;
                slab->w[at] = q.x;
                slab->w[at + 64] = q.y;
                slab->w[at + 128] = q.z;
                slab->w[at + 192] = q.w;
            } else {
                uint2v q = ((global const uint2v*)(wb + 256))[LID - 64];
                slab->w[256 + LID - 64] = q.x;
                slab->w[320 + LID - 64] = q.y;
            }
            if (LID < 64) {
                slab->sc[LID] = sc[block * 64 + LID];
                if (LID < 32) {
                    slab->init[LID] = init[(t0 + LID) * nb + b];
                    slab->dx[LID] = dx[(t0 + LID) * nb + b];
                }
            }
        }
        BARRIER();
        int4v initv = ((local const int4v*)slab->init)[token >> 2];
        gemm_int2 dot[4];
        dot[0] = (gemm_int2)(initv.x >> (4 - bits));
        dot[1] = (gemm_int2)(initv.y >> (4 - bits));
        dot[2] = (gemm_int2)(initv.z >> (4 - bits));
        dot[3] = (gemm_int2)(initv.w >> (4 - bits));
        if (bits == 4) {
            local const int4v* xb4 = slab->x + token * 8;
            _Pragma("nounroll") for (uint i = 0; i < 8u; i++) {
                uint q0 = slab->w[i * 64 + r], q1 = slab->w[i * 64 + r + 32];
                gemm_dot_q4(xb4, i, q0, q1, dot);
            }
        } else {
            gemm_dot_q3_block(slab->w, slab->x + token * 8, r, dot);
        }
        half2v d0 = slab->sc[r], d1 = slab->sc[r + 32];
        float4v scales = (float4v)((float)d0.x, (float)d1.x, (float)d0.y, (float)d1.y);
        float4v dxv = ((local const float4v*)slab->dx)[token >> 2];
        float dx_arr[4] = {dxv.x, dxv.y, dxv.z, dxv.w};
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            gemm_int2 lo = (dot[t] << 16) >> 16, hi = dot[t] - lo;
            float4v p = (float4v)((float)lo.x, (float)lo.y, (float)hi.x, (float)hi.y);
            out[t] += p * (scales * dx_arr[t]);
        }
    }
    ulong base_off = split > 1 ? (ulong)split_id * acc_or_count : 0;
    _Pragma("unroll") for (uint t = 0; t < 4; t++) {
        global float* dst = y + base_off + (ulong)(t0 + token + t) * rows + tile * 128 + r;
        float4v v = out[t] * (float4v)(1.0f, 1.0f, 1.0f / 65536.0f, 1.0f / 65536.0f);
        if (split == 1 && acc_or_count) v += (float4v)(dst[0], dst[32], dst[64], dst[96]);
        dst[0] = v.x;
        dst[32] = v.y;
        dst[64] = v.z;
        dst[96] = v.w;
    }
}

kernel __attribute__((reqd_work_group_size(256, 1, 1))) GEMM_WAVES_5
void swar_gemm16_r64_q4s(global const uint* restrict w, global const half2v* restrict sc,
                         global const int* restrict x8, global const float* restrict dx,
                         global const int* restrict init, global float* restrict y,
                         uint cols, uint rows, uint acc, global const uint* gate) {
    local SwarGemmR64Tile lds;
    if (gate && *gate) return;
    uint nb = cols / 32, nrt = rows / 64;
    uint rt = GID % nrt, t0 = (GID / nrt) * 16;
    uint tile = rt >> 1, half_id = rt & 1;
    uint kpart = LID >> 7, load = LID & 127;
    uint r = LID & 31, token = (LID >> 5 & 3) * 4;
    local SwarGemmR64Slab* slab = lds.k + kpart;
    gemm_float2 out[4] = {0};
    for (uint b0 = 0; b0 < nb; b0 += 2) {
        uint b = b0 + kpart;
        ulong block = (ulong)tile * nb + b;
        uint xt = t0 + load / 8;
        slab->x[load] = ((global const int4v*)(x8 + (ulong)xt * cols + b * 32))[load & 7];
        if (load < 64) {
            global const uint4v* wb4 = (global const uint4v*)(w + block * 512);
            uint4v q = wb4[(load >> 5) * 64 + half_id * 32 + (load & 31)];
            uint at = (load & 31) + (load >> 5) * 128;
            slab->w[at] = q.x;
            slab->w[at + 32] = q.y;
            slab->w[at + 64] = q.z;
            slab->w[at + 96] = q.w;
            if (load < 32) {
                slab->sc[load] = sc[block * 64 + half_id * 32 + load];
                if (load < 16) {
                    slab->init[load] = init[(t0 + load) * nb + b];
                    slab->dx[load] = dx[(t0 + load) * nb + b];
                }
            }
        }
        BARRIER();
        int4v initv = ((local const int4v*)slab->init)[token >> 2];
        int dot[4] = {initv.x, initv.y, initv.z, initv.w};
        local const int4v* xb4 = slab->x + token * 8;
        _Pragma("nounroll") for (uint i = 0; i < 8u; i++) {
            uint q0 = slab->w[i * 32 + r];
            uint p0 = q0 & 0x000f000fu;
            uint p1 = (q0 >> 4) & 0x000f000fu;
            uint p2 = (q0 >> 8) & 0x000f000fu;
            uint p3 = (q0 >> 12) & 0x000f000fu;
            _Pragma("unroll") for (uint t = 0; t < 4; t++) {
                int4v xv = xb4[t * 8 + i];
                GEMM_MAD(dot[t], p0, xv.x);
                GEMM_MAD(dot[t], p1, xv.y);
                GEMM_MAD(dot[t], p2, xv.z);
                GEMM_MAD(dot[t], p3, xv.w);
            }
        }
        half2v d0 = slab->sc[r];
        gemm_float2 scales = (gemm_float2)((float)d0.x, (float)d0.y);
        float4v dxv = ((local const float4v*)slab->dx)[token >> 2];
        float dx_arr[4] = {dxv.x, dxv.y, dxv.z, dxv.w};
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            int lo = (dot[t] << 16) >> 16, hi = dot[t] - lo;
            gemm_float2 p = (gemm_float2)((float)lo, (float)hi);
            out[t] += p * (scales * dx_arr[t]);
        }
        BARRIER();
    }
    if (kpart) {
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            uint at = (token + t) * 64 + r;
            lds.reduce[at] = out[t].x;
            lds.reduce[at + 32] = out[t].y;
        }
    }
    BARRIER();
    if (kpart == 0) {
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            uint at = (token + t) * 64 + r;
            global float* dst = y + (ulong)(t0 + token + t) * rows + tile * 128 + half_id * 32 + r;
            gemm_float2 part = (gemm_float2)(lds.reduce[at], lds.reduce[at + 32]);
            gemm_float2 v = (out[t] + part) * (gemm_float2)(1.0f, 1.0f / 65536.0f);
            if (acc) v += (gemm_float2)(dst[0], dst[64]);
            dst[0] = v.x;
            dst[64] = v.y;
        }
    }
}

#define SWAR_GEMM16_KERNEL(NAME, BITS, SPLIT)                                                                       \
    kernel __attribute__((reqd_work_group_size(256, 1, 1))) GEMM_WAVES_4                                            \
    void NAME(global const uint* restrict w, global const half2v* restrict sc, global const int* restrict x8,        \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,            \
              uint cols, uint rows, uint acc, global const uint* gate) {                                            \
        local SwarGemmTile lds;                                                                                     \
        if (gate && *gate) return;                                                                                  \
        swar_gemm16(w, sc, x8, dx, init, y, cols, rows, acc, &lds, BITS, SPLIT);                                    \
    }
SWAR_GEMM16_KERNEL(swar_gemm16_q4s, 4, 1)
SWAR_GEMM16_KERNEL(swar_gemm16_q3s, 3, 1)
SWAR_GEMM16_KERNEL(swar_gemm16_s2_q4s, 4, 2)
SWAR_GEMM16_KERNEL(swar_gemm16_s4_q4s, 4, 4)

#define SWAR_GEMM32_KERNEL(NAME, BITS, SPLIT)                                                                       \
    kernel __attribute__((reqd_work_group_size(256, 1, 1))) GEMM_WAVES_4                                            \
    void NAME(global const uint* restrict w, global const half2v* restrict sc, global const int* restrict x8,        \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,            \
              uint cols, uint rows, uint acc, global const uint* gate) {                                            \
        local SwarGemm32Slab lds[2];                                                                                \
        if (gate && *gate) return;                                                                                  \
        swar_gemm32(w, sc, x8, dx, init, y, cols, rows, acc, lds, BITS, SPLIT);                                     \
    }
SWAR_GEMM32_KERNEL(swar_gemm32_q4s, 4, 1)
SWAR_GEMM32_KERNEL(swar_gemm32_q3s, 3, 1)
SWAR_GEMM32_KERNEL(swar_gemm32_s2_q4s, 4, 2)
SWAR_GEMM32_KERNEL(swar_gemm32_s4_q4s, 4, 4)
SWAR_GEMM32_KERNEL(swar_gemm32_s2_q3s, 3, 2)
