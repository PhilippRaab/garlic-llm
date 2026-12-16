// 128 rows x 16 tokens per group. Two pairs of waves take alternate K blocks.
// Each half wave computes 32 disjoint 4-row x 4-token microtiles, with packed int24 MADs
// updating two rows at once. Keep weights packed in LDS and unpack one word at a time.
#ifdef __AMDGCN__
#define GEMM_MAD(a, p, x) __asm__("v_mad_i32_i24 %0, %1, %2, %0" : "+v"(a) : "v"(p), "v"(x))
#else
#define GEMM_MAD(a, p, x) ((a) = as_int(as_uint(a) + (p) * as_uint(x)))
#endif

typedef int gemm_int2 __attribute__((ext_vector_type(2)));

static inline void gemm_dot(local const int* xb, uint j, uint p0, uint p1, gemm_int2 dot[4]) {
    _Pragma("unroll") for (uint t = 0; t < 4; t++) {
        int x = xb[t * 32 + j];
        GEMM_MAD(dot[t].x, p0, x);
        GEMM_MAD(dot[t].y, p1, x);
    }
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

static inline __attribute__((always_inline))
void swar_gemm16(global const uint* restrict w, global const half2v* restrict sc,
                 global const int* restrict x8, global const float* restrict dx,
                 global const int* restrict init, global float* restrict y,
                 uint cols, uint rows, uint acc, local SwarGemmTile* lds, uint bits) {
    uint nb = cols / 32, tile = GID % (rows / 128), t0 = GID / (rows / 128) * 16;
    uint kpart = LID >> 7, load = LID & 127;
    uint r = LID & 31, token = (LID >> 5 & 3) * 4;
    local SwarGemmSlab* slab = lds->k + kpart;
    float4v out[4] = {0};
    for (uint b0 = 0; b0 < nb; b0 += 2) {
        uint b = b0 + kpart;
        ulong block = (ulong)tile * nb + b;
        // Every lane loads a contiguous activation vector. The weights go into
        // word-major LDS so that each half wave reads a distinct bank per lane.
        uint xt = t0 + load / 8;
        int4v xv = ((global const int4v*)(x8 + (ulong)xt * cols + b * 32))[load & 7];
        slab->x[load] = xv;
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
        gemm_int2 dot[4];
        _Pragma("unroll") for (uint t = 0; t < 4; t++)
            dot[t] = (gemm_int2)(slab->init[token + t] >> (4 - bits));
        local const int* xb = (local const int*)slab->x + token * 32;
        const uint per_word = bits == 4 ? 4 : 5;
        const uint mask = bits == 4 ? 0x000f000fu : 0x00070007u;
        _Pragma("nounroll") for (uint i = 0; i < (bits == 4 ? 8u : 6u); i++) {
            uint q0 = slab->w[i * 64 + r], q1 = slab->w[i * 64 + r + 32];
            _Pragma("unroll") for (uint j = 0; j < per_word; j++)
                gemm_dot(xb, i * per_word + j, (q0 >> (bits * j)) & mask, (q1 >> (bits * j)) & mask, dot);
        }
        if (bits == 3) {
            _Pragma("unroll") for (uint i = 0; i < 2; i++) {
                uint at = i * 192 + r;
                uint p0 = ((slab->w[at] >> 15) & 0x00010001u) |
                          ((slab->w[at + 64] >> 14) & 0x00020002u) |
                          ((slab->w[at + 128] >> 13) & 0x00040004u);
                uint p1 = ((slab->w[at + 32] >> 15) & 0x00010001u) |
                          ((slab->w[at + 96] >> 14) & 0x00020002u) |
                          ((slab->w[at + 160] >> 13) & 0x00040004u);
                gemm_dot(xb, 30 + i, p0, p1, dot);
            }
        }
        half2v d0 = slab->sc[r], d1 = slab->sc[r + 32];
        float4v scales = (float4v)((float)d0.x, (float)d1.x, (float)d0.y, (float)d1.y);
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            gemm_int2 lo = (dot[t] << 16) >> 16, hi = dot[t] - lo;
            float4v p = (float4v)((float)lo.x, (float)lo.y, (float)hi.x, (float)hi.y);
            out[t] += p * (scales * slab->dx[token + t]);
        }
        BARRIER();
    }
    // Reuse the K slabs for the two partials. kpart 0 reads the other partial
    // and writes the final tile; its own partial stays in registers.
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
        _Pragma("unroll") for (uint t = 0; t < 4; t++) {
            uint at = (token + t) * 128 + r;
            global float* dst = y + (ulong)(t0 + token + t) * rows + tile * 128 + r;
            float4v part = (float4v)(lds->reduce[at], lds->reduce[at + 32], lds->reduce[at + 64], lds->reduce[at + 96]);
            float4v v = (out[t] + part) * (float4v)(1.0f, 1.0f, 1.0f / 65536.0f, 1.0f / 65536.0f);
            if (acc) v += (float4v)(dst[0], dst[32], dst[64], dst[96]);
            dst[0] = v.x;
            dst[32] = v.y;
            dst[64] = v.z;
            dst[96] = v.w;
        }
    }
}

#define SWAR_GEMM_KERNEL(NAME, BITS)                                                                                \
    kernel __attribute__((reqd_work_group_size(256, 1, 1)))                                                          \
    void NAME(global const uint* restrict w, global const half2v* restrict sc, global const int* restrict x8,        \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,            \
              uint cols, uint rows, uint acc, global const uint* gate) {                                            \
        local SwarGemmTile lds;                                                                                     \
        if (gate && *gate) return;                                                                                  \
        swar_gemm16(w, sc, x8, dx, init, y, cols, rows, acc, &lds, BITS);                                            \
    }
SWAR_GEMM_KERNEL(swar_gemm16_q4s, 4)
SWAR_GEMM_KERNEL(swar_gemm16_q3s, 3)
