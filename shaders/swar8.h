// The 9B's prompt products with 8 tokens a read of the weights (chat/engine_swar.inc): next to spec.h's kernels for
// 1..4 tokens, the 8-token variants that won one of the 9B's shapes on the console (pc/swar_lotes_ps4.txt); swar_tune
// picks one per shape at start-up. Every token's sums keep the order of spec.h's kernel with the same waves and split,
// so a token's bits are the ones it gets 1 to 4 tokens at a time with that layout.
// Included last by chat_lab.cl, so the kernels before keep their place and bytes in kernels.bin. The study in
// shaders/swar_lotes.cl uses the macros only (SWAR8_NO_KERNELS): it makes the same kernels itself.
#ifndef SWAR8_H
#define SWAR8_H

// spec.h's SWAR_MVS / SWAR3_MVS with the waves' sums gathered R tokens at a time: the LDS holds R tokens instead of N
// (fewer bytes, so more groups fit in a CU), at the cost of one barrier more a round. The loop over the blocks and the
// order of every token's sums (its blocks, then waves 0, 1, ...) are spec.h's, line for line.
#define SWAR_MVS_R(NAME, N, WAVES, SPLIT, R)                                                                          \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                  \
    void NAME(global const uint4v* restrict w, global const half2v* restrict sc, global const int* restrict x8,       \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,             \
              uint cols, uint rows, uint acc, global const uint* gate) {                                              \
        local float part[(WAVES) * 2 * (R) * 64];                                                                     \
        if (gate && *gate) return;                                                                                    \
        uint l = LID & 63, nb = cols / 32;                                                                            \
        uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                                           \
        uint tile = GID / (SPLIT), sp_ = GID % (SPLIT);                                                               \
        global const uint4v* wp = w + (ulong)tile * nb * 128 + l;                                                     \
        global const half2v* sp = sc + (ulong)tile * nb * 64 + l;                                                     \
        float accA[N], accB[N];                                                                                       \
        _Pragma("unroll") for (uint t = 0; t < (N); t++) accA[t] = accB[t] = 0.0f;                                    \
        for (uint b = sp_ * (WAVES) + wv; b < nb; b += (WAVES) * (SPLIT)) {                                           \
            uint4v q0 = wp[(ulong)b * 128], q1 = wp[(ulong)b * 128 + 64];                                             \
            half2v s2 = sp[(ulong)b * 64];                                                                            \
            float dA = (float)s2.x, dB = (float)s2.y;                                                                 \
            uint ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};                                            \
            int p[32];                                                                                                \
            _Pragma("unroll") for (uint k = 0; k < 8; k++) {                                                          \
                p[4 * k] = (int)(ws[k] & 0x000F000Fu);                                                                \
                p[4 * k + 1] = (int)((ws[k] >> 4) & 0x000F000Fu);                                                     \
                p[4 * k + 2] = (int)((ws[k] >> 8) & 0x000F000Fu);                                                     \
                p[4 * k + 3] = (int)((ws[k] >> 12) & 0x000F000Fu);                                                    \
            }                                                                                                         \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) {                                                        \
                global const int* xb = x8 + (ulong)t * cols + b * 32;                                                 \
                int a = init[t * nb + b];                                                                             \
                _Pragma("unroll") for (uint j = 0; j < 32; j++) SWAR_MAD(a, p[j], xb[j]);                             \
                int lo = (a << 16) >> 16;                                                                             \
                int hi = a - lo; /* 65536 * sum for row B; the 1/65536 goes in at the end */                          \
                float d = dx[t * nb + b];                                                                             \
                accA[t] += (float)lo * (dA * d);                                                                      \
                accB[t] += (float)hi * (dB * d);                                                                      \
            }                                                                                                         \
        }                                                                                                             \
        _Pragma("unroll") for (uint r0 = 0; r0 < (N); r0 += (R)) {                                                    \
            if (r0) BARRIER(); /* wave 0 has read the previous round */                                               \
            _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                        \
                if (r0 + u < (N)) {                                                                                   \
                    part[(wv * 2 * (R) + 2 * u) * 64 + l] = accA[r0 + u];                                             \
                    part[(wv * 2 * (R) + 2 * u + 1) * 64 + l] = accB[r0 + u];                                         \
                }                                                                                                     \
            }                                                                                                         \
            BARRIER();                                                                                                \
            if (wv == 0) {                                                                                            \
                _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                    \
                    if (r0 + u < (N)) {                                                                               \
                        uint t = r0 + u;                                                                              \
                        float ra = 0.0f, rb = 0.0f;                                                                   \
                        for (uint k = 0; k < (WAVES); k++) {                                                          \
                            ra += part[(k * 2 * (R) + 2 * u) * 64 + l];                                               \
                            rb += part[(k * 2 * (R) + 2 * u + 1) * 64 + l];                                           \
                        }                                                                                             \
                        rb *= (1.0f / 65536.0f);                                                                      \
                        global float* yt = y + ((ulong)sp_ * (N) + t) * rows + tile * 128 + l;                        \
                        if ((SPLIT) == 1 && acc) {                                                                    \
                            yt[0] += ra;                                                                              \
                            yt[64] += rb;                                                                             \
                        } else {                                                                                      \
                            yt[0] = ra;                                                                               \
                            yt[64] = rb;                                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

#define SWAR3_MVS_R(NAME, N, WAVES, SPLIT, R)                                                                         \
    kernel __attribute__((reqd_work_group_size(64 * (WAVES), 1, 1)))                                                  \
    void NAME(global const uint* restrict w, global const half2v* restrict sc, global const int* restrict x8,         \
              global const float* restrict dx, global const int* restrict init, global float* restrict y,             \
              uint cols, uint rows, uint acc, global const uint* gate) {                                              \
        local float part[(WAVES) * 2 * (R) * 64];                                                                     \
        if (gate && *gate) return;                                                                                    \
        uint l = LID & 63, nb = cols / 32;                                                                            \
        uint wv = __builtin_amdgcn_readfirstlane(LID >> 6);                                                           \
        uint tile = GID / (SPLIT), sp_ = GID % (SPLIT);                                                               \
        global const uint* wt = w + (ulong)tile * nb * 384;                                                           \
        global const half2v* sp = sc + (ulong)tile * nb * 64 + l;                                                     \
        float accA[N], accB[N];                                                                                       \
        _Pragma("unroll") for (uint t = 0; t < (N); t++) accA[t] = accB[t] = 0.0f;                                    \
        for (uint b = sp_ * (WAVES) + wv; b < nb; b += (WAVES) * (SPLIT)) {                                           \
            global const uint* wb = wt + (ulong)b * 384;                                                              \
            uint4v q0 = ((global const uint4v*)wb)[l];                                                                \
            uint2v q1 = ((global const uint2v*)(wb + 256))[l];                                                        \
            half2v s2 = sp[(ulong)b * 64];                                                                            \
            float dA = (float)s2.x, dB = (float)s2.y;                                                                 \
            uint ws[6] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y};                                                        \
            int p[32];                                                                                                \
            _Pragma("unroll") for (uint k = 0; k < 6; k++) {                                                          \
                _Pragma("unroll") for (uint i = 0; i < 5; i++) p[5 * k + i] = (int)((ws[k] >> (3 * i)) & 0x00070007u); \
            }                                                                                                         \
            p[30] = (int)(((ws[0] >> 15) & 0x00010001u) | ((ws[1] >> 14) & 0x00020002u) |                             \
                          ((ws[2] >> 13) & 0x00040004u));                                                             \
            p[31] = (int)(((ws[3] >> 15) & 0x00010001u) | ((ws[4] >> 14) & 0x00020002u) |                             \
                          ((ws[5] >> 13) & 0x00040004u));                                                             \
            _Pragma("unroll") for (uint t = 0; t < (N); t++) {                                                        \
                global const int* xb = x8 + (ulong)t * cols + b * 32;                                                 \
                int a = init[t * nb + b] >> 1;                                                                        \
                _Pragma("unroll") for (uint j = 0; j < 32; j++) SWAR_MAD(a, p[j], xb[j]);                             \
                int lo = (a << 16) >> 16;                                                                             \
                int hi = a - lo;                                                                                      \
                float d = dx[t * nb + b];                                                                             \
                accA[t] += (float)lo * (dA * d);                                                                      \
                accB[t] += (float)hi * (dB * d);                                                                      \
            }                                                                                                         \
        }                                                                                                             \
        _Pragma("unroll") for (uint r0 = 0; r0 < (N); r0 += (R)) {                                                    \
            if (r0) BARRIER(); /* wave 0 has read the previous round */                                               \
            _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                        \
                if (r0 + u < (N)) {                                                                                   \
                    part[(wv * 2 * (R) + 2 * u) * 64 + l] = accA[r0 + u];                                             \
                    part[(wv * 2 * (R) + 2 * u + 1) * 64 + l] = accB[r0 + u];                                         \
                }                                                                                                     \
            }                                                                                                         \
            BARRIER();                                                                                                \
            if (wv == 0) {                                                                                            \
                _Pragma("unroll") for (uint u = 0; u < (R); u++) {                                                    \
                    if (r0 + u < (N)) {                                                                               \
                        uint t = r0 + u;                                                                              \
                        float ra = 0.0f, rb = 0.0f;                                                                   \
                        for (uint k = 0; k < (WAVES); k++) {                                                          \
                            ra += part[(k * 2 * (R) + 2 * u) * 64 + l];                                               \
                            rb += part[(k * 2 * (R) + 2 * u + 1) * 64 + l];                                           \
                        }                                                                                             \
                        rb *= (1.0f / 65536.0f);                                                                      \
                        global float* yt = y + ((ulong)sp_ * (N) + t) * rows + tile * 128 + l;                        \
                        if ((SPLIT) == 1 && acc) {                                                                    \
                            yt[0] += ra;                                                                              \
                            yt[64] += rb;                                                                             \
                        } else {                                                                                      \
                            yt[0] = ra;                                                                               \
                            yt[64] = rb;                                                                              \
                        }                                                                                             \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }

// Names as in spec.h: swar[3]_mv8_w<waves>[_s<split>], then _r<R> (the waves' sums gathered R tokens at a time) and
// _o5 (at least 5 waves a SIMD). Registers and LDS (VGPR / SGPR, bytes; waves a SIMD): mv8_w8 46/96, 32768 (4);
// mv8_w8_r4 46/96, 16384 (4); mv8_w8_s2 like mv8_w8; mv8_w4_r2_o5 45/72, 4096 (5); swar3_mv8_w4_r2 56/96, 4096 (4).
#ifndef SWAR8_NO_KERNELS
SWAR_MVS(swar_mv8_w8, 8, 8, 1)
SWAR_MVS_R(swar_mv8_w8_r4, 8, 8, 1, 4)
SWAR_MVS(swar_mv8_w8_s2, 8, 8, 2)
SWAR3_MVS(swar3_mv8_w8, 8, 8, 1)
SWAR3_MVS(swar3_mv8_w4, 8, 4, 1)
SWAR3_MVS_R(swar3_mv8_w4_r2, 8, 4, 1, 2)
#ifndef SWAR8_NO_O5
// spec.h's macros start with the keyword `kernel`: a macro of that name adds the attribute to the instance below it
// (it does not expand itself again)
#define kernel kernel __attribute__((amdgpu_waves_per_eu(5)))
SWAR_MVS_R(swar_mv8_w4_r2_o5, 8, 4, 1, 2)
#undef kernel
#endif
#ifdef SWAR16_KERNELS
SWAR_MVS_R(swar_mv16_w4_r4, 16, 4, 1, 4)
SWAR_MVS_R(swar_mv16_w8_r4, 16, 8, 1, 4)
SWAR3_MVS_R(swar3_mv16_w4_r4, 16, 4, 1, 4)
SWAR3_MVS_R(swar3_mv16_w8_r4, 16, 8, 1, 4)
#endif
#endif
#endif
