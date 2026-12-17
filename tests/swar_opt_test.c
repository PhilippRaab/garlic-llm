// Host numerical verification test for 9B ceiling-push shader math paths:
//   1. q3s GEMM pipelined int4v block math (gemm_dot_q3_block in shaders/swar_gemm.h) vs reference
//   2. SWAR_MVS (q4s) K-block weight prefetch + int4v activation loads for n = 1..6 (split = 1, 2, 4; acc = 0, 1)
//   3. SWAR3_MVS / SWAR3_MVS_C8 (q3s) K-block weight prefetch + int4v loads for n = 1..6 (split = 1, 2, 4; acc = 0, 1)
//   4. CB_SLOTS = 12 / CB_DRAFT = 11 / CB_WORDS slot disjointness for SPEC_KMAX = 5 (6 L rows + 5 Q rows + 1 draft)
// Build and run: gcc -std=gnu99 -Wall -Wextra -O2 -fsanitize=address,undefined tests/swar_opt_test.c -lm -o build/swar_opt_test && build/swar_opt_test
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 0x12345678u;
static uint32_t xorshift(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static float randf(void) { return (float)(xorshift() >> 8) * 0x1p-23f - 1.0f; }

static int fails = 0, checks = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        checks++;                                                        \
        if (!(c)) {                                                      \
            fails++;                                                     \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);          \
        }                                                                \
    } while (0)

// Pack q4s (2 rows A, B x 32 cols -> 8 uint32 words)
static void pack_q4s(const uint8_t qA[32], const uint8_t qB[32], uint32_t ws[8]) {
    for (int k = 0; k < 8; k++) {
        uint32_t w = 0;
        for (int i = 0; i < 4; i++) {
            w |= ((uint32_t)(qA[4 * k + i] & 15u)) << (4 * i);
            w |= ((uint32_t)(qB[4 * k + i] & 15u)) << (16 + 4 * i);
        }
        ws[k] = w;
    }
}

// Pack q3s (2 rows A, B x 32 cols -> 6 uint32 words)
static void pack_q3s(const uint8_t qA[32], const uint8_t qB[32], uint32_t ws[6]) {
    for (int k = 0; k < 6; k++) {
        uint32_t w = 0;
        for (int i = 0; i < 5; i++) {
            w |= ((uint32_t)(qA[5 * k + i] & 7u)) << (3 * i);
            w |= ((uint32_t)(qB[5 * k + i] & 7u)) << (16 + 3 * i);
        }
        ws[k] = w;
    }
    for (int j = 0; j < 3; j++) {
        ws[j] |= ((uint32_t)((qA[30] >> j) & 1u)) << 15;
        ws[j] |= ((uint32_t)((qB[30] >> j) & 1u)) << 31;
        ws[3 + j] |= ((uint32_t)((qA[31] >> j) & 1u)) << 15;
        ws[3 + j] |= ((uint32_t)((qB[31] >> j) & 1u)) << 31;
    }
}

static void quant_x8_block(const float x[32], int32_t x8[32], float* dx, int32_t* init) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float a = fabsf(x[j]);
        if (a > amax) amax = a;
    }
    float d = amax > 0.0f ? amax / 127.0f : 0.0f;
    float inv = d > 0.0f ? 1.0f / d : 0.0f;
    int32_t sum = 0;
    for (int j = 0; j < 32; j++) {
        int32_t q = (int32_t)rintf(x[j] * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        x8[j] = q;
        sum += q;
    }
    *dx = d;
    *init = (-8 * sum) * 65537;   // packed (-8*sum, -8*sum) in lo16 and hi16
}

static inline int32_t swar_mad(int32_t a, uint32_t p, int32_t x) {
    return (int32_t)((uint32_t)a + p * (uint32_t)x);
}

// 1. Verify gemm_dot_q3_block pipelined int4v indexing & unpack is bit-exact against scalar q3s dot
static void test_gemm_q3_block(void) {
    uint32_t sw[6 * 64];
    int32_t xb[4 * 32];
    for (int trial = 0; trial < 32; trial++) {
        uint8_t qA0[32], qB0[32], qA1[32], qB1[32];
        for (int j = 0; j < 32; j++) {
            qA0[j] = xorshift() & 7u;
            qB0[j] = xorshift() & 7u;
            qA1[j] = xorshift() & 7u;
            qB1[j] = xorshift() & 7u;
        }
        uint32_t w0[6], w1[6];
        pack_q3s(qA0, qB0, w0);
        pack_q3s(qA1, qB1, w1);
        uint32_t r = xorshift() & 31u;
        for (int k = 0; k < 6; k++) {
            sw[k * 64 + r] = w0[k];
            sw[k * 64 + r + 32] = w1[k];
        }
        int32_t init[4];
        for (int t = 0; t < 4; t++) {
            float xf[32], dx;
            for (int j = 0; j < 32; j++) xf[j] = randf();
            quant_x8_block(xf, &xb[t * 32], &dx, &init[t]);
        }

        // Exact reference
        int32_t ref0[4], ref1[4];
        for (int t = 0; t < 4; t++) {
            int32_t sA0 = 0, sB0 = 0, sA1 = 0, sB1 = 0;
            for (int j = 0; j < 32; j++) {
                sA0 += ((int32_t)qA0[j] - 4) * xb[t * 32 + j];
                sB0 += ((int32_t)qB0[j] - 4) * xb[t * 32 + j];
                sA1 += ((int32_t)qA1[j] - 4) * xb[t * 32 + j];
                sB1 += ((int32_t)qB1[j] - 4) * xb[t * 32 + j];
            }
            ref0[t] = (int32_t)(((uint32_t)sB0 << 16) + (uint32_t)sA0);
            ref1[t] = (int32_t)(((uint32_t)sB1 << 16) + (uint32_t)sA1);
        }

        // Shader gemm_dot_q3_block logic (shaders/swar_gemm.h)
        int32_t dot0[4], dot1[4];
        for (int t = 0; t < 4; t++) dot0[t] = dot1[t] = init[t] >> 1;
        for (uint32_t g = 0; g < 7u; g++) {
            uint32_t c0 = 4u * g;
            uint32_t k = (c0 * 13u) >> 6;
            uint32_t off = c0 - 5u * k;
            uint32_t a0 = sw[k * 64 + r], b0 = sw[k * 64 + r + 32];
            uint32_t a1 = sw[(k + 1u) * 64 + r], b1 = sw[(k + 1u) * 64 + r + 32];
            uint32_t p0[4], p1[4];
            for (uint32_t u = 0; u < 4u; u++) {
                uint32_t pos = off + u;
                uint32_t hi = pos >= 5u ? 1u : 0u;
                uint32_t sh = 3u * (hi ? pos - 5u : pos);
                p0[u] = ((hi ? a1 : a0) >> sh) & 0x00070007u;
                p1[u] = ((hi ? b1 : b0) >> sh) & 0x00070007u;
            }
            for (int t = 0; t < 4; t++) {
                const int32_t* x4 = &xb[t * 32 + g * 4];
                for (int u = 0; u < 4; u++) {
                    dot0[t] = swar_mad(dot0[t], p0[u], x4[u]);
                    dot1[t] = swar_mad(dot1[t], p1[u], x4[u]);
                }
            }
        }
        uint32_t a0 = sw[0 * 64 + r], b0 = sw[0 * 64 + r + 32];
        uint32_t a1 = sw[1 * 64 + r], b1 = sw[1 * 64 + r + 32];
        uint32_t a2 = sw[2 * 64 + r], b2 = sw[2 * 64 + r + 32];
        uint32_t t0a = ((a0 >> 15) & 0x00010001u) | ((a1 >> 14) & 0x00020002u) | ((a2 >> 13) & 0x00040004u);
        uint32_t t0b = ((b0 >> 15) & 0x00010001u) | ((b1 >> 14) & 0x00020002u) | ((b2 >> 13) & 0x00040004u);
        uint32_t a3 = sw[3 * 64 + r], b3 = sw[3 * 64 + r + 32];
        uint32_t a4 = sw[4 * 64 + r], b4 = sw[4 * 64 + r + 32];
        uint32_t a5 = sw[5 * 64 + r], b5 = sw[5 * 64 + r + 32];
        uint32_t t1a = ((a3 >> 15) & 0x00010001u) | ((a4 >> 14) & 0x00020002u) | ((a5 >> 13) & 0x00040004u);
        uint32_t t1b = ((b3 >> 15) & 0x00010001u) | ((b4 >> 14) & 0x00020002u) | ((b5 >> 13) & 0x00040004u);
        uint32_t p0[4] = {(a5 >> 9) & 0x00070007u, (a5 >> 12) & 0x00070007u, t0a, t1a};
        uint32_t p1[4] = {(b5 >> 9) & 0x00070007u, (b5 >> 12) & 0x00070007u, t0b, t1b};
        for (int t = 0; t < 4; t++) {
            const int32_t* x4 = &xb[t * 32 + 28];
            for (int u = 0; u < 4; u++) {
                dot0[t] = swar_mad(dot0[t], p0[u], x4[u]);
                dot1[t] = swar_mad(dot1[t], p1[u], x4[u]);
            }
        }

        for (int t = 0; t < 4; t++) {
            int32_t lo0 = (int16_t)(uint16_t)dot0[t], hi0 = (int32_t)((uint32_t)(dot0[t] - lo0)) >> 16;
            int32_t lo1 = (int16_t)(uint16_t)dot1[t], hi1 = (int32_t)((uint32_t)(dot1[t] - lo1)) >> 16;
            int32_t rlo0 = (int16_t)(uint16_t)ref0[t], rhi0 = (int32_t)((uint32_t)(ref0[t] - rlo0)) >> 16;
            int32_t rlo1 = (int16_t)(uint16_t)ref1[t], rhi1 = (int32_t)((uint32_t)(ref1[t] - rlo1)) >> 16;
            CHECK(lo0 == rlo0 && hi0 == rhi0 && lo1 == rlo1 && hi1 == rhi1);
        }
    }
}

// 2 & 3. Verify SWAR_MVS (q4s) and SWAR3_MVS (q3s) K-block prefetch + int4v loads for n = 1..6
static void test_swar_prefetch(int bits) {
    const uint32_t nb_cases[3] = {1, 7, 19};   // edge cases: nb < waves, non-multiple, multiple+tail
    for (int ci = 0; ci < 3; ci++) {
        uint32_t nb = nb_cases[ci], cols = nb * 32;
        uint8_t* qA = malloc(cols);
        uint8_t* qB = malloc(cols);
        float* dA = malloc(nb * sizeof(float));
        float* dB = malloc(nb * sizeof(float));
        uint32_t* ws = malloc(nb * 8 * sizeof(uint32_t));
        for (uint32_t b = 0; b < nb; b++) {
            dA[b] = 0.05f + 0.1f * fabsf(randf());
            dB[b] = 0.05f + 0.1f * fabsf(randf());
            for (int j = 0; j < 32; j++) {
                qA[b * 32 + j] = xorshift() & (bits == 4 ? 15u : 7u);
                qB[b * 32 + j] = xorshift() & (bits == 4 ? 15u : 7u);
            }
            if (bits == 4) pack_q4s(&qA[b * 32], &qB[b * 32], &ws[b * 8]);
            else pack_q3s(&qA[b * 32], &qB[b * 32], &ws[b * 8]);
        }

        int32_t* x8 = malloc(6 * cols * sizeof(int32_t));
        float* dx = malloc(6 * nb * sizeof(float));
        int32_t* init = malloc(6 * nb * sizeof(int32_t));
        float refA[6] = {0}, refB[6] = {0};
        for (uint32_t t = 0; t < 6; t++) {
            for (uint32_t b = 0; b < nb; b++) {
                float xf[32];
                for (int j = 0; j < 32; j++) xf[j] = randf();
                quant_x8_block(xf, &x8[t * cols + b * 32], &dx[t * nb + b], &init[t * nb + b]);
                int32_t sA = 0, sB = 0;
                int32_t bias = bits == 4 ? 8 : 4;
                for (int j = 0; j < 32; j++) {
                    sA += ((int32_t)qA[b * 32 + j] - bias) * x8[t * cols + b * 32 + j];
                    sB += ((int32_t)qB[b * 32 + j] - bias) * x8[t * cols + b * 32 + j];
                }
                refA[t] += (float)sA * (dA[b] * dx[t * nb + b]);
                refB[t] += (float)sB * (dB[b] * dx[t * nb + b]);
            }
        }

        const uint32_t wlist[3] = {4, 8, 16};
        const uint32_t slist[3] = {1, 2, 4};
        for (uint32_t N = 1; N <= 6; N++) {
            for (int wi = 0; wi < 3; wi++) {
                uint32_t WAVES = wlist[wi];
                if (bits == 3 && WAVES == 16) continue;
                for (int si = 0; si < 3; si++) {
                    uint32_t SPLIT = slist[si];
                    if (WAVES == 16 && SPLIT > 1) continue;
                    float outA[6] = {0}, outB[6] = {0};
                    for (uint32_t sp_ = 0; sp_ < SPLIT; sp_++) {
                        for (uint32_t wv = 0; wv < WAVES; wv++) {
                            float accA[6] = {0}, accB[6] = {0};
                            uint32_t b = sp_ * WAVES + wv, bstep = WAVES * SPLIT;
                            if (b < nb) {
                                uint32_t qcur[8];
                                memcpy(qcur, &ws[b * 8], 8 * sizeof(uint32_t));
                                float sA = dA[b], sB = dB[b];
                                for (; b < nb; b += bstep) {
                                    uint32_t bn = b + bstep;
                                    uint32_t qnxt[8];
                                    memcpy(qnxt, qcur, 8 * sizeof(uint32_t));
                                    float nsA = sA, nsB = sB;
                                    if (bn < nb) {
                                        memcpy(qnxt, &ws[bn * 8], 8 * sizeof(uint32_t));
                                        nsA = dA[bn];
                                        nsB = dB[bn];
                                    }
                                    int32_t a[6];
                                    for (uint32_t t = 0; t < N; t++)
                                        a[t] = bits == 4 ? init[t * nb + b] : (init[t * nb + b] >> 1);
                                    if (bits == 4) {
                                        for (uint32_t k = 0; k < 8; k++) {
                                            uint32_t wk = qcur[k];
                                            uint32_t p0 = wk & 0x000F000Fu;
                                            uint32_t p1 = (wk >> 4) & 0x000F000Fu;
                                            uint32_t p2 = (wk >> 8) & 0x000F000Fu;
                                            uint32_t p3 = (wk >> 12) & 0x000F000Fu;
                                            for (uint32_t t = 0; t < N; t++) {
                                                const int32_t* xv = &x8[t * cols + b * 32 + k * 4];
                                                a[t] = swar_mad(a[t], p0, xv[0]);
                                                a[t] = swar_mad(a[t], p1, xv[1]);
                                                a[t] = swar_mad(a[t], p2, xv[2]);
                                                a[t] = swar_mad(a[t], p3, xv[3]);
                                            }
                                        }
                                    } else {
                                        for (uint32_t grp = 0; grp < 8; grp++) {
                                            uint32_t p[4];
                                            for (uint32_t u = 0; u < 4; u++) {
                                                uint32_t j = grp * 4 + u;
                                                if (j < 30) p[u] = (qcur[j / 5] >> (3 * (j % 5))) & 0x00070007u;
                                                else if (j == 30)
                                                    p[u] = ((qcur[0] >> 15) & 0x00010001u) |
                                                           ((qcur[1] >> 14) & 0x00020002u) |
                                                           ((qcur[2] >> 13) & 0x00040004u);
                                                else
                                                    p[u] = ((qcur[3] >> 15) & 0x00010001u) |
                                                           ((qcur[4] >> 14) & 0x00020002u) |
                                                           ((qcur[5] >> 13) & 0x00040004u);
                                            }
                                            for (uint32_t t = 0; t < N; t++) {
                                                const int32_t* xv = &x8[t * cols + b * 32 + grp * 4];
                                                for (uint32_t u = 0; u < 4; u++)
                                                    a[t] = swar_mad(a[t], p[u], xv[u]);
                                            }
                                        }
                                    }
                                    for (uint32_t t = 0; t < N; t++) {
                                        int32_t lo = (int16_t)(uint16_t)a[t];
                                        int32_t hi = a[t] - lo;
                                        float d = dx[t * nb + b];
                                        accA[t] += (float)lo * (sA * d);
                                        accB[t] += (float)hi * (sB * d);
                                    }
                                    memcpy(qcur, qnxt, 8 * sizeof(uint32_t));
                                    sA = nsA;
                                    sB = nsB;
                                }
                            }
                            for (uint32_t t = 0; t < N; t++) {
                                outA[t] += accA[t];
                                outB[t] += accB[t] * (1.0f / 65536.0f);
                            }
                        }
                    }
                    for (uint32_t t = 0; t < N; t++) {
                        float eA = fabsf(outA[t] - refA[t]);
                        float eB = fabsf(outB[t] - refB[t]);
                        float tolA = 1e-5f * (fabsf(refA[t]) + 1.0f);
                        float tolB = 1e-5f * (fabsf(refB[t]) + 1.0f);
                        CHECK(eA <= tolA && eB <= tolB);
                    }
                }
            }
        }
        free(qA); free(qB); free(dA); free(dB); free(ws);
        free(x8); free(dx); free(init);
    }
}

// 4. Verify CB_SLOTS = 12 / CB_DRAFT = 11 / CB_WORDS for SPEC_KMAX = 5
static void test_cb_slots(void) {
    enum { KMAX = 5, CB_CHUNKS = 64, CB_PER = 64, CB_SLOTS = 12, CB_DRAFT = 11 };
    enum {
        CB_PMAX = 0,
        CB_CNT = CB_SLOTS * CB_CHUNKS,
        CB_TOP = 2 * CB_SLOTS * CB_CHUNKS,
        CB_CAND = 2 * CB_SLOTS * CB_CHUNKS + 64,
        CB_WORDS = 2 * CB_SLOTS * CB_CHUNKS + 64 + CB_SLOTS * CB_CHUNKS * CB_PER
    };
    for (int K = 1; K <= KMAX; K++) {
        int n = K + 1;
        // L rows use slots 0..K, Q rows use slots K+1..2K, draft uses CB_DRAFT
        CHECK(n + K <= CB_DRAFT);
        CHECK(CB_DRAFT < CB_SLOTS);
        CHECK(CB_TOP + CB_DRAFT < CB_CAND);
        CHECK(CB_CAND + (CB_SLOTS - 1) * CB_CHUNKS * CB_PER + (CB_CHUNKS - 1) * CB_PER + (CB_PER - 1) < CB_WORDS);
    }
}

int main(void) {
    test_gemm_q3_block();
    test_swar_prefetch(4);
    test_swar_prefetch(3);
    test_cb_slots();
    printf("swar_opt_test: %d checks, %d failed\n", checks, fails);
    return fails != 0;
}
