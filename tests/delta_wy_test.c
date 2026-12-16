// gcc -std=gnu99 -Wall -Wextra -O2 tests/delta_wy_test.c -lm -o build/delta_wy_test && build/delta_wy_test
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 128, C = 32, N = 64, G = 32 };
static const float eps = 1e-6f;

typedef float State[D][D];
typedef struct {
    float q[D], k[D], v[D], z[D];
    float b, a;
} Row;

typedef struct {
    int8_t q[D][D];
    float scale[D][D / G];
} State8;

static uint32_t rng = 4127;

static float randf(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (float)(rng >> 8) * 0x1p-23f - 1.0f;
}

static float exp_(float x) { return exp2f(x * 1.44269504f); }

static float half_step(float x) {
    int e;
    frexpf(fabsf(x), &e);
    return ldexpf(1.0f, e - 11 > -24 ? e - 11 : -24);
}

static float half_round(float x) {
    float step = half_step(x);
    return rintf(x / step) * step;
}

static float log_decay(float a, float A, float bias) {
    a += bias;
    return A * (a > 20.0f ? a : log2f(1.0f + exp_(a)) * 0.69314718f);
}

static void normalize(const float *x, float *y, float scale) {
    float sum = 0.0f;
    for (int i = 0; i < D; i++) sum += x[i] * x[i];
    float inv = scale / sqrtf(sum + eps);
    for (int i = 0; i < D; i++) y[i] = x[i] * inv;
}

static void gate(float *o, const Row *r, const float *gw) {
    float sum = 0.0f;
    for (int j = 0; j < D; j++) sum += o[j] * o[j];
    float inv = 1.0f / sqrtf(sum / D + eps);
    for (int j = 0; j < D; j++) o[j] *= inv * gw[j] * (r->z[j] / (1.0f + exp_(-r->z[j])));
}

static void sequential(const Row *x, float A, float bias, const float *gw, int n, State s, float out[N][D]) {
    for (int r = 0; r < n; r++) {
        float k[D], q[D];
        normalize(x[r].k, k, 1.0f);
        normalize(x[r].q, q, 0.08838834764831845f);
        float beta = 1.0f / (1.0f + exp_(-x[r].b)), decay = exp_(log_decay(x[r].a, A, bias));
        for (int j = 0; j < D; j++) {
            float kv[2] = {0}, o[2] = {0};
            for (int i = 0; i < D; i++) {
                s[i][j] *= decay;
                kv[i / 64] += s[i][j] * k[i];
            }
            float d = (x[r].v[j] - (kv[0] + kv[1])) * beta;
            for (int i = 0; i < D; i++) {
                s[i][j] += k[i] * d;
                o[i / 64] += s[i][j] * q[i];
            }
            out[r][j] = o[0] + o[1];
        }
        gate(out[r], x + r, gw);
    }
}

static void wy(const Row *x, float A, float bias, const float *gw, int n, State s, float out[N][D]) {
    for (int r = 0; r < n; r += C) {
        int count = n - r < C ? n - r : C;
        float q[C][D], k[C][D], w[C][D], d[C][D], g[C], beta[C], log_g[C], tail[C];
        float a[C][C], inv[C][C], att[C][C];
        for (int i = 0; i < count; i++) {
            normalize(x[r + i].k, k[i], 1.0f);
            normalize(x[r + i].q, q[i], 0.08838834764831845f);
            log_g[i] = log_decay(x[r + i].a, A, bias);
            beta[i] = 1.0f / (1.0f + exp_(-x[r + i].b));
        }
        for (int i = 0; i < count; i++) {
            float prefix = 0.0f, suffix = 0.0f;
            for (int m = 0; m <= i; m++) prefix += log_g[m];
            for (int m = i + 1; m < count; m++) suffix += log_g[m];
            g[i] = exp_(prefix);
            tail[i] = exp_(suffix);
            for (int j = 0; j <= i; j++) {
                float kk = 0.0f, qk = 0.0f, diff = 0.0f;
                for (int m = j + 1; m <= i; m++) diff += log_g[m];
                for (int m = 0; m < D; m++) {
                    kk += k[i][m] * k[j][m];
                    qk += q[i][m] * k[j][m];
                }
                a[i][j] = j == i ? 1.0f : beta[i] * exp_(diff) * kk;
                att[i][j] = exp_(diff) * qk;
            }
        }
        for (int j = 0; j < count; j++) {
            inv[j][j] = 1.0f;
            for (int i = j + 1; i < count; i++) {
                float z = -a[i][j];
                for (int m = j + 1; m < i; m++) z -= a[i][m] * inv[m][j];
                inv[i][j] = z;
            }
        }
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < D; j++) {
                float p = 0.0f;
                for (int m = 0; m <= i; m++) p += inv[i][m] * (beta[m] * g[m]) * k[m][j];
                w[i][j] = p;
            }
            for (int j = 0; j < D; j++) {
                float u = 0.0f, ws = 0.0f, qs = 0.0f;
                for (int m = 0; m <= i; m++) u += inv[i][m] * beta[m] * x[r + m].v[j];
                for (int m = 0; m < D; m++) ws += w[i][m] * s[m][j];
                d[i][j] = u - ws;
                for (int m = 0; m < D; m++) qs += q[i][m] * s[m][j];
                float o = g[i] * qs;
                for (int m = 0; m <= i; m++) o += att[i][m] * d[m][j];
                out[r + i][j] = o;
            }
            gate(out[r + i], x + r + i, gw);
        }
        for (int i = 0; i < D; i++) {
            for (int j = 0; j < D; j++) {
                float z = g[count - 1] * s[i][j];
                for (int m = 0; m < count; m++) z += k[m][i] * (tail[m] * d[m][j]);
                s[i][j] = z;
            }
        }
    }
}

static void store8(State s, State8 *packed) {
    for (int i = 0; i < D; i++) {
        for (int j = 0; j < D; j += G) {
            float max = 0.0f;
            for (int k = j; k < j + G; k++) max = fmaxf(max, fabsf(s[i][k]));
            float inv = max > 0.0f ? (1.0f / max) * 127.0f : 0.0f;
            packed->scale[i][j / G] = max * (1.0f / 127.0f);
            for (int k = j; k < j + G; k++)
                packed->q[i][k] = (int8_t)fminf(fmaxf(rintf(s[i][k] * inv), -127.0f), 127.0f);
        }
    }
}

static float max_abs[3], max_rel[3], max_scale;
static int ties;

static int compare(float a[][D], float b[][D], int n, int fmt) {
    float diff = 0.0f, peak = 0.0f;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < D; j++) {
            if (!isfinite(a[i][j]) || !isfinite(b[i][j])) return 0;
            diff = fmaxf(diff, fabsf(a[i][j] - b[i][j]));
            peak = fmaxf(peak, fabsf(b[i][j]));
        }
    }
    float rel = peak > 0.0f ? diff / peak : diff;
    max_abs[fmt] = fmaxf(diff, max_abs[fmt]);
    max_rel[fmt] = fmaxf(rel, max_rel[fmt]);
    return diff < 1e-4f && rel < 1e-4f;
}

static int test(int n, int style, int fmt) {
    Row x[N];
    float gw[D], out[N][D] = {{0}}, ref_out[N][D] = {{0}};
    State initial, state, ref;
    for (int j = 0; j < D; j++) {
        gw[j] = 1.0f + 0.5f * randf();
        for (int i = 0; i < D; i++) initial[i][j] = style == 0 ? 0.0f : 0.075f * randf();
    }
    for (int t = 0; t < n; t++) {
        for (int j = 0; j < D; j++) {
            x[t].q[j] = style == 0 ? 0.0f : randf();
            x[t].k[j] = style == 0 ? 0.0f : randf() + (style == 2 ? (j < 64 ? 1.0f : -1.0f) : 0.0f);
            x[t].v[j] = style == 0 ? 0.0f : randf();
            x[t].z[j] = 3.0f * randf();
        }
        x[t].b = 5.0f * randf();
        x[t].a = style == 3 && t % 17 == 3 ? 30.0f : 4.0f * randf();
    }
    if (fmt == 1)
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) initial[i][j] = half_round(initial[i][j]);
    if (fmt == 2) {
        State8 packed;
        store8(initial, &packed);
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) initial[i][j] = (float)packed.q[i][j] * packed.scale[i][j / G];
    }
    memcpy(state, initial, sizeof(state));
    memcpy(ref, initial, sizeof(ref));
    float A = style == 3 ? -9.0f : style == 2 ? -0.005f : -0.3f, bias = -0.25f;
    sequential(x, A, bias, gw, n, ref, ref_out);
    wy(x, A, bias, gw, n, state, out);
    if (!compare(out, ref_out, N, fmt) || !compare(state, ref, D, fmt)) return 0;
    if (fmt == 1) {
        for (int i = 0; i < D; i++)
            for (int j = 0; j < D; j++) {
                float a = half_round(state[i][j]), b = half_round(ref[i][j]);
                if (fabsf(a - b) > fmaxf(1e-4f, half_step(fmaxf(fabsf(a), fabsf(b))))) return 0;
            }
    }
    if (fmt == 2) {
        State8 a, b;
        store8(state, &a);
        store8(ref, &b);
        for (int i = 0; i < D; i++) {
            for (int j = 0; j < D; j++) {
                float sa = a.scale[i][j / G], sb = b.scale[i][j / G];
                max_scale = fmaxf(max_scale, fabsf(sa - sb));
                if (fabsf(sa - sb) >= 1e-7f) return 0;
                if (a.q[i][j] != b.q[i][j]) {
                    // FP32 reordering can change which side of a half-integer threshold is rounded.
                    float f = ref[i][j] / sb;
                    if (abs(a.q[i][j] - b.q[i][j]) != 1 || fabsf(f - (floorf(f) + 0.5f)) > 1e-4f) return 0;
                    ties++;
                }
            }
        }
    }
    return 1;
}

int main(void) {
    int sizes[] = {0, 32, 48, 64}, checks = 0;
    const char *formats[] = {"f32", "fp16", "q8"};
    for (int fmt = 0; fmt < 3; fmt++) {
        for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
            for (int style = 0; style < 4; style++) {
                if (!test(sizes[i], style, fmt)) {
                    fprintf(stderr, "FAIL %s n=%d style=%d (abs %.8g, rel %.8g)\n",
                            formats[fmt], sizes[i], style, max_abs[fmt], max_rel[fmt]);
                    return 1;
                }
                checks++;
            }
        }
        printf("%s: max abs %.8g, max relative-to-peak %.8g\n", formats[fmt], max_abs[fmt], max_rel[fmt]);
    }
    printf("q8: max scale difference %.8g, %d half-integer rounding differences\n", max_scale, ties);
    printf("delta_wy_test: %d cases passed\n", checks);
    return 0;
}
