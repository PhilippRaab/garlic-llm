// Host test for chat/engine_t27.inc (the 27B's CPU side), the file included as engine.c includes it, with stubs for
// the GPU: the ternary blocks' decoding, the Hadamard transform, an embedding row read from a file and rotated back,
// and lm_head's rows on the disk: t27_rare must pick, for every seed and temperature, the same row as one draw over
// the whole vocabulary (sample()'s Gumbel noise and min-p), when the probes flag the groups that matter. And what the
// tl4 products send to the GPU (the stubs log every dispatch): int8 or float activations per tensor as
// /data/garlic_act.txt asks, and lm_head's rotated input left in xr for its rows on the disk. And the parked state
// (engine.h park_*): its size with the windowed layers' rings, its place at the top of the 32K cache and its floor, the
// rings' copies both ways, and the writes that drop it.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/engine_t27_test.c -o build/engine_t27_test.exe && build/engine_t27_test.exe build
// The argument is a scratch folder for the test's small files.
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#define pread test_pread
#else
#include <unistd.h>
#endif
#include <fcntl.h>
#include <sys/types.h>
#ifndef O_BINARY
#define O_BINARY 0
#endif

#include "engine.h"

// ---- stubs for what engine.c gives the included file ----
#define ROW_CACHE 32768
static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)
static void say(const char* fmt, ...) { (void)fmt; }
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
// every kernel asked for is "in kernels.bin"; every dispatch is logged with its arguments ('f' ones times 1000)
static GpuKernel kpool[160];
static int nkpool;
static const GpuKernel* kernel(Engine* e, const char* name) {
    (void)e;
    for (int i = 0; i < nkpool; i++)
        if (!strcmp(kpool[i].name, name)) return &kpool[i];
    if (nkpool == 160) return NULL;
    snprintf(kpool[nkpool].name, sizeof(kpool[nkpool].name), "%s", name);
    return &kpool[nkpool++];
}
typedef struct {
    char k[40], spec[24];
    uint64_t v[24];
    uint32_t groups;
} Disp;
static Disp dlog[64], cur;
static int ndisp;
static int nbarrier;   // the barriers: one after a barriered dispatch, or one for a run of independent chunks
static void dispatch_one(const GpuKernel* k, uint32_t g) {
    if (ndisp == 64) return;
    dlog[ndisp] = cur;
    snprintf(dlog[ndisp].k, sizeof(dlog[ndisp].k), "%s", k ? k->name : "(none)");
    dlog[ndisp++].groups = g;
}
static void dispatch(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e, (void)a, (void)t;
    dispatch_one(k, g);
    nbarrier++;
}
static void dispatch_nobarrier(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e, (void)a, (void)t;
    dispatch_one(k, g);
}
static void dispatch_barrier(Engine* e) {
    (void)e;
    nbarrier++;
}
static uint64_t test_args(const char* spec, ...) {
    va_list ap;
    va_start(ap, spec);
    snprintf(cur.spec, sizeof(cur.spec), "%s", spec);
    for (int i = 0; spec[i] && i < 24; i++)
        cur.v[i] = spec[i] == 'p' ? va_arg(ap, uint64_t) : spec[i] == 'u' ? (uint64_t)va_arg(ap, unsigned)
                                                                          : (uint64_t)(va_arg(ap, double) * 1000);
    va_end(ap);
    return 0;
}
#define args(e, spec, ...) ((void)(e), test_args(spec, __VA_ARGS__))
static uint64_t W(Engine* e, uint32_t idx) { return (uint64_t)(uintptr_t)e->mem + e->t[idx].off; }
static uint64_t sceKernelReadTsc(void) { return 0; }
static float half_to_float(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, ex = (h >> 10) & 31, m = h & 1023, f;
    if (ex == 31) f = s | 0x7F800000u | m << 13;
    else if (ex) f = s | (ex + 112) << 23 | m << 13;
    else if (!m) f = s;
    else {
        ex = 113;
        while (!(m & 1024)) m <<= 1, ex--;
        f = s | ex << 23 | (m & 1023) << 13;
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}
#ifdef _WIN32
static long long test_pread(int fd, void* buf, size_t n, long long off) {
    if (_lseeki64(fd, off, SEEK_SET) < 0) return -1;
    return _read(fd, buf, (unsigned)n);
}
#endif

// the windowed layers' calls (engine_attn.inc): logged like dispatches; win_ok says whether they "run"
static int win_ok = 1;
static int attn_long_qk_w(Engine* e, uint64_t qkv, uint32_t ld, uint64_t qn, uint64_t kn, uint64_t kc, uint64_t vc,
                          uint64_t split, uint32_t seq, uint32_t pos, uint32_t n) {
    (void)qn, (void)kn;
    test_args("puppuuu", qkv, ld, kc, vc, (unsigned)split, seq, pos);
    cur.v[7] = n;
    dispatch(e, kernel(e, "attn_long_qk_w"), 0, n, 64);
    return win_ok;
}
static int attn_long_w(Engine* e, uint64_t q, uint32_t ldq, uint64_t kc, uint64_t vc, uint64_t split, uint32_t seq,
                       uint32_t win, uint32_t pos, uint32_t n, uint64_t out, uint32_t ldo) {
    test_args("puppuuuuupu", q, ldq, kc, vc, (unsigned)split, seq, win, pos, n, out, ldo);
    dispatch(e, kernel(e, "attn_long_w"), 0, n, 64);
    return win_ok;
}
static int attn_long(Engine* e, uint64_t q, uint32_t ldq, uint64_t kc, uint64_t vc, uint64_t split, uint32_t pos,
                     uint32_t n, uint64_t out, uint32_t ldo) {
    test_args("puppuuupu", q, ldq, kc, vc, (unsigned)split, pos, n, out, ldo);
    dispatch(e, kernel(e, "attn_long"), 0, n, 64);
    return win_ok;
}

#include "engine_view.inc"   // (t27_window_layers)
#include "engine_t27.inc"
#include "code_mode.h"

// ---- helpers ----
static uint32_t rnd = 12345;
static uint32_t next_rand(void) { return rnd = rnd * 1664525u + 1013904223u; }

static uint16_t to_half(float f) {   // (normal numbers, round to nearest)
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000, e = (x >> 23) & 255, m = x & 0x7FFFFF;
    if (e < 113) return (uint16_t)s;
    uint32_t h = s | (e - 112) << 10 | m >> 13;
    if (m & 0x1000) h++;
    return (uint16_t)h;
}

// A block of 128 trits (-1..1) and a scale, as the GGUF writes it: a byte is ceil(T * 256 / 243) of the base-3 number
static void encode_block(const int8_t* t, float d, uint8_t* q) {
    for (int m = 0; m < 16; m++) {
        int T = 0;
        for (int n = 0; n < 5; n++) T = T * 3 + t[m + 16 * n] + 1;
        q[m] = (uint8_t)((T * 256 + 242) / 243);
    }
    for (int m = 0; m < 8; m++) {
        int T = 0;
        for (int n = 0; n < 5; n++) T = T * 3 + t[80 + m + 8 * n] + 1;
        q[16 + m] = (uint8_t)((T * 256 + 242) / 243);
    }
    for (int h = 0; h < 2; h++) {
        int T = 0;
        for (int n = 0; n < 4; n++) T = T * 3 + t[120 + h + 2 * n] + 1;
        q[24 + h] = (uint8_t)((T * 3 * 256 + 242) / 243);
    }
    uint16_t hd = to_half(d);
    q[26] = hd & 255, q[27] = hd >> 8;
}

static void random_row(uint8_t* row, float* vals, uint32_t cols) {
    for (uint32_t b = 0; b < cols / 128; b++) {
        int8_t t[128];
        for (int i = 0; i < 128; i++) t[i] = (int8_t)(next_rand() % 3) - 1;
        float d = 0.01f + (next_rand() % 1000) * 4e-5f;
        encode_block(t, d, row + b * 28);
        float dd = half_to_float(to_half(d));
        for (int i = 0; i < 128; i++) vals[b * 128 + i] = t[i] * dd;
    }
}

static double gumbel_value(uint32_t seed, uint32_t row, float v, float inv_temp) { return t27_gumbel(seed, row, v, inv_temp); }

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "build";
    (void)t27_mm, (void)t27_small, (void)t27_setup;   // (the GPU side: only t27_kernels and t27_tl4 run here)
    {
        static const uint32_t splits[][3] = {
            {1, 8, 8}, {5, 8, 8}, {10, 4, 8}, {14, 3, 6}, {17, 3, 5}, {28, 2, 3},
            {33, 2, 3}, {34, 2, 3}, {36, 1, 2}, {68, 1, 2}, {71, 1, 2}, {72, 1, 1}, {211, 1, 1},
        };
        for (size_t i = 0; i < sizeof(splits) / sizeof(splits[0]); i++) {
            CHECK(t27_split(splits[i][0], 0) == splits[i][1]);
            CHECK(t27_split(splits[i][0], 1) == splits[i][2]);
        }
        static const uint32_t takes[][4] = {
            {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}, {5, 3, 3, 3}, {6, 4, 6, 6},
            {7, 4, 4, 4}, {8, 4, 6, 8}, {9, 4, 6, 6}, {10, 4, 6, 8}, {64, 4, 6, 8},
        };
        for (size_t i = 0; i < sizeof(takes) / sizeof(takes[0]); i++)
            for (uint32_t g = 4; g <= 8; g += 2) CHECK(t27_take(takes[i][0], g) == takes[i][g / 2 - 1]);
        printf("TL4 split targets and 4/6/8-token grouping checked\n");
    }
    // 1. blocks: every byte value decodes to its base-3 digits; a block's values and dot product
    for (int q = 0; q < 256; q++) {
        int T = q * 243 >> 8, ok = 1;
        for (int n = 0; n < 5; n++) ok &= (int)((((q * (int)pow(3, n)) & 255) * 3) >> 8) == (T / (int)pow(3, 4 - n)) % 3;
        CHECK(ok);
    }
    {
        int8_t t[128];
        uint8_t q[28];
        float x[128], y[128], want = 0;
        for (int i = 0; i < 128; i++) t[i] = (int8_t)(next_rand() % 3) - 1, x[i] = (float)(next_rand() % 200) / 100 - 1;
        encode_block(t, 0.03125f, q);
        t27_block_values(q, y);
        int same = 1;
        for (int i = 0; i < 128; i++) same &= y[i] == t[i] * 0.03125f, want += t[i] * 0.03125f * x[i];
        CHECK(same);
        CHECK(fabsf(t27_block_dot(q, x) - want) < 1e-5f);
    }
    // 2. the transform: H H = I, H e_0 = 1 / 32 everywhere, H e_1 alternates
    {
        float v[2048], w[2048];
        for (int i = 0; i < 2048; i++) v[i] = w[i] = (float)(next_rand() % 1000) / 500 - 1;
        t27_fwht(v, 2048, 1024);
        t27_fwht(v, 2048, 1024);
        float md = 0;
        for (int i = 0; i < 2048; i++) md = fmaxf(md, fabsf(v[i] - w[i]));
        CHECK(md < 1e-5f);
        memset(v, 0, sizeof(v));
        v[1] = 1;
        t27_fwht(v, 1024, 1024);
        int alt = 1;
        for (int i = 0; i < 1024; i++) alt &= v[i] == ((i & 1) ? -1.0f / 32 : 1.0f / 32);
        CHECK(alt);
    }
    // 3. an embedding row from the disk: h = D (H z)
    enum { H = 2048, VOCAB = 40, RES = 16, G = 6 };
    static Engine e;
    static Tensor t[8];
    e.t = t;
    e.hidden = H, e.had_block = 1024, e.tsc_freq = 1;
    char path[512];
    snprintf(path, sizeof(path), "%s/engine_t27_test.bin", dir);
    FILE* f = fopen(path, "wb");
    if (!f) {
        printf("cannot write %s\n", path);
        return 1;
    }
    static uint8_t rows[VOCAB][H / 128 * 28];
    static float vals[VOCAB][H];
    for (int r = 0; r < VOCAB; r++) random_row(rows[r], vals[r], H), fwrite(rows[r], 1, sizeof(rows[r]), f);
    const uint32_t high_tok = ROW_CACHE - 1, low_tok = high_tok & 4095;
    CHECK(fseek(f, low_tok * sizeof(rows[0]), SEEK_SET) == 0 && fwrite(rows[7], 1, sizeof(rows[7]), f) == sizeof(rows[7]));
    CHECK(fseek(f, high_tok * sizeof(rows[0]), SEEK_SET) == 0 && fwrite(rows[8], 1, sizeof(rows[8]), f) == sizeof(rows[8]));
    fclose(f);
    e.fd = open(path, O_RDONLY | O_BINARY);
    t[0].off = 0, t[0].cols = H, t[0].rows = VOCAB;
    static float signs[H];
    for (int i = 0; i < H; i++) signs[i] = (next_rand() & 1) ? 1.0f : -1.0f;
    e.cpu_signs = signs;
    e.emb_tmp = malloc(H * 4);
    e.row_cache = malloc(ROW_CACHE * (H / 128 * 28));
    e.row_tag = malloc(ROW_CACHE * 4);
    e.row_mask = ROW_CACHE - 1;
    for (int i = 0; i < ROW_CACHE; i++) e.row_tag[i] = -1;
    {
        static float got[H], z[H];
        CHECK(t27_fetch_row(&e, 7, got) == 0);
        memcpy(z, vals[7], sizeof(z));
        t27_fwht(z, H, 1024);
        float md = 0;
        for (int i = 0; i < H; i++) md = fmaxf(md, fabsf(got[i] - z[i] * signs[i]));
        CHECK(md < 1e-6f);
        // (the same, with H written out for one value: h[5] = s[5] * sum_j H[5][j] z[j], H[5][j] = (-1)^popcount(5 & j) / 32)
        double h5 = 0;
        for (int j = 0; j < 1024; j++) h5 += (__builtin_popcount(5 & j) & 1 ? -1.0 : 1.0) / 32 * vals[7][j];
        CHECK(fabs(got[5] - h5 * signs[5]) < 1e-5);
        CHECK(t27_fetch_row(&e, low_tok, got) == 0 && t27_fetch_row(&e, high_tok, got) == 0);
        CHECK(e.row_tag[low_tok] == (int32_t)low_tok && e.row_tag[high_tok] == (int32_t)high_tok);
    }
    // 4. lm_head: rows 0..RES-1 "in GPU memory", the rest on the disk in G groups (records after lm_head: t[2..])
    e.t27_extra = 1;
    t[3].off = 0, t[3].rows = VOCAB - RES;   // the rare rows: rows RES.. of the same file
    e.head_res = RES, e.n_groups = G, e.rare_rows = VOCAB - RES;
    uint32_t first[G + 1] = {0, 4, 9, 12, 17, 20, VOCAB - RES};
    e.group_first = first;
    e.rare_buf = malloc(8 * (H / 128 * 28));
    e.rare_logit = malloc((VOCAB - RES) * 4);
    e.res_logit = malloc(RES * 4);
    e.xr_cpu = malloc(H * 4);
    static float xr[H], logits[RES];
    static uint32_t out[64];
    e.xr = (uint64_t)(uintptr_t)xr, e.logits = (uint64_t)(uintptr_t)logits, e.probe_out = (uint64_t)(uintptr_t)out;
    t[3].off = (uint64_t)RES * (H / 128 * 28);
    int trials = 0, rare_wins = 0, mismatches = 0;
    for (int trial = 0; trial < 400; trial++) {
        float scale = trial % 4 == 0 ? 3.0f : 1.0f;   // (sometimes larger logits: rare rows win more often)
        for (int i = 0; i < H; i++) xr[i] = ((float)(next_rand() % 2000) / 1000 - 1) * scale;
        float all[VOCAB];
        for (int r = 0; r < VOCAB; r++) {
            double s = 0;
            for (int i = 0; i < H; i++) s += (double)vals[r][i] * xr[i];
            all[r] = (float)s;
        }
        // the file's row order is the engine's: resident rows first (here rows 0..RES-1), then the rare ones
        for (int r = 0; r < RES; r++) logits[r] = 0;
        for (int r = 0; r < RES; r++) {
            float s = 0;
            for (uint32_t b = 0; b < H / 128; b++) s += t27_block_dot(rows[r] + b * 28, xr + b * 128);
            logits[r] = s;
        }
        float temps[3] = {0.0f, 0.7f, 1.0f};
        for (int ti = 0; ti < 3; ti++) {
            float inv = temps[ti] > 0 ? 1.0f / temps[ti] : 0.0f, gap = inv > 0 ? 2.9957f / inv : 0.0f;
            uint32_t seed = next_rand();
            // sample() over the resident rows (as the GPU does it)
            float top = -3e38f;
            for (int r = 0; r < RES; r++) top = fmaxf(top, logits[r]);
            float bestv = -3e38f;
            uint32_t best = 0;
            for (int r = 0; r < RES; r++) {
                if (inv > 0 && logits[r] < top - gap) continue;
                float v = (float)gumbel_value(seed, r, logits[r], inv);
                if (v > bestv) bestv = v, best = r;
            }
            // probe_check: every group flagged (margins that never miss)
            union { float f; uint32_t u; } a = {top}, fl = {top - gap}, bv = {bestv};
            out[0] = G, out[1] = a.u, out[2] = fl.u, out[3] = bv.u;
            for (int g = 0; g < G; g++) out[4 + g] = g;
            e.last_row = best;
            CHECK(t27_rare(&e, inv, seed, gap) == 0);
            // the draw over the whole vocabulary, rows in the engine's order
            float topall = -3e38f;
            for (int r = 0; r < VOCAB; r++) topall = fmaxf(topall, r < RES ? logits[r] : e.rare_logit[r - RES]);
            float vb = -3e38f;
            uint32_t want = 0;
            for (int r = 0; r < VOCAB; r++) {
                float l = r < RES ? logits[r] : e.rare_logit[r - RES];
                if (inv > 0 && l < topall - gap) continue;
                if (inv <= 0 && l < topall) continue;
                float v = (float)gumbel_value(seed, r, l, inv);
                if (v > vb) vb = v, want = r;
            }
            trials++;
            rare_wins += want >= RES;
            mismatches += e.last_row != want;
        }
        // the rare rows' exact logits, as t27_rare computed them from the file
        int same = 1;
        for (int r = RES; r < VOCAB; r++) same &= fabsf(e.rare_logit[r - RES] - all[r]) < 1e-3f * (1 + fabsf(all[r]));
        CHECK(same);
    }
    CHECK(mismatches == 0);
    printf("t27_rare: %d draws, %d won by a row on the disk, %d different from the draw over everything\n", trials,
           rare_wins, mismatches);
    close(e.fd);
    remove(path);
    // 5. the tl4 products: int8 or float activations per tensor (/data/garlic_act.txt), lm_head's input in xr
    {
        CHECK(t27_act_mode("8", 1) == 0 && t27_act_mode("qkv", 3) == 1 && t27_act_mode("qkv\r\n", 5) == 1);
        CHECK(t27_act_mode("qkv+in\n", 7) == 3 && t27_act_mode("all", 3) == 7 && t27_act_mode("f32", 3) == 0);
        CHECK(t27_act_mode("", 0) == 0 && t27_act_mode("qkv+inx", 7) == 0);
        CHECK(t27_state_mode("0", 1, 16) == 32 && t27_state_mode("1\n", 2, 8) == 16 && t27_state_mode("8", 1, 16) == 8);
        CHECK(t27_state_mode(NULL, 0, 8) == 8 && t27_state_mode("x", 1, 16) == 16 && t27_state_mode("", 0, 32) == 32);
        uint32_t kb = 0, vb = 0;
        CHECK(t27_kv_bits("4,4", 3, &kb, &vb) && kb == 4 && vb == 4);
        CHECK(t27_kv_bits("3,3\r\n", 5, &kb, &vb) && kb == 3 && vb == 3);
        CHECK(t27_kv_bits("2,3\n", 4, &kb, &vb) && kb == 2 && vb == 3);
        CHECK(!t27_kv_bits("4,3", 3, &kb, &vb) && !t27_kv_bits("3,2", 3, &kb, &vb) && !t27_kv_bits("8,8", 3, &kb, &vb));
        CHECK(!t27_kv_bits("", 0, &kb, &vb) && !t27_kv_bits("4", 1, &kb, &vb) && !t27_kv_bits("4,4,4", 5, &kb, &vb));
        // layer 0 Gated DeltaNet (tensors 2..12: w_in 4, wout 9, wgu 10, wdown 11), layer 1 full attention (13..20:
        // wqkv 17, wo 18, wgu 19, wdown 20), lm_head 21, then the 5 records after it; t13 with 4-bit scales
        enum { NT = 27, K = 5120, ROWS = 256 };
        static Engine g;
        static Tensor tt[NT];
        static uint32_t base[2] = {2, 13};
        g.t = tt, g.n_tensors = NT, g.n_layers = 2, g.layer_base = base, g.full_mask = 2, g.gdn_n = 11;
        g.head_idx = 21, g.t27_extra = 22, g.had_block = 1024;
        const int tern[] = {4, 9, 10, 11, 17, 18, 19, 20, 21};
        for (int i = 0; i < 9; i++) tt[tern[i]].fmt = 20, tt[tern[i]].cols = K, tt[tern[i]].rows = ROWS;
        g.n_signs = 1, g.sign_w[0] = K, g.sign_off[0] = 0, g.sign_bits_off[0] = 0;
        g.had_signs = 0x1000000, g.had_bits = 0x2000000, g.xr = 0x3000000, g.q8 = 0x4000000, g.qdx = 0x5000000;
        g.qxs = 0x6000000, g.yp27 = 0x7000000, g.tl4_pat = 0x8000000;
        const uint64_t X = 0x9000000, Y = 0xA000000;
        const uint32_t modes[4] = {0, 1, 3, 7}, idx[4] = {4, 17, 19, 21};
        for (int m = 0; m < 4; m++) {
            g.act_f32 = modes[m], g.tf32 = NULL, g.n_groups = 0;
            CHECK(t27_kernels(&g) == 0);
            int nf = 0;
            for (int i = 0; i < NT; i++) nf += g.tf32 ? g.tf32[i] : 0;
            CHECK(nf == (modes[m] == 0 ? 0 : modes[m] == 1 ? 1 : modes[m] == 3 ? 2 : 9));
            for (int ti = 0; ti < 4; ti++)
                for (uint32_t n = 1; n <= 4; n += 3) {   // (one token; four: tmv for 3, then for 1)
                    uint32_t i = idx[ti];
                    int f = (modes[m] & 4) || (i == 17 && (modes[m] & 1)) || (i == 4 && (modes[m] & 2));
                    g.n_groups = i == 21 ? 8 : 0;
                    ndisp = 0;
                    t27_tl4(&g, i, X, Y, n, 0, ROWS);
                    CHECK(ndisp >= 2 && !strcmp(dlog[0].k, f ? "had_f32" : "had_q8"));
                    CHECK(dlog[0].v[0] == X && dlog[0].v[2] == g.had_bits && dlog[0].groups == K / 1024 * n);
                    CHECK(f ? dlog[0].v[4] == g.xr : dlog[0].v[4] == g.q8 && dlog[0].v[5] == g.qdx);
                    // lm_head with groups on the disk, int8: its rotated input also into xr (hadamard_rows)
                    int had = 0, tmv = 0;
                    for (int d = 1; d < ndisp; d++) {
                        if (!strcmp(dlog[d].k, "hadamard_rows")) {
                            had++;
                            CHECK(dlog[d].v[0] == X && dlog[d].v[1] == g.had_signs && dlog[d].v[2] == g.xr);
                        }
                        if (!strncmp(dlog[d].k, "tmv_", 4)) {
                            char want[40];
                            uint32_t nt = n - 3 * tmv < 3 ? n - 3 * tmv : 3;
                            // (int8: kernels-27b's variants; 256 rows give split 8, so one token takes w4_pg)
                            snprintf(want, sizeof(want), "tmv_t13_n%u_%s_s4", nt,
                                     f ? "w8_r1_f" : nt == 1 ? "w4_r1_pg" : "w8_r1_x");
                            CHECK(!strcmp(dlog[d].k, want));
                            CHECK(dlog[d].groups == 8);   // (4 tiles: one group of 8 or of 4 waves, split 8)
                            uint64_t t0 = 3 * (uint64_t)tmv;
                            CHECK(f ? dlog[d].v[3] == g.xr + t0 * K * 4 && dlog[d].v[4] == 0
                                    : dlog[d].v[3] == g.q8 + t0 * K && dlog[d].v[4] == g.qdx + t0 * (K / 128) * 4);
                            tmv++;
                        }
                    }
                    CHECK(had == (i == 21 && !f) && tmv == (n == 1 ? 1 : 2));
                }
            free(g.tf32);
        }
        // which variant each 27B shape takes with one token, and its groups (the split of the 8-wave rule)
        {
            static const struct {
                uint32_t rows, cols;
                const char* k;
                uint32_t groups;
            } sh[] = {{34816, 5120, "tmv_t13_n1_w8_r1_pg_s4", 68}, {16512, 5120, "tmv_t13_n1_w8_r1_pg_s4", 33 * 2},
                      {14336, 5120, "tmv_t13_n1_w4_r1_pg_s4", 56 * 2}, {5120, 6144, "tmv_t13_n1_w4_r1_pg_s4", 20 * 4},
                      {5120, 17408, "tmv_t13_n1_w4_r1_pg_s4", 20 * 4}, {107712, 5120, "tmv_t13_n1_w8_r1_pg_s4", 211}};
            g.act_f32 = 0, g.tf32 = NULL, g.n_groups = 0;
            CHECK(t27_kernels(&g) == 0);
            int ok = 1;
            for (int s = 0; s < 6; s++) {
                tt[4].rows = sh[s].rows, tt[4].cols = sh[s].cols;
                g.sign_w[0] = sh[s].cols;
                ndisp = 0;
                t27_tl4(&g, 4, X, Y, 1, 0, sh[s].rows);
                int found = 0;
                for (int d = 1; d < ndisp; d++)
                    if (!strncmp(dlog[d].k, "tmv_", 4)) found = !strcmp(dlog[d].k, sh[s].k) && dlog[d].groups == sh[s].groups;
                if (!found) printf("shape %ux%u: %s\n", sh[s].rows, sh[s].cols, ndisp > 1 ? dlog[1].k : "(none)");
                ok &= found;
            }
            CHECK(ok);
            // lm_head's first 65536 rows only (the MTP head's drafts): the grid is that of 1024 tiles, but the kernel
            // is told the whole tensor's 1683, where the 4-bit scales' 16 multipliers are (srow[ntiles * 64 + k])
            for (int part = 0; part < 2; part++) {
                ndisp = 0;
                t27_tl4r(&g, 4, X, Y, 1, 0, 107712, part ? 65536 : 0);
                int found = 0;
                for (int d = 1; d < ndisp; d++)
                    if (!strncmp(dlog[d].k, "tmv_", 4))
                        found = !strcmp(dlog[d].k, "tmv_t13_n1_w8_r1_pg_s4") && dlog[d].groups == (part ? 128u : 211u) &&
                                dlog[d].v[7] == (part ? 65536u : 107712u) && dlog[d].v[8] == 1683 &&
                                dlog[d].v[9] == 1 &&
                                dlog[d].v[12] == W(&g, 4) + tt[4].scales + (uint64_t)1683 * (5120 / 256) * 64;
                CHECK(found);
            }
            // the prompt's batches (27b-lotes): 6 tokens a dispatch with 16 waves where the split is 1-2, 4 where it
            // is 3-6, the rest 3 or 2 at a time, and the token that 3 at a time leaves alone still alone; each product
            // reads its tokens' int8 rows and writes their rows of Y (or yp27, then tern_sum for its tokens)
            static const struct {
                uint32_t rows, cols, n;
                const char* seq;   // tokens a dispatch, in order
            } bt[] = {{34816, 5120, 32, "666662"}, {16512, 5120, 32, "666662"}, {14336, 5120, 32, "666662"},
                      {5120, 6144, 32, "44444444"}, {5120, 17408, 32, "44444444"}, {107712, 5120, 32, "666662"},
                      {34816, 5120, 19, "6661"}, {34816, 5120, 8, "62"}, {5120, 17408, 8, "44"},
                      {5120, 17408, 7, "421"}, {34816, 5120, 5, "32"}, {34816, 5120, 4, "31"},
                      {5120, 6144, 10, "4321"}, {34816, 5120, 9, "63"}, {34816, 5120, 11, "632"},
                      // (a PS4 Pro in Neo mode, neo.h: batches of up to 64 tokens; the same rule, yp27's rows enough)
                      {34816, 5120, 64, "666666666631"}, {14336, 5120, 64, "666666666631"},
                      {107712, 5120, 64, "666666666631"}, {5120, 17408, 64, "44444444444444431"},
                      {5120, 6144, 64, "44444444444444431"}, {34816, 5120, 48, "66666666"},
                      {5120, 17408, 48, "444444444444"}, {34816, 5120, 63, "66666666663"},
                      {5120, 17408, 61, "4444444444444441"}};
            int bok = 1;
            for (int s = 0; s < (int)(sizeof(bt) / sizeof(bt[0])); s++) {
                uint32_t R = bt[s].rows, Kc = bt[s].cols, ntl = (R + 63) / 64, split = t27_split((ntl * 64 + 511) / 512, 0);
                tt[4].rows = R, tt[4].cols = Kc, g.sign_w[0] = Kc;
                ndisp = 0;
                t27_tl4(&g, 4, X, Y, bt[s].n, 0, R);
                char seq[40] = "";
                uint32_t t0 = 0;
                int ok = 1;
                for (int d = 1; d < ndisp; d++) {
                    if (strncmp(dlog[d].k, "tmv_", 4)) continue;
                    uint32_t nt = (uint32_t)(dlog[d].k[9] - '0'), per = 64 * (nt == 6 ? 16 : 8);   // "tmv_t13_n<nt>_"
                    size_t L = strlen(seq);
                    seq[L] = dlog[d].k[9], seq[L + 1] = 0;
                    const char* want = nt == 6 ? "tmv_t13_n6_w16_r1_c2_s4" : nt == 4 ? "tmv_t13_n4_w8_r1_c1_s4"
                                     : nt == 3 ? "tmv_t13_n3_w8_r1_x_s4" : nt == 2 ? "tmv_t13_n2_w8_r1_x_s4" : NULL;
                    if (want) ok &= !strcmp(dlog[d].k, want) && dlog[d].groups == (ntl * 64 + per - 1) / per * split;
                    else ok &= !strncmp(dlog[d].k, "tmv_t13_n1_", 11);
                    ok &= dlog[d].v[3] == g.q8 + (uint64_t)t0 * Kc && dlog[d].v[4] == g.qdx + (uint64_t)t0 * (Kc / 128) * 4;
                    ok &= dlog[d].v[5] == (split > 1 ? g.yp27 : Y + (uint64_t)t0 * R * 4) && dlog[d].v[9] == split;
                    ok &= split * nt <= 8 * 3;   // (yp27's rows)
                    if (split > 1)
                        ok &= d + 1 < ndisp && !strcmp(dlog[d + 1].k, "tern_sum") &&
                              dlog[d + 1].v[1] == Y + (uint64_t)t0 * R * 4 && dlog[d + 1].v[3] == nt &&
                              dlog[d + 1].v[4] == split;
                    t0 += nt;
                }
                ok &= t0 == bt[s].n && !strcmp(seq, bt[s].seq);
                if (!ok) printf("batch %ux%u, %u tokens: %s (want %s)\n", R, Kc, bt[s].n, seq, bt[s].seq);
                bok &= ok;
            }
            CHECK(bok);
            // /data/garlic_lotes.txt = 0 (tl4m_off): 3 at a time, as before
            g.tl4m_off = 1;
            CHECK(t27_kernels(&g) == 0 && !g.k_tl4m[0] && !g.k_tl4m[1]);
            tt[4].rows = 34816, tt[4].cols = 5120, g.sign_w[0] = 5120;
            ndisp = 0;
            t27_tl4(&g, 4, X, Y, 32, 0, 34816);
            char seq3[40] = "";
            for (int d = 1; d < ndisp; d++)
                if (!strncmp(dlog[d].k, "tmv_", 4)) {
                    size_t L = strlen(seq3);
                    seq3[L] = dlog[d].k[9], seq3[L + 1] = 0;
                }
            CHECK(!strcmp(seq3, "33333333332"));
            g.tl4m_off = 0;
            CHECK(t27_kernels(&g) == 0 && g.k_tl4m[0] && g.k_tl4m[1]);
            const char* n8[] = {"tmv_t13_n8_w8_r1_c1_s4", "tmv_t13_n8_w8_r2_c1_s4"};
            tt[4].rows = 16512, tt[17].rows = 34816, tt[21].rows = 107712, g.n_vh = 48;
            CHECK(t27_yp27_bytes(&g) == 24ull * (16512 + 96) * 4);
            g.neo = 1;
            CHECK(t27_kernels(&g) == 0 && !g.k_tl4m8[0] && !g.k_tl4m8[1] && !g.error[0]);
            CHECK(t27_yp27_bytes(&g) == 48ull * (34816 + 96) * 4);
            ndisp = 0;
            t27_tl4(&g, 4, X, Y, 64, 0, 16512 + 96);
            CHECK(!strcmp(dlog[1].k, "tmv_t13_n6_w16_r1_c2_s4") && dlog[1].groups == 85 && dlog[1].v[9] == 5);
            CHECK(!strcmp(dlog[2].k, "tern_sum"));
            for (int i = 0; i < 2; i++) g.k[i] = *kernel(&g, n8[i]);
            g.nk = 2;
            CHECK(t27_kernels(&g) == 0 && g.k_tl4m8[0] && g.k_tl4m8[1]);
            CHECK(t27_yp27_bytes(&g) == 64ull * (34816 + 96) * 4);
            tt[19].rows = 72 * 1024 - 1, tt[20].rows = 72 * 1024;
            CHECK(t27_yp27_bytes(&g) == 64ull * (72 * 1024 - 1 + 96) * 4);
            tt[19].rows = tt[20].rows = ROWS;
            static const struct {
                uint32_t rows, split, groups, r2;
            } pro[] = {{5120, 8, 80, 0}, {14336, 6, 84, 1}, {16512, 5, 85, 1},
                       {34816, 3, 102, 1}, {107712, 1, 106, 1}};
            for (size_t i = 0; i < sizeof(pro) / sizeof(pro[0]); i++) {
                uint32_t R = pro[i].rows, pitch = R + 96, split = pro[i].split;
                tt[4].rows = R;
                ndisp = 0;
                t27_tl4(&g, 4, X, Y, 64, 1, pitch);
                CHECK(ndisp == (split > 1 ? 17 : 9));
                for (uint32_t t = 0; t < 8; t++) {
                    int d = 1 + t * (split > 1 ? 2 : 1);
                    uint64_t y = Y + (uint64_t)t * 8 * pitch * 4;
                    CHECK(!strcmp(dlog[d].k, n8[pro[i].r2]) && dlog[d].groups == pro[i].groups &&
                          dlog[d].v[3] == g.q8 + (uint64_t)t * 8 * 5120 &&
                          dlog[d].v[5] == (split > 1 ? g.yp27 : y) &&
                          dlog[d].v[9] == split && dlog[d].v[10] == pitch && dlog[d].v[11] == 1);
                    if (split > 1) {
                        CHECK((uint64_t)8 * split * pitch * 4 <= t27_yp27_bytes(&g));
                        CHECK(!strcmp(dlog[d + 1].k, "tern_sum") && dlog[d + 1].v[1] == y &&
                              dlog[d + 1].v[3] == 8 && dlog[d + 1].v[4] == split &&
                              dlog[d + 1].v[5] == pitch && dlog[d + 1].v[6] == 1);
                    }
                }
            }
            tt[4].rows = 34816;
            ndisp = 0;
            t27_mm(&g, 4, X, Y, 1, 0, 34816);
            CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n1_w8_r1_pg_s4") &&
                  dlog[1].groups == 68 && dlog[1].v[9] == 1);
            g.tl4m_off = 1;
            CHECK(t27_kernels(&g) == 0 && !g.k_tl4m8[0] && !g.k_tl4m8[1]);
            g.tl4m_off = g.neo = 0;
            CHECK(t27_kernels(&g) == 0 && !g.k_tl4m8[0] && !g.k_tl4m8[1]);
            tt[17].rows = tt[21].rows = ROWS;
            printf("Neo n8 dispatch, fallback, scratch bounds and unchanged decode checked\n");
            tt[4].rows = ROWS, tt[4].cols = K, g.sign_w[0] = K;
            printf("tl4 variants: one token _pg (split 1-2) or w4_pg (split 4 and qkv), 2-3 tokens _x, checked\n");
            printf("the prompt's batches: 6 a dispatch (split 1-2) or 4 (split 3-6), the rest 3 / 2, the lone token "
                   "alone, checked in %d cases and with /data/garlic_lotes.txt = 0\n", (int)(sizeof(bt) / sizeof(bt[0])));
        }
        // t7 codes have no float variant: asking for float activations is an error
        tt[9].fmt = 16, g.act_f32 = 1, g.tf32 = NULL, g.error[0] = 0;
        CHECK(t27_kernels(&g) == -1 && strstr(g.error, "t13"));
        printf("tl4 products: int8 / float activations per tensor and lm_head's input checked in 4 modes\n");
    }
    // 6. the sliding window: which layers, the ring's bytes, the state after the system prompt, the calls
    {
        uint64_t full = 0;   // the 27B: every 4th layer of 64; the window on 39, 55, 3, 35, 19, 15, 7, 43 (x[15] 0x271B)
        for (int i = 3; i < 64; i += 4) full |= 1ull << i;
        uint64_t want = 0;
        const int wl[8] = {39, 55, 3, 35, 19, 15, 7, 43};
        for (int k = 0; k < 8; k++) want |= 1ull << wl[k];
        CHECK(t27_window_layers(full, 64, 0x271B) == want);
        // layer 14 left out (R1): the file's layers after it move down one, the window with them
        uint64_t full63 = 0, want63 = 0;
        for (int i = 0, f = 0; i < 64; i++) {
            if (i == 14) continue;
            if (i % 4 == 3) full63 |= 1ull << f;
            for (int k = 0; k < 8; k++)
                if (wl[k] == i) want63 |= 1ull << f;
            f++;
        }
        CHECK(t27_window_layers(full63, 63, 0x271B) == want63 && __builtin_popcountll(want63) == 8);
        CHECK(t27_window_layers(full, 64, 0) == 0);
        static Engine w;
        w.n_kv = 4, w.head_dim = 256, w.kv_kbits = 3, w.kv_vbits = 3, w.win = 2048, w.win_ring = 2112;
        uint64_t kb = 0;
        CHECK(t27_ring_bytes(&w, &kb) == 2 * 844800ull && kb == 844800ull);   // (atencion-larga's figure for 3/3)
        w.kv_kbits = 4, w.kv_vbits = 4;
        CHECK(t27_ring_bytes(&w, &kb) == 2ull * 4 * 2112 * 132 && kb == 4ull * 2112 * 132);
        // a short system prompt (500): whole until a write reaches the ring's length
        CHECK(t27_snap_keeps(&w, 500, 500, 1000) && t27_snap_keeps(&w, 500, 2000, 112));
        CHECK(!t27_snap_keeps(&w, 500, 2000, 113) && !t27_snap_keeps(&w, 500, 5000, 1));
        // a long one (3000): it needs keys 953.. on, so it holds 65 positions past it
        CHECK(t27_snap_keeps(&w, 3000, 3000, 65) && !t27_snap_keeps(&w, 3000, 3000, 66));
        CHECK(t27_snap_keeps(&w, 0, 9000, 1));
        w.win = 0;
        CHECK(t27_snap_keeps(&w, 500, 9000, 100));   // (no window: nothing to lose here)
        w.win = 2048;
        // the calls: a windowed layer (7): ring (split 0, seq 2112), window 2048; a layer without it (11): the 8K
        // blocks (seq 8192, tq_split) and attn_long; then a failure: 0, an error, win_bad
        w.win_layers = 1ull << 7, w.tq_split = 0x7700000;
        ndisp = 0, win_ok = 1;
        CHECK(t27_attn(&w, 11, 0x100, 9, 0x200, 0x300, 0x400, 0x500, 4000, 32, 9, 0x600, 6144) == 1);
        CHECK(ndisp == 2 && !strcmp(dlog[0].k, "attn_long_qk_w") && !strcmp(dlog[1].k, "attn_long"));
        CHECK(dlog[0].v[4] == (0x7700000 & 0xFFFFFFFFu) && dlog[0].v[5] == 8192 && dlog[0].v[6] == 4000);
        CHECK(dlog[1].v[4] == 0x7700000 && dlog[1].v[5] == 4000 && dlog[1].v[6] == 32 && dlog[1].v[7] == 0x600 &&
              dlog[1].v[8] == 6144);
        ndisp = 0;
        CHECK(t27_attn(&w, 7, 0x100, 9, 0x200, 0x300, 0x400, 0x500, 4000, 32, 9, 0x600, 6144) == 1);
        CHECK(ndisp == 2 && !strcmp(dlog[0].k, "attn_long_qk_w") && !strcmp(dlog[1].k, "attn_long_w"));
        CHECK(dlog[0].v[0] == 0x100 && dlog[0].v[2] == 0x400 && dlog[0].v[3] == 0x500 && dlog[0].v[4] == 0 &&
              dlog[0].v[5] == 2112 && dlog[0].v[6] == 4000 && dlog[0].v[7] == 32);
        CHECK(dlog[1].v[4] == 0 && dlog[1].v[5] == 2112 && dlog[1].v[6] == 2048 && dlog[1].v[7] == 4000 &&
              dlog[1].v[8] == 32 && dlog[1].v[9] == 0x600 && dlog[1].v[10] == 6144 && !w.win_bad);
        win_ok = 0, w.error[0] = 0;
        CHECK(t27_attn(&w, 7, 0x100, 9, 0x200, 0x300, 0x400, 0x500, 4000, 32, 9, 0x600, 6144) == 0);
        CHECK(w.win_bad == 1 && strstr(w.error, "layer 7") && strstr(w.error, "windowed"));
        win_ok = 1;
        printf("sliding window: layers, ring bytes, the system prompt's state and the calls checked\n");
    }
    // 7. lm_head's slot: the code pack read into its three places (codes, 4-bit scales, row floats), the slot's ids,
    // and back to the chat pack; and what asks for code
    {
        CHECK(code_signals("mira:\n```python\nprint(1)\n```") && code_signals("def f(x): return x") &&
              code_signals("import os") && code_signals("#include <stdio.h>") && code_signals("a function that"));
        CHECK(!code_signals("hola, ¿qué tal?") && !code_signals("the capital of Peru") && !code_signals(NULL));
        enum { HR = 256, HC = 1024, PC = 1000, R0 = 128, PR = 128, PN = HC / 256 * 64 };
        uint32_t psize = PR / 64 * PC + PR / 64 * PN + PR * 4;
        static uint8_t gpu[HR / 64 * PC + HR / 64 * PN + HR * 4 + 64], before[sizeof(gpu)];
        static uint8_t pk[2][HR / 64 * PC + HR / 64 * PN + HR * 4];
        for (size_t i = 0; i < sizeof(gpu); i++) gpu[i] = (uint8_t)next_rand();
        memcpy(before, gpu, sizeof(gpu));
        char pp[512];
        snprintf(pp, sizeof(pp), "%s/engine_t27_packs.bin", dir);
        FILE* pf = fopen(pp, "wb");
        for (int w = 0; w < 2; w++) {
            for (uint32_t i = 0; i < psize; i++) pk[w][i] = (uint8_t)next_rand();
            fwrite(pk[w], 1, psize, pf);
        }
        fclose(pf);
        static Engine q;
        static Tensor qt[12];
        static uint32_t ids[HR], slot1[PR], slot0[PR];
        q.t = qt, q.mem = gpu, q.head_idx = 3, q.t27_extra = 4, q.packs = 1, q.pack_r0 = R0, q.pack_rows = PR;
        q.tsc_freq = 1, q.ids = ids, q.ids_slot[0] = slot0, q.ids_slot[1] = slot1;
        qt[3].fmt = 20, qt[3].rows = HR, qt[3].cols = HC, qt[3].scales = HR / 64 * PC, qt[3].off = 0;
        qt[8].off = 0, qt[8].size = psize, qt[9].off = psize, qt[9].size = psize;   // (chat pack, code pack)
        for (int i = 0; i < HR; i++) ids[i] = 1000 + i;
        for (int i = 0; i < PR; i++) slot0[i] = 1000 + R0 + i, slot1[i] = 5000 + i;
        q.fd = open(pp, O_RDONLY | O_BINARY);
        uint64_t dst[3], len[3];
        t27_pack_ranges(&q, dst, len);
        CHECK(dst[0] == (uint64_t)R0 / 64 * PC && len[0] == (uint64_t)PR / 64 * PC);
        CHECK(dst[1] == (uint64_t)HR / 64 * PC + R0 / 64 * PN && len[1] == (uint64_t)PR / 64 * PN);
        CHECK(dst[2] == (uint64_t)HR / 64 * PC + HR / 64 * PN + R0 * 4 && len[2] == (uint64_t)PR * 4);
        CHECK(t27_pack(&q, 1) == 0 && q.pack_cur == 1);
        int same = 1, outside = 1;
        uint64_t o = 0;
        for (int k = 0; k < 3; k++) same &= !memcmp(gpu + dst[k], pk[1] + o, len[k]), o += len[k];
        for (size_t i = 0; i < sizeof(gpu); i++) {
            int in = 0;
            for (int k = 0; k < 3; k++) in |= i >= dst[k] && i < dst[k] + len[k];
            if (!in) outside &= gpu[i] == before[i];
        }
        CHECK(same && outside);   // (the code pack in its three places, the rest of lm_head as it was)
        CHECK(ids[R0 - 1] == 1000 + R0 - 1 && ids[R0] == 5000 && ids[HR - 1] == 5000 + PR - 1);
        CHECK(t27_pack(&q, 1) == 0);   // (already the code pack: nothing read)
        CHECK(t27_pack(&q, 0) == 0 && q.pack_cur == 0 && ids[R0] == 1000 + R0);
        same = 1, o = 0;
        for (int k = 0; k < 3; k++) same &= !memcmp(gpu + dst[k], pk[0] + o, len[k]), o += len[k];
        CHECK(same);
        qt[9].size = psize - 4, q.error[0] = 0;   // (a pack of the wrong size: refused)
        CHECK(t27_pack(&q, 1) == -1 && strstr(q.error, "code pack") && q.pack_cur == 0);
        qt[9].size = psize, qt[9].off = psize + psize / 2, q.error[0] = 0;   // (the file ends half way through it:
        CHECK(t27_pack(&q, 1) == -1 && strstr(q.error, "cannot read") && q.pack_cur == -1);   // neither pack is set)
        qt[9].off = psize;   // (so the next call reads it again, whole)
        CHECK(t27_pack(&q, 1) == 0 && q.pack_cur == 1);
        same = 1, o = 0;
        for (int k = 0; k < 3; k++) same &= !memcmp(gpu + dst[k], pk[1] + o, len[k]), o += len[k];
        CHECK(same);
        close(q.fd);
        remove(pp);
        printf("lm_head's slot: the packs' three parts, the slot's ids, back and forth, and what asks for code checked\n");
    }
    {   // the parked state (engine.h park_*): its size, its place at the top of the 32K cache, its floor, the rings' copies
        static Engine p;
        static uint64_t pkc[64], pvc[64];
        memset(&p, 0, sizeof(p));
        p.t27 = 1, p.n_layers = 64, p.n_kv = 4, p.head_dim = 256, p.kv_kbits = 3, p.kv_vbits = 3;
        p.kc = pkc, p.vc = pvc;
        for (uint32_t i = 3; i < 64; i += 4) p.full_mask |= 1ull << i;   // 16 full-attention layers
        for (uint32_t i = 3, j = 0; i < 64; i += 4, j++)
            if (j % 2) p.win_layers |= 1ull << i;   // 8 of them with the window
        p.win = 2048, p.win_ring = 2112;
        p.k_copy = kernel(&p, "copy");
        uint64_t kb = 4ull * 8192 * (256 * 3 / 8 + 4), S = 8 * 2 * kb, all = 0x100000000ull;   // 50 MiB a block
        p.tq_split = S, p.snap_buf = all + 3 * S, p.snap_cap = S, p.snap_floor = 3 * 8192;
        uint64_t rb = t27_ring_bytes(&p, NULL);
        CHECK(rb == 1650u * 1024);
        for (uint32_t i = 0, r = 0; i < 64; i++)
            if (p.win_layers >> i & 1) pkc[i] = 0x200000000ull + r++ * rb, pvc[i] = pkc[i] + rb / 2;
        uint64_t state = 189000ull * 256 + 5120 * 4;   // (about the 27B's: 46.14 MiB with the MTP head's carry)
        uint64_t bytes = t27_park_bytes(&p, state);
        CHECK(bytes == ((state + 255) & ~255ull) + 8 * rb);   // the state, then 8 rings (59 MiB: more than a block)
        uint32_t reach = 1;
        uint64_t at = t27_park_place(&p, bytes, &reach);
        CHECK(at == all + 4 * S - bytes && at % 256 == 0);   // the top of the cache, down into the third block
        CHECK(at >= all + 2 * S && at < all + 3 * S && reach == 16384);
        uint64_t small = t27_park_bytes(&p, state) - 8 * rb;   // (as without the window: it fits the last block)
        CHECK(t27_park_place(&p, small, &reach) >= all + 3 * S && reach == 24576);
        CHECK(t27_park_place(&p, 3 * S, &reach) == all + S && reach == 8192);
        CHECK(t27_park_place(&p, 3 * S + 256, &reach) == 0 && reach == 0);   // (never in the first block)
        p.snap_floor = 0, p.snap_cap = state, p.snap_buf = 0x300000000ull;   // 16K: the system prompt's copy apart
        CHECK(t27_park_place(&p, bytes, &reach) == 0 && reach == 0);
        p.snap_floor = 3 * 8192, p.snap_cap = S, p.snap_buf = all + 3 * S, p.t27 = 0;   // (not the 27B)
        CHECK(t27_park_place(&p, bytes, &reach) == 0);
        p.t27 = 1;
        // the rings: one copy each, whole, to the park after the state (save) and back (load)
        uint64_t rings = at + ((state + 255) & ~255ull);
        for (int save = 1; save >= 0; save--) {
            ndisp = 0;
            t27_park_rings(&p, rings, save);
            int ok = ndisp == 8;
            for (uint32_t i = 0, r = 0; ok && i < 64; i++) {
                if (!(p.win_layers >> i & 1)) continue;
                const Disp* d = &dlog[r];
                uint64_t src = save ? pkc[i] : rings + r * rb, dst = save ? rings + r * rb : pkc[i];
                ok = !strcmp(d->k, "copy") && !strcmp(d->spec, "ppu") && d->v[0] == src && d->v[1] == dst &&
                     d->v[2] == rb / 4 && d->groups == (rb / 4 + 255) / 256;
                r++;
            }
            CHECK(ok);
            CHECK(rings + 8 * rb == all + 4 * S);   // (the last ring ends at the top of the cache)
        }
        p.win = 0;   // without the window: no rings
        ndisp = 0;
        t27_park_rings(&p, rings, 1);
        CHECK(ndisp == 0 && t27_park_bytes(&p, state) == ((state + 255) & ~255ull));
        p.win = 2048;
        // what drops it: a write before what it stands for, or one that reaches its place
        p.park_n = 1000, p.park_floor = 16384;
        CHECK(t27_park_keeps(&p, 1000, 64) && t27_park_keeps(&p, 5000, 1));
        CHECK(!t27_park_keeps(&p, 999, 1) && !t27_park_keeps(&p, 0, 2000));
        CHECK(t27_park_keeps(&p, 16380, 4) && !t27_park_keeps(&p, 16380, 5) && !t27_park_keeps(&p, 20000, 1));
        p.park_n = 0;
        CHECK(t27_park_keeps(&p, 0, 1));
        printf("parked state: %.2f MiB with the rings, floor %u; the rings copied whole, both ways; what drops it\n",
               bytes / 1048576.0, 16384u);
    }
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
