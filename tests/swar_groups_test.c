// Host test for chat/engine_swar.inc (the 9B's SWAR products), the file included as engine.c includes it, with stubs
// for the GPU that log every dispatch: which kernels the prompt's products run, on which rows and with which buffers.
// Groups of 16 and 8 tokens when the shape has the corresponding tuned variants, the rest in groups of
// up to 4 as before; none of 8 when kernels.bin lacks them, /data/garlic_lotes.txt turned them off, the shape was not
// timed, its variant is missing for the format, or swar_fixed is set. Split-K with 8 tokens: the parts go to yp and
// sum_split adds 8 rows; a matrix taller than yp's rows runs the plain 8 waves instead.
// Build and run (from the repository's root):
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/swar_groups_test.c -o build/swar_groups_test.exe && build/swar_groups_test.exe chat/assets_9b/kernels.bin
// The argument (optional): a kernels.bin whose kernel names stand for "what kernels.bin has"; without it, the names
// shaders/swar8.h makes.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

static int fails, checks;
#define CHECK(c)                                                              \
    do {                                                                      \
        checks++;                                                             \
        if (!(c)) {                                                           \
            fails++;                                                          \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);               \
        }                                                                     \
    } while (0)

// ---- stubs for what engine.c gives the included file ----
static char have[320][32];   // the kernel names "in kernels.bin"
static int nhave;
static GpuKernel kpool[320];
static int nkpool;
static const GpuKernel* named(const char* name) {   // one kernel object per name
    for (int i = 0; i < nkpool; i++)
        if (!strcmp(kpool[i].name, name)) return &kpool[i];
    snprintf(kpool[nkpool].name, sizeof(kpool[nkpool].name), "%s", name);
    return &kpool[nkpool++];
}
static const GpuKernel* kernel_opt(Engine* e, const char* name) {
    (void)e;
    for (int i = 0; i < nhave; i++)
        if (!strcmp(have[i], name)) return named(name);
    return NULL;
}
typedef struct {
    char k[32];
    uint64_t v[12];
    uint32_t groups, threads;
} Disp;
static Disp dlog[64];
static uint64_t cur[12];
static int ndisp;
static int nbarrier;   // barriers emitted (one after every barriered dispatch, one for a run of independent ones)
static void dispatch(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e, (void)a;
    if (ndisp == 64) return;
    memcpy(dlog[ndisp].v, cur, sizeof(cur));
    snprintf(dlog[ndisp].k, sizeof(dlog[ndisp].k), "%s", k ? k->name : "(none)");
    dlog[ndisp].groups = g, dlog[ndisp++].threads = t;
    nbarrier++;
}
static void dispatch_nobarrier(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e, (void)a;
    if (ndisp == 64) return;
    memcpy(dlog[ndisp].v, cur, sizeof(cur));
    snprintf(dlog[ndisp].k, sizeof(dlog[ndisp].k), "%s", k ? k->name : "(none)");
    dlog[ndisp].groups = g, dlog[ndisp++].threads = t;
}
static void dispatch_barrier(Engine* e) {
    (void)e;
    nbarrier++;
}
static uint64_t test_args(const char* spec, ...) {
    va_list ap;
    va_start(ap, spec);
    for (int i = 0; spec[i] && i < 12; i++) cur[i] = spec[i] == 'p' ? va_arg(ap, uint64_t) : (uint64_t)va_arg(ap, unsigned);
    va_end(ap);
    return 0;
}
#define args(e, spec, ...) ((void)(e), test_args(spec, __VA_ARGS__))
static uint64_t W(Engine* e, uint32_t idx) { return e->t[idx].gpu; }

#include "engine_swar.inc"

// ---- the engine's state as load_kernels and swar_tune leave it ----
enum { DOWN, GATEUP, DIN, TALL, OUT, NT };
static Tensor T[NT];
static Engine E;
static const char* const NEW8[7] = {"swar_mv8_w8",  "swar_mv8_w8_r4", "swar_mv8_w8_s2", "swar_mv8_w4_r2_o5",
                                    "swar3_mv8_w8", "swar3_mv8_w4",   "swar3_mv8_w4_r2"};
static const char* const NEW16[] = {"swar_mv16_w4_r4", "swar_mv16_w8_r4", "swar3_mv16_w4_r4", "swar3_mv16_w8_r4"};
#define X8 0x100000000ull
#define DX8 0x200000000ull
#define INIT8 0x300000000ull
#define YP 0x400000000ull
#define Y0 0x500000000ull
#define GATE 0x600000000ull

static int setup(int on) {
    static const char* var[SWAR_NV] = {"w4", "w8", "w16", "w8_s2", "w8_s4", "w4_s2", "w4_s4", "w4_o6", "w8_o6"};
    memset(&E, 0, sizeof(E));
    for (int n = 0; n < 4; n++)
        for (int v = 0; v < SWAR_NV; v++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "swar_mv%d_%s", n + 1, var[v]);
            E.k_swar[n][v] = v < 7 ? named(nm) : NULL;
            snprintf(nm, sizeof(nm), "swar3_mv%d_%s", n + 1, var[v]);
            E.k_swar3[n][v] = v == 2 ? NULL : named(nm);
        }
    E.k_qx8 = named("quant_x8"), E.k_sumsplit = named("sum_split");
    E.x8 = X8, E.dx8 = DX8, E.init8 = INIT8, E.yp = YP, E.yp_rows = 12416;
    int n8 = swar8_kernels(&E, on);
    swar16_kernels(&E, on);
    swar_gemm_kernels(&E, on);
    // the 9B's shapes, and a q4s one taller than yp's rows
    T[DOWN] = (Tensor){.rows = 4096, .cols = 12288, .fmt = 6, .scales = 0x1000, .gpu = 0x10000000};
    T[GATEUP] = (Tensor){.rows = 24576, .cols = 4096, .fmt = 8, .scales = 0x2000, .gpu = 0x20000000};
    T[DIN] = (Tensor){.rows = 12416, .cols = 4096, .fmt = 6, .scales = 0x3000, .gpu = 0x30000000};
    T[TALL] = (Tensor){.rows = 24576, .cols = 4096, .fmt = 6, .scales = 0x4000, .gpu = 0x40000000};
    T[OUT] = (Tensor){.rows = 4096, .cols = 4096, .fmt = 6, .scales = 0x5000, .gpu = 0x50000000};
    E.t = T, E.n_tensors = NT;
    // swar_tune's table (OUT is left out: a shape it has not timed)
    struct { int i; uint8_t v[4], v8; } tab[4] = {
        {DOWN, {1, 1, 3, 3}, 1},     // 1..4: w8, w8, s2, s2; 8: w8_r4
        {GATEUP, {0, 0, 0, 0}, 4},   // q3s: w4; 8: w4_r2
        {DIN, {0, 0, 1, 1}, 3},      // 8: w8_s2 (12416 rows: its parts fit yp)
        {TALL, {0, 0, 0, 0}, 3},     // 8: w8_s2, but 24576 rows: the plain w8
    };
    E.swar_n = 4;
    for (int k = 0; k < 4; k++) {
        E.swar_tab[k].rows = T[tab[k].i].rows, E.swar_tab[k].cols = T[tab[k].i].cols, E.swar_tab[k].fmt = T[tab[k].i].fmt;
        memcpy(E.swar_tab[k].v, tab[k].v, 4);
        E.swar_tab[k].v8 = tab[k].v8;
        E.swar_tab[k].v16 = 255;
    }
    ndisp = 0, nbarrier = 0;
    return n8;
}

// a product's dispatch at i: kernel k on rows t0.. of tensor ti, output y, with or without its sum_split after
static int is_mv(int i, const char* k, int ti, uint32_t t0, uint64_t y, uint32_t groups, uint32_t threads,
                 uint32_t acc, uint64_t gate) {
    const Tensor* t = &T[ti];
    uint32_t nb = t->cols / 32;
    const Disp* d = &dlog[i];
    int ok = i < ndisp && !strcmp(d->k, k) && d->v[0] == t->gpu && d->v[1] == t->gpu + t->scales &&
             d->v[2] == X8 + (uint64_t)t0 * t->cols * 4 && d->v[3] == DX8 + (uint64_t)t0 * nb * 4 &&
             d->v[4] == INIT8 + (uint64_t)t0 * nb * 4 && d->v[5] == y && d->v[6] == t->cols && d->v[7] == t->rows &&
             d->v[8] == acc && d->v[9] == gate && d->groups == groups && d->threads == threads;
    if (!ok && i < ndisp)
        printf("  dispatch %d: %s y %llx groups %u threads %u (wanted %s y %llx groups %u threads %u)\n", i, d->k,
               (unsigned long long)d->v[5], d->groups, d->threads, k, (unsigned long long)y, groups, threads);
    return ok;
}
static int is_sum(int i, uint64_t y, uint32_t n, uint32_t S, uint32_t acc, uint64_t gate) {
    const Disp* d = &dlog[i];
    return i < ndisp && !strcmp(d->k, "sum_split") && d->v[0] == YP && d->v[1] == y && d->v[2] == n && d->v[3] == S &&
           d->v[4] == acc && d->v[5] == gate && d->groups == (n + 255) / 256 && d->threads == 256;
}
static uint64_t yrow(int ti, uint32_t t0) { return Y0 + (uint64_t)t0 * T[ti].rows * 4; }

int main(int argc, char** argv) {
    // what kernels.bin has: the names of the one given, or the 1..4-token set and swar8.h's
    if (argc > 1) {
        FILE* f = fopen(argv[1], "rb");
        uint32_t h[3] = {0};
        if (!f || fread(h, 4, 3, f) != 3 || memcmp(h, "PKRN", 4)) {
            printf("cannot read %s\n", argv[1]);
            return 1;
        }
        for (uint32_t i = 0; i < h[1] && nhave < 256; i++) {
            unsigned char r[52];
            if (fread(r, 1, 52, f) != 52) break;
            memcpy(have[nhave], r, 31);
            have[nhave++][31] = 0;
        }
        fclose(f);
        printf("%s: %d kernels\n", argv[1], nhave);
    } else {
        for (int i = 0; i < 7; i++) snprintf(have[nhave++], 32, "%s", NEW8[i]);
        for (int i = 0; i < 4; i++) snprintf(have[nhave++], 32, "%s", NEW16[i]);
    }

    // the 8-token kernels: q4s w8 / w8_r4 / w4_r2_o5 / w8_s2, q3s w8 / w4_r2 / w4, in their slots
    CHECK(setup(1) == (argc > 1 ? 6 + (kernel_opt(&E, NEW8[3]) != NULL) : 7));
    for (int v = 0; v < SWAR8_NV; v++) {
        CHECK((E.k_swar8[v] != NULL) == (v < 4 && (v != 2 || kernel_opt(&E, NEW8[3]))));
        CHECK((E.k_swar38[v] != NULL) == (v == 0 || v >= 4));
        char nm[32];
        snprintf(nm, sizeof(nm), "swar_mv8_%s", swar8_names[v]);
        CHECK(!E.k_swar8[v] || !strcmp(E.k_swar8[v]->name, nm));
        snprintf(nm, sizeof(nm), "swar3_mv8_%s", swar8_names[v]);
        CHECK(!E.k_swar38[v] || !strcmp(E.k_swar38[v]->name, nm));
    }

    // down, 32 rows (a batch of the prompt): quant_x8 once, then 4 reads of 8 with w8_r4
    setup(1);
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 32, 1, 0);
    CHECK(ndisp == 5 && !strcmp(dlog[0].k, "quant_x8") && dlog[0].v[0] == 0x900000000ull && dlog[0].v[4] == 32 * 384);
    for (int g = 0; g < 4; g++) CHECK(is_mv(1 + g, "swar_mv8_w8_r4", DOWN, 8 * g, yrow(DOWN, 8 * g), 32, 512, 1, 0));
    CHECK(nbarrier == 2);   // quant_x8's, then one for all four chunks (they write disjoint rows)

    // 13 rows: 8, then 4 with s2 (parts in yp, sum_split adds 4 rows), then 1 with w8
    setup(1);
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 13, 0, 0);
    CHECK(ndisp == 5);
    CHECK(is_mv(1, "swar_mv8_w8_r4", DOWN, 0, Y0, 32, 512, 0, 0));
    CHECK(is_mv(2, "swar_mv4_w8_s2", DOWN, 8, YP, 64, 512, 0, 0));
    CHECK(is_sum(3, yrow(DOWN, 8), 4 * 4096, 2, 0, 0));
    CHECK(is_mv(4, "swar_mv1_w8", DOWN, 12, yrow(DOWN, 12), 32, 512, 0, 0));

    // 7 rows: no group of 8 (4 + 3)
    setup(1);
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 7, 0, 0);
    CHECK(ndisp == 5 && is_mv(1, "swar_mv4_w8_s2", DOWN, 0, YP, 64, 512, 0, 0) && is_sum(2, Y0, 4 * 4096, 2, 0, 0) &&
          is_mv(3, "swar_mv3_w8_s2", DOWN, 4, YP, 64, 512, 0, 0) && is_sum(4, yrow(DOWN, 4), 3 * 4096, 2, 0, 0));

    // DeltaNet in, 8 rows, split in 2: 16 rows of parts in yp, sum_split adds 8 rows; the gate goes to both
    setup(1);
    swar_mm(&E, DIN, 0x900000000ull, Y0, 8, 1, GATE);
    CHECK(ndisp == 3 && dlog[0].v[5] == GATE);
    CHECK(is_mv(1, "swar_mv8_w8_s2", DIN, 0, YP, 97 * 2, 512, 1, GATE));
    CHECK(is_sum(2, Y0, 8 * 12416, 2, 1, GATE));
    CHECK(nbarrier == 4);   // split-K shares yp between the product and sum_split: every barrier stays

    // q3s gate+up, 16 rows: 2 reads with swar3 w4_r2 (4 waves)
    setup(1);
    swar_mm(&E, GATEUP, 0x900000000ull, Y0, 16, 0, 0);
    CHECK(ndisp == 3 && is_mv(1, "swar3_mv8_w4_r2", GATEUP, 0, Y0, 192, 256, 0, 0) &&
          is_mv(2, "swar3_mv8_w4_r2", GATEUP, 8, yrow(GATEUP, 8), 192, 256, 0, 0));

    // Older blobs: a recorded 16-token selection is not usable when the symbol is missing.
    setup(1);
    E.swar_tab[0].v16 = 1;
    E.k_swar16[1] = NULL;
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 16, 0, 0);
    CHECK(ndisp == 3 && is_mv(1, "swar_mv8_w8_r4", DOWN, 0, Y0, 32, 512, 0, 0) &&
          is_mv(2, "swar_mv8_w8_r4", DOWN, 8, yrow(DOWN, 8), 32, 512, 0, 0));

    setup(1);
    if (E.k_swar16[1] && E.k_swar316[0]) {
        E.swar_tab[0].v16 = 1;
        swar_mm(&E, DOWN, 0x900000000ull, Y0, 64, 1, GATE);
        CHECK(ndisp == 5 && !strcmp(dlog[0].k, "quant_x8") && dlog[0].v[4] == 64 * 384 && dlog[0].v[5] == GATE);
        for (int g = 0; g < 4; g++)
            CHECK(is_mv(1 + g, NEW16[1], DOWN, 16 * g, yrow(DOWN, 16 * g), 32, 512, 1, GATE));

        setup(1);
        E.swar_tab[1].v16 = 0;
        swar_mm(&E, GATEUP, 0x900000000ull, Y0, 16, 0, 0);
        CHECK(ndisp == 2 && is_mv(1, NEW16[2], GATEUP, 0, Y0, 192, 256, 0, 0));

        setup(1);
        E.swar_tab[1].v16 = 0;
        swar_mm(&E, GATEUP, 0x900000000ull, Y0, 29, 0, 0);
        CHECK(ndisp == 5 && is_mv(1, NEW16[2], GATEUP, 0, Y0, 192, 256, 0, 0) &&
              is_mv(2, "swar3_mv8_w4_r2", GATEUP, 16, yrow(GATEUP, 16), 192, 256, 0, 0) &&
              is_mv(3, "swar3_mv4_w4", GATEUP, 24, yrow(GATEUP, 24), 192, 256, 0, 0) &&
              is_mv(4, "swar3_mv1_w4", GATEUP, 28, yrow(GATEUP, 28), 192, 256, 0, 0));
    } else {
        CHECK(argc > 1 && !E.k_swar16[1] && !E.k_swar316[0]);
    }

    // taller than yp's rows: split-K would not fit, the plain 8 waves
    setup(1);
    swar_mm(&E, TALL, 0x900000000ull, Y0, 8, 0, 0);
    CHECK(ndisp == 2 && is_mv(1, "swar_mv8_w8", TALL, 0, Y0, 192, 512, 0, 0));

    // already in int8 (swar_mm8 / HEAD_MM: no quant_x8), 8 rows
    setup(1);
    swar_groups(&E, &T[DOWN], W(&E, DOWN), 8, Y0, 1, 0);
    CHECK(ndisp == 1 && is_mv(0, "swar_mv8_w8_r4", DOWN, 0, Y0, 32, 512, 1, 0));

    // a shape swar_tune has not timed: groups of 4 with the default (w8 below 16384 rows)
    setup(1);
    swar_mm(&E, OUT, 0x900000000ull, Y0, 16, 0, 0);
    CHECK(ndisp == 5);
    for (int g = 0; g < 4; g++) CHECK(is_mv(1 + g, "swar_mv4_w8", OUT, 4 * g, yrow(OUT, 4 * g), 32, 512, 0, 0));

    // v8 255 (no 8-token variant matched or beat 4 + 4): groups of 4
    setup(1);
    E.swar_tab[0].v8 = 255;
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 8, 0, 0);
    CHECK(ndisp == 5 && is_mv(1, "swar_mv4_w8_s2", DOWN, 0, YP, 64, 512, 0, 0) &&
          is_mv(3, "swar_mv4_w8_s2", DOWN, 4, YP, 64, 512, 0, 0));

    // a variant the format lacks (q3s with w8_r4): groups of 4
    setup(1);
    E.swar_tab[1].v8 = 1;
    swar_mm(&E, GATEUP, 0x900000000ull, Y0, 8, 0, 0);
    CHECK(ndisp == 3 && is_mv(1, "swar3_mv4_w4", GATEUP, 0, Y0, 192, 256, 0, 0) &&
          is_mv(2, "swar3_mv4_w4", GATEUP, 4, yrow(GATEUP, 4), 192, 256, 0, 0));

    // swar_fixed (tests: one variant everywhere): groups of 4 only
    setup(1);
    swar_fixed = 0;
    E.swar_tab[0].v16 = 1;
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 16, 0, 0);
    CHECK(ndisp == 5);
    for (int g = 0; g < 4; g++) CHECK(is_mv(1 + g, "swar_mv4_w4", DOWN, 4 * g, yrow(DOWN, 4 * g), 32, 256, 0, 0));
    swar_fixed = -1;

    // /data/garlic_lotes.txt = 0: no 8-token kernels, the batch of 32 in 8 groups of 4 as before
    CHECK(setup(0) == 0);
    for (int v = 0; v < SWAR8_NV; v++) CHECK(!E.k_swar8[v] && !E.k_swar38[v]);
    for (int v = 0; v < SWAR16_NV; v++) CHECK(!E.k_swar16[v] && !E.k_swar316[v]);
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 32, 0, 0);
    CHECK(ndisp == 17);
    for (int g = 0; g < 8; g++)
        CHECK(is_mv(1 + 2 * g, "swar_mv4_w8_s2", DOWN, 4 * g, YP, 64, 512, 0, 0) &&
              is_sum(2 + 2 * g, yrow(DOWN, 4 * g), 4 * 4096, 2, 0, 0));

    // A Neo batch uses GEMM only at a winning size, with strips for the tail.
    static const char* const gemm_names[7] = {
        "swar_gemm16_q4s", "swar_gemm16_q3s", "swar_gemm16_r64_q4s",
        "swar_gemm16_s2_q4s", "swar_gemm16_s4_q4s", "swar_gemm32_q4s", "swar_gemm32_q3s",
    };
    for (int i = 0; i < 7; i++) {
        if (!kernel_opt(&E, gemm_names[i])) snprintf(have[nhave++], 32, "%s", gemm_names[i]);
    }
    for (int s = 0; s < 3; s++) {
        uint32_t n = 16u << s;
        for (int i = 0; i < 2; i++) {
            int ti = i ? GATEUP : DOWN;
            const char* name = i ? "swar_gemm16_q3s" : "swar_gemm16_q4s";
            setup(1);
            E.swar_tab[i].gemm[s] = 1;   // v=0: gemm16
            swar_mm(&E, ti, 0x900000000ull, Y0, n, 1, GATE);
            CHECK(ndisp == 2 && nbarrier == 2 && dlog[0].v[4] == n * T[ti].cols / 32 &&
                  is_mv(1, name, ti, 0, Y0, (T[ti].rows / 128) * (n / 16), 256, 1, GATE));
        }
    }
    setup(1);
    E.swar_tab[0].gemm[1] = 1;   // only 32 won (gemm16)
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 40, Y0, 1, GATE);
    CHECK(ndisp == 2 && nbarrier == 1 && is_mv(0, "swar_gemm16_q4s", DOWN, 0, Y0, 64, 256, 1, GATE) &&
          is_mv(1, "swar_mv8_w8_r4", DOWN, 32, yrow(DOWN, 32), 32, 512, 1, GATE));
    setup(1);
    E.swar_tab[0].gemm[0] = 1;   // 16's result must not override a loss at 32
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 32, Y0, 0, 0);
    CHECK(ndisp == 4 && is_mv(0, "swar_mv8_w8_r4", DOWN, 0, Y0, 32, 512, 0, 0));

    // GEMM v2 variants: r64 (64 rows/WG, 2x WGs, no yp), s2/s4 (split-K -> yp + sum_split), gemm32 (32 tok/WG)
    setup(1);
    E.swar_tab[0].gemm[0] = 2;   // v=1: gemm16_r64 at n=16 -> 64 WGs
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 16, Y0, 1, GATE);
    CHECK(ndisp == 1 && nbarrier == 1 && is_mv(0, "swar_gemm16_r64_q4s", DOWN, 0, Y0, 64, 256, 1, GATE));

    setup(1);
    E.yp_floats = 524288;
    E.swar_tab[0].gemm[2] = 3;   // v=2: gemm16_s2 at n=64 -> 256 WGs into yp + sum_split
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 64, Y0, 1, GATE);
    CHECK(ndisp == 2 && nbarrier == 3 &&
          is_mv(0, "swar_gemm16_s2_q4s", DOWN, 0, YP, 256, 256, 64 * 4096, GATE) &&
          is_sum(1, Y0, 64 * 4096, 2, 1, GATE));

    setup(1);
    E.yp_floats = 524288;
    E.swar_tab[0].gemm[1] = 4;   // v=3: gemm16_s4 at n=32 -> 256 WGs into yp + sum_split
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 32, Y0, 0, GATE);
    CHECK(ndisp == 2 && nbarrier == 3 &&
          is_mv(0, "swar_gemm16_s4_q4s", DOWN, 0, YP, 256, 256, 32 * 4096, GATE) &&
          is_sum(1, Y0, 32 * 4096, 4, 0, GATE));

    setup(1);
    E.yp_floats = 524288;
    E.swar_tab[0].gemm[2] = 4;   // v=3: gemm16_s4 at n=64 needs 4*64*4096 > yp_floats -> falls back to strips
    swar_groups(&E, &T[DOWN], T[DOWN].gpu, 64, Y0, 0, 0);
    CHECK(ndisp == 8 && is_mv(0, "swar_mv8_w8_r4", DOWN, 0, Y0, 32, 512, 0, 0));

    setup(1);
    E.swar_tab[1].gemm[2] = 5;   // v=4: gemm32 q3s at n=64 -> 192 * 2 = 384 WGs
    swar_groups(&E, &T[GATEUP], T[GATEUP].gpu, 64, Y0, 0, GATE);
    CHECK(ndisp == 1 && nbarrier == 1 && is_mv(0, "swar_gemm32_q3s", GATEUP, 0, Y0, 384, 256, 0, GATE));

    setup(0);
    for (int v = 0; v < SWAR_GEMM_NV; v++) CHECK(!E.k_swar_gemm[v] && !E.k_swar3_gemm[v]);

    // 9B decode variants: q4s w4_s2 / w4_s4 (4 waves, split 2/4), q3s w4_o6 / w8_o6, and fallback on missing kernel / tall rows
    setup(1);
    E.swar_tab[0].v[3] = 5;   // DOWN (4096x12288) n=4 -> w4_s2
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 4, 0, 0);
    CHECK(ndisp == 3 && is_mv(1, "swar_mv4_w4_s2", DOWN, 0, YP, 64, 256, 0, 0) && is_sum(2, Y0, 4 * 4096, 2, 0, 0));

    setup(1);
    E.swar_tab[0].v[2] = 6;   // DOWN (4096x12288) n=3 -> w4_s4
    swar_mm(&E, DOWN, 0x900000000ull, Y0, 3, 1, GATE);
    CHECK(ndisp == 3 && is_mv(1, "swar_mv3_w4_s4", DOWN, 0, YP, 128, 256, 1, GATE) &&
          is_sum(2, Y0, 3 * 4096, 4, 1, GATE));

    setup(1);
    E.swar_tab[3].v[3] = 5;   // TALL (24576 > yp_rows): w4_s2 must fall back to plain w8
    swar_mm(&E, TALL, 0x900000000ull, Y0, 4, 0, 0);
    CHECK(ndisp == 2 && is_mv(1, "swar_mv4_w8", TALL, 0, Y0, 192, 512, 0, 0));

    setup(1);
    E.swar_tab[1].v[3] = 7;   // GATEUP q3s (24576x4096) n=4 -> w4_o6
    swar_mm(&E, GATEUP, 0x900000000ull, Y0, 4, 0, 0);
    CHECK(ndisp == 2 && is_mv(1, "swar3_mv4_w4_o6", GATEUP, 0, Y0, 192, 256, 0, 0));

    setup(1);
    E.swar_tab[1].v[3] = 8;   // GATEUP q3s (24576x4096) n=4 -> w8_o6
    swar_mm(&E, GATEUP, 0x900000000ull, Y0, 4, 0, 0);
    CHECK(ndisp == 2 && is_mv(1, "swar3_mv4_w8_o6", GATEUP, 0, Y0, 192, 512, 0, 0));

    setup(1);
    E.swar_tab[1].v[3] = 7;
    E.k_swar3[3][7] = NULL;   // older kernels.bin without w4_o6: falls back to w8
    swar_mm(&E, GATEUP, 0x900000000ull, Y0, 4, 0, 0);
    CHECK(ndisp == 2 && is_mv(1, "swar3_mv4_w8", GATEUP, 0, Y0, 192, 512, 0, 0));

    // an older kernels.bin (no swar_mv8_*): the same
    nhave = 0;
    CHECK(setup(1) == 0);
    swar_mm(&E, DIN, 0x900000000ull, Y0, 8, 0, 0);
    CHECK(ndisp == 3 && is_mv(1, "swar_mv4_w8", DIN, 0, Y0, 97, 512, 0, 0) &&
          is_mv(2, "swar_mv4_w8", DIN, 4, yrow(DIN, 4), 97, 512, 0, 0));

    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
