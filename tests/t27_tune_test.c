// Host test for 27B decode variant loading, t27_split_ok, t27_tuned lookup, and t27_tl4r_f dispatch
// (chat/engine_t27.inc, included as engine.c includes it, with GPU stubs).
// Build and run:
//   zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/t27_tune_test.c -o build/t27_tune_test && build/t27_tune_test
// With an exported kernels.bin as argv[1], checks that all 27B decode kernels exist in that blob.
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "engine.h"

static int checks, fails;
#define CHECK(cond)                                                            \
    do {                                                                       \
        checks++;                                                              \
        if (!(cond)) {                                                         \
            fails++;                                                           \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
        }                                                                      \
    } while (0)

static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
static void say(const char* fmt, ...) { (void)fmt; }

#include "engine_view.inc"

// ---- kernel table stub (optionally populated from a real PKRN kernels.bin) ------------------------------------------
static char have[256][32];
static int nhave;

static const GpuKernel* kernel(Engine* e, const char* name) {
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, name)) return &e->k[i];
    fail(e, "missing kernel %s", name);
    return NULL;
}

static uint64_t W(const Engine* e, uint32_t idx) { return e->t[idx].gpu; }
static uint64_t sceKernelReadTsc(void) { return 0; }
static float half_to_float(uint16_t h) { (void)h; return 0.0f; }

// ---- dispatch log stub ----------------------------------------------------------------------------------------------
typedef struct {
    const char* k;
    uint64_t v[16];
    uint32_t groups, threads;
    int nobarrier;
} Disp;

static Disp dlog[128];
static int ndisp, nbar;
static uint64_t argbuf[16];

static uint64_t args(Engine* e, const char* fmt, ...) {
    (void)e;
    va_list ap;
    va_start(ap, fmt);
    for (int i = 0; fmt[i] && i < 16; i++) {
        if (fmt[i] == 'p') argbuf[i] = va_arg(ap, uint64_t);
        else if (fmt[i] == 'u') argbuf[i] = va_arg(ap, uint32_t);
        else if (fmt[i] == 'f') {
            float f = (float)va_arg(ap, double);
            uint32_t u = 0;
            memcpy(&u, &f, 4);
            argbuf[i] = u;
        }
    }
    va_end(ap);
    return (uint64_t)(uintptr_t)argbuf;
}

static void record_disp(const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t, int nb) {
    if (ndisp < 128) {
        dlog[ndisp].k = k ? k->name : "(null)";
        memcpy(dlog[ndisp].v, (const void*)(uintptr_t)a, sizeof(dlog[ndisp].v));
        dlog[ndisp].groups = g;
        dlog[ndisp].threads = t;
        dlog[ndisp].nobarrier = nb;
        ndisp++;
    }
}
static void dispatch(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e;
    record_disp(k, a, g, t, 0);
}
static void dispatch_nobarrier(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e;
    record_disp(k, a, g, t, 1);
}
static void dispatch_barrier(Engine* e) {
    (void)e;
    nbar++;
}

static int attn_long_qk_w(Engine* e, uint64_t q, uint32_t l, uint64_t qn, uint64_t kn, uint64_t kc, uint64_t vc,
                          uint64_t sp, uint32_t win, uint32_t pos, uint32_t n) {
    (void)e; (void)q; (void)l; (void)qn; (void)kn; (void)kc; (void)vc; (void)sp; (void)win; (void)pos; (void)n;
    return 1;
}
static int attn_long(Engine* e, uint64_t q, uint32_t l, uint64_t kc, uint64_t vc, uint64_t sp, uint32_t pos,
                     uint32_t n, uint64_t o, uint32_t lo) {
    (void)e; (void)q; (void)l; (void)kc; (void)vc; (void)sp; (void)pos; (void)n; (void)o; (void)lo;
    return 1;
}
static int attn_long_w(Engine* e, uint64_t q, uint32_t l, uint64_t kc, uint64_t vc, uint64_t sp, uint32_t ring,
                       uint32_t win, uint32_t pos, uint32_t n, uint64_t o, uint32_t lo) {
    (void)e; (void)q; (void)l; (void)kc; (void)vc; (void)sp; (void)ring; (void)win; (void)pos; (void)n; (void)o;
    (void)lo;
    return 1;
}

#include "engine_t27.inc"

static void populate_default_kernels(int include_new) {
    static const char* base[] = {
        "had_q8", "tern_sum", "hadamard_rows", "mv_f16_rows", "mv_i8_rows", "probe_check",
        "delta_step_h", "delta_rows_h", "delta_wy_rows_h", "delta_wy_rows_q8",
        "tern_mm", "t1_mm_ref",
        "tmv_t13_n1_w8_r1_s4", "tmv_t13_n2_w8_r1_s4", "tmv_t13_n3_w8_r1_s4",
        "tmv_t13_n1_w8_r1_x_s4", "tmv_t13_n2_w8_r1_x_s4", "tmv_t13_n3_w8_r1_x_s4",
        "tmv_t13_n1_w8_r1_pg_s4", "tmv_t13_n1_w4_r1_pg_s4",
        "tmv_t13_n6_w16_r1_c2_s4", "tmv_t13_n4_w8_r1_c1_s4",
        "tmv_t13_n8_w8_r1_c1_s4", "tmv_t13_n8_w8_r2_c1_s4",
    };
    static const char* extra[] = {
        "tmv_t13_n1_w4_r1_x_s4", "tmv_t13_n2_w4_r1_x_s4", "tmv_t13_n3_w4_r1_x_s4",
        "tmv_t13_n2_w8_r1_pg_s4", "tmv_t13_n2_w4_r1_pg_s4",
        "tmv_t13_n3_w8_r1_pg_s4", "tmv_t13_n3_w4_r1_pg_s4",
    };
    nhave = 0;
    for (size_t i = 0; i < sizeof(base) / sizeof(base[0]); i++)
        snprintf(have[nhave++], 32, "%s", base[i]);
    if (include_new)
        for (size_t i = 0; i < sizeof(extra) / sizeof(extra[0]); i++)
            snprintf(have[nhave++], 32, "%s", extra[i]);
}

static void init_engine(Engine* e, Tensor* ts, uint32_t nt) {
    memset(e, 0, sizeof(*e));
    e->nk = (uint32_t)nhave;
    for (int i = 0; i < nhave; i++) snprintf(e->k[i].name, sizeof(e->k[i].name), "%s", have[i]);
    e->t = ts;
    e->n_tensors = nt;
    e->t27 = 1;
    e->neo = 1;
    e->gdn_n = 48;
    e->n_vh = 48;
    e->head_idx = 3;
    e->q8 = 0x10000000ull;
    e->qdx = 0x20000000ull;
    e->qxs = 0x30000000ull;
    e->tl4_pat = 0x40000000ull;
    e->had_bits = 0x50000000ull;
    e->yp27 = 0x60000000ull;
    e->n_signs = 2;
    e->sign_w[0] = 5120, e->sign_bits_off[0] = 0;
    e->sign_w[1] = 17408, e->sign_bits_off[1] = 64;
    CHECK(t27_kernels(e) == 0);
    e->yp27_bytes = t27_yp27_bytes(e);
}

int main(int argc, char** argv) {
    Tensor ts[4] = {
        {.rows = 5120, .cols = 17408, .fmt = 20, .scales = 0x1000, .gpu = 0x70000000ull},   // down_proj
        {.rows = 16512, .cols = 5120, .fmt = 20, .scales = 0x2000, .gpu = 0x71000000ull},   // gdn_in
        {.rows = 34816, .cols = 5120, .fmt = 20, .scales = 0x3000, .gpu = 0x72000000ull},   // gate_up
        {.rows = 248320, .cols = 5120, .fmt = 20, .scales = 0x4000, .gpu = 0x73000000ull},  // lm_head
    };
    Engine e;

    // 1. Optional kernel loading: absent in older kernels.bin -> NULL without error
    populate_default_kernels(0);
    init_engine(&e, ts, 4);
    CHECK(e.k_tl4x[0] && e.k_tl4x[1] && e.k_tl4x[2]);
    CHECK(!e.k_tl4x4[0] && !e.k_tl4x4[1] && !e.k_tl4x4[2]);
    CHECK(!e.k_tl4pg2[0][0] && !e.k_tl4pg2[0][1] && !e.k_tl4pg2[1][0] && !e.k_tl4pg2[1][1]);
    CHECK(e.error[0] == 0);

    // 2. Load from real exported kernels.bin if provided, else full default set
    if (argc > 1) {
        FILE* f = fopen(argv[1], "rb");
        uint32_t h[3] = {0};
        CHECK(f && fread(h, 4, 3, f) == 3 && !memcmp(h, "PKRN", 4));
        nhave = 0;
        for (uint32_t i = 0; f && i < h[1] && nhave < 256; i++) {
            unsigned char r[52];
            if (fread(r, 1, 52, f) != 52) break;
            memcpy(have[nhave], r, 31);
            have[nhave++][31] = 0;
        }
        if (f) fclose(f);
        printf("%s: %d kernels\n", argv[1], nhave);
    } else {
        populate_default_kernels(1);
    }
    init_engine(&e, ts, 4);
    for (int i = 0; i < 3; i++) CHECK(e.k_tl4x4[i] != NULL);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) CHECK(e.k_tl4pg2[i][j] != NULL);

    // 3. t27_decode_kernel mapping for all 4 variants x nt=1..3
    CHECK(!strcmp(t27_decode_kernel(&e, 1, 0)->name, "tmv_t13_n1_w8_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 1, 1)->name, "tmv_t13_n1_w4_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 1, 2)->name, "tmv_t13_n1_w8_r1_pg_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 1, 3)->name, "tmv_t13_n1_w4_r1_pg_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 2, 0)->name, "tmv_t13_n2_w8_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 2, 1)->name, "tmv_t13_n2_w4_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 2, 2)->name, "tmv_t13_n2_w8_r1_pg_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 2, 3)->name, "tmv_t13_n2_w4_r1_pg_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 3, 0)->name, "tmv_t13_n3_w8_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 3, 1)->name, "tmv_t13_n3_w4_r1_x_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 3, 2)->name, "tmv_t13_n3_w8_r1_pg_s4"));
    CHECK(!strcmp(t27_decode_kernel(&e, 3, 3)->name, "tmv_t13_n3_w4_r1_pg_s4"));
    CHECK(t27_decode_kernel(&e, 0, 0) == NULL && t27_decode_kernel(&e, 4, 0) == NULL);
    CHECK(t27_decode_kernel(&e, 1, -1) == NULL && t27_decode_kernel(&e, 1, T27_NV) == NULL);

    // 4. t27_split_ok bounds
    CHECK(t27_split_ok(&e, 5120, 3, 34816, 68, 1) == 1);
    CHECK(t27_split_ok(&e, 5120, 3, 34816, 68, 2) == 1);
    CHECK(t27_split_ok(&e, 5120, 3, 34816, 68, 8) == 0);   // 68 * 8 = 544 > 512
    CHECK(t27_split_ok(&e, 5120, 3, 248320, 485, 2) == 0); // yp27 overflow & > 512 groups
    CHECK(t27_split_ok(&e, 5120, 1, 5120, 10, 0) == 0);
    CHECK(t27_split_ok(&e, 5120, 1, 5120, 10, 9) == 0);    // > T27_MAX_SPLIT
    CHECK(t27_split_ok(&e, 5120 + 128, 1, 5120, 10, 2) == 0); // (K>>7) % 4 != 0 for nt=1
    CHECK(t27_split_ok(&e, 5120 + 128, 2, 5120, 10, 2) == 0); // (K>>7) % 2 != 0 for nt=2

    // 5. t27_tuned lookup & t27_tl4r_f dispatch for n=1, 2, 3
    e.t27_n = 3;
    // Shape 0: down_proj 5120x17408 -> n=1 w4_pg/s4, n=2 w4_x/s3, n=3 w4_pg/s4
    e.t27_tab[0] = (typeof(e.t27_tab[0])){.rows = 5120, .cols = 17408, .v = {3, 1, 3}, .split = {4, 3, 4}};
    // Shape 1: gate_up 34816x5120 -> n=1 w8_pg/s1, n=2 w4_x/s1, n=3 w8_pg/s2
    e.t27_tab[1] = (typeof(e.t27_tab[1])){.rows = 34816, .cols = 5120, .v = {2, 1, 2}, .split = {1, 1, 2}};
    // Shape 2: lm_head draft 65536x5120 -> n=1 w4_x/s1, n=2 w4_x/s1, n=3 w4_x/s1
    e.t27_tab[2] = (typeof(e.t27_tab[2])){.rows = 65536, .cols = 5120, .v = {1, 1, 1}, .split = {1, 1, 1}};

    int tv = -1;
    uint32_t ts_out = 0;
    CHECK(t27_tuned(&e, 5120, 17408, 3, &tv, &ts_out) == 1 && tv == 3 && ts_out == 4);
    CHECK(t27_tuned(&e, 16512, 5120, 3, &tv, &ts_out) == 0); // untuned shape

    uint64_t X = 0x80000000ull, Y = 0x90000000ull;

    // down_proj n=3 -> tuned w4_pg (4 waves -> 20 row groups) * split 4 = 80 groups, yp27 + tern_sum
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 0, X, Y, 3, 1, 5120, 0, 0, 0, 0.0, 17408);
    CHECK(ndisp == 3 && !strcmp(dlog[1].k, "tmv_t13_n3_w4_r1_pg_s4") && dlog[1].groups == 80 &&
          dlog[1].threads == 256 && dlog[1].v[5] == e.yp27 && dlog[1].v[9] == 4 && dlog[1].nobarrier == 0);
    CHECK(!strcmp(dlog[2].k, "tern_sum") && dlog[2].v[1] == Y && dlog[2].v[3] == 3 && dlog[2].v[4] == 4 &&
          dlog[2].v[6] == 1);

    // gate_up n=2 -> tuned w4_x (4 waves -> 136 row groups) * split 1, direct to Y with nobarrier
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 2, X, Y, 2, 0, 34816, 0, 0, 0, 0.0, 5120);
    CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n2_w4_r1_x_s4") && dlog[1].groups == 136 &&
          dlog[1].threads == 256 && dlog[1].v[5] == Y && dlog[1].v[9] == 1 && dlog[1].nobarrier == 1 && nbar == 1);

    // gate_up n=3 -> tuned w8_pg (8 waves -> 68 row groups) * split 2 = 136 groups, yp27 + tern_sum
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 2, X, Y, 3, 0, 34816, 0, 0, 0, 0.0, 5120);
    CHECK(ndisp == 3 && !strcmp(dlog[1].k, "tmv_t13_n3_w8_r1_pg_s4") && dlog[1].groups == 136 &&
          dlog[1].threads == 512 && dlog[1].v[5] == e.yp27 && dlog[1].v[9] == 2);
    CHECK(!strcmp(dlog[2].k, "tern_sum") && dlog[2].v[4] == 2);

    // lm_head 65536 draft rows -> matches (65536, 5120) w4_x/s1; full 248320 rows -> untuned default w8_x/s1
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 3, X, Y, 2, 0, 248320, 65536, 0, 0, 0.0, 5120);
    CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n2_w4_r1_x_s4") && dlog[1].groups == 256 &&
          dlog[1].threads == 256 && dlog[1].v[7] == 65536 && dlog[1].v[9] == 1);

    ndisp = nbar = 0;
    t27_tl4r_f(&e, 3, X, Y, 2, 0, 248320, 0, 0, 0, 0.0, 5120);
    CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n2_w8_r1_x_s4") && dlog[1].v[7] == 248320 && dlog[1].v[9] == 1);

    // 6. yp27_bytes safety clamp: tuned split=4 on ldy too large for yp27_bytes falls back to split=1
    e.yp27_bytes = 2ull * 3 * 5120 * 4;
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 0, X, Y, 3, 0, 5120, 0, 0, 0, 0.0, 17408);
    CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n3_w4_r1_pg_s4") && dlog[1].groups == 20 &&
          dlog[1].v[5] == Y && dlog[1].v[9] == 1 && dlog[1].nobarrier == 1);
    e.yp27_bytes = t27_yp27_bytes(&e);

    // 7. Prefill (n >= 4) MUST remain completely untouched by e.t27_tab[]!
    // gate_up 34816x5120 (base_split = 1): n=6 uses tmv_t13_n6_w16_r1_c2_s4, split=1 (not tuned w8_pg/s2)
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 2, X, Y, 6, 0, 34816, 0, 0, 0, 0.0, 5120);
    CHECK(ndisp == 2 && !strcmp(dlog[1].k, "tmv_t13_n6_w16_r1_c2_s4") && dlog[1].threads == 1024 &&
          dlog[1].v[9] == 1 && dlog[1].nobarrier == 1);

    // down_proj 5120x17408 (base_split = 4): n=8 uses two tmv_t13_n4_w8_r1_c1_s4 with base_split=4
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 0, X, Y, 8, 0, 5120, 0, 0, 0, 0.0, 17408);
    CHECK(ndisp == 5 && !strcmp(dlog[1].k, "tmv_t13_n4_w8_r1_c1_s4") && dlog[1].v[9] == 4 &&
          !strcmp(dlog[2].k, "tern_sum") && !strcmp(dlog[3].k, "tmv_t13_n4_w8_r1_c1_s4") && dlog[3].v[9] == 4);

    // down_proj n=11 (4 + 4 + 3): remainder chunk nt=3 must NOT use decode t27_tab[] when total n >= 4
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 0, X, Y, 11, 0, 5120, 0, 0, 0, 0.0, 17408);
    CHECK(ndisp == 7 && !strcmp(dlog[1].k, "tmv_t13_n4_w8_r1_c1_s4") &&
          !strcmp(dlog[3].k, "tmv_t13_n4_w8_r1_c1_s4") &&
          !strcmp(dlog[5].k, "tmv_t13_n3_w8_r1_x_s4") && dlog[5].threads == 512 && dlog[5].v[9] == 4);

    // 8. Missing optional kernel in t27_tab[] -> t27_tuned() returns 0 and falls back to default w8_x
    e.k_tl4pg2[1][1] = NULL;
    CHECK(t27_tuned(&e, 5120, 17408, 3, &tv, &ts_out) == 0);
    ndisp = nbar = 0;
    t27_tl4r_f(&e, 0, X, Y, 3, 0, 5120, 0, 0, 0, 0.0, 17408);
    CHECK(ndisp == 3 && !strcmp(dlog[1].k, "tmv_t13_n3_w8_r1_x_s4") && dlog[1].threads == 512 && dlog[1].v[9] == 4);

    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
