// The 9B's SWAR int4 x int8 products (q4s, fmt 6; q3s, fmt 8; shaders/spec.h and shaders/swar8.h): which kernel runs
// for a matrix and a number of tokens, and the dispatches. Included by engine.c after dispatch() and W();
// tests/swar_groups_test.c includes it with stubs for them.
//
// Y[t] (+)= W X[t] for n rows of X (row-major, cols floats each) into Y rows of t->rows: the activations go to int8
// per block of 32 once (quant_x8), then the weights are read once per group of 16, 8, or up to 4 rows, with variants
// swar_tune found fastest for this shape and count (split-K ones add their parts with sum_split).
// A batch can also use swar_gemm.h's 2D tiles; it has its own K reduction order.
// gate (0 = none): a GPU word; when it is not 0 the kernels do nothing (the draft chain after it stopped).
static const uint32_t swar_waves[SWAR_NV] = {4, 8, 16, 8, 8, 4, 4, 4, 8};
static const uint32_t swar_split[SWAR_NV] = {1, 1, 1, 2, 4, 2, 4, 1, 1};

// The 8-token variants (shaders/swar8.h): q4s has the first four, q3s w8, w4_r2 and w4 (NULL in k_swar8 / k_swar38
// where there is none). _r<R>: the waves' sums gathered R tokens at a time; _o5: at least 5 waves a SIMD.
static const char* const swar8_names[SWAR8_NV] = {"w8", "w8_r4", "w4_r2_o5", "w8_s2", "w4_r2", "w4"};
static const uint32_t swar8_waves[SWAR8_NV] = {8, 8, 4, 8, 4, 4}, swar8_split[SWAR8_NV] = {1, 1, 1, 2, 1, 1};
static const char* const swar16_names[SWAR16_NV] = {"w4_r4", "w8_r4"};
static const uint32_t swar16_waves[SWAR16_NV] = {4, 8};
static const char* const swar_gemm_names[SWAR_GEMM_NV] = {"16", "16_r64", "16_s2", "16_s4", "32", "32_s2", "32_s4"};
static const uint32_t swar_gemm_tr[SWAR_GEMM_NV] = {128, 64, 128, 128, 128, 128, 128};
static const uint32_t swar_gemm_tn[SWAR_GEMM_NV] = {16, 16, 16, 16, 32, 32, 32};
static const uint32_t swar_gemm_split[SWAR_GEMM_NV] = {1, 1, 2, 4, 1, 2, 4};

int swar_fixed = -1;   // (tests: >= 0 forces one variant for every shape and token count, so n tokens sum like 1;
                       //  no groups of 8 or 16 then)

// The 8-token kernels that kernels.bin has, when on (/data/garlic_lotes.txt = 0: off, the prompt's products 4 tokens
// a read as before). Returns how many it found.
static int swar8_kernels(Engine* e, int on) {
    int n = 0;
    for (int v = 0; v < SWAR8_NV; v++) {
        char nm[32];
        e->k_swar8[v] = e->k_swar38[v] = NULL;
        if (!on) continue;
        snprintf(nm, sizeof(nm), "swar_mv8_%s", swar8_names[v]);
        n += (e->k_swar8[v] = kernel_opt(e, nm)) != NULL;
        snprintf(nm, sizeof(nm), "swar3_mv8_%s", swar8_names[v]);
        n += (e->k_swar38[v] = kernel_opt(e, nm)) != NULL;
    }
    return n;
}

static int swar16_kernels(Engine* e, int on) {
    int n = 0;
    for (int v = 0; v < SWAR16_NV; v++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "swar_mv16_%s", swar16_names[v]);
        n += (e->k_swar16[v] = on ? kernel_opt(e, nm) : NULL) != NULL;
        snprintf(nm, sizeof(nm), "swar3_mv16_%s", swar16_names[v]);
        n += (e->k_swar316[v] = on ? kernel_opt(e, nm) : NULL) != NULL;
    }
    return n;
}

static int swar_gemm_kernels(Engine* e, int on) {
    int n = 0;
    for (int v = 0; v < SWAR_GEMM_NV; v++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "swar_gemm%s_q4s", swar_gemm_names[v]);
        n += (e->k_swar_gemm[v] = on ? kernel_opt(e, nm) : NULL) != NULL;
        snprintf(nm, sizeof(nm), "swar_gemm%s_q3s", swar_gemm_names[v]);
        n += (e->k_swar3_gemm[v] = on ? kernel_opt(e, nm) : NULL) != NULL;
    }
    return n;
}

static const GpuKernel* swar_gemm_kernel(Engine* e, const Tensor* t, int v, uint32_t n) {
    if (v < 0 || v >= SWAR_GEMM_NV) return NULL;
    const GpuKernel* k = t->fmt == 8 ? e->k_swar3_gemm[v] : t->fmt == 6 ? e->k_swar_gemm[v] : NULL;
    if (!k) return NULL;
    uint32_t tr = swar_gemm_tr[v], tn = swar_gemm_tn[v], S = swar_gemm_split[v];
    if (t->rows % tr || n < tn || n % tn) return NULL;
    uint32_t col_align = (tn == 32 ? 32u : 64u) * S;
    if (t->cols % col_align) return NULL;
    uint64_t yp_cap = e->yp_floats ? e->yp_floats : 16ull * e->yp_rows;
    if (S > 1 && (uint64_t)S * n * t->rows > yp_cap) return NULL;
    return k;
}

static inline int swar_gemm_any(Engine* e, const Tensor* t) {
    for (int v = 0; v < SWAR_GEMM_NV; v++)
        if (swar_gemm_kernel(e, t, v, 64)) return 1;
    return 0;
}

static int swar_gemm_size(uint32_t n) { return n >= 64 ? 2 : n >= 32 ? 1 : 0; }

static void swar_gemm_dispatch(Engine* e, int v, const Tensor* t, uint64_t w, uint32_t n,
                               uint64_t y, uint32_t acc, uint64_t gate) {
    const GpuKernel* k = t->fmt == 8 ? e->k_swar3_gemm[v] : e->k_swar_gemm[v];
    uint32_t tr = swar_gemm_tr[v], tn = swar_gemm_tn[v], S = swar_gemm_split[v];
    uint32_t groups = (t->rows / tr) * (n / tn) * S;
    if (S > 1) {
        uint32_t count = n * t->rows;
        dispatch(e, k, args(e, "ppppppuuup", w, w + t->scales, e->x8, e->dx8, e->init8, e->yp, t->cols, t->rows,
                            count, gate),
                 groups, 256);
        dispatch(e, e->k_sumsplit, args(e, "ppuuup", e->yp, y, count, S, acc, gate), (count + 255) / 256, 256);
    } else {
        dispatch_nobarrier(e, k, args(e, "ppppppuuup", w, w + t->scales, e->x8, e->dx8, e->init8, y, t->cols, t->rows,
                                      acc, gate),
                           groups, 256);
    }
}

static int swar_variant(Engine* e, const Tensor* t, uint32_t n) {
    if (swar_fixed >= 0) return swar_fixed;
    for (int i = 0; i < e->swar_n; i++)
        if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt)
            return e->swar_tab[i].v[n - 1];
    return t->rows >= 16384 ? 0 : 1;   // (before swar_tune: w4 for tall matrices, else w8)
}

// A tuned 8- or 16-token variant of this shape, or -1 if unavailable.
static int swar_variant_wide(Engine* e, const Tensor* t, uint32_t n) {
    const GpuKernel* const* k = n == 16 ? (t->fmt == 8 ? e->k_swar316 : e->k_swar16)
                                        : (t->fmt == 8 ? e->k_swar38 : e->k_swar8);
    int nv = n == 16 ? SWAR16_NV : SWAR8_NV;
    if (swar_fixed >= 0) return -1;
    for (int i = 0; i < e->swar_n; i++)
        if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt) {
            int v = n == 16 ? e->swar_tab[i].v16 : e->swar_tab[i].v8;
            return v < nv && k[v] ? v : -1;
        }
    return -1;
}

// c tokens from row t0 (c = 1..6 with a variant of spec.h's, or 8/16 with one of swar8.h's). A split-K variant needs its
// parts in yp: enough floats for S * c * rows up to yp_cap; else the plain 8 waves.
static inline int swar_has_n(const Engine* e, const Tensor* t, uint32_t c) {
    if (c < 1 || c > 6) return 0;
    const GpuKernel* const* row = (t->fmt == 8 ? e->k_swar3 : e->k_swar)[c - 1];
    for (int v = 0; v < SWAR_NV; v++)
        if (row[v]) return 1;
    return 0;
}

static void swar_chunk(Engine* e, const Tensor* t, uint64_t w, int v, uint32_t c, uint32_t t0, uint64_t Y,
                       uint32_t acc, uint64_t gate) {
    uint32_t nb = t->cols / 32, S = c == 16 ? 1 : c == 8 ? swar8_split[v] : swar_split[v];
    uint64_t yp_cap = e->yp_floats ? e->yp_floats : 16ull * e->yp_rows;
    if (S > 1 && (t->rows > e->yp_rows || (uint64_t)S * c * t->rows > yp_cap)) S = 1, v = c == 8 ? 0 : 1;
    const GpuKernel* k = c == 16 ? (t->fmt == 8 ? e->k_swar316 : e->k_swar16)[v]
                       : c == 8 ? (t->fmt == 8 ? e->k_swar38 : e->k_swar8)[v]
                                : (t->fmt == 8 ? e->k_swar3 : e->k_swar)[c - 1][v];
    if (!k && c <= 6) v = 1, S = 1, k = (t->fmt == 8 ? e->k_swar3 : e->k_swar)[c - 1][1];
    uint32_t waves = c == 16 ? swar16_waves[v] : c == 8 ? swar8_waves[v] : swar_waves[v];
    uint64_t y = Y + (uint64_t)t0 * t->rows * 4;
    // Split-K chunks write their parts to the one scratch yp and sum_split reads them, so they keep their barriers
    // (and the next chunk's parts may not overwrite yp before sum_split ran). A whole-rate chunk writes only its own
    // rows of Y, disjoint from every other chunk's: no barrier between them, one at the end of swar_groups.
    if (S > 1) {
        dispatch(e, k,
                 args(e, "ppppppuuup", w, w + t->scales, e->x8 + (uint64_t)t0 * t->cols * 4,
                      e->dx8 + (uint64_t)t0 * nb * 4, e->init8 + (uint64_t)t0 * nb * 4, e->yp, t->cols, t->rows, acc,
                      gate),
                 t->rows / 128 * S, 64 * waves);
        dispatch(e, e->k_sumsplit, args(e, "ppuuup", e->yp, y, c * t->rows, S, acc, gate), (c * t->rows + 255) / 256, 256);
    } else {
        dispatch_nobarrier(e, k,
                           args(e, "ppppppuuup", w, w + t->scales, e->x8 + (uint64_t)t0 * t->cols * 4,
                                e->dx8 + (uint64_t)t0 * nb * 4, e->init8 + (uint64_t)t0 * nb * 4, y, t->cols, t->rows,
                                acc, gate),
                           t->rows / 128 * S, 64 * waves);
    }
}

static void swar_strip_groups(Engine* e, const Tensor* t, uint64_t w, uint32_t t0, uint32_t n, uint64_t Y,
                              uint32_t acc, uint64_t gate) {
    int v16 = n - t0 >= 16 ? swar_variant_wide(e, t, 16) : -1;
    if (v16 >= 0)
        for (; n - t0 >= 16; t0 += 16) swar_chunk(e, t, w, v16, 16, t0, Y, acc, gate);
    int v8 = n - t0 >= 8 ? swar_variant_wide(e, t, 8) : -1;
    if (v8 >= 0)
        for (; n - t0 >= 8; t0 += 8) swar_chunk(e, t, w, v8, 8, t0, Y, acc, gate);
    while (t0 < n) {
        uint32_t rem = n - t0;
        uint32_t c = rem > 6 ? 4 : rem;
        if (c > 4 && (swar_fixed >= 0 || !swar_has_n(e, t, c))) c = 4;
        swar_chunk(e, t, w, swar_variant(e, t, c), c, t0, Y, acc, gate);
        t0 += c;
    }
}

// A tiled prefix only at a winning batch size; the tail uses the existing strip kernels.
static void swar_groups(Engine* e, const Tensor* t, uint64_t w, uint32_t n, uint64_t Y, uint32_t acc, uint64_t gate) {
    uint32_t t0 = 0;
    if (n >= 16 && swar_fixed < 0) {
        int s = swar_gemm_size(n);
        for (int i = 0; i < e->swar_n; i++)
            if (e->swar_tab[i].rows == t->rows && e->swar_tab[i].cols == t->cols && e->swar_tab[i].fmt == t->fmt) {
                int g = e->swar_tab[i].gemm[s];
                uint32_t gn = 16u << s;
                if (g > 0 && swar_gemm_kernel(e, t, g - 1, gn)) {
                    t0 = gn;
                    swar_gemm_dispatch(e, g - 1, t, w, t0, Y, acc, gate);
                }
                break;
            }
    }
    swar_strip_groups(e, t, w, t0, n, Y, acc, gate);
    dispatch_barrier(e);   // one for all the chunks: whatever reads Y next needs every one of them done
}

static void swar_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint64_t gate) {
    const Tensor* t = &e->t[idx];
    uint32_t nb = t->cols / 32;
    dispatch(e, e->k_qx8, args(e, "ppppup", X, e->x8, e->dx8, e->init8, n * nb, gate), (n * nb + 255) / 256, 256);
    swar_groups(e, t, W(e, idx), n, Y, acc, gate);
}
