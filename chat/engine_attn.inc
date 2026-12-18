// ---- Long-context attention (shaders/attn_long.h), included by engine.c after dispatch() ---------------------------
// attn_long(): the attention of n rows (positions pos .. pos + n - 1, q rows ldq floats apart, outputs ldo floats
// apart) over one layer's TurboQuant cache, in two dispatches whatever n and the context: attn_tq_rNhM (one wave per
// kv head, chunk of 64-position tiles and group of rows x q heads) and attn_merge_tq. It returns 0 when the caller
// must do it as before (attn_part_tq + attn_combine_tq per row): a kernels.bin without these kernels, a cache that
// is not TurboQuant, or /data/garlic_attn.txt starting with 0.
// /data/garlic_attn.txt (read once, for measurements): "0" off; "1 <waves>" on, aiming at <waves> waves per
// dispatch (default ATTN_WAVES; the 9B's ATTN_WAVES_9B); no file: on.
// Smaller caches (3-bit k and v, or 2-bit k and 3-bit v): an engine that allocates one calls attn_long_format() with
// the bits and the GPU address of the 72 words of pc/turboquant.py table_words_kv, and writes the cache with
// attn_long_qk() instead of qk_rope_cache_tq; attn_long() then takes the kernels of that format.
// Windowed layers (the 27B's, kernels.bin built with ATQ_WINDOW_KERNELS): attn_long_w() and attn_long_qk_w(), with a
// cache in blocks of `seq` positions, or a ring of `seq` positions (split 0), and rows that see only the last `win`
// keys (win 0: all of them). Any of the three formats; GQA 6.

#define ATTN_WAVES 144   // two waves on each of the 72 SIMDs of a base PS4 (the 3-row kernel takes 126 VGPRs)
// The 9B: one wave per SIMD. On the console's sweep of 36 to 432 waves it was the fastest (a row's attention in
// 10.91 ms at position 14000 against 12.23 with 144, 7.26 against 7.96 at 8190). The chunks are twice as long, so a
// result's last bits are not those of 144 waves (the same sums in another order).
#define ATTN_WAVES_9B 72

enum { AK_R1H4, AK_R2H4, AK_R3H4, AK_R1H6, AK_R2H6, AK_R3H3, AK_R4H4, AK_N };

static struct {
    int ready, on, fmt;                // fmt: 0 4-bit k and v, 1 3-bit, 2 2-bit k and 3-bit v
    uint32_t waves;
    uint64_t tab;                      // the table of the smaller formats (0: e->tq_tab)
    const GpuKernel *k[3][AK_N], *qk[3], *merge;
    const GpuKernel *kw[3][AK_N], *qkw[3];   // windowed layers
    uint64_t rope_freq;                      // their RoPE frequencies (attn_long_rope)
} g_attn;

static void attn_long_init(Engine* e) {
    static const char* pre[3] = {"attn_tq_", "attn_tq33_", "attn_tq23_"};
    static const char* prew[3] = {"attn_tqw_", "attn_tq33w_", "attn_tq23w_"};
    static const char* qkw[3] = {"qk_rope_cache_tqw_rows", "qk_rope_cache_tq33w_rows", "qk_rope_cache_tq23w_rows"};
    static const char* suf[AK_N] = {"r1h4", "r2h4", "r3h4", "r1h6", "r2h6", "r3h3", "r4h4"};
    g_attn.ready = 1;
    for (int i = 0; i < e->nk; i++) {
        const char* n = e->k[i].name;
        const GpuKernel* k = &e->k[i];
        for (int f = 0; f < 3; f++) {
            size_t l = strlen(pre[f]);
            if (strncmp(n, pre[f], l)) continue;
            for (int s = 0; s < AK_N; s++)
                if (!strcmp(n + l, suf[s])) g_attn.k[f][s] = k;
        }
        for (int f = 0; f < 3; f++) {
            size_t l = strlen(prew[f]);
            if (!strcmp(n, qkw[f])) g_attn.qkw[f] = k;
            if (strncmp(n, prew[f], l)) continue;
            for (int s = 0; s < AK_N; s++)
                if (!strcmp(n + l, suf[s])) g_attn.kw[f][s] = k;
        }
        if (!strcmp(n, "qk_rope_cache_tq33_rows")) g_attn.qk[1] = k;
        if (!strcmp(n, "qk_rope_cache_tq23_rows")) g_attn.qk[2] = k;
        if (!strcmp(n, "attn_merge_tq")) g_attn.merge = k;
    }
    uint32_t base = engine_is_9b(e) ? ATTN_WAVES_9B : ATTN_WAVES;
    g_attn.waves = e->neo ? 2 * base : base;   // (PS4 Pro: 36 compute units)
    g_attn.on = g_attn.merge != NULL;
    size_t sz;
    char* f = (char*)read_file("/data/garlic_attn.txt", &sz);
    if (f && sz) {
        char b[32];
        size_t m = sz < sizeof(b) - 1 ? sz : sizeof(b) - 1;
        memcpy(b, f, m);
        b[m] = 0;
        unsigned w = 0;
        if (b[0] == '0') g_attn.on = 0;
        else if (sscanf(b, "%*u %u", &w) == 1 && w >= 8 && w <= 4096) g_attn.waves = w;
    }
    free(f);
    if (g_attn.on) say("attention: long-context kernels, %u waves per dispatch", (unsigned)g_attn.waves);
    else say("attention: the kernels of 1.21 (attn_part_tq + attn_combine_tq)");
}

// The cache format: (4, 4) as attn_tq.h, (3, 3) or (2, 3) with their 72-word table at `tab`. 0 if kernels.bin
// lacks that format's kernels (the engine then keeps the 4-bit cache).
static inline int attn_long_format(Engine* e, int kbits, int vbits, uint64_t tab) {
    if (!g_attn.ready) attn_long_init(e);
    int f = kbits == 4 && vbits == 4 ? 0 : kbits == 3 && vbits == 3 ? 1 : kbits == 2 && vbits == 3 ? 2 : -1;
    if (f < 0 || (f && (!g_attn.qk[f] || !g_attn.k[f][AK_R1H4] || !tab))) return 0;
    g_attn.fmt = f, g_attn.tab = f ? tab : 0;
    return 1;
}

// The cache of n rows (q heads rotated in place, k and v written) in a smaller format; 0 for the 4-bit one (the
// caller dispatches qk_rope_cache_tq / _rows as before).
static inline int attn_long_qk(Engine* e, uint64_t qkv, uint32_t ld, uint64_t q_norm, uint64_t k_norm, uint64_t kc,
                               uint64_t vc, uint64_t split, uint32_t pos, uint32_t n) {
    if (!g_attn.ready) attn_long_init(e);
    if (!g_attn.fmt) return 0;
    uint32_t G = e->n_heads + 2 * e->n_kv;
    dispatch(e, g_attn.qk[g_attn.fmt],
             args(e, "puppppppuuufp", qkv, ld, q_norm, k_norm, ROPE(e), kc, vc, g_attn.tab, pos, e->n_heads, e->n_kv,
                  (double)e->eps, split),
             G * n, 64);
    return 1;
}

// Tiles of 64 positions per chunk, and chunks: about g_attn.waves waves, every row's chunks within the TQ_MAX_BLOCKS
// slots of attn_part (n * nch <= part_seq / 64) and nch <= 256 (attn_merge_tq's threads).
static void attn_long_plan(Engine* e, uint32_t tiles, uint32_t n, uint32_t per_chunk, uint32_t* tpc, uint32_t* nch) {
    uint32_t slots = (e->tq64 ? 65536u : e->tq32 ? 32768u : 16384u) / ATT_BLOCK;
    uint32_t want = (g_attn.waves + per_chunk / 2) / per_chunk;
    if (want < 1) want = 1;
    uint32_t t = (tiles + want - 1) / want, c = (tiles + t - 1) / t;
    while (n * c > slots || c > 256) {
        t++;
        c = (tiles + t - 1) / t;
    }
    *tpc = t, *nch = c;
}

// whether only attn_long() can do it: more than 4 q heads per kv head (attn_part_tq takes up to 4) or a smaller
// cache. Then neither /data/garlic_attn.txt nor the mask turns it off.
static inline int attn_long_must(Engine* e) {
    if (!g_attn.ready) attn_long_init(e);
    return e->n_heads > 4 * e->n_kv || g_attn.fmt;
}

// whether attn_long() will run for this model and cache format (the verification's mask FAST_LONG, engine_spec.inc;
// an engine that has no other attention checks it when it starts): its kernels are there, and it is not turned off
// where it could be
static inline int attn_long_ok(Engine* e) {
    if (!g_attn.ready) attn_long_init(e);
    uint32_t gq = e->n_heads / e->n_kv;
    const GpuKernel* k = gq == 4 ? g_attn.k[g_attn.fmt][AK_R1H4] : gq == 6 ? g_attn.k[g_attn.fmt][AK_R1H6] : NULL;
    return (g_attn.on || attn_long_must(e)) && e->tq && k && g_attn.merge;
}

// The two dispatches, with the kernels K (attn_tq*_ or, windowed, attn_tq*w_)
static int attn_long_go(Engine* e, const GpuKernel* const* K, int windowed, uint64_t q, uint32_t ldq, uint64_t kc,
                        uint64_t vc, uint64_t split, uint32_t seq, uint32_t win, uint32_t pos, uint32_t n, uint64_t out,
                        uint32_t ldo) {
    // the kernel with the least work for n rows: its VALU per 64-position tile (shaders/attn_long.h, gfx7 code)
    // times its waves per kv head and chunk (rows past n in a wave are worked out and dropped)
    static const struct { int slot; uint32_t nr, nh, gq, valu; } opt[AK_N] = {
        {AK_R1H4, 1, 4, 4, 3400}, {AK_R2H4, 2, 4, 4, 5600}, {AK_R3H4, 3, 4, 4, 7800},
        {AK_R1H6, 1, 6, 6, 4300}, {AK_R2H6, 2, 6, 6, 7700}, {AK_R3H3, 3, 3, 6, 6160},
        {AK_R4H4, 4, 4, 4, 10000}};
    uint32_t gq = e->n_heads / e->n_kv, nr = 0, nh = 0, best = ~0u;
    const GpuKernel* k = NULL;
    for (int i = 0; i < AK_N; i++) {
        if (opt[i].gq != gq || !K[opt[i].slot]) continue;
        if (opt[i].slot == AK_R4H4) continue;   // 148 VGPRs (1 wave/SIMD) hurts Neo occupancy vs r3h4 (124 VGPRs, 2 w/SIMD)
        uint32_t cost = (n + opt[i].nr - 1) / opt[i].nr * (gq / opt[i].nh) * opt[i].valu;
        if (cost < best) best = cost, k = K[opt[i].slot], nr = opt[i].nr, nh = opt[i].nh;
    }
    if (!k) return 0;
    uint32_t tl = windowed && win && pos + 1 > win ? (pos + 1 - win) / ATT_BLOCK : 0;   // (as attn_long_body.h)
    uint32_t tiles = (pos + n + ATT_BLOCK - 1) / ATT_BLOCK - tl;
    uint32_t rgn = (n + nr - 1) / nr, hgn = gq / nh, per = e->n_kv * rgn * hgn, tpc, nch;
    attn_long_plan(e, tiles, n, per, &tpc, &nch);
    if (!ldq) ldq = e->n_heads * e->head_dim;
    if (!ldo) ldo = e->n_heads * e->head_dim;
    double sc = 1.0 / sqrt((double)e->head_dim);
    uint64_t tab = g_attn.fmt ? g_attn.tab : e->tq_tab;
    if (windowed)
        dispatch(e, k,
                 args(e, "puppppuuuufpuuuu", q, ldq, kc, vc, e->attn_part, tab, pos, n, e->n_heads, e->n_kv, sc, split,
                      tpc, nch, seq, win),
                 nch * per, 64);
    else
        dispatch(e, k,
                 args(e, "puppppuuuufpuu", q, ldq, kc, vc, e->attn_part, tab, pos, n, e->n_heads, e->n_kv, sc, split,
                      tpc, nch),
                 nch * per, 64);
    // Before the merge reads the chunks, the L2 written back and dropped as well. Measured on the console: with only
    // the flush every dispatch ends with, the merge read some chunks' results stale once waves did 3 tiles or more and
    // ended together (logits off by up to 15, different from run to run; a second merge read the same); with this,
    // equal to the 1.21 attention within rounding at every number of waves, the same from run to run.
    pkt3(e, 0x46, 1, 0);   // EVENT_WRITE CS_PARTIAL_FLUSH
    put(e, EV_CS_PARTIAL_FLUSH);
    acquire(e, COHER_L2_TCL1_KCACHE);
    dispatch(e, g_attn.merge, args(e, "ppupuu", e->attn_part, out, ldo, tab, e->n_heads, nch), n * e->n_heads, 256);
    return 1;
}

static int attn_long(Engine* e, uint64_t q, uint32_t ldq, uint64_t kc, uint64_t vc, uint64_t split, uint32_t pos,
                     uint32_t n, uint64_t out, uint32_t ldo) {
    if (!g_attn.ready) attn_long_init(e);
    if ((!g_attn.on && !attn_long_must(e)) || !e->tq || !n) return 0;
    return attn_long_go(e, g_attn.k[g_attn.fmt], 0, q, ldq, kc, vc, split, 0, 0, pos, n, out, ldo);
}

// ---- windowed layers ------------------------------------------------------------------------------------------
// whether kernels.bin has them for this model and the cache format (attn_long_format first)
static inline int attn_long_w_ok(Engine* e) {
    if (!g_attn.ready) attn_long_init(e);
    uint32_t gq = e->n_heads / e->n_kv;
    const GpuKernel* k = gq == 4 ? g_attn.kw[g_attn.fmt][AK_R1H4] : gq == 6 ? g_attn.kw[g_attn.fmt][AK_R1H6] : NULL;
    return e->tq && k && g_attn.qkw[g_attn.fmt] && g_attn.merge;
}

// attn_long() for a windowed layer: its cache in blocks of `seq` positions `split` bytes apart (split 0: a ring of
// seq positions, position p at p % seq), and row q (= pos + its index) sees the keys q - win < p <= q (win 0: all).
// 0 if it cannot: no kernels, seq not a multiple of 64, or a ring too short for the window and these rows (the rows
// of a call write their keys before any of them is read: a ring needs seq >= win + n).
static inline int attn_long_w(Engine* e, uint64_t q, uint32_t ldq, uint64_t kc, uint64_t vc, uint64_t split,
                              uint32_t seq, uint32_t win, uint32_t pos, uint32_t n, uint64_t out, uint32_t ldo) {
    if (!attn_long_w_ok(e) || !n || !seq || seq % ATT_BLOCK || (!split && (!win || seq < win + n))) return 0;
    return attn_long_go(e, g_attn.kw[g_attn.fmt], 1, q, ldq, kc, vc, split, seq, win, pos, n, out, ldo);
}

// The RoPE of the windowed writers, instead of the table e->rope ([max_seq][rope_dim] floats): frequency i as turns
// per position in a 64-bit fraction, round(theta^(-2 i / rope_dim) / (2 pi) * 2^64), rope_dim / 2 of them at `gpu`
// (GPU memory the CPU writes, 8 * rope_dim / 2 bytes). The writers work cos and sin out from them (shaders/attn_long.h
// atq_rope: within 1-2 ulp of the table). A writer at seq 8192 and the engine's split writes the very cache of
// qk_rope_cache_tq / attn_long_qk, so with every RoPE layer written this way the table is not needed.
static inline void attn_long_rope(Engine* e, uint64_t gpu) {
    uint64_t* f = (uint64_t*)(uintptr_t)gpu;
    for (uint32_t i = 0; i < e->rope_dim / 2; i++) {
        double turns = pow((double)e->rope_theta, -2.0 * i / e->rope_dim) / 6.283185307179586;
        f[i] = (uint64_t)(turns * 18446744073709551616.0);
    }
    __asm__ volatile("sfence" ::: "memory");
    g_attn.rope_freq = gpu;
}

// The cache of n rows of a windowed layer (q heads rotated in place, k and v written at p % seq of block p / seq),
// in the format of attn_long_format (the 4-bit one too); attn_long_rope first
static inline int attn_long_qk_w(Engine* e, uint64_t qkv, uint32_t ld, uint64_t q_norm, uint64_t k_norm, uint64_t kc,
                                 uint64_t vc, uint64_t split, uint32_t seq, uint32_t pos, uint32_t n) {
    if (!attn_long_w_ok(e) || !seq || !g_attn.rope_freq) return 0;
    uint32_t G = e->n_heads + 2 * e->n_kv;
    uint64_t tab = g_attn.fmt ? g_attn.tab : e->tq_tab;
    dispatch(e, g_attn.qkw[g_attn.fmt],
             args(e, "puppppppuuufpu", qkv, ld, q_norm, k_norm, g_attn.rope_freq, kc, vc, tab, pos, e->n_heads, e->n_kv,
                  (double)e->eps, split, seq),
             G * n, 64);
    return 1;
}
