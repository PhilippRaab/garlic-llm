// Garlic LLM (the 9B): speculative decoding with Qwen3.5's own MTP head.
// Included at the end of engine.c with GARLIC_SPEC (uses its dispatch / submit / swar_mm). Text chat only: the head,
// its table of draft rows and its cache live in T3's weights memory, which only voice mode uses (spec_load lends it;
// t3 weights are read again when voice mode starts, main.c). With a second block of GPU memory the table is the
// engine's own (engine_rows.inc: the draft rows and the extra ones), read once and kept through voice mode.
//
// The MTP head (as vLLM's Qwen3_5MultiTokenPredictor): index i of its own sequence takes (h_i, x_{i+1}) - the 9B's
// hidden state after the final norm at position i and the embedding of the next token - as
// fc([rmsnorm_e(emb), rmsnorm_h(h)]), one full-attention layer (its own TurboQuant cache, RoPE position i) and a
// norm; lm_head of that is the draft for x_{i+2}, and the output is the h of the next chained step.
//
// A cycle (engine_spec_step), two submissions:
//   V: the 9B over [tok, d_1..d_K] at pos..pos+K (SWAR products for n = K + 1 rows; the Gated DeltaNet does not store
//      its state), logits of every row, spec_accept on the GPU (exact: the output follows the same distribution as
//      one token at a time), then the DeltaNet state moved forward by the j + 1 tokens kept (conv_commit, delta_rows_v).
//   D: the MTP head over the j + 1 new pairs (h_{pos+r}, x_{pos+r+1}) - the last one with the token just drawn - and
//      the draft chain from its last output: up to K_MAX steps, each proposed only if the draft's top probability is
//      at least theta (draft_sample stops the chain and the gated kernels skip the rest).
// The prompt (engine_run, batched) also feeds the head with its pairs, so the draft sees the whole conversation.

#define SPEC_KMAX 5
#define SPEC_ROWS PF_ROWS            // rows of the MTP buffers (a prompt batch)
#define ST_STOP 0
#define ST_K 1
#define ST_D 2
#define ST_J 8
#define ST_NEXT 9
#define ST_COMMIT 10
#define ST_REJ 11
#define ST_STOPROWS 12
#define MT_PRE_E 0
#define MT_PRE_H 1
#define MT_FC 2
#define MT_ATTN_NORM 3
#define MT_MLP_NORM 4
#define MT_Q_NORM 5
#define MT_K_NORM 6
#define MT_QKV 7
#define MT_O 8
#define MT_GU 9
#define MT_DOWN 10
#define MT_NORM 11
#define MT_N 12
// The verification's shortcuts (shaders/verify.h), each one the same arithmetic in fewer and wider dispatches.
// /data/garlic_fast.txt holds the mask of those on (default all; 0 = the kernels they replace, for comparisons).
#define FAST_SAMPLE 1     // sampling over the candidates of each logits row (spec_accept_c, draft_sample_c)
#define FAST_FUSE 2       // norms, SiLU and the output gate straight to the int8 form of the next product
#define FAST_COMMIT 4     // the DeltaNet commit of every layer in two dispatches
#define FAST_ATTN 8       // the attention of all verified rows at once
#define FAST_SHIFT 16     // the head's h rows moved inside the draft submission (one submission less per cycle)
#define FAST_DELTA 32     // the delta rule in twice the groups, its output's norm straight to int8
#define FAST_LONG 64      // the attention of long contexts: every row and q head of a kv head at once (engine_attn.inc)
#define FAST_ALL 127
#define CB_SLOTS 12
#define CB_WORDS (2 * CB_SLOTS * 64 + 64 + CB_SLOTS * 64 * 64)   // the candidate lists (shaders/verify.h CB_WORDS)
#define CB_DRAFT 11
#define CB_CHUNK 4096
// blocks `part` holds per head (engine.c part_seq, TQ_MAX_BLOCKS): 512 with a kernels.bin that addresses 32K (tq32),
// 1024 with one that addresses 64K (tq64)
#define ATT_SLOTS ((e->tq64 ? 65536u : e->tq32 ? 32768u : 16384u) / ATT_BLOCK)

typedef struct {
    int idx_ok, ready, on;       // mtp.idx read; weights in memory; the conversation's pairs are all in its cache
    int drafted;                  // st holds a draft for the token main.c holds (engine_spec_step can verify it)
    char path[129];
    uint64_t wsize, tsize;        // tensors, draft table (nd rows of q4row) in the weights file
    uint32_t nd;                  // draft rows: the first nd rows of lm_head (the most frequent tokens)
    Tensor t[MT_N];
    uint64_t base, size;          // the lent memory (T3's weights)
    uint64_t model, table, kc, vc, tq_split;
    uint64_t E, Hc, X, x, xn, O, att, Q, L, raw, xs, st;
    const GpuKernel *k_emb, *k_draft, *k_accept, *k_convv, *k_commit, *k_deltav, *k_copyg, *k_rmsg;
    float theta;
    int kmax;
    int trace;                    // (unused)
    // The head's own index of conversation position p is p - pbase: after voice mode it starts again from where the
    // conversation is (pbase), seeing only what comes after. RoPE attention depends only on the distance between
    // positions, so for the head this is the same as a conversation that began there.
    uint32_t pbase;
    uint32_t stop_rows[4];
    uint64_t prof;                // GPU timestamps of spec_profile (one per dispatch)
    const GpuKernel *k_pmax, *k_cand, *k_accc, *k_drc, *k_rmsq, *k_siluq, *k_sigq, *k_convall, *k_deltaall, *k_qkr,
        *k_attnr, *k_combr, *k_deltas, *k_deltas4, *k_gnq;
    uint32_t fast;                // FAST_* on
    int nocommit;                 // (spec_vtest: the verification without its commit)
    uint64_t cb, tab;             // candidate lists; the commit's table of DeltaNet pointers (4 per layer)
    double v_gpu[SPEC_KMAX + 1];  // GPU seconds of the last verification of 1..6 rows (spec_wait)
    // statistics since the last spec_stats_reset
    uint64_t cycles, proposed, kept, tokens;
    double gpu_v, gpu_d, wall, wall_v, wall_d;
    uint64_t rows, rows_disk;     // embedding rows of tokens outside the draft table (fetch_row), and those read from disk
    double rows_secs;
} Spec;

static Spec g_spec;
static void spec_profile(Engine* e);
static void spec_selftest(Engine* e);

static uint64_t SW(Engine* e, int k) { (void)e; return g_spec.model + g_spec.t[k].off; }

// fetch_row (engine.c) into the staging row, counted for spec_stats: the token's row when it is not in the draft table
// (the most frequent 32K), from the engine's row cache or else from the disk.
static int spec_fetch(Engine* e, uint32_t tok) {
    Spec* s = &g_spec;
    double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
    s->rows++;
    s->rows_disk += e->row_tag[tok & e->row_mask] != (int32_t)tok && rows_slot(e, tok) < 0;
    int r = fetch_row(e, tok, (float*)(uintptr_t)e->staging);
    s->rows_secs += (double)sceKernelReadTsc() / e->tsc_freq - t0;
    return r;
}

// Whether the head's table is the engine's resident one (its draft rows are the table's first slots)
static int spec_rowtab(const Engine* e) {
    return e->rowtab && e->row_nd == g_spec.nd && g_spec.tsize == (uint64_t)g_spec.nd * (e->hidden / 2 + e->hidden / 16);
}

// The table's slot of the embedding row of token tok, whose lm_head row is r (-1: none): r itself for a draft row,
// with the engine's table also an extra row's slot; -1 when the CPU has to stage the row (spec_fetch).
static int32_t spec_slot(Engine* e, uint32_t tok, int32_t r) {
    Spec* s = &g_spec;
    if (r >= 0 && (uint32_t)r < s->nd) return r;
    if (s->table != e->rowtab || !e->rowtab) return -1;
    int32_t x = rows_slot(e, tok);
    return x >= (int32_t)s->nd ? x : -1;
}

static const GpuKernel* kern_opt(Engine* e, const char* name) {
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, name)) return &e->k[i];
    return NULL;
}

// mtp.idx (pc/convert_9b_q4s.py --mtp): "PMTP", nd, path[128], wsize (Q), tsize (Q), then MT_N records "<QQIIQI".
int spec_init(Engine* e, const char* dir) {
    Spec* s = &g_spec;
    memset(s, 0, sizeof(*s));
    char p[256];
    size_t sz;
    snprintf(p, sizeof(p), "%s/mtp.idx", dir);
    uint8_t* d = read_file(p, &sz);
    if (!d || sz < 156 + MT_N * 36 || memcmp(d, "PMTP", 4) || !e->swar || !e->ids) {
        free(d);
        return -1;
    }
    memcpy(&s->nd, d + 4, 4);
    memcpy(s->path, d + 8, 128);
    s->path[128] = 0;
    if (eng_mtp_dir) weights_in(s->path, eng_mtp_dir);
    else weights_locate(s->path);
    memcpy(&s->wsize, d + 136, 8);
    memcpy(&s->tsize, d + 144, 8);
    for (int i = 0; i < MT_N; i++) {
        const uint8_t* r = d + 156 + i * 36;
        memcpy(&s->t[i].off, r, 8);
        memcpy(&s->t[i].size, r + 8, 8);
        memcpy(&s->t[i].rows, r + 16, 4);
        memcpy(&s->t[i].cols, r + 20, 4);
        memcpy(&s->t[i].scales, r + 24, 8);
        memcpy(&s->t[i].fmt, r + 32, 4);
    }
    free(d);
    s->k_emb = kern_opt(e, "embed_q4row"), s->k_draft = kern_opt(e, "draft_sample");
    s->k_accept = kern_opt(e, "spec_accept"), s->k_convv = kern_opt(e, "conv_silu_rows_v");
    s->k_commit = kern_opt(e, "conv_commit"), s->k_deltav = kern_opt(e, "delta_rows_v");
    s->k_copyg = kern_opt(e, "copy_f32_g"), s->k_rmsg = kern_opt(e, "rmsnorm_g");
    if (!s->k_emb || !s->k_draft || !s->k_accept || !s->k_convv || !s->k_commit || !s->k_deltav || !s->k_copyg ||
        !s->k_rmsg || !e->tq || !e->pf || s->nd > e->vocab || s->nd % 128)
        return -1;
    {   // the shortcuts whose kernels kernels.bin has (shaders/verify.h); /data/garlic_fast.txt: the mask of those on
        s->k_pmax = kern_opt(e, "rows_pmax"), s->k_cand = kern_opt(e, "rows_cand");
        s->k_accc = kern_opt(e, "spec_accept_c"), s->k_drc = kern_opt(e, "draft_sample_c");
        s->k_rmsq = kern_opt(e, "rmsnorm_q8_rows"), s->k_siluq = kern_opt(e, "silu_q8_rows");
        s->k_sigq = kern_opt(e, "sig_q8_rows");
        s->k_convall = kern_opt(e, "conv_commit_all"), s->k_deltaall = kern_opt(e, "delta_commit_all");
        s->k_qkr = kern_opt(e, "qk_rope_cache_tq_rows"), s->k_attnr = kern_opt(e, "attn_part_tq_rows");
        s->k_combr = kern_opt(e, "attn_combine_tq_rows");
        s->k_deltas = kern_opt(e, "delta_rows_vs");
        s->k_deltas4 = e->neo ? kern_opt(e, "delta_rows_vs4") : NULL;
        s->k_gnq = kern_opt(e, "gnorm_q8");
        s->fast = FAST_ALL;
        char* f = (char*)read_file("/data/garlic_fast.txt", &sz);
        if (f && sz) {
            char b[16] = {0};
            memcpy(b, f, sz < 15 ? sz : 15);
            s->fast = (uint32_t)atoi(b) & FAST_ALL;
        }
        free(f);
        if (!s->k_pmax || !s->k_cand || !s->k_accc || !s->k_drc || e->vocab > 64 * CB_CHUNK) s->fast &= ~FAST_SAMPLE;
        if (!s->k_rmsq || !s->k_siluq || !s->k_sigq || e->hidden % 4096 || e->inter % 4096 ||
            e->n_heads * e->head_dim % 4096)
            s->fast &= ~FAST_FUSE;
        if (!s->k_convall || !s->k_deltaall) s->fast &= ~FAST_COMMIT;
        if (!s->k_qkr || !s->k_attnr || !s->k_combr) s->fast &= ~FAST_ATTN;
        if (!s->k_deltas || !s->k_gnq || e->dv != 128 || e->dk != 128) s->fast &= ~FAST_DELTA;
        if (!attn_long_ok(e)) s->fast &= ~FAST_LONG;
        for (uint32_t i = 0; i < e->n_layers; i++) {   // (FAST_COMMIT: every DeltaNet layer with the same shapes)
            uint32_t b = e->layer_base[i];
            if (!(e->full_mask >> i & 1) && e->t[b + 2].rows != e->t[e->layer_base[0] + 2].rows)
                s->fast &= ~FAST_COMMIT;
        }
    }
    s->theta = e->neo ? 0.35f : 0.5f;   // Neo: K=3, theta=0.35 gives best overall HA prose + tool speed (K up to 5 still available via /data/garlic_spec.txt)
    s->kmax = e->neo ? 3 : 2;
    {   // /data/garlic_spec.txt: "<kmax> <theta>" (kmax 0 = off)
        char* f = (char*)read_file("/data/garlic_spec.txt", &sz);
        if (f && sz) {
            char b[64] = {0};
            memcpy(b, f, sz < 63 ? sz : 63);
            int k = atoi(b);
            char* sp = strchr(b, ' ');
            if (k >= 0 && k <= SPEC_KMAX) s->kmax = k;
            if (sp) {
                float th = (float)atof(sp + 1);
                if (th >= 0.0f && th <= 2.0f) s->theta = th;   // (above 1: never propose; tests)
            }
        }
        free(f);
    }
    s->idx_ok = 1;
    return 0;
}

// Memory the head needs in the lent block: weights + draft table + cache (the 9B's context, TurboQuant) + buffers.
static uint64_t spec_layout(Engine* e, uint64_t base) {
    Spec* s = &g_spec;
    uint64_t p = base;
#define TAKE(field, bytes) (s->field = (p = (p + 255) & ~255ull), p += (bytes), s->field)
    TAKE(model, s->wsize);
    if (spec_rowtab(e)) s->table = e->rowtab;   // (the engine's table: not in the lent block)
    else TAKE(table, s->tsize);
    uint64_t kb = (uint64_t)e->n_kv * 8192 * (e->head_dim / 2 + 4);
    TAKE(kc, 2 * kb * (e->max_seq > 8192 ? e->max_seq / 8192 : 2));   // (its blocks of 8192 positions, as the 9B's)
    s->vc = s->kc + kb;
    s->tq_split = 2 * kb;
    uint64_t H = e->hidden, R = e->pf_rows;
    uint32_t nl = 0, ld = 0, npad = e->t[e->head_idx].rows;
    for (uint32_t i = 0; i < e->n_layers; i++)
        if (!(e->full_mask >> i & 1)) nl++, ld = e->t[e->layer_base[i] + 2].rows;
    TAKE(E, R * H * 4);
    TAKE(Hc, (R + 1) * H * 4);
    TAKE(X, R * 2 * H * 4);
    TAKE(x, R * H * 4);
    TAKE(xn, R * H * 4);
    TAKE(O, R * H * 4);
    TAKE(att, R * (uint64_t)e->n_heads * e->head_dim * 4);
    TAKE(Q, (uint64_t)SPEC_KMAX * s->nd * 4);
    TAKE(L, (uint64_t)(SPEC_KMAX + 1) * npad * 4);
    TAKE(raw, (uint64_t)nl * (SPEC_KMAX + 1) * e->conv_n * 4);
    TAKE(xs, (uint64_t)nl * (SPEC_KMAX + 1) * ld * 4);
    TAKE(st, 256);
    TAKE(prof, 8 * 4096);
    TAKE(cb, CB_WORDS * 4);
    TAKE(tab, (uint64_t)nl * 4 * 8);
#undef TAKE
    return p - base;
}

// The head into the lent block [base, base + size): reads the weights and the draft table (~200 MiB, ~2.5 s).
// start: the conversation position the head follows from (0 for an empty one; after voice mode, where it is).
int spec_load(Engine* e, uint64_t base, uint64_t size, int start) {
    Spec* s = &g_spec;
    if (!s->idx_ok) return -1;
    s->ready = s->on = s->drafted = 0;
    uint64_t need = spec_layout(e, base);
    if (need > size) {
        say("spec: the MTP head needs %u MiB, the block has %u", (unsigned)(need >> 20), (unsigned)(size >> 20));
        return -1;
    }
    int f = open(s->path, O_RDONLY);
    if (f < 0) {
        say("spec: cannot open %s", s->path);
        return -1;
    }
    // (the engine's table is read once: it stays when the head leaves for voice mode)
    int own = s->table == e->rowtab && e->rowtab;
    uint64_t total = s->wsize + (own && e->row_nd_ok ? 0 : s->tsize), done = 0;
    while (done < total) {
        uint64_t n = total - done < (32ull << 20) ? total - done : 32ull << 20;
        uint64_t dst = done < s->wsize ? s->model + done : s->table + (done - s->wsize);
        if (done < s->wsize && done + n > s->wsize) n = s->wsize - done;
        ssize_t r = pread(f, (uint8_t*)(uintptr_t)dst, n, (off_t)done);
        if (r <= 0) break;
        done += r;
    }
    close(f);
    if (done != total) {
        say("spec: %s incomplete", s->path);
        return -1;
    }
    if (own) e->row_nd_ok = 1;
    s->base = base, s->size = size;
    {   // the head's matrix shapes and the draft's rows of lm_head, for the SWAR variants (once)
        Tensor d = e->t[e->head_idx];
        d.rows = s->nd;
        swar_tune_shape(e, &d, W(e, e->head_idx));
        for (int i = 0; i < MT_N; i++)
            if (s->t[i].fmt == 6) swar_tune_shape(e, &s->t[i], SW(e, i));
    }
    uint32_t* st = (uint32_t*)(uintptr_t)s->st;
    memset(st, 0, 256);
    uint32_t stops[4] = {e->im_end, e->eos2, 248069u /* </think> */, NO_TOKEN};
    for (int i = 0; i < 4; i++) {
        int32_t r = stops[i] == NO_TOKEN ? -1 : engine_row_of(e, stops[i]);
        s->stop_rows[i] = st[ST_STOPROWS + i] = r < 0 ? NO_TOKEN : (uint32_t)r;
    }
    __asm__ volatile("sfence" ::: "memory");
    s->ready = 1;
    s->on = 1;
    s->pbase = start > 0 ? (uint32_t)start : 0;
    say("spec: MTP head ready (%u MiB of the %u lent; draft rows %u, K up to %d, theta %.2f)", (unsigned)(need >> 20),
        (unsigned)(size >> 20), s->nd, s->kmax, (double)s->theta);
    spec_profile(e);    // (test aids: only with /data/garlic_specprof.txt,
    spec_selftest(e);   //  /data/garlic_spectest.txt)
    return 0;
}

void spec_unload(Engine* e) {
    (void)e;
    g_spec.ready = g_spec.on = g_spec.drafted = 0;
}

int spec_active(const Engine* e) { (void)e; return g_spec.ready && g_spec.on && g_spec.kmax > 0; }

// A new conversation (engine_reset): from position 0 every pair goes into the head's cache.
static void spec_reset(Engine* e) {
    (void)e;
    g_spec.on = g_spec.ready;
    g_spec.pbase = 0;
    g_spec.drafted = 0;
}

// The head over c rows: embeddings E (rows of hidden floats), hidden states Hs (after the 9B's final norm), MTP
// indices i0..i0 + c - 1; output O. gate: a GPU word that skips the heavy kernels when set (the draft chain).
static void mtp_rows(Engine* e, uint64_t E, uint64_t Hs, uint32_t c, uint32_t i0, uint64_t gate) {
    Spec* s = &g_spec;
    uint32_t H = e->hidden, nq = e->n_heads * e->head_dim, ld = s->t[MT_QKV].rows, G = e->n_heads + 2 * e->n_kv;
    double sc = 1.0 / sqrt((double)e->head_dim);
    // X = [rmsnorm_e(E) | rmsnorm_h(Hs)], then x = fc X
    PROF_TAG("m:norm");
    dispatch(e, s->k_rmsg, args(e, "pppufuup", E, SW(e, MT_PRE_E), s->X, H, (double)e->eps, H, 2 * H, gate), c, 256);
    dispatch(e, s->k_rmsg, args(e, "pppufuup", Hs, SW(e, MT_PRE_H), s->X + H * 4, H, (double)e->eps, H, 2 * H, gate),
             c, 256);
    Tensor* t = s->t;
#define HEAD_MM(k, Xa, Ya, n, acc)                                                                               \
    do {                                                                                                         \
        const Tensor* tt = &t[k];                                                                                \
        uint32_t nb_ = tt->cols / 32;                                                                            \
        dispatch(e, e->k_qx8, args(e, "ppppup", (Xa), e->x8, e->dx8, e->init8, (n) * nb_, gate),                 \
                 ((n) * nb_ + 255) / 256, 256);                                                                  \
        swar_groups(e, tt, SW(e, k), (n), (Ya), (acc), gate);                                                    \
    } while (0)
    PROF_TAG("m:fc");
    HEAD_MM(MT_FC, s->X, s->x, c, 0);
    PROF_TAG("m:norm");
    dispatch(e, s->k_rmsg, args(e, "pppufuup", s->x, SW(e, MT_ATTN_NORM), s->xn, H, (double)e->eps, H, H, gate), c, 256);
    PROF_TAG("m:qkv");
    HEAD_MM(MT_QKV, s->xn, e->pf_a, c, 0);
    PROF_TAG("m:att");
    if (s->k_qkr) {   // all the rows at once (verify.h: row r at i0 + r, its cache block of its own position)
        dispatch(e, s->k_qkr,
                 args(e, "puppppppuuufp", e->pf_a, ld, SW(e, MT_Q_NORM), SW(e, MT_K_NORM), ROPE(e), s->kc, s->vc,
                      e->tq_tab, i0, e->n_heads, e->n_kv, (double)e->eps, s->tq_split),
                 G * c, 64);
    } else
        for (uint32_t r = 0; r < c; r++) {
            uint64_t q = e->pf_a + (uint64_t)r * ld * 4;
            dispatch(e, e->k_qk_tq,
                     args(e, "pppppppuuufp", q, SW(e, MT_Q_NORM), SW(e, MT_K_NORM), ROPE(e), s->kc, s->vc, e->tq_tab,
                          i0 + r, e->n_heads, e->n_kv, (double)e->eps, s->tq_split),
                     G, 64);
        }
    int lng = ((s->fast & FAST_LONG) || attn_long_must(e)) &&
              attn_long(e, e->pf_a, ld, s->kc, s->vc, s->tq_split, i0, c, s->att, nq);
    uint32_t c_att = lng ? 0 : c;
    for (uint32_t r = 0; r < c_att; r++) {
        uint64_t q = e->pf_a + (uint64_t)r * ld * 4, out = s->att + (uint64_t)r * nq * 4;
        uint32_t pos = i0 + r, blocks = pos / ATT_BLOCK + 1;
        dispatch(e, e->k_attn_tq,
                 args(e, "pppppuuufp", q, s->kc, s->vc, e->attn_part, e->tq_tab, pos, e->n_heads, e->n_kv, sc, s->tq_split),
                 blocks * e->n_kv, 256);
        dispatch(e, e->k_comb_tq, args(e, "pppuu", e->attn_part, out, e->tq_tab, e->n_heads, blocks), e->n_heads, 256);
    }
    uint64_t gatep = e->pf_a + (uint64_t)(e->n_heads + 2 * e->n_kv) * e->head_dim * 4;
    dispatch(e, e->k_sigr, args(e, "ppuuu", s->att, gatep, nq, ld, c), (c * nq + 255) / 256, 256);
    PROF_TAG("m:o");
    HEAD_MM(MT_O, s->att, s->x, c, 1);
    PROF_TAG("m:norm");
    dispatch(e, s->k_rmsg, args(e, "pppufuup", s->x, SW(e, MT_MLP_NORM), s->xn, H, (double)e->eps, H, H, gate), c, 256);
    PROF_TAG("m:gu");
    HEAD_MM(MT_GU, s->xn, e->pf_a, c, 0);
    PROF_TAG("m:silu");
    dispatch(e, e->k_silur, args(e, "ppuu", e->pf_a, e->pf_h, e->inter, c), (c * e->inter + 255) / 256, 256);
    PROF_TAG("m:down");
    HEAD_MM(MT_DOWN, e->pf_h, s->x, c, 1);
    PROF_TAG("m:norm");
    dispatch(e, s->k_rmsg, args(e, "pppufuup", s->x, SW(e, MT_NORM), s->O, H, (double)e->eps, H, H, gate), c, 256);
#undef HEAD_MM
}

// Draft step k (0-based) from the head's output row `orow`: the draft's logits over the first nd rows of lm_head, and
// draft_sample (which may stop the chain).
static void draft_logits(Engine* e, uint64_t orow, uint32_t k, float inv_temp, uint32_t seed, double min_gap) {
    Spec* s = &g_spec;
    Tensor t = e->t[e->head_idx];
    t.rows = s->nd;
    uint64_t w = W(e, e->head_idx), q = s->Q + (uint64_t)k * s->nd * 4;
    uint32_t nb = t.cols / 32;
    PROF_TAG("d:lm");
    dispatch(e, e->k_qx8, args(e, "ppppup", orow, e->x8, e->dx8, e->init8, nb, s->st), (nb + 255) / 256, 256);
    swar_chunk(e, &t, w, swar_variant(e, &t, 1), 1, 0, q, 0, s->st);
    dispatch_barrier(e);
    PROF_TAG("d:sample");
    if (s->fast & FAST_SAMPLE) {   // the row's top and candidates in parallel, then the draw over those
        uint32_t cq = (s->nd + CB_CHUNK - 1) / CB_CHUNK;
        dispatch(e, s->k_pmax,
                 args(e, "puuupuuuupp", q, 0u, 0u, 0u, q, s->nd, s->nd, 1u, (uint32_t)CB_DRAFT, s->cb, s->st), cq, 256);
        dispatch(e, s->k_cand, args(e, "puuupuuuufpp", q, 0u, 0u, 0u, q, s->nd, s->nd, 1u, (uint32_t)CB_DRAFT, min_gap,
                                    s->cb, s->st), cq, 256);
        dispatch(e, s->k_drc,
                 args(e, "pufuuffpp", q, s->nd, (double)inv_temp, seed, k, min_gap, (double)s->theta, s->st, s->cb),
                 1, 256);
        return;
    }
    dispatch(e, s->k_draft, args(e, "pufuuffp", q, s->nd, (double)inv_temp, seed, k, min_gap, (double)s->theta, s->st),
             1, 256);
}

// The chain: from the head's output row `last` at index i_last, up to kmax steps (the first from that row).
static void draft_chain(Engine* e, uint32_t last, uint32_t i_last, float inv_temp, uint32_t seed, double min_gap,
                        int kmax) {
    Spec* s = &g_spec;
    uint64_t H = e->hidden;
    uint64_t orow = s->O + (uint64_t)last * H * 4;
    draft_logits(e, orow, 0, inv_temp, seed, min_gap);
    for (int k = 1; k < kmax; k++) {
        // the next pair: (output of the previous step, the token it proposed), at the next index; rows 0 of E / Hc+1
        PROF_TAG("d:emb");
        dispatch(e, s->k_emb, args(e, "ppuupup", s->table, s->st, (uint32_t)(ST_D + k - 1), 0u, s->E, (uint32_t)H, s->st),
                 1, 256);
        dispatch(e, s->k_copyg, args(e, "ppup", orow, s->Hc + H * 4, (uint32_t)H, s->st), (uint32_t)(H / 256), 256);
        mtp_rows(e, s->E, s->Hc + H * 4, 1, i_last + k, s->st);
        orow = s->O;
        draft_logits(e, orow, (uint32_t)k, inv_temp, seed, min_gap);
    }
}

// Hook of the batched prompt (engine_run): after the 9B's layers for n tokens at pos0 (their embedding rows at
// `stage`), the head gets the pairs of these positions: (carry, x_pos0), (h_pos0, x_pos0+1), ..., and the last h
// becomes the carry (its pair is completed by the next token: the next batch, or the token drawn now).
static void spec_prefill(Engine* e, uint64_t stage, uint32_t n, uint32_t pos0) {
    Spec* s = &g_spec;
    uint64_t H = e->hidden;
    s->drafted = 0;
    dispatch(e, e->k_rmsr, args(e, "pppuf", e->pf_x, W(e, 1), s->Hc + H * 4, (uint32_t)H, (double)e->eps), n, 256);
    if (pos0 < s->pbase) {   // (cannot happen: the conversation went back before the head started following it)
        s->on = 0;
        return;
    }
    pos0 -= s->pbase;   // (the head's index)
    uint32_t first = pos0 == 0 ? 1 : 0, c = n - first;
    if (c) {
        dispatch(e, e->k_copy, args(e, "ppu", stage + first * H * 4, s->E, (uint32_t)(c * H)), (uint32_t)(c * H / 256), 256);
        mtp_rows(e, s->E, s->Hc + first * H * 4, c, pos0 - 1 + first, 0);
    }
    dispatch(e, e->k_copy, args(e, "ppu", s->Hc + (uint64_t)n * H * 4, s->Hc, (uint32_t)H), (uint32_t)(H / 256), 256);
}

// The state block as the CPU sees it (after a submission)
static volatile uint32_t* ST(void) { return (volatile uint32_t*)(uintptr_t)g_spec.st; }

// Submission D: the head over the pairs (Hc rows 0..c-1 with the tokens of rows `rows` / the CPU's staging row for
// the last one when it is not a draft row), then the chain. i0 = index of the first pair. shift (FAST_SHIFT): first
// move Hc rows 1..shift down to rows 0..shift-1 (else engine_spec_step submitted that copy on its own).
static int spec_draft(Engine* e, const uint32_t* rows, uint32_t c, uint32_t i0, int stage_last, float inv_temp,
                      uint32_t seed, int kmax, uint32_t shift) {
    Spec* s = &g_spec;
    uint64_t H = e->hidden;
    double min_gap = inv_temp > 0.0f ? 2.9957 / inv_temp : 0.0;
    volatile uint32_t* st = ST();
    st[ST_STOP] = 0, st[ST_K] = 0;
    __asm__ volatile("sfence" ::: "memory");
    begin(e);
    PROF_TAG("d:emb");
    if (shift) {
        uint32_t m = (uint32_t)(shift * H);
        dispatch(e, e->k_copy, args(e, "ppu", s->Hc + H * 4, s->X, m), m / 256, 256);
        dispatch(e, e->k_copy, args(e, "ppu", s->X, s->Hc, m), m / 256, 256);
    }
    for (uint32_t r = 0; r < c; r++) {
        if (r == c - 1 && stage_last)
            dispatch(e, e->k_copy, args(e, "ppu", e->staging, s->E + (uint64_t)r * H * 4, (uint32_t)H), (uint32_t)(H / 256),
                     256);
        else
            dispatch(e, s->k_emb, args(e, "ppuupup", s->table, s->st, 0xFFFFu, rows[r], s->E + (uint64_t)r * H * 4,
                                       (uint32_t)H, (uint64_t)0), 1, 256);
    }
    mtp_rows(e, s->E, s->Hc, c, i0, 0);
    // the carry for a prompt that follows: h of the last pair
    PROF_TAG("d:emb");
    dispatch(e, e->k_copy, args(e, "ppu", s->Hc + (uint64_t)(c - 1) * H * 4, s->Hc, (uint32_t)H), (uint32_t)(H / 256),
             256);
    if (kmax > 0) {
        // (draft_chain uses Hc row 1 for the chained h: the carry in row 0 stays)
        draft_chain(e, c - 1, i0 + c - 1, inv_temp, seed, min_gap, kmax);
    } else {
        st[ST_STOP] = 1;
    }
    if (submit(e)) return -1;
    s->gpu_d += e->last_gpu_seconds;
    s->drafted = 1;
    return 0;
}

// Y (+)= W_idx X for n rows whose int8 form is already in x8 / dx8 / init8 (the fused kernels of verify.h wrote it).
static void swar_mm8(Engine* e, uint32_t idx, uint64_t Y, uint32_t n, uint32_t acc) {
    swar_groups(e, &e->t[idx], W(e, idx), n, Y, acc, 0);
}

static int fused(const Engine* e, uint32_t idx) {
    return (g_spec.fast & FAST_FUSE) && (e->t[idx].fmt == 6 || e->t[idx].fmt == 8);
}

// Y = W_idx rmsnorm(x rows, w): through xn, or fused (FAST_FUSE). out (may be 0): the normalised rows wanted too
// (then they are written there instead of xn).
static void norm_mm(Engine* e, uint64_t x, uint64_t w, uint64_t xn, uint64_t out, uint32_t idx, uint64_t Y, uint32_t n,
                    const char* ntag, const char* tag) {
    uint32_t H = e->hidden;
    PROF_TAG(ntag);
    if (fused(e, idx)) {
        dispatch(e, g_spec.k_rmsq, args(e, "pppufppp", x, w, out, H, (double)e->eps, e->x8, e->dx8, e->init8), n, 256);
        PROF_TAG(tag);
        swar_mm8(e, idx, Y, n, 0);
    } else {
        dispatch(e, e->k_rmsr, args(e, "pppuf", x, w, out ? out : xn, H, (double)e->eps), n, 256);
        PROF_TAG(tag);
        mmr(e, idx, out ? out : xn, Y, n, 0);
    }
}

// submit_wait (engine.c) for a submission expected to take `expect` seconds of GPU (a verification, ~40-60 ms): sleep
// in 1 ms steps until 2.5 ms before that, then watch the label without sleeping (submit_wait sleeps 200 us at a time
// after its first 20 ms, so it noticed the end of a verification ~0.1-0.3 ms late). No estimate yet: submit_wait.
static int spec_wait(Engine* e, double expect) {
    if (expect < 0.01) return submit_wait(e);
    uint64_t t0 = e->submit_tsc, nap = (uint64_t)((expect - 0.0025) * (double)e->tsc_freq);
    while (*e->label != LABEL_DONE) {
        uint64_t dt = sceKernelReadTsc() - t0;
        if (dt > e->tsc_freq * 10) {
            fail(e, "GPU did not finish within 10 s");
            return -1;
        }
        if (dt < nap) sceKernelUsleep(1000);
        else __asm__ volatile("pause" ::: "memory");
    }
    __asm__ volatile("mfence" ::: "memory");
    __asm__ volatile("lfence" ::: "memory");
    e->last_gpu_seconds = (double)(e->stamps[1] - e->stamps[0]) / 100.0e6;
    return 0;
}

// Submission V: the 9B over [tok, d_1..d_K] at pos..pos+K, acceptance, commit. Hc rows 1..K+1 get the final-norm
// hidden states (Hc row 0 keeps the carry: h at pos - 1).
static int spec_verify(Engine* e, uint32_t tok, uint32_t pos, uint32_t K, float inv_temp, uint32_t seed) {
    Spec* s = &g_spec;
    uint32_t H = e->hidden, n = K + 1, F = s->fast;
    engine_kv_touch(e, (int)pos, (int)n);   // (it writes the 9B's cache at pos..pos + K; also from the start-up tests)
    uint64_t rowb = (uint64_t)H * 4;
    volatile uint32_t* st = ST();
    st[ST_K] = K;
    __asm__ volatile("sfence" ::: "memory");
    int32_t r0 = spec_slot(e, tok, engine_row_of_fast(e, tok));
    int staged = r0 < 0;
    if (staged && spec_fetch(e, tok)) return -1;
    __asm__ volatile("sfence" ::: "memory");
    begin(e);
    PROF_TAG("emb");
    if (staged)
        dispatch(e, e->k_copy, args(e, "ppu", e->staging, e->pf_x, H), H / 256, 256);
    else
        dispatch(e, s->k_emb, args(e, "ppuupup", s->table, s->st, 0xFFFFu, (uint32_t)r0, e->pf_x, H, (uint64_t)0), 1, 256);
    for (uint32_t i = 0; i < K; i++)
        dispatch(e, s->k_emb, args(e, "ppuupup", s->table, s->st, (uint32_t)(ST_D + i), 0u, e->pf_x + (i + 1) * rowb, H,
                                   (uint64_t)0), 1, 256);
    uint32_t li = 0;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        uint32_t b = e->layer_base[i];
        int full = e->full_mask >> i & 1;
        uint32_t mlp = b + (full ? 6 : 8);
        uint64_t kc = e->kc[i], vc = e->vc[i];
        if (!full) {
            uint32_t ld = e->t[b + 2].rows;
            uint64_t raw = s->raw + (uint64_t)li * (SPEC_KMAX + 1) * e->conv_n * 4;
            uint64_t xs = s->xs + (uint64_t)li * (SPEC_KMAX + 1) * ld * 4;
            norm_mm(e, e->pf_x, W(e, b), e->pf_xn, 0, b + 2, e->pf_a, n, "norm", "in");
            PROF_TAG("conv");
            dispatch(e, s->k_convv, args(e, "pppuuup", e->pf_a, W(e, b + 3), kc, (uint32_t)e->conv_n, ld, n, raw),
                     (uint32_t)(e->conv_n + 255) / 256, 256);
            dispatch(e, e->k_copy, args(e, "ppu", e->pf_a, xs, n * ld), (n * ld + 255) / 256, 256);
            PROF_TAG("delta");
            if ((F & FAST_DELTA) && (e->t[b + 7].fmt == 6 || e->t[b + 7].fmt == 8)) {
                // the raw output into pf_h, then its norm and gate straight to the int8 form of the out projection
                if (s->k_deltas4)
                    dispatch(e, s->k_deltas4,
                             args(e, "pppppuuuu", e->pf_a, W(e, b + 4), W(e, b + 5), vc, e->pf_h, e->n_kh, e->n_vh, ld,
                                  n),
                             4 * e->n_vh, 64);
                else
                    dispatch(e, s->k_deltas,
                             args(e, "pppppuuuu", e->pf_a, W(e, b + 4), W(e, b + 5), vc, e->pf_h, e->n_kh, e->n_vh, ld,
                                  n),
                             2 * e->n_vh, 128);
                dispatch(e, s->k_gnq,
                         args(e, "pppuuufppp", e->pf_h, e->pf_a, W(e, b + 6), e->n_kh, e->n_vh, ld, (double)e->eps, e->x8,
                              e->dx8, e->init8),
                         n * e->n_vh, 128);
                PROF_TAG("out");
                swar_mm8(e, b + 7, e->pf_x, n, 1);
            } else {
                dispatch(e, s->k_deltav,
                         args(e, "ppppppuufuupu", e->pf_a, W(e, b + 4), W(e, b + 5), vc, W(e, b + 6), e->pf_h, e->n_kh,
                              e->n_vh, (double)e->eps, ld, n, (uint64_t)0, 0u),
                         e->n_vh, 256);
                PROF_TAG("out");
                mmr(e, b + 7, e->pf_h, e->pf_x, n, 1);
            }
            li++;
        } else {
            uint32_t ld = e->t[b + 4].rows, nq = e->n_heads * e->head_dim, G = e->n_heads + 2 * e->n_kv;
            double sc = 1.0 / sqrt((double)e->head_dim);
            norm_mm(e, e->pf_x, W(e, b), e->pf_xn, 0, b + 4, e->pf_a, n, "norm", "qkv");
            uint32_t nb = (pos + n - 1) / ATT_BLOCK + 1;   // blocks of the last row
            // (ATT_SLOTS only limits attn_part_tq_rows: with attn_long() the rows' qk stays one dispatch)
            int lng_v = ((F & FAST_LONG) || attn_long_must(e)) && attn_long_ok(e);
            if ((F & FAST_ATTN) && (lng_v || n * nb <= ATT_SLOTS)) {
                PROF_TAG("qk");
                dispatch(e, s->k_qkr,
                         args(e, "puppppppuuufp", e->pf_a, ld, W(e, b + 2), W(e, b + 3), ROPE(e), kc, vc, e->tq_tab, pos,
                              e->n_heads, e->n_kv, (double)e->eps, e->tq_split),
                         G * n, 64);
                PROF_TAG("attn");
                if (!((F & FAST_LONG) || attn_long_must(e)) ||
                    !attn_long(e, e->pf_a, ld, kc, vc, e->tq_split, pos, n, e->pf_h, nq)) {
                    dispatch(e, s->k_attnr,
                             args(e, "puppppuuufpu", e->pf_a, ld, kc, vc, e->attn_part, e->tq_tab, pos, e->n_heads,
                                  e->n_kv, sc, e->tq_split, nb),
                             n * nb * e->n_kv, 256);
                    dispatch(e, s->k_combr,
                             args(e, "ppupuuu", e->attn_part, e->pf_h, nq, e->tq_tab, e->n_heads, pos, nb),
                             n * e->n_heads, 256);
                }
            } else {
                PROF_TAG("qk");
                if (s->k_qkr) {   // (the rows kernel on its own: no FAST_ATTN needed)
                    dispatch(e, s->k_qkr,
                             args(e, "puppppppuuufp", e->pf_a, ld, W(e, b + 2), W(e, b + 3), ROPE(e), kc, vc, e->tq_tab,
                                  pos, e->n_heads, e->n_kv, (double)e->eps, e->tq_split),
                             G * n, 64);
                } else
                    for (uint32_t r = 0; r < n; r++)
                        dispatch(e, e->k_qk_tq,
                                 args(e, "pppppppuuufp", e->pf_a + (uint64_t)r * ld * 4, W(e, b + 2), W(e, b + 3),
                                      ROPE(e), kc, vc, e->tq_tab, pos + r, e->n_heads, e->n_kv, (double)e->eps,
                                      e->tq_split),
                                 G, 64);
                PROF_TAG("attn");
                int lng = ((F & FAST_LONG) || attn_long_must(e)) &&
                          attn_long(e, e->pf_a, ld, kc, vc, e->tq_split, pos, n, e->pf_h, nq);
                uint32_t n_att = lng ? 0 : n;
                for (uint32_t r = 0; r < n_att; r++) {
                    uint64_t q = e->pf_a + (uint64_t)r * ld * 4, out = e->pf_h + (uint64_t)r * nq * 4;
                    uint32_t p = pos + r, blocks = p / ATT_BLOCK + 1;
                    dispatch(e, e->k_attn_tq,
                             args(e, "pppppuuufp", q, kc, vc, e->attn_part, e->tq_tab, p, e->n_heads, e->n_kv, sc,
                                  e->tq_split),
                             blocks * e->n_kv, 256);
                    dispatch(e, e->k_comb_tq, args(e, "pppuu", e->attn_part, out, e->tq_tab, e->n_heads, blocks),
                             e->n_heads, 256);
                }
            }
            uint64_t gate = e->pf_a + (uint64_t)(e->n_heads + 2 * e->n_kv) * e->head_dim * 4;
            PROF_TAG("gate");
            if (fused(e, b + 5)) {
                dispatch(e, s->k_sigq, args(e, "ppuuppp", e->pf_h, gate, nq, ld, e->x8, e->dx8, e->init8),
                         n * nq / 1024, 256);
                PROF_TAG("o");
                swar_mm8(e, b + 5, e->pf_x, n, 1);
            } else {
                dispatch(e, e->k_sigr, args(e, "ppuuu", e->pf_h, gate, nq, ld, n), (n * nq + 255) / 256, 256);
                PROF_TAG("o");
                mmr(e, b + 5, e->pf_h, e->pf_x, n, 1);
            }
        }
        norm_mm(e, e->pf_x, W(e, b + 1), e->pf_xn, 0, mlp, e->pf_a, n, "norm", "gu");
        PROF_TAG("silu");
        if (fused(e, mlp + 1)) {
            dispatch(e, s->k_siluq, args(e, "puppp", e->pf_a, e->inter, e->x8, e->dx8, e->init8), n * e->inter / 1024,
                     256);
            PROF_TAG("down");
            swar_mm8(e, mlp + 1, e->pf_x, n, 1);
        } else {
            dispatch(e, e->k_silur, args(e, "ppuu", e->pf_a, e->pf_h, e->inter, n), (n * e->inter + 255) / 256, 256);
            PROF_TAG("down");
            mmr(e, mlp + 1, e->pf_h, e->pf_x, n, 1);
        }
    }
    // final norm of every row (the head's h), logits of every row, acceptance
    uint32_t npad = e->t[e->head_idx].rows;
    norm_mm(e, e->pf_x, W(e, 1), 0, s->Hc + rowb, e->head_idx, s->L, n, "final", "head");
    double min_gap = inv_temp > 0.0f ? 2.9957 / inv_temp : 0.0;
    PROF_TAG("accept");
    if (F & FAST_SAMPLE) {   // the rows' top logits and candidates in parallel, then the decisions over those
        uint32_t cl = (e->vocab + CB_CHUNK - 1) / CB_CHUNK, cq = (s->nd + CB_CHUNK - 1) / CB_CHUNK, gr = n * cl + K * cq;
        dispatch(e, s->k_pmax, args(e, "puuupuuuupp", s->L, npad, e->vocab, n, s->Q, s->nd, s->nd, K, 0u, s->cb,
                                    (uint64_t)0), gr, 256);
        dispatch(e, s->k_cand, args(e, "puuupuuuufpp", s->L, npad, e->vocab, n, s->Q, s->nd, s->nd, K, 0u, min_gap, s->cb,
                                    (uint64_t)0), gr, 256);
        dispatch(e, s->k_accc, args(e, "puupuufufpp", s->L, npad, e->vocab, s->Q, s->nd, s->nd, (double)inv_temp, seed,
                                    min_gap, s->st, s->cb), 1, 256);
    } else {
        dispatch(e, s->k_accept,
                 args(e, "puupuufufp", s->L, npad, e->vocab, s->Q, s->nd, s->nd, (double)inv_temp, seed, min_gap, s->st),
                 1, 256);
    }
    // commit: each DeltaNet state moved forward by the tokens kept
    PROF_TAG("commit");
    uint64_t cnt = s->st + ST_COMMIT * 4;
    if (s->nocommit) {
    } else if (F & FAST_COMMIT) {   // every layer in one dispatch for the conv states and one for the delta rule states
        uint64_t* tab = (uint64_t*)(uintptr_t)s->tab;
        uint32_t ld = 0, gpl = (uint32_t)(e->conv_n + 255) / 256;
        li = 0;
        for (uint32_t i = 0; i < e->n_layers; i++) {
            if (e->full_mask >> i & 1) continue;
            uint32_t b = e->layer_base[i];
            ld = e->t[b + 2].rows;
            tab[li * 4] = e->kc[i], tab[li * 4 + 1] = e->vc[i];
            tab[li * 4 + 2] = W(e, b + 4), tab[li * 4 + 3] = W(e, b + 5);
            li++;
        }
        dispatch(e, s->k_convall,
                 args(e, "ppuuup", s->tab, s->raw, (uint32_t)((SPEC_KMAX + 1) * e->conv_n), (uint32_t)e->conv_n, gpl, cnt),
                 li * gpl, 256);
        dispatch(e, s->k_deltaall, args(e, "ppuuuup", s->tab, s->xs, (SPEC_KMAX + 1) * ld, e->n_kh, e->n_vh, ld, cnt),
                 li * e->n_vh, 256);
    } else {
        li = 0;
        for (uint32_t i = 0; i < e->n_layers; i++) {
            if (e->full_mask >> i & 1) continue;
            uint32_t b = e->layer_base[i], ld = e->t[b + 2].rows;
            uint64_t raw = s->raw + (uint64_t)li * (SPEC_KMAX + 1) * e->conv_n * 4;
            uint64_t xs = s->xs + (uint64_t)li * (SPEC_KMAX + 1) * ld * 4;
            dispatch(e, s->k_commit, args(e, "ppup", e->kc[i], raw, (uint32_t)e->conv_n, cnt),
                     (uint32_t)(e->conv_n + 255) / 256, 256);
            dispatch(e, s->k_deltav,
                     args(e, "ppppppuufuupu", xs, W(e, b + 4), W(e, b + 5), e->vc[i], W(e, b + 6), (uint64_t)0, e->n_kh,
                          e->n_vh, (double)e->eps, ld, n, cnt, 1u),
                     e->n_vh, 256);
            li++;
        }
    }
    __asm__ volatile("sfence" ::: "memory");   // (the table above, before the GPU reads it)
    if (submit_go(e) || spec_wait(e, s->v_gpu[K])) return -1;
    s->v_gpu[K] = e->last_gpu_seconds;
    s->gpu_v += e->last_gpu_seconds;
    return 0;
}

// One cycle. tok (at position pos) is the token drawn last; the tokens kept after it go to out[0..*n_out), the token
// drawn after them to *next. max_new caps the tokens kept (out + next). Returns 0, or -1 with e->error set.
int engine_spec_step(Engine* e, uint32_t tok, int pos, float temperature, uint32_t seed, int max_new, uint32_t* out,
                     int* n_out, uint32_t* next) {
    Spec* s = &g_spec;
    float inv_temp = temperature > 0.0f ? 1.0f / temperature : 0.0f;
    double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
    *n_out = 0;
    if (pos + 1 > (int)e->ctx_limit) {
        fail(e, "context full (%d tokens)", pos + 1);
        return -1;
    }
    uint32_t H = e->hidden;
    if ((uint32_t)pos <= s->pbase) {   // (nothing of the conversation in the head yet: one token the usual way)
        *n_out = 0;
        return engine_run(e, &tok, 1, pos, temperature, seed, next);
    }
    uint32_t hp = (uint32_t)pos - s->pbase;   // the head's index of pos
    if (!s->drafted) {   // the pair (carry, tok) first: the head and a draft
        int32_t r = spec_slot(e, tok, engine_row_of_fast(e, tok));
        int stage_last = r < 0;
        if (stage_last && spec_fetch(e, tok)) return -1;
        uint32_t rr = (uint32_t)(r < 0 ? 0 : r);
        if (spec_draft(e, &rr, 1, hp - 1, stage_last, inv_temp, seed * 2654435761u + 17, s->kmax, 0)) return -1;
    }
    volatile uint32_t* st = ST();
    uint32_t K = st[ST_STOP] && st[ST_K] == 0 ? 0 : st[ST_K];
    int room = (int)e->ctx_limit - pos - 1;
    if ((int)K > room) K = room < 0 ? 0 : (uint32_t)room;
    if ((int)K > max_new - 1) K = max_new > 1 ? (uint32_t)(max_new - 1) : 0;
    uint32_t d[SPEC_KMAX];
    for (uint32_t i = 0; i < K; i++) d[i] = st[ST_D + i];
    double tv = (double)sceKernelReadTsc() / e->tsc_freq;
    if (spec_verify(e, tok, (uint32_t)pos, K, inv_temp, seed)) return -1;
    double td = (double)sceKernelReadTsc() / e->tsc_freq;
    s->wall_v += td - tv;
    uint32_t j = st[ST_J], nx = st[ST_NEXT];
    if (j > K || nx >= e->vocab) {
        fail(e, "spec: acceptance gave j %u next %u", j, nx);
        return -1;
    }
    for (uint32_t i = 0; i < j; i++) out[i] = engine_token_of(e, d[i]);
    *n_out = (int)j;
    *next = engine_token_of(e, nx);
    e->last_row = nx;
    s->cycles++, s->proposed += K, s->kept += j, s->tokens += j + 1;
    // the head over the new pairs (h_pos+r, x_pos+r+1), r = 0..j (the last with the token just drawn), and a draft
    int stop = 0;
    for (int i = 0; i < 4; i++) stop |= s->stop_rows[i] == nx;
    if (stop) {
        // (the turn or the reasoning ends: no draft. The head still gets the pairs of the drafts kept, (h_pos+r,
        // d_r+1) at index pos + r, so that its cache has no hole there; the carry is h at pos + j, for what comes next)
        begin(e);
        for (uint32_t r = 0; r < j; r++)
            dispatch(e, s->k_emb, args(e, "ppuupup", s->table, s->st, 0xFFFFu, d[r], s->E + (uint64_t)r * H * 4, H,
                                       (uint64_t)0), 1, 256);
        if (j) mtp_rows(e, s->E, s->Hc + (uint64_t)H * 4, j, hp, 0);
        dispatch(e, e->k_copy, args(e, "ppu", s->Hc + (uint64_t)(j + 1) * H * 4, s->Hc, H), H / 256, 256);
        if (submit(e)) return -1;
        s->drafted = 0;
    } else {
        uint32_t rows[SPEC_KMAX + 1];
        for (uint32_t i = 0; i < j; i++) rows[i] = d[i];
        int32_t sx = spec_slot(e, *next, (int32_t)nx);
        rows[j] = sx < 0 ? 0 : (uint32_t)sx;
        int stage_last = sx < 0;
        if (stage_last && spec_fetch(e, *next)) return -1;
        // Hc rows 1..j+1 are the h's of positions pos..pos+j: shift them to rows 0..j for spec_draft
        uint32_t shift = j + 1;
        if (!(s->fast & FAST_SHIFT)) {
            begin(e);
            dispatch(e, e->k_copy, args(e, "ppu", s->Hc + (uint64_t)H * 4, s->X, (j + 1) * H), (j + 1) * H / 256, 256);
            dispatch(e, e->k_copy, args(e, "ppu", s->X, s->Hc, (j + 1) * H), (j + 1) * H / 256, 256);
            if (submit(e)) return -1;
            shift = 0;
        }
        if (spec_draft(e, rows, j + 1, hp, stage_last, inv_temp, seed * 2654435761u + 17, s->kmax, shift)) return -1;
    }
    double t1 = (double)sceKernelReadTsc() / e->tsc_freq;
    s->wall_d += t1 - td;
    s->wall += t1 - t0;
    e->last_gpu_seconds = 0;
    return 0;
}

void spec_stats(const Engine* e, char* buf, int n) {
    (void)e;
    const Spec* s = &g_spec;
    double c = s->cycles ? 1e3 / s->cycles : 0.0;
    snprintf(buf, n, "spec: %llu cycles, %llu tokens (%.2f per cycle), drafts kept %llu of %llu (%.0f %%), GPU %.1f + %.1f "
             "ms per cycle, %.1f tokens/s in the engine (wall %.1f + %.1f of %.1f ms per cycle; rows outside the draft "
             "table %llu, %llu from the disk, %.1f ms)",
             (unsigned long long)s->cycles, (unsigned long long)s->tokens, s->cycles ? (double)s->tokens / s->cycles : 0.0,
             (unsigned long long)s->kept, (unsigned long long)s->proposed,
             s->proposed ? 100.0 * s->kept / s->proposed : 0.0, s->gpu_v * c, s->gpu_d * c,
             s->wall > 0 ? s->tokens / s->wall : 0.0, s->wall_v * c, s->wall_d * c, s->wall * c,
             (unsigned long long)s->rows, (unsigned long long)s->rows_disk, s->rows_secs * 1e3);
}

void spec_stats_reset(void) {
    Spec* s = &g_spec;
    s->cycles = s->proposed = s->kept = s->tokens = 0;
    s->gpu_v = s->gpu_d = s->wall = s->wall_v = s->wall_d = s->rows_secs = 0;
    s->rows = s->rows_disk = 0;
}

// ---- profile (test aid) ------------------------------------------------------------------------------------------
// /data/garlic_specprof.txt = "<position> [repetitions]" (defaults 400 and 5): once, when the head is first loaded,
// the verification of 1..4 rows (K = 0..3) and the draft submission at that position, with a GPU timestamp after
// every dispatch (engine.c prof_at); the time per stage, split into int8 quantization (q8), SWAR products (mv, with
// their GB/s), split-K sums and the rest, goes to the log. The conversation is reset afterwards.
#define PROF_TAGS 40
typedef struct {
    const char* tag;
    uint32_t n;
    double q8, mv, sum, other;
    uint64_t bytes;
} ProfRow;

static int prof_row(ProfRow* r, int* nr, const char* tag) {
    for (int i = 0; i < *nr; i++)
        if (!strcmp(r[i].tag, tag)) return i;
    if (*nr >= PROF_TAGS) return PROF_TAGS - 1;
    memset(&r[*nr], 0, sizeof(ProfRow));
    r[*nr].tag = tag;
    return (*nr)++;
}

// the dispatches of the last submission into the rows (start: the submission's first stamp)
static double prof_take(ProfRow* r, int* nr, uint64_t start) {
    double sum = 0;
    uint64_t prev = start;
    for (uint32_t i = 0; i < prof_n && i < prof_cap; i++) {
        uint64_t t = prof_at[i];
        double d = t > prev ? (double)(t - prev) / 100.0e6 : 0.0;
        prev = t;
        sum += d;
        ProfRow* p = &r[prof_row(r, nr, prof_tag[i])];
        p->n++;
        const char* k = prof_kern[i];
        if (!strcmp(k, "quant_x8")) p->q8 += d;
        else if (!strncmp(k, "swar", 4)) p->mv += d;
        else if (!strcmp(k, "sum_split")) p->sum += d;
        else p->other += d;
    }
    return sum;
}

static void prof_print(const char* what, ProfRow* r, int nr, int reps, double gpu, double sum, uint32_t disp) {
    say("prof %s: GPU %.3f ms (dispatches %.3f), %u dispatches", what, gpu * 1e3 / reps, sum * 1e3 / reps, disp / reps);
    for (int i = 0; i < nr; i++) {
        ProfRow* p = &r[i];
        if (!p->n) continue;
        double tot = (p->q8 + p->mv + p->sum + p->other) * 1e3 / reps;
        double gbs = p->mv > 0 && p->bytes ? (double)p->bytes * reps / p->mv / 1e9 : 0.0;
        say("prof   %-9s %4u disp %7.3f ms | q8 %.3f  mv %.3f (%.0f GB/s)  sum %.3f  other %.3f", p->tag, p->n / reps, tot,
            p->q8 * 1e3 / reps, p->mv * 1e3 / reps, gbs, p->sum * 1e3 / reps, p->other * 1e3 / reps);
    }
}

// The verification itself with each shortcut against the kernels of 1.21: the same state, position and drafts, the
// commit left out (s->nocommit, so the state does not move), the logits rows compared element by element and the
// acceptance's decisions (greedy and T 0.7, same seed) compared.
static void spec_vtest(Engine* e, uint32_t tok, int P) {
    Spec* s = &g_spec;
    uint32_t ld = e->t[e->head_idx].rows, nv = e->vocab;
    float* ref = (float*)malloc((size_t)(SPEC_KMAX + 1) * nv * 4);
    if (!ref) return;
    volatile uint32_t* st = ST();
    static const uint32_t masks[8] = {FAST_SAMPLE, FAST_FUSE, FAST_COMMIT, FAST_ATTN, FAST_SHIFT, FAST_DELTA, FAST_LONG,
                                      FAST_ALL};
    uint32_t fast0 = s->fast;
    s->nocommit = 1;
    for (int ti = 0; ti < 2; ti++) {
        float inv_temp = ti ? 1.0f / 0.7f : 0.0f;
        for (uint32_t K = 0; K <= SPEC_KMAX; K++) {
            uint32_t n = K + 1;
            for (uint32_t i = 0; i < K; i++) st[ST_D + i] = 100u + 37u * i;
            s->fast = 0;
            if (spec_verify(e, tok, (uint32_t)P, K, inv_temp, 99u)) break;
            const float* L = (const float*)(uintptr_t)s->L;
            for (uint32_t r = 0; r < n; r++) memcpy(ref + (size_t)r * nv, L + (size_t)r * ld, (size_t)nv * 4);
            uint32_t j0 = st[ST_J], nx0 = st[ST_NEXT];
            for (int m = 0; m < 8; m++) {
                s->fast = masks[m] & fast0;
                for (uint32_t i = 0; i < K; i++) st[ST_D + i] = 100u + 37u * i;
                if (spec_verify(e, tok, (uint32_t)P, K, inv_temp, 99u)) break;
                double md = 0;
                uint32_t ndiff = 0, amx_same = 0, nbad = 0;
                for (uint32_t r = 0; r < n; r++) {
                    const float* a = ref + (size_t)r * nv;
                    const float* b = L + (size_t)r * ld;
                    uint32_t ia = 0, ib = 0;
                    for (uint32_t i = 0; i < nv; i++) {
                        uint32_t u;
                        memcpy(&u, b + i, 4);
                        nbad += (u & 0x7F800000u) == 0x7F800000u;   // NaN / inf: the max below cannot see them
                        if (a[i] != b[i]) {
                            ndiff++;
                            double d = fabs((double)a[i] - (double)b[i]);
                            if (d > md) md = d;
                        }
                        if (a[i] > a[ia]) ia = i;
                        if (b[i] > b[ib]) ib = i;
                    }
                    amx_same += ia == ib;
                }
                say("vtest T %.1f rows %u mask %2u: %u of %u logits differ (max %.3e), argmax same in %u of %u rows; "
                    "decision j %u next %u (old kernels: j %u next %u)%s%s",
                    ti ? 0.7 : 0.0, n, s->fast, ndiff, n * nv, md, amx_same, n, st[ST_J], st[ST_NEXT], j0, nx0,
                    st[ST_J] == j0 && st[ST_NEXT] == nx0 ? "" : "  DECISION DIFFERS", nbad ? "  NOT FINITE" : "");
            }
        }
    }
    s->nocommit = 0;
    s->fast = fast0;
    free(ref);
}

static void spec_profile(Engine* e) {
    static int done;
    Spec* s = &g_spec;
    size_t sz;
    char* f = (char*)read_file("/data/garlic_specprof.txt", &sz);
    if (!f || done) {
        free(f);
        return;
    }
    done = 1;
    char b[64] = {0};
    memcpy(b, f, sz < 63 ? sz : 63);
    free(f);
    int P = atoi(b), R = 5;
    char* sp = strchr(b, ' ');
    if (sp) R = atoi(sp + 1);
    if (P < 8) P = 400;
    if (P > (int)e->ctx_limit - 16) P = (int)e->ctx_limit - 16;
    if (R < 1 || R > 20) R = 5;
    say("prof: filling the context to %d", P);
    static uint32_t ids[512];
    uint32_t next = 0;
    engine_reset(e);
    for (int o = 0; o < P; o += 512) {
        int n = P - o < 512 ? P - o : 512;
        for (int i = 0; i < n; i++) ids[i] = 1000u + (uint32_t)((o + i) * 7919u % 60000u);
        if (engine_run(e, ids, n, o, 0.7f, 1, &next)) {
            say("prof: %s", e->error);
            engine_reset(e);
            return;
        }
    }
    // bytes of the SWAR matrices per stage
    uint64_t by_in = 0, by_out = 0, by_qkv = 0, by_o = 0, by_gu = 0, by_down = 0;
    for (uint32_t i = 0; i < e->n_layers; i++) {
        uint32_t bb = e->layer_base[i];
        int full = e->full_mask >> i & 1;
        uint32_t mlp = bb + (full ? 6 : 8);
        if (full) by_qkv += e->t[bb + 4].size, by_o += e->t[bb + 5].size;
        else by_in += e->t[bb + 2].size, by_out += e->t[bb + 7].size;
        by_gu += e->t[mlp].size, by_down += e->t[mlp + 1].size;
    }
    static const char* tags[7] = {"in", "out", "qkv", "o", "gu", "down", "head"};
    uint64_t bytes[7] = {by_in, by_out, by_qkv, by_o, by_gu, by_down, e->t[e->head_idx].size};
    volatile uint32_t* st = ST();
    float inv_temp = 1.0f / 0.7f;
    uint32_t fast0 = s->fast;
    for (int pass = 0; pass < 2; pass++) {   // the kernels of 1.21 (mask 0), then the shortcuts on
        s->fast = pass ? fast0 : 0;
        say("prof: verification shortcuts mask %u", s->fast);
        for (uint32_t K = 0; K <= SPEC_KMAX; K++) {
            ProfRow r[PROF_TAGS];
            int nr = 0;
            for (int t = 0; t < 7; t++) r[prof_row(r, &nr, tags[t])].bytes = bytes[t];
            double gpu = 0, sum = 0, wall = 0;
            uint32_t disp = 0, jsum = 0;
            for (int rep = 0; rep < R; rep++) {
                st[ST_STOP] = 0;
                for (uint32_t i = 0; i < K; i++) st[ST_D + i] = 100u + 37u * i;
                prof_at = (volatile uint64_t*)(uintptr_t)s->prof, prof_n = 0, prof_cap = 4096;
                double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
                int bad = spec_verify(e, next, (uint32_t)P, K, inv_temp, 77u + (uint32_t)rep);
                wall += (double)sceKernelReadTsc() / e->tsc_freq - t0;
                if (bad) {
                    prof_at = NULL;
                    say("prof: %s", e->error);
                    engine_reset(e);
                    return;
                }
                gpu += e->last_gpu_seconds;
                disp += prof_n;
                jsum += st[ST_J];
                sum += prof_take(r, &nr, e->stamps[0]);
                prof_at = NULL;
            }
            char what[96];
            snprintf(what, sizeof(what), "verify %u rows at %d (wall %.3f ms, drafts kept %.1f)", K + 1, P, wall * 1e3 / R,
                     (double)jsum / R);
            prof_print(what, r, nr, R, gpu, sum, disp);
        }
        // the draft submission: the head over c new pairs, then the whole chain (theta 0: every step proposes)
        for (uint32_t c = 1; c <= 3; c++) {
            ProfRow r[PROF_TAGS];
            int nr = 0;
            double gpu = 0, sum = 0, wall = 0;
            uint32_t disp = 0, ksum = 0;
            static const uint32_t rows[6] = {100, 137, 174, 211, 248, 285};
            for (int rep = 0; rep < R; rep++) {
                float th = s->theta;
                s->theta = 0.0f;
                prof_at = (volatile uint64_t*)(uintptr_t)s->prof, prof_n = 0, prof_cap = 4096;
                double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
                int kd = s->kmax > 0 ? s->kmax : 2;
            int bad = spec_draft(e, rows, c, (uint32_t)P, 0, inv_temp, 91u + (uint32_t)rep, kd, 0);
                wall += (double)sceKernelReadTsc() / e->tsc_freq - t0;
                s->theta = th;
                if (bad) {
                    prof_at = NULL;
                    say("prof: %s", e->error);
                    engine_reset(e);
                    return;
                }
                gpu += e->last_gpu_seconds;
                disp += prof_n;
                ksum += st[ST_K];
                sum += prof_take(r, &nr, e->stamps[0]);
                prof_at = NULL;
            }
            char what[96];
            snprintf(what, sizeof(what), "draft over %u pairs + chain of %.1f (wall %.3f ms)", c, (double)ksum / R,
                     wall * 1e3 / R);
            prof_print(what, r, nr, R, gpu, sum, disp);
        }
    }
    s->fast = fast0;
    if ((fast0 & FAST_LONG) && attn_long_ok(e)) {   // the long-context attention's waves per dispatch (attn_long)
        static const uint32_t wv[7] = {36, 72, 108, 144, 216, 288, 432};
        uint32_t w0 = g_attn.waves;
        for (int wi = 0; wi < 7; wi++) {
            g_attn.waves = wv[wi];
            ProfRow r[PROF_TAGS];
            int nr = 0;
            double gpu = 0;
            for (int rep = 0; rep < R; rep++) {
                st[ST_STOP] = 0;
                for (uint32_t i = 0; i < 2; i++) st[ST_D + i] = 100u + 37u * i;
                prof_at = (volatile uint64_t*)(uintptr_t)s->prof, prof_n = 0, prof_cap = 4096;
                int bad = spec_verify(e, next, (uint32_t)P, 2, inv_temp, 77u + (uint32_t)rep);
                if (bad) {
                    prof_at = NULL;
                    break;
                }
                gpu += e->last_gpu_seconds;
                prof_take(r, &nr, e->stamps[0]);
                prof_at = NULL;
            }
            ProfRow* a = &r[prof_row(r, &nr, "attn")];
            say("prof attn waves %u: verify 3 rows at %d: attention %.3f ms, GPU %.3f ms", wv[wi], P,
                (a->q8 + a->mv + a->sum + a->other) * 1e3 / R, gpu * 1e3 / R);
        }
        g_attn.waves = w0;
    }
    spec_vtest(e, next, P);
    s->drafted = 0;
    engine_reset(e);
    say("prof: done");
}

// ---- exactness test (test aid) -----------------------------------------------------------------------------------
// /data/garlic_spectest.txt = "<tokens> [masks...]" (default 96 tokens, the mask on): once, when the head is loaded,
// every prompt of /data/garlic_spectest_ids.bin (uint32 count, then its ids; 0xFFFFFFF0 / 0xFFFFFFF1 stand for
// <|im_start|> / <|im_end|>) is answered greedy and at temperature 0.7 (fixed seeds) with garlic_fast 0 (the kernels
// of 1.21) and with each mask given. The tokens must match one for one; every cycle's logits rows (the verified ones)
// are compared through a hash of their bits and their top logit. The tokens per second of each run go to the log.
#define TEST_MAXC 1024
#define TEST_MAXT 1100

typedef struct {
    uint64_t hash;
    float top;
    uint32_t rows;
} TestCyc;

// FNV-1a over the bits of the verified logits rows, and the largest logit
static uint64_t test_hash(Engine* e, uint32_t rows, float* top) {
    const uint32_t* l = (const uint32_t*)(uintptr_t)g_spec.L;
    uint32_t ld = e->t[e->head_idx].rows;
    uint64_t h = 1469598103934665603ull;
    float m = -3.0e38f;
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t i = 0; i < e->vocab; i++) {
            uint32_t v = l[(uint64_t)r * ld + i];
            h = (h ^ v) * 1099511628211ull;
            float f;
            memcpy(&f, &v, 4);
            if (f > m) m = f;
        }
    *top = m;
    return h;
}

// One answer: the prompt, then cycles until `want` tokens or the end of the turn. -> tokens (count), per-cycle records
// (cyc 0: none)
static int test_run(Engine* e, const uint32_t* ids, int n, float temp, int want, uint32_t* toks, TestCyc* cyc,
                    int* ncyc, double* secs) {
    Spec* s = &g_spec;
    uint32_t next = 0, seed = 4242;
    engine_reset(e);
    spec_stats_reset();
    if (engine_run(e, ids, n, 0, temp, seed++, &next)) return -1;
    int nt = 0, pos = n;
    *ncyc = 0, *secs = 0;
    toks[nt++] = next;
    while (nt < want && nt < TEST_MAXT - 8 && next != e->im_end && next != e->eos2) {
        uint32_t out[8];
        int no = 0;
        uint64_t prop = s->proposed, cyc0 = s->cycles;
        double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
        if (engine_spec_step(e, next, pos, temp, seed++, want - nt, out, &no, &next)) return -1;
        *secs += (double)sceKernelReadTsc() / e->tsc_freq - t0;
        if (cyc && *ncyc < TEST_MAXC && s->cycles > cyc0) {   // (a cycle: it verified K + 1 rows)
            TestCyc* c = &cyc[(*ncyc)++];
            c->rows = (uint32_t)(s->proposed - prop) + 1;
            c->hash = test_hash(e, c->rows, &c->top);
        }
        for (int i = 0; i < no; i++) toks[nt++] = out[i];
        toks[nt++] = next;
        pos += no + 1;
    }
    return nt;
}

// "sweep" in /data/garlic_spectest.txt: the draft length caps (and thresholds) tried in turn on the same prompts,
// greedy, so every setting writes the same tokens and only the number of cycles changes. (Greedy, the draft is always
// sure of its pick: theta only matters with a temperature.)
static void spec_sweep(Engine* e, uint32_t* all, uint32_t words, int want) {
    Spec* s = &g_spec;
    static const struct { int k; float th; } cfg[8] = {{2, 0.5f}, {1, 0.5f}, {2, 0.3f}, {2, 0.4f},
                                                        {2, 0.6f}, {2, 0.7f}, {3, 0.5f}, {3, 0.7f}};
    static uint32_t toks[TEST_MAXT];
    int k0 = s->kmax;
    float th0 = s->theta;
    for (int c = 0; c < 8; c++) {
        s->kmax = cfg[c].k, s->theta = cfg[c].th;
        double secs = 0, tok = 0, cyc = 0;
        for (uint32_t w = 0; w < words;) {
            uint32_t n = all[w++];
            if (n == 0 || w + n > words || n > 4096) break;
            int nc;
            double sc;
            int nt = test_run(e, all + w, (int)n, 0.0f, want, toks, NULL, &nc, &sc);   // (counts from 0)
            w += n;
            if (nt < 0) {
                say("spec sweep: %s", e->error);
                goto out;
            }
            secs += sc, tok += nt - 1, cyc += (double)s->cycles;
        }
        say("spec sweep: K %d theta %.2f: %.0f tokens, %.2f per cycle, %.1f tokens/s in the engine", cfg[c].k,
            (double)cfg[c].th, tok, cyc > 0 ? tok / cyc : 0.0, secs > 0 ? tok / secs : 0.0);
    }
out:
    s->kmax = k0, s->theta = th0;
}

static void spec_selftest(Engine* e) {
    static int done;
    Spec* s = &g_spec;
    size_t sz;
    char* f = (char*)read_file("/data/garlic_spectest.txt", &sz);
    if (!f || done) {
        free(f);
        return;
    }
    done = 1;
    char b[96] = {0};
    memcpy(b, f, sz < 95 ? sz : 95);
    free(f);
    int want = atoi(b);
    if (want < 8 || want > 1000) want = 96;
    uint32_t masks[8];
    int nm = 0;
    for (char* p = strchr(b, ' '); p && nm < 8; p = strchr(p + 1, ' '))
        if (p[1] >= '0' && p[1] <= '9') masks[nm++] = (uint32_t)atoi(p + 1) & FAST_ALL;
    if (!nm) masks[nm++] = s->fast;
    uint32_t* all = (uint32_t*)read_file("/data/garlic_spectest_ids.bin", &sz);
    if (!all) {
        say("spec test: /data/garlic_spectest_ids.bin missing");
        return;
    }
    uint32_t fast0 = s->fast, words = (uint32_t)(sz / 4);
    int attn_on0 = g_attn.on;
    for (uint32_t w = 0; w < words;) {   // the stand-ins for the model's own <|im_start|> / <|im_end|>
        uint32_t n = all[w++];
        if (n == 0 || w + n > words || n > 4096) break;
        for (uint32_t i = 0; i < n; i++, w++)
            if (all[w] == 0xFFFFFFF0u) all[w] = e->im_start;
            else if (all[w] == 0xFFFFFFF1u) all[w] = e->im_end;
    }
    if (strstr(b, "sweep")) {
        spec_sweep(e, all, words, want);
        goto out;
    }
    static uint32_t ta[TEST_MAXT], tb[TEST_MAXT];
    static TestCyc ca[TEST_MAXC], cbk[TEST_MAXC];
    static const float temps[2] = {0.0f, 0.7f};
    int bad[8] = {0}, runs = 0;
    double sum_a = 0, sum_b[8] = {0}, tok_a = 0, tok_b[8] = {0};
    for (uint32_t w = 0, prompt = 0; w < words; prompt++) {
        uint32_t n = all[w++];
        if (n == 0 || w + n > words || n > 4096) break;
        uint32_t* ids = all + w;
        w += n;
        for (int ti = 0; ti < 2; ti++) {
            int na, nca;
            double sa;
            s->fast = 0;
            g_attn.on = 0;   // (the prompt and the steps follow g_attn.on, not the mask)
            na = test_run(e, ids, (int)n, temps[ti], want, ta, ca, &nca, &sa);
            if (na < 0) {
                say("spec test: %s", e->error);
                goto out;
            }
            sum_a += sa, tok_a += na - 1, runs++;
            for (int mi = 0; mi < nm; mi++) {
                int nb, ncb;
                double sb;
                s->fast = masks[mi];
                g_attn.on = attn_on0 && (masks[mi] & FAST_LONG) != 0;
                nb = test_run(e, ids, (int)n, temps[ti], want, tb, cbk, &ncb, &sb);
                if (nb < 0) {
                    say("spec test: %s", e->error);
                    goto out;
                }
                sum_b[mi] += sb, tok_b[mi] += nb - 1;
                int first = -1;
                for (int i = 0; i < (na < nb ? na : nb); i++)
                    if (ta[i] != tb[i]) {
                        first = i;
                        break;
                    }
                if (first < 0 && na != nb) first = na < nb ? na : nb;
                int same = 0, cmp = nca < ncb ? nca : ncb;
                float dtop = 0;
                for (int c = 0; c < cmp; c++) {
                    if (ca[c].rows != cbk[c].rows) break;
                    same += ca[c].hash == cbk[c].hash;
                    float d = ca[c].top - cbk[c].top;
                    if (d < 0) d = -d;
                    if (d > dtop) dtop = d;
                }
                bad[mi] += first >= 0;
                say("spec test: prompt %u T %.1f mask %u: %s (%d tokens; logits rows identical in %d of %d cycles, top "
                    "logit differs by up to %.2e); %.1f -> %.1f tokens/s",
                    prompt, (double)temps[ti], masks[mi], first < 0 ? "same tokens" : "TOKENS DIFFER", na, same, cmp,
                    (double)dtop, sa > 0 ? (na - 1) / sa : 0.0, sb > 0 ? (nb - 1) / sb : 0.0);
                if (first >= 0) say("spec test:   first difference at token %d of %d / %d", first, na, nb);
                char sl[300];
                spec_stats(e, sl, sizeof(sl));
                say("spec test:   %s", sl);
            }
        }
    }
    for (int mi = 0; mi < nm; mi++)
        say("spec test: mask %u: %d of %d runs with the same tokens; engine %.1f -> %.1f tokens/s over all prompts",
            masks[mi], runs - bad[mi], runs, sum_a > 0 ? tok_a / sum_a : 0.0,
            sum_b[mi] > 0 ? tok_b[mi] / sum_b[mi] : 0.0);
out:
    free(all);
    s->fast = fast0;
    g_attn.on = attn_on0;
    s->drafted = 0;
    engine_reset(e);
    say("spec test: done");
}

// The head's carry (h at the position before the next token) goes with the DeltaNet state ("Pensar"): 16 KiB.
uint64_t spec_carry(void) { return g_spec.ready ? g_spec.Hc : 0; }

// T3's weights read again into their memory (the head had borrowed it): ~280 MiB from the disk.
int t3_reload(Engine* e) {
    T3* t = &e->t3;
    if (!t->ready || t->fd < 0) return -1;
    uint64_t done = 0;
    while (done < t->gpu_size) {
        uint64_t n = t->gpu_size - done < (32ull << 20) ? t->gpu_size - done : 32ull << 20;
        ssize_t r = pread(t->fd, (uint8_t*)(uintptr_t)t->model + done, n, (off_t)done);
        if (r <= 0) break;
        done += r;
    }
    __asm__ volatile("sfence" ::: "memory");
    return done == t->gpu_size ? 0 : -1;
}

// The draft length cap (0 = the head off); k < 0 leaves it. Returns the previous one.
int spec_kmax(int k) {
    int old = g_spec.kmax;
    if (k >= 0 && k <= SPEC_KMAX) g_spec.kmax = k;
    return old;
}

// The draft's stop threshold (theta < 0 leaves it). Returns the previous one.
float spec_theta(float theta) {
    float old = g_spec.theta;
    if (theta >= 0.0f) g_spec.theta = theta;
    return old;
}
