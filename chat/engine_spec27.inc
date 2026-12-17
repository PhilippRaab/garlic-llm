// Garlic LLM, the 27B: several tokens a pass with the model's own MTP head (Ternary Bonsai 2.5 27B's blk.64, in
// ternary: pc/convert_27b.py --mtp). Included at the end of engine.c in the 27B build, in place of the 9B's
// engine_spec.inc: the same functions for main.c and api_run.inc (spec_active, engine_spec_step, spec_stats, ...).
// Only with the whole model (a second block of GPU memory, engine_view.inc), the head's section in the weights file
// and room for it after the model and the context chosen (spec27_setup); else spec_active is 0 and nothing changes.
//
// The head (as the 9B's, engine_spec.inc): index i of its own sequence takes (h_i, x_{i+1}), the model's state after
// the final norm at position i and the embedding of the next token, as fc([norm_e(x), norm_h(h)]) (here two products,
// one per half), one full-attention layer with a cache of its own and a norm; lm_head of that is the draft of
// x_{i+2}, and the output is the h of a chained step.
//
// A cycle (engine_spec_step):
//   V  the model over [tok, d_1..d_K] at pos..pos+K as rows of one pass. Every row is drawn with sample() and the seed
//      it would have alone (seed + row); a draft is kept when it is the token its row drew, so the reply is the one
//      the same seeds give one token at a time, but for the last bits (the kernels of 2 and 3 rows do not round as
//      those of one token: shaders/tern.h, and the Gated DeltaNet's own step).
//      The token's row stores the Gated DeltaNet state; the drafts' rows run from it without storing, each from the
//      state rounded to int8 as a token alone would have left it (delta_rows_q8_v, conv_silu_rows_v).
//   D  the commit of the drafts kept (batched across Gated DeltaNet layers when available), the head over the new
//      pairs (the last one with the token just drawn), and the draft of the token after it: lm_head's first nd rows
//      of the head's output, drawn with the seed and noise its row will have. A second draft is one more small
//      submission (the first draft's embedding row comes from the CPU: the 27B's embedding is on the disk).
// How many drafts a pass checks follows what was kept so far (a1, a2) and what each pass costs (s27_check). When the
// drafts keep failing the head rests: passes of one row and no head step at all; the pairs it missed go through it in
// one step every S27_PEND tokens, with a draft whose fate tells whether to go on resting (s27_rest).
// The prompt's batches (engine_run) feed the head with their pairs (spec_prefill), so it sees the whole conversation.

#define S27_KMAX 2
#define S27_ROWS (S27_KMAX + 1)
#define S27_PEND 16         // the head rests for at most this many tokens before it catches up (rows of E)
#define S27_T1 78.0f
#define S27_T2 104.0f
#define S27_T3 140.0f
#define S27_D 10.0f
enum { M27_PRE_E, M27_PRE_H, M27_FC_E, M27_FC_H, M27_ATTN_NORM, M27_MLP_NORM, M27_Q_NORM, M27_K_NORM, M27_QKV, M27_O,
       M27_GU, M27_DOWN, M27_NORM, M27_N };
#define S27_SLOT_D 8        // e->last[8], [9]: the drafts drawn

typedef struct {
    int ready, on;
    int drafted;                 // the head has every pair up to the last position fed, and d[] for what follows
    uint32_t t0;                 // the head's first record in e->t[]
    uint32_t nd;                 // lm_head's rows a draft is drawn from (the first ones: the most frequent tokens)
    uint32_t pbase;              // the head follows the conversation from this position on (spec_follow); its own
                                 //   index of position p is p - pbase (spec27_head)
    int kmax;
    uint64_t kc, vc, split;      // its cache: blocks of 8192 positions, k then v
    uint64_t lo, hi;             // its memory in the engine's block (offsets): buffers, cache and weights
    int lent;                    // that memory is the dictation's for now (spec27_suspend), or was and the head is not
                                 //   on again yet (spec27_resume)
    uint64_t Hc, E, hx, O, L, raw, xs, tab;
    uint32_t ld_l;               // L's row pitch (lm_head's rows)
    uint32_t nl, ld, rows;       // Gated DeltaNet layers, floats of a row of their input, rows of Hc / hx / O
    uint32_t d[S27_KMAX];        // drafts, as lm_head rows
    int n_d;
    const GpuKernel *k_deltav, *k_convv, *k_convc;
    const GpuKernel *k_commit_all;
    int neo;
    float t_pass[S27_ROWS], t_draft, t_chain;  // wall-clock ms
    float a1, a2;                // drafts kept so far: the first, and the second after the first (running means)
    int rest;                    // the head rests (s27_rest): no head step after passes of one row
    uint32_t pend, pq, pend_max; // pairs it has not had yet: indices pq..pq + pend - 1 (h in Hc rows 1..pend)
    uint32_t tick;               // cycles, for the second drafts made only to keep a2 up to date
    uint64_t cycles, proposed, kept, tokens, pass[S27_ROWS], shadow1, shadow1_ok, shadow2, shadow2_ok, rested, catchups;
    int chk;                     // test aid: drafts still to compare with the whole product (spec27_check)
    double wall_v, wall_d, gpu_v, gpu_d;
} Spec27;

static Spec27 g27;

int spec_active(const Engine* e) {
    (void)e;
    return g27.on;
}

uint64_t spec_carry(void) { return g27.ready ? g27.Hc : 0; }   // (Hc row 0: h at the last position fed)

static __attribute__((unused)) void spec_reset(Engine* e) {
    (void)e;
    g27.on = g27.ready, g27.drafted = 0, g27.n_d = 0, g27.pbase = 0, g27.pend = 0;
}

void spec_follow(Engine* e, int pos) {
    (void)e;
    g27.on = g27.ready, g27.drafted = 0, g27.n_d = 0, g27.pend = 0;
    g27.pbase = pos > 0 ? (uint32_t)pos : 0;
}

void spec_stats_reset(void) {
    Spec27* s = &g27;
    s->cycles = s->proposed = s->kept = s->tokens = s->shadow1 = s->shadow1_ok = s->shadow2 = s->shadow2_ok = 0;
    s->rested = s->catchups = 0;
    memset(s->pass, 0, sizeof(s->pass));
    s->wall_v = s->wall_d = s->gpu_v = s->gpu_d = 0;
}

void spec_stats(const Engine* e, char* buf, int n) {
    (void)e;
    const Spec27* s = &g27;
    double c = s->cycles ? (double)s->cycles : 1.0;
    snprintf(buf, (size_t)n, "MTP head: %llu passes for %llu tokens (%.2f a pass; of 1 / 2 / 3 rows: %llu / %llu / "
             "%llu), %llu of %llu drafts kept; first draft right %llu of %llu, second (after a first one right) %llu of "
             "%llu; pass %.1f ms (GPU %.1f), draft %.1f ms (GPU %.1f); a1 %.2f, a2 %.2f; head rested %llu passes, "
             "caught up %llu times",
             (unsigned long long)s->cycles, (unsigned long long)s->tokens, s->tokens / c,
             (unsigned long long)s->pass[0], (unsigned long long)s->pass[1], (unsigned long long)s->pass[2],
             (unsigned long long)s->kept, (unsigned long long)s->proposed, (unsigned long long)s->shadow1_ok,
             (unsigned long long)s->shadow1, (unsigned long long)s->shadow2_ok, (unsigned long long)s->shadow2,
             1e3 * s->wall_v / c, 1e3 * s->gpu_v / c, 1e3 * s->wall_d / c, 1e3 * s->gpu_d / c, (double)s->a1,
             (double)s->a2, (unsigned long long)s->rested, (unsigned long long)s->catchups);
}

// (the 9B's switches: the 27B's head is loaded by the engine itself, never lent T3's memory)
int spec_init(Engine* e, const char* dir) {
    (void)e, (void)dir;
    return -1;
}
int spec_load(Engine* e, uint64_t base, uint64_t size, int start) {
    (void)e, (void)base, (void)size, (void)start;
    return -1;
}
void spec_unload(Engine* e) { (void)e; }
int t3_reload(Engine* e) {
    (void)e;
    return 0;
}
int spec_kmax(int k) {   // drafts a pass at most (0: one token a pass, the head still follows); < 0: only read it
    if (k >= 0) g27.kmax = k > S27_KMAX ? S27_KMAX : k;
    return g27.kmax;
}
float spec_theta(float t) {
    (void)t;
    return 0.0f;
}

static double s27_now(const Engine* e) { return (double)sceKernelReadTsc() / e->tsc_freq; }

static float s27_clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

static void s27_ema(float* ms, double seconds, float lo, float hi) {
    if (seconds > 0.0) *ms += 0.25f * (s27_clamp((float)(1000.0 * seconds), lo, hi) - *ms);
}

// The head's memory and weights, once the model is placed (engine_init): its buffers and cache in the engine's block,
// its weights in either (engine_place_head). Without room, or without what it needs, the engine runs without it.
static void spec27_setup(Engine* e) {
    Spec27* s = &g27;
    memset(s, 0, sizeof(*s));
    if (!e->t27 || !e->whole || !e->mtp_recs || !t27_mtp_present(e)) return;
    const char* why = NULL;
    s->k_deltav = kernel_opt(e, "delta_rows_q8_v");
    s->k_convv = kernel_opt(e, "conv_silu_rows_v");
    s->k_convc = kernel_opt(e, "conv_commit_n");
    if (e->dk == 128 && e->dv == 128) s->k_commit_all = kernel_opt(e, "recurrent_commit_q8_all");
    e->error[0] = 0;
    if (e->mtp_recs != M27_N) why = "its records are not the ones this engine reads";
    else if (!s->k_deltav || !s->k_convv || !s->k_convc) why = "kernels.bin has no kernels for it";
    else if (!e->state8 || !e->pf || !e->cpu_embed || e->gdn_n != 11 || !e->rope_free || e->n_groups)
        why = "it needs the int8 state, the batched prompt and the windowed attention kernels";
    if (why) {
        say("MTP head: not used (%s)", why);
        return;
    }
    uint64_t next0 = e->next, blk0 = e->blk2_next;
    uint32_t H = e->hidden, R = e->pf_rows, nl = 0, ld = 0;
    for (uint32_t i = 0; i < e->n_layers; i++)
        if (!(e->full_mask >> i & 1)) {
            uint32_t b = e->layer_base[i];
            nl++, ld = e->t[b + 2].rows + e->t[b + 10].rows;
        }
    s->t0 = e->n_tensors + e->ext_recs;
    s->nl = nl, s->ld = ld, s->rows = R;
    s->ld_l = e->t[e->head_idx].rows;
    s->nd = s->ld_l < 65536 ? s->ld_l : 65536;
    uint64_t kbk = (uint64_t)e->n_kv * 8192 * (e->head_dim * e->kv_kbits / 8 + 4);
    uint64_t kbv = (uint64_t)e->n_kv * 8192 * (e->head_dim * e->kv_vbits / 8 + 4);
    s->split = (kbk + kbv + 255) & ~255ull;
    s->Hc = gpu_alloc(e, (uint64_t)(R + 1) * H * 4);
    s->hx = gpu_alloc(e, (uint64_t)R * H * 4);
    s->O = gpu_alloc(e, (uint64_t)R * H * 4);
    s->E = gpu_alloc(e, (uint64_t)(S27_PEND + S27_ROWS) * H * 4);   // (the embeddings of the pairs the head missed)
    s->pend_max = R > S27_PEND + S27_ROWS ? S27_PEND : R - S27_ROWS;   // (a catch-up is one step: at most R pairs)
    s->L = gpu_alloc(e, (uint64_t)S27_ROWS * s->ld_l * 4);
    s->raw = gpu_alloc(e, (uint64_t)nl * S27_KMAX * e->conv_n * 4);
    s->xs = gpu_alloc(e, (uint64_t)nl * S27_KMAX * ld * 4);
    s->kc = gpu_alloc(e, (uint64_t)(e->max_seq / 8192) * s->split);
    s->vc = s->kc + kbk;
    // (1 MiB stays free in the engine's block for what comes after the model)
    if (!s->Hc || !s->hx || !s->O || !s->E || !s->L || !s->raw || !s->xs || !s->kc || engine_place_head(e) ||
        e->mem_size - e->next < (1u << 20)) {
        say("MTP head: no room for it after the model (%u MiB left in the engine's block, %u in the second)",
            (unsigned)((e->mem_size - next0) >> 20), (unsigned)((e->blk2_size - blk0) >> 20));
        e->next = next0, e->blk2_next = blk0;
        for (uint32_t i = 0; i < e->mtp_recs; i++) e->t[s->t0 + i].gpu = 0;
        e->mtp_use = 0;
        memset(s, 0, sizeof(*s));
        return;
    }
    uint64_t tab_bytes = (uint64_t)nl * 4 * sizeof(uint64_t);
    if (s->k_commit_all && e->mem_size - ((e->next + 255) & ~255ull) >= (1u << 20) + tab_bytes)
        s->tab = gpu_alloc(e, tab_bytes);
    e->mtp_use = 1;   // (engine_read_weights reads its records with the model's)
    s->lo = (next0 + 255) & ~255ull, s->hi = e->next;
    memset((void*)(uintptr_t)s->Hc, 0, (size_t)H * 4);
    s->ready = s->on = 1;
    s->kmax = S27_KMAX;
    s->a1 = 0.6f, s->a2 = 0.5f;
    s->neo = e->neo;
    s->t_pass[0] = s->neo ? 60.0f : S27_T1;
    s->t_pass[1] = s->neo ? 70.0f : S27_T2;
    s->t_pass[2] = s->neo ? 82.0f : S27_T3;
    s->t_draft = s->neo ? 6.2f : S27_D;
    s->t_chain = 3.5f;
    say("MTP head: %u MiB of weights, cache and buffers; drafts from lm_head's first %u rows, up to %d a pass",
        (unsigned)(((e->next - next0) + (e->blk2_next - blk0)) >> 20), s->nd, s->kmax);
    {   // test aid, /data/garlic_mtpcheck.txt = N: the first N drafts' logits against the whole product's
        size_t fs;
        char* sw = (char*)read_file("/data/garlic_mtpcheck.txt", &fs);
        for (size_t i = 0; sw && i < fs && sw[i] >= '0' && sw[i] <= '9' && s->chk < 1000; i++)
            s->chk = s->chk * 10 + (sw[i] - '0');
        free(sw);
        if (s->chk) say("MTP check: on for the first %d drafts (/data/garlic_mtpcheck.txt)", s->chk);
    }
}

// For the dictation on demand (engine_asr27.inc), which takes the head's memory with the block's free tail: whether
// that memory is the last thing in the engine's block (1, and where it begins); the head switched off while its
// memory is lent; and on again once its weights are back, at the model's next run: the carry starts from zero and it
// follows the conversation from the position that run writes (pos), so it never reads what its cache held before.
static int spec27_lendable(const Engine* e, uint64_t* lo) {
    if ((!g27.ready && !g27.lent) || !e->mtp_use || !g27.hi || g27.hi != e->next) return 0;
    *lo = g27.lo;
    return 1;
}

static void spec27_suspend(void) { g27.lent = 1, g27.ready = g27.on = 0; }

static void spec27_resume(Engine* e, int pos) {
    memset((void*)(uintptr_t)g27.Hc, 0, (size_t)e->hidden * 4);
    __asm__ volatile("sfence" ::: "memory");
    g27.lent = 0, g27.ready = 1;
    spec_follow(e, pos);
}

// The head over c pairs: embeddings at Es, the model's normed states at Hs (rows of H floats), the first pair's h at
// conversation position i0; its outputs (normed) to s->O. The engine's batch buffers are its scratch.
// The head's own index of position p is p - pbase, as the 9B's (engine_spec.inc): after spec_follow it starts again
// from where the conversation is and never reads what its cache held before (another conversation's pairs, or what
// the dictation wrote while it had that memory). RoPE attention depends only on the distance between positions, so
// for the head this is the same as a conversation that began at pbase.
static void spec27_head(Engine* e, uint64_t Es, uint64_t Hs, uint32_t c, uint32_t i0) {
    Spec27* s = &g27;
    if (i0 < s->pbase) {   // (never: every caller passes pairs from pbase on)
        s->on = 0;
        return;
    }
    i0 -= s->pbase;
    uint32_t H = e->hidden, t0 = s->t0, ld = e->t[t0 + M27_QKV].rows, nq = e->n_heads * e->head_dim;
    double eps = (double)e->eps;
    dispatch(e, e->k_rmsr, args(e, "pppuf", Es, W(e, t0 + M27_PRE_E), e->pf_xn, H, eps), c, 256);
    mmr(e, t0 + M27_FC_E, e->pf_xn, s->hx, c, 0);
    dispatch(e, e->k_rmsr, args(e, "pppuf", Hs, W(e, t0 + M27_PRE_H), e->pf_xn, H, eps), c, 256);
    mmr(e, t0 + M27_FC_H, e->pf_xn, s->hx, c, 1);
    dispatch(e, e->k_rmsr, args(e, "pppuf", s->hx, W(e, t0 + M27_ATTN_NORM), e->pf_xn, H, eps), c, 256);
    mmr(e, t0 + M27_QKV, e->pf_xn, e->pf_a, c, 0);
    if (!(attn_long_qk_w(e, e->pf_a, ld, W(e, t0 + M27_Q_NORM), W(e, t0 + M27_K_NORM), s->kc, s->vc, s->split, 8192, i0,
                         c) &&
          attn_long(e, e->pf_a, ld, s->kc, s->vc, s->split, i0, c, e->pf_h, nq))) {
        fail(e, "the MTP head's attention could not run (%u rows at %u)", c, i0);
        e->win_bad = 1;
    }
    uint64_t gate = e->pf_a + (uint64_t)(e->n_heads + 2 * e->n_kv) * e->head_dim * 4;
    dispatch(e, e->k_sigr, args(e, "ppuuu", e->pf_h, gate, nq, ld, c), (c * nq + 255) / 256, 256);
    mmr(e, t0 + M27_O, e->pf_h, s->hx, c, 1);
    dispatch(e, e->k_rmsr, args(e, "pppuf", s->hx, W(e, t0 + M27_MLP_NORM), e->pf_xn, H, eps), c, 256);
    mmr(e, t0 + M27_GU, e->pf_xn, e->pf_a, c, 0);
    dispatch(e, e->k_silur, args(e, "ppuu", e->pf_a, e->pf_h, e->inter, c), (c * e->inter + 255) / 256, 256);
    mmr(e, t0 + M27_DOWN, e->pf_h, s->hx, c, 1);
    dispatch(e, e->k_rmsr, args(e, "pppuf", s->hx, W(e, t0 + M27_NORM), s->O, H, eps), c, 256);
}

// The draft the head's output row gives: lm_head's first nd rows of it, drawn as sample() will draw the row that
// checks it (the same seed, the same noise per lm_head row), into e->last[slot].
static void spec27_draw(Engine* e, uint64_t orow, float inv_temp, uint32_t seed, int slot) {
    Spec27* s = &g27;
    double min_gap = inv_temp > 0.0f ? 2.9957 / inv_temp : 0.0;
    t27_tl4r(e, e->head_idx, orow, e->logits, 1, 0, s->ld_l, s->nd);
    dispatch(e, e->k_sample, args(e, "pufuppuf", e->logits, s->nd, (double)inv_temp, seed, e->last + 4 * (uint64_t)slot,
                                  e->history, 0, min_gap),
             1, 256);
}

// Test aid (/data/garlic_mtpcheck.txt): the draft's logits, lm_head's first nd rows of the head's output row orow,
// against the same rows of the whole product. The same kernel reads the same codes and scales for both, so every
// value must have the same bits. The line also tells lm_head's format (model.idx's fmt).
static int spec27_check(Engine* e, uint64_t orow) {
    Spec27* s = &g27;
    begin(e);
    t27_tl4r(e, e->head_idx, orow, e->logits, 1, 0, s->ld_l, s->nd);
    t27_tl4(e, e->head_idx, orow, s->L, 1, 0, s->ld_l);
    if (submit_go(e) || submit_wait(e)) return -1;
    const volatile uint32_t* a = (const volatile uint32_t*)(uintptr_t)e->logits;
    const volatile uint32_t* b = (const volatile uint32_t*)(uintptr_t)s->L;
    uint32_t differ = 0, nan = 0, ia = 0, ib = 0;
    float worst = 0.0f, top = 0.0f, xa = 0.0f, yb = 0.0f;
    for (uint32_t i = 0; i < s->nd; i++) {
        uint32_t ua = a[i], ub = b[i];
        float x, y;
        memcpy(&x, &ua, 4), memcpy(&y, &ub, 4);
        differ += ua != ub, nan += x != x || y != y;
        float d = x > y ? x - y : y - x, m = y < 0.0f ? -y : y;
        if (d > worst) worst = d;
        if (m > top) top = m;
        if (!i || x > xa) xa = x, ia = i;
        if (!i || y > yb) yb = y, ib = i;
    }
    say("MTP check: lm_head fmt %u, %u rows; the draft's %u logits against the whole product's: %u differ (%u not "
        "numbers), largest difference %g, largest logit %g, best row %u (%g) / %u (%g)",
        e->t[e->head_idx].fmt, s->ld_l, s->nd, differ, nan, (double)worst, (double)top, ia, (double)xa, ib, (double)yb);
    return 0;
}

// The prompt's batch of n tokens at pos0 (after prefill): the pairs it completes, (h at p - 1, x_p) for its tokens,
// through the head; then the carry (h at its last position). Pairs before pbase are not the head's.
// First the pairs the head missed while it rested, when the batch follows them (a reply stopped while it rested, or
// cut by its cap: the batch's first token is what comes after them, its pair is the batch's first, from the carry).
static __attribute__((unused)) void spec_prefill(Engine* e, uint64_t stage, uint32_t n, uint32_t pos0) {
    Spec27* s = &g27;
    uint32_t H = e->hidden;
    uint64_t rowb = (uint64_t)H * 4;
    if (s->pend > 1 && pos0 == s->pq + s->pend) spec27_head(e, s->E, s->Hc + rowb, s->pend - 1, s->pq);
    s->pend = 0;
    if (n > s->rows) n = s->rows;   // (never: a batch is at most pf_rows)
    dispatch(e, e->k_rmsr, args(e, "pppuf", e->pf_x, W(e, 1), s->Hc + rowb, H, (double)e->eps), n, 256);
    uint32_t first = pos0 == 0 ? 1 : 0;   // (pair r: h of Hc row r, the embedding of stage row r; head index pos0 + r - 1)
    if (pos0 + first < s->pbase + 1) first = s->pbase + 1 - pos0;
    if (first < n) spec27_head(e, stage + first * rowb, s->Hc + first * rowb, n - first, pos0 + first - 1);
    dispatch(e, e->k_copy, args(e, "ppu", s->Hc + n * rowb, s->Hc, H), H / 256, 256);
    s->drafted = 0, s->n_d = 0;
}

static int s27_fuse(const Engine* e, uint32_t idx) {
    return e->t[idx].fmt >= 16 && e->t[idx].fmt <= 20 && !(e->tf32 && e->tf32[idx]);
}

static void s27_normproj(Engine* e, uint32_t idx, uint64_t nw, uint32_t n) {
    int nf = s27_fuse(e, idx) ? pf_norm_fuse(e, idx) : 0;
    if (!nf)
        dispatch(e, e->k_rmsr, args(e, "pppuf", e->pf_x, nw, e->pf_xn, e->hidden, (double)e->eps), n, 256);
    pfproj(e, idx, e->pf_a, n, 0, nf, nw);
}

// The pass: the token and K drafts (their embeddings in e->staging rows 0..K) as n = K + 1 rows at pos. prefill()'s
// arithmetic, but: the Gated DeltaNet stores its state after row 0 only (the drafts' rows keep their inputs in raw /
// xs for the commit), and every row gets its final norm (Hc rows 1..n), its logits (L) and its draw (e->last[row],
// seed + row).
// While the head rests (m pairs it has not had, n = 1): the final norm goes to Hc row 1 + m, the token's embedding
// (the x of the last pair missed) to E row m - 1, and the carry (Hc row 0) follows, so that whatever comes next
// (a prompt, a copy of the state) finds h at the last position there.
static void spec27_rows(Engine* e, uint32_t n, uint32_t pos0, float inv_temp, uint32_t seed, uint32_t m) {
    Spec27* s = &g27;
    uint32_t H = e->hidden, K = n - 1, li = 0;
    double eps = (double)e->eps;
    dispatch(e, e->k_copy, args(e, "ppu", e->staging, e->pf_x, n * H), n * H / 256, 256);
    if (m) dispatch(e, e->k_copy, args(e, "ppu", e->staging, s->E + (uint64_t)(m - 1) * H * 4, H), H / 256, 256);
    for (uint32_t i = 0; i < e->n_layers; i++) {
        uint32_t b = e->layer_base[i];
        int full = e->full_mask >> i & 1;
        uint32_t mlp = b + (full ? 6 : 8);
        uint64_t kc = e->kc[i], vc = e->vc[i];
        if (!full) {
            dispatch(e, e->k_rmsr, args(e, "pppuf", e->pf_x, W(e, b), e->pf_xn, H, eps), n, 256);
            uint32_t ld = s->ld, cn = (uint32_t)e->conv_n, vd = e->n_vh * e->dv;
            uint64_t x1 = e->pf_a + (uint64_t)ld * 4, raw = s->raw + (uint64_t)li * S27_KMAX * cn * 4;
            uint64_t xs = s->xs + (uint64_t)li * S27_KMAX * ld * 4;
            t27_mm(e, b + 2, e->pf_xn, e->pf_a, n, 0, ld);
            t27_small(e, b + 10, e->pf_xn, H, e->pf_a + (uint64_t)e->t[b + 2].rows * 4, ld, n);
            dispatch(e, e->k_convr, args(e, "pppuuu", e->pf_a, W(e, b + 3), kc, cn, ld, 1u), (cn + 255) / 256, 256);
            if (K) {
                dispatch(e, s->k_convv, args(e, "pppuuup", x1, W(e, b + 3), kc, cn, ld, K, raw), (cn + 255) / 256, 256);
                dispatch(e, e->k_copy, args(e, "ppu", x1, xs, K * ld), (K * ld + 255) / 256, 256);
            }
            if (e->k_delta_decode_q8) {
                dispatch(e, e->k_delta_decode_q8,
                         args(e, "pppppuuuu", e->pf_a, W(e, b + 4), W(e, b + 5), vc, e->pf_h, e->n_kh, e->n_vh, ld, n),
                         4 * e->n_vh, 128);
                dispatch(e, e->k_deltar_norm,
                         args(e, "pppuufu", e->pf_a, W(e, b + 6), e->pf_h, e->n_kh, e->n_vh, eps, ld),
                         n * e->n_vh, 128);
            } else {
                dispatch(e, e->k_deltar_q8,
                         args(e, "ppppppuufuu", e->pf_a, W(e, b + 4), W(e, b + 5), vc, W(e, b + 6), e->pf_h,
                              e->n_kh, e->n_vh, eps, ld, 1u),
                         e->n_vh, 256);
                if (K)
                    dispatch(e, s->k_deltav,
                             args(e, "ppppppuufuuu", x1, W(e, b + 4), W(e, b + 5), vc, W(e, b + 6),
                                  e->pf_h + (uint64_t)vd * 4, e->n_kh, e->n_vh, eps, ld, K, 0u),
                             e->n_vh, 256);
            }
            mmr(e, b + 7, e->pf_h, e->pf_x, n, 1);
            li++;
        } else {
            uint32_t ld = e->t[b + 4].rows, nq = e->n_heads * e->head_dim;
            s27_normproj(e, b + 4, W(e, b), n);
            t27_attn(e, i, e->pf_a, ld, W(e, b + 2), W(e, b + 3), kc, vc, pos0, n, ld, e->pf_h, nq);
            uint64_t gate = e->pf_a + (uint64_t)(e->n_heads + 2 * e->n_kv) * e->head_dim * 4;
            dispatch(e, e->k_sigr, args(e, "ppuuu", e->pf_h, gate, nq, ld, n), (n * nq + 255) / 256, 256);
            mmr(e, b + 5, e->pf_h, e->pf_x, n, 1);
        }
        s27_normproj(e, mlp, W(e, b + 1), n);
        if (s27_fuse(e, mlp + 1) && e->t[mlp + 1].cols == e->inter && e->t[mlp].rows == 2 * e->inter) {
            t27_tl4r_f(e, mlp + 1, e->pf_a, e->pf_x, n, 1, e->t[mlp + 1].rows, 0, 2, (uint64_t)0, 0.0,
                       e->t[mlp].rows);
        } else {
            dispatch(e, e->k_silur, args(e, "ppuu", e->pf_a, e->pf_h, e->inter, n), (n * e->inter + 255) / 256, 256);
            mmr(e, mlp + 1, e->pf_h, e->pf_x, n, 1);
        }
    }
    uint64_t h1 = s->Hc + (uint64_t)(1 + m) * H * 4;
    double min_gap = inv_temp > 0.0f ? 2.9957 / inv_temp : 0.0;
    dispatch(e, e->k_rmsr, args(e, "pppuf", e->pf_x, W(e, 1), h1, H, eps), n, 256);
    if (n == 1) dispatch(e, e->k_copy, args(e, "ppu", h1, s->Hc, H), H / 256, 256);   // (D writes it too, if it runs)
    t27_tl4(e, e->head_idx, h1, s->L, n, 0, s->ld_l);
    for (uint32_t r = 0; r < n; r++)
        dispatch(e, e->k_sample, args(e, "pufuppuf", s->L + (uint64_t)r * s->ld_l * 4, e->head_res, (double)inv_temp,
                                      seed + r, e->last + 4 * (uint64_t)r, e->history, 0, min_gap),
                 1, 256);
}

// The commit of the first j drafts of the last pass: the conv's state and the delta rule's over their rows
static void spec27_commit(Engine* e, uint32_t j) {
    Spec27* s = &g27;
    uint32_t cn = (uint32_t)e->conv_n, vd = e->n_vh * e->dv, li = 0;
    uint32_t gpl = (cn + 255) / 256;
    if (s->tab) {
        uint64_t* tab = (uint64_t*)(uintptr_t)s->tab;
        for (uint32_t i = 0; i < e->n_layers; i++) {
            if (e->full_mask >> i & 1) continue;
            uint32_t b = e->layer_base[i];
            tab[4 * li] = e->kc[i], tab[4 * li + 1] = e->vc[i];
            tab[4 * li + 2] = W(e, b + 4), tab[4 * li + 3] = W(e, b + 5);
            li++;
        }
        dispatch(e, s->k_commit_all,
                 args(e, "pppuuuuuu", s->tab, s->raw, s->xs, cn, e->n_kh, e->n_vh, s->ld, (uint32_t)S27_KMAX, j),
                 li * 4 * e->n_vh, 128);
        return;
    }
    for (uint32_t i = 0; i < e->n_layers; i++) {
        if (e->full_mask >> i & 1) continue;
        uint32_t b = e->layer_base[i];
        uint64_t raw = s->raw + (uint64_t)li * S27_KMAX * cn * 4, xs = s->xs + (uint64_t)li * S27_KMAX * s->ld * 4;
        dispatch(e, s->k_convc, args(e, "ppuu", e->kc[i], raw, cn, j), gpl, 256);
        dispatch(e, s->k_deltav,
                 args(e, "ppppppuufuuu", xs, W(e, b + 4), W(e, b + 5), e->vc[i], W(e, b + 6), e->pf_h + (uint64_t)vd * 4,
                      e->n_kh, e->n_vh, (double)e->eps, s->ld, j, 1u),
                 e->n_vh, 256);
        li++;
    }
}

static int s27_stop_token(const Engine* e, uint32_t tok) {   // (never drafted: the app treats them apart)
    return tok == e->im_end || tok == e->im_start || tok == e->eos || tok == e->eos2 || tok == 248068u || tok == 248069u;
}

// D: the commit of `commit` drafts, the head over the c pairs (h rows from Hc row h0, the embeddings: the first
// `have` already in E, the others those of toks), the carry, and up to `want` drafts of what follows. seed: the next
// pass's; its row 0 draws the token the first draft stands for (seed), its row 1 the second's (seed + 1). Leaves them
// in s->d.
static int spec27_draft(Engine* e, const uint32_t* toks, uint32_t c, uint32_t h0, uint32_t i0, uint32_t commit,
                        float inv_temp, uint32_t seed, int want, uint32_t have) {
    Spec27* s = &g27;
    uint32_t H = e->hidden;
    uint64_t rowb = (uint64_t)H * 4;
    double t0 = s27_now(e);
    for (uint32_t r = have; r < c; r++)
        if (fetch_row(e, toks[r - have], (float*)(uintptr_t)(s->E + r * rowb))) return -1;
    begin(e);
    if (commit) spec27_commit(e, commit);
    spec27_head(e, s->E, s->Hc + h0 * rowb, c, i0);
    if (h0) dispatch(e, e->k_copy, args(e, "ppu", s->Hc + (h0 + c - 1) * rowb, s->Hc, H), H / 256, 256);
    if (want > 0) spec27_draw(e, s->O + (c - 1) * rowb, inv_temp, seed, S27_SLOT_D);
    if (submit_go(e) || submit_wait(e)) return -1;
    s->gpu_d += e->last_gpu_seconds;
    if (want > 0 && s->chk > 0) {   // (test aid: its time is not the draft's)
        double tc = s27_now(e);
        s->chk--;
        if (spec27_check(e, s->O + (c - 1) * rowb)) return -1;
        t0 += s27_now(e) - tc;
    }
    s->n_d = 0;
    volatile uint32_t* last = (volatile uint32_t*)(uintptr_t)e->last;
    if (want > 0) {
        uint32_t d = last[S27_SLOT_D];
        if (d < s->nd && !s27_stop_token(e, engine_token_of(e, d))) s->d[s->n_d++] = d;
    }
    double t_chain = s->neo ? s27_now(e) : 0.0;
    int chained = want > 1 && s->n_d == 1;
    if (chained) {   // the chained step: (the head's output, the first draft's embedding)
        if (fetch_row(e, engine_token_of(e, s->d[0]), (float*)(uintptr_t)s->E)) return -1;
        begin(e);
        dispatch(e, e->k_copy, args(e, "ppu", s->O + (c - 1) * rowb, s->Hc + rowb, H), H / 256, 256);
        spec27_head(e, s->E, s->Hc + rowb, 1, i0 + c);
        spec27_draw(e, s->O, inv_temp, seed + 1, S27_SLOT_D + 1);
        if (submit_go(e) || submit_wait(e)) return -1;
        s->gpu_d += e->last_gpu_seconds;
        uint32_t d = last[S27_SLOT_D + 1];
        if (d < s->nd && !s27_stop_token(e, engine_token_of(e, d))) s->d[s->n_d++] = d;
    }
    s->drafted = 1;
    double end = s27_now(e);
    s->wall_d += end - t0;
    if (s->neo) {
        // Commits and catch-ups aren't part of the price of one draft.
        if (c == 1 && !commit && want > 0) s27_ema(&s->t_draft, t_chain - t0, 1.0f, 100.0f);
        if (chained) s27_ema(&s->t_chain, end - t_chain, 1.0f, 100.0f);
    }
    return 0;
}

// How many drafts the next pass should check, and how many to make, from what was kept so far and what a cycle costs
// on a base PS4 (2/12, the whole model at 32K, wall clock): a pass of 1, 2 and 3 rows 78, 104 and 140 ms (the third
// row costs more than the second), the head's step with a draft 10.
//  - One draft checked: 1 + a1 tokens for T2 + D against 1 for T1 + D (the head's step runs either way), so it pays
//    from a1 = (T2 - T1) / (T1 + D) = 0.30.
//  - A second one: 1 + a1 + a1 * a2 for T3 + D against 1 + a1 for T2 + D, so from a1 * a2 = (T3 - T2) / (T2 + D)
//    * (1 + a1): with a1 0.9, a2 from 0.67; with a1 0.6, from 0.84. Code and reasoning are around there; chat is not.
//  - No head at all (s27_rest): 1 token for T1 against 1 + a1 for T2 + D, with ~2 ms a cycle outside both: below
//    a1 = (T2 + D + 2) / (T1 + 2) - 1 = 0.45 one row a pass without the head's step is faster than any draft.
#define S27_ONE ((S27_T2 - S27_T1) / (S27_T1 + S27_D))
#define S27_TWO ((S27_T3 - S27_T2) / (S27_T2 + S27_D))
#define S27_REST_IN 0.36f    // the head rests below this a1 (under 0.45: a1 is a running mean and wanders, and from
#define S27_REST_OUT 0.44f   // 0.45 a chat that keeps 0.55 rested too often) until a draft brings it back to this
static float s27_one(const Spec27* s) {
    if (!s->neo) return S27_ONE;
    return s27_clamp((s->t_pass[1] - s->t_pass[0]) / (s->t_pass[0] + s->t_draft), 0.01f, 0.95f);
}

static float s27_two(const Spec27* s) {
    if (!s->neo) return S27_TWO;
    // The second draft needs its own head submission.
    return s27_clamp((s->t_pass[2] - s->t_pass[1] + s->t_chain) / (s->t_pass[1] + s->t_draft), 0.01f, 0.95f);
}

static int s27_two_pay(const Spec27* s, float two) { return s->a1 * s->a2 >= two * (1.0f + s->a1); }
static int s27_check(const Spec27* s, int n_d) {
    int k = s->a1 >= s27_one(s) ? 1 : 0;
    if (k && n_d > 1 && s27_two_pay(s, s27_two(s))) k = 2;
    return k < n_d ? k : n_d;
}
// Drafts to make: two when the second would be checked; else one, and one cycle in four two all the same while a1
// alone could make a second pay (a1 >= TWO / (1 - TWO), 0.46), so that a2 follows the text (a2 moves only on
// second drafts made and checked after a first one right). The second draft costs ~3.5 ms of the head's step.
static int s27_want(Spec27* s) {
    if (s->kmax < 1) return 0;
    float two = s27_two(s);
    if (s->kmax > 1 && (s27_two_pay(s, two) || (s->a1 >= two / (1.0f - two) && !(++s->tick & 3)))) return 2;
    return 1;
}
// Whether the head rests after this pass. While it rests it gets its pairs (and makes a draft) every pend_max tokens,
// a draft's fate moving a1 by 1/4 instead of 1/16, so that two right in a row end the rest. (Simulated on the costs
// above and hits shaped as the console's of 2/12, in runs of easy and hard stretches: within 0.3 % of the rule of
// 2/12 on chat, code and reasoning, and 2 to 10 % more tokens a second where the first draft is right 0.40 or 0.25
// of the time, where drafts made every token were slower than none.)
static int s27_rest(Spec27* s) {
    if (s->kmax < 1) return s->rest = 0;   // (kmax 0: the head follows every token, never drafting)
    float in = S27_REST_IN, out = S27_REST_OUT;
    if (s->neo) {
        out = s27_clamp((s->t_pass[1] + s->t_draft + 2.0f) / (s->t_pass[0] + 2.0f) - 1.0f, 0.12f, 0.44f);
        in = out - 0.08f;
    }
    if (s->rest ? s->a1 >= out : s->a1 < in) s->rest = !s->rest;
    return s->rest;
}

// tok goes in at pos; up to max_new - 1 drafts are kept in out[0..*n_out) and *next is the token after them. The
// caller's seed goes on by 1 + *n_out: every token is drawn with the seed it would have one at a time.
int engine_spec_step(Engine* e, uint32_t tok, int pos, float temperature, uint32_t seed, int max_new, uint32_t* out,
                     int* n_out, uint32_t* next) {
    Spec27* s = &g27;
    *n_out = 0;
    if (e->a27_state && asr27_gate(e)) return -1;
    if (!s->on || pos <= (int)s->pbase || pos < 1) return engine_run(e, &tok, 1, pos, temperature, seed, next);
    float inv_temp = temperature > 0.0f ? 1.0f / temperature : 0.0f;
    uint32_t H = e->hidden;
    if (s->pend && pos != (int)(s->pq + s->pend)) s->pend = 0, s->drafted = 0;   // (never: the caller moved on its own)
    if (!s->drafted) {   // (after a prompt: the pair (h at pos - 1, tok), then the draft of what follows tok; a draft
                         // even while the head rests: a new reply may be of another kind)
        if (spec27_draft(e, &tok, 1, 0, (uint32_t)pos - 1, 0, inv_temp, seed, s27_want(s), 0)) return -1;
    }
    uint32_t m = s->pend;   // (pairs the head missed; then no drafts: K is 0)
    int K = s27_check(s, s->n_d), room = (int)e->ctx_limit - 1 - pos;
    if (K > max_new - 1) K = max_new - 1;
    if (K > room - 1) K = room - 1;
    if (K < 0) K = 0;
    if (pos + K + 1 > (int)e->max_seq || pos + K + 1 > (int)e->ctx_limit) {
        fail(e, "context full (%d tokens)", pos + K + 1);
        return -1;
    }
    double t0 = s27_now(e);
    engine_kv_touch(e, pos, K + 1);
    if (fetch_row(e, tok, (float*)(uintptr_t)e->staging)) return -1;
    for (int i = 0; i < K; i++)
        if (fetch_row(e, engine_token_of(e, s->d[i]), (float*)(uintptr_t)(e->staging + (uint64_t)(i + 1) * H * 4)))
            return -1;
    begin(e);
    spec27_rows(e, (uint32_t)K + 1, (uint32_t)pos, inv_temp, seed, m);
    if (submit_go(e) || submit_wait(e)) return -1;
    s->gpu_v += e->last_gpu_seconds;
    double elapsed = s27_now(e) - t0;
    s->wall_v += elapsed;
    if (s->neo) s27_ema(&s->t_pass[K], elapsed, 5.0f, 500.0f);
    volatile uint32_t* last = (volatile uint32_t*)(uintptr_t)e->last;
    uint32_t r[S27_ROWS];
    for (int i = 0; i <= K; i++) r[i] = last[i];
    int j = 0;
    while (j < K && r[j] == s->d[j]) j++;
    // what the drafts would have got (also those not checked: the row after them was drawn all the same)
    if (s->n_d > 0) {
        int ok1 = r[0] == s->d[0];
        s->a1 += ((ok1 ? 1.0f : 0.0f) - s->a1) * (s->rest ? 0.25f : 1.0f / 16);   // (resting: a draft in pend_max)
        s->shadow1++, s->shadow1_ok += (uint64_t)ok1;
        if (ok1 && s->n_d > 1 && K >= 1) {
            int ok2 = r[1] == s->d[1];
            s->a2 += ((ok2 ? 1.0f : 0.0f) - s->a2) * (1.0f / 16);
            s->shadow2++, s->shadow2_ok += (uint64_t)ok2;
        }
    }
    s->cycles++, s->proposed += (uint64_t)K, s->kept += (uint64_t)j, s->tokens += (uint64_t)j + 1, s->pass[K]++;
    uint32_t toks[S27_ROWS];
    for (int i = 0; i < j; i++) out[i] = toks[i] = engine_token_of(e, s->d[i]);
    *n_out = j;
    e->last_row = r[j];
    *next = toks[j] = engine_token_of(e, r[j]);
    // The head rests: its pair of pos waits (its h in Hc row 1 + m, the carry too; its x is the next pass's token)
    if (s27_rest(s) && j == 0 && m + 1 < s->pend_max) {
        if (!m) s->pq = (uint32_t)pos;
        s->pend = m + 1, s->n_d = 0, s->rested++;
        return 0;
    }
    // D: the drafts kept committed, the pairs of pos - m..pos + j (the m missed, with their embeddings in E; the
    // last with the token just drawn), the next drafts
    int want = s27_stop_token(e, *next) ? 0 : s27_want(s);
    s->catchups += m > 0, s->pend = 0;
    return spec27_draft(e, toks, m + (uint32_t)j + 1, 1, (uint32_t)pos - m, (uint32_t)j, inv_temp,
                        seed + 1 + (uint32_t)j, want, m);
}
