// Host test of the 27B's cycle of several tokens a pass (chat/engine_spec27.inc, included as engine.c includes it),
// with a scripted GPU: a "text" (the row sample() draws for each position with its seed), drafts that are right or
// wrong by a pattern, and a model that answers rubbish in the rows after a wrong draft. Checks, over replies made
// with every pattern of drafts:
//  - the tokens are the text's, one by one: the same reply as one token a pass;
//  - every row is drawn with the seed it would have alone, and every draft with the seed of the row that checks it;
//  - the Gated DeltaNet's commit runs for exactly the drafts kept (2 dispatches a layer, their count), never without;
//    with the fused kernel present, one dispatch updates all layers for the same accepted prefix;
//  - the head gets the pair of every position once it is certain, in order, and the carry follows;
//  - the drafts checked follow what was kept (none when they keep failing, two when both keep being right), special
//    tokens are never drafted, and max_new and the context's end are respected;
//  - the policy (s27_check, s27_want, s27_rest) at the thresholds its costs give;
//  - while the head rests: passes of one row and no head step; each pass's h in the row after the pairs missed, its
//    token's embedding kept in E, the carry following; every pend_max tokens one catch-up over all the pairs missed,
//    none read again from the disk; the rest ends when the drafts come right again; a prompt after a reply stopped
//    while it rested (spec_prefill) gives the head the pairs it missed first, so none is ever skipped;
//  - the test aid that compares a draft's logits with the whole product's (/data/garlic_mtpcheck.txt) runs for the
//    number of drafts asked, each a submission of its own (the part's product, then the whole one), the reply the same.
// Build and run: zig cc -std=gnu99 -Wall -Wextra -g -O1 -I chat tests/spec27_test.c -o build/spec27_test.exe && build/spec27_test.exe
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "engine.h"

static int fails, checks;
#define CHECK(c)                                                                \
    do {                                                                        \
        checks++;                                                               \
        if (!(c)) fails++, printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
    } while (0)

// ---- what engine.c gives the included file --------------------------------------------------------------------
void say(const char* fmt, ...) { (void)fmt; }
static void fail(Engine* e, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(e->error, sizeof(e->error), fmt, ap);
    va_end(ap);
}
static GpuKernel kpool[64];
static int nkpool, fast_blob;
static const GpuKernel* kernel_opt(Engine* e, const char* name) {
    (void)e;
    if (!fast_blob && !strcmp(name, "recurrent_commit_q8_all")) return NULL;
    for (int i = 0; i < nkpool; i++)
        if (!strcmp(kpool[i].name, name)) return &kpool[i];
    snprintf(kpool[nkpool].name, sizeof(kpool[nkpool].name), "%s", name);
    return &kpool[nkpool++];
}
typedef struct {
    char k[32], spec[24];
    uint64_t v[16];
    uint32_t groups, threads;
} Disp;
static Disp dlog[4096], cur;
static int ndisp;
static void dispatch(Engine* e, const GpuKernel* k, uint64_t a, uint32_t g, uint32_t t) {
    (void)e, (void)a;
    if (ndisp == 4096) return;
    dlog[ndisp] = cur;
    snprintf(dlog[ndisp].k, sizeof(dlog[ndisp].k), "%s", k ? k->name : "(none)");
    dlog[ndisp].groups = g;
    dlog[ndisp++].threads = t;
}
static uint64_t test_args(const char* spec, ...) {
    va_list ap;
    va_start(ap, spec);
    snprintf(cur.spec, sizeof(cur.spec), "%s", spec);
    for (int i = 0; spec[i] && i < 16; i++)
        cur.v[i] = spec[i] == 'p' ? va_arg(ap, uint64_t) : spec[i] == 'u' ? (uint64_t)va_arg(ap, unsigned)
                                                                          : (uint64_t)(va_arg(ap, double) * 1000);
    va_end(ap);
    return 0;
}
#define args(e, spec, ...) ((void)(e), test_args(spec, __VA_ARGS__))
static uint64_t W(Engine* e, uint32_t idx) { return e->t[idx].gpu; }
static uint64_t ticks, submit_ms;
static uint64_t sceKernelReadTsc(void) { return ticks; }
static const char* chk_file;   // what /data/garlic_mtpcheck.txt holds (NULL: no such file)
static uint8_t* read_file(const char* path, size_t* size) {
    if (!chk_file || !strstr(path, "garlic_mtpcheck")) return NULL;
    *size = strlen(chk_file);
    uint8_t* d = malloc(*size + 1);
    memcpy(d, chk_file, *size + 1);
    return d;
}
static uint8_t arena[8 << 20];
static uint64_t gpu_alloc(Engine* e, uint64_t size) {
    uint64_t off = (e->next + 255) & ~255ull;
    if (off + size > sizeof(arena)) return 0;
    e->next = off + size;
    return (uint64_t)(uintptr_t)(arena + off);
}
static void logk(Engine* e, const char* name, uint32_t a, uint32_t b) {
    test_args("uu", a, b);
    dispatch(e, kernel_opt(e, name), 0, 1, 1);
}
static void mmr(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc) {
    test_args("uuppu", idx, n, X, Y, acc);
    dispatch(e, kernel_opt(e, "mm"), 0, 1, 1);
}
static int pf_norm_fuse(Engine* e, uint32_t idx) {
    return e->t[idx].fmt >= 16 && e->t[idx].fmt <= 20 && e->t[idx].cols == e->hidden ? 2 : 0;
}
static void t27_tl4r_f(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc,
                       uint32_t ldy, uint32_t rows, uint32_t mode, uint64_t nw, double eps, uint32_t stride) {
    test_args("uppuuuuupfu", idx, X, Y, n, acc, ldy, rows, mode, nw, eps, stride);
    dispatch(e, kernel_opt(e, "fused"), 0, 1, 1);
}
static void pfproj(Engine* e, uint32_t idx, uint64_t Y, uint32_t n, uint32_t acc, int nf, uint64_t nw) {
    if (nf == 2)
        t27_tl4r_f(e, idx, e->pf_x, Y, n, acc, e->t[idx].rows, 0, 1, nw, e->eps, e->hidden);
    else
        mmr(e, idx, e->pf_xn, Y, n, acc);
}
static void t27_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy) {
    (void)ldy;
    mmr(e, idx, X, Y, n, acc);
}
static void t27_small(Engine* e, uint32_t idx, uint64_t X, uint32_t ldx, uint64_t Y, uint32_t ldy, uint32_t n) {
    (void)ldx, (void)Y, (void)ldy;
    test_args("uup", idx, n, X);
    dispatch(e, kernel_opt(e, "small"), 0, 1, 1);
}
static void t27_tl4r(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy,
                     uint32_t rows) {
    (void)X, (void)Y, (void)acc, (void)ldy;
    test_args("uuu", idx, n, rows);
    dispatch(e, kernel_opt(e, "head_mm"), 0, 1, 1);
}
static void t27_tl4(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy) {
    t27_tl4r(e, idx, X, Y, n, acc, ldy, 0);
}
static int t27_attn(Engine* e, uint32_t layer, uint64_t qkv, uint32_t ldw, uint64_t qn, uint64_t kn, uint64_t kc,
                    uint64_t vc, uint32_t pos, uint32_t n, uint32_t ldq, uint64_t out, uint32_t ldo) {
    (void)qkv, (void)ldw, (void)qn, (void)kn, (void)kc, (void)vc, (void)ldq, (void)out, (void)ldo;
    test_args("uuu", layer, pos, n);
    dispatch(e, kernel_opt(e, "attn"), 0, 1, 1);
    return 1;
}
static int attn_long_qk_w(Engine* e, uint64_t qkv, uint32_t ld, uint64_t qn, uint64_t kn, uint64_t kc, uint64_t vc,
                          uint64_t split, uint32_t seq, uint32_t pos, uint32_t n) {
    (void)qkv, (void)ld, (void)qn, (void)kn, (void)vc, (void)split, (void)seq;
    test_args("puu", kc, pos, n);
    dispatch(e, kernel_opt(e, "head_qk"), 0, 1, 1);
    return 1;
}
static int attn_long(Engine* e, uint64_t q, uint32_t ldq, uint64_t kc, uint64_t vc, uint64_t split, uint32_t pos,
                     uint32_t n, uint64_t out, uint32_t ldo) {
    (void)q, (void)ldq, (void)kc, (void)vc, (void)split, (void)out, (void)ldo;
    logk(e, "head_attn", pos, n);
    return 1;
}
static int t27_mtp_present(const Engine* e) { return e->mtp_recs != 0; }
static int place_ok = 1;
static int engine_place_head(Engine* e) {
    for (uint32_t k = 0; place_ok && k < e->mtp_recs; k++) e->t[e->n_tensors + e->ext_recs + k].gpu = 0x1000 + k;
    return place_ok ? 0 : -1;
}
void engine_kv_touch(Engine* e, int pos, int n) { (void)e, (void)pos, (void)n; }
uint32_t engine_token_of(const Engine* e, uint32_t row) {
    (void)e;
    return row + 1000;   // (lm_head's rows are not token ids)
}
static uint32_t fetched[64];
static int nfetched;
static int fetch_row(Engine* e, uint32_t tok, float* dst) {
    (void)e, (void)dst;
    if (nfetched < 64) fetched[nfetched++] = tok;
    return 0;
}
static int submissions;
static void begin(Engine* e) {
    (void)e;
    ndisp = 0;
}
static int submit_go(Engine* e) {
    (void)e;
    return 0;
}
static void gpu_runs(Engine* e);
static int submit_error;
static int submit_wait(Engine* e) {
    ticks += submit_ms;
    if (submit_error) return -1;
    gpu_runs(e);
    submissions++;
    return 0;
}
static int plain_runs;
int engine_run(Engine* e, const uint32_t* tokens, int n, int pos0, float temperature, uint32_t seed, uint32_t* next) {
    (void)e, (void)tokens, (void)n, (void)pos0, (void)temperature, (void)seed;
    plain_runs++;
    *next = 0;
    return 0;
}
static int asr27_gate(Engine* e) {   // (the dictation on demand, engine.c: no memory is lent here)
    (void)e;
    return 0;
}

#include "engine_spec27.inc"

// ---- the scripted GPU -----------------------------------------------------------------------------------------
#define SEED0 5000u
#define STOP_ROW 77u                 // (token 1077: the test's <|im_end|>)
static uint32_t pattern;            // which drafts are right (bit q % 32 of position q)
static int easy_from;               // from this position on every draft is right; 0: the pattern throughout
static int stop_at;                 // the text ends (STOP_ROW) at this position; 0: never
static uint32_t truth(uint32_t q) {   // the row sample() draws for position q (with seed SEED0 + q - 1)
    if (stop_at && (int)q == stop_at) return STOP_ROW;
    uint32_t r = (q * 2654435761u >> 12) % 60000u;
    return r == STOP_ROW ? 78 : r;
}
static uint32_t draft_of(uint32_t q) {   // what the head drafts for position q
    return (easy_from && (int)q >= easy_from) || (pattern >> (q % 32) & 1) ? truth(q) : (truth(q) + 1) % 60000u;
}
static uint32_t pass_pos;                     // the pass being run: its first position
static int seed_errors, commit_errors, head_next, head_errors, draft_stops;
static int check_runs, check_errors;          // the test aid's submissions
static int commits_due;                       // drafts kept by the last pass, to be committed by the next submission
static unsigned fast_counts;
static int rest_errors, max_rows_resting;     // passes while the head rests: where h, the embedding and the carry go
static uint32_t reply_follow;                 // the position the head follows from in a reply (spec_follow)
static int head_raw_min = -1;                 // the smallest of the head's own indices since it was last reset

static void gpu_runs(Engine* e) {
    volatile uint32_t* last = (volatile uint32_t*)(uintptr_t)e->last;
    int convc = 0, deltac = 0, is_pass = 0, rows = 0;
    uint32_t count = 0, head_end = 0;   // head_end: the head's last index of this submission, + 1
    int chained = 0;                    // the second draft's submission: its pair is a guess, written over later
    for (int d = 0; d < ndisp; d++)
        chained |= !strcmp(dlog[d].k, "sample") && (dlog[d].v[4] - e->last) / 4 == S27_SLOT_D + 1;
    if (ndisp == 2 && !strcmp(dlog[0].k, "head_mm") && !strcmp(dlog[1].k, "head_mm")) {   // the test aid: lm_head's
        check_runs++;                                                                     // first rows, then all
        check_errors += dlog[0].v[0] != e->head_idx || dlog[0].v[1] != 1 || dlog[0].v[2] != g27.nd ||
                        dlog[1].v[0] != e->head_idx || dlog[1].v[1] != 1 || dlog[1].v[2] != 0;
        return;
    }
    for (int d = 0; d < ndisp; d++) {
        const Disp* x = &dlog[d];
        if (!strcmp(x->k, "attn")) is_pass = 1;
        if (!strcmp(x->k, "conv_commit_n")) convc++, count = (uint32_t)x->v[3];
        if (!strcmp(x->k, "delta_rows_q8_v") && x->v[11] == 1) deltac++, commit_errors += x->v[10] != count;
        if (!strcmp(x->k, "recurrent_commit_q8_all")) {
            convc++, deltac++, count = (uint32_t)x->v[8];
            CHECK(x->v[0] == g27.tab && x->v[1] == g27.raw && x->v[2] == g27.xs && x->v[3] == e->conv_n &&
                  x->v[4] == e->n_kh && x->v[5] == e->n_vh && x->v[6] == g27.ld && x->v[7] == S27_KMAX);
            CHECK(x->groups == g27.nl * 4 * e->n_vh && x->threads == 128);
            const uint64_t* tab = (const uint64_t*)(uintptr_t)g27.tab;
            for (uint32_t i = 0, li = 0; i < e->n_layers; i++) {
                if (e->full_mask >> i & 1) continue;
                uint32_t b = e->layer_base[i];
                CHECK(tab[4 * li] == e->kc[i] && tab[4 * li + 1] == e->vc[i] &&
                      tab[4 * li + 2] == W(e, b + 4) && tab[4 * li + 3] == W(e, b + 5));
                li++;
            }
        }
        if (!strcmp(x->k, "head_qk")) {   // the head's pairs: positions in order, each once it is certain
            // (its own index is the position less pbase: the checks here are in the conversation's positions)
            uint32_t i0 = (uint32_t)x->v[1] + g27.pbase, c = (uint32_t)x->v[2];
            if (head_raw_min < 0 || (int)x->v[1] < head_raw_min) head_raw_min = (int)x->v[1];
            if ((int)i0 > head_next || (chained && (c != 1 || (int)i0 != head_next))) head_errors++;   // (a hole)
            if (!chained && (int)(i0 + c) > head_next) head_next = (int)(i0 + c);
            head_end = i0 + c;
        }
        if (!strcmp(x->k, "sample")) {
            uint32_t slot = (uint32_t)((x->v[4] - e->last) / 4), seed = (uint32_t)x->v[3];
            if (slot < S27_SLOT_D) {   // row `slot` of the pass: the token for position pass_pos + slot + 1
                rows++;
                uint32_t q = pass_pos + slot + 1;
                seed_errors += seed != SEED0 + q - 1;
                int clean = 1;   // (the rows after a wrong draft see a wrong text: rubbish)
                for (uint32_t r = 1; r <= slot; r++) clean &= g27.d[r - 1] == truth(pass_pos + r);   // (the drafts fed)
                last[slot] = clean ? truth(q) : 59999u;
            } else {           // a draft, from the head's pair of index head_end - 1 (h there, the token after it):
                uint32_t q = head_end + 1;   // it stands for the token two positions after that index
                seed_errors += seed != SEED0 + q - 1;
                last[slot] = draft_of(q);
            }
        }
    }
    if (is_pass) {   // h to Hc row 1 + m (m: the pairs the head missed so far), the token's embedding to E row m - 1
        uint64_t rowb = (uint64_t)e->hidden * 4, h = g27.Hc + (1 + g27.pend) * rowb;   // (the x of pair pq + m - 1),
        int h_ok = 0, e_ok = g27.pend == 0, carry_ok = rows != 1;                        // the carry from a row alone
        for (int d = 0; d < ndisp; d++) {
            const Disp* x = &dlog[d];
            h_ok |= !strcmp(x->k, "rmsr") && x->v[2] == h;
            if (strcmp(x->k, "copy")) continue;
            e_ok |= x->v[0] == e->staging && x->v[1] == g27.E + (g27.pend - 1) * rowb && x->v[2] == e->hidden;
            carry_ok |= x->v[0] == h && x->v[1] == g27.Hc && x->v[2] == e->hidden;
        }
        rest_errors += !h_ok || !e_ok || !carry_ok || (g27.pend && rows != 1);
        if (g27.pend && rows > max_rows_resting) max_rows_resting = rows;
        commit_errors += convc || deltac;   // (the commit goes in the submission after the pass)
        commits_due = 0;                    // (the drafts it keeps: those right, in a row)
        while (commits_due < rows - 1 && g27.d[commits_due] == truth(pass_pos + 1 + (uint32_t)commits_due)) commits_due++;
    } else {
        commit_errors += convc != deltac || (commits_due ? convc != (int)(g27.tab ? 1 : g27.nl) ||
                                                            count != (uint32_t)commits_due
                                                         : convc != 0);
        if (g27.tab) fast_counts |= 1u << commits_due;
        commits_due = 0;
    }
}

static Engine e;
static Tensor tt[64];
static uint32_t lbase[8];
static uint64_t kc[4], vc[4];
static uint32_t setup_rows = 32;   // the prompt's batches: 32 tokens, or 64 on a PS4 Pro in Neo mode (neo.h)

static void setup(void) {
    memset(&e, 0, sizeof(e));
    memset(tt, 0, sizeof(tt));
    e.t27 = 1, e.whole = 1, e.state8 = 1, e.pf = 1, e.cpu_embed = 1, e.gdn_n = 11, e.rope_free = 1;
    e.hidden = 256, e.inter = 512, e.n_heads = 12, e.n_kv = 2, e.head_dim = 256, e.n_kh = 2, e.n_vh = 6, e.dk = 128;
    e.dv = 128, e.conv_n = 2 * 2 * 128 + 6 * 128, e.pf_rows = setup_rows, e.kv_kbits = 3, e.kv_vbits = 3, e.eps = 1e-6f;
    e.max_seq = 8192, e.ctx_limit = 8192, e.tsc_freq = 1000;
    e.neo = setup_rows == 64;
    e.im_end = 1000 + STOP_ROW, e.im_start = 999999, e.eos = 999998, e.eos2 = 999997;
    e.t = tt, e.n_tensors = 40, e.ext_recs = 0, e.mtp_recs = M27_N;
    e.n_layers = 4, e.full_mask = 8, e.layer_base = lbase;   // 3 Gated DeltaNet layers and a full-attention one
    for (uint32_t i = 0, b = 2; i < 4; i++) lbase[i] = b, b += i == 3 ? 8 : 11;
    for (uint32_t i = 0; i < 3; i++) tt[lbase[i] + 2].rows = 2 * 256 + 2 * 768, tt[lbase[i] + 10].rows = 12;
    tt[lbase[3] + 4].rows = 7168;
    e.head_idx = 39, tt[39].rows = 60032, e.head_res = 60000;
    tt[40 + M27_QKV].rows = 7168;
    e.mem = arena, e.mem_size = sizeof(arena), e.next = 0;
    e.kc = kc, e.vc = vc;
    e.last = gpu_alloc(&e, 256), e.staging = gpu_alloc(&e, 64 * 256 * 4), e.logits = gpu_alloc(&e, 60032 * 4);
    e.pf_x = gpu_alloc(&e, 4096), e.pf_xn = gpu_alloc(&e, 4096), e.pf_a = gpu_alloc(&e, 4096);
    e.pf_h = gpu_alloc(&e, 4096), e.history = gpu_alloc(&e, 4096);
    e.k_rmsr = kernel_opt(&e, "rmsr"), e.k_copy = kernel_opt(&e, "copy"), e.k_sigr = kernel_opt(&e, "sigr");
    e.k_silur = kernel_opt(&e, "silur"), e.k_convr = kernel_opt(&e, "conv_silu_rows");
    e.k_deltar_q8 = kernel_opt(&e, "delta_rows_q8"), e.k_sample = kernel_opt(&e, "sample");
    if (fast_blob && e.neo) {
        e.k_delta_decode_q8 = kernel_opt(&e, "delta_rows_q8_decode");
        e.k_deltar_norm = kernel_opt(&e, "delta_rows_norm");
    }
    spec27_setup(&e);
}

static uint32_t reply_end;   // the position after the last reply's last token
static int last_rest_pos;    // the last position after which the head was resting

// A reply from position p0 (the prompt ends at p0 - 1 and drew the token of p0), as main.c drives it
static int reply(uint32_t p0, int n_tokens, int max_reply, float temp, int* passes, int* kept_total) {
    uint32_t pos = p0, tok = 1000 + truth(p0), seed = SEED0 + p0;
    int made = 0, ok = 1;
    spec_follow(&e, (int)reply_follow);
    head_next = (int)p0 - 1;          // (the prompt fed the head up to the pair before its last position)
    g27.drafted = 0, commits_due = 0;
    *passes = *kept_total = 0;
    while (made < n_tokens && tok != e.im_end) {
        uint32_t out[8], next = 0;
        int ne = 0;
        nfetched = 0;
        pass_pos = pos;
        if (engine_spec_step(&e, tok, (int)pos, temp, seed, max_reply - made, out, &ne, &next)) return 0;
        // (the drafts for the next pass were made after it: for the position after `next`)
        for (int i = 0; i < ne; i++) ok &= out[i] == 1000 + truth(pos + 1 + (uint32_t)i);
        ok &= next == 1000 + truth(pos + 1 + (uint32_t)ne);
        ok &= ne <= max_reply - made - 1 || ne == 0;
        made += 1 + ne, pos += 1 + (uint32_t)ne, seed += 1 + (uint32_t)ne;   // (main.c: seed++, then += ne)
        tok = next;
        (*passes)++, *kept_total += ne;
        // every pair up to the last certain position is in the head, but those it missed while it rests (at most
        // pend_max - 1, then a catch-up); a catch-up reads no embedding from the disk again (at most: the drafts made
        // after a prompt, 2; the pass's token and drafts, 3; the tokens after it, 3, and the first draft again, 1)
        ok &= head_next + (int)g27.pend == (int)pos && g27.pend < g27.pend_max && (g27.pend == 0 || g27.rest);
        ok &= nfetched <= 3 * S27_ROWS;
        if (g27.pend) ok &= g27.pq + g27.pend == pos && g27.n_d == 0;
        if (g27.rest) last_rest_pos = (int)pos;
        for (int i = 0; i < g27.n_d; i++) draft_stops += engine_token_of(&e, g27.d[i]) == e.im_end;
    }
    reply_end = pos;
    return ok;
}

// The next prompt's first batch of n tokens at pos0, as engine_run feeds the head (spec_prefill): the pairs missed
// first when the batch follows them, then its own; the head has every pair up to its end, nothing waits
static int prompt_after(uint32_t pos0, uint32_t n) {
    begin(&e);
    spec_prefill(&e, e.staging, n, pos0);
    submit_wait(&e);
    return g27.pend == 0 && g27.drafted == 0 && head_next == (int)(pos0 + n - 1);
}

static void test_verify_fusion(void) {
    setup();
    uint8_t tf32[64] = {0};
    e.tf32 = tf32;
    for (uint32_t fmt = 15; fmt <= 22; fmt++) {
        int fuse = fmt >= 16 && fmt <= 20;
        for (uint32_t i = 0; i < e.n_layers; i++) {
            uint32_t b = lbase[i], full = e.full_mask >> i & 1, proj = b + (full ? 4 : 2);
            uint32_t mlp = b + (full ? 6 : 8);
            tt[b].gpu = 1000 + b, tt[b + 1].gpu = 1001 + b;
            tt[proj].fmt = tt[mlp].fmt = tt[mlp + 1].fmt = fmt >= 21 ? 20 : fmt;
            tt[proj].cols = tt[mlp].cols = e.hidden, tt[mlp].rows = 2 * e.inter;
            tt[mlp + 1].cols = e.inter, tt[mlp + 1].rows = e.hidden;
            tf32[proj] = tf32[mlp] = tf32[mlp + 1] = fmt == 21;
            if (fmt == 22) tt[proj].cols--, tt[mlp].cols--, tt[mlp + 1].cols--;
        }
        begin(&e);
        spec27_rows(&e, 3, 40, 1.0f, SEED0 + 40, 0);
        int norm = 0, silu = 0, mode1 = 0, mode2 = 0, small = 0, mm_xn = 0, mm_mlp_h = 0;
        for (int d = 0; d < ndisp; d++) {
            const Disp* x = &dlog[d];
            norm += !strcmp(x->k, "rmsr");
            silu += !strcmp(x->k, "silur");
            if (!strcmp(x->k, "small")) {
                small++;
                CHECK(x->v[2] == e.pf_xn && x->v[1] == 3);
            }
            if (!strcmp(x->k, "mm")) {
                mm_xn += x->v[2] == e.pf_xn;
                for (uint32_t i = 0; i < e.n_layers; i++)
                    if (x->v[0] == lbase[i] + ((e.full_mask >> i & 1) ? 7 : 9))
                        mm_mlp_h += x->v[2] == e.pf_h && x->v[3] == e.pf_x && x->v[4] == 1;
            }
            if (strcmp(x->k, "fused")) continue;
            CHECK(x->v[3] == 3 && x->v[5] == tt[x->v[0]].rows && x->v[6] == 0);
            if (x->v[7] == 1) {
                mode1++;
                uint32_t idx = (uint32_t)x->v[0], w = idx == lbase[3] + 4 ? lbase[3] : 0;
                for (uint32_t i = 0; i < e.n_layers; i++)
                    if (idx == lbase[i] + ((e.full_mask >> i & 1) ? 6 : 8)) w = lbase[i] + 1;
                CHECK(w && x->v[8] == W(&e, w) && x->v[1] == e.pf_x && x->v[2] == e.pf_a && !x->v[4] &&
                      x->v[10] == e.hidden);
            } else {
                mode2++;
                CHECK(x->v[7] == 2 && x->v[8] == 0 && x->v[1] == e.pf_a && x->v[2] == e.pf_x && x->v[4] == 1 &&
                      x->v[10] == 2 * e.inter);
            }
        }
        CHECK(small == 3 && norm == (fuse ? 4 : 9) && silu == (fuse ? 0 : 4));
        CHECK(mode1 == (fuse ? 5 : 0) && mode2 == (fuse ? 4 : 0));
        CHECK(mm_xn == (fuse ? 3 : 8) && mm_mlp_h == (fuse ? 0 : 4));
    }
    e.tf32 = NULL;
}

static void test_neo_timing(void) {
    CHECK(s27_one(&g27) == S27_ONE && s27_two(&g27) == S27_TWO);
    setup_rows = 64;
    setup();
    CHECK(g27.neo && g27.t_pass[0] == 60.0f && g27.t_pass[1] == 70.0f && g27.t_pass[2] == 82.0f);
    Spec27 p = g27;
    p.a1 = 0.71f, p.a2 = 0.53f;
    CHECK(s27_check(&p, 2) == 2 && s27_check(&p, 1) == 1 && s27_check(&p, 0) == 0 && s27_want(&p) == 2);
    s27_ema(&p.t_pass[2], 0.200, 5.0f, 500.0f);
    CHECK(p.t_pass[2] == 111.5f && s27_check(&p, 2) == 1 && s27_want(&p) == 1);
    p = g27;
    p.a1 = 0.19f;
    CHECK(!s27_rest(&p));
    p.a1 = 0.18f;
    CHECK(s27_rest(&p));
    p.a1 = 0.26f;
    CHECK(s27_rest(&p));
    p.a1 = 0.27f;
    CHECK(!s27_rest(&p));
    s27_ema(&p.t_pass[0], 0.0, 5.0f, 500.0f);
    CHECK(p.t_pass[0] == 60.0f);
    s27_ema(&p.t_pass[0], 10.0, 5.0f, 500.0f);
    CHECK(p.t_pass[0] == 170.0f && s27_one(&p) == 0.01f);
    g27.a1 = 0.71f, g27.a2 = 0.53f;
    pattern = 0xFFFFFFFFu;
    int passes, kept;
    submit_ms = 8;
    CHECK(reply(40, 1, 100000, 0.7f, &passes, &kept) && passes == 1 && kept == 2 && g27.pass[2] == 1);
    CHECK(g27.t_pass[0] == 60.0f && g27.t_pass[1] == 70.0f && g27.t_pass[2] == 63.5f);
    CHECK(g27.t_draft > 6.64f && g27.t_draft < 6.66f && g27.t_chain == 5.46875f);
    p = g27;
    uint32_t out[2], next;
    int n;
    submit_error = 1;
    CHECK(engine_spec_step(&e, 1000 + truth(43), 43, 0.7f, SEED0 + 43, 1, out, &n, &next) == -1);
    CHECK(g27.t_pass[0] == p.t_pass[0] && g27.t_draft == p.t_draft && g27.t_chain == p.t_chain);
    submit_error = 0, submit_ms = 0;
}

static void test_fast_recurrence(void) {
    fast_blob = 1, setup_rows = 64;
    setup();
    CHECK(g27.tab && e.k_delta_decode_q8 && e.k_deltar_norm);
    for (uint32_t i = 0; i < e.n_layers; i++) {
        kc[i] = 1000 + i, vc[i] = 2000 + i;
        tt[lbase[i] + 4].gpu = 3000 + i, tt[lbase[i] + 5].gpu = 4000 + i;
    }
    for (uint32_t n = 1; n <= S27_ROWS; n++) {
        int shards = 0, norms = 0;
        begin(&e);
        spec27_rows(&e, n, 40, 1.0f, SEED0 + 40, 0);
        for (int d = 0; d < ndisp; d++) {
            const Disp* x = &dlog[d];
            CHECK(strcmp(x->k, "delta_rows_q8_v") && strcmp(x->k, "delta_rows_q8"));
            if (!strcmp(x->k, "delta_rows_q8_decode")) {
                CHECK(x->groups == 4 * e.n_vh && x->threads == 128 && x->v[8] == n &&
                      x->v[0] == e.pf_a && x->v[4] == e.pf_h && x->v[7] == g27.ld);
                CHECK(!strcmp(dlog[d + 1].k, "delta_rows_norm"));
                shards++;
            }
            if (!strcmp(x->k, "delta_rows_norm")) {
                CHECK(x->groups == n * e.n_vh && x->threads == 128 && x->v[2] == e.pf_h && x->v[6] == g27.ld);
                norms++;
            }
        }
        CHECK(shards == (int)g27.nl && norms == shards);
    }
    const uint32_t patterns[] = {0u, 0xAAAAAAAAu, 0xFFFFFFFFu};
    for (unsigned i = 0; i < sizeof(patterns) / sizeof(*patterns); i++) {
        int passes, kept;
        pattern = patterns[i], g27.a1 = 0.9f, g27.a2 = 0.9f, g27.rest = 0;
        CHECK(reply(40, 80, 100000, 0.7f, &passes, &kept));
    }
    CHECK(fast_counts == 7 && commit_errors == 0);
    fast_blob = 0;
}

int main(void) {
    setup();
    CHECK(g27.ready && spec_active(&e) && spec_carry() == g27.Hc && g27.nl == 3 && g27.nd == 60032 && g27.kmax == 2);
    int passes, kept;
    // every draft right: after a few passes two a pass, a third of the passes of one token at a time
    pattern = 0xFFFFFFFFu, stop_at = 0;
    spec_stats_reset();
    CHECK(reply(40, 300, 100000, 0.7f, &passes, &kept));
    CHECK(passes < 300 * 0.4 && kept > 180 && g27.pass[2] > 80);
    printf("drafts always right: %d passes for 300 tokens (%llu of 1 row, %llu of 2, %llu of 3)\n", passes,
           (unsigned long long)g27.pass[0], (unsigned long long)g27.pass[1], (unsigned long long)g27.pass[2]);
    // the policy at the thresholds its costs give: a first draft checked from a1 0.30, a second from
    // a1 * a2 >= 0.316 (1 + a1); a second made one cycle in four while a1 >= 0.46 alone; the head rests below 0.36
    // until 0.44
    {
        Spec27 p = g27;
        p.kmax = 2, p.a1 = 0.28f, p.a2 = 1.0f;
        CHECK(s27_check(&p, 2) == 0 && s27_check(&p, 0) == 0);
        p.a1 = 0.31f;
        CHECK(s27_check(&p, 2) == 1 && s27_check(&p, 0) == 0);
        p.a1 = 0.9f, p.a2 = 0.68f;   // 0.612 >= 0.600
        CHECK(s27_check(&p, 2) == 2 && s27_check(&p, 1) == 1);
        p.a2 = 0.62f;                // 0.558 < 0.600
        CHECK(s27_check(&p, 2) == 1);
        p.a1 = 0.6f, p.a2 = 0.8f;    // 0.48 < 0.505 (the rule of 2/12 checked two here)
        CHECK(s27_check(&p, 2) == 1);
        p.a2 = 0.86f;                // 0.516 >= 0.505
        CHECK(s27_check(&p, 2) == 2);
        p.a1 = 0.9f, p.a2 = 0.9f;
        CHECK(s27_want(&p) == 2);
        int twos = 0;
        p.a2 = 0.3f;
        for (int i = 0; i < 8; i++) twos += s27_want(&p) == 2;
        CHECK(twos == 2);
        twos = 0, p.a1 = 0.44f;
        for (int i = 0; i < 8; i++) twos += s27_want(&p) == 2;
        CHECK(twos == 0 && s27_want(&p) == 1);
        p.kmax = 1, p.a1 = p.a2 = 0.95f;
        CHECK(s27_want(&p) == 1);
        p.kmax = 0;
        CHECK(s27_want(&p) == 0);
        p.kmax = 2, p.rest = 0, p.a1 = 0.37f;
        CHECK(!s27_rest(&p));
        p.a1 = 0.35f;
        CHECK(s27_rest(&p));
        p.a1 = 0.43f;
        CHECK(s27_rest(&p));
        p.a1 = 0.44f;
        CHECK(!s27_rest(&p));
        p.a1 = 0.40f;
        CHECK(!s27_rest(&p));
        p.kmax = 0, p.a1 = 0.1f;
        CHECK(!s27_rest(&p));
    }
    // every draft wrong: the head stops being asked to check (one row a pass) and then rests: no head step but one
    // every pend_max tokens, so about one submission a token; the text the same
    pattern = 0, g27.a1 = 0.6f, g27.a2 = 0.5f;
    spec_stats_reset();
    int sub_w = submissions;
    CHECK(reply(40, 300, 100000, 0.7f, &passes, &kept));
    CHECK(kept == 0 && g27.pass[0] > 280 && g27.kept == 0);
    CHECK(g27.rested > 250 && g27.catchups >= 300 / g27.pend_max && g27.catchups <= 300 / (g27.pend_max - 1) + 1);
    CHECK(submissions - sub_w <= passes + (int)g27.catchups + 12 && max_rows_resting == 1);
    printf("drafts always wrong: %d passes, %llu of them with a draft checked; the head rested after %llu, caught up "
           "%llu times; %d submissions\n", passes, (unsigned long long)(g27.pass[1] + g27.pass[2]),
           (unsigned long long)g27.rested, (unsigned long long)g27.catchups, submissions - sub_w);
    // drafts right again: the rest ends within a few catch-ups, two drafts a pass come back, the text the same
    pattern = 0, easy_from = 140, last_rest_pos = 0;
    spec_stats_reset();
    CHECK(g27.rest && reply(40, 300, 100000, 0.7f, &passes, &kept));
    CHECK(!g27.rest && last_rest_pos > 100 && last_rest_pos <= 140 + 3 * (int)g27.pend_max && g27.pass[2] > 25);
    printf("drafts right from position 140: the head rested until %d; %d passes for 300 tokens (%llu of 3 rows)\n",
           last_rest_pos, passes, (unsigned long long)g27.pass[2]);
    easy_from = 0;
    // a reply stopped while the head rests, then the next prompt: the pairs missed first, then the prompt's
    int stopped = 0;
    for (int n = 20; n < 60 && !stopped; n++) {
        pattern = 0, g27.a1 = 0.2f, g27.rest = 1;
        CHECK(reply(40, n, 100000, 0.7f, &passes, &kept));
        if (g27.pend < 2) continue;
        stopped = 1;
        CHECK(prompt_after(reply_end, 8));
    }
    CHECK(stopped);
    // ... or the conversation goes back (the reasoning taken out): the pairs missed are dropped, the batch's alone
    for (int n = 20; n < 60; n++) {
        pattern = 0, g27.a1 = 0.2f, g27.rest = 1;
        CHECK(reply(40, n, 100000, 0.7f, &passes, &kept));
        if (g27.pend < 2) continue;
        begin(&e);
        spec_prefill(&e, e.staging, 4, reply_end - 10);
        submit_wait(&e);
        int heads = 0;
        for (int d = 0; d < ndisp; d++) heads += !strcmp(dlog[d].k, "head_qk");
        CHECK(g27.pend == 0 && heads == 1);
        break;
    }
    CHECK(rest_errors == 0);
    // mixed patterns, greedy and with temperature, from several positions
    static const uint32_t pats[] = {0xAAAAAAAAu, 0xFFFF0000u, 0xEEEEEEEEu, 0x7FFFFFFFu, 0x92492492u, 0xFFFFFFFEu};
    int all_ok = 1, tot_pass = 0, tot_kept = 0;
    for (int k = 0; k < 6; k++)
        for (uint32_t p0 = 3; p0 < 400; p0 += 131) {
            pattern = pats[k], g27.a1 = 0.6f, g27.a2 = 0.5f;
            all_ok &= reply(p0, 500, 100000, k & 1 ? 0.0f : 0.7f, &passes, &kept);
            tot_pass += passes, tot_kept += kept;
        }
    CHECK(all_ok);
    printf("mixed drafts: 18 replies of 500 tokens in %d passes, %d drafts kept, the text the same\n", tot_pass, tot_kept);
    // the reply's cap: never more tokens than max_new allows; the text's end: the stop token is never drafted
    pattern = 0xFFFFFFFFu, g27.a1 = 0.9f, g27.a2 = 0.9f;
    CHECK(reply(40, 7, 7, 0.7f, &passes, &kept));
    stop_at = 91, draft_stops = 0;
    CHECK(reply(40, 1000, 100000, 0.7f, &passes, &kept) && draft_stops == 0);
    stop_at = 0;
    CHECK(seed_errors == 0);     // every row with the seed it would have alone; every draft with its row's
    CHECK(commit_errors == 0);   // the commit: exactly the drafts kept, in the submission after the pass
    CHECK(head_errors == 0);     // the head's pairs in order, none skipped
    CHECK(plain_runs == 0);
    // before the head's first position (spec_follow), one token a pass by engine_run
    spec_follow(&e, 500);
    uint32_t out[4], next;
    int ne;
    CHECK(engine_spec_step(&e, 1, 400, 0.7f, 1, 10, out, &ne, &next) == 0 && plain_runs == 1 && ne == 0);
    // kmax 0: no drafts, one row a pass, the head still follows
    spec_follow(&e, 0);
    spec_kmax(0);
    pattern = 0xFFFFFFFFu;
    spec_stats_reset();
    CHECK(reply(40, 50, 100000, 0.7f, &passes, &kept) && passes == 50 && kept == 0 && g27.pass[0] == 50);
    spec_kmax(2);
    // the dictation on demand takes the head's memory (engine_asr27.inc): while it is lent the head is off and a step
    // is one token by engine_run; a second dictation may take it again; on again, it follows from the position given
    // with its carry at zero, and a reply has its drafts again, the text the same
    {
        uint64_t lo = 0;
        CHECK(spec27_lendable(&e, &lo) && lo == g27.lo && g27.lo < g27.hi && g27.hi == e.next);
        spec27_suspend();
        int plain0 = plain_runs;
        CHECK(!spec_active(&e) && spec_carry() == 0 && spec27_lendable(&e, &lo));
        spec_follow(&e, 7);   // (main.c may say where to follow from meanwhile: the head stays off)
        CHECK(!spec_active(&e));
        CHECK(engine_spec_step(&e, 1, 400, 0.7f, 1, 10, out, &ne, &next) == 0 && plain_runs == plain0 + 1 && ne == 0);
        memset((void*)(uintptr_t)g27.Hc, 0x55, (size_t)e.hidden * 4);
        spec27_resume(&e, 40);
        int zero = 1;
        for (uint32_t i = 0; i < e.hidden * 4; i++) zero &= !((uint8_t*)(uintptr_t)g27.Hc)[i];
        CHECK(spec_active(&e) && g27.pbase == 40 && zero && spec_carry() == g27.Hc && !g27.lent);
        pattern = 0xFFFFFFFFu, g27.a1 = 0.9f, g27.a2 = 0.9f;
        plain0 = plain_runs;
        // it follows from 40 on: its own index of position p is p - 40, so its first pair is index 0 and it never
        // reads what its cache held before (the dictation wrote there); the text, the seeds and the pairs the same
        reply_follow = 40, head_raw_min = -1;
        CHECK(reply(41, 100, 100000, 0.7f, &passes, &kept) && kept > 40 && plain_runs == plain0);
        CHECK(head_raw_min == 0 && seed_errors == 0 && commit_errors == 0 && head_errors == 0);
        reply_follow = 0;
        e.next += 256;   // (something placed after the head: its memory is not the last thing in the block)
        CHECK(!spec27_lendable(&e, &lo));
        e.next -= 256;
    }
    // the test aid: the first 3 drafts compared with the whole product, each in a submission of its own
    chk_file = "3\n";
    setup();
    CHECK(g27.ready && g27.chk == 3 && check_runs == 0);
    pattern = 0xAAAAAAAAu;
    int sub0 = submissions;
    CHECK(reply(40, 60, 100000, 0.7f, &passes, &kept));
    CHECK(check_runs == 3 && check_errors == 0 && g27.chk == 0 && commit_errors == 0 && head_errors == 0);
    chk_file = NULL;
    setup();
    int sub1 = submissions;
    CHECK(g27.chk == 0 && reply(40, 60, 100000, 0.7f, &passes, &kept) && check_runs == 3);
    CHECK(sub1 - sub0 == submissions - sub1 + 3);   // (the same reply: the same submissions, plus the three)
    // without room for the head, the engine runs without it
    place_ok = 0;
    setup();
    CHECK(!g27.ready && !spec_active(&e) && !e.mtp_use && spec_carry() == 0);
    char line[400];
    spec_stats(&e, line, sizeof(line));
    // a PS4 Pro in Neo mode (neo.h): prompt batches of 64 tokens. The head's buffers hold a whole batch (rows =
    // pf_rows), so a batch of 64 after a reply gives the head every one of its pairs; with the Pro mode off, 32 again
    for (int pro = 1; pro >= 0; pro--) {
        setup_rows = pro ? 64 : 32, place_ok = 1;
        setup();
        CHECK(g27.ready && g27.rows == setup_rows && g27.pend_max < g27.rows);
        pattern = 0xFFFFFFFFu, g27.a1 = 0.9f, g27.a2 = 0.9f;
        int pro_ok = reply(40, 120, 100000, 0.7f, &passes, &kept) && kept > 50;
        pro_ok &= prompt_after(reply_end, setup_rows);
        pro_ok &= reply(reply_end + setup_rows, 80, 100000, 0.0f, &passes, &kept);
        CHECK(pro_ok);
        printf("batches of %u tokens: %s\n", setup_rows,
               pro_ok ? "the head's buffers take them whole, every pair through the head" : "FAILED");
    }
    CHECK(seed_errors == 0 && commit_errors == 0 && head_errors == 0);
    test_verify_fusion();
    test_neo_timing();
    test_fast_recurrence();
    printf("%d checks, %d failed\n", checks, fails);
    return fails != 0;
}
