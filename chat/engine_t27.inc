// Ternary Bonsai 2.5 27B (model.idx "PMT5", pc/convert_27b.py; included by engine.c).
//
// Its matrices are ternary, 128 weights per fp16 scale (fmt 9, "t1"), and were rotated before they were made ternary:
// W x = Wf (H (D x)), D the +1 / -1 signs of the input's width (one vector per width: 5120, 6144, 17408) and H the
// normalized Sylvester-Hadamard matrix in blocks of 1024. So every product first rotates its input (hadamard_rows,
// shaders/q27.cl) into e->xr, then multiplies (the ternary kernels of shaders/ternary.h, or q27.cl's reference ones).
// The embedding rows were stored rotated the other way: a row z read from the disk is h = D (H z), done here on the
// CPU (5 blocks of 1024: 25 600 additions).
//
// lm_head keeps its head_res most frequent rows in GPU memory, then one probe row per group of the others, which stay
// in the weights file, grouped. After sample() picks among the resident rows, probe_check (q27.cl) says which groups
// could hold a token min-p lets in: those groups are read from the disk, their rows multiplied here, and the draw is
// made again over everything with the same noise sample() uses (hash32 of the row), so the answer has the same
// distribution as with the whole lm_head in memory (tokens the margins miss are the price: pc/convert_27b.py sets the
// margins from measured hidden states).

// The ternary products: kernels-27b's (shaders/ternary.h) when kernels.bin has them, else the reference one. Names and
// the dispatch's geometry of each, in one place.
#define T27_MM "tern_mm"        // Y[t * ldy + r] (+)= W X[t * ldx ..] for n rows of X; (w, sc, X, Y, cols, rows, n, acc,
#define T27_MM_REF "t1_mm_ref"  //  ldx, ldy); groups = rows / 64 * n, 256 threads
#define T27_ROWS_PER_GROUP 64
#define T27_THREADS 256
#define T27_PROBE_MAX 60        // groups probe_check lists (more: every group is checked)

static const GpuKernel* kernel_opt(Engine* e, const char* name) {
    for (int i = 0; i < e->nk; i++)
        if (!strcmp(e->k[i].name, name)) return &e->k[i];
    return NULL;
}

// kernels-27b's products on the tl4 layout (shaders/tern.h): fmt 16 = t7 codes (7 bits per 4 weights, for
// measuring), 17 = t13 (two codes in 13 bits: exact, at PTQ1_0's density), 18 = cb6 (6-bit codes into a codebook),
// 19 = t13 with 8-bit scales (a byte per row and block, then one float per row: srow), 20 = t13 with 4-bit scales
// (a nibble per row and block, then each row's largest and the tensor's 16 multipliers: srow).
// Kernel tmv_<code>_n<tokens>_<variant>[_s8 | _s4]; waves a group and rows a lane are in the variant's name
// (w<waves>_r<rows>), chosen by kernels-27b's timings on the console.
#define T27_TL4_VARIANT "w8_r1"
static const char* const t27_tl4_code[5] = {"t7", "t13", "cb6", "t13", "t13"};
static const char* const t27_tl4_sc[5] = {"", "", "", "_s8", "_s4"};

// /data/garlic_act.txt: "8" (int8 activations everywhere, the default), "qkv" (float in the full-attention layers'
// wqkv), "qkv+in" (and in the Gated DeltaNet layers' w_in), "all" (every product); anything else: 8.
static uint32_t t27_act_mode(const char* s, size_t n) {
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ')) n--;
    if (n == 3 && !memcmp(s, "qkv", 3)) return 1;
    if (n == 6 && !memcmp(s, "qkv+in", 6)) return 3;
    if (n == 3 && !memcmp(s, "all", 3)) return 7;
    return 0;
}

// The DeltaNet state's type: model.idx's (flags 8: fp16, 16: int8 with a float per 32 values), or what
// /data/garlic_state16.txt says: "0" fp32, "1" fp16, "8" int8. 32, 16 or 8.
static int t27_state_mode(const char* s, size_t n, int model) {
    if (s && n && s[0] == '0') return 32;
    if (s && n && s[0] == '1') return 16;
    if (s && n && s[0] == '8') return 8;
    return model;
}

// /data/garlic_kv.txt: "4,4", "3,3" or "2,3", the cache's k and v bits instead of model.idx's (the cache does not
// depend on the weights file: one conversion serves all three). 0 for anything else: model.idx decides.
static int t27_kv_bits(const char* s, size_t n, uint32_t* kb, uint32_t* vb) {
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ')) n--;
    if (n != 3 || s[1] != ',') return 0;
    uint32_t k = (uint32_t)(s[0] - '0'), v = (uint32_t)(s[2] - '0');
    if (!((k == 4 && v == 4) || (k == 3 && v == 3) || (k == 2 && v == 3))) return 0;
    *kb = k, *vb = v;
    return 1;
}

// ---- the sliding window (pc/convert_27b.py --window) -------------------------------------------------------------
// model.idx x[15]: bit j = the j-th full-attention layer has the window -> bit i of the result = layer i has it.

// Bytes of one windowed layer's ring: k (words [n_kv][head_dim * kbits / 32][ring], then the scales [n_kv][ring]),
// then v ([ring][n_kv][head_dim * vbits / 8 bytes], then the scales [ring][n_kv]); *kbytes: where v starts.
static uint64_t t27_ring_bytes(const Engine* e, uint64_t* kbytes) {
    uint64_t k = (uint64_t)e->n_kv * e->win_ring * (e->head_dim * e->kv_kbits / 8 + 4);
    uint64_t v = (uint64_t)e->n_kv * e->win_ring * (e->head_dim * e->kv_vbits / 8 + 4);
    if (kbytes) *kbytes = k;
    return k + v;
}

// Whether the state after the system prompt (snap_n positions) is still whole after writing positions pos0 .. pos0 +
// n - 1: a conversation restored there needs the windowed layers' keys from max(0, snap_n - win + 1) on, and position
// p takes the ring slot of p - win_ring.
static int t27_snap_keeps(const Engine* e, int snap_n, int pos0, int n) {
    if (!e->win || snap_n <= 0) return 1;
    int keep = snap_n > (int)e->win ? snap_n - (int)e->win + 1 : 0;
    return pos0 + n <= keep + (int)e->win_ring;
}

// ---- the parked and pinned states (engine.h park_* and pin_*) ------------------------------------------------------
// Its bytes: the Gated DeltaNet state as state_copy lays it out (`state` bytes, engine_state_size), then each windowed
// layer's ring whole (256-aligned): a conversation put back at n needs their keys of n - win + 1 .. n - 1,
// and positions after n can take those slots (t27_snap_keeps).
static uint64_t t27_park_bytes(const Engine* e, uint64_t state) {
    uint64_t n = (state + 255) & ~255ull, ring = (t27_ring_bytes(e, NULL) + 255) & ~255ull;
    for (uint32_t i = 0; e->win && i < e->n_layers; i++)
        if (e->win_layers >> i & 1) n += ring;
    return n;
}

// Where a park of `bytes` goes: the top of the 32K context cache's four blocks (tq_split bytes each, the last one at
// snap_buf), and *reach, the first position whose write reaches it: 8192 times the block it begins in (every position
// of a block writes into the keys of each of its layers, from the block's start to its end). 0 without 32K, or if it
// would reach into the first block.
static uint64_t t27_park_place(const Engine* e, uint64_t bytes, uint32_t* reach) {
    *reach = 0;
    if (!e->t27 || !e->snap_floor || !e->tq_split || e->snap_cap != e->tq_split) return 0;
    uint64_t S = e->tq_split, top = e->snap_buf + S, base = e->snap_buf - (uint64_t)(e->snap_floor / 8192) * S;
    bytes = (bytes + 255) & ~255ull;
    if (!bytes || bytes > top - base - S) return 0;
    uint64_t at = top - bytes;
    *reach = (uint32_t)((at - base) / S) * 8192;
    return at;
}

// The windowed layers' rings copied to a park or pin (save 1) or back from it: dispatches in the caller's submission.
static void t27_park_rings(Engine* e, uint64_t buf, int save) {
    uint64_t rb = t27_ring_bytes(e, NULL), step = (rb + 255) & ~255ull;
    uint32_t n = (uint32_t)(rb / 4);
    for (uint32_t i = 0; e->win && i < e->n_layers; i++) {
        if (!(e->win_layers >> i & 1)) continue;
        dispatch(e, e->k_copy, args(e, "ppu", save ? e->kc[i] : buf, save ? buf : e->kc[i], n), (n + 255) / 256, 256);
        buf += step;
    }
}

// Whether the parked state is still whole after writing positions pos0 .. pos0 + n - 1 (engine_kv_touch): nothing
// before park_n (what it stands for), nothing from park_floor on (where it is).
static int t27_park_keeps(const Engine* e, int pos0, int n) {
    return !e->park_n || (pos0 >= e->park_n && pos0 + n <= (int)e->park_floor);
}

// A full-attention layer's cache and attention for n rows at pos (rope_free: the windowed kernels' writer for every
// layer, RoPE without the table). A windowed layer: its ring (split 0, win_ring positions), each row sees the last
// `win` keys; the others: the 8K blocks (seq 8192, tq_split) and attn_long. ldw: the rows of qkv for the writer;
// ldq / out / ldo as attn_long. 0 (and the next submit fails) if it could not run.
static int t27_attn(Engine* e, uint32_t layer, uint64_t qkv, uint32_t ldw, uint64_t q_norm, uint64_t k_norm,
                    uint64_t kc, uint64_t vc, uint32_t pos, uint32_t n, uint32_t ldq, uint64_t out, uint32_t ldo) {
    int w = e->win && (e->win_layers >> layer & 1);
    if (attn_long_qk_w(e, qkv, ldw, q_norm, k_norm, kc, vc, w ? 0 : e->tq_split, w ? e->win_ring : 8192, pos, n) &&
        (w ? attn_long_w(e, qkv, ldq, kc, vc, 0, e->win_ring, e->win, pos, n, out, ldo)
           : attn_long(e, qkv, ldq, kc, vc, e->tq_split, pos, n, out, ldo)))
        return 1;
    fail(e, "the attention of layer %u could not run (%u rows at %u%s)", layer, n, pos, w ? ", windowed" : "");
    e->win_bad = 1;
    return 0;
}

// ---- lm_head's slot: the chat pack or the code pack (pc/convert_27b.py --slots, pack_ranges) -----------------------
// lm_head in tl4t13s4 (fmt 20), rows a multiple of 64: rows pack_r0 .. are its last tiles. A pack holds those tiles'
// codes, then their 4-bit scales, then those rows' floats; the 16 multipliers at the end stay (one table for the base
// and both packs). dst: offsets in lm_head's bytes, len: their lengths.
static void t27_pack_ranges(const Engine* e, uint64_t dst[3], uint64_t len[3]) {
    const Tensor* t = &e->t[e->head_idx];
    uint64_t nt_all = t->rows / 64, t0 = e->pack_r0 / 64, nt = e->pack_rows / 64;
    uint64_t pc = t->scales / nt_all, pn = (uint64_t)t->cols / 256 * 64;
    dst[0] = t0 * pc, len[0] = nt * pc;
    dst[1] = t->scales + t0 * pn, len[1] = nt * pn;
    dst[2] = t->scales + nt_all * pn + (uint64_t)e->pack_r0 * 4, len[2] = (uint64_t)e->pack_rows * 4;
}

// The slot to the chat pack (0) or the code pack (1): the pack's three parts read from the weights file into
// lm_head's rows (between two submissions: nothing on the GPU reads them then), and the slot's token ids.
static int t27_pack(Engine* e, int which) {
    if (!e->packs || which == e->pack_cur) return 0;
    const Tensor* pk = &e->t[e->t27_extra + 4 + which];
    uint64_t dst[3], len[3], o = 0;
    t27_pack_ranges(e, dst, len);
    if (len[0] + len[1] + len[2] != pk->size) {
        fail(e, "lm_head's %s pack: %llu bytes, the slot takes %llu", which ? "code" : "chat",
             (unsigned long long)pk->size, (unsigned long long)(len[0] + len[1] + len[2]));
        return -1;
    }
    double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
    uint8_t* head = (uint8_t*)(uintptr_t)W(e, e->head_idx);
    e->pack_cur = -1;   // (neither pack while the slot is half read: after a read that fails it is read again)
    for (int k = 0; k < 3; k++)
        for (uint64_t d = 0; d < len[k];) {   // (in pieces of up to 16 MiB)
            size_t n = len[k] - d < (16u << 20) ? (size_t)(len[k] - d) : (16u << 20);
            if (pread(e->fd, head + dst[k] + d, n, (off_t)(pk->off + o)) != (ssize_t)n) {
                fail(e, "cannot read lm_head's %s pack", which ? "code" : "chat");
                return -1;
            }
            d += n, o += n;
        }
#ifdef __x86_64__
    __asm__ volatile("sfence" ::: "memory");
#endif
    memcpy(e->ids + e->pack_r0, e->ids_slot[which], (size_t)e->pack_rows * 4);
    e->pack_cur = which;
    e->s_pack = (double)sceKernelReadTsc() / e->tsc_freq - t0;
    say("27B: lm_head pack %s: %u rows in %.0f ms", which ? "code" : "chat", e->pack_rows, e->s_pack * 1e3);
    return 0;
}

static int t27_kernels(Engine* e) {
    int used[5] = {0, 0, 0, 0, 0}, any = 0;
    for (uint32_t i = 0; i < e->n_tensors; i++)
        if (e->t[i].fmt >= 16 && e->t[i].fmt <= 20) used[e->t[i].fmt - 16] = any = 1;
    if (used[2]) {
        fail(e, "27B: the cb6 codebook's record is not defined yet");
        return -1;
    }
    if (any) {
        e->k_hq8 = kernel(e, "had_q8");
        e->k_tsum = kernel(e, "tern_sum");
        for (int f = 0; f < 5; f++)
            for (int n = 0; used[f] && n < 3; n++) {
                char nm[32];
                snprintf(nm, sizeof(nm), "tmv_%s_n%d_%s%s", t27_tl4_code[f], n + 1, T27_TL4_VARIANT, t27_tl4_sc[f]);
                if (!(e->k_tl4[f][n] = kernel(e, nm))) return -1;
            }
        if (used[4]) {   // (the faster variants of fmt 20, when kernels.bin has them: the same bits)
            static const char* xn[3] = {"tmv_t13_n1_w8_r1_x_s4", "tmv_t13_n2_w8_r1_x_s4", "tmv_t13_n3_w8_r1_x_s4"};
            const GpuKernel* k[5];
            int all = 1;
            for (int i = 0; i < 3; i++) all &= (k[i] = kernel(e, xn[i])) != NULL;
            all &= (k[3] = kernel(e, "tmv_t13_n1_w8_r1_pg_s4")) != NULL;
            all &= (k[4] = kernel(e, "tmv_t13_n1_w4_r1_pg_s4")) != NULL;
            // (the prompt's batches: with the _x ones, which take what is left over)
            const GpuKernel* m6 = all && !e->tl4m_off ? kernel(e, "tmv_t13_n6_w16_r1_c2_s4") : NULL;
            const GpuKernel* m4 = m6 ? kernel(e, "tmv_t13_n4_w8_r1_c1_s4") : NULL;
            e->error[0] = 0;
            for (int i = 0; i < 3; i++) e->k_tl4x[i] = all ? k[i] : NULL;
            e->k_tl4pg[0] = all ? k[3] : NULL, e->k_tl4pg[1] = all ? k[4] : NULL;
            static const char* x4n[3] = {"tmv_t13_n1_w4_r1_x_s4", "tmv_t13_n2_w4_r1_x_s4", "tmv_t13_n3_w4_r1_x_s4"};
            static const char* pgn[2][2] = {
                {"tmv_t13_n2_w8_r1_pg_s4", "tmv_t13_n2_w4_r1_pg_s4"},
                {"tmv_t13_n3_w8_r1_pg_s4", "tmv_t13_n3_w4_r1_pg_s4"},
            };
            for (int i = 0; i < 3; i++) e->k_tl4x4[i] = all ? kernel_opt(e, x4n[i]) : NULL;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) e->k_tl4pg2[i][j] = all ? kernel_opt(e, pgn[i][j]) : NULL;
            e->k_tl4m[0] = m4 ? m6 : NULL, e->k_tl4m[1] = m4;
            e->k_tl4m8[0] = e->neo && m4 ? kernel_opt(e, "tmv_t13_n8_w8_r1_c1_s4") : NULL;
            e->k_tl4m8[1] = e->neo && m4 ? kernel_opt(e, "tmv_t13_n8_w8_r2_c1_s4") : NULL;
            say("27B: the prompt's products %s", e->k_tl4m8[0] || e->k_tl4m8[1] ? "8, 6 or 4 tokens a dispatch" :
                m4 ? "6 or 4 tokens a dispatch" :
                e->tl4m_off ? "3 tokens a dispatch (/data/garlic_lotes.txt)" : "3 tokens a dispatch");
        }
        const char* v = T27_TL4_VARIANT;
        e->tl4_waves = (uint32_t)atoi(v + 1);
        e->tl4_rpl = (uint32_t)atoi(strchr(v, 'r') + 1);
        if (!e->k_hq8 || !e->k_tsum || !e->tl4_waves || !e->tl4_rpl) return -1;
        if (e->act_f32) {   // (float activations: kernels-27b's t13 variants only)
            if (used[0]) {
                fail(e, "27B: float activations (/data/garlic_act.txt) need t13 codes; this model has t7");
                return -1;
            }
            if (!(e->k_hf32 = kernel(e, "had_f32"))) return -1;
            for (int f = 1; f < 5; f++)
                for (int n = 0; used[f] && n < 3; n++) {
                    char nm[40];
                    snprintf(nm, sizeof(nm), "tmv_%s_n%d_%s_f%s", t27_tl4_code[f], n + 1, T27_TL4_VARIANT,
                             t27_tl4_sc[f]);
                    if (!(e->k_tl4f[f][n] = kernel(e, nm))) return -1;
                }
            if (!(e->tf32 = calloc(e->n_tensors, 1))) return -1;
            uint32_t nf = 0;
            for (uint32_t i = 0; i < e->n_layers; i++) {
                uint32_t b = e->layer_base[i], full = e->full_mask >> i & 1;
                if (full && (e->act_f32 & 1)) e->tf32[b + 4] = 1;
                if (!full && (e->act_f32 & 2)) e->tf32[b + 2] = 1;
            }
            for (uint32_t i = 0; i < e->n_tensors; i++) {
                if ((e->act_f32 & 4) && e->t[i].fmt >= 16 && e->t[i].fmt <= 20) e->tf32[i] = 1;
                nf += e->tf32[i];
            }
            say("27B: float activations in %u products (%s)", nf,
                e->act_f32 & 4 ? "all" : e->act_f32 & 2 ? "wqkv and w_in" : "wqkv");
        }
    }
    e->k_had = kernel(e, "hadamard_rows");
    e->k_mvh = kernel(e, "mv_f16_rows");
    e->k_mvb = kernel(e, "mv_i8_rows");
    e->k_probe = kernel(e, "probe_check");
    e->k_delta_h = kernel(e, "delta_step_h");
    e->k_deltar_h = kernel(e, "delta_rows_h");
    e->k_deltar_wy_h = kernel_opt(e, "delta_wy_rows_h");
    e->k_deltar_wy_q8 = kernel_opt(e, "delta_wy_rows_q8");
    if (e->state8 && (!(e->k_delta_q8 = kernel(e, "delta_step_q8")) || !(e->k_deltar_q8 = kernel(e, "delta_rows_q8"))))
        return -1;
    e->k_tmm = kernel_opt(e, T27_MM);
    if (!e->k_tmm) e->k_tmm = kernel(e, T27_MM_REF);
    if (!e->k_had || !e->k_mvh || !e->k_mvb || !e->k_probe || !e->k_delta_h || !e->k_deltar_h || !e->k_tmm) return -1;
    say("27B: ternary products %s%s", e->k_tmm->name, strcmp(e->k_tmm->name, T27_MM) ? " (the reference kernel)" : "");
    return 0;
}

// The sign vector of an input width (GPU address), 0 if the model has none for it.
static uint64_t t27_signs(Engine* e, uint32_t width) {
    for (int i = 0; i < e->n_signs; i++)
        if (e->sign_w[i] == width) return e->had_signs + (uint64_t)e->sign_off[i] * 4;
    return 0;
}

#define T27_BASE_GROUPS 36
#define T27_NEO_GROUPS 72
#define T27_MAX_SPLIT 8

// Target two groups per CU, capping the number of parts added by tern_sum.
static uint32_t t27_split(uint32_t groups, int neo) {
    uint32_t target = neo ? T27_NEO_GROUPS : T27_BASE_GROUPS;
    if (groups >= target) return 1;
    uint32_t s = (target + groups - 1) / groups;
    return s > T27_MAX_SPLIT ? T27_MAX_SPLIT : s;
}

static uint64_t t27_yp27_bytes(const Engine* e) {
    // The widest Neo kernel covers 1024 rows per group; include DeltaNet's extra output pitch.
    uint32_t cutoff = e->neo ? T27_NEO_GROUPS * 1024 : T27_BASE_GROUPS * 512;
    uint32_t ld = 0;
    for (uint32_t i = 0; i < e->n_tensors; i++) {
        const Tensor* t = &e->t[i];
        if (t->fmt < 16 || t->fmt > 20 || t->rows >= cutoff) continue;
        uint32_t r = t->rows + (e->gdn_n > 10 ? 2 * e->n_vh : 0);
        if (r > ld) ld = r;
    }
    uint32_t nt = e->neo ? (e->k_tl4m8[0] || e->k_tl4m8[1] ? 8 : e->k_tl4m[0] ? 6 : 3) : 3;
    return (uint64_t)T27_MAX_SPLIT * nt * ld * sizeof(float);
}

static const char* const t27_vnames[T27_NV] = {"w8_x", "w4_x", "w8_pg", "w4_pg"};
static const uint32_t t27_vwaves[T27_NV] = {8, 4, 8, 4};

static const GpuKernel* t27_decode_kernel(const Engine* e, uint32_t nt, int v) {
    if (nt < 1 || nt > 3 || v < 0 || v >= T27_NV) return NULL;
    if (v == 0) return e->k_tl4x[nt - 1];
    if (v == 1) return e->k_tl4x4[nt - 1];
    if (nt == 1) return e->k_tl4pg[v - 2];
    return e->k_tl4pg2[nt - 2][v - 2];
}

// Whether `split` is valid for fmt 20 decode of `nt` (1..3) tokens on (K, ldy) with `groups_k` row groups.
static int t27_split_ok(const Engine* e, uint32_t K, uint32_t nt, uint32_t ldy, uint32_t groups_k, uint32_t split) {
    if (split < 1 || split > T27_MAX_SPLIT) return 0;
    if (split == 1) return 1;
    uint32_t cblk = nt == 1 ? 4 : 2, nch = (K >> 7) / cblk;
    if ((K & 127u) || ((K >> 7) % cblk) || split > nch) return 0;
    uint64_t yp_cap = e->yp27_bytes ? e->yp27_bytes : t27_yp27_bytes(e);
    if ((uint64_t)split * nt * ldy * sizeof(float) > yp_cap) return 0;
    if (groups_k * split > 512) return 0;
    return 1;
}

// Look up a tuned decode (variant, split) for fmt 20 shape (rows, cols) and nt in 1..3.
static int t27_tuned(const Engine* e, uint32_t rows, uint32_t cols, uint32_t nt, int* out_v, uint32_t* out_split) {
    if (nt < 1 || nt > 3) return 0;
    for (int i = 0; i < e->t27_n; i++) {
        if (e->t27_tab[i].rows == rows && e->t27_tab[i].cols == cols) {
            uint8_t s = e->t27_tab[i].split[nt - 1], v = e->t27_tab[i].v[nt - 1];
            if (s >= 1 && s <= T27_MAX_SPLIT && t27_decode_kernel(e, nt, v)) {
                *out_v = v;
                *out_split = s;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}

// Take the largest supported group up to g (8, 6 or 4), without leaving a lone token.
static uint32_t t27_take(uint32_t m, uint32_t g) {
    if (m <= 3) return m;
    if (g == 8) {
        if (m == 8 || m >= 10) return 8;
        g = 6;
    }
    if (m == g || m >= g + 2) return g;
    return m == 4 || m >= 6 ? 4 : 3;
}

// The tl4 layout (fmt 16..20): had_q8 turns the n rows of X into int8 per 128 columns, rotation and signs included
// (mode 0: no norm, no permutation), then tmv for up to 3 tokens a dispatch (the prompt: up to 8), rows ldy
// floats apart; split products write their parts to yp27 (same row pitch) and tern_sum adds them into Y. The last
// argument (srow: one float per row for 8-bit scales) is 0 with fp16 scales. With float activations for this tensor
// (tf32): had_f32 rotates X into
// xr (n rows of K floats) and the _f variant reads it instead of the int8 values. lm_head with groups on the disk
// leaves its rotated input in xr either way: t27_rare multiplies the rows it reads by it.
// rows: only the tensor's first `rows` rows (whole tiles; 0: all of them): the MTP head's drafts, from lm_head's most
// frequent rows (engine_spec27.inc). Only the grid shrinks to those rows' tiles: the kernel is still told the whole
// tensor's tiles, because that is where it finds the 16 multipliers of 4-bit scales (after every tile's rows); told
// the tiles of `rows`, it took 16 rows' largest scales for them.
// mode / nw / eps / xstride as had_q8 (shaders/tern.h): 0 plain (X rows of xstride floats, xstride = K), 1 with the
// rmsnorm of weights nw folded in (the rows of X are the UNNORMALIZED input), 2 with X the gate | up rows of the
// SiLU product. The fused modes write no float rows: only correct when nothing else reads them.
static void t27_tl4r_f(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy,
                       uint32_t rows, uint32_t mode, uint64_t nw, double eps, uint32_t xstride) {
    const Tensor* t = &e->t[idx];
    uint64_t w = W(e, idx), bits = 0;
    uint32_t R = rows && rows < t->rows ? rows : t->rows, all_tiles = (t->rows + 63) / 64;
    uint32_t K = t->cols, ntiles = (R + 63) / 64, per = 64 * e->tl4_waves * e->tl4_rpl;   // (ntiles: the grid's)
    uint32_t groups = (ntiles * 64 + per - 1) / per, base_split = t27_split(groups, 0);
    // (8-bit scales: a byte per (tile, block, row), then one float per row of the padded tiles; 4-bit: a nibble,
    // then the rows' largest and the 16 multipliers)
    uint64_t srow = t->fmt == 19 ? w + t->scales + (uint64_t)all_tiles * (K / 128) * 64
                  : t->fmt == 20 ? w + t->scales + (uint64_t)all_tiles * (K / 256) * 64 : 0;
    for (int i = 0; i < e->n_signs; i++)
        if (e->sign_w[i] == K) bits = e->had_bits + (uint64_t)e->sign_bits_off[i] * 4;
    int f32 = e->tf32 && e->tf32[idx];
    if (f32) {
        dispatch(e, e->k_hf32, args(e, "pppppuufu", X, nw, bits, (uint64_t)0, e->xr, K, mode, eps, xstride),
                 K / 1024 * n, 256);
    } else {
        dispatch(e, e->k_hq8,
                 args(e, "pppppppuufu", X, nw, bits, (uint64_t)0, e->q8, e->qdx, e->qxs, K, mode, eps, xstride),
                 K / 1024 * n, 256);
        if (idx == e->head_idx && e->n_groups)   // (the input of lm_head's rows on the disk, t27_rare)
            dispatch(e, e->k_had, args(e, "pppuuu", X, t27_signs(e, K), e->xr, K, K, K), K / 1024, 256);
    }
    // Keep high-occupancy n=6 (56 VGPRs) / n=4 (44 VGPRs) with base_split on Neo so split=1 matrices avoid k_tsum
    // overhead and benefit from dispatch_nobarrier (measured on PS4 Pro: n=8 r2 at 96 VGPRs + 72-group split regressed
    // cold prefill by ~3%).
    uint32_t g = 0, nt;
    if (!f32 && t->fmt == 20 && e->k_tl4x[0] && e->k_tl4m[0] && n >= 4)
        g = base_split <= 2 ? 6 : base_split <= 6 ? 4 : 0;
    uint32_t paired = g ? n - (n % 3 == 1) : 0;
    for (uint32_t t0 = 0; t0 < n; t0 += nt) {
        uint32_t waves = e->tl4_waves, rpl = e->tl4_rpl;
        nt = t0 < paired ? t27_take(paired - t0, g) : n - t0 < 3 ? n - t0 : 3;
        uint64_t y = Y + (uint64_t)t0 * ldy * 4;
        const GpuKernel* k = nt > 3 ? NULL : f32 ? e->k_tl4f[t->fmt - 16][nt - 1] : e->k_tl4[t->fmt - 16][nt - 1];
        uint32_t split = base_split;
        if (!f32 && t->fmt == 20 && e->k_tl4x[0]) {
            int tv = 0;
            uint32_t ts = 0;
            if (nt == 6) k = e->k_tl4m[0], waves = 16;
            else if (nt == 4) k = e->k_tl4m[1];
            else if (n <= 3 && t27_tuned(e, R, K, nt, &tv, &ts)) {
                k = t27_decode_kernel(e, nt, tv);
                waves = t27_vwaves[tv];
                split = ts;
            } else if (nt > 1) k = e->k_tl4x[nt - 1];
            else if (base_split >= 3 || (base_split == 2 && R < 16000)) k = e->k_tl4pg[1], waves = 4;   // (and qkv)
            else k = e->k_tl4pg[0];
        }
        uint32_t per_k = 64 * waves * rpl, groups_k = (ntiles * 64 + per_k - 1) / per_k;
        if (split > 1 && n <= 3) {
            uint64_t yp_cap = e->yp27_bytes ? e->yp27_bytes : t27_yp27_bytes(e);
            if ((uint64_t)split * nt * ldy * sizeof(float) > yp_cap) split = 1;
        }
        // Split chunks write their parts to the one scratch yp27 and tern_sum reads them, so they keep their
        // barriers (and the next chunk's parts may not overwrite yp27 before tern_sum ran). A split of 1 writes
        // only the chunk's own rows of Y, disjoint from every other chunk's: no barrier between the chunks, one
        // after the loop.
        if (split > 1) {
            dispatch(e, k,
                     args(e, "ppppppuuuuuup", w, w + t->scales, e->tl4_pat,
                          f32 ? e->xr + (uint64_t)t0 * K * 4 : e->q8 + (uint64_t)t0 * K,
                          f32 ? (uint64_t)0 : e->qdx + (uint64_t)t0 * (K / 128) * 4, e->yp27, K, R,
                          all_tiles, split, ldy, acc, srow),
                     groups_k * split, 64 * waves);
            dispatch(e, e->k_tsum, args(e, "ppuuuuu", e->yp27, y, R, nt, split, ldy, acc),
                     (nt * R + 255) / 256, 256);
        } else {
            dispatch_nobarrier(e, k,
                               args(e, "ppppppuuuuuup", w, w + t->scales, e->tl4_pat,
                                    f32 ? e->xr + (uint64_t)t0 * K * 4 : e->q8 + (uint64_t)t0 * K,
                                    f32 ? (uint64_t)0 : e->qdx + (uint64_t)t0 * (K / 128) * 4, y, K, R,
                                    all_tiles, split, ldy, acc, srow),
                               groups_k * split, 64 * waves);
        }
    }
    dispatch_barrier(e);   // one for all the chunks: whatever reads Y next needs every one of them done
}

static void t27_tl4r(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy,
                     uint32_t rows) {
    t27_tl4r_f(e, idx, X, Y, n, acc, ldy, rows, 0, (uint64_t)0, 0.0, e->t[idx].cols);
}

static void t27_tl4(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy) {
    t27_tl4r(e, idx, X, Y, n, acc, ldy, 0);
}

// Y (+)= W X for n rows of X (n <= pf_rows; ldx = the input's width), output rows of ldy floats.
static void t27_mm(Engine* e, uint32_t idx, uint64_t X, uint64_t Y, uint32_t n, uint32_t acc, uint32_t ldy) {
    const Tensor* t = &e->t[idx];
    if (t->fmt >= 16 && t->fmt <= 20) {
        t27_tl4(e, idx, X, Y, n, acc, ldy);
        return;
    }
    uint64_t w = W(e, idx);
    dispatch(e, e->k_had, args(e, "pppuuu", X, t27_signs(e, t->cols), e->xr, t->cols, t->cols, t->cols),
             n * (t->cols / e->had_block), 256);
    dispatch(e, e->k_tmm, args(e, "ppppuuuuuu", w, w + t->scales, e->xr, Y, t->cols, t->rows, n, acc, t->cols, ldy),
             t->rows / T27_ROWS_PER_GROUP * n, T27_THREADS);
}

// The small dense projections (alpha | beta of the Gated DeltaNet layers: fp16, or int8 with a scale per row).
static void t27_small(Engine* e, uint32_t idx, uint64_t X, uint32_t ldx, uint64_t Y, uint32_t ldy, uint32_t n) {
    const Tensor* t = &e->t[idx];
    uint64_t w = W(e, idx);
    if (t->fmt == 14)
        dispatch(e, e->k_mvb, args(e, "ppppuuuu", w, w + t->scales, X, Y, t->cols, t->rows, ldx, ldy), t->rows * n, 256);
    else
        dispatch(e, e->k_mvh, args(e, "pppuuuu", w, X, Y, t->cols, t->rows, ldx, ldy), t->rows * n, 256);
}

// One ternary block of 128 weights (the file's layout: 24 bytes of 5 trits, 2 of 4, fp16 scale) dotted with x[0..128).
static float t27_block_dot(const uint8_t* q, const float* x) {
    static const uint8_t pw[5] = {1, 3, 9, 27, 81};
    float s = 0.0f;
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 5; n++) s += (float)((int)((((q[m] * pw[n]) & 255) * 3) >> 8) - 1) * x[m + 16 * n];
    for (int m = 0; m < 8; m++)
        for (int n = 0; n < 5; n++) s += (float)((int)((((q[16 + m] * pw[n]) & 255) * 3) >> 8) - 1) * x[80 + m + 8 * n];
    for (int h = 0; h < 2; h++)
        for (int n = 0; n < 4; n++) s += (float)((int)((((q[24 + h] * pw[n]) & 255) * 3) >> 8) - 1) * x[120 + h + 2 * n];
    return s * half_to_float((uint16_t)(q[26] | q[27] << 8));
}

static void t27_block_values(const uint8_t* q, float* y) {
    static const uint8_t pw[5] = {1, 3, 9, 27, 81};
    float d = half_to_float((uint16_t)(q[26] | q[27] << 8));
    for (int m = 0; m < 16; m++)
        for (int n = 0; n < 5; n++) y[m + 16 * n] = (float)((int)((((q[m] * pw[n]) & 255) * 3) >> 8) - 1) * d;
    for (int m = 0; m < 8; m++)
        for (int n = 0; n < 5; n++) y[80 + m + 8 * n] = (float)((int)((((q[16 + m] * pw[n]) & 255) * 3) >> 8) - 1) * d;
    for (int h = 0; h < 2; h++)
        for (int n = 0; n < 4; n++) y[120 + h + 2 * n] = (float)((int)((((q[24 + h] * pw[n]) & 255) * 3) >> 8) - 1) * d;
}

// In place: x = H x per block of `block` values (normalized), H the Sylvester-Hadamard matrix.
static void t27_fwht(float* x, uint32_t n, uint32_t block) {
    float sc = 1.0f / sqrtf((float)block);
    for (uint32_t b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        for (uint32_t h = 1; h < block; h <<= 1)
            for (uint32_t i = 0; i < block; i += 2 * h)
                for (uint32_t j = i; j < i + h; j++) {
                    float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (uint32_t i = 0; i < block; i++) v[i] *= sc;
    }
}

#define T27_ROW_BYTES(cols) ((cols) / 128 * 28)

// The embedding row of token tok (fmt 10: the file's rows, rotated): read (cached as fetch_row does), the values,
// then h = D (H z) into dst.
static int t27_fetch_row(Engine* e, uint32_t tok, float* dst) {
    const Tensor* t = &e->t[0];
    uint32_t cols = t->cols, rb = T27_ROW_BYTES(cols), slot = tok & e->row_mask;
    uint8_t* row = e->row_cache + (size_t)slot * rb;
    if (e->row_tag[slot] != (int32_t)tok) {
        if (pread(e->fd, row, rb, (off_t)(t->off + (uint64_t)tok * rb)) != (ssize_t)rb) {
            fail(e, "cannot read the embedding row of token %u", tok);
            return -1;
        }
        e->row_tag[slot] = (int32_t)tok;
    }
    float z[128];
    for (uint32_t b = 0; b < cols / 128; b++) {   // (dst is write-combined GPU memory: whole floats, in order)
        t27_block_values(row + b * 28, z);
        memcpy(e->emb_tmp + b * 128, z, sizeof(z));
    }
    t27_fwht(e->emb_tmp, cols, e->had_block);
    for (uint32_t i = 0; i < cols; i++) e->emb_tmp[i] *= e->cpu_signs[i];
    memcpy(dst, e->emb_tmp, cols * sizeof(float));
    return 0;
}

// After the weights are read: the CPU's copies (the 5120 signs of the embedding's width, the groups of lm_head's rows
// on the disk) and the buffers of the rotation and of the probe check. 0 = ready.
static int t27_setup(Engine* e) {
    uint32_t H = e->hidden;
    const Tensor* sg = &e->t[e->t27_extra + 0];
    // the sign vectors: rows = how many, cols = their total length; the widths in the record's scales field, 16 bits
    // each (at most 4)
    e->had_signs = W(e, e->t27_extra + 0);
    e->n_signs = 0;
    for (uint32_t i = 0, off = 0; i < sg->rows && i < 4; i++) {
        uint32_t w = (uint32_t)(sg->scales >> (16 * i)) & 0xFFFF;
        e->sign_w[e->n_signs] = w, e->sign_off[e->n_signs] = off, e->n_signs++;
        off += w;
    }
    uint64_t s5 = t27_signs(e, H);
    e->cpu_signs = malloc(H * sizeof(float));
    e->emb_tmp = malloc(H * sizeof(float));
    if (!s5 || !e->cpu_signs || !e->emb_tmp) {
        fail(e, "27B: no sign vector for the width %u", H);
        return -1;
    }
    memcpy(e->cpu_signs, (const void*)(uintptr_t)s5, H * sizeof(float));
    if (e->tl4_pat) {   // kernels-27b's tables: pattern e = the trits t_k with e = sum (t_k + 1) 3^k (pc/tern.py)
        int32_t* p = (int32_t*)(uintptr_t)e->tl4_pat;
        for (int c = 0, k; c < 81; c++)
            for (k = 0; k < 4; k++) p[4 * c + k] = (c / (k == 0 ? 1 : k == 1 ? 3 : k == 2 ? 9 : 27)) % 3 - 1;
        uint32_t* bits = (uint32_t*)(uintptr_t)e->had_bits;   // and the signs as bits (bit set = -1)
        const float* all = (const float*)(uintptr_t)e->had_signs;
        for (int i = 0, o = 0; i < e->n_signs; i++) {
            e->sign_bits_off[i] = (uint32_t)o;
            for (uint32_t w = 0; w < e->sign_w[i] / 32; w++) {
                uint32_t v = 0;
                for (int j = 0; j < 32; j++) v |= (all[e->sign_off[i] + w * 32 + j] < 0.0f ? 1u : 0u) << j;
                bits[o + w] = v;
            }
            o += e->sign_w[i] / 32;
        }
    }
    for (uint32_t i = 0; i < e->n_tensors; i++)
        if ((e->t[i].fmt == 9 || (e->t[i].fmt >= 16 && e->t[i].fmt <= 20)) &&
            (!t27_signs(e, e->t[i].cols) || e->t[i].cols % e->had_block || e->t[i].rows % 64)) {
            fail(e, "27B: tensor %u (%u x %u) has no rotation for its width", i, e->t[i].rows, e->t[i].cols);
            return -1;
        }
    // lm_head: head_res resident rows, n_groups probes; the rest on the disk
    const Tensor* rare = &e->t[e->t27_extra + 2];
    const Tensor* grp = &e->t[e->t27_extra + 3];
    e->probe_margin = W(e, e->t27_extra + 1);
    e->rare_rows = e->whole ? 0 : rare->rows;   // (the whole model: lm_head whole in GPU memory, none on the disk)
    if (e->n_groups) {
        e->group_first = malloc((e->n_groups + 1) * sizeof(uint32_t));
        if (!e->group_first || pread(e->fd, e->group_first, (e->n_groups + 1) * 4, (off_t)grp->off) !=
                                   (ssize_t)((e->n_groups + 1) * 4) || e->group_first[e->n_groups] != e->rare_rows) {
            fail(e, "27B: cannot read lm_head's groups");
            return -1;
        }
        uint32_t most = 0;
        for (uint32_t g = 0; g < e->n_groups; g++)
            if (e->group_first[g + 1] - e->group_first[g] > most) most = e->group_first[g + 1] - e->group_first[g];
        e->rare_buf = malloc((size_t)most * T27_ROW_BYTES(H));
        e->rare_logit = malloc((size_t)e->rare_rows * sizeof(float));
        e->res_logit = malloc((size_t)e->head_res * sizeof(float));
        e->xr_cpu = malloc(H * sizeof(float));
        if (!e->rare_buf || !e->rare_logit || !e->res_logit || !e->xr_cpu) {
            fail(e, "27B: no memory for lm_head's check");
            return -1;
        }
    }
    say("27B: lm_head %u rows in GPU memory + %u probes, %u rows on the disk; %d sign vectors; DeltaNet state %s",
        e->head_res, e->n_groups, e->rare_rows, e->n_signs, e->state8 ? "int8" : e->state16 ? "fp16" : "fp32");
    return 0;
}

// shaders/common.h hash32, on the CPU: the noise sample() adds to each row
static uint32_t hash32_cpu(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static float t27_gumbel(uint32_t seed, uint32_t row, float v, float inv_temp) {
    if (inv_temp <= 0.0f) return v;
    uint32_t salt = hash32_cpu(seed);
    float u = ((float)(hash32_cpu(salt ^ row) >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float LN2 = 0.69314718f;
    return v * inv_temp - log2f(-log2f(u) * LN2) * LN2;
}

// After the submission that sampled (engine_run): the groups probe_check flagged are read and multiplied, and the
// draw is made again over them. Changes e->last_row when a row on the disk wins.
static int t27_rare(Engine* e, float inv_temp, uint32_t seed, float min_gap) {
    if (!e->n_groups) return 0;
    volatile uint32_t* out = (volatile uint32_t*)(uintptr_t)e->probe_out;
    uint32_t cnt = out[0];
    union { uint32_t u; float f; } top = {out[1]}, best = {out[3]};
    if (!cnt) return 0;
    double t0 = (double)sceKernelReadTsc() / e->tsc_freq;
    uint32_t H = e->hidden, rb = T27_ROW_BYTES(H), groups[T27_PROBE_MAX];
    int all = cnt > T27_PROBE_MAX;
    for (uint32_t i = 0; i < cnt && i < T27_PROBE_MAX; i++) groups[i] = out[4 + i];
    memcpy(e->xr_cpu, (const void*)(uintptr_t)e->xr, H * sizeof(float));   // lm_head's rotated input
    float rare_top = -3.0e38f;
    uint32_t ng = all ? e->n_groups : cnt, nread = 0;
    for (uint32_t i = 0; i < ng; i++) {
        uint32_t g = all ? i : groups[i], r0 = e->group_first[g], nr = e->group_first[g + 1] - r0;
        if (pread(e->fd, e->rare_buf, (size_t)nr * rb, (off_t)(e->t[e->t27_extra + 2].off + (uint64_t)r0 * rb)) !=
            (ssize_t)((size_t)nr * rb)) {
            fail(e, "cannot read lm_head's rows %u..%u", r0, r0 + nr);
            return -1;
        }
        nread += nr;
        for (uint32_t r = 0; r < nr; r++) {
            float s = 0.0f;
            for (uint32_t b = 0; b < H / 128; b++) s += t27_block_dot(e->rare_buf + (size_t)r * rb + b * 28, e->xr_cpu + b * 128);
            e->rare_logit[r0 + r] = s;
            if (s > rare_top) rare_top = s;
        }
    }
    uint32_t pick = e->last_row;
    float pick_v = best.f;
    if (rare_top > top.f) {
        // a row on the disk is above every resident one: the min-p floor moves up, so the resident draw is made again
        float floor_ = rare_top - min_gap;
        const volatile float* lg = (const volatile float*)(uintptr_t)e->logits;
        for (uint32_t r = 0; r < e->head_res; r++) e->res_logit[r] = lg[r];
        pick_v = -3.0e38f;
        for (uint32_t r = 0; r < e->head_res; r++) {
            float v = e->res_logit[r];
            if (inv_temp > 0.0f && v < floor_) continue;
            v = t27_gumbel(seed, r, v, inv_temp);
            if (v > pick_v) pick_v = v, pick = r;
        }
        top.f = rare_top;
    }
    float floor_ = top.f - min_gap;
    for (uint32_t i = 0; i < ng; i++) {
        uint32_t g = all ? i : groups[i];
        for (uint32_t k = e->group_first[g]; k < e->group_first[g + 1]; k++) {
            float v = e->rare_logit[k];
            if (inv_temp > 0.0f && v < floor_) continue;
            if (inv_temp <= 0.0f && v < top.f) continue;
            v = t27_gumbel(seed, e->head_res + k, v, inv_temp);
            if (v > pick_v) pick_v = v, pick = e->head_res + k;   // (ties: the lower row, as sample())
        }
    }
    e->n_rare_checks++;
    e->n_rare_rows_read += nread;
    if (pick >= e->head_res) e->n_rare_hits++;
    e->s_rare += (double)sceKernelReadTsc() / e->tsc_freq - t0;
    e->last_row = pick;
    return 0;
}
