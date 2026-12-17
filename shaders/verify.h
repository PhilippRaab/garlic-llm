// ---- Faster verification for the speculative decoding (chat/engine_spec.inc) -------------------------------------
// Included by chat_lab.cl after spec.h. The same arithmetic as the kernels they replace, in fewer and wider
// dispatches:
// 1. Sampling over the logits (spec_accept, draft_sample) ran in one group of 256 threads that read every logit row
//    several times. Now rows_pmax and rows_cand find, in parallel, each row's top logit and its candidates (the
//    tokens within min_gap of the top: the only ones Garlic's sampling can draw), listed in increasing order; then
//    one group runs the same decisions over those few. Every sum is taken in the order row_stats takes it (thread t:
//    the tokens t, t + 256, ... in increasing order, then group_sum), and a row with more candidates than its lists
//    hold is read whole as before.
// 2. rmsnorm / SiLU / output gate fused with quant_x8: the int8 activations of the next product come out directly.
// 3. The DeltaNet commit of all layers in two dispatches (the state update only: nobody reads its output).
// 4. Attention for all the verified rows at once (attn_tq.h *_rows).
// 5. The delta rule of the verification in twice the groups (delta_rows_vs + gnorm_q8).

// Candidate lists, one "slot" per logits row: L rows 0..K in slots 0..K, Q rows in slots K + 1.., the draft's row in
// slot CB_DRAFT. Chunks of 4096 logits; per chunk at most 64 candidates (more: the row is read whole).
#define CB_CHUNK 4096
#define CB_CHUNKS 64            // 64 * 4096 >= 248070 (the 9B's vocabulary)
#define CB_PER 64               // candidates kept per chunk
#define CB_SLOTS 12
#define CB_DRAFT 11
#define CB_PMAX 0                               // float [slot][chunk]: the chunk's top logit
#define CB_CNT (CB_SLOTS * CB_CHUNKS)           // uint [slot][chunk]: its candidates (> CB_PER: too many)
#define CB_TOP (2 * CB_SLOTS * CB_CHUNKS)       // float [slot]: the row's top logit
#define CB_CAND (2 * CB_SLOTS * CB_CHUNKS + 64) // uint [slot][chunk][CB_PER]: their indices, increasing
#define CB_WORDS (CB_CAND + CB_SLOTS * CB_CHUNKS * CB_PER)

// Group g of rows_pmax / rows_cand: nl L rows (ldl apart, nv logits each) then nq_rows Q rows (ldq apart, nq each),
// ceil(n / 4096) groups per row. -> the row's logits, its length, chunk, slot (row0 + row), chunks in the row.
static global const float* cb_row(global const float* L, uint ldl, uint nv, uint nl, global const float* Q, uint ldq,
                                  uint nq, uint row0, uint g, uint* n, uint* c, uint* slot, uint* nch) {
    uint cl = (nv + CB_CHUNK - 1) / CB_CHUNK, cq = (nq + CB_CHUNK - 1) / CB_CHUNK;
    if (g < nl * cl) {
        *n = nv, *c = g % cl, *slot = row0 + g / cl, *nch = cl;
        return L + (ulong)(g / cl) * ldl;
    }
    g -= nl * cl;
    *n = nq, *c = g % cq, *slot = row0 + nl + g / cq, *nch = cq;
    return Q + (ulong)(g / cq) * ldq;
}

// The top logit of every chunk. gate (may be 0): nothing when *gate != 0.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rows_pmax(global const float* L, uint ldl, uint nv, uint nl, global const float* Q, uint ldq, uint nq,
               uint nq_rows, uint row0, global uint* cb, global const uint* gate) {
    local float red[256];
    if (gate && *gate) return;
    uint n, c, slot, nch;
    global const float* l = cb_row(L, ldl, nv, nl, Q, ldq, nq, row0, GID, &n, &c, &slot, &nch);
    uint i0 = c * CB_CHUNK + LID * 16;
    float m = -3.0e38f;
    for (uint k = 0; k < 16; k++)
        if (i0 + k < n) m = __builtin_fmaxf(m, l[i0 + k]);
    m = group_max(red, m);
    if (LID == 0) ((global float*)cb)[CB_PMAX + slot * CB_CHUNKS + c] = m;
}

// The candidates of every chunk (logit >= top - min_gap; greedy: min_gap 0, the top's ties), in increasing order.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rows_cand(global const float* L, uint ldl, uint nv, uint nl, global const float* Q, uint ldq, uint nq,
               uint nq_rows, uint row0, float min_gap, global uint* cb, global const uint* gate) {
    local float red[256];
    local uint pre[256];
    if (gate && *gate) return;
    uint n, c, slot, nch, t = LID;
    global const float* l = cb_row(L, ldl, nv, nl, Q, ldq, nq, row0, GID, &n, &c, &slot, &nch);
    global float* cbf = (global float*)cb;
    float m = t < nch ? cbf[CB_PMAX + slot * CB_CHUNKS + t] : -3.0e38f;
    float top = group_max(red, m);
    float lim = top - min_gap;
    uint i0 = c * CB_CHUNK + t * 16, flags = 0, cnt = 0;
    for (uint k = 0; k < 16; k++)
        if (i0 + k < n && l[i0 + k] >= lim) flags |= 1u << k, cnt++;
    // exclusive prefix sum of the counts (thread order = index order)
    pre[t] = cnt;
    BARRIER();
    for (uint s = 1; s < 256; s <<= 1) {
        uint v = t >= s ? pre[t - s] : 0u;
        BARRIER();
        pre[t] += v;
        BARRIER();
    }
    uint total = pre[255], off = pre[t] - cnt;
    global uint* out = cb + CB_CAND + (slot * CB_CHUNKS + c) * CB_PER;
    if (total <= CB_PER)
        for (uint k = 0; k < 16; k++)
            if (flags >> k & 1) out[off++] = i0 + k;
    if (t == 0) {
        cb[CB_CNT + slot * CB_CHUNKS + c] = total;
        if (c == 0) cbf[CB_TOP + slot] = top;
    }
}

// The row's statistics as row_stats (spec.h) computes them, from its candidates; a row with too many: row_stats.
// Returns 1 when the candidate lists hold the row (the other helpers below may use them).
static int cand_stats(local float* red, global const float* l, uint n, global const uint* cb, uint slot,
                      float inv_temp, float min_gap, float* top, float* z) {
    uint nch = (n + CB_CHUNK - 1) / CB_CHUNK, t = LID;
    global const uint* cnt = cb + CB_CNT + slot * CB_CHUNKS;
    int ok = 1;
    for (uint c = 0; c < nch; c++) ok &= cnt[c] <= CB_PER;
    if (!ok) {
        row_stats(red, l, n, inv_temp, min_gap, top, z);
        return 0;
    }
    float m = ((global const float*)cb)[CB_TOP + slot];
    float s = 0.0f;
    if (inv_temp > 0.0f)
        for (uint c = 0; c < nch; c++) {
            global const uint* cl = cb + CB_CAND + (slot * CB_CHUNKS + c) * CB_PER;
            for (uint j = 0, k = cnt[c]; j < k; j++) {
                uint i = cl[j];
                if ((i & 255u) == t) s += exp_((l[i] - m) * inv_temp);
            }
        }
    s = group_sum(red, s);
    *top = m;
    *z = inv_temp > 0.0f ? s : 1.0f;
    return 1;
}

// Thread t's best of a Gumbel-max draw over the tokens within min_gap of the top (greedy: the first largest), as the
// loops of draft_sample / spec_accept compute it: over the candidates of thread t's tokens when `ok`, else every one.
static void gumbel_best(global const float* l, uint n, global const uint* cb, uint slot, int ok, float top,
                        float inv_temp, float min_gap, uint salt, float* best_, uint* idx_) {
    const float LN2 = 0.69314718f;
    uint t = LID, idx = 0;
    float best = -3.0e38f;
    if (ok) {
        uint nch = (n + CB_CHUNK - 1) / CB_CHUNK;
        global const uint* cnt = cb + CB_CNT + slot * CB_CHUNKS;
        for (uint c = 0; c < nch; c++) {
            global const uint* cl = cb + CB_CAND + (slot * CB_CHUNKS + c) * CB_PER;
            for (uint j = 0, k = cnt[c]; j < k; j++) {
                uint i = cl[j];
                if ((i & 255u) != t) continue;
                float v = l[i];
                if (inv_temp > 0.0f) {
                    float u = uniform01(salt, i);
                    v = v * inv_temp - __builtin_log2f(-__builtin_log2f(u) * LN2) * LN2;
                }
                if (v > best) best = v, idx = i;
            }
        }
    } else {
        for (uint i = t; i < n; i += 256) {
            float v = l[i];
            if (inv_temp > 0.0f) {
                if (v < top - min_gap) continue;
                float u = uniform01(salt, i);
                v = v * inv_temp - __builtin_log2f(-__builtin_log2f(u) * LN2) * LN2;
            }
            if (v > best) best = v, idx = i;
        }
    }
    *best_ = best, *idx_ = idx;
}

// draft_sample (spec.h) after rows_pmax / rows_cand over its row (slot CB_DRAFT).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void draft_sample_c(global const float* restrict q, uint n, float inv_temp, uint seed, uint k, float min_gap,
                    float theta, global uint* st, global const uint* cb) {
    local float red[256];
    local float bv[256];
    local uint bi[256];
    if (st[ST_STOP]) return;
    float top, z;
    int ok = cand_stats(red, q, n, cb, CB_DRAFT, inv_temp, min_gap, &top, &z);
    uint t = LID, salt = hash32(seed ^ 0x51ED270Bu ^ (k * 0x9E3779B9u));
    float best;
    uint idx;
    gumbel_best(q, n, cb, CB_DRAFT, ok, top, inv_temp, min_gap, salt, &best, &idx);
    uint r = draw(bv, bi, best, idx);
    if (t == 0) {
        if (1.0f / z < theta) {
            st[ST_STOP] = 1;
        } else {
            st[ST_D + k] = r;
            st[ST_K] = k + 1;
        }
    }
}

// spec_accept (spec.h) after rows_pmax / rows_cand over L rows 0..K (slots 0..K) and Q rows 0..K-1 (slots K+1..).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void spec_accept_c(global const float* restrict L, uint ldl, uint nv, global const float* restrict Q, uint ldq,
                   uint nq, float inv_temp, uint seed, float min_gap, global uint* st, global const uint* cb) {
    local float red[256];
    local float bv[256];
    local uint bi[256];
    local float pq[2];
    uint t = LID, K = st[ST_K], j = 0, next = NO_TOKEN, rej = K + 1;
    uint salt = hash32(seed ^ 0xACCE97EDu);
    const float LN2 = 0.69314718f;
    for (uint i = 0; i < K; i++) {
        global const float* l = L + (ulong)i * ldl;
        global const float* qq = Q + (ulong)i * ldq;
        float tp, zp, tq, zq;
        int okl = cand_stats(red, l, nv, cb, i, inv_temp, min_gap, &tp, &zp);
        cand_stats(red, qq, nq, cb, K + 1 + i, inv_temp, min_gap, &tq, &zq);
        uint d = st[ST_D + i];
        if (t == 0) {
            pq[0] = row_p(l[d], tp, zp, inv_temp, min_gap);
            pq[1] = row_p(qq[d], tq, zq, inv_temp, min_gap);
        }
        BARRIER();
        float p = pq[0], qd = pq[1];
        BARRIER();
        int ok;
        if (inv_temp > 0.0f) ok = qd > 0.0f && uniform01(salt, i) * qd < p;   // u < p / q
        else ok = p > 0.0f;                                                  // greedy: d is the target's argmax
        if (inv_temp <= 0.0f && ok) {   // (ties: the target's own first argmax, as `sample` picks it)
            float best;
            uint idx;
            gumbel_best(l, nv, cb, i, okl, tp, 0.0f, 0.0f, 0u, &best, &idx);
            ok = draw(bv, bi, best, idx) == d;
        }
        if (ok) {
            int stop = 0;
            for (uint s = 0; s < 4; s++) stop |= st[ST_STOPROWS + s] == d;
            if (stop) {   // the turn (or the reasoning) ends here: d is the next token, not a committed one
                next = d;
                rej = i + 1;
                break;
            }
            j++;
            continue;
        }
        // refused: draw from max(0, p - q), q = 0 past the draft's rows. p > 0 only for the target's candidates.
        uint salt2 = hash32(salt ^ (0x7F4A7C15u * (i + 1)));
        float best = -3.0e38f;
        uint idx = 0;
        if (inv_temp <= 0.0f) {
            gumbel_best(l, nv, cb, i, okl, tp, 0.0f, 0.0f, 0u, &best, &idx);
        } else if (okl) {
            uint nch = (nv + CB_CHUNK - 1) / CB_CHUNK;
            global const uint* cnt = cb + CB_CNT + i * CB_CHUNKS;
            for (uint c = 0; c < nch; c++) {
                global const uint* cl = cb + CB_CAND + (i * CB_CHUNKS + c) * CB_PER;
                for (uint jj = 0, kk = cnt[c]; jj < kk; jj++) {
                    uint r = cl[jj];
                    if ((r & 255u) != t) continue;
                    float pr = row_p(l[r], tp, zp, inv_temp, min_gap);
                    float qr = r < nq ? row_p(qq[r], tq, zq, inv_temp, min_gap) : 0.0f;
                    float wgt = pr - qr;
                    if (!(wgt > 0.0f)) continue;
                    float u = uniform01(salt2, r);
                    float v = __builtin_log2f(wgt) * LN2 - __builtin_log2f(-__builtin_log2f(u) * LN2) * LN2;
                    if (v > best) best = v, idx = r;
                }
            }
        } else {
            for (uint r = t; r < nv; r += 256) {
                float pr = row_p(l[r], tp, zp, inv_temp, min_gap);
                float qr = r < nq ? row_p(qq[r], tq, zq, inv_temp, min_gap) : 0.0f;
                float wgt = pr - qr;
                if (!(wgt > 0.0f)) continue;
                float u = uniform01(salt2, r);
                float v = __builtin_log2f(wgt) * LN2 - __builtin_log2f(-__builtin_log2f(u) * LN2) * LN2;
                if (v > best) best = v, idx = r;
            }
        }
        next = draw(bv, bi, best, idx);
        rej = i + 1;
        break;
    }
    if (next == NO_TOKEN) {   // every draft kept: the token after them, from p_{K+1}
        global const float* l = L + (ulong)K * ldl;
        float tp, zp, best;
        uint idx;
        int okl = cand_stats(red, l, nv, cb, K, inv_temp, min_gap, &tp, &zp);
        gumbel_best(l, nv, cb, K, okl, tp, inv_temp, min_gap, hash32(salt ^ 0xB0E5u), &best, &idx);
        next = draw(bv, bi, best, idx);
    }
    if (t == 0) {
        st[ST_J] = j;
        st[ST_NEXT] = next;
        st[ST_COMMIT] = j + 1;
        st[ST_REJ] = rej;
    }
}

// ---- 2. norms and activations straight to int8 (quant_x8's blocks of 32) -----------------------------------------
// One block's int8 form, as quant_x8 computes it: v[0..15] here and the other 16 in the thread LID ^ 1 (which runs
// this with the same `blk`); the even thread writes the block's scale and start value.
static void q8_half(local float* mx, local int* sm, const float* v, global int* x8, global float* dx, global int* init,
                    ulong i0, ulong blk) {
    uint t = LID;
    float m = 0.0f;
    for (uint k = 0; k < 16; k++) m = __builtin_fmaxf(m, __builtin_fabsf(v[k]));
    mx[t] = m;
    BARRIER();
    m = __builtin_fmaxf(m, mx[t ^ 1u]);
    float d = m / 127.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
    int s = 0;
    for (uint k = 0; k < 16; k++) {
        int q = (int)__builtin_rintf(v[k] * inv);
        x8[i0 + k] = q;
        s += q;
    }
    sm[t] = s;
    BARRIER();
    s += sm[t ^ 1u];
    if (!(t & 1u)) {
        dx[blk] = d;
        init[blk] = -8 * s * 65537;
    }
    BARRIER();
}

// rmsnorm_rows (prefill.h) of row GID (n a multiple of 4096) and its int8 form; out (may be 0) gets the floats.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rmsnorm_q8_rows(global const float* x, global const float* w, global float* out, uint n, float eps,
                     global int* x8, global float* dx, global int* init) {
    local float red[256];
    local float mx[256];
    local int sm[256];
    x += (ulong)GID * n;
    float ss = 0.0f;
    for (uint i = LID; i < n; i += 256) ss += x[i] * x[i];
    float r = rsq(group_sum(red, ss) / (float)n + eps);
    for (uint base = 0; base < n; base += 4096) {
        uint i0 = base + LID * 16;
        float v[16];
        for (uint k = 0; k < 16; k++) v[k] = x[i0 + k] * r * w[i0 + k];
        if (out)
            for (uint k = 0; k < 16; k++) out[(ulong)GID * n + i0 + k] = v[k];
        ulong g0 = (ulong)GID * n + i0;
        q8_half(mx, sm, v, x8, dx, init, g0, g0 / 32);
    }
}

// One block's int8 form from 8 threads of 4 values each (lanes 8 m .. 8 m + 7 of the group), as quant_x8 computes it.
static void q8_eighth(local float* mx, local int* sm, const float* v, global int* x8, global float* dx, global int* init,
                      ulong i0) {
    uint t = LID, b0 = t & ~7u;
    float m = 0.0f;
    for (uint k = 0; k < 4; k++) m = __builtin_fmaxf(m, __builtin_fabsf(v[k]));
    mx[t] = m;
    BARRIER();
    for (uint k = 0; k < 8; k++) m = __builtin_fmaxf(m, mx[b0 + k]);
    float d = m / 127.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
    int s = 0;
    for (uint k = 0; k < 4; k++) {
        int q = (int)__builtin_rintf(v[k] * inv);
        x8[i0 + k] = q;
        s += q;
    }
    sm[t] = s;
    BARRIER();
    if (!(t & 7u)) {
        s = 0;
        for (uint k = 0; k < 8; k++) s += sm[b0 + k];
        dx[i0 / 32] = d;
        init[i0 / 32] = -8 * s * 65537;
    }
}

// silu_mul_rows (prefill.h) straight to int8: h[v][j] = silu(gu[v][j]) * gu[v][n + j], n a multiple of 32;
// thread i: elements 4 i .. 4 i + 3 of the rows x n values (rows * n / 4 threads, a multiple of 256).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void silu_q8_rows(global const float* gu, uint n, global int* x8, global float* dx, global int* init) {
    local float mx[256];
    local int sm[256];
    ulong i0 = ((ulong)GID * 256 + LID) * 4;
    uint v = (uint)(i0 / n), j0 = (uint)(i0 - (ulong)v * n);
    global const float* r = gu + (ulong)v * 2 * n;
    float h[4];
    for (uint k = 0; k < 4; k++) {
        float g = r[j0 + k];
        h[k] = g / (1.0f + exp_(-g)) * r[n + j0 + k];
    }
    q8_eighth(mx, sm, h, x8, dx, init, i0);
}

// mul_sigmoid_rows (prefill.h) straight to int8: x[v][j] / (1 + exp(-g[v * ldg + j])), rows of n (x is not written);
// 4 elements per thread as silu_q8_rows.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void sig_q8_rows(global const float* x, global const float* g, uint n, uint ldg, global int* x8, global float* dx,
                 global int* init) {
    local float mx[256];
    local int sm[256];
    ulong i0 = ((ulong)GID * 256 + LID) * 4;
    uint v = (uint)(i0 / n), j0 = (uint)(i0 - (ulong)v * n);
    float h[4];
    for (uint k = 0; k < 4; k++) h[k] = x[i0 + k] / (1.0f + exp_(-g[(ulong)v * ldg + j0 + k]));
    q8_eighth(mx, sm, h, x8, dx, init, i0);
}

// ---- 3. the DeltaNet commit of every layer at once ---------------------------------------------------------------
// tab: per DeltaNet layer 4 pointers (ulong): conv state, S_all, A, dt_bias. raw / xs: the layers' blocks of the
// verification, raw_step / xs_step floats apart. *count: the tokens kept (spec_accept).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void conv_commit_all(global const ulong* tab, global const float* raw, uint raw_step, uint n, uint gpl,
                     global const uint* count) {
    uint li = GID / gpl, c = (GID % gpl) * 256 + LID;
    if (c >= n) return;
    global float* s = (global float*)tab[li * 4] + 3 * (ulong)c;
    global const float* rw = raw + (ulong)li * raw_step;
    float s0 = s[0], s1 = s[1], s2 = s[2];
    uint m = *count;
    for (uint t = 0; t < m; t++) {
        s0 = s1;
        s1 = s2;
        s2 = rw[(ulong)t * n + c];
    }
    s[0] = s0;
    s[1] = s1;
    s[2] = s2;
}

// delta_rows_v (spec.h) as the commit runs it (out = 0, store), without the output nobody reads; group = layer
// GID / n_vh, head GID % n_vh.
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void delta_commit_all(global const ulong* tab, global const float* xs, uint xs_step, uint n_kh, uint n_vh, uint ldx,
                      global const uint* count) {
    local float qs[DK], ks[DK];
    local float red[256];
    uint li = GID / n_vh, h = GID % n_vh, t = LID, kh = h / (n_vh / n_kh);
    global const float* x = xs + (ulong)li * xs_step;
    global float* S_all = (global float*)tab[li * 4 + 1];
    global const float* A = (global const float*)tab[li * 4 + 2];
    global const float* dt_bias = (global const float*)tab[li * 4 + 3];
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint vi = t & 127, k0 = (t >> 7) * 64;
    uint rows = *count;
    global float* S = S_all + (ulong)h * DK * DV + (ulong)k0 * DV + vi;
    float st[64];
#pragma unroll
    for (uint i = 0; i < 64; i++) st[i] = S[(ulong)i * DV];
    float Ah = A[h], dth = dt_bias[h];
    for (uint r = 0; r < rows; r++) {
        global const float* xr = x + (ulong)r * ldx;
        global const float* vin = xr + 2 * kd + h * DV;
        float b = xr[2 * kd + 2 * vd + h], a = xr[2 * kd + 2 * vd + n_vh + h];

        float val = t < DK ? xr[kh * DK + t] : xr[kd + kh * DK + (t - DK)];
        red[t] = val * val;
        BARRIER();
        for (uint s = 64; s > 0; s >>= 1) {
            if ((t & 127) < s) red[t] += red[t + s];
            BARRIER();
        }
        float nrm = rsq(red[t & 128] + 1e-6f);
        if (t >= DK) ks[t - DK] = val * nrm;
        BARRIER();

        float beta = 1.0f / (1.0f + exp_(-b));
        float sp = a + dth;
        sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;   // softplus
        float decay = exp_(Ah * sp);

        float kv = 0.0f;
#pragma unroll
        for (uint i = 0; i < 64; i++) {
            st[i] = st[i] * decay;
            kv += st[i] * ks[k0 + i];
        }
        red[t] = kv;
        BARRIER();
        float delta = (vin[vi] - (red[vi] + red[vi + 128])) * beta;
        BARRIER();
#pragma unroll
        for (uint i = 0; i < 64; i++) st[i] += ks[k0 + i] * delta;
    }
#pragma unroll
    for (uint i = 0; i < 64; i++) S[(ulong)i * DV] = st[i];
}

// ---- 4. attention for all the verified rows at once ----------------------------------------------------------
// Copies of the three TurboQuant attention kernels of attn_tq.h (left untouched there), with the work of several
// rows in one dispatch: the same code per row, only the row, its position and where its partial results go come
// from the group index. The 9B's own sizes again: t3.cl, included after qwen35.cl, redefines them.
#pragma push_macro("MAX_SEQ")
#pragma push_macro("ROPE_DIM")
#pragma push_macro("HEAD_DIM")
#undef MAX_SEQ
#undef ROPE_DIM
#undef HEAD_DIM
#define MAX_SEQ QWEN35_MAX_SEQ
#define ROPE_DIM QWEN35_ROPE_DIM
#define HEAD_DIM TQ_D
static inline __attribute__((always_inline)) void qk_tq_rbody(local float* red, local float* hv, local uint* cd, uint g,
        global float* qkv, global const float* q_norm, global const float* k_norm, global const float* rope,
        global uint* kcache, global uchar* vcache, global const float* restrict tq, uint pos, uint n_heads, uint n_kv,
        float eps, ulong split) {
    global const uint* restrict sign = (global const uint*)tq + 32;
    uint j = LID, lp = pos % TQ_SEQ;   // position within its block of the cache
    kcache = (global uint*)TQ_AT(kcache, pos);
    vcache = (global uchar*)TQ_AT(vcache, pos);
    float x[4];
    int is_v = g >= n_heads + n_kv;
    global float* h = qkv + g * TQ_D;
    float ss = 0.0f;
    for (uint m = 0; m < 4; m++) {
        x[m] = h[j + 64 * m];
        ss += x[m] * x[m];
    }
    if (!is_v) {   // RMS norm + RoPE (rotate-half on dims [0, ROPE_DIM)), as attn.h
        red[j] = ss;
        BARRIER();
        for (uint s = 32; s > 0; s >>= 1) {
            if (j < s) red[j] += red[j + s];
            BARRIER();
        }
        float r = rsq(red[0] / (float)TQ_D + eps);
        global const float* w = g < n_heads ? q_norm : k_norm;
        for (uint m = 0; m < 4; m++) {
            x[m] *= r * w[j + 64 * m];
            hv[j + 64 * m] = x[m];
        }
        BARRIER();
        const uint rh = ROPE_DIM / 2;
        global const float* rp = rope + (ulong)pos * ROPE_DIM;
        for (uint m = 0; m < 4; m++) {
            uint i = j + 64 * m;
            if (i < ROPE_DIM) {
                float c = rp[i % rh], s = rp[rh + i % rh];
                x[m] = i < rh ? x[m] * c - hv[i + rh] * s : x[m] * c + hv[i - rh] * s;
            }
        }
        BARRIER();
    }
    tq_rotate64(hv, x, j, sign);
    for (uint m = 0; m < 4; m++) x[m] *= 0.0625f;
    if (g < n_heads) {
        for (uint m = 0; m < 4; m++) h[j + 64 * m] = x[m];
        return;
    }
    // |x'| over the group, then the indices
    ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    red[j] = ss;
    BARRIER();
    for (uint s = 32; s > 0; s >>= 1) {
        if (j < s) red[j] += red[j + s];
        BARRIER();
    }
    float norm = __builtin_sqrtf(red[0]);
    float inv = norm > 0.0f ? 16.0f / norm : 0.0f;
    for (uint m = 0; m < 4; m++) cd[j + 64 * m] = tq_code(x[m] * inv, tq + 16);
    BARRIER();
    if (!is_v) {
        uint kv = g - n_heads;
        if (j < TQ_WORDS) {
            uint wd = 0;
            for (uint k = 0; k < 8; k++) wd |= cd[8 * j + k] << (4 * k);
            kcache[((ulong)kv * TQ_WORDS + j) * TQ_SEQ + lp] = wd;
        }
        if (j == 0) TQ_KSC(kcache, n_kv)[(ulong)kv * TQ_SEQ + lp] = norm * 0.0625f;
    } else {
        uint kv = g - n_heads - n_kv;
        uint u = cd[4 * j] | cd[4 * j + 1] << 4 | cd[4 * j + 2] << 8 | cd[4 * j + 3] << 12;
        ((global ushort*)vcache)[((ulong)lp * n_kv + kv) * (TQ_D / 4) + j] = (ushort)u;
        if (j == 0) TQ_VSC(vcache, n_kv)[(ulong)lp * n_kv + kv] = norm * 0.0625f;
    }
}

// qk_rope_cache_tq for the rows of a verification: group = row * (n_heads + 2 n_kv) + head; row r
// is qkv + r * ld at position pos + r.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void qk_rope_cache_tq_rows(global float* qkv, uint ld, global const float* q_norm, global const float* k_norm,
                           global const float* rope, global uint* kcache, global uchar* vcache,
                           global const float* restrict tq, uint pos, uint n_heads, uint n_kv, float eps,
                           ulong split) {
    local float red[64];
    local float hv[TQ_D];
    local uint cd[TQ_D];
    uint G = n_heads + 2 * n_kv, r = GID / G;
    qk_tq_rbody(red, hv, cd, GID % G, qkv + (ulong)r * ld, q_norm, k_norm, rope, kcache, vcache, tq, pos + r,
               n_heads, n_kv, eps, split);
}

// (slot: where the block's partial result goes in part; the block itself when one row is done)
static inline __attribute__((always_inline)) void attn_tq_rbody(local float (*qd)[TQ_D],
        local float (*ps)[GQ_MAX][ATT_BLOCK], local float (*w)[ATT_BLOCK], local float (*red)[ATT_BLOCK],
        local float (*acc)[GQ_MAX][TQ_D], local float* cb, uint kv, uint blk, uint slot, global const float* q,
        global const uint* kcache, global const uchar* vcache, global float* part, global const float* restrict tq,
        uint pos, uint n_heads, uint n_kv, float scale, ulong split) {
    uint t = LID, wv = t >> 6, lane = t & 63;
    uint gq = n_heads / n_kv, n = pos + 1;
    uint p0 = blk * ATT_BLOCK, cnt = n - p0 < ATT_BLOCK ? n - p0 : ATT_BLOCK;
    uint lp0 = p0 % TQ_SEQ;   // a block never straddles two cache blocks (ATT_BLOCK divides TQ_SEQ)
    kcache = (global const uint*)TQ_AT(kcache, p0);
    vcache = (global const uchar*)TQ_AT(vcache, p0);

    if (t < 16) cb[t] = tq[t];
    for (uint i = t; i < GQ_MAX * TQ_D; i += 256)
        qd[i / TQ_D][i % TQ_D] = i / TQ_D < gq ? q[kv * gq * TQ_D + i] * scale : 0.0f;
    BARRIER();

    float a[GQ_MAX] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (lane < cnt) {
        global const uint* k = kcache + ((ulong)kv * TQ_WORDS + wv * 8) * TQ_SEQ + lp0 + lane;
        uint wd[8];
#pragma unroll
        for (uint i = 0; i < 8; i++) wd[i] = k[(ulong)i * TQ_SEQ];
        float ks = TQ_KSC(kcache, n_kv)[(ulong)kv * TQ_SEQ + lp0 + lane];
#pragma unroll
        for (uint i = 0; i < 8; i++)
#pragma unroll
            for (uint e = 0; e < 8; e++) {
                float kf = cb[(wd[i] >> (4 * e)) & 15];
                uint d = wv * 64 + 8 * i + e;
                for (uint h = 0; h < GQ_MAX; h++) a[h] += qd[h][d] * kf;
            }
        for (uint h = 0; h < GQ_MAX; h++) a[h] *= ks;
    }
    for (uint h = 0; h < GQ_MAX; h++) ps[wv][h][lane] = a[h];
    BARRIER();

    float sc = lane < cnt ? ps[0][wv][lane] + ps[1][wv][lane] + ps[2][wv][lane] + ps[3][wv][lane] : -3.0e38f;
    red[wv][lane] = sc;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] = __builtin_fmaxf(red[wv][lane], red[wv][lane + st]);
        BARRIER();
    }
    float m = red[wv][0];
    BARRIER();
    float e = lane < cnt ? exp_(sc - m) : 0.0f;
    w[wv][lane] = e;
    red[wv][lane] = e;
    BARRIER();
    for (uint st = 32; st > 0; st >>= 1) {
        if (lane < st) red[wv][lane] += red[wv][lane + st];
        BARRIER();
    }
    float sum = red[wv][0];

    // weighted sum of the values (no branch: past the end the weight is 0 and the position the last one written)
    float o[GQ_MAX][4];
    for (uint h = 0; h < GQ_MAX; h++)
        for (uint d = 0; d < 4; d++) o[h][d] = 0.0f;
    global const ushort* v = (global const ushort*)vcache + ((ulong)lp0 * n_kv + kv) * (TQ_D / 4) + lane;
    global const float* vsc = TQ_VSC(vcache, n_kv) + (ulong)lp0 * n_kv + kv;
#pragma unroll
    for (uint j = 0; j < ATT_BLOCK / 4; j++) {
        uint jj = wv + 4 * j, jc = jj < cnt ? jj : cnt - 1;
        uint u = v[(ulong)jc * n_kv * (TQ_D / 4)];
        float s = vsc[(ulong)jc * n_kv];
        float vf[4];
        for (uint d = 0; d < 4; d++) vf[d] = cb[(u >> (4 * d)) & 15];
        for (uint h = 0; h < GQ_MAX; h++) {
            float ww = w[h][jj] * s;
            for (uint d = 0; d < 4; d++) o[h][d] += ww * vf[d];
        }
    }
    for (uint h = 0; h < GQ_MAX; h++)
        for (uint d = 0; d < 4; d++) acc[wv][h][4 * lane + d] = o[h][d];
    BARRIER();
    for (uint i = t; i < gq * TQ_D; i += 256) {
        uint h = i / TQ_D, d = i % TQ_D, qh = kv * gq + h;
        part[((ulong)qh * TQ_MAX_BLOCKS + slot) * TQ_D + d] = acc[0][h][d] + acc[1][h][d] + acc[2][h][d] + acc[3][h][d];
    }
    if (lane == 0 && wv < gq) {
        uint qh = kv * gq + wv;
        global float* pm = part + (ulong)n_heads * TQ_MAX_BLOCKS * TQ_D;
        pm[qh * TQ_MAX_BLOCKS + slot] = m;
        pm[(n_heads + qh) * TQ_MAX_BLOCKS + slot] = sum;
    }
}

// The rows of a verification at once: row r (q + r * ldq, position pos + r) takes groups r * nb * n_kv .. (nb the
// blocks of the last row) and puts block b of its own in slot r * nb + b of part (r * nb + its blocks <= the
// TQ_MAX_BLOCKS slots, see chat/engine_spec.inc).
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void attn_part_tq_rows(global const float* q, uint ldq, global const uint* kcache, global const uchar* vcache,
                       global float* part, global const float* restrict tq, uint pos, uint n_heads, uint n_kv,
                       float scale, ulong split, uint nb) {
    local float qd[GQ_MAX][TQ_D];
    local float ps[4][GQ_MAX][ATT_BLOCK];
    local float w[GQ_MAX][ATT_BLOCK];
    local float red[GQ_MAX][ATT_BLOCK];
    local float acc[4][GQ_MAX][TQ_D];
    local float cb[16];
    uint per = nb * n_kv, r = GID / per, g = GID % per, blk = g / n_kv;
    if (blk * ATT_BLOCK > pos + r) return;   // (past this row's own positions)
    attn_tq_rbody(qd, ps, w, red, acc, cb, g % n_kv, blk, r * nb + blk, q + (ulong)r * ldq, kcache, vcache, part, tq,
                 pos + r, n_heads, n_kv, scale, split);
}

// (slot0: where the row's blocks start in part)
static inline __attribute__((always_inline)) void comb_tq_rbody(local float* hv, uint h, uint slot0,
        global const float* part, global float* out, global const float* restrict tq, uint n_heads, uint n_blocks) {
    global const uint* restrict sign = (global const uint*)tq + 32;
    uint t = LID;
    global const float* pm = part + (ulong)n_heads * TQ_MAX_BLOCKS * TQ_D + h * TQ_MAX_BLOCKS + slot0;
    global const float* psum = pm + n_heads * TQ_MAX_BLOCKS;
    float m = -3.0e38f;
    for (uint b = 0; b < n_blocks; b++) m = __builtin_fmaxf(m, pm[b]);
    float o = 0.0f, sum = 0.0f;
    for (uint b = 0; b < n_blocks; b++) {
        float wb = exp_(pm[b] - m);
        o += wb * part[((ulong)h * TQ_MAX_BLOCKS + slot0 + b) * TQ_D + t];
        sum += wb * psum[b];
    }
    hv[t] = o / sum;
    BARRIER();
    for (uint st = 1; st < TQ_D; st <<= 1) {
        if (t < TQ_D / 2) {
            uint i = (t / st) * 2 * st + t % st;
            float a = hv[i], b = hv[i + st];
            hv[i] = a + b;
            hv[i + st] = a - b;
        }
        BARRIER();
    }
    float r = hv[t] * 0.0625f;
    out[h * TQ_D + t] = sign[t >> 5] >> (t & 31) & 1 ? -r : r;
}

// The rows of attn_part_tq_rows: group = row * n_heads + head; row r has (pos + r) / ATT_BLOCK + 1 blocks from
// slot r * nb, and its output at out + r * ldo.
kernel __attribute__((reqd_work_group_size(TQ_D, 1, 1)))
void attn_combine_tq_rows(global const float* part, global float* out, uint ldo, global const float* restrict tq,
                          uint n_heads, uint pos, uint nb) {
    local float hv[TQ_D];
    uint r = GID / n_heads;
    comb_tq_rbody(hv, GID % n_heads, r * nb, part, out + (ulong)r * ldo, tq, n_heads, (pos + r) / ATT_BLOCK + 1);
}
#pragma pop_macro("HEAD_DIM")
#pragma pop_macro("ROPE_DIM")
#pragma pop_macro("MAX_SEQ")

// ---- 5. the delta rule of the verification in twice the groups ---------------------------------------------------
// delta_rows_v (spec.h) runs one group of 256 threads per value head: 32 groups, two rounds on the 18 compute units.
// Every value column of the state is updated on its own (only the q / k norms and the output's norm look across
// columns), so here group 2 h + c takes columns 64 c .. 64 c + 63 of head h with 128 threads: thread = column + 64 *
// (half of the k rows), each with the same 64 state values and the same sums, in the same order, as in
// delta_rows_v. The output's gated rmsnorm, which needs all 128 columns, runs after it in gnorm_q8 (with the int8
// form of the out projection's input). The state is not stored (the commit does that).
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void delta_rows_vs(global const float* x, global const float* A, global const float* dt_bias, global const float* S_all,
                   global float* oraw, uint n_kh, uint n_vh, uint ldx, uint rows) {
    local float qs[DK], ks[DK];
    local float rq[128], rk[128];
    local float red[128];
    uint h = GID >> 1, part = GID & 1, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint c = t & 63, vi = part * 64 + c, k0 = (t >> 6) * 64;
    global const float* S = S_all + (ulong)h * DK * DV + (ulong)k0 * DV + vi;
    float st[64];
#pragma unroll
    for (uint i = 0; i < 64; i++) st[i] = S[(ulong)i * DV];
    float Ah = A[h], dth = dt_bias[h];
    for (uint r = 0; r < rows; r++) {
        global const float* xr = x + (ulong)r * ldx;
        global const float* vin = xr + 2 * kd + h * DV;
        float b = xr[2 * kd + 2 * vd + h], a = xr[2 * kd + 2 * vd + n_vh + h];

        // q and k norms: the trees of delta_rows_v over each half of its 256 values
        float vq = xr[kh * DK + t], vk = xr[kd + kh * DK + t];
        rq[t] = vq * vq;
        rk[t] = vk * vk;
        BARRIER();
        for (uint s = 64; s > 0; s >>= 1) {
            if (t < s) rq[t] += rq[t + s], rk[t] += rk[t + s];
            BARRIER();
        }
        qs[t] = vq * rsq(rq[0] + 1e-6f) * 0.08838834764831845f;   // 1 / sqrt(128)
        ks[t] = vk * rsq(rk[0] + 1e-6f);
        BARRIER();

        float beta = 1.0f / (1.0f + exp_(-b));
        float sp = a + dth;
        sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;   // softplus
        float decay = exp_(Ah * sp);

        float kv = 0.0f;
#pragma unroll
        for (uint i = 0; i < 64; i++) {
            st[i] = st[i] * decay;
            kv += st[i] * ks[k0 + i];
        }
        red[t] = kv;
        BARRIER();
        float delta = (vin[vi] - (red[c] + red[c + 64])) * beta;
        BARRIER();
        float o = 0.0f;
#pragma unroll
        for (uint i = 0; i < 64; i++) {
            st[i] += ks[k0 + i] * delta;
            o += st[i] * qs[k0 + i];
        }
        red[t] = o;
        BARRIER();
        if (t < 64) oraw[(ulong)r * vd + h * DV + vi] = red[c] + red[c + 64];
        BARRIER();   // (red, qs, ks and the norms' trees are rewritten by the next token)
    }
}

// 4-way dv sharding for 36-CU PS4 Pro Neo: 128 1-wave groups (4 per value head) with zero cross-wave barriers.
kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void delta_rows_vs4(global const float* x, global const float* A, global const float* dt_bias, global const float* S_all,
                    global float* oraw, uint n_kh, uint n_vh, uint ldx, uint rows) {
    local float qs[DK], ks[DK];
    local float rq[128], rk[128];
    local float red[64];
    uint h = GID >> 2, part = GID & 3, t = LID, kh = h / (n_vh / n_kh);
    uint kd = n_kh * DK, vd = n_vh * DV;
    uint c = t & 31, vi = part * 32 + c, k0 = (t >> 5) * 64;
    global const float* S = S_all + (ulong)h * DK * DV + (ulong)k0 * DV + vi;
    float st[64];
#pragma unroll
    for (uint i = 0; i < 64; i++) st[i] = S[(ulong)i * DV];
    float Ah = A[h], dth = dt_bias[h];
    for (uint r = 0; r < rows; r++) {
        global const float* xr = x + (ulong)r * ldx;
        global const float* vin = xr + 2 * kd + h * DV;
        float b = xr[2 * kd + 2 * vd + h], a = xr[2 * kd + 2 * vd + n_vh + h];

        float q0 = xr[kh * DK + t], q1 = xr[kh * DK + t + 64];
        float k0v = xr[kd + kh * DK + t], k1v = xr[kd + kh * DK + t + 64];
        rq[t] = q0 * q0; rq[t + 64] = q1 * q1;
        rk[t] = k0v * k0v; rk[t + 64] = k1v * k1v;
        BARRIER();
        float sq = (rq[c] + rq[c + 64]) + (rq[c + 32] + rq[c + 96]);
        float sk = (rk[c] + rk[c + 64]) + (rk[c + 32] + rk[c + 96]);
#ifdef __AMDGCN__
#define VS4_XOR(v, s) v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 31 | ((s) << 10)))
        VS4_XOR(sq, 16); VS4_XOR(sq, 8); VS4_XOR(sq, 4); VS4_XOR(sq, 2); VS4_XOR(sq, 1);
        VS4_XOR(sk, 16); VS4_XOR(sk, 8); VS4_XOR(sk, 4); VS4_XOR(sk, 2); VS4_XOR(sk, 1);
#undef VS4_XOR
#else
        for (uint s = 64; s > 0; s >>= 1) {
            if (t < s) rq[t] += rq[t + s], rk[t] += rk[t + s];
            BARRIER();
        }
        sq = rq[0]; sk = rk[0];
#endif
        float qnrm = rsq(sq + 1e-6f) * 0.08838834764831845f;
        float knrm = rsq(sk + 1e-6f);
        qs[t] = q0 * qnrm; qs[t + 64] = q1 * qnrm;
        ks[t] = k0v * knrm; ks[t + 64] = k1v * knrm;
        BARRIER();

        float beta = 1.0f / (1.0f + exp_(-b));
        float sp = a + dth;
        sp = sp > 20.0f ? sp : __builtin_log2f(1.0f + exp_(sp)) * 0.69314718f;
        float decay = exp_(Ah * sp);

        float kv = 0.0f;
#pragma unroll
        for (uint i = 0; i < 64; i++) {
            st[i] = st[i] * decay;
            kv += st[i] * ks[k0 + i];
        }
        red[t] = kv;
        BARRIER();
        float delta = (vin[vi] - (red[c] + red[c + 32])) * beta;
        BARRIER();
        float o = 0.0f;
#pragma unroll
        for (uint i = 0; i < 64; i++) {
            st[i] += ks[k0 + i] * delta;
            o += st[i] * qs[k0 + i];
        }
        red[t] = o;
        BARRIER();
        if (t < 32) oraw[(ulong)r * vd + h * DV + vi] = red[c] + red[c + 32];
        BARRIER();
    }
}

// The end of delta_rows_v for the output of delta_rows_vs: out = rmsnorm(o) * w * silu(z) per value head, in the int8
// form of the out projection's input (quant_x8's blocks of 32). Group = row * n_vh + head, 128 threads = columns.
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void gnorm_q8(global const float* oraw, global const float* x, global const float* gw, uint n_kh, uint n_vh,
              uint ldx, float eps, global int* x8, global float* dx, global int* init) {
    local float red[128];
    local float val[128];
    local float bm[4];
    local int qv[128];
    uint r = GID / n_vh, h = GID % n_vh, t = LID;
    uint kd = n_kh * DK, vd = n_vh * DV;
    ulong i = (ulong)r * vd + h * DV + t;
    float o = oraw[i];
    red[t] = o * o;
    BARRIER();
    for (uint s = 64; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        BARRIER();
    }
    float rr = rsq(red[0] / (float)DV + eps), zz = x[(ulong)r * ldx + 2 * kd + vd + h * DV + t];
    float v;
    {   // o * rr * w * silu(z) in the order delta_rows_v's code takes it (the compiler regroups that product there)
#pragma clang fp reassociate(off)
        v = (1.0f / (1.0f + exp_(-zz))) * (((o * gw[t]) * zz) * rr);
    }
    val[t] = v;
    BARRIER();
    if (!(t & 31)) {
        float m = 0.0f;
        for (uint k = 0; k < 32; k++) m = __builtin_fmaxf(m, __builtin_fabsf(val[t + k]));
        bm[t >> 5] = m;
    }
    BARRIER();
    float m = bm[t >> 5];
    float d = m / 127.0f, inv = m > 0.0f ? 127.0f / m : 0.0f;
    int q = (int)__builtin_rintf(v * inv);
    x8[i] = q;
    qv[t] = q;
    BARRIER();
    if (!(t & 31)) {
        int s = 0;
        for (uint k = 0; k < 32; k++) s += qv[t + k];
        dx[i / 32] = d;
        init[i / 32] = -8 * s * 65537;
    }
}
