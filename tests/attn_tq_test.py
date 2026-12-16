"""The attention over the TurboQuant cache (shaders/attn_tq.h, attn_long.h) on a PC's OpenCL device, against NumPy.

Builds a real cache (pc/turboquant.py: rotation, Lloyd-Max indices, the layouts of attn_tq.h / attn_long.h, four
blocks of 8192 positions `split` bytes apart), random q rows, and runs:
  - the kernels of every version so far: attn_part_tq + attn_combine_tq, one q row at a time (4-bit cache);
  - the long-context ones: attn_tq_rNhM (one wave per kv head and chunk, NR rows x NH q heads) + attn_merge_tq,
    on the 4-bit cache and on the smaller ones (attn_tq33_* 3-bit k and v, attn_tq23_* 2-bit k and 3-bit v);
  - a float64 NumPy reference of the same quantized cache.
All must match the reference within float rounding; the new ones may not be further from it than the old ones.
The writers of the smaller caches (qk_rope_cache_tq33_rows / _tq23_rows) are checked against NumPy too: the same
rotated q as qk_rope_cache_tq, and the indices and scales of pc/turboquant.py.
Windowed layers (the kernels built with ATQ_WINDOW_KERNELS, *w_*): a ring of R = W + 64 positions (each slot holding
the last position written there), rows that see only the last W keys, batches across the end of the ring and
positions past R; and their writers into the ring.
The kernels are compiled as they are, with a prelude standing in for common.h (the AMD builtins).

Run: python tests/attn_tq_test.py [--quick]      (needs pyopencl and an OpenCL device; prints a skip otherwise)
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import turboquant as tq  # noqa: E402

D, SEQ, NBLK, ATT_BLOCK = 256, 8192, 4, 64
MAXB = NBLK * SEQ // ATT_BLOCK          # TQ_MAX_BLOCKS

PRELUDE = r"""
#define COMMON_H
#define LID ((uint)get_local_id(0))
#define GID ((uint)get_group_id(0))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#define LOG2E 1.44269504f
static float rsq(float x) { return rsqrt(x); }
static float exp_(float x) { return exp2(x * LOG2E); }
static float group_sum(local float* red, float v) {
    uint t = LID; red[t] = v; BARRIER();
    for (uint s = 128; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; BARRIER(); }
    float r = red[0]; BARRIER(); return r;
}
static float group_max(local float* red, float v) {
    uint t = LID; red[t] = v; BARRIER();
    for (uint s = 128; s > 0; s >>= 1) { if (t < s) red[t] = fmax(red[t], red[t + s]); BARRIER(); }
    float r = red[0]; BARRIER(); return r;
}
#define HEAD_DIM 256
#define ROPE_DIM 64
#define MAX_SEQ 8192
#define ATT_BLOCK 64
#define GQ_MAX 4
#define ATQ_WINDOW_KERNELS
#define ATQ_9B_WIDE
#include "attn_tq.h"
"""

fails = checks = 0


def ok(cond, what):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL:", what)


# ---- the cache ------------------------------------------------------------------------------------------------
def make_cache(rng, n, n_kv, kb=4, vb=4):
    """n positions of k and v per kv head -> (idx_k, ks, idx_v, vs) as the GPU stores them (rotated domain)."""
    k = rng.standard_normal((n, n_kv, D)).astype(np.float32)
    v = rng.standard_normal((n, n_kv, D)).astype(np.float32)
    k[..., 3] *= 12.0                     # outlier channels, as in real k
    k[..., 77] *= 6.0
    v *= np.exp(rng.standard_normal((n, n_kv, 1)) * 0.3).astype(np.float32)
    ik, sk = tq.quantize(k, kb)
    iv, sv = tq.quantize(v, vb)
    return ik, sk, iv, sv


def pack_blocks(ik, sk, iv, sv, n_kv, kbits=4, vbits=4, seq=None):
    """The four cache blocks of a layer (of `seq` positions, default 8192): (k buffer, v buffer, split)."""
    SEQ = seq or globals()["SEQ"]
    n = ik.shape[0]
    kb = n_kv * 8 * kbits * SEQ * 4 + n_kv * SEQ * 4
    vb = SEQ * n_kv * 32 * vbits + SEQ * n_kv * 4
    split = max(kb, vb)
    split = (split + 4095) // 4096 * 4096
    nb = NBLK if not seq else (n + SEQ - 1) // SEQ
    kbuf = np.zeros(nb * split + 4096, np.uint8)
    vbuf = np.zeros(nb * split + 4096, np.uint8)
    for b in range(NBLK if not seq else (n + SEQ - 1) // SEQ):
        lo, hi = b * SEQ, min((b + 1) * SEQ, n)
        if lo >= n:
            break
        ki = np.zeros((SEQ, n_kv, D), np.uint8)
        ksc = np.zeros((SEQ, n_kv), np.float32)
        vi = np.zeros((SEQ, n_kv, D), np.uint8)
        vsc = np.zeros((SEQ, n_kv), np.float32)
        ki[: hi - lo], ksc[: hi - lo] = ik[lo:hi], sk[lo:hi]
        vi[: hi - lo], vsc[: hi - lo] = iv[lo:hi], sv[lo:hi]
        # never-written cache memory may hold anything: NaNs past the end, as on the console
        ksc[hi - lo:] = np.nan
        vsc[hi - lo:] = np.nan
        kbytes = tq.pack_k_bits(ki, ksc, kbits)
        vbytes = tq.pack_v_bits(vi, vsc, vbits)
        kbuf[b * split: b * split + len(kbytes)] = np.frombuffer(kbytes, np.uint8)
        vbuf[b * split: b * split + len(vbytes)] = np.frombuffer(vbytes, np.uint8)
    return kbuf, vbuf, split


def reference(qrot, ik, sk, iv, sv, pos, n_heads, n_kv, scale, kb=4, vb=4, win=0):
    """qrot [nrows][n_heads][256] (rotated q) -> out [nrows][n_heads][256], float64, unrotated."""
    gq = n_heads // n_kv
    nrows = qrot.shape[0]
    n = pos + nrows
    kd = tq.CODEBOOKS[kb].astype(np.float64)[ik[:n]] * sk[:n, :, None].astype(np.float64)   # [n][n_kv][256]
    vd = tq.CODEBOOKS[vb].astype(np.float64)[iv[:n]] * sv[:n, :, None].astype(np.float64)
    out = np.zeros((nrows, n_heads, D))
    for r in range(nrows):
        P = pos + r + 1
        lo = max(0, P - win) if win else 0                    # row q sees q - win < p <= q
        for h in range(n_heads):
            kv = h // gq
            s = kd[lo:P, kv] @ qrot[r, h].astype(np.float64) * scale
            w = np.exp(s - s.max())
            o = (w @ vd[lo:P, kv]) / w.sum()
            out[r, h] = (o @ tq.H.astype(np.float64)) * tq.SIGNS
    return out


# ---- the kernels -------------------------------------------------------------------------------------------------
def inline_includes(src):
    """#include "x.h" of shaders/ replaced by the file (the OpenCL compiler is given one text, whatever the path)."""
    out = []
    for line in src.splitlines():
        t = line.strip()
        if t.startswith('#include "'):
            out.append(inline_includes((ROOT / "shaders" / t.split('"')[1]).read_text(encoding="utf-8")))
        else:
            out.append(line)
    return "\n".join(out)


class Dev:
    def __init__(self, cl):
        self.cl = cl
        plats = cl.get_platforms()
        devs = [d for p in plats for d in p.get_devices()]
        gpus = [d for d in devs if d.type & cl.device_type.GPU]
        self.dev = (gpus or devs)[0]
        self.ctx = cl.Context([self.dev])
        self.queue = cl.CommandQueue(self.ctx)
        self.prg = cl.Program(self.ctx, inline_includes(PRELUDE)).build(options=["-cl-std=CL1.2"])
        self.tqtab = self.buf(np.array(tq.table_words(4), np.uint32))
        self.tabs = {(4, 4): self.tqtab}
        for f in ((3, 3), (2, 3)):
            self.tabs[f] = self.buf(np.array(tq.table_words_kv(*f), np.uint32))
        self.kernels = {}

    def buf(self, a, write=False):
        mf = self.cl.mem_flags
        return self.cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def zeros(self, nbytes):
        return self.cl.Buffer(self.ctx, self.cl.mem_flags.READ_WRITE, size=nbytes)

    def run(self, name, groups, local, *args):
        if name not in self.kernels:
            self.kernels[name] = self.cl.Kernel(self.prg, name)
        k = self.kernels[name]
        k(self.queue, (groups * local,), (local,), *args)

    def read(self, b, shape, dtype=np.float32):
        out = np.empty(shape, dtype)
        self.cl.enqueue_copy(self.queue, out, b)
        self.queue.finish()
        return out


U = np.uint32
F = np.float32
UL = np.uint64


def run_old(dv, qbuf, kb, vb, split, part, out, pos, nrows, n_heads, n_kv, scale):
    """attn_part_tq + attn_combine_tq, one row at a time (q rows of n_heads * 256 floats, out the same)."""
    for r in range(nrows):
        p = pos + r
        blocks = p // ATT_BLOCK + 1
        qoff = dv.cl.Buffer.get_sub_region(qbuf, r * n_heads * D * 4, n_heads * D * 4)
        ooff = dv.cl.Buffer.get_sub_region(out, r * n_heads * D * 4, n_heads * D * 4)
        dv.run("attn_part_tq", blocks * n_kv, 256, qoff, kb, vb, part, dv.tqtab, U(p), U(n_heads), U(n_kv),
               F(scale), UL(split))
        dv.run("attn_combine_tq", n_heads, 256, part, ooff, dv.tqtab, U(n_heads), U(blocks))


def plan(pos, nrows, n_kv, rgn, hgn, target=144):
    """Tiles per chunk and chunks: about `target` waves (two per SIMD of the PS4's 72 for the biggest kernel)."""
    tiles = (pos + nrows + ATT_BLOCK - 1) // ATT_BLOCK
    per = n_kv * rgn * hgn
    want = max(1, round(target / per))
    tpc = max(1, math.ceil(tiles / want))
    nch = math.ceil(tiles / tpc)
    while nrows * nch > MAXB or nch > 256:
        tpc += 1
        nch = math.ceil(tiles / tpc)
    return tpc, nch


def kernel_for(nrows, gq, fmt=(4, 4)):
    """(NR, NH) as chat/engine_attn.inc attn_long_go picks it: the least VALU (the smaller caches have no 2-row
    kernels)."""
    opt = [(1, 4, 4, 3400), (2, 4, 4, 5600), (3, 4, 4, 7800), (1, 6, 6, 4300), (2, 6, 6, 7700), (3, 3, 6, 6160)]
    opt = [o for o in opt if o[2] == gq and (fmt == (4, 4) or o[0] != 2)]
    return min(opt, key=lambda o: -(-nrows // o[0]) * (gq // o[1]) * o[3])[:2]


def prefix(fmt):
    return {(4, 4): "attn_tq", (3, 3): "attn_tq33", (2, 3): "attn_tq23"}[fmt]


def run_new(dv, qbuf, kb, vb, split, part, out, pos, nrows, n_heads, n_kv, scale, target=144, nr_nh=None,
            fmt=(4, 4)):
    gq = n_heads // n_kv
    NR, NH = nr_nh or kernel_for(nrows, gq, fmt)
    rgn, hgn = (nrows + NR - 1) // NR, gq // NH
    tpc, nch = plan(pos, nrows, n_kv, rgn, hgn, target)
    ldq = n_heads * D
    dv.run(f"{prefix(fmt)}_r{NR}h{NH}", nch * n_kv * rgn * hgn, 64, qbuf, U(ldq), kb, vb, part, dv.tabs[fmt],
           U(pos), U(nrows), U(n_heads), U(n_kv), F(scale), UL(split), U(tpc), U(nch))
    dv.run("attn_merge_tq", nrows * n_heads, 256, part, out, U(ldq), dv.tabs[fmt], U(n_heads), U(nch))
    return tpc, nch


def rope_table(npos, dim=64, theta=1e7):
    inv = theta ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)
    ang = np.arange(npos)[:, None] * inv[None, :]
    return np.concatenate([np.cos(ang), np.sin(ang)], axis=1).astype(np.float32)   # [pos][cos 32 | sin 32]


WNAME = {(4, 4): "tqw", (3, 3): "tq33w", (2, 3): "tq23w"}


def writer_test(dv, rng, fmt, n_heads=16, n_kv=4, nrows=3, pos=8190, ring=0):
    """qk_rope_cache_tqKV_rows (ring: the windowed qk_rope_cache_*w_rows into a ring of `ring` positions) against
    qk_rope_cache_tq (q) and NumPy (k and v indices, scales)."""
    kb_, vb_ = fmt
    SEQ = ring or globals()["SEQ"]
    G = n_heads + 2 * n_kv
    ld = (G + n_heads) * D                                    # q | k | v | gate, as the engine's rows
    x = rng.standard_normal((nrows, ld)).astype(np.float32) * 2.0
    x[:, (n_heads + 1) * D + 5] *= 15.0                       # an outlier in a k head
    qn = (1.0 + 0.2 * rng.standard_normal(D)).astype(np.float32)
    kn = (1.0 + 0.2 * rng.standard_normal(D)).astype(np.float32)
    rope = rope_table(pos + nrows + 1)
    eps = 1e-6
    kbits = n_kv * 8 * kb_ * SEQ * 4 + n_kv * SEQ * 4
    vbits = SEQ * n_kv * 32 * vb_ + SEQ * n_kv * 4
    split = (max(kbits, vbits) + 4095) // 4096 * 4096
    kbuf, vbuf = dv.zeros(NBLK * split), dv.zeros(NBLK * split)
    xb, qnb, knb, rb = dv.buf(x), dv.buf(qn), dv.buf(kn), dv.buf(rope)
    if ring:   # the windowed writer: RoPE from the frequencies (engine_attn.inc attn_long_rope), not the table
        turns = 1e7 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64) / (2 * np.pi)
        fb = dv.buf((turns * 18446744073709551616.0).astype(np.uint64))
        dv.run(f"qk_rope_cache_{WNAME[fmt]}_rows", G * nrows, 64, xb, U(ld), qnb, knb, fb, kbuf, vbuf, dv.tabs[fmt],
               U(pos), U(n_heads), U(n_kv), F(eps), UL(0), U(ring))
    else:
        dv.run(f"qk_rope_cache_tq{kb_}{vb_}_rows", G * nrows, 64, xb, U(ld), qnb, knb, rb, kbuf, vbuf, dv.tabs[fmt],
               U(pos), U(n_heads), U(n_kv), F(eps), UL(split))
    got = dv.read(xb, (nrows, ld))
    kraw = dv.read(kbuf, (NBLK * split,), np.uint8)
    vraw = dv.read(vbuf, (NBLK * split,), np.uint8)
    # q: as the 4-bit writer leaves it, one row at a time
    x4 = dv.buf(x)
    k4, v4 = dv.zeros(NBLK * globals()["SEQ"] * 1056), dv.zeros(NBLK * globals()["SEQ"] * 1056)
    for r in range(nrows):
        sub = dv.cl.Buffer.get_sub_region(x4, r * ld * 4, ld * 4)
        dv.run("qk_rope_cache_tq", G, 64, sub, qnb, knb, rb, k4, v4, dv.tqtab, U(pos + r), U(n_heads), U(n_kv),
               F(eps), UL(globals()["SEQ"] * 1056))
    q4 = dv.read(x4, (nrows, ld))
    if ring:   # cos and sin within 1-2 ulp of the table's: q within float rounding of qk_rope_cache_tq's
        qd = np.abs(got[:, :n_heads * D] - q4[:, :n_heads * D]).max() / np.sqrt(np.mean(q4[:, :n_heads * D] ** 2))
        ok(qd < 2e-6, f"writer {fmt} into a ring: q within {qd:.1e} of qk_rope_cache_tq's")
    else:
        ok(np.array_equal(got[:, :n_heads * D], q4[:, :n_heads * D]), f"writer {fmt}: q as qk_rope_cache_tq")
    # k and v in NumPy: norm, RoPE (k), then pc/turboquant.py
    mism = total = 0
    worst = 0.0
    for r in range(nrows):
        p = pos + r
        b, lp = (0 if ring else p // SEQ), p % SEQ
        kb = kraw[b * split: (b + 1) * split]
        vb = vraw[b * split: (b + 1) * split]
        for kv in range(n_kv):
            k = x[r, (n_heads + kv) * D:(n_heads + kv + 1) * D].astype(np.float64)
            k = k / np.sqrt(np.mean(k * k) + eps) * kn
            c, sn = rope[p, :32].astype(np.float64), rope[p, 32:].astype(np.float64)
            k0, k1 = k[:32].copy(), k[32:64].copy()
            k[:32], k[32:64] = k0 * c - k1 * sn, k1 * c + k0 * sn
            v = x[r, (n_heads + n_kv + kv) * D:(n_heads + n_kv + kv + 1) * D].astype(np.float64)
            for vec, bits, is_v in ((k, kb_, 0), (v, vb_, 1)):
                ri, rs = tq.quantize(vec[None, :].astype(np.float32), bits)
                if not is_v:
                    KW = 8 * bits
                    words = np.frombuffer(kb[: n_kv * KW * SEQ * 4].tobytes(), np.uint32).reshape(n_kv, KW, SEQ)
                    w = words[kv, :, lp]
                    sc = np.frombuffer(kb[n_kv * KW * SEQ * 4:][: n_kv * SEQ * 4].tobytes(), np.float32)
                    gs = sc[kv * SEQ + lp]
                else:
                    VBY = 32 * bits
                    rec = vb[(lp * n_kv + kv) * VBY:(lp * n_kv + kv + 1) * VBY]
                    w = np.frombuffer(rec.tobytes(), np.uint32)
                    sc = np.frombuffer(vb[SEQ * n_kv * VBY:][: SEQ * n_kv * 4].tobytes(), np.float32)
                    gs = sc[lp * n_kv + kv]
                gi = np.array([(int(w[(d * bits) // 32]) | (int(w[min((d * bits) // 32 + 1, len(w) - 1)]) << 32))
                               >> ((d * bits) % 32) & ((1 << bits) - 1) for d in range(D)])
                mism += int(np.sum(gi != ri[0]))
                total += D
                worst = max(worst, abs(float(gs) - float(rs[0])) / float(rs[0]))
    what = f"writer {fmt}" + (f" into a ring of {ring} at {pos}..{pos + nrows - 1}" if ring else "")
    ok(mism <= total // 500, f"{what}: {mism} of {total} indices differ from NumPy (ties at a boundary)")
    ok(worst < 1e-5, f"{what}: scales within {worst:.1e} of NumPy")
    print(f"{what}: q {'within %.1e of' % qd if ring else 'identical to'} qk_rope_cache_tq's, {mism} of {total} "
          f"indices differ from NumPy, scales within {worst:.1e}")


def pack_ring(ik, sk, iv, sv, n_kv, kbits, vbits, R, p_end):
    """The ring of a windowed layer after positions 0 .. p_end - 1 were written: slot s holds the last position p with
    p % R == s (slots never written: NaN scales). -> (k buffer, v buffer)."""
    ki = np.zeros((R, n_kv, D), np.uint8)
    vi = np.zeros((R, n_kv, D), np.uint8)
    ksc = np.full((R, n_kv), np.nan, np.float32)
    vsc = np.full((R, n_kv), np.nan, np.float32)
    for p in range(max(0, p_end - R), p_end):
        s_ = p % R
        ki[s_], ksc[s_], vi[s_], vsc[s_] = ik[p], sk[p], iv[p], sv[p]
    kb = np.frombuffer(tq.pack_k_bits(ki, ksc, kbits), np.uint8)
    vb = np.frombuffer(tq.pack_v_bits(vi, vsc, vbits), np.uint8)
    pad = lambda a: np.concatenate([a, np.zeros(4096, np.uint8)])   # (a 3-bit v record reads one word past it)
    return pad(kb), pad(vb)


def run_win(dv, qbuf, kb, vb, split, seq, win, part, out, pos, nrows, n_heads, n_kv, scale, fmt, target=144,
            nr_nh=None):
    """attn_tq*w_rNhM + attn_merge_tq, planned as chat/engine_attn.inc attn_long_w."""
    gq = n_heads // n_kv
    NR, NH = nr_nh or kernel_for(nrows, gq)
    rgn, hgn = (nrows + NR - 1) // NR, gq // NH
    tl = (pos + 1 - win) // 64 if win and pos + 1 > win else 0
    tiles = (pos + nrows + 63) // 64 - tl
    per = n_kv * rgn * hgn
    want = max(1, round(target / per))
    tpc = max(1, math.ceil(tiles / want))
    nch = math.ceil(tiles / tpc)
    ldq = n_heads * D
    dv.run(f"attn_{WNAME[fmt]}_r{NR}h{NH}", nch * per, 64, qbuf, U(ldq), kb, vb, part, dv.tabs[fmt], U(pos),
           U(nrows), U(n_heads), U(n_kv), F(scale), UL(split), U(tpc), U(nch), U(seq), U(win))
    dv.run("attn_merge_tq", nrows * n_heads, 256, part, out, U(ldq), dv.tabs[fmt], U(n_heads), U(nch))
    return tpc, nch


# heads aimed at one key give scores of ~30, where the kernels of every version so far reach 2.6e-5 (full run)
WTOL = 3e-5


def window_tests(dv, rng, quick):
    """The windowed layers: W = 2048, a ring of R = 2112, GQA 6, the three formats."""
    W, R = 2048, 2112
    n_heads, n_kv, scale = 24, 4, 1.0 / math.sqrt(D)
    cases = [(0, 1), (5, 3), (2046, 2), (2047, 1), (2048, 3), (2100, 32), (2111, 1), (2112, 3), (5000, 1),
             (5000, 3), (9000, 32), (16380, 3)]
    if not quick:
        cases += [(63, 64), (2080, 64), (4223, 2), (4224, 3), (16383, 1), (16320, 64)]
    worst = {}
    for fmt in ((3, 3), (4, 4), (2, 3)):
        writer_test(dv, rng, fmt, n_heads=n_heads, nrows=3, pos=R - 2, ring=R)        # across the end of the ring
        writer_test(dv, rng, fmt, n_heads=n_heads, nrows=3, pos=5 * R + 100, ring=R)  # far past it
        writer_test(dv, rng, fmt, n_heads=n_heads, nrows=3, pos=32760, ring=R)        # 5214 turns of the fastest
        nmax = max(p + n for p, n in cases)
        ik, sk, iv, sv = make_cache(rng, nmax, n_kv, *fmt)
        for pos, nrows in cases:
            kbuf, vbuf = pack_ring(ik, sk, iv, sv, n_kv, *fmt, R, pos + nrows)
            kb, vb = dv.buf(kbuf), dv.buf(vbuf)
            q = rng.standard_normal((nrows, n_heads, D)).astype(np.float32) * 1.3
            for r in range(nrows):   # a few heads aimed at a key inside the window, one at a key just outside it
                for h in range(0, n_heads, 5):
                    lo = max(0, pos + r - W + 1)
                    p_t = int(rng.integers(lo, pos + r + 1)) if h else max(0, lo - 1)
                    kvec = tq.CODEBOOKS[fmt[0]][ik[p_t, h // 6]] * sk[p_t, h // 6]
                    q[r, h] += 6.0 * kvec / (np.linalg.norm(kvec) + 1e-9) * 4
            ref = reference(q, ik, sk, iv, sv, pos, n_heads, n_kv, scale, *fmt, win=W)
            qbuf = dv.buf(q)
            part = dv.zeros(n_heads * MAXB * (D + 2) * 4)
            for nr_nh in (None,) + (((1, 6), (2, 6)) if nrows == 3 else ()):
                out = dv.zeros(nrows * n_heads * D * 4)
                tpc, nch = run_win(dv, qbuf, kb, vb, 0, R, W, part, out, pos, nrows, n_heads, n_kv, scale, fmt,
                                   nr_nh=nr_nh)
                got = dv.read(out, (nrows, n_heads, D))
                e = rel_err(got, ref)
                worst[fmt] = max(worst.get(fmt, 0.0), e)
                line = (f"window {W}, ring {R}, format {fmt}, rows {nrows} at {pos}"
                        + (f" (r{nr_nh[0]}h{nr_nh[1]})" if nr_nh else "") + f": tpc {tpc} nch {nch}  {e:.2e}")
                ok(np.all(np.isfinite(got)) and e < WTOL, line)
        # blocks of `seq` positions (not a ring) with the window: the ordinary layout, 4096 positions a block
        S4 = 4096
        for pos, nrows in ((9000, 3), (12287, 2)):
            kbuf, vbuf, split = pack_blocks(ik, sk, iv, sv, n_kv, *fmt, seq=S4)
            q = rng.standard_normal((nrows, n_heads, D)).astype(np.float32) * 1.3
            ref = reference(q, ik, sk, iv, sv, pos, n_heads, n_kv, scale, *fmt, win=W)
            out = dv.zeros(nrows * n_heads * D * 4)
            part = dv.zeros(n_heads * MAXB * (D + 2) * 4)
            run_win(dv, dv.buf(q), dv.buf(kbuf), dv.buf(vbuf), split, S4, W, part, out, pos, nrows, n_heads, n_kv,
                    scale, fmt)
            e = rel_err(dv.read(out, (nrows, n_heads, D)), ref)
            worst[fmt] = max(worst[fmt], e)
            ok(e < WTOL, f"window {W}, blocks of {S4}, format {fmt}, rows {nrows} at {pos}: {e:.2e}")
        print(f"windowed format {fmt}: worst relative error {worst[fmt]:.2e}")


def rel_err(a, ref):
    """per (row, head): max |a - ref| / rms(ref); returns the max over them."""
    num = np.abs(a.astype(np.float64) - ref).max(axis=-1)
    den = np.sqrt((ref ** 2).mean(axis=-1)) + 1e-30
    return float((num / den).max())


def main():
    quick = "--quick" in sys.argv
    try:
        import pyopencl as cl
    except ImportError:
        print("SKIP: pyopencl is not installed")
        return 0
    try:
        dv = Dev(cl)
    except Exception as ex:     # no device, or the build failed: show why
        if "Program" in type(ex).__name__ or "build" in str(ex).lower():
            raise
        print("SKIP: no OpenCL device:", ex)
        return 0
    print("device:", dv.dev.name)
    rng = np.random.default_rng(1234)

    cases = []   # (n_heads, n_kv, nrows, pos)
    for pos in ([0, 5, 63, 64, 400, 4459, 8190, 8191, 9000] if quick else
                [0, 1, 5, 62, 63, 64, 65, 127, 400, 1000, 4459, 7794, 8190, 8191, 8192, 9000, 14690, 16383, 20000,
                 29725, 32764]):
        for nrows in (1, 2, 3) if pos < 20000 or not quick else (3,):
            cases.append((16, 4, nrows, pos))
    for pos in [0, 63, 500, 8191, 9000] + ([] if quick else [16380]):
        for nrows in (1, 2, 3):
            cases.append((24, 4, nrows, pos))
    cases += [(16, 4, 13, 8190), (16, 4, 64, 4459)]
    if not quick:
        cases += [(16, 4, 4, 1000), (16, 4, 7, 2000), (16, 4, 16, 4000), (24, 4, 5, 3000)]   # prompt batches
        cases += [(16, 4, 8, 8188), (16, 4, 32, 8176), (16, 4, 32, 16368), (16, 4, 4, 24574),
                  (16, 4, 32, 24560)]   # batches across the 8K, 16K and 24K blocks

    nmax = max(p + r for _, _, r, p in cases) + 1
    caches = {}
    worst_old = worst_new = 0.0
    for n_heads, n_kv, nrows, pos in cases:
        if n_kv not in caches:
            ik, sk, iv, sv = make_cache(rng, nmax, n_kv)
            kbuf, vbuf, split = pack_blocks(ik, sk, iv, sv, n_kv)
            caches[n_kv] = (ik, sk, iv, sv, dv.buf(kbuf), dv.buf(vbuf), split)
        ik, sk, iv, sv, kb, vb, split = caches[n_kv]
        gq = n_heads // n_kv
        scale = 1.0 / math.sqrt(D)
        # q: rotated, as qk_rope_cache_tq leaves it; a few heads aimed at one key (a sharp softmax), some flat
        q = rng.standard_normal((nrows, n_heads, D)).astype(np.float32) * 1.3
        for r in range(nrows):
            for h in range(0, n_heads, 3):
                p_t = int(rng.integers(0, pos + r + 1))
                kv = h // gq
                kvec = tq.CODEBOOKS[4][ik[p_t, kv]] * sk[p_t, kv]
                q[r, h] += 6.0 * kvec / (np.linalg.norm(kvec) + 1e-9) * math.sqrt(D) / 4
        ref = reference(q, ik, sk, iv, sv, pos, n_heads, n_kv, scale)
        qbuf = dv.buf(q)
        part = dv.zeros(n_heads * MAXB * (D + 2) * 4)
        out_new = dv.zeros(nrows * n_heads * D * 4)
        tpc, nch = run_new(dv, qbuf, kb, vb, split, part, out_new, pos, nrows, n_heads, n_kv, scale)
        new = dv.read(out_new, (nrows, n_heads, D))
        en = rel_err(new, ref)
        worst_new = max(worst_new, en)
        line = f"heads {n_heads}/{n_kv} rows {nrows} pos {pos:5d}: tpc {tpc:3d} nch {nch:3d}  new {en:.2e}"
        eo = None
        if gq <= 4:
            out_old = dv.zeros(nrows * n_heads * D * 4)
            run_old(dv, qbuf, kb, vb, split, part, out_old, pos, nrows, n_heads, n_kv, scale)
            old = dv.read(out_old, (nrows, n_heads, D))
            eo = rel_err(old, ref)
            worst_old = max(worst_old, eo)
            line += f"  old {eo:.2e}  new-old {rel_err(new, old.astype(np.float64)):.2e}"
        print(line)
        ok(np.all(np.isfinite(new)), f"finite output ({line})")
        ok(en < 2e-5, f"new within float rounding of the reference ({line})")
        if eo is not None:
            ok(en <= max(3 * eo, 2e-6), f"new no further from the reference than the old kernels ({line})")
        if gq == 4 and nrows in (13, 64):
            tw, cw = run_new(dv, qbuf, kb, vb, split, part, out_new, pos, nrows, n_heads, n_kv,
                             scale, nr_nh=(4, 4))
            wide = dv.read(out_new, (nrows, n_heads, D))
            ew = rel_err(wide, ref)
            print(f"r4h4 rows {nrows} pos {pos}: tpc {tw} nch {cw}, error {ew:.2e}")
            ok(np.all(np.isfinite(wide)) and ew < 2e-5, "r4h4 matches the float64 reference")
        # the chunking must not matter: other numbers of waves give the same within rounding
        if pos in (4459, 29725, 9000) and nrows == 3 and n_heads == 16:
            for target in (36, 72, 288, 1000):
                out2 = dv.zeros(nrows * n_heads * D * 4)
                run_new(dv, qbuf, kb, vb, split, part, out2, pos, nrows, n_heads, n_kv, scale, target=target)
                o2 = dv.read(out2, (nrows, n_heads, D))
                ok(rel_err(o2, ref) < 2e-5, f"target {target} ({line})")
            for nr_nh in ((1, 4), (2, 4)):
                out2 = dv.zeros(nrows * n_heads * D * 4)
                run_new(dv, qbuf, kb, vb, split, part, out2, pos, nrows, n_heads, n_kv, scale, nr_nh=nr_nh)
                o2 = dv.read(out2, (nrows, n_heads, D))
                ok(rel_err(o2, ref) < 2e-5, f"kernel r{nr_nh[0]}h{nr_nh[1]} ({line})")
    # the smaller caches: 3-bit k and v, 2-bit k and 3-bit v
    worst_small = {}
    for fmt in ((3, 3), (2, 3)):
        writer_test(dv, rng, fmt)
        ik, sk, iv, sv = make_cache(rng, nmax, 4, *fmt)
        kbuf, vbuf, split = pack_blocks(ik, sk, iv, sv, 4, *fmt)
        kb, vb = dv.buf(kbuf), dv.buf(vbuf)
        for n_heads in (16, 24):
            for pos in ([0, 63, 400, 8191, 9000] if quick else [0, 1, 63, 64, 400, 4459, 8190, 8191, 9000, 16380,
                                                                    29725, 32764]):
                for nrows in (1, 2, 3):
                    scale = 1.0 / math.sqrt(D)
                    q = rng.standard_normal((nrows, n_heads, D)).astype(np.float32) * 1.3
                    ref = reference(q, ik, sk, iv, sv, pos, n_heads, 4, scale, *fmt)
                    qbuf = dv.buf(q)
                    part = dv.zeros(n_heads * MAXB * (D + 2) * 4)
                    out = dv.zeros(nrows * n_heads * D * 4)
                    tpc, nch = run_new(dv, qbuf, kb, vb, split, part, out, pos, nrows, n_heads, 4, scale, fmt=fmt)
                    new = dv.read(out, (nrows, n_heads, D))
                    en = rel_err(new, ref)
                    worst_small[fmt] = max(worst_small.get(fmt, 0.0), en)
                    line = f"format {fmt} heads {n_heads}/4 rows {nrows} pos {pos:5d}: tpc {tpc:3d} nch {nch:3d}  {en:.2e}"
                    ok(np.all(np.isfinite(new)) and en < 2e-5, line)
        print(f"format {fmt}: worst relative error {worst_small[fmt]:.2e}")
    window_tests(dv, rng, quick)
    print(f"worst relative error: new {worst_new:.2e}, old {worst_old:.2e}")
    print(f"{checks - fails} / {checks} checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
