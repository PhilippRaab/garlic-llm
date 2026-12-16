"""The 27B's own GPU kernels (shaders/q27.cl) as compiled for the console (gfx701), run in kernels-27b's emulator of
that GPU (pc/gcn_emu.py: wave64, EXEC masks, local memory, barriers, loads that land only at their s_waitcnt) against
numpy: hadamard_rows, t1_mm_ref, mv_f16_rows, mv_i8_rows, probe_check, delta_step_h / _rows_h and the int8
state's delta_step_q8 / delta_rows_q8, and the kernels of several tokens a pass (delta_rows_q8_v, conv_silu_rows_v,
conv_commit_n: draft rows without storing the state, then the commit of those kept), and the ternary products with
4-bit scales over a tensor's first rows only (the drafts' logits). The emulator's floating point is not bit for bit
the GPU's (approximate exp / log), so results are compared with a tolerance.

Run (from the repository's root): python tests/q27_emu_test.py
(gcn_emu.py from pc/, or from the folder GARLIC_TERN names until the branches meet; skipped if it is not found)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
if os.environ.get("GARLIC_TERN"):
    sys.path.insert(0, os.environ["GARLIC_TERN"])
try:
    import gcn_emu as emu
except ImportError:
    print("gcn_emu.py not found (GARLIC_TERN): skipped")
    sys.exit(0)
import convert_27b as cv  # noqa: E402
import tern  # noqa: E402
from gpu import CLANG  # noqa: E402

rng = np.random.default_rng(3)
fails = checks = 0


def ok(cond, what):
    global fails, checks
    checks += 1
    print(f"  {'ok  ' if cond else 'FAIL'} {what}", flush=True)
    if not cond:
        fails += 1


def close(a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.abs(a - b).max() <= tol * max(1.0, np.abs(b).max())


with tempfile.TemporaryDirectory() as td:
    s_file = Path(td) / "q27.s"
    subprocess.run(CLANG + ["-DDELTA_SPLIT_ROWS", "-S", str(ROOT / "shaders" / "q27.cl"), "-o", str(s_file)], check=True)
    ASM = s_file.read_text()


def run(name, spec, args, groups, threads, mem):
    emu.run(emu.parse_kernel(ASM, name), mem, groups, threads, emu.pack_args(spec, *args))


def put(mem, arr):
    arr = np.ascontiguousarray(arr)
    a = mem.alloc(arr.nbytes)
    mem.write(a, arr)
    return a


# ---- hadamard_rows: y = H (D x) per block of 1024, 2 rows of 2048 ------------------------------------------------------
mem = emu.Memory(16 << 20)
W_, R_ = 2048, 2
x = rng.normal(0, 1, (R_, W_)).astype(np.float32)
sg = rng.choice([-1.0, 1.0], W_).astype(np.float32)
ax, asg, ay = put(mem, x), put(mem, sg), mem.alloc(R_ * W_ * 4)
run("hadamard_rows", "pppuuu", [ax, asg, ay, W_, W_, W_], R_ * W_ // 1024, 256, mem)
ok(close(mem.read(ay, R_ * W_).reshape(R_, W_), cv.rotate(x * sg[None, :], 1024), 1e-5), "hadamard_rows")

# ---- t1_mm_ref: 128 rows x 256 columns, 2 tokens, then accumulating ----------------------------------------------------
mem = emu.Memory(16 << 20)
R_, C_, N_ = 128, 256, 2
t = rng.choice([-1, 0, 1], (R_ * C_ // 128, 128)).astype(np.int8)
d = rng.uniform(0.01, 0.05, R_ * C_ // 128).astype(np.float16)
blocks = cv.ptq1_encode(t, d.view(np.uint16)).reshape(R_, -1)
dense = (t.astype(np.float32) * d.astype(np.float32)[:, None]).reshape(R_, C_)
X = rng.normal(0, 1, (N_, C_)).astype(np.float32)
aw = put(mem, np.frombuffer(cv.t1_tiles(blocks, C_).tobytes(), np.uint8))
aX, aY = put(mem, X), mem.alloc(N_ * (R_ + 8) * 4)
run("t1_mm_ref", "ppppuuuuuu", [aw, aw, aX, aY, C_, R_, N_, 0, C_, R_ + 8], R_ // 64 * N_, 256, mem)
Y = mem.read(aY, N_ * (R_ + 8)).reshape(N_, R_ + 8)[:, :R_]
ok(close(Y, X @ dense.T, 1e-5), "t1_mm_ref (2 tokens, rows 136 floats apart)")
run("t1_mm_ref", "ppppuuuuuu", [aw, aw, aX, aY, C_, R_, N_, 1, C_, R_ + 8], R_ // 64 * N_, 256, mem)
Y2 = mem.read(aY, N_ * (R_ + 8)).reshape(N_, R_ + 8)[:, :R_]
ok(close(Y2, 2 * (X @ dense.T), 1e-5), "t1_mm_ref accumulating")

# ---- mv_f16_rows / mv_i8_rows: 96 rows x 512, 2 tokens, outputs 100 floats apart ------------------------------------
mem = emu.Memory(16 << 20)
R_, C_, N_, LDY = 96, 512, 2, 100
Wf = rng.normal(0, 0.05, (R_, C_)).astype(np.float16)
X = rng.normal(0, 1, (N_, C_)).astype(np.float32)
aw, aX, aY = put(mem, Wf), put(mem, X), mem.alloc(N_ * LDY * 4)
run("mv_f16_rows", "pppuuuu", [aw, aX, aY, C_, R_, C_, LDY], R_ * N_, 256, mem)
ok(close(mem.read(aY, N_ * LDY).reshape(N_, LDY)[:, :R_], X @ Wf.astype(np.float32).T, 1e-5), "mv_f16_rows")
q = rng.integers(-127, 128, (R_, C_)).astype(np.int8)
sc = rng.uniform(1e-4, 1e-3, R_).astype(np.float32)
aq, asc = put(mem, q), put(mem, sc)
run("mv_i8_rows", "ppppuuuu", [aq, asc, aX, aY, C_, R_, C_, LDY], R_ * N_, 256, mem)
ok(close(mem.read(aY, N_ * LDY).reshape(N_, LDY)[:, :R_], X @ (q.astype(np.float32) * sc[:, None]).T, 1e-5),
   "mv_i8_rows")

# ---- probe_check: 300 resident rows, 40 probes ------------------------------------------------------------------------


def hash32(x):
    x = np.uint64(x) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7feb352d) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846ca68b) & 0xFFFFFFFF
    x ^= x >> 16
    return int(x)


for temp in (0.0, 0.7):
    mem = emu.Memory(16 << 20)
    NR, NG = 300, 40
    logits = rng.normal(0, 3, NR + NG).astype(np.float32)
    margin = rng.uniform(0, 4, NG).astype(np.float32)
    inv = 1 / temp if temp else 0.0
    gap = 2.9957 / inv if inv else 0.0
    seed, last = 12345, int(np.argmax(logits[:NR]))
    al, am, alast, aout = put(mem, logits), put(mem, margin), put(mem, np.array([last], np.uint32)), mem.alloc(256)
    run("probe_check", "puupfufpp", [al, NR, NG, am, inv, seed, gap, alast, aout], 1, 256, mem)
    out = mem.read(aout, 64, np.uint32)
    top = logits[:NR].max()
    want = sorted(g for g in range(NG) if logits[NR + g] + margin[g] >= top - gap)
    got = sorted(int(g) for g in out[4:4 + min(int(out[0]), 60)])
    ok(int(out[0]) == len(want) and got == want, f"probe_check T {temp}: the groups flagged ({len(want)})")
    f = out[1:4].view(np.float32)
    v = logits[last]
    if inv:
        salt = hash32(seed)
        u = ((hash32(salt ^ last) >> 8) + 0.5) / 16777216.0
        v = v * inv - np.log2(-np.log2(u) * 0.69314718) * 0.69314718
    ok(abs(f[0] - top) < 1e-6 and abs(f[1] - (top - gap)) < 1e-5 and abs(f[2] - v) < 1e-3, f"probe_check T {temp}: top, floor, value")


# ---- delta_step_h / delta_rows_h: 2 key heads, 6 value heads, the state in fp16 ---------------------------------------
NKH, NVH, DK, EPS = 2, 6, 128, 1e-6
KD, VD = NKH * DK, NVH * DK
LDX = 2 * KD + 2 * VD + 2 * NVH


def delta_ref(x, A, dt, S, gw):
    """One token, as delta_step (fp32), on a float32 copy of the state."""
    out = np.zeros(VD, np.float32)
    rep = NVH // NKH
    for h in range(NVH):
        kh = h // rep
        q = x[kh * DK:(kh + 1) * DK]
        k = x[KD + kh * DK:KD + (kh + 1) * DK]
        v = x[2 * KD + h * DK:2 * KD + (h + 1) * DK]
        z = x[2 * KD + VD + h * DK:2 * KD + VD + (h + 1) * DK]
        b, a = x[2 * KD + 2 * VD + h], x[2 * KD + 2 * VD + NVH + h]
        q = q / np.sqrt((q * q).sum() + 1e-6) / np.sqrt(DK)
        k = k / np.sqrt((k * k).sum() + 1e-6)
        sp = a + dt[h]
        sp = sp if sp > 20 else np.log1p(np.exp(sp))
        S[h] *= np.exp(A[h] * sp)
        delta = (v - S[h].T @ k) / (1 + np.exp(-b))
        S[h] += np.outer(k, delta)
        o = S[h].T @ q
        out[h * DK:(h + 1) * DK] = o / np.sqrt((o * o).mean() + EPS) * gw * (z / (1 + np.exp(-z)))
    return out


A = -rng.uniform(0.01, 0.3, NVH).astype(np.float32)
dt = rng.uniform(-2, 2, NVH).astype(np.float32)
gw = rng.uniform(0.8, 1.2, DK).astype(np.float32)
S0 = rng.normal(0, 0.05, (NVH, DK, DK)).astype(np.float16)
T_ = 3
xs = rng.normal(0, 1, (T_, LDX)).astype(np.float32)

mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, S0), put(mem, xs[0]), mem.alloc(VD * 4)
run("delta_step_h", "ppppppuuf", [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS], NVH, 256, mem)
Sref = S0.astype(np.float32)
want = delta_ref(xs[0], A, dt, Sref, gw)
ok(close(mem.read(aout, VD), want, 2e-3), "delta_step_h: output")
ok(close(mem.read(aS, NVH * DK * DK, np.float16).astype(np.float32).reshape(NVH, DK, DK), Sref.astype(np.float16).astype(np.float32), 2e-3),
   "delta_step_h: the state, rounded to fp16")

mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, S0), put(mem, xs), mem.alloc(T_ * VD * 4)
run("delta_rows_h", "ppppppuufuu", [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS, LDX, T_], NVH, 256, mem)
Sref = S0.astype(np.float32)
want = np.stack([delta_ref(xs[i], A, dt, Sref, gw) for i in range(T_)])   # (the state rounded once, at the end)
ok(close(mem.read(aout, T_ * VD).reshape(T_, VD), want, 2e-3), "delta_rows_h: 3 tokens' outputs")
ok(close(mem.read(aS, NVH * DK * DK, np.float16).astype(np.float32).reshape(NVH, DK, DK), Sref.astype(np.float16).astype(np.float32), 2e-3),
   "delta_rows_h: the state after them")

# ---- delta_step_q8 / delta_rows_q8: the state in int8 with a float per 32 values of a row ("g32") --------------------


def q8_pack(S):
    """(heads, DK, DK) float32 -> the kernel's bytes per head (q [DK][DK] int8, then scales [DK][DK / 32] float32),
    rounded as the kernel does it (127 / max with a float reciprocal), and the values they stand for."""
    g = S.reshape(NVH, DK, DK // 32, 32).astype(np.float32)
    m = np.abs(g).max(axis=3, keepdims=True)
    inv = np.where(m > 0, np.float32(127) / np.where(m > 0, m, np.float32(1)), np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(g * inv), -127, 127).astype(np.int8)
    sc = (m * np.float32(1 / 127)).astype(np.float32)
    raw = np.concatenate([q.reshape(NVH, -1).view(np.uint8), sc.reshape(NVH, -1).view(np.uint8)], axis=1)
    return raw, (q.astype(np.float32) * sc).reshape(NVH, DK, DK), q.reshape(NVH, DK, DK)


def q8_read(mem, a):
    raw = mem.read(a, NVH * (DK * DK + DK * DK // 32 * 4), np.uint8).reshape(NVH, -1)
    q = raw[:, :DK * DK].view(np.int8).reshape(NVH, DK, DK)
    sc = raw[:, DK * DK:].copy().view(np.float32).reshape(NVH, DK, DK // 32)
    return q, sc


def q8_same(mem, a, Sref, what):
    q, sc = q8_read(mem, a)
    _, _, qw = q8_pack(Sref)
    scw = (np.abs(Sref.reshape(NVH, DK, DK // 32, 32)).max(axis=3) * np.float32(1 / 127)).astype(np.float32)
    dq = np.abs(q.astype(np.int16) - qw.astype(np.int16))
    ok(close(sc, scw, 1e-5) and dq.max() <= 1 and (dq > 0).mean() < 0.01,
       f"{what}: the state in int8 ({int((dq > 0).sum())} of {dq.size} codes one step off, scales within 1e-5)")


S0f = rng.normal(0, 0.05, (NVH, DK, DK)).astype(np.float32)
S0f[1, 5, 32:64] = 0.0   # (a group of zeros: scale 0, codes 0)
raw0, S0q, _ = q8_pack(S0f)

mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs[0]), mem.alloc(VD * 4)
run("delta_step_q8", "ppppppuuf", [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS], NVH, 256, mem)
Sref = S0q.copy()
want = delta_ref(xs[0], A, dt, Sref, gw)
ok(close(mem.read(aout, VD), want, 2e-3), "delta_step_q8: output (from the int8 state)")
q8_same(mem, aS, Sref, "delta_step_q8")

mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs), mem.alloc(T_ * VD * 4)
run("delta_rows_q8", "ppppppuufuu", [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS, LDX, T_], NVH, 256, mem)
Sref = S0q.copy()
want = np.stack([delta_ref(xs[i], A, dt, Sref, gw) for i in range(T_)])   # (the state rounded once, at the end)
ok(close(mem.read(aout, T_ * VD).reshape(T_, VD), want, 2e-3), "delta_rows_q8: 3 tokens' outputs")
q8_same(mem, aS, Sref, "delta_rows_q8")
rows_state, rows_out = mem.read(aS, len(raw0.reshape(-1)), np.uint8).copy(), mem.read(aout, T_ * VD).copy()

# The sharded state update leaves raw activations. The join must use both shards' RMS, not one RMS per shard.
for name, initial, initial_f in (("delta_rows", S0f, S0f), ("delta_rows_h", S0, S0),
                                 ("delta_rows_q8", raw0, S0q)):
    mem = emu.Memory(32 << 20)
    aA, adt, agw, ax = (put(mem, a) for a in (A, dt, gw, xs))
    aS, aout = put(mem, initial), mem.alloc(T_ * VD * 4)
    args = [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS, LDX, T_]
    run(name, "ppppppuufuu", args, NVH, 256, mem)
    whole = mem.read(aout, T_ * VD)
    whole_state = mem.read(aS, initial.nbytes, np.uint8)
    mem.write(aS, initial)
    mem.write(aout, np.full(T_ * VD, np.nan, np.float32))
    run(name + "_split", "ppppppuufuu", args, 2 * NVH, 128, mem)
    run("delta_rows_norm", "pppuufu", [ax, agw, aout, NKH, NVH, EPS, LDX], T_ * NVH, 128, mem)

    Sref = initial_f.astype(np.float32)
    want = np.concatenate([delta_ref(row, A, dt, Sref, gw) for row in xs])
    got = mem.read(aout, T_ * VD)
    ok(close(got, want, 2e-3) and close(got, whole, 1e-5), f"{name}_split: matches full-head normalized output")
    if name == "delta_rows_q8":
        q8_same(mem, aS, Sref, name + "_split")
        ok(np.array_equal(mem.read(aS, initial.nbytes, np.uint8), whole_state),
           f"{name}_split: identical packed codes and scales to unsplit")
    else:
        state = mem.read(aS, initial.size, initial.dtype).reshape(Sref.shape)
        ok(close(state, Sref.astype(initial.dtype), 2e-3) and
           close(state, whole_state.view(initial.dtype).reshape(Sref.shape), 1e-5),
           f"{name}_split: state matches reference and unsplit")

# ---- several tokens a pass (chat/engine_spec27.inc): the token's row stored, the draft rows not, then the commit ----
# One token a pass: T_ passes of one row, the state stored (rounded to int8) and loaded back between them
V_SPEC, ROWS_SPEC = "ppppppuufuuu", "ppppppuufuu"
mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs), mem.alloc(T_ * VD * 4)
one_state = []
for i in range(T_):
    run("delta_rows_q8", ROWS_SPEC, [ax + i * LDX * 4, aA, adt, aS, agw, aout + i * VD * 4, NKH, NVH, EPS, LDX, 1], NVH, 256, mem)
    one_state.append(mem.read(aS, len(rows_state), np.uint8).copy())
one_out = mem.read(aout, T_ * VD).copy().reshape(T_, VD)
Sref = S0q.copy()
want = []
for i in range(T_):
    want.append(delta_ref(xs[i], A, dt, Sref, gw))
    _, Sref, _ = q8_pack(Sref)
ok(close(one_out, np.stack(want), 2e-3) and not np.array_equal(one_state[-1], rows_state),
   "one token a pass: the outputs with the state rounded after each (not the state a batch of 3 leaves)")
bits = lambda a: np.ascontiguousarray(a, np.float32).view(np.uint32)
# delta_rows_q8_v rounds between its rows: with store 1 it is those T_ passes, bit for bit
mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs), mem.alloc(T_ * VD * 4)
run("delta_rows_q8_v", V_SPEC, [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS, LDX, T_, 1], NVH, 256, mem)
ok(np.array_equal(mem.read(aS, len(rows_state), np.uint8), one_state[-1]) and
   np.array_equal(bits(mem.read(aout, T_ * VD)), bits(one_out.reshape(-1))),
   "delta_rows_q8_v over 3 rows, store 1 = 3 passes of one row, state and outputs bit for bit")
# the pass: row 0 with delta_rows_q8 (the state after the token stored), rows 1.. with store 0 from that state
mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs), mem.alloc(T_ * VD * 4)
run("delta_rows_q8", ROWS_SPEC, [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS, LDX, 1], NVH, 256, mem)
state1 = mem.read(aS, len(rows_state), np.uint8).copy()
run("delta_rows_q8_v", V_SPEC, [ax + LDX * 4, aA, adt, aS, agw, aout + VD * 4, NKH, NVH, EPS, LDX, T_ - 1, 0], NVH, 256, mem)
ok(np.array_equal(state1, one_state[0]) and np.array_equal(mem.read(aS, len(rows_state), np.uint8), state1),
   "draft rows (store 0): the state left as the token's row stored it")
ok(np.array_equal(bits(mem.read(aout, T_ * VD)), bits(one_out.reshape(-1))),
   "the pass: the token's output and the drafts' = one token a pass, bit for bit")
# the commit of j drafts kept: the delta rule over their rows again, stored: the state one token a pass has then
for j in range(1, T_):
    mem.write(aS, state1)
    run("delta_rows_q8_v", V_SPEC, [ax + LDX * 4, aA, adt, aS, agw, aout + VD * 4, NKH, NVH, EPS, LDX, j, 1], NVH, 256, mem)
    ok(np.array_equal(mem.read(aS, len(rows_state), np.uint8), one_state[j]),
       f"commit of {j} draft{'s' if j > 1 else ''}: the state of one token a pass, bit for bit")
# (the token's own kernel, delta_step_q8, against a pass of one row)
mem = emu.Memory(32 << 20)
aA, adt, agw = put(mem, A), put(mem, dt), put(mem, gw)
aS, ax, aout = put(mem, raw0), put(mem, xs[0]), mem.alloc(VD * 4)
run("delta_step_q8", "ppppppuuf", [ax, aA, adt, aS, agw, aout, NKH, NVH, EPS], NVH, 256, mem)
step_same = (np.array_equal(mem.read(aS, len(rows_state), np.uint8), one_state[0]),
             np.array_equal(bits(mem.read(aout, VD)), bits(one_out[0])))
print(f"  note delta_step_q8 against delta_rows_q8 with one row: state {'the same bytes' if step_same[0] else 'differs'}, "
      f"output {'the same bits' if step_same[1] else 'differs in ' + str(int((bits(mem.read(aout, VD)) != bits(one_out[0])).sum())) + ' values'}")

# the conv: draft rows without storing (their raw inputs kept), then the commit = conv_silu_rows over those rows
CN, CR = 700, 3
cw = rng.normal(0, 0.5, (CN, 4)).astype(np.float32)
cs0 = rng.normal(0, 1, (CN, 3)).astype(np.float32)
cx = rng.normal(0, 1, (CR, CN + 20)).astype(np.float32)   # (ldx > n: the columns after are not the conv's)
mem = emu.Memory(4 << 20)
aw, ast, axc = put(mem, cw), put(mem, cs0), put(mem, cx)
run("conv_silu_rows", "pppuuu", [axc, aw, ast, CN, CN + 20, CR], (CN + 255) // 256, 256, mem)
want_out, want_state = mem.read(axc, CR * (CN + 20)).reshape(CR, CN + 20).copy(), mem.read(ast, CN * 3).copy()
mem = emu.Memory(4 << 20)
aw, ast, axc, araw = put(mem, cw), put(mem, cs0), put(mem, cx), mem.alloc(CR * CN * 4)
run("conv_silu_rows_v", "pppuuup", [axc, aw, ast, CN, CN + 20, CR, araw], (CN + 255) // 256, 256, mem)
ok(np.array_equal(mem.read(axc, CR * (CN + 20)).reshape(CR, CN + 20).view(np.uint32), want_out.view(np.uint32)) and
   np.array_equal(mem.read(ast, CN * 3), cs0.reshape(-1)) and
   np.array_equal(mem.read(araw, CR * CN).reshape(CR, CN), cx[:, :CN]),
   "conv_silu_rows_v: conv_silu_rows' outputs, the state untouched, the raw inputs kept")
for j in range(CR + 1):
    mem.write(ast, cs0)
    run("conv_commit_n", "ppuu", [ast, araw, CN, j], (CN + 255) // 256, 256, mem)
    hist = np.concatenate([cs0.T, cx[:j, :CN]])[-3:].T   # (the last 3 inputs of each channel)
    ok(np.array_equal(mem.read(ast, CN * 3).reshape(CN, 3), hist), f"conv_commit_n: {j} rows shifted in")
run("conv_commit_n", "ppuu", [ast, araw, CN, 0], (CN + 255) // 256, 256, mem)   # (CR rows committed above: the same
ok(np.array_equal(mem.read(ast, CN * 3), want_state), "conv_commit_n of every row = conv_silu_rows' state")   # state)

# ---- the ternary products with 4-bit scales over a tensor's first rows only (the MTP head's drafts, t27_tl4r) ----
# The grid covers the tiles of R rows; the kernel is told the whole tensor's tiles, where pack_scales_u4 leaves the
# 16 multipliers (after every tile's rows). Against pc/tern.py's scales_from_u4, and bit for bit the first R rows of
# the whole product. With the tiles of R instead (what the engine passed before), the kernel takes 16 rows' largest
# scales for the multipliers: the case must tell the two apart.
TM, TK, TR = 741, 1024, 320          # 12 tiles (the last one partial), 8 blocks; 5 tiles wanted: the 8-wave group's
t_nb, t_tiles = TK // 128, (TM + 63) // 64   # tiles 5..7 are past R and write nothing
t_pats = tern.patterns_t7()
t_codes = rng.integers(0, 81, (TM, TK // 4), dtype=np.int32)
t_trits = tern.weights_from_codes(t_codes, t_pats)
t_sc = (np.abs(rng.standard_normal((TM, t_nb))) * 0.02 + 1e-3).astype(np.float16)
t_scb, t_srow = tern.pack_scales_u4(t_sc, tern.scale_table_example())
t_s = tern.scales_from_u4(t_scb, t_srow, TM).astype(np.float64)
SENT = np.float32(12345.0)
for t_name, t_nt, t_waves, t_float, t_splits in (("tmv_t13_n1_w8_r1_pg_s4", 1, 8, 0, (1, 2)),   # (the drafts' kernel)
                                                 ("tmv_t13_n1_w4_r1_pg_s4", 1, 4, 0, (1,)),
                                                 ("tmv_t13_n1_w8_r1_s4", 1, 8, 0, (1,)),
                                                 ("tmv_t13_n2_w8_r1_x_s4", 2, 8, 0, (1,)),
                                                 ("tmv_t13_n3_w8_r1_x_s4", 3, 8, 0, (1,)),
                                                 ("tmv_t13_n4_w8_r1_c1_s4", 4, 8, 0, (1, 2)),    # (the prompt's
                                                 ("tmv_t13_n6_w16_r1_c2_s4", 6, 16, 0, (1, 2)),  # batches)
                                                 ("tmv_t13_n1_w8_r1_f_s4", 1, 8, 1, (1,))):
    if t_float:
        t_x = rng.standard_normal((t_nt, TK)).astype(np.float32)
        t_dx = np.ones((t_nt, t_nb), np.float32)
        t_I = np.einsum("rbk,nbk->nrb", t_trits.astype(np.float64).reshape(TM, t_nb, 128),
                        t_x.astype(np.float64).reshape(t_nt, t_nb, 128))
    else:
        t_x8 = rng.integers(-127, 128, (t_nt, TK)).astype(np.int8)
        t_dx = (np.abs(rng.standard_normal((t_nt, t_nb))) * 0.05 + 1e-3).astype(np.float32)
        t_I = tern.ref_int(t_trits, t_x8)
    t_ref = tern.ref_y(t_I, t_s, t_dx)
    mem = emu.Memory(32 << 20)
    a_codes, a_sc = put(mem, tern.pack_tl4(t_codes, 81, 13, skew=True)), put(mem, t_scb)
    a_pat, a_dx, a_srow = put(mem, t_pats.astype(np.int32)), put(mem, t_dx), put(mem, t_srow)
    a_x = put(mem, t_x if t_float else tern.pack_x8(t_x8))
    t_per = 64 * t_waves

    def tmv(rows, ntiles, split):
        """The kernel over the tiles of `rows` (the grid), told `ntiles`: y [split][nt][TM], SENT where not written."""
        a_y = put(mem, np.full(split * t_nt * TM, SENT, np.float32))
        groups = ((rows + 63) // 64 * 64 + t_per - 1) // t_per
        run(t_name, "ppppppuuuuuup", [a_codes, a_sc, a_pat, a_x, a_dx, a_y, TK, rows, ntiles, split, TM, 0, a_srow],
            groups * split, t_per, mem)
        return mem.read(a_y, split * t_nt * TM).reshape(split, t_nt, TM).copy()

    for t_split in t_splits:
        whole, part = tmv(TM, t_tiles, t_split), tmv(TR, t_tiles, t_split)
        what = f"{t_name}, the first {TR} of {TM} rows" + (f", split {t_split}" if t_split > 1 else "")
        err = np.abs(part[:, :, :TR].sum(axis=0) - t_ref[:, :TR]).max() / np.abs(t_ref).max()
        ok(err < 1e-5, f"{what}: scales_from_u4's values (rel {err:.1e})")
        ok(np.array_equal(part[:, :, :TR].view(np.uint32), whole[:, :, :TR].view(np.uint32)) and
           np.all(part[:, :, TR:] == SENT) and np.all(whole != SENT),
           f"{what}: the whole product's bits, nothing written past them")
    old = tmv(TR, (TR + 63) // 64, 1)
    err = np.abs(old[0, :, :TR] - t_ref[:, :TR]).max() / np.abs(t_ref).max()
    ok(err > 1e-2, f"{t_name} told the tiles of {TR} rows: other values (rel {err:.1e}), the case tells them apart")

print(f"{checks} checks, {fails} failed")
sys.exit(1 if fails else 0)
