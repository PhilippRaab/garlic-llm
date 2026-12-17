"""Execute q27.cl's verify and fused commit on a CPU OpenCL device (e.g. PoCL).

Run: python tests/delta_decode27_test.py  (NumPy, PyOpenCL and 64-bit CPU device)
"""
from pathlib import Path

import numpy as np
import pyopencl as cl

SHADERS = Path(__file__).resolve().parents[1] / "shaders"
U, F = np.uint32, np.float32
DK = DV = 128
NK, NV, LAYERS, CAP = 16, 48, 2, 2
VD, CN = NV * DV, 2 * NK * DK + NV * DV
LD = CN + VD + 2 * NV + 32
EPS = F(1e-6)


def between(src, start, end):
    return src[src.index(start):src.index(end, src.index(start))]


def source():
    q27 = (SHADERS / "q27.cl").read_text()
    pf = (SHADERS / "prefill.h").read_text()
    return r"""
#define DK 128
#define DV 128
#define DELTA_SPLIT_ROWS
#define LID ((uint)get_local_id(0))
#define GID ((uint)get_group_id(0))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
static float rsq(float x) { return rsqrt(x); }
static float exp_(float x) { return exp2(x * 1.44269504f); }
kernel void layer_ptrs(global ulong* tab, uint i, global float* c, global char* s,
                       global const float* a, global const float* dt) {
    tab[4*i] = (ulong)c;
    tab[4*i+1] = (ulong)s;
    tab[4*i+2] = (ulong)a;
    tab[4*i+3] = (ulong)dt;
}
""" + between(pf, "// conv_silu (", '#include "delta_wy.h"') + between(
        q27, "#define S8_HEAD", "void delta_wy_rows_h").rsplit("kernel __attribute__", 1)[0] + between(
        q27, "// ---- several tokens a pass", "// ---- reference ternary products")


def main():
    cpu = [d for p in cl.get_platforms() for d in p.get_devices(device_type=cl.device_type.CPU)
           if d.address_bits == 64 and d.max_work_group_size >= 256]
    if not cpu:
        raise RuntimeError("A 64-bit CPU OpenCL device with 256-thread workgroups is required")
    ctx = cl.Context(cpu[:1])
    q = cl.CommandQueue(ctx)
    prg = cl.Program(ctx, source()).build(options=["-cl-std=CL1.2"])
    rng = np.random.default_rng(27)
    print(cpu[0].name)

    def buf(a):
        return cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def read(b, shape, dtype=F):
        a = np.empty(shape, dtype)
        cl.enqueue_copy(q, a, b).wait()
        return a

    def run(name, groups, threads, *args):
        getattr(prg, name)(q, (groups * threads,), (threads,), *args)

    def f32(shape, scale):
        return (rng.standard_normal(shape) * scale).astype(F)

    def delta(x, a, dt, state, gw, out):
        run("delta_rows_q8", NV, 256, x, a, dt, state, gw, out, U(NK), U(NV), EPS, U(LD), U(1))

    def legacy(x, a, dt, state, gw, out, rows, store):
        run("delta_rows_q8_v", NV, 256, x, a, dt, state, gw, out, U(NK), U(NV), EPS, U(LD), U(rows), U(store))

    conv_groups = (CN + 255) // 256
    layer_data = []
    for _ in range(LAYERS):
        codes = rng.integers(-127, 128, (NV, DK * DV), dtype=np.int8)
        scales = rng.uniform(0.0001, 0.002, (NV, DK * DV // 32)).astype(F)
        original = np.concatenate((codes.view(np.uint8), scales.view(np.uint8)), axis=1)
        a, dt, gw = buf(-np.abs(f32(NV, 0.3))), buf(f32(NV, 0.3)), buf(1 + f32(DV, 0.1))
        layer_data.append((original, a, dt, gw, f32((3, LD), 0.5), f32((CN, 3), 0.5), buf(f32((CN, 4), 0.3))))

    for rows in (1, 2, 3):
        raw_all = np.zeros((LAYERS, CAP, CN), F)
        xs_all = np.zeros((LAYERS, CAP, LD), F)
        verified = []
        max_err = 0.0
        for li, (original, a, dt, gw, x, conv, w) in enumerate(layer_data):
            cv, cv_ref = buf(conv), buf(conv)
            x0, xd = buf(x[:1]), buf(x[1:])
            run("conv_silu_rows", conv_groups, 256, x0, w, cv, U(CN), U(LD), U(1))
            run("conv_silu_rows", conv_groups, 256, buf(x[:1]), w, cv_ref, U(CN), U(LD), U(1))
            raw = buf(raw_all[li])
            if rows > 1:
                run("conv_silu_rows_v", conv_groups, 256, xd, w, cv, U(CN), U(LD), U(rows - 1), raw)
                raw_all[li] = read(raw, (CAP, CN))
                xs_all[li] = read(xd, (CAP, LD))
            np.testing.assert_array_equal(read(cv, conv.shape), read(cv_ref, conv.shape))
            x_all = buf(np.concatenate((read(x0, (1, LD)), xs_all[li]), axis=0))
            old, new = buf(original), buf(original)
            y0, yd, yn = (buf(np.full((rows, VD), np.nan, F)) for _ in range(3))
            delta(x0, a, dt, old, gw, y0)
            if rows > 1:
                legacy(xd, a, dt, old, gw, yd, rows - 1, 0)
            want = np.concatenate((read(y0, (rows, VD))[:1], read(yd, (rows, VD))[:rows - 1]))
            run("delta_rows_q8_decode", 4 * NV, 128, x_all, a, dt, new, yn, U(NK), U(NV), U(LD), U(rows))
            run("delta_rows_norm", rows * NV, 128, x_all, gw, yn, U(NK), U(NV), EPS, U(LD))
            got = read(yn, (rows, VD))
            np.testing.assert_array_equal(got, want)
            max_err = max(max_err, float(np.max(np.abs(got - want)) / np.max(np.abs(want))))
            saved = read(new, original.shape, np.uint8)
            np.testing.assert_array_equal(saved, read(old, original.shape, np.uint8))
            verified.append((saved, read(cv, conv.shape)))

        for accepted in range(rows):
            tab = buf(np.zeros(4 * LAYERS, np.uint64))
            states = []
            for li, (saved, conv) in enumerate(verified):
                _, a, dt, gw, *_ = layer_data[li]
                state, cv, ref, cv_ref = buf(saved), buf(conv), buf(saved), buf(conv)
                run("layer_ptrs", 1, 1, tab, U(li), cv, state, a, dt)
                if accepted:
                    run("conv_commit_n", conv_groups, 256, cv_ref, buf(raw_all[li]), U(CN), U(accepted))
                    legacy(buf(xs_all[li]), a, dt, ref, gw, buf(np.empty((accepted, VD), F)), accepted, 1)
                states.append((state, cv, ref, cv_ref, saved.shape, conv.shape))
            if accepted:
                run("recurrent_commit_q8_all", LAYERS * 4 * NV, 128,
                    tab, buf(raw_all), buf(xs_all), U(CN), U(NK), U(NV), U(LD), U(CAP), U(accepted))
            for state, cv, ref, cv_ref, ss, cs in states:
                np.testing.assert_array_equal(read(state, ss, np.uint8), read(ref, ss, np.uint8))
                np.testing.assert_array_equal(read(cv, cs), read(cv_ref, cs))
        print(f"{rows} row(s): exact outputs (relative error {max_err:.1e}); "
              f"exact conv and q8 state for accepted drafts 0..{rows - 1}")


if __name__ == "__main__":
    main()
