"""Run the 16-token SWAR kernels on a PC OpenCL device against a NumPy dot product and two 8-token calls.

Run: python tests/swar16_test.py  (needs NumPy, pyopencl and an OpenCL device)
"""
import numpy as np

from attn_tq_test import inline_includes
from convert_9b_q4s import to_q3s, to_q4s


# Portable equivalents of the GCN lane ID broadcast and wrapping signed 24-bit MAD.
# PoCL does not need fp16 support: the fp16 scales are expanded losslessly to float2 before upload.
SRC = r"""
#define LID ((uint)get_local_id(0))
#define GID ((uint)get_group_id(0))
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)
#define __builtin_amdgcn_readfirstlane(x) (x)
#define SWAR_MAD(a, p, x) ((a) = as_int(as_uint(a) + (uint)(p) * (uint)(x)))
#define SWAR_MVS(name, n, waves, split) SWAR_MVS_R(name, n, waves, split, n)
#define SWAR3_MVS(name, n, waves, split) SWAR3_MVS_R(name, n, waves, split, n)
typedef uint2 uint2v;
typedef uint4 uint4v;
typedef float2 half2v;
#define SWAR8_NO_O5
#define SWAR16_KERNELS
#include "swar8.h"
SWAR_MVS_R(ref8_w4, 8, 4, 1, 4)
SWAR_MVS_R(ref8_w8, 8, 8, 1, 4)
SWAR3_MVS_R(ref3_8_w4, 8, 4, 1, 4)
SWAR3_MVS_R(ref3_8_w8, 8, 8, 1, 4)
"""


def main():
    try:
        import pyopencl as cl
    except ImportError:
        print("SKIP: pyopencl is not installed")
        return 0
    try:
        devices = [d for p in cl.get_platforms() for d in p.get_devices() if d.max_work_group_size >= 512]
    except cl.LogicError:
        devices = []
    if not devices:
        print("SKIP: no OpenCL device with 512-thread workgroups")
        return 0
    ctx = cl.Context([devices[0]])
    queue = cl.CommandQueue(ctx)
    prog = cl.Program(ctx, inline_includes(SRC)).build(options=["-cl-std=CL1.2", "-cl-opt-disable"])

    def buf(a):
        return cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    rng = np.random.default_rng(2027)
    rows, nb = 256, 19  # two weight tiles and a partial block stride for both 4 and 8 waves
    cols = nb * 32
    x = rng.integers(-127, 128, (16, nb, 32), dtype=np.int32)
    dx = rng.uniform(0.001, 0.015, (16, nb)).astype(np.float32)
    init = (-8 * 65537 * x.sum(axis=-1)).astype(np.int32)
    initial = rng.standard_normal((16, rows)).astype(np.float32)
    gate = buf(np.ones(1, dtype=np.uint32))
    U = np.uint32
    for bits, pack, p16, p8 in ((4, to_q4s, "swar_mv16", "ref8"), (3, to_q3s, "swar3_mv16", "ref3_8")):
        q = rng.integers(0, 1 << bits, (rows, cols), dtype=np.int32)
        d = rng.uniform(0.01, 0.2, (rows, nb)).astype(np.float16)
        wb, sb = pack(q, d)
        w = buf(np.frombuffer(wb, np.uint32))
        sc = buf(np.frombuffer(sb, np.float16).astype(np.float32))
        dots = np.einsum("tbi,rbi->trb", x, (q - (1 << (bits - 1))).reshape(rows, nb, 32))
        ref = (dots * dx[:, None, :] * d[None, :, :]).sum(axis=-1)

        def run(name, waves, a, z, acc, gate_buf=None):
            start = initial[a:z] if acc else np.full((z - a, rows), np.nan, np.float32)
            y = buf(start)
            cl.Kernel(prog, name)(queue, (rows // 128 * waves * 64,), (waves * 64,), w, sc, buf(x[a:z]),
                                  buf(dx[a:z]), buf(init[a:z]), y, U(cols), U(rows), U(acc), gate_buf)
            out = np.empty_like(start)
            cl.enqueue_copy(queue, out, y).wait()
            return out

        for waves in (4, 8):
            name = f"{p16}_w{waves}_r4"
            got = run(name, waves, 0, 16, 0)
            two = np.concatenate([run(f"{p8}_w{waves}", waves, a, a + 8, 0) for a in (0, 8)])
            md = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
            assert md <= 1e-4, (name, md)
            np.testing.assert_array_equal(got, two)
            np.testing.assert_array_equal(run(name, waves, 0, 16, 1), got + initial)
            np.testing.assert_array_equal(run(name, waves, 0, 16, 1, gate), initial)
            print(f"{name}: md={md:.2e}, matches 8+8, accumulation and gate OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
