"""Run the actual 2D kernels against swar8.h's unchanged OpenCL C reference on a CPU.

Run: python tests/swar_gemm_test.py  (requires NumPy, PyOpenCL and a CPU device, e.g. PoCL)
"""
import numpy as np
import pyopencl as cl

from swar16_test import SRC, inline_includes, to_q3s, to_q4s


def main():
    cpu = [d for p in cl.get_platforms() for d in p.get_devices(device_type=cl.device_type.CPU)
           if d.max_work_group_size >= 512]
    if not cpu:
        raise RuntimeError("A CPU OpenCL device with 512-thread workgroups is required")
    ctx = cl.Context(cpu[:1])
    queue = cl.CommandQueue(ctx)
    code = SRC + """
typedef int4 int4v;
typedef float4 float4v;
#include "swar_gemm.h"
"""
    # The prelude in swar16_test expands half scales losslessly to float and
    # defines the int24 MAD as a wrapping operation (both operands fit int24).
    prog = cl.Program(ctx, inline_includes(code)).build(options=["-cl-std=CL1.2"])
    print(cpu[0].name, flush=True)

    def buf(a):
        return cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    rng = np.random.default_rng(2028)
    U = np.uint32
    gate = buf(np.ones(1, dtype=U))
    shapes = [(4, 12416, 4096), (4, 4096, 4096), (3, 24576, 4096), (4, 4096, 12288), (4, 10240, 4096)]
    for bits, rows, cols in shapes:
        nb = cols // 32
        pack = to_q4s if bits == 4 else to_q3s
        q = rng.integers(0, 1 << bits, (rows, cols), dtype=np.uint8)
        d = rng.uniform(0.01, 0.2, (rows, nb)).astype(np.float16)
        wb, sb = pack(q, d)
        del q, d
        w, sc = buf(np.frombuffer(wb, U)), buf(np.frombuffer(sb, np.float16).astype(np.float32))
        del wb, sb
        x = rng.integers(-127, 128, (64, nb, 32), dtype=np.int32)
        dx = rng.uniform(0.001, 0.015, (64, nb)).astype(np.float32)
        init = (-8 * 65537 * x.sum(axis=-1)).astype(np.int32)
        # CPU executes the exact 8-token reference indexing, packed dot,
        # and wave reduction, rather than a dense dequantized matmul.
        waves = 8 if bits == 4 else 4
        ref8 = cl.Kernel(prog, "ref8_w8" if bits == 4 else "ref3_8_w4")
        variants = [(f"swar_gemm16_q{bits}s", 128, 16, 1), (f"swar_gemm32_q{bits}s", 128, 32, 1)]
        if bits == 4:
            variants += [("swar_gemm16_r64_q4s", 64, 16, 1), ("swar_gemm16_s2_q4s", 128, 16, 2),
                         ("swar_gemm16_s4_q4s", 128, 16, 4)]

        def run(k, threads, groups, a, b, start, acc=0, gate_buf=None):
            y = buf(start)
            k(queue, (groups * threads,), (threads,), w, sc, buf(x[a:b]), buf(dx[a:b]), buf(init[a:b]),
              y, U(cols), U(rows), U(acc), gate_buf)
            out = np.empty_like(start)
            cl.enqueue_copy(queue, out, y).wait()
            return out

        tiles = rows // 128
        ref = np.concatenate([run(ref8, waves * 64, tiles, i, i + 8, np.full((8, rows), np.nan, np.float32))
                              for i in range(0, 64, 8)])
        for kname, tr, tn, split in variants:
            tiled = cl.Kernel(prog, kname)
            for n in (16, 32, 64):
                if n < tn or cols % (64 * split if split > 1 else (32 if tn == 32 else 64)):
                    continue
                groups = (rows // tr) * (n // tn) * split
                if split > 1:
                    yp = run(tiled, 256, groups, 0, n, np.full((split, n, rows), np.nan, np.float32), n * rows)
                    got = yp.sum(axis=0)
                else:
                    got = run(tiled, 256, groups, 0, n, np.full((n, rows), np.nan, np.float32))
                assert np.isfinite(got).all() and np.isfinite(ref[:n]).all()
                err = np.abs(got - ref[:n])
                maxabs = np.max(err)
                denom = np.abs(ref[:n])
                nonzero = denom != 0
                maxrel = np.max(err[nonzero] / denom[nonzero])
                normalized = maxabs / np.max(denom)
                print(f"{kname} {rows}x{cols} n={n}: max abs={maxabs:.6g}, max rel (nonzero ref)={maxrel:.6g}, "
                      f"normalized max error={normalized:.6g}", flush=True)
                assert normalized <= 1e-4
                if n == tn and split == 1:
                    initial = rng.standard_normal(got.shape).astype(np.float32)
                    np.testing.assert_allclose(run(tiled, 256, groups, 0, n, initial, 1), got + initial, atol=1e-5)
                    np.testing.assert_array_equal(run(tiled, 256, groups, 0, n, initial, 1, gate), initial)
    print("all shape/variant/batch cases passed (including accumulation and gate)")


if __name__ == "__main__":
    main()
