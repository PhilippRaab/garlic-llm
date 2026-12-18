"""Qwen3.5-9B vision tower (model.visual.*) -> models/qwen3.5-9b-vis.bin + .json and chat/assets_9b/vis.idx (M2).

Matrices in q8i (below). Q4 was the plan but is too coarse for this tower: per-token cosine vs the fp reference
0.54 worst / 0.935 mean on tests/vision/shapes.png, the error growing from block 10 where a |x| ~ 275 activation
outlier appears; q8 gives 0.965 worst (a few low-norm tokens), 0.9977 at the 1st percentile, 0.9996 mean.
Patch embed and position table in fp16; norms and biases in fp32 (a few KiB each,
and the residual reaches |x| ~ 1.3e4 in block 26, so nothing near it is rounded more than needed).

MLP width 4304 is not a multiple of 32 / 64: fc1 gets zero rows and fc2 zero columns up to 4352 (fc1 bias padded
with 0, gelu_tanh(0) = 0, so the padded lanes add nothing). Every other shape already fits.

q8i: like q4i (pc/q4.py) so a batched kernel is mm_q4i_rows with another unpack: tiles of 64 rows; per tile and
block of 32 columns the 64 rows' 32 int8 weights back to back (2 x uint4 per lane), then (separately) one fp16 scale
per row and block in the same order. w = q * d, d = max |w| / 127 of the block.

File: [patch_w][patch_b][pos] then 27 blocks, each one contiguous run starting on a 4 KiB boundary (the GPU streams
one block at a time), then the merger. Inside a run each tensor starts on 256 bytes.
  block i: norm1_w norm1_b qkv qkv_b proj proj_b norm2_w norm2_b fc1 fc1_b fc2 fc2_b
  merger : norm_w norm_b fc1 fc1_b fc2 fc2_b

vis.idx (little endian):
  "PMVS", u32 version 1, char[128] path on the console, u64 file size, u32 record count
  u32 x 12: depth, hidden, heads, mlp (padded), mlp (true), patch, temporal patch, merge, pos side, out hidden,
            in channels, block alignment
  records "<QQIIQI" (offset, size, rows, cols, scales offset inside the record, fmt) in the order above.
  fmt as pc/convert_9b_q4s.py plus 0 = f32, 9 = f16, 10 = q8i.

  python convert_vision.py --snapshot D:/garlic-build/hf     -> convert
  python convert_vision.py --snapshot D:/garlic-build/hf --check [images...]
      -> runs pc/vision_ref.py on the dequantized file and compares with tests/vision/out/<image>_ref.npy:
         pass = per-token cosine mean >= 0.999 and 1st percentile >= 0.995 on every image
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

NAME = "qwen3.5-9b-vis"
OUT = ROOT / "models" / f"{NAME}.bin"
IDX_OUT = ROOT / "chat" / "assets_9b"
TESTS = ROOT / "tests" / "vision"
FMT = {"f32": 0, "f16": 9, "q8i": 10}
BLOCK_ALIGN, TENSOR_ALIGN = 4096, 256
BLOCK_KEYS = ["norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
              "norm2.weight", "norm2.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
              "mlp.linear_fc2.weight", "mlp.linear_fc2.bias"]
MERGER_KEYS = ["norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight",
               "linear_fc2.bias"]
HEAD_KEYS = ["patch_embed.proj.weight", "patch_embed.proj.bias", "pos_embed.weight"]


def pad_to(n, m):
    return (n + m - 1) // m * m


def quantize_q8(w):
    """w [rows, cols] -> (int8 [rows, cols], fp16 scales [rows, cols / 32]); d = max |w| / 127 per block of 32."""
    b = w.astype(np.float32).reshape(w.shape[0], -1, 32)
    d16 = (np.abs(b).max(axis=2) / 127.0).astype(np.float16)
    d16[d16 == 0] = 1.0
    q = np.clip(np.rint(b / d16.astype(np.float32)[..., None]), -127, 127).astype(np.int8)
    return q.reshape(w.shape), d16


def dequantize_q8(q, d16):
    return (q.reshape(q.shape[0], -1, 32).astype(np.float32) * d16.astype(np.float32)[..., None]).reshape(q.shape)


def interleave_q8(q, d16):
    """-> q8i: (weights bytes, scales bytes)."""
    rows, cols = q.shape
    nb = cols // 32
    w = q.reshape(rows // 64, 64, nb, 32).transpose(0, 2, 1, 3)
    sc = d16.reshape(rows // 64, 64, nb).transpose(0, 2, 1)
    return np.ascontiguousarray(w).tobytes(), np.ascontiguousarray(sc).tobytes()


def record_order(depth):
    return HEAD_KEYS + [f"blocks.{i}.{k}" for i in range(depth) for k in BLOCK_KEYS] + [f"merger.{k}" for k in MERGER_KEYS]


def load_config(snapshot):
    return json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["vision_config"]


def resolve_snapshot(snapshot, repo):
    """Return a local snapshot Path. When --snapshot is omitted, download only config.json,
    model.safetensors.index.json, and the shard(s) containing model.visual.* from `repo` via huggingface_hub."""
    if snapshot is not None:
        return snapshot
    from huggingface_hub import hf_hub_download
    cfg_path = Path(hf_hub_download(repo, "config.json"))
    idx_path = Path(hf_hub_download(repo, "model.safetensors.index.json"))
    wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted({v for k, v in wm.items() if k.startswith("model.visual.")})
    for shard in shards:
        print(f"fetching {repo}/{shard} ...", flush=True)
        hf_hub_download(repo, shard)
    return cfg_path.parent


def convert(snapshot, out_path=OUT, write_idx=True):
    from vision_ref import ShardStore
    cfg = load_config(snapshot)
    wm = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    store = ShardStore(snapshot, wm)
    depth, hidden, mlp = cfg["depth"], cfg["hidden_size"], cfg["intermediate_size"]
    mlp_pad = pad_to(mlp, 64)
    get = lambda n: store.array("model.visual." + n)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = open(out_path, "wb")
    tensors, stats = {}, {}

    def align(m):
        out.write(b"\0" * ((-out.tell()) % m))

    def put(key, data, fmt, rows=0, cols=0, scales=0, shape=None):
        align(TENSOR_ALIGN)
        tensors[key] = dict(offset=out.tell(), size=len(data), rows=rows, cols=cols, scales=scales, fmt=fmt,
                            shape=list(shape) if shape is not None else None)
        out.write(data)

    def f32(key, a):
        put(key, np.ascontiguousarray(a, np.float32).tobytes(), "f32", cols=a.size, shape=a.shape)

    def f16(key, a):
        a = a.reshape(a.shape[0], -1)
        h = a.astype(np.float16)
        if not np.isfinite(h).all():
            sys.exit(f"{key}: out of fp16 range (max |w| {np.abs(a).max()})")
        stats[key] = float(np.linalg.norm(h.astype(np.float32) - a) / np.linalg.norm(a))
        put(key, h.tobytes(), "f16", rows=a.shape[0], cols=a.shape[1], shape=a.shape)

    def q8i(key, w, rows=None, cols=None):
        rows, cols = rows or w.shape[0], cols or w.shape[1]
        if (rows, cols) != w.shape:
            p = np.zeros((rows, cols), np.float32)
            p[:w.shape[0], :w.shape[1]] = w
            w = p
        assert rows % 64 == 0 and cols % 32 == 0, (key, rows, cols)
        q, d16 = quantize_q8(w)
        stats[key] = float(np.linalg.norm(dequantize_q8(q, d16) - w) / np.linalg.norm(w))
        wb, sc = interleave_q8(q, d16)
        put(key, wb + sc, "q8i", rows=rows, cols=cols, scales=len(wb), shape=(rows, cols))

    def bias(key, b, n=None):
        if n and n != b.size:
            b = np.concatenate([b, np.zeros(n - b.size, np.float32)])
        f32(key, b)

    t0 = time.time()
    f16("patch_embed.proj.weight", get("patch_embed.proj.weight"))      # [1152, 3 * 2 * 16 * 16]
    f32("patch_embed.proj.bias", get("patch_embed.proj.bias"))
    f16("pos_embed.weight", get("pos_embed.weight"))
    for i in range(depth):
        align(BLOCK_ALIGN)
        p = f"blocks.{i}."
        for k in ("norm1.weight", "norm1.bias"):
            f32(p + k, get(p + k))
        q8i(p + "attn.qkv.weight", get(p + "attn.qkv.weight"))
        f32(p + "attn.qkv.bias", get(p + "attn.qkv.bias"))
        q8i(p + "attn.proj.weight", get(p + "attn.proj.weight"))
        f32(p + "attn.proj.bias", get(p + "attn.proj.bias"))
        for k in ("norm2.weight", "norm2.bias"):
            f32(p + k, get(p + k))
        q8i(p + "mlp.linear_fc1.weight", get(p + "mlp.linear_fc1.weight"), rows=mlp_pad)
        bias(p + "mlp.linear_fc1.bias", get(p + "mlp.linear_fc1.bias"), mlp_pad)
        q8i(p + "mlp.linear_fc2.weight", get(p + "mlp.linear_fc2.weight"), cols=mlp_pad)
        f32(p + "mlp.linear_fc2.bias", get(p + "mlp.linear_fc2.bias"))
        print(f"block {i}: done ({time.time() - t0:.0f} s)", flush=True)
    align(BLOCK_ALIGN)
    for k in MERGER_KEYS:
        w = get("merger." + k)
        (q8i if w.ndim == 2 else f32)("merger." + k, w)
    size = out.tell()
    out.close()
    store.close()

    blocks = [(tensors[f"blocks.{i}.norm1.weight"]["offset"],
               tensors[f"blocks.{i}.mlp.linear_fc2.bias"]["offset"] + tensors[f"blocks.{i}.mlp.linear_fc2.bias"]["size"])
              for i in range(depth)]
    meta = {"config": dict(cfg, mlp_padded=mlp_pad), "size": size, "tensors": tensors,
            "block_bytes": [b - a for a, b in blocks], "rel_err": stats}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=0))
    if write_idx:
        write_index(meta)
    q8 = [v for k, v in stats.items() if tensors[k]["fmt"] == "q8i"]
    print(f"{out_path.name}: {size / 2**20:.1f} MiB, block run {max(meta['block_bytes']) / 2**20:.2f} MiB; "
          f"q8 relative error mean {np.mean(q8):.5f} max {max(q8):.5f}; "
          f"fp16 patch {stats['patch_embed.proj.weight']:.1e} pos {stats['pos_embed.weight']:.1e}; {time.time() - t0:.0f} s")


def write_index(meta):
    c, t = meta["config"], meta["tensors"]
    order = record_order(c["depth"])
    path = f"/data/{NAME}.bin".encode()
    head = struct.pack("<4sI128sQI", b"PMVS", 1, path, meta["size"], len(order))
    head += struct.pack("<12I", c["depth"], c["hidden_size"], c["num_heads"], c["mlp_padded"], c["intermediate_size"],
                        c["patch_size"], c["temporal_patch_size"], c["spatial_merge_size"],
                        int(round(c["num_position_embeddings"] ** 0.5)), c["out_hidden_size"], c["in_channels"],
                        BLOCK_ALIGN)
    recs = b"".join(struct.pack("<QQIIQI", t[k]["offset"], t[k]["size"], t[k]["rows"], t[k]["cols"], t[k]["scales"],
                                FMT[t[k]["fmt"]]) for k in order)
    IDX_OUT.mkdir(parents=True, exist_ok=True)
    (IDX_OUT / "vis.idx").write_bytes(head + recs)
    print(f"vis.idx: {len(order)} records, weights at {path.decode()}")


# ---- check -------------------------------------------------------------------------------------------------------

def read_q8i_matrix(f, t):
    """q8i record -> dequantized float32 [rows, cols] (inverse of interleave_q8)."""
    rows, cols = t["rows"], t["cols"]
    nb = cols // 32
    f.seek(t["offset"])
    raw = f.read(t["size"])
    q = np.frombuffer(raw[:t["scales"]], np.int8).reshape(rows // 64, nb, 64, 32).transpose(0, 2, 1, 3)
    sc = np.frombuffer(raw[t["scales"]:], np.float16).reshape(rows // 64, nb, 64).transpose(0, 2, 1)
    return dequantize_q8(q.reshape(rows, cols), sc.reshape(rows, nb))


class FileWeights:
    """get(name) for vision_ref.VisionTower, read from the converted file (nothing cached: low memory)."""

    def __init__(self, path, meta):
        self.f, self.t = open(path, "rb"), meta["tensors"]

    def __call__(self, name):
        t = self.t[name]
        if t["fmt"] == "q8i":
            return read_q8i_matrix(self.f, t)
        self.f.seek(t["offset"])
        raw = self.f.read(t["size"])
        a = np.frombuffer(raw, np.float16 if t["fmt"] == "f16" else np.float32).astype(np.float32)
        return a.reshape(t["shape"])


def cos_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def check(snapshot, images, mean_min=0.999, p1_min=0.995):
    import vision_ref as vr
    meta = json.loads((ROOT / "models" / f"{NAME}.json").read_text(encoding="utf-8"))
    tower = vr.VisionTower(FileWeights(OUT, meta), load_config(snapshot), dtype=np.float32)
    ok, lines = True, []
    for name in images:
        ref = np.load(TESTS / "out" / f"{name}_ref.npy")
        patches, grid = vr.patchify(vr.load_pixels(TESTS / f"{name}.png"))
        t0 = time.time()
        q = tower.forward(patches, grid)
        c = cos_rows(q, ref)
        rel = float(np.linalg.norm(q - ref) / np.linalg.norm(ref))
        p1 = float(np.percentile(c, 1))
        good = bool(c.mean() >= mean_min and p1 >= p1_min)
        ok &= good
        np.save(TESTS / "out" / f"{name}_q8.npy", q.astype(np.float32))
        line = (f"- {name}: grid {grid}, {q.shape[0]} tokens, cosine per token min {c.min():.5f} p1 {p1:.5f} mean {c.mean():.5f}, "
                f"relative error {rel:.4f}, {time.time() - t0:.0f} s -> {'PASS' if good else 'FAIL'}")
        print(line, flush=True)
        lines.append(line)
    report = TESTS / "m2_check.md"
    with open(report, "a", encoding="utf-8") as f:
        f.write(f"## M2 check {time.strftime('%Y-%m-%d %H:%M')}: q8i file vs fp reference (cosine mean >= {mean_min}, p1 >= {p1_min})\n\n"
                + "\n".join(lines) + f"\n\nRESULT: {'PASS' if ok else 'FAIL'}\n\n")
    print("RESULT M2:", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=None,
                    help="local HF snapshot dir (if omitted, downloads only the vision shard from --repo)")
    ap.add_argument("--repo", default="Ornith-AI/Ornith-1.5-9B",
                    help="HF repo to fetch vision shard from when --snapshot is omitted (default: Ornith-AI/Ornith-1.5-9B)")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output .bin path (default: {OUT})")
    ap.add_argument("--no-idx", action="store_true", help="do not overwrite chat/assets_9b/vis.idx")
    ap.add_argument("--check", nargs="*", metavar="IMAGE", help="images in tests/vision (default: all three)")
    a = ap.parse_args()
    snap = resolve_snapshot(a.snapshot, a.repo)
    if a.check is not None:
        sys.exit(0 if check(snap, a.check or ["shapes", "sign", "tall"]) else 1)
    convert(snap, out_path=a.out, write_idx=not a.no_idx)


if __name__ == "__main__":
    main()
