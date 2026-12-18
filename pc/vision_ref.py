"""Qwen3.5 vision tower in NumPy, step by step as the PS4 GPU will do it, plus the 3D (M-RoPE) text positions.

It is the yardstick for shaders/vision.cl: same operations, same order. It is itself checked against Hugging Face
Transformers (Qwen3_5VisionModel, Qwen3_5Model.get_rope_index) by tests/vision/hf_check.py.

Image -> pixels: smart_resize to multiples of 32 (patch 16 x merge 2) with min 65536 / max cap pixels (default
448 x 448), PIL bicubic, x / 255, (x - 0.5) / 0.5. Patches [N, 1536] in 2x2-merge-block order (block row, block
col, row in block, col in block); each row is channel, time, 16 x 16, the still frame repeated for time = 2.

Encoder (27 blocks, hidden 1152, 16 heads of 72):
  x = patches @ Wpatch.T + b                    Conv3d 2x16x16 stride = kernel, so a plain matmul
  x += bilinear(pos_embed 48x48, align_corners) learned table resampled to the image grid
  block: x += proj(attn(rope2d(qkv(LN1(x)))))   non-causal, all patches of the image; rope over all 72 dims,
         x += fc2(gelu_tanh(fc1(LN2(x))))       cos/sin = [h freqs (18), w freqs (18)] twice, theta 1e4
  merger: LN(x) per patch, 4 consecutive patches (one 2x2 block) -> 4608, fc1, gelu (erf), fc2 -> 4096
Output: one 4096 row per 2x2 block = one <|image_pad|> token, fed to the LLM in place of its embedding.

Text positions (get_rope_index): text tokens t = h = w = running position; an image's tokens take
(start, start + row, start + col) over the merged grid; text after it resumes at start + max(rows, cols).
<|vision_start|> / <|vision_end|> are text. Rope pair i of the 32 text pairs uses H if i % 3 == 1 (11 pairs),
W if i % 3 == 2 and i < 30 (10 pairs), T otherwise (11 pairs): mrope_section [11, 11, 10], interleaved.

Run: python vision_ref.py --snapshot D:/garlic-build/hf image.png   -> grid, token count, output stats
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
MIN_PIXELS, CAP_PIXELS = 65536, 448 * 448


# ---- preprocessing -------------------------------------------------------------------------------------------------

def smart_resize(h, w, factor=32, min_pixels=MIN_PIXELS, max_pixels=CAP_PIXELS):
    """Same rule as transformers' qwen2_vl smart_resize: multiples of factor, pixels within [min, max]."""
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio over 200")
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def load_pixels(image, max_pixels=CAP_PIXELS):
    """PIL image or path -> float32 [3, H, W] normalized to [-1, 1], H and W multiples of 32."""
    from PIL import Image
    im = Image.open(image) if not isinstance(image, Image.Image) else image
    im = im.convert("RGB")
    h, w = smart_resize(im.height, im.width, max_pixels=max_pixels)
    if (h, w) != (im.height, im.width):
        im = im.resize((w, h), Image.BICUBIC)
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - 0.5) / 0.5


def patchify(pix, patch=16, merge=2, temporal=2):
    """[3, H, W] -> (patches [gh * gw, 3 * temporal * patch * patch], (1, gh, gw)), 2x2-merge-block order."""
    c, H, W = pix.shape
    gh, gw = H // patch, W // patch
    p = pix.reshape(c, gh // merge, merge, patch, gw // merge, merge, patch)
    p = p.transpose(1, 4, 2, 5, 0, 3, 6)                 # block row, block col, row, col, channel, py, px
    p = np.repeat(p[:, :, :, :, :, None], temporal, axis=5)   # still image: same frame for both time steps
    return np.ascontiguousarray(p.reshape(gh * gw, c * temporal * patch * patch)), (1, gh, gw)


def block_order_rc(gh, gw, merge=2):
    """(row, col) of each patch in 2x2-merge-block order."""
    i = np.arange(gh * gw)
    in_col, in_row = i % merge, (i // merge) % merge
    bcol, brow = (i // (merge * merge)) % (gw // merge), i // (merge * merge * (gw // merge))
    return brow * merge + in_row, bcol * merge + in_col


# ---- encoder -------------------------------------------------------------------------------------------------------

def layernorm(x, w, b, eps=1e-6):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    c, k = x.dtype.type(math.sqrt(2.0 / math.pi)), x.dtype.type(0.044715)
    return 0.5 * x * (1.0 + np.tanh(c * (x + k * x * x * x)))


_erf = np.vectorize(math.erf, otypes=[np.float64])


def gelu_erf(x):
    return (0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))).astype(x.dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def bf16_bytes_to_f32(raw, shape):
    u16 = np.frombuffer(raw, dtype=np.uint16)
    if u16.size != int(np.prod(shape)):
        raise RuntimeError(f"bf16 size {u16.size} != shape {shape}")
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


class ShardStore:
    """Minimal safetensors shard reader (BF16 / F16 / F32 -> float32)."""

    def __init__(self, snapshot, weight_map):
        self.snapshot = Path(snapshot)
        self.weight_map = weight_map
        self._open = {}

    def _meta(self, name):
        shard = self.weight_map[name]
        if shard not in self._open:
            f = open(self.snapshot / shard, "rb")
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            self._open[shard] = (f, header, 8 + n)
        return self._open[shard]

    def array(self, name):
        f, header, base = self._meta(name)
        meta = header[name]
        s, e = meta["data_offsets"]
        f.seek(base + s)
        raw = f.read(e - s)
        dt, shape = meta["dtype"], tuple(meta["shape"])
        if dt == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise RuntimeError(f"unsupported safetensors dtype {dt} for {name}")

    def close(self):
        for f, _, _ in self._open.values():
            f.close()
        self._open.clear()


class Weights:
    """model.visual.* tensors as float32, read from a safetensors snapshot on first use and kept."""

    def __init__(self, snapshot):
        snapshot = Path(snapshot)
        wm = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.store = ShardStore(snapshot, wm)
        self.cache = {}

    def __call__(self, name):
        if name not in self.cache:
            self.cache[name] = self.store.array("model.visual." + name)
        return self.cache[name]


class VisionTower:
    def __init__(self, get, cfg, dtype=np.float32):
        """get(name) -> float32 array for a model.visual.* name without the prefix (e.g. 'blocks.0.attn.qkv.weight').
        dtype float64 gives a high-precision reference for the accuracy loop."""
        self.dt = dtype
        self.get, self.cfg = (lambda n: get(n).astype(dtype)), cfg
        self.hidden, self.heads = cfg["hidden_size"], cfg["num_heads"]
        self.head_dim = self.hidden // self.heads
        self.depth, self.merge = cfg["depth"], cfg["spatial_merge_size"]
        self.side = int(cfg["num_position_embeddings"] ** 0.5)
        self.theta = 10000.0                                  # Qwen3_5VisionConfig default (axial rope)

    def patch_embed(self, patches):
        w = self.get("patch_embed.proj.weight").reshape(self.hidden, -1)
        return patches @ w.T + self.get("patch_embed.proj.bias")

    def pos_embed(self, gh, gw):
        """Bilinear, align_corners=True resample of the 48x48 table to gh x gw, in merge-block order."""
        table = self.get("pos_embed.weight")
        row, col = block_order_rc(gh, gw, self.merge)
        out = np.zeros((gh * gw, self.hidden), self.dt)
        hs = row * (self.side - 1) / max(gh - 1, 1)
        ws = col * (self.side - 1) / max(gw - 1, 1)
        h0, w0 = np.floor(hs).astype(int), np.floor(ws).astype(int)
        for dh in (0, 1):
            for dw in (0, 1):
                hi, wi = np.clip(h0 + dh, 0, self.side - 1), np.clip(w0 + dw, 0, self.side - 1)
                wt = np.clip(1 - np.abs(hs - (h0 + dh)), 0, None) * np.clip(1 - np.abs(ws - (w0 + dw)), 0, None)
                out += table[hi * self.side + wi] * wt[:, None].astype(self.dt)
        return out

    def rope2d(self, gh, gw):
        """cos, sin [N, 72]: [h * f, w * f] repeated twice, f = theta^(-k / 36), k = 0, 2, .., 34."""
        row, col = block_order_rc(gh, gw, self.merge)
        half = self.head_dim // 2
        inv = (1.0 / (self.theta ** (np.arange(0, half, 2, dtype=np.float32) / half))).astype(np.float32)
        ang = np.concatenate([row[:, None] * inv, col[:, None] * inv], axis=1).astype(np.float32).astype(self.dt)
        ang = np.concatenate([ang, ang], axis=1)
        return np.cos(ang), np.sin(ang)

    def block(self, x, i, cos, sin):
        g = lambda n: self.get(f"blocks.{i}.{n}")
        n, H, D = x.shape[0], self.heads, self.head_dim
        h = layernorm(x, g("norm1.weight"), g("norm1.bias"))
        qkv = (h @ g("attn.qkv.weight").T + g("attn.qkv.bias")).reshape(n, 3, H, D)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]            # [n, H, D]
        q = q * cos[:, None] + rotate_half(q) * sin[:, None]
        k = k * cos[:, None] + rotate_half(k) * sin[:, None]
        out = np.empty((n, H, D), self.dt)
        for hd in range(H):
            s = (q[:, hd] @ k[:, hd].T) * self.dt(D ** -0.5)
            p = np.exp(s - s.max(axis=1, keepdims=True))
            out[:, hd] = (p / p.sum(axis=1, keepdims=True)) @ v[:, hd]
        x = x + out.reshape(n, -1) @ g("attn.proj.weight").T + g("attn.proj.bias")
        h = layernorm(x, g("norm2.weight"), g("norm2.bias"))
        h = gelu_tanh(h @ g("mlp.linear_fc1.weight").T + g("mlp.linear_fc1.bias"))
        return x + h @ g("mlp.linear_fc2.weight").T + g("mlp.linear_fc2.bias")

    def merger(self, x):
        g = lambda n: self.get("merger." + n)
        x = layernorm(x, g("norm.weight"), g("norm.bias")).reshape(-1, self.hidden * self.merge ** 2)
        x = gelu_erf(x @ g("linear_fc1.weight").T + g("linear_fc1.bias")).astype(self.dt)
        return x @ g("linear_fc2.weight").T + g("linear_fc2.bias")

    def forward(self, patches, grid, dump=None):
        """patches [N, 1536], grid (1, gh, gw) -> [N / 4, 4096]. dump: list that receives x after embed and every block."""
        _, gh, gw = grid
        x = (self.patch_embed(patches.astype(self.dt)) + self.pos_embed(gh, gw)).astype(self.dt)
        if dump is not None:
            dump.append(x.copy())
        cos, sin = self.rope2d(gh, gw)
        for i in range(self.depth):
            x = self.block(x, i, cos, sin).astype(self.dt)
            if dump is not None:
                dump.append(x.copy())
        return self.merger(x).astype(self.dt)


# ---- text positions ------------------------------------------------------------------------------------------------

def rope_index(ids, grids, merge=2):
    """ids: token ids with each image as a run of <|image_pad|>; grids: (1, gh, gw) per image in order.
    Returns int64 [3, len(ids)] (t, h, w) positions, as transformers' Qwen3_5Model.get_rope_index."""
    ids = np.asarray(ids)
    out = np.zeros((3, len(ids)), np.int64)
    pos, i, img = 0, 0, 0
    while i < len(ids):
        if ids[i] != IMAGE_PAD:
            out[:, i] = pos
            pos += 1
            i += 1
            continue
        _, gh, gw = grids[img]
        lh, lw = gh // merge, gw // merge
        n = lh * lw
        if not np.all(ids[i:i + n] == IMAGE_PAD):
            raise ValueError(f"image {img}: expected {n} <|image_pad|> tokens at {i}")
        r, c = np.divmod(np.arange(n), lw)
        out[0, i:i + n], out[1, i:i + n], out[2, i:i + n] = pos, pos + r, pos + c
        pos += max(lh, lw)
        i += n
        img += 1
    return out


def mrope_axis(rope_pairs=32, section=(11, 11, 10)):
    """Axis (0 = t, 1 = h, 2 = w) used by each of the rope pairs, interleaved as transformers does."""
    axis = np.zeros(rope_pairs, np.int64)
    for a, off in ((1, 1), (2, 2)):
        axis[off:section[a] * 3:3] = a
    return axis


def mrope_cos_sin(pos3, theta=1e7, rope_dim=64, section=(11, 11, 10)):
    """pos3 [3, L] -> cos, sin [L, rope_dim] (rotate-half layout: pairs (i, i + rope_dim / 2))."""
    half = rope_dim // 2
    inv = (1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))).astype(np.float32)
    p = pos3[mrope_axis(half, section)].T.astype(np.float32)     # [L, 32] position of the axis each pair uses
    ang = p * inv
    ang = np.concatenate([ang, ang], axis=1)
    return np.cos(ang), np.sin(ang)


def image_tokens(grid, merge=2):
    """<|vision_start|> + N x <|image_pad|> + <|vision_end|> for one image grid."""
    _, gh, gw = grid
    return [VISION_START] + [IMAGE_PAD] * (gh * gw // merge ** 2) + [VISION_END]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=CAP_PIXELS, help="max pixels after resize")
    ap.add_argument("image", type=Path)
    a = ap.parse_args()
    cfg = json.loads((a.snapshot / "config.json").read_text(encoding="utf-8"))["vision_config"]
    patches, grid = patchify(load_pixels(a.image, a.cap))
    emb = VisionTower(Weights(a.snapshot), cfg).forward(patches, grid)
    print(f"grid {grid}, {patches.shape[0]} patches, {emb.shape[0]} image tokens, out {emb.shape} "
          f"mean {emb.mean():.4f} std {emb.std():.4f}")


if __name__ == "__main__":
    main()
