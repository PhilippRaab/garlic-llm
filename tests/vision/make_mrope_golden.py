"""Golden data for tests/mrope_test.c (chat/mrope.h): 3D positions and M-RoPE rows from pc/vision_ref.py, which
matches Hugging Face's get_rope_index exactly (HANDOFF.md M1 Check B).

Prompt: 5 text, image 28x28 patches (14x14 merged), 7 text, image 20x36 (10x18), 4 text; vision_start/end are text.
mrope_golden.bin (little endian): int32 L, n_img; n_img x int32 (slot0, lh, lw); int32 pos3 [3][L];
float32 rows [L][64] (cos of the 32 pairs, then sin: the layout of the engine's rope table).
Run: python make_mrope_golden.py
"""
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pc"))
import vision_ref as vr  # noqa: E402

grids = [(1, 28, 28), (1, 20, 36)]
ids = [1] * 5 + vr.image_tokens(grids[0]) + [2] * 7 + vr.image_tokens(grids[1]) + [3] * 4
pos3 = vr.rope_index(ids, grids)
cos, sin = vr.mrope_cos_sin(pos3)
rows = np.concatenate([cos[:, :32], sin[:, :32]], axis=1).astype(np.float32)
images, i = [], 0
for g in grids:
    i = ids.index(vr.IMAGE_PAD, i)
    images.append((i, g[1] // 2, g[2] // 2))
    i += g[1] * g[2] // 4
out = struct.pack("<2i", len(ids), len(images)) + b"".join(struct.pack("<3i", *m) for m in images)
out += pos3.astype(np.int32).tobytes() + rows.tobytes()
(HERE / "mrope_golden.bin").write_bytes(out)
print(f"mrope_golden.bin: {len(ids)} slots, images {images}, {len(out)} bytes")
