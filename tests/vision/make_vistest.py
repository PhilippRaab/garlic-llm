"""/data/garlic_vistest.bin for the console's vision start-up test (chat/vision_test.inc, HANDOFF.md M4 Check B).

The prompt is the one of hf_caption.py (chat template, user = [image, "Describe this image."], thinking off), the
image rows are pc/vision_ref.py's output in fp64 on the HF processor's pixel_values (the "ref" run of Check C), or
the q8i file's (--q8), and the expected answer is Hugging Face's greedy one saved by hf_caption.py
(out/<image>_c_hf_<tokens>.json). Only the processor is loaded, not the model.

Note: the console runs the 9B quantized (q4s / q3), Hugging Face in bf16, so the answers may part after a few tokens
for reasons that have nothing to do with the image; the log shows both texts.

Run: python make_vistest.py --snapshot D:/garlic-build/hf [--image shapes] [--q8]   -> out/garlic_vistest.bin
Copy it to /data/garlic_vistest.bin on the console (FTP) and start Garlic built with -DGARLIC_VISION.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pc"))
import vision_ref as vr  # noqa: E402

SIZE = {"shortest_edge": vr.MIN_PIXELS, "longest_edge": vr.CAP_PIXELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--image", default="shapes")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--q8", action="store_true", help="rows from the q8i file (pc/convert_vision.py) instead of fp64")
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor

    expect_path = HERE / "out" / f"{a.image}_c_hf_{a.tokens}.json"
    if not expect_path.exists():
        sys.exit(f"missing {expect_path}: run hf_caption.py --images {a.image} first")
    expect = json.loads(expect_path.read_text())["ids"]
    proc = AutoProcessor.from_pretrained(a.snapshot)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    im = Image.open(HERE / f"{a.image}.png").convert("RGB")
    b = proc(text=[text], images=[im], images_kwargs={"size": SIZE}, return_tensors="np")
    ids = b["input_ids"][0].astype(np.uint32)
    grid = tuple(int(x) for x in b["image_grid_thw"][0])
    vcfg = json.loads((a.snapshot / "config.json").read_text(encoding="utf-8"))["vision_config"]
    if a.q8:
        import convert_vision as cv
        meta = json.loads((cv.ROOT / "models" / f"{cv.NAME}.json").read_text(encoding="utf-8"))
        tower = vr.VisionTower(cv.FileWeights(cv.OUT, meta), vcfg, dtype=np.float32)
    else:
        tower = vr.VisionTower(vr.Weights(a.snapshot), vcfg, dtype=np.float64)
    rows = tower.forward(b["pixel_values"].astype(tower.dt), grid).astype(np.float32)
    lh, lw = grid[1] // 2, grid[2] // 2
    pads = np.flatnonzero(ids == vr.IMAGE_PAD)
    slot0 = int(pads[0])
    assert len(pads) == lh * lw == rows.shape[0] and pads[-1] == slot0 + lh * lw - 1, (len(pads), lh, lw, rows.shape)
    out = b"PVT1" + struct.pack("<6I", len(ids), slot0, lh, lw, rows.shape[1], len(expect))
    out += ids.tobytes() + np.asarray(expect, np.uint32).tobytes() + rows.tobytes()
    dst = HERE / "out" / "garlic_vistest.bin"
    dst.write_bytes(out)
    print(f"{dst}: {len(ids)} prompt tokens, {lh}x{lw} image tokens at slot {slot0}, {len(expect)} expected tokens, "
          f"rows {'q8i' if a.q8 else 'fp64 ref'}, {len(out) / 2**20:.1f} MiB")
    print("expected:", repr(proc.tokenizer.decode(expect)))


if __name__ == "__main__":
    main()
