"""M1 checks: pc/vision_ref.py against Hugging Face Transformers (Qwen3.5 vision tower and get_rope_index).

  A  encoder output vs Qwen3_5VisionModel (fp32) on the 3 test images: max abs err < 1e-3, cosine > 0.9999
     (both fed the HF processor's pixel_values, so only the encoder is compared). The reference runs in fp32
     and in fp64 and both results are printed: block 26 makes residual values near 13k, where one fp32 step is
     ~1e-3, so fp32 against fp32 sits at the 1e-3 limit (HF fp32 against HF fp64 is 1.0e-3 on shapes.png).
     On failure, a per-block report. Cosines are computed in float64.
  B  3D position ids vs Qwen3_5Model.get_rope_index on chat-template prompts with 1 and 2 images: exact,
     and the interleaved M-RoPE cos/sin vs Qwen3_5TextRotaryEmbedding.

Needs torch + transformers (Qwen3.5) + safetensors. Writes out/<image>_hf.npy (HF image embeds) and
out/<image>_ref.npy (reference embeds from its own preprocessing) for the later milestones.

Run: python hf_check.py --snapshot D:/garlic-build/hf [--only A|B]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pc"))
import vision_ref as vr  # noqa: E402

IMAGES = ("shapes", "sign", "tall")
SIZE = {"shortest_edge": vr.MIN_PIXELS, "longest_edge": vr.CAP_PIXELS}


def cos_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def hf_visual(snapshot, cfg):
    from safetensors import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    m = Qwen3_5VisionModel(cfg.vision_config).float().eval()
    wm = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    sd = {}
    for shard in sorted({v for k, v in wm.items() if k.startswith("model.visual.")}):
        with safe_open(str(snapshot / shard), "pt") as f:
            sd.update({k[len("model.visual."):]: f.get_tensor(k).float() for k in f.keys() if k.startswith("model.visual.")})
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        sys.exit(f"visual weights: missing {missing}, unexpected {unexpected}")
    return m


def check_a(snapshot, cfg, proc):
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)
    vcfg = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["vision_config"]
    hf = hf_visual(snapshot, cfg)
    W = vr.Weights(snapshot)
    ref = vr.VisionTower(W, vcfg)
    ref64 = vr.VisionTower(W, vcfg, dtype=np.float64)
    ok = {"fp32": True, "fp64": True}
    for name in IMAGES:
        path = HERE / f"{name}.png"
        from PIL import Image
        im = Image.open(path).convert("RGB")
        b = proc.image_processor(images=[im], size=SIZE, return_tensors="pt")
        pv, grid = b["pixel_values"].float(), b["image_grid_thw"]
        my_patches, my_grid = vr.patchify(vr.load_pixels(path))
        same_grid = tuple(grid[0].tolist()) == my_grid
        pix_err = np.abs(my_patches - pv.numpy()).max() if same_grid else float("nan")

        blocks = []
        hooks = [blk.register_forward_hook(lambda m, i, o: blocks.append(o.detach().numpy().copy())) for blk in hf.blocks]
        with torch.no_grad():
            hf_out = hf(pv, grid_thw=grid).pooler_output.numpy()
        for h in hooks:
            h.remove()
        print(f"A {name:6s} grid {my_grid} tokens {hf_out.shape[0]:3d}  max|hf| {np.abs(hf_out).max():.1f}")
        dumps = {}
        for tag, tower in (("fp32", ref), ("fp64", ref64)):
            dumps[tag] = []
            ref_out = tower.forward(pv.numpy(), my_grid, dump=dumps[tag])
            err = np.abs(ref_out - hf_out).max()
            cmin = cos_rows(ref_out, hf_out).min()
            p = bool(err < 1e-3 and cmin > 0.9999 and same_grid)
            ok[tag] &= p
            print(f"  ref {tag}: max|ref-hf| {err:.3e}  min cos {cmin:.10f}  {'PASS' if p else 'FAIL'}")
        passed = ok["fp64"]
        dump = dumps["fp64"]
        print(f"  preprocessing: grid {'same' if same_grid else 'DIFFERS ' + str(tuple(grid[0].tolist()))}, "
              f"max|ref pixels - hf pixels| {pix_err:.3e} (PIL vs torchvision bicubic; 0 when not resized)")
        if not passed:
            for i, (r, h) in enumerate(zip(dump[1:], blocks)):
                print(f"    block {i:2d}: max|ref-hf| {np.abs(r - h).max():.2e}  min cos {cos_rows(r, h).min():.7f}")
        own = ref.forward(my_patches, my_grid) if same_grid else None
        np.save(out_dir / f"{name}_hf.npy", hf_out)
        if own is not None:
            np.save(out_dir / f"{name}_ref.npy", own)
            print(f"  end to end (own preprocessing) vs hf: min cos {cos_rows(own, hf_out).min():.6f}")
    return ok


def check_b(snapshot, cfg, proc):
    from PIL import Image
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5TextRotaryEmbedding
    with torch.device("meta"):
        model = Qwen3_5Model(cfg)
    rot = Qwen3_5TextRotaryEmbedding(cfg.text_config)
    ims = {n: Image.open(HERE / f"{n}.png").convert("RGB") for n in IMAGES}
    cases = {
        "1 image": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}],
        "2 images + text between": [
            {"role": "system", "content": [{"type": "text", "text": "You are DarkGarlic."}]},
            {"role": "user", "content": [{"type": "text", "text": "First:"}, {"type": "image"},
                                         {"type": "text", "text": "and second:"}, {"type": "image"},
                                         {"type": "text", "text": "Which is taller?"}]}],
    }
    imgs_for = {"1 image": [ims["shapes"]], "2 images + text between": [ims["sign"], ims["tall"]]}
    ok = True
    for label, msgs in cases.items():
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        b = proc(text=[text], images=imgs_for[label], images_kwargs={"size": SIZE}, return_tensors="pt")
        ids, grids = b["input_ids"], b["image_grid_thw"]
        hf_pos, delta = model.get_rope_index(ids, b["mm_token_type_ids"], image_grid_thw=grids)
        hf_pos = hf_pos[:, 0].numpy()
        my_grids = [tuple(g) for g in grids.tolist()]
        my_pos = vr.rope_index(ids[0].tolist(), my_grids)
        exact = np.array_equal(my_pos, hf_pos)
        # layout: every image is vision_start + N pads + vision_end
        L = ids[0].tolist()
        starts = [i for i, t in enumerate(L) if t == vr.VISION_START]
        layout = all(L[s:s + len(vr.image_tokens(g))] == vr.image_tokens(g) for s, g in zip(starts, my_grids))
        with torch.no_grad():
            hcos, hsin = rot(torch.zeros(1, dtype=torch.float32), torch.from_numpy(hf_pos[:, None, :]))
        mcos, msin = vr.mrope_cos_sin(my_pos, theta=cfg.text_config.rope_parameters["rope_theta"])
        rerr = max(np.abs(mcos - hcos[0].numpy()).max(), np.abs(msin - hsin[0].numpy()).max())
        ok &= exact and layout and rerr < 1e-5
        after = [int(hf_pos[0, s + len(vr.image_tokens(g)) - 1]) for s, g in zip(starts, my_grids)]
        print(f"B {label}: {len(L)} tokens, grids {my_grids}, positions {'EXACT' if exact else 'DIFFER'}, "
              f"layout {'ok' if layout else 'BAD'}, rope cos/sin max err {rerr:.1e}, rope delta {int(delta)}")
        for s, g, a in zip(starts, my_grids, after):
            n = g[1] * g[2] // 4
            print(f"  image at {s + 1}: t {hf_pos[0, s + 1]}, h {hf_pos[1, s + 1]}..{hf_pos[1, s + n]}, "
                  f"w {hf_pos[2, s + 1]}..{hf_pos[2, s:s + n + 1].max()}; <|vision_end|> gets {a}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--only", choices=("A", "B"))
    a = ap.parse_args()
    from transformers import AutoConfig, AutoProcessor
    cfg = AutoConfig.from_pretrained(a.snapshot)
    proc = AutoProcessor.from_pretrained(a.snapshot)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    res = {}
    if a.only in (None, "B"):
        res["B"] = check_b(a.snapshot, cfg, proc)
    if a.only in (None, "A"):
        ra = check_a(a.snapshot, cfg, proc)
        res["A(ref fp32)"], res["A(ref fp64)"] = ra["fp32"], ra["fp64"]
    print("RESULT", " ".join(f"{k}:{'PASS' if v else 'FAIL'}" for k, v in sorted(res.items())))
    sys.exit(0 if all(res.values()) else 1)


if __name__ == "__main__":
    main()
