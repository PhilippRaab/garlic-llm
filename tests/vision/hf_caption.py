"""M1 Check C: full HF Qwen3.5-9B, greedy caption with HF's own vision tower vs with pc/vision_ref.py embeds.

Both runs use the same model (bf16, as shipped), the same prompt and the same greedy loop with a KV cache; only the
image rows differ:
  hf   pixel_values -> the model's own model.visual (bf16)
  ref  pc/vision_ref.py in fp64 on the same pixel_values, passed as mm_encoder_outputs
  q8   (--q8, M2 check) pc/vision_ref.py in fp32 on the q8i file from pc/convert_vision.py; reported, not gated
  hf32 (--hf32, accuracy loop) HF's own tower run in fp32, rows from hf_check.py (out/<image>_hf.npy); tells
       whether an hf/ref split comes from the bf16 tower's rounding; reported, not gated
Prompt: chat template, user = [image, "Describe this image."], thinking off (as the app runs).
Pass (restated 2026-11-29, HANDOFF.md M1 Check C): ref's 32 greedy ids match those of HF's fp32 tower (hf32). The
RESULT line printed below is the original gate, ref vs HF's bf16 tower, kept as information: at an exact bf16 tie the
bf16 tower can pick the other token (sign, 15th token).

A 16 GB machine cannot hold the ~19 GB checkpoint, so weights beyond --max-cpu are offloaded to --offload on disk
(accelerate); each token then streams them from disk. Results are appended to check_c.md next to this file.

Run: python hf_caption.py --snapshot D:/garlic-build/hf --offload D:/garlic-build/offload [--images shapes sign tall]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "pc"))
import vision_ref as vr  # noqa: E402

SIZE = {"shortest_edge": vr.MIN_PIXELS, "longest_edge": vr.CAP_PIXELS}


def greedy(model, ids, n, **first):
    """n greedy tokens; returns (ids, top1 - top2 logit margin per step, seconds per step)."""
    model.model.rope_deltas = None
    out, margins, secs = [], [], []
    with torch.no_grad():
        t = time.time()
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1, **first)
        for _ in range(n):
            lg = o.logits[0, -1].float()
            top = torch.topk(lg, 2)
            out.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            secs.append(time.time() - t)
            print(f"    token {len(out):2d} id {out[-1]:6d} margin {margins[-1]:6.2f}  {secs[-1]:6.1f} s", flush=True)
            if len(out) == n:
                break
            t = time.time()
            cache = getattr(o, "cache", None) or getattr(o, "past_key_values", None)
            o = model(input_ids=torch.tensor([[out[-1]]]), cache=cache, use_cache=True)
    return out, margins, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--offload", type=Path, required=True)
    ap.add_argument("--max-cpu", default="4GiB")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--images", nargs="+", default=["shapes", "sign", "tall"])
    ap.add_argument("--q8", action="store_true", help="also caption with the q8i vision file (M2 check)")
    ap.add_argument("--hf32", action="store_true",
                    help="also caption with HF's fp32 tower rows from hf_check.py (out/<image>_hf.npy)")
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    proc = AutoProcessor.from_pretrained(a.snapshot)
    vcfg = json.loads((a.snapshot / "config.json").read_text(encoding="utf-8"))["vision_config"]
    ref = None  # fp64 tower, built only when a ref run is not saved yet (its forward holds ~3.6 GB)
    a.offload.mkdir(parents=True, exist_ok=True)
    t = time.time()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.snapshot, dtype=torch.bfloat16, device_map="auto", max_memory={"cpu": a.max_cpu},
        offload_folder=str(a.offload)).eval()
    print(f"model loaded in {time.time() - t:.0f} s", flush=True)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    report = HERE / "check_c.md"
    all_ok = True
    for name in a.images:
        im = Image.open(HERE / f"{name}.png").convert("RGB")
        b = proc(text=[text], images=[im], images_kwargs={"size": SIZE}, return_tensors="pt")
        common = dict(image_grid_thw=b["image_grid_thw"], mm_token_type_ids=b["mm_token_type_ids"])
        print(f"{name}: {b['input_ids'].shape[1]} prompt tokens, grid {b['image_grid_thw'][0].tolist()}", flush=True)
        def run(tag, **first):
            """One greedy run, saved to out/ so a stopped job resumes without redoing finished runs."""
            saved = HERE / "out" / f"{name}_c_{tag}_{a.tokens}.json"
            if saved.exists():
                r = json.loads(saved.read_text())
                print(f"  {tag} run: reused {saved.name}", flush=True)
                return r["ids"], r["margins"], r["secs"]
            print(f"  {tag} run", flush=True)
            r = greedy(model, b["input_ids"], a.tokens, **first, **common)
            saved.parent.mkdir(exist_ok=True)
            saved.write_text(json.dumps({"ids": r[0], "margins": r[1], "secs": r[2]}))
            return r

        hf_ids, hf_m, hf_s = run("hf", pixel_values=b["pixel_values"])
        enc = None  # not needed when the ref run is reused
        if not (HERE / "out" / f"{name}_c_ref_{a.tokens}.json").exists():
            if ref is None:
                ref = vr.VisionTower(vr.Weights(a.snapshot), vcfg, dtype=np.float64)
            emb = ref.forward(b["pixel_values"].numpy().astype(np.float64), tuple(b["image_grid_thw"][0].tolist()))
            enc = {"image": BaseModelOutputWithPooling(pooler_output=(torch.from_numpy(emb).float(),))}
        ref_ids, ref_m, ref_s = run("ref", mm_encoder_outputs=enc)
        if a.q8:
            import convert_vision as cv
            meta = json.loads((cv.ROOT / "models" / f"{cv.NAME}.json").read_text(encoding="utf-8"))
            q8t = vr.VisionTower(cv.FileWeights(cv.OUT, meta), vcfg, dtype=np.float32)
            e8 = q8t.forward(b["pixel_values"].numpy().astype(np.float32), tuple(b["image_grid_thw"][0].tolist()))
            q8_ids, q8_m, _ = run("q8", mm_encoder_outputs={"image": BaseModelOutputWithPooling(
                pooler_output=(torch.from_numpy(e8).float(),))})
        if a.hf32:
            e32 = np.load(HERE / "out" / f"{name}_hf.npy")
            n_img = int((b["input_ids"] == vr.IMAGE_PAD).sum())
            if e32.shape != (n_img, model.config.text_config.hidden_size):
                sys.exit(f"out/{name}_hf.npy has shape {e32.shape}, prompt has {n_img} image tokens")
            h32_ids, h32_m, _ = run("hf32", mm_encoder_outputs={"image": BaseModelOutputWithPooling(
                pooler_output=(torch.from_numpy(e32).float(),))})
        same = hf_ids == ref_ids
        first_diff = next((i for i, (x, y) in enumerate(zip(hf_ids, ref_ids)) if x != y), None)
        all_ok &= same
        dec = lambda ids: proc.tokenizer.decode(ids)
        agree = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), len(x))
        lines = [f"## {name} ({b['input_ids'].shape[1]} prompt tokens, grid {b['image_grid_thw'][0].tolist()})", "",
                 f"- greedy {a.tokens} tokens: {'IDENTICAL' if same else f'DIFFER from token {first_diff}'}",
                 f"- hf : {dec(hf_ids)!r}", f"- ref: {dec(ref_ids)!r}",
                 *([f"- q8 : {dec(q8_ids)!r} (same as hf for the first "
                    f"{next((i for i, (x, y) in enumerate(zip(hf_ids, q8_ids)) if x != y), len(hf_ids))} tokens)"]
                   if a.q8 else []),
                 *([f"- hf32: {dec(h32_ids)!r} (same as hf for the first {agree(hf_ids, h32_ids)} tokens, as ref for "
                    f"the first {agree(ref_ids, h32_ids)}; smallest margin {min(h32_m):.2f})"] if a.hf32 else []),
                 f"- smallest top1-top2 logit margin: hf {min(hf_m):.2f}, ref {min(ref_m):.2f}",
                 f"- seconds: prefill {hf_s[0]:.0f}, per token {np.mean(hf_s[1:]):.1f} (disk offload, --max-cpu {a.max_cpu})", ""]
        print("\n".join(lines), flush=True)
        with open(report, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    print("RESULT C:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
