"""The 9B's GPU kernels: shaders/chat_lab.cl (chat.cl plus spec.h) -> chat/assets_9b/kernels.bin.
The 4B's kernels.bin (shaders/chat.cl) is written by export_chat.py into chat/assets.

Run: python export_kernels_9b.py [--out=DIR] [--blocks=8]
--blocks=8: the same set with the attention laid out for 8 cache blocks (64K positions; TQ_BLOCKS in attn_tq.h),
written as kernels64.bin: the engine loads it instead of kernels.bin when a second block of GPU memory makes room for
64K (chat/engine.c load_kernels). kernels.bin is not touched then.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402

if __name__ == "__main__":
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
    final = Path(out) if out else HERE.parent / "chat" / "assets_9b"
    final.mkdir(parents=True, exist_ok=True)
    export_chat.CLANG = export_chat.CLANG + ["-DDELTA_SPLIT_ROWS", "-DATQ_9B_WIDE"]
    if "--blocks=8" in sys.argv:   # (made in a folder of its own, kept as kernels64.bin)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            export_chat.OUT = Path(td)
            export_chat.CLANG = export_chat.CLANG + ["-DTQ_BLOCKS=8"]
            export_chat.export_kernels("chat_lab")
            (final / "kernels64.bin").write_bytes((Path(td) / "kernels.bin").read_bytes())
        print(f"-> {final / 'kernels64.bin'} (8 cache blocks: 64K)")
    else:
        export_chat.OUT = final
        export_chat.export_kernels("chat_lab")
