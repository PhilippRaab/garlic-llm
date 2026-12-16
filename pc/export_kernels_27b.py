"""The 27B mode's GPU kernels: shaders/q27.cl (qwen35.cl, the ternary products of shaders/ternary.h when it is there,
the rotation and the rest of the 27B's own kernels) -> chat/assets_27b/kernels.bin. The 9B's (export_kernels_9b.py)
and the 4B's (export_chat.py) are not touched.

Run: python export_kernels_27b.py [--out=DIR] [--blocks=4]
--blocks=4: the same set with the attention laid out for 4 cache blocks (32K positions; TQ_BLOCKS in q27.cl), written
as kernels32.bin: the engine loads it instead of kernels.bin when a second block of GPU memory makes room for 32K
(chat/engine.c load_kernels).
Both exports include q27.cl's optional Neo 8-token ternary products.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402

if __name__ == "__main__":
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
    export_chat.OUT = Path(out) if out else HERE.parent / "chat" / "assets_27b"
    export_chat.OUT.mkdir(parents=True, exist_ok=True)
    export_chat.CLANG = export_chat.CLANG + ["-DDELTA_SPLIT_ROWS"]
    blocks = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--blocks=")), "2")
    if blocks == "4":   # (kernels.bin stays as it is: made in a folder of its own, kept as kernels32.bin)
        import tempfile
        final = export_chat.OUT
        with tempfile.TemporaryDirectory() as td:
            export_chat.OUT = Path(td)
            export_chat.CLANG = export_chat.CLANG + ["-DTQ_BLOCKS=4"]
            export_chat.export_kernels("q27")
            (final / "kernels32.bin").write_bytes((Path(td) / "kernels.bin").read_bytes())
        print(f"-> {final / 'kernels32.bin'} (4 cache blocks: 32K)")
    else:
        export_chat.export_kernels("q27")
    (HERE.parent / "shaders" / "q27.o").unlink(missing_ok=True)
