"""The 9B's GPU kernels: shaders/chat_lab.cl (chat.cl plus spec.h) -> chat/assets_9b/kernels.bin.
The 4B's kernels.bin (shaders/chat.cl) is written by export_chat.py into chat/assets.

Run: python export_kernels_9b.py [--blocks=8] [--output-dir DIR]
--blocks=8: the same set with the attention laid out for 8 cache blocks (64K positions; TQ_BLOCKS in attn_tq.h),
written as kernels64.bin: the engine loads it instead of kernels.bin when a second block of GPU memory makes room for
64K (chat/engine.c load_kernels). kernels.bin is not touched then.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402


def export_9b():
    try:
        export_chat.export_kernels("chat_lab")
    except ValueError as exc:
        if not str(exc).startswith("swar_mv8_w4_r2_o5 needs "):
            raise
        print(f"Omitting the optional 8-token variant: {exc}")
        export_chat.CLANG = export_chat.CLANG + ["-DSWAR8_NO_O5"]
        export_chat.export_kernels("chat_lab")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--out", dest="output_dir", type=Path, default=HERE.parent / "chat" / "assets_9b")
    parser.add_argument("--blocks", type=int, choices=[8])
    opts = parser.parse_args()
    final = opts.output_dir
    final.mkdir(parents=True, exist_ok=True)
    export_chat.CLANG = export_chat.CLANG + ["-DDELTA_SPLIT_ROWS", "-DATQ_9B_WIDE", "-DSWAR16_KERNELS"]
    if opts.blocks == 8:   # (made in a folder of its own, kept as kernels64.bin)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            export_chat.OUT = Path(td)
            export_chat.CLANG = export_chat.CLANG + ["-DTQ_BLOCKS=8"]
            export_9b()
            (final / "kernels64.bin").write_bytes((Path(td) / "kernels.bin").read_bytes())
        print(f"-> {final / 'kernels64.bin'} (8 cache blocks: 64K)")
    else:
        export_chat.OUT = final
        export_9b()
