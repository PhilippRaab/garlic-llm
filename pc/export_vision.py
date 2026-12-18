"""Export the 9B vision encoder's GCN kernels: shaders/vision.cl -> chat/assets_9b/kernels_vision.bin.

Run: python pc/export_vision.py [--out DIR]
"""
import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE.parent / "chat" / "assets_9b")
    opts = ap.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        export_chat.OUT = Path(td)
        export_chat.export_kernels("vision")
        dst = opts.out / "kernels_vision.bin"
        dst.write_bytes((Path(td) / "kernels.bin").read_bytes())
    print(f"-> {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
