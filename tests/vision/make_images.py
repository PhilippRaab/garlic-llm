"""Draws the three vision test images (deterministic, no downloads).

  shapes.png  448x448  red circle and yellow square on blue        -> 28x28 patches, 196 image tokens
  sign.png    640x360  black text "PS4" on a white sign, green sky  -> wide, resized under the 448x448 cap
  tall.png    256x384  orange triangle over a grey stripe pattern   -> tall, not square, below the cap

Run: python make_images.py  (writes the PNGs next to this file)
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def font(size):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def shapes():
    im = Image.new("RGB", (448, 448), (30, 60, 200))
    d = ImageDraw.Draw(im)
    d.ellipse((60, 80, 240, 260), fill=(220, 30, 30))
    d.rectangle((270, 230, 400, 360), fill=(250, 220, 40))
    return im


def sign():
    im = Image.new("RGB", (640, 360), (110, 190, 90))
    d = ImageDraw.Draw(im)
    d.rectangle((300, 200, 330, 360), fill=(90, 60, 30))
    d.rectangle((150, 50, 490, 220), fill=(255, 255, 255), outline=(0, 0, 0), width=6)
    d.text((320, 135), "PS4", fill=(0, 0, 0), font=font(110), anchor="mm")
    return im


def tall():
    im = Image.new("RGB", (256, 384), (240, 240, 240))
    d = ImageDraw.Draw(im)
    for y in range(0, 384, 24):
        d.rectangle((0, y, 256, y + 11), fill=(150, 150, 150))
    d.polygon([(128, 40), (230, 230), (26, 230)], fill=(250, 140, 20), outline=(0, 0, 0))
    return im


if __name__ == "__main__":
    for name, fn in (("shapes", shapes), ("sign", sign), ("tall", tall)):
        fn().save(HERE / f"{name}.png", optimize=True)
        print(name)
