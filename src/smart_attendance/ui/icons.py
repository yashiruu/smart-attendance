"""Small UI icons drawn with Pillow, so they look the same on every machine."""

from __future__ import annotations

import math

from PIL import Image, ImageDraw

SUPERSAMPLE = 4  # draw large, then shrink, for smooth edges


def _canvas(size: int) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    s = size * SUPERSAMPLE
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img), s


def _finish(img: Image.Image, size: int) -> Image.Image:
    return img.resize((size, size), Image.LANCZOS)


def moon(size: int, color: str) -> Image.Image:
    """Crescent moon."""
    img, d, s = _canvas(size)
    r = s * 0.40
    c = s / 2
    d.ellipse((c - r, c - r, c + r, c + r), fill=color)
    # Cut out an offset circle to leave a crescent.
    cut = Image.new("L", (s, s), 0)
    off = s * 0.22
    ImageDraw.Draw(cut).ellipse((c - r + off, c - r - off * 0.6, c + r + off, c + r - off * 0.6),
                                fill=255)
    img.putalpha(Image.composite(Image.new("L", (s, s), 0), img.getchannel("A"), cut))
    return _finish(img, size)


def sun(size: int, color: str) -> Image.Image:
    """Sun: a disc with eight rays."""
    img, d, s = _canvas(size)
    c = s / 2
    r = s * 0.2
    d.ellipse((c - r, c - r, c + r, c + r), fill=color)
    width = max(1, round(s * 0.08))
    for i in range(8):
        a = i * math.pi / 4
        inner, outer = s * 0.31, s * 0.45
        x1, y1 = c + inner * math.cos(a), c + inner * math.sin(a)
        x2, y2 = c + outer * math.cos(a), c + outer * math.sin(a)
        d.line((x1, y1, x2, y2), fill=color, width=width)
        for x, y in ((x1, y1), (x2, y2)):
            d.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=color)
    return _finish(img, size)
