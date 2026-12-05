"""Draw the app icon (face inside a scan frame) and write .ico + .png.

    python scripts/make_icon.py [--variant indigo|teal|night] [--preview out.png]

Drawn at 1024 px and scaled down, so every size stays sharp. No external assets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 1024  # working canvas size

VARIANTS = {
    # background top, background bottom, frame, face, badge, badge mark, scan line
    "indigo": ("#4F46E5", "#7C3AED", "#FFFFFF", "#FFFFFF", "#22C55E", "#FFFFFF", None),
    "teal": ("#0EA5A4", "#0F766E", "#FFFFFF", "#FFFFFF", "#FACC15", "#134E4A", None),
    "night": ("#0F172A", "#1E293B", "#38BDF8", "#E2E8F0", "#22C55E", "#FFFFFF", "#38BDF8"),
}


def _hex(c: str) -> tuple[int, int, int]:
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def _gradient(top: str, bottom: str) -> Image.Image:
    t, b = _hex(top), _hex(bottom)
    grad = Image.new("RGB", (1, S))
    for y in range(S):
        f = y / (S - 1)
        grad.putpixel((0, y), tuple(round(t[i] + (b[i] - t[i]) * f) for i in range(3)))
    return grad.resize((S, S))


def draw_icon(variant: str) -> Image.Image:
    top, bottom, frame, face, badge, mark, scan = VARIANTS[variant]
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # Rounded-square background with a soft shadow.
    margin, radius = 48, 220
    shadow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (margin, margin + 18, S - margin, S - margin + 18), radius, fill=(0, 0, 0, 90))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18)))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((margin, margin, S - margin, S - margin),
                                           radius, fill=255)
    img.paste(_gradient(top, bottom), (0, 0), mask)

    d = ImageDraw.Draw(img)

    # Scan-frame corners.
    x0, y0, x1, y1 = 230, 230, S - 230, S - 230
    arm, w = 130, 44
    for cx, cy, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        d.line([(cx, cy + sy * arm), (cx, cy), (cx + sx * arm, cy)], fill=frame, width=w,
               joint="curve")
        for px, py in ((cx, cy + sy * arm), (cx + sx * arm, cy)):
            d.ellipse((px - w / 2, py - w / 2, px + w / 2, py + w / 2), fill=frame)

    # Person: head and shoulders, clipped to the frame area.
    person = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    p = ImageDraw.Draw(person)
    p.ellipse((S / 2 - 105, 330, S / 2 + 105, 540), fill=face)
    p.rounded_rectangle((S / 2 - 185, 575, S / 2 + 185, 830), 150, fill=face)
    clip = Image.new("L", (S, S), 0)
    ImageDraw.Draw(clip).rectangle((x0 + 40, y0 + 40, x1 - 40, y1 - 30), fill=255)
    person.putalpha(Image.composite(person.getchannel("A"), clip, clip))
    img.alpha_composite(person)

    if scan:  # horizontal scan line
        glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        ImageDraw.Draw(glow).rectangle((x0 + 20, 552, x1 - 20, 568), fill=_hex(scan) + (255,))
        img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(10)))
        d.rectangle((x0 + 20, 556, x1 - 20, 564), fill=scan)

    # Check badge, bottom-right.
    bx, by, r = 760, 760, 150
    ring = _hex(bottom)
    d.ellipse((bx - r - 22, by - r - 22, bx + r + 22, by + r + 22), fill=ring)
    d.ellipse((bx - r, by - r, bx + r, by + r), fill=badge)
    d.line([(bx - 70, by + 2), (bx - 18, by + 55), (bx + 75, by - 50)], fill=mark,
           width=40, joint="curve")
    for px, py in ((bx - 70, by + 2), (bx + 75, by - 50)):
        d.ellipse((px - 20, py - 20, px + 20, py + 20), fill=mark)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=VARIANTS, default="night")
    parser.add_argument("--out-dir", type=Path, default=Path("src/smart_attendance/assets"))
    parser.add_argument("--preview", type=Path, help="write a side-by-side preview of all variants")
    args = parser.parse_args()

    if args.preview:
        tiles = [draw_icon(v).resize((300, 300), Image.LANCZOS) for v in VARIANTS]
        sheet = Image.new("RGBA", (300 * len(tiles) + 40 * (len(tiles) + 1), 380), "#F1F5F9")
        for i, tile in enumerate(tiles):
            sheet.alpha_composite(tile, (40 + i * 340, 40))
        small = [draw_icon(v).resize((32, 32), Image.LANCZOS) for v in VARIANTS]
        for i, tile in enumerate(small):
            sheet.alpha_composite(tile, (174 + i * 340, 340))
        sheet.save(args.preview)
        return

    icon = draw_icon(args.variant)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    icon.resize((256, 256), Image.LANCZOS).save(
        args.out_dir / "app.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                         (128, 128), (256, 256)])
    icon.resize((512, 512), Image.LANCZOS).save(args.out_dir / "app.png")
    print(f"Wrote {args.out_dir / 'app.ico'} and app.png ({args.variant})")


if __name__ == "__main__":
    main()
