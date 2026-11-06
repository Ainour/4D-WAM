#!/usr/bin/env python3
"""Make local contact sheets from projection_v2 attention PNGs."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--steps", default="0,9")
    parser.add_argument("--layers", type=int, default=30)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--thumb-width", type=int, default=560)
    parser.add_argument("--group-size", type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for step in (int(x) for x in args.steps.split(",") if x.strip()):
        paths = [
            next(args.image_dir.glob(f"*step{step:02d}_layer{layer:02d}_avg.png"), None)
            for layer in range(args.layers)
        ]
        missing = [i for i, path in enumerate(paths) if path is None]
        if missing:
            raise FileNotFoundError(f"step {step}: missing layers {missing}")
        images = [Image.open(path).convert("RGB") for path in paths if path is not None]
        tile_h = round(images[0].height * args.thumb_width / images[0].width)
        columns = max(1, args.columns)
        margin, label_h = 12, 28
        group_size = max(1, args.group_size)
        for start in range(0, len(images), group_size):
            chunk = images[start : start + group_size]
            rows = (len(chunk) + columns - 1) // columns
            sheet = Image.new(
                "RGB",
                (columns * args.thumb_width + (columns + 1) * margin,
                 rows * (tile_h + label_h) + (rows + 1) * margin),
                "#101820",
            )
            draw = ImageDraw.Draw(sheet)
            for offset, image in enumerate(chunk):
                layer = start + offset
                image = image.resize(
                    (args.thumb_width, tile_h), Image.Resampling.LANCZOS
                )
                col, row = offset % columns, offset // columns
                x = margin + col * (args.thumb_width + margin)
                y = margin + row * (tile_h + label_h + margin)
                draw.text((x + 4, y + 4), f"layer {layer:02d}", fill="#e8f1f8")
                sheet.paste(image, (x, y + label_h))
            stop = start + len(chunk) - 1
            output = args.output_dir / f"attention_step{step:02d}_layers{start:02d}-{stop:02d}.png"
            sheet.save(output, optimize=True)
            print(output)


if __name__ == "__main__":
    main()
