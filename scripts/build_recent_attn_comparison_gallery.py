#!/usr/bin/env python3
"""Build a browsable attention gallery and layer-14 late-step comparison sheet."""
from __future__ import annotations

from html import escape
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "diag_out" / "attn_recent_completed_20261016" / "active_layers"
MODELS = [
    ("AS-copy grid-middle · 80 latents", "as_copy_grid_middle"),
    ("AS-copy perceiver · 128 latents", "as_copy_perceiver"),
]
TASKS = ["hanging_mug", "move_stapler_pad", "open_microwave", "place_can_basket", "turn_switch"]


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def image_label(path: Path) -> str:
    match = re.search(r"step(\d+)_layer(\d+)_avg", path.stem)
    return f"step {match.group(1)} · layer {match.group(2)}" if match else path.stem


def main() -> None:
    gallery = BASE / "index.html"
    row_images: list[Image.Image] = []
    row_labels: list[str] = []
    html = [
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Recent AS-copy attention comparison</title>",
        "<style>body{font:15px system-ui,sans-serif;margin:24px;background:#f4f6f8;color:#17212b}h1,h2{margin:.4em 0}.note{max-width:1000px;background:#fff;padding:14px;border-left:4px solid #d88935}.task{margin:28px 0;background:white;padding:18px;border-radius:10px}.models{display:grid;grid-template-columns:1fr 1fr;gap:16px}.images{display:grid;grid-template-columns:1fr 1fr;gap:8px}.images img{width:100%;height:auto;border:1px solid #ddd}.card{min-width:0}small{color:#556}</style>",
        "<h1>Completed AS-copy models · attention comparison</h1>",
        "<div class='note'><b>Data scope:</b> each model is run offline on one representative demonstration observation per task (not the closed-loop success/failure rollout). Inputs use separate head, left-wrist, and right-wrist camera streams. Each map visualizes action attention. Steps 0/9 and layers 6/7/8/11/12 are shown; these include the grid-middle copy-enabled layers.</div>",
    ]
    for task in TASKS:
        html.append(f"<section class='task'><h2>{escape(task)}</h2><div class='models'>")
        task_rows = []
        for model_label, model_dir in MODELS:
            task_dir = BASE / model_dir / task
            images = sorted(task_dir.glob("infer_action*/projection_v2/image/*_avg.png"))
            if len(images) != 10:
                raise RuntimeError(f"Expected 10 maps for {task}/{model_dir}, found {len(images)}")
            html.append(f"<div class='card'><h3>{escape(model_label)}</h3><div class='images'>")
            for path in images:
                rel = path.relative_to(BASE).as_posix()
                label = image_label(path)
                html.append(f"<a href='{escape(rel)}'><img loading='lazy' src='{escape(rel)}' alt='{escape(label)}'><small>{escape(label)}</small></a>")
            html.append("</div>")

            validation_dir = BASE / model_dir / task
            validation_images = sorted(validation_dir.glob("infer_action*/projection_v2/as_copy_validation/*_avg.png"))
            if len(validation_images) != 10:
                raise RuntimeError(f"Expected 10 copy-validation maps for {task}/{model_dir}, found {len(validation_images)}")
            html.append("<details><summary>AS-copy source → effective spatial projection (validation maps)</summary><div class='images'>")
            for path in validation_images:
                rel = path.relative_to(BASE).as_posix()
                label = image_label(path)
                html.append(f"<a href='{escape(rel)}'><img loading='lazy' src='{escape(rel)}' alt='{escape(label)}'><small>{escape(label)}</small></a>")
            html.append("</div></details>")
            html.append("</div>")

            # Selected matched comparison: effective copy validation at final denoising step, active layer 11.
            selected = next((p for p in validation_images if "step09_layer11" in p.name), None)
            if selected is None:
                raise RuntimeError(f"Missing step09/layer11 image for {task}/{model_dir}")
            with Image.open(selected) as im:
                thumb = im.convert("RGB")
                thumb.thumbnail((760, 600))
                task_rows.append(thumb.copy())
        html.append("</div></section>")

        label_h = 34
        row_h = max(im.height for im in task_rows) + label_h
        row = Image.new("RGB", (sum(im.width for im in task_rows) + 24, row_h), "white")
        draw = ImageDraw.Draw(row)
        x = 0
        for im, (label, _) in zip(task_rows, MODELS):
            draw.text((x + 4, 4), label, fill="#111", font=font(16))
            row.paste(im, (x, label_h))
            x += im.width + 12
        row_images.append(row)
        row_labels.append(task)

    html.append("</html>")
    gallery.write_text("\n".join(html), encoding="utf-8")

    margin = 16
    width = max(im.width for im in row_images) + margin * 2
    height = sum(im.height for im in row_images) + margin * (len(row_images) + 1)
    sheet = Image.new("RGB", (width, height), "#e8edf2")
    y = margin
    for im in row_images:
        sheet.paste(im, (margin, y))
        y += im.height + margin
    sheet.save(BASE / "step09_layer11_copy_validation_comparison.png")
    print(f"wrote {gallery}")
    print(f"wrote {BASE / 'step09_layer11_copy_validation_comparison.png'}")


if __name__ == "__main__":
    main()
