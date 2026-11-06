#!/usr/bin/env python3
"""Build a small local gallery for the latest completed RobotWin method run."""

from __future__ import annotations

import html
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diag_out" / "recent_method_visuals_20261019"
SOURCE = Path(
    "/mnt/data/oss/data/evaluate_results/robotwin/"
    "mix5_video_guided_raw_omega_sidecar_step118005/20261018_213519/hanging_mug"
)

SAMPLES = [
    ("clean · failure · episode 0", "episode0_randomized-false_success-false.mp4", "failure"),
    ("clean · success · episode 10", "episode10_randomized-false_success-true.mp4", "success"),
    ("randomized · failure · episode 0", "episode0_randomized-true_success-false.mp4", "failure"),
    ("randomized · success · episode 10", "episode10_randomized-true_success-true.mp4", "success"),
]


def extract_contact_sheet(video_path: Path, output_path: Path) -> None:
    frames = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        total = int(stream.frames or 0)
        wanted = {int(total * frac) for frac in (0.2, 0.5, 0.8)} if total else {10, 30, 50}
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
            if len(frames) == 3:
                break
    if not frames:
        raise RuntimeError(f"No decodable video frames: {video_path}")
    thumb_w = 480
    tiles = []
    for im in frames:
        h = round(im.height * thumb_w / im.width)
        tiles.append(im.resize((thumb_w, h), Image.Resampling.BILINEAR))
    tile_h = max(im.height for im in tiles)
    sheet = Image.new("RGB", (thumb_w * len(tiles), tile_h + 34), "#0b1520")
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(tiles):
        sheet.paste(im, (i * thumb_w, 34))
        draw.text((i * thumb_w + 12, 10), f"frame {i + 1} / 3", fill="#d8e9f4")
    sheet.save(output_path, quality=88)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for i, (label, filename, outcome) in enumerate(SAMPLES):
        source = SOURCE / filename
        if not source.is_file():
            continue
        video_name = f"sidecar_{i}_{filename}"
        video_link = OUT / video_name
        if video_link.is_symlink() or video_link.exists():
            video_link.unlink()
        video_link.symlink_to(source)
        thumb_name = f"sidecar_{i}_contact.jpg"
        extract_contact_sheet(source, OUT / thumb_name)
        items.append({
            "label": label,
            "outcome": outcome,
            "video": video_name,
            "thumbnail": thumb_name,
            "source": str(source),
        })

    cards = []
    for item in items:
        status = "success" if item["outcome"] == "success" else "failure"
        cards.append(
            '<article class="card">'
            f'<div class="title"><b>{html.escape(item["label"])}</b>'
            f'<span class="{status}">{status}</span></div>'
            f'<img src="{html.escape(item["thumbnail"])}" loading="lazy">'
            f'<video controls preload="none" src="{html.escape(item["video"])}"></video>'
            f'<div class="source">{html.escape(Path(item["source"]).name)}</div>'
            '</article>'
        )
    page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FastWAM 最近方案轨迹可视化</title>
<style>
body{margin:0;background:#08111b;color:#e8f1f8;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1400px;margin:auto;padding:28px}h1{margin:0 0 8px}.muted{color:#9aabba}.note{background:#132432;border:1px solid #2a4256;border-radius:12px;padding:14px 18px;margin:18px 0 22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}.card{background:#101c29;border:1px solid #26394c;border-radius:14px;padding:14px;overflow:hidden}.title{display:flex;justify-content:space-between;gap:12px;margin-bottom:10px}.success,.failure{padding:2px 9px;border-radius:12px;font-size:12px}.success{background:#164533;color:#8ee1ad}.failure{background:#4b2931;color:#f2a3ad}img,video{display:block;width:100%;border-radius:9px;background:#000;margin:8px 0}img{height:auto}video{max-height:400px}.source{font-size:12px;color:#9aabba;overflow-wrap:anywhere}
</style></head><body><main><h1>最近方案：成功 / 失败轨迹可视化</h1>
<div class="muted">最新已完成的方案：Video-guided raw-Ω sidecar · hanging_mug · step 118005</div>
<div class="note"><b>评测范围：</b>本次 sidecar 结果目录只包含 hanging_mug；clean 成功率 59%，randomized 成功率 60%（每种场景 100 条）。下面挑选 clean / randomized 各一条成功和失败轨迹，供观察动作过程，不代表总体样本分布。VS key alignment 的 hanging_mug 评测仍在运行中（当前尚无最终 summary），暂不将其标作完成结果。</div>
<section class="grid">''' + "\n".join(cards) + '''</section>
<p class="muted" style="margin-top:24px">注：此页是行为轨迹视频对照，不是 attention 热力图。attention 需在对应模型上启用记录后另行推理采集；不把普通 rollout 视频伪称为 attention。</p>
</main></body></html>'''
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} ({len(items)} episodes)")


if __name__ == "__main__":
    main()
