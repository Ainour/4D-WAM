#!/usr/bin/env python3
"""Build a small browser viewer for captured multiscale deformable attention."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


PAGE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-scale Deformable Attention</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10141c;color:#e8edf5;font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1440px;margin:auto;padding:24px}h1{font-size:23px;margin:0 0 4px}.sub{color:#9ba9bb;margin:0 0 20px}
.bar{display:flex;gap:14px;flex-wrap:wrap;align-items:center;background:#1a2230;border:1px solid #2c394c;border-radius:12px;padding:12px;margin-bottom:14px}
label{display:flex;gap:8px;align-items:center;color:#b8c4d4}select,input{accent-color:#68b8ff}select{background:#101722;color:#e8edf5;border:1px solid #3b4b61;padding:7px;border-radius:6px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:14px}.card{background:#1a2230;border:1px solid #2c394c;border-radius:12px;padding:14px}
.scene{position:relative;width:100%;background:#0b0e13;border-radius:8px;overflow:hidden}.scene img{display:block;width:100%;height:auto}.scene svg{position:absolute;inset:0;width:100%;height:100%;overflow:visible}
.stats{display:grid;grid-template-columns:1fr auto;gap:8px;color:#aebbd0}.stats b{color:#f0f4fa;font-variant-numeric:tabular-nums}.legend{display:grid;gap:8px;margin:14px 0}.dot{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px}
.note{font-size:12px;color:#93a1b4;margin-top:14px}.range{width:160px}.caption{font-size:12px;color:#9ba9bb;margin-top:8px}.origin{color:#ffca75;font-weight:600}
@media(max-width:900px){.layout{grid-template-columns:1fr}}
</style><main>
<h1>Multi-scale deformable fusion：attention 采样可视化</h1>
<p class="sub">显示融合层对 head-camera 特征金字塔的稀疏采样。点的位置来自 reference + scale-adjusted offset，大小/透明度表示该采样点的 softmax 权重。</p>
<div class="bar"><label>轨迹帧 <select id="frame"></select></label><label>融合层 <select id="layer"></select></label><label>Action query <input class="range" id="query" type="range" min="0" max="0" value="0"><span id="qval">0</span></label><label><input id="avg" type="checkbox" checked> 平均所有 query</label></div>
<div class="layout"><section class="card"><div class="scene"><img id="image"><svg id="overlay" viewBox="0 0 1000 700" preserveAspectRatio="none"></svg></div><div class="caption" id="caption"></div></section>
<aside class="card"><h3 style="margin:0 0 10px">权重摘要</h3><div class="stats" id="stats"></div><div class="legend"><div><i class="dot" style="background:#ff5e73"></i>Scale 0（8×10）</div><div><i class="dot" style="background:#ffd166"></i>Scale 1（4×5）</div><div><i class="dot" style="background:#58d6a1"></i>Scale 2（2×3）</div></div><p class="note">每个 action query 对 3×4 个位置做归一化加权。当前版本对 attention heads 求平均，因此展示的是总体采样分布，不区分单独 head。坐标在 head 特征网格上，wrist camera 不参与该模块。</p><p class="note origin" id="origin"></p></aside></div>
</main><script>
const frames=__FRAMES__; const colors=['#ff5e73','#ffd166','#58d6a1'];
const fs=document.querySelector('#frame'),ls=document.querySelector('#layer'),qr=document.querySelector('#query'),qv=document.querySelector('#qval'),avg=document.querySelector('#avg');let data;
frames.forEach((x,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`frame ${x.frame}`;fs.append(o)});
function update(){if(!frames.length)return;data=frames[+fs.value];const keys=Object.keys(data.layers).map(Number).sort((a,b)=>a-b);const old=ls.value;ls.innerHTML='';keys.forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=`Layer ${k}`;ls.append(o)});if(keys.includes(+old))ls.value=old;
const p=data.layers[ls.value],refs=p.reference,offs=p.offsets,weights=p.weights;qr.max=Math.max(0,refs.length-1);qr.value=Math.min(+qr.value,qr.max);qv.textContent=avg.checked?'all':qr.value;
document.querySelector('#image').src=data.image;document.querySelector('#caption').textContent=`frame ${data.frame} · denoising step ${data.denoising_step}/${data.num_inference_steps-1} · ${refs.length} action queries`;
const sourceLabels={raw_head_camera_observation:'底图来源：RoboTwin 原始 head_camera 观测（独立相机图）',offline_video_upper_panel_assumed_head_camera:'底图来源：离线录像上方单视图面板（已与多视角拼图分离；head 身份仍是假设）',offline_video_frame_unverified_camera_source:'底图来源：离线录像帧（相机来源未验证；仅供 smoke 检查）',top_two_thirds_mosaic_fallback:'底图来源：从三相机拼接输入按固定比例裁剪（旧版，不建议用于定位分析）',legacy_capture_source_unverified:'底图来源未验证：这是旧版拼接图裁剪样本，请勿用它判断真实相机落点；新采集将直接使用 head_camera 原图。'};
document.querySelector('#origin').textContent=sourceLabels[data.head_image_source]||`底图来源：${data.head_image_source||'旧采集数据，来源未记录'}`;
const svg=document.querySelector('#overlay');svg.replaceChildren();const qids=avg.checked?refs.map((_,i)=>i):[+qr.value];let scaleSums=[0,0,0],entropy=0,total=0;
for(const qi of qids){for(let s=0;s<weights[qi].length;s++){for(let j=0;j<weights[qi][s].length;j++){const w=weights[qi][s][j];scaleSums[s]+=w/qids.length;total+=w/qids.length;entropy-=w*Math.log(Math.max(w,1e-12))/qids.length;
const gh=[8,4,2][s],gw=[10,5,3][s],radius=2/Math.min(gh,gw);let x=refs[qi][0]+offs[qi][s][j][0]*radius,y=refs[qi][1]+offs[qi][s][j][1]*radius;x=Math.max(-1,Math.min(1,x));y=Math.max(-1,Math.min(1,y));
const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',(x+1)*500);c.setAttribute('cy',(y+1)*350);c.setAttribute('r',String(3+17*Math.sqrt(w)));c.setAttribute('fill',colors[s]);c.setAttribute('fill-opacity',String(.28+.72*Math.min(1,w*12)));c.setAttribute('stroke','#10141c');c.setAttribute('stroke-width','1.5');svg.append(c);
}}}
const st=document.querySelector('#stats');st.innerHTML=`<span>Scale 0 权重</span><b>${scaleSums[0].toFixed(3)}</b><span>Scale 1 权重</span><b>${scaleSums[1].toFixed(3)}</b><span>Scale 2 权重</span><b>${scaleSums[2].toFixed(3)}</b><span>平均采样熵</span><b>${(entropy/qids.length).toFixed(3)} nat</b><span>采样点总权重</span><b>${total.toFixed(3)}</b>`;
}
fs.onchange=update;ls.onchange=update;qr.oninput=update;avg.onchange=update;update();
</script></html>'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frames = []
    for metadata_path in sorted(args.capture_dir.glob("frame_*.json")):
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        data.setdefault("head_image_source", "legacy_capture_source_unverified")
        image_name = metadata_path.with_name(data["image"]).name
        image_target = args.output.parent / "images" / image_name
        image_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(metadata_path.with_name(data["image"]), image_target)
        data["image"] = "images/" + image_name
        frames.append(data)
    if not frames:
        raise SystemExit(f"No frame_*.json captures found in {args.capture_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("__FRAMES__", json.dumps(frames, separators=(",", ":")))
    args.output.write_text(page, encoding="utf-8")
    print(f"Wrote {args.output} with {len(frames)} captured frames")


if __name__ == "__main__":
    main()
