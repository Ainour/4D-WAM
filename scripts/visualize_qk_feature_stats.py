#!/usr/bin/env python3
"""Build a dependency-free interactive HTML comparison for two QK-stat JSONL files."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def load_rows(path: Path, label: str) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            invocation = json.loads(line)
            for row in invocation["rows"]:
                row["invocation"] = invocation["invocation"]
                row["outcome"] = label
                rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def aggregate_rows(rows: list[dict]) -> list[dict]:
    """Compress replan samples into one compact row per phase/layer/denoise step."""
    buckets: dict[tuple, dict] = {}
    for row in rows:
        key = (row["outcome"], row["layer"], row["phase"], row.get("denoise_step", -1))
        bucket = buckets.setdefault(key, {
            "outcome": key[0], "layer": key[1], "phase": key[2],
            "denoise_step": key[3], "invocation": "all", "features": {}, "qk_logits": {},
        })
        for modality, fields in row.get("features", {}).items():
            for field, values in fields.items():
                bucket["features"].setdefault(modality, {}).setdefault(field, []).append(values)
        for relation, values in row.get("qk_logits", {}).items():
            bucket["qk_logits"].setdefault(relation, []).append(values)

    def reduce_stats(items: list[dict]) -> dict:
        stat_names = ("min", "max", "mean", "std", "rms", "p01", "p50", "p99")
        result = {}
        for name in stat_names:
            vals = sorted(float(x[name]) for x in items if name in x)
            if not vals:
                continue
            if name == "min":
                result[name] = vals[0]
            elif name == "max":
                result[name] = vals[-1]
            else:
                mid = len(vals) // 2
                result[name] = (vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2)
                result.setdefault("across_calls", {})[name] = [
                    vals[round((len(vals) - 1) * 0.1)], vals[round((len(vals) - 1) * 0.9)]
                ]
        result["n"] = sum(int(x.get("n", 0)) for x in items)
        result["calls"] = len(items)
        return result

    output = []
    for bucket in buckets.values():
        for modality, fields in list(bucket["features"].items()):
            bucket["features"][modality] = {name: reduce_stats(items) for name, items in fields.items()}
        bucket["qk_logits"] = {name: reduce_stats(items) for name, items in bucket["qk_logits"].items()}
        output.append(bucket)
    return output


def infer_label(stats_path: Path, custom: str | None) -> str:
    if custom:
        return custom
    seed = stats_path.parent.parent.name.removeprefix("seed")
    metas = list(stats_path.parent.glob("*/episode*/meta.json"))
    outcome = "outcome unknown"
    if metas:
        try:
            meta = json.loads(metas[0].read_text(encoding="utf-8"))
            outcome = "success" if meta.get("success") else "fail"
        except (OSError, json.JSONDecodeError):
            pass
    return f"Seed {seed} · {outcome}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-a", type=Path, required=True)
    parser.add_argument("--trajectory-b", type=Path, required=True)
    parser.add_argument("--label-a")
    parser.add_argument("--label-b")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", default="Feature / QK value-range comparison")
    parser.add_argument("--model", default="")
    parser.add_argument("--task", default="")
    args = parser.parse_args()
    args.label_a = infer_label(args.trajectory_a, args.label_a)
    args.label_b = infer_label(args.trajectory_b, args.label_b)
    rows = aggregate_rows(load_rows(args.trajectory_a, "trajectory_a") + load_rows(args.trajectory_b, "trajectory_b"))
    layers = sorted({r["layer"] for r in rows})
    metrics = set()
    for row in rows:
        for modality, fields in row.get("features", {}).items():
            for field in fields:
                metrics.add(f"feature:{modality}.{field}")
        for relation in row.get("qk_logits", {}):
            metrics.add(f"qk:{relation}")
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    options = "".join(f'<option value="{layer}">Layer {layer}</option>' for layer in layers)
    metric_options = "".join(f'<option value="{html.escape(m, quote=True)}">{html.escape(m)}</option>' for m in sorted(metrics))
    title = html.escape(args.title)
    subtitle = html.escape(" · ".join(x for x in (args.model, args.task) if x))
    labels = json.dumps({"trajectory_a": args.label_a, "trajectory_b": args.label_b}, ensure_ascii=False)
    page = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#121a2e;--line:#26334e;--text:#e7edf8;--muted:#94a3b8;--cyan:#43d9f3;--rose:#ff7396;--gold:#ffce70}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 15% 0,#142346,var(--bg) 60%);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;padding:28px}
main{max-width:1180px;margin:auto}h1{font-size:25px;margin:0 0 4px} .sub{color:var(--muted);margin-bottom:22px}.controls{display:flex;gap:12px;flex-wrap:wrap;padding:16px;background:var(--panel);border:1px solid var(--line);border-radius:14px;margin-bottom:16px}.control{display:flex;flex-direction:column;gap:5px;color:var(--muted);font-size:12px}select{min-width:190px;color:var(--text);background:#0b1223;border:1px solid #34425e;border-radius:8px;padding:9px}
.card{background:linear-gradient(145deg,#121a2e,#0f172a);border:1px solid var(--line);border-radius:14px;padding:18px;margin:14px 0}.card h2{font-size:16px;margin:0}.hint{color:var(--muted);font-size:12px;margin:5px 0 10px}.chart{width:100%;height:360px;display:block}.legend{display:flex;gap:18px;color:var(--muted);font-size:12px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}.tablewrap{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:12px}td,th{text-align:right;padding:8px;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left}.pill{padding:2px 7px;border-radius:99px;background:#1c2944;color:#b7c7e4}.note{color:var(--muted);font-size:12px;margin:14px 2px 0}
</style><main><h1>__TITLE__</h1><div class="sub">__SUBTITLE__</div>
<div class="controls"><label class="control">Layer<select id="layer">__LAYERS__</select></label><label class="control">变量<select id="metric">__METRICS__</select></label><label class="control">绘图统计量<select id="stat"><option>p50</option><option>rms</option><option>mean</option><option>std</option><option>p01</option><option>p99</option><option>min</option><option>max</option></select></label><label class="control">阶段<select id="phase"><option value="action_only">action query（含 video/spatial/action keys）</option><option value="video_spatial_prefill">video-spatial prefill</option></select></label></div>
<section class="card"><h2 id="chartTitle">随 diffusion denoising step 的取值变化</h2><div class="hint">每个点对同一轨迹所有 replan invocation 汇总；误差带显示跨 invocation 的 P10–P90。QK 为 softmax 前 scaled dot-product logits。</div><div class="legend"><span><i class="dot" style="background:var(--cyan)"></i>__LABEL_A__</span><span><i class="dot" style="background:var(--rose)"></i>__LABEL_B__</span></div><svg id="chart" class="chart" viewBox="0 0 1000 360" preserveAspectRatio="none"></svg></section>
<section class="card"><h2>所选层的数值范围</h2><div class="hint">按 outcome、phase、denoising step 聚合；表中汇总每个 tensor 的统计摘要值。feature 字段是 Q/K/V 投影表征（Q/K 已含 RoPE），不是原始 encoder token。</div><div class="tablewrap"><table id="table"></table></div></section>
<div class="note">这里只比较两条固定轨迹的表征/路由数值，不代表成功率或因果效果。QK logits 由模型推理时的 post-RoPE Q/K 点积计算，处于 softmax 前、mask 应用前；有效 attention 还受 mask 和 softmax 影响。</div></main>
<script>const DATA=__DATA__, LABELS=__LABELS__;
const $=id=>document.getElementById(id), colors={trajectory_a:'#43d9f3',trajectory_b:'#ff7396'};
function val(row,key){if(key.startsWith('feature:')){let p=key.slice(8).split('.');return row.features?.[p[0]]?.[p[1]]}return row.qk_logits?.[key.slice(3)]}
function quant(a,p){if(!a.length)return NaN;a=a.slice().sort((x,y)=>x-y);let i=(a.length-1)*p,l=Math.floor(i);return a[l]+(a[Math.min(l+1,a.length-1)]-a[l])*(i-l)}
function points(outcome,layer,metric,stat,phase){return DATA.filter(r=>r.outcome===outcome&&r.layer==layer&&r.phase===phase).map(r=>({r,v:val(r,metric)})).filter(x=>x.v&&Number.isFinite(x.v[stat])).sort((a,b)=>a.r.denoise_step-b.r.denoise_step).map(x=>({x:x.r.denoise_step,y:x.v[stat],lo:x.v.across_calls?.[stat]?.[0]??x.v[stat],hi:x.v.across_calls?.[stat]?.[1]??x.v[stat],n:x.v.calls??1}))}
function draw(){let layer=+$('layer').value,metric=$('metric').value,stat=$('stat').value,phase=$('phase').value,svg=$('chart'),W=1000,H=360,L=65,R=20,T=20,B=42;let series=['trajectory_a','trajectory_b'].map(o=>({o,p:points(o,layer,metric,stat,phase)}));let all=series.flatMap(s=>s.p),xs=all.map(p=>p.x),ys=all.flatMap(p=>[p.lo,p.hi]).filter(Number.isFinite);if(!all.length){svg.innerHTML='<text x="30" y="50" fill="#94a3b8">该层/阶段没有数据</text>';return}let xmin=Math.min(...xs),xmax=Math.max(...xs)||1,ymin=Math.min(...ys),ymax=Math.max(...ys);if(ymin===ymax){ymin-=1;ymax+=1}let X=x=>L+(x-xmin)/(xmax-xmin||1)*(W-L-R),Y=y=>T+(ymax-y)/(ymax-ymin)*(H-T-B);let s='';for(let i=0;i<=4;i++){let y=T+i*(H-T-B)/4,v=ymax-i*(ymax-ymin)/4;s+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#26334e"/><text x="${L-8}" y="${y+4}" text-anchor="end" fill="#94a3b8" font-size="11">${v.toPrecision(3)}</text>`}series.forEach(z=>{if(!z.p.length)return;let c=colors[z.o],band1=z.p.map(p=>`${X(p.x)},${Y(p.hi)}`).join(' '),band2=z.p.slice().reverse().map(p=>`${X(p.x)},${Y(p.lo)}`).join(' '),line=z.p.map(p=>`${X(p.x)},${Y(p.y)}`).join(' ');s+=`<polygon points="${band1} ${band2}" fill="${c}" opacity=".13"/><polyline points="${line}" fill="none" stroke="${c}" stroke-width="2.5"/>`;z.p.forEach(p=>s+=`<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="3.5" fill="${c}"><title>step ${p.x}: ${p.y.toPrecision(5)} (n=${p.n})</title></circle>`)});s+=`<text x="${(L+W-R)/2}" y="${H-8}" text-anchor="middle" fill="#94a3b8" font-size="12">Denoising step</text>`;svg.innerHTML=s;renderTable(layer,metric,phase)}
function renderTable(layer,metric,phase){let rows=DATA.filter(r=>r.layer==layer&&r.phase===phase&&val(r,metric)).map(r=>({outcome:r.outcome,invoke:r.invocation,step:r.denoise_step,v:val(r,metric)}));let t='<tr><th>轨迹</th><th>Replan</th><th>Denoise</th><th>Min</th><th>P01</th><th>Median</th><th>Mean</th><th>RMS</th><th>P99</th><th>Max</th><th>N</th></tr>';rows.forEach(x=>{let v=x.v;t+=`<tr><td><span class="pill">${LABELS[x.outcome]}</span></td><td>${x.invoke}</td><td>${x.step}</td>${['min','p01','p50','mean','rms','p99','max'].map(k=>`<td>${Number(v[k]).toPrecision(5)}</td>`).join('')}<td>${v.n}</td></tr>`});$('table').innerHTML=t}
['layer','metric','stat','phase'].forEach(id=>$(id).addEventListener('change',draw));draw();</script></html>'''
    page = (page.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle)
            .replace("__LAYERS__", options).replace("__METRICS__", metric_options)
            .replace("__LABEL_A__", html.escape(args.label_a)).replace("__LABEL_B__", html.escape(args.label_b))
            .replace("__LABELS__", labels).replace("__DATA__", payload))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(json.dumps({"rows": len(rows), "layers": layers, "metrics": len(metrics), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
