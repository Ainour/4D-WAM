"""CPU-only evaluation reports for explicit, auditable experiment manifests."""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path

import numpy as np


def wilson(rate, n):
    if n is None:
        return None
    if n <= 0 or not 0 <= rate <= 1 or abs(rate * n - round(rate * n)) > 1e-5:
        raise ValueError(f"Rate {rate} is incompatible with episode count {n}")
    z = 1.959963984540054
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0., center - radius), min(1., center + radius)]


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def trajectory_metrics(z):
    """Discrete control-step differences; deliberately not physical jerk/speed.

    Both arms are measured separately: averaging their positions can cancel motion.
    Arm-joint differences exclude the two gripper channels for Aloha's 14-D action.
    """
    action = np.asarray(z["action"], dtype=float)
    if action.ndim != 2 or not len(action) or not np.isfinite(action).all():
        raise ValueError("action must be nonempty finite [T,D]")
    joints = np.delete(action, [6, 13], axis=1) if action.shape[1] == 14 else action
    d1 = np.linalg.norm(np.diff(joints, axis=0), axis=1)
    d2 = np.linalg.norm(np.diff(joints, n=2, axis=0), axis=1)
    replans = np.asarray(z.get("is_replan", np.zeros(len(action))), dtype=bool)
    if replans.shape != (len(action),):
        raise ValueError("is_replan length does not match action")
    metrics = {"steps": len(action), "joint_delta_mean": _mean(d1),
               "joint_second_difference_mean": _mean(d2),
               "replan_boundary_jump_mean": _mean(d1[replans[1:]]),
               "replans": int(replans.sum())}
    series = {"joint_delta": [0.] + d1.tolist(), "replan": replans.astype(int).tolist()}
    for arm in ("left", "right"):
        if arm + "_ee" in z:
            xyz = np.asarray(z[arm + "_ee"], dtype=float)[:, :3]
            if xyz.shape != (len(action), 3) or not np.isfinite(xyz).all():
                raise ValueError("Invalid EE pose series")
            # Old recorder uses all-zero placeholders for unavailable sensors.
            if np.any(xyz):
                steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                metrics[arm + "_ee_path_m"] = float(steps.sum())
                series[arm + "_ee_step_m"] = [0.] + steps.tolist()
        if arm + "_gripper" in z:
            series[arm + "_gripper"] = np.asarray(z[arm + "_gripper"], dtype=float).tolist()
    # Preserve spikes when plotting long episodes by retaining every point.
    return metrics, series


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _path(base, raw):
    p = Path(raw)
    return p if p.is_absolute() else (base / p).resolve()


def read_manifest(path):
    spec = _read_json(path)
    base = Path(path).resolve().parent
    if not spec.get("runs"):
        raise ValueError("manifest requires nonempty runs")
    names = [r["name"] for r in spec["runs"]]
    if len(set(names)) != len(names):
        raise ValueError("Run names must be unique")
    baseline = spec.get("baseline", names[0])
    if baseline not in names:
        raise ValueError("baseline must name one of the runs")
    report = {"baseline": baseline, "runs": names, "scores": [], "episodes": [], "warnings": [],
              "manifest": str(Path(path).resolve()), "run_metadata": spec["runs"]}
    for run in spec["runs"]:
        cells = {}
        for source in run.get("summaries", []):
            source = {"path": source} if isinstance(source, str) else source
            p = _path(base, source["path"])
            if not p.is_file():
                report["warnings"].append(f"{run['name']}: missing summary {p}")
                continue
            for row in _read_json(p)["per_task"]:
                for domain, key in (("demo_clean", "clean_success_rate"), ("demo_randomized", "random_success_rate")):
                    value = row.get(key)
                    if value is None:
                        continue
                    rate = float(value)
                    if not math.isfinite(rate) or not 0 <= rate <= 1:
                        raise ValueError(f"Invalid rate in {p}: {value}")
                    cell = (row["task_name"], domain)
                    if cell in cells:
                        raise ValueError(f"Duplicate task/domain for {run['name']}: {cell}; select an explicit run")
                    n = source.get("episodes_per_domain")
                    if n is not None and (not isinstance(n, int) or isinstance(n, bool)):
                        raise ValueError("episodes_per_domain must be an integer")
                    cells[cell] = {"run": run["name"], "task": cell[0], "domain": domain,
                                   "rate": rate, "n": n, "ci95": wilson(rate, n), "source": str(p)}
        if "rates_csv" in run:
            with _path(base, run["rates_csv"]).open(newline="") as f:
                for row in csv.DictReader(f):
                    if row["experiment"] != run.get("experiment", run["name"]):
                        continue
                    for domain, key in (("demo_clean", "clean_success_rate"), ("demo_randomized", "random_success_rate")):
                        if not row.get(key):
                            continue
                        cell = row["task"], domain
                        if cell in cells:
                            raise ValueError(f"Duplicate CSV cell: {cell}")
                        rate = float(row[key])
                        if not math.isfinite(rate) or not 0 <= rate <= 1:
                            raise ValueError("Invalid CSV rate")
                        cells[cell] = {"run": run["name"], "task": cell[0], "domain": domain,
                                       "rate": rate, "n": None, "ci95": None, "source": row.get("summary_path", run["rates_csv"])}
        for source in run.get("result_files", []):
            p = _path(base, source["path"])
            if not p.is_file():
                report["warnings"].append(f"{run['name']}: missing result {p}")
                continue
            # RoboTwin writes a completed scalar on the last nonblank line.
            rate = float(p.read_text().strip().splitlines()[-1])
            if not math.isfinite(rate) or not 0 <= rate <= 1:
                raise ValueError(f"Invalid completed result: {p}")
            cell = source["task"], source["domain"]
            if cell in cells:
                raise ValueError(f"Duplicate result cell: {cell}")
            n = source.get("episodes")
            if n is not None and (not isinstance(n, int) or isinstance(n, bool)):
                raise ValueError("episodes must be an integer")
            cells[cell] = {"run": run["name"], "task": cell[0], "domain": cell[1],
                           "rate": rate, "n": n, "ci95": wilson(rate, n), "source": str(p)}
        report["scores"].extend(cells.values())
        if not cells:
            report["warnings"].append(f"{run['name']}: no completed success-rate cells; not ranked")
        for source in run.get("trajectories", []):
            root = _path(base, source["path"])
            paths = sorted(root.rglob("traj.npz")) if root.is_dir() else []
            if not paths:
                report["warnings"].append(f"{run['name']}: no trajectories at {root}")
            for npz in paths:
                try:
                    meta = _read_json(npz.with_name("meta.json"))
                    if not isinstance(meta.get("success"), bool):
                        raise ValueError("missing Boolean success label")
                    # Never load object/pickle arrays from old attention-path fields.
                    with np.load(npz, allow_pickle=False) as arrays:
                        z = {k: arrays[k] for k in ("action", "is_replan", "left_ee", "right_ee", "left_gripper", "right_gripper") if k in arrays}
                    metrics, series = trajectory_metrics(z)
                    domain = meta.get("domain", source.get("domain", "unknown"))
                    if "domain" in source and "domain" in meta and source["domain"] != meta["domain"]:
                        raise ValueError("manifest domain conflicts with episode metadata")
                    mechanism_path = npz.with_name("mechanism.json")
                    mechanism = _read_json(mechanism_path) if mechanism_path.is_file() else []
                    report["episodes"].append({"run": run["name"], "task": meta["task"], "domain": domain,
                        "seed": meta.get("seed", -1), "success": meta["success"], "instruction": meta.get("instruction", ""),
                        "seed_source": meta.get("seed_source", "unknown"), "sampling": meta.get("sampling", "unknown"),
                        "policy_seed": meta.get("policy_seed"), "intervention": meta.get("intervention", "unknown"),
                        "schema_version": meta.get("schema_version", 1), "pair_group": source.get("pair_group"),
                        "protocol": [meta.get(k) for k in ("num_inference_steps", "replan_steps", "action_horizon", "step_limit")],
                        "metrics": metrics, "series": series, "mechanism": mechanism, "source": str(npz.parent)})
                except (ValueError, KeyError, OSError) as exc:
                    report["warnings"].append(f"Skipped {npz}: {exc}")
    return report


def comparisons(report):
    base = {(s["task"], s["domain"]): s for s in report["scores"] if s["run"] == report["baseline"]}
    rows = []
    for name in report["runs"]:
        scores = [s for s in report["scores"] if s["run"] == name]
        matched = [s for s in scores if (s["task"], s["domain"]) in base]
        gaps = [s["rate"] - base[s["task"], s["domain"]]["rate"] for s in matched]
        rows.append({"run": name, "available_cells": len(scores), "matched_cells": len(matched),
                     "matched_macro_sr": _mean([s["rate"] for s in matched]),
                     "baseline_on_same_cells": _mean([base[s["task"], s["domain"]]["rate"] for s in matched]),
                     "matched_delta_pp": 100 * _mean(gaps) if gaps else None,
                     "worst_cell_delta_pp": 100 * min(gaps) if gaps else None})
    return rows


def paired_outcomes(report):
    """Pair only verified scene seeds AND identical instruction/protocol/noise seed.

    Quota-selected data gets descriptive win/loss counts, never a population CI.
    Duplicate keys are excluded rather than arbitrarily selecting a rollout.
    """
    indexed = {}
    for ep in report["episodes"]:
        if (ep["seed_source"] != "simulator" or ep["seed"] is None or ep["seed"] < 0
                or not ep["pair_group"] or ep["domain"] == "unknown" or ep["policy_seed"] is None
                or len(ep.get("protocol", [])) != 4 or any(v is None for v in ep["protocol"])):
            continue
        key = (ep["task"], ep["domain"], ep["seed"], ep["instruction"], ep["pair_group"], ep["policy_seed"], tuple(ep["protocol"]))
        run = indexed.setdefault(ep["run"], {})
        run.setdefault(key, []).append(ep)
    base = indexed.get(report["baseline"], {})
    out = []
    for name, eps in indexed.items():
        if name == report["baseline"]:
            continue
        common = sorted(set(eps) & set(base))
        pairs = [(base[k][0], eps[k][0]) for k in common if len(base[k]) == len(eps[k]) == 1]
        if not pairs:
            continue
        delta = np.array([int(b["success"]) - int(a["success"]) for a, b in pairs])
        full = all(a["sampling"] == b["sampling"] == "full" for a, b in pairs)
        # Aggregate descriptive effect only: tasks have different difficulty;
        # pooled binomial/episode bootstrap intervals would imply the wrong estimand.
        out.append({"run": name, "pairs": len(pairs), "fixed_failures": int((delta == 1).sum()),
                    "new_failures": int((delta == -1).sum()), "both_success": sum(a["success"] and b["success"] for a, b in pairs),
                    "both_fail": sum(not a["success"] and not b["success"] for a, b in pairs),
                    "paired_delta_pp": float(delta.mean() * 100),
                    "sampling": "full intersection" if full else "selected sample only",
                    "duplicate_keys_excluded": len(common) - len(pairs)})
    return out


def _table(rows, fields):
    def fmt(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(f) + '</th>' for f in fields) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(fmt(row.get(f))) + '</td>' for f in fields) + '</tr>' for row in rows) + '</tbody></table>'


def process_summary(episodes):
    groups = {}
    for ep in episodes:
        key = tuple(ep[k] for k in ("run", "task", "domain", "success", "sampling"))
        groups.setdefault(key, []).append(ep)
    rows = []
    for key, eps in sorted(groups.items()):
        row = dict(zip(("run", "task", "domain", "success", "sampling"), key), episodes=len(eps))
        for metric in ("steps", "joint_delta_mean", "joint_second_difference_mean", "replan_boundary_jump_mean", "left_ee_path_m", "right_ee_path_m"):
            values = [e["metrics"][metric] for e in eps if e["metrics"].get(metric) is not None]
            row[metric + "_median"] = float(np.median(values)) if values else None
        rows.append(row)
    return rows


def score_svg(report):
    scores = {(s["run"], s["task"], s["domain"]): s["rate"] for s in report["scores"]}
    tasks = sorted({(s["task"], s["domain"]) for s in report["scores"]})
    w, h = 330 + 150 * len(report["runs"]), 130 + 32 * len(tasks)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="12">']
    for j, name in enumerate(report["runs"]):
        # Full labels via title, short readable labels in the static export.
        parts.append(f'<text x="{335+j*150}" y="35"><title>{html.escape(name)}</title>{html.escape(name[:19])}</text>')
    for i, (task, domain) in enumerate(tasks):
        y = 55 + i * 32
        parts.append(f'<text x="10" y="{y+20}">{html.escape(task)} / {domain.removeprefix("demo_")}</text>')
        for j, name in enumerate(report["runs"]):
            value = scores.get((name, task, domain))
            color = '#eef0f4' if value is None else f'hsl(170 48% {96-55*value:.1f}%)'
            text = '—' if value is None else f'{value*100:.1f}%'
            parts.append(f'<rect x="{330+j*150}" y="{y}" width="145" height="29" fill="{color}"/><text x="{375+j*150}" y="{y+20}">{text}</text>')
    parts.append('</g></svg>')
    return ''.join(parts)


def write_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report["comparisons"] = comparisons(report)
    report["paired_outcomes"] = paired_outcomes(report)
    report["process_summary"] = process_summary(report["episodes"])
    if any(e["schema_version"] < 2 for e in report["episodes"]):
        report["warnings"].append("Legacy trajectories: unknown scene/domain metadata; sensors can mix pre/post-action observations. No seed pairing or physical-velocity claims.")
    if any(s["n"] is None for s in report["scores"]):
        report["warnings"].append("Some summary denominators are unknown: no confidence intervals inferred from rounded rates or video counts.")
    if not any(e["mechanism"] for e in report["episodes"]):
        report["warnings"].append("No mechanism.json captured yet. Enable FASTWAM_MECHANISM_DIAG=1 for new evaluations.")
    # Keep JSON strict; malformed diagnostics should surface rather than become JS NaN.
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
    (output / "report.json").write_text(payload, encoding="utf-8")
    (output / "success_matrix.svg").write_text(score_svg(report), encoding="utf-8")
    for file, rows in (("comparison.csv", report["comparisons"]), ("paired_outcomes.csv", report["paired_outcomes"]), ("process_summary.csv", report["process_summary"]),
                       ("episodes.csv", [{**{k: e[k] for k in ("run", "task", "domain", "seed", "success", "sampling", "intervention", "source")}, **e["metrics"]} for e in report["episodes"]])):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        if rows:
            with (output / file).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    score_rows = [{**s, "ci95": "—" if s["ci95"] is None else f'{s["ci95"][0]:.3f} – {s["ci95"][1]:.3f}'} for s in report["scores"]]
    page = HTML.replace("__DATA__", payload.replace("<", "\\u003c"))
    page = page.replace("__SCORES__", _table(score_rows, ["run", "task", "domain", "rate", "n", "ci95", "source"]))
    page = page.replace("__COMPARISONS__", _table(report["comparisons"], list(report["comparisons"][0])))
    page = page.replace("__PAIRS__", _table(report["paired_outcomes"], list(report["paired_outcomes"][0])) if report["paired_outcomes"] else '<p>没有满足 seed、指令、协议和推理随机种子一致的可配对记录。</p>')
    page = page.replace("__MATRIX__", score_svg(report))
    page = page.replace("__PROCESS__", _table(report["process_summary"], list(report["process_summary"][0])) if report["process_summary"] else '<p>尚无过程数据。</p>')
    page = page.replace("__WARNINGS__", ''.join('<li>' + html.escape(w) + '</li>' for w in report["warnings"]))
    (output / "index.html").write_text(page, encoding="utf-8")


HTML = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>FastWAM 评估报告</title>
<style>body{font:15px system-ui;margin:32px auto;padding:0 24px;max-width:1450px;color:#17313d;background:#f7f9fc}h1,h2{color:#075b61}section{background:white;padding:22px;margin:20px 0;border:1px solid #dae3e9;border-radius:12px;overflow:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left;max-width:400px;overflow-wrap:anywhere}select{padding:8px;max-width:100%;margin:6px}svg{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}.note{color:#687580}#heat{display:flex;gap:20px;flex-wrap:wrap}canvas{image-rendering:pixelated}</style>
<h1>FastWAM：结果、过程与机制</h1><p>成功率回答能否完成；过程指标定位控制异常；分支诊断检验新增结构是否被使用。attention 集中、gate 大、动作平滑，都不能单独证明任务更好。</p>
<section><h2>数据质量与比较范围</h2><ul>__WARNINGS__</ul><p>配额轨迹仅用于诊断，不能计算总体成功率。每个方法只与 baseline 的共同 task/domain 单元比较；共同集合不同的行不可直接排名。区间为单任务 Wilson 95% 区间，不是跨训练 seed 的不确定性。</p>__COMPARISONS__</section>
<section><h2>任务 × 域 × 方法</h2>__MATRIX__<details><summary>原始值、置信区间与来源</summary>__SCORES__</details></section>
<section><h2>同场景：修复与回退</h2>__PAIRS__<p class="note">配对只在显式相同 pair_group、真实场景 seed、任务域、指令和 policy_seed 下进行。结果是共同样本的描述性比较；配额样本不做总体显著性结论。</p></section>
<section><h2>轨迹浏览</h2><details><summary>按任务 / 域 / 成败分组的过程统计</summary>__PROCESS__</details><select id="episode"></select><select id="signal"></select><pre id="epmeta"></pre><svg id="curve" viewBox="0 0 1000 240"></svg><p class="note">横轴为控制步；曲线单位见名称。joint_delta / second_difference 是关节指令的离散差分，不是物理速度/jerk。路径长度分左右臂计算。失败早停也可能导致更短路径，因此只在相同任务、域、结果条件下比较效率。</p></section>
<section><h2>最新方法：层 / 重规划 / 去噪调用诊断</h2><select id="module"></select><select id="metric"></select><svg id="mechanism" viewBox="0 0 1000 240"></svg><select id="snapshot"></select><div id="heat"></div><p class="note">机制曲线保留每次去噪调用，横轴按 replan 与 call 顺序排列。gate 是权重；contribution RMS 才包含投影与门控的实际幅度。残差 RMS 属于该层表征空间，不等于最终关节动作改变量。attention 网格是 head/query 平均，均匀或集中都不自动等价于正确。带诊断的耗时包含采集开销，不能当推理性能基准。</p></section>
<script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent), $=id=>document.getElementById(id);
function options(id,items){$(id).replaceChildren(...items.map(([v,t])=>{let o=document.createElement('option');o.value=v;o.textContent=t;return o}));}
function chart(id,values,labels){const s=$(id);s.replaceChildren();const NS='http://www.w3.org/2000/svg';
function elem(tag,attrs,text){let e=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;s.append(e);return e}
if(!values.length){elem('text',{x:30,y:80},'无可用数据');return;}let lo=Math.min(0,...values),hi=Math.max(...values);if(hi===lo)hi=lo+1;
elem('path',{d:'M60 20 V195 H980',fill:'none',stroke:'#aab8c2'});elem('text',{x:5,y:25},hi.toPrecision(3));elem('text',{x:5,y:195},lo.toPrecision(3));
let xy=values.map((v,i)=>[60+920*i/Math.max(1,values.length-1),195-175*(v-lo)/(hi-lo)]);elem('polyline',{points:xy.map(p=>p.join(',')).join(' '),fill:'none',stroke:'#067b85','stroke-width':2});
xy.forEach(([x,y],i)=>{let p=elem('circle',{cx:x,cy:y,r:3,fill:'#067b85'}),t=document.createElementNS(NS,'title');t.textContent=labels[i]+': '+values[i].toPrecision(5);p.append(t)});
elem('text',{x:60,y:225},String(labels[0]));elem('text',{x:800,y:225},String(labels.at(-1)));}
let current=null, rows=[];
options('episode',D.episodes.map((e,i)=>[i,`${e.run} | ${e.task} | ${e.domain} | seed=${e.seed} | ${e.success?'成功':'失败'} | ${i}`]));
function showEpisode(){current=D.episodes[Number($('episode').value)];if(!current){$('epmeta').textContent='没有轨迹数据';chart('curve',[],[]);chart('mechanism',[],[]);return;}
$('epmeta').textContent=JSON.stringify({source:current.source,sampling:current.sampling,intervention:current.intervention,...current.metrics},null,2);
options('signal',Object.keys(current.series).map(k=>[k,k]));showSignal();rows=current.mechanism.flatMap(r=>r.rows.map(x=>({...x,step:r.step})));
options('module',[...new Set(rows.map(r=>r.module))].map(k=>[k,k]));showModule();}
function showSignal(){let a=current?.series[$('signal').value]||[];chart('curve',a,a.map((_,i)=>i));}
function showModule(){let rr=rows.filter(r=>r.module===$('module').value);options('metric',[...new Set(rr.flatMap(r=>Object.keys(r.metrics)))].map(k=>[k,k]));options('snapshot',rr.map((r,i)=>[i,`step ${r.step} / call ${r.call}`]));showMetric();showHeat();}
function showMetric(){let rr=rows.filter(r=>r.module===$('module').value&&Number.isFinite(r.metrics[$('metric').value]));chart('mechanism',rr.map(r=>r.metrics[$('metric').value]),rr.map(r=>`step ${r.step} / call ${r.call}`));}
function showHeat(){$('heat').replaceChildren();let r=rows.filter(r=>r.module===$('module').value)[Number($('snapshot').value)];if(!r)return;
Object.entries(r.profiles).forEach(([key,p])=>{let hw=({attn_video_head:[8,10],attn_video_left:[4,5],attn_video_right:[4,5],attn_omega_coarse:[8,10],attn_common_coarse:[8,10],attn_omega_raw:[24,32]})[key];if(hw&&hw[0]*hw[1]!==p.length)hw=null;let box=document.createElement('div'),label=document.createElement('p');label.textContent=key+(hw?'':' (token index, 非像素位置)');box.append(label);let c=document.createElement('canvas');let [h,w]=hw||[1,p.length];c.width=w;c.height=h;c.style.width='240px';c.style.height=hw?'180px':'30px';let ctx=c.getContext('2d'),max=Math.max(...p,1e-12);p.forEach((v,i)=>{ctx.fillStyle=`hsl(185 65% ${97-65*v/max}%)`;ctx.fillRect(i%w,Math.floor(i/w),1,1)});box.append(c);let note=document.createElement('small');note.textContent='每图独立色阶；max='+max.toPrecision(3);box.append(note);$('heat').append(box);});}
$('episode').onchange=showEpisode;$('signal').onchange=showSignal;$('module').onchange=showModule;$('metric').onchange=showMetric;$('snapshot').onchange=showHeat;showEpisode();
</script></html>'''
