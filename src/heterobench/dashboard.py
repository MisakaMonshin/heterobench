"""Single-file, zero-CDN offline interactive HTML dashboard generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .analyzer import analyze_runs
from .schema import BenchmarkRun


def render_dashboard_html(runs: Sequence[BenchmarkRun]) -> str:
    """Render a self-contained offline dashboard with zero external network URLs."""
    summary = analyze_runs(runs)
    payload = {
        "synthetic_mock_demo": summary["synthetic_mock_demo"],
        "summary": summary,
        "probes": [r.probe.to_dict() for r in runs],
        "records": [rec.to_dict() for r in runs for rec in r.records],
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    banner = ""
    if payload["synthetic_mock_demo"]:
        banner = (
            '<div class="mock-banner">'
            "SYNTHETIC MOCK DEMO — NOT REAL HARDWARE MEASUREMENTS"
            "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>HeteroBench — Inference Crossover &amp; SLA Dashboard</title>
<style>
  :root {{
    --bg: #f6f8fb; --card: #ffffff; --ink: #172033; --muted: #5b677c;
    --line: #dde3ec; --accent: #2563eb; --acc2: #0f766e; --warn: #b45309;
    --warn-bg: #fef3c7; --cpu1: #475569; --cpu2: #64748b; --cpu3: #94a3b8;
    --dcu: #2563eb; --xover: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
          background: var(--bg); color: var(--ink); }}
  .mock-banner {{ background: var(--warn-bg); color: var(--warn); border-bottom: 2px solid #f59e0b;
                  padding: 10px 20px; font-weight: 700; text-align: center; letter-spacing: .04em; }}
  header {{ background: var(--card); border-bottom: 1px solid var(--line); padding: 18px 28px; }}
  header h1 {{ margin: 0; font-size: 22px; }}
  header p {{ margin: 4px 0 0; color: var(--muted); font-size: 13px; }}
  main {{ max-width: 1220px; margin: 20px auto; padding: 0 20px 40px; display: grid; gap: 16px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 15px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: end; }}
  label {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); font-weight: 600; }}
  select, input {{ padding: 6px 10px; border: 1px solid var(--line); border-radius: 6px; font-size: 13px;
                   background: #fff; color: var(--ink); min-width: 110px; }}
  button {{ padding: 7px 14px; border: 0; border-radius: 6px; background: var(--accent); color: #fff;
            font-weight: 600; cursor: pointer; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .kpi {{ border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; background: #fafcff; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
  svg.chart {{ width: 100%; height: 270px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--line); text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: #f8fafc; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 600; }}
  .ok {{ background: #dcfce7; color: #166534; }}
  .warn {{ background: #fee2e2; color: #991b1b; }}
  .rec-box {{ margin-top: 10px; padding: 10px 12px; border-radius: 8px; background: #eff6ff;
              border: 1px solid #bfdbfe; font-size: 13px; }}
</style>
</head>
<body>
{banner}
<header>
  <h1>HeteroBench — Heterogeneous Inference Crossover &amp; SLA Dashboard</h1>
  <p>Zero-CDN offline interactive report · synchronized model-only vs end-to-end latency, H2D/D2H overhead, and parity audit</p>
</header>
<main>
  <section class="card">
    <h2>Interactive Controls</h2>
    <div class="controls">
      <label>Model <select id="selModel"></select></label>
      <label>SeqLen / Input <select id="selSeq"></select></label>
      <label>Precision <select id="selPrec"></select></label>
      <label>Timing Mode
        <select id="selMode">
          <option value="end_to_end">End-to-End (H2D + Compute + D2H)</option>
          <option value="model_only">Model-Only (Pre-Staged)</option>
        </select>
      </label>
    </div>
  </section>

  <section class="kpis" id="kpiGrid"></section>

  <div class="grid-2">
    <section class="card">
      <h2>P50 Latency vs Batch Size (ms, lower is better)</h2>
      <svg id="latChart" class="chart" viewBox="0 0 560 270"></svg>
    </section>
    <section class="card">
      <h2>Throughput vs Batch Size (samples/s, higher is better)</h2>
      <svg id="thrChart" class="chart" viewBox="0 0 560 270"></svg>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <h2>Accelerator H2D/D2H Transfer Overhead (ms)</h2>
      <svg id="ovChart" class="chart" viewBox="0 0 560 250"></svg>
    </section>
    <section class="card">
      <h2>Live SLA Configuration Recommender</h2>
      <div class="controls">
        <label>Max P95 (ms) <input id="slaP95" type="number" step="1" placeholder="e.g. 25"/></label>
        <label>Min Throughput <input id="slaThr" type="number" step="10" placeholder="samples/s"/></label>
        <label>Max Abs Diff <input id="slaDiff" type="number" step="0.0001" placeholder="e.g. 0.001"/></label>
        <button id="btnRec" type="button">Recommend</button>
      </div>
      <div id="recOut" class="rec-box">Click Recommend to evaluate SLA constraints against loaded benchmark runs.</div>
    </section>
  </div>

  <section class="card">
    <h2>Cross-Backend Numerical Parity Audit</h2>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr><th>Backend</th><th>Model / Input</th><th>Prec</th><th>Batch</th><th>Threads</th>
              <th>Max Abs Diff</th><th>RMSE</th><th>Cosine Sim</th><th>Non-Finite</th><th>Status</th></tr>
        </thead>
        <tbody id="parityBody"></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Environment Probe &amp; Stop-Rule Summary</h2>
    <div id="probeBox" style="font-size:13px; color:#334155;"></div>
  </section>
</main>
<script>
const DATA = {data_json};
const records = DATA.records || [];
const probes = DATA.probes || [];
const crossovers = (DATA.summary && DATA.summary.crossovers) || [];

function uniq(arr) {{ return [...new Set(arr)]; }}
function fillSelect(el, items, labelFn) {{
  el.innerHTML = "";
  items.forEach(v => {{
    const o = document.createElement("option");
    o.value = String(v);
    o.textContent = labelFn ? labelFn(v) : String(v);
    el.appendChild(o);
  }});
}}

const selModel = document.getElementById("selModel");
const selSeq = document.getElementById("selSeq");
const selPrec = document.getElementById("selPrec");
const selMode = document.getElementById("selMode");

fillSelect(selModel, uniq(records.map(r => r.model)));
function refreshSubFilters() {{
  const m = selModel.value;
  const sub = records.filter(r => r.model === m);
  const seqs = uniq(sub.map(r => r.seq_len === null ? "224x224" : r.seq_len));
  fillSelect(selSeq, seqs);
  fillSelect(selPrec, uniq(sub.map(r => r.precision)));
}}
refreshSubFilters();

function currentRows() {{
  const m = selModel.value;
  const s = selSeq.value;
  const p = selPrec.value;
  return records.filter(r => r.model === m && r.precision === p &&
    ((r.seq_len === null ? "224x224" : String(r.seq_len)) === s));
}}

function drawLines(svgId, series, yLabel, xoverBatch) {{
  const svg = document.getElementById(svgId);
  const W = 560, H = 270, ml = 58, mr = 18, mt = 18, mb = 42;
  const iw = W - ml - mr, ih = H - mt - mb;
  const allPts = series.flatMap(s => s.pts);
  if (!allPts.length) {{ svg.innerHTML = '<text x="280" y="135" text-anchor="middle" fill="#64748b">No data</text>'; return; }}
  const xs = uniq(allPts.map(p => p.x)).sort((a,b) => a-b);
  const maxY = Math.max(...allPts.map(p => p.y)) * 1.12 || 1;
  const xPos = x => ml + (xs.length === 1 ? iw/2 : (xs.indexOf(x) / (xs.length - 1)) * iw);
  const yPos = y => mt + ih - (y / maxY) * ih;

  let out = `<rect x="0" y="0" width="${{W}}" height="${{H}}" fill="#fff"/>`;
  for (let i = 0; i <= 4; i++) {{
    const yv = (maxY * i) / 4, yp = yPos(yv);
    out += `<line x1="${{ml}}" y1="${{yp}}" x2="${{W-mr}}" y2="${{yp}}" stroke="#e2e8f0" stroke-width="1"/>`;
    out += `<text x="${{ml-8}}" y="${{yp+4}}" text-anchor="end" font-size="10.5" fill="#64748b">${{yv.toFixed(yv < 10 ? 2 : 1)}}</text>`;
  }}
  xs.forEach(x => {{
    const xp = xPos(x);
    out += `<text x="${{xp}}" y="${{H-mb+16}}" text-anchor="middle" font-size="10.5" fill="#475569">${{x}}</text>`;
  }});
  out += `<text x="${{ml+iw/2}}" y="${{H-6}}" text-anchor="middle" font-size="11" fill="#475569">batch_size</text>`;
  out += `<text x="14" y="${{mt+ih/2}}" transform="rotate(-90 14 ${{mt+ih/2}})" text-anchor="middle" font-size="11" fill="#475569">${{yLabel}}</text>`;

  if (xoverBatch !== null && xs.includes(xoverBatch)) {{
    const xp = xPos(xoverBatch);
    out += `<line x1="${{xp}}" y1="${{mt}}" x2="${{xp}}" y2="${{mt+ih}}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.5"/>`;
    out += `<text x="${{xp+4}}" y="${{mt+12}}" font-size="10" fill="#dc2626">crossover≈${{xoverBatch}}</text>`;
  }}

  series.forEach((s, si) => {{
    const pts = s.pts.slice().sort((a,b) => a.x - b.x);
    const d = pts.map((p,i) => `${{i?'L':'M'}} ${{xPos(p.x).toFixed(1)}} ${{yPos(p.y).toFixed(1)}}`).join(" ");
    out += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="2.2"/>`;
    pts.forEach(p => {{
      out += `<circle cx="${{xPos(p.x).toFixed(1)}}" cy="${{yPos(p.y).toFixed(1)}}" r="3.6" fill="${{s.color}}"/>`;
    }});
    const lx = ml + (si % 3) * 145, ly = mt + ih + 34;
    out += `<rect x="${{lx}}" y="${{ly-8}}" width="10" height="3" fill="${{s.color}}"/>`;
    out += `<text x="${{lx+14}}" y="${{ly-3}}" font-size="10" fill="#334155">${{s.name}}</text>`;
  }});
  svg.innerHTML = out;
}}

function drawOverhead(rows) {{
  const svg = document.getElementById("ovChart");
  const acc = rows.filter(r => r.backend !== "cpu").sort((a,b) => a.batch_size - b.batch_size);
  if (!acc.length) {{ svg.innerHTML = '<text x="280" y="125" text-anchor="middle" fill="#64748b">No accelerator records</text>'; return; }}
  const W = 560, H = 250, ml = 56, mr = 16, mt = 18, mb = 36;
  const iw = W - ml - mr, ih = H - mt - mb;
  const maxY = Math.max(...acc.map(r => r.end_to_end.p50_ms)) * 1.15 || 1;
  const bw = Math.min(54, iw / acc.length * 0.58);
  let out = `<rect x="0" y="0" width="${{W}}" height="${{H}}" fill="#fff"/>`;
  acc.forEach((r, idx) => {{
    const cx = ml + (idx + 0.5) * (iw / acc.length);
    const mH = (r.model_only.p50_ms / maxY) * ih;
    const oV = Math.max(0, r.end_to_end.p50_ms - r.model_only.p50_ms);
    const oH = (oV / maxY) * ih;
    out += `<rect x="${{cx-bw/2}}" y="${{mt+ih-mH}}" width="${{bw}}" height="${{mH}}" fill="#2563eb"/>`;
    out += `<rect x="${{cx-bw/2}}" y="${{mt+ih-mH-oH}}" width="${{bw}}" height="${{oH}}" fill="#f59e0b"/>`;
    out += `<text x="${{cx}}" y="${{H-16}}" text-anchor="middle" font-size="11" fill="#475569">b=${{r.batch_size}}</text>`;
    out += `<text x="${{cx}}" y="${{mt+ih-mH-oH-5}}" text-anchor="middle" font-size="9.5" fill="#475569">${{r.end_to_end.p50_ms.toFixed(1)}}</text>`;
  }});
  out += `<rect x="${{ml}}" y="4" width="10" height="8" fill="#2563eb"/><text x="${{ml+14}}" y="12" font-size="10" fill="#334155">Model-only</text>`;
  out += `<rect x="${{ml+92}}" y="4" width="10" height="8" fill="#f59e0b"/><text x="${{ml+106}}" y="12" font-size="10" fill="#334155">H2D/D2H Overhead</text>`;
  svg.innerHTML = out;
}}

function render() {{
  const rows = currentRows();
  const mode = selMode.value;
  const xover = crossovers.find(c =>
    c.model === selModel.value &&
    c.precision === selPrec.value &&
    c.metric_mode === mode &&
    ((c.seq_len === null ? "224x224" : String(c.seq_len)) === selSeq.value));

  const colors = ["#475569", "#0f766e", "#d97706", "#7c3aed"];
  const groups = {{}};
  rows.forEach(r => {{
    const key = r.backend === "cpu" ? `CPU t=${{r.threads}}` : r.backend.toUpperCase();
    (groups[key] = groups[key] || []).push(r);
  }});
  const latSeries = [], thrSeries = [];
  let ci = 0;
  Object.keys(groups).sort().forEach(k => {{
    const color = k.startsWith("CPU") ? colors[ci++ % colors.length] : "#2563eb";
    latSeries.push({{ name: k, color, pts: groups[k].map(r => ({{ x: r.batch_size, y: r[mode].p50_ms }})) }});
    thrSeries.push({{ name: k, color, pts: groups[k].map(r => ({{ x: r.batch_size, y: r[mode].throughput_samples_s }})) }});
  }});

  drawLines("latChart", latSeries, "P50 ms", xover ? xover.discrete_batch_size : null);
  drawLines("thrChart", thrSeries, "samples/s", xover ? xover.discrete_batch_size : null);
  drawOverhead(rows);

  const kpis = document.getElementById("kpiGrid");
  const fastest = rows.slice().sort((a,b) => a[mode].p50_ms - b[mode].p50_ms)[0];
  const bestThr = rows.slice().sort((a,b) => b[mode].throughput_samples_s - a[mode].throughput_samples_s)[0];
  kpis.innerHTML = [
    ["Crossover Status", xover ? xover.classification : "n/a"],
    ["Discrete Batch", xover && xover.discrete_batch_size ? `batch=${{xover.discrete_batch_size}}` : "—"],
    ["Lowest P50", fastest ? `${{fastest[mode].p50_ms.toFixed(2)}} ms (${{fastest.backend.toUpperCase()}} b=${{fastest.batch_size}})` : "—"],
    ["Peak Throughput", bestThr ? `${{bestThr[mode].throughput_samples_s.toFixed(1)}} /s (${{bestThr.backend.toUpperCase()}} b=${{bestThr.batch_size}})` : "—"],
  ].map(([l,v]) => `<div class="kpi"><div class="lbl">${{l}}</div><div class="val">${{v}}</div></div>`).join("");

  const tbody = document.getElementById("parityBody");
  tbody.innerHTML = rows.map(r => {{
    const p = r.parity || {{}};
    const ok = p.non_finite_count === 0 && p.allclose_1e3;
    return `<tr><td>${{r.backend.toUpperCase()}}</td><td>${{r.model}} (${{r.seq_len ?? "224x224"}})</td>` +
      `<td>${{r.precision}}</td><td>${{r.batch_size}}</td><td>${{r.threads}}</td>` +
      `<td>${{p.max_abs_diff !== undefined ? Number(p.max_abs_diff).toExponential(2) : "—"}}</td>` +
      `<td>${{p.rmse !== undefined ? Number(p.rmse).toExponential(2) : "—"}}</td>` +
      `<td>${{p.min_cosine_sim !== undefined ? Number(p.min_cosine_sim).toFixed(6) : "—"}}</td>` +
      `<td>${{p.non_finite_count ?? "—"}}</td>` +
      `<td><span class="badge ${{ok?'ok':'warn'}}">${{ok?'PASS':'CHECK'}}</span></td></tr>`;
  }}).join("");

  document.getElementById("probeBox").innerHTML = probes.map(pr =>
    `<div>OS: <b>${{pr.os}}</b> · CPU: ${{pr.cpu_model}} (${{pr.logical_cores ?? '?'}} cores) · ` +
    `PyTorch: <b>${{pr.torch_version ?? 'absent'}}</b> · Stop-Rule: <b>${{pr.stop_rule}}</b> · ` +
    `Smoke(FP32/FP16/BF16): ${{pr.smoke.fp32}}/${{pr.smoke.fp16}}/${{pr.smoke.bf16}}</div>`
  ).join("");
}}

document.getElementById("btnRec").addEventListener("click", () => {{
  const mode = selMode.value;
  const maxP95 = parseFloat(document.getElementById("slaP95").value);
  const minThr = parseFloat(document.getElementById("slaThr").value);
  const maxDiff = parseFloat(document.getElementById("slaDiff").value);
  const rows = currentRows().filter(r => {{
    if (!Number.isNaN(maxP95) && r[mode].p95_ms > maxP95) return false;
    if (!Number.isNaN(minThr) && r[mode].throughput_samples_s < minThr) return false;
    if (!Number.isNaN(maxDiff) && r.parity && (r.parity.non_finite_count > 0 || r.parity.max_abs_diff > maxDiff)) return false;
    return true;
  }}).sort((a,b) => b[mode].throughput_samples_s - a[mode].throughput_samples_s || a[mode].p95_ms - b[mode].p95_ms);
  const box = document.getElementById("recOut");
  if (!rows.length) {{ box.textContent = "No configuration satisfied all SLA constraints."; return; }}
  const o = rows[0];
  box.innerHTML = `<b>Recommended:</b> ${{o.backend.toUpperCase()}} · prec=${{o.precision}} · batch=${{o.batch_size}} · threads=${{o.threads}} ` +
    `→ throughput <b>${{o[mode].throughput_samples_s.toFixed(1)}}</b> samples/s, P95 <b>${{o[mode].p95_ms.toFixed(2)}}</b> ms ` +
    `(${{rows.length}} feasible).`;
}});

selModel.addEventListener("change", () => {{ refreshSubFilters(); render(); }});
selSeq.addEventListener("change", render);
selPrec.addEventListener("change", render);
selMode.addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def write_dashboard(runs: Sequence[BenchmarkRun], out_path: str | Path) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_dashboard_html(runs), encoding="utf-8", newline="\n")
    return dest
