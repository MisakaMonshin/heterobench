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
    data_json = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")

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
{Path(__file__).with_name("tokens.css").read_text(encoding="utf-8")}
  .mock-banner {{ background: var(--warn-bg); color: var(--warn); border-bottom: 2px solid var(--warn-bd);
                  padding: 10px 20px; font-weight: 700; text-align: center; letter-spacing: .04em; }}
  header {{ background: var(--card); border-bottom: 1px solid var(--border); padding: 18px 28px; }}
  header h1 {{ margin: 0; font-size: 22px; }}
  header p {{ margin: 4px 0 0; color: var(--muted); font-size: 13px; }}
  main {{ max-width: 1220px; margin: 20px auto; padding: 0 20px 40px; display: grid;
          grid-template-columns: minmax(0, 1fr); gap: var(--space-4); overflow-wrap: anywhere; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr)); gap: var(--space-4); }}
  .card {{ padding: 16px 18px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 15px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: var(--space-3); align-items: end; }}
  label {{ display: flex; flex-direction: column; gap: var(--space-1); font-size: 12px;
           color: var(--muted); font-weight: 600; min-width: 0; max-width: 100%; }}
  select, input {{ padding: 6px 10px; font-size: 13px; color: var(--text); min-width: 110px; max-width: 100%; }}
  button {{ padding: 7px 14px; background: var(--accent); color: var(--card); font-weight: 600; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: var(--space-3); }}
  .kpi {{ padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
  svg.chart {{ width: 100%; height: auto; display: block; }}
  table {{ font-size: 12.5px; }}
  .rec-box {{ margin-top: 10px; padding: 10px 12px; border-radius: var(--radius-sm);
              background: var(--accent-bg); border: 1px solid var(--border); font-size: 13px; }}
</style>
</head>
<body>
<a class="skip-link" href="#main-content">Skip to content</a>
{banner}
<header>
  <h1>HeteroBench — Heterogeneous Inference Crossover &amp; SLA Dashboard</h1>
  <p>Zero-CDN offline interactive report · synchronized model-only vs end-to-end latency, H2D/D2H overhead, and parity audit</p>
</header>
<main id="main-content" tabindex="-1">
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
<script id="bench-data" type="application/json">{data_json}</script>
<script>
const DATA = JSON.parse(document.getElementById("bench-data").textContent);
const records = DATA.records || [];
const probes = DATA.probes || [];
const crossovers = (DATA.summary && DATA.summary.crossovers) || [];

function uniq(arr) {{ return [...new Set(arr)]; }}
function fillSelect(el, items, labelFn) {{
  el.replaceChildren();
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

function plot(svg, tag, attrs, label) {{
  const node = document.createElementNS(svg.namespaceURI, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (label !== undefined) node.textContent = label;
  svg.append(node);
}}

function drawLines(svgId, series, yLabel, xoverBatch) {{
  const svg = document.getElementById(svgId);
  const W = 560, H = 270, ml = 58, mr = 18, mt = 18, mb = 42;
  const iw = W - ml - mr, ih = H - mt - mb;
  const allPts = series.flatMap(s => s.pts);
  svg.replaceChildren();
  if (!allPts.length) {{ plot(svg, "text", {{ x: 280, y: 135, "text-anchor": "middle", fill: "#64748b" }}, "No data"); return; }}
  const xs = uniq(allPts.map(p => p.x)).sort((a,b) => a-b);
  const maxY = Math.max(...allPts.map(p => p.y)) * 1.12 || 1;
  const xPos = x => ml + (xs.length === 1 ? iw/2 : (xs.indexOf(x) / (xs.length - 1)) * iw);
  const yPos = y => mt + ih - (y / maxY) * ih;


  for (let i = 0; i <= 4; i++) {{
    const yv = (maxY * i) / 4, yp = yPos(yv);
    plot(svg, "line", {{ x1: ml, y1: yp, x2: W-mr, y2: yp, stroke: "#e2e8f0", "stroke-width": 1 }});
    plot(svg, "text", {{ x: ml-8, y: yp+4, "text-anchor": "end", "font-size": 10.5, fill: "#64748b" }}, yv.toFixed(yv < 10 ? 2 : 1));
  }}
  xs.forEach(x => {{
    const xp = xPos(x);
    plot(svg, "text", {{ x: xp, y: H-mb+16, "text-anchor": "middle", "font-size": 10.5, fill: "#475569" }}, x);
  }});
  plot(svg, "text", {{ x: ml+iw/2, y: H-6, "text-anchor": "middle", "font-size": 11, fill: "#475569" }}, "batch_size");
  plot(svg, "text", {{ x: 14, y: mt+ih/2, transform: `rotate(-90 14 ${{mt+ih/2}})`, "text-anchor": "middle", "font-size": 11, fill: "#475569" }}, yLabel);

  if (xoverBatch !== null && xs.includes(xoverBatch)) {{
    const xp = xPos(xoverBatch);
    plot(svg, "line", {{ x1: xp, y1: mt, x2: xp, y2: mt+ih, stroke: "var(--bad)", "stroke-dasharray": "5,4", "stroke-width": 1.5 }});
    plot(svg, "text", {{ x: xp+4, y: mt+12, "font-size": 10, fill: "var(--bad)" }}, `crossover≈${{xoverBatch}}`);
  }}

  series.forEach((s, si) => {{
    const pts = s.pts.slice().sort((a,b) => a.x - b.x);
    const d = pts.map((p,i) => `${{i?'L':'M'}} ${{xPos(p.x).toFixed(1)}} ${{yPos(p.y).toFixed(1)}}`).join(" ");
    plot(svg, "path", {{ d: d, fill: "none", stroke: s.color, "stroke-width": 2.2 }});
    pts.forEach(p => {{
      plot(svg, "circle", {{ cx: xPos(p.x).toFixed(1), cy: yPos(p.y).toFixed(1), r: 3.6, fill: s.color }});
    }});
    const lx = ml + (si % 3) * 145, ly = mt + ih + 34;
    plot(svg, "rect", {{ x: lx, y: ly-8, width: 10, height: 3, fill: s.color }});
    plot(svg, "text", {{ x: lx+14, y: ly-3, "font-size": 10, fill: "#334155" }}, s.name);
  }});
}}

function drawOverhead(rows) {{
  const svg = document.getElementById("ovChart");
  const acc = rows.filter(r => r.backend !== "cpu").sort((a,b) => a.batch_size - b.batch_size);
  svg.replaceChildren();
  if (!acc.length) {{ plot(svg, "text", {{ x: 280, y: 125, "text-anchor": "middle", fill: "#64748b" }}, "No accelerator records"); return; }}
  const W = 560, H = 250, ml = 56, mr = 16, mt = 18, mb = 36;
  const iw = W - ml - mr, ih = H - mt - mb;
  const maxY = Math.max(...acc.map(r => r.end_to_end.p50_ms)) * 1.15 || 1;
  const bw = Math.min(54, iw / acc.length * 0.58);

  acc.forEach((r, idx) => {{
    const cx = ml + (idx + 0.5) * (iw / acc.length);
    const mH = (r.model_only.p50_ms / maxY) * ih;
    const oV = Math.max(0, r.end_to_end.p50_ms - r.model_only.p50_ms);
    const oH = (oV / maxY) * ih;
    plot(svg, "rect", {{ x: cx-bw/2, y: mt+ih-mH, width: bw, height: mH, fill: "var(--accent)" }});
    plot(svg, "rect", {{ x: cx-bw/2, y: mt+ih-mH-oH, width: bw, height: oH, fill: "var(--warn)" }});
    plot(svg, "text", {{ x: cx, y: H-16, "text-anchor": "middle", "font-size": 11, fill: "#475569" }}, `b=${{r.batch_size}}`);
    plot(svg, "text", {{ x: cx, y: mt+ih-mH-oH-5, "text-anchor": "middle", "font-size": 9.5, fill: "#475569" }}, r.end_to_end.p50_ms.toFixed(1));
  }});
  plot(svg, "rect", {{ x: ml, y: 4, width: 10, height: 8, fill: "var(--accent)" }});
  plot(svg, "text", {{ x: ml+14, y: 12, "font-size": 10, fill: "#334155" }}, "Model-only");
  plot(svg, "rect", {{ x: ml+92, y: 4, width: 10, height: 8, fill: "var(--warn)" }});
  plot(svg, "text", {{ x: ml+106, y: 12, "font-size": 10, fill: "#334155" }}, "H2D/D2H Overhead");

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
  const groups = Object.create(null);
  rows.forEach(r => {{
    const key = r.backend === "cpu" ? `CPU t=${{r.threads}}` : r.backend.toUpperCase();
    (groups[key] = groups[key] || []).push(r);
  }});
  const latSeries = [], thrSeries = [];
  let ci = 0;
  Object.keys(groups).sort().forEach(k => {{
    const color = k.startsWith("CPU") ? colors[ci++ % colors.length] : "var(--accent)";
    latSeries.push({{ name: k, color, pts: groups[k].map(r => ({{ x: r.batch_size, y: r[mode].p50_ms }})) }});
    thrSeries.push({{ name: k, color, pts: groups[k].map(r => ({{ x: r.batch_size, y: r[mode].throughput_samples_s }})) }});
  }});

  drawLines("latChart", latSeries, "P50 ms", xover ? xover.discrete_batch_size : null);
  drawLines("thrChart", thrSeries, "samples/s", xover ? xover.discrete_batch_size : null);
  drawOverhead(rows);

  const kpis = document.getElementById("kpiGrid");
  const fastest = rows.slice().sort((a,b) => a[mode].p50_ms - b[mode].p50_ms)[0];
  const bestThr = rows.slice().sort((a,b) => b[mode].throughput_samples_s - a[mode].throughput_samples_s)[0];
  kpis.replaceChildren();
  [
    ["Crossover Status", xover ? xover.classification : "n/a"],
    ["Discrete Batch", xover && xover.discrete_batch_size ? `batch=${{xover.discrete_batch_size}}` : "—"],
    ["Lowest P50", fastest ? `${{fastest[mode].p50_ms.toFixed(2)}} ms (${{fastest.backend.toUpperCase()}} b=${{fastest.batch_size}})` : "—"],
    ["Peak Throughput", bestThr ? `${{bestThr[mode].throughput_samples_s.toFixed(1)}} /s (${{bestThr.backend.toUpperCase()}} b=${{bestThr.batch_size}})` : "—"],
  ].forEach(([label, value]) => {{
    const item = document.createElement("div");
    item.className = "card kpi tabular-nums";
    for (const [cls, text] of [["lbl", label], ["val", value]]) {{
      const part = document.createElement("div");
      part.className = cls;
      part.textContent = text;
      item.append(part);
    }}
    kpis.append(item);
  }});

  const tbody = document.getElementById("parityBody");
  tbody.replaceChildren();
  rows.forEach(r => {{
    const p = r.parity || {{}};
    const ok = p.non_finite_count === 0 && p.allclose_1e3;
    const tr = tbody.insertRow();
    for (const value of [r.backend.toUpperCase(), r.model + " (" + (r.seq_len ?? "224x224") + ")",
      r.precision, r.batch_size, r.threads, p.max_abs_diff?.toExponential(2),
      p.rmse?.toExponential(2), p.min_cosine_sim?.toFixed(6), p.non_finite_count]) {{
      tr.insertCell().textContent = value ?? "—";
    }}
    const badge = document.createElement("span");
    badge.className = ok ? "badge ok" : "badge warn";
    badge.textContent = ok ? "PASS" : "CHECK";
    tr.insertCell().append(badge);
  }});

  const probeBox = document.getElementById("probeBox");
  probeBox.replaceChildren();
  for (const pr of probes) {{
    const line = document.createElement("div");
    line.textContent = [
      "OS: " + pr.os, "CPU: " + pr.cpu_model + " (" + (pr.logical_cores ?? "?") + " cores)",
      "PyTorch: " + (pr.torch_version ?? "absent"), "Stop-Rule: " + pr.stop_rule,
      "Smoke(FP32/FP16/BF16): " + [pr.smoke.fp32, pr.smoke.fp16, pr.smoke.bf16].join("/")
    ].join(" · ");
    probeBox.append(line);
  }}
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
  box.textContent = `Recommended: ${{o.backend.toUpperCase()}} · prec=${{o.precision}} · batch=${{o.batch_size}} · threads=${{o.threads}} ` +
    `→ throughput ${{o[mode].throughput_samples_s.toFixed(1)}} samples/s, P95 ${{o[mode].p95_ms.toFixed(2)}} ms ` +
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
