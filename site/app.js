"use strict";
const query = new URLSearchParams(location.search);
const filters = document.querySelector("#filters");
const count = document.querySelector("#count");
const body = document.querySelector("tbody");
const labels = {model: "模型", seq_len_or_input_shape: "输入规格", batch_size: "批量",
                device: "设备", threads: "线程", precision: "精度"};
const comparison = {model: "MiniLM", seq_len_or_input_shape: "128", batch_size: "1"};

function appendRow(r, open) {
  const tr = body.insertRow();
  const button = document.createElement("button");
  tr.insertCell().append(button);
  for (const key of [...Object.keys(labels), "p50_ms", "p95_ms", "vram_mib", "max_abs_diff", "cos"]) {
    const td = tr.insertCell();
    if (key === "device") {
      const badge = document.createElement("span");
      badge.className = r.device === "DCU" ? "badge verify" : "badge";
      badge.textContent = r.device;
      td.append(badge);
    } else {
      td.textContent = r[key] ?? "";
    }
  }
  const detail = body.insertRow();
  const cell = detail.insertCell();
  cell.colSpan = tr.cells.length;
  const pre = document.createElement("pre");
  pre.textContent = JSON.stringify(r, null, 2);
  cell.append(pre);
  const guide = document.createElement("a");
  guide.href = "#guide";
  guide.textContent = "查看选型指南";
  guide.onclick = () => { document.querySelector("#guide").open = true; };
  cell.append(guide);
  function expand(show) {
    detail.hidden = !show;
    button.textContent = (show ? "− " : "+ ") + r.record_id;
    button.setAttribute("aria-expanded", String(show));
  }
  expand(open);
  button.onclick = () => expand(detail.hidden);
}

function init(rows) {
  const ids = (query.get("ids") || "").split(",").filter(Boolean);
  for (const [key, title] of Object.entries(labels)) {
    const label = document.createElement("label");
    label.textContent = title;
    const select = document.createElement("select");
    select.name = key;
    select.add(new Option("全部", ""));
    const choices = new Set(rows.map(r => r[key]));
    for (const v of choices) select.add(new Option(v ?? "不适用", String(v)));
    if (key === "threads") select.add(new Option("16 与 32", "16,32"));
    select.value = query.get(key) || "";
    if (select.selectedIndex < 0) select.selectedIndex = 0;
    label.append(select);
    filters.append(label);
  }
  function render(changed) {
    const state = [...new FormData(filters)].filter(([, v]) => v);
    if (changed) {
      ids.length = 0;
      const url = new URL(location.href);
      url.search = new URLSearchParams(state).toString();
      try {
        history.replaceState(null, "", url);
      } catch (error) {
        // Some browsers restrict history updates for file URLs.
        if (error.name !== "SecurityError") throw error;
        location.replace(url);
        return;
      }
      share.textContent = "复制筛选链接";
      document.querySelector(".scroll").scrollTop = 0;
    }
    body.replaceChildren();
    const subset = rows.filter(r => (!ids.length || ids.includes(r.record_id)) &&
      state.every(([k, v]) => v.split(",").includes(String(r[k]))));
    count.textContent = subset.length + " / " + rows.length + (subset.length ? "" : " 无匹配，请调整筛选");
    subset.forEach(r => appendRow(r, !!ids.length));
  }
  function applyPreset(values) {
    for (const select of filters.elements) select.value = values[select.name] || "";
    render(true);
  }
  document.querySelector("#preset").onclick = () => applyPreset(comparison);
  document.querySelector("#reset").onclick = () => applyPreset({});
  filters.onchange = () => render(true);
  render(false);
}

const share = document.querySelector("#share");
share.onclick = async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    share.textContent = "已复制";
  } catch {
    window.prompt("复制筛选链接", location.href);
  }
};
async function loadRecords() {
  const data = document.getElementById("bench-data");
  if (data) return JSON.parse(data.textContent);
  const response = await fetch("./data/records.json");
  if (!response.ok) throw new Error("Missing benchmark data");
  return response.json();
}
loadRecords().then(init).catch(() => { count.textContent = "数据加载失败，请检查看板文件"; });
