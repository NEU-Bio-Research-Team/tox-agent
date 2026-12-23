"use strict";
// Draws one run's flow. Every string from the server goes in with textContent:
// the data holds model output and user text, and none of it may become markup.
const NS = "http://www.w3.org/2000/svg";
const W = 244, H = 78, GX = 70, GY = 34, PAD = 40;
const KIND_COLOR = { message: "message", route: "route", contract: "contract", admission: "admission",
  turn: "turn", workflow: "turn", tool: "tool", gate: "gate", answer: "answer", result: "result" };

const $ = (id) => document.getElementById(id);
const state = { runs: [], flow: null, selected: null, runId: null, view: { x: 0, y: 0, k: 1 } };

function el(tag, attrs, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function svg(tag, attrs) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  return e;
}
async function get(url) {
  const r = await fetch(url, { headers: { accept: "application/json" } });
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}
function when(iso) { return iso ? new Date(iso).toLocaleString() : ""; }
function ms(v) { return v == null ? "" : v >= 1000 ? (v / 1000).toFixed(1) + " s" : v + " ms"; }

// ---- run list ------------------------------------------------------------
function renderRuns() {
  const q = $("search").value.trim().toLowerCase();
  const list = $("run-list");
  list.replaceChildren();
  for (const r of state.runs) {
    const hay = `${r.question} ${r.intent} ${r.status} ${r.run_id}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    const li = el("li");
    if (r.run_id === state.runId) li.className = "active";
    const row = el("div", { class: "row" });
    row.append(el("span", { class: "dot " + r.status }), el("span", {}, r.intent),
      el("span", {}, r.status + (r.failure_code ? " · " + r.failure_code : "")), el("span", {}, when(r.created_at)));
    li.append(row, el("div", { class: "q" }, r.question || "(no text)"));
    li.addEventListener("click", () => { location.hash = r.run_id; });
    list.append(li);
  }
}

// ---- canvas ---------------------------------------------------------------
function pos(n) { return { x: PAD + n.col * (W + GX), y: PAD + n.row * (H + GY) }; }

function renderFlow() {
  const vp = $("viewport");
  vp.replaceChildren();
  const flow = state.flow;
  $("empty").style.display = flow ? "none" : "grid";
  if (!flow) return;
  const byId = new Map(flow.nodes.map((n) => [n.id, n]));
  for (const e of flow.edges) {
    const a = byId.get(e.from), b = byId.get(e.to);
    const pa = pos(a), pb = pos(b);
    let d;
    if (e.kind === "flow") {
      const x1 = pa.x + W, y1 = pa.y + H / 2, x2 = pb.x, y2 = pb.y + H / 2, c = (x2 - x1) / 2;
      d = `M${x1},${y1} C${x1 + c},${y1} ${x2 - c},${y2} ${x2},${y2}`;
    } else {
      const x = pa.x + W / 2, y1 = pa.y + H, y2 = pb.y;
      d = `M${x},${y1} L${x},${y2}`;
    }
    vp.append(svg("path", { d, class: "edge " + e.kind }));
  }
  for (const n of flow.nodes) {
    const p = pos(n);
    const g = svg("g", { class: `node ${n.status}` + (state.selected === n.id ? " selected" : ""),
      transform: `translate(${p.x},${p.y})`, "data-id": n.id });
    g.append(svg("rect", { class: "card", width: W, height: H, rx: 10 }));
    g.append(svg("rect", { class: "bar-" + (KIND_COLOR[n.kind] || "admission"), width: 6, height: H, rx: 3 }));
    g.append(svg("circle", { class: "state", cx: W - 14, cy: 14, r: 5 }));
    const fo = svg("foreignObject", { x: 0, y: 0, width: W, height: H });
    const body = document.createElementNS("http://www.w3.org/1999/xhtml", "div");
    body.setAttribute("class", "body");
    body.append(el("div", { class: "t" }, n.title), el("div", { class: "s" }, n.subtitle || " "),
      el("div", { class: "m" }, [ms(n.ms), n.kind].filter(Boolean).join(" · ")));
    fo.append(body);
    g.append(fo);
    g.addEventListener("click", (ev) => { ev.stopPropagation(); select(n.id); });
    vp.append(g);
  }
  applyView();
}

function applyView() {
  const v = state.view;
  $("viewport").setAttribute("transform", `translate(${v.x},${v.y}) scale(${v.k})`);
}
function fit(readable) {
  if (!state.flow || !state.flow.nodes.length) return;
  const cols = Math.max(...state.flow.nodes.map((n) => n.col)) + 1;
  const rows = Math.max(...state.flow.nodes.map((n) => n.row)) + 1;
  const w = PAD * 2 + cols * W + (cols - 1) * GX, h = PAD * 2 + rows * H + (rows - 1) * GY;
  const box = $("canvas").getBoundingClientRect();
  let k = Math.min(1, box.width / w, box.height / h);
  // On load keep the text readable and start at the left: a long run is panned, not shrunk.
  if (readable === true) { k = Math.max(k, 0.85); state.view = { k, x: 0, y: 0 }; applyView(); return; }
  state.view = { k, x: Math.max(0, (box.width - w * k) / 2), y: 0 };
  applyView();
}
function enablePanZoom() {
  const s = $("svg");
  let drag = null;
  s.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y }; s.classList.add("dragging"); });
  window.addEventListener("pointermove", (e) => { if (!drag) return; state.view.x = drag.vx + e.clientX - drag.x; state.view.y = drag.vy + e.clientY - drag.y; applyView(); });
  window.addEventListener("pointerup", () => { drag = null; s.classList.remove("dragging"); });
  s.addEventListener("wheel", (e) => {
    e.preventDefault();
    const box = s.getBoundingClientRect(), v = state.view;
    const px = e.clientX - box.left, py = e.clientY - box.top;
    const k = Math.min(2.5, Math.max(0.15, v.k * (e.deltaY < 0 ? 1.12 : 1 / 1.12)));
    v.x = px - (px - v.x) * (k / v.k); v.y = py - (py - v.y) * (k / v.k); v.k = k; applyView();
  }, { passive: false });
  s.addEventListener("click", () => select(null));
}

// ---- summary and drawer --------------------------------------------------------
function renderSummary() {
  const box = $("summary");
  box.replaceChildren();
  const s = state.flow && state.flow.summary;
  if (!s) return;
  const chip = (label, value, cls) => { const c = el("span", { class: "chip " + (cls || "") }); c.append(el("b", {}, label + " "), document.createTextNode(String(value))); box.append(c); };
  chip("status", s.status + (s.failure_code ? " · " + s.failure_code : ""), s.status === "completed" ? "ok" : s.status === "failed" ? "error" : "");
  chip("intent", s.intent); chip("model", s.model || "—"); chip("duration", ms(s.duration_ms) || "—");
  chip("model calls", s.model_calls); chip("tool calls", s.tool_calls);
  if (s.tool_errors) chip("tool errors", s.tool_errors, "error");
  chip("tokens in/out", `${s.input_tokens} / ${s.output_tokens}`); chip("cost", "$" + s.cost_usd);
}

function select(id) {
  state.selected = id;
  renderFlow();
  const drawer = $("drawer");
  const node = state.flow && state.flow.nodes.find((n) => n.id === id);
  if (!node) { drawer.classList.add("hidden"); return; }
  drawer.classList.remove("hidden");
  drawer.replaceChildren();
  const close = el("button", { class: "close", type: "button", title: "Close" }, "×");
  close.addEventListener("click", () => select(null));
  const kind = el("span", { class: "kind" }, node.kind);
  kind.style.background = getComputedStyle(document.documentElement).getPropertyValue("--" + (KIND_COLOR[node.kind] || "admission"));
  drawer.append(close, kind, el("h2", {}, node.title),
    el("div", { class: "sub" }, [node.subtitle, node.status, ms(node.ms), when(node.at)].filter(Boolean).join(" · ")));
  for (const sec of node.sections) drawer.append(renderSection(sec));
}

function renderSection(sec) {
  const s = el("section");
  const h = el("h3", {}, sec.title);
  if (sec.type === "text" || sec.type === "json") {
    const b = el("button", { class: "copy", type: "button" }, "copy");
    b.addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText(sec.body));
    h.append(b);
  }
  s.append(h);
  if (sec.type === "kv") {
    const t = el("table");
    for (const [k, v] of sec.items) { const r = el("tr"); r.append(el("td", {}, k), el("td", {}, v)); t.append(r); }
    s.append(t);
  } else if (sec.type === "text" || sec.type === "json") {
    s.append(el("pre", {}, sec.body));
  } else if (sec.type === "list") {
    const ul = el("ul");
    for (const i of sec.items) ul.append(el("li", {}, i));
    s.append(sec.items.length ? ul : el("div", { class: "sub" }, "none"));
  } else if (sec.type === "chips") {
    const c = el("div", { class: "chips" });
    for (const i of sec.items) c.append(el("span", {}, i));
    s.append(c);
  }
  return s;
}

// ---- loading ---------------------------------------------------------------------
async function loadRuns() {
  try { state.runs = (await get("/api/runs?limit=120")).runs; } catch (e) { state.runs = []; $("empty").textContent = String(e); }
  renderRuns();
}
async function loadRun() {
  const id = decodeURIComponent(location.hash.slice(1));
  state.runId = id || null; state.selected = null; $("drawer").classList.add("hidden");
  renderRuns();
  if (!id) { state.flow = null; renderFlow(); renderSummary(); return; }
  try { state.flow = await get(`/api/runs/${encodeURIComponent(id)}/flow`); }
  catch (e) { state.flow = null; $("empty").textContent = String(e); }
  renderSummary(); renderFlow(); fit(true);
}

$("search").addEventListener("input", renderRuns);
$("fit").addEventListener("click", () => fit(false));
$("reload").addEventListener("click", async () => { await loadRuns(); await loadRun(); });
window.addEventListener("hashchange", loadRun);
window.addEventListener("keydown", (e) => { if (e.key === "Escape") select(null); });
enablePanZoom();
loadRuns().then(loadRun);
