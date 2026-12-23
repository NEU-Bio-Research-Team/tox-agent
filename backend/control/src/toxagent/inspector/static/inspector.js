"use strict";
// One run, drawn. Every string from the server goes in with textContent: the data
// holds model output and user text, and none of it may become markup.
const SVGNS = "http://www.w3.org/2000/svg", XHTML = "http://www.w3.org/1999/xhtml";
const W = 252, H = 72, GX = 64, GY = 30, PAD = 44;

const ICON = {   // 24x24 strokes, ours
  message: "M4 5h16v11H9l-5 4z",
  route: "M12 3v6 M12 9l-6 6 M12 9l6 6 M6 15v4 M18 15v4",
  contract: "M7 3h8l4 4v14H7z M15 3v4h4 M9 12h6 M9 16h6",
  admission: "M10 4H5v16h5 M14 8l4 4-4 4 M18 12H9",
  turn: "M12 3v3 M6 8h12v10H6z M9.5 12.5h.01 M14.5 12.5h.01 M9 15.5h6",
  tool: "M9 8l-4 4 4 4 M15 8l4 4-4 4",
  gate: "M12 3l7 3v6c0 4-3 7-7 9-4-2-7-5-7-9V6z M9 12l2 2 4-4",
  answer: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18z M8 12l3 3 5-6",
  result: "M6 21V4 M6 5h11l-2 4 2 4H6",
  workflow: "M4 8h10 M18 8h2 M4 16h2 M10 16h10 M14 6v4 M6 14v4",
};
const STATUS_ICON = {
  ok: { d: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18z M8 12l3 3 5-6", c: "#12b76a" },
  error: { d: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18z M9 9l6 6 M15 9l-6 6", c: "#f04438" },
  warn: { d: "M12 3l10 18H2z M12 10v4 M12 17.5h.01", c: "#f79009" },
};

const $ = (id) => document.getElementById(id);
const state = { runs: [], filter: "all", flow: null, selected: null, runId: null, tab: "flow",
  dtab: null, view: { x: 0, y: 0, k: 1 }, map: true };

function h(tag, attrs, text) {
  const e = document.createElementNS(XHTML, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
function s(tag, attrs) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  return e;
}
function svgIcon(d, extra) {
  const e = s("svg", Object.assign({ viewBox: "0 0 24 24" }, extra || {}));
  e.append(s("path", { d }));
  return e;
}
function tile(kind) { const t = h("span", { class: "ico " + kind }); t.append(svgIcon(ICON[kind] || ICON.admission)); return t; }
function statusMark(status) {
  const spec = STATUS_ICON[status];
  const box = h("span", { class: "st" });
  if (spec) { const e = svgIcon(spec.d); e.setAttribute("fill", "none"); e.setAttribute("stroke", spec.c); e.setAttribute("stroke-width", "2"); e.setAttribute("stroke-linecap", "round"); e.setAttribute("stroke-linejoin", "round"); box.append(e); }
  return box;
}
async function get(url) {
  const r = await fetch(url, { headers: { accept: "application/json" } });
  if (!r.ok) { let m = r.status + ""; try { m = (await r.json()).detail || m; } catch (_) {} throw new Error(m); }
  return r.json();
}
const when = (iso) => iso ? new Date(iso).toLocaleString() : "";
const ms = (v) => v == null ? "" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : v + " ms";
const num = (v) => v == null ? "" : Number(v).toLocaleString();
function pill(status) {
  const map = { completed: ["success", "Success"], failed: ["fail", "Failed"], cancelled: ["stop", "Stopped"] };
  const [cls, label] = map[status] || ["other", status || "?"];
  return h("span", { class: "pill " + cls }, label);
}
function copyBtn(text) {
  const b = h("button", { class: "copy", type: "button" }, "copy");
  b.addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText(text));
  return b;
}

// ---- log list -------------------------------------------------------------
function renderFilters() {
  const box = $("filters");
  box.replaceChildren();
  for (const [key, label] of [["all", "All"], ["completed", "Success"], ["failed", "Failed"], ["cancelled", "Stopped"]]) {
    const b = h("button", { type: "button", class: state.filter === key ? "on" : "" }, label);
    b.addEventListener("click", () => { state.filter = key; renderFilters(); renderRuns(); });
    box.append(b);
  }
}
function renderRuns() {
  const q = $("search").value.trim().toLowerCase();
  const list = $("run-list");
  list.replaceChildren();
  for (const r of state.runs) {
    if (state.filter !== "all" && r.status !== state.filter) continue;
    if (q && !`${r.question} ${r.intent} ${r.status} ${r.run_id}`.toLowerCase().includes(q)) continue;
    const li = h("li", { class: r.run_id === state.runId ? "active" : "" });
    const top = h("div", { class: "lrow" });
    top.append(pill(r.status), h("span", { class: "when" }, when(r.created_at)));
    const meta = h("div", { class: "lmeta" });
    meta.append(h("span", {}, r.intent), h("span", {}, ms(r.duration_ms) || "—"),
      h("span", {}, num(r.tokens) + " tokens"), h("span", {}, r.model_calls + " calls"));
    li.append(top, h("div", { class: "lq" }, r.question || "(no text)"), meta);
    li.addEventListener("click", () => { location.hash = r.run_id; });
    list.append(li);
  }
  if (!list.children.length) list.append(h("li", { class: "none" }, "No runs match."));
}

// ---- run header ------------------------------------------------------------
function renderHead() {
  const box = $("run-head");
  box.replaceChildren();
  const f = state.flow;
  if (!f) return;
  const sm = f.summary;
  const title = h("div", { class: "run-title" });
  title.append(pill(sm.status), h("h1", {}, f.io.input || `${sm.intent} run`));
  const stats = h("div", { class: "stats" });
  const stat = (k, v, bad) => { const d = h("div", { class: "stat" }); d.append(h("div", { class: "k" }, k), h("div", { class: "v" + (bad ? " bad" : "") }, v)); stats.append(d); };
  stat("Run time", ms(sm.duration_ms) || "—");
  stat("Total tokens", num(sm.total_tokens) + `  (${num(sm.input_tokens)} fresh in · ${num(sm.output_tokens)} out · ${num(sm.cache_read_tokens)} cached)`);
  stat("Model calls", sm.model_calls); stat("Tool calls", sm.tool_calls);
  if (sm.tool_errors) stat("Tool errors", sm.tool_errors, true);
  stat("Cost", "$" + sm.cost_usd); stat("Model", sm.model || "—"); stat("Intent", sm.intent);
  if (sm.failure_code) stat("Failure", sm.failure_code, true);
  box.append(title, stats);
}

// ---- flow canvas -------------------------------------------------------------
const pos = (n) => ({ x: PAD + n.col * (W + GX), y: PAD + n.row * (H + GY) });
function bounds() {
  const nodes = state.flow.nodes;
  const cols = Math.max(...nodes.map((n) => n.col)) + 1, rows = Math.max(...nodes.map((n) => n.row)) + 1;
  return { w: PAD * 2 + cols * W + (cols - 1) * GX, h: PAD * 2 + rows * H + (rows - 1) * GY };
}
function renderFlow() {
  const vp = $("viewport");
  vp.replaceChildren();
  const f = state.flow;
  $("empty").style.display = f ? "none" : "grid";
  if (!f) { renderMinimap(); return; }
  const byId = new Map(f.nodes.map((n) => [n.id, n]));
  for (const e of f.edges) {
    const a = byId.get(e.from), b = byId.get(e.to), pa = pos(a), pb = pos(b);
    let d;
    if (e.kind === "flow") {
      const x1 = pa.x + W, y1 = pa.y + H / 2, x2 = pb.x - 2, y2 = pb.y + H / 2, c = Math.max(24, (x2 - x1) / 2);
      d = `M${x1},${y1} C${x1 + c},${y1} ${x2 - c},${y2} ${x2},${y2}`;
    } else {
      const x = pa.x + W / 2, y1 = pa.y + H, y2 = pb.y - 2;
      d = `M${x},${y1} L${x},${y2}`;
    }
    vp.append(s("path", { d, class: "edge " + e.kind, "marker-end": "url(#arrow)" }));
  }
  for (const n of f.nodes) {
    const p = pos(n);
    const g = s("g", { class: `node ${n.status}` + (state.selected === n.id ? " selected" : ""), transform: `translate(${p.x},${p.y})` });
    const fo = s("foreignObject", { x: 0, y: 0, width: W, height: H });
    const card = h("div", { class: "card" });
    const txt = h("div", { class: "txt" });
    const meta = h("div", { class: "m" });
    if (n.ms != null) meta.append(h("span", {}, ms(n.ms)));
    if (n.tokens) meta.append(h("span", {}, num(n.tokens) + " tokens"));
    txt.append(h("div", { class: "t" }, n.title), h("div", { class: "s" }, n.subtitle || "\u00a0"), meta);
    card.append(tile(n.kind), txt, statusMark(n.status));
    fo.append(card); g.append(fo);
    g.addEventListener("click", (ev) => { ev.stopPropagation(); select(n.id); });
    vp.append(g);
  }
  applyView();
}
function applyView() {
  const v = state.view;
  $("viewport").setAttribute("transform", `translate(${v.x},${v.y}) scale(${v.k})`);
  $("zmenu").textContent = Math.round(v.k * 100) + "%";
  renderMinimap();
}
function zoomTo(k, cx, cy) {
  const box = $("canvas").getBoundingClientRect(), v = state.view;
  cx = cx ?? box.width / 2; cy = cy ?? box.height / 2;
  k = Math.min(2.5, Math.max(0.15, k));
  v.x = cx - (cx - v.x) * (k / v.k); v.y = cy - (cy - v.y) * (k / v.k); v.k = k; applyView();
}
function fit(readable) {
  if (!state.flow || !state.flow.nodes.length) return;
  const { w, h: hh } = bounds(), box = $("canvas").getBoundingClientRect();
  let k = Math.min(1, box.width / w, box.height / hh);
  if (readable === true) { state.view = { k: Math.max(k, 0.85), x: 0, y: 0 }; applyView(); return; }
  state.view = { k, x: Math.max(0, (box.width - w * k) / 2), y: Math.max(0, (box.height - hh * k) / 2) };
  applyView();
}
function renderMinimap() {
  const mm = $("mm"), wrap = $("minimap");
  mm.replaceChildren();
  wrap.style.display = state.map && state.flow ? "block" : "none";
  if (!state.flow || !state.map) return;
  const { w, h: hh } = bounds(), box = wrap.getBoundingClientRect();
  const sc = Math.min((box.width - 8) / w, (box.height - 8) / hh);
  const ox = 4, oy = 4;
  const g = s("g", { transform: `translate(${ox},${oy}) scale(${sc})` });
  const colors = { message: "#2e90fa", route: "#7a5af8", contract: "#ba24d5", admission: "#667085", turn: "#f79009", tool: "#06aed4", gate: "#15b79e", answer: "#12b76a", result: "#344054", workflow: "#667085" };
  for (const n of state.flow.nodes) { const p = pos(n); g.append(s("rect", { x: p.x, y: p.y, width: W, height: H, rx: 10, fill: colors[n.kind] || "#667085", opacity: n.id === state.selected ? 1 : 0.55 })); }
  const c = $("canvas").getBoundingClientRect(), v = state.view;
  g.append(s("rect", { x: -v.x / v.k, y: -v.y / v.k, width: c.width / v.k, height: c.height / v.k, fill: "rgba(21,94,239,.08)", stroke: "#155eef", "stroke-width": 2 / sc }));
  mm.append(g);
  mm.onclick = (e) => {
    const r = mm.getBoundingClientRect(), x = (e.clientX - r.left - ox) / sc, y = (e.clientY - r.top - oy) / sc;
    state.view.x = c.width / 2 - x * v.k; state.view.y = c.height / 2 - y * v.k; applyView();
  };
}
function enableCanvas() {
  const sv = $("svg");
  let drag = null;
  sv.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y, moved: false }; sv.classList.add("dragging"); });
  window.addEventListener("pointermove", (e) => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; state.view.x = drag.vx + dx; state.view.y = drag.vy + dy; applyView(); });
  window.addEventListener("pointerup", () => { drag = null; sv.classList.remove("dragging"); });
  sv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const box = sv.getBoundingClientRect();
    zoomTo(state.view.k * (e.deltaY < 0 ? 1.1 : 1 / 1.1), e.clientX - box.left, e.clientY - box.top);
  }, { passive: false });
  sv.addEventListener("click", () => { select(null); $("zpop").classList.add("hidden"); });
  $("zin").addEventListener("click", () => zoomTo(state.view.k * 1.2));
  $("zout").addEventListener("click", () => zoomTo(state.view.k / 1.2));
  $("zfit").addEventListener("click", () => fit(false));
  $("zmenu").addEventListener("click", (e) => { e.stopPropagation(); $("zpop").classList.toggle("hidden"); });
  $("zpop").addEventListener("click", (e) => {
    const z = e.target.closest("button") && e.target.closest("button").dataset.z;
    if (!z) return;
    if (z === "fit") fit(false); else if (z === "map") { state.map = !state.map; $("zmap").textContent = state.map ? "Hide minimap" : "Show minimap"; renderMinimap(); }
    else zoomTo(Number(z));
    $("zpop").classList.add("hidden");
  });
  window.addEventListener("keydown", (e) => {
    if (e.target && e.target.tagName === "INPUT") return;
    if (e.key === "Escape") select(null);
    else if ((e.ctrlKey || e.metaKey) && e.key === "1") { e.preventDefault(); fit(false); }
    else if ((e.ctrlKey || e.metaKey) && (e.key === "=" || e.key === "+")) { e.preventDefault(); zoomTo(state.view.k * 1.2); }
    else if ((e.ctrlKey || e.metaKey) && e.key === "-") { e.preventDefault(); zoomTo(state.view.k / 1.2); }
    else if (e.shiftKey && (e.key === "!" || e.key === "1")) zoomTo(1);
    else if (e.shiftKey && (e.key === "%" || e.key === "5")) zoomTo(0.5);
  });
}

// ---- tabs ---------------------------------------------------------------------
function setTab(tab) {
  state.tab = tab;
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === tab);
  for (const p of document.querySelectorAll(".pane")) p.classList.toggle("on", p.id === "pane-" + tab);
  if (tab === "flow") { renderFlow(); }
}
function box(title, body, copy) {
  const b = h("div", { class: "box" }), hd = h("h3", {}, title);
  if (copy) hd.append(copyBtn(copy));
  b.append(hd); const inner = h("div", { class: "body" }); inner.append(body); b.append(inner); return b;
}
function renderResult() {
  const p = $("pane-result"); p.replaceChildren();
  const f = state.flow; if (!f) { p.append(h("div", { class: "none" }, "Choose a run.")); return; }
  const out = f.io.output;
  if (out.kind === "error") p.append(h("div", { class: "banner error" }, "The run ended with an error: " + out.text));
  if (out.kind === "fallback") p.append(h("div", { class: "banner fallback" }, "The model's answer did not pass validation. This is the server's deterministic fallback, with no model text."));
  p.append(box("Output", out.text ? h("pre", {}, out.text) : h("div", { class: "none" }, "No answer was produced."), out.text));
  p.append(box("Input", h("pre", {}, f.io.input || "(no text)"), f.io.input));
}
function renderDetail() {
  const p = $("pane-detail"); p.replaceChildren();
  const f = state.flow; if (!f) { p.append(h("div", { class: "none" }, "Choose a run.")); return; }
  p.append(box("Input", h("pre", {}, f.io.input || "(no text)"), f.io.input));
  p.append(box("Output", f.io.output.text ? h("pre", {}, f.io.output.text) : h("div", { class: "none" }, f.io.output.kind === "error" ? f.io.output.text : "none"), f.io.output.text));
  const t = h("table", { class: "kv" });
  for (const [k, v] of f.meta) { if (v === "") continue; const r = h("tr"); r.append(h("td", {}, k), h("td", {}, v)); t.append(r); }
  p.append(box("Metadata", t));
}
function renderTracing() {
  const p = $("pane-tracing"); p.replaceChildren();
  const f = state.flow; if (!f) { p.append(h("div", { class: "none" }, "Choose a run.")); return; }
  const times = f.nodes.filter((n) => n.at).map((n) => ({ s: Date.parse(n.at), e: Date.parse(n.at) + (n.ms || 0) }));
  const t0 = Math.min(...times.map((t) => t.s)), t1 = Math.max(...times.map((t) => t.e), t0 + 1), total = Math.max(1, t1 - t0);
  const wrap = h("div", { class: "box trace" });
  const head = h("div", { class: "trow head" });
  head.append(h("span", {}, "Step"), h("span", {}, "Timeline"), h("span", { class: "num" }, "Run time"), h("span", { class: "num" }, "Tokens"), h("span"));
  wrap.append(head);
  for (const n of f.nodes) {
    const row = h("div", { class: "trow" + (n.row > 0 ? " child" : "") + (state.selected === n.id ? " sel" : "") });
    const nm = h("div", { class: "nm" }); nm.append(tile(n.kind), h("span", {}, n.title));
    const wf = h("div", { class: "wf" });
    if (n.at && n.ms != null) {
      const left = ((Date.parse(n.at) - t0) / total) * 100, width = Math.max(0.4, (n.ms / total) * 100);
      const bar = h("i", { class: n.status === "error" ? "error" : n.kind }); bar.style.left = left + "%"; bar.style.width = width + "%"; wf.append(bar);
    }
    row.append(nm, wf, h("span", { class: "num" }, ms(n.ms)), h("span", { class: "num" }, n.tokens ? num(n.tokens) : ""), statusMark(n.status));
    row.addEventListener("click", () => select(n.id));
    wrap.append(row);
  }
  p.append(wrap);
}

// ---- node panel ------------------------------------------------------------------
function select(id) {
  state.selected = id;
  if (state.tab === "flow") renderFlow(); else if (state.tab === "tracing") renderTracing();
  const drawer = $("drawer"), node = state.flow && state.flow.nodes.find((n) => n.id === id);
  if (!node) { drawer.classList.add("hidden"); return; }
  const by = { input: [], output: [], meta: [] };
  for (const sec of node.sections) by[sec.tab || "meta"].push(sec);
  if (!state.dtab || !by[state.dtab] || state.dtabNode !== id) state.dtab = by.output.length ? "output" : by.input.length ? "input" : "meta";
  state.dtabNode = id;
  drawer.classList.remove("hidden"); drawer.replaceChildren();
  const head = h("div", { class: "dhead" });
  const close = h("button", { class: "close", type: "button", title: "Close" }, "×");
  close.addEventListener("click", () => select(null));
  const tt = h("div", { class: "dtitle" }); tt.append(tile(node.kind), h("h2", {}, node.title), statusMark(node.status), close);
  head.append(tt, h("div", { class: "dsub" }, node.subtitle || ""));
  const strip = h("div", { class: "mstrip" });
  const cell = (k, v) => { const d = h("div"); d.append(h("div", { class: "k" }, k), h("div", { class: "v" }, v || "—")); strip.append(d); };
  cell("Status", { ok: "Success", error: "Failed", warn: "Partial", neutral: "—" }[node.status] || node.status);
  cell("Run time", ms(node.ms)); cell(node.tokens ? "Tokens" : "Started", node.tokens ? num(node.tokens) : (node.at ? new Date(node.at).toLocaleTimeString() : ""));
  head.append(strip);
  const tabs = h("div", { class: "dtabs" });
  for (const key of ["input", "output", "meta"]) {
    const b = h("button", { type: "button", class: state.dtab === key ? "on" : "" }, key === "meta" ? "Metadata" : key);
    if (by[key].length) b.append(h("span", { class: "n" }, String(by[key].length)));
    b.addEventListener("click", () => { state.dtab = key; select(id); });
    tabs.append(b);
  }
  const body = h("div", { class: "dbody" });
  if (!by[state.dtab].length) body.append(h("div", { class: "none" }, "Nothing recorded for this tab."));
  for (const sec of by[state.dtab]) body.append(renderSection(sec));
  drawer.append(head, tabs, body);
}
function renderSection(sec) {
  const e = h("section"), hd = h("h3", {}, sec.title);
  if (sec.type === "text" || sec.type === "json") hd.append(copyBtn(sec.body));
  e.append(hd);
  if (sec.type === "kv") {
    const t = h("table", { class: "kv" });
    for (const [k, v] of sec.items) { const r = h("tr"); r.append(h("td", {}, k), h("td", {}, v)); t.append(r); }
    e.append(t);
  } else if (sec.type === "text" || sec.type === "json") e.append(h("pre", {}, sec.body));
  else if (sec.type === "list") {
    if (!sec.items.length) e.append(h("div", { class: "none" }, "none"));
    else { const ul = h("ul"); for (const i of sec.items) ul.append(h("li", {}, i)); e.append(ul); }
  } else if (sec.type === "chips") { const c = h("div", { class: "chips" }); for (const i of sec.items) c.append(h("span", {}, i)); e.append(c); }
  return e;
}

// ---- loading ---------------------------------------------------------------------
async function loadRuns() {
  try { state.runs = (await get("/api/runs?limit=150")).runs; } catch (e) { state.runs = []; $("empty").textContent = String(e.message); }
  renderRuns();
}
async function loadRun() {
  const id = decodeURIComponent(location.hash.slice(1));
  state.runId = id || null; state.selected = null; $("drawer").classList.add("hidden");
  renderRuns();
  if (!id) state.flow = null;
  else { try { state.flow = await get(`/api/runs/${encodeURIComponent(id)}/flow`); } catch (e) { state.flow = null; $("empty").textContent = e.message; } }
  renderHead(); renderResult(); renderDetail(); renderTracing(); setTab(state.tab); renderFlow(); fit(true);
}

$("search").addEventListener("input", renderRuns);
$("reload").addEventListener("click", async () => { await loadRuns(); await loadRun(); });
$("tabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTab(b.dataset.tab); });
window.addEventListener("hashchange", loadRun);
window.addEventListener("resize", renderMinimap);
enableCanvas(); renderFilters();
loadRuns().then(loadRun);
