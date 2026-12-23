"use strict";
// One run, drawn. Every string from the server goes in with textContent: the data
// holds model output and user text, and none of it may become markup.
const SVGNS = "http://www.w3.org/2000/svg", XHTML = "http://www.w3.org/1999/xhtml";
const W = 244, H = 72, GX = 56, GY = 28, PAD = 40, DRAWER = 456;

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
  ok: { d: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18z M8 12l3 3 5-6", c: "#12b76a", label: "success" },
  error: { d: "M12 3a9 9 0 1 0 0 18a9 9 0 0 0 0-18z M9 9l6 6 M15 9l-6 6", c: "#f04438", label: "failed" },
  warn: { d: "M12 3l10 18H2z M12 10v4 M12 17.5h.01", c: "#f79009", label: "partial" },
};
const KIND_COLOR = { message: "#2e90fa", route: "#7a5af8", contract: "#ba24d5", admission: "#667085", turn: "#f79009", tool: "#06aed4", gate: "#15b79e", answer: "#12b76a", result: "#344054", workflow: "#667085" };

const $ = (id) => document.getElementById(id);
const state = { runs: [], filter: "all", flow: null, selected: null, runId: null, tab: "flow", dtab: null,
  view: { x: 0, y: 0, k: 1 }, map: true, collapse: false, live: null, token: 0 };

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
function svgIcon(d) { const e = s("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }); e.append(s("path", { d })); return e; }
function tile(kind) { const t = h("span", { class: "ico " + kind }); t.append(svgIcon(ICON[kind] || ICON.admission)); return t; }
function statusMark(status) {
  const box = h("span", { class: "st" }), spec = STATUS_ICON[status];
  if (spec) {
    const e = svgIcon(spec.d);
    for (const [k, v] of [["fill", "none"], ["stroke", spec.c], ["stroke-width", "2"], ["stroke-linecap", "round"], ["stroke-linejoin", "round"]]) e.setAttribute(k, v);
    box.title = spec.label; box.append(e);
  }
  return box;
}
async function get(url) {
  const r = await fetch(url, { headers: { accept: "application/json" } });
  if (!r.ok) { let m = "HTTP " + r.status; try { m = (await r.json()).detail || m; } catch (_) {} throw new Error(m); }
  return r.json();
}
const ms = (v) => v == null ? "" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : v + " ms";
const num = (v) => v == null ? "" : Number(v).toLocaleString();
function when(iso) {
  if (!iso) return "";
  const d = new Date(iso), diff = Date.now() - d.getTime();
  if (diff < 60e3) return "just now";
  if (diff < 3600e3) return Math.floor(diff / 60e3) + " min ago";
  if (diff < 86400e3) return Math.floor(diff / 3600e3) + " h ago";
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + ", " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}
const full = (iso) => iso ? new Date(iso).toLocaleString() : "";
function pill(status) {
  const map = { completed: ["success", "Success"], failed: ["fail", "Failed"], cancelled: ["stop", "Stopped"] };
  const [cls, label] = map[status] || ["other", status || "?"];
  return h("span", { class: "pill " + cls }, label);
}
function copyBtn(text, label) {
  const b = h("button", { class: "copy", type: "button" }, label || "copy");
  b.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); b.textContent = "copied"; b.classList.add("done"); setTimeout(() => { b.textContent = label || "copy"; b.classList.remove("done"); }, 1200); } catch (_) { b.textContent = "copy failed"; }
  });
  return b;
}

// ---- a small, safe renderer for the answer text (markdown subset, built from DOM nodes) ----
function inline(text, into) {
  for (const part of text.split(/(\*\*[^*]+\*\*|`[^`]+`)/)) {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) into.append(h("strong", {}, part.slice(2, -2)));
    else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) into.append(h("code", {}, part.slice(1, -1)));
    else if (part) into.append(document.createTextNode(part));
  }
}
function markdown(text) {
  const root = h("div", { class: "md" });
  let list = null, para = null, fence = null;
  const flush = () => { list = null; para = null; };
  for (const line of String(text).split("\n")) {
    if (line.trim().startsWith("```")) {
      if (fence) { root.append(fence); fence = null; } else { flush(); fence = h("pre"); fence.textContent = ""; }
      continue;
    }
    if (fence) { fence.textContent += (fence.textContent ? "\n" : "") + line; continue; }
    let m;
    if ((m = line.match(/^#{1,4}\s+(.*)$/))) { flush(); const e = h("h4"); inline(m[1], e); root.append(e); }
    else if ((m = line.match(/^\s*[-*]\s+(.*)$/))) { if (!list || list.tagName.toLowerCase() !== "ul") { list = h("ul"); root.append(list); } para = null; const li = h("li"); inline(m[1], li); list.append(li); }
    else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) { if (!list || list.tagName.toLowerCase() !== "ol") { list = h("ol"); root.append(list); } para = null; const li = h("li"); inline(m[1], li); list.append(li); }
    else if (!line.trim()) flush();
    else { list = null; if (!para) { para = h("p"); root.append(para); } else para.append(document.createTextNode(" ")); inline(line.trim(), para); }
  }
  if (fence) root.append(fence);
  return root;
}

// ---- deep links: #run[/node][?tab=] ----------------------------------------------------
function parseHash() {
  const raw = decodeURIComponent(location.hash.slice(1));
  const [path, query] = raw.split("?");
  const [run, node] = path.split("/");
  const tab = new URLSearchParams(query || "").get("tab");
  return { run: run || null, node: node || null, tab: ["flow", "result", "detail", "tracing"].includes(tab) ? tab : "flow" };
}
function writeHash() {
  if (!state.runId) return;
  let v = "#" + state.runId + (state.selected ? "/" + state.selected : "") + (state.tab !== "flow" ? "?tab=" + state.tab : "");
  if (location.hash !== v) history.replaceState(null, "", v);
}

// ---- run list -------------------------------------------------------------------------------
function renderFilters() {
  const box = $("filters");
  box.replaceChildren();
  for (const [key, label] of [["all", "All"], ["completed", "Success"], ["failed", "Failed"], ["cancelled", "Stopped"]]) {
    const b = h("button", { type: "button", class: state.filter === key ? "on" : "", "aria-pressed": String(state.filter === key) }, label);
    b.addEventListener("click", () => { state.filter = key; renderFilters(); renderRuns(); });
    box.append(b);
  }
}
function renderRuns() {
  const q = $("search").value.trim().toLowerCase(), list = $("run-list");
  list.replaceChildren();
  let shown = 0;
  for (const r of state.runs) {
    if (state.filter !== "all" && r.status !== state.filter) continue;
    if (q && !`${r.question} ${r.intent} ${r.status} ${r.run_id}`.toLowerCase().includes(q)) continue;
    shown++;
    const li = h("li", { class: r.run_id === state.runId ? "active" : "", tabindex: "0", role: "button", title: r.question || r.run_id });
    const top = h("div", { class: "lrow" });
    const w = h("span", { class: "when", title: full(r.created_at) }, when(r.created_at));
    top.append(pill(r.status), w);
    const meta = h("div", { class: "lmeta" });
    meta.append(h("span", {}, r.intent), h("span", {}, ms(r.duration_ms) || "—"), h("span", {}, num(r.tokens) + " tokens"), h("span", {}, r.model_calls + " calls"));
    li.append(top, h("div", { class: "lq" }, r.question || (r.intent + " run")), meta);
    const open = () => { location.hash = r.run_id; };
    li.addEventListener("click", open);
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
    list.append(li);
  }
  if (!shown) list.append(h("li", { class: "none" }, state.runs.length ? "No run matches the filter." : "No runs recorded in this database yet."));
  $("count").textContent = `${shown} of ${state.runs.length} runs`;
}

// ---- run header -----------------------------------------------------------------------------
function renderHead() {
  const box = $("run-head");
  box.replaceChildren();
  const f = state.flow;
  if (!f) return;
  const sm = f.summary, title = h("div", { class: "run-title" });
  const actions = h("div", { class: "run-actions" });
  actions.append(copyBtn(location.href.split("#")[0] + "#" + sm.run_id, "Copy link"));
  const raw = h("a", { href: `/api/runs/${encodeURIComponent(sm.run_id)}/flow`, target: "_blank", rel: "noopener" }, "JSON");
  actions.append(raw);
  const h1 = h("h1", { title: f.io.input || "" }, f.io.input || `${sm.intent} run`);
  title.append(pill(sm.status), h1, actions);
  const stats = h("div", { class: "stats" });
  const stat = (k, v, bad, tip) => { const d = h("div", { class: "stat", title: tip || "" }); d.append(h("div", { class: "k" }, k), h("div", { class: "v" + (bad ? " bad" : "") }, v)); stats.append(d); };
  stat("Run time", ms(sm.duration_ms) || "—");
  stat("Tokens", num(sm.total_tokens), false, `${num(sm.input_tokens)} fresh input · ${num(sm.output_tokens)} output · ${num(sm.cache_read_tokens)} read from cache`);
  stat("Model calls", sm.model_calls); stat("Tool calls", sm.tool_calls);
  if (sm.tool_errors) stat("Tool errors", sm.tool_errors, true);
  stat("Cost", "$" + sm.cost_usd); stat("Model", sm.model || "—"); stat("Intent", sm.intent);
  if (sm.failure_code) stat("Failure", sm.failure_code, true);
  box.append(title, stats);
}

// ---- flow canvas ------------------------------------------------------------------------------
const pos = (n) => ({ x: PAD + n.col * (W + GX), y: PAD + n.row * (H + GY) });
function visible() { const f = state.flow; return f ? (state.collapse ? f.nodes.filter((n) => n.row === 0) : f.nodes) : []; }
function bounds() {
  const nodes = visible();
  const cols = Math.max(...nodes.map((n) => n.col)) + 1, rows = Math.max(...nodes.map((n) => n.row)) + 1;
  return { w: PAD * 2 + cols * W + (cols - 1) * GX, h: PAD * 2 + rows * H + (rows - 1) * GY };
}
function setEmpty(content) { const e = $("empty"); e.replaceChildren(); if (content === null) { e.style.display = "none"; return; } e.style.display = "grid"; e.append(content); }
function renderFlow() {
  const vp = $("viewport");
  vp.replaceChildren();
  const f = state.flow;
  if (!f) { renderMinimap(); return; }
  setEmpty(null);
  const nodes = visible(), ids = new Set(nodes.map((n) => n.id)), byId = new Map(f.nodes.map((n) => [n.id, n]));
  for (const e of f.edges) {
    if (!ids.has(e.from) || !ids.has(e.to)) continue;
    const pa = pos(byId.get(e.from)), pb = pos(byId.get(e.to));
    let d;
    if (e.kind === "flow") {
      const x1 = pa.x + W, y1 = pa.y + H / 2, x2 = pb.x - 2, y2 = pb.y + H / 2, c = Math.max(20, (x2 - x1) / 2);
      d = `M${x1},${y1} C${x1 + c},${y1} ${x2 - c},${y2} ${x2},${y2}`;
    } else { const x = pa.x + W / 2; d = `M${x},${pa.y + H} L${x},${pb.y - 2}`; }
    vp.append(s("path", { d, class: "edge " + e.kind, "marker-end": "url(#arrow)" }));
  }
  const hidden = new Map();
  if (state.collapse) for (const n of f.nodes) if (n.row > 0) hidden.set(n.col, (hidden.get(n.col) || 0) + 1);
  for (const n of nodes) {
    const p = pos(n);
    const g = s("g", { class: `node ${n.status}` + (state.selected === n.id ? " selected" : ""), transform: `translate(${p.x},${p.y})`,
      tabindex: "0", role: "button", "data-id": n.id, "aria-label": `${n.title}, ${n.subtitle || ""}, ${(STATUS_ICON[n.status] || {}).label || "no status"}` });
    const tip = s("title"); tip.textContent = `${n.title}${n.subtitle ? "\n" + n.subtitle : ""}`; g.append(tip);
    const fo = s("foreignObject", { x: 0, y: 0, width: W, height: H });
    const card = h("div", { class: "card" }), txt = h("div", { class: "txt" }), meta = h("div", { class: "m" });
    if (n.ms != null) meta.append(h("span", {}, ms(n.ms)));
    if (n.tokens) meta.append(h("span", {}, num(n.tokens) + " tokens"));
    if (n.row === 0 && hidden.get(n.col)) meta.append(h("span", {}, hidden.get(n.col) + " tool calls hidden"));
    txt.append(h("div", { class: "t" }, n.title), h("div", { class: "s" }, n.subtitle || "\u00a0"), meta);
    card.append(tile(n.kind), txt, statusMark(n.status));
    fo.append(card); g.append(fo);
    g.addEventListener("click", (ev) => { ev.stopPropagation(); if (!state.dragged) select(n.id, true); });
    g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(n.id, true); } });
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
function animateTo(target, dur) {
  const from = { ...state.view }, t0 = performance.now();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { state.view = { ...target }; applyView(); return; }
  const step = (t) => {
    const p = Math.min(1, (t - t0) / (dur || 220)), e = 1 - Math.pow(1 - p, 3);
    state.view = { x: from.x + (target.x - from.x) * e, y: from.y + (target.y - from.y) * e, k: from.k + (target.k - from.k) * e };
    applyView(); if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function zoomTo(k, cx, cy) {
  const box = $("canvas").getBoundingClientRect(), v = state.view;
  cx = cx ?? box.width / 2; cy = cy ?? box.height / 2;
  k = Math.min(2.5, Math.max(0.15, k));
  v.x = cx - (cx - v.x) * (k / v.k); v.y = cy - (cy - v.y) * (k / v.k); v.k = k; applyView();
}
function fit(readable) {
  if (!state.flow || !visible().length) return;
  const { w, h: hh } = bounds(), box = $("canvas").getBoundingClientRect();
  const k = Math.min(1, box.width / w, box.height / hh);
  if (readable === true) { state.view = { k: Math.max(k, 0.8), x: 0, y: 0 }; applyView(); return; }
  state.view = { k, x: Math.max(0, (box.width - w * k) / 2), y: Math.max(0, (box.height - hh * k) / 2) }; applyView();
}
function centerOn(id) {
  const n = state.flow && state.flow.nodes.find((x) => x.id === id);
  if (!n || state.tab !== "flow") return;
  const box = $("canvas").getBoundingClientRect(), open = !$("drawer").classList.contains("hidden");
  const usable = box.width - (open ? Math.min(DRAWER, box.width - 16) : 0), k = Math.max(state.view.k, 0.7), p = pos(n);
  animateTo({ k, x: usable / 2 - (p.x + W / 2) * k, y: box.height / 2 - (p.y + H / 2) * k });
}
function renderMinimap() {
  const mm = $("mm"), wrap = $("minimap");
  mm.replaceChildren();
  const show = state.map && state.flow && state.tab === "flow";
  wrap.style.display = show ? "block" : "none";
  if (!show) return;
  const { w, h: hh } = bounds(), box = wrap.getBoundingClientRect();
  const sc = Math.min((box.width - 8) / w, (box.height - 8) / hh);
  const g = s("g", { transform: `translate(4,4) scale(${sc})` });
  for (const n of visible()) { const p = pos(n); g.append(s("rect", { x: p.x, y: p.y, width: W, height: H, rx: 10, fill: KIND_COLOR[n.kind] || "#667085", opacity: n.id === state.selected ? 1 : 0.5 })); }
  const c = $("canvas").getBoundingClientRect(), v = state.view;
  g.append(s("rect", { x: -v.x / v.k, y: -v.y / v.k, width: c.width / v.k, height: c.height / v.k, fill: "rgba(21,94,239,.08)", stroke: "#155eef", "stroke-width": 2 / sc }));
  mm.append(g);
  mm.onclick = (e) => { const r = mm.getBoundingClientRect(), x = (e.clientX - r.left - 4) / sc, y = (e.clientY - r.top - 4) / sc; animateTo({ k: v.k, x: c.width / 2 - x * v.k, y: c.height / 2 - y * v.k }, 160); };
}
function enableCanvas() {
  const sv = $("svg");
  let drag = null;
  const end = () => {
    if (!drag) return;
    if (drag.moved) { state.dragged = true; setTimeout(() => { state.dragged = false; }, 0); }   // the click that ends a drag is not a click
    drag = null; sv.classList.remove("dragging"); document.body.classList.remove("panning");
  };
  sv.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY, vx: state.view.x, vy: state.view.y, moved: false };
    document.body.classList.add("panning");          // no text gets painted over while the mouse moves
    const sel = getSelection && getSelection(); if (sel) sel.removeAllRanges();
  });
  window.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.moved && Math.abs(dx) + Math.abs(dy) < 5) return;
    if (!drag.moved) { drag.moved = true; sv.classList.add("dragging"); }
    e.preventDefault();
    state.view.x = drag.vx + dx; state.view.y = drag.vy + dy; applyView();
  });
  window.addEventListener("pointerup", end); window.addEventListener("pointercancel", end);
  window.addEventListener("blur", end);
  sv.addEventListener("dragstart", (e) => e.preventDefault());
  sv.addEventListener("selectstart", (e) => e.preventDefault());
  // scrolling pans, as on a document; Ctrl (or pinch) zooms
  sv.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (e.ctrlKey || e.metaKey) { const box = sv.getBoundingClientRect(); zoomTo(state.view.k * (e.deltaY < 0 ? 1.1 : 1 / 1.1), e.clientX - box.left, e.clientY - box.top); }
    else { state.view.x -= e.shiftKey ? e.deltaY : e.deltaX; state.view.y -= e.shiftKey ? 0 : e.deltaY; applyView(); }
  }, { passive: false });
  sv.addEventListener("click", () => { if (state.dragged) return; select(null); $("zpop").classList.add("hidden"); });
  $("zin").addEventListener("click", () => zoomTo(state.view.k * 1.2));
  $("zout").addEventListener("click", () => zoomTo(state.view.k / 1.2));
  $("zfit").addEventListener("click", () => fit(false));
  $("zmenu").addEventListener("click", (e) => { e.stopPropagation(); $("zpop").classList.toggle("hidden"); });
  $("zpop").addEventListener("click", (e) => {
    const b = e.target.closest("button"), z = b && b.dataset.z;
    if (!z) return;
    if (z === "fit") fit(false); else if (z === "map") { state.map = !state.map; $("zmap").textContent = state.map ? "Hide minimap" : "Show minimap"; renderMinimap(); } else zoomTo(Number(z));
    $("zpop").classList.add("hidden");
  });
  $("collapse").addEventListener("click", () => {
    state.collapse = !state.collapse; $("collapse").textContent = state.collapse ? "Show tool calls" : "Hide tool calls";
    if (state.collapse && state.selected) { const n = state.flow.nodes.find((x) => x.id === state.selected); if (n && n.row > 0) state.selected = null; }
    renderFlow(); fit(true);
  });
}

// ---- tabs --------------------------------------------------------------------------------------
function setTab(tab, keep) {
  state.tab = tab;
  for (const b of document.querySelectorAll("#tabs button")) { b.classList.toggle("on", b.dataset.tab === tab); b.setAttribute("aria-selected", String(b.dataset.tab === tab)); }
  for (const p of document.querySelectorAll(".pane")) p.classList.toggle("on", p.id === "pane-" + tab);
  if (tab === "flow") { renderFlow(); if (state.selected && !keep) centerOn(state.selected); } else renderMinimap();
  writeHash();
}
function box(title, body, copy) {
  const b = h("div", { class: "box" }), hd = h("h3", {}, title);
  if (copy) hd.append(copyBtn(copy));
  b.append(hd); const inner = h("div", { class: "body" }); inner.append(body); b.append(inner); return b;
}
function paneEmpty(p) { p.replaceChildren(h("div", { class: "none" }, state.runId ? "Loading…" : "Choose a run on the left.")); }
function renderResult() {
  const p = $("pane-result"); p.replaceChildren();
  const f = state.flow; if (!f) return paneEmpty(p);
  const out = f.io.output;
  if (out.kind === "error") p.append(h("div", { class: "banner error" }, "The run ended with an error: " + out.text));
  if (out.kind === "fallback") p.append(h("div", { class: "banner fallback" }, "The model's answer did not pass validation. This is the server's deterministic fallback, with no model text."));
  p.append(box("Output", out.text ? markdown(out.text) : h("div", { class: "none" }, "No answer was produced."), out.text));
  p.append(box("Input", h("div", { class: "md" }, f.io.input || "(no text)"), f.io.input));
}
function renderDetail() {
  const p = $("pane-detail"); p.replaceChildren();
  const f = state.flow; if (!f) return paneEmpty(p);
  p.append(box("Input", h("div", { class: "md" }, f.io.input || "(no text)"), f.io.input));
  p.append(box("Output", f.io.output.text ? markdown(f.io.output.text) : h("div", { class: "none" }, f.io.output.kind === "error" ? f.io.output.text : "none"), f.io.output.text));
  const t = h("table", { class: "kv" });
  for (const [k, v] of f.meta) { if (v === "") continue; const r = h("tr"); r.append(h("td", {}, k), h("td", {}, v)); t.append(r); }
  p.append(box("Metadata", t));
}
function renderTracing() {
  const p = $("pane-tracing"); p.replaceChildren();
  const f = state.flow; if (!f) return paneEmpty(p);
  const times = f.nodes.filter((n) => n.at).map((n) => ({ s: Date.parse(n.at), e: Date.parse(n.at) + (n.ms || 0) }));
  const t0 = Math.min(...times.map((t) => t.s)), t1 = Math.max(...times.map((t) => t.e), t0 + 1), total = Math.max(1, t1 - t0);
  p.append(h("p", { class: "tracing-note" }, `Timeline: ${ms(total)} from the first stage to the last. Click a row for its input, output and metadata.`));
  const wrap = h("div", { class: "box trace" }), head = h("div", { class: "trow head" });
  head.append(h("span", {}, "Step"), h("span", {}, "Timeline"), h("span", { class: "num" }, "Run time"), h("span", { class: "num" }, "Tokens"), h("span"));
  wrap.append(head);
  for (const n of f.nodes) {
    const row = h("div", { class: "trow" + (n.row > 0 ? " child" : "") + (state.selected === n.id ? " sel" : ""), tabindex: "0", role: "button", title: n.subtitle || n.title });
    const nm = h("div", { class: "nm" }); nm.append(tile(n.kind), h("span", {}, n.title));
    const wf = h("div", { class: "wf" });
    if (n.at && n.ms != null) {
      const bar = h("i", { class: n.status === "error" ? "error" : n.kind });
      bar.style.left = ((Date.parse(n.at) - t0) / total) * 100 + "%"; bar.style.width = Math.max(0.4, (n.ms / total) * 100) + "%"; wf.append(bar);
    }
    row.append(nm, wf, h("span", { class: "num" }, ms(n.ms)), h("span", { class: "num" }, n.tokens ? num(n.tokens) : ""), statusMark(n.status));
    row.addEventListener("click", () => select(n.id, true));
    row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(n.id, true); } });
    wrap.append(row);
  }
  p.append(wrap);
}

// ---- node panel --------------------------------------------------------------------------------
function order() { return state.flow ? state.flow.nodes.filter((n) => !state.collapse || n.row === 0) : []; }
function select(id, center) {
  state.selected = id;
  if (state.tab === "flow") renderFlow(); else if (state.tab === "tracing") renderTracing();
  const drawer = $("drawer"), nodes = order(), idx = nodes.findIndex((n) => n.id === id), node = nodes[idx];
  writeHash();
  if (!node) { drawer.classList.add("hidden"); renderMinimap(); return; }
  const by = { input: [], output: [], meta: [] };
  for (const sec of node.sections) by[sec.tab || "meta"].push(sec);
  if (state.dtabNode !== id || !by[state.dtab]) state.dtab = by.output.length ? "output" : by.input.length ? "input" : "meta";
  state.dtabNode = id;
  drawer.classList.remove("hidden"); drawer.replaceChildren();
  const head = h("div", { class: "dhead" }), tt = h("div", { class: "dtitle" });
  const prev = h("button", { type: "button", title: "Previous step (←)", "aria-label": "Previous step" }, "‹"), next = h("button", { type: "button", title: "Next step (→)", "aria-label": "Next step" }, "›");
  prev.disabled = idx <= 0; next.disabled = idx >= nodes.length - 1;
  prev.addEventListener("click", () => select(nodes[idx - 1].id, true)); next.addEventListener("click", () => select(nodes[idx + 1].id, true));
  const stepper = h("div", { class: "step" }); stepper.append(prev, h("span", {}, `${idx + 1}/${nodes.length}`), next);
  const close = h("button", { class: "close", type: "button", title: "Close (Esc)", "aria-label": "Close" }, "×");
  close.addEventListener("click", () => select(null));
  tt.append(tile(node.kind), h("h2", { title: node.title }, node.title), stepper, statusMark(node.status), close);
  head.append(tt, h("div", { class: "dsub" }, node.subtitle || ""));
  const strip = h("div", { class: "mstrip" });
  const cell = (k, v) => { const d = h("div"); d.append(h("div", { class: "k" }, k), h("div", { class: "v" }, v || "—")); strip.append(d); };
  cell("Status", { ok: "Success", error: "Failed", warn: "Partial", neutral: "—" }[node.status] || node.status);
  cell("Run time", ms(node.ms)); cell(node.tokens ? "Tokens" : "Started", node.tokens ? num(node.tokens) : (node.at ? new Date(node.at).toLocaleTimeString() : ""));
  head.append(strip);
  const tabs = h("div", { class: "dtabs", role: "tablist" });
  for (const key of ["input", "output", "meta"]) {
    const b = h("button", { type: "button", role: "tab", class: state.dtab === key ? "on" : "" }, key === "meta" ? "Metadata" : key);
    if (by[key].length) b.append(h("span", { class: "n" }, String(by[key].length)));
    b.addEventListener("click", () => { state.dtab = key; select(id); });
    tabs.append(b);
  }
  const body = h("div", { class: "dbody" });
  if (!by[state.dtab].length) body.append(h("div", { class: "none" }, "Nothing recorded for this tab."));
  for (const sec of by[state.dtab]) body.append(renderSection(sec));
  drawer.append(head, tabs, body);
  renderMinimap();
  if (center) centerOn(id);
}
function renderSection(sec) {
  const e = h("section"), hd = h("h3", {}, sec.title);
  if (sec.type === "text" || sec.type === "json") hd.append(copyBtn(sec.body));
  e.append(hd);
  if (sec.type === "kv") {
    const t = h("table", { class: "kv" });
    for (const [k, v] of sec.items) { const r = h("tr"); r.append(h("td", {}, k), h("td", {}, v)); t.append(r); }
    e.append(t);
  } else if (sec.type === "text" || sec.type === "json") {
    const long = sec.body.split("\n").length > 9 || sec.body.length > 700;
    const pre = h("pre", { class: long ? "clamp" : "" }, sec.body);
    e.append(pre);
    if (long) { const more = h("button", { class: "more", type: "button" }, "Show all"); more.addEventListener("click", () => { const c = pre.classList.toggle("clamp"); more.textContent = c ? "Show all" : "Show less"; }); e.append(more); }
  } else if (sec.type === "list") {
    if (!sec.items.length) e.append(h("div", { class: "none" }, "none"));
    else { const ul = h("ul"); for (const i of sec.items) ul.append(h("li", {}, i)); e.append(ul); }
  } else if (sec.type === "chips") { const c = h("div", { class: "chips" }); for (const i of sec.items) c.append(h("span", {}, i)); e.append(c); }
  return e;
}

// ---- loading -------------------------------------------------------------------------------------
function showError(message, retry) {
  const wrap = h("div"); wrap.append(h("div", { class: "err" }, message));
  const b = h("button", { type: "button" }, "Retry"); b.addEventListener("click", retry); wrap.append(b); setEmpty(wrap);
}
async function loadRuns(quiet) {
  try { state.runs = (await get("/api/runs?limit=150")).runs; }
  catch (e) { state.runs = []; if (!quiet) showError("Could not load the run list: " + e.message, () => loadRuns()); }
  renderRuns();
}
async function loadRun(opts) {
  opts = opts || {};
  const link = parseHash(), token = ++state.token;
  if (!link.run && state.runs.length) {           // first visit: open the newest run, not an empty page
    const pick = state.runs.find((r) => r.intent === "decision_support") || state.runs[0];
    history.replaceState(null, "", "#" + pick.run_id); return loadRun(opts);
  }
  state.runId = link.run;
  if (!opts.silent) { state.selected = null; $("drawer").classList.add("hidden"); }
  renderRuns();
  if (!link.run) {
    state.flow = null; renderHead(); renderResult(); renderDetail(); renderTracing(); renderFlow();
    const m = h("div"); m.append(document.createTextNode(state.runs.length ? "Choose a run on the left." : "No runs recorded in this database yet.")); setEmpty(m); return;
  }
  if (!opts.silent) { const m = h("div"); m.append(h("span", { class: "spin" }), document.createTextNode("Loading run…")); setEmpty(m); }
  let flow;
  try { flow = await get(`/api/runs/${encodeURIComponent(link.run)}/flow`); }
  catch (e) { if (token === state.token) { state.flow = null; renderHead(); showError("Could not load this run: " + e.message, () => loadRun()); } return; }
  if (token !== state.token) return;              // a newer navigation won
  state.flow = flow; state.tab = link.tab;
  renderHead(); renderResult(); renderDetail(); renderTracing();
  const keep = opts.silent ? state.selected : link.node;
  if (!opts.silent) { renderFlow(); fit(true); }
  setTab(link.tab, true);
  if (keep && flow.nodes.some((n) => n.id === keep)) select(keep, !opts.silent);
}

// ---- shortcuts and wiring ----------------------------------------------------------------------------
function buildHelp() {
  const pop = $("help-pop"); pop.replaceChildren();
  pop.append(h("h4", {}, "Shortcuts"));
  for (const [k, v] of [["← / →", "Previous / next step"], ["Esc", "Close the panel"], ["/", "Search runs"], ["1 2 3 4", "Flow, Result, Detail, Tracing"],
    ["Ctrl 1", "Zoom to fit"], ["Ctrl + / Ctrl −", "Zoom in / out"], ["Shift 1 / Shift 5", "Zoom to 100% / 50%"], ["Scroll", "Pan (Ctrl+scroll zooms)"]]) {
    const row = h("div"); row.append(h("span", {}, v), h("kbd", {}, k)); pop.append(row);
  }
}
function step(delta) {
  const nodes = order(); if (!nodes.length) return;
  const idx = nodes.findIndex((n) => n.id === state.selected);
  const next = idx < 0 ? (delta > 0 ? 0 : nodes.length - 1) : Math.min(nodes.length - 1, Math.max(0, idx + delta));
  select(nodes[next].id, true);
}
window.addEventListener("keydown", (e) => {
  const typing = e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA");
  if (typing) { if (e.key === "Escape") e.target.blur(); return; }
  const mod = e.ctrlKey || e.metaKey;
  if (e.key === "Escape") { select(null); $("help-pop").classList.add("hidden"); $("zpop").classList.add("hidden"); }
  else if (e.key === "/") { e.preventDefault(); $("logs").classList.remove("collapsed"); $("search").focus(); }
  else if (mod && e.key === "1") { e.preventDefault(); fit(false); }
  else if (mod && (e.key === "=" || e.key === "+")) { e.preventDefault(); zoomTo(state.view.k * 1.2); }
  else if (mod && e.key === "-") { e.preventDefault(); zoomTo(state.view.k / 1.2); }
  else if (!mod && e.shiftKey && (e.key === "!" || e.key === "1")) zoomTo(1);
  else if (!mod && e.shiftKey && (e.key === "%" || e.key === "5")) zoomTo(0.5);
  else if (!mod && !e.shiftKey && ["1", "2", "3", "4"].includes(e.key)) setTab(["flow", "result", "detail", "tracing"][Number(e.key) - 1]);
  else if (!mod && e.key === "ArrowRight") { e.preventDefault(); step(1); }
  else if (!mod && e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
});
$("search").addEventListener("input", renderRuns);
$("reload").addEventListener("click", async () => { await loadRuns(); await loadRun({ silent: true }); });
$("tabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setTab(b.dataset.tab); });
$("toggle-logs").addEventListener("click", () => { $("logs").classList.toggle("collapsed"); setTimeout(() => { renderMinimap(); }, 0); });
$("help").addEventListener("click", (e) => { e.stopPropagation(); $("help-pop").classList.toggle("hidden"); });
document.addEventListener("click", (e) => { if (!e.target.closest("#help-pop")) $("help-pop").classList.add("hidden"); });
$("live").addEventListener("change", (e) => {
  clearInterval(state.live); state.live = null;
  if (e.target.checked) state.live = setInterval(async () => { await loadRuns(true); if (state.flow && !["completed", "failed", "cancelled"].includes(state.flow.summary.status)) loadRun({ silent: true }); }, 5000);
});
window.addEventListener("hashchange", () => {
  const link = parseHash();
  if (link.run === state.runId && state.flow) { if (link.tab !== state.tab) setTab(link.tab); if (link.node !== state.selected) select(link.node, true); } else loadRun();
});
window.addEventListener("resize", renderMinimap);
if (innerWidth < 1180) $("logs").classList.add("collapsed");
buildHelp(); enableCanvas(); renderFilters(); paneEmpty($("pane-result")); paneEmpty($("pane-detail")); paneEmpty($("pane-tracing"));
const first = h("div"); first.append(h("span", { class: "spin" }), document.createTextNode("Loading…")); setEmpty(first);
loadRuns().then(() => loadRun());
