// TTWO Investigator front end. Plain JavaScript, no build step: every screen is filled from the server's JSON API.
// Nothing shown here is typed in by hand; empty states say so instead of showing example numbers.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `${r.status} ${r.statusText}`);
  return r.json();
};
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });

const S = {
  status: null, view: "desk", caseId: null, analyst: localStorage.analyst === "1",
  opts: JSON.parse(localStorage.opts || '{"kind":"agent","llm":"gemma3:12b","mode":"balanced","warm":true}'),
  jobs: {}, poll: null, compareQ: "", compareK: 10, lastPeriods: [],
};
const saveOpts = () => { localStorage.opts = JSON.stringify(S.opts); };

// ------------------------------------------------------------------ shell
function setTheme(t) { $("#app").dataset.theme = t; localStorage.theme = t; $("#theme").textContent = t === "night" ? "Paper" : "Night"; }
setTheme(localStorage.theme || "paper");
$("#theme").onclick = () => setTheme($("#app").dataset.theme === "night" ? "paper" : "night");
function setAnalyst(on) {
  S.analyst = on; localStorage.analyst = on ? "1" : "0";
  $("#m-brief").setAttribute("aria-pressed", String(!on)); $("#m-analyst").setAttribute("aria-pressed", String(on));
  if (S.view === "case") renderCase();
}
$("#m-brief").onclick = () => setAnalyst(false);
$("#m-analyst").onclick = () => setAnalyst(true);
setAnalyst(S.analyst);
document.querySelectorAll("[data-go]").forEach(b => b.onclick = () => go(b.dataset.go === "case" && S.caseId ? `case/${S.caseId}` : b.dataset.go));
window.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); go("desk"); setTimeout(() => $("#qline")?.focus(), 30); }
  if (e.key === "Escape") closeDrawer();
});
window.addEventListener("hashchange", route);
function go(h) { if (location.hash === "#" + h) route(); else location.hash = h; }

async function loadStatus() {
  S.status = await api("/api/status");
  const st = S.status;
  $("#snap").innerHTML = `<span>SNAPSHOT ${esc(st.snapshot.replace("snap_", "").toUpperCase())}</span><span>${st.n_docs} DOCS · FROZEN${st.n_live_docs ? ` · +${st.n_live_docs} LIVE` : ""}</span>`;
  renderStrip();
}

const QMONTHS = ["Apr–Jun", "Jul–Sep", "Oct–Dec", "Jan–Mar"];
function normQ(p) { // "Q2 FY2027" / "Q2 FY27" -> "Q2 FY2027"
  const m = /Q([1-4])\s*FY\s*(\d{2,4})/i.exec(p || ""); if (!m) return null;
  return `Q${m[1]} FY${m[2].length === 2 ? "20" + m[2] : m[2]}`;
}
function renderStrip() {
  const tl = S.status?.timeline || [];
  const hits = new Set(S.lastPeriods.map(normQ).filter(Boolean));
  const cells = tl.map(t => {
    const qn = +t.q[1], fy = +t.q.slice(-4), yr = qn < 4 ? fy - 1 : fy;
    const pins = Object.entries(t.counts).flatMap(([k, n]) => Array(Math.min(n, 6)).fill(`<i class="pin ${k}"></i>`)).join("");
    return `<div class="qcell ${hits.has(t.q) ? "hit" : ""}" title="${esc(Object.entries(t.counts).map(([k, n]) => `${k}: ${n}`).join(", "))}">
      <span class="q">${t.q.replace("FY20", "FY")}</span><span class="m">${QMONTHS[qn - 1]} ${String(yr).slice(2)}</span>
      <div class="pins">${pins}<span>${t.n}</span></div></div>`;
  }).join("");
  $("#strip").innerHTML = `<div class="legend"><b>DOCUMENTS BY FISCAL<br>QUARTER PUBLISHED</b><span><i class="pin sec"></i> SEC <i class="pin company_ir"></i> IR</span><span><i class="pin news"></i> News <i class="pin live"></i> Upload</span></div>
    <div class="qgrid" style="grid-template-columns:repeat(${Math.max(tl.length, 1)},minmax(0,1fr))">${cells}</div>`;
}

function route() {
  const h = location.hash.slice(1) || "desk";
  const [v, id] = h.split("/");
  S.view = v;
  document.querySelectorAll(".rail [data-go]").forEach(b => b.setAttribute("aria-current", String(b.dataset.go === v)));
  clearInterval(S.poll);
  $("#caseno").textContent = v === "case" && id ? `CASE ${id.toUpperCase()}` : "";
  if (v === "case" && id) { S.caseId = id; return renderCase(true); }
  ({ desk: renderDesk, compare: renderCompare, contra: renderContra, intake: renderIntake, lab: renderLab }[v] || renderDesk)();
}

// ------------------------------------------------------------------ desk
const STARTERS = [
  ["EXACT TERMS", "What does the latest 10-K say about risk factors in Item 1A?"],
  ["TEMPORAL", "What were Take-Two's net bookings in Q2 FY2027?"],
  ["SEMANTIC", "How does Take-Two explain the change in recurrent consumer spending?"],
  ["RELATIONSHIP", "Who is the CEO of Take-Two, and which labels does it own?"],
  ["MULTI-STEP", "How did net bookings change from Q2 FY2026 to Q2 FY2027?"],
  ["UNANSWERABLE", "What were Take-Two's net bookings in fiscal 2031?"],
];
async function renderDesk() {
  const st = S.status, o = S.opts;
  const llmOpts = (st?.llms || []).map(l => `<option value="${l.name}" ${l.name === o.llm ? "selected" : ""} ${l.gate ? "" : "disabled"}>${l.name}${l.pulled ? "" : " (not pulled)"}${l.gate ? "" : " (no gate)"}</option>`).join("");
  $("#view").innerHTML = `<div class="desk">
    <div style="min-width:0;flex:3 1 560px">
      <div class="eyebrow">Memo · new case</div>
      <div class="qline"><label for="qline">RE:</label>
        <input id="qline" placeholder="What do you want to investigate?" autocomplete="off">
        <button class="btn" id="open">Open case ↵</button></div>
      <div class="opts">
        <div class="seg" role="group" aria-label="Engine"><button data-k="agent" aria-pressed="${o.kind === "agent"}">Agent</button><button data-k="pipeline" aria-pressed="${o.kind === "pipeline"}">Pipeline</button></div>
        <label>LLM <select id="llm">${llmOpts}</select></label>
        <label title="TriGate threshold: balanced 0.5, strict = certified threshold">Checker <select id="gmode"><option value="balanced" ${o.mode === "balanced" ? "selected" : ""}>balanced</option><option value="strict" ${o.mode === "strict" ? "selected" : ""}>strict</option></select></label>
        <label title="Start from the pipeline's first search; the agent plans only after TriGate asks for more evidence"><input type="checkbox" id="warm" ${o.warm ? "checked" : ""} ${o.kind === "agent" ? "" : "disabled"}> warm start</label>
      </div>
      ${st && !st.ollama ? `<p class="notice" style="margin-top:14px">Ollama is not reachable, so questions cannot be answered now. Search, Compare, Contradictions, Intake and Lab still work. Start Ollama (see README) and reload.</p>` : ""}
      <div class="eyebrow" style="margin:48px 0 14px">Case starters · one per query type</div>
      <div class="starters">${STARTERS.map(([t, q]) => `<button class="starter" data-q="${esc(q)}"><div class="h"><span>${t}</span></div><div class="b">${esc(q)}</div></button>`).join("")}</div>
    </div>
    <aside style="min-width:0;flex:1 1 300px">
      <div class="rule-h"><h2 style="font-size:20px">Recent cases</h2><span class="mono small muted" id="ncases"></span></div>
      <div class="recent" id="recent"><p class="muted small">No cases yet in this session.</p></div>
    </aside></div>`;
  const q = $("#qline"); q.focus();
  q.onkeydown = e => { if (e.key === "Enter") submit(q.value); };
  $("#open").onclick = () => submit(q.value);
  document.querySelectorAll(".opts [data-k]").forEach(b => b.onclick = () => { S.opts.kind = b.dataset.k; saveOpts(); renderDesk(); });
  $("#llm").onchange = e => { S.opts.llm = e.target.value; saveOpts(); };
  $("#gmode").onchange = e => { S.opts.mode = e.target.value; saveOpts(); };
  $("#warm").onchange = e => { S.opts.warm = e.target.checked; saveOpts(); };
  document.querySelectorAll(".starter").forEach(b => b.onclick = () => { q.value = b.dataset.q; q.focus(); });
  const jobs = await api("/api/jobs");
  if (jobs.length) {
    $("#ncases").textContent = `${jobs.length} this session`;
    $("#recent").innerHTML = jobs.slice(0, 8).map(j => `<button data-id="${j.id}"><div class="meta"><span>CASE ${j.id.toUpperCase()} · ${esc(j.started)} · ${esc(j.kind)} · ${esc(j.llm)}</span>${statusStamp(j.result_status || j.status)}</div><div class="q">${esc(j.question)}</div></button>`).join("");
    document.querySelectorAll("#recent [data-id]").forEach(b => b.onclick = () => go(`case/${b.dataset.id}`));
  }
}
function statusStamp(s) {
  const m = { answered: ["sup", "verified"], answered_after_retry: ["sup", "verified · retry"], abstained: ["mis", "declined"], declined_by_agent: ["mis", "declined"],
    running: ["unc", "running"], queued: ["unc", "queued"], error: ["con", "error"], done: ["sup", "done"] }[s] || ["mis", s];
  return `<span class="st ${m[0]} flat">${esc(m[1])}</span>`;
}
async function submit(q, override = {}) {
  q = (q || "").trim(); if (!q) return;
  try {
    const { id } = await post("/api/ask", { question: q, ...S.opts, ...override });
    go(`case/${id}`);
  } catch (e) { alert(e.message); }
}

// ------------------------------------------------------------------ case
async function renderCase(start) {
  const id = S.caseId; if (!id) return renderDesk();
  let j;
  try { j = await api(`/api/jobs/${id}`); } catch (e) { $("#view").innerHTML = `<div class="page"><p class="err">${esc(e.message)}</p></div>`; return; }
  S.jobs[id] = j;
  if (S.view !== "case" || S.caseId !== id) return;
  const head = `<div class="casehead"><div style="min-width:0"><div class="eyebrow">Case ${id.toUpperCase()} · opened ${esc(j.started)} · ${esc(j.kind)}${j.kind === "agent" ? (j.warm ? " (warm start)" : " (cold start)") : ""} · ${esc(j.llm)} · checker ${esc(j.mode)}</div>
    <h1><span class="re">RE:</span>${esc(j.question)}</h1></div><span class="mono small muted" style="text-align:right">${j.seconds ? `${j.seconds} s` : ""}</span></div>`;
  if (j.status === "queued" || j.status === "running") {
    $("#view").innerHTML = `<div class="page">${head}<section class="running" aria-live="polite"><div class="lbl"><span class="dot"></span>${j.status === "queued" ? "Waiting for the previous case to finish…" : (j.kind === "agent" ? "The agent is investigating…" : "Searching, drafting and checking…")}</div>
      <div class="trace">${j.events.map(eventHTML).join("")}</div></section></div>`;
    clearInterval(S.poll); S.poll = setInterval(() => { if (S.view === "case" && S.caseId === id) renderCase(); else clearInterval(S.poll); }, 1200);
    return;
  }
  clearInterval(S.poll);
  if (j.status === "error") { $("#view").innerHTML = `<div class="page">${head}<p class="err" style="margin-top:24px">${esc(j.error)}</p>${j.error.includes("Connection") ? `<p class="notice">Is Ollama running? See README.</p>` : ""}</div>`; return; }
  const v = j.view;
  S.lastPeriods = v.periods; renderStrip();
  $("#view").innerHTML = `<div class="page">${head}${v.accepted ? answerHTML(v) : abstainHTML(v, j)}${S.analyst ? analystHTML(v) : `<p class="muted small" style="margin-top:40px">Switch to <b>Analyst</b> (top right) to see the investigation steps, TriGate's checks per claim and why these retrievers were chosen.</p>`}</div>`;
  wireCase(v, j);
}
function eventHTML(e, i) {
  if (e.type === "step") return stepHTML(e);
  return `<div class="tstep"><div class="num">${e.type === "stage" ? e.stage : "·"}</div><div><div class="do">${esc(e.text)}</div></div></div>`;
}
function stepHTML(t) {
  const args = Object.entries(t.args || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  const ans = t.action === "answer" || t.action === "warm_start";
  return `<div class="tstep"><div class="num ${ans ? "ans" : ""}">${t.step}</div><div>
    <div class="think">${esc(t.thought)}</div><div class="do">DO: ${esc(t.action)}(${esc(args)}) <span class="muted">· ${t.seconds}s</span></div>
    <pre>${esc(t.observation)}</pre></div></div>`;
}
const fmtP = p => (p == null ? "–" : (+p).toFixed(2));
function citeChips(ns, v) {
  return (ns || []).map(n => { const c = v.citations[n - 1]; if (!c) return "";
    return `<button class="chip" data-n="${n}" title="Open source passage"><span>[${n}] ${esc(c.doc_type || "")}${c.page ? ` · p.${c.page}` : ""}</span><span class="s">${esc(c.publisher)} · ${esc(String(c.published).slice(0, 10))}${c.reported_period ? " · " + esc(c.reported_period) : ""}</span></button>`; }).join("");
}
function answerHTML(v) {
  const L = v.ledger, sup = L.supported.filter(c => c.basis !== "answer").length, uns = L.supported.length - sup, inf = L.inferred.length, exp = L.explained.length, con = L.conflicting.length, mis = L.missing.length;
  const total = Math.max(sup + uns + inf + exp + con + mis, 1);
  const seg = (n, color, label) => n ? `<div style="flex-grow:${n};background:${color}"></div>` : "";
  const lab = (n, color, label) => n ? `<div style="flex-grow:${n};color:${color}">${n} ${label}</div>` : "";
  const th = v.stages.length ? v.stages[v.stages.length - 1].threshold : null;
  return `<section style="padding-top:28px"><div class="eyebrow" style="margin-bottom:10px">The answer</div>
    <p class="answer">${L.supported.map(c => `<span class="c">${esc(c.t.replace(/\s*(\[\d+\])+\.?\s*$/, ""))}</span>${(c.cites || []).slice(0, 3).map(n => `<button class="cite" data-n="${n}">${n}</button>`).join("")} `).join("")}</p>
    <div class="scoreline"><span class="meter">TriGate P(correct) ${fmtP(v.score)} <span class="bar"><i style="width:${v.score * 100}%"></i>${th != null ? `<b style="left:${th * 100}%" title="threshold ${th}"></b>` : ""}</span></span>
      ${statusStamp(v.status)}<span>${v.citations.length} passages given to the writer · ${v.seconds ?? "?"} s</span>
      ${v.kind === "agent" ? `<span>${v.n_tool_steps} tool steps · ${v.n_answers} draft(s)</span>` : `<span>${v.stages.length} search(es)</span>`}</div>
    <div style="margin-top:28px;max-width:1040px"><div style="display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap"><b style="font:600 15px var(--sans)">Evidence check: ${sup} supported claim(s)${uns ? `, ${uns} accepted but unsure` : ""} shown${L.missing.length ? `, ${L.missing.length} dropped or missing` : ""}</b>
      <span class="small muted">claims scored by TriGate's claim model; pairs typed by the contradiction checker</span></div>
      <div class="vstrip">${seg(sup, "var(--sup)")}${seg(uns, "var(--unc)")}${seg(inf, "var(--inf)")}${seg(exp, "var(--sunk)")}${seg(con, "var(--con)")}${seg(mis, "var(--hatch)")}</div>
      <div class="vlabels">${lab(sup, "var(--sup)", "SUPPORTED")}${lab(uns, "var(--unc)", "ACCEPTED, UNSURE")}${lab(inf, "var(--inf)", "INFERRED")}${lab(exp, "var(--ink2)", "EXPLAINED")}${lab(con, "var(--con)", "CONFLICT")}${lab(mis, "var(--mis)", "MISSING")}</div></div>
    ${ledgerHTML(v)}</section>`;
}
function ledgerHTML(v) {
  const L = v.ledger;
  const pairRow = (x, st, word) => `<div class="lrow" style="grid-template-columns:140px minmax(0,1fr)"><span><span class="st ${st}">${word}</span></span><div>
      <div class="pair"><div>${esc(x.a)}<div class="src">${x.a_n ? `[${x.a_n}] ` : ""}${esc(x.a_src || "")}</div></div><div>${esc(x.b)}<div class="src">${x.b_n ? `[${x.b_n}] ` : ""}${esc(x.b_src || "")}</div></div></div>
      <div class="n">${esc(x.label.replace("_", " "))}: ${esc((x.reasons || []).join("; ") || "no reason given")}</div></div></div>`;
  const sec = (title, rows, empty, note = "") => `<div class="ledger-sec"><h3>${title} <span class="mono muted small">${rows.length}</span></h3>${note}${rows.length ? rows.slice(0, 3).join("") +
    (rows.length > 3 ? `<details><summary class="small muted" style="cursor:pointer;padding:8px 0">show all ${rows.length}</summary>${rows.slice(3).join("")}</details>` : "") : `<p class="small muted" style="margin:6px 0">${empty}</p>`}</div>`;
  const caveat = `<p class="small" style="color:var(--unc);margin:4px 0 6px">Automatic pair check by the rule-based contradiction checker: right on 81% of 21 checked natural pairs, but only 14% of 60 blind pairs (see Lab, requirement E). Read both sentences before trusting a label.</p>`;
  return `<div class="rule-h" style="margin-top:48px"><h2 style="font-size:26px">The evidence ledger</h2><span class="small muted">Facts, inferences, conflicts and gaps are kept apart. Click a source to read it.</span></div>
    ${sec("Supported facts", L.supported.map(c => c.basis === "answer"
      ? `<div class="lrow"><span><span class="st unc">accepted, unsure</span></span><div><div class="t">${esc(c.t)}</div><div class="n">kept as the answer's core claim because TriGate accepted the whole answer (P(correct) = ${fmtP(v.score)}); the claim model alone gives P(supported) = ${fmtP(c.p)}: read the cited source</div></div><div class="chips">${citeChips(c.cites, v)}</div></div>`
      : `<div class="lrow"><span><span class="st sup">supported</span></span><div><div class="t">${esc(c.t)}</div><div class="n">claim model P(supported) = ${fmtP(c.p)}</div></div><div class="chips">${citeChips(c.cites, v)}</div></div>`), "No claim passed the checker.")}
    ${sec("Inferred (computed from evidence)", L.inferred.map(c => `<div class="lrow"><span><span class="st inf">inferred</span></span><div><div class="t">${esc(c.t)}</div><div class="n">arithmetic on numbers found in the passages</div></div><div></div></div>`), "Nothing was computed for this question.")}
    ${sec("Conflicting evidence", L.conflicting.map(x => pairRow(x, "con", "conflict")), "The contradiction checker found no genuine contradiction among the evidence passages.", L.conflicting.length ? caveat : "")}
    ${sec("Explained differences (not contradictions)", L.explained.map(x => pairRow(x, "exp", x.label.replace("different_", "diff. ").replace("_", " "))), "No pair of evidence passages differed in period, entity, scope or terminology on this topic.", L.explained.length ? caveat : "")}
    ${L.consistent.length ? sec("Consistent", L.consistent.map(x => pairRow(x, "sup", "consistent")), "") : ""}
    ${sec("Missing or dropped", L.missing.map(m => `<div class="lrow" style="grid-template-columns:140px minmax(0,1fr)"><span><span class="st mis">missing</span></span><div><div class="t">${esc(m.t)}</div><div class="n">${esc(m.note)}</div></div></div>`), "Nothing was dropped.")}`;
}
function abstainHTML(v, j) {
  return `<section class="abstain"><div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap"><span class="st mis">No answer issued</span><span class="mono small muted">${v.status === "declined_by_agent" ? "declined by the agent" : `TriGate P(correct) ${fmtP(v.score)} below its threshold`}</span></div>
    <h2>The desk declines to answer this from the documents.</h2>
    <p style="font:400 15px/1.6 var(--sans);color:var(--ink2);margin:0 0 20px;max-width:680px">Any figure given here would not be backed by evidence the checker accepts.</p>
    <div class="eyebrow" style="margin-bottom:6px">What is missing</div>
    ${v.ledger.missing.map(m => `<div class="lrow" style="grid-template-columns:110px minmax(0,1fr)"><span><span class="st mis">missing</span></span><span style="font:400 15px/1.45 var(--sans)">${esc(m.t)} <span class="muted">${esc(m.note)}</span></span></div>`).join("")}
    <div style="display:flex;gap:10px;margin-top:20px;flex-wrap:wrap;align-items:center">
      ${j.kind === "pipeline" ? `<button class="btn" id="deeper">Let the agent investigate</button>` : (j.warm ? `<button class="btn" id="deeper">Re-run the agent from scratch (cold start)</button>` : "")}
      ${v.citations.length ? `<button class="btn line" id="found">Show what the desk found</button>` : ""}</div></section>
    <section id="foundsec" style="max-width:920px;margin-top:24px;display:none">
      <h3 style="font-size:20px">What the desk found</h3><p class="small muted">The best draft, NOT verified, and the passages it used.</p>
      ${v.best_unverified ? `<div class="lrow" style="grid-template-columns:140px minmax(0,1fr)"><span><span class="st unc">unverified</span></span><div class="t">${esc(v.best_unverified)}</div></div>` : ""}
      <div class="chips" style="justify-content:flex-start;margin-top:10px">${citeChips(v.citations.map(c => c.n), v)}</div></section>`;
}
function analystHTML(v) {
  const trail = v.kind === "agent" && v.trace.length ? v.trace.map(stepHTML).join("") :
    v.stages.map(s => `<div class="tstep"><div class="num">${s.stage}</div><div><div class="do">${s.stage === 1 ? "Search 1: router / decomposition" : "Search 2: targeted at the weak claims"} · ${s.passages} passages · TriGate P(correct) ${fmtP(s.score)} vs threshold ${fmtP(s.threshold)} → ${s.action.toUpperCase()}</div><pre>${esc(s.answer)}</pre></div></div>`).join("");
  const cl = v.claims.map(c => `<tr><td style="font:400 14px/1.4 var(--serif)">${esc(c.claim)}</td><td class="num ${c.rule_ok ? "ok" : "bad"}">${c.rule_ok ? "ok" : "fail"}</td>
    <td class="num">${c.missing_numbers}/${c.missing_entities}/${c.missing_periods}</td><td class="num">${fmtP(c.nli_entail)} / ${fmtP(c.nli_contra)}</td><td class="num">${c.self_check_logit}</td>
    <td class="num"><b>${fmtP(c.p)}</b></td><td class="num">${(c.cites || []).map(n => `[${n}]`).join("")}</td><td>${c.shown ? '<span class="st sup flat">shown</span>' : '<span class="st mis flat">dropped</span>'}</td></tr>`).join("");
  const r = v.router || {}, w = r.weights || {}, maxw = Math.max(...Object.values(w), 1);
  const st = v.stages.map(s => `<tr><td class="num">${s.stage}</td><td class="num">${fmtP(s.score)}</td><td class="num">${fmtP(s.threshold)}</td><td class="num">${s.action}</td><td class="num">${Object.entries(s.position).filter(([k, x]) => x).map(([k, x]) => `${k}=${typeof x === "number" ? +x.toFixed(2) : x}`).join(" ")}</td></tr>`).join("");
  return `<section style="margin-top:64px"><div class="rule-h"><h2 style="font-size:26px">Investigation trail</h2><span class="small muted">${v.kind === "agent" ? "Every THINK / DO / SEE step the agent took, as it happened." : "The fixed pipeline: search, draft, check, search again once if needed."}</span></div>
      <div class="trace">${trail || '<p class="muted small">No steps recorded.</p>'}</div></section>
    <div class="two"><section style="min-width:0"><div class="rule-h"><h2 style="font-size:26px">Verification panel</h2></div>
      <p class="mono small" style="color:var(--ink2);margin:10px 0 6px">Checked independently of the writer: rules (numbers / entities / periods in the cited passage), NLI cross-encoder, a yes/no check, combined by TriGate's trained claim model.</p>
      <table class="t"><thead><tr><th>CLAIM</th><th>RULES</th><th>MISSING N/E/P</th><th>NLI ENT / CON</th><th>SELF-CHECK LOGIT</th><th>P(SUPPORTED)</th><th>CITED</th><th></th></tr></thead><tbody>${cl || '<tr><td colspan="8" class="muted">No claims (the writer said the evidence was insufficient).</td></tr>'}</tbody></table>
      <h3 style="font-size:18px;margin-top:26px">TriGate decisions</h3>
      <table class="t"><thead><tr><th>DRAFT</th><th>P(CORRECT)</th><th>THRESHOLD</th><th>DECISION</th><th>POSITION CLUES</th></tr></thead><tbody>${st}</tbody></table></section>
    <aside class="side"><h3 style="font-size:19px;margin-bottom:12px">Why these retrievers?</h3>
      <div class="eyebrow" style="margin-bottom:6px">Router reasons</div>${(r.reasons || []).map(x => `<div class="kv" style="font-size:12.5px">${esc(x)}</div>`).join("") || '<p class="small muted">none</p>'}
      <div class="eyebrow" style="margin:16px 0 8px">Fusion weights (RRF)</div>${Object.entries(w).map(([k, x]) => `<div class="wbar"><span>${k}</span><span class="b"><i style="width:${x / maxw * 100}%"></i></span><span class="mono">${x}</span></div>`).join("")}
      <div class="eyebrow" style="margin:16px 0 6px">Detected</div>
      <div class="kv"><span>entities</span><span class="mono small">${esc((r.entities || []).join(", ") || "–")}</span></div>
      <div class="kv"><span>metrics</span><span class="mono small">${esc((r.metrics || []).join(", ") || "–")}</span></div>
      <div class="kv"><span>time filter</span><span class="mono small">${r.time_filter_chunks == null ? "none" : r.time_filter_chunks + " chunks allowed"}</span></div>
      ${v.kind === "agent" ? `<p class="small muted" style="margin-top:12px">The agent chose its own strategy per search; these weights are the router's choice for the question as asked.</p>` : ""}</aside></div>`;
}
function wireCase(v, j) {
  document.querySelectorAll("#view [data-n]").forEach(b => b.onclick = () => openPassage(v.citations[+b.dataset.n - 1], v));
  const d = $("#deeper"); if (d) d.onclick = () => submit(j.question, j.kind === "pipeline" ? { kind: "agent", warm: true } : { kind: "agent", warm: false });
  const f = $("#found"); if (f) f.onclick = () => { const s = $("#foundsec"); s.style.display = s.style.display === "none" ? "block" : "none"; };
}

// ------------------------------------------------------------------ drawer
function closeDrawer() { $("#drawer-wrap").innerHTML = ""; }
async function openPassage(c, v, hl) {
  if (!c) return;
  if (!c.text) c = await api(`/api/passage/${encodeURIComponent(c.chunk_id)}`);
  // highlight sentences that contain a number from a supported claim citing this passage
  const nums = new Set();
  (v?.ledger?.supported || []).filter(x => (x.cites || []).includes(c.n)).forEach(x => (x.t.match(/\d[\d,.]*/g) || []).map(n => n.replace(/[.,]$/, "")).filter(n => !/^(19|20)\d\d$/.test(n)).forEach(n => nums.add(n)));
  (hl || []).forEach(n => nums.add(n));
  const sents = c.text.split(/(?<=[.!?])\s+/);
  const body = sents.map(s => [...nums].some(n => n.length > 1 && s.includes(n)) ? `<mark>${esc(s)}</mark>` : esc(s)).join(" ");
  $("#drawer-wrap").innerHTML = `<div class="scrim"></div><aside class="drawer" role="dialog" aria-label="Source passage">
    <div style="display:flex;justify-content:space-between;align-items:center"><span class="eyebrow">Source passage${c.n ? ` [${c.n}]` : ""} · ${esc(c.chunk_id)}</span><button class="ghost mono" id="dclose">Esc ✕</button></div>
    <h2 style="font-size:22px;margin-top:14px">${esc(c.title)}</h2>
    <div class="meta"><span class="muted">Publisher</span><span>${esc(c.publisher)}</span><span class="muted">Published</span><span>${esc(String(c.published).slice(0, 10))}</span>
      <span class="muted">Type</span><span>${esc(c.doc_type || "")}</span><span class="muted">Period</span><span>${esc(c.reported_period || "not stated")}</span>
      <span class="muted">Page</span><span>${esc(c.page ?? "–")}</span>${c.url ? `<span class="muted">Link</span><span style="overflow-wrap:anywhere"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.url)}</a></span>` : ""}</div>
    <div class="body">${body}</div>${nums.size ? `<p class="mono small muted" style="margin-top:20px">Highlighted: sentences containing a number from a claim that cites this passage.</p>` : ""}</aside>`;
  $(".scrim").onclick = closeDrawer; $("#dclose").onclick = closeDrawer;
}

// ------------------------------------------------------------------ compare
async function renderCompare() {
  const last = S.caseId && S.jobs[S.caseId] ? S.jobs[S.caseId].question : "";
  S.compareQ = S.compareQ || last;
  $("#view").innerHTML = `<div class="page" style="max-width:none"><div class="eyebrow">Compare retrieval strategies</div>
    <div class="qline"><label>Q:</label><input id="cq" value="${esc(S.compareQ)}" placeholder="Type a question and press Enter"><button class="btn" id="crun">Run all six</button></div>
    <div class="opts"><span class="eyebrow">Depth k</span><div class="seg">${[5, 10, 20].map(k => `<button data-k="${k}" aria-pressed="${S.compareK === k}">${k}</button>`).join("")}</div>
      <span class="small muted">BM25 (from scratch) · dense (bge-small) · LSA (200 dims) · structured (entity / relation index) · hybrid (all four, equal weights) · auto (router + rank fusion). Hover a passage to see it in the other columns.</span></div>
    <div id="cout"></div></div>`;
  const run = async () => {
    S.compareQ = $("#cq").value.trim(); if (!S.compareQ) return;
    $("#cout").innerHTML = `<p class="muted" style="margin-top:20px">Searching…</p>`;
    try { drawCompare(await post("/api/compare", { query: S.compareQ, k: S.compareK })); } catch (e) { $("#cout").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  };
  $("#cq").onkeydown = e => { if (e.key === "Enter") run(); };
  $("#crun").onclick = run;
  document.querySelectorAll(".opts [data-k]").forEach(b => b.onclick = () => { S.compareK = +b.dataset.k; renderCompare(); if (S.compareQ) run(); });
  if (S.compareQ) run();
}
function drawCompare(d) {
  const gold = new Set(d.gold?.chunks || []);
  const NAMES = { bm25: "BM25", dense: "Dense", lsa: "LSA", structured: "Structured", hybrid: "Hybrid", auto: "Auto (router)" };
  const cols = Object.entries(d.strategies).map(([s, r]) => {
    const found = r.results.filter(x => gold.has(x.chunk_id)).length;
    return `<div class="col"><h3><span>${NAMES[s]}</span><span class="mono muted small">${r.latency_ms} ms${gold.size ? ` · gold ${found}/${gold.size}` : ""}</span></h3>
      ${r.results.map(x => `<div class="res ${gold.has(x.chunk_id) ? "gold" : ""}" data-c="${esc(x.chunk_id)}"><div class="r">#${x.rank} ${esc(x.publisher)}</div>
        <div class="m">${esc(String(x.published).slice(0, 10))} · ${esc(x.doc_type || "")}${x.reported_period ? " · " + esc(x.reported_period) : ""}</div>
        <div style="margin-top:4px">${esc(x.text.slice(0, 170))}…</div></div>`).join("") || '<p class="small muted">No results (this retriever needs a known entity, metric or relation in the question).</p>'}</div>`;
  }).join("");
  const a = d.strategies.auto;
  $("#cout").innerHTML = `${d.gold ? `<p class="small" style="margin-top:14px"><span class="st sup flat">gold</span> This is checked evaluation question ${esc(d.gold.id)} (${esc(d.gold.split)} split); passages with a green edge are its reference evidence.</p>` :
    `<p class="small muted" style="margin-top:14px">Not one of the checked evaluation questions, so no gold evidence is marked.</p>`}
    <p class="small" style="color:var(--ink2)"><b>Router:</b> ${esc((a.reasons || []).join(" · ") || "no special features")} · weights ${esc(JSON.stringify(a.weights))}</p>
    <div class="cols">${cols}</div>`;
  document.querySelectorAll(".res").forEach(el => {
    el.onmouseenter = () => document.querySelectorAll(`.res[data-c="${CSS.escape(el.dataset.c)}"]`).forEach(x => x.classList.add("hl"));
    el.onmouseleave = () => document.querySelectorAll(".res.hl").forEach(x => x.classList.remove("hl"));
    el.onclick = () => openPassage({ chunk_id: el.dataset.c });
  });
}

// ------------------------------------------------------------------ contradictions
async function renderContra() {
  $("#view").innerHTML = `<div class="page"><div class="eyebrow">Contradictions · statement pairs on the same topic</div>
    <h1 style="font:400 30px/1.25 var(--serif);margin:10px 0 6px">Is it a real contradiction, or a difference in period, entity, scope or wording?</h1>
    <p class="small" style="color:var(--ink2);margin:0 0 22px">Six labels: contradiction, different period, different entity, different scope, terminology, consistent. Rule-based checker with rounding tolerance (section E).</p>
    <div class="card" style="padding:18px 20px"><h3 style="font-size:19px;margin-bottom:12px">Check two statements</h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:18px">${["a", "b"].map(s => `<div><div class="mono small muted" style="margin-bottom:4px">${s.toUpperCase()}</div><textarea id="t${s}" placeholder="Paste a sentence with a number"></textarea>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:6px"><label class="field"><span>PUBLISHER</span><input id="p${s}"></label><label class="field"><span>DATE</span><input id="d${s}" placeholder="2026-11-09"></label>
        <label class="field"><span>SOURCE</span><select id="f${s}"><option value="sec">SEC filing</option><option value="company_ir">Company IR</option><option value="news">News</option></select></label></div></div>`).join("")}</div>
      <button class="btn" id="ccheck">Compare</button><div id="cres" style="margin-top:16px"></div></div>
    <div class="rule-h" style="margin-top:44px"><h2 style="font-size:24px">Pairs found in this session's cases</h2><span class="small muted" id="ccount"></span></div>
    <p class="small" style="color:var(--unc);margin:8px 0">Labels come from the rule-based checker. On 21 natural pairs checked by Anuj it was right 81% of the time (4 of 5 real contradictions found, none falsely flagged); on 60 blind pairs labelled in another style it was right only 14% of the time (Lab, requirement E). Read both sentences before trusting a label.</p><div id="cpairs"><p class="small muted">Loading…</p></div></div>`;
  $("#ccheck").onclick = async () => {
    const b = { a: $("#ta").value, b: $("#tb").value, a_publisher: $("#pa").value, b_publisher: $("#pb").value, a_published: $("#da").value, b_published: $("#db").value, a_family: $("#fa").value, b_family: $("#fb").value };
    if (!b.a.trim() || !b.b.trim()) return;
    try { const r = await post("/api/contradict", b); $("#cres").innerHTML = factHTML(r); } catch (e) { $("#cres").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  };
  const jobs = (await api("/api/jobs")).filter(j => j.status === "done");
  const pairs = [];
  for (const j of jobs) {
    const full = S.jobs[j.id]?.view ? S.jobs[j.id] : await api(`/api/jobs/${j.id}`); S.jobs[j.id] = full;
    const L = full.view.ledger;
    [...L.conflicting, ...L.explained, ...L.consistent].forEach(x => pairs.push({ ...x, q: full.question, id: j.id }));
  }
  const cnt = { contradiction: 0, explained: 0, consistent: 0 };
  pairs.forEach(p => cnt[p.label === "contradiction" ? "contradiction" : p.label === "consistent" ? "consistent" : "explained"]++);
  $("#ccount").textContent = `${cnt.contradiction} genuine contradiction · ${cnt.explained} explained differences · ${cnt.consistent} consistent`;
  $("#cpairs").innerHTML = pairs.length ? pairs.map(p => `<article class="card" style="margin-top:16px"><div style="display:flex;justify-content:space-between;padding:9px 16px;border-bottom:1px solid var(--rule)"><span class="mono small muted">CASE ${p.id.toUpperCase()} · ${esc(p.q)}</span>
      <span class="st ${p.label === "contradiction" ? "con" : p.label === "consistent" ? "sup" : "exp"}">${esc(p.label.replace("_", " "))}</span></div>
      <div class="pair" style="margin:0;border:0"><div>${esc(p.a)}<div class="src">${esc(p.a_src || "")}</div></div><div>${esc(p.b)}<div class="src">${esc(p.b_src || "")}</div></div></div>
      ${p.a_fact ? slotsHTML(p.a_fact, p.b_fact) : ""}<div style="padding:10px 16px;font:400 14px var(--sans)">${esc((p.reasons || []).join("; ") || "no reason given")}</div></article>`).join("")
    : `<p class="small muted">No pairs yet. Ask a question on the Desk: the checker compares the evidence passages of every case.</p>`;
}
function slotsHTML(a, b) {
  const v = f => (f.values || []).map(x => `${x[0]} ${x[1]}`).join(", ") || (f.change ? `${f.change[1]}%` : "–");
  const rows = [["PERIOD", (a.period || []).join(" ") || "–", (b.period || []).join(" ") || "–"], ["SOURCE", a.source_kind, b.source_kind],
    ["SUBJECT · SCOPE", `${a.subject} · ${a.scope}`, `${b.subject} · ${b.scope}`], ["METRIC", `${a.metric || "–"}${a.basis ? " (" + a.basis + ")" : ""}`, `${b.metric || "–"}${b.basis ? " (" + b.basis + ")" : ""}`], ["VALUE", v(a), v(b)]];
  return `<div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;padding:12px 16px;background:var(--sunk);border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)">
    ${rows.map(([k, x, y]) => `<div style="text-align:center;min-width:0"><div class="eyebrow" style="font-size:9.5px">${k}</div><div class="mono small" style="margin-top:4px;overflow-wrap:anywhere;${x !== y ? "color:var(--con)" : ""}">${esc(x)}</div><div class="mono small" style="overflow-wrap:anywhere;${x !== y ? "color:var(--con)" : ""}">${esc(y)}</div></div>`).join("")}</div>`;
}
function factHTML(r) {
  return `<div class="card"><div style="padding:10px 16px;display:flex;gap:12px;align-items:center"><span class="st ${r.label === "contradiction" ? "con" : r.label === "consistent" ? "sup" : "exp"}">${esc(r.label.replace("_", " "))}</span>
    <span style="font:400 14px var(--sans)">${esc(r.reasons.join("; ") || "no reason given")}</span></div>${slotsHTML(r.a, r.b)}</div>`;
}

// ------------------------------------------------------------------ intake
async function renderIntake() {
  const st = S.status;
  $("#view").innerHTML = `<div class="page"><div style="display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--ink);margin-bottom:26px">
      <div style="padding:12px 18px;background:var(--ink);color:var(--paper)"><b class="mono small" style="letter-spacing:.12em">LIVE MODE</b> <span class="small">Uploads are searchable at once, in every screen.</span></div>
      <div style="padding:12px 18px"><b class="mono small" style="letter-spacing:.12em">FROZEN SNAPSHOT</b> <span class="small muted">${st.n_docs} documents, ${st.n_chunks.toLocaleString()} chunks · used for evaluation · uploads never change it.</span></div></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:32px;align-items:start"><div style="min-width:0">
      <label class="drop" id="drop"><div class="tray">IN-TRAY</div><div><div style="font:400 23px/1.25 var(--serif)">Drop a filing, release or article here</div>
        <div class="mono small muted" style="margin-top:6px">PDF · HTML · TXT · MD · up to 50 MB · or click to choose a file</div></div><input type="file" id="file" accept=".pdf,.html,.htm,.txt,.md" hidden></label>
      <div id="report"></div></div>
      <aside class="side"><h3 style="font-size:19px">Metadata for the next upload</h3><p class="small muted" style="margin:6px 0 12px">Optional. Type and period are detected automatically; correct them afterwards below.</p>
        <label class="field"><span>PUBLISHER</span><input id="upub" placeholder="e.g. Take-Two Interactive"></label>
        <label class="field"><span>PUBLISHED</span><input id="udate" placeholder="YYYY-MM-DD"></label>
        <label class="field"><span>TITLE</span><input id="utitle" placeholder="(file name)"></label></aside></div>
    <div class="rule-h" style="margin-top:44px"><h2 style="font-size:24px">Uploaded documents</h2><span class="small muted">${st.n_live_docs} document(s), ${st.n_live_chunks} chunks</span></div><div id="livelist"></div></div>`;
  const drop = $("#drop"), file = $("#file");
  file.onchange = () => file.files[0] && upload(file.files[0]);
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]); };
  drawLive();
}
async function upload(f) {
  $("#report").innerHTML = `<p class="muted" style="margin-top:18px">Processing ${esc(f.name)}…</p>`;
  try {
    const r = await fetch("/api/upload", { method: "POST", body: f, headers: { "X-Filename": f.name, "X-Publisher": $("#upub").value, "X-Published": $("#udate").value, "X-Title": $("#utitle").value } });
    const rep = await r.json(); if (!r.ok) throw new Error(rep.detail || r.statusText);
    $("#report").innerHTML = `<div style="margin-top:24px;border-top:1px solid var(--ink);padding-top:12px"><div style="display:flex;justify-content:space-between"><span class="mono">${esc(rep.file)}</span><span class="mono small ${rep.doc_id ? "ok" : "bad"}">${rep.doc_id ? `added as ${esc(rep.doc_id)} in ${rep.seconds} s` : "not added"}</span></div>
      <div class="stations">${rep.stations.map((s, i) => `<div class="station ${s.ok ? "" : "bad"}" style="animation-delay:${i * 60}ms"><div class="k">STATION ${i + 1}</div><div class="t">${esc(s.title)}</div><div class="r">${esc(s.result)}</div>
        ${s.examples?.length ? `<div class="r muted">${esc(s.examples.join(", "))}</div>` : ""}${s.agree === false ? `<div class="r" style="color:var(--unc)">model and rules disagree: check the type</div>` : ""}</div>`).join("")}</div></div>`;
    await loadStatus(); drawLive();
  } catch (e) { $("#report").innerHTML = `<p class="err" style="margin-top:18px">${esc(e.message)}</p>`; }
}
async function drawLive() {
  const docs = await api("/api/live");
  $("#livelist").innerHTML = docs.length ? `<table class="t"><thead><tr><th>DOCUMENT</th><th>PUBLISHER</th><th>PUBLISHED</th><th>TYPE (MODEL / RULES)</th><th>PERIOD</th><th>CHUNKS</th><th>DUPLICATE OF</th><th></th></tr></thead><tbody>
    ${docs.map(d => `<tr data-id="${esc(d.doc_id)}"><td>${esc(d.title)}<div class="mono small muted">${esc(d.file)} · ${esc(d.uploaded)}</div></td>
      <td><input data-f="publisher" value="${esc(d.publisher)}"></td><td><input data-f="published" value="${esc(d.published)}" style="width:110px"></td>
      <td><input data-f="doc_type" value="${esc(d.label)}" style="width:150px"><div class="mono small muted">rules: ${esc(d.rule_label)}</div></td><td><input data-f="reported_period" value="${esc(d.reported_period || "")}" style="width:100px"></td>
      <td class="num">${d.n_chunks}</td><td class="small">${d.duplicates.length ? esc(d.duplicates.join(", ")) : "–"}</td><td><button class="btn line" data-save>Save</button></td></tr>`).join("")}</tbody></table>`
    : `<p class="small muted">Nothing uploaded yet.</p>`;
  document.querySelectorAll("#livelist [data-save]").forEach(b => b.onclick = async () => {
    const tr = b.closest("tr"), body = {}; tr.querySelectorAll("input[data-f]").forEach(i => body[i.dataset.f] = i.value);
    try { await api(`/api/live/${tr.dataset.id}`, { method: "PATCH", body: JSON.stringify(body) }); b.textContent = "Saved"; } catch (e) { alert(e.message); }
  });
}

// ------------------------------------------------------------------ lab
async function renderLab() {
  $("#view").innerHTML = `<div class="page" style="max-width:1400px"><div class="eyebrow">Lab &amp; evaluation · frozen snapshot</div>
    <h1 style="font:400 30px/1.25 var(--serif);margin:8px 0 6px">Measured results</h1>
    <p class="small" style="color:var(--ink2);max-width:900px">Every number on this page is read from a result file in <span class="mono">experiments/results/</span>, written by the experiment script named in docs. The label next to each card says what kind of run it was: <b>result</b> (test split), <b>DRAFT dev only</b> (development split), or a disclosed <b>later look</b> at the test set. Latency was measured on the Mac mini; MacBook Air numbers are still to be measured.</p>
    <div class="labgrid" id="cards"><p class="muted">Loading…</p></div></div>`;
  const cards = await api("/api/lab");
  const badge = l => { const L = String(l).toLowerCase(); const c = L.includes("draft") || L === "dev" ? "unc" : L.includes("later") ? "con" : L === "missing" ? "mis" : L.includes("bank") ? "inf" : "sup"; return `<span class="st ${c} flat">${esc(l)}</span>`; };
  $("#cards").innerHTML = cards.map(c => `<section class="labcard"><div class="rule-h"><h3>${esc(c.title)}</h3><span class="mono small muted">req. ${c.req}</span></div>
    <div class="src">${badge(c.label)}<span>${esc(c.file)}</span></div>
    ${c.chart ? ciChart(c.chart) : ""}
    ${c.rows.length ? `<table class="t"><thead><tr>${c.cols.map(x => `<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${c.rows.map(r => `<tr>${r.map((x, i) => `<td class="${i ? "num" : ""}">${esc(x)}</td>`).join("")}</tr>`).join("")}</tbody></table>` : ""}
    ${c.note ? `<div class="note">${esc(c.note)}</div>` : ""}</section>`).join("");
}
function ciChart(pts) {
  const hi = Math.max(...pts.map(p => p.hi), 0.1), sc = x => (x / hi * 100).toFixed(1) + "%";
  return `<div style="margin:6px 0 12px">${pts.map(p => `<div style="display:grid;grid-template-columns:80px minmax(0,1fr) 44px;gap:8px;align-items:center;height:22px">
    <span class="small">${esc(p.name)}</span><span class="ci" style="background:none;border-left:1px solid var(--rule)"><i style="left:${sc(p.lo)};width:calc(${sc(p.hi)} - ${sc(p.lo)})"></i><b style="left:${sc(p.mean)}"></b></span><span class="mono small">${p.mean.toFixed(3)}</span></div>`).join("")}
    <div class="mono small muted" style="margin-left:88px">MRR with 95% bootstrap interval (0 to ${hi.toFixed(2)})</div></div>`;
}

// ------------------------------------------------------------------ start
loadStatus().then(route).catch(e => { $("#view").innerHTML = `<div class="page"><p class="err">Cannot reach the server: ${esc(e.message)}</p></div>`; });
