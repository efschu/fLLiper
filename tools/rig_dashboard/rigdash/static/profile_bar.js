/* Profile editor S4b (task 1432) + AP-H2 (task 880): VRAM bar per card and phase.

   ============================ DATA CONTRACT flliper.bar/1 ============================
   The presentation knows ONLY this shape.  Today's path (POST /api/profil/recompute what=phase_bars ->
   planner/profile_couplings.phase_bars) and a later oracle (propose()/dry run, AP-C/AP-D) deliver the SAME shape; whoever feeds
   in values does not change the presentation.

     { "schema": "flliper.bar/1",
       "form":   "single" | "d_only" | "flip" | "dual",          // SingleCard | TP only | Flip PP/TP | Dual PP/TP
       "phases": {                                               // P and D (dual: both at once); d_only: D only; single: only "alle"
         "P": { "ok": true (absent = ok), "label": "P-Phase (...)", "bars": [ CardBar, ... ], "inputs": [ {was, value, source} ], "error"?: "..." },
         "D": { ... } },
       "hints": [ "..." ] }

     CardBar = { "card": 0, "label": "Karte 0 (RTX 5090)", "phase": "P",
                 "total_mib": 32607,                 // card size (NVML)
                 "budget_mib": 31583,                // budget of the phase on this card
                 "budget_herkunft": "Profilzeile" | "gerechnet" | ...,
                 "segments": [ Segment, ... ],       // IN LOGICAL ORDER, contiguous: Gewichte | Experten | Draft | KV | Mamba |
                                                     //   (Aktivierung | Festposten) | Reserve | Frei -- the segments ARE the bar
                 "posts_mib": 27323.2, "free_mib": 4259.8,
                 "overflow_mib": 0,                  // items above the BUDGET (the reserve is used up)
                 "beyond_card_mib": 0,               // items above the CARD: the bar grows past the card edge, nothing is cut off
                 "outside_budget_mib": 0,            // optional: items OUTSIDE the budget (D phase: fixed items foreign + non-torch); the segment carries ausserhalb_budget:true
                 "available_mib": 32607,             // optional: card size − items outside the budget
                 "budget_over_available_mib": 0,     // optional: budget larger than what is available (the launcher reports it and starts anyway, launcher.py:19902-19958)
                 "user_reserve_mib": 0,              // optional: --d-reserve-mib (D phase); enters the availability comparison, is not drawn
                 "shared_with_d": [ RefSegment, ... ],  // optional (dual form --dual-share, P phase): REFERENCE without budget use, NOT in segments and not in the sum
                 "not_computed": [ "Festposten" ], "over_text": "",
                 "host_zeilen": [ HostRow ] }         // optional (VISION-WEIGHTS AP4, only with --pdflip-vision-place weights, PP0 card of the P phase): host RAM rows, NOT in the card bar

     // VISION-WEIGHTS AP4 -- DATA ONLY, no layout change (the page shows ONE line each, the bar and its sum stay as they are):
     //   Segment "weights" (in the Dual the RefSegment "diff"/"weights" the weights live in) may carry "unterposten": [ SubItem ].
     //   SubItem = { "name": "vision_transient", "label": "Vision transient", "mib": 878.8, "resident_mib": 0, "in_summe": false, "transient": true,
     //               "opferart": "dense" | "pp_only" | "experts", "verfuegbar_mib": number | null, "verfuegbar_quelle": "...", "verdikt": { "code": "W105b",
     //               "stufe": "ja" | "nein" | "ungeprueft", "text": "..." }, "detail", "herkunft", "gerechnet" }
     //   = the victim weights the transient tower sits on: a CHECK item inside the weights (the victims are weights that are already counted), NOT added
     //   to posts_mib and not to the sum of the segments (draw it hatched inside the weights segment, tooltip = detail + verdikt.text).
     //   HostRow = { "name": "vision_victim_host", "label": "Displaced weights, temporary (host)", "mib": 878.8 | 0, "transient": true,
     //               "nach_rueckholung_mib": 0, "detail", "gerechnet" }   // 27B: the victim bytes in a host image while an image is encoded; NF: 0
     //   Without --pdflip-vision-place weights (or without --pdflip-vision transient) none of these keys exists.

     RefSegment = { "name", "label", "mib": number | null, "ref": "shared" | "in_festposten", "source", "detail", "gerechnet" }
                 // "shared" = the bytes live in D's union image or in the card KV pool; "in_festposten" = the amount is already inside the fixed item;
                 // mib = null = not computed (e.g. the diff, which cannot be tied to D's bytes)

     // D phase under --dual-share (fix round 4): the launcher sizes D from P's PLAN (launcher.py:27289-27301): fixed items (segment "fixed",
     //   ausserhalb_budget:true) = P budget + --dual-p-overhead-mib per card (launcher.py:14976 dual_share_planned_dc), budget = (card - corridor 1428 - fixed items) // 8 * 8.
     //   If --rank-gpu-memory-mib is missing in group P: fixed items mib = null (not computed), the budget is an upper bound.

     Segment = { "name":  "weights"|"experts"|"draft"|"kv"|"state"|"activation"|"fixed"|"reserve"|"free",
                 "label": "Gewichte",
                 "mib":   number | null,             // null = NOT COMPUTED: not drawn, not in the sum, shown as a chip under the bar
                 "source": "Modellprofil/Hardwareprofil (config)" | "Profilzeile" | "Naeherung (nicht der Loeser)" | "gerechnet" |
                             "Eingabe (Nutzer/Profil)" | "Annahme dieser Rechnung" | "nicht gerechnet",
                 "detail": "formula/reason for the tooltip", "gerechnet": true|false,
                 "ausserhalb_budget": true }          // optional: item lies OUTSIDE the budget (shrinks what the card has available)

   Sum rule: Σ mib of all segments = max(total_mib, posts_mib).  With in = items inside the budget, out = items outside (without flag: out = 0).  Reserve = max(0, (total − out) − max(budget, in)); Frei = max(0, min(budget, total − out) − in).
   An oracle may add extra fields; missing optional fields (detail, gerechnet, inputs) are allowed.
   Terms not computed: mib = null with the reason in detail -- NEVER guessed.
   ======================================================================================

   The browser computes only the LINEAR approximation (moving the layer cut, P phase); the couplings themselves are computed by the server
   (planner/profile_couplings.py).  `approx` is, line for line, the arithmetic of profile_couplings.approx_terms (Python reference);
   a test compares both.  Pure functions (Node/Bun-capable) plus `attach` for the tooltip.  Rig edition only. */
(function (root) {
  "use strict";
  const LOC = () => (typeof RigI18n === "undefined" ? "en-US" : RigI18n.loc());      // the number format follows the page language (i18n.js); node tests have none
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (n) => (n == null ? "–" : Math.round(n).toLocaleString(LOC()));
  const gib = (n) => (n == null ? "–" : (n / 1024).toLocaleString(LOC(), { maximumFractionDigits: 1 }));
  const pct = (a, t) => (t ? (100 * a / t).toLocaleString(LOC(), { maximumFractionDigits: 1 }) : "–") + " %";

  // order, label, explanation: as in profile_couplings.BAR_SEGMENTS
  const SEGS = [
    ["weights", "Weights", "dense weights of the layers of this stage plus embedding (first stage) or lm_head (last stage)"],
    ["experts", "Experts (resident)", "expert rows on the card by the buffer rule min(R + scratch, E) per layer"],
    ["draft", "Draft/MTP", "weight of the MTP layers on the last stage"],
    ["kv", "KV", "context target × attention layers of the stage (+ one draft row) × KV cell"],
    ["state", "Mamba/GDN state", "linear layers of the stage × state per layer and slot × slots"],
    ["activation", "Activation", "chunk rows × extend rate (peak during prefill)"],
    ["fixed", "Fixed items", "CUDA context, graphs, allocator remainders, seam staging: measurable only on the hardware (0 without input)"],
  ];
  const CLS = { weights: "w", experts: "x", draft: "d", kv: "k", state: "s", activation: "g", fixed: "c", free_in_budget: "f", corridor: "r", overflow: "over", reserve: "r", free: "f" };
  const LEG_TAIL = [["reserve", "Reserve", "card size − budget: stays free (reserve semantics)"], ["free", "Free", "budget − items"]];

  // ---- approximation: the same arithmetic as profile_couplings.approx_terms ----------------------------------------------------------
  function sum(a, from, to) { let s = 0; for (let i = from; i < to; i++) s += a[i]; return s; }
  function approx(pl, stageLayers) {
    const n = pl.n_stages;
    const counts = stageLayers.map((c) => Math.trunc(c));
    if (counts.length !== n || sum(counts, 0, n) !== pl.layer_dense_mib.length || Math.min.apply(null, counts) < 0) {
      throw new Error("Layer cut does not fit the model: " + counts.join(","));
    }
    const out = [];
    let start = 0;
    for (let i = 0; i < n; i++) {
      const c = counts[i], end = start + c;
      let dense = sum(pl.layer_dense_mib, start, end) + pl.replicated_mib;
      if (i === 0) dense += pl.embed_mib;
      if (i === n - 1) dense += pl.lm_head_mib;
      const experts = pl.buf_fracs[i] * sum(pl.layer_expert_mib, start, end);
      const draft = i === n - 1 ? pl.draft_mib : 0;
      const attn = sum(pl.layer_attn, start, end);
      const lin = c - attn;
      const kv = pl.context_tokens * (attn + pl.draft_layers) * pl.cell_mib;
      const state = lin * pl.state_per_layer_mib * pl.slots;
      const act = pl.activation_mib != null ? pl.activation_mib[i] : pl.chunk_rows * pl.extend_rate_mib;
      const fixed = pl.fixed_mib[i];
      const need = dense + experts + draft + kv + state + act + fixed;
      out.push({ weights: dense, experts, draft, kv, state, activation: act, fixed, needs: need, free: pl.budget_mib[i] - need });
      start = end;
    }
    return out;
  }

  // bar from items (approximation): segments up to the budget, the rest as overflow, then rest/reserve — as profile_couplings.stage_bar
  function barFromTerms(t, budget, total, label) {
    const segs = [];
    SEGS.forEach(([key, lab, what]) => { if (t[key] > 0) segs.push({ key, label: lab, mib: t[key], origin: "approximation (browser)", what }); });
    let at = 0;
    const kept = [], cut = [];
    segs.forEach((s) => {
      const room = Math.max(0, budget - at), inside = Math.min(s.mib, room), beyond = s.mib - inside;
      if (inside > 0) kept.push(Object.assign({}, s, { mib: inside }));
      if (beyond > 1e-9) cut.push({ key: s.key, label: s.label, mib: beyond });
      at += s.mib;
    });
    const overflow = cut.reduce((a, c) => a + c.mib, 0);
    const free = Math.max(0, budget - kept.reduce((a, s) => a + s.mib, 0));
    const out = kept.slice();
    if (overflow > 0) out.push({ key: "overflow", label: "Overflow", mib: overflow, origin: "computed", cut, what: "items over the budget (" + fmt(budget) + " MiB): " + cut.map((c) => c.label + " " + fmt(c.mib) + " MiB").join(", ") });
    else if (free > 0) out.push({ key: "free_in_budget", label: "Remainder in budget", mib: free, origin: "computed", what: "budget − items (upper bound as long as fixed items are not measured)" });
    if (total - budget > 0) out.push({ key: "corridor", label: "Corridor/reserve", mib: total - budget, origin: "input/computed", what: "card size − budget: stays free (reserve semantics)" });
    return { label, total_mib: total, budget_mib: budget, segments: out, free_mib: free, overflow_mib: overflow, needs_mib: t.needs };
  }
  function approxBars(pl, stageLayers, labels) {
    return approx(pl, stageLayers).map((t, i) => barFromTerms(t, pl.budget_mib[i], pl.total_mib[i], (labels && labels[i]) || ("Card " + (i + 1))));
  }

  // ---- contract flliper.balken/1: normalisation, conversion from the approximation ---------------------------------------------------------
  // A segment of the contract (name/herkunft/detail) and one of the approximation (key/origin/what) become ONE inner shape.
  const NC = "not computed";
  function normSeg(s) {
    return { key: s.key || s.name, label: s.label || s.key || s.name, mib: s.mib == null ? null : s.mib, origin: s.origin || s.source || "",
      what: s.what || s.detail || s.label || "", src: s.src, cut: s.cut, outside: !!(s.ausserhalb_budget || s.outside) };
  }
  function normBar(b) {
    return Object.assign({}, b, { segments: (b.segments || []).map(normSeg) });
  }
  // contract bar from items (order as profile_couplings.contract_bar): items | reserve | free; reserve and free follow from budget and items
  // items with `outside` (D phase: fixed items --d-foreign-context-mib + --d-nontorch-mib) lie OUTSIDE the budget (launcher: available = card − foreign − non-torch − reserve)
  // extra (optional): { userReserve: --d-reserve-mib, shared: [RefSegment] } -- as stage["user_reserve_mib"] / stage["ref_extra"] in contract_bar
  function contractBar(label, phase, total, budget, budgetOrigin, posts, extra) {
    extra = extra || {};
    const segs = [], missing = [];
    let inside = 0, outside = 0;
    posts.forEach((p) => {
      if (p.mib == null) { segs.push({ name: p.name, label: p.label, mib: null, source: NC, detail: p.detail || "", gerechnet: false }); missing.push(p.label); }
      else if (p.mib > 0) {
        if (p.outside) outside += p.mib; else inside += p.mib;
        const sg = { name: p.name, label: p.label, mib: p.mib, source: p.source || "", detail: p.detail || "", gerechnet: true };
        if (p.outside) sg.ausserhalb_budget = true;
        segs.push(sg);
      }
    });
    const known = inside + outside, available = total - outside;
    const userReserve = extra.userReserve || 0;
    const overflow = Math.max(0, inside - budget), beyond = Math.max(0, known - total), overAvail = Math.max(0, budget - (available - userReserve));
    const reserve = Math.max(0, available - Math.max(budget, inside)), free = Math.max(0, Math.min(budget, available) - inside);
    if (reserve > 0) segs.push({ name: "reserve", label: "Reserve", mib: reserve, source: budgetOrigin || "", gerechnet: true,
      detail: LEG_TAIL[0][2] + (overflow > 0 ? " -- requested " + fmt(available - budget) + " MiB, of which " + fmt(overflow) + " MiB consumed" : "") });
    if (free > 0) segs.push({ name: "free", label: "Free", mib: free, source: "computed", gerechnet: true,
      detail: LEG_TAIL[1][2] + (missing.length ? " -- UPPER BOUND: not computed are " + missing.join(", ") : "") });
    return { label, phase, total_mib: total, budget_mib: budget, budget_herkunft: budgetOrigin || "", segments: segs, posts_mib: known, free_mib: free,
      overflow_mib: overflow, beyond_card_mib: beyond, outside_budget_mib: outside, available_mib: available, budget_over_available_mib: overAvail,
      user_reserve_mib: userReserve, shared_with_d: (extra.shared || []).slice(), not_computed: missing.concat((extra.shared || []).filter((x) => x.mib == null).map((x) => x.label)) };
  }
  // approximation bar (barFromTerms: items up to the budget, overflow segment with `cut`) -> contract bar; unmeasured fixed items stay "nicht gerechnet"
  function toContract(b, phase) {
    const kept = {}, meta = {};
    let overflowSeg = null;
    (b.segments || []).forEach((s) => {
      const k = s.key || s.name;
      if (k === "overflow") overflowSeg = s;
      else if (k !== "free_in_budget" && k !== "corridor" && k !== "free" && k !== "reserve") { kept[k] = (kept[k] || 0) + s.mib; meta[k] = s; }
    });
    ((overflowSeg && overflowSeg.cut) || []).forEach((c) => { kept[c.key] = (kept[c.key] || 0) + c.mib; if (!meta[c.key]) meta[c.key] = { label: c.label }; });
    const posts = SEGS.map(([key, lab, what]) => {
      if (key === "fixed" && !(kept.fixed > 0)) return { name: key, label: lab, mib: null, detail: what };
      const m = meta[key] || {};
      return { name: key, label: lab, mib: kept[key] || 0, source: m.origin || "approximation (browser)", detail: m.what || what };
    });
    const out = contractBar(b.label, phase, b.total_mib, b.budget_mib, "input/computed", posts);
    out.card = b.ord;
    return out;
  }
  function approxContractBars(pl, stageLayers, labels, phase) {
    return approxBars(pl, stageLayers, labels).map((b) => toContract(b, phase || "P"));
  }

  // ---- drawing ------------------------------------------------------------------------------------------------------------------
  function model(bar) {
    const rows = [];
    let at = 0;
    (bar.segments || []).map(normSeg).filter((s) => s.mib != null && s.mib > 0).forEach((s, i) => { rows.push({ i, s, a: at, b: at + s.mib }); at += s.mib; });
    return { rows, sum: at, scale: Math.max(bar.total_mib, at) };
  }
  function tip(bar0, idx) {
    const bar = normBar(bar0), m = model(bar), r = m.rows[idx];
    if (!r) return "";
    const s = r.s;
    const beyond = Math.max(0, r.b - Math.max(bar.total_mib, r.a));         // part of this segment beyond the card edge
    return "<b>" + esc(s.label) + "</b><br>" + fmt(s.mib) + " MiB (" + gib(s.mib) + " GiB) · " + pct(s.mib, bar.total_mib) + " of the card<br>" +
      "Source: <b>" + esc(s.origin || "") + "</b>" + (s.src && String(s.origin || "").indexOf(s.src) < 0 ? ' <span class="muted">(' + esc(s.src) + ")</span>" : "") + "<br>" +
      '<span class="muted">' + esc(s.what || s.label) + "</span>" +
      (s.outside ? '<br><span class="muted">lies OUTSIDE the budget (reduces what is available on the card)</span>' : "") +
      (beyond > 0 ? '<br><span class="kp-t-bad">' + fmt(beyond) + " MiB of this item lie BEYOND the card limit (" + fmt(bar.total_mib) + " MiB): expect OOM.</span>" : "") +
      (s.key === "overflow" ? '<br><span class="kp-t-bad">Items over the budget: the reserve is consumed.</span>' : "");
  }
  function bar(b0, ctx) {
    const b = normBar(b0), m = model(b), w = (a) => (100 * a / m.scale).toFixed(3) + "%";
    let html = "";
    m.rows.forEach((r) => { html += '<i class="kp-s ks-' + (CLS[r.s.key] || "o") + (r.s.key === "overflow" ? " kp-beyond" : "") + '" data-s="' + r.i + '" data-b="' + ctx + '" tabindex="0" aria-label="' + esc(r.s.label) + " " + fmt(r.s.mib) + ' MiB" style="width:' + w(r.s.mib) + '"></i>'; });
    // tolerance 0.01 MiB: the server rounds every segment to 3 places, so the sum can exceed the card size by rounding (measured 32607.001 at 32607) -- that is not an overflow
    const over = m.sum > b.total_mib + 0.01;
    // overflow: the bar grows past the card edge; the part beyond it is hatched red (overlay), the edge carries the label
    const zone = over ? '<div class="kp-bz" style="left:' + w(b.total_mib) + '" aria-hidden="true"></div>' : "";
    const edge = over ? '<div class="kp-edge" style="left:' + w(b.total_mib) + '" title="End of card ' + fmt(b.total_mib) + ' MiB"><span>End of card ' + gib(b.total_mib) + " GiB</span></div>" : "";
    return '<div class="kp-barw' + (over || b.overflow_mib > 0 || b.beyond_card_mib > 0 ? " kp-ov" : "") + '" data-bar="' + ctx + '"><div class="kp-bar">' + html + "</div>" + zone + edge + "</div>";
  }
  // legend and rows: name · numbers · overflow in plain words
  function legend() {
    return '<div class="kp-leg">' + SEGS.map(([k, l]) => '<span><i class="kp-s ks-' + CLS[k] + '"></i>' + esc(l) + "</span>").join("") +
      LEG_TAIL.map(([k, l]) => '<span><i class="kp-s ks-' + CLS[k] + '"></i>' + esc(l) + "</span>").join("") +
      '<span><i class="kp-s ks-over kp-beyond"></i>Overflow</span></div>';
  }
  function ncChips(b) {
    const nc = (b.segments || []).filter((s) => s.mib == null);
    return nc.length ? '<div class="kp-ncs">' + nc.map((s) => { const n = normSeg(s); return '<span class="kp-nc" tabindex="0" data-tip="' + esc(n.what) + '"><b>' + esc(n.label) + "</b>: not computed</span>"; }).join("") + "</div>" : "";
  }
  // dual form: reference items WITHOUT budget use (weights/experts/KV that live in D's union image or in the card KV pool): thin ghost strip
  // under the bar at the same scale (not part of the sum) plus chips with tooltip; items without a number stand as "nicht gerechnet"
  function refNote(r) {
    return r.ref === "in_festposten" ? "included in the fixed items" : "shared with D";
  }
  function refs(b0, scale) {
    const b = normBar(b0), rs = (b.shared_with_d || []).map(normRef);
    if (!rs.length) return "";
    const strip = rs.filter((r) => r.mib > 0 && r.ref !== "in_festposten").map((r) => '<i class="kp-gs" style="width:' + (100 * r.mib / scale).toFixed(3) + '%" title="' + esc(r.label + " " + fmt(r.mib) + " MiB (shared with D, not in the budget)") + '"></i>').join("");
    const chips = rs.map((r) => '<span class="kp-ref' + (r.mib == null ? " kp-nc" : "") + '" tabindex="0" data-tip="' + esc((r.what || "") + (r.origin ? " | source: " + r.origin : "")) + '"><b>' + esc(r.label) + "</b>: " +
      (r.mib == null ? "not computed" : fmt(r.mib) + " MiB " + refNote(r)) + "</span>").join("");
    return (strip ? '<div class="kp-ghost" aria-hidden="true">' + strip + "</div>" : "") + '<div class="kp-refs"><span class="muted">Not in the budget:</span> ' + chips + "</div>";
  }
  function normRef(s) {
    return { label: s.label || s.name, mib: s.mib == null ? null : s.mib, ref: s.ref || "shared", origin: s.origin || s.source || "", what: s.what || s.detail || "" };
  }
  function overNote(b) {
    if (b.beyond_card_mib > 0) return '<div class="kp-over bad" role="alert"><b>' + esc(b.label) + ": " + fmt(b.beyond_card_mib) + " MiB over the card.</b> The bar grows beyond the card limit; expect OOM during loading or graph capture.</div>";
    if (b.overflow_mib > 0) return '<div class="kp-over bad" role="alert"><b>' + esc(b.label) + ": " + fmt(b.overflow_mib) + " MiB over the budget.</b> The reserve is consumed.</div>";
    if (b.budget_over_available_mib > 0) return '<div class="kp-over bad" role="alert"><b>' + esc(b.label) + ": budget " + fmt(b.budget_mib) + " MiB is " + fmt(b.budget_over_available_mib) + " MiB larger than what is available</b> (card " + fmt(b.total_mib) + " − fixed items " + fmt(b.outside_budget_mib) + " MiB outside the budget" + (b.user_reserve_mib > 0 ? " − user reserve " + fmt(b.user_reserve_mib) + " MiB (--d-reserve-mib)" : "") + "). The launcher reports THIS and starts anyway.</div>";
    return "";
  }
  function render(bars, opt) {
    opt = opt || {};
    const rows = bars.map((b0, i) => {
      const b = normBar(b0);
      const head = b.free_mib != null && !(b.overflow_mib > 0) ? "Remainder " + fmt(b.free_mib) + " MiB" + (b.not_computed && b.not_computed.length ? " (upper bound)" : "") : "Overflow " + fmt(b.overflow_mib) + " MiB over the budget" + (b.beyond_card_mib > 0 ? " · " + fmt(b.beyond_card_mib) + " MiB over the card" : "");
      // old form (approximation): overflow as its own segment, no overflow_mib field needed in the presentation
      let ov = overNote(b);
      if (!ov && b.overflow_mib > 0) ov = '<div class="kp-over bad" role="alert"><b>' + esc(b.label) + ": " + fmt(b.overflow_mib) + " MiB over the budget.</b> The reserve is consumed. " + esc((b.segments.find((s) => s.key === "overflow") || {}).what || "") + "</div>";
      return '<div class="pf-bar"><div class="pf-bar-h"><b>' + esc(b.label) + '</b>' + (b.phase ? ' <span class="kp-ph-chip">' + esc(b.phase) + "</span>" : "") + ' <span class="muted">Budget ' + fmt(b.budget_mib) + " MiB of " + fmt(b.total_mib) + " MiB · " + head + "</span></div>" +
        bar(b, (opt.base || 0) + i) + refs(b, model(b).scale) + ncChips(b) + ov + "</div>";
    }).join("");
    return legend() + rows;
  }
  // all phases of a contract (res.phases) as HTML; `bars` is the flat list for the tooltip (index = data-b)
  function renderPhases(res, opt) {
    opt = opt || {};
    const base = opt.base || 0;
    let html = "", all = [];
    Object.keys(res.phases || {}).forEach((name) => {
      const ph = res.phases[name];
      html += '<h3 class="pf-h3">' + esc(ph.label || name) + "</h3>";
      if (ph.ok === false) { html += '<div class="kp-verdict bad">' + esc(ph.error || "not computed") + "</div>"; return; }
      html += render(ph.bars, { base: base + all.length });
      all = all.concat(ph.bars);
      if (ph.inputs && ph.inputs.length) {
        html += '<details class="pf-fold kp-in"><summary>Inputs of this phase (' + ph.inputs.length + ")</summary><ul class=\"pf-notes\">" +
          ph.inputs.map((x) => "<li><b>" + esc(x.was) + "</b> = <span class=\"mono\">" + esc(x.value) + "</span> <span class=\"muted\">· " + esc(x.source) + "</span></li>").join("") + "</ul></details>";
      }
    });
    return { html, bars: all };
  }
  // tooltip: one floating box for all bars (hover, focus, tap); `bars` supplies the current bars at display time
  function attach(el, getBars) {
    let tipEl = null;
    const show = (html, x, y) => {
      if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "kp-tip"; tipEl.setAttribute("role", "tooltip"); document.body.appendChild(tipEl); }
      tipEl.innerHTML = html;
      RigTip.place(tipEl, x, y, { maxW: 380 });
    };
    const hide = () => { if (tipEl) tipEl.style.display = "none"; };
    const at = (ev) => {
      // chips under the bar (reference "geteilt mit D", "nicht gerechnet"): the same floating tooltip instead of the native title (which does not become visible in the browser test)
      const chip = ev.target.closest && ev.target.closest(".pf-bar .kp-refs [data-tip], .pf-bar .kp-ncs [data-tip]");
      if (chip) return "<b>" + esc((chip.querySelector("b") || {}).textContent || "") + '</b><br><span class="muted">' + esc(chip.getAttribute("data-tip") || "") + "</span>";
      const i = ev.target.closest && ev.target.closest(".pf-bar .kp-bar > i[data-s]");
      if (!i) return null;
      const bars = getBars(), k = parseInt(i.dataset.b, 10);
      return bars && bars[k] ? tip(bars[k], +i.dataset.s) : null;
    };
    el.addEventListener("mousemove", (ev) => { const t = at(ev); if (t) show(t, ev.clientX, ev.clientY); else hide(); });
    el.addEventListener("mouseleave", hide);
    // keyboard: segment reachable by Tab, tooltip on focus (browser test 1979: the segments were not focusable although the comment said "focus")
    el.addEventListener("focusin", (ev) => { const t = at(ev); if (t) { const r = ev.target.getBoundingClientRect(); show(t, r.left + r.width / 2, r.top); } });
    el.addEventListener("focusout", hide);
    el.addEventListener("click", (ev) => { const t = at(ev); if (t) show(t, ev.clientX, ev.clientY); else hide(); });
  }

  const api = { approx, approxBars, barFromTerms, render, renderPhases, tip, attach, model, SEGS, contractBar, toContract, approxContractBars, normBar, SCHEMA: "flliper.bar/1" };
  root.ProfilBalken = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
