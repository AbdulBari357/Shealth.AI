const $ = (s, root = document) => root.querySelector(s);
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.includes("-") || k === "role" || k === "style" ? e.setAttribute(k, v) : (e[k] = v);
  e.append(...kids.filter(k => k != null));
  return e;
}
const pct = x => Math.round(x * 100) + "%";
const f2 = x => x.toFixed(2);
const colour = label => `var(--${label}, var(--Several))`;
const title = label => ({ Several: "Several parts", Other: "Not a standard view" }[label] || label);
const listed = a => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a.at(-1));
const KIND = { CT: "CT", MR: "MRI", XR: "X-ray" };
const ORDER = ["XR", "CT", "MR"];
const WINDOWS = ["Lung", "Soft tissue", "Bone"];
const state = { scans: [], scan: 0, slice: 0, window: 1, evidence: false, samples: [], sample: null };

/* Small line icons */
const ICONS = {
  upload: '<path d="M12 15V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V15"/>',
  scan: '<path d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16M4 12h16"/>',
  person: '<circle cx="12" cy="8" r="3.5"/><path d="M5 20c.8-3.6 3.6-5.5 7-5.5s6.2 1.9 7 5.5"/>',
  lock: '<rect x="5" y="10.5" width="14" height="9.5" rx="1.5"/><path d="M8 10.5V8a4 4 0 0 1 8 0v2.5"/>',
  back: '<path d="M19 12H5m0 0l6-6m-6 6l6 6"/>',
  next: '<path d="M5 12h14m0 0l-6-6m6 6l-6 6"/>',
  ok: '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16.5 9"/>',
  alert: '<path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.3v.2"/>',
  tag: '<path d="M3.5 12.2V4.5a1 1 0 0 1 1-1h7.7l8.3 8.3a1.4 1.4 0 0 1 0 2l-6.2 6.2a1.4 1.4 0 0 1-2 0z"/><circle cx="8" cy="8" r="1.3"/>',
  file: '<path d="M14 3.5H7a1.5 1.5 0 0 0-1.5 1.5v14A1.5 1.5 0 0 0 7 20.5h10a1.5 1.5 0 0 0 1.5-1.5V8z"/><path d="M14 3.5V8h4.5"/>',
};
const icon = (name, cls = "icon") => {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24"), s.setAttribute("class", cls), s.setAttribute("aria-hidden", "true");
  s.innerHTML = ICONS[name];
  return s;
};
for (const e of document.querySelectorAll("[data-icon]")) e.replaceWith(icon(e.dataset.icon, "icon " + e.className));

/* Body map. Limbs are drawn once and mirrored. */
const LIMBS = "M136 92c15 2 24 12 25 30 1 20 4 38 7 56 4 22 7 44 9 62 4 10 3 22-2 30-5 2-9-4-10-14-1-8 0-12 1-16-6-20-11-40-13-60-4-20-6-40-8-60 0-12-3-22-9-28zM146 256c1 34-4 62-8 82 3 22 0 54-6 86l3 17c1 8-8 9-19 7-3-2-2-8-1-16-2-32-2-62-1-90-4-27-9-50-12-72 12-8 28-12 44-14z";
const BODY = {
  Extremity: `<path d="${LIMBS}"/><path d="${LIMBS}" transform="matrix(-1 0 0 1 200 0)"/>`,
  Pelvis: '<path d="M62 213h76c5 13 8 26 8 39-17 2-34 6-46 14-12-8-29-12-46-14 0-13 3-26 8-39z"/>',
  Abdomen: '<path d="M64 169h72c-2 15-2 27 1 41H63c3-14 3-26 1-41z"/>',
  Thorax: '<path d="M68 91h64c8 3 11 13 10 25-1 18-4 34-6 50H64c-2-16-5-32-6-50-1-12 2-22 10-25z"/>',
  Breast: '<ellipse cx="80" cy="130" rx="15" ry="14"/><ellipse cx="120" cy="130" rx="15" ry="14"/>',
  Neck: '<path d="M87 66c8 6 18 6 26 0l1 13c3 5 8 7 14 9H72c6-2 11-4 14-9z"/>',
  Head: '<path d="M100 8c18 0 26 14 25 30-1 16-11 29-25 29S76 54 75 38C74 22 82 8 100 8z"/>',
  Spine: Array.from({ length: 15 }, (_, i) => `<rect x="93" y="${70 + i * 12}" width="14" height="9" rx="2.5"/>`).join(""),
};
const SAME = { Chest: "Thorax", Skull: "Head", Shoulder: "Extremity", Hand: "Extremity", Knee: "Extremity", Foot: "Extremity", Arm: "Extremity", Leg: "Extremity" };
function body(parts = []) {
  const on = parts.map(p => SAME[p] || p), box = el("div");
  box.innerHTML = `<svg class="body" viewBox="20 4 160 448" aria-hidden="true">${Object.entries(BODY).filter(([k]) => k !== "Breast" || on.includes(k))
    .map(([k, d]) => `<g data-part="${k}" class="${k.toLowerCase()}${on.includes(k) ? " on" : ""}">${d}</g>`).join("")}</svg>`;
  return box.firstChild;
}
$("#sweep").append(body());

/* Pages */
function route() {
  const page = location.hash === "#results" ? "results" : "scan";
  for (const id of ["scan", "results"]) $("#" + id).hidden = id !== page;
  for (const a of document.querySelectorAll("nav a")) a.dataset.page === page ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  scrollTo(0, 0);
  if (page === "results") showResults();
}
addEventListener("hashchange", route);

function show(id) {
  for (const s of ["start", "busy", "reading"]) $("#" + s).hidden = s !== id;
  scrollTo(0, 0);
}
function problem(text) {
  $("#problem").textContent = text || "";
  $("#problem").hidden = !text;
}

/* Which models are loaded, shown in the header */
fetch("/api/health").then(r => r.json()).then(h => {
  const names = ORDER.filter(m => h.models?.[m]).map(m => KIND[m]);
  if (!names.length) return;
  $("#status").replaceChildren(el("i"), `${listed(names)} models ready`);
  $("#status").hidden = false;
}).catch(() => {});

/* Sending a scan */
async function send(url, body, what) {
  problem();
  $("#busy-text").textContent = what;
  show("busy");
  try {
    const r = await fetch(url, { method: "POST", body });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The server could not read this upload.");
    await open(data);
  } catch (e) {
    show("start");
    problem(e instanceof TypeError ? "Could not reach the server. Check that it is still running, then try again." : e.message);
  }
}

const kind = () => $("#kind input:checked")?.value || "";
const KIND_NOUN = { XR: "X-ray", CT: "CT scan", MR: "MRI scan" };
let waiting = null; // files dropped before the scan type was chosen
function askKind() {
  const k = $("#kind");
  k.classList.remove("ask"); void k.offsetWidth; k.classList.add("ask");
  $("#kind input").focus();
}
async function upload(files) {
  files = [...files].filter(f => !f.name.startsWith("."));
  if (!files.length) return;
  if (!kind()) { waiting = files; problem("Choose X-ray, CT or MRI first, then the reading starts."); return askKind(); }
  waiting = null;
  state.sample = null;
  const form = new FormData();
  for (const f of files) form.append("files", f, f.webkitRelativePath || f.name);
  form.append("picture_type", kind());
  await send("/api/scans", form, files.length === 1 ? "Reading " + files[0].name : `Reading ${files.length} files`);
}
function kindChosen() {
  const k = kind();
  $("#kind").classList.remove("ask");
  $("#zone").setAttribute("aria-disabled", String(!k));
  for (const b of document.querySelectorAll("[data-pick]")) b.disabled = !k;
  $("#drop-title").textContent = k ? `Drop your ${KIND_NOUN[k]} here` : "Choose X-ray, CT or MRI first";
  if (k && waiting) { problem(""); upload(waiting); }
}
$("#kind").onchange = kindChosen;
kindChosen();

async function dropped(items) {
  const out = [];
  const walk = async entry => {
    if (entry.isFile) return out.push(await new Promise((ok, no) => entry.file(ok, no)));
    const reader = entry.createReader();
    for (;;) {
      const part = await new Promise((ok, no) => reader.readEntries(ok, no));
      if (!part.length) return;
      for (const e of part) await walk(e);
    }
  };
  for (const e of [...items].map(i => i.webkitGetAsEntry?.()).filter(Boolean)) await walk(e);
  return out;
}

for (const b of document.querySelectorAll("[data-pick]")) b.onclick = () => $("#" + b.dataset.pick).click();
for (const id of ["files", "folder"]) $("#" + id).onchange = e => { upload(e.target.files); e.target.value = ""; };
const drop = $("#drop");
drop.onsubmit = e => e.preventDefault();
for (const t of ["dragenter", "dragover"]) addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) drop.classList.remove("over"); });
addEventListener("drop", async e => {
  e.preventDefault();
  drop.classList.remove("over");
  if (!$("#start").hidden && !$("#scan").hidden) upload(await dropped(e.dataTransfer.items));
});

/* Samples */
function openSample(i) {
  const s = state.samples[i];
  state.sample = i;
  send("/api/samples/" + s.id, null, `Reading the sample: ${s.title}`);
}
fetch("/api/samples").then(r => r.json()).then(list => {
  state.samples = list;
  const cards = list.map((s, i) => el("li", { "data-kind": s.modality },
    el("button", { type: "button", onclick: () => openSample(i) },
      el("span", { className: "thumb" }, el("img", { src: "/samples/" + s.thumb, alt: "", loading: "lazy" }), el("span", { className: "badge", textContent: KIND[s.modality] })),
      el("b", { textContent: s.title.replace(/^(X-ray|CT|MRI), (.)/, (_, k, c) => c.toUpperCase()) }),
      el("span", { className: "note", textContent: s.note }))));
  $("#samples").replaceChildren(...cards);
  const kinds = ORDER.filter(m => list.some(s => s.modality === m));
  const filter = m => {
    for (const c of cards) c.hidden = m && c.dataset.kind !== m;
    for (const b of $("#filter").children) b.setAttribute("aria-pressed", b.dataset.kind === (m || ""));
  };
  $("#filter").replaceChildren(...[["", "All"], ...kinds.map(m => [m, KIND[m]])].map(([m, text]) =>
    el("button", { type: "button", textContent: text, "data-kind": m, onclick: () => filter(m) })));
  filter("");
  $("#plate").hidden = !list.length;
}).catch(() => {});

/* Headline figures on the first screen */
let resultsData;
const getResults = () => (resultsData ??= fetch("/api/results").then(r => (r.ok ? r.json() : Promise.reject())));
const named = t => t.scan_accuracy ?? t.accuracy;
getResults().then(data => {
  const items = ORDER.filter(m => data[m]?.test).map(m =>
    el("li", {}, el("b", { textContent: pct(named(data[m].test)) }), el("span", { textContent: `${KIND[m]} named correctly` })));
  if (!items.length) return;
  $("#proof").replaceChildren(...items, el("li", { className: "proof-link" }, "Measured on patients the models never saw."));
  // The test results page still works at #results; it is just not linked from the UI for now.
  $("#proof").hidden = false;
}).catch(() => {});

/* Reading a scan */
async function open(data) {
  state.scans = data.scans;
  await Promise.all(data.scans.flatMap(s => (s.slices || []).map(async x => {
    x.bitmap = new Image();
    x.bitmap.src = x.image;
    await x.bitmap.decode();
  })));
  $("#notes").textContent = data.notes.join(" ");
  $("#series").hidden = data.scans.length < 2;
  $("#series").replaceChildren(...data.scans.map((s, i) => el("button", { type: "button", role: "tab", onclick: () => pick(i) },
    el("b", { textContent: s.name }), `${KIND[s.modality]}${s.plane !== "unknown" && s.modality !== "XR" ? ", " + s.plane : ""}: ${s.answer ? title(s.answer.label) : "not read"}`)));
  const more = state.sample != null && state.samples.length > 1;
  $("#next").hidden = !more;
  show("reading");
  pick(0);
  $("#viewer").focus({ preventScroll: true });
}
$("#next").onclick = () => openSample((state.sample + 1) % state.samples.length);

function pick(i) {
  const s = state.scans[i];
  state.scan = i;
  [...$("#series").children].forEach((b, k) => b.setAttribute("aria-selected", k === i));
  $("#viewer").hidden = !s.slices;
  if (s.slices) {
    const best = s.slices.map((_, k) => k).filter(k => s.slices[k].used && s.slices[k].label === s.answer.label);
    state.slice = best.length ? best[best.length >> 1] : s.slices.length >> 1;
    state.window = { Thorax: 0, Spine: 2, Extremity: 2 }[s.answer.label] ?? 1;
    $("#windows").replaceChildren(...(s.modality !== "CT" ? [] : WINDOWS.map((w, k) =>
      el("button", { type: "button", textContent: w, onclick: () => { state.window = k; strip(); draw(); } }))));
    $(".check").hidden = !s.slices[0].heat;
    $("#hint").textContent = s.slices.length > 1 ? "Scroll or use the arrow keys to move through the slices" : "";
    $(".tools").hidden = s.modality !== "CT" && s.slices.length < 2 && $(".check").hidden;
    strip();
    draw();
  }
  describe(s);
}

/* CT pictures hold three windows from top to bottom: lung, soft tissue, bone */
function crop(s, x) {
  const ct = s.modality === "CT", h = x.bitmap.naturalHeight / (ct ? 3 : 1);
  return [0, ct ? state.window * h : 0, x.bitmap.naturalWidth, h];
}

function strip() {
  const s = state.scans[state.scan], box = $("#strip");
  box.hidden = s.slices.length < 2;
  if (box.hidden) return;
  const ends = { axial: ["Feet end", "Head end"], sagittal: ["One side", "Other side"], coronal: ["One end", "Other end"] }[s.plane] || ["First slice", "Last slice"];
  const runs = [];
  for (const x of s.slices) runs.at(-1)?.[0] === x.label ? runs.at(-1)[1]++ : runs.push([x.label, 1]);
  box.replaceChildren(
    el("div", { className: "ends" }, el("span", { textContent: ends[0] }), el("span", { textContent: ends[1] })),
    el("div", { className: "regions" }, ...runs.map(([label, n]) =>
      el("div", { title: label, style: `flex:${n} 1 0;background:${colour(label)}` }, el("span", { textContent: label })))),
    el("div", { className: "thumbs" }, ...s.slices.map((x, k) => {
      const c = el("canvas", { width: 96, height: 96 });
      c.getContext("2d").drawImage(x.bitmap, ...crop(s, x), 0, 0, 96, 96);
      return el("button", { type: "button", "aria-label": `Slice ${x.slice + 1}, ${x.label}`, onclick: () => { state.slice = k; draw(); } }, c);
    })));
}

function draw() {
  const s = state.scans[state.scan], x = s.slices[state.slice], c = $("#picture"), g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(x.bitmap, ...crop(s, x), 0, 0, c.width, c.height);
  if (state.evidence && x.heat) {
    const rows = x.heat.length, cols = x.heat[0].length, h = el("canvas", { width: cols, height: rows }), p = h.getContext("2d"), d = p.createImageData(cols, rows);
    x.heat.flat().forEach((v, i) => d.data.set([255, 170, 60, Math.round(v * 150)], i * 4));
    p.putImageData(d, 0, 0);
    g.drawImage(h, 0, 0, c.width, c.height);
  }
  $("#mark").replaceChildren(el("i", { style: `background:${colour(x.label)}` }), el("span", {}, title(x.label), el("small", { textContent: pct(x.confidence) + " sure" })));
  $("#place").textContent = s.slices_total > 1 ? `Slice ${x.slice + 1} of ${s.slices_total}` : "";
  [...$("#windows").children].forEach((b, k) => b.setAttribute("aria-pressed", k === state.window));
  document.querySelectorAll(".thumbs button").forEach((b, k) => b.setAttribute("aria-current", k === state.slice));
}

function step(d) {
  const k = Math.max(0, Math.min(state.scans[state.scan].slices.length - 1, state.slice + d));
  if (k !== state.slice) { state.slice = k; draw(); }
}
$("#evidence").onchange = e => { state.evidence = e.target.checked; draw(); };
$("#viewer").onkeydown = e => {
  const d = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
  if (d) { e.preventDefault(); step(d); }
};
let wheel = 0;
$(".film").addEventListener("wheel", e => {
  if (state.scans[state.scan].slices.length < 2) return;
  e.preventDefault();
  wheel += e.deltaY;
  if (Math.abs(wheel) > 40) { step(Math.sign(wheel)); wheel = 0; }
}, { passive: false });
$("#back").onclick = () => show("start");

function describe(s) {
  const box = $("#answer");
  if (s.error) return box.replaceChildren(el("div", { className: "found" }, el("div", {}, el("p", { className: "eyebrow", textContent: KIND[s.modality] || "Scan" }), el("h1", { textContent: "Not read" }), el("p", { className: "lead", textContent: s.error }))));
  const a = s.answer, d = s.details, low = x => x.map(v => v.toLowerCase()), also = a.covers.filter(c => c !== a.label);
  const lead = a.label === "Several" ? (a.covers.length ? `This scan runs across ${listed(low(a.covers))}.` : "One picture shows more than one body part.")
    : a.label === "Other" ? "This X-ray does not look like a standard view of one body part. It may show several parts, an unusual position or something else, so a person should look at it."
    : also.length ? `Mostly ${a.label.toLowerCase()}. It also shows ${listed(low(also))}.` : "";
  const tag = {
    agrees: ["ok", "Fits the answer", `The file's own tag, “${s.tag.tag}”, fits this answer.`],
    differs: ["alert", "Does not match", `The file's own tag says “${s.tag.tag}”. The pictures say otherwise. Tags are typed at the scanner and are often wrong.`],
    missing: ["file", "No tag", "The file has no body part tag, so the picture is the only evidence."],
    unknown: ["file", "Not a known part", `The file's own tag, “${s.tag.tag}”, does not name one of the body parts this model knows.`],
    unchecked: ["file", "Not compared", `The file's own tag says “${s.tag.tag}”. It was not compared, because the picture is not a standard view.`],
  }[s.tag.state];
  const facts = el("dl", { className: "facts" });
  const add = (k, v) => { if (v != null && v !== "") facts.append(el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))); };
  add("Scan", KIND[s.modality] + (s.plane !== "unknown" && s.modality !== "XR" ? ", " + s.plane : ""));
  add("Description", s.name);
  add("Images", s.slices_total > 1 ? `${s.slices_total}, ${s.slices.length} checked` : null);
  add("Image size", `${d.columns} × ${d.rows}`);
  add("Pixel spacing", d.pixel_mm ? d.pixel_mm + " mm" : null);
  add("Slice thickness", d.thickness_mm ? d.thickness_mm + " mm" : null);
  add("Scanner", d.manufacturer);
  const top = a.scores[0]?.share || 1;
  box.replaceChildren(
    el("div", { className: "found" },
      el("div", {},
        el("p", { className: "eyebrow", textContent: KIND[s.modality] + (s.plane !== "unknown" && s.modality !== "XR" ? " · " + s.plane : "") + " · answer" }),
        el("h1", { textContent: title(a.label) }), lead ? el("p", { className: "lead", textContent: lead }) : null),
      body(a.label === "Several" ? a.covers : [a.label])),
    el("div", { className: "verdict" + (a.review ? " review" : "") },
      el("div", { className: "verdict-head" }, icon(a.review ? "person" : "ok"),
        el("div", {}, el("b", { textContent: a.review ? "A person should check this one" : "No check needed" }),
          el("span", { textContent: a.label === "Other" ? "Pictures that are not a standard view always go to a person."
            : a.review ? `Below ${pct(a.threshold)} sure, it asks for help instead of guessing.` : `It is sure enough to answer on its own. Below ${pct(a.threshold)} it would ask for a check.` })),
        el("strong", {}, pct(a.confidence), el("small", { textContent: "sure" }))),
      el("div", { className: "meter", role: "img", "aria-label": `${pct(a.confidence)} sure, limit ${pct(a.threshold)}` },
        el("i", { style: `width:${a.confidence * 100}%` }),
        el("span", { style: `left:${a.threshold * 100}%` }, el("em", { textContent: "limit " + pct(a.threshold) })))),
    el("section", {}, el("h2", { textContent: "How the evidence splits" }), el("ul", { className: "scores" }, ...a.scores.map((x, k) =>
      el("li", { className: k ? "" : "lead-score" }, el("span", { textContent: title(x.label) }),
        el("span", { className: "track" }, el("i", { style: `width:${(x.share / top) * 100}%;background:${colour(x.label)}` })), el("em", { textContent: pct(x.share) }))))),
    el("section", { className: "tagcheck " + s.tag.state }, el("h2", { textContent: "What the file says" }),
      el("div", { className: "tagrow" },
        s.tag.tag ? el("span", { className: "tagname" }, icon("tag"), s.tag.tag) : el("span"),
        el("span", { className: "tagstate" }, icon(tag[0]), tag[1])),
      el("p", { textContent: tag[2] })),
    el("details", { className: "more" }, el("summary", { textContent: "Scan details" }), facts));
}

/* Test results */
let loaded;
const pane = { m: null };
async function showResults() {
  if (loaded) return;
  const box = $("#results");
  let data, trust;
  try {
    data = await getResults();
    trust = await fetch("trust.json").then(r => (r.ok ? r.json() : {}));
  } catch {
    resultsData = null;
    return box.replaceChildren(el("p", { className: "problem", textContent: "Could not load the results. Check that the server is still running, then reload the page." }));
  }
  loaded = true;
  const mods = ORDER.filter(m => data[m]?.test);
  const detail = el("section", { className: "detail", id: "detail" });
  const tabs = el("div", { className: "tabs", role: "tablist", "aria-label": "Scan type" });
  const choose = (m, scroll) => {
    pane.m = m;
    for (const b of tabs.children) b.setAttribute("aria-selected", b.dataset.m === m);
    for (const c of document.querySelectorAll(".overview .card")) c.classList.toggle("chosen", c.dataset.m === m);
    detail.replaceChildren(tabs, modality(m, data[m], data.metadata?.[m], trust[m] || []));
    if (scroll) detail.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  tabs.append(...mods.map(m => el("button", { type: "button", role: "tab", textContent: KIND[m], "data-m": m, onclick: () => choose(m) })));

  box.replaceChildren(
    el("div", { className: "results-head" },
      el("p", { className: "eyebrow", textContent: "Tested on patients the models never saw" }),
      el("h1", { textContent: "How well does it work?" }),
      el("p", { className: "sub", textContent: "Each model was scored on scans kept apart from training. It answers most of them on its own, and the ones it is unsure about go to a person." })),
    el("div", { className: "overview" }, ...mods.map(m => overview(m, data[m], () => choose(m, true)))),
    compare(mods, data.metadata || {}),
    detail,
    glossary());
  choose(mods[0]);
}

function overview(m, r, onclick) {
  const t = r.test, rv = t.review, unit = m === "XR" ? "pictures" : "scans";
  return el("button", { type: "button", className: "card", "data-m": m, onclick },
    el("div", { className: "card-head" }, el("h2", { textContent: KIND[m] }), el("span", { className: "quiet small", textContent: `${t.scans} test ${unit}` })),
    el("div", { className: "big" }, el("b", { textContent: pct(named(t)) }), el("span", { textContent: "named correctly" })),
    el("div", { className: "split", role: "img", "aria-label": `${pct(rv.sent_to_review)} sent to a person` },
      el("i", { style: `width:${(1 - rv.sent_to_review) * 100}%` }), el("i", { className: "review" })),
    el("p", { className: "small" }, el("b", { textContent: pct(1 - rv.sent_to_review) }), ` answered on its own, ${pct(rv.accuracy_when_accepted ?? 0)} of them right. `,
      el("b", { textContent: pct(rv.sent_to_review) }), " sent to a person."),
    el("p", { className: "card-foot small" }, `Average F1 ${f2(t.scan_macro_f1)}`, el("span", { className: "quiet", textContent: ` · likely ${f2(t.scan_macro_f1_95[0])} to ${f2(t.scan_macro_f1_95[1])}` }), el("span", { className: "more-link", textContent: "Details" }, icon("next"))));
}

function compare(mods, meta) {
  const groups = mods.filter(m => meta[m]).map(m => {
    const v = meta[m], rows = [
      ["The body part tag", v.tag?.macro_f1 ?? (v.tag_present === 0 ? null : undefined)],
      ["Image size and spacing", v.numbers?.macro_f1],
      ["All file details", v.all?.macro_f1],
      ["The pictures (ours)", v.image_model_same_scans?.macro_f1],
    ].filter(x => x[1] !== undefined);
    return el("div", { className: "cmp" }, el("h3", {}, KIND[m], el("span", { className: "quiet small", textContent: ` · ${v.test_scans} test ${m === "XR" ? "pictures" : "scans"}` })),
      el("ul", {}, ...rows.map(([k, f], i) => el("li", { className: i === rows.length - 1 ? "ours" : "" },
        el("span", { textContent: k }),
        el("span", { className: "track" }, f == null ? el("small", { textContent: "empty in every file" }) : el("i", { style: `width:${f * 100}%` })),
        el("em", { textContent: f == null ? "–" : f2(f) })))));
  });
  if (!groups.length) return null;
  return el("section", { className: "panel compare" },
    el("div", { className: "panel-head" }, el("h2", { textContent: "Reading the picture beats reading the file" }),
      el("p", { className: "quiet", textContent: "Average F1 on the same test scans, when the answer is based on the file's details instead of the pictures. 1.00 is perfect." })),
    el("div", { className: "cmp-grid" }, ...groups));
}

function modality(m, r, meta, trust) {
  const t = r.test, out = r.unseen_collection, ext = r.external, cv = r.cross_validation, hand = t.label_sources.hand || 0, xr = m === "XR";
  const unit = xr ? "pictures" : "slices";
  const parts = Object.entries(t.per_class).sort((a, b) => b[1].f1 - a[1].f1);
  const beyond = [];
  if (ext) {
    beyond.push(stat(pct(ext.accuracy_fair), `right on ${ext.images.toLocaleString()} X-rays from another source, when a neighbouring part counts. ${pct(ext.accuracy_strict)} by that source's own names.`));
    if (ext.teeth) beyond.push(stat(pct(ext.teeth.sent_to_review), `of ${ext.teeth.images} dental X-rays, a part it never learned, went to a person.`));
  }
  if (t.with_corrected_labels) beyond.push(stat(f2(t.with_corrected_labels.macro_f1), `average F1 with ${t.with_corrected_labels.labels_changed} test labels that look wrong corrected.`));
  if (cv) beyond.push(stat(f2(cv.scan_macro_f1), `average F1 per scan over five rounds of cross-validation on ${cv.patients} training patients.`));
  if (out) beyond.push(stat(f2(out.slice_macro_f1), "average F1 per slice with whole data sources left out of training."));
  beyond.push(stat(Math.round(t.ece * 100) + " pts", `average gap between how sure it says it is and how often it is right (ECE ${t.ece.toFixed(3)}).`));

  const figures = [["confusion_scans.png", "Mix-ups", "Each row is the true body part, each column the model's answer. Everything off the diagonal is a mistake."],
    ["calibration.png", "Confidence", "Dots on the dashed line mean the confidence matches how often the model is right."],
    ["failures.png", "Biggest mistakes", "The mistakes the model was most sure about."]];
  const shown = el("figure", {});
  const figTabs = el("div", { className: "chips", role: "group", "aria-label": "Chart" });
  const showFig = i => {
    const [f, , cap] = figures[i];
    shown.replaceChildren(el("img", { src: `/results/${m}/${f}`, alt: cap }), el("figcaption", { textContent: cap }));
    [...figTabs.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
  };
  figTabs.append(...figures.map(([, name], i) => el("button", { type: "button", textContent: name, onclick: () => showFig(i) })));
  showFig(0);

  return el("div", { className: "mod", role: "tabpanel" },
    el("div", { className: "mod-grid" },
      el("section", { className: "panel" },
        el("div", { className: "panel-head" }, el("h2", { textContent: "F1 for each body part" }),
          el("p", { className: "quiet small", textContent: `On ${xr ? t.images + " test pictures" : t.images + " test slices"} from ${t.patients} patients. Short bars rest on few examples.` })),
        el("ul", { className: "parts" }, ...parts.map(([k, v]) =>
          el("li", {}, el("span", { textContent: k }), el("span", { className: "track" }, el("i", { style: `width:${v.f1 * 100}%;background:${colour(k)}` })),
            el("em", { textContent: f2(v.f1) }), el("span", { className: "quiet small", textContent: `${v.images} ${unit}` }))))),
      el("section", { className: "panel" },
        el("div", { className: "panel-head" }, el("h2", { textContent: "Beyond the test set" })),
        el("ul", { className: "stats" }, ...beyond))),
    trust.length ? el("section", { className: "panel" },
      el("div", { className: "panel-head" }, el("h2", { textContent: "Where not to trust it" }),
        el("p", { className: "quiet small", textContent: "Known weak spots, found while testing." })),
      el("ul", { className: "trust" }, ...trust.map(x => el("li", {}, icon("alert"), el("span", { textContent: x }))))) : null,
    el("section", { className: "panel charts" },
      el("div", { className: "panel-head row-head" }, el("h2", { textContent: "Charts" }), figTabs), shown),
    el("p", { className: "quiet small labels-note", textContent: t.label_note ? t.label_note : hand === t.images ? "Test labels were made by a team member, not by a radiologist." : hand ? `Test labels: ${hand} slices by a team member, ${t.images - hand} by an AI assistant, none by a radiologist.` : "Test labels were made by an AI assistant, not by a radiologist." }));
}

function stat(value, text) {
  return el("li", {}, el("b", { textContent: value }), el("span", { textContent: text }));
}

function glossary() {
  const items = [["Named correctly", "The share of test scans where the model's answer matched the label."],
    ["Average F1", "Balances missed and wrong answers for each body part, then averages over the parts, so rare parts count as much as common ones. 1.00 is perfect. The likely range comes from resampling the test patients."],
    ["Sent to a person", "Answers below the confidence limit are not trusted on their own. The limit was set on training or validation patients, never on the test set."],
    ["Confidence gap (ECE)", "How far the model's stated confidence is from how often it is right. 0 would mean a 90% sure answer is right exactly 90% of the time."]];
  return el("details", { className: "glossary panel" }, el("summary", { textContent: "What do these numbers mean?" }),
    el("dl", {}, ...items.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v })))));
}
route();
