const $ = (s, root = document) => root.querySelector(s);
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k.includes("-") || k === "role" || k === "style" ? e.setAttribute(k, v) : (e[k] = v);
  e.append(...kids.filter(k => k != null));
  return e;
}
const pct = x => Math.round(x * 100) + "%";
const colour = label => `var(--${label}, var(--Several))`;
const title = label => ({ Several: "Several parts", Other: "Not a standard view" }[label] || label);
const listed = a => (a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a.at(-1));
const KIND = { CT: "CT", MR: "MRI", XR: "X-ray" };
const WINDOWS = ["Lung", "Soft tissue", "Bone"];
const state = { scans: [], scan: 0, slice: 0, window: 1, evidence: false };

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

let waiting = null; // pictures that were sent before their kind was chosen
async function upload(files) {
  files = [...files].filter(f => !f.name.startsWith("."));
  if (!files.length) return;
  waiting = null;
  const form = new FormData();
  for (const f of files) form.append("files", f, f.webkitRelativePath || f.name);
  form.append("picture_type", $("#kind").value);
  await send("/api/scans", form, files.length === 1 ? "Reading " + files[0].name : `Reading ${files.length} files`);
  if (!$("#kind").value && !$("#start").hidden) { waiting = files; $("#kind").focus(); }
}
$("#kind").onchange = () => { if (waiting && $("#kind").value) upload(waiting); };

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
const SPOT = { Head: [100, 36], Neck: [104, 79], Thorax: [80, 128], Spine: [100, 160], Abdomen: [84, 192], Extremity: [124, 330] };
fetch("/api/samples").then(r => r.json()).then(list => {
  const plate = $("#plate"), figure = body(), leaders = el("div");
  const light = part => figure.querySelectorAll("g").forEach(g => g.classList.toggle("on", g.dataset.part === part));
  const buttons = list.map(s => {
    const b = el("button", { type: "button", onclick: () => send("/api/samples/" + s.id, null, "Reading the sample scan") },
      el("img", { src: "/samples/" + s.thumb, alt: "" }), el("b", { textContent: s.title }), s.note);
    b.onmouseenter = b.onfocus = () => light(s.part);
    b.onmouseleave = b.onblur = () => light();
    return b;
  });
  $("#samples").replaceChildren(...buttons.map(b => el("li", {}, b)));
  plate.append(figure, leaders);
  plate.hidden = !list.length;
  new ResizeObserver(() => {
    const p = plate.getBoundingClientRect(), f = figure.getBoundingClientRect(), k = f.height / 448;
    leaders.innerHTML = `<svg class="leaders" aria-hidden="true">${buttons.map((b, i) => {
      const r = $("img", b).getBoundingClientRect(), [x, y] = SPOT[list[i].part], left = r.left < f.left;
      const x1 = (left ? r.right + 6 : r.left - 6) - p.left, y1 = r.top + r.height / 2 - p.top, x2 = f.left - p.left + (x - 20) * k, y2 = f.top - p.top + (y - 4) * k;
      return `<path fill="none" d="M${x1} ${y1}h${left ? 14 : -14}L${x2} ${y2}"/><circle cx="${x2}" cy="${y2}" r="3"/>`;
    }).join("")}</svg>`;
  }).observe(plate);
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
  show("reading");
  pick(0);
  $("#viewer").focus({ preventScroll: true });
}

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
  $("#mark").replaceChildren(x.label, el("small", { textContent: pct(x.confidence) + " sure" }));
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
  if (s.error) return box.replaceChildren(el("div", {}, el("h1", { textContent: "Not read" }), el("p", { className: "lead", textContent: s.error })));
  const a = s.answer, d = s.details, low = x => x.map(v => v.toLowerCase()), also = a.covers.filter(c => c !== a.label);
  const lead = a.label === "Several" ? (a.covers.length ? `This scan runs across ${listed(low(a.covers))}.` : "One picture shows more than one body part.")
    : a.label === "Other" ? "This X-ray does not look like a standard view of one body part. It may show several parts, an unusual position or something else, so a person should look at it."
    : also.length ? `Mostly ${a.label.toLowerCase()}. It also shows ${listed(low(also))}.` : "";
  const tag = {
    agrees: `The file's own tag, “${s.tag.tag}”, fits this answer.`,
    differs: `The file's own tag says “${s.tag.tag}”, which does not match. Tags are typed at the scanner and are often wrong.`,
    missing: "The file has no body part tag, so the picture is the only evidence.",
    unknown: `The file's own tag, “${s.tag.tag}”, does not name one of the body parts this model knows.`,
    unchecked: `The file's own tag says “${s.tag.tag}”. It was not compared, because the picture is not a standard view.`,
  }[s.tag.state];
  const facts = el("dl", { className: "facts" });
  const add = (k, v) => { if (v != null && v !== "") facts.append(el("dt", { textContent: k }), el("dd", { textContent: v })); };
  add("Scan", KIND[s.modality] + (s.plane !== "unknown" && s.modality !== "XR" ? ", " + s.plane : ""));
  add("Description", s.name);
  add("Images", s.slices_total > 1 ? `${s.slices_total}, ${s.slices.length} checked` : null);
  add("Image size", `${d.columns} × ${d.rows}`);
  add("Pixel spacing", d.pixel_mm ? d.pixel_mm + " mm" : null);
  add("Slice thickness", d.thickness_mm ? d.thickness_mm + " mm" : null);
  add("Scanner", d.manufacturer);
  box.replaceChildren(
    el("div", { className: "found" }, el("div", {}, el("h1", { textContent: title(a.label) }), lead ? el("p", { className: "lead", textContent: lead }) : null),
      body(a.label === "Several" ? a.covers : [a.label])),
    el("div", { className: "verdict" + (a.review ? " review" : "") },
      el("b", { textContent: a.review ? "A person should check this one" : "No check needed" }),
      el("div", { className: "meter" }, el("i", { style: `width:${a.confidence * 100}%` }), el("span", { style: `left:${a.threshold * 100}%` })),
      a.label === "Other" ? "Pictures that are not a standard view always go to a person."
      : a.review ? `The model is ${pct(a.confidence)} sure. Below ${pct(a.threshold)} it asks for help instead of guessing.` : `The model is ${pct(a.confidence)} sure. Below ${pct(a.threshold)} it would ask for a check.`),
    el("section", {}, el("h2", { textContent: "How the evidence splits" }), el("ul", { className: "scores" }, ...a.scores.map(x =>
      el("li", {}, x.label, el("span", {}, el("i", { style: `width:${x.share * 100}%` })), el("em", { textContent: pct(x.share) }))))),
    el("section", {}, el("h2", { textContent: "What the file says" }), el("p", { textContent: tag })),
    el("section", {}, el("h2", { textContent: "Scan details" }), facts));
}

/* Test results */
let loaded;
async function showResults() {
  if (loaded) return;
  const box = $("#results");
  let data, trust;
  try {
    data = await (await fetch("/api/results")).json();
    trust = await fetch("trust.json").then(r => (r.ok ? r.json() : {}));
  } catch {
    return box.replaceChildren(el("p", { className: "problem", textContent: "Could not load the results. Check that the server is still running, then reload the page." }));
  }
  loaded = true;
  box.replaceChildren(
    el("div", { className: "results-head" }, el("h1", { textContent: "How often is it right?" }),
      el("p", { textContent: "These scores come from patients the models never saw. F1 balances missed and wrong answers, and the average counts every body part equally, so rare ones matter as much as common ones. 1.00 is perfect." })),
    ...["XR", "CT", "MR"].filter(m => data[m]?.test).map(m => modality(m, data[m], data.metadata?.[m], trust[m] || [])));
}

function modality(m, r, meta, trust) {
  const t = r.test, out = r.unseen_collection, ext = r.external, f2 = x => x.toFixed(2), hand = t.label_sources.hand || 0;
  const xr = m === "XR", unit = xr ? "pictures" : "scans";
  const img = (f, cap) => el("figure", {}, el("img", { src: `/results/${m}/${f}`, alt: cap, loading: "lazy" }), el("figcaption", { textContent: cap }));
  const big = (v, text) => el("div", {}, el("b", { textContent: v }), el("span", { textContent: text }));
  const rows = meta && [["The body part tag", meta.tag], ["Image size, spacing and thickness", meta.numbers], ["All file details and the description", meta.all], ["The pictures", meta.image_model_same_scans]].filter(x => x[1]);
  return el("section", { className: "mod" },
    el("div", { className: "headline" }, el("h2", { textContent: KIND[m] }),
      big(f2(t.scan_macro_f1), `average F1 per ${xr ? "picture" : "scan"}, on ${t.scans} ${unit}. Likely between ${f2(t.scan_macro_f1_95[0])} and ${f2(t.scan_macro_f1_95[1])}`),
      xr ? null : big(f2(t.slice_macro_f1), `average F1 per slice, on ${t.images} slices`),
      out ? big(f2(out.slice_macro_f1), "average F1 per slice on data sources left out of training") : null,
      ext ? big(pct(ext.accuracy_fair), `right on ${ext.images} X-rays from a source never used in training, when a neighbouring part counts. ${pct(ext.accuracy_strict)} with that source's own names`) : null,
      big(pct(t.review.sent_to_review), `of test ${unit} sent to a person. The rest were right ${pct(t.review.accuracy_when_accepted ?? 0)} of the time`)),
    el("div", { className: "pair" },
      el("div", {}, el("h3", { textContent: "F1 for each body part" }), el("ul", { className: "parts" }, ...Object.entries(t.per_class).map(([k, v]) =>
        el("li", {}, k, el("span", { className: "track" }, el("i", { style: `width:${v.f1 * 100}%` })), el("em", { textContent: f2(v.f1) }), el("span", { className: "quiet small", textContent: `${v.images} ${xr ? "pictures" : "slices"}` }))))),
      rows ? el("div", {}, el("h3", { textContent: "Could the file's details do the job alone?" }),
        el("table", {}, el("thead", {}, el("tr", {}, ...["Answer based on", "F1", "Correct"].map(x => el("th", { textContent: x })))),
          el("tbody", {}, ...rows.map(([k, v]) => el("tr", {}, el("td", { textContent: k }), el("td", { textContent: f2(v.macro_f1) }), el("td", { textContent: pct(v.accuracy) }))))),
        el("p", { className: "quiet small", textContent: `Compared on the same ${meta.test_scans} test ${unit} that came as DICOM files.` })) : null),
    trust.length ? el("div", {}, el("h3", { textContent: "Where not to trust it" }), el("ul", { className: "trust" }, ...trust.map(x => el("li", { textContent: x })))) : null,
    el("div", { className: "pair" }, img("confusion_scans.png", "Each row is the true body part, each column the model's answer"), img("calibration.png", "Dots on the dashed line mean the confidence matches how often the model is right")),
    img("failures.png", "The mistakes the model was most sure about"),
    el("p", { className: "quiet small", textContent: t.label_note ? t.label_note : hand === t.images ? "Test labels were made by a team member, not by a radiologist." : hand ? `Test labels: ${hand} slices by a team member, ${t.images - hand} by an AI assistant, none by a radiologist.` : "Test labels were made by an AI assistant, not by a radiologist." }));
}
route();
