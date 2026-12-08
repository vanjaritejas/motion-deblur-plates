import { checkPlate, normalise } from "./plate_format.js";

const $ = (id) => document.getElementById(id);
const MAX_SIDE = 1024; // keeps the FFTs fast on phone photos

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
let jobId = 0, busy = false, queued = false;

let source = null;  // full ImageData after resize
let work = null;    // ImageData actually deblurred (source or a crop)
let result = null;  // deblurred ImageData
let manual = false, cropMode = false, scrollToResult = false;

// ---------------------------------------------------------------- status
function status(msg, err = false) { $("status").textContent = msg; $("status").className = err ? "err" : ""; }
function enable(on) { ["len", "ang", "str", "crop", "auto", "dl"].forEach((id) => ($(id).disabled = !on)); }

// ---------------------------------------------------------------- loading
async function loadBlob(blob) {
  let bmp;
  try { bmp = await createImageBitmap(blob); }
  catch { status("That file could not be read as an image.", true); return; }
  const s = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const w = Math.max(8, Math.round(bmp.width * s)), h = Math.max(8, Math.round(bmp.height * s));
  const cv = new OffscreenCanvas(w, h), ctx = cv.getContext("2d");
  ctx.drawImage(bmp, 0, 0, w, h);
  source = ctx.getImageData(0, 0, w, h);
  work = source; manual = false; setCropMode(false);
  scrollToResult = innerWidth < 880;  // on phones the result sits below the controls
  $("uncrop").disabled = true;
  run();
}

$("drop").onclick = () => $("file").click();
$("drop").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } };
$("file").onchange = (e) => e.target.files[0] && loadBlob(e.target.files[0]);
["dragover", "dragenter"].forEach((t) => $("drop").addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach((t) => $("drop").addEventListener(t, (e) => { e.preventDefault(); $("drop").classList.remove("over"); }));
$("drop").addEventListener("drop", (e) => e.dataTransfer.files[0] && loadBlob(e.dataTransfer.files[0]));
document.addEventListener("paste", (e) => { const f = [...e.clipboardData.files][0]; if (f) loadBlob(f); });
document.querySelectorAll("[data-sample]").forEach((b) => (b.onclick = async () => {
  const r = await fetch("samples/" + b.dataset.sample);
  loadBlob(await r.blob());
}));

// ---------------------------------------------------------------- deblur
function run() {
  if (!work) return;
  if (busy) { queued = true; return; }
  busy = true;
  status("Removing blur…");
  const opts = manual
    ? { length: +$("len").value, angle: +$("ang").value, strength: 10 ** +$("str").value }
    : {};
  const buf = work.data.slice().buffer;
  worker.postMessage({ id: ++jobId, width: work.width, height: work.height, buffer: buf, opts }, [buf]);
}

worker.onmessage = (e) => {
  busy = false;
  const r = e.data;
  if (r.error) { status("Error: " + r.error, true); }
  else {
    result = new ImageData(new Uint8ClampedArray(r.buffer), r.width, r.height);
    draw();
    if (scrollToResult) { scrollToResult = false; $("stage").scrollIntoView({ behavior: "smooth", block: "start" }); }
    $("len").value = r.length; $("ang").value = r.angle; $("str").value = Math.log10(r.strength);
    $("lenV").textContent = r.length; $("angV").textContent = r.angle; $("strV").textContent = r.strength.toFixed(4);
    enable(true);
    status(manual
      ? `Manual settings applied (${r.ms} ms).`
      : `Detected blur: ${r.length}px at ${r.angle}° (${r.ms} ms). If letters still look smeared, adjust the sliders or select just the plate.`);
    if (!queued) readPlates();
  }
  if (queued) { queued = false; run(); }
};

function draw() {
  $("empty").hidden = true; $("cmp").hidden = false;
  for (const [id, img] of [["inCv", work], ["outCv", result]]) {
    const cv = $(id); cv.width = img.width; cv.height = img.height;
    cv.getContext("2d").putImageData(img, 0, 0);
  }
}

// ---------------------------------------------------------------- sliders
["len", "ang", "str"].forEach((id) => $(id).addEventListener("input", () => {
  manual = true;
  $("lenV").textContent = $("len").value; $("angV").textContent = $("ang").value;
  $("strV").textContent = (10 ** +$("str").value).toFixed(4);
  clearTimeout(run.t); run.t = setTimeout(run, 150);
}));
$("auto").onclick = () => { manual = false; run(); };
$("dl").onclick = () => {
  const cv = document.createElement("canvas"); cv.width = result.width; cv.height = result.height;
  cv.getContext("2d").putImageData(result, 0, 0);
  cv.toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "deblurred.png"; a.click(); });
};

// ---------------------------------------------------------------- compare slider
let split = 50;
function setSplit(p) {
  split = Math.max(0, Math.min(100, p));
  $("outCv").style.clipPath = `inset(0 0 0 ${split}%)`;
  $("handle").style.left = split + "%";
}
function pct(e) { const r = $("cmp").getBoundingClientRect(); return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height, r }; }

let dragging = false, cropStart = null;
$("cmp").addEventListener("pointerdown", (e) => {
  $("cmp").setPointerCapture(e.pointerId);
  if (cropMode) { cropStart = pct(e); updateCropBox(cropStart, cropStart); }
  else { dragging = true; setSplit(pct(e).x * 100); }
});
$("cmp").addEventListener("pointermove", (e) => {
  if (cropMode && cropStart) updateCropBox(cropStart, pct(e));
  else if (dragging) setSplit(pct(e).x * 100);
});
$("cmp").addEventListener("pointerup", (e) => {
  dragging = false;
  if (cropMode && cropStart) { applyCrop(cropStart, pct(e)); cropStart = null; }
});

// ---------------------------------------------------------------- crop
function setCropMode(on) {
  cropMode = on;
  $("stage").classList.toggle("cropping", on);
  $("crop").textContent = on ? "Cancel" : "Select plate";
  $("cropbox").hidden = true;
  if (on) status("Drag a box around the number plate.");
}
$("crop").onclick = () => setCropMode(!cropMode);
$("uncrop").onclick = () => { work = source; $("uncrop").disabled = true; setCropMode(false); manual = false; run(); };

function box(a, b) {
  const c = (v) => Math.max(0, Math.min(1, v));
  return { x0: c(Math.min(a.x, b.x)), y0: c(Math.min(a.y, b.y)), x1: c(Math.max(a.x, b.x)), y1: c(Math.max(a.y, b.y)) };
}
function updateCropBox(a, b) {
  const k = box(a, b), s = $("cropbox").style;
  $("cropbox").hidden = false;
  s.left = k.x0 * 100 + "%"; s.top = k.y0 * 100 + "%";
  s.width = (k.x1 - k.x0) * 100 + "%"; s.height = (k.y1 - k.y0) * 100 + "%";
}
function applyCrop(a, b) {
  const k = box(a, b);
  const x = Math.round(k.x0 * work.width), y = Math.round(k.y0 * work.height);
  const w = Math.round((k.x1 - k.x0) * work.width), h = Math.round((k.y1 - k.y0) * work.height);
  setCropMode(false);
  if (w < 24 || h < 12) { status("That selection is too small. Drag a bigger box around the plate."); return; }
  const cv = new OffscreenCanvas(work.width, work.height), ctx = cv.getContext("2d");
  ctx.putImageData(work, 0, 0);
  work = ctx.getImageData(x, y, w, h);
  $("uncrop").disabled = false; manual = false;
  run();
}

// ---------------------------------------------------------------- OCR
let ocrWorker = null, ocrJob = 0;
async function getOcr() {
  if (!ocrWorker) {
    if (!window.Tesseract) throw new Error("OCR library did not load");
    ocrWorker = Tesseract.createWorker("eng").then(async (w) => {
      await w.setParameters({
        tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
        tessedit_pageseg_mode: "6", // uniform block of text (sparse mode 11 misses plates)
      });
      return w;
    });
  }
  return ocrWorker;
}

// upscale small images 2x for Tesseract; `filter` is a canvas CSS filter
function ocrCanvas(img, filter) {
  const src = new OffscreenCanvas(img.width, img.height);
  src.getContext("2d").putImageData(img, 0, 0);
  const s = img.width < 900 ? 2 : 1;
  const cv = document.createElement("canvas"); cv.width = img.width * s; cv.height = img.height * s;
  const ctx = cv.getContext("2d");
  ctx.filter = filter;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, cv.width, cv.height);
  return cv;
}

// Tried in order until one gives a reading that fits the plate format.
// The softened pass helps on heavily deblurred plates, where leftover
// ringing breaks the letter shapes Tesseract expects.
const ATTEMPTS = [
  ["grayscale(1)", "6"],                       // block of text
  ["grayscale(1)", "7"],                       // single line (tight plate crops)
  ["grayscale(1) blur(1px) contrast(1.4)", "6"],
];

async function readOne(img) {
  const w = await getOcr();
  let best = { text: "", conf: 0 };
  for (const [filter, psm] of ATTEMPTS) {
    const r = await readWith(w, ocrCanvas(img, filter), psm);
    if (r.valid) return r;
    if (!best.text && r.text) best = r;
  }
  return best;
}

async function readWith(w, cv, psm) {
  await w.setParameters({ tessedit_pageseg_mode: psm });
  const { data } = await w.recognize(cv);
  // join words on the same line, then pick the most plate-like line
  const lines = (data.lines || []).map((l) => ({ text: normalise(l.text), conf: l.confidence / 100 }));
  const words = (data.words || []).map((wd) => ({ text: normalise(wd.text), conf: wd.confidence / 100 }));
  const cands = [...lines, ...words, { text: normalise(data.text || ""), conf: (data.confidence || 0) / 100 }]
    .filter((c) => c.text.length >= 4 && c.text.length <= 14);
  let best = null;
  for (const c of cands) {
    const f = checkPlate(c.text);
    const score = (f.valid ? 2 : 0) + c.conf - (f.valid ? f.cost * 0.1 : 0) + Math.min(c.text.length, 10) / 20;
    if (!best || score > best.score) best = { ...c, f, score };
  }
  if (!best) return { text: "", conf: 0 };
  return { text: best.f.text, ocrText: best.text, conf: best.conf, valid: best.f.valid, corrected: best.f.corrected };
}

function showRead(el, r, isBest) {
  const t = el.querySelector(".txt");
  t.textContent = r.text || "no plate text found";
  t.className = "txt" + (r.text ? "" : " none");
  let meta = "";
  if (r.text) {
    meta = `confidence ${Math.round(r.conf * 100)}%`;
    if (r.corrected) meta += ` · fixed to plate format (OCR read ${r.ocrText})`;
    else if (r.valid) meta += " · matches plate format";
    else meta += " · does not match plate format";
    if (isBest) meta += " · best reading";
    if (r.conf < 0.5) meta = "⚠ low confidence, check the image yourself · " + meta;
  }
  el.querySelector(".meta").textContent = meta;
  el.classList.toggle("best", !!isBest && !!r.text);
}

async function readPlates() {
  const job = ++ocrJob;
  $("reads").hidden = false; $("ocrNote").hidden = false;
  for (const id of ["readIn", "readOut"]) {
    const el = $(id); el.classList.remove("best");
    el.querySelector(".txt").textContent = "reading…"; el.querySelector(".txt").className = "txt none";
    el.querySelector(".meta").textContent = "";
  }
  try {
    const a = await readOne(work);
    if (job !== ocrJob) return;
    const b = await readOne(result);
    if (job !== ocrJob) return;
    const key = (r) => [r.text ? 1 : 0, r.valid ? 1 : 0, r.conf];
    const ka = key(a), kb = key(b);
    const outBest = kb[0] > ka[0] || (kb[0] === ka[0] && (kb[1] > ka[1] || (kb[1] === ka[1] && kb[2] >= ka[2])));
    showRead($("readIn"), a, !outBest);
    showRead($("readOut"), b, outBest);
  } catch (err) {
    if (job !== ocrJob) return;
    for (const id of ["readIn", "readOut"]) {
      $(id).querySelector(".txt").textContent = "OCR unavailable";
      $(id).querySelector(".meta").textContent = String(err.message || err);
    }
  }
}
