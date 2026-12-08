// Indian number-plate format check and repair: a port of deblur/plate_format.py.
// Format SS DD LLL NNNN; repairs look-alike characters and trims edge ghosts.

const STATE_CODES = new Set(("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP " +
  "MZ NL OD OR PB PY RJ SK TN TR TS UK UP WB").split(" "));
const LETTER_FOR_DIGIT = { 0: "O", 1: "I", 2: "Z", 3: "J", 4: "A", 5: "S", 6: "G", 7: "T", 8: "B" };
const DIGIT_FOR_LETTER = { O: "0", D: "0", Q: "0", U: "0", I: "1", L: "1", Z: "2", J: "3", A: "4",
  S: "5", G: "6", T: "7", B: "8" };
const SIMILAR = new Set(["CG", "OD", "OQ", "DQ", "UJ", "IL", "IJ", "MN", "VY", "PR", "EF", "KX"]
  .flatMap((p) => [p, p[1] + p[0]]));
const SWAP = 0.6, TRIM = 0.35, MAX_TRIM = 2, MAX_COST = 1.5;

const isLetter = (c) => c >= "A" && c <= "Z";
const isDigit = (c) => c >= "0" && c <= "9";
const asLetter = (c) => (isLetter(c) ? [c, 0] : c in LETTER_FOR_DIGIT ? [LETTER_FOR_DIGIT[c], SWAP] : null);
const asDigit = (c) => (isDigit(c) ? [c, 0] : c in DIGIT_FOR_LETTER ? [DIGIT_FOR_LETTER[c], SWAP] : null);

function state(s) {
  let letters = "", cost = 0;
  for (const c of s) { const r = asLetter(c); if (!r) return null; letters += r[0]; cost += r[1]; }
  if (STATE_CODES.has(letters)) return [letters, cost];
  let best = null;
  for (const code of STATE_CODES) {
    const diff = [...letters].map((a, i) => [a, code[i]]).filter(([a, b]) => a !== b);
    if (!diff.length || diff.length > 2 || !diff.every(([a, b]) => SIMILAR.has(a + b))) continue;
    const cand = [code, cost + SWAP * diff.length];
    if (!best || cand[1] < best[1]) best = cand;
  }
  return best;
}

function parse(s) {
  let best = null;
  for (const nd of [2, 1]) for (const nl of [0, 1, 2, 3]) {
    if (2 + nd + nl + 4 !== s.length) continue;
    const st = state(s.slice(0, 2));
    if (!st) continue;
    let [out, cost] = st, ok = true;
    const slots = [...Array(nd).fill(asDigit), ...Array(nl).fill(asLetter), ...Array(4).fill(asDigit)];
    for (let i = 0; i < slots.length; i++) {
      const r = slots[i](s[2 + i]);
      if (!r) { ok = false; break; }
      out += r[0]; cost += r[1];
    }
    if (ok && (!best || cost < best[1])) best = [out, cost];
  }
  return best;
}

// text: normalised OCR reading (A-Z, 0-9). Returns {text, valid, corrected, cost}.
export function checkPlate(text) {
  let best = null;
  for (let a = 0; a <= MAX_TRIM; a++) for (let b = 0; b <= MAX_TRIM; b++) {
    const r = parse(text.slice(a, text.length - b));
    if (!r) continue;
    const cost = r[1] + TRIM * (a + b);
    if (!best || cost < best[1]) best = [r[0], cost];
  }
  if (!best || best[1] > MAX_COST) return { text, valid: false, corrected: false, cost: Infinity };
  return { text: best[0], valid: true, corrected: best[0] !== text, cost: Math.round(best[1] * 100) / 100 };
}

const HOMOGLYPHS = { "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
  "С": "C", "Т": "T", "Х": "X", "У": "Y" };
export const normalise = (s) =>
  [...s.toUpperCase()].map((c) => HOMOGLYPHS[c] || c).join("").replace(/[^A-Z0-9]/g, "");
