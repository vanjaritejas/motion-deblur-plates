// Motion-blur removal in the browser: a JavaScript port of deblur/core.py.
//
//   estimateMotion(img)            blind (length, angle) via the 2-D cepstrum
//   deconvolve(img, L, A, k)       Laplacian-regularised Wiener (CLS) filter
//   deblur(img, opts)              estimate -> deconvolve -> bilateral clean-up
//
// `img` is {width, height, data: Uint8ClampedArray RGBA} (an ImageData shape).
// FFTs are radix-2, so arrays are padded to powers of two; deconvolution pads
// by mirror reflection, which also handles the image borders.

// ---------------------------------------------------------------- FFT ----
function fft1d(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (2 * Math.PI / len) * (inverse ? 1 : -1);
    const wr = Math.cos(ang), wi = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < half; k++) {
        const a = i + k, b = a + half;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

// in-place 2-D FFT of an H x W (both powers of two) complex array
function fft2d(re, im, H, W, inverse) {
  const rr = new Float64Array(W), ri = new Float64Array(W);
  for (let y = 0; y < H; y++) {
    const o = y * W;
    for (let x = 0; x < W; x++) { rr[x] = re[o + x]; ri[x] = im[o + x]; }
    fft1d(rr, ri, inverse);
    for (let x = 0; x < W; x++) { re[o + x] = rr[x]; im[o + x] = ri[x]; }
  }
  const cr = new Float64Array(H), ci = new Float64Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { cr[y] = re[y * W + x]; ci[y] = im[y * W + x]; }
    fft1d(cr, ci, inverse);
    for (let y = 0; y < H; y++) { re[y * W + x] = cr[y]; im[y * W + x] = ci[y]; }
  }
}

const pow2 = (n) => 1 << Math.ceil(Math.log2(Math.max(2, n)));
// mirror index, OpenCV BORDER_REFLECT style ("cba|abc|cba"), any distance
function reflect(i, n) {
  const p = 2 * n;
  i = ((i % p) + p) % p;
  return i < n ? i : p - 1 - i;
}

// ---------------------------------------------------------------- PSF ----
export function motionPsf(length, angle, size) {
  length = Math.max(1, length);
  if (!size) size = Math.max(3, Math.ceil(length) | 1);
  const k = new Float64Array(size * size);
  const c = (size - 1) / 2, th = angle * Math.PI / 180;
  const dx = Math.cos(th), dy = -Math.sin(th);
  const n = Math.floor(length * 8) + 1;
  for (let s = 0; s < n; s++) {
    const t = n === 1 ? 0 : -(length - 1) / 2 + (length - 1) * s / (n - 1);
    const x = c + t * dx, y = c + t * dy;
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    const pts = [[x0, y0, (1 - fx) * (1 - fy)], [x0 + 1, y0, fx * (1 - fy)],
                 [x0, y0 + 1, (1 - fx) * fy], [x0 + 1, y0 + 1, fx * fy]];
    for (const [xx, yy, w] of pts) if (xx >= 0 && xx < size && yy >= 0 && yy < size) k[yy * size + xx] += w;
  }
  let sum = 0; for (const v of k) sum += v;
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return { k, size };
}

// kernel (centred) -> transfer function on an H x W grid
function psf2otf(psf, H, W) {
  const re = new Float64Array(H * W), im = new Float64Array(H * W);
  const { k, size } = psf, h = size >> 1;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const yy = ((y - h) % H + H) % H, xx = ((x - h) % W + W) % W;
      re[yy * W + xx] += k[y * size + x];
    }
  fft2d(re, im, H, W, false);
  return { re, im };
}

// ---------------------------------------------------- blur estimation ----
function toGray(img) {
  const { width: w, height: h, data } = img, g = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) g[i] = (0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2]) / 255;
  return g;
}

function gaussianBlur(a, H, W, sigma) {
  const r = Math.ceil(sigma * 4), ker = [];
  let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); ker.push(v); s += v; }
  for (let i = 0; i < ker.length; i++) ker[i] /= s;
  const tmp = new Float64Array(H * W), out = new Float64Array(H * W);
  const r101 = (i, n) => { // BORDER_REFLECT_101
    if (n === 1) return 0;
    const p = 2 * n - 2; i = ((i % p) + p) % p; return i < n ? i : p - i;
  };
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let v = 0;
      for (let k = -r; k <= r; k++) v += ker[k + r] * a[y * W + r101(x + k, W)];
      tmp[y * W + x] = v;
    }
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      let v = 0;
      for (let k = -r; k <= r; k++) v += ker[k + r] * tmp[r101(y + k, H) * W + x];
      out[y * W + x] = v;
    }
  return out;
}

// 2-D cepstrum, fftshifted, on a P x Q grid
function cepstrum(g, h, w) {
  const P = pow2(h), Q = pow2(w);
  let mean = 0; for (const v of g) mean += v; mean /= g.length;
  const re = new Float64Array(P * Q), im = new Float64Array(P * Q);
  const hy = (i) => (h === 1 ? 1 : 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (h - 1)));
  const hx = (i) => (w === 1 ? 1 : 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (w - 1)));
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) re[y * Q + x] = (g[y * w + x] - mean) * hy(y) * hx(x);
  fft2d(re, im, P, Q, false);
  for (let i = 0; i < P * Q; i++) { re[i] = Math.log(Math.hypot(re[i], im[i]) + 1e-3); im[i] = 0; }
  fft2d(re, im, P, Q, true);
  const out = new Float64Array(P * Q); // fftshift
  for (let y = 0; y < P; y++) for (let x = 0; x < Q; x++)
    out[((y + P / 2) % P) * Q + ((x + Q / 2) % Q)] = re[y * Q + x];
  return { c: out, P, Q };
}

export function estimateMotion(img, maxLen = 90) {
  const { width: w, height: h } = img;
  const g = toGray(img);
  const { c: raw, P, Q } = cepstrum(g, h, w);
  const blur = gaussianBlur(raw, P, Q, 3);
  const full = new Float64Array(P * Q);
  for (let i = 0; i < full.length; i++) full[i] = raw[i] - blur[i];
  const cy = P / 2, cx = Q / 2;
  const lim = Math.min(maxLen, Math.min(h, w) / 2 - 2);
  let best = Infinity, by = cy, bx = cx;
  for (let y = cy; y < P; y++) for (let x = 0; x < Q; x++) {
    if (y === cy && x < cx) continue; // half plane (cepstrum is symmetric)
    const r = Math.hypot(y - cy, x - cx);
    if (r < 3 || r > lim) continue;
    if (full[y * Q + x] < best) { best = full[y * Q + x]; by = y; bx = x; }
  }
  // sub-pixel refinement: centroid of the dip in a 5x5 neighbourhood
  const patch = [];
  for (let y = Math.max(by - 2, 0); y < Math.min(by + 3, P); y++)
    for (let x = Math.max(bx - 2, 0); x < Math.min(bx + 3, Q); x++) patch.push([y, x, -full[y * Q + x]]);
  const vals = patch.map((p) => p[2]).sort((a, b) => a - b);
  const med = vals.length % 2 ? vals[(vals.length - 1) / 2] : (vals[vals.length / 2 - 1] + vals[vals.length / 2]) / 2;
  let sw = 0, sy = 0, sx = 0;
  for (const [y, x, v] of patch) { const wt = Math.max(0, v - med); sw += wt; sy += wt * y; sx += wt * x; }
  let fy = by, fx = bx;
  if (sw > 0) { fy = sy / sw; fx = sx / sw; }
  const dx = fx - cx, dy = fy - cy;
  const length = Math.hypot(dx, dy) + 1;
  let angle = ((Math.atan2(-dy, dx) * 180 / Math.PI) % 180 + 180) % 180;
  if (angle >= 179.5) angle -= 180;
  return { length: Math.round(length * 10) / 10, angle: Math.round(angle * 10) / 10 };
}

// ------------------------------------------------------ deconvolution ----
export const autoStrength = (L) => Math.min(0.3, Math.max(0.003, 0.004 * (L / 10) ** 2));

export function deconvolve(img, length, angle, strength = 0.01) {
  const { width: w, height: h, data } = img;
  const psf = motionPsf(length, angle);
  const pad = psf.size * 2;
  const H = pow2(h + 2 * pad), W = pow2(w + 2 * pad);
  const oy = Math.floor((H - h) / 2), ox = Math.floor((W - w) / 2);
  const otf = psf2otf(psf, H, W);
  const lap = psf2otf({ k: new Float64Array([0, -1, 0, -1, 4, -1, 0, -1, 0]), size: 3 }, H, W);
  const Gre = new Float64Array(H * W), Gim = new Float64Array(H * W);
  for (let i = 0; i < H * W; i++) {
    // + 0.1*strength flat term: the power-of-two grid samples frequencies very
    // close to the blur's exact zeros, where the Laplacian term alone is too
    // weak at low frequencies and lets ringing through
    const d = otf.re[i] ** 2 + otf.im[i] ** 2 + strength * (lap.re[i] ** 2 + lap.im[i] ** 2 + 0.1);
    Gre[i] = otf.re[i] / d; Gim[i] = -otf.im[i] / d; // conj(H) / denom
  }
  // edge-taper weights: ramp of width psf.size at the borders of the padded frame
  const m = psf.size;
  const wy = new Float64Array(H), wx = new Float64Array(W);
  for (let y = 0; y < H; y++) wy[y] = Math.min(1, Math.min(y, H - 1 - y) / m);
  for (let x = 0; x < W; x++) wx[x] = Math.min(1, Math.min(x, W - 1 - x) / m);

  const out = new Uint8ClampedArray(w * h * 4);
  for (let ch = 0; ch < 3; ch++) {
    const f = new Float64Array(H * W);
    for (let y = 0; y < H; y++) {
      const sy = reflect(y - oy, h);
      for (let x = 0; x < W; x++) f[y * W + x] = data[4 * (sy * w + reflect(x - ox, w)) + ch] / 255;
    }
    // blend borders with a circularly blurred copy to stop wrap-around ringing
    const bre = Float64Array.from(f), bim = new Float64Array(H * W);
    fft2d(bre, bim, H, W, false);
    for (let i = 0; i < H * W; i++) {
      const r = bre[i] * otf.re[i] - bim[i] * otf.im[i];
      bim[i] = bre[i] * otf.im[i] + bim[i] * otf.re[i]; bre[i] = r;
    }
    fft2d(bre, bim, H, W, true);
    const re = new Float64Array(H * W), im = new Float64Array(H * W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const a = wy[y] * wx[x], i = y * W + x;
      re[i] = a * f[i] + (1 - a) * bre[i];
    }
    fft2d(re, im, H, W, false);
    for (let i = 0; i < H * W; i++) {
      const r = re[i] * Gre[i] - im[i] * Gim[i];
      im[i] = re[i] * Gim[i] + im[i] * Gre[i]; re[i] = r;
    }
    fft2d(re, im, H, W, true);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
      out[4 * (y * w + x) + ch] = Math.round(re[(y + oy) * W + (x + ox)] * 255);
  }
  for (let i = 0; i < w * h; i++) out[4 * i + 3] = 255;
  return { width: w, height: h, data: out };
}

// OpenCV-style colour bilateral filter (d=5, sigmaColor=25, sigmaSpace=5)
export function bilateral(img, sigmaColor = 25, sigmaSpace = 5) {
  const { width: w, height: h, data } = img, out = new Uint8ClampedArray(data.length);
  const offs = [];
  for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++)
    if (dx * dx + dy * dy <= 4) offs.push([dy, dx, Math.exp(-(dx * dx + dy * dy) / (2 * sigmaSpace ** 2))]);
  const cw = new Float64Array(256 * 3);
  for (let i = 0; i < cw.length; i++) cw[i] = Math.exp(-(i * i) / (2 * sigmaColor ** 2));
  const r101 = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const o = 4 * (y * w + x), r0 = data[o], g0 = data[o + 1], b0 = data[o + 2];
    let sr = 0, sg = 0, sb = 0, sw = 0;
    for (const [dy, dx, ws] of offs) {
      const q = 4 * (r101(y + dy, h) * w + r101(x + dx, w));
      const wt = ws * cw[Math.abs(data[q] - r0) + Math.abs(data[q + 1] - g0) + Math.abs(data[q + 2] - b0)];
      sr += wt * data[q]; sg += wt * data[q + 1]; sb += wt * data[q + 2]; sw += wt;
    }
    out[o] = Math.round(sr / sw); out[o + 1] = Math.round(sg / sw); out[o + 2] = Math.round(sb / sw); out[o + 3] = 255;
  }
  return { width: w, height: h, data: out };
}

export function deblur(img, { length = null, angle = null, strength = null, denoise = true } = {}) {
  let est = (length == null || angle == null) ? estimateMotion(img) : { length, angle };
  est = { length: length ?? est.length, angle: angle ?? est.angle };
  if (strength == null) strength = autoStrength(est.length);
  if (est.length < 1.5) return { image: img, ...est, strength };
  let out = deconvolve(img, est.length, est.angle, strength);
  if (denoise) out = bilateral(out);
  return { image: out, ...est, strength };
}
