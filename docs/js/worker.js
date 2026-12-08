// Runs the deblurring off the main thread so the page stays responsive.
import { deblur } from "./deblur.js";

self.onmessage = (e) => {
  const { id, width, height, buffer, opts } = e.data;
  try {
    const t0 = performance.now();
    const r = deblur({ width, height, data: new Uint8ClampedArray(buffer) }, opts);
    const out = r.image.data.buffer === buffer ? r.image.data.slice().buffer : r.image.data.buffer;
    self.postMessage({ id, buffer: out, width, height, length: r.length, angle: r.angle,
                       strength: r.strength, ms: Math.round(performance.now() - t0) }, [out]);
  } catch (err) {
    self.postMessage({ id, error: String(err && err.message || err) });
  }
};
