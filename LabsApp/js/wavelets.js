// 2D wavelet transforms: the non periodic one of Lab 5, and the two tight frames of Lab 6.
import { FILTERS } from "./filters.js";

// ---------------------------------------------------------------- DWT with symmetric extension
// Same conventions as pywt.wavedec2 / pywt.waverec2 with the default mode, so any image size works.

// Filters all the lines of an image and keeps one sample out of two.
// count lines of n samples: sample i of line l is x[l * lineStep + i * step]
function analyseLines(x, count, n, lineStep, step, filter, out, outLineStep, outStep) {
  const F = filter.length, m = Math.floor((n + F - 1) / 2);
  const index = new Int32Array(F);
  for (let k = 0; k < m; k++) {
    for (let j = 0; j < F; j++) {
      let i = (2 * k + 1 - j) % (2 * n);
      if (i < 0) i += 2 * n;
      index[j] = (i < n ? i : 2 * n - 1 - i) * step;
    }
    for (let l = 0; l < count; l++) {
      const base = l * lineStep;
      let s = 0;
      for (let j = 0; j < F; j++) s += filter[j] * x[base + index[j]];
      out[l * outLineStep + k * outStep] = s;
    }
  }
}

function synthesiseLines(c, count, m, lineStep, step, filter, out, outLineStep, outStep) {
  const F = filter.length, n = 2 * m - F + 2;
  for (let i = 0; i < n; i++) {
    const p = i + F - 2;
    const first = Math.max(0, Math.ceil((p - F + 1) / 2)), last = Math.min(m - 1, Math.floor(p / 2));
    for (let l = 0; l < count; l++) {
      const base = l * lineStep;
      let s = 0;
      for (let k = first; k <= last; k++) s += c[base + k * step] * filter[p - 2 * k];
      out[l * outLineStep + i * outStep] += s;
    }
  }
}

function dwt2(x, h, w, { dec_lo, dec_hi }) {
  const F = dec_lo.length, hh = Math.floor((h + F - 1) / 2), ww = Math.floor((w + F - 1) / 2);
  const lo = new Float64Array(h * ww), hi = new Float64Array(h * ww);
  analyseLines(x, h, w, w, 1, dec_lo, lo, ww, 1);
  analyseLines(x, h, w, w, 1, dec_hi, hi, ww, 1);
  const band = (source, filter) => {
    const out = new Float64Array(hh * ww);
    analyseLines(source, ww, h, 1, ww, filter, out, 1, ww);
    return out;
  };
  return { h: hh, w: ww, approx: band(lo, dec_lo), details: [band(lo, dec_hi), band(hi, dec_lo), band(hi, dec_hi)] };
}

function idwt2(approx, level, { rec_lo, rec_hi }) {
  const { h, w, details: [cH, cV, cD] } = level, F = rec_lo.length;
  const H = 2 * h - F + 2, W = 2 * w - F + 2;
  const lo = new Float64Array(H * w), hi = new Float64Array(H * w), out = new Float64Array(H * W);
  synthesiseLines(approx, w, h, 1, w, rec_lo, lo, 1, w);
  synthesiseLines(cH, w, h, 1, w, rec_hi, lo, 1, w);
  synthesiseLines(cV, w, h, 1, w, rec_lo, hi, 1, w);
  synthesiseLines(cD, w, h, 1, w, rec_hi, hi, 1, w);
  synthesiseLines(lo, H, w, w, 1, rec_lo, out, W, 1);
  synthesiseLines(hi, H, w, w, 1, rec_hi, out, W, 1);
  return { data: out, h: H, w: W };
}

export function cropImage(x, w, h2, w2) {
  const out = new Float64Array(h2 * w2);
  for (let i = 0; i < h2; i++) out.set(x.subarray(i * w, i * w + w2), i * w2);
  return out;
}

// levels[0] is the finest one
export function wavedec2(x, h, w, wavelet, J) {
  const bank = FILTERS[wavelet], levels = [];
  let approx = x, size = [h, w];
  for (let j = 0; j < J; j++) {
    const level = dwt2(approx, size[0], size[1], bank);
    approx = level.approx;
    size = [level.h, level.w];
    levels.push({ h: level.h, w: level.w, details: level.details });
  }
  return { approx, levels, h, w };
}

export function waverec2({ approx, levels, h, w }, wavelet) {
  let data = approx;
  for (let j = levels.length - 1; j >= 0; j--) {
    const rec = idwt2(data, levels[j], FILTERS[wavelet]);
    const next = j ? levels[j - 1] : { h, w };
    data = cropImage(rec.data, rec.w, next.h, next.w);
  }
  return data;
}

export const maxLevel = (size, wavelet) => Math.max(0, Math.floor(Math.log2(size / (FILTERS[wavelet].dec_lo.length - 1))));

// ---------------------------------------------------------------- orthogonal DWT, periodic
// Same as pywt with mode="periodization". The coefficients are stored in one image.

export function orthogonalDictionary(h, w, wavelet, J) {
  const lo = FILTERS[wavelet].dec_lo, hi = FILTERS[wavelet].dec_hi, F = lo.length, shift = F / 2;
  const line = new Float64Array(Math.max(h, w));
  const buffer = new Float64Array(h * w);

  const forwardRows = (a, rows, cols) => {
    const half = cols / 2;
    for (let i = 0; i < rows; i++) {
      const base = i * w;
      for (let n = 0; n < cols; n++) line[n] = a[base + n];
      for (let k = 0; k < half; k++) {
        let s = 0, d = 0;
        for (let j = 0; j < F; j++) {
          const v = line[(2 * k + shift - j + F * cols) % cols];
          s += lo[j] * v; d += hi[j] * v;
        }
        a[base + k] = s; a[base + half + k] = d;
      }
    }
  };
  const backwardRows = (a, rows, cols) => {
    const half = cols / 2;
    for (let i = 0; i < rows; i++) {
      const base = i * w;
      line.fill(0, 0, cols);
      for (let k = 0; k < half; k++) {
        const s = a[base + k], d = a[base + half + k];
        if (s === 0 && d === 0) continue;
        for (let j = 0; j < F; j++) line[(2 * k + shift - j + F * cols) % cols] += lo[j] * s + hi[j] * d;
      }
      for (let n = 0; n < cols; n++) a[base + n] = line[n];
    }
  };
  // The columns are filtered line by line, it is much faster than one column at a time
  const forwardCols = (a, rows, cols) => {
    const half = rows / 2;
    for (let k = 0; k < half; k++) {
      const s = buffer.subarray(k * w, k * w + cols), d = buffer.subarray((half + k) * w, (half + k) * w + cols);
      s.fill(0); d.fill(0);
      for (let j = 0; j < F; j++) {
        const base = ((2 * k + shift - j + F * rows) % rows) * w, l = lo[j], g = hi[j];
        for (let n = 0; n < cols; n++) { const v = a[base + n]; s[n] += l * v; d[n] += g * v; }
      }
    }
    for (let i = 0; i < rows; i++) a.set(buffer.subarray(i * w, i * w + cols), i * w);
  };
  const backwardCols = (a, rows, cols) => {
    const half = rows / 2;
    for (let i = 0; i < rows; i++) buffer.fill(0, i * w, i * w + cols);
    for (let k = 0; k < half; k++) {
      const s = k * w, d = (half + k) * w;
      for (let j = 0; j < F; j++) {
        const base = ((2 * k + shift - j + F * rows) % rows) * w, l = lo[j], g = hi[j];
        for (let n = 0; n < cols; n++) buffer[base + n] += l * a[s + n] + g * a[d + n];
      }
    }
    for (let i = 0; i < rows; i++) a.set(buffer.subarray(i * w, i * w + cols), i * w);
  };

  return {
    analysis(x) {
      const a = Float64Array.from(x);
      for (let j = 0; j < J; j++) { forwardRows(a, h >> j, w >> j); forwardCols(a, h >> j, w >> j); }
      return a;
    },
    synthesis(a) {
      const x = Float64Array.from(a);
      for (let j = J - 1; j >= 0; j--) { backwardCols(x, h >> j, w >> j); backwardRows(x, h >> j, w >> j); }
      return x;
    },
    weights: null,
    complex: false,
  };
}

// ---------------------------------------------------------------- undecimated wavelets (tight frame)

export function undecimatedDictionary(h, w, wavelet, J) {
  const N = h * w, r = Math.SQRT1_2;
  const lo = FILTERS[wavelet].dec_lo.map((v) => v * r), hi = FILTERS[wavelet].dec_hi.map((v) => v * r);
  const F = lo.length, bands = 3 * J + 1;

  // out += circular convolution of x with the filter (or with the reversed one for the adjoint), holes of size gap
  const rows = (x, filter, gap, out, sign) => {
    for (let j = 0; j < F; j++) {
      const f = filter[j], s = (((sign * j * gap) % w) + w) % w;
      for (let i = 0; i < h; i++) {
        const base = i * w;
        for (let n = 0; n < s; n++) out[base + n] += f * x[base + n - s + w];
        for (let n = s; n < w; n++) out[base + n] += f * x[base + n - s];
      }
    }
  };
  const cols = (x, filter, gap, out, sign) => {
    for (let j = 0; j < F; j++) {
      const f = filter[j], s = (((sign * j * gap) % h) + h) % h;
      for (let i = 0; i < h; i++) {
        const base = i * w, from = ((i - s + h) % h) * w;
        for (let n = 0; n < w; n++) out[base + n] += f * x[from + n];
      }
    }
  };

  // bands: cH, cV, cD of level 1, then of level 2, ..., and the approximation at the end
  const weights = new Float64Array(bands);
  for (let j = 0; j < J; j++) weights.fill(2 ** -(j + 1), 3 * j, 3 * j + 3);
  weights[3 * J] = 2 ** -J;

  return {
    analysis(x) {
      const a = new Float64Array(bands * N);
      let approx = Float64Array.from(x);
      for (let j = 0; j < J; j++) {
        const L = new Float64Array(N), H = new Float64Array(N), next = new Float64Array(N);
        const band = (k) => a.subarray((3 * j + k) * N, (3 * j + k + 1) * N);
        rows(approx, lo, 2 ** j, L, 1);
        rows(approx, hi, 2 ** j, H, 1);
        cols(L, lo, 2 ** j, next, 1);
        cols(L, hi, 2 ** j, band(0), 1);
        cols(H, lo, 2 ** j, band(1), 1);
        cols(H, hi, 2 ** j, band(2), 1);
        approx = next;
      }
      a.set(approx, 3 * J * N);
      return a;
    },
    synthesis(a) {
      let approx = a.slice(3 * J * N);
      for (let j = J - 1; j >= 0; j--) {
        const L = new Float64Array(N), H = new Float64Array(N), next = new Float64Array(N);
        const band = (k) => a.subarray((3 * j + k) * N, (3 * j + k + 1) * N);
        cols(approx, lo, 2 ** j, L, -1);
        cols(band(0), hi, 2 ** j, L, -1);
        cols(band(1), lo, 2 ** j, H, -1);
        cols(band(2), hi, 2 ** j, H, -1);
        rows(L, lo, 2 ** j, next, -1);
        rows(H, hi, 2 ** j, next, -1);
        approx = next;
      }
      return approx;
    },
    weights: { perBand: weights, size: N },
    complex: false,
  };
}
