// Shared tools: FFT, STFT, resampling, random numbers and metrics.
// Nothing here touches the page, so the same file runs in the worker and in Node.

// ---------------------------------------------------------------- FFT

const twiddles = new Map();

function twiddle(n) {
  if (!twiddles.has(n)) {
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), rev = new Uint32Array(n);
    for (let i = 0; i < n / 2; i++) {
      cos[i] = Math.cos((2 * Math.PI * i) / n);
      sin[i] = Math.sin((2 * Math.PI * i) / n);
    }
    for (let i = 1; i < n; i++) rev[i] = (rev[i >> 1] >> 1) | (i & 1 ? n >> 1 : 0);
    twiddles.set(n, { cos, sin, rev });
  }
  return twiddles.get(n);
}

// In place radix 2 FFT, n is a power of two
function fftRadix2(re, im) {
  const n = re.length;
  if (n === 1) return;
  const { cos, sin, rev } = twiddle(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const a = start + k, b = a + half;
        const c = cos[t], s = sin[t];
        const xr = re[b] * c + im[b] * s, xi = im[b] * c - re[b] * s;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

const chirps = new Map();

// Bluestein: a DFT of any length written as a convolution of power of two length
function fftBluestein(re, im) {
  const n = re.length;
  if (!chirps.has(n)) {
    let m = 1;
    while (m < 2 * n - 1) m *= 2;
    const cos = new Float64Array(n), sin = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const j = (i * i) % (2 * n);
      cos[i] = Math.cos((Math.PI * j) / n);
      sin[i] = Math.sin((Math.PI * j) / n);
    }
    const br = new Float64Array(m), bi = new Float64Array(m);
    for (let i = 0; i < n; i++) {
      br[i] = cos[i]; bi[i] = sin[i];
      if (i) { br[m - i] = cos[i]; bi[m - i] = sin[i]; }
    }
    fftRadix2(br, bi);
    if (chirps.size > 8) chirps.clear();
    chirps.set(n, { m, cos, sin, br, bi });
  }
  const { m, cos, sin, br, bi } = chirps.get(n);
  const ar = new Float64Array(m), ai = new Float64Array(m);
  for (let i = 0; i < n; i++) {
    ar[i] = re[i] * cos[i] + im[i] * sin[i];
    ai[i] = im[i] * cos[i] - re[i] * sin[i];
  }
  fftRadix2(ar, ai);
  for (let i = 0; i < m; i++) {
    const r = ar[i] * br[i] - ai[i] * bi[i];
    ai[i] = -(ar[i] * bi[i] + ai[i] * br[i]);   // conjugate, to use the forward FFT as an inverse
    ar[i] = r;
  }
  fftRadix2(ar, ai);
  for (let i = 0; i < n; i++) {
    const r = ar[i] / m, q = -ai[i] / m;
    re[i] = r * cos[i] + q * sin[i];
    im[i] = q * cos[i] - r * sin[i];
  }
}

export function fft(re, im) {
  if ((re.length & (re.length - 1)) === 0) fftRadix2(re, im);
  else fftBluestein(re, im);
}

export function ifft(re, im) {
  const n = re.length;
  fft(im, re);      // swapping the real and imaginary parts reverses the transform
  for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}

// Modulus of the one-sided spectrum of a real signal
export function rfftMagnitude(x) {
  const re = Float64Array.from(x), im = new Float64Array(x.length);
  fft(re, im);
  const out = new Float64Array((x.length >> 1) + 1);
  for (let k = 0; k < out.length; k++) out[k] = Math.hypot(re[k], im[k]);
  return out;
}

function fft2InPlace(re, im, h, w, transform) {
  for (let i = 0; i < h; i++) transform(re.subarray(i * w, (i + 1) * w), im.subarray(i * w, (i + 1) * w));
  const cr = new Float64Array(h), ci = new Float64Array(h);
  for (let j = 0; j < w; j++) {
    for (let i = 0; i < h; i++) { cr[i] = re[i * w + j]; ci[i] = im[i * w + j]; }
    transform(cr, ci);
    for (let i = 0; i < h; i++) { re[i * w + j] = cr[i]; im[i * w + j] = ci[i]; }
  }
}

export function fft2(image, h, w) {
  const re = Float64Array.from(image), im = new Float64Array(h * w);
  fft2InPlace(re, im, h, w, fft);
  return { re, im, h, w };
}

export function ifft2({ re, im, h, w }) {
  const r = re.slice(), i = im.slice();
  fft2InPlace(r, i, h, w, ifft);
  return { re: r, im: i, h, w };
}

// ---------------------------------------------------------------- STFT

// Periodic windows, like scipy.signal.get_window
export function periodicWindow(name, L) {
  const w = new Float64Array(L);
  for (let n = 0; n < L; n++) {
    const c = Math.cos((2 * Math.PI * n) / L);
    w[n] = name === "hamming" ? 0.54 - 0.46 * c : name === "boxcar" ? 1 : 0.5 - 0.5 * c;
  }
  return w;
}

// Spectra of the windowed frames of z. Two real frames are packed in each complex FFT.
export function framesToSpectra(z, w, hop, nFrames, scale = 1) {
  const L = w.length, bins = L / 2 + 1;
  const re = new Float64Array(nFrames * bins), im = new Float64Array(nFrames * bins);
  const a = new Float64Array(L), b = new Float64Array(L);
  for (let m = 0; m < nFrames; m += 2) {
    const p = m * hop, q = p + hop, pair = m + 1 < nFrames;
    for (let n = 0; n < L; n++) {
      a[n] = z[p + n] * w[n] * scale;
      b[n] = pair ? z[q + n] * w[n] * scale : 0;
    }
    fftRadix2(a, b);
    const u = m * bins, v = u + bins;
    for (let k = 0; k < bins; k++) {
      const c = k === 0 ? 0 : L - k;
      re[u + k] = (a[k] + a[c]) / 2;
      im[u + k] = (b[k] - b[c]) / 2;
      if (pair) {
        re[v + k] = (b[k] + b[c]) / 2;
        im[v + k] = (a[c] - a[k]) / 2;
      }
    }
  }
  return { re, im };
}

// Overlap-add of the windowed inverse transforms of the frames
export function spectraToSignal(re, im, w, hop, nFrames, total, scale = 1) {
  const L = w.length, bins = L / 2 + 1;
  const z = new Float64Array(total), a = new Float64Array(L), b = new Float64Array(L);
  for (let m = 0; m < nFrames; m += 2) {
    const pair = m + 1 < nFrames, u = m * bins, v = u + bins;
    for (let k = 0; k < bins; k++) {
      const edge = k === 0 || k === L / 2;       // these two bins are real for a real signal
      const r1 = re[u + k], i1 = edge ? 0 : im[u + k];
      const r2 = pair ? re[v + k] : 0, i2 = pair && !edge ? im[v + k] : 0;
      // a + jb = F1 + j F2, conjugated so that the forward FFT gives the inverse one
      a[k] = r1 - i2; b[k] = -(i1 + r2);
      if (!edge) { a[L - k] = r1 + i2; b[L - k] = i1 - r2; }
    }
    fftRadix2(a, b);
    const p = m * hop, q = p + hop;
    for (let n = 0; n < L; n++) {
      const g = (w[n] * scale) / L;
      z[p + n] += a[n] * g;
      if (pair) z[q + n] -= b[n] * g;
    }
  }
  return z;
}

// Same conventions as scipy.signal.stft(x, window="hann", boundary="zeros", padded=True)
export function stft(x, L, overlap, { boundary = true } = {}) {
  const hop = L - Math.floor(L * overlap), w = periodicWindow("hann", L);
  const pad = boundary ? L / 2 : 0;
  let total = x.length + 2 * pad;
  if (boundary) total += (hop - ((total - L) % hop)) % hop;
  const z = new Float64Array(Math.max(total, L));
  z.set(x, pad);
  const nFrames = Math.floor((z.length - L) / hop) + 1;
  const sum = w.reduce((s, v) => s + v, 0);
  return { ...framesToSpectra(z, w, hop, nFrames, 1 / sum), nFrames, bins: L / 2 + 1, L, hop, w, sum, pad, total: z.length, length: x.length };
}

export function istft(S, re = S.re, im = S.im) {
  const { w, hop, nFrames, total, sum, pad, length, L } = S;
  const z = spectraToSignal(re, im, w, hop, nFrames, total, sum);
  const norm = new Float64Array(total);
  for (let m = 0; m < nFrames; m++) for (let n = 0; n < L; n++) norm[m * hop + n] += w[n] * w[n];
  const out = new Float64Array(length);
  for (let n = 0; n < length; n++) out[n] = z[pad + n] / (norm[pad + n] > 1e-10 ? norm[pad + n] : 1);
  return out;
}

// ---------------------------------------------------------------- resampling

function bessel0(x) {
  let sum = 1, term = 1;
  for (let k = 1; k < 40; k++) { term *= (x / (2 * k)) ** 2; sum += term; }
  return sum;
}

const gcd = (a, b) => (b ? gcd(b, a % b) : a);

// Polyphase resampling with a Kaiser window, like scipy.signal.resample_poly
export function resample(x, from, to) {
  if (from === to) return Float64Array.from(x);
  const g = gcd(from, to), up = to / g, down = from / g, rate = Math.max(up, down);
  const half = 10 * rate, h = new Float64Array(2 * half + 1);
  let sum = 0;
  for (let i = 0; i <= 2 * half; i++) {
    const t = i - half, u = (Math.PI * t) / rate;
    h[i] = (t === 0 ? 1 : Math.sin(u) / u) * bessel0(5 * Math.sqrt(1 - (t / half) ** 2));
    sum += h[i];
  }
  const out = new Float64Array(Math.ceil((x.length * up) / down));
  for (let n = 0; n < out.length; n++) {
    const c = n * down;
    const first = Math.max(0, Math.ceil((c - half) / up)), last = Math.min(x.length - 1, Math.floor((c + half) / up));
    let s = 0;
    for (let k = first; k <= last; k++) s += x[k] * h[half + c - k * up];
    out[n] = (s * up) / sum;
  }
  return out;
}

// ---------------------------------------------------------------- random numbers

// Seeded, so that the same settings always give the same result
export function randomGenerator(seed) {
  let s = seed >>> 0, spare = null;
  const uniform = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = () => {
    if (spare !== null) { const v = spare; spare = null; return v; }
    const r = Math.sqrt(-2 * Math.log(1 - uniform())), a = 2 * Math.PI * uniform();
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
  return { uniform, normal, normals: (n) => Float64Array.from({ length: n }, normal) };
}

// ---------------------------------------------------------------- metrics

export function power(x) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * x[i];
  return s / x.length;
}

export function mse(x, y) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += (x[i] - y[i]) ** 2;
  return s / x.length;
}

export const osnr = (x, estimate) => 10 * Math.log10(power(x) / Math.max(mse(x, estimate), 1e-30));

export function maxAbs(x) {
  let m = 0;
  for (let i = 0; i < x.length; i++) { const v = Math.abs(x[i]); if (v > m) m = v; }
  return m;
}

// Noise rescaled to reach a given input SNR
export function scaleNoise(x, noise, isnr) {
  const variance = power(x) / 10 ** (isnr / 10), g = Math.sqrt(variance / power(noise));
  return { noise: noise.map((v) => v * g), sigma: Math.sqrt(variance) };
}

export function add(x, y) {
  const out = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = x[i] + y[i];
  return out;
}

export function median(values) {
  const v = Float64Array.from(values).sort(), n = v.length;
  return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}
