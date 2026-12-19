// One function per experiment. Each one takes the decoded signal and the settings of the form,
// and returns the numbers, signals and images that the page displays.
import {
  add, fft2, ifft2, istft, maxAbs, median, mse, osnr, power, randomGenerator, resample, rfftMagnitude, scaleNoise, stft,
} from "./dsp.js";
import { maxLevel, orthogonalDictionary, undecimatedDictionary, wavedec2, waverec2 } from "./wavelets.js";
import {
  gaussianMatrix, inpaintingStep, interpolate1d, interpolate2d, lipschitz, minimumNorm, multiply, multiplyTransposed,
  solvePath, stftDictionary,
} from "./inverse.js";

const MAX_PIXELS = 6e6;

function normalise(x) {
  const m = maxAbs(x);
  if (!(m > 0)) throw new Error("The recording is empty or silent.");
  return Float64Array.from(x, (v) => v / m);
}

function removeMean(x) {
  let mean = 0;
  for (let i = 0; i < x.length; i++) mean += x[i];
  mean /= x.length;
  return Float64Array.from(x, (v) => v - mean);
}

function check(condition, message) {
  if (!condition) throw new Error(message);
}

const luminance = ({ data, h, w }) => {
  const out = new Float64Array(h * w);
  for (let i = 0; i < h * w; i++) out[i] = 0.2989 * data[3 * i] + 0.587 * data[3 * i + 1] + 0.114 * data[3 * i + 2];
  return out;
};

// ---------------------------------------------------------------- Lab 1

export const GUITAR_NOTES = [
  ["E4", 329.63, 0.15], ["B3", 246.94, 0.15], ["G3", 196.0, 0.15], ["D3", 146.83, 0.08], ["A2", 110.0, 0.08], ["E2", 82.41, 0.04],
];

export function guitarTuner({ signal }) {
  const { rate } = signal, x = removeMean(signal.data);
  check(maxAbs(x) > 0, "The recording does not contain an audible signal.");
  const magnitude = rfftMagnitude(x), df = rate / x.length;
  const strongest = (lo, hi) => {
    let best = -1;
    for (let k = Math.ceil(lo / df); k <= Math.min(magnitude.length - 1, Math.floor(hi / df)); k++) {
      if (best < 0 || magnitude[k] > magnitude[best]) best = k;
    }
    return best;
  };
  const peak = strongest(50, 400);
  check(peak >= 0, "The recording has no usable frequencies between 50 and 400 Hz.");
  let found = null;
  for (const [note, reference, cent] of GUITAR_NOTES) {
    const k = strongest(0.85 * reference, 1.15 * reference);
    if (k >= 0 && (!found || magnitude[k] > magnitude[found.k])) found = { k, note, reference, cent };
  }
  const fundamental = found.k * df, dominant = peak * df, error = Math.abs(fundamental - found.reference);
  const last = Math.min(magnitude.length - 1, Math.floor(400 / df)), first = Math.ceil(50 / df);
  return {
    note: found.note, reference: found.reference, fundamental, dominant, error,
    signed: fundamental - found.reference,
    cents: error === 0 ? 0 : Math.ceil(error / found.cent),
    harmonic: Math.max(1, Math.min(5, Math.round(dominant / found.reference))),
    duration: x.length / rate, resolution: df,
    sound: Float32Array.from(normalise(x)), rate,
    spectrum: { x0: first * df, dx: df, y: Float32Array.from(magnitude.subarray(first, last + 1), (v) => v / x.length) },
  };
}

function centredSpectrum({ re, im, h, w }) {
  const out = new Float32Array(h * w);
  for (let i = 0; i < h; i++) {
    const r = ((i + (h >> 1)) % h) * w;
    for (let j = 0; j < w; j++) {
      const c = r + ((j + (w >> 1)) % w);
      out[c] = 20 * Math.log(Math.hypot(re[i * w + j], im[i * w + j]) + 1);
    }
  }
  return out;
}

// Copies the low frequencies of a spectrum into a smaller or larger one
function resizeSpectrum(S, h, w) {
  const re = new Float64Array(h * w), im = new Float64Array(h * w), rows = Math.min(h, S.h), cols = Math.min(w, S.w);
  const mod = (k, n) => (k + n) % n;
  for (let a = -(rows >> 1); a < rows - (rows >> 1); a++) {
    for (let b = -(cols >> 1); b < cols - (cols >> 1); b++) {
      const from = mod(a, S.h) * S.w + mod(b, S.w), to = mod(a, h) * w + mod(b, w);
      re[to] = S.re[from]; im[to] = S.im[from];
    }
  }
  return { re, im, h, w };
}

function linearEnlarge(x, h, w, k) {
  const H = k * h, W = k * w, out = new Float64Array(H * W);
  for (let i = 0; i < H; i++) {
    const a = Math.floor(i / k), b = Math.min(h - 1, a + 1), u = (i % k) / k;
    for (let j = 0; j < W; j++) {
      const c = Math.floor(j / k), d = Math.min(w - 1, c + 1), v = (j % k) / k;
      out[i * W + j] = (1 - u) * ((1 - v) * x[a * w + c] + v * x[a * w + d]) + u * ((1 - v) * x[b * w + c] + v * x[b * w + d]);
    }
  }
  return out;
}

export function resizeImage({ image, operation, factor }) {
  const { h, w } = image, x = luminance(image), k = Math.round(factor);
  const S = fft2(x, h, w);
  const result = { h, w, original: Float32Array.from(x), spectrum: centredSpectrum(S) };
  if (operation === "spectrum") return result;
  check(k >= 2 && k <= 12, "Use a factor from 2 to 12.");
  let H, W, out, T;
  if (operation === "subsample") {
    H = Math.ceil(h / k); W = Math.ceil(w / k);
    out = new Float64Array(H * W);
    for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) out[i * W + j] = x[i * k * w + j * k];
  } else if (operation === "reduce") {
    H = Math.max(1, Math.floor(h / k)); W = Math.max(1, Math.floor(w / k));
  } else {
    H = k * h; W = k * w;
    const limit = Math.floor(Math.sqrt(MAX_PIXELS / (h * w)));
    check(H * W <= MAX_PIXELS, limit < 2
      ? `This image (${w} × ${h}) is too large to be enlarged in the browser.`
      : `The result would have ${W} × ${H} pixels, use a factor up to ${limit} for this image.`);
    if (operation === "linear") out = linearEnlarge(x, h, w, k);
  }
  if (out) T = fft2(out, H, W);
  else {
    T = resizeSpectrum(S, H, W);
    const y = ifft2(T);
    out = y.re.map((v, i) => Math.hypot(v, y.im[i]));
  }
  // the values are divided by the maximum for the display, like in the notebook
  const top = maxAbs(out) || 1;
  return { ...result, H, W, result: Float32Array.from(out, (v) => v / top), resultSpectrum: centredSpectrum(T) };
}

// ---------------------------------------------------------------- Lab 2

export function delayEffect({ signal, mode, delay, alpha, beta }) {
  const { rate } = signal, x = normalise(signal.data), iir = mode === "iir";
  check(delay >= 1 && delay <= 2000, "Use a delay from 1 to 2000 ms.");
  check(alpha > 0 && alpha <= 5, "Use alpha between 0 (excluded) and 5.");
  check(!iir || (beta >= 0 && beta <= 1.1), "Use beta between 0 and 1.1.");
  const D = Math.max(1, Math.round((rate * delay) / 1000));
  // zeros are added at the end to hear the last echoes
  const echoes = !iir ? 1 : beta === 0 ? 0 : beta < 1 ? Math.ceil(Math.log(1e-3) / Math.log(beta)) : Infinity;
  const N = x.length + Math.min(echoes * D, 5 * rate);
  const input = new Float64Array(N), y = new Float64Array(N);
  input.set(x);
  for (let n = 0; n < N; n++) {
    y[n] = iir ? alpha * input[n] + (n >= D ? beta * y[n - D] : 0) : input[n] + (n >= D ? alpha * input[n - D] : 0);
  }
  const output = normalise(y), count = Math.min(N, 3 * rate);
  const before = rfftMagnitude(input.subarray(0, count)), after = rfftMagnitude(output.subarray(0, count));
  const impulse = [];
  for (let k = 0; k < (iir ? 12 : 2); k++) impulse.push({ x: (k * D) / rate, y: iir ? alpha * beta ** k : k ? alpha : 1 });
  return {
    rate, samples: D, stable: !iir || beta < 1, duration: N / rate, added: (N - x.length) / rate, impulse,
    input: Float32Array.from(x), output: Float32Array.from(output),
    df: rate / count,
    inputSpectrum: Float32Array.from(before, (v) => v / count), outputSpectrum: Float32Array.from(after, (v) => v / count),
  };
}

// 2D convolution, same size, symmetric borders: scipy.signal.convolve2d(x, k, mode="same", boundary="symm")
export function convolve(x, h, w, kernel, kh, kw) {
  const out = new Float64Array(h * w), ci = (kh - 1) >> 1, cj = (kw - 1) >> 1;
  const reflect = (i, n) => {
    i = ((i % (2 * n)) + 2 * n) % (2 * n);
    return i < n ? i : 2 * n - 1 - i;
  };
  const columns = new Int32Array(w);
  for (let a = 0; a < kh; a++) {
    for (let b = 0; b < kw; b++) {
      const c = kernel[a * kw + b];
      if (c === 0) continue;
      for (let j = 0; j < w; j++) columns[j] = reflect(j + cj - b, w);
      for (let i = 0; i < h; i++) {
        const from = reflect(i + ci - a, h) * w, to = i * w;
        for (let j = 0; j < w; j++) out[to + j] += c * x[from + columns[j]];
      }
    }
  }
  return out;
}

export function filterImage({ image, operation, size, sigma }) {
  const { h, w } = image, x = luminance(image);
  let out, kernel = null;
  const magnitude = (kx, ky, kh, kw, kh2, kw2) => {
    const gx = convolve(x, h, w, kx, kh, kw), gy = convolve(x, h, w, ky, kh2, kw2);
    return gx.map((v, i) => Math.hypot(v, gy[i]));
  };
  if (operation === "gradient") out = magnitude([-1, 1], [-1, 1], 1, 2, 2, 1);
  else if (operation === "sobel") out = magnitude([-1, 0, 1, -2, 0, 2, -1, 0, 1], [-1, -2, -1, 0, 0, 0, 1, 2, 1], 3, 3, 3, 3);
  else {
    // the two blurs are separable: one pass on the rows, one on the columns
    let line;
    if (operation === "average") {
      check(size >= 3 && size <= 31 && size % 2 === 1, "Use an odd window size from 3 to 31.");
      line = new Float64Array(size).fill(1 / size);
    } else {
      check(sigma >= 0.1 && sigma <= 10, "Use sigma from 0.1 to 10.");
      const r = Math.max(1, Math.ceil(3 * sigma));
      line = Float64Array.from({ length: 2 * r + 1 }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma ** 2)));
      const sum = line.reduce((s, v) => s + v, 0);
      line = line.map((v) => v / sum);
    }
    out = convolve(convolve(x, h, w, line, 1, line.length), h, w, line, line.length, 1);
    kernel = line.length;
  }
  const edges = kernel === null, top = edges ? maxAbs(out) || 1 : 1;
  return {
    h, w, kernel, edges, max: maxAbs(out),
    original: Float32Array.from(x), result: Float32Array.from(out, (v) => v / top),
    spectrum: centredSpectrum(fft2(x, h, w)), resultSpectrum: centredSpectrum(fft2(out, h, w)),
  };
}

// ---------------------------------------------------------------- Lab 3

export function periodogram(x, rate) {
  const N = x.length, magnitude = rfftMagnitude(removeMean(x));
  return magnitude.map((v, k) => ((v * v) / (rate * N)) * (k === 0 || (N % 2 === 0 && k === N / 2) ? 1 : 2));
}

export function welch(x, rate, L) {
  const hop = L / 2, K = Math.floor((x.length - hop) / hop), S = new Float64Array(L / 2 + 1);
  const w = Float64Array.from({ length: L }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / L));
  const scale = 1 / (rate * w.reduce((s, v) => s + v * v, 0));
  for (let m = 0; m < K; m++) {
    const frame = removeMean(x.subarray(m * hop, m * hop + L)).map((v, n) => v * w[n]);
    rfftMagnitude(frame).forEach((v, k) => { S[k] += v * v * scale * (k === 0 || k === L / 2 ? 1 : 2); });
  }
  return { S: S.map((v) => v / K), segments: K };
}

// Slope of the PSD in log-log scale, after an average in logarithmic bins
export function spectralSlope(S, df, lo, hi, nBins = 15) {
  const X = [], Y = [], edge = (i) => lo * (hi / lo) ** (i / nBins);
  for (let i = 0; i < nBins; i++) {
    const a = edge(i), b = edge(i + 1);
    let sum = 0, count = 0;
    for (let k = Math.ceil(a / df - 1e-9); k * df < b && k < S.length; k++) { sum += S[k]; count++; }
    if (count && sum > 0) { X.push(Math.log10(Math.sqrt(a * b))); Y.push(Math.log10(sum / count)); }
  }
  const mx = X.reduce((s, v) => s + v, 0) / X.length, my = Y.reduce((s, v) => s + v, 0) / Y.length;
  let sxy = 0, sxx = 0;
  X.forEach((v, i) => { sxy += (v - mx) * (Y[i] - my); sxx += (v - mx) ** 2; });
  return { alpha: -sxy / sxx, intercept: my - (sxy / sxx) * mx, lo, hi };
}

function noiseColour(low, high, whole) {
  if (Math.abs(low - high) > 0.35) return "Mixture";
  const colours = [[-2, "Violet"], [-1, "Blue"], [0, "White"], [1, "Pink"], [2, "Red"]];
  return colours.reduce((a, b) => (Math.abs(b[0] - whole) < Math.abs(a[0] - whole) ? b : a))[1];
}

export function noiseSpectrum({ signal, nperseg }) {
  const { rate } = signal, x = normalise(signal.data);
  check(x.length >= 2 * nperseg, "The recording is too short for this segment length.");
  const P = periodogram(x, rate), { S, segments } = welch(x, rate, nperseg), df = rate / nperseg, nyquist = rate / 2;
  const low = spectralSlope(S, df, 0.01 * nyquist, 0.1 * nyquist), high = spectralSlope(S, df, 0.3 * nyquist, 0.95 * nyquist);
  const whole = spectralSlope(S, df, 0.01 * nyquist, 0.95 * nyquist);
  const db = (v) => 10 * Math.log10(v + 1e-20);
  return {
    rate, duration: x.length / rate, segments, df, periodogramStep: rate / x.length,
    low, high, whole, colour: noiseColour(low.alpha, high.alpha, whole.alpha),
    sound: Float32Array.from(x),
    periodogram: Float32Array.from(P, db), welch: Float32Array.from(S, db),
  };
}

// Mean on a window of M samples in each direction, zeros outside of the signal
function boxFilter(x, h, w, M) {
  const r = (M - 1) / 2, pass = (src, lines, n, lineStep, step) => {
    const out = new Float64Array(src.length), sums = new Float64Array(n + 1);
    for (let l = 0; l < lines; l++) {
      for (let i = 0; i < n; i++) sums[i + 1] = sums[i] + src[l * lineStep + i * step];
      for (let i = 0; i < n; i++) out[l * lineStep + i * step] = (sums[Math.min(n, i + r + 1)] - sums[Math.max(0, i - r)]) / M;
    }
    return out;
  };
  const rows = pass(x, h, w, w, 1);
  return h === 1 ? rows : pass(rows, w, h, 1, w);
}

export function localWiener(x, h, w, M, noisePower = null) {
  const mean = boxFilter(x, h, w, M), square = boxFilter(x.map((v) => v * v), h, w, M);
  const variance = square.map((v, i) => v - mean[i] * mean[i]);
  const nu = noisePower ?? variance.reduce((s, v) => s + v, 0) / variance.length;
  return x.map((v, i) => (variance[i] <= nu ? mean[i] : mean[i] + (1 - nu / variance[i]) * (v - mean[i])));
}

export function wienerDenoise({ signal, image, snr, window, noisePower, noise }) {
  // one channel for a sound, three for an image: the filter is applied on each channel
  const h = image ? image.h : 1, w = image ? image.w : signal.data.length;
  check(snr >= -10 && snr <= 40, "Use an SNR from -10 to 40 dB.");
  const clean = image ? Float64Array.from(image.data) : normalise(signal.data);
  const b = scaleNoise(clean, noise || randomGenerator(0).normals(clean.length), snr).noise;
  const noisy = add(clean, b), nu = noisePower === "known" ? power(b) : null;
  const C = image ? 3 : 1, channel = (x, c) => (C === 1 ? x : Float64Array.from({ length: h * w }, (_, i) => x[C * i + c]));
  const channels = Array.from({ length: C }, (_, c) => channel(noisy, c));
  const run = (M) => {
    const out = new Float64Array(clean.length);
    channels.forEach((y, c) => localWiener(y, h, w, M, nu).forEach((v, i) => { out[C * i + c] = v; }));
    return out;
  };
  const sizes = image ? [3, 5, 7, 9, 11, 15, 21] : [3, 5, 7, 11, 15, 21, 31, 41, 61, 81];
  const before = mse(clean, noisy), gains = sizes.map((M) => 10 * Math.log10(before / mse(clean, run(M))));
  const M = window === "best" ? sizes[gains.indexOf(Math.max(...gains))] : Number(window);
  const denoised = run(M), after = mse(clean, denoised);
  return {
    size: M, sizes, gains, before, after, gain: 10 * Math.log10(before / after), snr: osnr(clean, noisy), osnr: osnr(clean, denoised),
    h, w, rate: signal?.rate, clean: Float32Array.from(clean), noisy: Float32Array.from(noisy), denoised: Float32Array.from(denoised),
  };
}

// ---------------------------------------------------------------- Lab 4

// Modulus of a STFT in dB, at most 900 frames are kept for the display
export function spectrogram(x, rate, L = 1024, overlap = 0.75) {
  const S = stft(x, L, overlap), skip = Math.ceil(S.nFrames / 900), cols = Math.ceil(S.nFrames / skip);
  const data = new Float32Array(S.bins * cols), mean = new Float32Array(S.bins);
  let max = -Infinity;
  for (let m = 0; m < S.nFrames; m++) {
    for (let k = 0; k < S.bins; k++) {
      const v = Math.hypot(S.re[m * S.bins + k], S.im[m * S.bins + k]);
      mean[k] += v / S.nFrames;
      if (m % skip === 0) {
        const d = 20 * Math.log10(v + 1e-12);
        data[k * cols + m / skip] = d;
        if (d > max) max = d;
      }
    }
  }
  return { data, rows: S.bins, cols, t1: ((S.nFrames - 1) * S.hop) / rate, f1: rate / 2, max, mean: mean.map((v) => 20 * Math.log10(v + 1e-12)) };
}

export function stftDenoise({ signal, noiseSignal, method, isnr, lambda, nperseg, overlap }) {
  const { rate } = signal, clean = normalise(signal.data);
  check(isnr >= -10 && isnr <= 40, "Use an input SNR from -10 to 40 dB.");
  check(lambda >= 0 && lambda <= 100, "Use lambda from 0 to 100.");
  check(clean.length >= nperseg, "The recording is shorter than the STFT window.");
  const recorded = removeMean(resample(normalise(noiseSignal.data), noiseSignal.rate, rate));
  const { noise } = scaleNoise(clean, clean.map((_, i) => recorded[i % recorded.length]), isnr);
  const noisy = add(clean, noise);

  // noise PSD: mean of |N|^2 on the frames
  const N = stft(noise, nperseg, overlap, { boundary: false }), Y = stft(noisy, nperseg, overlap);
  const psd = new Float64Array(N.bins);
  for (let m = 0; m < N.nFrames; m++) for (let k = 0; k < N.bins; k++) psd[k] += (N.re[m * N.bins + k] ** 2 + N.im[m * N.bins + k] ** 2) / N.nFrames;

  let kept = 0;
  for (let m = 0; m < Y.nFrames; m++) {
    for (let k = 0; k < Y.bins; k++) {
      const i = m * Y.bins + k, p = Y.re[i] ** 2 + Y.im[i] ** 2, t = lambda ** 2 * psd[k];
      const g = p > t ? (method === "hard" ? 1 : 1 - t / p) : 0;
      if (g > 0) kept++;
      Y.re[i] *= g; Y.im[i] *= g;
    }
  }
  const denoised = istft(Y);
  return {
    rate, duration: clean.length / rate, kept: kept / Y.re.length,
    isnr: osnr(clean, noisy), osnr: osnr(clean, denoised),
    clean: Float32Array.from(clean), noisy: Float32Array.from(noisy), denoised: Float32Array.from(denoised),
    noisySpec: spectrogram(noisy, rate, nperseg, overlap), denoisedSpec: spectrogram(denoised, rate, nperseg, overlap),
  };
}

// ---------------------------------------------------------------- Lab 5

const roll = (x, h, w, di, dj) => {
  const out = new Float64Array(h * w), J = ((dj % w) + w) % w;
  for (let i = 0; i < h; i++) {
    const to = ((((i + di) % h) + h) % h) * w, row = x.subarray(i * w, (i + 1) * w);
    out.set(row.subarray(0, w - J), to + J);
    out.set(row.subarray(w - J), to);
  }
  return out;
};

export function waveletThreshold(y, h, w, wavelet, J, k, mode) {
  const c = wavedec2(y, h, w, wavelet, J), sigma = median(c.levels[0].details[2].map(Math.abs)) / 0.6745, T = k * sigma;
  let kept = 0, total = 0;
  for (const { details } of c.levels) {
    for (const d of details) {
      for (let i = 0; i < d.length; i++) {
        const m = Math.abs(d[i]);
        d[i] = m <= T ? 0 : mode === "hard" ? d[i] : d[i] - Math.sign(d[i]) * T;
        if (m > T) kept++;
      }
      total += d.length;
    }
  }
  return { x: waverec2(c, wavelet), coefficients: c, sigma, T, kept: kept / total };
}

// All the sub-bands in one image: modulus, each band divided by its maximum
function mosaic({ approx, levels }) {
  const top = levels[0], H = 2 * top.h, W = 2 * top.w, out = new Float32Array(H * W);
  const paste = (band, h, w, i0, j0) => {
    const m = maxAbs(band) || 1;
    for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) out[(i0 + i) * W + j0 + j] = Math.abs(band[i * w + j]) / m;
  };
  for (const { h, w, details: [cH, cV, cD] } of levels) {
    paste(cH, h, w, h, 0); paste(cV, h, w, 0, w); paste(cD, h, w, h, w);
  }
  const last = levels[levels.length - 1];
  paste(approx, last.h, last.w, 0, 0);
  return { data: out, h: H, w: W };
}

export function waveletDenoise({ image, isnr, wavelet, level, mode, k, shifts, noise, onProgress }) {
  const { h, w } = image, clean = luminance(image), deepest = maxLevel(Math.min(h, w), wavelet);
  check(isnr >= -10 && isnr <= 40, "Use an input SNR from -10 to 40 dB.");
  check(k >= 0 && k <= 20, "Use a threshold factor k from 0 to 20.");
  check(level >= 1 && level <= deepest, `Use a level from 1 to ${deepest} with ${wavelet} on this image.`);
  const scaled = scaleNoise(clean, noise || randomGenerator(0).normals(h * w), isnr), noisy = add(clean, scaled.noise);
  const single = waveletThreshold(noisy, h, w, wavelet, level, k, mode);
  let denoised = single.x;
  if (shifts > 1) {
    denoised = new Float64Array(h * w);
    for (let a = 0; a < shifts; a++) {
      for (let b = 0; b < shifts; b++) {
        const r = roll(waveletThreshold(roll(noisy, h, w, a, b), h, w, wavelet, level, k, mode).x, h, w, -a, -b);
        for (let i = 0; i < r.length; i++) denoised[i] += r[i] / shifts ** 2;
        onProgress?.((a * shifts + b + 1) / shifts ** 2);
      }
    }
  }
  return {
    h, w, isnr: osnr(clean, noisy), osnr: osnr(clean, denoised), single: osnr(clean, single.x),
    sigma: scaled.sigma, estimated: single.sigma, T: single.T, kept: single.kept,
    clean: Float32Array.from(clean), noisy: Float32Array.from(noisy), denoised: Float32Array.from(denoised),
    before: mosaic(wavedec2(noisy, h, w, wavelet, level)), after: mosaic(single.coefficients),
  };
}

// ---------------------------------------------------------------- Lab 6

const pathResult = (r) => ({
  lambdas: r.lambdas, scores: r.scores, lambda: r.best.lambda, sparse: r.best.osnr, nonZero: r.best.nonZero,
  estimate: Float32Array.from(r.best.estimate),
});

export function inpainting({ signal, image, p, isnr, rule, dictionary, L, mask, noise, nLambda = 20, nIter = 30, onProgress }) {
  check(p >= 0.05 && p <= 0.95, "Use a share of observed samples from 5 to 95 %.");
  check(isnr >= 0 && isnr <= 60, "Use an input SNR from 0 to 60 dB.");
  const random = randomGenerator(0);
  const x = image ? luminance(image) : normalise(signal.data), n = x.length;
  mask = mask || Uint8Array.from({ length: n }, () => (random.uniform() < p ? 1 : 0));
  check(image || n >= 2 * L, "The recording is shorter than two STFT windows.");
  const { noise: b, sigma } = scaleNoise(x, noise || random.normals(n), isnr);
  const y = x.map((v, i) => mask[i] * (v + b[i]));
  let dict;
  if (!image) dict = stftDictionary(n, L);
  else if (dictionary.startsWith("undecimated-")) dict = undecimatedDictionary(image.h, image.w, dictionary.slice(12), 4);
  else dict = orthogonalDictionary(image.h, image.w, dictionary, 4);
  const interpolated = image ? interpolate2d(y, mask, image.h, image.w) : interpolate1d(y, mask);
  const r = solvePath({ x, step: inpaintingStep(y, mask), L: 1, dict, rule, nLambda, nIter, onProgress });
  return {
    ...pathResult(r), h: image?.h, w: image?.w, rate: signal?.rate, sigma, count: n,
    observed: mask.reduce((s, v) => s + v, 0) / n, observedScore: osnr(x, y), interpolation: osnr(x, interpolated),
    clean: Float32Array.from(x), y: Float32Array.from(y), interpolated: Float32Array.from(interpolated), mask,
    spectrograms: image ? null : [x, y, interpolated, r.best.estimate].map((s) => spectrogram(s, signal.rate, 1024)),
  };
}

export function compressedSensing({ signal, image, ratio, isnr, rule, matrix, noise, nLambda = 20, nIter = 50, onProgress }) {
  check(isnr >= 0 && isnr <= 60, "Use an input SNR from 0 to 60 dB.");
  const x = image ? luminance(image) : normalise(signal.data), N = x.length, M = Math.floor(ratio * N);
  const A = matrix || gaussianMatrix(M, N, 0);
  const z = multiply(A, M, N, x), { noise: b, sigma } = scaleNoise(z, noise || randomGenerator(1).normals(M), isnr), y = add(z, b);
  const L = lipschitz(A, M, N), basic = minimumNorm(A, M, N, y);
  const dict = image ? orthogonalDictionary(image.h, image.w, "db4", 3) : stftDictionary(N, 1024);
  const step = (u) => {
    const Au = multiply(A, M, N, u);
    for (let m = 0; m < M; m++) Au[m] = (y[m] - Au[m]) / L;
    return multiplyTransposed(A, M, N, Au);
  };
  const r = solvePath({ x, step, L, dict, rule, nLambda, nIter, onProgress });
  return {
    ...pathResult(r), h: image?.h, w: image?.w, rate: signal?.rate, M, N, sigma, L,
    minimum: osnr(x, basic), clean: Float32Array.from(x), basic: Float32Array.from(basic), y: Float32Array.from(y),
  };
}
