// The page: navigation, forms, and the display of the results of each experiment.
import { resample } from "./dsp.js";
import { MAX_SECONDS, readAudio, readImage, writeWav } from "./media.js";
import { COLORS, curves, heatmap, images, number } from "./plots.js";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

// ---------------------------------------------------------------- navigation
// The address contains the open panel (#lab3 or #lab3-wiener), so it can be shared

function openPanel() {
  const id = location.hash.slice(1) || "lab1", name = id.split("-")[0];
  const lab = $$(".lab").find((section) => section.dataset.lab === name) || $(".lab");
  $$(".lab").forEach((section) => { section.hidden = section !== lab; });
  const panels = $$(".panel", lab), panel = panels.find((p) => p.dataset.panel === id) || panels[0];
  panels.forEach((p) => { p.hidden = p !== panel; });
  $$(".lab-nav a").forEach((a) => (a.hash === `#${lab.dataset.lab}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  $$(".tab", lab).forEach((a) => (a.hash === `#${panel.dataset.panel}` ? a.setAttribute("aria-current", "true") : a.removeAttribute("aria-current")));
  document.title = `${lab.dataset.title} · Signal Labs Studio`;
}

window.addEventListener("hashchange", openPanel);
openPanel();

// ---------------------------------------------------------------- inputs

const cache = new Map();

async function bundled(name) {
  if (!cache.has(name)) {
    const response = await fetch(`data/${name}`).catch(() => null);
    if (!response?.ok) throw new Error(`The sample ${name} could not be loaded.`);
    cache.set(name, await response.blob());
  }
  return cache.get(name);
}

// The file chosen by the user becomes one more choice in the list of samples
function setFile(form, file) {
  const select = form.elements.source;
  let option = $("option[value=file]", select);
  if (!option) {
    option = new Option("", "file");
    select.append(option);
  }
  option.textContent = file.name;
  form.file = file;
  select.value = "file";
  $(".drop-title", form).textContent = file.name;
  select.dispatchEvent(new Event("change", { bubbles: true }));
}

const isAudio = (name) => /\.wav$/.test(name);

async function loadSource(form, options = {}) {
  const value = form.elements.source.value, own = value === "file", blob = own ? form.file : await bundled(value);
  const name = own ? form.file.name : value;
  const audio = own ? form.dataset.accept === "audio" || (form.dataset.accept === "both" && !blob.type.startsWith("image/")) : isAudio(value);
  return audio ? { name, signal: await readAudio(blob) } : { name, image: await readImage(blob, options.crop?.(own)) };
}

// ---------------------------------------------------------------- results

const metrics = (items) => `<div class="metric-grid">${items.map(([label, value], i) => `<div class="metric${i ? "" : " accent"}"><span>${label}</span><strong>${value}</strong></div>`).join("")}</div>`;
const db = (v) => `${v.toFixed(2).replace("-0.00", "0.00").replace("-", "−")} dB`;
const signedDb = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)} dB`;
const slope = (fit) => fit.alpha.toFixed(2).replace("-0.00", "0.00").replace("-", "−");
const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const details = (...parts) => `<div class="details">${parts.filter(Boolean).map((p) => escape(String(p))).join(" · ")}</div>`;

let players = [];

function audio(parent, rate, clips) {
  const row = document.createElement("div");
  row.className = "audio-row";
  for (const [label, x] of clips) {
    const url = URL.createObjectURL(writeWav(x, rate)), box = document.createElement("label"), player = document.createElement("audio");
    players.push({ parent, url });
    player.controls = true;
    player.src = url;
    box.append(label, player);
    row.append(box);
  }
  parent.append(row);
}

const wave = (y, rate, label, color, extra = {}) => ({ y, x0: 0, dx: 1 / rate, label, color, width: 1, ...extra });

// 10 ms around the loudest sample, with the clean signal as a thick line behind the others
function zoom(out, clean, rate, others) {
  let centre = 0;
  clean.forEach((v, i) => { if (Math.abs(v) > Math.abs(clean[centre])) centre = i; });
  const n = Math.round(0.01 * rate), from = Math.max(0, Math.min(clean.length - n, centre - (n >> 1)));
  const part = (y, label, color, extra) => ({ y: y.subarray(from, from + n), x0: (1000 * from) / rate, dx: 1000 / rate, label, color, width: 2, ...extra });
  curves(out, { title: "Zoom on 10 ms", xlabel: "Time (ms)", ylabel: "Amplitude", xunit: " ms", series: [part(clean, "Clean", COLORS.grey, { width: 5, alpha: 0.5 }), ...others.map((o) => part(...o))] });
}

const experiments = {
  guitarTuner: {
    show(out, r, name) {
      out.innerHTML = metrics([["Detected note", r.note], ["Fundamental", `${r.fundamental.toFixed(2)} Hz`], ["Accuracy", `${r.cents} cent${r.cents > 1 ? "s" : ""}`], ["Dominant peak", `${r.dominant.toFixed(2)} Hz`]])
        + details(name, `${r.rate} Hz`, `${r.duration.toFixed(2)} s`, `reference ${r.reference} Hz (${r.signed >= 0 ? "+" : "−"}${r.error.toFixed(2)} Hz)`, r.harmonic > 1 ? `the dominant peak is the harmonic ${r.harmonic}` : "the dominant peak is the fundamental");
      audio(out, r.rate, [["Recording", r.sound]]);
      curves(out, { title: "Time domain (first 3 s)", xlabel: "Time (s)", ylabel: "Amplitude", xunit: " s", series: [wave(r.sound.subarray(0, 3 * r.rate), r.rate, "", COLORS.coral)] });
      curves(out, { title: "One-sided magnitude spectrum", xlabel: "Frequency (Hz)", ylabel: "Magnitude", xunit: " Hz", xlim: [50, 400], series: [{ ...r.spectrum, color: COLORS.teal }], mark: { x: r.fundamental, label: `${r.note}, ${r.fundamental.toFixed(2)} Hz`, color: COLORS.coral } });
    },
  },

  resizeImage: {
    show(out, r, name, p) {
      const label = { subsample: "Subsampling", reduce: "Fourier reduction", enlarge: "Fourier enlargement", linear: "Linear interpolation" }[p.operation];
      out.innerHTML = details(name, `${r.w} × ${r.h}`, r.result && `result ${r.W} × ${r.H}`);
      const original = { title: "Original", data: r.original, h: r.h, w: r.w }, spectrum = { title: "Spectrum of the original", data: r.spectrum, h: r.h, w: r.w, scale: "range" };
      if (!r.result) return images(out, [original, spectrum]);
      images(out, [original, { title: `${label} ×${p.factor}`, data: r.result, h: r.H, w: r.W, pixelated: r.W < 600 }]);
      images(out, [spectrum, { title: "Spectrum of the result", data: r.resultSpectrum, h: r.H, w: r.W, scale: "range", pixelated: r.W < 600 }]);
    },
  },

  delayEffect: {
    show(out, r, name, p) {
      const iir = p.mode === "iir";
      out.innerHTML = metrics([["Model", p.mode.toUpperCase()], ["Delay", `${p.delay} ms`], ["Delay in samples", r.samples], ["Stability", r.stable ? "Stable" : "Unstable"]])
        + details(name, `${r.rate} Hz`, `${r.duration.toFixed(2)} s`, `alpha ${p.alpha}`, iir && `beta ${p.beta}`, r.added > 0.005 && `${r.added.toFixed(2)} s added at the end for the last echoes`);
      audio(out, r.rate, [["Input", r.input], ["Filtered", r.output]]);
      curves(out, { title: "Waveforms (first 3 s)", xlabel: "Time (s)", ylabel: "Amplitude", xunit: " s", series: [wave(r.output.subarray(0, 3 * r.rate), r.rate, "Filtered", COLORS.coral), wave(r.input.subarray(0, 3 * r.rate), r.rate, "Input", COLORS.teal, { alpha: 0.75 })] });
      curves(out, { title: "Magnitude spectrum", xlabel: "Frequency (Hz)", ylabel: "Magnitude", xunit: " Hz", xlim: [0, Math.min(r.rate / 2, 4000)], series: [{ y: r.outputSpectrum, x0: 0, dx: r.df, label: "Filtered", color: COLORS.coral, width: 1 }, { y: r.inputSpectrum, x0: 0, dx: r.df, label: "Input", color: COLORS.teal, width: 1, alpha: 0.75 }] });
      curves(out, { title: iir ? "Impulse response (first 12 echoes)" : "Impulse response", xlabel: "Time (s)", ylabel: "h[t]", xunit: " s", height: 220, series: [{ x: r.impulse.map((v) => v.x), y: r.impulse.map((v) => v.y), color: COLORS.teal, stems: true, dots: true }] });
    },
  },

  filterImage: {
    show(out, r, name, p) {
      const label = { gradient: "Gradient magnitude", sobel: "Sobel magnitude", average: `Averaging ${p.size} × ${p.size}`, gaussian: `Gaussian, sigma = ${p.sigma}` }[p.operation];
      out.innerHTML = details(name, `${r.w} × ${r.h}`, r.edges ? `largest value ${r.max.toFixed(3)}, shown in white` : `kernel ${r.kernel} × ${r.kernel}`);
      const size = { h: r.h, w: r.w };
      images(out, [{ title: "Original", data: r.original, ...size }, { title: label, data: r.result, ...size }]);
      images(out, [{ title: "Spectrum of the original", data: r.spectrum, ...size, scale: "range" }, { title: "Spectrum of the result", data: r.resultSpectrum, ...size, scale: "range" }]);
    },
  },

  noiseSpectrum: {
    show(out, r, name) {
      out.innerHTML = metrics([["Colour", r.colour], ["Alpha, low band", slope(r.low)], ["Alpha, high band", slope(r.high)], ["Alpha, whole band", slope(r.whole)]])
        + details(name, `${r.rate} Hz`, `${r.duration.toFixed(2)} s`, `${r.segments} segments averaged`, `Welch resolution ${number(r.df)} Hz`);
      audio(out, r.rate, [["Noise", r.sound]]);
      const line = (fit, label) => {
        const x = Array.from({ length: 20 }, (_, i) => fit.lo * (fit.hi / fit.lo) ** (i / 19));
        return { x, y: x.map((f) => 10 * (fit.intercept - fit.alpha * Math.log10(f))), color: COLORS.violet, width: 2.5, dash: [7, 5], label, hideValue: true };
      };
      curves(out, {
        title: "Power spectral density", xlabel: "Frequency (Hz)", ylabel: "PSD (dB/Hz)", unit: " dB", xunit: " Hz", xlog: true, height: 360, xlim: [Math.min(r.df, 2), r.rate / 2],
        series: [
          { y: r.periodogram, x0: 0, dx: r.periodogramStep, label: "Periodogram", color: COLORS.teal, width: 1, alpha: 0.4 },
          { y: r.welch, x0: 0, dx: r.df, label: "Welch", color: COLORS.coral, width: 2.5 },
          line(r.low, "Fitted slopes"), line(r.high, ""),
        ],
      });
      curves(out, { title: "The noise (first 50 ms)", xlabel: "Time (s)", ylabel: "Amplitude", xunit: " s", height: 220, series: [wave(r.sound.subarray(0, Math.round(0.05 * r.rate)), r.rate, "", COLORS.teal)] });
    },
  },

  wienerDenoise: {
    show(out, r, name, p) {
      out.innerHTML = metrics([["Gain", signedDb(r.gain)], ["Input SNR", db(r.snr)], ["Output SNR", db(r.osnr)], ["Window", r.rate ? `${r.size} samples` : `${r.size} × ${r.size}`]])
        + details(name, `MSE ${r.before.toExponential(2)} before, ${r.after.toExponential(2)} after`, `noise power ${p.noisePower}`, p.window === "best" && "window with the lowest error");
      if (r.rate) {
        audio(out, r.rate, [["Clean", r.clean], ["Noisy", r.noisy], ["Denoised", r.denoised]]);
        curves(out, { title: "Waveforms", xlabel: "Time (s)", ylabel: "Amplitude", xunit: " s", series: [wave(r.noisy, r.rate, "Noisy", COLORS.grey, { alpha: 0.8 }), wave(r.denoised, r.rate, "Denoised", COLORS.coral), wave(r.clean, r.rate, "Clean", COLORS.teal, { alpha: 0.8 })] });
      } else {
        const size = { h: r.h, w: r.w, rgb: true };
        images(out, [{ title: "Clean", data: r.clean, ...size }, { title: `Noisy (${db(r.snr)})`, data: r.noisy, ...size }, { title: `Denoised (${db(r.osnr)})`, data: r.denoised, ...size }]);
      }
      curves(out, { title: "Gain for each window size", xlabel: r.rate ? "Window (samples)" : "Window (pixels)", ylabel: "Gain (dB)", unit: " dB", height: 230, series: [{ x: r.sizes, y: r.gains, color: COLORS.teal, dots: true, width: 2 }], mark: { x: r.size, label: `window ${r.size}`, color: COLORS.coral, low: true } });
    },
  },

  stftDenoise: {
    async prepare(params) {
      return { noiseSignal: await readAudio(await bundled(params.noiseFile)) };
    },
    show(out, r, name, p) {
      out.innerHTML = metrics([["Output SNR", db(r.osnr)], ["Input SNR", db(r.isnr)], ["Improvement", signedDb(r.osnr - r.isnr)], ["Coefficients kept", `${(100 * r.kept).toFixed(1)}%`]])
        + details(name, p.noiseFile.replace("noise", "Noise ").replace(".wav", ""), p.method === "hard" ? "hard thresholding" : "spectral subtraction", `lambda ${p.lambda}`, `${r.rate} Hz`, `${r.duration.toFixed(2)} s`);
      audio(out, r.rate, [["Clean", r.clean], ["Noisy", r.noisy], ["Denoised", r.denoised]]);
      curves(out, { title: "Waveforms", xlabel: "Time (s)", ylabel: "Amplitude", xunit: " s", series: [wave(r.noisy, r.rate, "Noisy", COLORS.grey), wave(r.denoised, r.rate, "Denoised", COLORS.coral, { alpha: 0.85 })] });
      zoom(out, r.clean, r.rate, [[r.noisy, "Noisy", COLORS.teal, { width: 1, alpha: 0.8 }], [r.denoised, "Denoised", COLORS.coral]]);
      const pair = document.createElement("div"), df = r.rate / 2 / (r.noisySpec.rows - 1), top = Math.max(r.noisySpec.max, r.denoisedSpec.max);
      pair.className = "pair";
      out.append(pair);
      heatmap(pair, { title: "Noisy spectrogram", ...r.noisySpec, vmax: top });
      heatmap(pair, { title: "Denoised spectrogram", ...r.denoisedSpec, vmax: top });
      curves(out, { title: "Average STFT magnitude", xlabel: "Frequency (Hz)", ylabel: "Magnitude (dB)", unit: " dB", xunit: " Hz", series: [{ y: r.noisySpec.mean, x0: 0, dx: df, label: "Noisy", color: COLORS.grey, width: 2 }, { y: r.denoisedSpec.mean, x0: 0, dx: df, label: "Denoised", color: COLORS.coral, width: 2 }] });
    },
  },

  waveletDenoise: {
    show(out, r, name, p) {
      out.innerHTML = metrics([["Output SNR", db(r.osnr)], ["Input SNR", db(r.isnr)], ["Improvement", signedDb(r.osnr - r.isnr)], ["Details kept", `${(100 * r.kept).toFixed(1)}%`]])
        + details(name, `${r.w} × ${r.h}`, `${p.wavelet}, J = ${p.level}, ${p.mode}`, `T = ${p.k} × ${r.estimated.toFixed(4)} = ${r.T.toFixed(4)}`, `true sigma ${r.sigma.toFixed(4)}`, p.shifts > 1 && `${p.shifts ** 2} shifts, ${db(r.single)} without them`);
      const size = { h: r.h, w: r.w };
      images(out, [{ title: "Clean", data: r.clean, ...size }, { title: `Noisy (${db(r.isnr)})`, data: r.noisy, ...size }, { title: `Denoised (${db(r.osnr)})`, data: r.denoised, ...size }]);
      images(out, [{ title: "Coefficients of the noisy image", ...r.before, colormap: "magma" }, { title: "After the thresholding", ...r.after, colormap: "magma" }]);
    },
  },

  inpainting: {
    crop: (own) => ({ size: 256, from: own ? null : [271, 60] }),
    prepare(params) {
      // 4 s at 16 kHz, like in the notebook
      const limits = { nLambda: 20, nIter: 30 };
      if (params.signal) {
        const { data, rate } = params.signal, short = data.subarray(0, 4 * rate);
        return { nLambda: 12, nIter: 20, signal: { rate: 16000, data: resample(short, rate, 16000) } };
      }
      return params.dictionary.startsWith("undecimated") ? { nLambda: 10, nIter: 15 } : limits;
    },
    show(out, r, name, p) {
      const method = p.image ? p.dictionary.replace("-", " ") : `STFT, L = ${p.L}`;
      out.innerHTML = metrics([["Sparse reconstruction", db(r.sparse)], ["Linear interpolation", db(r.interpolation)], ["Observed signal", db(r.observedScore)], ["Samples observed", `${(100 * r.observed).toFixed(1)}%`]])
        + details(name, `${r.count} ${p.image ? "pixels" : "samples"}`, method, `${rules[p.rule]}, lambda ${number(r.lambda)}`, `${(100 * r.nonZero).toFixed(1)}% of the coefficients are not zero`);
      if (p.image) {
        const size = { h: r.h, w: r.w };
        images(out, [{ title: "Clean", data: r.clean, ...size }, { title: `Observed (${db(r.observedScore)})`, data: r.y, ...size }, { title: `Interpolation (${db(r.interpolation)})`, data: r.interpolated, ...size }, { title: `Sparse (${db(r.sparse)})`, data: r.estimate, ...size }]);
      } else {
        audio(out, r.rate, [["Clean", r.clean], ["Observed", r.y], ["Interpolation", r.interpolated], ["Sparse", r.estimate]]);
        zoom(out, r.clean, r.rate, [[r.interpolated, "Interpolation", COLORS.teal], [r.estimate, "Sparse", COLORS.coral]]);
        const pair = document.createElement("div"), top = r.spectrograms[0].max;
        pair.className = "pair";
        out.append(pair);
        ["Clean", "Observed", "Interpolation", "Sparse"].forEach((title, i) => heatmap(pair, { title, ...r.spectrograms[i], vmax: top, height: 250 }));
      }
      lambdaPath(out, r);
    },
  },

  compressedSensing: {
    crop: (own) => ({ size: 256, from: own ? null : [271, 60], output: 64 }),
    prepare(params) {
      const limits = { nLambda: 12, nIter: 30 };
      if (!params.signal) return limits;
      const { data, rate } = params.signal, x = resample(data.subarray(0, 10 * rate), rate, 16000), N = 4096;
      if (x.length < N) throw new Error("The recording is too short, 0.26 s is needed.");
      const start = Math.min(Math.round(1.8 * 16000), x.length - N);
      return { ...limits, signal: { rate: 16000, data: x.slice(start, start + N) } };
    },
    show(out, r, name, p) {
      out.innerHTML = metrics([["Sparse reconstruction", db(r.sparse)], ["Minimum norm", db(r.minimum)], ["Measurements M", r.M], ["Unknowns N", r.N]])
        + details(name, `M / N = ${p.ratio}`, `${rules[p.rule]}, lambda ${number(r.lambda)}`, `${(100 * r.nonZero).toFixed(1)}% of the coefficients are not zero`);
      if (p.image) {
        const size = { h: r.h, w: r.w, pixelated: true };
        images(out, [{ title: "Clean", data: r.clean, ...size }, { title: `Minimum norm (${db(r.minimum)})`, data: r.basic, ...size }, { title: `Sparse (${db(r.sparse)})`, data: r.estimate, ...size }]);
      } else {
        audio(out, r.rate, [["Clean", r.clean], ["Minimum norm", r.basic], ["Sparse", r.estimate]]);
        zoom(out, r.clean, r.rate, [[r.basic, "Minimum norm", COLORS.teal], [r.estimate, "Sparse", COLORS.coral]]);
      }
      curves(out, { title: `The ${r.M} measurements`, xlabel: "m", ylabel: "y[m]", height: 220, series: [{ y: r.y, x0: 0, dx: 1, color: COLORS.teal, width: 1 }] });
      lambdaPath(out, r);
    },
  },
};

const rules = { soft: "soft thresholding", hard: "hard thresholding", wiener: "empirical Wiener" };

function lambdaPath(out, r) {
  curves(out, { title: "Output SNR along the path of lambda", xlabel: "Lambda", ylabel: "Output SNR (dB)", unit: " dB", xlog: true, height: 240, series: [{ x: r.lambdas, y: r.scores, color: COLORS.teal, dots: true, width: 2 }], mark: { x: r.lambda, label: "best lambda", color: COLORS.coral, low: true } });
}

// ---------------------------------------------------------------- forms

// Some settings only exist for one method: data-when="operation:average" or data-when="source:audio"
function updateControls(form) {
  const source = form.elements.source.value;
  const kind = source === "file" ? (form.file.type.startsWith("image/") ? "image" : "audio") : isAudio(source) ? "audio" : "image";
  for (const label of $$("[data-when]", form)) {
    const [name, values] = label.dataset.when.split(":");
    label.hidden = !values.split(",").includes(name === "source" ? kind : form.elements[name].value);
    $$("input, select", label).forEach((input) => { input.disabled = label.hidden; });
  }
}

function readSettings(form) {
  const params = {};
  for (const input of form.elements) {
    if (!input.name || input.disabled || input.name === "source") continue;
    params[input.name] = input.type === "number" || "number" in input.dataset ? Number(input.value) : input.value;
  }
  return params;
}

for (const form of $$("form[data-task]")) {
  const experiment = experiments[form.dataset.task], button = $(".primary", form), panel = form.closest(".panel");
  const status = $(".status", panel), out = $(".results", panel), text = button.innerHTML;
  let run = null;

  const finish = (message) => {
    run?.worker?.terminate();
    run = null;
    button.innerHTML = text;
    button.classList.remove("running");
    status.textContent = message;
  };

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (run) return finish("Stopped.");
    const current = { worker: null };
    run = current;
    button.textContent = "Stop";
    button.classList.add("running");
    status.textContent = "Loading…";
    out.classList.add("stale");
    try {
      const settings = readSettings(form), { name, ...source } = await loadSource(form, experiment);
      let params = { ...settings, ...source };
      params = { ...params, ...(await experiment.prepare?.(params)) };
      if (run !== current) return;
      status.textContent = "Computing…";
      const begin = performance.now();
      const worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
      current.worker = worker;
      const result = await new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => {
          if (data.progress !== undefined) status.textContent = `Computing… ${Math.round(100 * data.progress)}%`;
          else if (data.error) reject(new Error(data.error));
          else resolve(data.result);
        };
        worker.onerror = () => reject(new Error("The computation failed, try a smaller file."));
        worker.postMessage({ task: form.dataset.task, params });
      });
      players = players.filter((p) => { if (p.parent === out) URL.revokeObjectURL(p.url); return p.parent !== out; });
      out.replaceChildren();
      experiment.show(out, result, name, params);
      out.classList.remove("stale");
      const cut = source.signal && source.signal.data.length >= MAX_SECONDS * source.signal.rate ? ` Only the first ${MAX_SECONDS} s are used.` : "";
      finish(`Done in ${((performance.now() - begin) / 1000).toFixed(1)} s.${cut}`);
    } catch (error) {
      if (run === current) finish(error.message);
    }
  });

  form.addEventListener("change", (event) => {
    if (event.target.type === "file") {
      if (event.target.files[0]) setFile(form, event.target.files[0]);
      event.target.value = "";
    }
    updateControls(form);
  });

  const zone = $(".dropzone", form);
  for (const type of ["dragenter", "dragover"]) zone.addEventListener(type, (event) => { event.preventDefault(); zone.classList.add("over"); });
  for (const type of ["dragleave", "drop"]) zone.addEventListener(type, () => zone.classList.remove("over"));
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    if (event.dataTransfer.files[0]) { setFile(form, event.dataTransfer.files[0]); updateControls(form); }
  });
  updateControls(form);
}
