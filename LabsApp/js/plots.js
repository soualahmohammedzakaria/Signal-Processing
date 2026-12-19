// Small plotting functions on canvas: curves, spectrograms and images.

export const COLORS = { teal: "#0077a3", coral: "#d97757", violet: "#7a52b3", grey: "#9aa3aa" };
const INK = "#17212b", MUTED = "#66727d", GRID = "#e9e4da";
const FONT = "12px 'DM Mono', monospace", TITLE = "600 14px 'Space Grotesk', sans-serif";

const MAGMA = [
  [0, 0, 4], [10, 8, 34], [29, 17, 71], [54, 16, 107], [81, 18, 124], [106, 28, 129], [131, 38, 129], [156, 46, 127], [183, 55, 121],
  [208, 65, 111], [231, 82, 99], [245, 107, 92], [252, 137, 97], [254, 167, 114], [254, 196, 136], [253, 226, 163], [252, 253, 191],
];

function magma(t) {
  const p = Math.min(1, Math.max(0, t)) * 16, i = Math.min(15, Math.floor(p)), u = p - i;
  return MAGMA[i].map((c, k) => c + u * (MAGMA[i + 1][k] - c));
}

export function number(v) {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(1).replace("e+", "e").replace(".0e", "e");
  return String(Number(v.toPrecision(a >= 1000 ? 5 : 3)));
}

function linearTicks(lo, hi, count) {
  const raw = (hi - lo) / count, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].find((m) => m * p >= raw) * p;
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; k++) out.push(Number((k * step).toPrecision(12)));
  return out;
}

function logTicks(lo, hi) {
  const out = [], a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi)), dense = b - a <= 2;
  for (let e = a; e <= b; e++) for (const m of dense ? [1, 2, 5] : [1]) out.push(Number((m * 10 ** e).toPrecision(3)));
  return out.filter((v) => v >= lo * 0.999 && v <= hi * 1.001);
}

// A canvas that is drawn again when its width changes, with a tooltip
function figure(parent, height, label, draw) {
  const box = document.createElement("div"), canvas = document.createElement("canvas"), tip = document.createElement("div");
  box.className = "plot";
  tip.className = "tooltip";
  tip.hidden = true;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", label);
  box.append(canvas, tip);
  parent.append(box);
  let hover = null, width = 0;
  const render = () => {
    if (!width) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    const info = draw(ctx, width, height, hover);
    tip.hidden = !info;
    if (info) {
      tip.textContent = info.text;
      const flip = info.x > width / 2;
      tip.style.left = flip ? "" : `${info.x + 12}px`;
      tip.style.right = flip ? `${width - info.x + 12}px` : "";
      tip.style.top = `${info.y}px`;
    }
  };
  new ResizeObserver(([entry]) => {
    const next = Math.floor(entry.contentRect.width);
    if (next && next !== width) { width = next; render(); }
  }).observe(box);
  canvas.addEventListener("pointermove", (event) => {
    const r = canvas.getBoundingClientRect();
    hover = { x: event.clientX - r.left, y: event.clientY - r.top };
    requestAnimationFrame(render);
  });
  canvas.addEventListener("pointerleave", () => { hover = null; requestAnimationFrame(render); });
  document.fonts?.ready.then(render);
}

function axes(ctx, frame, { title, xlabel, ylabel, xticks, yticks, X, Y, grid = true }) {
  const { left, top, right, bottom } = frame;
  ctx.font = TITLE; ctx.fillStyle = INK; ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
  ctx.fillText(title, left, 22);
  ctx.font = FONT; ctx.lineWidth = 1; ctx.strokeStyle = GRID; ctx.fillStyle = MUTED;
  ctx.textAlign = "center";
  for (const t of xticks) {
    const x = Math.round(X(t)) + 0.5;
    if (grid) { ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke(); }
    ctx.fillText(number(t), x, bottom + 17);
  }
  ctx.fillText(xlabel, (left + right) / 2, bottom + 36);
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const t of yticks) {
    const y = Math.round(Y(t)) + 0.5;
    if (grid) { ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke(); }
    ctx.fillText(number(t), left - 7, y);
  }
  ctx.save();
  ctx.translate(13, (top + bottom) / 2); ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(ylabel, 0, 0);
  ctx.restore();
  ctx.strokeStyle = "#bcb3a6";
  ctx.strokeRect(left + 0.5, top + 0.5, right - left, bottom - top);
}

// series: { label, color, y, and x (array) or x0 and dx, width, alpha, dots, stems, dash }
export function curves(parent, { title, xlabel, ylabel, series, xlog = false, xlim, ylim, height = 270, unit = "", xunit = "", mark }) {
  const at = (s, i) => (s.x ? s.x[i] : s.x0 + i * s.dx);
  const find = (s, v) => {
    if (!s.x) return Math.min(s.y.length - 1, Math.max(0, Math.round((v - s.x0) / s.dx)));
    let best = 0;
    for (let i = 1; i < s.x.length; i++) {
      const f = xlog ? Math.log : Number;
      if (Math.abs(f(s.x[i]) - f(v)) < Math.abs(f(s.x[best]) - f(v))) best = i;
    }
    return best;
  };
  let [x0, x1] = xlim || [Infinity, -Infinity];
  if (!xlim) {
    for (const s of series) for (const i of [0, s.y.length - 1]) { x0 = Math.min(x0, at(s, i)); x1 = Math.max(x1, at(s, i)); }
    if (series.some((s) => s.dots)) {     // some room for the dots of the two ends
      const room = xlog ? (x1 / x0) ** 0.03 : 0.03 * (x1 - x0);
      [x0, x1] = xlog ? [x0 / room, x1 * room] : [x0 - room, x1 + room];
    }
  }
  let [y0, y1] = ylim || [Infinity, -Infinity];
  if (!ylim) {
    for (const s of series) {
      for (let i = 0; i < s.y.length; i++) {
        const x = at(s, i);
        if (x >= x0 && x <= x1) { if (s.y[i] < y0) y0 = s.y[i]; if (s.y[i] > y1) y1 = s.y[i]; }
      }
      if (s.stems) y0 = Math.min(y0, 0);
    }
    const margin = 0.05 * (y1 - y0) || 1;
    if (y0 !== 0 || series.some((s) => s.dots && !s.stems)) y0 -= margin;
    y1 += margin;
  }

  figure(parent, height, `${title}. ${xlabel}, ${ylabel}.`, (ctx, width, h, hover) => {
    const frame = { left: 72, right: width - 22, top: 36, bottom: h - 46 };
    const legend = series.filter((s) => s.label);
    if (legend.length > 1) {
      // the legend goes under the title, on one or more lines
      ctx.font = FONT;
      let x = frame.left, y = 42;
      for (const s of legend) {
        const size = 26 + ctx.measureText(s.label).width + 16;
        if (x > frame.left && x + size > width) { x = frame.left; y += 17; }
        ctx.strokeStyle = s.color; ctx.lineWidth = 3; ctx.setLineDash(s.dash || []);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 18, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = INK; ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(s.label, x + 25, y);
        x += size;
      }
      frame.top = y + 16;
    }
    const f = xlog ? Math.log10 : Number, a = f(x0), b = f(x1);
    const X = (v) => frame.left + ((f(v) - a) / (b - a)) * (frame.right - frame.left);
    const Y = (v) => frame.bottom - ((v - y0) / (y1 - y0)) * (frame.bottom - frame.top);
    const xticks = xlog ? logTicks(x0, x1) : linearTicks(x0, x1, Math.max(3, Math.min(8, width / 95)));
    axes(ctx, frame, { title, xlabel, ylabel, xticks, yticks: linearTicks(y0, y1, 5), X, Y });

    ctx.save();
    ctx.beginPath(); ctx.rect(frame.left, frame.top, frame.right - frame.left, frame.bottom - frame.top); ctx.clip();
    for (const s of series) {
      ctx.strokeStyle = ctx.fillStyle = s.color;
      ctx.globalAlpha = s.alpha ?? 1;
      ctx.lineWidth = s.width ?? 1.5;
      ctx.lineJoin = "round";
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      if (s.stems) {
        for (let i = 0; i < s.y.length; i++) { ctx.moveTo(X(at(s, i)), Y(0)); ctx.lineTo(X(at(s, i)), Y(s.y[i])); }
      } else {
        // with many points in the same column of pixels, only the first, lowest, highest and last matter
        let column = null, lo = 0, hi = 0, end = 0, started = false;
        const flush = () => { if (column !== null) { ctx.lineTo(column, Y(lo)); ctx.lineTo(column, Y(hi)); ctx.lineTo(column, Y(end)); } };
        const many = s.y.length > 2 * width;
        for (let i = 0; i < s.y.length; i++) {
          const x = at(s, i);
          if (x < x0 || x > x1) continue;
          const p = X(x), v = s.y[i];
          if (!many) { ctx[started ? "lineTo" : "moveTo"](p, Y(v)); started = true; continue; }
          const c = Math.round(p);
          if (c !== column) {
            flush();
            if (!started) { ctx.moveTo(c, Y(v)); started = true; }
            column = c; lo = hi = v;
          }
          if (v < lo) lo = v;
          if (v > hi) hi = v;
          end = v;
        }
        flush();
      }
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.dots) for (let i = 0; i < s.y.length; i++) { ctx.beginPath(); ctx.arc(X(at(s, i)), Y(s.y[i]), 4, 0, 7); ctx.fill(); }
      ctx.globalAlpha = 1;
    }
    if (mark) {
      const x = X(mark.x);
      ctx.strokeStyle = mark.color; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(x, frame.top); ctx.lineTo(x, frame.bottom); ctx.stroke(); ctx.setLineDash([]);
      ctx.font = FONT; ctx.fillStyle = INK; ctx.textBaseline = mark.low ? "bottom" : "top";
      ctx.textAlign = x > (frame.left + frame.right) / 2 ? "right" : "left";
      ctx.fillText(mark.label, x + (ctx.textAlign === "right" ? -7 : 7), mark.low ? frame.bottom - 6 : frame.top + 6);
    }
    ctx.restore();

    if (!hover || hover.x < frame.left || hover.x > frame.right || hover.y < frame.top || hover.y > frame.bottom) return null;
    const p = a + ((hover.x - frame.left) / (frame.right - frame.left)) * (b - a), v = xlog ? 10 ** p : p;
    const i = find(series[0], v), x = X(at(series[0], i));
    ctx.strokeStyle = MUTED; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, frame.top); ctx.lineTo(x, frame.bottom); ctx.stroke();
    const lines = [`${number(at(series[0], i))}${xunit}`];
    for (const s of series) {
      const k = find(s, v);
      if (s.hideValue || at(s, k) < x0 || at(s, k) > x1 || Math.abs(X(at(s, k)) - hover.x) > 40) continue;
      lines.push(`${s.label || ylabel}: ${number(s.y[k])}${unit}`);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(X(at(s, k)), Math.min(frame.bottom, Math.max(frame.top, Y(s.y[k]))), 4, 0, 7); ctx.fill();
    }
    return { x, y: frame.top + 8, text: lines.join("\n") };
  });
}

// data: rows x cols values in dB, the first row is the frequency 0
export function heatmap(parent, { title, data, rows, cols, t1, f1, vmax, range = 90, height = 290 }) {
  const picture = document.createElement("canvas");
  picture.width = cols; picture.height = rows;
  const image = new ImageData(cols, rows);
  const table = Array.from({ length: 256 }, (_, i) => magma(i / 255));
  for (let k = 0; k < rows; k++) {
    for (let m = 0; m < cols; m++) {
      const c = table[Math.max(0, Math.min(255, Math.round((255 * (data[k * cols + m] - vmax + range)) / range)))];
      const p = 4 * ((rows - 1 - k) * cols + m);
      image.data[p] = c[0]; image.data[p + 1] = c[1]; image.data[p + 2] = c[2]; image.data[p + 3] = 255;
    }
  }
  picture.getContext("2d").putImageData(image, 0, 0);
  figure(parent, height, `${title}. Spectrogram, time in seconds, frequency in kilohertz.`, (ctx, width, h, hover) => {
    const frame = { left: 52, right: width - 66, top: 36, bottom: h - 46 };
    const X = (t) => frame.left + (t / t1) * (frame.right - frame.left), Y = (f) => frame.bottom - (f / (f1 / 1000)) * (frame.bottom - frame.top);
    axes(ctx, frame, {
      title, xlabel: "Time (s)", ylabel: "Frequency (kHz)", grid: false, X, Y,
      xticks: linearTicks(0, t1, Math.max(3, Math.min(8, width / 95))), yticks: linearTicks(0, f1 / 1000, 5),
    });
    ctx.drawImage(picture, frame.left, frame.top, frame.right - frame.left, frame.bottom - frame.top);
    const bar = frame.right + 12;
    for (let y = frame.top; y < frame.bottom; y++) {
      ctx.fillStyle = `rgb(${magma((frame.bottom - y) / (frame.bottom - frame.top)).map(Math.round)})`;
      ctx.fillRect(bar, y, 10, 1.5);
    }
    ctx.font = FONT; ctx.fillStyle = MUTED; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    for (let d = 0; d <= range; d += 30) ctx.fillText(String(Math.round(vmax - d)), bar + 15, frame.top + (d / range) * (frame.bottom - frame.top));
    ctx.fillText("dB", bar, frame.top - 11);
    if (!hover || hover.x < frame.left || hover.x > frame.right || hover.y < frame.top || hover.y > frame.bottom) return null;
    const u = (hover.x - frame.left) / (frame.right - frame.left), v = (frame.bottom - hover.y) / (frame.bottom - frame.top);
    const m = Math.min(cols - 1, Math.floor(u * cols)), k = Math.min(rows - 1, Math.floor(v * rows));
    return { x: hover.x, y: Math.max(frame.top, hover.y - 20), text: `${(u * t1).toFixed(2)} s, ${Math.round(v * f1)} Hz\n${data[k * cols + m].toFixed(1)} dB` };
  });
}

// panels: { title, data, h, w, rgb, scale ("unit" for values in [0, 1], "range" for min to max), colormap }
export function images(parent, panels) {
  const row = document.createElement("div");
  row.className = "image-row";
  parent.append(row);
  for (const { title, data, h, w, rgb = false, scale = "unit", colormap = "grey", pixelated = false } of panels) {
    const canvas = document.createElement("canvas"), box = document.createElement("figure"), caption = document.createElement("figcaption");
    canvas.width = w; canvas.height = h;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", title);
    if (pixelated) canvas.style.imageRendering = "pixelated";
    const image = new ImageData(w, h);
    let lo = 0, hi = 1;
    if (scale === "range") {
      lo = Infinity; hi = -Infinity;
      for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
      if (hi === lo) hi = lo + 1;
    }
    for (let i = 0; i < w * h; i++) {
      const t = rgb ? 0 : (data[i] - lo) / (hi - lo), c = colormap === "magma" ? magma(t) : null;
      for (let k = 0; k < 3; k++) image.data[4 * i + k] = c ? c[k] : 255 * (rgb ? data[3 * i + k] : t);
      image.data[4 * i + 3] = 255;
    }
    canvas.getContext("2d").putImageData(image, 0, 0);
    caption.textContent = title;
    box.append(canvas, caption);
    row.append(box);
  }
}
