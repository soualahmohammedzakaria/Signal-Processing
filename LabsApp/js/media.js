// Reading and writing of sounds and images in the browser.

export const MAX_SECONDS = 60;
const MAX_SIDE = 1024;

// WAV reader. The browser decoder would change the sampling rate, so we read the samples ourselves.
export function readWav(buffer) {
  const view = new DataView(buffer), tag = (p) => String.fromCharCode(...new Uint8Array(buffer, p, 4));
  if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;
  let format = null;
  for (let p = 12; p + 8 <= buffer.byteLength;) {
    const id = tag(p), size = view.getUint32(p + 4, true), body = p + 8;
    if (id === "fmt ") {
      format = { code: view.getUint16(body, true), channels: view.getUint16(body + 2, true), rate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) };
      if (format.code === 0xfffe && size >= 26) format.code = view.getUint16(body + 24, true);
    } else if (id === "data" && format) {
      const { code, channels, rate, bits } = format, bytes = bits / 8;
      const read = {
        "1-8": (q) => view.getUint8(q) - 128,
        "1-16": (q) => view.getInt16(q, true),
        "1-24": (q) => (view.getInt8(q + 2) << 16) | view.getUint16(q, true),
        "1-32": (q) => view.getInt32(q, true),
        "3-32": (q) => view.getFloat32(q, true),
        "3-64": (q) => view.getFloat64(q, true),
      }[`${code}-${bits}`];
      if (!read || !channels) return null;
      const available = Math.min(size, buffer.byteLength - body);
      const n = Math.min(Math.floor(available / (bytes * channels)), MAX_SECONDS * rate);
      const data = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < channels; c++) data[i] += read(body + (i * channels + c) * bytes) / channels;
      }
      return { data, rate };
    }
    p = body + size + (size % 2);
  }
  return null;
}

export async function readAudio(blob) {
  const buffer = await blob.arrayBuffer();
  let signal = readWav(buffer);
  if (!signal) {
    // not a (simple) WAV file: the browser decodes it at 44.1 kHz
    try {
      const decoded = await new OfflineAudioContext(1, 1, 44100).decodeAudioData(buffer);
      const data = new Float64Array(Math.min(decoded.length, MAX_SECONDS * decoded.sampleRate));
      for (let c = 0; c < decoded.numberOfChannels; c++) {
        const channel = decoded.getChannelData(c);
        for (let i = 0; i < data.length; i++) data[i] += channel[i] / decoded.numberOfChannels;
      }
      signal = { data, rate: decoded.sampleRate };
    } catch {
      throw new Error("This file cannot be read as a sound, try a WAV recording.");
    }
  }
  if (!signal.data.length) throw new Error("This recording is empty.");
  return signal;
}

// 16 bit WAV file, the level is only reduced when the signal would clip
export function writeWav(x, rate) {
  let top = 1;
  for (const v of x) top = Math.max(top, Math.abs(v));
  const view = new DataView(new ArrayBuffer(44 + 2 * x.length));
  const text = (p, s) => [...s].forEach((c, i) => view.setUint8(p + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + 2 * x.length, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, 2 * rate, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, 2 * x.length, true);
  for (let i = 0; i < x.length; i++) view.setInt16(44 + 2 * i, (32767 * x[i]) / top, true);
  return new Blob([view], { type: "audio/wav" });
}

// RGB values in [0, 1]. crop = { size, from } keeps a square (from = [x, y], centred by default),
// output is the side of this square after the resizing.
export async function readImage(blob, crop = null) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    throw new Error("This file cannot be read as an image.");
  }
  let w = bitmap.width, h = bitmap.height, sx = 0, sy = 0, sw = w, sh = h;
  if (crop) {
    const size = crop.from ? crop.size : Math.min(w, h);
    if (crop.from) [sx, sy] = crop.from;
    else { sx = Math.floor((w - size) / 2); sy = Math.floor((h - size) / 2); }
    sw = sh = size;
    w = h = crop.size;
  } else {
    const scale = Math.min(1, MAX_SIDE / Math.max(w, h));
    w = Math.max(1, Math.round(w * scale)); h = Math.max(1, Math.round(h * scale));
  }
  if (Math.min(w, h) < 16) throw new Error("This image is too small.");
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, w, h);
  const pixels = ctx.getImageData(0, 0, w, h).data, data = new Float64Array(3 * w * h);
  for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) data[3 * i + c] = pixels[4 * i + c] / 255;
  return crop?.output ? shrink({ data, h, w }, crop.output) : { data, h, w };
}

// Mean of the blocks of pixels
function shrink({ data, w }, side) {
  const k = w / side, out = new Float64Array(3 * side * side);
  for (let i = 0; i < w; i++) {
    for (let j = 0; j < w; j++) {
      for (let c = 0; c < 3; c++) out[3 * (Math.floor(i / k) * side + Math.floor(j / k)) + c] += data[3 * (i * w + j) + c] / (k * k);
    }
  }
  return { data: out, h: side, w: side };
}
