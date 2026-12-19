// Lab 6: sparse reconstruction with FISTA, and the simple methods it is compared with.
import { framesToSpectra, maxAbs, osnr, periodicWindow, randomGenerator, spectraToSignal } from "./dsp.js";

// ---------------------------------------------------------------- STFT dictionary (tight frame)
// The coefficients are stored as [real parts, imaginary parts]

export function stftDictionary(T, L = 1024, overlap = 0.75) {
  const hop = L - Math.floor(L * overlap), w = periodicWindow("hann", L);
  const sums = new Float64Array(hop);
  for (let n = 0; n < L; n++) sums[n % hop] += w[n] * w[n];
  for (let n = 0; n < L; n++) w[n] /= Math.sqrt(sums[n % hop]);
  const pad = L - hop, nFrames = Math.ceil((T + pad) / hop), total = nFrames * hop + pad;
  const K = nFrames * (L / 2 + 1), unit = 1 / Math.sqrt(L);
  return {
    analysis(x) {
      const z = new Float64Array(total);
      z.set(x, pad);
      const { re, im } = framesToSpectra(z, w, hop, nFrames, unit);
      const a = new Float64Array(2 * K);
      a.set(re); a.set(im, K);
      return a;
    },
    synthesis(a) {
      return spectraToSignal(a.subarray(0, K), a.subarray(K), w, hop, nFrames, total, L * unit).slice(pad, pad + T);
    },
    weights: null,
    complex: true,
    nFrames, bins: L / 2 + 1, hop, pad,
  };
}

// ---------------------------------------------------------------- thresholding rules

const gains = {
  soft: (m, t) => (m > t ? 1 - t / m : 0),
  hard: (m, t) => (m > t ? 1 : 0),
  wiener: (m, t) => (m > t ? 1 - (t * t) / (m * m) : 0),
};

function threshold(a, t, rule, dict) {
  const gain = gains[rule];
  if (dict.complex) {
    const K = a.length / 2;
    for (let k = 0; k < K; k++) {
      const g = gain(Math.sqrt(a[k] * a[k] + a[K + k] * a[K + k]), t);
      a[k] *= g; a[K + k] *= g;
    }
  } else if (dict.weights) {
    const { perBand, size } = dict.weights;
    perBand.forEach((weight, b) => {
      for (let k = b * size; k < (b + 1) * size; k++) a[k] *= gain(Math.abs(a[k]), t * weight);
    });
  } else {
    for (let k = 0; k < a.length; k++) a[k] *= gain(Math.abs(a[k]), t);
  }
}

function largestCoefficient(a, dict) {
  if (dict.complex) {
    const K = a.length / 2;
    let m = 0;
    for (let k = 0; k < K; k++) m = Math.max(m, a[k] * a[k] + a[K + k] * a[K + k]);
    return Math.sqrt(m);
  }
  if (dict.weights) {
    const { perBand, size } = dict.weights;
    return Math.max(...Array.from(perBand, (weight, b) => maxAbs(a.subarray(b * size, (b + 1) * size)) / weight));
  }
  return maxAbs(a);
}

function nonZeroShare(a, dict) {
  const K = dict.complex ? a.length / 2 : a.length;
  let count = 0;
  for (let k = 0; k < K; k++) if (a[k] !== 0 || (dict.complex && a[K + k] !== 0)) count++;
  return count / K;
}

// ---------------------------------------------------------------- FISTA on a path of lambdas

// step(x) returns A*(y - A x) / L in the signal domain, and L is the Lipschitz constant.
// The path goes from the largest lambda to the smallest, each one starts from the previous solution.
// x is the clean signal, only used to measure the oSNR.
export function solvePath({ x, step, L, dict, rule, nLambda, nIter, minRatio = 1e-4, onProgress }) {
  const start = step(new Float64Array(x.length));
  let a = dict.analysis(start);
  const lambdaMax = largestCoefficient(a, dict) * L;
  a.fill(0);
  const lambdas = [], scores = [];
  let best = { osnr: -Infinity };
  for (let i = 0; i < nLambda; i++) {
    const lambda = lambdaMax * minRatio ** (i / (nLambda - 1));
    let z = a.slice();
    for (let t = 0; t < nIter; t++) {
      const next = dict.analysis(step(dict.synthesis(z)));
      for (let k = 0; k < next.length; k++) next[k] += z[k];
      threshold(next, lambda / L, rule, dict);
      const momentum = t / (t + 5);
      for (let k = 0; k < next.length; k++) z[k] = next[k] + momentum * (next[k] - a[k]);
      a = next;
      if (onProgress) onProgress((i * nIter + t + 1) / (nLambda * nIter));
    }
    const estimate = dict.synthesis(a), score = osnr(x, estimate);
    lambdas.push(lambda);
    scores.push(score);
    if (score > best.osnr) best = { osnr: score, estimate, lambda, nonZero: nonZeroShare(a, dict) };
  }
  return { lambdas, scores, best };
}

export function inpaintingStep(y, mask) {
  return (x) => {
    const r = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) if (mask[i]) r[i] = y[i] - x[i];
    return r;
  };
}

// ---------------------------------------------------------------- linear interpolation of the missing samples

export function interpolate1d(y, mask) {
  const out = new Float64Array(y.length);
  let left = -1;
  for (let i = 0; i <= y.length; i++) {
    if (i < y.length && !mask[i]) continue;
    for (let n = left + 1; n < i; n++) {
      if (left < 0) out[n] = i < y.length ? y[i] : 0;
      else if (i === y.length) out[n] = y[left];
      else out[n] = y[left] + ((y[i] - y[left]) * (n - left)) / (i - left);
    }
    if (i < y.length) out[i] = y[i];
    left = i;
  }
  return out;
}

const orient = (ax, ay, bx, by, cx, cy) => (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);

// d strictly inside the circle through a, b, c (counterclockwise). Exact, the coordinates are small integers.
function inCircle(ax, ay, bx, by, cx, cy, dx, dy) {
  ax -= dx; ay -= dy; bx -= dx; by -= dy; cx -= dx; cy -= dy;
  const a = ax * ax + ay * ay, b = bx * bx + by * by, c = cx * cx + cy * cy;
  return ax * (by * c - b * cy) - ay * (bx * c - b * cx) + a * (bx * cy - by * cx) > 0;
}

// Delaunay triangulation of the observed pixels (insertion and edge flips), then linear
// interpolation in each triangle. Same idea as scipy.interpolate.griddata(method="linear").
export function interpolate2d(y, mask, h, w) {
  const px = [-3000, 4000, 400], py = [-3000, -3000, 5000], seen = [];
  const B = 8;      // insertion block by block, so that consecutive points are close to each other
  for (let bi = 0; bi < h; bi += B) {
    for (let k = 0; k < w; k += B) {
      const bj = (bi / B) % 2 ? Math.floor((w - 1) / B) * B - k : k;
      for (let i = bi; i < Math.min(h, bi + B); i++) {
        for (let j = bj; j < Math.min(w, bj + B); j++) if (mask[i * w + j]) { seen.push(i * w + j); px.push(j); py.push(i); }
      }
    }
  }
  if (!seen.length) return new Float64Array(h * w);

  // triangle t: vertices V[3t..3t+2], and across[3t+k] is the triangle on the other side of the edge (k, k+1)
  const V = new Int32Array(6 * px.length), across = new Int32Array(6 * px.length).fill(-1);
  V.set([0, 1, 2]);
  let count = 1, last = 0;

  const relink = (t, from, to) => {
    if (t < 0) return;
    for (let k = 0; k < 3; k++) if (across[3 * t + k] === from) { across[3 * t + k] = to; return; }
  };
  const locate = (x, yy) => {
    let t = last;
    for (let guard = 0; guard < 4 * count + 10; guard++) {
      let moved = false;
      for (let k = 0; k < 3; k++) {
        const a = V[3 * t + k], b = V[3 * t + ((k + 1) % 3)];
        if (orient(px[a], py[a], px[b], py[b], x, yy) < 0) { t = across[3 * t + k]; moved = true; break; }
      }
      if (!moved) break;
    }
    last = t;
    return t;
  };

  for (let p = 3; p < px.length; p++) {
    const t0 = locate(px[p], py[p]);
    const [a, b, c] = V.subarray(3 * t0, 3 * t0 + 3), [n0, n1, n2] = across.subarray(3 * t0, 3 * t0 + 3);
    const t1 = count++, t2 = count++;
    V.set([a, b, p], 3 * t0); across.set([n0, t1, t2], 3 * t0);
    V.set([b, c, p], 3 * t1); across.set([n1, t2, t0], 3 * t1);
    V.set([c, a, p], 3 * t2); across.set([n2, t0, t1], 3 * t2);
    relink(n1, t0, t1);
    relink(n2, t0, t2);
    const stack = [t0, t1, t2];     // p is always the third vertex of these triangles
    while (stack.length) {
      const t = stack.pop(), o = across[3 * t];
      if (o < 0) continue;
      const u = V[3 * t], v = V[3 * t + 1];
      let k = 0;
      while (across[3 * o + k] !== t) k++;
      const d = V[3 * o + ((k + 2) % 3)];
      if (!inCircle(px[u], py[u], px[v], py[v], px[p], py[p], px[d], py[d])) continue;
      const vu1 = across[3 * o + ((k + 1) % 3)], vu2 = across[3 * o + ((k + 2) % 3)];   // edges (u, d) and (d, v)
      const right = across[3 * t + 1], left = across[3 * t + 2];                           // edges (v, p) and (p, u)
      V.set([u, d, p], 3 * t); across.set([vu1, o, left], 3 * t);
      V.set([d, v, p], 3 * o); across.set([vu2, right, t], 3 * o);
      relink(vu1, o, t);
      relink(right, t, o);
      stack.push(t, o);
    }
  }

  const value = (v) => y[seen[v - 3]];
  const out = new Float64Array(h * w), done = new Uint8Array(h * w);
  for (let t = 0; t < count; t++) {
    const a = V[3 * t], b = V[3 * t + 1], c = V[3 * t + 2];
    if (a < 3 || b < 3 || c < 3) continue;
    const area = orient(px[a], py[a], px[b], py[b], px[c], py[c]);
    if (area <= 0) continue;
    const za = value(a), zb = value(b), zc = value(c);
    for (let i = Math.min(py[a], py[b], py[c]); i <= Math.max(py[a], py[b], py[c]); i++) {
      for (let j = Math.min(px[a], px[b], px[c]); j <= Math.max(px[a], px[b], px[c]); j++) {
        const u = orient(px[b], py[b], px[c], py[c], j, i), v = orient(px[c], py[c], px[a], py[a], j, i), s = area - u - v;
        if (u >= 0 && v >= 0 && s >= 0) { out[i * w + j] = (u * za + v * zb + s * zc) / area; done[i * w + j] = 1; }
      }
    }
  }
  // the pixels outside of the triangles take the value of the nearest observed pixel
  for (let i = 0; i < h; i++) {
    for (let j = 0; j < w; j++) {
      if (done[i * w + j]) continue;
      let best = Infinity;
      for (let r = 0; r <= Math.max(h, w) && r * r <= best; r++) {
        for (let di = -r; di <= r; di++) {
          for (let dj = -r; dj <= r; dj += Math.abs(di) === r ? 1 : 2 * r) {
            const ii = i + di, jj = j + dj, dist = di * di + dj * dj;
            if (ii < 0 || jj < 0 || ii >= h || jj >= w || !mask[ii * w + jj] || dist >= best) continue;
            best = dist;
            out[i * w + j] = y[ii * w + jj];
          }
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- compressed sensing

export function gaussianMatrix(M, N, seed) {
  const { normal } = randomGenerator(seed), A = new Float32Array(M * N);
  for (let i = 0; i < A.length; i++) A[i] = normal();
  return A;
}

export function multiply(A, M, N, x) {
  const out = new Float64Array(M);
  for (let m = 0; m < M; m++) {
    const row = m * N;
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (let n = 0; n < N; n += 4) {
      s0 += A[row + n] * x[n]; s1 += A[row + n + 1] * x[n + 1];
      s2 += A[row + n + 2] * x[n + 2]; s3 += A[row + n + 3] * x[n + 3];
    }
    out[m] = s0 + s1 + s2 + s3;
  }
  return out;
}

export function multiplyTransposed(A, M, N, r) {
  const out = new Float64Array(N);
  let m = 0;
  for (; m + 3 < M; m += 4) {
    const a = m * N, b = a + N, c = b + N, d = c + N, r0 = r[m], r1 = r[m + 1], r2 = r[m + 2], r3 = r[m + 3];
    for (let n = 0; n < N; n++) out[n] += A[a + n] * r0 + A[b + n] * r1 + A[c + n] * r2 + A[d + n] * r3;
  }
  for (; m < M; m++) for (let n = 0; n < N; n++) out[n] += A[m * N + n] * r[m];
  return out;
}

// Upper estimate of the largest eigenvalue of A*A with the power iteration
export function lipschitz(A, M, N, iterations = 40) {
  let v = Float64Array.from({ length: N }, (_, i) => 1 + 0.5 * Math.sin(i)), norm = 1;
  for (let i = 0; i < iterations; i++) {
    const n = Math.hypot(...chunks(v));
    v = multiplyTransposed(A, M, N, multiply(A, M, N, v.map((c) => c / n)));
    norm = Math.hypot(...chunks(v));
  }
  return 1.02 * norm;
}

// Norms of small pieces, Math.hypot does not accept thousands of arguments everywhere
function chunks(v) {
  const out = [];
  for (let i = 0; i < v.length; i += 64) out.push(Math.hypot(...v.subarray(i, i + 64)));
  return out;
}

// Minimum norm solution A*(A A*)^-1 y, the linear system is solved with the conjugate gradient
export function minimumNorm(A, M, N, y) {
  const s = new Float64Array(M), r = Float64Array.from(y), p = r.slice();
  let rr = r.reduce((t, v) => t + v * v, 0);
  const stop = rr * 1e-12;
  for (let i = 0; i < 300 && rr > stop; i++) {
    const q = multiply(A, M, N, multiplyTransposed(A, M, N, p));
    let pq = 0;
    for (let m = 0; m < M; m++) pq += p[m] * q[m];
    const alpha = rr / pq;
    let next = 0;
    for (let m = 0; m < M; m++) { s[m] += alpha * p[m]; r[m] -= alpha * q[m]; next += r[m] * r[m]; }
    for (let m = 0; m < M; m++) p[m] = r[m] + (next / rr) * p[m];
    rr = next;
  }
  return multiplyTransposed(A, M, N, s);
}
