"""Audio declipping with social sparsity (Siedenburg, Kowalski, Dörfler, ICASSP 2014).

    y = observed (clipped) signal, theta = clipping threshold
    x = Phi alpha, with Phi a Parseval STFT frame
"""
import numpy as np
import torch
import torch.nn.functional as F
import scipy.io.wavfile as wavfile
from scipy.signal import get_window

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- signals and scores ----------

def read_wav(path):
    fs, data = wavfile.read(path)
    data = data.astype(np.float64) / 32768
    if data.ndim > 1:
        data = data.mean(axis=1)
    return fs, data


def clip(x, theta):
    return np.clip(x, -theta, theta)


def sdr(x, x_hat):
    return 10 * np.log10(np.sum(x ** 2) / np.sum((x - x_hat) ** 2))


def theta_for_sdr(x, target):
    # the SDR of the clipped signal increases with theta, so a bisection is enough
    lo, hi = 0.0, np.max(np.abs(x))
    for _ in range(60):
        mid = (lo + hi) / 2
        if sdr(x, clip(x, mid)) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def delta_sdr_c(x, y, x_hat, theta):
    # improvement in dB, on the clipped samples only
    c = np.abs(y) >= theta * (1 - 1e-6)
    return sdr(x[c], x_hat[c]) - sdr(x[c], y[c])


def to_torch(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEVICE)


# ---------- dictionary ----------

class STFT:
    """Tight frame: synthesis(analysis(x)) = x, and the two operators are adjoint.

    The coefficients are stored as [time, frequency].
    """

    def __init__(self, T, L=1024, overlap=0.75, nfft=None, window="hann"):
        self.T, self.L, self.nfft = T, L, nfft or L
        self.hop = L - int(L * overlap)
        self.q = L // self.hop
        w = get_window(window, L)
        w = w / np.sqrt(np.tile((w ** 2).reshape(self.q, self.hop).sum(axis=0), self.q))
        self.w = to_torch(w)
        self.pad = L - self.hop
        self.n_frames = int(np.ceil((T + self.pad) / self.hop))
        self.total = (self.n_frames + self.q - 1) * self.hop

    def frames(self, x):
        z = F.pad(x, (self.pad, self.total - self.pad - self.T))
        return z.unfold(0, self.L, self.hop) * self.w

    def overlap_add(self, frames):
        frames = (frames[:, :self.L] * self.w).reshape(self.n_frames, self.q, self.hop)
        z = torch.zeros(self.n_frames + self.q - 1, self.hop, device=frames.device)
        for k in range(self.q):
            z[k:k + self.n_frames] += frames[:, k]
        return z.ravel()[self.pad:self.pad + self.T]

    def analysis(self, x):
        return torch.fft.rfft(self.frames(x), n=self.nfft, norm="ortho")

    def synthesis(self, a):
        return self.overlap_add(torch.fft.irfft(a, n=self.nfft, norm="ortho"))


# ---------- shrinkage operators ----------

def energy(a, size=(1, 1)):
    """Sum of |a|^2 on a neighbourhood of (frequency, time) bins around each coefficient."""
    e = a.real ** 2 + a.imag ** 2
    n_freq, n_time = size
    if n_freq * n_time > 1:
        e = F.avg_pool2d(e[None, None], (n_time, n_freq), stride=1,
                         padding=(n_time // 2, n_freq // 2))[0, 0] * (n_freq * n_time)
    return e.clamp(min=1e-20)


def lasso(a, lam, size=None):
    return a * (1 - lam / energy(a).sqrt()).clamp(min=0)


def wgl(a, lam, size=(3, 7)):
    return a * (1 - lam / energy(a, size).sqrt()).clamp(min=0)


def ew(a, lam, size=None):
    return a * (1 - lam ** 2 / energy(a)).clamp(min=0)


def pew(a, lam, size=(3, 7)):
    return a * (1 - lam ** 2 / energy(a, size)).clamp(min=0)


RULES = {"L": lasso, "WGL": wgl, "EW": ew, "PEW": pew}


# ---------- social sparsity declipping ----------

def residual(u, y, up, down):
    """Gradient of the data term with respect to the signal u = Phi alpha."""
    r = u - y
    r = torch.where(up, r.clamp(max=0), r)        # above theta: no cost
    return torch.where(down, r.clamp(min=0), r)   # below -theta: no cost


LAMBDAS = np.geomspace(1e-1, 1e-4, 20)


def declip(y, theta, D, rule="PEW", lams=LAMBDAS, size=(3, 7), n_iter=500, tol=1e-3,
           gamma=None, callback=None):
    """FISTA with warm restart on a decreasing list of lambda.

    tol: we go to the next lambda when the signal moves by less than tol (l2 norm)
    gamma: constant extrapolation, None for the t / (t + 5) of the lecture
    """
    shrink = RULES[rule]
    y = to_torch(y)
    up, down = y >= theta * (1 - 1e-6), y <= -theta * (1 - 1e-6)
    a = torch.zeros_like(D.analysis(y))
    x = torch.zeros_like(y)
    for lam in lams:
        z, u = a, x
        for t in range(n_iter):
            # u = Phi z is updated by linearity: one synthesis and one analysis per iteration
            a_new = shrink(z - D.analysis(residual(u, y, up, down)), lam, size)
            x_new = D.synthesis(a_new)
            g = t / (t + 5) if gamma is None else gamma
            z = a_new + g * (a_new - a)
            u = x_new + g * (x_new - x)
            move = torch.linalg.norm(x_new - x)
            a, x = a_new, x_new
            if move < tol:
                break
        if callback is not None:
            callback(lam, t + 1, a, x.cpu().numpy().astype(np.float64))
    return x.cpu().numpy().astype(np.float64)


def keep_reliable(x_hat, y, theta):
    return np.where(np.abs(y) < theta * (1 - 1e-6), y, x_hat)
