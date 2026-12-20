"""Methods of the literature used for the comparison (all of them are consistent:
the reliable samples are kept and the clipped ones stay above theta)."""
import numpy as np
import torch

from declip import to_torch


def project(u, y, up, down, theta):
    # theta is a tensor because in A-SPADE the threshold follows the window
    u = torch.where(up, torch.maximum(u, theta), u)
    u = torch.where(down, torch.minimum(u, -theta), u)
    return torch.where(up | down, u, y)


def parabola_weights(D):
    # penalty growing as the square of the frequency, as in Zaviska et al. 2019
    f = torch.arange(1, D.nfft // 2 + 2, device=D.w.device, dtype=torch.float32)
    return (f / f.max()) ** 2


def l1_consistent(y, theta, D, weights=1.0, n_iter=3000):
    """min ||w . Phi* x||_1 such that x is consistent with y (Chambolle-Pock)."""
    y = to_torch(y)
    up, down = y >= theta * (1 - 1e-6), y <= -theta * (1 - 1e-6)
    w = torch.as_tensor(weights, device=y.device)
    theta = to_torch(theta)
    x = y.clone()
    x_bar = x
    v = torch.zeros_like(D.analysis(y))
    for _ in range(n_iter):
        v = v + D.analysis(x_bar)
        v = v * (w / v.abs().clamp(min=1e-20)).clamp(max=1)     # projection on |v| <= w
        x_new = project(x - D.synthesis(v), y, up, down, theta)
        x_bar = 2 * x_new - x
        x = x_new
    return x.cpu().numpy().astype(np.float64)


def aspade(y, theta, D, eps=0.1, r=1):
    """A-SPADE (Kitic et al. 2015): ADMM on each frame, one more coefficient is kept every r iterations."""
    y = to_torch(y)
    Y = D.frames(y)
    W = D.frames(torch.full_like(y, theta * (1 - 1e-6)))        # the threshold follows the window
    up, down = (Y >= W) & (W > 0), (Y <= -W) & (W > 0)
    n_freq = D.nfft // 2 + 1

    def analysis(x):
        return torch.fft.rfft(x, n=D.nfft, norm="ortho")

    out = Y.clone()
    todo = torch.arange(Y.shape[0], device=Y.device)            # frames which are not finished
    x, u = Y.clone(), torch.zeros_like(analysis(Y))
    for t in range(r * n_freq):
        k = 1 + t // r
        z = analysis(x) + u
        mag = z.abs()
        z = z * (mag >= mag.topk(k, dim=1).values[:, -1:])
        x = torch.fft.irfft(z - u, n=D.nfft, norm="ortho")[:, :D.L]
        x = project(x, Y[todo], up[todo], down[todo], W[todo])
        gap = analysis(x) - z
        out[todo] = x
        keep = torch.linalg.norm(gap, dim=1) > eps
        if not keep.any():
            break
        todo, x, u = todo[keep], x[keep], (u + gap)[keep]
    return D.overlap_add(out).cpu().numpy().astype(np.float64)
