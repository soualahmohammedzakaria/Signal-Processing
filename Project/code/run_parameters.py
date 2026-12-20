"""Influence of the parameters and of the noise, on the ten excerpts at 16 kHz.

usage: python code/run_parameters.py [size] [window] [path] [scale] [noise] [average]
"""
import sys
import numpy as np

from declip import STFT, LAMBDAS, clip, declip, delta_sdr_c, sdr, theta_for_sdr, to_torch
from other_methods import aspade
from data import SQAM, load_16k, save

ISDR = 5


def problem(sound, level=ISDR):
    _, x = load_16k(sound)
    theta = theta_for_sdr(x, level)
    return x, clip(x, theta), theta


def exp_size():
    rows = []
    for sound in SQAM:
        x, y, theta = problem(sound)
        D = STFT(x.size, 2048)
        for n_freq in [1, 3, 5, 7]:
            for n_time in [1, 3, 5, 7, 9, 11]:
                x_hat = declip(y, theta, D, "PEW", size=(n_freq, n_time), n_iter=100)
                rows.append({"sound": sound, "n_freq": n_freq, "n_time": n_time,
                             "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
        save(rows, "size.csv")
        print("size", sound, flush=True)


def exp_window():
    rows = []
    for sound in SQAM:
        for level in [3, 10]:
            x, y, theta = problem(sound, level)
            for L in [256, 512, 1024, 2048, 4096]:
                for red in [1, 2]:
                    D = STFT(x.size, L, nfft=red * L)
                    x_hat = declip(y, theta, D, "PEW", n_iter=100)
                    rows.append({"sound": sound, "isdr": level, "L": L, "red": red,
                                 "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
        save(rows, "window.csv")
        print("window", sound, flush=True)


def exp_path():
    """SDR after each lambda, for several numbers of iterations, and without the warm restart."""
    rows = []
    for sound in SQAM:
        x, y, theta = problem(sound)
        D = STFT(x.size, 2048)

        def run(name, rule, lams=LAMBDAS, **kw):
            total = 0

            def store(lam, n, a, x_hat):
                nonlocal total
                total += n
                rows.append({"sound": sound, "run": name, "rule": rule, "lam": lam, "iterations": total,
                             "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
            declip(y, theta, D, rule, lams=lams, callback=store, **kw)

        for rule in ["EW", "PEW"]:
            for n_iter in [20, 50, 100, 500]:
                run(f"warm {n_iter}", rule, n_iter=n_iter)
            run("ista 100", rule, n_iter=100, gamma=0)
        for lam in LAMBDAS[::3]:
            run("cold 2000", "PEW", lams=[lam], n_iter=2000)
        save(rows, "path.csv")
        print("path", sound, flush=True)


def lambda_max(y, D):
    return D.analysis(to_torch(y)).abs().max().item()


def exp_scale():
    """The same signal multiplied by a gain: fixed grid of lambda against the grid of the lecture."""
    rows = []
    for sound in SQAM:
        x, y, theta = problem(sound)
        D = STFT(x.size, 2048)
        for gain in [0.001, 0.01, 0.1, 1, 10]:
            for grid in ["fixed", "lambda_max"]:
                lams = LAMBDAS if grid == "fixed" else np.geomspace(1, 1e-4, 20) * lambda_max(gain * y, D)
                x_hat = declip(gain * y, gain * theta, D, "PEW", lams=lams, n_iter=100, tol=1e-3 * gain) / gain
                rows.append({"sound": sound, "gain": gain, "grid": grid,
                             "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
        save(rows, "scale.csv")
        print("scale", sound, flush=True)


def exp_noise():
    """y = clip(x + b). For each lambda we also store the residual on the reliable samples."""
    rows = []
    for i, sound in enumerate(SQAM):
        _, x = load_16k(sound)
        D = STFT(x.size, 2048)
        theta = theta_for_sdr(x, ISDR)
        b = np.random.default_rng(i).standard_normal(x.size)
        for isnr in [10, 20, 30, 40]:
            sigma = np.sqrt(np.mean(x ** 2) / 10 ** (isnr / 10))
            y = clip(x + sigma * b, theta)
            rel = np.abs(y) < theta * (1 - 1e-6)
            base = {"sound": sound, "isnr": isnr, "sdr_y": sdr(x, y)}
            for rule in ["EW", "PEW"]:
                def store(lam, n, a, x_hat):
                    rows.append({**base, "method": rule, "lam": lam, "sdr": sdr(x, x_hat),
                                 "res_var": np.mean((y - x_hat)[rel] ** 2) / sigma ** 2})
                declip(y, theta, D, rule, n_iter=100, lams=np.geomspace(1, 1e-4, 25), callback=store)
            rows.append({**base, "method": "A-SPADE", "lam": np.nan, "res_var": 0,
                         "sdr": sdr(x, aspade(y, theta, STFT(x.size, 2048, nfft=4096)))})
        save(rows, "noise.csv")
        print("noise", sound, flush=True)


def exp_average():
    """Mean of the estimates obtained with three window lengths."""
    rows = []
    for sound in SQAM:
        for level in [1, 3, 5, 7, 10, 15, 20]:
            x, y, theta = problem(sound, level)
            est = {L: declip(y, theta, STFT(x.size, L), "PEW", n_iter=100) for L in [1024, 2048, 4096]}
            est["mean"] = sum(est.values()) / 3
            est["A-SPADE"] = aspade(y, theta, STFT(x.size, 2048, nfft=4096), r=2 if level == 1 else 1)
            for name, x_hat in est.items():
                rows.append({"sound": sound, "isdr": level, "method": name,
                             "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
        save(rows, "average.csv")
        print("average", sound, flush=True)


EXPERIMENTS = {"size": exp_size, "window": exp_window, "path": exp_path, "scale": exp_scale, "noise": exp_noise,
               "average": exp_average}

if __name__ == "__main__":
    for name in sys.argv[1:] or EXPERIMENTS:
        EXPERIMENTS[name]()
