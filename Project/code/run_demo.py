"""The two sounds of the web page: comparison with the restored files, then other clipping levels."""
import os
import numpy as np

from declip import STFT, clip, declip, delta_sdr_c, sdr
from data import DEMO, RESULTS, load_demo, save

RULES = ["L", "WGL", "EW", "PEW"]
SIZE = (1, 7)           # the files of the web page are named PEW7

rows, signals = [], {}
for name in DEMO:
    fs, x, y, x_prof = load_demo(name)
    theta = np.max(np.abs(y))
    D = STFT(x.size)
    rows.append({"sound": name, "method": "Restored file", "n_iter": 0, "sdr": sdr(x, x_prof),
                 "dsdr_c": delta_sdr_c(x, y, x_prof, theta)})
    for rule in RULES:
        for n_iter in [100, 500]:
            x_hat = declip(y, theta, D, rule, size=SIZE, n_iter=n_iter)
            rows.append({"sound": name, "method": rule, "n_iter": n_iter, "sdr": sdr(x, x_hat),
                         "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
            signals[f"{name}|{rule}|{n_iter}"] = x_hat
    x_hat = declip(y, theta, STFT(x.size, 4096), "PEW", size=(3, 7), n_iter=100)
    rows.append({"sound": name, "method": "PEW, L = 4096, 3 x 7", "n_iter": 100, "sdr": sdr(x, x_hat),
                 "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
    print(name, [(r["method"], r["n_iter"], round(float(r["sdr"]), 2)) for r in rows if r["sound"] == name], flush=True)
save(rows, "demo.csv")
np.savez_compressed(os.path.join(RESULTS, "demo_signals.npz"), **signals)

rows = []
for name in DEMO:
    fs, x, _, _ = load_demo(name)
    D = STFT(x.size)
    for theta in np.arange(1, 10) / 10:
        y = clip(x, theta)
        for rule in RULES:
            x_hat = declip(y, theta, D, rule, size=SIZE, n_iter=100)
            rows.append({"sound": name, "method": rule, "theta": theta, "clipped": np.mean(np.abs(x) >= theta),
                         "sdr_y": sdr(x, y), "sdr": sdr(x, x_hat), "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
    save(rows, "demo_theta.csv")
    print(name, "theta done", flush=True)
