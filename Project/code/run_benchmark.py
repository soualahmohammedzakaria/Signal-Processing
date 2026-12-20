"""Ten excerpts x seven clipping levels, with the setting of the survey (44.1 kHz, window of 8192)."""
import numpy as np

from declip import STFT, clip, declip, delta_sdr_c, sdr, theta_for_sdr, keep_reliable
from other_methods import aspade, l1_consistent, parabola_weights
from data import SQAM, LEVELS, load_sqam, save

METHODS = {
    "L": lambda y, th, D: declip(y, th, D, "L"),
    "WGL": lambda y, th, D: declip(y, th, D, "WGL"),
    "EW": lambda y, th, D: declip(y, th, D, "EW"),
    "PEW": lambda y, th, D: declip(y, th, D, "PEW"),
    # as in the survey, k grows two times slower for the strongest clipping
    "A-SPADE": lambda y, th, D: aspade(y, th, D, r=2 if sdr_in == 1 else 1),
    "l1": l1_consistent,
    "PW-l1": lambda y, th, D: l1_consistent(y, th, D, parabola_weights(D)),
}

rows = []
for sound in SQAM:
    fs, x = load_sqam(sound)
    D = STFT(x.size, 8192, nfft=16384)
    for sdr_in in LEVELS:
        theta = theta_for_sdr(x, sdr_in)
        y = clip(x, theta)
        for method, f in METHODS.items():
            x_hat = f(y, theta, D)
            rows.append({"method": method, "sound": sound, "isdr": sdr_in, "theta": theta,
                         "clipped": np.mean(np.abs(x) >= theta),
                         "dsdr_c": delta_sdr_c(x, y, x_hat, theta),
                         "dsdr": sdr(x, x_hat) - sdr_in,
                         "dsdr_rr": sdr(x, keep_reliable(x_hat, y, theta)) - sdr_in})
        save(rows, "benchmark.csv")
        print(sound, sdr_in, {r["method"]: round(float(r["dsdr_c"]), 2) for r in rows[-len(METHODS):]}, flush=True)
