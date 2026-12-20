"""Computing time of each method on the piano excerpt (6 s), nothing else running."""
import time

from declip import STFT, clip, declip, theta_for_sdr, delta_sdr_c
from other_methods import aspade, l1_consistent
from data import load_sqam, save

fs, x = load_sqam("piano")
D = STFT(x.size, 8192, nfft=16384)
rows = []
for sdr_in in [3, 10]:
    theta = theta_for_sdr(x, sdr_in)
    y = clip(x, theta)
    for name, f in [("EW", lambda: declip(y, theta, D, "EW")), ("PEW", lambda: declip(y, theta, D, "PEW")),
                    ("PEW, 100 iterations", lambda: declip(y, theta, D, "PEW", n_iter=100)),
                    ("A-SPADE", lambda: aspade(y, theta, D)), ("l1", lambda: l1_consistent(y, theta, D))]:
        f() if not rows else None       # the first call on the GPU is slower
        t0 = time.time()
        x_hat = f()
        rows.append({"method": name, "isdr": sdr_in, "time_per_s": (time.time() - t0) / (x.size / fs),
                     "dsdr_c": delta_sdr_c(x, y, x_hat, theta)})
        print(rows[-1], flush=True)
save(rows, "time.csv")
