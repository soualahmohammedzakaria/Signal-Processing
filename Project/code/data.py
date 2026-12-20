import os
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

from declip import read_wav

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS = os.path.join(ROOT, "results")
LEVELS = [1, 3, 5, 7, 10, 15, 20]       # input SDR of the survey (dB)

SQAM = {os.path.basename(f)[4:-4].split("_")[0]: f
        for f in sorted(glob.glob(os.path.join(ROOT, "data", "sqam", "*.wav")))}
DEMO = {"Sound 1": "declip_1", "Sound 2": "declip_2"}


def load_sqam(name):
    return read_wav(SQAM[name])


def load_demo(name):
    """Clean, clipped and restored signals of the web page of M. Kowalski (theta = 0.2)."""
    path = os.path.join(ROOT, "data", "demo", DEMO[name])
    fs, x = read_wav(path + "_cleansignal.wav")
    _, y = read_wav(path + "_clippedsignal0.2.wav")
    _, x_prof = read_wav(path + "_M1024_A4_02_PEW7.wav")
    return fs, x, y, x_prof


def published():
    """Delta SDR_c of the survey, one line per (method, sound, input SDR)."""
    mat = loadmat(os.path.join(ROOT, "data", "sqam", "published_dSDRc.mat"))
    names = {"SS_EW": "EW", "SS_PEW": "PEW", "aspade": "A-SPADE", "CP": "l1", "CP_parabola": "PW-l1", "NMF": "NMF"}
    rows = []
    for key, method in names.items():
        for i, sound in enumerate(SQAM):
            for j, level in enumerate(LEVELS):
                rows.append((method, sound, level, mat["dSDR_clipped_" + key][i, j]))
    return pd.DataFrame(rows, columns=["method", "sound", "isdr", "published"])


def save(rows, name):
    os.makedirs(RESULTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, name), index=False)


def load(name):
    return pd.read_csv(os.path.join(RESULTS, name))


def load_16k(name):
    """Excerpt resampled at 16 kHz and normalized in [-1, 1], for the study of the parameters."""
    fs, x = load_sqam(name)
    x = resample_poly(x, 160, 441)
    return 16000, x / np.max(np.abs(x))
