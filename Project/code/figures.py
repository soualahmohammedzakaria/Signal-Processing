"""Figures of the report (PDF), from the csv files of results/.

usage: python code/figures.py [name of one figure ...]
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from declip import STFT, clip, declip, ew, pew, lasso, to_torch
from data import ROOT, SQAM, LEVELS, load, load_demo, load_16k, published

OUT = os.path.join(ROOT, "report", "figures")
COLORS = {"L": "#6a4ce2", "WGL": "#008a17", "EW": "#f47230", "PEW": "#257de0",
          "A-SPADE": "#00b894", "PW-l1": "#ee7fac", "l1": "#8a8a8a", "NMF": "#f2a600"}
MARKERS = {"L": "v", "WGL": "^", "EW": "s", "PEW": "o", "A-SPADE": "D", "PW-l1": "P", "l1": "x", "NMF": "*"}
NAMES = {"L": "L (soft)", "l1": r"$\ell_1$ consistent", "PW-l1": r"weighted $\ell_1$"}

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 4.5})


def style(method):
    return dict(color=COLORS[method], marker=MARKERS[method], label=NAMES.get(method, method))


def savefig(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(name)


def spectrogram(ax, x, fs, vmax, L=1024):
    D = STFT(x.size, L)
    S = 20 * np.log10(D.analysis(to_torch(x)).abs().cpu().numpy().T + 1e-12)
    vmax = S.max() if vmax is None else vmax
    im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=vmax - 80, vmax=vmax,
                   extent=[0, x.size / fs, 0, fs / 2000])
    ax.grid(False)
    ax.set_xlabel("Time (s)")
    return im, vmax


def fig_problem():
    fs, x, y, _ = load_demo("Sound 2")
    theta = np.abs(y).max()
    start = int(np.argmax(np.abs(x))) - 100
    idx = np.arange(start, start + 320)
    t = 1000 * (idx - start) / fs
    fig = plt.figure(figsize=(7, 4.1), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, x[idx], color="#666666", linewidth=1, label="clean $x$")
    ax.plot(t, y[idx], color="#ec4647", linewidth=1.6, label="clipped $y$")
    for s in [-1, 1]:
        ax.axhline(s * theta, color="black", linestyle=":", linewidth=0.8)
    ax.text(t[-1] + 0.15, theta, r"$\theta$", va="center")
    ax.text(t[-1] + 0.15, -theta, r"$-\theta$", va="center")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_xlim(0, t[-1])
    ax.legend(loc="upper right", ncol=2)
    vmax = None
    for j, (s, title) in enumerate([(x, "Clean"), (y, "Clipped")]):
        ax = fig.add_subplot(gs[1, j])
        im, vmax = spectrogram(ax, s, fs, vmax)
        ax.set_title(title, fontsize=9)
        if j == 0:
            ax.set_ylabel("Frequency (kHz)")
    fig.colorbar(im, ax=fig.axes[1:], label="dB")
    savefig(fig, "problem")


def fig_shrinkage():
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.2), layout="constrained")
    u = np.linspace(0, 4, 400)
    a = to_torch(u)[None] + 0j
    ax = axes[0]
    ax.plot(u, u, color="black", linestyle=":", linewidth=0.8)
    ax.plot(u, lasso(a, 1.0).real[0].cpu(), color=COLORS["L"], label="L")
    ax.plot(u, ew(a, 1.0).real[0].cpu(), color=COLORS["EW"], label="EW")
    ax.set_xlabel(r"$|\alpha|$")
    ax.set_ylabel(r"$|\mathcal{S}_\lambda(\alpha)|$")
    ax.set_title(r"Rules for $\lambda = 1$", fontsize=9)
    ax.legend()

    ax = axes[1]
    for i in range(7):
        for j in range(11):
            inside = 2 <= i <= 4 and 2 <= j <= 8
            color = COLORS["EW"] if (i, j) == (3, 5) else "#b6d5f8" if inside else "white"
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, edgecolor="#999999", linewidth=0.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel(r"Time $\tau$")
    ax.set_ylabel(r"Frequency $\nu$")
    ax.set_title(r"$\mathcal{N}(\tau,\nu)$ of size $3 \times 7$", fontsize=9)

    # the same noisy horizontal line seen by the two rules
    rng = np.random.default_rng(2)
    z = 0.45 * np.abs(rng.standard_normal((40, 25)) + 1j * rng.standard_normal((40, 25)))
    z[5:35, 12] += 1.0
    kept = np.stack([(ew(to_torch(z) + 0j, 1.1).abs() > 0).cpu().numpy(),
                     (pew(to_torch(z) + 0j, 1.1 * np.sqrt(7), (1, 7)).abs() > 0).cpu().numpy()])
    ax = axes[2]
    ax.imshow(np.hstack([kept[0].T, np.full((25, 2), 0.5), kept[1].T]), origin="lower", aspect="auto",
              cmap="Blues", vmin=0, vmax=1.3, interpolation="nearest")
    ax.grid(False)
    ax.set_xticks([20, 62], ["EW", "PEW"])
    ax.set_yticks([])
    ax.set_title("Kept coefficients (toy example)", fontsize=9)
    savefig(fig, "shrinkage")


def fig_reproduction():
    ours = load("benchmark.csv")
    m = ours.merge(published(), on=["method", "sound", "isdr"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for method in ["EW", "PEW", "A-SPADE"]:
        s = m[m.method == method]
        axes[0].scatter(s.published, s.dsdr_c, s=12, alpha=0.75, color=COLORS[method], marker=MARKERS[method],
                        linewidths=0, label=method)
    axes[0].plot([4, 33], [4, 33], color="black", linestyle=":", linewidth=0.8)
    axes[0].set_xlabel(r"Published $\Delta$SDR$_c$ (dB)")
    axes[0].set_ylabel(r"Our $\Delta$SDR$_c$ (dB)")
    axes[0].legend()
    for method in ["PEW", "EW", "WGL", "L"]:
        mean = ours[ours.method == method].groupby("isdr").dsdr_c.mean()
        axes[1].plot(mean.index, mean, **style(method))
        if method in ["EW", "PEW"]:
            ref = published().query("method == @method").groupby("isdr").published.mean()
            axes[1].plot(ref.index, ref, color="black", linestyle=":", linewidth=1.2,
                         label="published" if method == "PEW" else None)
    axes[1].set_xlabel("Input SDR (dB)")
    axes[1].set_ylabel(r"Mean $\Delta$SDR$_c$ (dB)")
    axes[1].set_xticks(LEVELS)
    axes[1].legend(fontsize=8)
    savefig(fig, "reproduction")


def fig_demo():
    sig = np.load(os.path.join(ROOT, "results", "demo_signals.npz"))
    fs, x, y, x_prof = load_demo("Sound 2")
    start = int(np.argmax(np.abs(x))) - 100
    idx = np.arange(start, start + 200)
    t = 1000 * (idx - start) / fs
    fig = plt.figure(figsize=(7, 4), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, x[idx], color="black", linewidth=2.5, alpha=0.25, label="clean")
    ax.plot(t, x_prof[idx], color="#ec4647", linewidth=1.1, linestyle="--", label="restored file")
    for rule in ["L", "PEW"]:
        ax.plot(t, sig[f"Sound 2|{rule}|100"][idx], color=COLORS[rule], linewidth=1.1, label=f"our {rule}")
    theta = np.abs(y).max()
    ax.axhspan(-theta, theta, color="black", alpha=0.05, linewidth=0)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1))
    vmax = spectrogram(plt.figure().gca(), x, fs, None)[1]
    plt.close()
    panels = [("Clipped", y), ("Our EW", sig["Sound 2|EW|100"]), ("Our PEW", sig["Sound 2|PEW|100"]),
              ("Restored file", x_prof)]
    for j, (title, s) in enumerate(panels):
        ax = fig.add_subplot(gs[1, j])
        im, _ = spectrogram(ax, x - s, fs, vmax)
        ax.set_title(title, fontsize=9)
        if j == 0:
            ax.set_ylabel("Freq. (kHz)")
        else:
            ax.set_yticklabels([])
    fig.colorbar(im, ax=fig.axes[1:], label="dB")
    savefig(fig, "demo")


def fig_theta():
    d = load("demo_theta.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True, layout="constrained")
    for ax, (sound, s) in zip(axes, d.groupby("sound")):
        for rule in ["PEW", "EW", "WGL", "L"]:
            r = s[s.method == rule]
            ax.plot(r.theta, r.sdr, **style(rule))
        r = s[s.method == "L"]
        ax.plot(r.theta, r.sdr_y, color="black", linestyle=":", linewidth=1.2, label="clipped $y$")
        ax.set_title(sound, fontsize=9)
        ax.set_xlabel(r"Clipping threshold $\theta$")
    axes[0].set_ylabel("SDR (dB)")
    axes[0].legend(fontsize=8)
    savefig(fig, "theta")


def fig_parameters():
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained", width_ratios=[1.15, 1])
    table = load("size.csv").groupby(["n_freq", "n_time"]).dsdr_c.mean().unstack()
    ax = axes[0]
    im = ax.imshow(table, origin="lower", cmap="Blues", aspect="auto", vmin=table.values.min() - 2)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > table.values.min() + 0.55 * np.ptp(table.values) else "black")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel("Size in time")
    ax.set_ylabel("Size in frequency")
    ax.set_title(r"$\Delta$SDR$_c$ (dB) of PEW, input SDR 5 dB", fontsize=9)
    ax.grid(False)

    ax = axes[1]
    w = load("window.csv").groupby(["isdr", "red", "L"]).dsdr_c.mean()
    for level, color in [(3, "#257de0"), (10, "#f47230")]:
        for red, ls in [(1, "-"), (2, "--")]:
            s = w[level, red]
            ax.plot(s.index, s, ls, marker="o", color=color, label=f"{level} dB, M = {red if red > 1 else ''}L")
    ax.set_xscale("log", base=2)
    ax.set_xticks(s.index, s.index)
    ax.minorticks_off()
    ax.set_xlabel("Window length $L$ (samples, 16 kHz)")
    ax.set_ylabel(r"$\Delta$SDR$_c$ (dB)")
    ax.set_ylim(3, 18.5)
    ax.legend(fontsize=8, loc="lower right", ncol=2, title="input SDR", title_fontsize=8)
    savefig(fig, "parameters")


def fig_path():
    d = load("path.csv")
    mean = d.groupby(["rule", "run", "lam"]).dsdr_c.mean()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")
    blues = {"warm 20": "#b6d5f8", "warm 50": "#6aabf1", "warm 100": "#257de0", "warm 500": "#0e3d7e"}
    for ax, rule in zip(axes, ["EW", "PEW"]):
        for run, color in blues.items():
            s = mean[rule, run]
            ax.plot(s.index, s, color=color, label=f"{run.split()[1]} iterations")
        s = mean[rule, "ista 100"]
        ax.plot(s.index, s, color="#ec4647", linestyle="--", label="100, no extrapolation")
        if rule == "PEW":
            s = mean[rule, "cold 2000"]
            ax.plot(s.index, s, "x", color="black", label="cold start, 2000")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(r"$\lambda$ (decreasing $\rightarrow$)")
        ax.set_title(rule, fontsize=9)
    axes[0].set_ylabel(r"$\Delta$SDR$_c$ (dB)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside right center", fontsize=8)
    savefig(fig, "path")


def fig_comparison():
    ours = load("benchmark.csv")
    pub = published()
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    for method in ["PEW", "A-SPADE", "PW-l1", "EW", "WGL", "L", "l1"]:
        s = ours[ours.method == method].groupby("isdr").dsdr_c.mean()
        ax.plot(s.index, s, **style(method))
    s = pub[pub.method == "NMF"].groupby("isdr").published.mean()
    ax.plot(s.index, s, color=COLORS["NMF"], marker=MARKERS["NMF"], markersize=7, linestyle="--",
            label="NMF (published)")
    ax.set_xticks(LEVELS)
    ax.set_xlabel("Input SDR (dB)")
    ax.set_ylabel(r"Mean $\Delta$SDR$_c$ (dB)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    savefig(fig, "comparison")


def fig_noise():
    d = load("noise.csv")
    isnrs = sorted(d.isnr.unique())
    fig, axes = plt.subplots(1, len(isnrs), figsize=(7, 2.5), sharey=True, layout="constrained")
    for ax, isnr in zip(axes, isnrs):
        s = d[d.isnr == isnr]
        for rule in ["PEW", "EW"]:
            g = s[s.method == rule].groupby("lam").sdr.mean()
            ax.plot(g.index, g, color=COLORS[rule], label=rule)
        ax.axhline(s[s.method == "A-SPADE"].sdr.mean(), color=COLORS["A-SPADE"], linestyle="--", label="A-SPADE")
        ax.axhline(s.groupby("sound").sdr_y.first().mean(), color="black", linestyle=":", linewidth=1, label="$y$")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_title(f"iSNR = {isnr} dB", fontsize=9)
        ax.set_xlabel(r"$\lambda$")
    axes[0].set_ylabel("SDR (dB)")
    axes[0].legend(fontsize=7.5)
    savefig(fig, "noise")


FIGURES = {k[4:]: f for k, f in globals().items() if k.startswith("fig_")}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
