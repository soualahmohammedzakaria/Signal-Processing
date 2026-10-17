from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request
from scipy.io import wavfile
from scipy.signal import istft, resample_poly, stft

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NOISE_FILES = {"noise1": "noise1.wav", "noise2": "noise2.wav", "noise3": "noise3.wav"}
NOISE_LABELS = {"noise1": "Noise 1", "noise2": "Noise 2", "noise3": "Noise 3"}


def figure_data(figure: plt.Figure) -> str:
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def read_wav(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, raw = wavfile.read(path)
    return normalize_audio(sample_rate, raw, path.name)


def read_uploaded_wav(uploaded) -> tuple[int, np.ndarray]:
    if not uploaded or not uploaded.filename:
        raise ValueError("Choose a WAV music file to upload.")
    if Path(uploaded.filename).suffix.lower() != ".wav":
        raise ValueError("The uploaded music must be a WAV file.")
    sample_rate, raw = wavfile.read(uploaded.stream)
    return normalize_audio(sample_rate, raw, uploaded.filename)


def normalize_audio(sample_rate: int, raw: np.ndarray, name: str) -> tuple[int, np.ndarray]:
    signal = np.asarray(raw, dtype=np.float64)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    peak = np.max(np.abs(signal)) if signal.size else 0.0
    if peak == 0:
        raise ValueError(f"{name} is empty or silent.")
    return int(sample_rate), signal / peak


def match_sample_rate(signal: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return signal
    divisor = np.gcd(source_rate, target_rate)
    return resample_poly(signal, target_rate // divisor, source_rate // divisor)


def prepare_noise(noise: np.ndarray, length: int) -> np.ndarray:
    noise = noise - np.mean(noise)
    if noise.size < length:
        noise = np.tile(noise, int(np.ceil(length / noise.size)))
    return noise[:length]


def isnr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(clean**2) / max(np.mean(noise**2), 1e-30)))


def osnr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(clean**2) / max(np.sum((clean - estimate) ** 2), 1e-30)))


def make_stft(signal: np.ndarray, sample_rate: int, nperseg: int, overlap: float):
    noverlap = int(nperseg * overlap)
    return stft(
        signal,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nperseg,
        boundary="zeros",
        padded=True,
    )


def noise_psd(noise: np.ndarray, sample_rate: int, nperseg: int, overlap: float) -> np.ndarray:
    _, _, spectrum = make_stft(noise, sample_rate, nperseg, overlap)
    power = np.mean(np.abs(spectrum) ** 2, axis=1)
    return np.maximum(power, 1e-12 * max(float(power.max()), 1e-30))


def denoise(
    noisy: np.ndarray,
    noise_spectrum: np.ndarray,
    sample_rate: int,
    nperseg: int,
    overlap: float,
    lam: float,
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frequencies, times, noisy_stft = make_stft(noisy, sample_rate, nperseg, overlap)
    if method == "hard":
        gain = (np.abs(noisy_stft) > lam * np.sqrt(noise_spectrum)[:, None]).astype(float)
    else:
        power = np.abs(noisy_stft) ** 2
        gain = np.zeros_like(power)
        np.divide(
            lam**2 * noise_spectrum[:, None],
            power,
            out=gain,
            where=power > 0,
        )
        gain = np.maximum(0.0, 1.0 - gain)
    estimate = istft(
        gain * noisy_stft,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=int(nperseg * overlap),
        nfft=nperseg,
        input_onesided=True,
        boundary=True,
    )[1][: len(noisy)]
    return estimate, frequencies, times, gain


def diagnostics(
    clean: np.ndarray,
    noisy: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
    noisy_stft: np.ndarray,
    estimate_stft: np.ndarray,
    frequencies: np.ndarray,
    times: np.ndarray,
) -> str:
    count = min(len(clean), sample_rate * 8)
    time_axis = np.arange(count) / sample_rate
    figure, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(time_axis, clean[:count], label="Clean", linewidth=0.6)
    axes[0, 0].plot(time_axis, noisy[:count], label="Noisy", linewidth=0.45, alpha=0.65)
    axes[0, 0].plot(time_axis, estimate[:count], label="Denoised", linewidth=0.6)
    axes[0, 0].set_title("Waveforms")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].plot(frequencies / 1000, 20 * np.log10(np.abs(noisy_stft).mean(axis=1) + 1e-12), label="Noisy")
    axes[0, 1].plot(frequencies / 1000, 20 * np.log10(np.abs(estimate_stft).mean(axis=1) + 1e-12), label="Denoised")
    axes[0, 1].set_title("Average STFT magnitude")
    axes[0, 1].set_xlabel("Frequency (kHz)")
    axes[0, 1].set_ylabel("Magnitude (dB)")
    axes[0, 1].legend(fontsize=8)
    for axis, spectrum, title in (
        (axes[1, 0], noisy_stft, "Noisy spectrogram"),
        (axes[1, 1], estimate_stft, "Denoised spectrogram"),
    ):
        image = axis.pcolormesh(
            times, frequencies / 1000, 20 * np.log10(np.abs(spectrum) + 1e-12),
            shading="auto", cmap="magma",
        )
        axis.set_title(title)
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Frequency (kHz)")
        axis.set_ylim(0, sample_rate / 2000)
        figure.colorbar(image, ax=axis, label="dB")
    figure.tight_layout()
    return figure_data(figure)


def encode_audio(signal: np.ndarray, sample_rate: int) -> str:
    output = io.BytesIO()
    wavfile.write(output, sample_rate, np.int16(np.clip(signal, -1, 1) * 32767))
    return base64.b64encode(output.getvalue()).decode("ascii")


@app.get("/")
def index():
    return render_template("index.html", noise_labels=NOISE_LABELS)


@app.post("/api/denoise")
def denoise_api():
    try:
        noise_key = request.form.get("noise", "noise1")
        method = request.form.get("method", "hard")
        isnr_target = float(request.form.get("isnr", 10))
        lam = float(request.form.get("lambda", 3))
        nperseg = int(request.form.get("nperseg", 1024))
        overlap = float(request.form.get("overlap", 0.75))
        if noise_key not in NOISE_FILES:
            raise ValueError("Choose one of the three bundled noise recordings.")
        if method not in {"hard", "spectral"}:
            raise ValueError("Choose hard thresholding or spectral subtraction.")
        if not -10 <= isnr_target <= 40 or lam < 0 or lam > 100:
            raise ValueError("Use an iSNR from -10 to 40 dB and lambda from 0 to 100.")
        if nperseg < 128 or nperseg > 4096 or nperseg & (nperseg - 1):
            raise ValueError("The STFT window must be a power of two from 128 to 4096.")
        if not 0 <= overlap < 1:
            raise ValueError("Overlap must be between 0 and 0.99.")

        uploaded_music = request.files.get("music")
        if uploaded_music and uploaded_music.filename:
            sample_rate, clean = read_uploaded_wav(uploaded_music)
            music_name = uploaded_music.filename
        else:
            sample_rate, clean = read_wav(DATA_DIR / "music.wav")
            music_name = "Bundled music.wav"
        noise_rate, raw_noise = read_wav(DATA_DIR / NOISE_FILES[noise_key])
        noise = prepare_noise(match_sample_rate(raw_noise, noise_rate, sample_rate), len(clean))
        target_power = np.mean(clean**2) / 10 ** (isnr_target / 10)
        noise *= np.sqrt(target_power / max(np.mean(noise**2), 1e-30))
        noisy = clean + noise
        spectrum = noise_psd(noise, sample_rate, nperseg, overlap)
        estimate, frequencies, times, gain = denoise(
            noisy, spectrum, sample_rate, nperseg, overlap, lam, method
        )
        _, _, noisy_stft = make_stft(noisy, sample_rate, nperseg, overlap)
        _, _, estimate_stft = make_stft(estimate, sample_rate, nperseg, overlap)
        measured_isnr = isnr_db(clean, noise)
        input_osnr = osnr_db(clean, noisy)
        output_osnr = osnr_db(clean, estimate)
        return jsonify(
            noise=NOISE_LABELS[noise_key],
            music=music_name,
            method="Hard thresholding" if method == "hard" else "Spectral subtraction",
            sample_rate=sample_rate,
            duration=round(len(clean) / sample_rate, 3),
            isnr=round(measured_isnr, 2),
            input_osnr=round(input_osnr, 2),
            output_osnr=round(output_osnr, 2),
            gain_db=round(output_osnr - input_osnr, 2),
            lambda_value=lam,
            kept_percent=round(100 * float(np.mean(gain > 0)), 2),
            audio=encode_audio(estimate, sample_rate),
            plot=diagnostics(
                clean, noisy, estimate, sample_rate, noisy_stft, estimate_stft, frequencies, times
            ),
        )
    except (OSError, ValueError) as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(debug=True, port=5004)
