from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from scipy.io import wavfile
from scipy.signal import convolve2d, freqz

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024


def figure_data(figure):
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def load_audio(file_storage):
    sample_rate, raw = wavfile.read(file_storage)
    signal = np.asarray(raw, dtype=np.float64)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    peak = np.max(np.abs(signal)) if signal.size else 0
    if peak == 0:
        raise ValueError("The recording is empty or silent.")
    return int(sample_rate), signal / peak


def delay_filter(signal, alpha, beta, delay, feedback):
    output = np.zeros_like(signal)
    for index, sample in enumerate(signal):
        delayed = output[index - delay] if index >= delay else 0.0
        output[index] = alpha * sample + (beta * delayed if feedback else beta * (signal[index - delay] if index >= delay else 0.0))
    peak = np.max(np.abs(output)) or 1.0
    return output / peak


def audio_plot(input_signal, output_signal, sample_rate, title):
    count = min(input_signal.size, sample_rate * 3)
    time = np.arange(count) / sample_rate
    frequencies = np.fft.rfftfreq(count, 1 / sample_rate)
    input_spectrum = np.abs(np.fft.rfft(input_signal[:count])) / count
    output_spectrum = np.abs(np.fft.rfft(output_signal[:count])) / count
    figure, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(time, input_signal[:count], label="Input", linewidth=0.7, alpha=0.7)
    axes[0].plot(time, output_signal[:count], label="Filtered", linewidth=0.7)
    axes[0].set_title(title)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[1].plot(frequencies, input_spectrum, label="Input", linewidth=0.7, alpha=0.7)
    axes[1].plot(frequencies, output_spectrum, label="Filtered", linewidth=0.7)
    axes[1].set_xlim(0, min(sample_rate / 2, 12000))
    axes[1].set_title("Magnitude spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].legend()
    figure.tight_layout()
    return figure_data(figure)


def encode_audio(signal, sample_rate):
    output = io.BytesIO()
    wavfile.write(output, sample_rate, np.int16(np.clip(signal, -1, 1) * 32767))
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_array(file_storage):
    image = Image.open(file_storage).convert("L")
    image.thumbnail((1400, 1400))
    return np.asarray(image, dtype=np.float64) / 255.0


def gaussian_kernel(sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    axis = np.arange(-radius, radius + 1)
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def image_plot(original, processed, title):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    axes[0].imshow(original, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    axes[1].imshow(processed, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(title)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    return figure_data(figure)


def process_image(image, operation, size, sigma):
    if operation == "gradient":
        gx = convolve2d(image, [[-1, 1]], mode="same", boundary="symm")
        gy = convolve2d(image, [[-1], [1]], mode="same", boundary="symm")
        result, title = np.hypot(gx, gy), "Gradient magnitude"
    elif operation == "sobel":
        gx = convolve2d(image, [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], mode="same", boundary="symm")
        gy = convolve2d(image, [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], mode="same", boundary="symm")
        result, title = np.hypot(gx, gy), "Sobel magnitude"
    elif operation == "average":
        kernel = np.ones((size, size), dtype=np.float64) / (size * size)
        result, title = convolve2d(image, kernel, mode="same", boundary="symm"), f"Averaging {size}x{size}"
    elif operation == "gaussian":
        result, title = convolve2d(image, gaussian_kernel(sigma), mode="same", boundary="symm"), f"Gaussian sigma={sigma:g}"
    else:
        raise ValueError("Unknown image filter.")
    result -= result.min()
    result /= result.max() or 1.0
    return result, title


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/audio")
def audio_api():
    uploaded = request.files.get("audio")
    if not uploaded or not uploaded.filename.lower().endswith(".wav"):
        return jsonify(error="Please upload a WAV recording."), 400
    try:
        sample_rate, signal = load_audio(uploaded)
        mode = request.form.get("mode", "iir")
        delay_ms = float(request.form.get("delay_ms", 250))
        alpha = float(request.form.get("alpha", 1.0))
        beta = float(request.form.get("beta", 0.5))
        delay = max(1, int(round(sample_rate * delay_ms / 1000)))
        if not 1 <= delay_ms <= 2000 or alpha < 0 or beta < 0 or beta > 0.99:
            raise ValueError("Use delay 1-2000 ms, alpha >= 0, and beta between 0 and 0.99.")
        if mode == "iir":
            output = delay_filter(signal, alpha, beta, delay, True)
        else:
            output = delay_filter(signal, 1.0, alpha, delay, False)
        return jsonify(filename=uploaded.filename, mode=mode, sample_rate=sample_rate,
                       duration=round(signal.size / sample_rate, 3), delay_ms=delay_ms,
                       alpha=alpha, beta=beta, stable=mode != "iir" or beta < 1,
                       plot=audio_plot(signal, output, sample_rate, f"{mode.upper()} delay effect"),
                       audio=encode_audio(output, sample_rate))
    except Exception as error:
        return jsonify(error=str(error)), 400


@app.post("/api/image")
def image_api():
    uploaded = request.files.get("image")
    if not uploaded:
        return jsonify(error="Please upload an image."), 400
    try:
        image = image_array(uploaded)
        operation = request.form.get("operation", "sobel")
        size = int(request.form.get("size", 3))
        sigma = float(request.form.get("sigma", 2))
        if size < 3 or size > 15 or size % 2 == 0 or sigma <= 0 or sigma > 10:
            raise ValueError("Use an odd window size from 3 to 15 and sigma from 0.1 to 10.")
        processed, title = process_image(image, operation, size, sigma)
        return jsonify(filename=uploaded.filename, operation=operation,
                       shape=list(processed.shape), plot=image_plot(image, processed, title))
    except Exception as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(debug=True, port=5001)