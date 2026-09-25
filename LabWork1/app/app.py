from pathlib import Path
import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
from scipy.fft import fft2, fftshift, ifft2, ifftshift, rfft, rfftfreq
from scipy.io import wavfile

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

REFERENCE_NOTES = {
    "E4": (329.63, 0.15),
    "B3": (246.94, 0.15),
    "G3": (196.00, 0.15),
    "D3": (146.83, 0.08),
    "A2": (110.00, 0.08),
    "E2": (82.41, 0.04),
}


def figure_data(figure):
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(output.getvalue()).decode("ascii")


def accuracy_cents(error, threshold):
    return 0 if error == 0 else int(np.ceil(error / threshold))


def analyze_audio(file_storage):
    sample_rate, raw_data = wavfile.read(file_storage)
    signal = np.asarray(raw_data, dtype=float)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    signal -= signal.mean()
    if signal.size == 0 or np.max(np.abs(signal)) == 0:
        raise ValueError("The recording does not contain an audible signal.")

    frequencies = rfftfreq(signal.size, 1 / sample_rate)
    spectrum = np.abs(rfft(signal))
    valid = (frequencies >= 50) & (frequencies <= min(400, sample_rate / 2))
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        raise ValueError("The recording has no usable frequencies between 50 and 400 Hz.")

    dominant_index = valid_indices[np.argmax(spectrum[valid_indices])]
    dominant_frequency = float(frequencies[dominant_index])
    candidates = []
    for note, (reference, threshold) in REFERENCE_NOTES.items():
        band = (frequencies >= reference * 0.85) & (frequencies <= reference * 1.15)
        indices = np.flatnonzero(band)
        if indices.size:
            index = indices[np.argmax(spectrum[indices])]
            candidates.append((spectrum[index], note, reference, threshold, index))
    _, note, reference, threshold, fundamental_index = max(candidates, key=lambda item: item[0])
    fundamental = float(frequencies[fundamental_index])
    error = abs(fundamental - reference)
    harmonic = max(1, min(5, int(round(dominant_frequency / reference))))

    time = np.arange(signal.size) / sample_rate
    plot_count = min(signal.size, sample_rate * 3)
    figure, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(time[:plot_count], signal[:plot_count], color="#d97757", linewidth=0.7)
    axes[0].set_title("Time domain")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[1].plot(frequencies, spectrum / signal.size, color="#176b87", linewidth=0.8)
    axes[1].axvline(fundamental, color="#d97757", linestyle="--", label=f"Fundamental {fundamental:.2f} Hz")
    axes[1].set_xlim(50, min(400, sample_rate / 2))
    axes[1].set_title("One-sided magnitude spectrum")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude")
    axes[1].legend()
    figure.tight_layout()

    return {
        "filename": file_storage.filename,
        "sample_rate": int(sample_rate),
        "duration": round(signal.size / sample_rate, 3),
        "fundamental_frequency": round(fundamental, 2),
        "note": note,
        "reference_frequency": reference,
        "dominant_peak": round(dominant_frequency, 2),
        "harmonic": harmonic,
        "error_hz": round(error, 3),
        "accuracy_cents": accuracy_cents(error, threshold),
        "plot": figure_data(figure),
    }


def image_array(file_storage):
    image = Image.open(file_storage).convert("L")
    return np.asarray(image, dtype=float)


def image_plot(original, processed, title):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")
    axes[1].imshow(processed, cmap="gray")
    axes[1].set_title(title)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    return figure_data(figure)


def image_spectrum(image):
    spectrum = 20 * np.log(np.abs(fftshift(fft2(image))) + 1)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.imshow(spectrum, cmap="gray")
    axis.set_title("Centered Fourier magnitude spectrum")
    axis.axis("off")
    figure.tight_layout()
    return figure_data(figure)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/audio")
def audio_api():
    uploaded = request.files.get("audio")
    if not uploaded or not uploaded.filename.lower().endswith(".wav"):
        return jsonify(error="Please upload a WAV recording."), 400
    try:
        return jsonify(analyze_audio(uploaded))
    except Exception as error:
        return jsonify(error=str(error)), 400


@app.post("/api/image")
def image_api():
    uploaded = request.files.get("image")
    if not uploaded:
        return jsonify(error="Please upload an image."), 400
    try:
        original = image_array(uploaded)
        operation = request.form.get("operation", "spectrum")
        factor = max(1, int(request.form.get("factor", 2)))
        if operation == "subsample":
            processed = original[::factor, ::factor]
            title = f"Spatial subsampling x{factor}"
        elif operation == "reduce":
            shifted = fftshift(fft2(original))
            height, width = original.shape
            new_height, new_width = max(1, height // factor), max(1, width // factor)
            top, left = (height - new_height) // 2, (width - new_width) // 2
            cropped = shifted[top:top + new_height, left:left + new_width]
            processed = np.abs(ifft2(ifftshift(cropped)))
            title = f"Fourier reduction x{factor}"
        elif operation == "enlarge":
            shifted = fftshift(fft2(original))
            pad_y, pad_x = (factor - 1) * original.shape[0] // 2, (factor - 1) * original.shape[1] // 2
            padded = np.pad(shifted, ((pad_y, pad_y), (pad_x, pad_x)))
            processed = np.abs(ifft2(ifftshift(padded)))
            title = f"Fourier enlargement x{factor}"
        else:
            return jsonify(filename=uploaded.filename, operation="spectrum", spectrum=image_spectrum(original))
        processed /= max(processed.max(), 1)
        return jsonify(filename=uploaded.filename, operation=operation, shape=list(processed.shape), plot=image_plot(original / 255, processed, title), spectrum=image_spectrum(original))
    except Exception as error:
        return jsonify(error=str(error)), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
