# Lab Work 4 STFT Denoising Studio

We made a small app for the Lab Work 4:

- choose one of the three recorded noises and an input SNR,
- compare hard thresholding and spectral subtraction,
- adjust the STFT window, overlap, and threshold `lambda`,
- listen to the reconstructed signal and inspect waveforms, spectra, and spectrograms.

From this directory:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5004>. Processing stays on the local computer.
