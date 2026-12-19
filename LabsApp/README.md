# Signal Labs Studio

One app for the six lab works. The apps of the Labs 1, 2 and 4 needed Python, this one runs entirely in the browser, so it can be hosted on GitHub Pages. The sounds and images that you open stay on your computer.

| Lab | What you can try |
|:--|:--|
| 1 | guitar tuner, image reduction and enlargement with the Fourier transform |
| 2 | IIR and FIR delay effects, gradient, Sobel, averaging and Gaussian filters |
| 3 | periodogram, Welch and colour of a noise, local Wiener filter (sound or image) |
| 4 | STFT denoising with hard thresholding or spectral subtraction |
| 5 | wavelet denoising of an image, with cycle spinning |
| 6 | inpainting and compressed sensing with FISTA (sound or image) |

## Run it locally

```powershell
python serve.py
```

It opens the app in the browser, keep the window open while you use it. Opening `index.html` directly does not work, the browser blocks the scripts and the data.

## Deployment

The workflow `.github/workflows/pages.yml` publishes this folder at each push on `main` that changes it. It needs *Settings > Pages > Source: GitHub Actions* in the repository.

## Files

- `js/dsp.js`, `js/wavelets.js`, `js/inverse.js`: FFT, STFT, wavelets, FISTA
- `js/labs.js`: one function per experiment, called by `js/worker.js`
- `js/app.js`, `js/plots.js`, `js/media.js`: the page, the plots, the reading of the files
- `js/filters.js`: filters exported from PyWavelets
- `data/`: samples of the labs (`dog.jpg` is reduced to 1024 pixels)
