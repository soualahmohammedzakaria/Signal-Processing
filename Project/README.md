# Audio declipping with social sparsity

In this project, we study the method of Siedenburg, Kowalski and Dörfler (ICASSP 2014).

Here is how the code is organized:

| File | Content |
|:--|:--|
| `code/declip.py` | STFT, thresholding rules (L, WGL, EW, PEW) and the declipping algorithm |
| `code/other_methods.py` | consistent l1, weighted l1 and A-SPADE |
| `code/run_demo.py` | the two sounds of the web page of M. Kowalski |
| `code/run_benchmark.py` | ten excerpts, seven clipping levels, all the methods |
| `code/run_parameters.py` | neighbourhood, window, path of lambda, scale, noise, average |
| `code/run_time.py` | computing time |
| `code/figures.py` | figures of the report |

You can run the code with the following commands:

```
pip install -r requirements.txt
python code/run_demo.py
python code/run_benchmark.py
python code/run_parameters.py
python code/run_time.py
python code/figures.py
```

The scores are saved in `results/`. With a GPU (RTX 3060 Laptop) the benchmark and the parameters take about one hour each. It also runs on a CPU, but it is much slower.

**Data:**
- `data/demo`: https://www.mkowalski.universite-paris-saclay.fr/demo.html#declipping
- `data/sqam`: sounds and published scores of https://github.com/rajmic/declipping2020_codes
