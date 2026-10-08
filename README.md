# FA-PI: public bridge-deck (Dorafshan) reproduction

Code for the public-data part of *From Fourier Amplitudes to Persistence Images for
Impact-Echo Defect Detection* (Keunsu Kim, Suyoung Choi, Meiyan Kang).

The repository reproduces every **public bridge-deck (Dorafshan)** result in the manuscript:

| Manuscript item | Content | Built by |
|---|---|---|
| Table 4 | Original signals and noise-type means; accuracy, macro precision / recall / F1 | `make_paper_results.py` |
| Tables S1–S4 (public bridge-deck section) | 13 conditions × 4 methods, mean ± SD over five fold models | `make_paper_results.py` |
| Table 5 (public bridge-deck columns) | N = 200–1000 sensitivity | `make_paper_results.py` |
| Figure 4 (public bridge-deck row) | condition-matched test accuracy | `make_paper_results.py` |
| Figure 5(b) | FA-PI Gaussian kernel-width (σ) sensitivity at N = 500 | `run_bandwidth_sensitivity.py`, `make_paper_results.py` |

Methods: **FA-PI–Softmax**, **FFT–Softmax**, **Smoothed-FFT–Softmax** and **CWT (magnitude)–Softmax**.
The experimental backfill-void dataset is not public, so its results cannot be reproduced from this
repository. The repository contains no signal data, pretrained weights or checkpoints.

## 1. Install

Python 3.11–3.13 (tested with 3.13).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Full runs are intended for an NVIDIA GPU. If the default PyTorch build cannot use your GPU, install a
driver-compatible PyTorch 2.8.0 (https://pytorch.org/get-started/locally/). `--device cpu` works but
full experiments are slow. The CWT feature cache needs about 5.3 GB of disk.

## 2. Tables and figures from the reported results (no training)

```bash
python make_paper_results.py --source reference
```

Reads `reference/` and writes the tables (CSV) and figures (PDF/PNG) to `paper_outputs/reference/`.

## 3. Download the public dataset

```bash
python download_data.py
```

Source: Dorafshan & Azari (2020), Mendeley Data v1, https://doi.org/10.17632/44rb96872r.1
(CC BY 4.0; see `DATA_LICENSE.md`). The ~27.5 MB archive is checked by SHA-256 and the 2,016 signals
are extracted to `data/BareAnnotated/`. Sample order and file hashes are in `metadata/samples.json`
(Sound = 1,504; Defected = 512).

## 4. Quick installation check

```bash
python run_experiments.py --smoke-test --device cpu --models fapi fft cwt --conditions Clean
```

Uses 48 real signals, one epoch and reduced Fourier settings. Output goes to `results/smoke_test/`;
these are **not** paper results.

## 5. Run the paper experiments

```bash
python prepare_data.py                                  # noisy signals + CWT magnitude cache (resumable)
python run_experiments.py                               # FA-PI, FFT, Smoothed FFT, CWT: N=500, 13 conditions
python run_experiments.py --models fapi fft --n-values 200 300 400 600 1000   # Table 5
python run_bandwidth_sensitivity.py                     # Figure 5(b): 6 sigmas x 13 conditions
python make_paper_results.py --source results           # tables and figures from your runs
```

One condition first, for example:

```bash
python run_experiments.py --models fapi fft --conditions Gaussian_0dB
```

Results go to `results/paper/` (selected hyperparameters, candidate validation losses, fold indices,
fold metrics, checkpoints). Completed conditions are skipped on rerun; move a condition's output
directory away only if you intend to retrain it. `make_paper_results.py --source results` never falls
back to reference values; incomplete items are reported and skipped.

### Protocol

- Conditions: original signals and Gaussian noise, sinusoidal interference and mixed noise at
  20, 10, 5 and 0 dB SNR (condition-matched training and testing). Noise uses fixed per-sample seeds.
- Split: one stratified held-out test set (30 %) and five stratified folds of the remaining training
  pool, identical for all methods and all N (`metadata/`).
- Training: Adam (lr 1e-3, weight decay 1e-2), batch 32, 100 epochs; in each fold the epoch with the
  lowest validation cross-entropy is kept.
- Fourier input: amplitude-spectrum bins 1..N; N = 500 is the primary setting.
- Kernel widths: FA-PI σ ∈ {0.005, 0.01, 0.05, 0.1, 0.5, 1}; Smoothed FFT σ ∈ {0.25, 0.5, 1, 2, 4} bins.
  The candidate with the lowest mean (over the five folds) of the fold-best validation cross-entropy is
  selected; ties go to the first candidate in the grid. The test set is never used for selection.
- CWT: ssqueezepy 0.6.6 GMW wavelet, magnitude normalised by its per-signal maximum, float32 bicubic
  resize to 224 × 224, BatchNorm + linear Softmax classifier.
- Reported values: mean ± SD (`ddof=0`) of the five fold-specific models on the same held-out test set.
  Noise-type and N-sensitivity summaries are equal-weight means of these per-condition means.

## Reproducibility

The reference values come from the original runs (RTX 3090, PyTorch 2.8.0). On the same setup the
package code reproduces them exactly (see `VALIDATION.md`). Other GPUs, CUDA or library versions can
change floating-point rounding, so retraining elsewhere need not be bitwise identical.

## Repository layout

```
emph_ndt/            FA-PI (fapi.py), FFT / Smoothed FFT (fft.py), CWT (cwt.py), data and noise
metadata/            sample manifest, configs and splits used for the paper runs
reference/           reported results: metrics_n500.csv, summary.csv (all N), bandwidth_sensitivity_n500.csv
run_experiments.py   main comparison and N sensitivity
run_bandwidth_sensitivity.py   FA-PI kernel-width sensitivity
make_paper_results.py          tables and figures
```

## Data and licence

The dataset is by Dorafshan & Azari (2020), CC BY 4.0. Cite it when you use it (`DATA_LICENSE.md`).
