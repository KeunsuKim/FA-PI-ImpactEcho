# Validation (2026-10-09)

Checks performed on this repository against the manuscript of 2026-10-09.

## Reported values
- `make_paper_results.py --source reference` reproduces every public bridge-deck value printed in the
  manuscript: Table 4 (64 values), Tables S1–S4 bridge-deck section (208 mean ± SD entries),
  Table 5 bridge-deck columns (18 values) and the Figure 5(b) labels (6 values plus 2 reference lines).
- The values in `reference/` are taken from the original runs. Accuracy means and SDs in
  `reference/metrics_n500.csv` and `reference/summary.csv` agree to < 2e-14.

## Retraining with this code (RTX 3090, PyTorch 2.8.0+cu128, original-condition data)
- `download_data.py` data: archive and all 2,016 signal hashes verified.
- `run_experiments.py --models fapi fft --conditions Clean` (N = 500): candidate validation losses for
  all six FA-PI and five Smoothed-FFT kernel widths, the selected widths (FA-PI σ = 0.01,
  Smoothed FFT σ = 0.25 bins) and all fold test metrics are identical to the original run (max |Δ| = 0).
- `run_experiments.py --models cwt --conditions Clean`: fold-mean accuracy, macro precision, recall and
  F1 and their SDs equal the reference values (max |Δ| < 2e-14).
- `run_bandwidth_sensitivity.py --conditions Clean --sigmas 0.005 1`: per-fold test accuracy, macro F1
  and best validation loss identical to the original sensitivity run (max |Δ| = 0).
- `make_paper_results.py --source results` on a complete results tree gives the same Table 5,
  Figure 5(b) values and FA-PI / FFT / Smoothed-FFT columns of Tables S1–S4 as the reference build.
- `run_experiments.py --smoke-test --device cpu --models fapi fft cwt --conditions Clean` completes.

The remaining 12 noisy conditions and other N use the same code path but were not retrained for this
check (each full sweep takes hours). On other GPUs or library versions retraining can differ at the
floating-point level.

## Earlier checks (2026-09-12, 2026-10-03)
- Noise generation: 60 regenerated noisy examples (12 conditions × 5 samples) match the original
  bundles within float32 tolerance.
- CWT-Softmax uses the same split and five folds as the Fourier methods (`metadata/CWT/split.npz`);
  retraining reproduced the reference values for the Clean and Gaussian 10 dB conditions.
