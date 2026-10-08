from __future__ import annotations
import copy, itertools, json, os, pickle, random
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from scipy.ndimage import gaussian_filter1d

from .core import seed_everything
from .fapi import _metrics, _safe_name
@dataclass
class FFTExperimentConfig:
    dataset: str = "Dorafshan"
    label_scheme: str = "original"
    evaluation_mode: str = "CLEAN_TO_NOISY"
    run_tag: str = "20260819_v1"
    data_ratios: list[float] | None = None
    seed: int = 42
    test_size: float = 0.30
    n_folds: int = 5
    epochs: int = 100
    batch_size: int = 32
    lr_classifier: float = 0.001
    weight_decay: float = 0.01
    include_svm: bool = False
    target_snr_dbs: list[int] = field(default_factory=lambda: [0, 5, 10, 20])
    noise_modes: list[str] = field(
        default_factory=lambda: ["Clean", "Gaussian", "Harmonic", "Harmonic_Gaussian"]
    )
    c_grid: list[float] = field(default_factory=lambda: [0.1, 0.5, 1.0])
    fmax_grid: list[int] = field(default_factory=lambda: [400])
    smoothing_sigma_grid: list[float] = field(
        default_factory=lambda: [0.25, 0.5, 1.0, 2.0, 4.0]
    )

def _amplitude(signals, max_fmax):
    # Keep the full positive-frequency spectrum so smoothing happens before fmax cropping.
    fft_mag = np.abs(np.fft.rfft(signals, axis=1))
    positive = 2 * np.sqrt(3) * fft_mag[:, 1:] / signals.shape[1]
    if max_fmax > positive.shape[1]:
        raise ValueError(f"fmax={max_fmax} exceeds available positive-frequency bins")
    return positive.astype(np.float32)

def _smooth_fft(amp, sigma):
    return gaussian_filter1d(
        amp, sigma=float(sigma), axis=1, mode="reflect", truncate=4.0
    ).astype(np.float32)

def _make_svm(C, seed):
    return make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0),
        StandardScaler(),
        LinearSVC(C=C, dual="auto", random_state=seed),
    )

def _train_softmax(train_x, train_y, val_x, val_y, fmax, cfg, num_classes, seed):
    seed_everything(seed)
    device = torch.device(getattr(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = nn.Sequential(nn.BatchNorm1d(fmax), nn.Linear(fmax, num_classes)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr_classifier, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.tensor(train_x[:, :fmax], dtype=torch.float32), torch.tensor(train_y, dtype=torch.long)),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(train_y) % cfg.batch_size == 1,
    )
    vx = torch.tensor(val_x[:, :fmax], dtype=torch.float32, device=device)
    vy = torch.tensor(val_y, dtype=torch.long, device=device)
    best_loss, best_state = float("inf"), None
    for _ in range(cfg.epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(vx), vy).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(vx).argmax(1).cpu().numpy()
    model.best_validation_loss = float(best_loss)
    return model, pred

def _softmax_probs(model, x, fmax):
    device = next(model.parameters()).device
    with torch.no_grad():
        return torch.softmax(
            model(torch.tensor(x[:, :fmax], dtype=torch.float32, device=device)), dim=1
        ).cpu().numpy()

def _select_hps(amp, labels, cv_idx, folds, cfg, num_classes):
    cfg._candidate_rows = []
    svm_rows = []
    if cfg.include_svm:
        for fmax, C in itertools.product(cfg.fmax_grid, cfg.c_grid):
            accs, f1s = [], []
            for fold_i, (tr, va) in enumerate(folds):
                model = _make_svm(C, cfg.seed + fold_i)
                model.fit(amp[cv_idx[tr], :fmax], labels[cv_idx[tr]])
                pred = model.predict(amp[cv_idx[va], :fmax])
                accs.append(accuracy_score(labels[cv_idx[va]], pred))
                f1s.append(f1_score(labels[cv_idx[va]], pred, average="macro"))
            svm_rows.append({"fmax": fmax, "C": C, "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s)})
    best_svm = max(svm_rows, key=lambda r: (r["CV_Acc_Mean"], r["CV_F1_Mean"])) if svm_rows else None

    nn_rows = []
    for fmax in cfg.fmax_grid:
        accs, f1s, losses = [], [], []
        for fold_i, (tr, va) in enumerate(folds):
            candidate_model, pred = _train_softmax(
                amp[cv_idx[tr]], labels[cv_idx[tr]], amp[cv_idx[va]], labels[cv_idx[va]],
                fmax, cfg, num_classes, cfg.seed + fold_i,
            )
            losses.append(candidate_model.best_validation_loss)
            print(f"[VALIDATION] fold={fold_i} loss={losses[-1]:.8f}", flush=True)
            accs.append(accuracy_score(labels[cv_idx[va]], pred))
            f1s.append(f1_score(labels[cv_idx[va]], pred, average="macro"))
        nn_rows.append({"fmax": fmax, "C": np.nan, "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s), "CV_Loss_Mean": float(np.mean(losses)), "CV_Loss_Folds": losses})
    cfg._candidate_rows.extend(nn_rows)
    if hasattr(cfg, "_audit_dir"):
        pd.DataFrame(cfg._candidate_rows).to_csv(cfg._audit_dir / "candidate_validation_losses.csv", index=False)
    best_nn = min(nn_rows, key=lambda r: r["CV_Loss_Mean"])
    return best_svm, best_nn

def _select_smoothed_hps(amp, labels, cv_idx, folds, cfg, num_classes):
    """Select positive smoothing bandwidths; sigma=0 remains the separate raw FFT baseline."""
    smoothed_by_sigma = {
        sigma: _smooth_fft(amp, sigma) for sigma in cfg.smoothing_sigma_grid
    }
    svm_rows = []
    if cfg.include_svm:
        for sigma, fmax, C in itertools.product(
            cfg.smoothing_sigma_grid, cfg.fmax_grid, cfg.c_grid
        ):
            features = smoothed_by_sigma[sigma]
            accs, f1s = [], []
            for fold_i, (tr, va) in enumerate(folds):
                model = _make_svm(C, cfg.seed + fold_i)
                model.fit(features[cv_idx[tr], :fmax], labels[cv_idx[tr]])
                pred = model.predict(features[cv_idx[va], :fmax])
                accs.append(accuracy_score(labels[cv_idx[va]], pred))
                f1s.append(f1_score(labels[cv_idx[va]], pred, average="macro"))
            svm_rows.append({
                "fmax": fmax, "C": C, "smoothing_sigma_bins": sigma,
                "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s),
            })
    best_svm = max(svm_rows, key=lambda r: (r["CV_Acc_Mean"], r["CV_F1_Mean"])) if svm_rows else None

    nn_rows = []
    for sigma, fmax in itertools.product(cfg.smoothing_sigma_grid, cfg.fmax_grid):
        print(f"[CANDIDATE] Smoothed-FFT N={fmax} sigma={sigma}", flush=True)
        features = smoothed_by_sigma[sigma]
        accs, f1s, losses = [], [], []
        for fold_i, (tr, va) in enumerate(folds):
            candidate_model, pred = _train_softmax(
                features[cv_idx[tr]], labels[cv_idx[tr]],
                features[cv_idx[va]], labels[cv_idx[va]],
                fmax, cfg, num_classes, cfg.seed + fold_i,
            )
            losses.append(candidate_model.best_validation_loss)
            print(f"[VALIDATION] fold={fold_i} loss={losses[-1]:.8f}", flush=True)
            accs.append(accuracy_score(labels[cv_idx[va]], pred))
            f1s.append(f1_score(labels[cv_idx[va]], pred, average="macro"))
        nn_rows.append({
            "fmax": fmax, "C": np.nan, "smoothing_sigma_bins": sigma,
            "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s), "CV_Loss_Mean": float(np.mean(losses)), "CV_Loss_Folds": losses,
        })
    cfg._candidate_rows.extend(nn_rows)
    if hasattr(cfg, "_audit_dir"):
        pd.DataFrame(cfg._candidate_rows).to_csv(cfg._audit_dir / "candidate_validation_losses.csv", index=False)
    best_nn = min(nn_rows, key=lambda r: r["CV_Loss_Mean"])
    return best_svm, best_nn

def _fit_evaluate(amp, tests, labels, cv_idx, test_idx, folds, cfg, adapter, out_dir, train_name, ratio):
    best_raw_svm, best_raw_nn = _select_hps(
        amp, labels, cv_idx, folds, cfg, adapter.num_classes
    )
    best_smooth_svm, best_smooth_nn = _select_smoothed_hps(
        amp, labels, cv_idx, folds, cfg, adapter.num_classes
    )
    selected = {
        "FFT-Softmax": best_raw_nn,
        "Smoothed-FFT-Softmax": best_smooth_nn,
    }
    if cfg.include_svm:
        selected = {
            "FFT-SVM": best_raw_svm,
            "FFT-Softmax": best_raw_nn,
            "Smoothed-FFT-SVM": best_smooth_svm,
            "Smoothed-FFT-Softmax": best_smooth_nn,
        }
    hp_rows = [
        {
            "Data_Ratio": ratio,
            "Train_Condition": train_name,
            "Model": model_name,
            "Smoothing_Sigma_Bins": hp.get("smoothing_sigma_bins", 0.0),
            **hp,
        }
        for model_name, hp in selected.items()
    ]
    fold_rows = []
    ensemble_values = {model_name: {key: [] for key in tests} for model_name in selected}
    model_dir = out_dir / "models" / train_name
    model_dir.mkdir(parents=True, exist_ok=True)
    smooth_train_svm = (
        _smooth_fft(amp, best_smooth_svm["smoothing_sigma_bins"])
        if best_smooth_svm is not None else None
    )
    smooth_train_nn = _smooth_fft(amp, best_smooth_nn["smoothing_sigma_bins"])
    for fold_i, (tr, va) in enumerate(folds):
        tr_idx, va_idx = cv_idx[tr], cv_idx[va]
        if cfg.include_svm:
            raw_svm = _make_svm(best_raw_svm["C"], cfg.seed + fold_i)
            raw_svm.fit(amp[tr_idx, : best_raw_svm["fmax"]], labels[tr_idx])
            smooth_svm = _make_svm(best_smooth_svm["C"], cfg.seed + fold_i)
            smooth_svm.fit(
                smooth_train_svm[tr_idx, : best_smooth_svm["fmax"]], labels[tr_idx]
            )
            with open(model_dir / f"fft_svm_fold{fold_i}_{cfg.run_tag}.pkl", "wb") as handle:
                pickle.dump({"pipeline": raw_svm, "hp": best_raw_svm}, handle)
            with open(model_dir / f"smoothed_fft_svm_fold{fold_i}_{cfg.run_tag}.pkl", "wb") as handle:
                pickle.dump({"pipeline": smooth_svm, "hp": best_smooth_svm}, handle)

        raw_nn, _ = _train_softmax(
            amp[tr_idx], labels[tr_idx], amp[va_idx], labels[va_idx], best_raw_nn["fmax"],
            cfg, adapter.num_classes, cfg.seed + fold_i,
        )
        smooth_nn, _ = _train_softmax(
            smooth_train_nn[tr_idx], labels[tr_idx],
            smooth_train_nn[va_idx], labels[va_idx], best_smooth_nn["fmax"],
            cfg, adapter.num_classes, cfg.seed + fold_i,
        )
        torch.save({"state_dict": raw_nn.state_dict(), "hp": best_raw_nn}, model_dir / f"fft_softmax_fold{fold_i}_{cfg.run_tag}.pt")
        torch.save({"state_dict": smooth_nn.state_dict(), "hp": best_smooth_nn}, model_dir / f"smoothed_fft_softmax_fold{fold_i}_{cfg.run_tag}.pt")

        for key, test_amp in tests.items():
            smooth_test_nn = _smooth_fft(test_amp, best_smooth_nn["smoothing_sigma_bins"])
            raw_probs = _softmax_probs(raw_nn, test_amp, best_raw_nn["fmax"])
            smooth_probs = _softmax_probs(smooth_nn, smooth_test_nn, best_smooth_nn["fmax"])
            predictions = {
                "FFT-Softmax": raw_probs.argmax(1),
                "Smoothed-FFT-Softmax": smooth_probs.argmax(1),
            }
            ensemble_values["FFT-Softmax"][key].append(raw_probs)
            ensemble_values["Smoothed-FFT-Softmax"][key].append(smooth_probs)
            if cfg.include_svm:
                smooth_test_svm = _smooth_fft(test_amp, best_smooth_svm["smoothing_sigma_bins"])
                raw_svm_x = test_amp[:, : best_raw_svm["fmax"]]
                smooth_svm_x = smooth_test_svm[:, : best_smooth_svm["fmax"]]
                predictions["FFT-SVM"] = raw_svm.predict(raw_svm_x)
                predictions["Smoothed-FFT-SVM"] = smooth_svm.predict(smooth_svm_x)
                ensemble_values["FFT-SVM"][key].append(raw_svm.decision_function(raw_svm_x))
                ensemble_values["Smoothed-FFT-SVM"][key].append(smooth_svm.decision_function(smooth_svm_x))
            for model_name, pred in predictions.items():
                hp = selected[model_name]
                acc, pre, rec, f1 = _metrics(labels[test_idx], pred)
                fold_rows.append({
                    "Data_Ratio": ratio, "Train_Condition": train_name, "Test_Condition": _safe_name(key),
                    "Model": model_name, "Fold": fold_i, "Fmax": hp["fmax"], "C": hp.get("C", np.nan),
                    "Smoothing_Sigma_Bins": hp.get("smoothing_sigma_bins", 0.0),
                    "Test_Acc": acc * 100, "Test_Precision_Macro": pre * 100,
                    "Test_Recall_Macro": rec * 100, "Test_F1_Macro": f1 * 100,
                })
    fold_df, summaries = pd.DataFrame(fold_rows), []
    for key in tests:
        for model_name, hp in selected.items():
            mean_values = np.mean(ensemble_values[model_name][key], axis=0)
            if model_name.endswith("SVM"):
                pred = (mean_values >= 0).astype(int) if mean_values.ndim == 1 else mean_values.argmax(1)
            else:
                pred = mean_values.argmax(1)
            subset = fold_df[(fold_df.Model == model_name) & (fold_df.Test_Condition == _safe_name(key))]
            acc, pre, rec, f1 = _metrics(labels[test_idx], pred)
            summaries.append({
                "Dataset": cfg._result_dataset_name, "Evaluation_Mode": cfg.evaluation_mode, "Data_Ratio": ratio,
                "Train_Condition": train_name, "Test_Condition": _safe_name(key), "Model": model_name,
                "Fmax": hp["fmax"], "C": hp.get("C", np.nan), "CV_Acc": hp["CV_Acc_Mean"] * 100,
                "Smoothing_Sigma_Bins": hp.get("smoothing_sigma_bins", 0.0),
                "Fold_Test_Acc_Mean": subset.Test_Acc.mean(), "Fold_Test_Acc_Std": subset.Test_Acc.std(ddof=0),
                "Ensemble_Test_Acc": acc * 100, "Ensemble_Test_Precision_Macro": pre * 100,
                "Ensemble_Test_Recall_Macro": rec * 100, "Ensemble_Test_F1_Macro": f1 * 100,
            })
    return hp_rows, fold_rows, summaries
