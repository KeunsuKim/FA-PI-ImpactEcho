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

from .core import seed_everything, extract_pi, LearnableFAPIModel
@dataclass
class ExperimentConfig:
    dataset: str = "Dorafshan"
    label_scheme: str = "original"  # original | meiyan_void_binary
    evaluation_mode: str = "CLEAN_TO_NOISY"  # CLEAN_TO_NOISY | CONDITION_MATCHED
    run_tag: str = "20260819_v1"
    seed: int = 42
    test_size: float = 0.30
    n_folds: int = 5
    epochs: int = 100
    batch_size: int = 32
    lr_classifier: float = 0.001
    weight_decay: float = 0.01
    use_pca_emph: bool = True
    include_svm: bool = False
    target_snr_dbs: list[int] = field(default_factory=lambda: [0, 5, 10, 20])
    noise_modes: list[str] = field(
        default_factory=lambda: ["Clean", "Gaussian", "Harmonic", "Harmonic_Gaussian"]
    )
    data_ratios: list[float] | None = None
    c_grid: list[float] = field(default_factory=lambda: [0.1, 0.5, 1.0])
    fmax_grid: list[int] = field(default_factory=lambda: [400])
    bandwidth_grid: list[float] = field(default_factory=lambda: [0.005, 0.01, 0.05, 0.1, 0.5, 1.0])
    resolution: int = 100
    weight_type: str = "linear"

def _metrics(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall_score(y_true, y_pred, average="macro", zero_division=0),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    )

def _make_svm(C, seed, use_pca):
    steps = [SimpleImputer(strategy="constant", fill_value=0.0), StandardScaler()]
    if use_pca:
        steps.append(PCA(n_components=0.95, random_state=seed))
    steps.append(LinearSVC(C=C, dual="auto", random_state=seed))
    return make_pipeline(*steps)

def _amplitude_spectrum(signals, max_fmax):
    fft_mag = np.abs(np.fft.fft(signals, axis=1))
    if max_fmax > fft_mag.shape[1] - 1:
        raise ValueError(f"fmax={max_fmax} exceeds available FFT bins")
    return (2 * np.sqrt(3) * fft_mag[:, 1 : max_fmax + 1] / signals.shape[1]).astype(
        np.float32
    )

def _fit_pi_range(train_amp, fmax):
    return {
        "y_max": max(float(train_amp[:, :fmax].max()), 1e-8),
        "x_min": 1.0,
        "x_max": float(fmax),
    }

def _pi_geometry(fmax, res, device):
    direction = torch.ones(fmax, dtype=torch.float32, device=device)
    endpoint = -torch.arange(1, fmax + 1, dtype=torch.float32, device=device)
    return direction, endpoint, (fmax, res)

def _make_pi(amp, hp, pi_range, device):
    fmax = int(hp["fmax"])
    d, e, res = _pi_geometry(fmax, int(hp["res"]), device)
    with torch.no_grad():
        return extract_pi(
            amp[:, :fmax], hp["bw"], d, e, res,
            pi_range["y_max"], pi_range["x_min"], pi_range["x_max"], hp["weight"],
        ).cpu().numpy()

def _train_softmax(train_amp, train_y, val_amp, val_y, hp, pi_range, cfg, device, seed):
    seed_everything(seed)
    fmax, res = int(hp["fmax"]), int(hp["res"])
    d, e, resolution = _pi_geometry(fmax, res, device)
    model = LearnableFAPIModel(
        fmax, resolution, hp["bw"], hp["weight"], int(np.max(train_y)) + 1, device
    ).to(device)
    # num_classes must cover classes absent from an unusual fold as well.
    model.classifier[-1] = nn.Linear(model.pi_dim, cfg._num_classes).to(device)
    model.log_bw.requires_grad = False
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr_classifier,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(train_amp[:, :fmax], dtype=torch.float32),
            torch.tensor(train_y, dtype=torch.long),
        ),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=len(train_y) % cfg.batch_size == 1,
    )
    val_x = torch.tensor(val_amp[:, :fmax], dtype=torch.float32, device=device)
    val_y_t = torch.tensor(val_y, dtype=torch.long, device=device)
    best_loss, best_state = float("inf"), None
    for _ in range(cfg.epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(
                model(bx, d, e, pi_range["y_max"], pi_range["x_min"], pi_range["x_max"]), by
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(
                model(val_x, d, e, pi_range["y_max"], pi_range["x_min"], pi_range["x_max"]),
                val_y_t,
            ).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(
            val_x, d, e, pi_range["y_max"], pi_range["x_min"], pi_range["x_max"]
        ).argmax(1).cpu().numpy()
    model.best_validation_loss = float(best_loss)
    return model, pred

def _softmax_probs(model, amp, hp, pi_range, device):
    fmax = int(hp["fmax"])
    d, e, _ = _pi_geometry(fmax, int(hp["res"]), device)
    x = torch.tensor(amp[:, :fmax], dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        return torch.softmax(
            model(x, d, e, pi_range["y_max"], pi_range["x_min"], pi_range["x_max"]), dim=1
        ).cpu().numpy()

def _select_hyperparameters(train_amp, labels, cv_idx, folds, cfg, device):
    svm_rows = []
    if cfg.include_svm:
        for fmax, bw, C in itertools.product(cfg.fmax_grid, cfg.bandwidth_grid, cfg.c_grid):
            hp = {"fmax": fmax, "res": cfg.resolution, "bw": bw, "weight": cfg.weight_type, "C": C}
            accs, f1s = [], []
            for fold_i, (tr, va) in enumerate(folds):
                tr_idx, va_idx = cv_idx[tr], cv_idx[va]
                pi_range = _fit_pi_range(train_amp[tr_idx], fmax)
                tr_pi = _make_pi(train_amp[tr_idx], hp, pi_range, device)
                va_pi = _make_pi(train_amp[va_idx], hp, pi_range, device)
                model = _make_svm(C, cfg.seed + fold_i, cfg.use_pca_emph)
                model.fit(tr_pi, labels[tr_idx])
                pred = model.predict(va_pi)
                accs.append(accuracy_score(labels[va_idx], pred))
                f1s.append(f1_score(labels[va_idx], pred, average="macro"))
            svm_rows.append({**hp, "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s)})
    best_svm = max(svm_rows, key=lambda r: (r["CV_Acc_Mean"], r["CV_F1_Mean"])) if svm_rows else None

    softmax_rows = []
    for fmax, bw in itertools.product(cfg.fmax_grid, cfg.bandwidth_grid):
        print(f"[CANDIDATE] FA-PI N={fmax} bw={bw}", flush=True)
        hp = {"fmax": fmax, "res": cfg.resolution, "bw": bw, "weight": cfg.weight_type}
        accs, f1s, losses = [], [], []
        for fold_i, (tr, va) in enumerate(folds):
            tr_idx, va_idx = cv_idx[tr], cv_idx[va]
            pi_range = _fit_pi_range(train_amp[tr_idx], fmax)
            candidate_model, pred = _train_softmax(
                train_amp[tr_idx], labels[tr_idx], train_amp[va_idx], labels[va_idx],
                hp, pi_range, cfg, device, cfg.seed + fold_i,
            )
            losses.append(candidate_model.best_validation_loss)
            print(f"[VALIDATION] fold={fold_i} loss={losses[-1]:.8f}", flush=True)
            accs.append(accuracy_score(labels[va_idx], pred))
            f1s.append(f1_score(labels[va_idx], pred, average="macro"))
        softmax_rows.append({**hp, "C": np.nan, "CV_Acc_Mean": np.mean(accs), "CV_F1_Mean": np.mean(f1s), "CV_Loss_Mean": float(np.mean(losses)), "CV_Loss_Folds": losses})
    cfg._candidate_rows = softmax_rows
    if hasattr(cfg, "_audit_dir"):
        pd.DataFrame(softmax_rows).to_csv(cfg._audit_dir / "candidate_validation_losses.csv", index=False)
    best_softmax = min(softmax_rows, key=lambda r: r["CV_Loss_Mean"])
    return best_svm, best_softmax

def _safe_name(condition):
    mode, snr = condition
    return "Clean" if mode == "Clean" else f"{mode}_{snr}dB"

def _fit_and_evaluate(train_amp, test_amps, labels, cv_idx, test_idx, folds, cfg, device, out_dir, train_name, data_ratio):
    best_svm, best_softmax = _select_hyperparameters(train_amp, labels, cv_idx, folds, cfg, device)
    hp_rows = [{"Data_Ratio": data_ratio, "Train_Condition": train_name, "Model": "FA-PI-Softmax", **best_softmax}]
    if best_svm is not None:
        hp_rows.insert(0, {"Data_Ratio": data_ratio, "Train_Condition": train_name, "Model": "FA-PI-SVM", **best_svm})
    fold_rows = []
    svm_scores = {key: [] for key in test_amps}
    nn_probs = {key: [] for key in test_amps}
    model_dir = out_dir / "models" / train_name
    model_dir.mkdir(parents=True, exist_ok=True)

    for fold_i, (tr, va) in enumerate(folds):
        tr_idx, va_idx = cv_idx[tr], cv_idx[va]
        if best_svm is not None:
            svm_range = _fit_pi_range(train_amp[tr_idx], best_svm["fmax"])
            svm_model = _make_svm(best_svm["C"], cfg.seed + fold_i, cfg.use_pca_emph)
            svm_model.fit(_make_pi(train_amp[tr_idx], best_svm, svm_range, device), labels[tr_idx])
            with open(model_dir / f"fapi_svm_fold{fold_i}_{cfg.run_tag}.pkl", "wb") as handle:
                pickle.dump({"pipeline": svm_model, "hp": best_svm, "pi_range": svm_range}, handle)

        softmax_range = _fit_pi_range(train_amp[tr_idx], best_softmax["fmax"])
        nn_model, _ = _train_softmax(
            train_amp[tr_idx], labels[tr_idx], train_amp[va_idx], labels[va_idx],
            best_softmax, softmax_range, cfg, device, cfg.seed + fold_i,
        )
        torch.save(
            {"state_dict": nn_model.state_dict(), "hp": best_softmax, "pi_range": softmax_range},
            model_dir / f"fapi_softmax_fold{fold_i}_{cfg.run_tag}.pt",
        )

        for key, test_amp in test_amps.items():
            nn_prob = _softmax_probs(nn_model, test_amp, best_softmax, softmax_range, device)
            nn_probs[key].append(nn_prob)
            predictions = [("FA-PI-Softmax", nn_prob.argmax(1), best_softmax)]
            if best_svm is not None:
                svm_pi = _make_pi(test_amp, best_svm, svm_range, device)
                svm_pred = svm_model.predict(svm_pi)
                svm_scores[key].append(svm_model.decision_function(svm_pi))
                predictions.insert(0, ("FA-PI-SVM", svm_pred, best_svm))
            for model_name, pred, hp in predictions:
                acc, pre, rec, f1 = _metrics(labels[test_idx], pred)
                fold_rows.append({
                    "Data_Ratio": data_ratio, "Train_Condition": train_name,
                    "Test_Condition": _safe_name(key),
                    "Model": model_name, "Fold": fold_i, "Fmax": hp["fmax"],
                    "Bandwidth": hp["bw"], "C": hp.get("C", np.nan),
                    "Test_Acc": acc * 100, "Test_Precision_Macro": pre * 100,
                    "Test_Recall_Macro": rec * 100, "Test_F1_Macro": f1 * 100,
                })

    summaries = []
    fold_df = pd.DataFrame(fold_rows)
    for key in test_amps:
        nn_ens = np.mean(nn_probs[key], axis=0).argmax(1)
        predictions = [("FA-PI-Softmax", nn_ens, best_softmax)]
        if best_svm is not None:
            mean_scores = np.mean(svm_scores[key], axis=0)
            svm_ens = (mean_scores >= 0).astype(int) if mean_scores.ndim == 1 else mean_scores.argmax(1)
            predictions.insert(0, ("FA-PI-SVM", svm_ens, best_svm))
        for model_name, pred, hp in predictions:
            subset = fold_df[(fold_df.Model == model_name) & (fold_df.Test_Condition == _safe_name(key))]
            acc, pre, rec, f1 = _metrics(labels[test_idx], pred)
            summaries.append({
                "Dataset": cfg._result_dataset_name, "Evaluation_Mode": cfg.evaluation_mode,
                "Data_Ratio": data_ratio,
                "Train_Condition": train_name, "Test_Condition": _safe_name(key),
                "Model": model_name, "Fmax": hp["fmax"], "Bandwidth": hp["bw"],
                "C": hp.get("C", np.nan), "Clean_or_Matched_CV_Acc": hp["CV_Acc_Mean"] * 100,
                "Fold_Test_Acc_Mean": subset.Test_Acc.mean(),
                "Fold_Test_Acc_Std": subset.Test_Acc.std(ddof=0),
                "Ensemble_Test_Acc": acc * 100, "Ensemble_Test_Precision_Macro": pre * 100,
                "Ensemble_Test_Recall_Macro": rec * 100, "Ensemble_Test_F1_Macro": f1 * 100,
            })
    return hp_rows, fold_rows, summaries
