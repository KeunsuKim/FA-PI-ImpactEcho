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

from PIL import Image
from ssqueezepy import cwt
from .core import seed_everything
@dataclass
class CWTSoftmaxConfig:
    dataset: str
    label_scheme: str = "original"
    run_tag: str = "20260910_cwt_magnitude_v1"
    baseline_run_tag: str = "20260902_cwt_softmax_v1"
    source_run_tag: str = "20260820_condition_matched_v1"
    seed: int = 42
    test_size: float = 0.30
    n_folds: int = 5
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    image_size: int = 224

def magnitude_image(signal):
    # Same CWT as the RGB generator; retain scalar magnitude as float32.
    coefficients, _ = cwt(np.asarray(signal, dtype=np.float64), "gmw")
    magnitude = np.abs(coefficients)
    normalized = magnitude / (float(magnitude.max()) + 1e-12)
    resized = np.asarray(Image.fromarray(normalized.astype(np.float32)).resize(
        (224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
    # Bicubic interpolation can overshoot. Preserve its output without clipping.
    if not np.isfinite(resized).all():
        raise ValueError("Non-finite magnitude image")
    return resized

def _metrics(y, pred):
    return (
        accuracy_score(y, pred) * 100,
        precision_score(y, pred, average="macro", zero_division=0) * 100,
        recall_score(y, pred, average="macro", zero_division=0) * 100,
        f1_score(y, pred, average="macro", zero_division=0) * 100,
    )

def _train(train_x, train_y, val_x, val_y, cfg, num_classes, seed, device):
    seed_everything(seed)
    dim = train_x.shape[1]
    model = nn.Sequential(nn.BatchNorm1d(dim), nn.Linear(dim, num_classes)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y.astype(np.int64))),
        batch_size=cfg.batch_size, shuffle=True,
        drop_last=len(train_y) % cfg.batch_size == 1,
    )
    vx = torch.from_numpy(val_x).to(device)
    vy = torch.from_numpy(val_y.astype(np.int64)).to(device)
    best_loss, best_state, best_epoch = float("inf"), None, None
    history = []
    for epoch in range(cfg.epochs):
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
        history.append({"Epoch": epoch + 1, "Validation_Loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history), best_loss, best_epoch

def _probabilities(model, features, device, batch_size=64):
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            x = torch.from_numpy(features[start:start + batch_size]).to(device)
            outputs.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(outputs)
