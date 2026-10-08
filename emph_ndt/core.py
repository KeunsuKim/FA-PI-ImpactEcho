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

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def extract_pi(base_amp, bw, direction, endpoint, res, y_max, x_min, x_max, weight_type='linear'):
    if isinstance(base_amp, np.ndarray):
        base_amp = torch.tensor(base_amp, dtype=torch.float32, device=direction.device)
    B, N      = base_amp.shape
    dir_norm  = torch.sqrt((direction ** 2).sum() + 1e-8)
    scale     = (dir_norm / N ** 0.5) / (direction + 1e-8)
    births    = -endpoint * scale
    pers      = base_amp * scale.unsqueeze(0)
    if weight_type == 'none':
        w = torch.ones_like(pers)
    elif weight_type == 'linear':
        w = pers
    elif weight_type == 'quadratic':
        w = pers ** 2
    else:
        w = torch.ones_like(pers)

    if isinstance(res, (tuple, list)):
        res_x, res_y = res[0], res[1]
    else:
        res_x, res_y = res, res

    xg = torch.linspace(x_min, x_max, res_x, device=base_amp.device)
    if bw < 1e-7:
        if res_x == 1:
            Gx = torch.ones(1, N, device=base_amp.device)
        else:
            bin_width = (x_max - x_min) / (res_x - 1)
            indices = torch.clamp(torch.round((births - x_min) / bin_width).long(), 0, res_x - 1)
            Gx = torch.zeros(res_x, N, device=base_amp.device)
            Gx[indices, torch.arange(N, device=base_amp.device)] = 1.0
    else:
        Gx = torch.exp(-((xg.unsqueeze(1) - births.unsqueeze(0)) ** 2) / (2 * bw ** 2))
    
    if res_y == 1:
        Gy = torch.ones(B, 1, N, device=base_amp.device)
    else:
        yg = torch.linspace(0.0,   y_max,  res_y, device=base_amp.device)
        if bw < 1e-7:
            bin_width_y = y_max / (res_y - 1) if res_y > 1 else 1.0
            indices_y = torch.clamp(torch.round(pers / bin_width_y).long(), 0, res_y - 1)
            Gy = torch.zeros(B, res_y, N, device=base_amp.device)
            batch_idx = torch.arange(B, device=base_amp.device).view(B, 1).expand(B, N)
            feat_idx = torch.arange(N, device=base_amp.device).view(1, N).expand(B, N)
            Gy[batch_idx, indices_y, feat_idx] = 1.0
        else:
            Gy = torch.exp(-((yg.view(1,-1,1) - pers.unsqueeze(1)) ** 2) / (2 * bw ** 2))
    
    H = Gx.unsqueeze(0) * w.unsqueeze(1)
    pi = torch.bmm(H, Gy.transpose(1, 2))
    pi = torch.where(pi < 1e-5, torch.zeros_like(pi), pi)
    pi = torch.where(torch.isfinite(pi), pi, torch.zeros_like(pi))
    return pi.view(B, -1)

class LearnableFAPIModel(nn.Module):
    def __init__(self, fmax, res, init_bw, weight_type, num_classes, device):
        super().__init__()
        self.log_bw = nn.Parameter(torch.log(torch.tensor(init_bw, dtype=torch.float32, device=device)))
        self.fmax = fmax
        self.res = res
        self.weight_type = weight_type
        
        res_y = res[1] if isinstance(res, (tuple, list)) else res
        self.pi_dim = fmax * res_y
        
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.pi_dim),
            nn.Linear(self.pi_dim, num_classes)
        )
        
    def forward(self, base_amp_subset, direction, endpoint, y_max, x_min, x_max):
        safe_bw = torch.exp(self.log_bw) + 1e-5
        pi = extract_pi(
            base_amp_subset[:, :self.fmax], 
            safe_bw, 
            direction, 
            endpoint, 
            self.res, 
            y_max, 
            x_min, 
            x_max, 
            self.weight_type
        )
        return self.classifier(pi)
