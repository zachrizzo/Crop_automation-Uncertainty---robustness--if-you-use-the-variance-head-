from __future__ import annotations

import math
import os
from typing import Tuple

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TrajDataset(Dataset):
    def __init__(self, df: pd.DataFrame, obs_dim: int, act_dim: int, seq_len: int = 64):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.seq_len = seq_len
        o_cols = [c for c in df.columns if c.startswith("o_") and not c.startswith("o_next_")]
        a_cols = [c for c in df.columns if c.startswith("a_")]
        on_cols = [c for c in df.columns if c.startswith("o_next_")]
        self.o = df[o_cols].to_numpy(dtype=np.float32)
        self.a = df[a_cols].to_numpy(dtype=np.float32)
        self.on = df[on_cols].to_numpy(dtype=np.float32)
        self.o_mean, self.o_std = self.o.mean(0), self.o.std(0) + 1e-6
        self.a_mean, self.a_std = self.a.mean(0), self.a.std(0) + 1e-6
        self.on_mean, self.on_std = self.on.mean(0), self.on.std(0) + 1e-6
        self.o = (self.o - self.o_mean) / self.o_std
        self.a = (self.a - self.a_mean) / self.a_std
        self.on = (self.on - self.on_mean) / self.on_std
        N = len(self.o)
        self.starts = np.arange(0, max(N - seq_len - 1, 1), seq_len)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = self.starts[idx]
        e = s + self.seq_len
        o = self.o[s:e]
        a = self.a[s:e]
        on = self.on[s:e]
        x = np.concatenate([o, a], axis=-1)
        y = on
        return torch.from_numpy(x), torch.from_numpy(y)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor):
        T = x.size(1)
        return x + self.pe[:, :T]


class TransformerDynamics(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 3):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=4*d_model, batch_first=True)
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(d_model, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.pos(h)
        h = self.enc(h)
        y = self.out_proj(h)
        return y


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame, seq_len: int, batch_size: int, lr: float, epochs: int, out_dir: str):
    obs_dim = len([c for c in train_df.columns if c.startswith('o_') and not c.startswith('o_next_')])
    act_dim = len([c for c in train_df.columns if c.startswith('a_')])
    on_dim = len([c for c in train_df.columns if c.startswith('o_next_')])

    train_ds = TrajDataset(train_df, obs_dim, act_dim, seq_len)
    val_ds = TrajDataset(val_df, obs_dim, act_dim, seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = TransformerDynamics(input_dim=obs_dim+act_dim, output_dim=on_dim).to(device_mps())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    best_val = float('inf')
    os.makedirs(out_dir, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device_mps())
            yb = yb.to(device_mps())
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_loader.dataset)

        model.eval()
        va = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device_mps())
                yb = yb.to(device_mps())
                pred = model(xb)
                loss = loss_fn(pred, yb)
                va += loss.item() * xb.size(0)
        va /= len(val_loader.dataset)
        print({"epoch": epoch+1, "train_loss": round(tr_loss,6), "val_loss": round(va,6)})
        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), os.path.join(out_dir, "transformer_world_model.pt"))


