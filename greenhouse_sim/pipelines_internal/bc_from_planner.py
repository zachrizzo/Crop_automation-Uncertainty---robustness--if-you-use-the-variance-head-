from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from greenhouse_sim.models.policy_transformer import PolicyTransformer, PolicyConfig


def device_mps():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BCDataset(Dataset):
    def __init__(self, df: pd.DataFrame, obs_dim: int, act_dim: int, d_daily: int, seq_len: int = 48):
        o_cols = [c for c in df.columns if c.startswith("o_") and not c.startswith("o_next_")]
        a_cols = [c for c in df.columns if c.startswith("a_")]
        self.o = df[o_cols].to_numpy(dtype=np.float32)
        self.a = df[a_cols].to_numpy(dtype=np.float32)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.seq_len = seq_len
        self.d_daily = d_daily
        self.starts = np.arange(0, max(len(self.o) - seq_len - 1, 1), seq_len)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = self.starts[idx]
        e = s + self.seq_len
        hourly = self.o[s:e]
        daily = np.zeros((7, self.d_daily), dtype=np.float32)
        target = self.a[e-1]
        return torch.from_numpy(hourly), torch.from_numpy(daily), torch.from_numpy(target)


def train_bc(data_path: str, out_path: str, epochs: int = 5, batch: int = 32):
    df = pd.read_parquet(data_path)
    obs_dim = len([c for c in df.columns if c.startswith("o_") and not c.startswith("o_next_")])
    act_dim = len([c for c in df.columns if c.startswith("a_")])
    cfg = PolicyConfig(d_state=obs_dim, d_action=act_dim, d_model=192, n_heads=4, n_layers=2)
    ds = BCDataset(df, obs_dim, act_dim, d_daily=cfg.d_daily, seq_len=48)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)
    model = PolicyTransformer(cfg).to(device_mps())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for ep in range(epochs):
        model.train()
        loss_sum = 0.0
        for hourly, daily, target in dl:
            hourly = hourly.to(device_mps()).float()
            daily = daily.to(device_mps()).float()
            target = target.to(device_mps()).float()
            mu, v = model(hourly, daily)
            pred = mu
            loss = loss_fn(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * hourly.size(0)
        print({"epoch": ep+1, "loss": loss_sum/len(ds)})
        torch.save(model.state_dict(), out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/planner_dataset.parquet")
    p.add_argument("--out", type=str, default="artifacts/policy_bc.pt")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    train_bc(a.data, a.out, a.epochs, a.batch)



