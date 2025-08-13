from __future__ import annotations

import argparse
import pandas as pd
from greenhouse_sim.models.world_model_train import train_model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/world_model_dataset.parquet")
    p.add_argument("--out", type=str, default="artifacts")
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    df = pd.read_parquet(a.data)
    val_frac = 0.1
    val_n = int(len(df) * val_frac)
    val_df = df.iloc[:val_n].copy()
    train_df = df.iloc[val_n:].copy()
    train_model(train_df, val_df, a.seq_len, a.batch, a.lr, a.epochs, a.out)


