from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class PolicyConfig:
    d_state: int
    d_action: int
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 2
    ffn_mult: int = 4
    dropout: float = 0.1
    d_daily: int = 192  # daily summary token dim


class FeedForwardGEGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.proj = nn.Linear(d_model, d_ff * 2)
        self.out = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return self.drop(self.out(x * F.gelu(gate)))


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForwardGEGLU(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h)
        x = x + self.drop(a)
        x = x + self.ff(self.ln2(x))
        return x


class PolicyTransformer(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.hour_in = nn.Linear(cfg.d_state, cfg.d_model)
        self.daily_in = nn.Linear(cfg.d_daily, cfg.d_model)
        d_ff = cfg.ffn_mult * cfg.d_model
        self.blocks = nn.ModuleList([EncoderBlock(cfg.d_model, cfg.n_heads, d_ff, cfg.dropout) for _ in range(cfg.n_layers)])
        self.ln = nn.LayerNorm(cfg.d_model)
        self.actor = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, cfg.d_action))
        self.critic = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, 1))

    def forward(self, hourly_tokens: torch.Tensor, daily_tokens: Optional[torch.Tensor] = None):
        # hourly: [B, Th, Ds]; daily: [B, Td, Dd]
        h = self.hour_in(hourly_tokens)
        if daily_tokens is not None:
            d = self.daily_in(daily_tokens)
            x = torch.cat([d, h], dim=1)
        else:
            x = h
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x)
        # Use last hourly token as control context
        ctx = x[:, -1, :]
        mu = self.actor(ctx)
        v = self.critic(ctx)
        return mu, v


