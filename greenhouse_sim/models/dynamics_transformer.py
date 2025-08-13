from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DynamicsConfig:
    d_state: int
    d_action: int
    d_extra: int = 0
    d_crop_emb: int = 8
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 3
    ffn_mult: int = 4
    dropout: float = 0.1
    variance_head: bool = False


class GEGLU(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForwardGEGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.geglu = GEGLU(d_model, d_ff)
        self.out = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.out(self.geglu(x)))


def causal_mask(T: int, device: torch.device) -> torch.Tensor:
    mask = torch.full((T, T), float('-inf'), device=device)
    mask = torch.triu(mask, diagonal=1)
    return mask


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForwardGEGLU(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.ln1(x)
        # attn_mask shape: [T, T]
        a, _ = self.attn(h, h, h, attn_mask=attn_mask)
        x = x + self.drop(a)
        h = self.ln2(x)
        x = x + self.ff(h)
        return x


class DynamicsTransformer(nn.Module):
    def __init__(self, cfg: DynamicsConfig):
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.d_state + cfg.d_action + cfg.d_extra
        self.inp = nn.Linear(in_dim, cfg.d_model)
        self.crop_emb = nn.Embedding(16, cfg.d_crop_emb)  # up to 16 crops; extend as needed
        self.crop_proj = nn.Linear(cfg.d_crop_emb, cfg.d_model)
        d_ff = cfg.ffn_mult * cfg.d_model
        self.blocks = nn.ModuleList([
            EncoderBlock(cfg.d_model, cfg.n_heads, d_ff, cfg.dropout) for _ in range(cfg.n_layers)
        ])
        self.ln = nn.LayerNorm(cfg.d_model)
        # Heads
        self.head_state = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, cfg.d_state)
        )
        self.head_reward = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.d_model, 1)
        )
        self.head_logvar = nn.Linear(cfg.d_model, cfg.d_state) if cfg.variance_head else None

    def forward(self, s: torch.Tensor, a: torch.Tensor, e: Optional[torch.Tensor], crop_id: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # s,a,e shapes: [B, T, D]
        x = [s, a]
        if e is not None:
            x.append(e)
        x = torch.cat(x, dim=-1)
        x = self.inp(x)
        if crop_id is None:
            crop_id = torch.zeros(s.size(0), dtype=torch.long, device=s.device)
        crop_token = self.crop_proj(self.crop_emb(crop_id)).unsqueeze(1)  # [B,1,D]
        x = x + crop_token
        mask = causal_mask(x.size(1), x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        x = self.ln(x)
        ds = self.head_state(x)
        r = self.head_reward(x)
        logvar = self.head_logvar(x) if self.head_logvar is not None else None
        return ds, r, logvar


def huber(x: torch.Tensor, y: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    err = x - y
    abs_err = err.abs()
    quad = torch.clamp(abs_err, max=delta)
    lin = abs_err - quad
    return 0.5 * quad.pow(2) + delta * lin


def nll_gaussian(x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * (logvar + (x - mu) ** 2 / logvar.exp())


