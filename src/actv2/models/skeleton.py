"""Step 4b: SkelFormer - a small factorised space-time transformer over the K main persons of a window.

    tokens   one per (person, frame): the 17 keypoints (x, y, conf, vx, vy) -> per-joint MLP -> flatten -> d
    blocks   temporal attention (each person over time) -> social attention (persons in the same frame) -> MLP
    head     masked mean over time per person, then mean + max over persons -> normal / violence / fall

Persons are unordered (no person embedding), so the output does not depend on track order. Absent persons
and frames are masked; an empty window gives finite logits (the classifier bias -> learns "normal").
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from actv2.data.windows import FEAT, N_KPT

NEG = -1e4   # additive mask (not -inf: fully masked rows must not give NaN)


class Attention(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.drop = heads, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:   # x [N, L, d], keep [N, L]
        N, L, d = x.shape
        q, k, v = self.qkv(x).view(N, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        bias = (~keep)[:, None, None, :].to(x.dtype) * NEG
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(N, L, d))


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.time = Attention(d, heads, dropout)
        self.social = Attention(d, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:   # h [B, K, T, d], mask [B, K, T]
        B, K, T, d = h.shape
        h = h + self.drop(self.time(self.n1(h).reshape(B * K, T, d), mask.reshape(B * K, T)).view(B, K, T, d))
        s = self.n2(h).transpose(1, 2).reshape(B * T, K, d)
        h = h + self.drop(self.social(s, mask.transpose(1, 2).reshape(B * T, K)).view(B, T, K, d).transpose(1, 2))
        h = h + self.drop(self.mlp(self.n3(h)))
        return h * mask[..., None]


class SkelFormer(nn.Module):
    def __init__(self, n_classes: int = 3, max_frames: int = 64, d: int = 128, depth: int = 4, heads: int = 4,
                 joint_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.joint = nn.Sequential(nn.Linear(FEAT, joint_dim), nn.GELU())
        self.embed = nn.Sequential(nn.Linear(N_KPT * joint_dim, d), nn.LayerNorm(d))
        self.time_pos = nn.Parameter(torch.zeros(max_frames, d))
        nn.init.trunc_normal_(self.time_pos, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, K, T, 17, 5], mask [B, K, T] -> logits [B, n_classes]."""
        B, K, T = mask.shape
        mask = mask.bool()
        h = self.embed(self.joint(x).flatten(-2)) + self.time_pos[:T]
        h = h * mask[..., None]
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.norm(h) * mask[..., None]
        n_t = mask.sum(2, keepdim=True).clamp(min=1)                  # [B, K, 1]
        person = h.sum(2) / n_t                                       # [B, K, d]
        present = mask.any(2)                                         # [B, K]
        n_p = present.sum(1, keepdim=True).clamp(min=1)
        mean = (person * present[..., None]).sum(1) / n_p
        mx = person.masked_fill(~present[..., None], NEG).amax(1)
        mx = torch.where(present.any(1, keepdim=True), mx, torch.zeros_like(mx))
        return self.head(torch.cat([mean, mx], -1))


def build_model(mc: dict, n_classes: int, max_frames: int) -> SkelFormer:
    return SkelFormer(n_classes, max_frames, d=int(mc["d"]), depth=int(mc["depth"]), heads=int(mc["heads"]),
                      joint_dim=int(mc["joint_dim"]), dropout=float(mc["dropout"]))
