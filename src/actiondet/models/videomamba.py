"""VideoMamba-style branches (RGB and pose) sharing one Mamba block stack implementation.

Mirrors OpenGVLab/VideoMamba (`video_sm/models/videomamba.py`):
    pre-norm residual blocks: residual = residual + drop_path(h); h = mixer(RMSNorm(residual))
    final: norm_f(residual + drop_path(h)), CLS token = position 0
GCTF hook: before block l > 0 the CLS token of the block input `h` can be replaced by a fused token
(exactly where FuseMamba-VD fuses, see models/fusion.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from actiondet.models.ssm import BiMamba


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class Block(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0, d_state: int = 16):
        super().__init__()
        self.mixer = BiMamba(dim, d_state=d_state)
        self.norm = RMSNorm(dim)
        self.drop_path = DropPath(drop_path)

    def forward(self, h, residual):
        residual = h if residual is None else residual + self.drop_path(h)
        h = self.mixer(self.norm(residual.to(self.norm.weight.dtype)))
        return h, residual.float()


class MambaStack(nn.Module):
    """depth x Block + norm_f. `fuse_fn(idx, cls) -> cls` is called before every block idx > 0."""

    def __init__(self, dim: int, depth: int, drop_path_rate: float, use_checkpoint: bool):
        super().__init__()
        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.layers = nn.ModuleList([Block(dim, dpr[i]) for i in range(depth)])
        self.norm_f = RMSNorm(dim)
        self.drop_path = DropPath(drop_path_rate)
        self.use_checkpoint = use_checkpoint

    def forward(self, h: torch.Tensor, fuse_fn=None, collect_cls: bool = False):
        residual = None
        cls_per_layer = []
        for idx, layer in enumerate(self.layers):
            if idx > 0 and fuse_fn is not None:
                h = torch.cat([fuse_fn(idx, h[:, :1]), h[:, 1:]], dim=1)
            if self.use_checkpoint and self.training:
                if residual is None:
                    h, residual = checkpoint(lambda a: layer(a, None), h, use_reentrant=False)
                else:
                    h, residual = checkpoint(layer, h, residual, use_reentrant=False)
            else:
                h, residual = layer(h, residual)
            if collect_cls:
                cls_per_layer.append(h[:, 0])
        out = self.norm_f((residual + self.drop_path(h)).to(self.norm_f.weight.dtype))
        cls = out[:, 0]
        if collect_cls:
            cls_per_layer[-1] = cls
            return cls, cls_per_layer
        return cls, None


class PatchEmbed(nn.Module):
    def __init__(self, patch: int = 16, tubelet: int = 1, in_chans: int = 3, dim: int = 192):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, dim, kernel_size=(tubelet, patch, patch), stride=(tubelet, patch, patch))

    def forward(self, x):  # (B, 3, T, H, W) -> (B, dim, T', H', W')
        return self.proj(x)


class RGBBranch(nn.Module):
    """VideoMamba over RGB patches. scan='spatial' (frame by frame, VideoMamba default) or 'temporal'
    (each patch location through time, FuseMamba-VD's 2nd branch)."""

    def __init__(self, img_size=160, num_frames=16, patch=16, tubelet=1, dim=192, depth=24, drop_path=0.1,
                 scan="spatial", use_checkpoint=True):
        super().__init__()
        assert scan in ("spatial", "temporal")
        self.scan, self.dim = scan, dim
        self.patch_embed = PatchEmbed(patch, tubelet, 3, dim)
        n_patches = (img_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(1, num_frames // tubelet, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.stack = MambaStack(dim, depth, drop_path, use_checkpoint)

    def tokens(self, x):
        x = self.patch_embed(x)
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B * T, H * W, C)
        x = torch.cat([self.cls_token.expand(B * T, -1, -1), x], 1) + self.pos_embed
        cls = x[:B, :1]
        x = x[:, 1:].reshape(B, T, H * W, C).transpose(1, 2) + self.temporal_pos_embedding[:, None]  # (B, N, T, C)
        x = x.transpose(1, 2).reshape(B, T * H * W, C) if self.scan == "spatial" else x.reshape(B, H * W * T, C)
        return torch.cat([cls, x], 1)

    def forward(self, x, fuse_fn=None, collect_cls=False):
        return self.stack(self.tokens(x), fuse_fn, collect_cls)


class PoseBranch(nn.Module):
    """Mamba over skeleton tokens. One token per (person, frame) = embedding of its 17 joints
    (x, y, conf, dx, dy). Temporal-first order: person 1 frames 1..T, person 2 frames 1..T, ...
    Absent persons get a learned 'absent' token so the sequence length stays fixed."""

    def __init__(self, num_frames=16, max_persons=4, n_joints=17, dim=128, depth=24, drop_path=0.1,
                 use_checkpoint=True):
        super().__init__()
        self.dim = dim
        in_dim = n_joints * 5
        self.embed = nn.Sequential(nn.Linear(in_dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.absent = nn.Parameter(torch.zeros(dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.time_embed = nn.Parameter(torch.zeros(1, num_frames, 1, dim))
        self.person_embed = nn.Parameter(torch.zeros(1, 1, max_persons, dim))
        for p in (self.absent, self.cls_token, self.time_embed, self.person_embed):
            nn.init.trunc_normal_(p, std=0.02)
        self.stack = MambaStack(dim, depth, drop_path, use_checkpoint)

    def tokens(self, pose, mask):
        """pose (B, T, K, J, 3), mask (B, T, K) -> (B, 1 + K*T, dim)"""
        B, T, K, J, _ = pose.shape
        xy, conf = pose[..., :2], pose[..., 2:3]
        vis = (conf > 0).float()
        vel = torch.zeros_like(xy)
        vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * vis[:, 1:] * vis[:, :-1]
        feat = torch.cat([xy, conf, vel], -1).reshape(B, T, K, J * 5)
        tok = self.embed(feat)
        tok = torch.where(mask[..., None], tok, self.absent.to(tok.dtype))
        tok = tok + self.time_embed[:, :T] + self.person_embed[:, :, :K]
        tok = tok.permute(0, 2, 1, 3).reshape(B, K * T, self.dim)  # temporal-first: (person, time)
        return torch.cat([self.cls_token.expand(B, -1, -1), tok], 1)

    def forward(self, pose, mask, fuse_fn=None, collect_cls=False):
        return self.stack(self.tokens(pose, mask), fuse_fn, collect_cls)


# ----------------------------------------------------------------------------------------- pretrained loading

def load_videomamba_pretrained(branch: RGBBranch, path: str) -> dict:
    """Load an OpenGVLab VideoMamba checkpoint (e.g. videomamba_t16_k400_f16_res224.pth) into an RGBBranch.
    Interpolates spatial/temporal position embeddings and inflates the patch embedding if needed."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "module", "state_dict"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    out = {}
    for k, v in sd.items():
        if k.startswith("head."):
            continue
        if k.startswith("layers.") or k.startswith("norm_f."):
            k = "stack." + k
        out[k] = v
    own = branch.state_dict()

    pe = out.get("pos_embed")
    if pe is not None and pe.shape != own["pos_embed"].shape:
        cls_pe, grid = pe[:, :1], pe[:, 1:]
        s_old, s_new = int(math.sqrt(grid.shape[1])), int(math.sqrt(own["pos_embed"].shape[1] - 1))
        grid = grid.reshape(1, s_old, s_old, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid.float(), size=(s_new, s_new), mode="bicubic", align_corners=False)
        out["pos_embed"] = torch.cat([cls_pe, grid.permute(0, 2, 3, 1).reshape(1, s_new * s_new, -1)], 1)
    tpe = out.get("temporal_pos_embedding")
    if tpe is not None and tpe.shape != own["temporal_pos_embedding"].shape:
        t_new = own["temporal_pos_embedding"].shape[1]
        out["temporal_pos_embedding"] = F.interpolate(tpe.transpose(1, 2).float(), size=t_new, mode="linear",
                                                      align_corners=False).transpose(1, 2)
    w = out.get("patch_embed.proj.weight")
    if w is not None and w.shape != own["patch_embed.proj.weight"].shape:
        t_new = own["patch_embed.proj.weight"].shape[2]
        # inflate: same response to a static clip (sum over time preserved)
        out["patch_embed.proj.weight"] = w.sum(2, keepdim=True).repeat(1, 1, t_new, 1, 1) / t_new
    mismatch = [k for k, v in out.items() if k in own and own[k].shape != v.shape]
    if mismatch:
        raise RuntimeError(f"shape mismatch loading {path}: {mismatch[:5]}")
    res = branch.load_state_dict(out, strict=False)
    return {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
