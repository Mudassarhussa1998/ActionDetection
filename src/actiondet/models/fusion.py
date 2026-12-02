"""FuseMamba-Pose: VideoMamba RGB branch + pose Mamba branch joined by Gated Class Token Fusion (GCTF).

GCTF (FuseMamba-VD, Eq. 6-7), before every layer l > 0 of the receiving branch:
    g = sigmoid(sigma_l)                    sigma_l in R^d, initialised to 0 (g = 0.5)
    cls_recv <- g * cls_recv + (1 - g) * P(cls_src[l-1])
P = Linear(d_src -> d_recv) when the widths differ (our addition; identity when equal, as in the paper).
Head: concat(cls_src_final, cls_recv_final) -> dropout -> Linear.

Modes (for ablations):
    rgb_pose : RGB spatial-first branch -> pose branch           (proposed)
    rgb_rgb  : RGB spatial-first -> RGB temporal-first           (FuseMamba-VD reproduction)
    rgb      : single RGB branch (VideoMamba baseline)
    pose     : single pose branch
"""
from __future__ import annotations

import torch
import torch.nn as nn

from actiondet.models.videomamba import PoseBranch, RGBBranch


class GCTF(nn.Module):
    def __init__(self, d_src: int, d_recv: int, depth_src: int, depth_recv: int):
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(depth_recv - 1, d_recv))
        self.gates._no_weight_decay = True
        self.proj = nn.Identity() if d_src == d_recv else nn.Linear(d_src, d_recv)
        # receiving layer idx (1..depth_recv-1) takes the source CLS after source layer src_idx[idx-1]
        self.src_idx = [max(0, round(i * depth_src / depth_recv) - 1) for i in range(1, depth_recv)]

    def fuse_fn(self, src_cls: list[torch.Tensor]):
        def fn(idx: int, cls_recv: torch.Tensor) -> torch.Tensor:  # cls_recv: (B, 1, d_recv)
            g = torch.sigmoid(self.gates[idx - 1]).to(cls_recv.dtype)
            src = self.proj(src_cls[self.src_idx[idx - 1]]).to(cls_recv.dtype)[:, None]
            return g * cls_recv + (1 - g) * src
        return fn

    def gate_values(self) -> torch.Tensor:
        """Mean gate per layer (1 = keep own CLS, 0 = take the source CLS). Logged during training."""
        return torch.sigmoid(self.gates.detach()).mean(1)


class FuseMambaPose(nn.Module):
    def __init__(self, mode: str, num_classes: int, rgb: dict, pose: dict, fc_drop: float = 0.5):
        super().__init__()
        assert mode in ("rgb_pose", "rgb_rgb", "rgb", "pose"), mode
        self.mode = mode
        self.rgb = RGBBranch(**rgb, scan="spatial") if mode != "pose" else None
        self.rgb_t = RGBBranch(**rgb, scan="temporal") if mode == "rgb_rgb" else None
        self.pose = PoseBranch(**pose) if mode in ("rgb_pose", "pose") else None
        recv = self.pose if mode == "rgb_pose" else self.rgb_t
        self.gctf = None
        if recv is not None:
            self.gctf = GCTF(self.rgb.dim, recv.dim, len(self.rgb.stack.layers), len(recv.stack.layers))
        feat = sum(b.dim for b in (self.rgb, self.rgb_t, self.pose) if b is not None)
        self.head_drop = nn.Dropout(fc_drop)
        self.head = nn.Linear(feat, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, video=None, pose=None, pose_mask=None) -> torch.Tensor:
        feats = []
        if self.mode == "pose":
            feats.append(self.pose(pose, pose_mask)[0])
        elif self.mode == "rgb":
            feats.append(self.rgb(video)[0])
        else:
            cls_s, cls_layers = self.rgb(video, collect_cls=True)
            fn = self.gctf.fuse_fn(cls_layers)
            cls_r = self.rgb_t(video, fuse_fn=fn)[0] if self.mode == "rgb_rgb" else self.pose(pose, pose_mask, fuse_fn=fn)[0]
            feats += [cls_s, cls_r]
        return self.head(self.head_drop(torch.cat(feats, 1).float()))

    def no_weight_decay_names(self) -> set[str]:
        names = set()
        for n, p in self.named_parameters():
            if getattr(p, "_no_weight_decay", False) or p.ndim <= 1 or any(
                    k in n for k in ("pos_embed", "cls_token", "temporal_pos_embedding", "time_embed",
                                     "person_embed", "absent")):
                names.add(n)
        return names
