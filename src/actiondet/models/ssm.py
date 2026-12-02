"""Bidirectional Mamba mixer (VideoMamba "bimamba v2") with two selective-scan backends.

Parameter names match OpenGVLab/VideoMamba's `mamba_simple.Mamba(bimamba=True)` exactly, so its pretrained
checkpoints load unchanged:
    in_proj, conv1d, x_proj, dt_proj, A_log, D        (forward scan)
    conv1d_b, x_proj_b, dt_proj_b, A_b_log, D_b       (backward scan on the flipped sequence)
    out_proj                                          applied to (y_fwd + flip(y_bwd))   (no /2, as in VideoMamba)

Backends for the selective scan:
    "cuda"  : mamba_ssm.selective_scan_fn (Linux, compiled kernels; VideoMamba's build targets sm_70+)
    "torch" : pure PyTorch two-level scan below. Runs anywhere (Windows, Pascal GPUs like the P4000, CPU).
    "auto"  : cuda if importable and the tensor is on a GPU with compute capability >= 7.0, else torch
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional fast path
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_scan
except Exception:  # ImportError or a broken build
    _cuda_scan = None

_BACKEND = "auto"


def set_scan_backend(name: str) -> None:
    global _BACKEND
    if name not in ("auto", "cuda", "torch"):
        raise ValueError(name)
    if name == "cuda" and _cuda_scan is None:
        raise RuntimeError("scan backend 'cuda' requested but mamba_ssm is not importable")
    _BACKEND = name


def active_backend(device: torch.device) -> str:
    if _BACKEND != "auto":
        return _BACKEND
    if _cuda_scan is not None and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7:
        return "cuda"
    return "torch"


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """Naive step-by-step reference (slow; used only in tests)."""
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, L = u.shape
    h = u.new_zeros(b, d, A.shape[1])
    ys = []
    for t in range(L):
        h = torch.exp(delta[:, :, t, None] * A) * h + (delta[:, :, t] * u[:, :, t])[..., None] * B[:, None, :, t].float()
        ys.append((h * C[:, None, :, t].float()).sum(-1))
    y = torch.stack(ys, -1)
    if D is not None:
        y = y + u * D[None, :, None].float()
    if z is not None:
        y = y * F.silu(z.float())
    return y


def selective_scan_torch(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, chunk=None):
    """Numerically stable two-level scan: sequential inside chunks (all chunks in parallel), then across chunks.

    h_t = exp(delta_t * A) * h_{t-1} + delta_t * u_t * B_t ;  y_t = <h_t, C_t> + D * u_t ;  y *= silu(z)
    Only exponentials of non-positive numbers are taken, so nothing overflows. ~2*sqrt(L) Python steps.
    Shapes: u, delta, z: (b, d, L); A: (d, n); B, C: (b, n, L); D, delta_bias: (d,). Returns (b, d, L) float32.
    """
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, L = u.shape
    n = A.shape[1]
    c = chunk or max(1, int(math.ceil(math.sqrt(L))))
    pad = (-L) % c
    nc = (L + pad) // c

    dA = delta.unsqueeze(-1) * A.float()[None, :, None, :]                          # (b,d,L,n)  <= 0
    dBu = (delta * u).unsqueeze(-1) * B.float().transpose(1, 2).unsqueeze(1)        # (b,d,L,n)
    if pad:
        dA = F.pad(dA, (0, 0, 0, pad))
        dBu = F.pad(dBu, (0, 0, 0, pad))
    dA = dA.view(b, d, nc, c, n)
    dBu = dBu.view(b, d, nc, c, n)
    # NOTE: unbind() instead of indexing inside loops -> backward stacks the gradients once instead of
    # materialising a full-size zero tensor per step (that made backward ~O(steps x size)).
    decay = torch.exp(dA)                                                           # in (0, 1]

    # 1) inside each chunk, starting from h = 0 (all chunks at once)
    hs = []
    h = None
    for dec_t, dbu_t in zip(decay.unbind(3), dBu.unbind(3)):
        h = dbu_t if h is None else dec_t * h + dbu_t
        hs.append(h)
    h_local = torch.stack(hs, 3)                                                    # (b,d,nc,c,n)
    cum_decay = torch.exp(dA.cumsum(3))                                             # prod of decays from chunk start

    # 2) carry the state across chunks
    carry = [torch.zeros(b, d, n, device=u.device, dtype=torch.float32)]
    last_dec, last_h = cum_decay[:, :, :, -1].unbind(2), h_local[:, :, :, -1].unbind(2)
    for k in range(nc - 1):
        carry.append(carry[-1] * last_dec[k] + last_h[k])
    h_all = h_local + cum_decay * torch.stack(carry, 2).unsqueeze(3)

    Cc = C.float().transpose(1, 2)                                                  # (b,L,n)
    if pad:
        Cc = F.pad(Cc, (0, 0, 0, pad))
    y = torch.einsum("bdkcn,bkcn->bdkc", h_all, Cc.view(b, nc, c, n)).reshape(b, d, nc * c)[..., :L]
    if D is not None:
        y = y + u * D[None, :, None].float()
    if z is not None:
        y = y * F.silu(z.float())
    return y


def selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=True):
    if active_backend(u.device) == "cuda":
        return _cuda_scan(u.contiguous(), delta.contiguous(), A.contiguous(), B.contiguous(), C.contiguous(),
                          D, z.contiguous() if z is not None else None, delta_bias, delta_softplus)
    return selective_scan_torch(u, delta, A, B, C, D, z, delta_bias, delta_softplus)


class BiMamba(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank="auto",
                 dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        for sfx in ("", "_b"):
            conv = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1, bias=True)
            x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
            dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            std = self.dt_rank ** -0.5
            nn.init.uniform_(dt_proj.weight, -std, std)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            dt = dt.clamp(min=dt_init_floor)
            with torch.no_grad():
                dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
            dt_proj.bias._no_reinit = True
            A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
            Dp = nn.Parameter(torch.ones(self.d_inner))
            A_log._no_weight_decay = True
            Dp._no_weight_decay = True
            setattr(self, f"conv1d{sfx}", conv)
            setattr(self, f"x_proj{sfx}", x_proj)
            setattr(self, f"dt_proj{sfx}", dt_proj)
            setattr(self, "A_log" if not sfx else "A_b_log", A_log)
            setattr(self, f"D{sfx}", Dp)

    def _scan_dir(self, x, z, conv, x_proj, dt_proj, A_log, Dp):
        L = x.shape[-1]
        x = F.silu(conv(x)[..., :L])                                                # (b, di, L)
        x_dbl = x_proj(x.transpose(1, 2))                                           # (b, L, r+2n)
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (dt @ dt_proj.weight.t()).transpose(1, 2)                              # (b, di, L), bias added in scan
        A = -torch.exp(A_log.float())
        return selective_scan(x, dt, A, Bm.transpose(1, 2), Cm.transpose(1, 2), Dp.float(), z,
                              delta_bias=dt_proj.bias.float(), delta_softplus=True)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """hidden: (b, L, d_model) -> (b, L, d_model)"""
        xz = self.in_proj(hidden).transpose(1, 2)                                   # (b, 2di, L)
        x, z = xz.chunk(2, dim=1)
        y_f = self._scan_dir(x, z, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D)
        y_b = self._scan_dir(x.flip(-1), z.flip(-1), self.conv1d_b, self.x_proj_b, self.dt_proj_b, self.A_b_log, self.D_b)
        y = (y_f + y_b.flip(-1)).to(hidden.dtype)
        return self.out_proj(y.transpose(1, 2))
