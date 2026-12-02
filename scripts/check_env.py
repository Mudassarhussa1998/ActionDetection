"""Check the training machine: PyTorch, CUDA, GPU, and whether Mamba's CUDA kernels run on it.

    python scripts/check_env.py

Run this FIRST on the WSL2 machine. The Quadro P4000 is Pascal (compute capability 6.1); whether
mamba_ssm / causal_conv1d kernels build and run there is the main open risk for Phase 3.
"""
from __future__ import annotations

import platform
import shutil
import sys


def main() -> int:
    print(f"python   {sys.version.split()[0]}  ({platform.platform()})")
    ok = True
    try:
        import torch
    except ImportError:
        print("torch    NOT INSTALLED")
        return 1
    print(f"torch    {torch.__version__}  cuda build {torch.version.cuda}")
    for mod in ("torchvision", "cv2", "ultralytics", "pandas", "yaml"):
        try:
            m = __import__(mod)
            print(f"{mod:<8} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"{mod:<8} MISSING")
            ok = False
    print(f"ffmpeg   {'found' if shutil.which('ffmpeg') else 'not found (optional)'}")

    if not torch.cuda.is_available():
        print("CUDA     NOT AVAILABLE -> training will not work (check NVIDIA driver + WSL2 CUDA)")
        return 1
    p = torch.cuda.get_device_properties(0)
    cc = f"{p.major}.{p.minor}"
    print(f"GPU      {p.name}  {p.total_memory / 2**30:.1f} GiB  compute capability {cc}")
    if (p.major, p.minor) < (7, 0):
        print("         note: pre-Volta GPU -> no tensor cores, FP16/AMP gives no speed-up; train in FP32")
    supported = torch.cuda.get_arch_list()
    print(f"         torch compiled for: {' '.join(supported)}")
    if f"sm_{p.major}{p.minor}" not in supported:
        print(f"         WARNING: this torch build has no sm_{p.major}{p.minor} kernels -> install a build that does")
        ok = False

    x = torch.randn(1024, 1024, device="cuda")
    print(f"matmul   ok ({(x @ x).sum().item():.1f})")

    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        b, d, l, n = 2, 64, 128, 16
        u = torch.randn(b, d, l, device="cuda")
        delta = torch.rand(b, d, l, device="cuda")
        A = -torch.rand(d, n, device="cuda")
        B = torch.randn(b, n, l, device="cuda")
        C = torch.randn(b, n, l, device="cuda")
        y = selective_scan_fn(u, delta, A, B, C)
        y.sum().backward() if y.requires_grad else None
        print(f"mamba    selective_scan CUDA kernel OK  out {tuple(y.shape)}")
    except ImportError:
        print("mamba    mamba_ssm not installed yet (Phase 3 installs VideoMamba's mamba fork)")
    except Exception as e:
        ok = False
        print(f"mamba    KERNEL FAILED on this GPU: {type(e).__name__}: {e}")
        print("         -> fallback: pure-PyTorch selective scan (slower), see Phase 3")
    print("RESULT  ", "OK" if ok else "ISSUES FOUND (see above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
