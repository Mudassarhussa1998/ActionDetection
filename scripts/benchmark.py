"""Measure speed and memory of a train config on this machine (no dataset needed).

    python scripts/benchmark.py --config configs/train_rgb_pose_tiny.yaml [--iters 5] [--train-clips 3600]

Prints parameters, train step time (forward + backward), inference time per clip, peak GPU memory and a
projected time per epoch, so you can choose batch size / model size before a long run.
"""
from __future__ import annotations

import argparse
import time

import torch

from actiondet.models import build_model
from actiondet.models.ssm import active_backend
from actiondet.train import amp_dtype, load_train_config
from actiondet.utils.common import load_config, resolve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_rgb_pose_tiny.yaml")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--train-clips", type=int, default=3600, help="clips per epoch for the projection")
    ap.add_argument("--device", default=None, help="cuda | cpu | mps (default: cuda if available)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.overrides)
    data_cfg = load_config(resolve(cfg["data_config"]))
    cc, tc = data_cfg["clip"], cfg["train"]
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model({**cfg["model"], "pretrained": None}, len(data_cfg["classes"]), cc).to(dev)
    adtype = amp_dtype(tc.get("amp", "auto"), dev)
    B, T, S, K = int(tc["batch_size"]), cc["num_frames"], cc["size"], cc["max_persons"]
    batch = {"video": torch.randn(B, 3, T, S, S, device=dev), "pose": torch.rand(B, T, K, 17, 3, device=dev),
             "pose_mask": torch.ones(B, T, K, dtype=torch.bool, device=dev)}
    y = torch.zeros(B, dtype=torch.long, device=dev)
    print(f"device {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'} | scan {active_backend(dev)} "
          f"| amp {adtype} | mode {model.mode} | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.iters + 1):
        sync(); t = time.time()
        with torch.autocast(dev.type, dtype=adtype, enabled=adtype is not None):
            loss = torch.nn.functional.cross_entropy(model(**batch).float(), y)
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
        sync()
        if i:  # skip warm-up
            times.append(time.time() - t)
    step = sum(times) / len(times)
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else float("nan")
    model.eval()
    with torch.no_grad():
        one = {k: v[:1] for k, v in batch.items()}
        for i in range(3):
            sync(); t = time.time()
            with torch.autocast(dev.type, dtype=adtype, enabled=adtype is not None):
                model(**one)
            sync()
        inf = time.time() - t
    print(f"train step (batch {B}): {step:.2f} s  -> {B / step:.2f} clips/s | peak GPU mem {mem:.2f} GiB")
    print(f"inference: {inf * 1000:.0f} ms per clip of {T} frames")
    print(f"projected epoch ({args.train_clips} clips): {args.train_clips / (B / step) / 60:.0f} min "
          f"| {int(tc['epochs'])} epochs: {args.train_clips / (B / step) * int(tc['epochs']) / 3600:.1f} h (+ data loading)")


if __name__ == "__main__":
    main()
