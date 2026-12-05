"""Step 4c: check the model on the real poses before training.

    .venv\\Scripts\\python.exe scripts\\check_model.py [--steps 600] [--device cuda]
1. windows: per dataset x label, how often a person is in the window and how many (training sampler + augmentation)
2. model: parameters, latency (1 window = live, 256 = training batch)
3. overfit: 1,024 fixed windows must reach ~100 % train accuracy (the model and labels fit together)
4. mini-train: `--steps` balanced steps, then val accuracy per class - a first signal, not the final result
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from actv2.data.windows import WindowDataset, sample_weights, sliding_windows
from actv2.models.skeleton import build_model
from actv2.utils.common import load_config, resolve, seed_everything


def batches(ds, idx, bs):
    for i in range(0, len(idx), bs):
        items = [ds[j] for j in idx[i:i + bs]]
        yield (torch.stack([a for a, _, _ in items]), torch.stack([b for _, b, _ in items]),
               torch.tensor([c for _, _, c in items]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--pose-root", default=None)
    ap.add_argument("--manifests", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--stat-windows", type=int, default=3000)
    args = ap.parse_args()
    mc = load_config(resolve(args.config))
    dc = load_config(resolve(mc["data_config"]))
    seed_everything(mc["seed"])
    classes = dc["classes"]
    pose_root = resolve(args.pose_root or dc["paths"]["pose"])
    man = resolve(args.manifests or dc["paths"]["manifests"])
    tr, va = pd.read_csv(man / "train.csv"), pd.read_csv(man / "val.csv")
    wc, dev = mc["window"], torch.device(args.device)

    # 1. windows as training sees them
    train = WindowDataset(tr, pose_root, wc, mc["augment"], seed=mc["seed"])
    w = sample_weights(tr, mc["sampling"])
    idx = np.random.default_rng(0).choice(len(tr), args.stat_windows, p=w)
    rows = []
    t0 = time.time()
    for i in idx:
        x, m, _ = train[i]
        assert torch.isfinite(x).all()
        rows.append({"dataset": tr.dataset.iat[i], "label": tr.label.iat[i],
                     "person_in_frames": m.any(0).float().mean().item(), "persons": m.any(1).sum().item()})
    print(f"1. {len(idx)} training windows in {time.time() - t0:.0f} s "
          f"(includes first-time pose loading)\n")
    st = pd.DataFrame(rows).groupby(["dataset", "label"]).agg(share=("persons", "size"),
                                                              person_in_frames=("person_in_frames", "mean"),
                                                              persons=("persons", "mean"))
    st["share"] = (st["share"] / len(idx)).round(3)
    print(st.round(2).to_string())
    print("\nclass share:", pd.Series([r["label"] for r in rows]).value_counts(normalize=True).round(3).to_dict())

    # 2. model
    model = build_model(mc["model"], len(classes), int(wc["frames"])).to(dev)
    n = sum(p.numel() for p in model.parameters())
    model.eval()
    K, T = int(wc["persons"]), int(wc["frames"])
    for bs in (1, 256):
        x = torch.randn(bs, K, T, 17, 5, device=dev)
        m = torch.ones(bs, K, T, dtype=torch.bool, device=dev)
        with torch.no_grad():
            for _ in range(3):
                model(x, m)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20):
                model(x, m)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        print(f"\n2. SkelFormer {n / 1e6:.2f} M params | batch {bs}: {(time.time() - t0) / 20 * 1000:.1f} ms on {dev}",
              end="")
    print()

    # 3. overfit 1,024 fixed windows
    fixed = WindowDataset(tr, pose_root, wc, None, seed=1)
    fidx = list(np.random.default_rng(1).choice(len(tr), 1024, p=w))
    data = list(batches(fixed, fidx, 128))
    model = build_model(mc["model"], len(classes), T).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.0)
    model.train()
    for ep in range(60):
        for x, m, y in data:
            loss = F.cross_entropy(model(x.to(dev), m.to(dev)), y.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        acc = np.mean([(model(x.to(dev), m.to(dev)).argmax(1).cpu() == y).float().mean().item() for x, m, y in data])
    print(f"\n3. overfit 1,024 windows: train accuracy {acc:.3f} (loss {loss.item():.3f})")

    # 4. mini-train with augmentation + balanced sampling, then val windows
    model = build_model(mc["model"], len(classes), T).to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    sampler = WeightedRandomSampler(torch.as_tensor(w), args.steps * 128, replacement=True,
                                    generator=torch.Generator().manual_seed(0))
    dl = DataLoader(train, batch_size=128, sampler=sampler, num_workers=0)
    model.train()
    t0 = time.time()
    for step, (x, m, y) in enumerate(dl):
        loss = F.cross_entropy(model(x.to(dev), m.to(dev)), y.to(dev), label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 100 == 0:
            print(f"   step {step + 1}/{args.steps} loss {loss.item():.3f} ({time.time() - t0:.0f} s)")
    val = WindowDataset(va, pose_root, wc, items=sliding_windows(va, wc))
    vidx = np.random.default_rng(2).permutation(len(val))[:6000]
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, m, y in DataLoader(Subset(val, vidx), batch_size=256):
            P.append(model(x.to(dev), m.to(dev)).argmax(1).cpu())
            Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    print(f"\n4. after {args.steps} steps - val windows: {len(Y)}, accuracy {np.mean(P == Y):.3f}")
    for c, name in enumerate(classes):
        sel = Y == c
        prec = (Y[P == c] == c).mean() if (P == c).any() else float("nan")
        print(f"   {name:9s} recall {np.mean(P[sel] == c):.3f}  precision {prec:.3f}  (n={sel.sum()})")


if __name__ == "__main__":
    main()
