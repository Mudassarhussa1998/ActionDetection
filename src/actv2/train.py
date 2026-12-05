"""Step 5: train SkelFormer, keep the best epoch, calibrate zero-false-alarm thresholds, export predictions.

    .venv\\Scripts\\python.exe -u -m actv2.train [--config configs/model.yaml] [--out runs/skelformer]
                                                [--epochs N] [--pose-root DIR] [--manifests DIR] [--device cpu]
Each epoch: `samples_per_epoch` balanced random windows (augmented); then every val window (0.5 s stride) with the
EMA weights. Best epoch = highest val macro-F1. Resumes from <out>/last.pt.
Outputs in <out>/: best.pt, last.pt, history.csv, preds_{val,test,fp_eval}.csv (one row per window with the
class probabilities), thresholds.json, report.md
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from actv2.data.windows import WindowDataset, sample_weights, sliding_windows
from actv2.models.skeleton import build_model
from actv2.utils.common import get_logger, load_config, resolve, seed_everything

log = get_logger("train")


def macro_f1(y: np.ndarray, p: np.ndarray, n: int) -> tuple[float, list[float], list[float]]:
    f1s, rec, prec = [], [], []
    for c in range(n):
        tp = np.sum((p == c) & (y == c))
        pr = tp / max(1, np.sum(p == c))
        rc = tp / max(1, np.sum(y == c))
        f1s.append(0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
        rec.append(rc)
        prec.append(pr)
    return float(np.mean(f1s)), rec, prec


@torch.no_grad()
def predict(model, ds: WindowDataset, dev, bs: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for x, m, _ in DataLoader(ds, batch_size=bs, num_workers=0):
        out.append(torch.softmax(model(x.to(dev), m.to(dev)).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def window_table(df: pd.DataFrame, items, probs: np.ndarray, classes) -> pd.DataFrame:
    r = df.reset_index(drop=True).iloc[[i for i, _ in items]].reset_index(drop=True)
    t = pd.DataFrame({"sample_id": r["sample_id"], "dataset": r["dataset"], "video_id": r["video_id"],
                      "label": r["label"], "start": [s for _, s in items]})
    for c, name in enumerate(classes):
        t[f"p_{name}"] = probs[:, c]
    return t


def calibrate(val: pd.DataFrame, classes, cap: float = 0.99) -> dict:
    """Per event class: the lowest threshold with no false alarm on any val window of another label."""
    th = {}
    for name in classes[1:]:
        neg = val.loc[val["label"] != name, f"p_{name}"]
        th[name] = float(min(cap, (neg.max() if len(neg) else 0.5) + 1e-4))
    return th


def event_metrics(tab: pd.DataFrame, classes, th: dict) -> pd.DataFrame:
    rows = []
    for name in classes[1:]:
        fire = tab[f"p_{name}"] >= th[name]
        pos = tab["label"] == name
        seg = tab[pos].assign(f=fire[pos]).groupby("sample_id")["f"].any()
        rows.append({"class": name, "threshold": round(th[name], 3),
                     "window_recall": round(float(fire[pos].mean()) if pos.any() else float("nan"), 3),
                     "segment_recall": round(float(seg.mean()) if len(seg) else float("nan"), 3),
                     "false_windows": int((fire & ~pos).sum()), "neg_windows": int((~pos).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--out", default="runs/skelformer")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--samples", type=int, default=None, help="override samples_per_epoch (smoke test)")
    ap.add_argument("--max-eval", type=int, default=None, help="only the first N windows per eval split (smoke test)")
    ap.add_argument("--pose-root", default=None)
    ap.add_argument("--manifests", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    mc = load_config(resolve(args.config))
    dc = load_config(resolve(mc["data_config"]))
    tc, wc = mc["train"], mc["window"]
    seed_everything(mc["seed"])
    classes = dc["classes"]
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pose_root = resolve(args.pose_root or dc["paths"]["pose"])
    df = pd.read_csv(resolve(args.manifests or dc["paths"]["manifests"]) / "all.csv")
    for ds_name, lab in mc.get("exclude") or []:   # noisy (dataset, label) pairs, removed from every split
        drop = (df["dataset"] == ds_name) & (df["label"] == lab)
        log.info("excluding %s/%s: %d segments", ds_name, lab, int(drop.sum()))
        df = df[~drop]
    split = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test", "fp_eval")}
    dev = torch.device(args.device)
    epochs = args.epochs or int(tc["epochs"])
    spe = args.samples or int(mc["sampling"]["samples_per_epoch"])
    bs = int(tc["batch_size"])

    train_ds = WindowDataset(split["train"], pose_root, wc, mc["augment"], seed=mc["seed"])
    w = torch.as_tensor(sample_weights(split["train"], mc["sampling"]))
    val_items = sliding_windows(split["val"], wc)[: args.max_eval]
    val_ds = WindowDataset(split["val"], pose_root, wc, items=val_items)
    yv = np.array([split["val"]["label_id"].iat[i] for i, _ in val_items])
    log.info("train %d segments, %d windows/epoch | val %d windows | %d epochs on %s", len(split["train"]), spe,
             len(val_items), epochs, dev)

    model = build_model(mc["model"], len(classes), int(wc["frames"])).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    steps_ep = math.ceil(spe / bs)
    total, warm = epochs * steps_ep, int(tc["warmup_epochs"]) * steps_ep

    def lr_at(s: int) -> float:
        return s / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start, best, bad, hist = 0, -1.0, 0, []
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        train_ds.rng = np.random.default_rng(mc["seed"] + start)
        log.info("resumed at epoch %d (best macro-F1 %.4f)", start, best)
    decay = float(tc["ema"])

    for ep in range(start, epochs):
        model.train()
        sampler = WeightedRandomSampler(w, steps_ep * bs, replacement=True,
                                        generator=torch.Generator().manual_seed(mc["seed"] * 1000 + ep))
        t0, tot_loss, n = time.time(), 0.0, 0
        for x, m, y in DataLoader(train_ds, batch_size=bs, sampler=sampler, num_workers=0, drop_last=True):
            x, m, y = x.to(dev), m.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x, m), y, label_smoothing=float(tc["label_smoothing"]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            tot_loss, n = tot_loss + loss.item(), n + 1
        pv = predict(ema, val_ds, dev).argmax(1)
        f1, rec, prec = macro_f1(yv, pv, len(classes))
        row = {"epoch": ep, "loss": round(tot_loss / max(1, n), 4), "val_acc": round(float(np.mean(pv == yv)), 4),
               "val_f1": round(f1, 4), "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0)}
        row.update({f"rec_{c}": round(r, 3) for c, r in zip(classes, rec)})
        row.update({f"prec_{c}": round(p, 3) for c, p in zip(classes, prec)})
        hist.append(row)
        improved = f1 > best
        if improved:
            best, bad = f1, 0
            torch.save({"model": ema.state_dict(), "config": mc, "classes": classes, "epoch": ep, "val_f1": f1},
                       out / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best, "bad": bad, "hist": hist}, out / "last.pt")
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        log.info("epoch %d/%d loss %.3f | val acc %.3f F1 %.3f | recall %s | %ds%s", ep + 1, epochs, row["loss"],
                 row["val_acc"], f1, " ".join(f"{c[:4]} {r:.2f}" for c, r in zip(classes, rec)), row["sec"],
                 " *best*" if improved else "")
        if bad >= int(tc["patience"]):
            log.info("early stop: no val improvement for %d epochs", bad)
            break

    # final: best weights -> window predictions, thresholds, report
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    tabs = {}
    for s in ("val", "test", "fp_eval"):
        if not len(split[s]):
            continue
        items = val_items if s == "val" else sliding_windows(split[s], wc)[: args.max_eval]
        tabs[s] = window_table(split[s], items, predict(model, WindowDataset(split[s], pose_root, wc, items=items), dev),
                               classes)
        tabs[s].to_csv(out / f"preds_{s}.csv", index=False)
    th = calibrate(tabs["val"], classes)
    (out / "thresholds.json").write_text(json.dumps(th, indent=2))
    lines = [f"# SkelFormer - best epoch {ck['epoch'] + 1} (val macro-F1 {ck['val_f1']:.4f})", ""]
    for s, tab in tabs.items():
        p = tab[[f"p_{c}" for c in classes]].to_numpy().argmax(1)
        y = tab["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        f1, rec, prec = macro_f1(y, p, len(classes))
        lines += [f"## {s}: {len(tab)} windows, argmax accuracy {np.mean(p == y):.3f}, macro-F1 {f1:.3f}", "",
                  "| class | recall | precision |", "|---|---|---|"]
        lines += [f"| {c} | {r:.3f} | {q:.3f} |" for c, r, q in zip(classes, rec, prec)]
        lines += ["", "Zero-false-alarm thresholds (from val):", "",
                  "```", event_metrics(tab, classes, th).to_string(index=False), "```", ""]
    (out / "report.md").write_text("\n".join(lines))
    log.info("done -> %s\n%s", out, "\n".join(lines))


if __name__ == "__main__":
    main()
