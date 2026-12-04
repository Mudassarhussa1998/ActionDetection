"""Train / evaluate FuseMamba-Pose.

    python -m actiondet.train --config configs/train_rgb_pose_tiny.yaml            # train (auto-resumes)
    python -m actiondet.train --config ... --eval-only [--ckpt runs/.../best.pt]   # test only

Outputs in <output_dir>/:
    config.yaml        the merged config that was used
    metrics.csv        one row per epoch (train loss, val metrics, lr, gates, time)
    last.pt / best.pt  checkpoints (best = highest train.select_metric on val)
    test_report.json   final test + VioPeru false-positive results with confusion matrices
    train.log          full log
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from actiondet.data.dataset import ClipDataset, make_balanced_sampler
from actiondet.metrics import confusion, summarize
from actiondet.models import build_model
from actiondet.models.ssm import active_backend
from actiondet.utils.common import get_logger, load_config, resolve, seed_everything

log = get_logger("train")


# ----------------------------------------------------------------------------------------- config

def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_train_config(path: str, overrides: list[str] | None = None) -> dict:
    """YAML with optional `base:` inheritance and `a.b.c=value` command-line overrides."""
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:
        cfg = _merge(load_train_config(str(resolve(cfg.pop("base")))), cfg)
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        d = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(val)
    return cfg


# ----------------------------------------------------------------------------------------- helpers

def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def forward(model, batch):
    return model(video=batch["video"], pose=batch["pose"], pose_mask=batch["pose_mask"])


def amp_dtype(setting, device) -> torch.dtype | None:
    if device.type != "cuda" or setting in (False, "off", "false", None):
        return None
    major = torch.cuda.get_device_capability(device)[0]
    if setting == "auto":
        return torch.bfloat16 if major >= 8 else (torch.float16 if major >= 7 else None)
    return {"fp16": torch.float16, "bf16": torch.bfloat16}[setting]


def param_groups(model, tc: dict):
    no_wd = model.no_weight_decay_names()
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pretrained = n.startswith(("rgb.", "rgb_t.")) and not n.startswith("rgb.head")
        lr = tc["lr_backbone"] if pretrained else tc["lr_new"]
        if n.endswith("gates") and tc.get("lr_gate"):  # GCTF gates: weak, noisy gradient -> own (higher) lr
            lr = tc["lr_gate"]
        wd = 0.0 if n in no_wd else tc["weight_decay"]
        groups.setdefault((lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()]


def set_lr(opt, step: int, total: int, warmup: int, min_lr: float) -> float:
    for g in opt.param_groups:
        if step < warmup:
            g["lr"] = g["base_lr"] * (step + 1) / warmup
        else:
            t = (step - warmup) / max(1, total - warmup)
            g["lr"] = min_lr + (g["base_lr"] - min_lr) * 0.5 * (1 + math.cos(math.pi * t))
    return max(g["lr"] for g in opt.param_groups)


def make_loader(ds, tc: dict, seed: int, train: bool, device) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    nw = int(tc.get("num_workers", 4))
    sampler = make_balanced_sampler(ds, seed) if train and tc.get("balanced_sampler", True) else None
    return DataLoader(ds, batch_size=int(tc["batch_size"]), shuffle=train and sampler is None, sampler=sampler,
                      num_workers=nw, pin_memory=device.type == "cuda", drop_last=train, generator=g,
                      persistent_workers=nw > 0, prefetch_factor=2 if nw > 0 else None)


@torch.no_grad()
def evaluate(model, data_cfg: dict, split: str, tc: dict, device, views: int, adtype) -> dict | None:
    """Average logits over `views` temporal views per sample; returns metrics + confusion matrix."""
    classes = data_cfg["classes"]
    model.eval()
    logits_sum, labels, ids = None, None, None
    for v in range(views):
        ds = ClipDataset(data_cfg, split, train=False, view=(v, views))
        if len(ds) == 0:
            return None
        dl = make_loader(ds, {**tc, "num_workers": min(int(tc.get("num_workers", 4)), 4)}, 0, False, device)
        outs, labs, sids = [], [], []
        for batch in dl:
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=adtype, enabled=adtype is not None):
                outs.append(forward(model, batch).float().cpu())
            labs.append(batch["label"].cpu())
            sids += list(batch["sample_id"])
        lg = torch.cat(outs)
        logits_sum = lg if logits_sum is None else logits_sum + lg
        labels, ids = torch.cat(labs), sids
    pred = logits_sum.argmax(1).numpy()
    cm = confusion(labels.numpy(), pred, len(classes))
    res = summarize(cm, classes)
    res["confusion"] = cm.tolist()
    res["_pred"] = dict(zip(ids, pred.tolist()))
    res["_probs"] = dict(zip(ids, torch.softmax(logits_sum / views, 1).numpy().tolist()))
    return res


def save_ckpt(path: Path, model, opt, scaler, epoch: int, step: int, best: float, cfg: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None,
                "scaler": scaler.state_dict() if scaler else None, "epoch": epoch, "step": step, "best": best,
                "config": cfg, "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()}, tmp)
    tmp.replace(path)


# ----------------------------------------------------------------------------------------- main

def train(cfg: dict, eval_only: bool = False, ckpt_path: str | None = None, max_steps: int | None = None) -> dict:
    out_dir = resolve(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    loggers = [logging.getLogger("train"), logging.getLogger("model")]
    for lg in loggers:
        lg.addHandler(fh)
    try:
        return _train(cfg, out_dir, eval_only, ckpt_path, max_steps)
    finally:
        for lg in loggers:
            lg.removeHandler(fh)
        fh.close()


def _train(cfg: dict, out_dir: Path, eval_only: bool, ckpt_path: str | None, max_steps: int | None) -> dict:
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    seed = int(cfg["seed"])
    seed_everything(seed)
    data_cfg = load_config(resolve(cfg["data_config"]))
    if "data_overrides" in cfg:
        data_cfg = _merge(data_cfg, cfg["data_overrides"])
    tc = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"], len(data_cfg["classes"]), data_cfg["clip"]).to(device)
    adtype = amp_dtype(tc.get("amp", "auto"), device)
    log.info("device %s | scan backend %s | amp %s", torch.cuda.get_device_name(device) if device.type == "cuda"
             else "cpu", active_backend(device), adtype)

    if eval_only:
        ck = torch.load(ckpt_path or out_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        return final_test(model, data_cfg, tc, device, adtype, out_dir)

    train_ds = ClipDataset(data_cfg, "train", train=True)
    log.info("train samples %d | val samples %d", len(train_ds), len(ClipDataset(data_cfg, "val", train=False)))
    loader = make_loader(train_ds, tc, seed, True, device)
    opt = torch.optim.AdamW(param_groups(model, tc), betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda") if adtype == torch.float16 else None
    crit = nn.CrossEntropyLoss(label_smoothing=float(tc.get("label_smoothing", 0.0)))
    accum = int(tc.get("accum_steps", 1))
    steps_per_epoch = max(1, len(loader) // accum)
    total = steps_per_epoch * int(tc["epochs"])
    warmup = steps_per_epoch * int(tc.get("warmup_epochs", 0))

    start_epoch, step, best, bad_epochs = 0, 0, -1.0, 0
    last = out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        log.info("resumed from %s at epoch %d (best %.4f)", last, start_epoch, best)

    metrics_file = out_dir / "metrics.csv"
    sel = tc.get("select_metric", "macro_f1")
    for epoch in range(start_epoch, int(tc["epochs"])):
        model.train()
        t0, run_loss, n_seen = time.time(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        log.info("epoch %d/%d started: %d batches of %d clips (first batch can take a minute: workers start)",
                 epoch, int(tc["epochs"]) - 1, len(loader), int(tc["batch_size"]))
        for it, batch in enumerate(loader):
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=adtype, enabled=adtype is not None):
                loss = crit(forward(model, batch).float(), batch["label"]) / accum
            (scaler.scale(loss) if scaler else loss).backward()
            run_loss += loss.item() * accum * len(batch["label"])
            n_seen += len(batch["label"])
            if (it + 1) % accum == 0:
                lr = set_lr(opt, step, total, warmup, float(tc.get("min_lr", 0.0)))
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc.get("clip_grad", 1e9)))
                (scaler.step(opt), scaler.update()) if scaler else opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if max_steps and step >= max_steps:
                    break
            if it == 0 or (it + 1) % int(tc.get("log_every", 10)) == 0 or it + 1 == len(loader):
                el = time.time() - t0
                log.info("ep %d batch %d/%d | step %d/%d | loss %.4f | %.2f clips/s | epoch eta %.1f min", epoch,
                         it + 1, len(loader), step, total, run_loss / n_seen, n_seen / el,
                         (len(loader) - it - 1) * el / (it + 1) / 60)
        train_loss = run_loss / max(1, n_seen)
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "lr": opt.param_groups[0]["lr"],
               "epoch_min": round((time.time() - t0) / 60, 2),
               "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else 0}
        if model.gctf is not None:
            gv = model.gctf.gate_values()
            row["gate_mean"] = round(float(gv.mean()), 4)
        improved = False
        if (epoch + 1) % int(tc.get("eval_every", 1)) == 0 or epoch + 1 == int(tc["epochs"]):
            val = evaluate(model, data_cfg, "val", tc, device, int(tc.get("eval_views", 1)), adtype)
            if val:
                row.update({f"val_{k}": round(v, 4) for k, v in val.items() if isinstance(v, float)})
                score = val[sel]
                if score > best:
                    best, improved, bad_epochs = score, True, 0
                    save_ckpt(out_dir / "best.pt", model, None, None, epoch, step, best, cfg)
                else:
                    bad_epochs += 1
        save_ckpt(last, model, opt, scaler, epoch, step, best, cfg)
        new_file = not metrics_file.exists()
        with open(metrics_file, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        log.info("epoch %d done: %s%s", epoch, row, "  ** new best **" if improved else "")
        if max_steps and step >= max_steps:
            break
        if bad_epochs >= int(tc.get("early_stop_patience", 10**9)):
            log.info("early stopping: no val improvement for %d evaluations", bad_epochs)
            break

    best_path = out_dir / "best.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model"])
    return final_test(model, data_cfg, tc, device, adtype, out_dir)


def final_test(model, data_cfg, tc, device, adtype, out_dir: Path) -> dict:
    report = {}
    for split in ("test", "fp_eval"):
        res = evaluate(model, data_cfg, split, tc, device, int(tc.get("test_views", 1)), adtype)
        if res is None:
            continue
        preds = res.pop("_pred")
        res.pop("_probs", None)
        if split == "fp_eval":  # all clips are non-violent: report the false-alarm rate
            normal = data_cfg["classes"].index("normal")
            res = {"n": res["n"], "false_positive_rate": float(np.mean([p != normal for p in preds.values()]))}
        report[split] = res
        log.info("%s: %s", split, {k: v for k, v in res.items() if k != "confusion"})
        if "confusion" in res:
            log.info("%s confusion (rows=true %s):\n%s", split, data_cfg["classes"], np.array(res["confusion"]))
    (out_dir / "test_report.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    ap.add_argument("overrides", nargs="*", help="e.g. train.batch_size=2 model.mode=rgb")
    args = ap.parse_args()
    cfg = load_train_config(args.config, args.overrides)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    train(cfg, eval_only=args.eval_only, ckpt_path=args.ckpt, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
