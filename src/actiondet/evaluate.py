"""Phase 4 evaluation: per-dataset results, old-vs-new comparison, and alert thresholds for zero false alarms.

    python -m actiondet.evaluate --runs runs/rgb_pose_tiny runs/rgb_pose_tiny_v1_noRLVS [--views 4] [--force]

For every run (a training output_dir with best.pt):
  1. predicts class probabilities for the val, test and fp_eval clips (cached in <run>/preds_<split>.csv);
  2. reports metrics per dataset with plain argmax decisions;
  3. calibrates alert thresholds: an alert is raised only if p(violence) >= t_violence or p(fall) >= t_fall.
     The thresholds are the LOWEST values that give zero false alarms on the calibration clips
     (all non-violent clips of val + VioPeru's look-alike set fp_eval); written to <run>/thresholds.json
     and used by the real-time detector;
  4. reports the test set again with those thresholds (test clips are never used for calibration).
A combined markdown report is written to runs/phase4_report.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from actiondet.metrics import confusion, summarize
from actiondet.models import build_model
from actiondet.train import amp_dtype, evaluate, load_train_config
from actiondet.utils.common import get_logger, load_config, resolve

log = get_logger("evaluate")
SPLITS = ("val", "test", "fp_eval")


# ----------------------------------------------------------------------------------------- loading

def load_run(run_dir: Path, device, ckpt_name: str = "best.pt"):
    """Model + train config + data config of a finished run (no pretrained download, no checkpointing)."""
    ck = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    cfg = ck.get("config") or load_train_config(str(run_dir / "config.yaml"))
    data_cfg = load_config(resolve(cfg["data_config"]))
    mcfg = {**cfg["model"], "pretrained": None, "grad_checkpoint": False}
    model = build_model(mcfg, len(data_cfg["classes"]), data_cfg["clip"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, data_cfg


def predict_split(model, cfg, data_cfg, split: str, views: int, device) -> pd.DataFrame | None:
    tc = {**cfg["train"], "num_workers": min(4, int(cfg["train"].get("num_workers", 4)))}
    res = evaluate(model, data_cfg, split, tc, device, views, amp_dtype(tc.get("amp", "auto"), device))
    if res is None:
        return None
    man = pd.read_csv(resolve(data_cfg["paths"]["manifests"]) / "all.csv").set_index("sample_id")
    rows = []
    for sid, p in res["_probs"].items():
        r = man.loc[sid]
        rows.append({"sample_id": sid, "dataset": r.dataset, "label": r.label, "label_id": int(r.label_id),
                     **{f"p_{c}": float(v) for c, v in zip(data_cfg["classes"], p)}})
    return pd.DataFrame(rows)


def get_preds(run_dir: Path, views: int, device, force: bool) -> dict[str, pd.DataFrame]:
    out, model = {}, None
    for split in SPLITS:
        f = run_dir / f"preds_{split}.csv"
        if f.exists() and not force:
            out[split] = pd.read_csv(f)
            continue
        if model is None:
            model, cfg, data_cfg = load_run(run_dir, device)
        log.info("%s: predicting %s (%d views)", run_dir.name, split, views)
        df = predict_split(model, cfg, data_cfg, split, views, device)
        if df is not None:
            df.to_csv(f, index=False)
            out[split] = df
    return out


# ----------------------------------------------------------------------------------------- decisions

def decide(df: pd.DataFrame, classes: list[str], t: dict | None) -> np.ndarray:
    """argmax (t=None) or threshold rule: alert class whose prob passes its threshold (largest margin), else normal."""
    P = df[[f"p_{c}" for c in classes]].to_numpy()
    if t is None:
        return P.argmax(1)
    pred = np.full(len(df), classes.index("normal"))
    best = np.zeros(len(df))
    for c, thr in t.items():
        i = classes.index(c)
        margin = P[:, i] - thr
        hit = (margin >= 0) & (margin >= best)
        pred[hit], best[hit] = i, margin[hit]
    return pred


def calibrate(calib: pd.DataFrame, classes: list[str], eps: float = 1e-3, cap: float = 0.995) -> dict:
    """Lowest thresholds with zero false alarms on the calibration clips.
    violence: above every non-violent clip's p(violence); fall: above every non-fall clip's p(fall)."""
    t = {}
    for c in classes:
        if c == "normal":
            continue
        neg = calib[calib["label"] != c][f"p_{c}"]
        t[c] = float(min(cap, (neg.max() if len(neg) else 0.5) + eps))
    return t


def metrics_row(df: pd.DataFrame, pred: np.ndarray, classes: list[str]) -> dict:
    y = df["label_id"].to_numpy()
    s = summarize(confusion(y, pred, len(classes)), classes)
    normal = classes.index("normal")
    is_norm = y == normal
    row = {"n": len(df), "acc": s["acc"], "macro_f1": s["macro_f1"]}
    for c in classes:
        if c != "normal" and f"recall_{c}" in s:
            row[f"recall_{c}"] = s[f"recall_{c}"]
    row["false_alarm_rate"] = float((pred[is_norm] != normal).mean()) if is_norm.any() else float("nan")
    row["false_alarms"] = int((pred[is_norm] != normal).sum())
    return row


def table(rows: list[dict], cols: list[str]) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "-" if np.isnan(v) else (f"{v:.3f}" if v <= 1.0 else f"{v:.1f}")
        return str(v)
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |\n" for r in rows)


# ----------------------------------------------------------------------------------------- main

def report_run(run_dir: Path, preds: dict[str, pd.DataFrame], classes: list[str]) -> tuple[str, dict, list[dict]]:
    test = preds["test"]
    calib = pd.concat([preds[s] for s in ("val", "fp_eval") if s in preds])
    thr = calibrate(calib, classes)
    (run_dir / "thresholds.json").write_text(json.dumps(
        {"thresholds": thr, "calibrated_on": "val + fp_eval (zero false alarms)", "n_calib": len(calib)}, indent=1))

    rows = []
    for name, t in (("argmax", None), ("zero-FA thresholds", thr)):
        for ds, part in [("ALL", test)] + list(test.groupby("dataset")):
            rows.append({"run": run_dir.name, "rule": name, "dataset": ds,
                         **metrics_row(part, decide(part, classes, t), classes)})
        if "fp_eval" in preds:
            fp = preds["fp_eval"]
            rows.append({"run": run_dir.name, "rule": name, "dataset": "fp_eval (look-alikes)",
                         **metrics_row(fp, decide(fp, classes, t), classes)})

    # threshold sweep on test (violence threshold; fall threshold kept at its calibrated value)
    sweep = []
    for tv in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, thr.get("violence", 0.5)):
        t = {**thr, "violence": tv}
        r = metrics_row(test, decide(test, classes, t), classes)
        fp = preds.get("fp_eval")
        sweep.append({"t_violence": tv, "test_recall_violence": r.get("recall_violence", float("nan")),
                      "test_false_alarm_rate": r["false_alarm_rate"],
                      "fp_eval_false_alarm_rate": metrics_row(fp, decide(fp, classes, t), classes)["false_alarm_rate"]
                      if fp is not None else float("nan")})
    md = (f"## {run_dir.name}\n\nCalibrated thresholds (zero false alarms on {len(calib)} val + fp_eval clips): "
          f"{', '.join(f'{k} {v:.3f}' for k, v in thr.items())}\n\n"
          + table(rows, ["rule", "dataset", "n", "acc", "macro_f1", "recall_violence", "recall_fall",
                         "false_alarm_rate", "false_alarms"])
          + "\nViolence threshold sweep (test):\n\n"
          + table(sorted(sweep, key=lambda r: r["t_violence"]),
                  ["t_violence", "test_recall_violence", "test_false_alarm_rate", "fp_eval_false_alarm_rate"]))
    return md, thr, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["runs/rgb_pose_tiny"])
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="recompute cached predictions")
    ap.add_argument("--out", default="runs/phase4_report.md")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parts, summary = [], []
    for r in args.runs:
        run_dir = resolve(r)
        preds = get_preds(run_dir, args.views, device, args.force)
        classes = load_config(resolve(load_train_config(str(run_dir / "config.yaml"))["data_config"]))["classes"]
        md, thr, rows = report_run(run_dir, preds, classes)
        parts.append(md)
        summary += [x for x in rows if x["dataset"] in ("ALL", "fp_eval (look-alikes)")]
        log.info("%s thresholds %s", run_dir.name, thr)
    text = ("# Phase 4 evaluation\n\nSame test clips for every run. `argmax` = plain prediction; "
            "`zero-FA thresholds` = alert only above the calibrated thresholds (calibrated on val + fp_eval, so "
            "fp_eval is 0 by construction there; the test rows are held out).\n\n## Summary\n\n"
            + table(summary, ["run", "rule", "dataset", "n", "acc", "macro_f1", "recall_violence", "recall_fall",
                              "false_alarm_rate", "false_alarms"]) + "\n" + "\n".join(parts))
    out = resolve(args.out)
    out.write_text(text, encoding="utf-8")
    print(text)
    log.info("report -> %s", out)


if __name__ == "__main__":
    main()
