"""Assignment 3 (V2 paper): every number and figure is computed here from the project's own run files.

    .venv\Scripts\python.exe paper\make_figures.py

Reads runs/skelformer_w32 (main model, 2.1 s windows), runs/skelformer (run 1, 1.1 s windows),
data/manifests/stats.txt, runs/step6 (streaming evaluation) and ../ActionDetection/paper/results.json (V1 numbers).
Writes paper/figures/*.png and paper/results.json. Only the FuseMamba-VD paper's published numbers are typed in.
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MAIN, RUN1 = ROOT / "runs/skelformer_w32", ROOT / "runs/skelformer"
V1_RESULTS = ROOT.parent / "ActionDetection/paper/results.json"
CLASSES = ["normal", "violence", "fall"]
# FuseMamba-VD (Senadeera et al., arXiv:2506.03162v3): per-dataset top-1 (suppl. Table VII) and combined (Table I)
PAPER = {"rlvs": 99.75, "surv": 96.67, "vioperu": 89.23, "rwf2000": 94.50, "combined": 95.85, "dvd": 74.13}
NAMES = {"caucafall": "CAUCAFall", "gmdcsa24": "GMDCSA24", "hmdb51": "HMDB51", "le2i": "Le2i", "rlvs": "RLVS",
         "surv": "SURV", "ubifights": "UBI-Fights", "urfall": "UR Fall", "vioperu": "VioPeru"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
C_MAIN, C_V1, C_PAPER, C_RUN1 = "#1f5fa8", "#e08a2c", "#b0aea6", "#8fb3dc"


def load(run: Path, split: str) -> pd.DataFrame:
    d = pd.read_csv(run / f"preds_{split}.csv")
    d["label_id"] = d.label.map({c: i for i, c in enumerate(CLASSES)})
    d["pred"] = d[[f"p_{c}" for c in CLASSES]].values.argmax(1)
    return d


def segments(d: pd.DataFrame) -> pd.DataFrame:
    """Clip-level prediction: mean class probability over the clip's 0.5 s-stride windows."""
    g = d.groupby("sample_id").agg(dataset=("dataset", "first"), label_id=("label_id", "first"),
                                   **{f"p_{c}": (f"p_{c}", "mean") for c in CLASSES}).reset_index()
    g["pred"] = g[[f"p_{c}" for c in CLASSES]].values.argmax(1)
    return g


def three_class(d: pd.DataFrame) -> dict:
    cm = np.zeros((3, 3), int)
    for a, b in zip(d.label_id, d.pred):
        cm[a, b] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = cm.diagonal() / cm.sum(0), cm.diagonal() / cm.sum(1)
        f = 2 * p * r / (p + r)
    present = cm.sum(1) > 0
    return {"n": int(len(d)), "acc": 100 * float((d.label_id == d.pred).mean()),
            "macro_f1": 100 * float(np.nanmean(np.where(present, f, np.nan))),
            "balanced_acc": 100 * float(np.nanmean(np.where(present, r, np.nan))),
            "precision": (100 * p).round(2).tolist(), "recall": (100 * r).round(2).tolist(),
            "f1": (100 * f).round(2).tolist(), "confusion": cm.tolist()}


def binary(g: pd.DataFrame) -> dict:
    yv, pv = (g.label_id == 1).values, (g.pred == 1).values
    tp, tn = int((yv & pv).sum()), int((~yv & ~pv).sum())
    fp, fn = int((~yv & pv).sum()), int((yv & ~pv).sum())
    f1 = lambda a, b, c: 100 * 2 * a / (2 * a + b + c) if a else None
    return {"n": len(g), "acc": 100 * (tp + tn) / len(g), "f1_v": f1(tp, fp, fn), "f1_nv": f1(tn, fn, fp),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    R: dict = {}
    tw, tw1 = load(MAIN, "test"), load(RUN1, "test")
    ts, ts1 = segments(tw), segments(tw1)
    fw = load(MAIN, "fp_eval")
    fs = segments(fw)

    R["window_test"] = three_class(tw)
    R["window_test_run1"] = three_class(tw1)
    R["clip_test"] = three_class(ts)
    R["clip_test_run1"] = three_class(ts1)
    R["clip_per_dataset"] = {ds: three_class(g) for ds, g in ts.groupby("dataset")}
    R["clip_binary"] = {ds: binary(g) for ds, g in ts.groupby("dataset")}
    R["clip_binary"]["3_shared"] = binary(ts[ts.dataset.isin(["rlvs", "surv", "vioperu"])])
    R["clip_binary_run1"] = {ds: binary(g) for ds, g in ts1.groupby("dataset")}
    R["lookalike"] = {"windows": int(len(fw)), "window_fa": int((fw.pred != 0).sum()),
                      "clips": int(len(fs)), "clip_fa": int((fs.pred != 0).sum())}

    # run 1 vs main on the clips both evaluated (run 1 also has HMDB51 falls)
    m = ts.merge(ts1[["sample_id", "pred"]], on="sample_id", suffixes=("", "_r1"))
    a, b = m.pred == m.label_id, m.pred_r1 == m.label_id
    R["mcnemar_main_vs_run1"] = {"n": int(len(m)), "main_right_run1_wrong": int((a & ~b).sum()),
                                 "run1_right_main_wrong": int((~a & b).sum()),
                                 "p": mcnemar_exact(int((a & ~b).sum()), int((~a & b).sum())),
                                 "acc_main": 100 * float(a.mean()), "acc_run1": 100 * float(b.mean())}

    h = pd.read_csv(MAIN / "history.csv")
    R["training"] = {"epochs_run": int(len(h)), "best_epoch_1based": int(h.val_f1.idxmax()) + 1,
                     "best_val_f1": float(h.val_f1.max()), "sec_per_epoch_median": float(h.sec.median())}
    R["thresholds_main"] = json.loads((MAIN / "thresholds.json").read_text())
    R["step6_thresholds"] = json.loads((ROOT / "runs/step6/thresholds.json").read_text())
    R["v1"] = json.loads(V1_RESULTS.read_text())["binary"]["B"] if V1_RESULTS.exists() else None
    stats = (ROOT / "data/manifests/stats.txt").read_text()
    R["stats_txt"] = stats
    (ROOT / "paper/results.json").write_text(json.dumps(R, indent=1, default=float))

    # ================================================================ figures
    # Fig 1: pipeline
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    ax.set_xlim(0, 142), ax.set_ylim(0, 40), ax.axis("off")

    def box(x, y, w, hh, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333",
                                    lw=0.8))
        ax.text(x + w / 2, y + hh / 2, text, ha="center", va="center", fontsize=5.9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333"))

    box(1, 16, 14, 8, "Video\nresampled\nto 15 fps", "#f2f2f2")
    box(20, 16, 22, 8, "YOLO26s-pose\n+ BoT-SORT\n17 keypoints / person", "#fdf0e3")
    box(48, 16, 25, 8, "Skeleton window\n4 persons × 32 frames\n(x, y, conf, vx, vy)", "#fbdcbc")
    box(79, 27, 31, 9, "SkelFormer (4 blocks, d=128)\ntemporal attention: each person\nsocial attention: persons per frame",
        "#cfe0f5")
    box(79, 4, 31, 9, "Mean over time per person\nmean + max over persons\nMLP: normal, violence or fall", "#dff0df")
    box(114, 16, 27, 8, "Alarm: p ≥ threshold\n+ pose check (2 people close\nor fast hip drop), 10 s pause", "#e5e5e5")
    arrow(15, 20, 20, 20), arrow(42, 20, 48, 20), arrow(73, 22, 79, 30), arrow(94.5, 27, 94.5, 13), arrow(110, 9, 114, 17)
    plt.savefig(OUT / "fig1_pipeline.png")
    plt.close()

    # Fig 2: clip-level confusion matrix
    cm = np.array(R["clip_test"]["confusion"])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] / cm[i].sum() > .5 else "k")
    ax.set_xticks(range(3), CLASSES), ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted"), ax.set_ylabel("True")
    plt.savefig(OUT / "fig2_confusion.png")
    plt.close()

    # Fig 3: binary accuracy on the datasets shared with FuseMamba-VD
    dss = ["rlvs", "surv", "vioperu"]
    x = np.arange(len(dss))
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    series = [([PAPER[d] for d in dss], "FuseMamba-VD, 154.3 M (reported)", C_PAPER)]
    if R["v1"]:
        series.append(([R["v1"][d]["acc"] for d in dss], "FuseMamba-Pose (V1), 10.3 M", C_V1))
    series.append(([R["clip_binary"][d]["acc"] for d in dss], "SkelFormer (ours), 1.13 M", C_MAIN))
    w = 0.8 / len(series)
    for k, (vals, lab, col) in enumerate(series):
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w, label=lab, color=col)
        for bar in bars:
            ax.text(bar.get_x() + w / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [NAMES[d] for d in dss]), ax.set_ylim(50, 104), ax.set_ylabel("Binary accuracy (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.savefig(OUT / "fig3_vs_paper.png")
    plt.close()

    # Fig 4: clip accuracy per dataset (all 9)
    pdat = R["clip_per_dataset"]
    order = sorted(pdat, key=lambda k: -pdat[k]["acc"])
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    bars = ax.barh([NAMES[k] for k in order][::-1], [pdat[k]["acc"] for k in order][::-1], color=C_MAIN)
    for bar, k in zip(bars, order[::-1]):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.1f}  (n={pdat[k]['n']})", va="center", fontsize=6.5)
    ax.set_xlim(0, 115), ax.set_xlabel("Three-class clip accuracy (%)")
    plt.savefig(OUT / "fig4_per_dataset.png")
    plt.close()

    # Fig 5: training curve
    fig, ax1 = plt.subplots(figsize=(4.8, 2.5))
    ep = h.epoch + 1
    ax1.plot(ep, h.loss, "-o", ms=3, color="#888", label="train loss")
    ax1.set_xlabel("Epoch"), ax1.set_ylabel("Train loss")
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(ep, h.val_f1, "-s", ms=3, color=C_MAIN, label="val macro-F1")
    for c, col in (("violence", "#c0392b"), ("fall", "#e08a2c")):
        ax2.plot(ep, h[f"rec_{c}"], "--", lw=1, color=col, label=f"val recall {c}")
    ax2.axvline(R["training"]["best_epoch_1based"], color=C_MAIN, lw=0.6, ls=":")
    ax2.set_ylabel("Score"), ax2.set_ylim(0, 1.02)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    ax1.set_xticks(range(1, len(h) + 1, 2))
    plt.savefig(OUT / "fig5_training.png")
    plt.close()

    # ---------------------------------------------------------------- print summary
    show = {k: R[k] for k in ("window_test", "window_test_run1", "clip_test", "clip_test_run1", "lookalike",
                              "mcnemar_main_vs_run1", "training")}
    print(json.dumps(show, indent=1, default=float))
    for ds, v in R["clip_per_dataset"].items():
        print(f"{ds:10s} n={v['n']:5d} acc={v['acc']:6.2f} recall={v['recall']}")
    for ds, v in R["clip_binary"].items():
        print(f"bin {ds:10s} n={v['n']:5d} acc={v['acc']:6.2f} F1V={v['f1_v']} F1NV={v['f1_nv']}")
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
