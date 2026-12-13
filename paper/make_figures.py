"""Assignment 3 manuscript: every number and figure is computed here from the project's own run files.

    .venv\Scripts\python.exe paper\make_figures.py

Reads runs/rgb_pose_tiny (run B, main model), runs/rgb_pose_tiny_v1_noRLVS (run A, no RLVS training clips),
data/manifests/*.csv and ../ActionDetectionV2/runs/step6 (streaming comparison). Writes paper/figures/*.png
and paper/results.json. Nothing is typed in by hand except the FuseMamba-VD paper's published numbers.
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
RUN_B, RUN_A = ROOT / "runs/rgb_pose_tiny", ROOT / "runs/rgb_pose_tiny_v1_noRLVS"
CLASSES = ["normal", "violence", "fall"]
# Published per-dataset top-1 accuracy of FuseMamba-VD (Senadeera et al., arXiv:2506.03162v3, suppl. Table VII)
PAPER = {"rlvs": 99.75, "surv": 96.67, "vioperu": 89.23, "rwf2000": 94.50}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
C_OURS, C_A, C_PAPER = "#1f5fa8", "#8fb3dc", "#b0aea6"


def preds(run: Path, split: str) -> pd.DataFrame:
    d = pd.read_csv(run / f"preds_{split}.csv")
    d["pred"] = d[["p_normal", "p_violence", "p_fall"]].values.argmax(1)
    return d


def binary(g: pd.DataFrame) -> dict:
    """Paper metric: violent vs non-violent (normal and fall are both non-violent)."""
    yv, pv = (g.label_id == 1).values, (g.pred == 1).values
    tp, tn = int((yv & pv).sum()), int((~yv & ~pv).sum())
    fp, fn = int((~yv & pv).sum()), int((yv & ~pv).sum())
    f1 = lambda a, b, c: 100 * 2 * a / (2 * a + b + c) if a else None
    return {"n": len(g), "acc": 100 * (tp + tn) / len(g), "f1_v": f1(tp, fp, fn), "f1_nv": f1(tn, fn, fp),
            "prec_v": 100 * tp / (tp + fp) if tp + fp else None, "rec_v": 100 * tp / (tp + fn) if tp + fn else None,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    R: dict = {}
    tb, ta = preds(RUN_B, "test"), preds(RUN_A, "test")
    assert (tb.sample_id.values == ta.sample_id.values).all()

    # ---------------------------------------------------------------- data
    m = pd.concat([pd.read_csv(ROOT / f"data/manifests/{s}.csv") for s in ("train", "val", "test", "fp_eval")])
    R["data"] = m.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0).reset_index().to_dict("records")

    # ---------------------------------------------------------------- 3-class + binary results
    R["test_report_B"] = json.loads((RUN_B / "test_report.json").read_text())
    R["test_report_A"] = json.loads((RUN_A / "test_report.json").read_text())
    R["binary"] = {}
    for tag, d in (("B", tb), ("A", ta)):
        R["binary"][tag] = {"ALL": binary(d)}
        three = d[d.dataset.isin(["rlvs", "surv", "vioperu"])]
        R["binary"][tag]["paper_datasets"] = binary(three)
        for ds, g in d.groupby("dataset"):
            R["binary"][tag][ds] = binary(g)

    # McNemar run B vs run A, 3-class correctness on the same 531 clips
    cb, ca = tb.pred.values == tb.label_id.values, ta.pred.values == ta.label_id.values
    b, c = int((cb & ~ca).sum()), int((~cb & ca).sum())
    R["mcnemar_B_vs_A"] = {"B_right_A_wrong": b, "A_right_B_wrong": c, "p": mcnemar_exact(b, c)}

    # ---------------------------------------------------------------- look-alikes + thresholds
    fb = preds(RUN_B, "fp_eval")
    sweep = []
    t_cal = float(json.loads((RUN_B / "thresholds.json").read_text())["thresholds"]["violence"])
    R["calibrated_threshold_violence_B"] = t_cal
    for t in sorted({0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, t_cal}):
        v = tb.label_id == 1
        sweep.append({"t": t, "test_recall_v": float((tb.p_violence[v] >= t).mean()),
                      "test_fa_rate": float((tb.p_violence[~v] >= t).mean()),
                      "lookalike_fa_rate": float((fb.p_violence >= t).mean())})
    R["threshold_sweep_B"] = sweep
    R["lookalike_argmax_fa_B"] = int((fb.pred != 0).sum())

    # ---------------------------------------------------------------- training curves
    hb, ha = pd.read_csv(RUN_B / "metrics.csv"), pd.read_csv(RUN_A / "metrics.csv")
    R["training_B"] = {"epochs_run": len(hb), "best_epoch": int(hb.val_macro_f1.idxmax()),
                       "best_val_macro_f1": float(hb.val_macro_f1.max()), "min_per_epoch": float(hb.epoch_min.mean()),
                       "peak_mem_gb": float(hb.peak_mem_gb.max()), "gate_first": float(hb.gate_mean.iloc[0]),
                       "gate_last": float(hb.gate_mean.iloc[-1])}
    R["training_A"] = {"epochs_run": len(ha), "best_epoch": int(ha.val_macro_f1.idxmax()),
                       "best_val_macro_f1": float(ha.val_macro_f1.max()), "gate_last": float(ha.gate_mean.iloc[-1])}

    # ---------------------------------------------------------------- streaming comparison (V1 vs V2 repo, step 6)
    s6 = ROOT.parent / "ActionDetectionV2/runs/step6/step6_report.md"
    R["step6_report"] = str(s6) if s6.exists() else None

    (ROOT / "paper/results.json").write_text(json.dumps(R, indent=1, default=float))

    # ================================================================ figures
    # Fig 1: architecture
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    ax.set_xlim(0, 128), ax.set_ylim(0, 42), ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#333",
                                    lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6)

    def arrow(x1, y1, x2, y2, **kw):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333",
                                     **kw))

    box(1, 17, 13, 8, "Video clip\n16 frames\n@15 fps", "#f2f2f2")
    box(19, 30, 18, 8, "Person-union crop\n160×160 RGB", "#e8f0fa")
    box(19, 4, 18, 8, "YOLOv8s-pose\n+ ByteTrack\n4 persons × 17 kp", "#fdf0e3")
    box(43, 30, 30, 8, "RGB branch: VideoMamba-Ti\n24 layers, d=192, spatial-first\n(Kinetics-400 init)", "#cfe0f5")
    box(43, 4, 30, 8, "Pose branch: 24 Mamba layers\nd=128, temporal-first\n(x, y, conf, dx, dy)", "#fbdcbc")
    box(79, 17, 21, 8, "GCTF at every layer\ng = σ(s)\nRGB CLS → pose CLS", "#e5e5e5")
    box(105, 17, 22, 8, "concat(CLS$_{rgb}$, CLS$_{pose}$)\nFC → normal /\nviolence / fall", "#dff0df")
    arrow(14, 22, 19, 34), arrow(14, 20, 19, 8), arrow(37, 34, 43, 34), arrow(37, 8, 43, 8)
    arrow(73, 32, 84, 25.5), arrow(86, 16.5, 73, 10), arrow(73, 37, 105, 24.5, connectionstyle="arc3,rad=-0.3")
    arrow(73, 5, 105, 17.5, connectionstyle="arc3,rad=0.3")
    ax.add_patch(FancyArrowPatch((28, 13), (28, 29), arrowstyle="-|>", mutation_scale=7, lw=0.6, ls="--",
                                 color="#777"))
    ax.text(29, 20.5, "boxes", fontsize=6, color="#555")
    plt.savefig(OUT / "fig1_architecture.png")
    plt.close()

    # Fig 2: confusion matrix (run B, 3 classes)
    cm = np.array(R["test_report_B"]["test"]["confusion"])
    fig, ax = plt.subplots(figsize=(3.2, 2.8))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] / cm[i].sum() > .5 else "k")
    ax.set_xticks(range(3), CLASSES), ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted"), ax.set_ylabel("True")
    plt.savefig(OUT / "fig2_confusion.png")
    plt.close()

    # Fig 3: per-dataset binary accuracy vs paper
    dss = ["rlvs", "surv", "vioperu"]
    names = ["RLVS", "SURV", "VioPeru"]
    x = np.arange(len(dss))
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    w = 0.26
    for k, (vals, lab, col) in enumerate((([PAPER[d] for d in dss], "FuseMamba-VD (reported)", C_PAPER),
                                          ([R["binary"]["A"][d]["acc"] for d in dss], "Ours, run A (no RLVS train)", C_A),
                                          ([R["binary"]["B"][d]["acc"] for d in dss], "Ours, run B (FuseMamba-Pose)",
                                           C_OURS))):
        bars = ax.bar(x + (k - 1) * w, vals, w, label=lab, color=col)
        for bar in bars:
            ax.text(bar.get_x() + w / 2, bar.get_height() + 0.6, f"{bar.get_height():.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, names), ax.set_ylim(60, 104), ax.set_ylabel("Binary top-1 accuracy (%)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.savefig(OUT / "fig3_per_dataset.png")
    plt.close()

    # Fig 4: training curves (run B)
    fig, ax1 = plt.subplots(figsize=(4.8, 2.5))
    ax1.plot(hb.epoch, hb.train_loss, "-o", ms=3, color="#888", label="train loss")
    ax1.set_xlabel("Epoch"), ax1.set_ylabel("Train loss")
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(hb.epoch, hb.val_macro_f1, "-s", ms=3, color=C_OURS, label="val macro-F1")
    ax2.plot(hb.epoch, hb.gate_mean, "--", color="#c0392b", label="mean GCTF gate")
    ax2.axvline(R["training_B"]["best_epoch"], color=C_OURS, lw=0.6, ls=":")
    ax2.set_ylabel("Macro-F1 / gate value"), ax2.set_ylim(0.4, 1.0)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="center right")
    plt.savefig(OUT / "fig4_training.png")
    plt.close()

    # Fig 5: violence threshold sweep
    sw = pd.DataFrame(sweep)
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    ax.plot(sw.t, 100 * sw.test_recall_v, "-o", ms=3, color=C_OURS, label="violence recall (test)")
    ax.plot(sw.t, 100 * sw.test_fa_rate, "-s", ms=3, color="#888", label="false-alarm rate (test non-violent)")
    ax.plot(sw.t, 100 * sw.lookalike_fa_rate, "-^", ms=3, color="#c0392b", label="false-alarm rate (87 look-alikes)")
    ax.set_xlabel("Violence threshold"), ax.set_ylabel("%")
    ax.legend(frameon=False, fontsize=7)
    plt.savefig(OUT / "fig5_threshold.png")
    plt.close()

    # ---------------------------------------------------------------- print summary
    print(json.dumps({k: R[k] for k in ("mcnemar_B_vs_A", "training_B", "training_A", "lookalike_argmax_fa_B")},
                     indent=1))
    for tag in ("A", "B"):
        for ds, v in R["binary"][tag].items():
            f = lambda z: "  -  " if z is None else f"{z:6.2f}"
            print(f"{tag} {ds:15s} n={v['n']:4d} acc={v['acc']:6.2f} F1V={f(v['f1_v'])} F1NV={f(v['f1_nv'])} "
                  f"P={f(v['prec_v'])} R={f(v['rec_v'])}")
    print(pd.DataFrame(sweep).round(3).to_string(index=False))
    print(m.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("figures ->", OUT)


if __name__ == "__main__":
    main()
