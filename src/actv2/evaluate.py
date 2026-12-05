"""Step 6: streaming evaluation - the model runs along each video like on a live camera, and alarms are scored
against the labelled time spans.

    .venv\\Scripts\\python.exe -u -m actv2.evaluate [--config configs/eval.yaml]
1. V2 streams: a decision every `stride_sec` on every val / test / fp_eval video (from the stored poses), with
   the class probabilities and V1's pose gates (violence: >= 2 people close; fall: upright -> lying).
2. Alarm = probability >= threshold (+ gate) for `confirm` decisions in a row, then `cooldown_sec` quiet.
3. Calibration on val: per class the (threshold, confirm) with ZERO false alarms on val and the best event recall
   (ties: lower delay).
4. Scoring: event recall, detection delay (alarm time - event start), false alarms per hour of normal footage.
5. V1 comparison on the same test videos, when <out>/v1_stream_test.csv exists (scripts/v1_stream.py).
Outputs in <out>/: v2_stream_{split}.csv, calibration.csv, thresholds.json, step6_report.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from actv2.data.pose import pose_file
from actv2.data.windows import window_from_pose
from actv2.models.skeleton import build_model
from actv2.rules import Rules
from actv2.utils.common import get_logger, load_config, resolve

log = get_logger("evaluate")
EVENTS = ("violence", "fall")


# ---------------------------------------------------------------------------------------------- V2 streams
def load_v2(run_dir: Path, dev):
    ck = torch.load(run_dir / "best.pt", map_location=dev, weights_only=False)
    mc = ck["config"]
    model = build_model(mc["model"], len(ck["classes"]), int(mc["window"]["frames"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model, mc, ck["classes"]


def stream_video(z: dict, wc: dict, rcfg: dict, stride: float):
    """Decision times (window end), windows and pose gates for one video, range by range (fresh rules per range)."""
    T, fps = int(wc["frames"]), float(wc["fps"])
    win = T / fps
    wh = np.asarray(z["wh"], np.float32)
    scale4 = np.array([wh[0], wh[1], wh[0], wh[1], 1.0], np.float32)
    times, wins, vg, fg, dg = [], [], [], [], []
    for r in np.unique(z["range_id"]):
        idx = np.nonzero(z["range_id"] == r)[0]
        t = z["t"][idx]
        if len(t) == 0 or t[-1] - t[0] < win:
            continue
        rules = Rules({**rcfg, "_frame_wh": tuple(wh)})
        boxes_px = z["boxes"][idx].astype(np.float32) * scale4
        kpts_px = z["kpts"][idx].astype(np.float32)
        kpts_px[..., :2] *= wh
        j = 0
        for d in np.arange(t[0] + win, t[-1] + 1e-6, stride):
            while j < len(t) and t[j] <= d + 1e-6:
                rules.update(float(t[j]), boxes_px[j], kpts_px[j], z["ids"][idx][j])
                j += 1
            in_win = (t > d - win) & (t <= d + 1e-6)
            times.append(float(d))
            wins.append(window_from_pose(z, float(d - win + 0.5 / fps), wc))
            vg.append(bool(rules.violence_gate([b for b in boxes_px[in_win]])))
            fg.append(bool(rules.fall_gate(float(t[j - 1]))))
            dg.append(bool(rules.fall_drop_gate(float(t[j - 1]))))
    return times, wins, vg, fg, dg


@torch.no_grad()
def v2_streams(model, mc, classes, df: pd.DataFrame, pose_root: Path, rcfg: dict, stride: float, dev) -> pd.DataFrame:
    rows = []
    vids = df.groupby(["dataset", "video_id"], sort=True)
    for n, ((ds, vid), _) in enumerate(vids):
        f = pose_file(pose_root, ds, vid)
        if not f.exists():
            continue
        with np.load(f) as zf:
            z = {k: zf[k] for k in ("t", "kpts", "boxes", "ids", "range_id", "wh")}
        times, wins, vg, fg, dg = stream_video(z, mc["window"], rcfg, stride)
        if not times:
            continue
        probs = []
        for i in range(0, len(wins), 512):
            x = torch.from_numpy(np.stack([w[0] for w in wins[i:i + 512]])).to(dev)
            m = torch.from_numpy(np.stack([w[1] for w in wins[i:i + 512]])).to(dev)
            probs.append(torch.softmax(model(x, m).float(), 1).cpu().numpy())
        p = np.concatenate(probs)
        t = pd.DataFrame({"dataset": ds, "video_id": vid, "t": times, "gate_violence": vg, "gate_fall": fg,
                          "gate_fall_drop": dg})
        for c, name in enumerate(classes):
            t[f"p_{name}"] = p[:, c]
        rows.append(t)
        if (n + 1) % 200 == 0:
            log.info("  %d / %d videos", n + 1, len(vids))
    cols = ["dataset", "video_id", "t", "gate_violence", "gate_fall", "gate_fall_drop"] + [f"p_{c}" for c in classes]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


# ---------------------------------------------------------------------------------------------- scoring
def ground_truth(df: pd.DataFrame, gap: float = 0.6) -> pd.DataFrame:
    """Labelled spans per video; consecutive chunks of the same label are merged into one span (= one event)."""
    out = []
    for (ds, vid), g in df.sort_values("start_sec").groupby(["dataset", "video_id"], sort=False):
        cur = None
        for r in g.itertuples():
            if cur and cur["label"] == r.label and r.start_sec - cur["end"] <= gap:
                cur["end"] = max(cur["end"], r.end_sec)
            else:
                if cur:
                    out.append(cur)
                cur = {"dataset": ds, "video_id": vid, "label": r.label, "start": r.start_sec, "end": r.end_sec}
        out.append(cur)
    return pd.DataFrame(out)


def gate_column(event: str, gates) -> str | None:
    """gates: 'none' / False, 'pose' / True (V1's pose check), 'drop' (fast hip drop, falls only)."""
    g = {True: "pose", False: "none", None: "none"}.get(gates, gates)
    return {"none": None, "pose": f"gate_{event}", "drop": f"gate_{event}_drop"}[g]


def alarms(stream: pd.DataFrame, event: str, thr: float, confirm: int, cooldown: float, gates: bool) -> pd.DataFrame:
    """Alarm times per video: `confirm` positive decisions in a row, at most one per `cooldown` seconds."""
    stream = stream.sort_values(["dataset", "video_id", "t"], kind="stable")
    pos = (stream[f"p_{event}"].to_numpy() >= thr)
    col = gate_column(event, gates)
    if col is not None:
        pos &= stream[col].to_numpy().astype(bool) if col in stream else False
    out = []
    vid_codes = stream["video_id"].to_numpy()
    ds_codes = stream["dataset"].to_numpy()
    t_all = stream["t"].to_numpy()
    start = 0
    n = len(stream)
    while start < n:
        end = start
        while end < n and vid_codes[end] == vid_codes[start] and ds_codes[end] == ds_codes[start]:
            end += 1
        count, last = 0, -1e9
        for i in range(start, end):
            count = count + 1 if pos[i] else 0
            if count >= confirm and t_all[i] - last >= cooldown:
                last = t_all[i]
                out.append((ds_codes[i], vid_codes[i], t_all[i]))
        start = end
    return pd.DataFrame(out, columns=["dataset", "video_id", "t"])


def score(stream: pd.DataFrame, gt: pd.DataFrame, event: str, thr: float, confirm: int, cooldown: float,
          gates: bool, grace: float) -> pd.DataFrame:
    """Per dataset: events, detected, recall, median delay, false alarms (in normal spans), normal hours."""
    al = alarms(stream, event, thr, confirm, cooldown, gates)
    covered = stream.groupby(["dataset", "video_id"]).size().index
    g = gt.set_index(["dataset", "video_id"])
    g = g[g.index.isin(covered)].reset_index()
    al_by = {k: v["t"].to_numpy() for k, v in al.groupby(["dataset", "video_id"])}
    rows = []
    for r in g.itertuples():
        ts = al_by.get((r.dataset, r.video_id), np.zeros(0))
        if r.label == event:
            hit = ts[(ts >= r.start) & (ts <= r.end + grace)]
            rows.append({"dataset": r.dataset, "event": 1, "detected": int(len(hit) > 0),
                         "delay": float(hit[0] - r.start) if len(hit) else np.nan, "fa": 0, "normal_h": 0.0})
        elif r.label == "normal":
            ev = g[(g.dataset == r.dataset) & (g.video_id == r.video_id) & (g.label == event)]
            inside = (ts >= r.start) & (ts <= r.end)
            for e in ev.itertuples():        # alarms in the grace period right after an event are not false
                inside &= ~((ts >= e.start) & (ts <= e.end + grace))
            rows.append({"dataset": r.dataset, "event": 0, "detected": 0, "delay": np.nan, "fa": int(inside.sum()),
                         "normal_h": (r.end - r.start) / 3600})
    if not rows:
        return pd.DataFrame()
    x = pd.DataFrame(rows)

    def agg(d: pd.DataFrame, name: str) -> dict:
        ev = d[d.event == 1]
        nh = d["normal_h"].sum()
        return {"dataset": name, "events": len(ev), "detected": int(ev.detected.sum()),
                "recall": ev.detected.mean() if len(ev) else np.nan,
                "delay_median_s": ev.delay.median() if ev.delay.notna().any() else np.nan,
                "false_alarms": int(d.fa.sum()), "normal_hours": nh,
                "fa_per_hour": d.fa.sum() / nh if nh > 0 else np.nan}

    res = [agg(d, ds) for ds, d in x.groupby("dataset")] + [agg(x, "ALL")]
    return pd.DataFrame(res)


def calibrate(stream: pd.DataFrame, gt: pd.DataFrame, ac: dict, grace: float) -> tuple[dict, pd.DataFrame]:
    rows = []
    for e in EVENTS:
        for g in ac["gate_options"]:
            col = gate_column(e, g)
            if col is not None and col not in stream:
                continue
            for c in ac["confirm_grid"]:
                for t in ac["threshold_grid"]:
                    s = score(stream, gt, e, t, c, ac["cooldown_sec"], g, grace).iloc[-1]
                    rows.append({"event": e, "gates": g, "threshold": t, "confirm": c, "recall": s.recall,
                                 "delay_median_s": s.delay_median_s, "false_alarms": s.false_alarms})
    cal = pd.DataFrame(rows)
    best = {}
    for e in EVENTS:
        ok = cal[(cal.event == e) & (cal.false_alarms == 0)].sort_values(["recall", "delay_median_s"],
                                                                        ascending=[False, True])
        if len(ok) == 0:
            ok = cal[cal.event == e].sort_values(["false_alarms", "recall"], ascending=[True, False])
        b = ok.iloc[0]
        best[e] = {"threshold": float(b.threshold), "confirm": int(b.confirm), "gates": str(b.gates)}
    return best, cal


def fmt(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/eval.yaml")
    ap.add_argument("--pose-root", default=None)
    ap.add_argument("--manifests", default=None)
    ap.add_argument("--force", action="store_true", help="recompute the V2 streams")
    ap.add_argument("--datasets", nargs="+", default=None, help="only these datasets (smoke test)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    ec = load_config(resolve(args.config))
    dev = torch.device(args.device)
    out = resolve(args.out or ec["out"])
    out.mkdir(parents=True, exist_ok=True)
    model, mc, classes = load_v2(resolve(ec["run"]), dev)
    dc = load_config(resolve(mc["data_config"]))
    pose_root = resolve(args.pose_root or dc["paths"]["pose"])
    df = pd.read_csv(resolve(args.manifests or dc["paths"]["manifests"]) / "all.csv")
    for ds_name, lab in mc.get("exclude") or []:
        df = df[~((df.dataset == ds_name) & (df.label == lab))]
    if args.datasets:
        df = df[df.dataset.isin(args.datasets)]
    grace, ac, stride = float(ec["stream"]["event_grace_sec"]), ec["alarm"], float(ec["stream"]["stride_sec"])

    streams, gts = {}, {}
    for s in ("val", "test", "fp_eval"):
        f = out / f"v2_stream_{s}.csv"
        part = df[df.split == s]
        if f.exists() and not args.force:
            streams[s] = pd.read_csv(f)
        else:
            log.info("V2 stream %s: %d videos", s, part.groupby(["dataset", "video_id"]).ngroups)
            streams[s] = v2_streams(model, mc, classes, part, pose_root, ec["rules"], stride, dev)
            streams[s].to_csv(f, index=False)
        gts[s] = ground_truth(part)

    cd = ec.get("calibrate_datasets")
    sv = streams["val"] if not cd else streams["val"][streams["val"].dataset.isin(cd)]
    gv = gts["val"] if not cd else gts["val"][gts["val"].dataset.isin(cd)]
    best, cal = calibrate(sv, gv, ac, grace)
    cal.to_csv(out / "calibration.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps(best, indent=2))
    log.info("V2 calibrated (zero false alarms on val): %s", best)

    L = ["# Step 6 - streaming evaluation (V2 SkelFormer vs V1 FuseMamba-Pose)", "",
         f"V2 decides every {stride} s from a {int(mc['window']['frames']) / float(mc['window']['fps']):.1f} s window; "
         "an alarm needs the probability above the threshold, the pose check, and `confirm` decisions in a row "
         f"(cooldown {ac['cooldown_sec']} s). Delay = alarm time - labelled event start. False alarms are counted "
         "in normal footage only.", "",
         f"V2 calibrated on val of {', '.join(cd) if cd else 'all datasets'} (zero false alarms, best recall): " +
         ", ".join(f"{e} threshold {b['threshold']} x {b['confirm']} in a row, gate {b['gates']}"
                   for e, b in best.items()), ""]

    test = streams["test"]
    v1f = out / "v1_stream_test.csv"
    v1 = pd.read_csv(v1f) if v1f.exists() else None
    comp = ec["compare_datasets"]
    for e in EVENTS:
        L += [f"## {e.upper()}", ""]
        v2_all = score(test, gts["test"], e, best[e]["threshold"], best[e]["confirm"], ac["cooldown_sec"],
                       best[e]["gates"], grace)
        L += ["### V2, all test datasets", "", fmt(v2_all), ""]
        if v1 is not None:
            tc = test[test.dataset.isin(comp)]
            v1c = v1[v1.dataset.isin(comp)]
            keys = set(map(tuple, v1c[["dataset", "video_id"]].drop_duplicates().to_numpy()))
            tc = tc[[k in keys for k in zip(tc.dataset, tc.video_id)]]
            r2 = score(tc, gts["test"], e, best[e]["threshold"], best[e]["confirm"], ac["cooldown_sec"],
                       best[e]["gates"], grace)
            r1 = score(v1c, gts["test"], e, ec["v1"]["thresholds"][e], ec["v1"]["confirm"][e], ac["cooldown_sec"],
                       "pose", grace)
            both = pd.concat([r1.assign(model="V1"), r2.assign(model="V2")]).sort_values(["dataset", "model"])
            both = both[["dataset", "model"] + [c for c in both.columns if c not in ("dataset", "model")]]
            both = both[both.events.gt(0) | both.normal_hours.gt(0)]
            L += ["### V1 vs V2 on the same test videos", "", fmt(both), ""]
    fp = streams.get("fp_eval")
    if fp is not None and len(fp):
        a = alarms(fp, "violence", best["violence"]["threshold"], best["violence"]["confirm"], ac["cooldown_sec"],
                   best["violence"]["gates"])
        L += [f"## VioPeru look-alikes (fp_eval, {fp.video_id.nunique()} videos): V2 violence alarms {len(a)}", ""]
        if v1 is not None:
            v1fp = pd.read_csv(out / "v1_stream_fp_eval.csv") if (out / "v1_stream_fp_eval.csv").exists() else None
            if v1fp is not None:
                a1 = alarms(v1fp, "violence", ec["v1"]["thresholds"]["violence"], ec["v1"]["confirm"]["violence"],
                            ac["cooldown_sec"], "pose")
                L += [f"V1 violence alarms on the same videos: {len(a1)}", ""]
    (out / "step6_report.md").write_text("\n".join(L))
    log.info("report -> %s\n%s", out / "step6_report.md", "\n".join(L))


if __name__ == "__main__":
    main()
