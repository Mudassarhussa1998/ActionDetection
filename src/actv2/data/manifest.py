"""Step 3a: build the sample manifest for all enabled datasets.

    python -m actv2.data.manifest [--config configs/data.yaml]

Each row is a labelled time segment of one video (normal / violence / fall) with a leakage-safe split
(train / val / test / fp_eval). Long segments are cut into chunks of `manifest.chunk_sec` and at most
`manifest.max_chunks_per_segment` chunks are kept per segment (seeded), so very long videos (UBI-Fights)
do not dominate training or the pose-extraction time.

Outputs in <paths.manifests>/: all.csv, train.csv, val.csv, test.csv, fp_eval.csv, stats.txt
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from actv2.data.adapters import ADAPTERS, grouped_stratified_split
from actv2.utils.common import get_logger, load_config, resolve, seed_everything
from actv2.utils.video import probe

log = get_logger("manifest")
COLUMNS = ["sample_id", "dataset", "video_id", "video_path", "label", "label_id", "split", "group",
           "start_sec", "end_sec", "crop_x0", "crop_x1", "fps", "n_frames", "width", "height", "duration"]


def dataset_root(cfg: dict, root: str) -> Path:
    if root.startswith("shared:"):
        return resolve(cfg["paths"]["shared_raw"]) / root.split(":", 1)[1]
    return resolve(cfg["paths"]["raw"]) / root


def collect(cfg: dict) -> pd.DataFrame:
    seed = int(cfg["seed"])
    recs = []
    for name, d in cfg["datasets"].items():
        if not d.get("enabled", False):
            continue
        dcfg = {**d, "root": str(dataset_root(cfg, d["root"]))}
        r = ADAPTERS[name](dcfg, seed)
        log.info("%-10s %6d segments", name, len(r))
        recs += r
    if not recs:
        raise RuntimeError("no datasets enabled")
    return pd.DataFrame(recs)


def add_probe(df: pd.DataFrame, threads: int = 8) -> pd.DataFrame:
    paths = sorted(df["video_path"].unique())

    def one(p):
        try:
            return p, probe(p)
        except Exception as e:  # noqa: BLE001
            log.warning("unreadable, skipped: %s (%s)", p, e)
            return p, None

    with ThreadPoolExecutor(threads) as ex:
        info = dict(ex.map(one, paths))
    df = df[df["video_path"].map(lambda p: info[p] is not None and info[p].n_frames > 0)].copy()
    for c in ("fps", "n_frames", "width", "height", "duration"):
        df[c] = df["video_path"].map(lambda p, c=c: getattr(info[p], c))
    crop = df["crop_x0"] >= 0
    df.loc[crop, "width"] = df.loc[crop, "crop_x1"] - df.loc[crop, "crop_x0"]
    whole = df["end_sec"] < 0
    df.loc[whole, "start_sec"] = 0.0
    df.loc[whole, "end_sec"] = df.loc[whole, "duration"]
    df["end_sec"] = df[["end_sec", "duration"]].min(axis=1)
    df["start_sec"] = df["start_sec"].clip(lower=0)
    return df[df["end_sec"] - df["start_sec"] >= float(0.4)]


def carve_val(df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    """Per dataset, move a stratified part of train to val. Grouped by `group` when a dataset has many groups,
    by video when it has few (subject / scene splits), so val never takes a whole subject."""
    rank = {"normal": 0, "violence": 1, "fall": 2}
    for name, part in df[df["split"] == "train"].groupby("dataset"):
        key = "group" if part["group"].nunique() >= 10 else "video_id"
        lab = part.groupby(key)["label"].agg(lambda s: max(s, key=rank.get))
        held = grouped_stratified_split(lab.to_dict(), ratio, seed + 1)
        df.loc[(df["split"] == "train") & (df["dataset"] == name) & df[key].isin(held), "split"] = "val"
    return df


def chunk(df: pd.DataFrame, chunk_sec: float, max_chunks: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in df.to_dict("records"):
        length = r["end_sec"] - r["start_sec"]
        if length <= 1.5 * chunk_sec:
            rows.append(r)
            continue
        n = int(length // chunk_sec)
        starts = r["start_sec"] + np.arange(n) * chunk_sec
        if n > max_chunks:
            starts = np.sort(rng.choice(starts, max_chunks, replace=False))
        for s in starts:
            rows.append({**r, "start_sec": float(s), "end_sec": float(min(r["end_sec"], s + chunk_sec))})
    return pd.DataFrame(rows)


def check_no_leakage(df: pd.DataFrame) -> None:
    """A video file may appear in one split only; a group may not be in test and in train/val."""
    n = df.groupby("video_path")["split"].nunique()
    if (n > 1).any():
        raise AssertionError(f"leakage: videos in several splits, e.g. {list(n[n > 1].index[:3])}")
    side = df.assign(t=df["split"].isin(["test", "fp_eval"])).groupby("group")["t"].nunique()
    if (side > 1).any():
        raise AssertionError(f"leakage: groups in test and train/val, e.g. {list(side[side > 1].index[:3])}")


def build_manifest(cfg: dict) -> pd.DataFrame:
    seed = int(cfg["seed"])
    seed_everything(seed)
    mc = cfg.get("manifest", {})
    df = add_probe(collect(cfg), int(mc.get("probe_threads", 8)))
    df = carve_val(df, float(mc.get("val_ratio", 0.1)), seed)
    df = chunk(df, float(mc.get("chunk_sec", 10)), int(mc.get("max_chunks_per_segment", 6)), seed)
    df["label_id"] = df["label"].map({c: i for i, c in enumerate(cfg["classes"])})
    df = df.sort_values(["dataset", "video_id", "start_sec"]).reset_index(drop=True)
    df["sample_id"] = df["dataset"] + "/" + df["video_id"] + "#" + df.groupby(["dataset", "video_id"]).cumcount().astype(str)
    df = df[COLUMNS]
    check_no_leakage(df)
    return df


def write_manifest(df: pd.DataFrame, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all.csv", index=False)
    for s in ("train", "val", "test", "fp_eval"):
        df[df["split"] == s].to_csv(out / f"{s}.csv", index=False)
    seg = df.assign(hours=(df["end_sec"] - df["start_sec"]) / 3600)
    counts = seg.pivot_table(index=["dataset", "split"], columns="label", values="sample_id", aggfunc="count", fill_value=0)
    totals = seg.pivot_table(index="split", columns="label", values="sample_id", aggfunc="count", fill_value=0)
    hours = seg.groupby("dataset")["hours"].sum().round(2)
    text = (f"SEGMENTS per dataset x split x label\n{counts}\n\nTOTAL segments\n{totals}\n\n"
            f"HOURS of video to run pose on (segments only)\n{hours}\nall: {hours.sum():.2f} h\n")
    (out / "stats.txt").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    df = build_manifest(cfg)
    print(write_manifest(df, resolve(cfg["paths"]["manifests"])))


if __name__ == "__main__":
    main()
