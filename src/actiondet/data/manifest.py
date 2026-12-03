"""Build the sample manifest: run adapters, probe videos, carve a grouped val split, write CSVs.

    python -m actiondet.data.manifest --config configs/data.yaml

Outputs in <paths.manifests>/:
    all.csv             every sample with its split (train / val / test / fp_eval)
    train.csv val.csv test.csv fp_eval.csv
    stats.txt           counts per dataset x split x label
If <manifests>/exclude.txt exists (written by dedup.py), the sample groups listed in it are dropped.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from actiondet.data.adapters import ADAPTERS, grouped_stratified_split
from actiondet.utils.common import PROJECT_ROOT, get_logger, load_config, resolve, seed_everything
from actiondet.utils.video import probe

log = get_logger("manifest")

COLUMNS = ["sample_id", "dataset", "video_id", "video_path", "label", "label_id", "split", "group",
           "start_sec", "end_sec", "crop_x0", "crop_x1", "fps", "n_frames", "width", "height", "duration"]


def _rel(p: str) -> str:
    try:
        return Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def build_manifest(cfg: dict) -> pd.DataFrame:
    seed = int(cfg["seed"])
    seed_everything(seed)
    classes = cfg["classes"]
    records = []
    for name, dcfg in cfg["datasets"].items():
        if not dcfg.get("enabled", False):
            continue
        if name not in ADAPTERS:
            raise KeyError(f"no adapter for dataset '{name}'")
        dcfg = {**dcfg, "root": str(resolve(dcfg["root"]))}
        recs = ADAPTERS[name](dcfg, seed)
        log.info("%-8s %5d samples", name, len(recs))
        records.extend(recs)
    if not records:
        raise RuntimeError("no datasets enabled / found")
    df = pd.DataFrame(records)

    unknown = set(df["label"]) - set(classes)
    if unknown:
        raise ValueError(f"labels {unknown} not in classes {classes}")
    df["label_id"] = df["label"].map({c: i for i, c in enumerate(classes)})

    # probe each unique video once
    paths = sorted(df["video_path"].unique())

    def _probe(p):
        try:
            return p, probe(p)
        except Exception as e:  # unreadable/corrupt file
            log.warning("skip unreadable %s (%s)", p, e)
            return p, None

    with ThreadPoolExecutor(8) as ex:
        infos = dict(ex.map(_probe, paths))
    df = df[df["video_path"].map(lambda p: infos[p] is not None)].copy()
    for col in ("fps", "n_frames", "width", "height", "duration"):
        df[col] = df["video_path"].map(lambda p, c=col: getattr(infos[p], c))
    crop = df["crop_x0"] >= 0
    df.loc[crop, "width"] = df.loc[crop, "crop_x1"] - df.loc[crop, "crop_x0"]
    df = df[df["n_frames"] > 0]

    # segments must lie inside the video
    seg = df["end_sec"] > 0
    df.loc[seg, "end_sec"] = df.loc[seg, ["end_sec", "duration"]].min(axis=1)
    df = df[~seg | (df["end_sec"] - df["start_sec"] > 0.2)]

    # grouped, label-stratified val split carved out of train
    train = df[df["split"] == "train"]
    g_label = train.groupby("group")["label"].agg(lambda s: s.mode().iloc[0]).to_dict()
    val_groups = grouped_stratified_split(g_label, float(cfg["split"]["val_ratio"]), seed + 1)
    df.loc[(df["split"] == "train") & df["group"].isin(val_groups), "split"] = "val"

    df["video_path"] = df["video_path"].map(_rel)
    df = df.sort_values(["dataset", "video_id", "start_sec"])
    seg_idx = df.groupby(["dataset", "video_id"]).cumcount()
    df["sample_id"] = df["dataset"] + "/" + df["video_id"] + "#" + seg_idx.astype(str)
    df = df[COLUMNS].sort_values(["dataset", "split", "video_id", "start_sec"]).reset_index(drop=True)
    check_no_leakage(df)
    unfiltered = df.copy()

    # exclusions from the duplicate check (test-side groups only, so train/val are unaffected)
    excl_file = resolve(cfg["paths"]["manifests"]) / "exclude.txt"
    if excl_file.exists():
        excl = {ln.strip() for ln in excl_file.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
        before = len(df)
        df = df[~df["group"].isin(excl)].reset_index(drop=True)
        log.info("excluded %d samples listed in %s", before - len(df), excl_file)
    df.attrs["unfiltered"] = unfiltered  # written as all_unfiltered.csv; dedup.py works from it
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """A group (source video / subject) and a video file may only ever appear in one split."""
    for key in ("group", "video_path"):
        n = df.groupby(key)["split"].nunique()
        bad = n[n > 1]
        if len(bad):
            raise AssertionError(f"leakage: {len(bad)} {key}s appear in several splits, e.g. {list(bad.index[:3])}")


def write_manifest(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "all.csv", index=False)
    if "unfiltered" in df.attrs:
        df.attrs["unfiltered"].to_csv(out_dir / "all_unfiltered.csv", index=False)
    for split in ("train", "val", "test", "fp_eval"):
        df[df["split"] == split].to_csv(out_dir / f"{split}.csv", index=False)
    stats = df.pivot_table(index=["dataset", "split"], columns="label", values="sample_id",
                           aggfunc="count", fill_value=0)
    totals = df.pivot_table(index="split", columns="label", values="sample_id", aggfunc="count", fill_value=0)
    text = f"{stats}\n\nTOTAL\n{totals}\n"
    (out_dir / "stats.txt").write_text(text)
    log.info("wrote manifests to %s\n%s", out_dir, text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = build_manifest(cfg)
    write_manifest(df, resolve(cfg["paths"]["manifests"]))


if __name__ == "__main__":
    main()
