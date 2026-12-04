"""Real-time detector: webcam / RTSP / video file / folder -> annotated video + alert log.

    python -m actiondet.realtime --source 0                                   # webcam
    python -m actiondet.realtime --source rtsp://user:pass@cam/stream         # IP camera
    python -m actiondet.realtime --source my_room.mp4 --show                  # file (written next to runs/realtime)
    python -m actiondet.realtime --source recordings/                         # every video in a folder + summary

Pipeline per frame (resampled to clip fps, 15): YOLOv8-pose + ByteTrack -> rolling 2-second window ->
every `infer_every` frames the FuseMamba-Pose model gives p(normal, violence, fall) for the window.
An alert needs ALL of:
  * model probability above the calibrated threshold (runs/<run>/thresholds.json, zero false alarms on val+fp_eval)
  * a pose check: violence -> >= 2 people close together; fall -> a person went from upright to lying
  * `confirm` consecutive positive windows (removes one-off glitches)
Running and loitering are rules on the tracks (speed in body heights / s, time in view / in a zone).
Files are processed frame by frame (deterministic). Live sources run the model in a background thread so the
video never stalls; the newest window is classified whenever the model is free.

Outputs (runs/realtime/): <name>_annotated.mp4, <name>_alerts.csv, summary.csv (folder mode).
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from actiondet.data.dataset import ClipOps
from actiondet.data.frames import resize_short
from actiondet.data.pose import frame_result_to_arrays
from actiondet.evaluate import load_run
from actiondet.rules import Confirmer, Rules
from actiondet.utils.common import get_logger, resolve
from actiondet.utils.video import list_videos

log = get_logger("realtime")
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
EVENT_COLORS = {"violence": (0, 0, 255), "fall": (0, 140, 255), "running": (255, 160, 0), "loitering": (200, 0, 200)}


class Classifier:
    """Wraps the trained model. sync: call directly. async: background thread, newest window wins."""

    def __init__(self, model, device, asynchronous: bool):
        self.model, self.device = model, device
        self.latency = deque(maxlen=20)
        self.result: tuple[int, np.ndarray] | None = None
        self.asynchronous = asynchronous
        if asynchronous:
            self.q: queue.Queue = queue.Queue(maxsize=1)
            threading.Thread(target=self._loop, daemon=True).start()

    @torch.no_grad()
    def _run(self, inputs: dict) -> np.ndarray:
        t0 = time.perf_counter()
        logits = self.model(video=inputs["video"][None].to(self.device), pose=inputs["pose"][None].to(self.device),
                            pose_mask=inputs["pose_mask"][None].to(self.device))
        p = torch.softmax(logits.float(), 1)[0].cpu().numpy()
        self.latency.append(time.perf_counter() - t0)
        return p

    def _loop(self):
        while True:
            k, inputs = self.q.get()
            self.result = (k, self._run(inputs))

    def busy(self) -> bool:
        return self.asynchronous and self.q.full()

    def submit(self, k: int, inputs: dict) -> None:
        if self.asynchronous:
            try:
                self.q.put_nowait((k, inputs))
            except queue.Full:
                pass
        else:
            self.result = (k, self._run(inputs))


class Detector:
    def __init__(self, rcfg: dict, device: torch.device, asynchronous: bool):
        self.rc = rcfg
        run_dir = resolve(rcfg["run"])
        model, cfg, self.data_cfg = load_run(run_dir, device)
        self.classes = self.data_cfg["classes"]
        self.ops = ClipOps(self.data_cfg["clip"])
        self.span = (self.ops.T - 1) * self.ops.stride + 1
        self.fps = float(self.data_cfg["frames"]["max_fps"])
        self.short = int(self.data_cfg["frames"]["short_side"])
        self.thr = self._thresholds(run_dir)
        log.info("alert thresholds %s", self.thr)
        from ultralytics import YOLO
        pc = self.data_cfg["pose"]
        self.pc = pc
        self.yolo = YOLO(pc["model"])
        self.yolo_device = rcfg.get("pose_device", {"cuda": 0, "mps": "mps"}.get(device.type, "cpu"))
        self.clf = Classifier(model, device, asynchronous)

    def _thresholds(self, run_dir: Path) -> dict:
        thr = {"violence": 0.8, "fall": 0.8}
        f = run_dir / "thresholds.json"
        if f.exists():
            thr.update(json.loads(f.read_text())["thresholds"])
        else:
            log.warning("no %s (run `python -m actiondet.evaluate` first); using defaults", f)
        for k, v in (self.rc.get("thresholds") or {}).items():
            if v is not None:
                thr[k] = float(v)
        return thr

    # ------------------------------------------------------------------ one video / stream
    def process(self, source, out_dir: Path, name: str, show: bool, live: bool) -> dict:
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {source}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if src_fps <= 1 or src_fps > 240:
            src_fps = 30.0
        P = int(self.pc["max_persons"])
        buf = deque(maxlen=self.span)
        rules = Rules(self.rc["rules"])
        conf = Confirmer({"violence": int(self.rc["confirm"]["violence"]), "fall": int(self.rc["confirm"]["fall"])},
                         float(self.rc["confirm"]["cooldown_sec"]))
        conf_tracks = {"running": set(), "loitering": set()}
        writer, alerts_f = None, open(out_dir / f"{name}_alerts.csv", "w", newline="")
        aw = csv.writer(alerts_f)
        aw.writerow(["time_sec", "frame", "event", "score", "persons"])
        counts = {e: 0 for e in EVENT_COLORS}
        probs, last_res_k = None, -1
        i_src, k, t_start, last_keep = -1, 0, time.time(), -1e9
        loop_times = deque(maxlen=30)
        infer_every = int(self.rc["infer_every"])
        fails = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if live and fails < 100:   # cameras often return empty frames while warming up
                        time.sleep(0.05)
                        continue
                    if live:
                        log.error("camera returned no frames (is another app using it? try --source 1)")
                    break
                fails = 0
                i_src += 1
                now = time.time()
                if live:  # keep frames by wall clock
                    if now - last_keep < 0.95 / self.fps:
                        continue
                    last_keep, t = now, now - t_start
                else:     # keep frame k at source index round(k * src_fps / fps), as in training
                    if i_src != int(round(k * max(1.0, src_fps / self.fps))):
                        continue
                    t = k / self.fps
                tl0 = time.perf_counter()
                h, w = frame.shape[:2]
                rules.c["_frame_wh"] = (w, h)
                res = self.yolo.track(frame, persist=k > 0, tracker=self.pc["tracker"], conf=float(self.pc["conf"]),
                                      imgsz=int(self.pc["imgsz"]), device=self.yolo_device, verbose=False)[0]
                kp, bx, ids = frame_result_to_arrays(res, P, w, h)
                small = resize_short(frame, self.short)[:, :, ::-1]
                buf.append((small, kp, bx, ids))
                scale = np.array([w, h], np.float32)
                bx_px = bx.copy()
                bx_px[:, :4] *= np.concatenate([scale, scale])
                kp_px = kp.copy()
                kp_px[..., :2] *= scale
                rules.update(t, bx_px, kp_px, ids)

                # ---- model on the latest window
                if len(buf) == self.span and k % infer_every == 0 and not self.clf.busy():
                    win = list(buf)[:: self.ops.stride]
                    inputs = self.ops.build_eval_inputs([f[0] for f in win], np.stack([f[1] for f in win]),
                                                        np.stack([f[2] for f in win]), np.stack([f[3] for f in win]))
                    self.clf.submit(k, inputs)
                fired = []
                if self.clf.result is not None and self.clf.result[0] != last_res_k:
                    last_res_k, probs = self.clf.result
                    p = dict(zip(self.classes, probs))
                    window_boxes = [f[2] * np.array([w, h, w, h, 1], np.float32) for f in buf]
                    fall_ids = rules.fall_gate(t)
                    positive = {
                        "violence": p["violence"] >= self.thr["violence"] and rules.violence_gate(window_boxes),
                        "fall": (p["fall"] >= self.thr["fall"] or self.rc.get("fall_pose_only", False)) and bool(fall_ids),
                    }
                    fired = conf.step(t, positive)
                    for e in fired:
                        counts[e] += 1
                        aw.writerow([f"{t:.2f}", k, e, f"{p[e]:.3f}",
                                     " ".join(map(str, fall_ids)) if e == "fall" else len(rules.visible(t))])
                # ---- running / loitering (per person, alert once per track)
                for e, tag in (("running", "RUNNING"), ("loitering", "LOITERING")):
                    for tr in rules.visible(t):
                        if tag in tr.tags and tr.tid not in conf_tracks[e]:
                            conf_tracks[e].add(tr.tid)
                            counts[e] += 1
                            fired.append(e)
                            aw.writerow([f"{t:.2f}", k, e, "", tr.tid])
                for e in fired:
                    log.info("[%s] %7.2fs ALERT %s", name, t, e.upper())

                loop_times.append(time.perf_counter() - tl0)
                vis = self.draw(frame, bx_px, kp_px, ids, rules, probs, conf, t, loop_times)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / f"{name}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             self.fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
                if show:
                    cv2.imshow("ActionDetection (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                k += 1
        finally:
            cap.release()
            if writer:
                writer.release()
            alerts_f.close()
            if show:
                cv2.destroyAllWindows()
        proc_fps = 1.0 / max(1e-6, float(np.mean(loop_times))) if loop_times else 0.0
        lat = float(np.mean(self.clf.latency)) * 1000 if self.clf.latency else float("nan")
        log.info("[%s] %d frames | %.1f fps (pose+rules+drawing) | model %.0f ms per window | alerts %s",
                 name, k, proc_fps, lat, counts)
        return {"video": name, "frames": k, "fps": round(proc_fps, 1), "model_ms": None if np.isnan(lat) else round(lat), **counts}

    # ------------------------------------------------------------------ overlay
    def draw(self, frame, bx, kp, ids, rules: Rules, probs, conf: Confirmer, t: float, loop_times) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]
        th = max(1, round(min(h, w) / 360))
        tags_by_id = {tr.tid: tr.tags for tr in rules.visible(t)}
        for b, k, tid in zip(bx, kp, ids):
            if b[4] <= 0:
                continue
            tags = tags_by_id.get(int(tid), set())
            col = (0, 0, 255) if "DOWN" in tags else (255, 160, 0) if "RUNNING" in tags else (0, 200, 0)
            x1, y1, x2, y2 = map(int, b[:4])
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, th)
            label = f"id {tid}" + ("".join(f" {g}" for g in sorted(tags)) if tags else "")
            cv2.putText(vis, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * th, col, th)
            for a, c in SKELETON:
                if k[a, 2] > 0.3 and k[c, 2] > 0.3:
                    cv2.line(vis, tuple(map(int, k[a, :2])), tuple(map(int, k[c, :2])), (255, 255, 0), th)
        # status bar
        bar_h = 26 * th
        cv2.rectangle(vis, (0, 0), (w, bar_h), (0, 0, 0), -1)
        txt = "warming up..." if probs is None else "  ".join(f"{c} {p:.2f}" for c, p in zip(self.classes, probs))
        fps = 1.0 / max(1e-6, float(np.mean(loop_times))) if loop_times else 0.0
        cv2.putText(vis, f"{txt}   | {fps:.0f} fps", (6, 18 * th), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th,
                    (255, 255, 255), th)
        active = [e for e in ("violence", "fall") if conf.active(e)]
        active += [e for e, tag in (("running", "RUNNING"), ("loitering", "LOITERING"))
                   if any(tag in g for g in tags_by_id.values())]
        if active:
            col = EVENT_COLORS[active[0]]
            cv2.rectangle(vis, (0, 0), (w - 1, h - 1), col, 6 * th)
            cv2.putText(vis, "ALERT: " + ", ".join(a.upper() for a in active), (10, bar_h + 30 * th),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * th, col, 2 * th)
        return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="webcam index, rtsp/http URL, video file or folder of videos")
    ap.add_argument("--config", default="configs/realtime.yaml")
    ap.add_argument("--run", default=None, help="override `run:` (training output dir)")
    ap.add_argument("--out", default="runs/realtime")
    ap.add_argument("--show", action="store_true", help="show a live window (q quits)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    args = ap.parse_args()
    rcfg = yaml.safe_load(resolve(args.config).read_text())
    if args.run:
        rcfg["run"] = args.run
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = args.source
    is_live = src.isdigit() or "://" in src
    det = Detector(rcfg, device, asynchronous=is_live)
    if not is_live and Path(src).is_dir():
        rows = []
        for v in list_videos(Path(src)):
            rel = v.relative_to(src)
            name = "_".join(rel.with_suffix("").parts)
            row = det.process(v, out_dir, name, args.show, live=False)
            row["folder"] = rel.parts[0] if len(rel.parts) > 1 else ""
            rows.append(row)
        with open(out_dir / "summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print_summary(rows)
    else:
        name = "live" if is_live else Path(src).stem
        det.process(src, out_dir, name, args.show, live=is_live)
    log.info("outputs in %s", out_dir)


def print_summary(rows: list[dict]) -> None:
    """Folder mode: if videos sit in sub-folders named normal / violence / fall, report false alarms and misses."""
    print(f"\n{'video':40s} {'violence':>8s} {'fall':>5s} {'running':>7s} {'loiter':>6s}")
    for r in rows:
        print(f"{r['video'][:40]:40s} {r['violence']:8d} {r['fall']:5d} {r['running']:7d} {r['loitering']:6d}")
    by = {}
    for r in rows:
        by.setdefault(r["folder"], []).append(r)
    if "normal" in by:
        fa = sum(r["violence"] + r["fall"] > 0 for r in by["normal"])
        print(f"\nnormal videos with a violence/fall alert (false alarms): {fa} / {len(by['normal'])}")
    for e in ("violence", "fall"):
        if e in by:
            hit = sum(r[e] > 0 for r in by[e])
            print(f"{e} videos detected: {hit} / {len(by[e])}")


if __name__ == "__main__":
    main()
