"""Step 7: real-time detector - webcam / IP camera / video file / folder -> annotated video + alert log.

    python -m actv2.realtime --source 0                     # laptop webcam
    python -m actv2.realtime --source rtsp://user:pass@cam  # IP camera
    python -m actv2.realtime --source my_room.mp4 --show    # file
    python -m actv2.realtime --source recordings/           # every video in a folder + summary.csv

Per frame (resampled to 15 fps): YOLO26s-pose + BoT-SORT -> track rules. Every 0.5 s SkelFormer classifies the
last 2.1 s (the same window code as training). An alert needs ALL of:
  * probability above the calibrated threshold (step 6: zero false alarms on clear val footage)
  * the pose check chosen in calibration (violence: >= 2 people close; fall: fast hip drop or upright -> lying)
  * `confirm` positive decisions in a row, and no same alert in the last `cooldown_sec`
Running / loitering are rules on the tracks.
Outputs (--out, default runs/realtime): <name>_annotated.mp4, <name>_alerts.csv, summary.csv (folder mode).
"""
from __future__ import annotations

import argparse
import csv
import json
import signal
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from actv2.data.pose import to_arrays
from actv2.data.windows import frame_indices, make_window
from actv2.evaluate import load_v2
from actv2.rules import Confirmer, Rules
from actv2.utils.common import get_logger, resolve
from actv2.utils.video import list_videos

STOP = {"flag": False, "lost": False}   # set by Ctrl+C / kill: the loop ends cleanly so the mp4 is finalized


def _stop(*_):
    STOP["flag"] = True


class LatestFrame:
    """Reads a live stream in a background thread and keeps only the newest frame (no growing lag when the
    detector is slower than the camera). read() -> (ok, frame, capture time, sequence number)."""

    def __init__(self, cap):
        self.cap, self.lock, self.item, self.alive = cap, threading.Lock(), (False, None, 0.0, -1), True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        seq = 0
        while self.alive:
            ok, f = self.cap.read()
            with self.lock:
                self.item = (ok, f, time.time(), seq)
            seq += 1
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self.lock:
            return self.item

    def stop(self):
        self.alive = False


log = get_logger("realtime")
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
EVENT_COLORS = {"violence": (0, 0, 255), "fall": (0, 140, 255), "running": (255, 160, 0), "loitering": (200, 0, 200)}


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def alarm_settings(rc: dict) -> dict:
    """Calibrated (thresholds_file) values, overridden by any non-null value in `alarm:`."""
    best = {"violence": {"threshold": 0.8, "confirm": 2, "gates": "none"},
            "fall": {"threshold": 0.7, "confirm": 2, "gates": "drop"}}
    f = resolve(rc.get("thresholds_file") or "")
    if rc.get("thresholds_file") and f.exists():
        for e, v in json.loads(f.read_text()).items():
            best[e].update(v)
    else:
        log.warning("no calibrated thresholds (%s); using defaults", f)
    out = {}
    for e in ("violence", "fall"):
        a = (rc.get("alarm") or {}).get(e) or {}
        out[e] = {"threshold": float(a.get("threshold") or best[e]["threshold"]),
                  "confirm": int(a.get("confirm") or best[e]["confirm"]),
                  "gate": str(a.get("gate") or best[e]["gates"])}
    return out


class Detector:
    def __init__(self, rc: dict, device: torch.device):
        self.rc, self.device = rc, device
        self.model, self.mc, self.classes = load_v2(resolve(rc["run"]), device)
        self.wc = self.mc["window"]
        self.T, self.K = int(self.wc["frames"]), int(self.wc["persons"])
        self.alarm = alarm_settings(rc)
        log.info("model %s on %s | alerts %s", rc["run"], device, self.alarm)
        from ultralytics import YOLO

        self.pc = rc["pose"]
        w = resolve(self.pc["model"])
        self.yolo = YOLO(str(w) if w.exists() else self.pc["model"])
        self.yolo_device = {"cuda": 0, "mps": "mps"}.get(device.type, "cpu")
        self.fps = float(self.pc["fps"])
        self.latency: deque = deque(maxlen=20)

    def grid(self, buf, t_now: float) -> list:
        """The last T frames on the model's fixed 15 fps time grid (as in training): nearest kept frame per grid
        point, an empty frame where nothing is close. Live streams keep frames at an irregular rate."""
        ts = np.array([b[0] for b in buf])
        idx = frame_indices(ts, t_now - (self.T - 1) / self.fps, self.T, self.fps)
        empty = (buf[-1][1] * 0, buf[-1][2] * 0, np.full_like(buf[-1][3], -1))
        return [(None, *(buf[i][1:] if i >= 0 else empty)) for i in idx]

    @torch.no_grad()
    def classify(self, frames, wh) -> dict:
        kp = np.stack([b[1] for b in frames])
        bx = np.stack([b[2] for b in frames])
        ids = np.stack([b[3] for b in frames])
        x, m = make_window(kp, bx, ids, wh, self.K)
        t0 = time.perf_counter()
        logits = self.model(torch.from_numpy(x)[None].to(self.device), torch.from_numpy(m)[None].to(self.device))
        p = torch.softmax(logits.float(), 1)[0].cpu().numpy()
        self.latency.append(time.perf_counter() - t0)
        return dict(zip(self.classes, p.tolist()))

    def gate(self, event: str, rules: Rules, t: float, boxes_px: list) -> tuple[bool, list[int]]:
        g = self.alarm[event]["gate"]
        if g == "none":
            return True, []
        if event == "violence":
            return bool(rules.violence_gate(boxes_px)), []
        ids = rules.fall_drop_gate(t) if g == "drop" else rules.fall_gate(t)
        return bool(ids), ids

    # ------------------------------------------------------------------ one video / stream
    def process(self, source, out_dir: Path, name: str, show: bool, live: bool, reader=None, on_output=None) -> dict:
        """reader: optional live frame source with read() -> (ok, frame, capture time, seq) and stop() (e.g. frames
        sent over the network); on_output(vis, fired, probs, info): called with every annotated frame; info holds the
        persons (normalised boxes / keypoints, ids, tags) and the active alerts, so a client can draw them itself."""
        if reader is not None:
            cap, live = None, True
        else:
            cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
            if not cap.isOpened():
                raise RuntimeError(f"cannot open {source}")
        src_fps = (cap.get(cv2.CAP_PROP_FPS) if cap else 0) or 30.0
        src_fps = src_fps if 1 < src_fps < 240 else 30.0
        P = int(self.pc["max_persons"])
        buf: deque = deque(maxlen=3 * self.T)   # time-resampled to T frames at each decision
        rules = Rules(dict(self.rc["rules"]))
        conf = Confirmer({e: self.alarm[e]["confirm"] for e in ("violence", "fall")}, float(self.rc["cooldown_sec"]))
        seen_tracks = {"running": set(), "loitering": set()}
        writer, alerts_f = None, open(out_dir / f"{name}_alerts.csv", "w", newline="")
        aw = csv.writer(alerts_f)
        aw.writerow(["time_sec", "frame", "event", "score", "persons"])
        scores_f = open(out_dir / f"{name}_scores.csv", "w", newline="")   # every decision: why it did / didn't fire
        sw = csv.writer(scores_f)
        sw.writerow(["time_sec", "frame", *[f"p_{c}" for c in self.classes], "persons"])
        counts = {e: 0 for e in EVENT_COLORS}
        probs, last_decision = None, -1e9
        i_src, k, t_start, last_keep, fails, last_seq = -1, 0, time.time(), -1e9, 0, -1
        grab = reader if reader is not None else LatestFrame(cap) if live else None
        # live_fps / live_resample (configs/realtime.yaml): the time grid (resample) matches training; without it the
        # last T frames are used as they come, and a lower frame rate makes fast moves (punches) score higher
        live_fps = float(self.rc.get("live_fps") or self.fps)
        resample = bool(self.rc.get("live_resample", True)) or not live
        loop_times: deque = deque(maxlen=30)
        every = float(self.rc["decide_every_sec"])
        try:
            while not STOP["flag"]:
                if live:
                    ok, frame, t_cap, seq = grab.read()
                    if seq == last_seq or (ok and t_cap - last_keep < 0.9 / live_fps):
                        time.sleep(0.003)         # no new frame yet / faster than 15 fps: wait
                        continue
                    last_seq = seq
                else:
                    ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if live and fails < 100:      # cameras often return empty frames while warming up
                        time.sleep(0.05)
                        continue
                    if live:
                        STOP["lost"] = True       # exit code 3: the RTSP launcher reconnects
                        log.error("camera returned no frames (is another app using it? try --source 1)")
                    break
                fails = 0
                i_src += 1
                now = time.time()
                if live:                          # newest frame, timestamped when it was captured
                    last_keep, t = t_cap, max(0.0, t_cap - t_start)
                else:                             # keep frame k at source index round(k * src_fps / fps)
                    if i_src != int(round(k * max(1.0, src_fps / self.fps))):
                        continue
                    t = k / self.fps
                tl0 = time.perf_counter()
                mw = int(self.pc.get("max_width") or 0)
                if mw and frame.shape[1] > mw:        # big camera streams: pose runs at 640 anyway; saves drawing/saving
                    frame = cv2.resize(frame, (mw, round(frame.shape[0] * mw / frame.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                h, w = frame.shape[:2]
                rules.c["_frame_wh"] = (w, h)
                res = self.yolo.track(frame, persist=k > 0, tracker=self.pc["tracker"], conf=float(self.pc["conf"]),
                                      imgsz=int(self.pc["imgsz"]), device=self.yolo_device, verbose=False)[0]
                kp, bx, ids = to_arrays(res, P, w, h)
                buf.append((t, kp, bx, ids))
                s4 = np.array([w, h, w, h, 1], np.float32)
                bx_px = bx * s4
                kp_px = kp.copy()
                kp_px[..., :2] *= np.array([w, h], np.float32)
                rules.update(t, bx_px, kp_px, ids)

                fired = []
                full = (t - buf[0][0] >= (self.T - 1) / self.fps - 1e-6) if resample else len(buf) >= self.T
                if full and t - last_decision >= every - 1e-6:
                    last_decision = t
                    frames = self.grid(buf, t) if resample else list(buf)[-self.T:]
                    probs = self.classify(frames, (w, h))
                    sw.writerow([f"{t:.2f}", k, *[f"{probs[c]:.3f}" for c in self.classes], len(rules.visible(t))])
                    window_boxes = [b[2] * s4 for b in frames]
                    positive, who = {}, {}
                    for e in ("violence", "fall"):
                        g, who[e] = self.gate(e, rules, t, window_boxes)
                        positive[e] = probs[e] >= self.alarm[e]["threshold"] and g
                    fired = conf.step(t, positive)
                    for e in fired:
                        counts[e] += 1
                        aw.writerow([f"{t:.2f}", k, e, f"{probs[e]:.3f}",
                                     " ".join(map(str, who[e])) if who[e] else len(rules.visible(t))])
                for e, tag in (("running", "RUNNING"), ("loitering", "LOITERING")):
                    for tr in rules.visible(t):
                        if tag in tr.tags and tr.tid not in seen_tracks[e]:
                            seen_tracks[e].add(tr.tid)
                            counts[e] += 1
                            fired.append(e)
                            aw.writerow([f"{t:.2f}", k, e, "", tr.tid])
                for e in fired:
                    log.info("[%s] %7.2fs ALERT %s", name, t, e.upper())
                alerts_f.flush()

                loop_times.append(time.perf_counter() - tl0)
                vis = self.draw(frame, bx_px, kp_px, ids, rules, probs, conf, t, loop_times)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_dir / f"{name}_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             self.fps, (vis.shape[1], vis.shape[0]))
                writer.write(vis)
                if on_output is not None:
                    tags_by_id = {int(tr.tid): sorted(tr.tags) for tr in rules.visible(t)}
                    active = [e for e in ("violence", "fall") if conf.active(e)]
                    active += [e for e, tag in (("running", "RUNNING"), ("loitering", "LOITERING"))
                               if any(tag in g for g in tags_by_id.values())]
                    keep = bx[:, 4] > 0
                    on_output(vis, fired, probs, {"t": t, "boxes": bx[keep], "kpts": kp[keep], "ids": ids[keep],
                                                  "tags": tags_by_id, "active": active,
                                                  "fps": 1.0 / max(1e-6, float(np.mean(loop_times)))})
                if show:
                    cv2.imshow("ActionDetection V2 (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                k += 1
        finally:
            if grab:
                grab.stop()
                time.sleep(0.1)
            if cap is not None:
                cap.release()
            if writer:
                writer.release()
            alerts_f.close()
            scores_f.close()
            if show:
                cv2.destroyAllWindows()
        proc_fps = 1.0 / max(1e-6, float(np.mean(loop_times))) if loop_times else 0.0
        lat = float(np.mean(self.latency)) * 1000 if self.latency else float("nan")
        log.info("[%s] %d frames | %.1f fps (pose+rules+drawing) | model %.1f ms per decision | alerts %s",
                 name, k, proc_fps, lat, counts)
        return {"video": name, "frames": k, "fps": round(proc_fps, 1),
                "model_ms": None if np.isnan(lat) else round(lat, 1), **counts}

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
        bar_h = 26 * th
        cv2.rectangle(vis, (0, 0), (w, bar_h), (0, 0, 0), -1)
        txt = "warming up (2 s)..." if probs is None else "  ".join(f"{c} {p:.2f}" for c, p in probs.items())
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
    ap.add_argument("--out", default="runs/realtime")
    ap.add_argument("--show", action="store_true", help="show a live window (q quits)")
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    ap.add_argument("--violence-threshold", type=float, default=None, help="override the config (e.g. per camera)")
    ap.add_argument("--fall-threshold", type=float, default=None, help="override the config (e.g. per camera)")
    ap.add_argument("--live-fps", type=float, default=None, help="live: frames per second kept (default: pose.fps)")
    ap.add_argument("--no-resample", action="store_true", help="live: last T frames as they come (no 15 fps grid)")
    args = ap.parse_args()
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    rc = yaml.safe_load(resolve(args.config).read_text())
    device = pick_device(args.device or rc.get("device"))
    out_dir = resolve(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = args.source
    live = src.isdigit() or "://" in src
    if args.live_fps:
        rc["live_fps"] = args.live_fps
    if args.no_resample:
        rc["live_resample"] = False
    for e in ("violence", "fall"):
        v = getattr(args, f"{e}_threshold")
        if v is not None:
            rc.setdefault("alarm", {}).setdefault(e, {})["threshold"] = v
    det = Detector(rc, device)
    if not live and Path(src).is_dir():
        rows = []
        for v in list_videos(Path(src)):
            rel = v.relative_to(src)
            rows.append(det.process(v, out_dir, "_".join(rel.with_suffix("").parts), args.show, live=False))
        with open(out_dir / "summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["video"])
            wr.writeheader()
            wr.writerows(rows)
        log.info("summary -> %s", out_dir / "summary.csv")
    else:
        name = "camera" if live else Path(src).stem
        det.process(src, out_dir, name, args.show, live=live)
        if STOP["lost"] and not STOP["flag"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
