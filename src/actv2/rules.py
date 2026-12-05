"""Rule layer of the real-time detector: track histories, running / loitering, pose checks that gate the
model's violence / fall alerts, and alert confirmation (N consecutive positive windows + cooldown).

All geometry is in pixels of the full frame and normalised by the person's box height, so the rules do not
depend on camera resolution or distance.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12


@dataclass
class Obs:
    t: float
    box: np.ndarray          # x1, y1, x2, y2 (px)
    kpts: np.ndarray         # [17, 3] (px, px, conf)

    @property
    def h(self) -> float:
        return max(1.0, float(self.box[3] - self.box[1]))

    @property
    def w(self) -> float:
        return max(1.0, float(self.box[2] - self.box[0]))

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])


def torso_angle(kpts: np.ndarray, min_conf: float = 0.3) -> float | None:
    """Angle of the shoulder-centre -> hip-centre line from vertical, degrees (0 = upright, 90 = lying)."""
    k = kpts
    if min(k[L_SH, 2], k[R_SH, 2], k[L_HIP, 2], k[R_HIP, 2]) < min_conf:
        return None
    sh = (k[L_SH, :2] + k[R_SH, :2]) / 2
    hip = (k[L_HIP, :2] + k[R_HIP, :2]) / 2
    dx, dy = hip - sh
    return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))


def hip_y(o: "Obs", min_conf: float = 0.3) -> float:
    """Mid-hip height in pixels (box centre when the hips are not visible)."""
    k = o.kpts
    if k[L_HIP, 2] > min_conf and k[R_HIP, 2] > min_conf:
        return float((k[L_HIP, 1] + k[R_HIP, 1]) / 2)
    return float((o.box[1] + o.box[3]) / 2)


@dataclass
class Track:
    tid: int
    first_t: float
    obs: deque = field(default_factory=lambda: deque(maxlen=150))   # ~10 s at 15 fps
    last_upright_t: float = -1e9
    tags: set = field(default_factory=set)

    @property
    def last(self) -> Obs:
        return self.obs[-1]


class Rules:
    def __init__(self, cfg: dict):
        self.c = cfg
        self.tracks: dict[int, Track] = {}

    # ------------------------------------------------------------------ tracking state
    def update(self, t: float, boxes_px: np.ndarray, kpts_px: np.ndarray, tids: np.ndarray) -> None:
        """Add one frame of detections (only tracked persons, id >= 0). Drops tracks unseen for `forget_sec`."""
        for b, k, tid in zip(boxes_px, kpts_px, tids):
            if tid < 0 or b[4] <= 0:
                continue
            tr = self.tracks.get(int(tid))
            if tr is None:
                tr = self.tracks[int(tid)] = Track(int(tid), t)
            o = Obs(t, b[:4].astype(np.float32), k.astype(np.float32))
            tr.obs.append(o)
            if self._upright(o):
                tr.last_upright_t = t
        forget = float(self.c.get("forget_sec", 2.0))
        for tid in [i for i, tr in self.tracks.items() if t - tr.last.t > forget]:
            del self.tracks[tid]
        for tr in self.tracks.values():
            tr.tags = set()
            if tr.last.t == t:
                if self.is_running(tr, t):
                    tr.tags.add("RUNNING")
                if self.is_loitering(tr, t):
                    tr.tags.add("LOITERING")
                if self.is_down(tr):
                    tr.tags.add("DOWN")

    def visible(self, t: float) -> list[Track]:
        return [tr for tr in self.tracks.values() if tr.last.t == t]

    # ------------------------------------------------------------------ posture
    def _upright(self, o: Obs) -> bool:
        a = torso_angle(o.kpts)
        return (a is not None and a < float(self.c.get("upright_angle", 30))) and o.w / o.h < 0.9

    def _down(self, o: Obs) -> bool:
        a = torso_angle(o.kpts)
        return (a is not None and a > float(self.c.get("fall_angle", 60))) or o.w / o.h > float(self.c.get("fall_aspect", 1.2))

    def is_down(self, tr: Track, n: int = 3) -> bool:
        recent = list(tr.obs)[-n:]
        return len(recent) == n and sum(self._down(o) for o in recent) >= n - 1

    # ------------------------------------------------------------------ rules
    def is_running(self, tr: Track, t: float) -> bool:
        """Centre speed over the last `run_window_sec`, in body heights per second."""
        win = float(self.c.get("run_window_sec", 1.0))
        pts = [o for o in tr.obs if t - o.t <= win]
        if len(pts) < 4 or pts[-1].t - pts[0].t < 0.6 * win:
            return False
        dist = np.linalg.norm(pts[-1].center - pts[0].center)
        h = float(np.median([o.h for o in pts]))
        return dist / h / (pts[-1].t - pts[0].t) > float(self.c.get("run_speed", 1.8))

    def is_loitering(self, tr: Track, t: float) -> bool:
        """In view for `loiter_sec` (and, if a zone is set, inside it now)."""
        sec = self.c.get("loiter_sec")
        if sec is None or t - tr.first_t < float(sec):   # loiter_sec: null -> loitering disabled
            return False
        zone = self.c.get("loiter_zone")
        return zone is None or _in_zone(tr.last.center, zone, self.c.get("_frame_wh"))

    def fall_gate(self, t: float) -> list[int]:
        """Persons that are down now and were upright within the last `fall_window_sec` (a real transition)."""
        w = float(self.c.get("fall_window_sec", 3.0))
        return [tr.tid for tr in self.visible(t) if self.is_down(tr) and t - tr.last_upright_t <= w]

    def fall_drop_gate(self, t: float) -> list[int]:
        """Persons whose hips dropped fast: >= `fall_drop` standing body heights within `fall_drop_sec`, at some
        point in the last `fall_window_sec`. A real fall drops the body fast; lying down on a bed or sitting down
        is slow (the hips stay on the bed / chair). Used together with the model's fall probability (V2)."""
        sec = float(self.c.get("fall_drop_sec", 1.0))
        win = float(self.c.get("fall_window_sec", 3.0))
        th = float(self.c.get("fall_drop", 0.25))
        out = []
        for tr in self.visible(t):
            obs = [o for o in tr.obs if t - o.t <= win + 3.0]
            if len(obs) < 4:
                continue
            ts = np.array([o.t for o in obs])
            y = np.array([hip_y(o) for o in obs])
            h = np.array([o.h for o in obs])
            for j in np.nonzero(ts >= t - win)[0]:
                past = (ts >= ts[j] - sec) & (ts <= ts[j])
                ref = (ts >= ts[j] - 3.0) & (ts <= ts[j])
                if (y[j] - y[past].min()) / max(float(h[ref].max()), 1.0) >= th:
                    out.append(tr.tid)
                    break
        return out

    def violence_gate(self, frames_boxes: list[np.ndarray]) -> bool:
        """At least 2 people close together in >= `violence_min_frac` of the window's frames."""
        f = float(self.c.get("violence_close", 1.2))
        hits = 0
        for b in frames_boxes:
            b = b[b[:, 4] > 0]
            if len(b) < 2:
                continue
            c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
            h = b[:, 3] - b[:, 1]
            d = np.linalg.norm(c[:, None] - c[None], axis=-1)
            lim = f * np.maximum(h[:, None], h[None])
            np.fill_diagonal(d, np.inf)
            hits += bool((d < lim).any())
        return hits >= float(self.c.get("violence_min_frac", 0.3)) * max(1, len(frames_boxes))


def _in_zone(p: np.ndarray, zone: list, frame_wh) -> bool:
    """Point-in-polygon; zone vertices normalised to [0, 1]."""
    if frame_wh is None:
        return True
    poly = np.asarray(zone, np.float32) * np.asarray(frame_wh, np.float32)
    x, y, inside = p[0], p[1], False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
            inside = not inside
    return inside


class Confirmer:
    """An event becomes active after `need` consecutive positive decisions; a new alert fires at most once per
    `cooldown_sec`. Removes one-off glitches, the main source of false alarms."""

    def __init__(self, need: dict[str, int], cooldown_sec: float):
        self.need, self.cooldown = need, cooldown_sec
        self.count = {e: 0 for e in need}
        self.last_alert = {e: -1e9 for e in need}

    def step(self, t: float, positive: dict[str, bool]) -> list[str]:
        fired = []
        for e in self.need:
            self.count[e] = self.count[e] + 1 if positive.get(e) else 0
            if self.count[e] >= self.need[e] and t - self.last_alert[e] >= self.cooldown:
                self.last_alert[e] = t
                fired.append(e)
        return fired

    def active(self, e: str) -> bool:
        return self.count[e] >= self.need[e]
