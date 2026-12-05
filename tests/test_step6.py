"""Step 6: ground-truth spans, alarm confirmation / cooldown, and event scoring (recall, delay, false alarms)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from actv2.evaluate import alarms, ground_truth, score


def gt_df():
    return pd.DataFrame({"dataset": "d", "video_id": "v", "label": ["normal", "fall", "fall", "normal"],
                         "start_sec": [0.0, 10.0, 20.0, 30.0], "end_sec": [10.0, 20.0, 30.0, 60.0]})


def stream(p_fall, dt=0.5, gate=True):
    t = np.arange(len(p_fall)) * dt + dt
    return pd.DataFrame({"dataset": "d", "video_id": "v", "t": t, "p_normal": 1 - np.asarray(p_fall),
                         "p_violence": 0.0, "p_fall": p_fall, "gate_violence": False, "gate_fall": gate})


def test_ground_truth_merges_chunks():
    g = ground_truth(gt_df())
    assert list(g.label) == ["normal", "fall", "normal"] and g.iloc[1].start == 10 and g.iloc[1].end == 30


def test_alarms_confirm_and_cooldown():
    p = np.zeros(120)
    p[[3, 10, 11, 12, 13, 14, 15]] = 0.9          # single spike at index 3; a run from index 10
    p[60:63] = 0.9                                 # again after the cooldown
    a = alarms(stream(p), "fall", 0.8, 2, 10.0, gates=True)
    assert np.allclose(a.t, [6.0, 31.0])           # 2nd decision of each run (index 11 and 61)
    assert len(alarms(stream(p, gate=False), "fall", 0.8, 2, 10.0, gates="pose")) == 0
    assert len(alarms(stream(p, gate=False), "fall", 0.8, 2, 10.0, gates=False)) == 2


def test_score_delay_and_false_alarms():
    p = np.zeros(120)                              # decisions at 0.5 .. 60 s
    p[[23, 24]] = 0.9                              # t = 12.0, 12.5 -> alarm at 12.5 (delay 2.5 s)
    p[[99, 100]] = 0.9                             # t = 50, 50.5 -> false alarm in the normal span
    r = score(stream(p), ground_truth(gt_df()), "fall", 0.8, 2, 10.0, True, 2.5).set_index("dataset")
    assert r.loc["ALL", "events"] == 1 and r.loc["ALL", "detected"] == 1
    assert np.isclose(r.loc["ALL", "delay_median_s"], 2.5) and r.loc["ALL", "false_alarms"] == 1
    assert np.isclose(r.loc["ALL", "normal_hours"], 40 / 3600)


def test_fall_drop_gate_fast_vs_slow():
    from actv2.rules import Rules

    def run(fall_time):
        r = Rules({"fall_drop": 0.25, "fall_drop_sec": 1.0, "fall_window_sec": 3.0})
        hit = False
        for i in range(60):                        # 4 s at 15 fps; hips go from y=300 to y=420 (box h 200)
            t = i / 15
            y = 300 + 120 * min(1.0, max(0.0, (t - 1.0) / fall_time))
            k = np.zeros((1, 17, 3), np.float32)
            k[0, [11, 12], 1], k[0, :, 2] = y, 0.9
            r.update(t, np.array([[100, y - 100, 160, y + 100, 0.9]], np.float32), k, np.array([1]))
            hit |= bool(r.fall_drop_gate(t))
        return hit
    assert run(0.5) and not run(2.5)               # 0.6 heights in 0.5 s = fall; in 2.5 s = lying down


def test_realtime_alarm_settings(tmp_path):
    import json

    from actv2.realtime import alarm_settings
    f = tmp_path / "th.json"
    f.write_text(json.dumps({"violence": {"threshold": 0.75, "confirm": 1, "gates": "none"},
                             "fall": {"threshold": 0.5, "confirm": 1, "gates": "drop"}}))
    a = alarm_settings({"thresholds_file": str(f), "alarm": {"violence": {"threshold": 0.9, "confirm": None},
                                                            "fall": {}}})
    assert a["violence"] == {"threshold": 0.9, "confirm": 1, "gate": "none"}
    assert a["fall"] == {"threshold": 0.5, "confirm": 1, "gate": "drop"}
