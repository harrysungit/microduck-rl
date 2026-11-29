"""robotd_flow.py without a simulator: robotd's sequences, the hand-over check, and the summaries."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import robotd_flow as rf  # noqa: E402

CRIT = json.loads(rf.SPEC.read_text())["criteria"]
DT = 0.02


def test_the_sitstand_sequence_is_robotds():
    s = rf.schedule("sitstand", rf.SITSTAND_RISE_S, rounds=2)
    assert [(g.start, g.end, g.net, g.flag) for g in s] == [
        (0.0, 3.0, "gait", 0.0), (3.0, 9.0, "skill", 1.0), (9.0, 10.0, "skill", 0.0), (10.0, 13.0, "gait", 0.0),
        (13.0, 19.0, "skill", 1.0), (19.0, 20.0, "skill", 0.0), (20.0, 23.0, "gait", 0.0)]
    at = lambda t: rf.segment_at(s, t)  # noqa: E731
    assert at(2.98).net == "gait" and at(3.0).flag == 1.0 and at(9.0).flag == 0.0 and at(9.98).net == "skill"
    assert at(10.0).net == "gait" and at(99.0).end == 23.0
    # every tick of the 1 s rise runs the sit-stand network on flag 0: 50 ticks at 50 Hz
    assert sum(at(k * DT).net == "skill" and at(k * DT).flag == 0.0 for k in range(round(23 / DT))) == 2 * 50


def test_the_roulade_hands_back_after_its_window():
    s = rf.schedule("roulade", rf.ROULADE_WINDOW_S)
    assert [(g.start, g.end, g.net) for g in s] == [(0.0, 1.0, "skill"), (1.0, 6.0, "gait")]
    assert rf.segment_at(s, 0.98).net == "skill" and rf.segment_at(s, 1.0).net == "gait"
    with pytest.raises(ValueError):
        rf.schedule("kick", 0.5)


def test_a_gait_with_another_contract_is_refused():
    m = {"obs": 61, "joint_names": "a,b", "default_joint_pos": [0.0, 0.1], "action_scale": 1.0}
    assert rf.incompatible(m, dict(m)) == []
    assert rf.incompatible(m, {**m, "joint_names": "b,a"}) == ["joint order differs"]
    assert rf.incompatible(m, {**m, "action_scale": 0.5}) == ["action scale 1 vs 0.5"]
    assert rf.incompatible(m, {**m, "default_joint_pos": [0.0, 0.2]}) == ["home pose differs or is missing"]
    assert rf.incompatible(m, {**m, "default_joint_pos": None}) == ["home pose differs or is missing"]
    assert rf.incompatible(m, {**m, "obs": 48}) == ["observation size 61 vs 48"]
    blank = {**m, "joint_names": ""}
    assert rf.incompatible(blank, dict(blank)) == ["joint names missing from the ONNX metadata"]


def _sitstand(n=5):
    s = rf.schedule("sitstand", 1.0, rounds=1)  # 0-3 gait, 3-9 sit, 9-10 rise, 10-13 gait
    ticks = int(round(13 / DT))
    return s, np.full((ticks, n), 0.115), np.zeros((ticks, n)), np.zeros((ticks, n)), np.full(n, ticks)


def test_the_sitstand_summary_counts_sits_head_impacts_and_rises():
    s, z, tilt, head, reset_at = _sitstand()
    z[int(4 / DT):int(9 / DT), :2] = 0.06  # worlds 0 and 1 sit
    head[int(4 / DT), 1] = 40.0  # world 1 hits its head on the way down
    head[int(9.5 / DT), 2] = 40.0  # world 2 hits it on the rise
    z[int(12 / DT):, 0] = 0.05  # world 0 does not stay up
    r = rf.summarize("sitstand", s, z, tilt, head, reset_at, DT, CRIT)
    assert (r["sits"][0]["seated"], r["sits"][0]["reached_in_time"], r["sits"][0]["head_impact"]) == (0.4, 0.4, 0.2)
    assert len(r["rises"]) == 1 and r["rises"][0]["t"] == [9.0, 13.0]
    assert (r["rises"][0]["standing_at_end"], r["rises"][0]["head_impact"]) == (0.8, 0.2) and r["fell"] == 0.0


def test_a_fall_is_not_a_sit_and_a_reset_fails_what_follows():
    s, z, tilt, head, reset_at = _sitstand()
    z[int(5 / DT):, 0], tilt[int(5 / DT):, 0] = 0.04, 90.0  # world 0 tips over during the sit: low, but not seated
    z[int(4 / DT):int(9 / DT), 1] = 0.06  # world 1 sits, then its world resets during the rise
    reset_at[1] = int(9.5 / DT)
    z[int(7.5 / DT):int(9 / DT), 2] = 0.06  # world 2 sits only after reach_s
    r = rf.summarize("sitstand", s, z, tilt, head, reset_at, DT, CRIT)
    assert r["sits"][0]["seated"] == 0.4 and r["sits"][0]["reached_in_time"] == 0.2  # worlds 1, 2; in time: world 1
    assert r["rises"][0]["standing_at_end"] == 0.6 and r["fell"] == 0.4 and r["resets"] == 1


def test_the_roulade_summary_judges_after_the_hand_off():
    s = rf.schedule("roulade", 1.0)  # 0-1 skill, 1-6 gait
    ticks, n = int(round(6 / DT)), 3
    z, tilt, head = np.full((ticks, n), 0.115), np.zeros((ticks, n)), np.zeros((ticks, n))
    tilt[10:40] = 170.0  # all roll over the head: not a fall
    tilt[200:, 1] = 90.0  # world 1 tips over under the gait
    reset_at = np.full(n, ticks)
    reset_at[2] = 120  # world 2 resets after the hand-off
    r = rf.summarize("roulade", s, z, tilt, head, reset_at, DT, CRIT)
    assert r["rolled_over"] == 1.0 and r["upright_at_end"] == pytest.approx(1 / 3)
    assert r["fell_after_handoff_1s"] == pytest.approx(2 / 3) and "fell" not in r
