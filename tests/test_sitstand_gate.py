"""sitstand_gate.py on CPU: scenes, scoring, the contact audit, the fall-back metrics, the verdict, and short scenes
on a stand-in robot with a stand-in policy."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import sim2sim  # noqa: E402
import sitstand_gate as g  # noqa: E402

SPEC, SPEC_SHA = g.load_spec()
PROTOCOL, CRIT = SPEC["protocol"], SPEC["criteria"]
DT = sim2sim.CONTROL_DT


# -- spec and scenes -----------------------------------------------------------------------------------------------
def test_the_spec_lists_the_approved_scenes():
    scenes = g.posture_scenes(PROTOCOL)
    assert len(scenes) == 4 * 2 * 2 * 16
    assert len({s.id for s in scenes}) == len(scenes)
    assert not any(s.head for s in scenes)  # robotd sends a zero head command in sit-stand
    assert {s.scenario for s in scenes} == {"stand_cycle", "sit_cycle", "stand_hold", "sit_hold"}
    fallback = g.fallback_scenes(PROTOCOL)
    assert len(fallback) == 2 * 128 and {s.vin for s in fallback} == {7.4, 8.0} and all(s.head for s in fallback)
    # set on kissqy's policy, the one the robot runs (see CHANGELOG): a policy may not be clearly worse than it
    assert CRIT["min_success_rate"] == {"nominal": 0.98, "disturbed": 0.80}
    assert CRIT["zero_tolerance_conditions"] == ["nominal"]
    assert (CRIT["head_deviation_rad"], CRIT["head_deviation_frac_max"]) == (0.2, 0.2)


def test_seated_starts_tilt_less_than_the_trainings_with_the_same_draws():
    assert PROTOCOL["seated_tilt_deg"] == 4.0
    home = np.zeros(14)
    for seed in range(50):
        z8, q8, j8 = sim2sim.seated_pose(home, np.random.default_rng(seed))
        z4, q4, j4 = sim2sim.seated_pose(home, np.random.default_rng(seed), tilt=np.radians(4.0))
        assert z4 == z8 and np.array_equal(j4, j8)  # same draws: only the tilt shrinks
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.array(q4))
        assert np.degrees(np.arccos(rot[8])) <= 4.0 * np.sqrt(2) + 1e-9


def test_a_scenes_random_numbers_depend_on_its_id_only():
    a = [r.random() for r in g.streams("posture/x")]
    assert a == [r.random() for r in g.streams("posture/x")]
    assert a != [r.random() for r in g.streams("posture/y")]
    assert len(set(a)) == 3  # setup, commands and runtime are separate streams


def test_scenes_run_on_the_training_physics_with_robotds_chain():
    scenes = g.posture_scenes(PROTOCOL)
    nominal = g.level_for(scenes[0], PROTOCOL)
    assert (nominal.scene, nominal.collisions, nominal.robotd, nominal.sensors) == ("groundcontact", "groundcontact",
                                                                                     True, False)
    assert (nominal.timestep, nominal.iterations, nominal.ls_iterations, nominal.joint_vel_lag) == (0.005, 30, 50, 1)
    assert not nominal.randomize and nominal.push_mps == 0.0 and nominal.vin_range == sim2sim.ROBOTD_VIN_RANGE
    disturbed = g.level_for(next(s for s in scenes if s.condition == "disturbed"), PROTOCOL)
    assert disturbed.randomize and disturbed.push_mps == 0.2 and disturbed.latency_ms == (15.0, 30.0)
    assert g.level_for(next(s for s in scenes if s.scenario == "sit_hold"), PROTOCOL).start == "seated"
    assert g.level_for(g.fallback_scenes(PROTOCOL)[0], PROTOCOL).start == "seated"


# -- scoring -------------------------------------------------------------------------------------------------------
def make_traces(postures, z_of_t, seg_s=6.0, head_dev=None):
    t = np.arange(1, round(len(postures) * seg_s / DT) + 1) * DT
    z = np.array([z_of_t(x) for x in t])
    head_q = np.zeros((len(t), 4))
    if head_dev is not None:
        head_q[:, 0] = [head_dev(x) for x in t]
    return {"t": t, "z": z, "tilt": np.zeros(len(t)), "yaw": np.zeros(len(t)), "head_q": head_q,
            "head_cmd": np.zeros((len(t), 4))}


def sit_then_stand(sit_at=1.0, stand_at=7.0):
    """Stand start; sit command 0-6 s, stand command 6-12 s."""
    return lambda x: 0.06 if sit_at <= x < stand_at else 0.115


def score(tr, postures=("sit", "stand"), start="stand", head_events=(), fell_at=None, error=None):
    return g.score_attempts(tr, list(postures), 6.0, start, list(head_events), fell_at, error, CRIT)


def test_attempts_reached_in_time_and_held_succeed():
    a = score(make_traces(["sit", "stand"], sit_then_stand()))
    assert [x["transition"] for x in a] == ["sit-down", "stand-up"]
    assert [x["success"] for x in a] == [True, True]
    assert a[0]["settled_s"] == pytest.approx(1.0) and a[1]["settled_s"] == pytest.approx(1.0)


def test_a_late_arrival_and_a_lost_posture_fail():
    late = score(make_traces(["sit", "stand"], sit_then_stand(sit_at=3.5)))
    assert late[0]["reasons"] == ["reached_late"] and late[1]["success"]
    lost = score(make_traces(["sit", "stand"], sit_then_stand(stand_at=5.5)))  # stood up before the stand command
    assert lost[0]["reasons"] == ["not_in_posture_at_end"]


def test_a_head_off_its_command_in_the_hold_window_fails_above_the_share():
    def droop(share):
        return lambda x: 0.3 if 6.0 - 2.0 * share < x % 6.0 or x % 6.0 == 0.0 else 0.0
    ok = score(make_traces(["sit", "stand"], sit_then_stand(), head_dev=droop(0.1)))
    assert ok[0]["success"] and ok[0]["head_off_frac"] == pytest.approx(0.1, abs=0.02)
    bad = score(make_traces(["sit", "stand"], sit_then_stand(), head_dev=droop(0.3)))
    assert bad[0]["reasons"] == ["head_off_command_in_hold"]
    assert bad[0]["head_max_dev_rad"] == pytest.approx(0.3)


def head(start, end, peak, peak_s=None):
    return {"body": "jaw_soft", "head": True, "start_s": start, "end_s": end, "peak_N": peak,
            "peak_s": start if peak_s is None else peak_s}


def test_transition_contacts_are_recorded_an_impact_once_held_fails_and_a_head_resting_once_held_fails():
    assert (CRIT["head_impact_N"], CRIT["head_rest_s"]) == (16.0, 0.05)
    tr = make_traces(["sit", "stand"], sit_then_stand())  # sits at 1.0 s
    assert all(x["success"] for x in score(tr, head_events=[head(0.5, 0.9, 8.0)]))  # light support on the way down
    a = score(tr, head_events=[head(0.9, 1.0, 64.0)])  # the chin lands with the body: recorded, left to the video
    assert a[0]["success"] and a[0]["head_impacts"] == [] and a[1]["success"]
    assert a[0]["transition_head_impacts"][0]["peak_N"] == 64.0
    a = score(tr, head_events=[head(0.95, 1.03, 64.0, peak_s=1.02)])  # the peak comes after the arrival: judged
    assert a[0]["reasons"] == ["head_impact"] and a[0]["head_impacts"][0]["peak_N"] == 64.0
    a = score(tr, head_events=[head(3.0, 3.02, 20.0)])  # a 20 ms knock while seated
    assert a[0]["reasons"] == ["head_impact"] and a[0]["transition_head_impacts"] == []
    assert score(tr, head_events=[head(3.0, 3.02, 15.9)])[0]["success"]  # below 16 N and shorter than 50 ms
    assert score(tr, head_events=[head(0.95, 1.04, 8.0)])[0]["success"]  # 40 ms past the arrival: still support
    a = score(tr, head_events=[head(4.5, 4.55, 0.5)])  # 50 ms resting while seated
    assert a[0]["reasons"] == ["head_rest_in_hold"] and a[0]["head_rest_in_hold"][0]["body"] == "jaw_soft"


def test_a_fall_fails_its_segment_and_every_later_one():
    a = score(make_traces(["sit", "stand", "sit"], lambda x: 0.06 if 1.0 <= x < 7.0 or x >= 13.0 else 0.115),
              postures=("sit", "stand", "sit"), fell_at=7.5)
    assert a[0]["success"] and "fell" in a[1]["reasons"] and "fell" in a[2]["reasons"]


def test_a_broken_scene_fails_the_segments_it_did_not_finish():
    tr = make_traces(["sit", "stand"], sit_then_stand())
    cut = {k: v[:400] for k, v in tr.items()}  # 8 s of 12
    a = score(cut, error="non-finite state")
    assert a[0]["success"] and a[1]["reasons"] == ["error"]


def test_a_seated_start_with_a_sit_command_is_a_hold():
    a = score(make_traces(["sit"], lambda x: 0.06), postures=("sit",), start="sit")
    assert a[0]["transition"] == "hold" and a[0]["settled_s"] == 0.0 and a[0]["success"]


# -- contact audit -------------------------------------------------------------------------------------------------
def test_contact_events_merge_short_gaps_and_add_up_impulse():
    audit = g.ContactAudit(["world", "trunk", "jaw"], head={2}, feet=set())
    dt = 0.005
    loads = [{1: 2.0}] * 3 + [{}] + [{1: 4.0}] * 2 + [{}] * 6 + [{2: 1.0, 1: 1.0}]
    for i, load in enumerate(loads):
        audit.step(i * dt, dt, load)
    events = audit.finish()
    trunk = [e for e in events if e["body"] == "trunk"]
    assert len(trunk) == 2  # a one-step gap stays one event; six steps close it
    assert trunk[0]["start_s"] == 0.0 and trunk[0]["end_s"] == pytest.approx(6 * dt)
    assert trunk[0]["peak_N"] == 4.0 and trunk[0]["impulse_Ns"] == pytest.approx((3 * 2.0 + 2 * 4.0) * dt)
    jaw = next(e for e in events if e["body"] == "jaw")
    assert jaw["head"] and jaw["duration_s"] == pytest.approx(dt)
    assert audit.peak_n == 4.0 and audit.peak_t == pytest.approx(4 * dt)
    assert trunk[0]["peak_s"] == pytest.approx(4 * dt)


def test_a_segment_boundary_splits_a_contact_and_each_part_is_judged_where_it_happens():
    audit = g.ContactAudit(["world", "jaw"], head={1}, feet=set())
    dt = 0.005
    for i in range(1180, 1220):  # 5.90-6.10 s: an impact just before the 6 s boundary, light support after it
        if i == 1200:
            audit.split()
        audit.step(i * dt, dt, {1: 36.0 if i < 1190 else 7.0})
    first, second = audit.finish()
    assert (first["start_s"], first["end_s"], first["peak_N"]) == (5.9, 6.0, 36.0)
    assert (second["start_s"], second["peak_N"], second["peak_s"]) == (6.0, 7.0, 6.0)
    tr = make_traces(["sit", "stand"], sit_then_stand(stand_at=6.5))
    tr["z"] = np.where(tr["t"] <= 6.0, 0.06, tr["z"])  # still sitting until the stand-up
    a = g.score_attempts(tr, ["sit", "stand"], 6.0, "stand", [first, second], None, None, CRIT)
    assert "head_impact" in a[0]["reasons"] and a[1]["success"]  # the 7 N after the boundary is support
    # the 36 N peak comes in the sit's held part; in the stand-up it would be a transition contact, recorded only
    assert a[1]["transition_head_impacts"] == []


BOX = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="trunk_base" pos="0 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.02" mass="0.8"/></body>
  </worldbody>
</mujoco>
"""


def test_the_audit_reads_the_solved_normal_force():
    model = mujoco.MjModel.from_xml_string(BOX)
    data = mujoco.MjData(model)
    for _ in range(400):
        mujoco.mj_step(model, data)
    audit = g.ContactAudit([model.body(b).name for b in range(model.nbody)], head=set(), feet=set())
    for _ in range(20):
        t = data.time
        mujoco.mj_step(model, data)
        audit.sample(model, data, t, model.opt.timestep)
    events = audit.finish()
    assert len(events) == 1 and events[0]["body"] == "trunk_base"
    weight = 0.8 * 9.81
    assert events[0]["impulse_Ns"] / events[0]["duration_s"] == pytest.approx(weight, rel=0.05)


# -- fall-back metrics ---------------------------------------------------------------------------------------------
def test_leaned_back_means_nose_up_past_the_threshold():
    tr = {"tilt": np.array([5.0, 25.0, 25.0, 30.0]), "gx": np.array([-0.1, -0.4, 0.4, -0.5]),
          "neck_tau": np.array([0.01, 0.10, 0.20, 0.30])}
    m = g.fallback_metrics(tr, 20.0)
    assert m["leaned_ticks"] == 2 and m["leaned_at_end"] is True  # the nose-down tilt does not count
    assert m["neck_tau_leaned_sum_Nm"] == pytest.approx(0.40)


# -- verdict -------------------------------------------------------------------------------------------------------
def summary(rate_nominal=0.97, rate_disturbed=0.96, falls=None, head=None, broken=None):
    conds = {c: {"attempts": 100, "successes": round(100 * r), "rate": r}
             for c, r in (("nominal", rate_nominal), ("disturbed", rate_disturbed))}
    empty = {"nominal": [], "disturbed": []}
    return {"conditions": conds, "falls": {**empty, **(falls or {})}, "head_failures": {**empty, **(head or {})},
            "broken_scenes": {**empty, "fallback": [], **(broken or {})}}


def crit(**kw):
    c = copy.deepcopy(CRIT)
    c.update(kw)
    return c


BOTH = {"nominal": 0.95, "disturbed": 0.80}


def test_without_thresholds_the_verdict_is_undecided_unless_something_failed():
    unset = crit(min_success_rate={"nominal": None, "disturbed": None})
    assert g.verdict(summary(), unset, None)[0] == "UNDECIDED"
    assert g.verdict(summary(falls={"nominal": ["a"]}), unset, None)[0] == "FAILED"
    assert g.verdict(summary(head={"nominal": ["a#1"]}), unset, None)[0] == "FAILED"
    assert g.verdict(summary(broken={"nominal": ["a"]}), unset, None)[0] == "FAILED"
    status, why = g.verdict(summary(), crit(min_success_rate={"nominal": 0.95, "disturbed": None}), None)
    assert status == "UNDECIDED" and "disturbed" in why[0]


def test_the_frozen_thresholds_pass_a_kissqy_like_result_and_fail_a_worse_one():
    assert g.verdict(summary(1.0, 0.844), CRIT, None) == ("PASSED", [])
    assert g.verdict(summary(0.97, 0.90), CRIT, None)[0] == "FAILED"
    assert g.verdict(summary(1.0, 0.79), CRIT, None)[0] == "FAILED"


def test_falls_head_failures_and_breaks_are_zero_tolerance_in_nominal_only():
    elsewhere = summary(falls={"disturbed": ["a", "b"]}, head={"disturbed": ["c#0"]})  # counted in the rate
    assert g.verdict(elsewhere, crit(min_success_rate=BOTH), None) == ("PASSED", [])
    for broken in ({"disturbed": ["d"]}, {"fallback": ["e"]}):  # no fail, but a broken tool is never a pass
        status, why = g.verdict(summary(broken=broken), crit(min_success_rate=BOTH), None)
        assert status == "UNDECIDED" and "1 scenes outside nominal broke" in why[0]
    status, why = g.verdict(summary(falls={"nominal": ["a"]}), crit(min_success_rate=BOTH), None)
    assert status == "FAILED" and why[0].startswith("nominal: 1 scenes fell")
    status, why = g.verdict(summary(broken={"nominal": ["a"]}), crit(min_success_rate=BOTH), None)
    assert status == "FAILED" and why == ["nominal: 1 scenes broke"]


def test_each_condition_has_its_own_threshold():
    assert g.verdict(summary(), crit(min_success_rate=BOTH), None) == ("PASSED", [])
    status, why = g.verdict(summary(rate_disturbed=0.75), crit(min_success_rate=BOTH), None)
    assert status == "FAILED" and why == ["disturbed: success 75/100 below 80%"]
    status, why = g.verdict(summary(rate_nominal=0.94), crit(min_success_rate=BOTH), None)
    assert status == "FAILED" and why[0].startswith("nominal")


def test_not_below_the_reference_needs_one_and_compares_each_condition():
    c = crit(min_success_rate={"nominal": 0.5, "disturbed": 0.5}, not_below_reference=True)
    assert g.verdict(summary(), c, None)[0] == "UNDECIDED"
    ref = {"spec_matches": True, "init_hash_mismatches": [], "reference_conditions": summary(0.99, 0.90)["conditions"]}
    status, why = g.verdict(summary(0.97, 0.96), c, ref)
    assert status == "FAILED" and "nominal" in why[0]
    assert g.verdict(summary(0.99, 0.96), c, ref)[0] == "PASSED"
    assert g.verdict(summary(0.99, 0.96), c, dict(ref, init_hash_mismatches=["x"]))[0] == "FAILED"
    status, why = g.verdict(summary(0.99, 0.96), c, dict(ref, spec_matches=False))
    assert status == "FAILED" and "another spec" in why[0]


def report_of(spec_sha, overrides, successes):
    scene = g.posture_scenes(PROTOCOL)[0]
    attempts = [{"success": s} for s in successes]
    return {"provenance": {"onnx_sha256": "r" * 64, "spec_sha256": spec_sha, "overrides": overrides},
            "summary": {"conditions": {}},
            "scenes": [{"id": scene.id, "scene": vars(scene), "init_hash": "h", "attempts": attempts}]}


def test_pairing_checks_the_spec_and_compares_attempt_by_attempt():
    mine = report_of(SPEC_SHA, {}, [True, False, True, True])["scenes"]
    p = g.paired(mine, report_of(SPEC_SHA, {}, [True, True, False, True]), SPEC_SHA, {})
    assert p["spec_matches"] and p["common_scenes"] == 1 and not p["init_hash_mismatches"]
    assert [x.rsplit("#", 1)[1] for x in p["reference_succeeds_this_fails"]] == ["1"]
    assert [x.rsplit("#", 1)[1] for x in p["this_succeeds_reference_fails"]] == ["2"]
    assert not g.paired(mine, report_of("other", {}, [True] * 4), SPEC_SHA, {})["spec_matches"]
    assert not g.paired(mine, report_of(SPEC_SHA, {"seeds": 4}, [True] * 4), SPEC_SHA, {})["spec_matches"]
    assert not g.paired(mine, report_of(SPEC_SHA, {}, [True] * 4), SPEC_SHA, {"seeds": 4})["spec_matches"]


def test_the_first_target_fills_the_latency_line():
    queue = sim2sim.CommandQueue((0.015, 0.030), np.random.default_rng(0))
    queue.reset(np.zeros(2))  # HOME, as Servos.reset leaves it
    first, second = np.array([0.5, -0.5]), np.array([0.6, -0.6])
    g.send_target(queue, True, 0.0, first)
    np.testing.assert_array_equal(queue.at(0.0), first)  # HOME never reaches the servos
    np.testing.assert_array_equal(queue.at(0.010), first)
    g.send_target(queue, False, 0.02, second)
    np.testing.assert_array_equal(queue.at(0.025), first)  # the second target still waits out its latency
    np.testing.assert_array_equal(queue.at(0.051), second)


def test_a_zero_push_in_the_spec_means_no_pushes():
    protocol = copy.deepcopy(PROTOCOL)
    scene = next(s for s in g.posture_scenes(protocol) if s.condition == "disturbed")
    p = g.params_for(scene, protocol, g.level_for(scene, protocol), np.random.default_rng(0), 14)
    assert p["pushes"] and p["push_mps"] == 0.2 and p["vin"] == scene.vin
    protocol["disturbed"]["push_mps"] = 0.0
    p = g.params_for(scene, protocol, g.level_for(scene, protocol), np.random.default_rng(0), 14)
    assert not p["pushes"] and p["push_mps"] == 0.0  # sample_params alone would push at 0.3 m/s
    nominal = g.posture_scenes(protocol)[0]
    assert not g.params_for(nominal, protocol, g.level_for(nominal, protocol), np.random.default_rng(0), 14)["pushes"]


def perturbations(**fb):
    params = copy.deepcopy(PROTOCOL["fallback"])
    params.update(fb)
    lo, hi = np.array(PROTOCOL["head_command_range_rad"]).T
    rng = np.random.default_rng(3)
    return g.SeatedPerturbations(params, rng, lambda: rng.uniform(lo, hi), tips=True), lo, hi


def test_tips_kick_the_nose_up_in_the_body_frame():
    pert, *_ = perturbations(tip_prob=1.0, tip_interval_s=[0.1, 0.1], jerk_prob=0.0, head_resample_s=[99, 99])
    qvel = np.zeros(6)
    pert.step(0.0, np.zeros(4), qvel)
    assert not qvel.any()  # not yet due
    pert.step(0.1, np.zeros(4), qvel)
    assert pert.counts["tips"] == 1
    assert 1.5 <= -qvel[4] <= 3.25  # -y in the body frame: nose up, backward (the training's seated_backward_tip)
    assert abs(qvel[3]) <= 0.3 * -qvel[4] and qvel[5] == 0.0 and not qvel[:3].any()


def test_jerks_flip_or_resample_the_head_command_and_resamples_follow_their_interval():
    pert, lo, hi = perturbations(jerk_prob=1.0, jerk_flip_frac=1.0, jerk_interval_s=[0.3, 0.3], head_resample_s=[99, 99])
    cmd = np.array([0.1, -0.2, 0.3, -0.05])
    np.testing.assert_allclose(pert.step(0.3, cmd, np.zeros(6)), -cmd)  # a sign flip
    pert, lo, hi = perturbations(jerk_prob=1.0, jerk_flip_frac=0.0, jerk_interval_s=[0.3, 0.3], head_resample_s=[99, 99])
    fresh = pert.step(0.3, cmd, np.zeros(6))
    assert not np.allclose(fresh, cmd) and np.all((fresh >= lo) & (fresh <= hi))  # a fresh sample in range
    pert, *_ = perturbations(jerk_prob=0.0, head_resample_s=[2.0, 2.0])
    for t in np.arange(0.0, 6.01, 0.02):
        pert.step(float(t), cmd, np.zeros(6))
    assert pert.counts["head_resamples"] == 3 and pert.counts["jerks"] == 0  # at 2, 4 and 6 s


def test_a_head_resting_counts_over_the_whole_held_part():
    tr = make_traces(["sit", "sit"], lambda x: 0.06 if x >= 1.0 else 0.115)
    early = head(7.0, 7.2, 1.0)  # 1 s into a sit hold, long before the last window
    assist = head(0.5, 0.8, 1.0)  # before the arrival
    settled = head(1.5, 1.6, 1.0)  # after the arrival
    a = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [assist], None, None, CRIT)
    assert a[0]["success"] and a[0]["held_from_s"] == pytest.approx(1.0)
    a = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [settled, early], None, None, CRIT)
    assert a[0]["reasons"] == ["head_rest_in_hold"] and a[1]["reasons"] == ["head_rest_in_hold"]
    assert a[1]["transition"] == "hold" and a[1]["held_from_s"] == 6.0


# -- short scenes on a stand-in robot ------------------------------------------------------------------------------
ROBOT = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="trunk_base" pos="0 0 0.125">
      <freejoint/>
      <geom name="trunk_collision" type="box" size="0.03 0.03 0.02" mass="0.4"/>
      <site name="imu"/>
      <body name="bearing_roll" pos="0 -0.02 -0.02"><geom type="sphere" size="0.005" mass="0.005"/></body>
      <body name="leg" pos="0 0 -0.03">
        <joint name="j1" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.04" size="0.008" mass="0.05"/>
        <body name="foot" pos="0 0 -0.05">
          <joint name="j2" axis="0 1 0" range="-1 1"/>
          <geom name="left_foot_collision" type="box" size="0.03 0.02 0.005" pos="0 0.02 0" mass="0.02"/>
          <geom name="right_foot_collision" type="box" size="0.03 0.02 0.005" pos="0 -0.02 0" mass="0.02"/>
        </body>
      </body>
      <body name="neck" pos="0.02 0 0.03">
        <joint name="neck_pitch" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.03" size="0.006" mass="0.02"/>
        <body name="head" pos="0 0 0.03">
          <joint name="head_pitch" axis="0 1 0" range="-1.5 1.5"/>
          <joint name="head_yaw" axis="0 0 1" range="-1.5 1.5"/>
          <joint name="head_roll" axis="1 0 0" range="-1.5 1.5"/>
          <geom name="jaw_soft" type="sphere" size="0.015" mass="0.03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1" kp="0.5"/><position joint="j2" kp="0.5"/><position joint="neck_pitch" kp="0.5"/>
    <position joint="head_pitch" kp="0.5"/><position joint="head_yaw" kp="0.5"/><position joint="head_roll" kp="0.5"/>
  </actuator>
  <sensor>
    <gyro name="imu_ang_vel" site="imu"/>
    <framequat name="orientation" objtype="site" objname="imu"/>
  </sensor>
</mujoco>
"""
JOINTS = ["j1", "j2", "neck_pitch", "head_pitch", "head_yaw", "head_roll"]


class StandIn:
    """A policy with the ONNX's interface: joint names, HOME, scale; records what it was shown."""

    def __init__(self, gain=0.0):
        self.joint_names, self.home, self.scale, self.gain = JOINTS, np.zeros(len(JOINTS)), 1.0, gain
        self.seen = []

    def __call__(self, obs):
        self.seen.append(obs.copy())
        return self.gain * np.ones(len(JOINTS))


@pytest.fixture
def assets(tmp_path):
    (tmp_path / "scene_hd1910_groundcontact.xml").write_text(ROBOT)
    return tmp_path


def short_spec():
    spec = copy.deepcopy(SPEC)
    spec["protocol"]["segment_s"] = 0.4
    spec["protocol"]["scenarios"] = {"stand_hold": {"start": "standing", "postures": ["stand", "sit"]}}
    spec["protocol"]["fallback"]["seconds"] = 0.4
    return spec


def test_the_head_command_reaches_the_policy_in_its_slot(assets):
    spec = short_spec()
    scene = g.Scene("posture", "stand_hold", "nominal", 7.4, 9, True)
    policy = StandIn()
    r = g.run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, policy=policy, keep_traces=True)
    assert r["error"] is None and len(r["attempts"]) == 2
    first, last = policy.seen[0], policy.seen[-1]
    cmd = np.array(r["traces"]["head_cmd"])
    np.testing.assert_allclose(first[-10:-6], cmd[0])
    np.testing.assert_allclose(last[-10:-6], cmd[-1])
    assert not np.allclose(cmd[0], cmd[-1])  # one head command per segment
    assert first[-13] == 0.0 and last[-13] == 1.0  # the posture flag: stand, then sit
    lo, hi = np.array(spec["protocol"]["head_command_range_rad"]).T
    assert np.all((cmd >= lo) & (cmd <= hi))


def test_a_scene_starts_the_same_for_every_policy_and_reruns_exactly(assets):
    spec = short_spec()
    scene = g.Scene("posture", "stand_hold", "disturbed", 8.0, 3, False)
    a = g.run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, policy=StandIn(0.0))
    b = g.run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, policy=StandIn(0.3))
    again = g.run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, policy=StandIn(0.0))
    assert a["error"] is None and b["error"] is None
    assert a["init_hash"] == b["init_hash"] == again["init_hash"]
    assert a["vin"] == 8.0
    assert again["impact_peak_N"] == a["impact_peak_N"] and again["attempts"] == a["attempts"]


def test_a_seated_start_needs_the_hd1910_joint_order_and_a_broken_scene_is_reported(assets):
    spec = short_spec()
    scene = g.Scene("fallback", "head_jerks", "nominal", 7.4, 0, True)
    with pytest.raises(AssertionError):  # the small stand-in's joints are not the HD-1910's
        g._run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, StandIn(), None, False)
    r = g.run_scene(scene, spec, None, assets, sim2sim.SERVO_PARAMS, policy=StandIn())
    assert "AssertionError" in r["error"]  # a broken scene is reported, not raised


# A stand-in with the HD-1910's 14 joints in its order, so that seated starts and the fall-back battery run end to end.
HD_JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
             "neck_pitch", "head_pitch", "head_yaw", "head_roll",
             "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]


def hd_robot() -> str:
    def leg(side, y):
        axes = ["0 0 1", "1 0 0", "0 1 0", "0 1 0", "0 1 0"]
        names = [f"{side}_{n}" for n in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
        xml, close = "", ""
        for i, (name, axis) in enumerate(zip(names, axes)):
            xml += (f'<body name="{name}_link" pos="0 {y if i == 0 else 0} -0.012">'
                    f'<joint name="{name}" axis="{axis}" range="-2 2"/>'
                    f'<geom type="capsule" fromto="0 0 0 0 0 -0.012" size="0.006" mass="0.02"/>')
            close += "</body>"
        foot = f'<geom name="{side}_foot_collision" type="box" size="0.03 0.015 0.004" pos="0 0 -0.012" mass="0.02"/>'
        return xml + foot + close
    head = ('<body name="neck" pos="0.02 0 0.025"><joint name="neck_pitch" axis="0 1 0" range="-2 2"/>'
            '<geom type="capsule" fromto="0 0 0 0 0 0.03" size="0.006" mass="0.02"/>'
            '<body name="head" pos="0 0 0.03"><joint name="head_pitch" axis="0 1 0" range="-2 2"/>'
            '<joint name="head_yaw" axis="0 0 1" range="-2 2"/><joint name="head_roll" axis="1 0 0" range="-2 2"/>'
            '<geom name="jaw_soft" type="sphere" size="0.015" mass="0.03"/></body></body>')
    actuators = "".join(f'<position joint="{j}" kp="0.5"/>' for j in HD_JOINTS)
    return (f'<mujoco><worldbody><geom name="floor" type="plane" size="0 0 0.05"/>'
            f'<body name="trunk_base" pos="0 0 0.125"><freejoint/>'
            f'<geom name="trunk_collision" type="box" size="0.035 0.035 0.02" mass="0.4"/><site name="imu"/>'
            f'{leg("left", 0.025)}{leg("right", -0.025)}{head}</body></worldbody>'
            f'<actuator>{actuators}</actuator><sensor><gyro name="imu_ang_vel" site="imu"/>'
            f'<framequat name="orientation" objtype="site" objname="imu"/></sensor></mujoco>')


class HdStandIn(StandIn):
    def __init__(self):
        super().__init__()
        self.joint_names, self.home = HD_JOINTS, np.zeros(len(HD_JOINTS))

    def __call__(self, obs):
        self.seen.append(obs.copy())
        return np.zeros(len(HD_JOINTS))


def test_a_fallback_scene_runs_end_to_end_with_its_perturbations(tmp_path):
    (tmp_path / "scene_hd1910_groundcontact.xml").write_text(hd_robot())
    spec = short_spec()
    spec["protocol"]["fallback"].update(seconds=1.0, jerk_interval_s=[0.1, 0.1], jerk_prob=1.0,
                                        tip_interval_s=[0.3, 0.3], tip_prob=1.0, head_resample_s=[0.5, 0.5])
    scene = g.Scene("fallback", "head_jerks_and_tips", "nominal", 7.4, 0, True)
    policy = HdStandIn()
    r = g.run_scene(scene, spec, None, tmp_path, sim2sim.SERVO_PARAMS, policy=policy, keep_traces=True)
    assert r["error"] is None, r["error"]
    m = r["fallback"]
    assert m["ticks"] == 50 and set(m) >= {"leaned_ticks", "leaned_at_end", "neck_tau_leaned_sum_Nm"}
    assert r["events"]["jerks"] >= 9 and r["events"]["tips"] >= 3 and r["events"]["head_resamples"] >= 1
    assert all(obs[-13] == 1.0 for obs in policy.seen)  # sit, throughout
    assert r["traces"]["tilt"][0] < 4.0 * np.sqrt(2) + 2.0  # a 4 degree seated start, a tick later


def test_contact_times_on_the_control_clock_and_boundaries_do_not_count():
    audit = g.ContactAudit(["world", "jaw"], head={1}, feet=set())
    audit.step(18.78000000000055 - 0.005, 0.005, {1: 3.0})
    audit.step(18.78000000000055 - 0.010 + 0.010, 0.005, {})
    ev = audit.finish()[0]
    assert ev["end_s"] == 18.78  # rounded: data.time sums 5 ms steps
    tr = make_traces(["sit", "sit"], lambda x: 0.06 if x >= 1.0 else 0.115)
    until = head(0.9, 1.0, 9.0)  # light, ends at the arrival
    at_boundary = head(6.0, 6.1, 9.0)  # starts at the first segment's end
    a = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [until, at_boundary], None, None, CRIT)
    assert a[0]["success"]  # neither the contact ending at the arrival nor the one starting at the segment's end
    assert a[1]["reasons"] == ["head_rest_in_hold"]  # the second segment holds the sit from 6.0 s
    exactly = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [head(1.0, 1.05, 9.0)], None, None, CRIT)
    assert exactly[0]["reasons"] == ["head_rest_in_hold"]  # 50 ms counts
    at_limit = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [head(3.0, 3.01, 16.0)], None, None, CRIT)
    assert at_limit[0]["reasons"] == ["head_impact"]  # 16 N counts once held
    on_the_way = g.score_attempts(tr, ["sit", "sit"], 6.0, "stand", [head(0.5, 0.6, 16.0)], None, None, CRIT)
    assert on_the_way[0]["success"] and on_the_way[0]["transition_head_impacts"][0]["peak_N"] == 16.0


def test_neck_subtree_follows_parent_links(assets):
    spec = mujoco.MjSpec.from_file(str(assets / "scene_hd1910_groundcontact.xml"))
    model = spec.compile()
    # the right hip bearing_roll, on the training's head-randomization list, is not head
    assert {model.body(b).name for b in g.neck_subtree(model)} == {"neck", "head"}
    assert {model.body(b).name for b in g.foot_bodies(model)} == {"foot"}


def test_the_gate_does_not_import_the_training_code():
    code = "import sys; sys.path.insert(0, %r); import sitstand_gate; " \
           "bad = [m for m in sys.modules if m.split('.')[0] in ('mjlab', 'mjlab_microduck', 'torch')]; " \
           "assert not bad, bad" % str(SCRIPTS)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_summary_and_report_from_scene_results(tmp_path):
    spec = copy.deepcopy(SPEC)
    ok = {"success": True, "reasons": [], "transition": "sit-down", "segment": 0}
    landed = dict(ok, transition_head_impacts=[{"body": "jaw_soft", "start_s": 0.9, "end_s": 1.0, "peak_N": 64.0,
                                                "peak_s": 0.9}])
    bad = {"success": False, "reasons": ["head_rest_in_hold"], "transition": "hold", "segment": 1,
           "head_rest_in_hold": [{"body": "jaw_soft", "start_s": 11.0, "end_s": 11.2, "peak_N": 1.0}]}
    results = []
    for s in g.posture_scenes(spec["protocol"]):
        attempts = [dict(landed) if s.seed == 1 and s.scenario == "stand_cycle" else dict(ok)] + [dict(ok)] * 2 + \
                   [dict(bad) if s.seed == 0 and s.scenario == "sit_hold" else dict(ok)]
        contacts = [{"body": "jaw_soft", "head": True, "start_s": 11.0, "end_s": 11.2, "duration_s": 0.2,
                     "peak_N": 1.0, "impulse_Ns": 0.1}] if s.seed == 0 and s.scenario == "sit_hold" else []
        standing = s.scenario == "stand_hold"  # a scenario without any non-foot contact has no impact peak
        results.append({"id": s.id, "scene": vars(s), "init_hash": "h", "fell_at_s": None, "error": None,
                        "attempts": attempts, "contacts": contacts, "impact_peak_N": 0.0 if standing else 5.0,
                        "impact_peak_s": None if standing else 1.0,
                        "impact_peak_bodies": [] if standing else ["trunk_base"]})
    for s in g.fallback_scenes(spec["protocol"]):
        results.append({"id": s.id, "scene": vars(s), "fell_at_s": None, "error": None, "contacts": [],
                        "fallback": {"ticks": 100, "leaned_ticks": 10, "leaned_at_end": s.seed % 2 == 0,
                                     "neck_tau_leaned_sum_Nm": 0.5, "error": None}})
    sm = g.summarize(results, spec)
    assert sm["conditions"]["nominal"]["attempts"] == 4 * 2 * 16 * 4
    # sit_hold seed 0 at two voltages, in each condition
    assert {c: len(v) for c, v in sm["head_failures"].items()} == {"nominal": 2, "disturbed": 2}
    assert sm["head_support"]["events"] == 0  # the only head contacts were failures
    # stand_cycle seed 1 at two voltages: recorded, not judged
    assert {c: v["attempts"] for c, v in sm["transition_head_impacts"].items()} == {"nominal": 2, "disturbed": 2}
    assert sm["transition_head_impacts"]["nominal"]["peak_N"] == 64.0
    fb = sm["fallback"]["head_jerks"]
    assert fb["time_leaned_back"] == pytest.approx(0.1) and fb["leaned_at_end"] == pytest.approx(0.5)
    assert fb["neck_tau_while_leaned_Nm"] == pytest.approx(0.05)
    status, _ = g.verdict(sm, spec["criteria"], None)
    assert status == "FAILED"
    picks = g.pick_videos(results, spec["protocol"])
    assert [p["scenario"] for p in picks] == list(spec["protocol"]["scenarios"])
    assert next(p for p in picks if p["scenario"] == "sit_hold")["rule"] == "first failed scene"
    report = {"verdict": status, "verdict_reasons": ["x"], "spec": spec, "summary": sm, "paired": None,
              "provenance": {"title": "t", "onnx": "p.onnx", "onnx_sha256": "0" * 64, "spec": "s", "spec_sha256": "1",
                             "overrides": {}, "assets": "a", "servo_sha256": "2" * 64, "code": "c", "scenes": 1,
                             "workers": 1, "elapsed_s": 1.0}}
    g.write_markdown(tmp_path, report)
    text = (tmp_path / "README.md").read_text()
    assert "Stage automatic check: FAILED" in text and "| sit_hold |" in text
    assert "| stand_hold | 0.0 | 0.0 | - |" in text
    assert "Falls (scenes): nominal 0, disturbed 0" in text and "Thresholds: nominal 98%, disturbed 80%" in text
    assert "Transition head impacts of at least 16 N (not judged; review them on the video): nominal 2 attempts" in text


# -- noise check -----------------------------------------------------------------------------------------------------
def _noisy(scenario, burst_s):
    p = object.__new__(g.NoisyPolicy)  # no ONNX: only the timing is under test
    sc = PROTOCOL["scenarios"][scenario]
    p.burst_s, p.postures, p.seg_s = burst_s, list(sc["postures"]), PROTOCOL["segment_s"]
    p.start_posture = "sit" if sc["start"] == "seated" else "stand"
    return p


def test_the_noise_burst_covers_the_start_of_each_sit_command_only():
    seg = PROTOCOL["segment_s"]
    stand = _noisy("stand_cycle", 0.5)  # standing start: sit, stand, sit, stand
    assert [stand.noisy(t) for t in (0.0, 0.48, 0.5, 1.0)] == [True, True, False, False]
    assert not stand.noisy(seg) and stand.noisy(2 * seg) and not stand.noisy(2 * seg + 0.5) and not stand.noisy(3 * seg)
    seated = _noisy("sit_cycle", 0.5)  # seated start: stand, sit, stand, sit — the first segment is a rise
    assert not seated.noisy(0.0) and seated.noisy(seg) and not seated.noisy(seg + 0.5) and seated.noisy(3 * seg + 0.2)
    assert not _noisy("sit_hold", 0.5).noisy(0.0)  # a hold is no sit command
    assert _noisy("stand_hold", None).noisy(7.3)  # without a burst, every tick is noisy


def test_the_noise_check_counts_sit_downs_and_warns_on_a_noise_started_policy():
    assert g.sit_downs({"scenario": "stand_cycle"}, PROTOCOL) == 2 and g.sit_downs({"scenario": "sit_cycle"}, PROTOCOL) == 2
    sit = lambda settled, ok, reasons=(): {"transition": "sit-down", "settled_s": settled, "success": ok,  # noqa: E731
                                           "reasons": list(reasons)}
    rise = {"transition": "stand-up", "settled_s": 0.3, "success": True, "reasons": []}
    stuck = [{"id": f"s{i}", "attempts": [sit(None, False, ["not_in_posture_at_end"]), rise] * 2} for i in range(4)]
    pushed = [{"id": f"s{i}", "attempts": [sit(0.9, False, ["head_impact"]), rise, sit(0.8, True), rise]}
              for i in range(4)]
    broken = [{"id": "s9", "scene": {"scenario": "stand_cycle"}, "error": "boom"}]
    mean, noisy = g.noise_counts(stuck, PROTOCOL), g.noise_counts(pushed + broken, PROTOCOL)
    assert (mean["attempts"], mean["seated"], mean["successes"]) == (8, 0, 0)
    assert (noisy["attempts"], noisy["seated"], noisy["successes"], noisy["head_failures"], noisy["broken"]) == (10, 8, 4, 4, 1)
    warning = g.noise_warning({"mean": mean, "act0.25": noisy}, 0.2)
    assert warning and "0%" in warning and "80% with act0.25" in warning
    assert g.noise_warning({"mean": noisy, "act0.25": noisy}, 0.2) is None
    # a state that went non-finite mid-scene keeps its attempts: broken, and the sit-down it cut short is not seated
    nonfinite = [{"id": "s8", "error": "non-finite state at 7.20 s",
                  "attempts": [sit(None, False, ["not_in_posture_at_end"]), rise, sit(0.5, False, ["error"]), rise]}]
    c = g.noise_counts(nonfinite, PROTOCOL)
    assert (c["attempts"], c["seated"], c["broken"]) == (2, 0, 1)


def test_the_noise_check_leaves_the_spec_and_the_verdict_alone():
    assert "noise" not in json.dumps(SPEC)  # its settings live in the code, so the criteria's sha256 is unchanged
    assert g.NOISE_CHECK["scenarios"] == ["stand_cycle", "sit_cycle"] and g.NOISE_CHECK["condition"] == "nominal"
    assert set(g.NOISE_CHECK["scenarios"]) <= set(PROTOCOL["scenarios"])
    assert len(g.noise_scenes(PROTOCOL)) == 2 * 2 * PROTOCOL["seeds"]

