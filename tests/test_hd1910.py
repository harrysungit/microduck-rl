"""HD-1910 servo variant: parameters, mass model and task registration (CPU)."""

import hashlib
import re
from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest
from bam.model import load_model
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

from microduck_rl.actions.robotd import RobotdJointPositionActionCfg
from microduck_rl.actuators.hd1910.actuator import (
    PARAMS_JSON,
    PARAMS_SHA256,
    Hd1910ActuatorCfg,
    Hd1910BacklashActuatorCfg,
)
from microduck_rl.actuators.hd1910.mass import (
    LEG_MASS_KG,
    LEG_ROOTS,
    PAYLOAD_BODY,
    SERVO_DELTA_KG,
    TOTAL_MASS_KG,
    XL330_HOUSING_KG,
    apply_hd1910_mass,
    housing_inertia,
    servo_housings,
)
from microduck_rl.actuators.hd1910 import robot as hd1910_robot
from mjlab_microduck.robot.microduck_constants import (
    get_allcollisions_backlash_spec,
    get_allcollisions_spec,
    get_backlash_spec,
    get_standup_spec,
    get_walk_backlash_spec,
    get_walk_spec,
)
from microduck_rl.tasks import HD1910_SKILL_TASKS, HD1910_TASKS, _without_seated_fallback_hardening

TASK_IDS = [task_id for task_id, _, _ in HD1910_TASKS]


def test_params_are_luwu_m6():
    assert hashlib.sha256(PARAMS_JSON.read_bytes()).hexdigest() == PARAMS_SHA256


def test_params_load_with_feetech_control_law():
    assert type(load_model(str(PARAMS_JSON)).actuator).__name__ == "STS3215Actuator"


SPEC_FNS = [get_walk_spec, get_walk_backlash_spec, get_standup_spec, get_backlash_spec,
            get_allcollisions_spec, get_allcollisions_backlash_spec]
HOUSING_KG = XL330_HOUSING_KG + SERVO_DELTA_KG


def _below(model, root):
    """Ids of ``root`` and every body below it."""
    top, out = model.body(root).id, []
    for b in range(1, model.nbody):
        a = b
        while a not in (0, top):
            a = model.body_parentid[a]
        if a == top:
            out.append(b)
    return out


def _subtree_mass(model, root):
    return model.body_mass[_below(model, root)].sum()


def _rotation(quat):
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    return rot.reshape(3, 3)


def _point(mass, r):
    return mass * (r @ r * np.eye(3) - np.outer(r, r))


def _inertia_at_origin(model, b):
    """Body b's inertia about its frame's origin, in that frame."""
    rot = _rotation(model.body_iquat[b])
    return rot @ np.diag(model.body_inertia[b]) @ rot.T + _point(model.body_mass[b], model.body_ipos[b])


def _housing_frames(model):
    """Body id -> (centroid, rotation) of each XL330 housing, by its visual mesh geom."""
    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "xl330")
    frames = {}
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] == mesh \
                and not model.geom_contype[g] and not model.geom_conaffinity[g]:
            frames.setdefault(int(model.geom_bodyid[g]), []).append((model.geom_pos[g].copy(), _rotation(model.geom_quat[g])))
    return frames


@pytest.mark.parametrize("spec_fn", SPEC_FNS)
def test_mass_model(spec_fn):
    """21 g housings; legs, head and neck, trunk_base and the whole robot as weighed on 2026-11-28."""
    assert (TOTAL_MASS_KG, LEG_MASS_KG, LEG_ROOTS) == (0.8252, 0.1287, ("yaw2roll", "bearing_roll"))
    base = spec_fn().compile()
    model = apply_hd1910_mass(spec_fn()).compile()
    assert model.body_mass.sum() == pytest.approx(TOTAL_MASS_KG, abs=1e-9)

    housings = servo_housings(spec_fn())
    assert sum(len(points) for points in housings.values()) == 15
    frames = _housing_frames(model)
    for root in LEG_ROOTS:
        assert _subtree_mass(model, root) == pytest.approx(LEG_MASS_KG, abs=1e-9), root
        assert sum(len(frames.get(b, [])) for b in _below(model, root)) == 4, root
    # Head and neck: the model's bodies, each housing 3 g heavier; nothing else changes.
    for b in _below(model, "neck"):
        name = model.body(b).name
        gained = model.body_mass[b] - base.body_mass[b]
        assert gained == pytest.approx(SERVO_DELTA_KG * len(housings.get(name, [])), abs=1e-12), name
    assert _subtree_mass(model, "neck") == pytest.approx(0.2949, abs=1e-4)
    trunk = model.body(PAYLOAD_BODY).mass[0]
    assert trunk == pytest.approx(TOTAL_MASS_KG - 2 * LEG_MASS_KG - _subtree_mass(model, "neck"), abs=1e-9)
    assert trunk == pytest.approx(0.2729, abs=1e-4)
    assert len(housings[PAYLOAD_BODY]) == 2  # the hip-yaw servos stay on the trunk


@pytest.mark.parametrize("spec_fn", SPEC_FNS)
def test_legs_scale_all_but_their_housings(spec_fn):
    """A leg body is its housings (18 g uniform solid + 3 g at the centroid) and s times the rest, one s per leg."""
    before = apply_hd1910_mass(spec_fn(), leg_mass_kg=None).compile()
    after = apply_hd1910_mass(spec_fn()).compile()
    frames, solid = _housing_frames(before), housing_inertia(spec_fn())
    assert solid.trace() > 0 and np.allclose(solid, solid.T)
    legs = set()
    for root in LEG_ROOTS:
        leg = _below(before, root)
        legs |= set(leg)
        kept = HOUSING_KG * sum(len(frames.get(b, [])) for b in leg)
        assert kept == pytest.approx(0.084, abs=1e-12)
        s = (LEG_MASS_KG - kept) / (_subtree_mass(before, root) - kept)
        assert s == pytest.approx(0.0447 / 0.0570, abs=2e-3)  # 57.0 g scaled to 44.7 g
        for b in leg:
            hs = frames.get(b, [])
            h_mass = HOUSING_KG * len(hs)
            h_first = HOUSING_KG * sum((p for p, _ in hs), np.zeros(3))
            h_inertia = sum((r @ solid @ r.T + _point(HOUSING_KG, p) for p, r in hs), np.zeros((3, 3)))
            m0, m1 = before.body_mass[b], after.body_mass[b]
            assert m1 - h_mass == pytest.approx(s * (m0 - h_mass), abs=1e-12)
            np.testing.assert_allclose(m1 * after.body_ipos[b] - h_first, s * (m0 * before.body_ipos[b] - h_first),
                                       atol=1e-12)
            np.testing.assert_allclose(_inertia_at_origin(after, b) - h_inertia,
                                       s * (_inertia_at_origin(before, b) - h_inertia), atol=1e-12)
            if not hs:
                np.testing.assert_allclose(after.body_ipos[b], before.body_ipos[b], atol=1e-12)
    # Outside the legs only trunk_base's mass and inertia change.
    for b in range(1, before.nbody):
        if b in legs:
            continue
        np.testing.assert_allclose(after.body_ipos[b], before.body_ipos[b], atol=1e-12)
        if before.body(b).name != PAYLOAD_BODY:
            assert after.body_mass[b] == before.body_mass[b]
            np.testing.assert_allclose(after.body_inertia[b], before.body_inertia[b])


def test_mass_model_moves_com_toward_housings():
    spec = get_walk_spec()
    housings = servo_housings(spec)
    before = {name: np.array(spec.body(name).ipos) for name in housings}
    servo_total = get_walk_spec().compile().body_mass.sum() + SERVO_DELTA_KG * 15
    apply_hd1910_mass(spec, total_mass_kg=servo_total, leg_mass_kg=None)  # no payload, no weighing: housings only
    for name, points in housings.items():
        centroid = np.mean(points, axis=0)
        after = np.array(spec.body(name).ipos)
        assert np.linalg.norm(after - centroid) < np.linalg.norm(before[name] - centroid), name


def test_mass_model_rejects_a_lighter_total():
    with pytest.raises(ValueError):
        apply_hd1910_mass(get_walk_spec(), total_mass_kg=0.75)


def test_mass_model_rejects_a_leg_no_heavier_than_its_housings():
    with pytest.raises(ValueError, match="housings"):
        apply_hd1910_mass(get_walk_spec(), leg_mass_kg=0.084)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_task_uses_the_hd1910_robot(task_id):
    assert task_id in list_tasks()
    for play in (False, True):
        robot = load_env_cfg(task_id, play=play).scene.entities["robot"]
        (actuator,) = robot.articulation.actuators
        expected = Hd1910BacklashActuatorCfg if "Backlash" in task_id else Hd1910ActuatorCfg
        assert type(actuator) is expected
        assert actuator.json_path == str(PARAMS_JSON) and actuator.motor_name is None
        assert actuator.kp_fw == 5.0 and actuator.vin_range == (7.4, 8.0)
        assert actuator.delay_min_lag == 3 and actuator.delay_max_lag == 6
    assert load_rl_cfg(task_id).experiment_name == "velocity_hd1910"


def test_xl330_tasks_are_unchanged():
    for task_id in ("Mjlab-Velocity-Flat-MicroDuck", "Mjlab-Velocity-Flat-Backlash-MicroDuck"):
        (actuator,) = load_env_cfg(task_id).scene.entities["robot"].articulation.actuators
        assert actuator.motor_name == "xl330" and actuator.kp_fw == 200.0
        assert load_rl_cfg(task_id).experiment_name == "velocity"


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_backlash_tasks_use_the_dense_jacobian(task_id):
    expected = "dense" if "Backlash" in task_id else "auto"
    for play in (False, True):
        assert load_env_cfg(task_id, play=play).sim.mujoco.jacobian == expected



SKILL_IDS = [task_id for task_id, *_ in HD1910_SKILL_TASKS]


@pytest.mark.parametrize("task_id", SKILL_IDS)
def test_skill_task_runs_on_the_hd1910_robot(task_id):
    assert task_id in list_tasks()
    backlash = "Backlash" in task_id
    for play in (False, True):
        cfg = load_env_cfg(task_id, play=play)
        (actuator,) = cfg.scene.entities["robot"].articulation.actuators
        assert type(actuator) is (Hd1910BacklashActuatorCfg if backlash else Hd1910ActuatorCfg)
        assert actuator.json_path == str(PARAMS_JSON) and actuator.kp_fw == 5.0
        assert cfg.sim.mujoco.jacobian == ("dense" if backlash else "auto")
        if "BallKick" in task_id:
            assert "ball" in cfg.scene.entities
    assert load_rl_cfg(task_id).experiment_name.endswith("_hd1910")


ROBOTD_SITSTAND, SITSTAND = "Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd", "Mjlab-SitStand-Flat-MicroDuck-HD1910"
# (Robotd task, the plain HD-1910 task it is made from, the Robotd task's experiment)
ROBOTD_PAIRS = [
    (ROBOTD_SITSTAND, SITSTAND, "microduck_sitstand_robotd_hd1910"),
    ("Mjlab-Velocity-Flat-MicroDuck-HD1910-Robotd", "Mjlab-Velocity-Flat-MicroDuck-HD1910", "velocity_robotd_hd1910"),
    ("Mjlab-Roulade-Flat-MicroDuck-HD1910-Robotd", "Mjlab-Roulade-Flat-MicroDuck-HD1910", "microduck_roulade_robotd_hd1910"),
]


def _masked(cfg):
    """repr without addresses: the terrain's default spec_fn is a new lambda in every env cfg."""
    return re.sub(" at 0x[0-9a-f]+", "", repr(cfg))


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize(("robotd_id", "plain_id", "experiment"), ROBOTD_PAIRS)
def test_robotd_task_changes_only_the_target_chain_and_the_battery(robotd_id, plain_id, experiment, play):
    assert robotd_id in list_tasks()
    new, old = load_env_cfg(robotd_id, play=play), load_env_cfg(plain_id, play=play)
    a_new, a_old = new.actions["joint_pos"], old.actions["joint_pos"]
    assert type(a_old) is JointPositionActionCfg and type(a_new) is RobotdJointPositionActionCfg
    assert all(getattr(a_new, f.name) == getattr(a_old, f.name) for f in fields(a_old))
    assert (a_new.voltage_adapt, a_new.nominal_voltage, a_new.head_lowpass, a_new.legs_lowpass) == (True, 7.4, 0.5, 0.7)
    assert list(new.actions) == list(old.actions) == ["joint_pos"]
    r_new, r_old = new.scene.entities["robot"], old.scene.entities["robot"]
    (s_new,), (s_old,) = r_new.articulation.actuators, r_old.articulation.actuators
    assert type(s_new) is type(s_old)
    assert s_old.vin_range == (7.4, 8.0) and s_new.vin_range == (7.0, 8.4)
    assert {**vars(s_new), "vin_range": None} == {**vars(s_old), "vin_range": None}  # P 5 and the rest unchanged
    assert r_new.spec_fn is r_old.spec_fn
    assert _masked(replace(r_new, articulation=replace(r_new.articulation, actuators=()))) == \
        _masked(replace(r_old, articulation=replace(r_old.articulation, actuators=())))
    assert _masked(replace(new.scene, entities={**new.scene.entities, "robot": None})) == \
        _masked(replace(old.scene, entities={**old.scene.entities, "robot": None}))
    for f in fields(new):  # rewards, events, curricula, commands, observations, terminations, sim, ...
        if f.name not in ("actions", "scene"):
            assert _masked(getattr(new, f.name)) == _masked(getattr(old, f.name)), f.name
    assert load_rl_cfg(robotd_id) == replace(load_rl_cfg(plain_id), experiment_name=experiment, run_name=experiment)


STAGE1_SITSTAND = "Mjlab-SitStand-Stage1-Flat-MicroDuck-HD1910-Robotd"
# What Pollen's 77ffadf added to the sit-stand config of c832147, stage 1 of the official recipe.
HARDENING = {"rewards": ["neck_strain_leaned"], "events": ["seated_head_jerk", "seated_tip"],
             "curriculum": ["seated_head_jerk_prob", "seated_tip_range"]}


@pytest.mark.parametrize("play", [False, True])
def test_sitstand_stage1_is_the_robotd_task_without_the_seated_fallback_hardening(play):
    assert STAGE1_SITSTAND in list_tasks()
    stage1, stage2 = load_env_cfg(STAGE1_SITSTAND, play=play), load_env_cfg(ROBOTD_SITSTAND, play=play)
    for f in fields(stage2):
        one, two = getattr(stage1, f.name), getattr(stage2, f.name)
        if f.name not in HARDENING:
            # the terrain's default spec_fn is a new lambda in every env cfg: mask addresses
            assert re.sub(" at 0x[0-9a-f]+", "", repr(one)) == re.sub(" at 0x[0-9a-f]+", "", repr(two)), f.name
            continue
        assert all(name in two for name in HARDENING[f.name]), f.name  # the Robotd task keeps them
        assert list(one) == [name for name in two if name not in HARDENING[f.name]], f.name
        assert all(repr(one[name]) == repr(two[name]) for name in one), f.name
    action = stage1.actions["joint_pos"]
    assert type(action) is RobotdJointPositionActionCfg
    assert (action.voltage_adapt, action.nominal_voltage, action.head_lowpass, action.legs_lowpass) == (True, 7.4, 0.5, 0.7)
    assert stage1.scene.entities["robot"].spec_fn is stage2.scene.entities["robot"].spec_fn
    (actuator,) = stage1.scene.entities["robot"].articulation.actuators
    assert actuator.vin_range == (7.0, 8.4)


def test_sitstand_stage1_resumes_into_the_robotd_task():
    assert load_rl_cfg(STAGE1_SITSTAND) == load_rl_cfg(ROBOTD_SITSTAND)
    assert load_rl_cfg(STAGE1_SITSTAND).experiment_name == "microduck_sitstand_robotd_hd1910"


def test_sitstand_stage1_cut_fails_without_the_hardening():
    cfg = load_env_cfg(ROBOTD_SITSTAND)
    del cfg.events["seated_tip"]
    with pytest.raises(KeyError, match=r"events\.seated_tip"):
        _without_seated_fallback_hardening(cfg)
    assert "neck_strain_leaned" in cfg.rewards and "seated_head_jerk" in cfg.events  # nothing taken out
    with pytest.raises(KeyError, match="neck_strain_leaned"):
        _without_seated_fallback_hardening(load_env_cfg(STAGE1_SITSTAND))


def test_velstand_hd1910_never_downloads_xl330_teachers():
    bc = load_rl_cfg("Mjlab-VelStand-Flat-MicroDuck-HD1910").algorithm.bc_cfg
    assert bc["wandb_run_path"] is None and bc["anchor_wandb_run_path"] is None
    assert bc["checkpoint_path"] and bc["anchor_checkpoint_path"]


def test_two_stage_pairs_share_an_experiment():
    for first, second in (("Mjlab-GroundPick-Flat-MicroDuck-HD1910", "Mjlab-GroundPick-Flat-Backlash-MicroDuck-HD1910"),
                          ("Mjlab-BallKickLeft-Flat-MicroDuck-HD1910", "Mjlab-BallKickLeft-Flat-Backlash-MicroDuck-HD1910"),
                          ("Mjlab-VelStand-Flat-MicroDuck-HD1910", "Mjlab-VelStand-Rough-Backlash-MicroDuck-HD1910"),
                          ("Mjlab-Velocity-Flat-MicroDuck-HD1910", "Mjlab-Velocity-Flat-Backlash-MicroDuck-HD1910"),
                          ("Mjlab-SitStand-Stage1-Flat-MicroDuck-HD1910-Robotd", "Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd")):
        assert load_rl_cfg(first).experiment_name == load_rl_cfg(second).experiment_name


@pytest.mark.parametrize("name", [n for n in dir(hd1910_robot) if n.startswith("MICRODUCK_") and n.endswith("_ROBOT_CFG")])
def test_every_hd1910_robot_has_the_build_mass(name):
    cfg = getattr(hd1910_robot, name)
    model = cfg.spec_fn().compile()
    assert model.body_mass.sum() == pytest.approx(TOTAL_MASS_KG, abs=1e-9)
    # As weighed on 2026-11-28, within 0.1 g: legs 128.7 g, trunk 272.9 g, head and neck as modelled.
    for root, grams in (("yaw2roll", 128.7), ("bearing_roll", 128.7), ("neck", 294.9)):
        assert 1e3 * _subtree_mass(model, root) == pytest.approx(grams, abs=0.1), root
    assert 1e3 * model.body(PAYLOAD_BODY).mass[0] == pytest.approx(272.9, abs=0.1)
    assert 1e3 * model.body_mass.sum() == pytest.approx(825.2, abs=0.1)
    (actuator,) = cfg.articulation.actuators
    assert type(actuator) is (Hd1910BacklashActuatorCfg if "BACKLASH" in name else Hd1910ActuatorCfg)


NECK_BACKLASH = "Mjlab-VelStand-Flat-NeckBacklash-MicroDuck-HD1910"
NECK_HINGES = {"passive_neck_pitch_backlash", "passive_head_pitch_backlash"}


def _hinges(model):
    return {model.joint(i).name for i in range(model.njnt)
            if model.joint(i).name.startswith("passive_") and model.joint(i).name.endswith("_backlash")}


def test_neck_backlash_robot_has_play_on_the_neck_servos_only():
    model = hd1910_robot.get_allcollisions_neck_backlash_hd1910_spec().compile()
    full = hd1910_robot.get_allcollisions_backlash_hd1910_spec().compile()
    plain = hd1910_robot.get_allcollisions_hd1910_spec().compile()
    assert hd1910_robot.NECK_BACKLASH_JOINTS == ("neck_pitch", "head_pitch")
    assert _hinges(model) == NECK_HINGES and len(_hinges(full)) == 14
    assert model.nv == plain.nv + 2 == full.nv - 12
    for hinge in NECK_HINGES:  # the full backlash model's hinge: ±1°, its damping, armature and stiff limit
        m, f = model.joint(hinge), full.joint(hinge)
        np.testing.assert_array_equal(m.range, f.range)
        assert m.range[1] == pytest.approx(np.deg2rad(1.0)) and m.range[0] == pytest.approx(-np.deg2rad(1.0))
        for field in ("solref", "solimp"):
            np.testing.assert_array_equal(getattr(m, field), getattr(f, field))
        for arr in ("dof_damping", "dof_armature", "dof_frictionloss"):
            assert getattr(model, arr)[m.dofadr[0]] == getattr(full, arr)[f.dofadr[0]]
    # Everything else is the plain all-collisions HD-1910 model: bodies, masses, geoms and the servo joints.
    np.testing.assert_array_equal(model.body_mass, plain.body_mass)
    np.testing.assert_array_equal(model.body_inertia, plain.body_inertia)
    np.testing.assert_array_equal(model.geom_size, plain.geom_size)
    for i in range(plain.njnt):
        p = plain.joint(i)
        m = model.joint(p.name)
        np.testing.assert_array_equal(m.range, p.range)
        for arr in ("dof_damping", "dof_armature", "dof_frictionloss"):
            np.testing.assert_array_equal(getattr(model, arr)[m.dofadr[0]], getattr(plain, arr)[p.dofadr[0]])


def test_keep_backlash_on_fails_before_deleting_on_a_missing_hinge():
    with pytest.raises(KeyError, match="passive_neck_pitch_backlash"):
        hd1910_robot.keep_backlash_on(get_allcollisions_spec(), hd1910_robot.NECK_BACKLASH_JOINTS)
    spec = get_allcollisions_backlash_spec()
    with pytest.raises(KeyError, match="passive_tail_backlash"):
        hd1910_robot.keep_backlash_on(spec, ("neck_pitch", "tail"))
    assert len(_hinges(spec.compile())) == 14


@pytest.mark.parametrize("play", [False, True])
def test_neck_backlash_velstand_is_the_flat_velstand_with_neck_play(play):
    from mjlab_microduck.tasks import mdp as microduck_mdp

    cfg = load_env_cfg(NECK_BACKLASH, play=play)
    flat = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck-HD1910", play=play)
    robot = cfg.scene.entities["robot"]  # load_env_cfg hands out copies
    assert robot.spec_fn is hd1910_robot.get_allcollisions_neck_backlash_hd1910_spec
    assert _masked(robot) == _masked(hd1910_robot.MICRODUCK_ALLCOLLISIONS_NECK_BACKLASH_HD1910_ROBOT_CFG)
    assert cfg.sim.mujoco.jacobian == "dense"
    for part in ("events", "curriculum", "commands", "terminations", "actions"):
        assert _masked(getattr(cfg, part)) == _masked(getattr(flat, part)), part
    assert list(cfg.rewards) == list(flat.rewards)
    for name in cfg.rewards:  # the two the backlash variant scopes to the servo joints differ in that only
        if name not in ("dof_pos_limits", "pose"):
            assert _masked(cfg.rewards[name]) == _masked(flat.rewards[name]), name
    for group in ("actor", "critic"):
        terms, flat_terms = cfg.observations[group].terms, flat.observations[group].terms
        assert list(terms) == list(flat_terms)
        assert terms["joint_pos"].func is microduck_mdp.joint_pos_rel_backlash
        assert terms["joint_vel"].func is microduck_mdp.joint_vel_rel_backlash
        for name in terms:
            if name not in ("joint_pos", "joint_vel"):
                assert _masked(terms[name]) == _masked(flat_terms[name]), (group, name)
    # Same experiment and teachers as the flat VelStand: a warm start or resume finds the same runs.
    assert _masked(load_rl_cfg(NECK_BACKLASH)) == _masked(load_rl_cfg("Mjlab-VelStand-Flat-MicroDuck-HD1910"))


NECK_BACKLASH_MIRROR = "Mjlab-VelStand-Flat-NeckBacklash-Mirror-MicroDuck-HD1910"


@pytest.mark.parametrize("play", [False, True])
def test_neck_backlash_mirror_velstand_is_the_neck_backlash_one_with_the_mirror_loss(play):
    from mjlab_microduck.tasks.symmetry import SYMMETRY_CFG

    assert _masked(load_env_cfg(NECK_BACKLASH_MIRROR, play=play)) == _masked(load_env_cfg(NECK_BACKLASH, play=play))
    rl, base = load_rl_cfg(NECK_BACKLASH_MIRROR), load_rl_cfg(NECK_BACKLASH)
    assert base.algorithm.symmetry_cfg is None
    assert rl.algorithm.symmetry_cfg == SYMMETRY_CFG
    assert rl.algorithm.symmetry_cfg["use_mirror_loss"] and not rl.algorithm.symmetry_cfg["use_data_augmentation"]
    assert rl.algorithm.symmetry_cfg["mirror_loss_coeff"] == 0.5
    # Same experiment and teachers: a warm start and the anchor find the same runs.
    assert _masked(replace(rl, algorithm=replace(rl.algorithm, symmetry_cfg=None))) == _masked(base)


def test_upstream_mirror_maps_the_observation_and_the_actions_back_onto_themselves():
    import torch
    from tensordict import TensorDict
    from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry

    g = torch.Generator().manual_seed(0)
    actor, critic, act = (torch.randn(16, n, generator=g) for n in (61, 7, 14))
    once, act_once = microduck_vel_symmetry(None, TensorDict({"actor": actor, "critic": critic}, batch_size=[16]), act)
    assert torch.equal(once["actor"][:16], actor) and torch.equal(act_once[:16], act)
    assert not torch.equal(once["actor"][16:], actor) and not torch.equal(act_once[16:], act)
    twice, act_twice = microduck_vel_symmetry(
        None, TensorDict({"actor": once["actor"][16:], "critic": critic}, batch_size=[16]), act_once[16:])
    assert torch.equal(twice["actor"][16:], actor) and torch.equal(act_twice[16:], act)
