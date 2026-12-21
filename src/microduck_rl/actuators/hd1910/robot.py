"""HD-1910 robots: the XL330 robot models with the HD-1910 actuator and mass."""

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from microduck_rl.actuators.hd1910.actuator import (
    HD1910_ACTUATOR_KWARGS,
    Hd1910ActuatorCfg,
    Hd1910BacklashActuatorCfg,
)
from microduck_rl.actuators.hd1910.mass import apply_hd1910_mass
from mjlab_microduck.robot.microduck_constants import (
    BACKLASH_HOME_FRAME,
    FULL_COLLISION,
    HOME_FRAME,
    get_allcollisions_backlash_spec,
    get_allcollisions_spec,
    get_backlash_spec,
    get_standup_spec,
    get_walk_backlash_spec,
    get_walk_spec,
)


def get_walk_hd1910_spec():
    return apply_hd1910_mass(get_walk_spec())


def get_walk_backlash_hd1910_spec():
    return apply_hd1910_mass(get_walk_backlash_spec())


MICRODUCK_WALK_HD1910_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_hd1910_spec,
    init_state=HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(Hd1910ActuatorCfg(**HD1910_ACTUATOR_KWARGS),),
        soft_joint_pos_limit_factor=0.9,
    ),
)

# ±1° serial play per servo, encoder on the output side (tasks/backlash.py).
MICRODUCK_WALK_BACKLASH_HD1910_ROBOT_CFG = EntityCfg(
    spec_fn=get_walk_backlash_hd1910_spec,
    init_state=BACKLASH_HOME_FRAME,
    collisions=(FULL_COLLISION,),
    articulation=EntityArticulationInfoCfg(
        actuators=(Hd1910BacklashActuatorCfg(**HD1910_ACTUATOR_KWARGS),),
        soft_joint_pos_limit_factor=0.9,
    ),
)


def _robot(spec_fn, backlash: bool, **actuator_kwargs) -> EntityCfg:
    cfg = Hd1910BacklashActuatorCfg if backlash else Hd1910ActuatorCfg
    return EntityCfg(
        spec_fn=spec_fn,
        init_state=BACKLASH_HOME_FRAME if backlash else HOME_FRAME,
        collisions=(FULL_COLLISION,),
        articulation=EntityArticulationInfoCfg(
            actuators=(cfg(**{**HD1910_ACTUATOR_KWARGS, **actuator_kwargs}),),
            soft_joint_pos_limit_factor=0.9,
        ),
    )


def get_groundcontact_hd1910_spec():
    return apply_hd1910_mass(get_standup_spec())


def get_groundcontact_backlash_hd1910_spec():
    return apply_hd1910_mass(get_backlash_spec())


def get_allcollisions_hd1910_spec():
    return apply_hd1910_mass(get_allcollisions_spec())  # keeps the named servo collision geoms


def get_allcollisions_backlash_hd1910_spec():
    return apply_hd1910_mass(get_allcollisions_backlash_spec())


# The servos with gear play: neck_pitch and head_pitch (servos 30 and 31), which carry the head. The hip servos have
# metal horns since 2026-12-10 and are modelled without play.
NECK_BACKLASH_JOINTS = ("neck_pitch", "head_pitch")


def keep_backlash_on(spec: mujoco.MjSpec, joints) -> mujoco.MjSpec:
    """Delete every passive_<joint>_backlash hinge of a backlash spec except those of ``joints``.

    Each hinge sits on its servo's body and axis (add_backlash.py), so without it the link follows the servo rigidly
    and the model is the plain one there; bodies, masses and geoms stay. The actuator and the encoder observations pair
    a servo with its hinge by name and read the servo alone where there is none (BacklashEncoderBamActuator,
    joint_pos_rel_backlash). Fails, before deleting anything, if a hinge of ``joints`` is missing.
    """
    passive = [j for j in spec.joints if j.name.startswith("passive_") and j.name.endswith("_backlash")]
    keep = {f"passive_{name}_backlash" for name in joints}
    missing = keep - {j.name for j in passive}
    if missing:
        raise KeyError(f"the spec has no {', '.join(sorted(missing))}")
    for joint in passive:
        if joint.name not in keep:
            spec.delete(joint)
    return spec


def get_allcollisions_neck_backlash_hd1910_spec():
    return apply_hd1910_mass(keep_backlash_on(get_allcollisions_backlash_spec(), NECK_BACKLASH_JOINTS))


# Ground-contact model: StandUp, SitStand, GroundPick, BallKick, Roulade.
MICRODUCK_GROUNDCONTACT_HD1910_ROBOT_CFG = _robot(get_groundcontact_hd1910_spec, backlash=False)
MICRODUCK_GROUNDCONTACT_BACKLASH_HD1910_ROBOT_CFG = _robot(get_groundcontact_backlash_hd1910_spec, backlash=True)
# The ground-contact robot for tasks with robotd's deployment chain (actions/robotd.py), whose
# action scale follows the battery: a 2S pack from full (8.4 V) down to about 7.0 V. The board
# read 7.63 V and 8.03 V on 2026-11-26. vin_min stays 7.0, so the cells near 7.0 V see no load sag.
ROBOTD_VIN_RANGE = (7.0, 8.4)
MICRODUCK_GROUNDCONTACT_ROBOTD_HD1910_ROBOT_CFG = _robot(
    get_groundcontact_hd1910_spec, backlash=False, vin_range=ROBOTD_VIN_RANGE
)
# The walk robot on the same battery, for the walk with robotd's chain.
MICRODUCK_WALK_ROBOTD_HD1910_ROBOT_CFG = _robot(get_walk_hd1910_spec, backlash=False, vin_range=ROBOTD_VIN_RANGE)
# Every part colliding: VelStand.
MICRODUCK_ALLCOLLISIONS_HD1910_ROBOT_CFG = _robot(get_allcollisions_hd1910_spec, backlash=False)
MICRODUCK_ALLCOLLISIONS_BACKLASH_HD1910_ROBOT_CFG = _robot(get_allcollisions_backlash_hd1910_spec, backlash=True)
# Every part colliding, play on the neck servos only: VelStand on the duck as rebuilt on 2026-12-10.
MICRODUCK_ALLCOLLISIONS_NECK_BACKLASH_HD1910_ROBOT_CFG = _robot(
    get_allcollisions_neck_backlash_hd1910_spec, backlash=True
)
