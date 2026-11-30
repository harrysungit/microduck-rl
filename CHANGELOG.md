# Changelog

## Unreleased

- Withdrawn: the sit-stand acceptance of 0.1.0. The gate scored end states
  only; the policy's head hit the ground on the way down in simulation, and
  it sat down too hard on a robot.
- The other skills of 0.1.0 passed checks in simulation only. None of the
  policies trained so far has passed a robot test or a review of full-motion
  videos; none is a candidate for a robot.
- `scripts/check_upstream.py`: what changed in Pollen's microduck_rl and its
  released policies since the pin; it only reports.
- Every training run writes `CODE_IDENTITY.json`: commits, local changes,
  untracked sources, the launcher and package versions.
- `env/setup.sh` honours `MICRODUCK_RL_DEPS`, so one environment outside the
  checkout can serve several worktrees.
- `Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd`: sit-stand trained with the
  targets robotd sends (`7.4 V / battery` action scale, low-pass 0.5 head /
  0.7 legs) over a 7.0–8.4 V battery. sim2sim's robotd levels (`L0-robotd`,
  `L3-robotd*`) run the same arithmetic, and every sit-stand report gives each
  transition's net turn.
- `Mjlab-SitStand-Stage1-Flat-MicroDuck-HD1910-Robotd`: stage 1 of the
  official two-stage sit-stand recipe, with robotd's chain. It is the Robotd
  task without the seated fall-back hardening that Pollen added for stage 2
  (the `neck_strain_leaned` reward, the `seated_head_jerk` and `seated_tip`
  events and their curricula), as in Pollen's stage-1 config (c832147). It
  shares the Robotd task's experiment, so stage 2 resumes from its last
  checkpoint.
- `scripts/sitstand_gate.py`: the sit-stand gate, on the training's physics
  with robotd's chain. Each posture command is an attempt; a fall or a
  broken scene stays in the denominator. The head must not hit the ground
  (16 N, about twice the robot's weight) nor rest on it for 50 ms once the
  posture is held, and in the last 2 s be within 0.2 rad of its command;
  lighter head support during a transition is recorded, not judged.
  The first policy target fills the servo latency line, as the training's
  delay buffer does after a reset. Every 5 ms step records non-foot
  ground contacts with force and impulse. Falls, head failures and broken
  scenes fail it in the nominal condition; success thresholds are 98%
  nominal and 80% disturbed, set on kissqy's sit-stand policy (512/512 and
  85.5%). Pollen's seated fall-back metrics are reported, not judged.
- sim2sim's `seated_pose` takes the largest tilt; its draws do not change.
- `sitstand_gate.py --noise-check`: a report, not part of the verdict, on
  whether sit-downs need the training's action noise. The nominal
  stand_cycle and sit_cycle scenes run on the mean and with 0.2 rad noise
  (0.25 sigma on every action; 1 sigma in the first 0.5 s of each sit
  command); seated more often with noise by more than 0.2 is a warning.
  `--noise-check-only` runs only that. The spec and its sha256 are unchanged.
- `scripts/robotd_flow.py`: sit-stand and roulade the way robotd runs them,
  in the training world. The gait holds the stand and takes over after the
  skill's window (1 s for the roulade and for the sit-stand rise). The last
  action carries over, and so does the low-pass state when the task has
  robotd's action term (the -Robotd tasks); each tick's observation carries
  that tick's command. Reports success over many worlds (clean and trained):
  a sit needs the gate's height and tilt, a fall or reset fails, head impacts
  count in the sit, the rise and the hand-off. Records one clean video.
  Refuses a gait network or a world with another observation size, joint
  order, home pose or action scale.
- Tests clear `MICRODUCK_RL_*` from the environment: under `env/activate.sh`
  the upstream-check test fetched its fixture into the shared review cache.
- The HD-1910 mass model takes the masses weighed on our duck (2026-11-28,
  metal servo horns fitted): 128.7 g per leg, 567.8 g for the head, trunk and
  battery, 825.2 g in all (it was 0.82 kg, with 141.0 g legs). A leg keeps
  its four 21 g servo housings and scales the rest of its mass and inertia;
  the head and neck keep the model's 294.9 g, since how head and trunk split
  was not weighed; `trunk_base` takes the rest, 272.9 g. Every HD-1910 robot
  and task, and the sim2sim scenes, use it.
- `Mjlab-Velocity-Flat-MicroDuck-HD1910-Robotd` and
  `Mjlab-Roulade-Flat-MicroDuck-HD1910-Robotd`: the walk and the forward roll
  with robotd's chain over a 7.0–8.4 V battery, made as the Robotd sit-stand
  is; everything else is the plain HD-1910 task's. The walk's robot is the
  walk model on that battery.
- `Mjlab-StandUp-Flat-MicroDuck-HD1910-Robotd` and
  `Mjlab-VelStand-Flat-MicroDuck-HD1910-Robotd`: the stand-up and the walk
  that gets up, with robotd's chain over the same battery, made the same
  way; everything else is the plain HD-1910 task's. VelStand's robot is the
  all-collisions model on that battery. Its behaviour cloning reads the same
  `HD1910_STAND_EXPERT` and `HD1910_WALK_ANCHOR` as the plain VelStand; each
  task has an experiment of its own (`microduck_stand_robotd_hd1910`,
  `velstand_robotd_hd1910`).

## 0.1.0 (2026-11-06)

First release.

- HD-1910 servo: actuator model, mass model, 15 HD-1910 versions of the
  official tasks.
- ROCm: runtime patches that make mjlab and MuJoCo Warp fast on gfx1151
  (7.3x a plain port at 4096 worlds), two MuJoCo Warp fixes, a pinned
  environment with one setup script.
- Acceptance gate, sim2sim in MuJoCo C, evaluation tools, an unattended
  training queue, throughput and profiling scripts.
- Five skills accepted in simulation: walk and get up, stand up, sit and
  stand, kick, pick from the ground.

### Known limitations

- No policy has run on a robot. The HD-1910 servo model is borrowed, not
  identified on our servos, and the robot's mass is a placeholder.
- Trained policies are not published yet.
- The Roulade does not pass its contract; the ground pick has no sim2sim yet;
  the kick and pick contracts are drafts.
- Tested on gfx1151 only. `env/setup.sh` has not been run end to end on a
  clean machine.
