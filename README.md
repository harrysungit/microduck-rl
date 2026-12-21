# microduck-rl

[English](README.md) | [中文](README.zh.md)

Train [Microduck](https://github.com/pollen-robotics/microduck) on AMD GPUs
with ROCm, with extra tasks for robots fitted with Feetech HD-1910 servos.

`microduck-rl` is an independent extension package. It uses Pollen Robotics'
official [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl) as a
pinned dependency without changing its source. It registers HD-1910 tasks
alongside the official ones through [mjlab](https://github.com/mujocolab/mjlab)'s
`mjlab.tasks` entry point and uses the upstream `train`, `play` and export
commands. This repository adds ROCm setup, training queues, and policy
evaluation in the training simulator and in plain MuJoCo.

## Hardware and software

| Item | Tested configuration |
|---|---|
| GPU | Strix Halo / Radeon 8060S (`gfx1151`) |
| OS | Linux |
| Host ROCm | 7.2 at `/opt/rocm`, used to build Warp |
| Python | `/usr/bin/python3` is Python 3.12 with `venv` support |

Setup needs Bash, Git, `patch`, and network access. The script selects a
`gfx1151` PyTorch build and compiles Warp for `gfx1151`. For another AMD GPU,
check both settings and rerun the environment check and the full quickstart.
[Dependency pins](env/pins.toml) · [ROCm implementation and troubleshooting](docs/ROCM.md)

## Quickstart

After cloning and entering the repository, run the remaining commands from its
root. The example trains
HD-1910 flat-ground walking from scratch and uses the resulting policy through
export and evaluation.

### 1. Install and check the environment

```bash
git clone https://github.com/harrysungit/microduck-rl.git
cd microduck-rl
bash env/setup.sh
source env/activate.sh
```

Setup runs `env/check_env.py` at the end. Continue when the PyTorch GPU, Warp
HIP device and kernel, ROCm patch, and task registration checks all show `ok`.
In a new terminal, run `source env/activate.sh` and use
`python env/check_env.py` to check again. PyTorch and Warp use `cuda:0` for the
first visible AMD GPU.

By default, the environment, dependencies, and caches live in `.venv/`,
`.deps/`, and `.cache/`. To put them elsewhere, set `MICRODUCK_RL_VENV`,
`MICRODUCK_RL_DEPS`, and `MICRODUCK_RL_CACHE` before setup and activation.

### 2. Train briefly, export, and run acceptance

```bash
python scripts/queue_runner.py \
    --queue queues/hd1910_skills.json --only W0 --dry-run
```

`--dry-run` uses the GPU. It runs `W0` with 64 parallel environments, at most
six iterations, and a checkpoint every two iterations. It then exports an
ONNX policy and runs a reduced walking acceptance check.

The terminal prints the path to `state.json`. Read `stages.W0.final_checkpoint`
for the checkpoint path and `stages.W0.res` for the export directory. The
export directory should contain `policy.onnx`, `summary.json`, and
`acceptance.json`. If a file is missing, look at `queue.log` and `W0_*.log` next
to `state.json`.

The policy verdict is in `acceptance.json` under `verdict`. The acceptance
script can exit with code 0 after writing a report with a `FAILED` verdict.
Use this short run to check the workflow, then evaluate policy quality after
a full training run.

### 3. Run the same ONNX in independent MuJoCo simulation

Set `RESULT_DIR` to `stages.W0.res` from the previous step. Start with one CPU
walking scenario, `L3`.

```bash
RESULT_DIR='Replace with the W0 export directory'
python scripts/sim2sim_assets.py --out-dir "$RESULT_DIR/sim2sim-assets"
python scripts/sim2sim.py --task walk --levels L3 \
    --onnx "$RESULT_DIR/policy.onnx" \
    --assets "$RESULT_DIR/sim2sim-assets" \
    --out-dir "$RESULT_DIR/sim2sim"
```

Read `sim2sim/README.md` and `sim2sim/metrics.json`. Check that the ONNX hash
in the report matches `summary.json`. Choose scenarios for the skill you are
evaluating. Use `--task walk --levels up-side up-front up-back` to test a get-up
policy.

## Full training

### Train and export one task

The command below uses the same walking task at full scale. Run the quickstart
first, then choose the environment count and iteration budget for the memory
and time you have available.

```bash
TASK=Mjlab-Velocity-Flat-MicroDuck-HD1910
train "$TASK" --env.scene.num-envs 4096 --env.sim.njmax 160 \
    --agent.max-iterations 10000 --agent.logger tensorboard
```

Find the logs and `model_*.pt` under
`logs/rsl_rl/velocity_hd1910/<run>/`. Use `tensorboard --logdir logs/rsl_rl` to
view the training curves. `njmax` is the constraint-row budget per simulated
environment. Use the budget for your task. Training stops with
`ConstraintBudgetExceeded` if the task exceeds it.

Set `RUN_DIR` to the training directory and `CHECKPOINT` to the `.pt` file you
want to evaluate. `summarize_run.py` uses Pollen's exporter, which embeds
observation normalization in the ONNX. The summary records the model hash,
stack versions, and training curves.

```bash
RUN_DIR='Replace with the training run directory'
CHECKPOINT='Replace with the selected checkpoint path'
RESULT_DIR="$RUN_DIR/eval"

python scripts/summarize_run.py "$TASK" "$RUN_DIR" \
    --checkpoint "$CHECKPOINT" --out-dir "$RESULT_DIR"

python scripts/acceptance.py --task "$TASK" --spec velocity \
    --checkpoint "$CHECKPOINT" --onnx "$RESULT_DIR/policy.onnx" \
    --out-dir "$RESULT_DIR"
```

Run the CPU simulation commands in the quickstart on this ONNX. Walking
acceptance uses fixed speed commands in the training simulator. Independent
simulation uses plain MuJoCo and a separate servo loop.
[ONNX and robotd interface](docs/DEPLOY.md)

### Warm starts, resumes, and queues

- To resume manually, keep the original task and experiment name. Add
  `--agent.resume True --agent.load-run <run directory name> --agent.load-checkpoint <checkpoint filename>`
  to `train`. For a new curriculum initialized from another stage's weights,
  use `init.mode=warm` in the queue. To continue a stage's curriculum, use
  `init.mode=resume`.
- The [five-skill queue](queues/hd1910_skills.json) keeps the batch recipes
  from 0.1.0. Check `deadline` and each stage's `hours` before starting.
  `--only` selects stages, and `--state` resumes an interrupted queue. Logs
  and state live in `logs/queue/`. Full queue results default to `logs/results/`.
- `Q4b` in that queue still uses the original `posture` acceptance check. Run
  the sit-stand gate below when evaluating a sit-stand policy.
  `check_upstream.py` optionally compares the upstream repository with the
  pinned version and writes its report to `logs/upstream-review/`.

## Checks by skill

| Skill | Checks |
|---|---|
| Walk and get up | Run `acceptance.py` with the `velocity` or `getup` contract for the task, then select the corresponding scenarios in `sim2sim.py`. For get-up policies, read the side, front, and back recovery results. |
| Sit and stand | Generate scenes with `sim2sim_assets.py`, then run `sitstand_gate.py --onnx <sit-stand model> --assets <scene directory> --out-dir <results directory> --videos`. The gate judges head contact while holding a posture. It records impacts during transitions for review in the full-motion video. |
| Forward roll | Run the `roulade` contract in `acceptance.py` to check the roll and recovery to standing, then use `robotd_flow.py` to evaluate the handoff back to gait. |

[`robotd_flow.py`](scripts/robotd_flow.py) simulates the handoff between gait
and either sit-stand or forward roll. Pass the skill's training `--task`, the
skill policy `--onnx`, a compatible gait `--gait-onnx`, and `--out-dir`. Add
`--video` to record the sequence. Read `robotd_flow.json` and `README.md` in
the output directory.

## Tasks and examples

| Goal | Task or recipe |
|---|---|
| Flat-ground walking from scratch | `Mjlab-Velocity-Flat-MicroDuck-HD1910`, the quickstart's `W0` stage |
| Get up from the ground | `Mjlab-StandUp-Flat-MicroDuck-HD1910`. [Stand-up recipe](examples/standup/README.md) |
| Walk and get up | `Mjlab-VelStand-Flat-MicroDuck-HD1910`. Set `HD1910_STAND_EXPERT` and `HD1910_WALK_ANCHOR` to local HD-1910 teacher checkpoints. `Q2` in the 0.1.0 queue takes both from earlier stages. |
| Walk and get up with neck gear play | `Mjlab-VelStand-Flat-NeckBacklash-MicroDuck-HD1910` models play in `neck_pitch` and `head_pitch`. `Mjlab-VelStand-Flat-NeckBacklash-Mirror-MicroDuck-HD1910` also enables Pollen's left-right mirror loss. |
| Two-stage sit-stand | `Mjlab-SitStand-Stage1-Flat-MicroDuck-HD1910-Robotd` followed by `Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd` |
| Forward roll | `Mjlab-Roulade-Flat-MicroDuck-HD1910-Robotd`. Record the gait policy used for the handoff when evaluating the roll. |

Three example policies from development are `m2750` for walking and get-up,
`S2-50 m1750` for sit-stand, and `m9999` for forward roll. `m2750` used mirror
training and drifted right during straight walking. `S2-50 m1750` passed the
sit-stand hardware check. `m9999` rolled and recovered to standing with
`m3999` as the gait policy. In a later test with `m2750` it did not complete
the roll. These results apply to the specific policy versions and pairings
tested. The quickstart trains a policy from scratch.

See the [task registry](src/microduck_rl/tasks/__init__.py) for more tasks and
[`examples/`](examples/) for the 0.1.0 recipes, simulation results, and known
limits for walking, get-up, sit-stand, ground pick, and kick.

## ROCm performance

On a Radeon 8060S, the XL330 flat-ground velocity task with 4,096 environments
went from 5,126 environment steps/s on a plain HIP port to 37,286 steps/s with
the optimizations, about 7.3× for the full training loop.
[Benchmark data and HD-1910 throughput](benchmark/README.md) · [ROCm optimizations](docs/ROCM.md)

## License and credits

This repository's code is licensed under Apache-2.0. Pollen Robotics provides
Microduck and the base training tasks. The robot meshes ship with the
upstream training dependency under its stated license.
[LICENSE](LICENSE) · [Third-party notices](NOTICE.md)
