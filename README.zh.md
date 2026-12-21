# microduck-rl

[English](README.md) | [中文](README.zh.md)

在 AMD GPU 上用 ROCm 训练 [Microduck](https://github.com/pollen-robotics/microduck)，并为使用飞特 HD-1910 舵机的机器人提供额外训练任务。

`microduck-rl` 是独立的扩展包。它把 Pollen Robotics 的官方 [`microduck_rl`](https://github.com/pollen-robotics/microduck_rl) 作为固定版本的依赖，保留上游源码，通过 [mjlab](https://github.com/mujocolab/mjlab) 的 `mjlab.tasks` 入口在官方任务旁注册 HD-1910 任务。`train`、`play` 和导出沿用上游命令。本仓库另提供 ROCm 环境安装、训练队列，以及在训练仿真器和普通 MuJoCo 中评估策略的工具。

## 硬件与环境

| 项目 | 已验证配置 |
|---|---|
| GPU | Strix Halo / Radeon 8060S（`gfx1151`） |
| 系统 | Linux |
| 主机 ROCm | 7.2，安装在 `/opt/rocm`，用于编译 Warp |
| Python | `/usr/bin/python3` 为 3.12，且能创建 `venv` |

安装脚本需要 Bash、Git、`patch` 和网络连接。它固定使用面向 `gfx1151` 的 PyTorch 构建和 Warp 编译目标。其他 AMD GPU 的适配需要核对这两项，并重新运行环境自检和完整短训。[依赖版本](env/pins.toml) · [ROCm 实现与排查](docs/ROCM.md)

## 快速开始

克隆并进入仓库后，其余命令在仓库根目录运行。示例使用从零训练的 HD-1910 平地行走任务，全程使用同一个任务和该次运行生成的模型。

### 1. 安装和自检

```bash
git clone https://github.com/harrysungit/microduck-rl.git
cd microduck-rl
bash env/setup.sh
source env/activate.sh
```

安装脚本最后会运行 `env/check_env.py`。看到 PyTorch GPU、Warp HIP 设备与 kernel、ROCm 补丁和任务注册检查均为 `ok` 后再继续。以后打开新终端，运行 `source env/activate.sh`，可用 `python env/check_env.py` 单独复查。PyTorch 和 Warp 仍用 `cuda:0` 表示第一块可见的 AMD GPU。

默认环境、依赖和缓存放在仓库内的 `.venv/`、`.deps/`、`.cache/`。如需放到其他位置，在安装和激活前设置 `MICRODUCK_RL_VENV`、`MICRODUCK_RL_DEPS`、`MICRODUCK_RL_CACHE`。

### 2. 短训、导出和验收

```bash
python scripts/queue_runner.py \
    --queue queues/hd1910_skills.json --only W0 --dry-run
```

`--dry-run` 会实际使用 GPU。它将 `W0` 缩到 64 个并行环境、最多 6 次迭代，每 2 次保存一个 checkpoint，然后导出 ONNX 并运行缩小规模的行走验收。

终端会打印本次 `state.json` 的路径。查看其中的 `stages.W0.final_checkpoint` 和 `stages.W0.res`，分别对应 checkpoint 和导出目录。导出目录里应有 `policy.onnx`、`summary.json` 和 `acceptance.json`。如果有文件缺失，查看 `state.json` 同目录下的 `queue.log` 和 `W0_*.log`。

`acceptance.json` 的 `verdict` 是策略判定。脚本成功写出报告时可以返回 0，即使判定为 `FAILED`。短训用来确认训练、导出和评估能运行，策略质量以正式训练的验收结果为准。

### 3. 用独立 MuJoCo 仿真跑同一份 ONNX

把 `RESULT_DIR` 设为上一步 `stages.W0.res` 的实际值。这里先在 CPU 上跑一个行走场景 `L3`。

```bash
RESULT_DIR='替换为本次 W0 的导出目录'
python scripts/sim2sim_assets.py --out-dir "$RESULT_DIR/sim2sim-assets"
python scripts/sim2sim.py --task walk --levels L3 \
    --onnx "$RESULT_DIR/policy.onnx" \
    --assets "$RESULT_DIR/sim2sim-assets" \
    --out-dir "$RESULT_DIR/sim2sim"
```

在 `sim2sim/README.md` 和 `sim2sim/metrics.json` 查看结果，确认报告中的 ONNX 哈希与 `summary.json` 一致。正式评估可按任务选择场景。测试起身策略时，使用 `--task walk --levels up-side up-front up-back`。

## 正式训练

### 单任务训练和导出

下面是与短训相同的行走任务的完整训练规模。先在自己的机器上跑短训，再按可用内存和时间设置并行环境数与迭代数。

```bash
TASK=Mjlab-Velocity-Flat-MicroDuck-HD1910
train "$TASK" --env.scene.num-envs 4096 --env.sim.njmax 160 \
    --agent.max-iterations 10000 --agent.logger tensorboard
```

训练日志和 `model_*.pt` 在 `logs/rsl_rl/velocity_hd1910/<本次运行>/`。用 `tensorboard --logdir logs/rsl_rl` 查看训练曲线。`njmax` 是每个仿真环境的约束行预算。其他任务应使用各自的预算，超限时训练会报 `ConstraintBudgetExceeded`。

将 `RUN_DIR` 设为该次训练目录，`CHECKPOINT` 设为要验收的 `.pt` 路径。`summarize_run.py` 调用上游导出器，将观测归一化写入 ONNX，并记录模型哈希、环境版本和训练曲线。

```bash
RUN_DIR='替换为本次训练目录'
CHECKPOINT='替换为选定 checkpoint 的路径'
RESULT_DIR="$RUN_DIR/eval"

python scripts/summarize_run.py "$TASK" "$RUN_DIR" \
    --checkpoint "$CHECKPOINT" --out-dir "$RESULT_DIR"

python scripts/acceptance.py --task "$TASK" --spec velocity \
    --checkpoint "$CHECKPOINT" --onnx "$RESULT_DIR/policy.onnx" \
    --out-dir "$RESULT_DIR"
```

随后用快速开始里的 CPU 仿真命令评估这份 ONNX。行走验收在训练环境中使用固定的速度指令，独立仿真使用普通 MuJoCo 和单独的舵机环。部署接口见 [ONNX 与 robotd 接口](docs/DEPLOY.md)。

### 热启动、续训和队列

- 手动续训时，保留原任务和实验名，在 `train` 命令中加 `--agent.resume True --agent.load-run <原运行目录名> --agent.load-checkpoint <模型文件名>`。需要用另一阶段的权重开始新的训练课程时，可在队列中用 `init.mode=warm`。同阶段接着跑用 `init.mode=resume`。
- [五技能队列](queues/hd1910_skills.json)保留了 0.1.0 的批量训练配方。运行前检查 `deadline` 和各阶段的 `hours`。`--only` 可选阶段，`--state` 可接续中断的队列。日志和状态在 `logs/queue/`，正式队列的评估产物默认在 `logs/results/`。
- 队列的 `Q4b` 仍跑旧的 `posture` 验收。正式评估坐站策略时，另外运行下节的坐站门控。`check_upstream.py` 可按需比较当前上游与固定版本，报告写入 `logs/upstream-review/`。

## 按技能选择验证方式

| 技能 | 验证入口 |
|---|---|
| 行走与起身 | `acceptance.py` 的 `velocity`、`getup` 判据按任务选用，再跑 `sim2sim.py` 对应场景。测试起身时查看侧倒、前倒、后倒三个场景的结果。 |
| 坐站 | 用 `sim2sim_assets.py` 生成场景，运行 `sitstand_gate.py --onnx <坐站模型> --assets <场景目录> --out-dir <结果目录> --videos`。保持段的头部接触按门控判定，过渡段冲击写进报告，结合完整视频复核。 |
| 前滚翻 | 先用 `acceptance.py` 的 `roulade` 判据检查翻过和站稳，再用 `robotd_flow.py` 验证接回步态。 |

坐站和前滚翻都可用 [`robotd_flow.py`](scripts/robotd_flow.py) 仿真动作与步态的交接。传入技能训练使用的 `--task`、技能模型 `--onnx`、配套步态 `--gait-onnx` 和 `--out-dir`，加 `--video` 录制完整流程。报告在 `robotd_flow.json` 和同目录 `README.md`。

## 训练任务与案例

| 训练目标 | 任务或配方 |
|---|---|
| 从零训练平地行走 | `Mjlab-Velocity-Flat-MicroDuck-HD1910`，由快速开始的 `W0` 起步 |
| 单独训练起身 | `Mjlab-StandUp-Flat-MicroDuck-HD1910`，见[起身配方](examples/standup/README.md) |
| 行走兼起身 | `Mjlab-VelStand-Flat-MicroDuck-HD1910`。使用本地 HD-1910 教师 checkpoint，通过 `HD1910_STAND_EXPERT` 和 `HD1910_WALK_ANCHOR` 指定。0.1.0 队列的 `Q2` 从前置阶段取这两份权重。 |
| 带颈部齿隙的行走与起身 | `Mjlab-VelStand-Flat-NeckBacklash-MicroDuck-HD1910` 给 `neck_pitch` 和 `head_pitch` 建模齿隙。`Mjlab-VelStand-Flat-NeckBacklash-Mirror-MicroDuck-HD1910` 另启用 Pollen 的左右镜像损失。 |
| 坐站两阶段 | `Mjlab-SitStand-Stage1-Flat-MicroDuck-HD1910-Robotd` → `Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd` |
| 前滚翻 | `Mjlab-Roulade-Flat-MicroDuck-HD1910-Robotd`，评估时记录交接所用的步态模型 |

开发过程中训练过行走与起身 `m2750`、坐站 `S2-50 m1750` 和前滚翻 `m9999`。`m2750` 使用镜像训练，直行有右偏。`S2-50 m1750` 通过实机坐站验收。`m9999` 搭配 `m3999` 步态曾翻过并站稳，搭配 `m2750` 的后续测试未翻过。上述结果对应各自的模型版本和测试组合，快速开始可从零生成自己的训练产物。

其他任务见[任务注册表](src/microduck_rl/tasks/__init__.py)。[`examples/`](examples/) 保留行走、起身、坐站、捡物和踢球的 0.1.0 配方、仿真数据及已知限制。

## ROCm 性能

在 Radeon 8060S 上，XL330 平地速度任务使用 4,096 个并行环境时，完整训练循环的吞吐从直接 HIP 移植的 5,126 提升到 37,286 环境步/秒，约 7.3 倍。[测量数据与 HD-1910 吞吐](benchmark/README.md) · [优化原理](docs/ROCM.md)

## 许可与致谢

本仓库代码采用 Apache-2.0。Microduck 和基础训练任务由 Pollen Robotics 提供，机体网格随其训练依赖提供，适用上游声明的许可。[LICENSE](LICENSE) · [第三方来源和许可](NOTICE.md)
