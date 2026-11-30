"""A skill run the way robotd runs it on the robot, in the training world: how often it works, and one video.

robotd never lets a skill network hold the robot for long on its own. Each control tick it first expires the skill
windows, then picks the network (one-shot skill > ground pick > sit/rise > stand by command magnitude > walk):

- a one-shot skill (the roulade) drives for its window, 1 s by default, then the gait takes over;
- the sit-stand network only gets the robot on a sit request: the gait holds the stand, a sit request switches to the
  sit-stand network with posture flag 1, a stand request runs it on flag 0 for the rise window (1 s by default), and
  then the gait takes over again.

At every switch the last action and the target low-pass state carry over. A skill network evaluated alone for
seconds (acceptance.py, sitstand_gate.py) is shown states the robot never reaches: a roll network asked to keep
standing after it landed, a sit-stand network asked to sit from its own stand. This script runs the robot's sequence.

The skill's task is the world (its spawn, contact model and action term); the gait network reads that world's
observation and its raw action goes through the same action term. That is robotd's arithmetic only when both networks
share the observation size, the joint order, the home pose and the action scale, and when the world's action term is
robotd's chain (a `-Robotd` task: voltage scale and target low-pass); the script checks the two ONNX files' metadata
against each other and the world, refuses a mismatch, and says so in the report when the world has no robotd chain.
It does not model robotd's per-network runtime action scale or gain (robotd pins sit-stand at 1.0 and gives the gait
its own tuning), only the training's. Pass a standing network as --gait-onnx if the robot has one: robotd hands a
zero command to it before the walk.

Each tick's command is the one robotd would send on that tick: the next tick's posture flag is written before the
step, so the observation computed at its end carries it, and again after a world resets (a reset draws a random flag).

Statistics come from many worlds (clean: no pushes, noise or head commands; trained: the task's own disturbances);
the video is one clean world. A sit counts when the trunk is at most sit_z_max_m high and tilted less than
upright_deg, as in the gate; a fall is a tilt past fell_deg or a world that reset. Head impacts are the neck
subtree's net ground force (normal and friction) per physics step against the gate's head_impact_N, over the whole
sit and the whole rise with its hand-off: stricter than the gate's per-body normal force. Thresholds come from
sitstand_gate.json.

    python scripts/robotd_flow.py --skill sitstand --task Mjlab-SitStand-Flat-MicroDuck-HD1910-Robotd \\
        --onnx sitstand.onnx --gait-onnx walk.onnx --out-dir logs/results/sitstand_robotd --video
    python scripts/robotd_flow.py --skill roulade --task <a roulade task> \\
        --onnx roulade.onnx --gait-onnx walk.onnx --out-dir logs/results/roulade_robotd --video
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]
SPEC = Path(__file__).with_name("sitstand_gate.json")
# robotd's defaults (robotd-params): the roulade window and the sit-stand rise before the gait takes over.
ROULADE_WINDOW_S = 1.0
SITSTAND_RISE_S = 1.0


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    net: str  # "skill" | "gait"
    flag: float  # the posture flag in the first command slot (sit-stand); 0 otherwise


def schedule(skill: str, window_s: float, rounds: int = 2, lead_s: float = 3.0, sit_s: float = 6.0,
             stand_s: float = 3.0, after_s: float = 5.0) -> list[Segment]:
    """The robot's sequence. sitstand: the gait stands lead_s; then per round a sit request (sit_s on the sit-stand
    network, flag 1), a stand request (window_s on flag 0) and the gait for stand_s. roulade: the window, then the
    gait for after_s."""
    if skill == "roulade":
        return [Segment(0.0, window_s, "skill", 0.0), Segment(window_s, window_s + after_s, "gait", 0.0)]
    if skill != "sitstand":
        raise ValueError(f"unknown skill {skill!r}")
    out, t = [Segment(0.0, lead_s, "gait", 0.0)], lead_s
    for _ in range(rounds):
        for net, flag, d in (("skill", 1.0, sit_s), ("skill", 0.0, window_s), ("gait", 0.0, stand_s)):
            out.append(Segment(t, t + d, net, flag))
            t += d
    return out


def segment_at(segments: list[Segment], t: float) -> Segment:
    for s in segments:
        if s.start - 1e-9 <= t < s.end - 1e-9:
            return s
    return segments[-1]


def onnx_meta(path: Path) -> dict:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    return {"obs": int(session.get_inputs()[0].shape[-1]), "joint_names": meta.get("joint_names", ""),
            "default_joint_pos": [float(v) for v in meta["default_joint_pos"].split(",")] if meta.get("default_joint_pos") else None,
            "action_scale": float(meta.get("action_scale", "1.0"))}


def incompatible(skill: dict, gait: dict, tol: float = 1e-6) -> list[str]:
    """Why the gait network cannot take the skill world's observation and action term as robotd would hand over."""
    why = []
    if skill["obs"] != gait["obs"]:
        why.append(f"observation size {skill['obs']} vs {gait['obs']}")
    if not skill["joint_names"] or not gait["joint_names"]:
        why.append("joint names missing from the ONNX metadata")
    elif skill["joint_names"] != gait["joint_names"]:
        why.append("joint order differs")
    a, b = skill["default_joint_pos"], gait["default_joint_pos"]
    if a is None or b is None or len(a) != len(b) or max(abs(x - y) for x, y in zip(a, b)) > tol:
        why.append("home pose differs or is missing")
    if abs(skill["action_scale"] - gait["action_scale"]) > tol:
        why.append(f"action scale {skill['action_scale']:g} vs {gait['action_scale']:g}")
    return why


def summarize(skill: str, segments: list[Segment], z, tilt, headf, reset_at, dt: float, crit: dict) -> dict:
    """Per-world outcomes as fractions. z, tilt, headf: [ticks, worlds]; reset_at: [worlds], the first tick whose step
    reset the world (the tick count if none). A world that reset by a check's tick fails that check."""
    z, tilt, headf, reset_at = (np.asarray(v) for v in (z, tilt, headf, reset_at))
    ticks = len(z)
    tick = lambda t: min(int(round(t / dt)), ticks)  # noqa: E731
    alive = lambda k: reset_at >= k  # no reset in the ticks before k  # noqa: E731
    hit = lambda a, b: (headf[a:b] >= crit["head_impact_N"]).any(0)  # noqa: E731
    out = {"worlds": int(z.shape[1]), "resets": int((reset_at < ticks).sum())}
    if skill == "roulade":  # the roll itself tips past any fall angle: only after the hand-off counts
        a, b = tick(segments[0].end), tick(segments[0].end + 1.0)
        end = slice(max(ticks - tick(0.5), 0), None)
        upright = (np.median(tilt[end], 0) < crit["upright_deg"]) & (np.median(z[end], 0) >= crit["stand_z_min_m"])
        out.update({
            "rolled_over": float((tilt[:a] > 150.0).any(0).mean()),
            "at_handoff": {"tilt_deg_median": float(np.median(tilt[a - 1])), "z_m_median": float(np.median(z[a - 1]))},
            "fell_after_handoff_1s": float(((tilt[b:] > crit["fell_deg"]).any(0) | ~alive(ticks)).mean()),
            "upright_at_end": float((upright & alive(ticks)).mean()),
            "head_impact_after_handoff": float(hit(a, ticks).mean())})
        return out
    in_sit = (z <= crit["sit_z_max_m"]) & (tilt < crit["upright_deg"])
    reach = int(round(crit["reach_s"] / dt))
    sits, rises = [], []
    for i, s in enumerate(segments):
        a, b = tick(s.start), tick(s.end)
        if s.net == "skill" and s.flag == 1.0:
            sits.append({"t": [s.start, s.end],
                         "seated": float((in_sit[b - 1] & alive(b)).mean()),  # in the sit posture at its end
                         "reached_in_time": float((in_sit[a:a + reach].any(0) & alive(b)).mean()),
                         "head_impact": float(hit(a, b).mean()),
                         "head_peak_N_median": float(np.median(headf[a:b].max(0)))})
        elif s.net == "skill" and i + 1 < len(segments) and segments[i + 1].net == "gait":
            e = tick(segments[i + 1].end)  # the rise and the gait's hold after it
            standing = (z[e - 1] >= crit["stand_z_min_m"]) & (tilt[e - 1] < crit["upright_deg"]) & alive(e)
            rises.append({"t": [s.start, segments[i + 1].end], "standing_at_end": float(standing.mean()),
                          "head_impact": float(hit(a, e).mean()),
                          "max_tilt_deg_median": float(np.median(tilt[a:e].max(0)))})
    out.update({"sits": sits, "rises": rises,
                "fell": float(((tilt > crit["fell_deg"]).any(0) | ~alive(ticks)).mean())})
    return out


# -- the world ---------------------------------------------------------------------------------------------------------
def patch_for(skill: str, task: str):
    import acceptance as A
    from mjlab.sensor import ContactMatch, ContactSensorCfg

    contract = A.Posture() if skill == "sitstand" else A.Roulade()
    base = contract.scenarios(task)[0].patch  # the standing start, scripted commands

    def patch(cfg):
        base(cfg)
        cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
            name="robotd_flow_head_ground",
            primary=ContactMatch(mode="subtree", pattern="neck", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1, history_length=cfg.decimation),)
    return patch


def drive(base, segment: Segment) -> None:
    term = base.command_manager.get_term("twist")
    term.vel_command_b[:] = 0.0
    term.vel_command_b[:, 0] = segment.flag


def _array(v):
    return np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, dtype=float)


def check_world(base, env, skill_meta: dict) -> tuple[list[str], list[str]]:
    """Refusals (the world does not match the ONNX) and notes (what the report must say)."""
    term = base.action_manager.get_term("joint_pos")
    why, notes = [], []
    obs = int(env.get_observations()["actor"].shape[-1])
    if obs != skill_meta["obs"]:
        why.append(f"the world's observation size {obs} differs from the ONNX's {skill_meta['obs']}")
    names = list(getattr(term, "_target_names", None) or [])
    if names and names != skill_meta["joint_names"].split(","):
        why.append("the world's joint order differs from the ONNX's")
    home, offset, scale = skill_meta["default_joint_pos"], getattr(term, "_offset", None), getattr(term, "_scale", None)
    if home is not None and offset is not None:
        o = _array(offset).reshape(-1)[-len(home):]
        if o.size != len(home) or np.max(np.abs(o - np.asarray(home))) > 1e-3:  # the metadata keeps 3 decimals
            why.append("the world's home pose differs from the ONNX's")
    if scale is not None and np.max(np.abs(_array(scale) - skill_meta["action_scale"])) > 1e-6:
        why.append("the world's action scale differs from the ONNX's")
    if not type(term).__name__.startswith("Robotd"):
        notes.append(f"the world's action term is {type(term).__name__}, not robotd's chain: no voltage scale and no "
                     "target low-pass; only the last action carries over at the hand-off")
    return why, notes


def run_flow(base, env, nets: dict, segments: list[Segment], seed: int, curriculum_step: int, ticks: int,
             on_tick=None) -> np.ndarray:
    """The robot's sequence, tick by tick. Each tick's observation carries that tick's command, as robotd builds it:
    mjlab computes the observation at the end of a step, so the next tick's command is written before the step; after a
    reset (which draws a random posture flag) it is written again and the cached observation recomputed. Returns
    reset_at: per world, the first tick whose step reset it (ticks if none)."""
    import torch

    def fresh():
        base.observation_manager._obs_buffer = None  # the cache holds the observation built before the command
        return env.get_observations()

    dt = base.step_dt
    base.common_step_counter = curriculum_step
    torch.manual_seed(seed)
    env.reset()
    drive(base, segment_at(segments, 0.0))
    obs = fresh()
    reset_at = np.full(base.num_envs, ticks)
    with torch.no_grad():
        for k in range(ticks):
            action = nets[segment_at(segments, k * dt).net](obs)
            drive(base, segment_at(segments, (k + 1) * dt))
            _, _, dones, _ = env.step(action)
            done = dones.bool().cpu().numpy()
            reset_at[done & (reset_at == ticks)] = k
            if done.any():
                drive(base, segment_at(segments, (k + 1) * dt))
                obs = fresh()
            else:
                obs = env.get_observations()
            if on_tick:
                on_tick(k)
    return reset_at


def rollout(base, env, nets: dict, segments: list[Segment], seed: int, curriculum_step: int):
    import torch

    robot, dt = base.scene["robot"], base.step_dt
    ticks = int(round(segments[-1].end / dt))
    n = base.num_envs
    sensor = base.scene.sensors["robotd_flow_head_ground"]
    z, tilt, headf = (np.zeros((ticks, n)) for _ in range(3))

    def sample(k):
        z[k] = (robot.data.root_link_pos_w[:, 2] - base.scene.terrain.env_origins[:, 2]).cpu().numpy()
        tilt[k] = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))).cpu().numpy()
        f = sensor.data.force_history  # [worlds, slots, substeps, 3]: every physics step of the control step
        headf[k] = torch.linalg.norm(f, dim=-1).reshape(n, -1).max(dim=1).values.cpu().numpy()

    reset_at = run_flow(base, env, nets, segments, seed, curriculum_step, ticks, sample)
    return z, tilt, headf, reset_at, dt


def make_env(cfg, device: str, **kw):
    """ManagerBasedRlEnv, raising njmax once when the model needs more (as acceptance.py's build_env)."""
    import re

    from mjlab.envs import ManagerBasedRlEnv

    try:
        return ManagerBasedRlEnv(cfg=cfg, device=device, **kw)
    except ValueError as e:
        m = re.search(r"njmax must be >= (\d+)", str(e))
        if not m:
            raise
        cfg.sim.njmax = int(m.group(1)) + 64
        return ManagerBasedRlEnv(cfg=cfg, device=device, **kw)


def record(args, segments, nets_paths, out: Path, device: str) -> str:
    import acceptance as A
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from mjlab.utils.wrappers import VideoRecorder

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs, cfg.seed, cfg.sim.njmax = 1, args.seed, args.njmax
    cfg.episode_length_s = segments[-1].end + 5.0
    cfg.viewer.width, cfg.viewer.height = 1280, 720
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 0.8, -15.0, 135.0  # the duck is 25 cm tall
    patch_for(args.skill, args.task)(cfg)
    A.make_clean(cfg)
    folder = out / "video_raw"
    base = make_env(cfg, device, render_mode="rgb_array")
    ticks = int(round(segments[-1].end / base.step_dt))
    env = VideoRecorder(base, video_folder=folder, step_trigger=lambda s: s == 0, video_length=ticks, disable_logger=True)
    env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(args.task).clip_actions)
    nets = {k: A.onnx_policy(p, device) for k, p in nets_paths.items()}
    run_flow(base, env, nets, segments, args.seed, args.curriculum_step, ticks + 1)  # one more step flushes the video
    env.close()
    mp4 = sorted(folder.glob("*.mp4"), key=lambda p: p.stat().st_mtime)[-1]
    dst = out / f"{args.skill}_robotd_flow_{segments[-1].end:g}s.mp4"
    shutil.move(str(mp4), dst)
    try:
        folder.rmdir()  # only when the recorder left nothing else
    except OSError:
        pass
    if args.slow:
        a, b = args.slow
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a}", "-t", f"{b - a}", "-i", str(dst), "-vf",
                        "setpts=4*PTS", "-an", str(dst.with_name(dst.stem + f"_{a:g}-{b:g}s_slow4x.mp4"))], check=True)
    return dst.name


def markdown(report: dict) -> str:
    s, pv = report["settings"], report["provenance"]
    lines = [f"# {s['skill']} the way robotd runs it: {pv['title']}", "",
             "Not a gate verdict: how often the robot's sequence works in the training world, and one clean video.", "",
             f"- Skill `{pv['onnx']}` (sha256 `{pv['onnx_sha256']}`); gait `{pv['gait_onnx']}` (sha256 `{pv['gait_onnx_sha256']}`)",
             f"- Task {s['task']}; curriculum step {s['curriculum_step']}; {s['worlds']} worlds per variant; seed {s['seed']}",
             f"- Code: {pv['code']}", "",
             "Sequence: " + "; ".join(f"{g['start']:g}-{g['end']:g} s {g['net']}" + (" (sit)" if g['flag'] == 1.0 else "")
                                     for g in s["segments"]), ""]
    for variant, r in report["variants"].items():
        if s["skill"] == "roulade":
            lines.append(f"- **{variant}**: rolled over {r['rolled_over']:.0%}; at the hand-off tilt {r['at_handoff']['tilt_deg_median']:.1f}° "
                         f"(median), trunk {r['at_handoff']['z_m_median']:.3f} m; upright at the end {r['upright_at_end']:.0%}; "
                         f"fell after the hand-off {r['fell_after_handoff_1s']:.0%}; head impact after the hand-off "
                         f"{r['head_impact_after_handoff']:.0%}")
        else:
            lines.append(f"- **{variant}**: " + "; ".join(
                f"sit {i + 1}: seated {x['seated']:.0%} (in time {x['reached_in_time']:.0%}), head impact "
                f"{x['head_impact']:.0%}" for i, x in enumerate(r["sits"])) + "; " + "; ".join(
                f"rise {i + 1}: standing {x['standing_at_end']:.0%}, head impact {x['head_impact']:.0%}"
                for i, x in enumerate(r["rises"])) + f"; fell or reset {r['fell']:.0%}")
    lines += ["", "Seated: trunk at most {sit_z_max_m:g} m and tilted less than {upright_deg:g}° at the end of the sit "
              "(in time: within {reach_s:g} s); standing: at least {stand_z_min_m:g} m and upright at the end of the "
              "gait's hold; a world that fell past {fell_deg:g}° or reset fails; head impact: the neck subtree's net "
              "ground force reached {head_impact_N:g} N in the sit, or in the rise and the hand-off.".format(**s["criteria"])]
    for note in report.get("notes", []):
        lines += ["", f"**Note: {note}.**"]
    if report.get("video"):
        lines += ["", f"Video (one clean world): [{report['video']}]({report['video']})"]
    if report.get("video_error"):
        lines += ["", f"The video failed: `{report['video_error']}`"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skill", choices=("sitstand", "roulade"), required=True)
    ap.add_argument("--task", required=True, help="the skill's training task: the world, its spawn and action term")
    ap.add_argument("--onnx", type=Path, required=True, help="the skill network")
    ap.add_argument("--gait-onnx", type=Path, required=True, help="the network robotd hands back to (walk or stand)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--window-s", type=float, help="roulade window or sit-stand rise (robotd's default: 1 s)")
    ap.add_argument("--rounds", type=int, default=2, help="sit-stand rounds")
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--variants", nargs="*", default=["clean", "trained"])
    ap.add_argument("--video", action="store_true", help="record one clean world")
    ap.add_argument("--slow", type=float, nargs=2, metavar=("START_S", "END_S"), help="also a 4x slow clip of the video")
    ap.add_argument("--title")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--njmax", type=int, default=272)
    ap.add_argument("--curriculum-step", type=int, help="default: the task's max_iterations x num_steps_per_env")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import acceptance as A
    import sitstand_gate as G
    import torch
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    skill_meta, gait_meta = onnx_meta(args.onnx), onnx_meta(args.gait_onnx)
    why = incompatible(skill_meta, gait_meta)
    if why:
        sys.exit("the gait network cannot take over as robotd would: " + "; ".join(why))
    rl = load_rl_cfg(args.task)
    if args.curriculum_step is None:
        args.curriculum_step = int(rl.max_iterations * rl.num_steps_per_env)
    window = args.window_s if args.window_s is not None else (ROULADE_WINDOW_S if args.skill == "roulade" else SITSTAND_RISE_S)
    segments = schedule(args.skill, window, args.rounds)
    crit = json.loads(SPEC.read_text())["criteria"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    paths = {"skill": args.onnx, "gait": args.gait_onnx}
    report = {"settings": {"skill": args.skill, "task": args.task, "window_s": window, "worlds": args.worlds,
                           "seed": args.seed, "curriculum_step": args.curriculum_step, "device": device,
                           "segments": [vars(s) for s in segments], "criteria": crit},
              "variants": {}, "notes": []}
    report["provenance"] = {"title": args.title or args.onnx.resolve().parent.name, "onnx": str(args.onnx.resolve()),
                            "onnx_sha256": hashlib.sha256(args.onnx.read_bytes()).hexdigest(),
                            "gait_onnx": str(args.gait_onnx.resolve()),
                            "gait_onnx_sha256": hashlib.sha256(args.gait_onnx.read_bytes()).hexdigest(),
                            "code": G.code_identity(), "argv": sys.argv}

    def write():
        report["provenance"].update(elapsed_s=round(time.time() - t0),
                                    time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        (args.out_dir / "robotd_flow.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
        (args.out_dir / "README.md").write_text(markdown(report))

    scenario = A.Scenario("robotd_flow", segments[-1].end, patch_for(args.skill, args.task), lambda base, t: None)
    for variant in args.variants:
        base = A.build_env(args.task, scenario, variant, args.worlds, args, device)
        env = RslRlVecEnvWrapper(base, clip_actions=rl.clip_actions)
        bad, notes = check_world(base, env, skill_meta)
        if bad:
            sys.exit("the world does not match the skill network: " + "; ".join(bad))
        report["notes"] = sorted(set(report["notes"]) | set(notes))
        nets = {k: A.onnx_policy(p, device) for k, p in paths.items()}
        z, tilt, headf, reset_at, dt = rollout(base, env, nets, segments, args.seed, args.curriculum_step)
        np.savez_compressed(args.out_dir / f"traces_{variant}.npz", z=z, tilt=tilt, head_force=headf,
                            reset_at=reset_at, dt=dt)
        report["variants"][variant] = summarize(args.skill, segments, z, tilt, headf, reset_at, dt, crit)
        env.close()
    write()  # the statistics stand on their own if the video fails
    if args.video:
        try:
            report["video"] = record(args, segments, paths, args.out_dir, device)
        except Exception as e:  # noqa: BLE001 - reported, not fatal
            report["video_error"] = repr(e)
        write()
    print(markdown(report))


if __name__ == "__main__":
    main()
