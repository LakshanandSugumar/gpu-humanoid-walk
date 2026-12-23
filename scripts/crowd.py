"""Render thousands of independent simulations of one trained policy in a single scene.

    python scripts/crowd.py runs/gpu2_robust/policy_best.pkl --video media/crowd_2048.mp4

Every robot is its own MJX simulation (own random initial state, own gait phase, own
command); they are batched with jax.vmap and stepped together on the GPU. They do not
interact. For the video, each robot's pose is offset onto a grid and all of them are drawn
into one MuJoCo scene (one floor, one camera).

Command schedule (seconds):  0-6 stand still,  6-12 everyone walks forward at 0.8 m/s,
12-20 each robot gets its own random command (forward/backward speed, sidestep, turn rate)
from the training ranges. A robot that falls is frozen in place at its last pose (the
environment would otherwise reset it) and counted.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL", "egl")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from gpuwalk.env import EnvConfig, WalkEnv, batch  # noqa: E402
from gpuwalk.ppo import load_policy, policy_mean  # noqa: E402

PHASES = [(0.0, "standing still"), (6.0, "all walk forward at 0.8 m/s"),  # no colons: ffmpeg drawtext
          (12.0, "each robot follows its own random command")]
PALETTE = np.array([  # muted colours so individual robots are easy to follow
    [0.80, 0.82, 0.85], [0.55, 0.68, 0.85], [0.85, 0.62, 0.45], [0.55, 0.78, 0.62],
    [0.80, 0.70, 0.40], [0.70, 0.58, 0.80], [0.85, 0.52, 0.55], [0.50, 0.75, 0.78]])


def gpu_temp() -> float:
    try:
        return float(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return 0.0


def simulate(policy_path: Path, n: int, seconds: float, seed: int, impl: str | None):
    blob = load_policy(policy_path)
    cfg = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in blob["env_cfg"].items()})
    cfg = replace(cfg, obs_noise=0.0, cmd_resample_steps=10**9, episode_steps=10**9, push_interval_steps=10**9)
    env = WalkEnv(cfg, impl=impl, num_envs=n)
    params, norm = blob["params"], blob["norm"]
    reset_b, step_b = batch(env)
    steps = int(round(seconds / env.dt))

    rng = np.random.default_rng(seed)
    cmds = np.zeros((steps, n, 3), np.float32)
    t = np.arange(steps) * env.dt
    cmds[(t >= 6.0) & (t < 12.0), :, 0] = 0.8
    own = np.stack([rng.uniform(*cfg.cmd_vx, n), rng.uniform(*cfg.cmd_vy, n),
                    rng.uniform(*cfg.cmd_yaw, n)], axis=1).astype(np.float32)
    cmds[t >= 12.0] = own
    scale = jnp.array([2.0, 2.0, 0.25])

    @jax.jit
    def run(s, cmds):
        def one(s, cmd):
            s = dataclasses.replace(s, cmd=cmd, obs=s.obs.at[:, 45:48].set(cmd * scale))
            s = step_b(s, policy_mean(params, norm, s.obs))
            return s, (s.data.qpos, s.terminated > 0)
        return jax.lax.scan(one, s, cmds)

    s = jax.jit(reset_b)(jax.random.split(jax.random.PRNGKey(seed), n))
    run(s, jnp.asarray(cmds[:2]))[1][0].block_until_ready()  # compile
    t0 = time.time()
    _, (qpos, term) = run(s, jnp.asarray(cmds))
    qpos, term = np.array(qpos), np.array(term)
    sim_s = time.time() - t0

    # Freeze robots that fell: show their last pose before the environment reset them.
    fell_at = np.where(term.any(0), term.argmax(0), steps)
    for i in np.flatnonzero(fell_at < steps):
        f = fell_at[i]
        qpos[f:, i] = qpos[f - 1, i] if f > 0 else qpos[0, i]
    return env, qpos, fell_at, own, sim_s


def render(env, qpos, fell_at, out: Path, fps: int, width: int, height: int, cols: int, dx: float, dy: float,
           max_temp: float, crf: int):
    steps, n, _ = qpos.shape
    # Same robot, brighter scene for the video (the training floor is a dark checker).
    from gpuwalk import robot
    xml = (robot.mjcf()
           .replace('rgb1="0.16 0.17 0.19" rgb2="0.12 0.13 0.15"', 'rgb1="0.47 0.50 0.54" rgb2="0.40 0.43 0.47"')
           .replace('rgb1="0.35 0.38 0.42" rgb2="0.05 0.06 0.07"', 'rgb1="0.62 0.70 0.80" rgb2="0.22 0.26 0.32"'))
    m = mujoco.MjModel.from_xml_string(xml)
    assert m.nq == env.mj_model.nq and m.ngeom == env.mj_model.ngeom
    m.vis.headlight.ambient[:] = 0.30
    m.vis.headlight.diffuse[:] = 0.45
    m.vis.global_.offwidth, m.vis.global_.offheight = width, height
    m.stat.extent = 60.0                      # big scene: far clipping, floor size, shadow range
    m.vis.map.znear, m.vis.map.zfar = 0.002, 12.0
    m.vis.quality.shadowsize = 8192
    m.vis.map.shadowclip = 1.2
    floor = m.geom("floor").id
    m.geom_size[floor, :2] = [400, 400]
    m.mat_texrepeat[m.geom_matid[floor]] = [400, 400]
    body_geoms = np.array([g for g in range(m.ngeom) if g != floor])
    sole = np.array([g for g in body_geoms if "sole" in (m.geom(g).name or "")])
    tint = np.setdiff1d(body_geoms, sole)
    colours = PALETTE[np.random.default_rng(1).integers(len(PALETTE), size=n)]

    rows = int(np.ceil(n / cols))
    gx = -(np.arange(n) // cols) * dx                  # rows go back along -x (robots walk +x)
    gy = (np.arange(n) % cols - (cols - 1) / 2) * dy
    gx -= gx.mean()

    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height, width, max_geom=n * (len(body_geoms) + 4) + 512)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    phase_txt = out.with_suffix(".phases.txt")
    fs, pad = max(14, height // 30), max(12, height // 28)
    filt = []
    for k, (t0, label) in enumerate(PHASES):
        t1 = PHASES[k + 1][0] if k + 1 < len(PHASES) else 1e9
        filt.append(f"drawtext=text='{label}':x={pad}:y=h-{pad}-th:fontsize={fs}:fontcolor=white@0.92:"
                    f"box=1:boxcolor=black@0.35:boxborderw={fs//3}:enable='between(t,{t0},{t1})'")
    filt.append(f"drawtext=text='{n:,} independent simulations · one RTX 4070 laptop GPU':x={pad}:y={pad}:"
                f"fontsize={fs}:fontcolor=white@0.92:box=1:boxcolor=black@0.35:boxborderw={fs//3}")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-vf", ",".join(filt),
                           "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", "-an", str(out)], stdin=subprocess.PIPE)
    n_frames = int(steps * env.dt * fps)
    t0 = time.time()
    for f in range(n_frames):
        k = min(int(round(f / fps / env.dt)), steps - 1)
        u = f / max(n_frames - 1, 1)
        cx = float(np.mean(qpos[k, :, 0]))
        cam.lookat[:] = [cx + 4.0, 0.0, 0.5]
        cam.distance = 118.0 - 38.0 * u               # slow dolly in
        cam.azimuth = 205.0 - 40.0 * u                 # and a slow pan across the front of the crowd
        cam.elevation = -27.0 + 5.0 * u
        for i in range(n):
            d.qpos[:] = qpos[k, i]
            d.qpos[0] += gx[i]
            d.qpos[1] += gy[i]
            m.geom_rgba[tint, :3] = colours[i] if fell_at[i] > k else [0.9, 0.25, 0.2]
            mujoco.mj_kinematics(m, d)
            if i == 0:
                r.update_scene(d, camera=cam, scene_option=opt)
            else:
                mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, r.scene)
        ff.stdin.write(r.render().tobytes())
        if f % 60 == 0:
            temp = gpu_temp()
            print(f"frame {f}/{n_frames}  {time.time() - t0:5.0f} s  gpu {temp:.0f} C", flush=True)
            if temp > max_temp:
                ff.stdin.close(); ff.wait()
                raise SystemExit(f"stopped: GPU at {temp:.0f} C")
    ff.stdin.close()
    ff.wait()
    return time.time() - t0, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("policy", type=Path)
    p.add_argument("--num", type=int, default=2048)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--dx", type=float, default=2.6, help="row spacing (m), along the walking direction")
    p.add_argument("--dy", type=float, default=2.2, help="column spacing (m)")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--crf", type=int, default=24)
    p.add_argument("--impl", choices=["jax", "warp"], default="jax")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-temp", type=float, default=85.0)
    p.add_argument("--video", type=Path, default=Path("media/crowd_2048.mp4"))
    a = p.parse_args()

    w, h = map(int, a.size.split("x"))
    env, qpos, fell_at, own, sim_s = simulate(a.policy, a.num, a.seconds, a.seed, a.impl)
    fell = fell_at < qpos.shape[0]
    print(f"simulated {a.num} robots x {qpos.shape[0]} steps in {sim_s:.1f} s on {jax.devices()[0]}; "
          f"fell: {int(fell.sum())}", flush=True)
    a.video.parent.mkdir(parents=True, exist_ok=True)
    render_s, rows = render(env, qpos, fell_at, a.video, a.fps, w, h, a.cols, a.dx, a.dy, a.max_temp, a.crf)
    res = dict(robots=a.num, grid=f"{rows} x {a.cols}", seconds=a.seconds, control_steps=int(qpos.shape[0]),
               impl=a.impl, device=str(jax.devices()[0]), sim_seconds=round(sim_s, 2),
               render_seconds=round(render_s, 1), fell=int(fell.sum()),
               fell_by_phase={label: int(((fell_at * env.dt >= t0) & (fell_at * env.dt < t1) & fell).sum())
                              for (t0, label), t1 in zip(PHASES, [p[0] for p in PHASES[1:]] + [1e9])},
               video=str(a.video), video_bytes=a.video.stat().st_size)
    a.video.with_suffix(".json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
