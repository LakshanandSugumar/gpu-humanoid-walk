# GPU Humanoid Walk

Thousands of simulated humanoids learning to walk at once on a single NVIDIA GPU.

The physics runs in **MuJoCo MJX** (MuJoCo compiled through JAX/XLA, with an
optional **MuJoCo Warp** backend built on NVIDIA Warp kernels). The policy is
trained with a **PPO implementation written from scratch in JAX**. Simulation,
observations, rewards, the neural network and the optimiser all live in one
jitted function, so a training iteration never leaves the GPU.

The robot is the 1.5 m, 58 kg, 12-DoF biped from my
[humanoid-balance](https://github.com/LakshanandSugumar/humanoid-balance)
project. There it balanced with a hand-built whole-body QP controller; here the
same body learns a velocity-commanded walking gait end to end.

## What it does

| | |
|---|---|
| Robot | 12 actuated joints (hip yaw/roll/pitch, knee, ankle pitch/roll per leg), PD position servos, torque-limited |
| Task | Follow a random body-velocity command: forward -0.4 to 1.0 m/s, sideways ±0.3 m/s, turning ±0.8 rad/s |
| Observation (50) | gravity in body frame, body angular and linear velocity, joint positions and velocities, previous action, command, gait clock |
| Action (12) | joint-position offsets from the standing pose, at 50 Hz (physics at 250 Hz) |
| Rewards | velocity tracking, gait-clock foot contact and swing height, foot slip, posture, torque and action smoothness, fall penalty |
| Robustness | random pushes every 5 s, observation noise, randomised initial state |
| Training | PPO, 4096 parallel envs x 24 steps per iteration, GAE, running observation normalisation |

## Layout

```
gpuwalk/robot.py    MJCF model, PD gains, standing pose
gpuwalk/env.py      functional JAX environment (reset/step, rewards, auto-reset), vmapped over envs
gpuwalk/ppo.py      PPO: MLP actor-critic, rollout via lax.scan, GAE, minibatch SGD, checkpoints
scripts/train.py    training CLI (presets: gpu, gpu-small, cpu, cpu-smoke)
scripts/play.py     run a policy: video (--video), live window (--viewer), scripted command tour (--tour)
scripts/bench.py    simulation throughput vs number of parallel envs
scripts/plot.py     learning curves from a run's log.csv
scripts/setup_fedora.sh   NVIDIA driver + CUDA JAX setup on Fedora
tests/              model, maths, batched stepping, auto-reset, one PPO update
```

## Fedora setup (NVIDIA laptop, e.g. ASUS ROG Zephyrus G14)

```bash
# 1. NVIDIA driver from RPM Fusion (skip if nvidia-smi already works)
bash scripts/setup_fedora.sh --driver
#    Secure Boot on? Enrol the key on the blue MOK screen at next boot. Then reboot.

# 2. G14 only: the dGPU must be powered. Integrated mode turns it off.
supergfxctl -g            # should say Hybrid or AsusMuxDgpu
supergfxctl -m Hybrid     # if not, then log out / reboot

# 3. Python env with CUDA JAX (pip wheels bring CUDA and cuDNN; no system toolkit needed)
bash scripts/setup_fedora.sh
source .venv/bin/activate
```

The script checks `nvidia-smi`, creates `.venv`, installs `jax[cuda12]` and
`mujoco-mjx[warp]`, and fails loudly if JAX does not see the GPU.

## Run

```bash
python scripts/bench.py                    # how many robots/sec your GPU simulates
python scripts/train.py                    # full run: 4096 envs, 200M steps
python scripts/train.py --preset gpu-small # 2048 envs, for 6-8 GB laptop GPUs
python scripts/plot.py runs/<run>
python scripts/play.py runs/<run>/policy_best.pkl --tour --video media/tour.mp4
python scripts/play.py runs/<run>/policy_best.pkl --vx 0.8 --viewer
```

`--impl warp` selects the MuJoCo Warp backend; it is not working yet (see Results).

If the GPU runs out of memory, lower `--num-envs` (each env holds its own
MuJoCo state; training with 2,048 used about 7.5 of 8 GB on the G14,
desktop apps included). On a laptop, plug in the charger and set
the performance profile (`asusctl profile -P Performance`): on battery the GPU
is power-capped.

On CPU, `python scripts/train.py --preset cpu-smoke` runs a two-minute end-to-end check.

## Results

### GPU run: ASUS ROG Zephyrus G14, RTX 4070 Laptop (8 GB), Fedora

`--preset gpu-small`: 2,048 parallel robots, 100M env steps, **21 minutes**
(about 87,000 env steps/s during training).

![GPU learning curves](media/gpu_curves.png)

Velocity tracking score went from 0.21 to 0.84 and plateaued after about 30M
steps. Video of the scripted command tour (stand, walk, run, turn, sidestep,
walk backward, stop): [media/gpu_tour.mp4](media/gpu_tour.mp4).

Playback of the final policy (pushes off):

| Command | Result | Falls |
|---|---|---|
| forward 1.0 m/s, 10 s | 0.92 m/s, 9.1 m | 0 |
| backward 0.3 m/s, 10 s | -0.31 m/s, 3.1 m | 0 |
| walk 0.5 m/s + turn 0.6 rad/s | 0.49 m/s, yaw 0.53-0.55 rad/s | 0 / 256 robots |
| sidestep 0.25 m/s left / right | 0.23 m/s | 0 / 256 and 1 / 256 robots |
| full 25 s command tour | 7.3 m covered | 0 |

Simulation throughput (`scripts/bench.py`, JAX backend; one env step = 5
physics steps = 20 ms of robot time):

| Parallel robots | Env steps/s | Physics steps/s | x real time |
|---|---|---|---|
| 256 | 38,668 | 193,342 | 773 |
| 1,024 | 99,205 | 496,027 | 1,984 |
| 4,096 | 121,089 | 605,443 | 2,422 |
| 8,192 | 107,975 | 539,877 | 2,160 |

The MuJoCo Warp backend (`--impl warp`) does not run yet: the environment
builds its state under `jax.vmap`, which the Warp path does not support in
MJX 4.1.

### CPU sanity run (no GPU, 4 cores)

256 envs, 8M env steps, about 55 minutes at ~2,500 env steps/s, roughly 35x
slower than the laptop GPU.

![CPU learning curves](media/cpu_8M_curves.png)

After 8M steps it walks forward (5.1 m in 10 s at a 0.6 m/s command, 8.3 m at
1.0 m/s), turns, and finishes the 25 s tour without falling, but does not yet
walk backward. The GPU run reaches that point within its first 3 minutes.

## Design notes

* **Why MJX.** The whole environment is a pure function of a state pytree, so
  `jax.vmap` gives thousands of independent robots and `jax.lax.scan` gives a
  rollout with no Python loop. Only the two soles collide with the floor, which
  keeps the per-env contact set small and fixed, as MJX needs.
* **Timeouts vs falls.** Every transition stores the observation before
  auto-reset, so GAE bootstraps from the true next state when an episode is cut
  by the time limit and only zeroes the value after a real fall.
* **Gait clock.** A 0.8 s phase signal tells each foot when to be in stance or
  swing. Without it, PPO usually finds shuffling or hopping gaits first.
* **The PD hold alone falls.** With zero action the robot tips over in about
  1.5 s (ankle stiffness is below the toppling stiffness m g h ≈ 340 Nm/rad),
  so even standing is something the policy has to learn.

## Tests

```bash
pytest -q
```
