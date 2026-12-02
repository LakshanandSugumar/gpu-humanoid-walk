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

Try `--impl warp` on `train.py` and `bench.py` to compare the MuJoCo Warp
backend with the default JAX backend.

If the GPU runs out of memory, lower `--num-envs` (each env holds its own
MuJoCo state; 4096 needs a few GB). On a laptop, plug in the charger and set
the performance profile (`asusctl profile -P Performance`): on battery the GPU
is power-capped.

On CPU, `python scripts/train.py --preset cpu-smoke` runs a two-minute end-to-end check.

## Results

<!-- RESULTS -->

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
